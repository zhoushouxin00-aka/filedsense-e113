"""Install the G input adjoint after the other frozen processor rewrites."""

import ast
import atexit
from collections import Counter
from copy import deepcopy
from functools import partial
import inspect
import os

import torch

from ..final_edge_tail.install import _ROUTE as _FINAL_EDGE, _compile, _same_body
from ..integration import _add_operator_sites, _reverse_mask_branch, _tree
from ..shape_routes import capture_site, operator_site, restore_site
from .ops import _GeometryCat, geometry_cat


_ROUTE = "_e113_geometry_cat_adjoint"
_G_PACK = "self.geometry_fusion[i - 1](torch.cat((initial, messages), -1))"


def _terminal_edge_branch(tree):
    branch, = [
        node for node in ast.walk(tree) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "kind == 'F'"
        and [ast.unparse(stmt) for stmt in node.body] == ["z, e = op(z, e)"]
    ]
    fast = ast.parse(
        f"if {_FINAL_EDGE}(self, op, z, e):\n"
        "    z = z + op.node_scale * op.node(op.node_norm(z))\n"
        "    return self.node_out(z), None"
    ).body[0]
    branch.body.insert(0, ast.copy_location(fast, branch.body[0]))


def _active_tree(function):
    original, first = _tree(function)
    has_final_edge = _FINAL_EDGE in function.__code__.co_names
    for neighborhood in (False, True):
        tree = deepcopy(original)
        if neighborhood:
            branch = _reverse_mask_branch(tree)
            branch[:2] = ast.parse("e = op(baseline, e, reverse, valid, cutoff=cutoff)").body
        if has_final_edge:
            _terminal_edge_branch(tree)
        if _same_body(function.__code__, _compile(function, deepcopy(tree), first)):
            return tree, first
    raise RuntimeError("This geometry install requires the known frozen processor rewrites")


def _patched_tree(function):
    tree, first = _active_tree(function)
    outer, = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node) == _G_PACK]
    arguments = outer.args[0]
    outer.args[0] = ast.copy_location(
        ast.Call(func=ast.Name(id=_ROUTE, ctx=ast.Load()),
                 args=[ast.Name(id="self", ctx=ast.Load()), *arguments.args[0].elts], keywords=[]),
        arguments,
    )
    return tree, first


def _route(processor, initial, messages, *, counts=None):
    if (processor.training and processor.recipe == "pet" and processor.sequence == "SFR-DFR"
            and processor.attention_kernel == "math" and processor.num_gnn_blocks == 16):
        origin = capture_site()
        if origin and origin[-1] is None:
            with restore_site((*origin[:-1], "G")):
                result = geometry_cat(initial, messages)
        else:
            result = geometry_cat(initial, messages)
    else:
        result = torch.cat((initial, messages), dim=-1)
    if counts is not None:
        active = isinstance(result.grad_fn, _GeometryCat._backward_cls)
        counts["active" if active else "fallback"] += 1
    return result


def install(phase, *, report=False, shape_sites=False):
    """Enable geometry input sharing in a C worker, retaining any active wrappers."""
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor

    if phase != "c":
        raise ValueError("Geometry input adjoints are opted in only for C")
    raw = inspect.unwrap(LocalRecipeProcessor.forward)
    if _ROUTE in raw.__globals__:
        raise RuntimeError("Geometry input adjoints are already installed")
    tree, first = _patched_tree(raw)
    apply_topology = getattr(LocalRecipeProcessor.forward, "_e113_apply_topology_sites", None) or getattr(
        raw, "_e113_apply_topology_sites", None
    )
    if apply_topology is not None and not shape_sites:
        apply_topology(tree, first, raw)
    if shape_sites:
        _add_operator_sites(tree)
    code = _compile(raw, tree, first)
    counts = Counter() if report else None
    raw.__globals__[_ROUTE] = partial(_route, counts=counts) if report else _route
    if shape_sites:
        raw.__globals__["_e113_operator_site"] = operator_site
    raw.__code__ = code
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                rank = os.environ.get("RANK", "0")
                print(f"E113_GEOMETRY_CAT_ADJOINT rank={rank} active={counts['active']} "
                      f"fallback={counts['fallback']}", flush=True)
