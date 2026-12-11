"""Select the three E113 dense QKV views through one autograd node."""

import ast
import atexit
from collections import Counter
import dis
from functools import partial
import inspect
import os

import torch

from ..integration import _tree
from ..shape_routes import capture_site, observe_native_adjoint, record_forward_layout


_ROUTE = "_e113_c_dense_qkv_unbind"
_NATIVE = "queries, keys, values = (x[0], x[1], x[2])"


def separate(value):
    return value[0], value[1], value[2]


def split(owner, value, manual, *, phase="c", counts=None):
    if (manual is (phase == "c") and owner.training and torch.is_grad_enabled()
            and type(value) is torch.Tensor and value.dtype == torch.float32
            and value.ndim == 5 and value.shape[0] == 3 and value.shape[2] == 8
            and value.shape[-1] == 32 and value.requires_grad
            and value.device.type in {"cpu", "cuda"}
            and not torch.is_autocast_enabled(value.device.type)):
        if counts is not None:
            counts["active"] += 1
        site = capture_site() if phase == "c" else None
        origin = record_forward_layout("qkv_unbind", "custom_graph", "one_unbind", (value,), site=site)
        views = value.unbind(0)
        if site is not None:
            observe_native_adjoint(views[0], "UnbindBackward0", "qkv_unbind", "aten_unbind",
                                   ("projection",), site=site, context=(value.shape[1], value.shape[3], origin))
        return views
    if counts is not None:
        counts["fallback"] += 1
    site = capture_site() if phase == "c" else None
    origin = record_forward_layout("qkv_unbind", "native", "runtime_guard", (value,), site=site)
    views = separate(value)
    if site is not None:
        for plane, view in zip(("query", "key", "value"), views, strict=True):
            observe_native_adjoint(view, "SelectBackward0", "qkv_unbind", "aten_select",
                                   ("projection",), site=site, context=(tuple(value.shape), plane, origin))
    return views


def candidate(function, *, phase="c"):
    if phase not in {"c", "nc"}:
        raise ValueError("Expected an E113 phase of c or nc")
    raw = inspect.unwrap(function)
    tree, first = _tree(raw)
    definition, = tree.body
    targets = [(index, statement) for index, statement in enumerate(definition.body)
               if ast.unparse(statement) == _NATIVE]
    if len(targets) != 1 or raw.__closure__ or _ROUTE in raw.__code__.co_names:
        raise RuntimeError("Expected one unmodified E113 QKV view split")
    index, original = targets[0]
    if (index == 0 or ast.unparse(definition.body[index - 1]) != "x = x.permute(2, 0, 3, 1, 4)"
            or "self.output_linear(x)" not in {ast.unparse(node) for node in ast.walk(definition)}):
        raise RuntimeError("The frozen E113 attention layout changed")
    ast.increment_lineno(tree, first - 1)
    route = split if phase == "c" else partial(split, phase=phase)
    globals_copy = {**raw.__globals__, _ROUTE: route}
    scope = {}
    exec(compile(tree, raw.__code__.co_filename, "exec"), globals_copy, scope)
    expected = scope[raw.__name__].__code__
    original_instructions = [(op.opname, op.argval) for op in dis.get_instructions(raw)]
    expected_instructions = [(op.opname, op.argval) for op in dis.get_instructions(expected)]
    if (original_instructions != expected_instructions or raw.__code__.co_names != expected.co_names
            or raw.__code__.co_consts[1:] != expected.co_consts[1:]):
        raise RuntimeError("A different AST rewrite already changed AttentionBlock.forward")
    rewritten = ast.parse(f"queries, keys, values = {_ROUTE}(self, x, use_manual_attention)").body[0]
    ast.increment_lineno(rewritten, original.lineno - 1)
    definition.body[index] = ast.copy_location(rewritten, original)
    ast.fix_missing_locations(tree)
    exec(compile(tree, raw.__code__.co_filename, "exec"), globals_copy, scope)
    return scope[raw.__name__]


def install(phase, *, report=False):
    """Patch the requested E113 phase while keeping existing wrappers in place."""
    from orb_models.forcefield._pet_transformer import AttentionBlock

    raw = inspect.unwrap(AttentionBlock.forward)
    if _ROUTE in raw.__globals__:
        raise RuntimeError("The E113 QKV view split is already installed")
    new = candidate(raw, phase=phase)
    counts = Counter() if report else None
    raw.__globals__[_ROUTE] = partial(split, phase=phase, counts=counts) if report else new.__globals__[_ROUTE]
    raw.__code__ = new.__code__
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                rank = os.environ.get("RANK", "0")
                suffix = " phase=nc" if phase == "nc" else ""
                print(f"E113_QKV_UNBIND rank={rank} active={counts['active']} fallback={counts['fallback']}{suffix}",
                      flush=True)
