"""Install strict-FP32 grouped Geometry Reinjection into NC LocalRecipeProcessor."""

from __future__ import annotations

import ast
import atexit
from collections import Counter
from functools import partial
import inspect
import os

from ..geometry_cat_adjoint.install import _G_PACK, _active_tree
from ..final_edge_tail.install import _compile
from ..integration import _add_operator_sites
from ..shape_routes import operator_site
from .ops import load_library, prepare_geometry_group, run_geometry_block


_PREP_NAME = "_e113_geometry_group_prepare"
_RUN_NAME = "_e113_geometry_group_run"
_PLAN_VAR = "_e113_geo_group_plan"


def _patched_tree(function):
    tree, first = _active_tree(function)
    definition, = tree.body

    # Insert `_e113_geo_group_plan = _e113_geometry_group_prepare(self, initial)`
    # right after `messages = initial`.
    inserted = False
    for idx, stmt in enumerate(definition.body):
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt) == "messages = initial":
            prep_stmt = ast.parse(f"{_PLAN_VAR} = {_PREP_NAME}(self, initial)").body[0]
            definition.body.insert(idx + 1, ast.copy_location(prep_stmt, stmt))
            inserted = True
            break
    if not inserted:
        raise RuntimeError("Could not find `messages = initial` in LocalRecipeProcessor.forward")

    # Replace `self.geometry_fusion[i - 1](torch.cat((initial, messages), -1))`
    # with `_e113_geometry_group_run(self, _e113_geo_group_plan, i - 1, initial, messages)`.
    replaced = 0
    for parent in ast.walk(tree):
        for field_name, value in ast.iter_fields(parent):
            if isinstance(value, ast.Call) and ast.unparse(value) == _G_PACK:
                call_stmt = ast.parse(
                    f"{_RUN_NAME}(self, {_PLAN_VAR}, i - 1, initial, messages)",
                    mode="eval",
                ).body
                setattr(parent, field_name, ast.copy_location(call_stmt, value))
                replaced += 1
    if replaced != 1:
        raise RuntimeError(f"Expected 1 geometry fusion call site, found {replaced}")
    return tree, first


def _prepare_with_counts(processor, initial, *, counts: Counter):
    plan = prepare_geometry_group(processor, initial)
    counts["plans" if plan is not None else "plan_fallbacks"] += 1
    return plan


def _run_with_counts(processor, plan, block_idx, initial, messages, *, counts: Counter):
    result = run_geometry_block(processor, plan, block_idx, initial, messages)
    counts["active_blocks" if plan is not None else "fallback_blocks"] += 1
    return result


def install(*, library=None, report: bool = True, shape_sites: bool = False) -> None:
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor

    load_library(library)
    raw = inspect.unwrap(LocalRecipeProcessor.forward)
    if _PREP_NAME in raw.__globals__:
        raise RuntimeError("Geometry group fusion is already installed")
    tree, first = _patched_tree(raw)
    apply_topology = getattr(LocalRecipeProcessor.forward, "_e113_apply_topology_sites", None) or getattr(
        raw, "_e113_apply_topology_sites", None
    )
    if apply_topology is not None:
        apply_topology(tree, first, raw)
    if shape_sites:
        _add_operator_sites(tree)
    code = _compile(raw, tree, first)
    counts = Counter() if report else None
    raw.__globals__[_PREP_NAME] = partial(_prepare_with_counts, counts=counts) if report else prepare_geometry_group
    raw.__globals__[_RUN_NAME] = partial(_run_with_counts, counts=counts) if report else run_geometry_block
    if shape_sites:
        raw.__globals__["_e113_operator_site"] = operator_site
    raw.__code__ = code

    if report:
        owner = os.getpid()

        @atexit.register
        def _report():
            if os.getpid() == owner:
                rank = os.environ.get("RANK", "0")
                print(
                    f"E113_NC_GEOMETRY_GROUP rank={rank} plans={counts['plans']} "
                    f"active_blocks={counts['active_blocks']} "
                    f"plan_fallbacks={counts['plan_fallbacks']} "
                    f"fallback_blocks={counts['fallback_blocks']}",
                    flush=True,
                )
