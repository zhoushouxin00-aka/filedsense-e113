"""Use the same operator boundary in direct and conservative E113."""

import ast
import atexit
from contextvars import ContextVar
from functools import partial, wraps
import inspect
import os
from pathlib import Path
from textwrap import dedent

import torch


def _tree(function):
    lines, first = inspect.getsourcelines(function)
    return ast.parse(dedent("".join(lines))), first


def _compile(function, tree, first, bindings):
    if function.__closure__ or any(name in function.__globals__ for name in bindings):
        raise RuntimeError(f"Unexpected existing patch on {function.__qualname__}")
    ast.increment_lineno(ast.fix_missing_locations(tree), first - 1)
    scope = {}
    exec(compile(tree, function.__code__.co_filename, "exec"), function.__globals__, scope)
    function.__globals__.update(bindings)
    function.__code__ = scope[function.__name__].__code__


def _install_gate(function, operation, *, owns_projection=False, fast_w_out=None):
    tree, first = _tree(function)
    definition, = tree.body
    route, = [node for node in definition.body if isinstance(node, ast.If)]
    if (ast.unparse(route.test) != "self.is_swiglu"
            or [ast.unparse(node) for node in route.body[:2]] != [
                "v, g = self.w_in(x).chunk(2, dim=-1)",
                "x = v * (F.silu(g) if self.standard_swiglu else torch.sigmoid(g))",
            ]
            or (owns_projection
                and [ast.unparse(node) for node in route.body[2:]] != ["x = self.w_out(x)"])):
        raise RuntimeError("The frozen FFN gate changed")
    arguments = "self, x" if owns_projection else "self.w_in(x), self.standard_swiglu"
    module = ast.parse(f"x = _e113_kernel_gate({arguments})")
    bindings = {"_e113_kernel_gate": operation}
    if owns_projection and fast_w_out is not None:
        out_mod = ast.parse("x = _e113_fast_w_out(self.w_out, x)")
        route.body[:] = [
            ast.copy_location(module.body[0], route.body[0]),
            ast.copy_location(out_mod.body[0], route.body[2]),
        ]
        bindings["_e113_fast_w_out"] = fast_w_out
    else:
        route.body[:2] = [ast.copy_location(module.body[0], route.body[0])]
    _compile(function, tree, first, bindings)


def _reverse_layout_is_verified():
    from orb_models.forcefield import local_recipe_processor as recipe, pet_processor

    if recipe.reverse_edges is not pet_processor.reverse_edges and not getattr(
        recipe.reverse_edges, "_e113_worker_topology", False
    ):
        raise RuntimeError("The optimized reverse pack requires the frozen reverse edge producer")
    current = ContextVar("e113_reverse_edge_identity", default=None)
    original_forward = recipe.LocalRecipeProcessor.forward
    original_reverse = recipe.reverse_edges

    @wraps(original_forward)
    def processor_forward(self, *args, **kwargs):
        token = current.set([] if type(self) is recipe.LocalRecipeProcessor else None)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_reverse)
    def reverse_edges(*args, **kwargs):
        result = original_reverse(*args, **kwargs)
        snapshot = current.get()
        if snapshot is not None:
            index, valid = result
            snapshot[:] = [index, index._version, valid, valid._version, None]
        return result

    def verified(index, valid):
        snapshot = current.get()
        return (bool(snapshot) and snapshot[0] is index and snapshot[2] is valid
                and snapshot[1] == index._version and snapshot[3] == valid._version)

    def live_pair_plan(index, valid, build):
        if not verified(index, valid) or not index.is_cuda or not index.is_contiguous() or not valid.is_contiguous():
            return None
        snapshot = current.get()
        if snapshot[4] is None:
            snapshot[4] = build(index, valid, verified=True)
        return snapshot[4]

    recipe.LocalRecipeProcessor.forward = processor_forward
    recipe.reverse_edges = reverse_edges
    return verified, live_pair_plan


def _reverse_mask_branch(tree):
    expected = [
        "e = torch.where((cutoff > 0)[:, None], e, 0.0)",
        "e = op(baseline, e, reverse, valid)",
        "baseline = e",
    ]
    branch, = [node for node in ast.walk(tree) if isinstance(node, ast.If)
               and ast.unparse(node.test) == "kind == 'F'"
               and [ast.unparse(statement) for statement in node.orelse] == expected]
    return branch.orelse


def _add_operator_sites(tree):
    definition, = tree.body
    macro, = [node for node in definition.body if isinstance(node, ast.For)
              and ast.unparse(node.target) == "(i, (kinds, ops))"]
    operations, = [node for node in macro.body if isinstance(node, ast.For)
                    and ast.unparse(node.target) == "(kind, op)"]

    inner = ast.parse("with _e113_operator_site(i, kinds, kind):\n    pass").body[0]
    inner.body = operations.body
    operations.body = [ast.copy_location(inner, operations.body[0])]
    outer = ast.parse("with _e113_operator_site(i, kinds):\n    pass").body[0]
    outer.body = macro.body
    macro.body = [ast.copy_location(outer, macro.body[0])]


def _install_reverse_neighborhood(recipe, *, pair_nc=False, pair_forward_nc=False, affine_large_nc=False,
                                  raw_pair_nc=False, strict_pair=False, exact_order_paired_input_vjp=False,
                                  mlp_update=None, mlp_residual=None, full_fusion=None, prep_ln=None):
    from .reverse_neighborhood_op import prepare_reverse
    from .shape_routes import record

    raw_forward = inspect.unwrap(recipe.LocalRecipeProcessor.forward)
    tree, first = _tree(raw_forward)
    branch = _reverse_mask_branch(tree)
    call = ast.parse("e = op(baseline, e, reverse, valid, cutoff=cutoff)").body[0]
    branch[:2] = [ast.copy_location(call, branch[0])]
    _compile(raw_forward, tree, first, {})

    verified, live_pair_plan = _reverse_layout_is_verified()
    original = recipe.ReverseFusion.forward
    exact_norm = (original.__globals__["_e113_exact_reverse_norm"]
                  if "_e113_exact_reverse_norm" in original.__code__.co_names else None)
    reverse_options = {}
    raw_reverse = None
    calls = 0
    if pair_nc:
        from .reverse_pair_norm.nc_affine import joint_nc, load_forward_preparation
        from .reverse_pair_norm.ops import prepare_live_pairs

        if exact_norm is not None:
            raise ValueError("The NC reverse-pair path requires direct-training LayerNorm")
        library_dir = Path(__file__).resolve().parents[4] / "other-optimization" / "captures"
        if pair_forward_nc:
            reverse_options["forward_preparation"] = load_forward_preparation(
                library_dir / "nc-reverse-pair-forward-sm120-r75.so", report=True,
            )
        if affine_large_nc:
            from .norm_affine_large.ops import load_reverse_affine

            reverse_options["affine_reduction"] = load_reverse_affine(
                library_dir / "nc-norm-affine-large-sm120-r81.so",
                unsplit_library=(library_dir / "c-norm-affine-small-sm120-r87.so" if strict_pair else None),
                report=True,
            )
        if raw_pair_nc:
            from .reverse_pair_raw.ops import load_reverse_pair_raw

            raw_reverse = load_reverse_pair_raw(
                library_dir / "nc-reverse-pair-raw" / "e113_reverse_pair_raw.so",
                forward_preparation=reverse_options["forward_preparation"],
                affine_reduction=reverse_options["affine_reduction"],
                unsplit_library=(library_dir / "nc-reverse-pair-raw" / "e113_reverse_pair_raw_unsplit.so"
                                 if strict_pair else None),
                preserve_large_input_vjp=strict_pair, exact_order_paired_input_vjp=exact_order_paired_input_vjp,
                report=True,
            )
        prepare_pair = partial(joint_nc, **reverse_options) if raw_reverse is None else raw_reverse
        owner = os.getpid()

        @atexit.register
        def report():
            if os.getpid() == owner:
                print(f"E113_NC_REVERSE_PAIR rank={os.getenv('RANK', '0')} calls={calls}", flush=True)

    @wraps(original)
    def forward(self, baseline, edges, reverse, valid, *, cutoff=None):
        nonlocal calls
        if cutoff is None:
            if pair_nc:
                record("nc_reverse_pair", "F", "delegated", "missing_cutoff", (edges, baseline, reverse, valid))
            return original(self, baseline, edges, reverse, valid)
        if full_fusion is not None:
            fused_out = full_fusion(self, baseline, edges, reverse, valid, cutoff, verified=verified(reverse, valid))
            if fused_out is not None:
                return fused_out
        plan = None
        if (pair_nc and self.training and type(self.norm) is torch.nn.LayerNorm
                and self.norm.normalized_shape == (512,)):
            plan = live_pair_plan(reverse, valid, prepare_live_pairs)
        if plan is not None:
            norm = self.norm
            normalized, residual = prepare_pair(edges, baseline, norm.weight, norm.bias, cutoff, plan, eps=norm.eps)
            implementation = type(normalized.grad_fn).__name__
            selected = implementation in {"_NCAffinePairBackward", "_RawPairBackward"}
            calls += int(selected)
            record("nc_reverse_pair", "F", "custom_graph" if selected else "delegated",
                   implementation if selected else "paired_runtime_guard", (edges, baseline, cutoff, reverse, valid))
        else:
            prep_ln_out = (
                prep_ln(self, baseline, edges, reverse, valid, cutoff, verified=verified(reverse, valid))
                if prep_ln is not None
                else None
            )
            if prep_ln_out is not None:
                normalized, residual = prep_ln_out
            else:
                if pair_nc:
                    record("nc_reverse_pair", "F", "delegated", "no_live_pair_plan", (edges, baseline, cutoff, reverse, valid))
                if raw_reverse is not None:
                    raw_reverse.miss("no_live_pair_plan")
                for operation in reverse_options.values():
                    operation.miss("no_live_pair_plan")
                packed, residual = prepare_reverse(edges, baseline, cutoff, reverse, valid,
                                                   verified=verified(reverse, valid))
                normalized = self.norm(packed) if exact_norm is None else exact_norm(self.norm, packed)
        if mlp_residual is not None:
            return mlp_residual(self, normalized, residual)
        update = self.mlp(normalized) if mlp_update is None else mlp_update(self, normalized)
        return residual + update

    recipe.ReverseFusion.forward = forward


def install(trainer_module, mode):
    """Install the published NC or C operator chain on the frozen training source."""
    from orb_models.forcefield import local_recipe_processor as recipe
    from orb_models.forcefield._pet_transformer import FeedForward
    from .shape_routes import install as install_shape_routes

    root = Path(__file__).resolve().parents[4]
    optimization = root / "other-optimization"
    shape_sites = bool(os.getenv("E113_SHAPE_ROUTE_DIR"))
    nc = (root / "configs" / "kernels-nc.mode").read_text().strip()
    c = (root / "configs" / "kernels-c.mode").read_text().strip()
    if mode in {nc, nc.rsplit("+", 1)[0]}:
        from .ffn_gate_op import ffn_gate

        install_shape_routes(trainer_module, "nc", mode)
        if mode == nc or os.getenv("E113_NC_TRY_EDGE_GATE_BIAS_EXACT") == "1":
            from .ffn_gate_bias_exact.runtime import make

            fast_w_out = None
            if os.getenv("E113_NC_TRY_RMS_NORM_COLUMNS") == "1":
                from .rms_norm_columns.nc_fused_b1 import fast_linear_module

                fast_w_out = fast_linear_module
            library = optimization / "captures" / "nc-ffn-gate-bias-training-sm120-r113.so"
            _install_gate(FeedForward.forward, make(FeedForward, library, report=True),
                          owns_projection=True, fast_w_out=fast_w_out)
        else:
            mk2_mode_str = os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower()
            if mk2_mode_str not in ("", "none", "tier1") and os.getenv("E113_NC_TRY_RMS_NORM_COLUMNS") == "1":
                from .rms_norm_columns.nc_fused_b1 import fast_linear_module

                _install_gate(
                    FeedForward.forward,
                    lambda ffn, x: ffn_gate(fast_linear_module(ffn.w_in, x), ffn.standard_swiglu),
                    owns_projection=True,
                    fast_w_out=fast_linear_module,
                )
            else:
                _install_gate(FeedForward.forward, ffn_gate)

        reverse_mlp = None
        if os.getenv("E113_NC_TRY_REVERSE_SILU_BIAS") == "1":
            from .reverse_silu_bias.runtime import load as load_reverse_silu_bias, make as make_reverse_silu_bias

            rev_lib = optimization / "captures" / "nc-reverse-silu-bias-owned-training-sm120.so"
            rev_ops = load_reverse_silu_bias(rev_lib, phase="nc", owned=True)
            reverse_mlp = make_reverse_silu_bias(recipe.ReverseFusion, rev_ops, report=True)

        nc_rev_full = None
        if os.getenv("E113_NC_TRY_UNPADDED_ATTENTION") == "1":
            from .unpadded_attention.unpadded_nc_attention import nc_reverse_fusion_full_mk2

            nc_rev_full = nc_reverse_fusion_full_mk2
        fast_reverse_vjp = os.getenv("E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP") == "1"
        _install_reverse_neighborhood(recipe, pair_nc=True, pair_forward_nc=True,
                                      affine_large_nc=True, raw_pair_nc=True,
                                      strict_pair=fast_reverse_vjp or os.getenv("E113_NC_TRY_REVERSE_PAIR_EXACT") == "1",
                                      exact_order_paired_input_vjp=fast_reverse_vjp,
                                      mlp_update=reverse_mlp,
                                      mlp_residual=(reverse_mlp.call_residual if reverse_mlp is not None else None),
                                      full_fusion=nc_rev_full)

        from .bucket_ragged import install as install_ragged
        from .final_edge_tail.install import install as install_final_edge_tail
        from .qkv_unbind.install import install as install_qkv_unbind

        if os.getenv("E113_NC_TRY_UNPADDED_ATTENTION") != "1":
            self_adjoint_ghost = os.getenv("E113_NC_TRY_SELF_ADJOINT_GHOST") == "1"
            compact_ghost_norm = os.getenv("E113_NC_TRY_COMPACT_GHOST_NORM") == "1"
            ghost_tile32 = os.getenv("E113_NC_TRY_GHOST_TILE32") == "1"
            nc_live_output = os.getenv("E113_NC_TRY_LIVE_OUTPUT_ALL") == "1"
            native_nc_prepad = os.getenv("E113_NC_TRY_PHYSICAL_BIAS_CACHE") == "1"
            native_nc_shared = native_nc_prepad or os.getenv("E113_NC_TRY_SHARED_ADJOINT") == "1"
            install_ragged(efficient=True, dense_nc=True, dense_nc_ghost=True,
                           dense_nc_ghost_small=True, widths=(32, 64),
                           nc_live_output=nc_live_output,
                           native_nc_cached=native_nc_shared or os.getenv("E113_NC_TRY_CACHED_BIAS") == "1",
                           native_nc_shared=native_nc_shared, native_nc_prepad=native_nc_prepad,
                           self_adjoint_ghost=self_adjoint_ghost,
                           compact_ghost_norm=compact_ghost_norm,
                           ghost_tile32=ghost_tile32)
        if os.getenv("E113_NC_TRY_RMS_NORM_COLUMNS") == "1":
            from .rms_norm_columns.install import install as install_rms_norm_columns

            rms_col_lib = optimization / "build-rms-norm-columns-v211" / "e113_rms_norm_columns.so"
            install_rms_norm_columns(rms_col_lib, phase="nc")
        if os.getenv("E113_NC_TRY_UNPADDED_ATTENTION") != "1":
            install_qkv_unbind("nc", report=bool(os.environ.get("E113_OTHER_AUDIT_DIR")))
        else:
            from .unpadded_attention.unpadded_nc_attention import ensure_nc_unpadded_loaded

            ensure_nc_unpadded_loaded()
        use_geometry_group = os.getenv("E113_NC_TRY_GEOMETRY_GROUP") == "1"
        install_final_edge_tail(trainer_module, report=True, center=True,
                                shape_sites=shape_sites and not use_geometry_group)
        if use_geometry_group:
            from .geometry_group.install import install as install_geometry_group

            install_geometry_group(report=True, shape_sites=shape_sites)
        else:
            raw_proc = inspect.unwrap(recipe.LocalRecipeProcessor.forward)
            apply_topology = getattr(recipe.LocalRecipeProcessor.forward, "_e113_apply_topology_sites", None) or getattr(
                raw_proc, "_e113_apply_topology_sites", None
            )
            if apply_topology is not None and not shape_sites:
                from .final_edge_tail.install import _compile as _compile_proc
                from .geometry_cat_adjoint.install import _active_tree

                proc_tree, proc_first = _active_tree(raw_proc)
                apply_topology(proc_tree, proc_first, raw_proc)
                raw_proc.__code__ = _compile_proc(raw_proc, proc_tree, proc_first)
        return

    if mode not in {c, c.rsplit("+", 1)[0]}:
        raise ValueError(f"Unknown E113 kernel preset {mode!r}")

    install_shape_routes(trainer_module, "c", mode)
    from orb_models.forcefield import _pet_transformer
    from .bucket_ragged import install as install_ragged
    from .c_manual_attention_op import manual_fused_deep_attention
    from .c_softmax_double.install import make_native_fallback
    from .ffn_gate_accum.ops import ffn_gate_accum
    from .geometry_cat_adjoint.install import install as install_geometry_cat
    from .norm_affine_large.c_terminal import install as install_terminal_affine
    from .qkv_unbind.install import install as install_qkv_unbind
    from .reverse_layer_norm.install import install as install_reverse_norm_rows
    from .rms_norm_op import rms_norm
    from .silu_adjoint.install import install as install_silu_adjoint

    _install_gate(FeedForward.forward, ffn_gate_accum)
    install_reverse_norm_rows(optimization / "build-reverse-norm-rows-v211" / "e113_reverse_norm_rows.so")
    captures = optimization / "captures"
    affine_library = captures / "c-norm-affine-small-sm120-r87.so"
    if os.getenv("E113_TRY_C_REVERSE_AFFINE_SMALL_TAIL") == "1":
        small_tail = captures / "c-reverse-terminal-affine-tail"
        install_terminal_affine(small_tail / "e113_reverse_norm_terminal_affine_tail.so",
                                affine_library=affine_library,
                                small_tail_affine_library=small_tail / "e113_norm_affine_small_tail.so",
                                report=True)
    else:
        install_terminal_affine(captures / "c-reverse-norm-terminal-affine-r88.so",
                                affine_library=affine_library, report=True)
    c_rev_mlp_residual = None
    c_rev_full_fusion = None
    c_rev_prep_ln = None
    if os.getenv("E113_TRY_C_UNPADDED_ATTENTION") == "1":
        from .unpadded_attention.c_fast_blocks import (
            c_reverse_fusion_full_mk2,
            c_reverse_mlp_residual,
            c_reverse_prep_ln_mk2,
        )

        c_rev_mlp_residual = c_reverse_mlp_residual
        c_rev_full_fusion = c_reverse_fusion_full_mk2
        c_rev_prep_ln = c_reverse_prep_ln_mk2
    _install_reverse_neighborhood(
        recipe,
        mlp_residual=c_rev_mlp_residual,
        full_fusion=c_rev_full_fusion,
        prep_ln=c_rev_prep_ln,
    )
    if os.getenv("E113_TRY_C_FINAL_EDGE_CENTER") == "1":
        from .final_edge_tail.install import install as install_final_edge_tail

        install_final_edge_tail(trainer_module, report=True, center=True,
                                conservative_center=True, shape_sites=False)

    strict_deep_graph = os.getenv("E113_TRY_C_DEEP_REFERENCE_GRAPH") == "1"
    packed_deep_operands = os.getenv("E113_TRY_C_DEEP_PACKED_OPERANDS") == "1"
    token_major_score_vjp = os.getenv("E113_TRY_C_DEEP_SCORE_VJP_TOKEN_MAJOR") == "1"
    if token_major_score_vjp and packed_deep_operands:
        raise ValueError("The token-major score VJP trial requires unpacked deep operands.")
    tuned_deep_forward = packed_deep_operands or os.getenv("E113_TRY_C_DEEP_TUNED_FORWARD") == "1"
    fused_deep_probability = (tuned_deep_forward or token_major_score_vjp
                              or os.getenv("E113_TRY_C_DEEP_CACHED_FUSED_VJP") == "1")
    cached_deep_output = fused_deep_probability or os.getenv("E113_TRY_C_DEEP_CACHED_OUTPUT") == "1"
    safe_deep_graph = strict_deep_graph or cached_deep_output
    general_softmax = safe_deep_graph or os.getenv("E113_TRY_C_SOFTMAX_GENERAL_ROWS") == "1"
    tiled_softmax = safe_deep_graph or os.getenv("E113_TRY_C_SOFTMAX_TILED_ROWS") == "1"
    fallback = make_native_fallback("c", report=True, general_rows=general_softmax, tiled_rows=tiled_softmax)
    fused_score_bias = os.getenv("E113_TRY_C_FUSED_ATTENTION_SCORE_BIAS") == "1"
    runtime_width_pack_enabled = (safe_deep_graph or fused_score_bias
                                  or os.getenv("E113_TRY_C_RUNTIME_WIDTH_PACK") == "1")
    all_packed_widths = runtime_width_pack_enabled or os.getenv("E113_TRY_C_PACKED_ATTENTION_ALL_WIDTHS") == "1"
    if all_packed_widths or os.getenv("E113_TRY_C_WIDE_ATTENTION") == "1":
        from .c_manual_attention.wide_packed_attention import make_wide_packed_attention

        pack_qkv = None
        if runtime_width_pack_enabled:
            from .c_manual_attention.runtime_width_pack import runtime_width_pack

            pack_qkv = runtime_width_pack
        fallback = make_wide_packed_attention(native_fallback=fallback, general_rows=general_softmax,
                                              tiled_rows=tiled_softmax,
                                              minimum_width=1 if all_packed_widths else 65, pack_qkv=pack_qkv,
                                              fused_score_bias=fused_score_bias)
    if cached_deep_output:
        from .c_manual_attention.strict_simt_cached_output import manual_fused_cached_output

        _pet_transformer.manual_attention = partial(manual_fused_cached_output, native_fallback=fallback,
                                                   fuse_probability_vjp=fused_deep_probability,
                                                   tuned_forward=tuned_deep_forward,
                                                   packed_operands=packed_deep_operands,
                                                   score_vjp_schedule="shared-w4" if token_major_score_vjp else None)
    else:
        _pet_transformer.manual_attention = partial(manual_fused_deep_attention, native_fallback=fallback,
                                                   strict_reference_graph=strict_deep_graph)
    four_warps = mode == c
    if os.getenv("E113_TRY_C_UNPADDED_ATTENTION") != "1":
        install_ragged(widths=(32,), dense_c_w32=four_warps, dense_c_w32_second_warps=4 if four_warps else 8)

    original = torch.nn.RMSNorm.forward
    fuse_terminal_statistic = os.getenv("E113_TRY_C_RMS_EXACT_TERMINAL") == "1"
    fuse_input_vjp = os.getenv("E113_TRY_C_RMS_INPUT_VJP") == "1"
    torch.ops.load_library(str((optimization / "build-rms-norm-columns-v211"
                                / "e113_rms_norm_columns.so").resolve(strict=True)))

    @wraps(original)
    def forward(self, value):
        if type(self) is torch.nn.RMSNorm and self.training:
            prune = self.normalized_shape in ((256,), (1024,))
            return rms_norm(value, self.normalized_shape, self.weight, self.eps,
                            tuned=True, prune_affine=prune, outer_columns=True,
                            fuse_terminal_statistic=fuse_terminal_statistic, fuse_input_vjp=fuse_input_vjp)
        return original(self, value)

    torch.nn.RMSNorm.forward = forward
    install_silu_adjoint("c")
    if os.getenv("E113_TRY_C_UNPADDED_ATTENTION") != "1":
        install_qkv_unbind("c", report=bool(os.environ.get("E113_OTHER_AUDIT_DIR")))
        install_geometry_cat("c", report=True, shape_sites=shape_sites)
    else:
        from .unpadded_attention.c_fast_blocks import install_c_fast_blocks

        install_c_fast_blocks(report=True, shape_sites=shape_sites)
