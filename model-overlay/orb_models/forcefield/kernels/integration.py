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


def _install_gate(function, operation, *, owns_projection=False):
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
    route.body[:2] = [ast.copy_location(module.body[0], route.body[0])]
    _compile(function, tree, first, {"_e113_kernel_gate": operation})


def _reverse_layout_is_verified():
    from orb_models.forcefield import local_recipe_processor as recipe, pet_processor

    if recipe.reverse_edges is not pet_processor.reverse_edges:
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


def _install_reverse_neighborhood(recipe, *, pair_nc=False, pair_forward_nc=False, affine_large_nc=False,
                                  raw_pair_nc=False):
    from .reverse_neighborhood_op import prepare_reverse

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
                library_dir / "nc-norm-affine-large-sm120-r81.so", report=True,
            )
        if raw_pair_nc:
            from .reverse_pair_raw.ops import load_reverse_pair_raw

            raw_reverse = load_reverse_pair_raw(
                library_dir / "nc-reverse-pair-raw" / "e113_reverse_pair_raw.so",
                forward_preparation=reverse_options["forward_preparation"],
                affine_reduction=reverse_options["affine_reduction"], report=True,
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
            return original(self, baseline, edges, reverse, valid)
        plan = None
        if (pair_nc and self.training and type(self.norm) is torch.nn.LayerNorm
                and self.norm.normalized_shape == (512,)):
            plan = live_pair_plan(reverse, valid, prepare_live_pairs)
        if plan is not None:
            norm = self.norm
            normalized, residual = prepare_pair(edges, baseline, norm.weight, norm.bias, cutoff, plan, eps=norm.eps)
            calls += int(type(normalized.grad_fn).__name__ in {"_NCAffinePairBackward", "_RawPairBackward"})
        else:
            if raw_reverse is not None:
                raw_reverse.miss("no_live_pair_plan")
            for operation in reverse_options.values():
                operation.miss("no_live_pair_plan")
            packed, residual = prepare_reverse(edges, baseline, cutoff, reverse, valid,
                                               verified=verified(reverse, valid))
            normalized = self.norm(packed) if exact_norm is None else exact_norm(self.norm, packed)
        return residual + self.mlp(normalized)

    recipe.ReverseFusion.forward = forward


def install(trainer_module, mode):
    """Install the published NC or C operator chain on the frozen training source."""
    from orb_models.forcefield import local_recipe_processor as recipe
    from orb_models.forcefield._pet_transformer import FeedForward

    root = Path(__file__).resolve().parents[4]
    optimization = root / "other-optimization"
    nc = (root / "configs" / "kernels-nc.mode").read_text().strip()
    c = (root / "configs" / "kernels-c.mode").read_text().strip()
    if mode in {nc, nc.rsplit("+", 1)[0]}:
        from .ffn_gate_op import ffn_gate

        if mode == nc:
            from .ffn_gate_bias_exact.runtime import make

            library = optimization / "captures" / "nc-ffn-gate-bias-training-sm120-r113.so"
            _install_gate(FeedForward.forward, make(FeedForward, library, report=True), owns_projection=True)
        else:
            _install_gate(FeedForward.forward, ffn_gate)

        _install_reverse_neighborhood(recipe, pair_nc=True, pair_forward_nc=True,
                                      affine_large_nc=True, raw_pair_nc=True)

        from .bucket_ragged import install as install_ragged
        from .final_edge_tail.install import install as install_final_edge_tail
        from .qkv_unbind.install import install as install_qkv_unbind

        install_ragged(efficient=True, dense_nc=True, dense_nc_ghost=True,
                       dense_nc_ghost_small=True, widths=(32, 64))
        install_qkv_unbind("nc", report=bool(os.environ.get("E113_OTHER_AUDIT_DIR")))
        install_final_edge_tail(trainer_module, report=True, center=True)
        return

    if mode not in {c, c.rsplit("+", 1)[0]}:
        raise ValueError(f"Unknown E113 kernel preset {mode!r}")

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
    install_terminal_affine(captures / "c-reverse-norm-terminal-affine-r88.so",
                            affine_library=captures / "c-norm-affine-small-sm120-r87.so", report=True)
    _install_reverse_neighborhood(recipe)

    fallback = make_native_fallback("c", report=True, joint_rows=False)
    _pet_transformer.manual_attention = partial(manual_fused_deep_attention, native_fallback=fallback)
    four_warps = mode == c
    install_ragged(widths=(32,), dense_c_w32=four_warps, dense_c_w32_second_warps=4 if four_warps else 8)

    original = torch.nn.RMSNorm.forward
    torch.ops.load_library(str((optimization / "build-rms-norm-columns-v211"
                                / "e113_rms_norm_columns.so").resolve(strict=True)))

    @wraps(original)
    def forward(self, value):
        if type(self) is torch.nn.RMSNorm and self.training:
            prune = self.normalized_shape == (256,) and value.numel() >= 8000 * 256
            return rms_norm(value, self.normalized_shape, self.weight, self.eps,
                            tuned=True, prune_affine=prune, outer_columns=True)
        return original(self, value)

    torch.nn.RMSNorm.forward = forward
    install_silu_adjoint("c")
    install_qkv_unbind("c", report=bool(os.environ.get("E113_OTHER_AUDIT_DIR")))
    install_geometry_cat("c", report=True)
