"""NC reverse LayerNorm that saves raw edges and rebuilds the pack on fallback."""

import atexit
from collections import Counter
from functools import cache
import os
from pathlib import Path

import torch

from ..reverse_neighborhood.ops import _Transpose, _native_transpose, prepare_reverse
from ..reverse_neighborhood.ops import _plain as _plain_strided
from ..reverse_pair_norm.nc_affine import _native_backward, joint_nc
from ..reverse_pair_norm.ops import LiveCudaPairPlan, _TORCH_COMMIT, _plain
from ..reverse_pair_norm.triton_impl import launch
from ..shape_routes import capture_site, record

_LIBRARY = "e113_reverse_pair_raw"
_KERNELS = ("forward", "affine_partials", "paired_backward")


def build(directory):
    from torch.utils.cpp_extension import load

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    folder = Path(__file__).resolve().parent
    return load(
        name="e113_reverse_pair_raw", build_directory=str(directory), is_python_module=False,
        sources=[str(folder / "forward.cu"), str(folder / "affine.cu")],
        extra_cuda_cflags=["-O3", "--ftz=false"],
    )


def build_unsplit_affine(directory):
    from torch.utils.cpp_extension import load

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return load(name="e113_reverse_pair_raw_unsplit", build_directory=str(directory), is_python_module=False,
                sources=[str(Path(__file__).with_name("affine_unsplit.cu"))],
                extra_cuda_cflags=["-O3", "--fmad=false", "--ftz=false"])


@cache
def _supported_device(device, split):
    properties = torch.cuda.get_device_properties(device)
    return (properties.major, properties.minor) == (12, 0) and (not split or properties.multi_processor_count // 2 > 16)


def _forward_miss(edge, baseline, weight, bias, cutoff, plan, eps, *, allow_unsplit=False):
    rows = len(edge)
    if type(plan) is not LiveCudaPairPlan:
        return "nonlive_pair_plan"
    split = not allow_unsplit or rows > 65536
    if not edge.is_cuda or not _supported_device(edge.device, split) or torch.is_autocast_enabled("cuda"):
        return "device_or_autocast"
    if eps != 1e-5:
        return "epsilon"
    minimum_rows = 256 if allow_unsplit else 65537
    if not minimum_rows <= rows <= 131072:
        return "row_count"
    if (cutoff.shape != plan.reverse.shape or plan.reverse.shape != (rows,)
            or any(value.device != edge.device for value in (plan.reverse, plan.valid))
            or (plan.reverse._version, plan.valid._version) != plan.versions):
        return "pair_metadata"
    if (weight is None or bias is None or weight.shape != (512,) or bias.shape != (512,)
            or edge.shape != (rows, 256) or baseline.shape != (rows, 256)
            or not all(_plain(value, edge.device) for value in (edge, baseline, weight, bias, cutoff))):
        return "layout"
    if any(value.data_ptr() % 16 for value in (edge, baseline, weight, bias)):
        return "alignment"
    return None


def _backward_miss(edge, grad, residual, needs_edge, needs_weight, needs_bias, *, allow_strided_residual=False):
    if not edge.is_cuda:
        return "device"
    if torch.is_grad_enabled():
        return "higher_order"
    if not (needs_edge and needs_weight and needs_bias):
        return "grad_mask"
    if grad is None or residual is None:
        return "unpaired_adjoint"
    residual_ok = _plain(residual, edge.device)
    if not residual_ok and allow_strided_residual:
        residual_ok = (_plain_strided(residual, edge.device) and residual.shape == edge.shape
                       and residual.stride() == (512, 1))
    if not _plain(grad, edge.device) or not residual_ok or grad.data_ptr() % 16:
        return "layout"
    return None


def _rebuild_pack(edge, cutoff, reverse, valid):
    if edge.is_cuda and not torch.is_grad_enabled():
        from ..reverse_neighborhood.triton_impl import prepare

        packed, _ = prepare(edge, None, cutoff, reverse, valid, write_residual=False)
    else:
        packed, _ = prepare_reverse(edge, edge, cutoff, reverse, valid, verified=True)
    return packed


def _eager_pack(edge, cutoff, reverse, valid):
    masked = torch.where((cutoff > 0)[:, None], edge, 0.0)
    reflected = torch.where(valid[:, None], masked[reverse], 0.0)
    # A separate residual edge preserves the native accumulation order.
    return torch.cat((masked, reflected), dim=1), masked.view_as(masked)


def _eager_vjp(edge, weight, bias, cutoff, reverse, valid, grad, residual, needs):
    if grad is None:
        d_edge = torch.where((cutoff > 0)[:, None], residual, 0.0) if needs[0] and residual is not None else None
        return d_edge, None, None
    packed, skip = _eager_pack(edge, cutoff, reverse, valid)
    normalized = torch.nn.functional.layer_norm(packed, (512,), weight, bias, 1e-5)
    outputs, directions = (normalized,), (grad,)
    if residual is not None and needs[0]:
        outputs, directions = (*outputs, skip), (*directions, residual)
    inputs = tuple(value for value, required in zip((edge, weight, bias), needs, strict=True) if required)
    values = iter(torch.autograd.grad(outputs, inputs, directions, create_graph=True))
    return tuple(next(values) if required else None for required in needs)


def _split_affine(grad, edge, cutoff, reverse, valid, mean, inv):
    gamma, beta = torch.ops.e113_reverse_pair_raw.affine_partials(grad, edge, cutoff, reverse, valid, mean, inv)
    return gamma.sum(0), beta.sum(0)


def _exact_backward(reduction, edge, weight, bias, cutoff, reverse, valid, mean, inv, grad, residual, needs, regime,
                    *, owners, exact_order_paired_input_vjp):
    needs_edge, needs_weight, needs_bias = needs
    if grad is None:
        d_edge = torch.where((cutoff > 0)[:, None], residual, 0.0) if needs_edge and residual is not None else None
        return (d_edge, None, None), False, False
    use_affine = ((needs_weight or needs_bias) and not torch.is_autocast_enabled("cuda")
                  and grad.shape == (len(edge), 512) and _plain(grad, edge.device)
                  and (regime == "unsplit" or grad.data_ptr() % 8 == 0))
    gamma = beta = d_edge = None
    use_paired_input = (exact_order_paired_input_vjp and use_affine
                        and _backward_miss(edge, grad, residual, *needs, allow_strided_residual=True) is None)
    can_fuse_paired_bwd = (
        use_paired_input
        and edge.data_ptr() % 16 == 0
        and grad.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and residual.data_ptr() % 16 == 0
        and residual.stride(0) % 4 == 0
        and mean.is_contiguous()
        and inv.is_contiguous()
        and cutoff.is_contiguous()
        and reverse.is_contiguous()
        and valid.is_contiguous()
    )
    if can_fuse_paired_bwd:
        d_edge, gamma, beta = torch.ops.e113_reverse_pair_raw.paired_backward(
            edge, grad, weight, mean, inv, residual, cutoff, reverse, valid, owners, True,
        )
    else:
        if use_affine:
            gamma, beta = reduction(grad, edge, cutoff, reverse, valid, mean, inv)
        if use_paired_input:
            d_edge = launch(edge, grad, weight, mean, inv, residual, cutoff, reverse, valid, owners, exact_order=True)
        elif needs_edge or (needs_weight or needs_bias) and not use_affine:
            with torch.enable_grad():
                raw = edge.detach().requires_grad_(needs_edge)
                packed, skip = _eager_pack(raw, cutoff, reverse, valid)
            d_packed, native_gamma, native_beta = _native_backward(
                grad, packed.detach(), weight, bias, mean, inv,
                [needs_edge, needs_weight and not use_affine, needs_bias and not use_affine],
            )
            if not use_affine:
                gamma, beta = native_gamma, native_beta
            if needs_edge:
                outputs, directions = (packed,), (d_packed,)
                if residual is not None:
                    outputs, directions = (*outputs, skip), (*directions, residual)
                d_edge, = torch.autograd.grad(outputs, raw, directions)
    return (d_edge, gamma if needs_weight else None, beta if needs_bias else None), use_affine, use_paired_input


class _RawPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, baseline, weight, bias, cutoff, reverse, valid, owners, eps, counts, exact_affine,
                exact_order_paired_input_vjp):
        operands = (edge, baseline, weight, bias, cutoff, reverse, valid, owners)
        if edge.is_cuda:
            residual, normalized, mean, inv = torch.ops.e113_reverse_pair_raw.forward(
                edge, baseline, weight, bias, cutoff, reverse, valid, owners, eps,
            )
            record("reverse_pair_raw", "F", "custom_kernel", "raw_layer_norm", operands)
        else:
            packed, residual = prepare_reverse(edge, baseline, cutoff, reverse, valid, verified=True)
            normalized, mean, inv = torch.ops.aten.native_layer_norm.default(packed, [512], weight, bias, eps)
            record("reverse_pair_raw", "F", "native", "pack_then_layer_norm", operands)
        ctx.save_for_backward(edge, weight, bias, mean, inv, cutoff, reverse, valid, owners)
        ctx.counts = counts
        ctx.site = capture_site()
        ctx.exact_affine = exact_affine
        ctx.exact_order_paired_input_vjp = exact_order_paired_input_vjp
        ctx.set_materialize_grads(False)
        return normalized, residual

    @staticmethod
    def backward(ctx, grad, residual):
        edge, weight, bias, mean, inv, cutoff, reverse, valid, owners = ctx.saved_tensors
        needs_edge, needs_baseline, needs_weight, needs_bias = ctx.needs_input_grad[:4]
        needs_norm = needs_edge or needs_weight or needs_bias
        counts = ctx.counts
        operands = (edge, grad, residual, weight, bias, cutoff, reverse, valid, mean, inv)
        if counts is not None:
            counts["backward_attempted"] += 1
        if ctx.exact_affine is not None:
            reduction, regime = ctx.exact_affine
            needs = needs_edge, needs_weight, needs_bias
            use_affine = use_paired_input = False
            if not needs_norm:
                grad_edge, grad_weight, grad_bias = None, None, None
            elif torch.is_grad_enabled():
                grad_edge, grad_weight, grad_bias = _eager_vjp(
                    edge, weight, bias, cutoff, reverse, valid, grad, residual, needs,
                )
            else:
                (grad_edge, grad_weight, grad_bias), use_affine, use_paired_input = _exact_backward(
                    reduction, edge, weight, bias, cutoff, reverse, valid, mean, inv, grad, residual, needs, regime,
                    owners=owners, exact_order_paired_input_vjp=ctx.exact_order_paired_input_vjp,
                )
            if use_affine:
                record("reverse_pair_raw_affine", "B1", "custom_kernel", f"raw_{regime}_affine", operands,
                       site=ctx.site)
                if use_paired_input:
                    record("reverse_pair_raw_input_vjp", "B1", "custom_kernel", "exact_order_paired", operands,
                           site=ctx.site)
                    if counts is not None:
                        counts["backward_exact_order_paired_vjp"] += 1
                input_vjp = "exact_order_paired" if use_paired_input else "eager"
                record("reverse_pair_raw", "B1", "custom_graph", f"{regime}_affine_with_{input_vjp}_input_vjp",
                       operands, context=(needs_edge, residual is not None), site=ctx.site)
                if counts is not None:
                    counts[f"backward_{regime}_affine"] += 1
            else:
                record("reverse_pair_raw", "B1", "native", "eager_vjp", operands, context=(regime,), site=ctx.site)
                if counts is not None:
                    counts[f"backward_fallback_{regime}_guard"] += 1
            return (grad_edge, residual if needs_baseline else None, grad_weight, grad_bias,
                    None, None, None, None, None, None, None, None)

        reason = _backward_miss(edge, grad, residual, needs_edge, needs_weight, needs_bias)
        if reason is None:
            if (
                edge.data_ptr() % 16 == 0
                and grad.data_ptr() % 16 == 0
                and weight.data_ptr() % 16 == 0
                and residual.data_ptr() % 16 == 0
            ):
                grad_edge, grad_weight, grad_bias = torch.ops.e113_reverse_pair_raw.paired_backward(
                    edge, grad, weight, mean, inv, residual, cutoff, reverse, valid, owners, False,
                )
            else:
                grad_weight, grad_bias = _split_affine(grad, edge, cutoff, reverse, valid, mean, inv)
                grad_edge = launch(edge, grad, weight, mean, inv, residual, cutoff, reverse, valid, owners)
            record("reverse_pair_raw", "B1", "custom_kernel", "raw_paired_vjp", operands, site=ctx.site)
            if counts is not None:
                counts["backward_launched"] += 1
        else:
            if counts is not None:
                counts[f"backward_fallback_{reason}"] += 1
            grad_packed, grad_weight, grad_bias = None, None, None
            if grad is not None and needs_norm:
                packed = _rebuild_pack(edge, cutoff, reverse, valid)
                if counts is not None:
                    counts["backward_rebuilt"] += 1
                grad_packed, grad_weight, grad_bias = _native_backward(
                    grad, packed, weight, bias, mean, inv, [needs_edge, needs_weight, needs_bias],
                )
                record("reverse_pair_raw", "B1", "native", "rebuilt_pack_layer_norm_vjp",
                       (*operands, packed), context=(reason,), site=ctx.site)
            else:
                record("reverse_pair_raw", "B1", "delegated", reason, operands, site=ctx.site)
            grad_edge = None
            if needs_edge and (grad_packed is not None or residual is not None):
                if edge.is_cuda and all(value is None or _plain(value, edge.device)
                                        for value in (grad_packed, residual)):
                    grad_edge = _Transpose.apply(grad_packed, residual, cutoff, reverse, valid)
                else:
                    grad_edge = _native_transpose(grad_packed, residual, cutoff, reverse, valid)
        return (grad_edge, residual if needs_baseline else None, grad_weight, grad_bias,
                None, None, None, None, None, None, None, None)


class _RawRunner:
    def __init__(self, forward_preparation, affine_reduction, unsplit=None, preserve_large_input_vjp=False,
                 exact_order_paired_input_vjp=False):
        self.forward_preparation = forward_preparation
        self.affine_reduction = affine_reduction
        self.unsplit = unsplit
        self.preserve_large_input_vjp = preserve_large_input_vjp or exact_order_paired_input_vjp
        self.exact_order_paired_input_vjp = exact_order_paired_input_vjp
        self.counts = Counter()

    def miss(self, reason):
        self.counts["forward_attempted"] += 1
        self.counts[f"forward_fallback_{reason}"] += 1

    def __call__(self, edge, baseline, weight, bias, cutoff, plan, *, eps=1e-5):
        reason = _forward_miss(edge, baseline, weight, bias, cutoff, plan, eps, allow_unsplit=self.unsplit is not None)
        if reason is not None:
            self.miss(reason)
            record("reverse_pair_raw", "F", "delegated", reason,
                   (edge, baseline, weight, bias, cutoff, plan.reverse, plan.valid))
            return joint_nc(edge, baseline, weight, bias, cutoff, plan, eps=eps,
                            forward_preparation=self.forward_preparation, affine_reduction=self.affine_reduction)
        self.counts["forward_attempted"] += 1
        exact_affine = None
        if len(edge) <= 65536 and self.unsplit is not None:
            exact_affine = self.unsplit, "unsplit"
        elif len(edge) > 65536 and self.preserve_large_input_vjp:
            exact_affine = _split_affine, "split"
        result = _RawPair.apply(edge, baseline, weight, bias, cutoff, plan.reverse, plan.valid, plan.owners,
                                eps, self.counts, exact_affine, self.exact_order_paired_input_vjp)
        self.counts["forward_launched"] += 1
        return result

    def report(self):
        counts = self.counts
        fields = []
        for stage in ("forward", "backward"):
            reasons = sorted((key, count) for key, count in counts.items() if key.startswith(f"{stage}_fallback_"))
            fields.extend((f"{stage}_attempted={counts[f'{stage}_attempted']}",
                           f"{stage}_launched={counts[f'{stage}_launched']}",
                           f"{stage}_fallback={sum(count for _, count in reasons)}"))
            fields.extend(f"{key}={count}" for key, count in reasons)
        fields.append(f"backward_rebuilt={counts['backward_rebuilt']}")
        if self.unsplit is not None:
            fields.append(f"backward_unsplit_affine={counts['backward_unsplit_affine']}")
        if self.preserve_large_input_vjp:
            fields.append(f"backward_split_affine={counts['backward_split_affine']}")
        if self.exact_order_paired_input_vjp:
            fields.append(f"backward_exact_order_paired_vjp={counts['backward_exact_order_paired_vjp']}")
        print(f"E113_NC_REVERSE_PAIR_RAW rank={os.getenv('RANK', '0')} " + " ".join(fields), flush=True)


def load_reverse_pair_raw(library, *, forward_preparation, affine_reduction, unsplit_library=None,
                          preserve_large_input_vjp=False, exact_order_paired_input_vjp=False, report=False):
    """Load the no-pack route with the configured R77 and R81 paired fallbacks."""
    if torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("The NC raw reverse library requires pinned PyTorch 2.11.0+cu128")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    if not all(torch._C._dispatch_has_kernel_for_dispatch_key(f"{_LIBRARY}::{name}", "CUDA") for name in _KERNELS):
        raise RuntimeError("The NC raw reverse library did not register both CUDA kernels")
    unsplit = None
    if unsplit_library is not None:
        torch.ops.load_library(str(Path(unsplit_library).resolve(strict=True)))
        if not torch._C._dispatch_has_kernel_for_dispatch_key("e113_reverse_pair_raw_unsplit::affine", "CUDA"):
            raise RuntimeError("The NC raw unsplit library did not register its CUDA affine kernel")
        unsplit = torch.ops.e113_reverse_pair_raw_unsplit.affine.default
    runner = _RawRunner(forward_preparation, affine_reduction, unsplit=unsplit,
                        preserve_large_input_vjp=preserve_large_input_vjp,
                        exact_order_paired_input_vjp=exact_order_paired_input_vjp)
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                runner.report()

    return runner
