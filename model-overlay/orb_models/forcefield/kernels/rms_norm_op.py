"""E113 RMSNorm with native forward/first VJP and an optimized double VJP."""

from functools import partial
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from .rms_norm.native import first_vjp, higher_vjp
from .shape_routes import capture_site, record


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_HAS_TRITON = find_spec("triton") is not None


def _supports_tuned_gradient(tensor):
    return (tensor is None
            or type(tensor) is torch.Tensor and tensor.is_cuda and tensor.dtype == torch.float32
            and tensor.is_contiguous() and not tensor.is_neg() and not tensor.is_conj())


def _record_stock_backward(upstream, *, x, weight, site):
    record("c_rms_norm", "B1", "native", "torch_rms_norm_autograd", (x, weight, upstream),
           context=("graph_building" if torch.is_grad_enabled() else "terminal",), site=site)


class _Backward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, upstream, x, weight, inv_rms, eps, needs_x, needs_weight, tuned, paired_partials, site):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(upstream, x, weight, inv_rms)
        ctx.eps = eps
        ctx.tuned = tuned
        ctx.paired_partials = paired_partials
        ctx.route_site = site
        tensors = (x, weight, upstream, inv_rms)
        request = ("graph_building", needs_x, needs_weight)
        if tuned and _supports_tuned_gradient(upstream):
            record("c_rms_norm", "B1", "native", "aten_fused_rms_norm_backward", tensors, context=request, site=site)
            return torch.ops.aten._fused_rms_norm_backward.default(
                upstream, x, [x.shape[-1]], inv_rms, weight, [needs_x, needs_weight],
            )
        record("c_rms_norm", "B1", "custom_graph", "aten_rms_first_vjp", tensors, context=request, site=site)
        return first_vjp(upstream, x, weight, inv_rms, needs_x, needs_weight)

    @staticmethod
    def backward(ctx, dx_direction, weight_direction):
        if dx_direction is None and weight_direction is None:
            return (None,) * 10
        upstream, x, weight, inv_rms = ctx.saved_tensors
        needed = ctx.needs_input_grad
        tensors = (x, weight, upstream, inv_rms, dx_direction, weight_direction)
        request = (needed[1], needed[2], needed[0])
        if (torch.is_grad_enabled() or not upstream.is_contiguous()
                or dx_direction is not None and not dx_direction.is_contiguous()
                or weight_direction is not None and not weight_direction.is_contiguous()
                or ctx.tuned and not all(map(_supports_tuned_gradient, (upstream, dx_direction, weight_direction)))):
            record("c_rms_norm", "B2", "native", "torch_rms_higher_vjp", tensors,
                   context=(*request, torch.is_grad_enabled()), site=ctx.route_site)
            grad_x, grad_weight, grad_upstream = higher_vjp(
                x, weight, upstream, dx_direction, weight_direction, ctx.eps,
            )
        elif (ctx.paired_partials and needed[:3] == (True, True, True)
              and dx_direction is not None and weight_direction is None):
            from .rms_norm.partial_b2 import double_vjp

            record("c_rms_norm", "B2", "custom_kernel", "triton_paired_partials_vjp", tensors,
                   context=request, site=ctx.route_site)
            grad_x, grad_weight, grad_upstream = double_vjp(x, weight, upstream, inv_rms, dx_direction, None)
        else:
            from .rms_norm.triton_impl import double_vjp

            single_warp = (x.ndim, x.shape[-1]) in ((2, 1024), (3, 256))
            num_warps = 1 if ctx.tuned and single_warp else 4
            record("c_rms_norm", "B2", "custom_kernel", "triton_double_vjp", tensors,
                   context=(*request, num_warps), site=ctx.route_site)
            grad_x, grad_weight, grad_upstream = double_vjp(
                x, weight, upstream, inv_rms, dx_direction, weight_direction,
                needs_x=needed[1], needs_weight=needed[2], needs_upstream=needed[0], num_warps=num_warps,
            )
        return grad_upstream, grad_x, grad_weight, None, None, None, None, None, None, None


class _RmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, tuned, prune_affine=False, paired_partials=False, outer_columns=False):
        site = capture_site()
        ctx.route_site = site or ()
        if site is not None:
            record("c_rms_norm", "F", "native", "aten_fused_rms_norm", (x, weight),
                   context=("incumbent", prune_affine, paired_partials, outer_columns,
                            x.data_ptr() % 16, weight.data_ptr() % 16), site=site)
        result, inv_rms = torch.ops.aten._fused_rms_norm.default(x, [x.shape[-1]], weight, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, inv_rms)
        ctx.eps = eps
        ctx.tuned = tuned
        ctx.prune_affine = prune_affine
        ctx.paired_partials = paired_partials
        ctx.outer_columns = outer_columns
        return result

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return (None,) * len(ctx.needs_input_grad)
        x, weight, inv_rms = ctx.saved_tensors
        needs_x, needs_weight = ctx.needs_input_grad[:2]
        if torch.is_grad_enabled():
            if ctx.prune_affine and needs_weight:
                # The optional affine view belongs only to this norm. The
                # engine skips that edge during the force/stress input VJP.
                affine_edge, _ = ctx.next_functions[1]
                needs_weight = torch._C._will_engine_execute_node(affine_edge)
            grad_x, grad_weight = _Backward.apply(
                upstream, x, weight, inv_rms, ctx.eps, needs_x, needs_weight, ctx.tuned,
                ctx.paired_partials and not needs_weight, ctx.route_site,
            )
        elif ctx.outer_columns:
            from .rms_norm_columns import first_vjp as columns_vjp

            record("c_rms_norm", "B1", "delegated", "rms_norm_columns",
                   (x, weight, upstream, inv_rms), context=("terminal", needs_x, needs_weight), site=ctx.route_site)
            grad_x, grad_weight = columns_vjp(
                upstream, x, weight, inv_rms, needs_input=needs_x, needs_weight=needs_weight, columns=4,
                site=ctx.route_site,
            )
        else:
            record("c_rms_norm", "B1", "native", "aten_fused_rms_norm_backward",
                   (x, weight, upstream, inv_rms), context=("terminal", needs_x, needs_weight), site=ctx.route_site)
            grad_x, grad_weight = torch.ops.aten._fused_rms_norm_backward.default(
                upstream, x, [x.shape[-1]], inv_rms, weight, [needs_x, needs_weight],
            )
        return grad_x, grad_weight, *((None,) * (len(ctx.needs_input_grad) - 2))


def rms_norm(x, normalized_shape, weight=None, eps=None, *, tuned=False, prune_affine=False,
             paired_partials=False, outer_columns=False, preserve_graph=False, fuse_terminal_statistic=False,
             fuse_input_vjp=False):
    """Apply RMSNorm, optionally using the measured conservative derivative path."""
    if (_HAS_TRITON and torch.version.git_version == _TORCH_COMMIT
            and type(x) is torch.Tensor and x.is_cuda and x.dtype == torch.float32
            and x.ndim in (2, 3) and x.numel() > 0 and x.is_contiguous()
            and not x.is_neg() and not x.is_conj() and x.shape[-1] in (256, 1024)
            and tuple(normalized_shape) == (x.shape[-1],)
            and isinstance(weight, torch.Tensor) and weight.device == x.device
            and weight.dtype == x.dtype and weight.shape == (x.shape[-1],)
            and weight.is_contiguous() and not weight.is_neg() and not weight.is_conj()
            and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")):
        prune = prune_affine and weight.requires_grad and x.requires_grad
        rows = x.numel() // x.shape[-1]
        use_partials = prune and tuned and paired_partials and x.shape[-1] == 256 and rows >= 16_000
        use_columns = outer_columns and x.shape[-1] == 256 and 6_000 <= rows <= 65_536 and weight.requires_grad
        if preserve_graph or fuse_terminal_statistic or fuse_input_vjp:
            if fuse_input_vjp:
                from .rms_norm.differentiable_input import rms_norm as graph_rms_norm
            elif fuse_terminal_statistic:
                from .rms_norm.exact_graph_fused import rms_norm as graph_rms_norm
            else:
                from .rms_norm.exact_graph import rms_norm as graph_rms_norm

            return graph_rms_norm(x, weight, eps, prune_affine=prune, outer_columns=use_columns)
        if prune or use_columns:
            affine = weight.view_as(weight) if prune else weight
            return _RmsNorm.apply(x, affine, eps, tuned, prune, use_partials, use_columns)
        return _RmsNorm.apply(x, weight, eps, tuned)
    site = capture_site()
    if site is not None:
        record("c_rms_norm", "F", "native", "torch_rms_norm", (x, weight),
               context=(str(normalized_shape), torch.is_grad_enabled(), torch.is_autocast_enabled("cuda")), site=site)
    result = F.rms_norm(x, normalized_shape, weight, eps)
    if site is not None and result.requires_grad:
        result.register_hook(partial(_record_stock_backward, x=x, weight=weight, site=site))
    return result
