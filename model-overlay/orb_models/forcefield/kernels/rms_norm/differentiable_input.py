"""Opt-in RMSNorm graph with a custom differentiable input gradient."""

from functools import partial

import torch

from ..shape_routes import enabled, record
from .exact_graph import _record_b2_direction
from .exact_graph_fused import _FusedTerminalRmsNorm, _compatible
from .native import first_vjp
from .statistic_terminal_kernels import _ensure_exact_rms_lib


class _InputFirstVjp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, upstream, inv, site):
        from .differentiable_input_kernels import input_first

        grad_x, cross, inv_cubed = input_first(x, weight, upstream, inv)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, upstream, inv, cross, inv_cubed)
        ctx.route_site = site
        return grad_x

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None, None, None, None
        x, weight, upstream, inv, cross, inv_cubed = ctx.saved_tensors
        values = x, weight, upstream, inv
        needed = ctx.needs_input_grad[:4]
        if torch.is_grad_enabled() or not _compatible(x, weight, inv, direction, inv):
            higher = torch.is_grad_enabled()
            record("c_rms_norm", "B2", "custom_graph", "differentiable_input_native",
                   (*values, direction), context=(*needed, higher), site=ctx.route_site)
            with torch.enable_grad():
                # Fresh graph edges make x and the saved RMS statistic
                # independent targets of this partial VJP.
                proxies = tuple(value.view_as(value) for value in values)
                value, affine, grad, scale = proxies
                grad_x, _ = first_vjp(grad, value, affine, scale, True, False)
                inputs = tuple(proxy for proxy, need in zip(proxies, needed, strict=True) if need)
                derivatives = iter(torch.autograd.grad(grad_x, inputs, direction, create_graph=higher))
                gradients = tuple(next(derivatives) if need else None for need in needed)
                return *gradients, None

        from .differentiable_input_kernels import input_second

        record("c_rms_norm", "B2", "custom_kernel", "triton_differentiable_input",
               (*values, direction), context=needed, site=ctx.route_site)
        gradients = input_second(x, weight, upstream, inv, direction, cross, inv_cubed, needed=needed)
        return *gradients, None


def _first_vjp(upstream, x, weight, inv, needs_x, needs_weight, *, site):
    tensors = (x, weight, upstream, inv)
    compatible = needs_x and _compatible(x, weight, inv, upstream, inv)
    grad_x, grad_weight = first_vjp(upstream, x, weight, inv, needs_x and not compatible, needs_weight)
    if compatible:
        inv_view = inv.reshape(*x.shape[:-1], 1)
        grad_x = _InputFirstVjp.apply(x, weight, upstream, inv_view, site)
        record("c_rms_norm", "B1", "custom_kernel", "triton_differentiable_input", tensors,
               context=(needs_x, needs_weight), site=site)
    else:
        record("c_rms_norm", "B1", "custom_graph", "exact_aten_rms_first_vjp", tensors,
               context=("graph_building", needs_x, needs_weight), site=site)
    if enabled():
        for gradient, source in ((grad_x if not compatible else None, "input"), (grad_weight, "weight")):
            if gradient is not None and gradient.requires_grad:
                gradient.register_hook(partial(_record_b2_direction, saved_tensors=tensors, source=source, site=site))
    return grad_x, grad_weight


class _FusedInputRmsNorm(_FusedTerminalRmsNorm):
    @staticmethod
    def backward(ctx, upstream, inv_rms_grad):
        graph_first_vjp = partial(_first_vjp, site=ctx.route_site)
        return _FusedTerminalRmsNorm._backward(ctx, upstream, inv_rms_grad, graph_first_vjp)


_FP32_EPS = float(torch.finfo(torch.float32).eps)


def rms_norm(x, weight, eps, *, prune_affine=False, outer_columns=False):
    if (
        not enabled()
        and x.shape[-1] in (256, 1024)
        and 0 < x.numel() < 2**31 - 1024
        and (x.data_ptr() & 15) == 0
        and (weight.data_ptr() & 15) == 0
        and _ensure_exact_rms_lib()
    ):
        eps_val = _FP32_EPS if eps is None else float(eps)
        return torch.ops.e113_c_rms_input_exact.rms_input_autograd(x, weight, eps_val)
    affine = weight.view_as(weight) if prune_affine else weight
    output, _ = _FusedInputRmsNorm.apply(x, affine, eps, prune_affine, outer_columns)
    return output
