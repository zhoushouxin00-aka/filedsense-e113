"""Candidate that preserves the fused RMSNorm statistic in the autograd graph."""

from functools import partial

import torch

from ..shape_routes import capture_site, enabled, record
from .native import first_vjp


def _record_b2_direction(direction, *, saved_tensors, source, site):
    record("c_rms_norm", "B2", "custom_graph", "exact_b1_graph_derivative",
           (*saved_tensors, direction), context=(source, torch.is_grad_enabled()), site=site)


class _ExactGraphRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, prune_affine, outer_columns):
        site = capture_site()
        ctx.route_site = site or ()
        if site is not None:
            record("c_rms_norm", "F", "native", "aten_fused_rms_norm", (x, weight),
                   context=("exact_graph", prune_affine, outer_columns,
                            x.data_ptr() % 16, weight.data_ptr() % 16), site=site)
        result, inv_rms = torch.ops.aten._fused_rms_norm.default(x, [x.shape[-1]], weight, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, inv_rms)
        ctx.prune_affine = prune_affine
        ctx.outer_columns = outer_columns
        return result, inv_rms

    @staticmethod
    def backward(ctx, upstream, inv_rms_grad):
        return _ExactGraphRmsNorm._backward(ctx, upstream, inv_rms_grad, first_vjp)

    @staticmethod
    def _backward(ctx, upstream, inv_rms_grad, graph_first_vjp):
        if upstream is None and inv_rms_grad is None:
            return None, None, None, None, None

        x, weight, inv_rms = ctx.saved_tensors
        needs_x, needs_weight = ctx.needs_input_grad[:2]
        differentiable = torch.is_grad_enabled()
        tensors = (x, weight, upstream, inv_rms)
        site = ctx.route_site
        if differentiable or inv_rms_grad is not None:
            if differentiable and ctx.prune_affine and needs_weight:
                weight_edge, _ = ctx.next_functions[1]
                needs_weight = torch._C._will_engine_execute_node(weight_edge)
            if inv_rms_grad is not None:
                record("c_rms_norm", "B2", "custom_graph", "exact_statistic_vjp",
                       (*tensors, inv_rms_grad), context=(needs_x, needs_weight, differentiable), site=site)
            elif upstream is not None and graph_first_vjp is first_vjp:
                record("c_rms_norm", "B1", "custom_graph", "exact_aten_rms_first_vjp",
                       tensors, context=("graph_building", needs_x, needs_weight), site=site)
            grad_x = grad_weight = None
            if upstream is not None:
                grad_x, grad_weight = graph_first_vjp(upstream, x, weight, inv_rms, needs_x, needs_weight)
            if needs_x and inv_rms_grad is not None:
                scale = inv_rms.reshape(*x.shape[:-1], 1)
                scale_direction = inv_rms_grad.reshape_as(scale)
                from_statistic = -((x * scale.pow(3)) / x.shape[-1]) * scale_direction
                grad_x = from_statistic if grad_x is None else grad_x + from_statistic
            if differentiable and graph_first_vjp is first_vjp and enabled():
                for gradient, source in ((grad_x, "input"), (grad_weight, "weight")):
                    if gradient is not None and gradient.requires_grad:
                        gradient.register_hook(partial(_record_b2_direction, saved_tensors=tensors,
                                                       source=source, site=site))
        elif ctx.outer_columns:
            from ..rms_norm_columns import first_vjp as columns_vjp

            record("c_rms_norm", "B1", "delegated", "rms_norm_columns",
                   tensors, context=("terminal", needs_x, needs_weight), site=site)
            grad_x, grad_weight = columns_vjp(
                upstream, x, weight, inv_rms, needs_input=needs_x, needs_weight=needs_weight, columns=4, site=site,
            )
        else:
            record("c_rms_norm", "B1", "native", "aten_fused_rms_norm_backward",
                   tensors, context=("terminal", needs_x, needs_weight), site=site)
            grad_x, grad_weight = torch.ops.aten._fused_rms_norm_backward.default(
                upstream, x, [x.shape[-1]], inv_rms, weight, [needs_x, needs_weight],
            )
        return grad_x, grad_weight, None, None, None


def rms_norm(x, weight, eps, *, prune_affine=False, outer_columns=False):
    # Expose the statistic to the internal differentiable VJP without making
    # it part of the public operator result.
    affine = weight.view_as(weight) if prune_affine else weight
    output, _ = _ExactGraphRmsNorm.apply(x, affine, eps, prune_affine, outer_columns)
    return output
