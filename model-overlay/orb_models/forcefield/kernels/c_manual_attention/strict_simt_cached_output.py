"""Reuse the fused F value output with a separate native PV adjoint edge."""

from functools import cache

import torch

from ..c_softmax_double.ops import SoftmaxExperiment, _FirstAdjoint, _SoftmaxLineage, native_adjoint
from ..shape_routes import capture_site, observe_gradient, record
from .ops import native_manual_attention
from .strict_simt_autograd import _fused_forward, _saved_forward, _use_simt


class _CachedOperand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, operand, packed):
        ctx.set_materialize_grads(False)
        return packed.view_as(packed)

    @staticmethod
    def backward(ctx, direction):
        return direction, None


class _CachedBmmAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, product):
        ctx.save_for_backward(left, right)
        ctx.set_materialize_grads(False)
        return product.view_as(product)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None, None
        left, right = ctx.saved_tensors
        need_left, need_right = ctx.needs_input_grad[:2]
        grad_left = torch.bmm(direction, right.transpose(-2, -1)) if need_left else None
        grad_right = torch.bmm(left.transpose(-2, -1), direction) if need_right else None
        return grad_left, grad_right, None


class _CachedValueProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat_probability, value, cached_output, value_vjp_schedule):
        ctx.save_for_backward(flat_probability, value)
        ctx.value_vjp_schedule = value_vjp_schedule
        ctx.audit_site = capture_site()
        ctx.set_materialize_grads(False)
        return cached_output.view_as(cached_output)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None, None, None
        probability, value = ctx.saved_tensors
        need_probability, need_value = ctx.needs_input_grad[:2]
        if ctx.value_vjp_schedule is not None and need_probability and need_value:
            from .strict_simt_value_vjp import eligible, launch_value_vjp

            if eligible(upstream, probability, value):
                grad_probability, grad_value = launch_value_vjp(upstream, probability, value,
                                                                 schedule=ctx.value_vjp_schedule)
                record("c_manual_value_vjp", "B1", "custom_kernel", "strict_simt_pair",
                       (upstream, probability, value), context=(ctx.value_vjp_schedule,), site=ctx.audit_site)
                if torch.is_grad_enabled():
                    # Retain two separate bmm edges for the second derivative.
                    # In particular, both value cotangents must reach the same P edge.
                    flat_value = value.flatten(0, 1)
                    grad_probability = _CachedBmmAdjoint.apply(upstream, flat_value.transpose(-2, -1),
                                                              grad_probability)
                    grad_value = _CachedBmmAdjoint.apply(probability.transpose(-2, -1), upstream, grad_value)
                grad_value = grad_value.unflatten(0, value.shape[:2])
                if ctx.audit_site is not None:
                    _observe_value_adjoint(grad_probability, grad_value, ctx.audit_site, value.shape)
                return grad_probability, grad_value, None, None
        grad_probability = grad_value = None
        if need_probability:
            flat_value = value.flatten(0, 1)
            grad_probability = torch.bmm(upstream, flat_value.transpose(-2, -1))
        if need_value:
            grad_value = torch.bmm(probability.transpose(-2, -1), upstream).unflatten(0, value.shape[:2])
        if ctx.audit_site is not None:
            record("c_manual_value_vjp", "B1", "native", "aten_bmm",
                   (upstream, probability, value, grad_probability, grad_value),
                   context=(need_probability, need_value, torch.is_grad_enabled()), site=ctx.audit_site)
            _observe_value_adjoint(grad_probability, grad_value, ctx.audit_site, value.shape)
        return grad_probability, grad_value, None, None


def _observe_value_adjoint(grad_probability, grad_value, site, shape):
    if torch.is_grad_enabled():
        for operand, gradient in (("probability", grad_probability), ("value", grad_value)):
            observe_gradient(gradient, "c_manual_cached_output", "B2", "custom_graph", "value_adjoint_entry",
                             site=site, context=(shape[0], shape[2], operand))


@cache
def _probability_policy():
    return SoftmaxExperiment("cuda", general_rows=True, tiled_rows=True)


def _paired_score_products(grad_scores, q, kt, schedule):
    from .strict_simt_score_vjp import eligible, launch_score_vjp

    if not eligible(grad_scores, q, kt):
        return None
    grad_q, grad_kt = launch_score_vjp(grad_scores, q, kt, schedule=schedule)
    if torch.is_grad_enabled():
        grad_q = _CachedBmmAdjoint.apply(grad_scores, kt.flatten(0, 1).transpose(1, 2), grad_q)
        grad_kt = _CachedBmmAdjoint.apply(q.flatten(0, 1).transpose(1, 2), grad_scores, grad_kt)
    return grad_q, grad_kt


class _CachedProbability(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, bias, cached_probability, divisor, score_vjp_schedule):
        probability = cached_probability.view_as(cached_probability)
        ctx.save_for_backward(q, k, probability)
        ctx.bias_shape = bias.shape
        ctx.divisor = divisor
        ctx.score_vjp_schedule = score_vjp_schedule
        ctx.policy = _probability_policy()
        ctx.lineage = _SoftmaxLineage()
        ctx.set_materialize_grads(False)
        return probability

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None, None, None, None, None
        q, k, probability = ctx.saved_tensors
        first_adjoint = torch.is_grad_enabled() and not ctx.lineage.higher_seen
        if first_adjoint:
            grad_logits = _FirstAdjoint.apply(upstream, probability, ctx.policy, ctx.lineage)
        else:
            grad_logits = native_adjoint(upstream, probability)
        need_q, need_k, need_bias = ctx.needs_input_grad[:3]
        grad_bias = grad_logits.sum_to_size(ctx.bias_shape) if need_bias else None
        grad_q = grad_k = None
        implementation = "aten_score_and_bias"
        if need_q or need_k:
            grad_scores = (grad_logits / ctx.divisor).flatten(0, 1)
            kt = k.transpose(-2, -1)
            paired = None
            if ctx.score_vjp_schedule is not None and need_q and need_k:
                paired = _paired_score_products(grad_scores, q, kt, ctx.score_vjp_schedule)
            if paired is not None:
                grad_q, grad_kt = paired
                grad_q = grad_q.reshape(q.shape)
                grad_k = grad_kt.reshape(kt.shape).transpose(-2, -1)
                implementation = "strict_simt_score_pair"
            else:
                if need_q:
                    grad_q = torch.bmm(grad_scores, kt.flatten(0, 1).transpose(1, 2)).reshape(q.shape)
                if need_k:
                    grad_kt = torch.bmm(q.flatten(0, 1).transpose(1, 2), grad_scores)
                    grad_k = grad_kt.reshape(kt.shape).transpose(-2, -1)
        if ctx.lineage.audit_site is not None:
            route = "native" if implementation == "aten_score_and_bias" else "custom_graph"
            record("c_manual_probability_vjp", "B1", route, implementation,
                   (upstream, q, k, probability, grad_logits, grad_q, grad_k, grad_bias),
                   context=(need_q, need_k, need_bias, first_adjoint), site=ctx.lineage.audit_site)
            if route == "custom_graph":
                record("c_manual_score_vjp", "B1", "custom_kernel", implementation,
                       (grad_scores, q, kt, grad_q, grad_kt), context=(ctx.score_vjp_schedule,),
                       site=ctx.lineage.audit_site)
        return grad_q, grad_k, grad_bias, None, None, None


def _forward_warps(batch, width):
    # R18 winners over the measured C deep-attention batch ranges.
    if (width == 62 and 312 <= batch <= 645) or (width == 63 and 329 <= batch <= 603):
        return 16
    return 4


def _cached_forward(q, k, v, bias, temperature, *, tuned_forward, packed_operands=False):
    warps = _forward_warps(q.shape[0], q.shape[2]) if tuned_forward else 4
    if warps == 4 or not q.is_cuda or torch.cuda.get_device_capability(q.device) != (12, 0):
        if packed_operands:
            with torch.no_grad():
                return _saved_forward(q, k, v, bias, temperature)
        return _fused_forward(q, k, v, bias, temperature)

    from .strict_simt_forward import launch_forward

    # The cached probability and value-product functions supply the autograd edges.
    with torch.no_grad():
        return launch_forward(q, k, v, bias, temperature, num_warps=warps, save_operands=packed_operands)


def experimental_cached_output(q, k, v, bias, temperature, *, fuse_probability_vjp=False, tuned_forward=False,
                               fuse_value_vjp=False, value_vjp_schedule="shared", packed_operands=False,
                               score_vjp_schedule=None):
    if (tuned_forward or fuse_value_vjp or packed_operands or score_vjp_schedule) and not fuse_probability_vjp:
        raise ValueError("These cached attention trials require the fused cached probability adjoint.")
    if packed_operands and fuse_value_vjp:
        raise ValueError("The SIMT value adjoint reads token-major V and cannot use packed operands.")
    site = capture_site()
    if site is not None:
        audit_inputs = q, k, v, bias
    forward = _cached_forward(
        q, k, v, bias, temperature, tuned_forward=tuned_forward, packed_operands=packed_operands,
    )
    if packed_operands:
        # Match the materialized flatten operands for the native BMMs. Pass
        # their cotangents back to the original Q/K/V views in both adjoints.
        cached_output, probability, packed_q, packed_kt, packed_v = forward
        q = _CachedOperand.apply(q, packed_q)
        k = _CachedOperand.apply(k.transpose(-2, -1), packed_kt).transpose(-2, -1)
        v = _CachedOperand.apply(v, packed_v)
    else:
        cached_output, probability = forward
    if fuse_probability_vjp:
        divisor = k.shape[-1] ** 0.5 * temperature
        probability = _CachedProbability.apply(q, k, bias, probability.detach(), divisor, score_vjp_schedule)
    # Ordinary PV and its nested value derivative must share this one flat
    # probability edge. The engine sums them before the softmax correction
    # reaches the original probability output.
    flat_probability = probability.flatten(0, 1)
    flat_cached_output = cached_output.detach().flatten(0, 1)
    output = _CachedValueProduct.apply(flat_probability, v, flat_cached_output,
                                       value_vjp_schedule if fuse_value_vjp else None)
    result = output.unflatten(0, q.shape[:2])
    if site is not None:
        geometry = q.shape[0], q.shape[2]
        record("c_manual_cached_output", "F", "custom_graph", "cached_value_product", audit_inputs,
               context=(*geometry, fuse_probability_vjp, tuned_forward, packed_operands), site=site)
        observe_gradient(result, "c_manual_cached_output", "B1", "custom_graph", "output_adjoint",
                         site=site, context=geometry)
    return result


def manual_fused_cached_output(q, k, v, bias, temperature, *, native_fallback=native_manual_attention,
                               fuse_probability_vjp=False, tuned_forward=False, fuse_value_vjp=False,
                               value_vjp_schedule="shared", packed_operands=False, score_vjp_schedule=None):
    """Try one fused CUDA launch with native value and probability VJPs."""
    if _use_simt(q, k, v, bias, temperature) and q.shape[2] in (62, 63, 64):
        context = (fuse_probability_vjp, True) if tuned_forward else (fuse_probability_vjp,)
        if packed_operands:
            context += ("packed_operands",)
        if score_vjp_schedule is not None:
            context += ("score_vjp", score_vjp_schedule)
        record("c_manual_attention", "F", "custom_graph", "strict_simt_cached_output",
               (q, k, v, bias), context=context)
        return experimental_cached_output(q, k, v, bias, temperature, fuse_probability_vjp=fuse_probability_vjp,
                                          tuned_forward=tuned_forward, fuse_value_vjp=fuse_value_vjp,
                                          value_vjp_schedule=value_vjp_schedule, packed_operands=packed_operands,
                                          score_vjp_schedule=score_vjp_schedule)
    record("c_manual_attention", "F", "delegated", "cached_output_dispatch_guard", (q, k, v, bias))
    return native_fallback(q, k, v, bias, temperature)
