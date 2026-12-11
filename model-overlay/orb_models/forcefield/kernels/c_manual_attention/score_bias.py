"""Fuse the score transform while preserving the two FP32 roundings."""

import torch
import triton
import triton.language as tl

from ..shape_routes import capture_site, observe_native_adjoint, record_forward_layout, record_native_adjoint


_DIVISOR = 32**0.5
_HEADS = 8


@triton.jit(do_not_specialize=("head_elements",))
def _scale_add(score, bias, output, head_elements, inv,
               HEADS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(0)
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = index < head_elements
    score_index = head * head_elements + index
    bias_index = (head // HEADS) * head_elements + index
    raw = tl.load(score + score_index, valid, other=0.0)
    mask = tl.load(bias + bias_index, valid, other=0.0)
    # Explicit scalar rounding also avoids a packed FP32x2 multiply/add
    # being recontracted by ptxas.
    logit = tl.inline_asm_elementwise(
        "{ .reg .f32 scaled; mul.rn.f32 scaled, $1, $2; add.rn.f32 $0, scaled, $3; }",
        constraints="=f,f,f,f", args=(raw, inv, mask), dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(output + score_index, logit, valid)


def eligible(scores, bias):
    if type(scores) is not torch.Tensor or type(bias) is not torch.Tensor or scores.ndim != 4:
        return False
    batch, heads, queries, width = scores.shape
    return (
        batch > 0 and heads == _HEADS and queries == width and width > 0
        and scores.numel() < 2**31 and triton.cdiv(width * width, 256) <= 65_535
        and bias.shape == (batch, 1, width, width)
        and scores.is_cuda and scores.dtype == bias.dtype == torch.float32 and scores.device == bias.device
        and scores.layout == bias.layout == torch.strided and not scores._is_zerotensor() and not bias._is_zerotensor()
        and scores.is_contiguous() and bias.is_contiguous() and not scores.is_neg() and not bias.is_neg()
        and not scores.is_conj() and not bias.is_conj() and not torch.is_autocast_enabled("cuda")
    )


class _ScoreBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, bias):
        ctx.bias_shape = bias.shape
        ctx.audit_site = capture_site()
        ctx.set_materialize_grads(False)
        result = scores.new_empty(scores.shape)
        batch, heads, width, _ = scores.shape
        block = 256
        head_elements = width * width
        _scale_add[(batch * heads, triton.cdiv(head_elements, block))](
            scores, bias, result, head_elements, 1.0 / _DIVISOR, _HEADS, block,
            num_warps=4, enable_fp_fusion=False,
        )
        ctx.audit_origin = record_forward_layout("c_attention_score_bias", "custom_kernel", "triton_scale_add_fp32",
                                                 (scores, bias), site=ctx.audit_site)
        return result

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None
        score_grad = direction / _DIVISOR if ctx.needs_input_grad[0] else None
        bias_grad = direction.sum_to_size(ctx.bias_shape) if ctx.needs_input_grad[1] else None
        if ctx.audit_site is not None:
            geometry = direction.shape[0], direction.shape[-1], ctx.audit_origin
            record_native_adjoint((score_grad, bias_grad), (direction,), operator="c_attention_score_bias",
                                  implementation="aten_div_sum_to_size", operands=("scores", "bias"),
                                  site=ctx.audit_site, context=geometry)
        return score_grad, bias_grad


fuse_supported_scores = _ScoreBias.apply


def scaled_scores_with_bias(scores, bias):
    if eligible(scores, bias):
        return fuse_supported_scores(scores, bias)
    site = capture_site()
    origin = record_forward_layout("c_attention_score_bias", "native", "score_layout", (scores, bias), site=site)
    divided = scores / _DIVISOR
    result = divided + bias
    if site is not None:
        # An equal-shape operand passes through AddBackward0 unchanged.
        operands = tuple(name if value.shape != result.shape else None
                         for name, value in (("scores", divided), ("bias", bias)))
        observe_native_adjoint(divided, "DivBackward0", "c_attention_score_bias", "aten_scale",
                               ("scores", None), site=site, context=(origin,))
        observe_native_adjoint(result, "AddBackward0", "c_attention_score_bias", "aten_add",
                               operands, site=site, context=(origin,))
    return result
