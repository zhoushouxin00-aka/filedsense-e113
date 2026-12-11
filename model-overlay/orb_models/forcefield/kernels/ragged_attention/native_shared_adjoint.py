"""Keep native NC attention and reuse its interleaved QKV adjoint allocation."""

import torch
from torch.nn.attention import SDPBackend

from ..shape_routes import capture_site, enabled, record
from .native_cached import native_context, pad_efficient_key_bias


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_HEADS = 8
_HEAD_DIM = 32
_CHANNELS = _HEADS * _HEAD_DIM
_PROJECTION = 3 * _CHANNELS
_SCALE = 1.0 / _HEAD_DIM**0.5


def _split(qkv):
    batch, width, _ = qkv.shape
    return qkv.view(batch, width, 3, _HEADS, _HEAD_DIM).permute(2, 0, 3, 1, 4).unbind(0)


def _dense_adjoint(dq, dk, dv):
    batch, width, _, _ = dq.shape
    return torch.stack((dq, dk, dv), dim=2).view(batch, width, _PROJECTION)


def _interleaved_adjoint(dq, dk, dv):
    batch, width, _, _ = dq.shape
    row_strides = (width * _PROJECTION, _PROJECTION, _HEAD_DIM, 1)
    start = dq.storage_offset()
    if all(t.shape == dq.shape and t.stride() == row_strides
           and t.storage_offset() == start + i * _CHANNELS
           and torch._C._is_alias_of(t, dq) for i, t in enumerate((dq, dk, dv))):
        return dq.as_strided((batch, width, _PROJECTION), (row_strides[0], _PROJECTION, 1))
    return _dense_adjoint(dq, dk, dv)


def _expanded_key_bias(key_bias, physical_key_bias=None):
    batch, _, _, width = key_bias.shape
    physical = pad_efficient_key_bias(key_bias) if physical_key_bias is None else physical_key_bias
    return physical.expand(batch, _HEADS, width, width)


class _SharedNativeEfficientSDPA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, expanded_bias):
        ctx.audit_site = capture_site()
        q, k, v = _split(qkv)
        output, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention.default(
            q, k, v, expanded_bias, True, scale=_SCALE,
        )
        ctx.save_for_backward(qkv, expanded_bias, output, lse, seed, offset)
        return output

    @staticmethod
    def backward(ctx, direction):
        qkv, bias, output, lse, seed, offset = ctx.saved_tensors
        q, k, v = _split(qkv)
        if torch.is_grad_enabled():
            record("nc_shared_attention", "B1", "native", "higher_order", (qkv, bias, direction),
                   site=ctx.audit_site)
            dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(
                direction, q, k, v, bias, output, lse, seed, offset, 0.0, [True, True, True, False], scale=_SCALE,
            )
            return _dense_adjoint(dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)), None

        # The stock dense wrapper passes the head count here. The native kernel
        # derives both sequence lengths from the transposed Q/K in dense mode.
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward.default(
            direction.transpose(1, 2), q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            bias, output.transpose(1, 2), None, None, q.size(1), k.size(1), lse, 0.0, seed, offset, 0, False,
            scale=_SCALE, shared_storage_dqdkdv=True,
        )
        result = _interleaved_adjoint(dq, dk, dv)
        if enabled():
            if torch._C._is_alias_of(result, dq):
                record("nc_shared_attention", "B1", "custom_graph", "efficient_sdpa_shared_storage",
                       (qkv, bias, direction), site=ctx.audit_site)
            else:
                record("nc_shared_attention", "B1", "native", "dense_restack", (qkv, bias, direction),
                       site=ctx.audit_site)
        return result, None


def native_shared_context(qkv, key_bias, *, physical_key_bias=None):
    """Use dense NC key bias and optionally borrow prepared, stream-ready storage."""
    batch, _, _, width = key_bias.shape
    if (torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8"
            or type(qkv) is not torch.Tensor or not qkv.is_cuda or qkv.dtype != torch.float32
            or not qkv.is_contiguous() or not qkv.requires_grad or not torch.is_grad_enabled()
            or qkv.is_neg() or qkv.is_conj() or torch.is_autocast_enabled("cuda")
            or torch.backends.cuda.matmul.allow_tf32 or not 0 < batch <= 65535 or width < 1
            or type(key_bias) is not torch.Tensor or key_bias.shape != (batch, 1, 1, width)
            or key_bias.device != qkv.device or key_bias.dtype != qkv.dtype or key_bias.requires_grad
            or not key_bias.is_contiguous() or key_bias.is_neg() or key_bias.is_conj()):
        record("nc_shared_attention", "F", "native", "runtime_or_layout", (qkv, key_bias))
        return native_context(qkv, key_bias)

    dense = qkv.view(batch, width, _PROJECTION)
    q, k, v = _split(dense)
    backend = torch.ops.aten._fused_sdp_choice.default(q, k, v, key_bias, scale=_SCALE)
    if backend != SDPBackend.EFFICIENT_ATTENTION.value:
        record("nc_shared_attention", "F", "native", "sdpa_backend", (qkv, key_bias), context=(backend,))
        return native_context(qkv, key_bias)
    expanded_bias = _expanded_key_bias(key_bias, physical_key_bias)
    result = _SharedNativeEfficientSDPA.apply(dense, expanded_bias)
    context = ("cached_physical_bias",) if physical_key_bias is not None else ()
    record("nc_shared_attention", "F", "custom_graph", "efficient_sdpa_shared_adjoint", (qkv, key_bias),
           context=context)
    return result.transpose(1, 2).reshape(batch, width, _CHANNELS)
