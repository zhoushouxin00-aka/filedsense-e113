"""Reuse the stock key bias while retaining dense NC projection and SDPA."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks


@dataclass(frozen=True)
class NativeKeyBias:
    source_version: int
    value: torch.Tensor
    stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None
    _physical_value: torch.Tensor | None = None
    _physical_versions: tuple[int, int] | None = None

    def wait(self):
        if self.stream is None:
            return
        stream = torch.cuda.current_stream(self.value.device)
        if stream != self.stream:
            stream.wait_event(self.ready)
            self.value.record_stream(stream)
            if self._physical_value is not None:
                self._physical_value.record_stream(stream)

    def efficient_value(self, key_bias):
        if (key_bias is self.value and self._physical_value is not None
                and self._physical_versions == (self.value._version, self._physical_value._version)):
            return self._physical_value
        return None


def pad_efficient_key_bias(key_bias):
    width = key_bias.shape[-1]
    padding = (-width) % 8
    return F.pad(key_bias, (0, padding))[..., :width] if padding else key_bias


def prepare_key_bias(weights, *, cache_efficient_padding=False):
    """Compute the exact stock bias once on the bucket producer's stream."""
    bias = torch.log(torch.clamp(weights[:, None, None, :], 1e-15))
    physical = versions = None
    if (cache_efficient_padding and bias.shape[-1] % 8 and bias.dtype == torch.float32 and bias.is_contiguous()
            and not weights.requires_grad and not bias.is_inference()):
        physical = pad_efficient_key_bias(bias)
        versions = bias._version, physical._version
    stream = torch.cuda.current_stream(weights.device) if weights.is_cuda else None
    ready = stream.record_event() if stream is not None else None
    return NativeKeyBias(weights._version, bias, stream, ready, physical, versions)


def native_context(qkv, key_bias):
    batch, _, _, width = key_bias.shape
    view = qkv.reshape(batch, width, 3, 8, 32).permute(2, 0, 3, 1, 4)
    q, k, v = view.unbind(0)
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias, scale=1.0 / 32**0.5)
    return result.transpose(1, 2).reshape(batch, width, 256)


def cached_deltas(owner, tokens, weights, plan, *, attention_context=native_context, use_efficient_padding=False):
    """Preserve stock module shapes and fall back if a hook can observe the call."""
    from orb_models.forcefield._pet_transformer import AttentionBlock

    attention = owner.attention
    if (type(attention) is not AttentionBlock or not attention.training or not owner.broadcast_bias
            or attention.epsilon != 1e-15 or tokens.ndim != 3 or tokens.device != weights.device
            or tokens.shape[:2] != weights.shape or tokens.shape[-1] != 256
            or tokens.shape[0] > attention.max_cuda_grid_dim or weights._version != plan.source_version
            or weights.requires_grad or attention._compiled_call_impl is not None
            or any(getattr(attention, hook) for hook in
                   ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks"))
            or any(getattr(module_hooks, hook) for hook in
                   ("_global_forward_pre_hooks", "_global_forward_hooks",
                    "_global_backward_pre_hooks", "_global_backward_hooks"))):
        return None
    plan.wait()
    qkv = attention.input_linear(owner.norm(tokens))
    if use_efficient_padding and attention_context is not native_context:
        context = attention_context(qkv, plan.value, physical_key_bias=plan.efficient_value(plan.value))
    else:
        context = attention_context(qkv, plan.value)
    return attention.output_linear(context)
