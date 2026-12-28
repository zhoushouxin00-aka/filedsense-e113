"""Center-query attention at the guarded NC final node-only readout."""

from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks

from ..ragged_attention.native_cached import pad_efficient_key_bias
from ..ragged_attention.native_shared_adjoint import _SharedNativeEfficientSDPA, native_shared_context
from ..shape_routes import capture_site, enabled, observe_routes, record


def _self_adjoint_1q_center(attention, tokens, weights):
    """Self-adjoint 1-query EfficientAttention (OpMultiplyAddFastF32 F + B1) across all widths."""
    from orb_models.forcefield._pet_transformer import AttentionBlock

    block = attention.attention
    if (type(block) is not AttentionBlock or not block.training or block._compiled_call_impl is not None
            or torch.compiler.is_compiling() or type(tokens) is not torch.Tensor or type(weights) is not torch.Tensor
            or not tokens.is_cuda or not tokens.is_contiguous() or not weights.is_contiguous()
            or weights.requires_grad
            or any(getattr(block, hook) for hook in
                   ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks"))
            or any(getattr(module_hooks, hook) for hook in
                   ("_global_forward_pre_hooks", "_global_forward_hooks",
                    "_global_backward_pre_hooks", "_global_backward_hooks"))):
        return _dense_exact_center(attention, tokens, weights)

    batch, width, _ = tokens.shape
    projection = block.input_linear(attention.norm(tokens))  # [B, W, 768]
    key_bias = torch.log(torch.clamp(weights[:, None, None, :], block.epsilon))
    physical_bias = pad_efficient_key_bias(key_bias)
    # 1 query (center slot 0) attending to all W keys with matched CUTLASS Efficient F + B1:
    expanded_bias = physical_bias.expand(batch, 8, 1, width)
    q, k, v = projected_qkv(projection)  # each [B, 8, W, 32]
    q_center = q[:, :, :1].contiguous()
    if torch.is_grad_enabled():
        scale = 1.0 / (32.0 ** 0.5)
        context_1q = torch.nn.functional.scaled_dot_product_attention(
            q_center, k, v, attn_mask=expanded_bias, scale=scale
        )
    else:
        context_1q = F.scaled_dot_product_attention(q_center, k, v, attn_mask=expanded_bias, scale=1.0 / (32.0 ** 0.5))
    center_flat = context_1q.transpose(1, 2).reshape(batch, 256)
    return block.output_linear(center_flat)


def projected_qkv(projection):
    rows, width, _ = projection.shape
    return projection.view(rows, width, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind(0)


def center_attention(projection, key_bias, *, scale=1.0 / 32**0.5):
    """Return the center context, keeping every key/value and the original bias."""
    query, key, value = projected_qkv(projection)
    result = F.scaled_dot_product_attention(query[:, :, :1], key, value, attn_mask=key_bias, scale=scale)
    return result.transpose(1, 2).reshape(len(projection), 256)


def _record_backward(direction, *, inputs, implementation, reason, site):
    record("nc_final_center_attention", "B1", "delegated", implementation,
           (*inputs, direction), context=(reason, torch.is_grad_enabled()), site=site)


def _full_token_center(attention, tokens, weights, reason):
    inputs = tokens, weights
    result = attention.deltas(tokens, weights, False)[:, 0]
    record("nc_final_center_attention", "F", "delegated", "full_token_attention", inputs, context=(reason,))
    if enabled() and result.requires_grad:
        result.register_hook(partial(_record_backward, inputs=inputs,
                                     implementation="full_token_attention_backward", reason=reason,
                                     site=capture_site()))
    return result


def _dense_exact_center(attention, tokens, weights):
    from orb_models.forcefield._pet_transformer import AttentionBlock

    block = attention.attention
    if (type(block) is not AttentionBlock or not block.training or block._compiled_call_impl is not None
            or torch.compiler.is_compiling() or type(tokens) is not torch.Tensor or type(weights) is not torch.Tensor
            or any(getattr(block, hook) for hook in
                   ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks"))
            or any(getattr(module_hooks, hook) for hook in
                   ("_global_forward_pre_hooks", "_global_forward_hooks",
                    "_global_backward_pre_hooks", "_global_backward_hooks"))):
        return _full_token_center(attention, tokens, weights, "module_or_tensor_guard")

    projection = block.input_linear(attention.norm(tokens))
    key_bias = torch.log(torch.clamp(weights[:, None, None, :], block.epsilon))
    audit = enabled()
    if audit:
        with observe_routes(("nc_shared_attention",), "F") as routes:
            context = native_shared_context(projection, key_bias)
    else:
        context = native_shared_context(projection, key_bias)
    # Preserve the original output GEMM and its zero cotangent rows.
    result = block.output_linear(context)[:, 0]
    if audit:
        route, _, implementation = routes[-1] if routes else ("delegated", "", "unobserved_sdpa")
        inputs = tokens, weights, projection, key_bias
        record("nc_final_center_attention", "F", route, implementation, inputs, context=(weights.shape[1],))
        if result.requires_grad:
            result.register_hook(partial(_record_backward, inputs=inputs,
                                         implementation="dense_output_linear_and_sdpa", reason=implementation,
                                         site=capture_site()))
    return result


def center_deltas(attention, tokens, weights, *, verified_node_only=False, wide=False,
                  exact_all_widths=False, center_1q_all_widths=False, activity=None):
    """Opt in only when no consumer can observe the terminal edge table."""
    block = attention.attention
    if not verified_node_only:
        return _full_token_center(attention, tokens, weights, "node_only_scope")
    if not attention.training or not torch.is_grad_enabled():
        return _full_token_center(attention, tokens, weights, "training_or_grad")
    if (attention.recipe != "pet" or not attention.broadcast_bias or block.temperature != 1.0
            or block.num_heads != 8 or block.head_dim != 32):
        return _full_token_center(attention, tokens, weights, "attention_configuration")
    if (torch.is_autocast_enabled(tokens.device.type) or tokens.dtype != torch.float32
            or weights.dtype != torch.float32 or tokens.device != weights.device):
        return _full_token_center(attention, tokens, weights, "tensor_precision_or_device")
    if (tokens.ndim != 3 or tokens.shape[2] != 256 or tokens.shape[:2] != weights.shape or tokens.shape[1] == 0
            or tokens.shape[0] == 0 or tokens.shape[0] > block.max_cuda_grid_dim):
        return _full_token_center(attention, tokens, weights, "token_shape")
    if tokens.is_cuda and (torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest"):
        return _full_token_center(attention, tokens, weights, "matmul_precision")
    width = weights.shape[1]
    if center_1q_all_widths:
        return _self_adjoint_1q_center(attention, tokens, weights)
    if exact_all_widths:
        return _dense_exact_center(attention, tokens, weights)
    if width != 64 and not (
            wide and 97 <= width <= 128 and tokens.is_cuda and torch.backends.cuda.mem_efficient_sdp_enabled()):
        return _full_token_center(attention, tokens, weights, "bucket_width_or_backend")
    if activity is not None and width != 64:
        activity["terminal_center_wide_buckets"] += 1

    # Keep the native input Linear's dense geometry for its input derivative,
    # weight gradient and bias gradient. Only the query VJP has zero edge rows.
    projection = block.input_linear(attention.norm(tokens))
    key_bias = torch.log(torch.clamp(weights[:, None, None, :], block.epsilon))
    result = block.output_linear(center_attention(projection, key_bias))
    inputs = tokens, weights, projection, key_bias
    record("nc_final_center_attention", "F", "custom_graph", "center_query_sdpa", inputs, context=(width, wide))
    if enabled() and result.requires_grad:
        result.register_hook(partial(_record_backward, inputs=inputs,
                                     implementation="center_query_sdpa_backward", reason="center_query",
                                     site=capture_site()))
    return result
