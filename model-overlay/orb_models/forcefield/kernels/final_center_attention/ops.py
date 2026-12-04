"""Center-query attention at the guarded NC final node-only readout."""

import torch
from torch.nn import functional as F


def projected_qkv(projection):
    rows, width, _ = projection.shape
    return projection.view(rows, width, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind(0)


def center_attention(projection, key_bias, *, scale=1.0 / 32**0.5):
    """Return the center context, keeping every key/value and the original bias."""
    query, key, value = projected_qkv(projection)
    result = F.scaled_dot_product_attention(query[:, :, :1], key, value, attn_mask=key_bias, scale=scale)
    return result.transpose(1, 2).reshape(len(projection), 256)


def center_deltas(attention, tokens, weights, *, verified_node_only=False, wide=False, activity=None):
    """Opt in only when no consumer can observe the terminal edge table."""
    block = attention.attention
    if (not verified_node_only or not attention.training or not torch.is_grad_enabled()
            or attention.recipe != "pet" or not attention.broadcast_bias or block.temperature != 1.0
            or block.num_heads != 8 or block.head_dim != 32 or torch.is_autocast_enabled(tokens.device.type)
            or tokens.dtype != torch.float32 or weights.dtype != torch.float32 or tokens.device != weights.device
            or tokens.ndim != 3 or tokens.shape[2] != 256 or tokens.shape[:2] != weights.shape
            or tokens.shape[0] == 0 or tokens.shape[0] > block.max_cuda_grid_dim
            or (tokens.is_cuda and (torch.backends.cuda.matmul.allow_tf32
                                    or torch.get_float32_matmul_precision() != "highest"))):
        return attention.deltas(tokens, weights, False)[:, 0]
    width = weights.shape[1]
    if width != 64 and not (
            wide and 97 <= width <= 128 and tokens.is_cuda and torch.backends.cuda.mem_efficient_sdp_enabled()):
        return attention.deltas(tokens, weights, False)[:, 0]
    if activity is not None and width != 64:
        activity["terminal_center_wide_buckets"] += 1

    # Keep the native input Linear's dense geometry for its input derivative,
    # weight gradient and bias gradient. Only the query VJP has zero edge rows.
    projection = block.input_linear(attention.norm(tokens))
    key_bias = torch.log(torch.clamp(weights[:, None, None, :], block.epsilon))
    return block.output_linear(center_attention(projection, key_bias))
