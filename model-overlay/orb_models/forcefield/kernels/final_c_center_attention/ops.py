"""Double-backward 1-query center attention at the guarded C final node-only readout."""

import torch
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks


def _fallback_full(attention, tokens, weights):
    return attention.deltas(tokens, weights, True)[:, 0]


def center_deltas(attention, tokens, weights, *, verified_node_only=False,
                  activity=None, compact_output=False):
    """Compute only slot-0 center query on the 16th D block when final edges are unread."""
    from orb_models.forcefield._pet_transformer import AttentionBlock

    block = attention.attention
    if (not verified_node_only or not attention.training or not torch.is_grad_enabled()
            or attention.recipe != "pet" or type(block) is not AttentionBlock
            or not block.training or block._compiled_call_impl is not None
            or torch.compiler.is_compiling()
            or block.temperature != 1.0 or block.num_heads != 8 or block.head_dim != 32
            or block.input_linear.bias is None):
        return _fallback_full(attention, tokens, weights)
    if (type(tokens) is not torch.Tensor or type(weights) is not torch.Tensor
            or tokens.dtype != torch.float32 or weights.dtype != torch.float32
            or tokens.device != weights.device or not tokens.is_cuda
            or not tokens.is_contiguous() or not weights.is_contiguous()
            or tokens.ndim != 3 or tokens.shape[2] != 256 or tokens.shape[:2] != weights.shape
            or tokens.shape[0] == 0 or tokens.shape[1] == 0
            or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32
            or torch.get_float32_matmul_precision() != "highest"):
        return _fallback_full(attention, tokens, weights)
    if (any(getattr(block, hook) for hook in
            ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks"))
            or any(getattr(module_hooks, hook) for hook in
                   ("_global_forward_pre_hooks", "_global_forward_hooks",
                    "_global_backward_pre_hooks", "_global_backward_hooks"))):
        return _fallback_full(attention, tokens, weights)

    if activity is not None:
        activity["terminal_c_rectangular_buckets"] = activity.get("terminal_c_rectangular_buckets", 0) + 1
        if compact_output:
            activity["terminal_c_compact_output_buckets"] = activity.get("terminal_c_compact_output_buckets", 0) + 1

    batch, width, _ = tokens.shape
    x_norm = attention.norm(tokens)  # [B, W, 256]

    # Keep dense input_linear geometry for <1e-6 parameter gradient exactness;
    # slice only slot-0 query [B, 8, 1, 32] for 1Q attention and [B, 256] output_linear:
    proj = block.input_linear(x_norm).view(batch, width, 3, 8, 32)
    q_center = proj[:, :1, 0].permute(0, 2, 1, 3).contiguous().view(batch * 8, 1, 32)
    k = proj[:, :, 1].permute(0, 2, 1, 3).contiguous().view(batch * 8, width, 32)
    v = proj[:, :, 2].permute(0, 2, 1, 3).contiguous().view(batch * 8, width, 32)

    divisor = (block.head_dim ** 0.5) * block.temperature
    scores = torch.bmm(q_center, k.transpose(1, 2)).view(batch, 8, 1, width)
    key_bias = torch.log(torch.clamp(weights[:, None, None, :], block.epsilon))
    probs = (scores / divisor + key_bias).softmax(dim=-1)
    context = torch.bmm(probs.view(batch * 8, 1, width), v).reshape(batch, 256)
    return block.output_linear(context)
