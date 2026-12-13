"""SM120 strict-FP32 CUDA C++ V4 register-tiled double-backward attention (all widths 32 <= W <= 160)."""

from pathlib import Path
import torch

_LOADED = False
_LIB_PATH = (
    Path(__file__).resolve().parents[5]
    / "other-optimization"
    / "captures"
    / "c-attention-exact-sm120.so"
)


def ensure_c_attention_loaded() -> bool:
    global _LOADED
    if _LOADED:
        return True
    if hasattr(torch.ops.e113_c_attention_exact, "forward"):
        _LOADED = True
        return True
    if _LIB_PATH.is_file():
        torch.ops.load_library(str(_LIB_PATH))
        _LOADED = True
        return True
    return False


def _pytorch_reference(qkv: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    logits = (q @ k.transpose(-2, -1)) / (32.0 ** 0.5) + key_bias[:, None, None, :]
    probs = logits.softmax(dim=-1)
    return (probs @ v).transpose(1, 2).contiguous()


class _CAttentionFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, qkv: torch.Tensor, key_bias: torch.Tensor, P: torch.Tensor):
        ctx.set_materialize_grads(False)
        grad_c = grad_out.contiguous()
        dqkv, d_key_bias, dP, dS = torch.ops.e113_c_attention_exact.b1(
            grad_c, qkv, P, True
        )
        ctx.save_for_backward(qkv, key_bias, grad_c, P, dP, dS)
        return dqkv, d_key_bias

    @staticmethod
    def backward(ctx, u_qkv, u_key_bias):
        if u_qkv is None and u_key_bias is None:
            return None, None, None, None
        qkv, key_bias, grad_c, P, dP, dS = ctx.saved_tensors
        if torch.is_grad_enabled():
            with torch.enable_grad():
                qkv_leaf = qkv.detach().requires_grad_(True)
                kb_leaf = key_bias.detach().requires_grad_(True)
                g_leaf = grad_c.detach().requires_grad_(True)
                y = _pytorch_reference(qkv_leaf, kb_leaf)
                b1_qkv, b1_kb = torch.autograd.grad(y, (qkv_leaf, kb_leaf), g_leaf, create_graph=True)
                u_q = torch.zeros_like(qkv_leaf) if u_qkv is None else u_qkv
                u_b = torch.zeros_like(kb_leaf) if u_key_bias is None else u_key_bias
                g_g, g_qkv, g_kb = torch.autograd.grad(
                    (b1_qkv, b1_kb), (g_leaf, qkv_leaf, kb_leaf), (u_q, u_b), create_graph=True
                )
                return g_g, g_qkv, g_kb, None

        u_qkv_c = torch.zeros_like(qkv) if u_qkv is None else u_qkv.contiguous()
        u_kb_c = None if u_key_bias is None else u_key_bias.contiguous()
        grad_qkv, grad_kb, grad_g = torch.ops.e113_c_attention_exact.b2(
            qkv, grad_c, P, dP, dS, u_qkv_c, u_kb_c
        )
        return (
            grad_g if ctx.needs_input_grad[0] else None,
            grad_qkv if ctx.needs_input_grad[1] else None,
            grad_kb if ctx.needs_input_grad[2] else None,
            None,
        )


class _CAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, key_bias: torch.Tensor):
        ctx.set_materialize_grads(False)
        out, P = torch.ops.e113_c_attention_exact.forward(qkv, key_bias)
        ctx.save_for_backward(qkv, key_bias, P)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None
        qkv, key_bias, P = ctx.saved_tensors
        if not torch.is_grad_enabled():
            dqkv, d_key_bias, _, _ = torch.ops.e113_c_attention_exact.b1(
                grad_out.contiguous(), qkv, P, False
            )
            return (
                dqkv if ctx.needs_input_grad[0] else None,
                d_key_bias if ctx.needs_input_grad[1] else None,
            )
        dqkv, d_key_bias = _CAttentionFirst.apply(grad_out, qkv, key_bias, P)
        return (
            dqkv if ctx.needs_input_grad[0] else None,
            d_key_bias if ctx.needs_input_grad[1] else None,
        )


def run_c_dense_attention_block(local_attention, tokens: torch.Tensor, weights: torch.Tensor):
    """Execute norm -> input_linear -> fused SM120 C++ attention -> output_linear on [B, W, 256]."""
    batch, width, _ = tokens.shape
    block = local_attention.attention
    if (not (1 <= width <= 160) or not tokens.is_cuda or tokens.dtype != torch.float32
            or weights.dtype != torch.float32 or not tokens.is_contiguous() or not weights.is_contiguous()
            or block.num_heads != 8 or block.head_dim != 32 or block.temperature != 1.0
            or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32
            or not ensure_c_attention_loaded()):
        return None
    x_norm = local_attention.norm(tokens)
    qkv = block.input_linear(x_norm).view(batch, width, 3, 8, 32)
    key_bias = torch.log(torch.clamp(weights, block.epsilon))
    context = _CAttention.apply(qkv, key_bias).view(batch, width, 256)
    return block.output_linear(context)
