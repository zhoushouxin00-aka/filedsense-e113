"""Strict-FP32 SM120 unpadded double-backward (F + B1 + B2) LocalAttention for E113 C stage."""

from __future__ import annotations

import os
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.modules import module as module_hooks

_FP32_EPS = float(torch.finfo(torch.float32).eps)
_LOADED = False
_MK2_MODES = {"none": 0, "tier1": 1, "tier2": 2, "tier2_bf16": 2, "flashffn": 3}
_LIB_PATH = (
    Path(__file__).resolve().parents[5]
    / "other-optimization"
    / "captures"
    / "c-unpadded-attention-sm120.so"
)


def _sync_c_mk2_mode() -> None:
    if hasattr(torch.ops.e113_unpadded_c, "set_megakernel2_mode"):
        mk2_str = os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower() or "none"
        if mk2_str not in _MK2_MODES:
            raise ValueError(f"Unsupported E113_MEGAKERNEL2_MODE={mk2_str!r}")
        torch.ops.e113_unpadded_c.set_megakernel2_mode(_MK2_MODES[mk2_str])


def ensure_c_unpadded_loaded() -> bool:
    global _LOADED
    if _LOADED:
        return True
    if hasattr(torch.ops.e113_unpadded_c, "c_attn_fwd"):
        _sync_c_mk2_mode()
        _LOADED = True
        return True
    if _LIB_PATH.is_file():
        torch.ops.load_library(str(_LIB_PATH))
        _sync_c_mk2_mode()
        _LOADED = True
        return True
    return False


def _aligned_fp32_2d(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.float32
        and t.ndim == 2
        and t.is_contiguous()
        and (t.size(1) & 3) == 0
        and (t.data_ptr() & 15) == 0
    )


def _aligned_fp32_weight_2d(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.float32
        and t.ndim == 2
        and t.stride(1) == 1
        and t.stride(0) >= t.size(1)
        and (t.stride(0) & 3) == 0
        and (t.size(0) & 3) == 0
        and (t.size(1) & 3) == 0
        and (t.data_ptr() & 15) == 0
    )


def _aligned_fp32_1d(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.float32
        and t.ndim == 1
        and t.is_contiguous()
        and (t.numel() & 3) == 0
        and (t.data_ptr() & 15) == 0
    )


def c_linear_weight_bias(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 2
        and x.size(0) > 0
        and _aligned_fp32_weight_2d(w)
        and (b is None or _aligned_fp32_1d(b))
    ):
        return torch.ops.e113_unpadded_c.c_linear_autograd(x, w, b)
    return F.linear(x, w, b)


def c_linear_exact(x: torch.Tensor, linear: torch.nn.Linear) -> torch.Tensor:
    if getattr(linear, "_e113_strict_fp32_linear", False):
        return linear(x)
    return c_linear_weight_bias(x, linear.weight, linear.bias)


def c_linear_from_skip(
    x: torch.Tensor, linear: torch.nn.Linear
) -> tuple[torch.Tensor, torch.Tensor]:
    w = linear.weight
    b = linear.bias
    if (
        b is not None
        and x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 2
        and x.size(0) > 0
        and _aligned_fp32_2d(w)
        and _aligned_fp32_1d(b)
    ):
        return torch.ops.e113_unpadded_c.c_linear_skip_autograd(x, w, b)
    return F.linear(x, w, b), x


def c_linear_bias_residual(
    x: torch.Tensor, linear: torch.nn.Linear, skip: torch.Tensor
) -> torch.Tensor:
    w = linear.weight
    b = linear.bias
    if (
        b is not None
        and x.is_cuda
        and skip.is_cuda
        and x.dtype == torch.float32
        and skip.dtype == torch.float32
        and x.ndim == 2
        and skip.ndim == 2
        and x.size(0) == skip.size(0)
        and x.size(0) > 0
        and w.size(0) == skip.size(1)
        and _aligned_fp32_2d(w)
        and _aligned_fp32_1d(b)
    ):
        return torch.ops.e113_unpadded_c.c_linear_bias_residual_autograd(x, w, b, skip)
    return skip + F.linear(x, w, b)


def c_linear_split_edge_residual(
    context: torch.Tensor,
    linear: torch.nn.Linear,
    edges: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = linear.weight
    b = linear.bias
    if (
        b is not None
        and context.is_cuda
        and edges.is_cuda
        and context.dtype == torch.float32
        and edges.dtype == torch.float32
        and context.ndim == 2
        and edges.ndim == 2
        and context.size(0) == n_nodes + edges.size(0)
        and context.size(0) > 0
        and w.shape == (256, 256)
        and _aligned_fp32_2d(w)
        and _aligned_fp32_1d(b)
    ):
        return torch.ops.e113_unpadded_c.c_linear_split_edge_residual_autograd(
            context, w, b, edges, n_nodes
        )
    out = F.linear(context, w, b)
    n_edges = edges.size(0)
    return out.narrow(0, 0, n_nodes), edges + out.narrow(0, n_nodes, n_edges)


def _no_hooks(module: torch.nn.Module) -> bool:
    for sub in module.modules():
        if (
            sub._forward_pre_hooks
            or sub._forward_hooks
            or sub._backward_pre_hooks
            or sub._backward_hooks
        ):
            return False
    return not any(
        getattr(module_hooks, h)
        for h in (
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
        )
    )


def run_unpadded_c_local_attention(
    local_attention: torch.nn.Module,
    nodes: torch.Tensor,
    edges: torch.Tensor,
    csr_meta,
    *,
    center_only: bool = False,
):
    """Execute one full or 1Q terminal unpadded double-backward LocalAttention layer in strict FP32."""
    block = local_attention.attention
    if (
        not local_attention.training
        or not torch.is_grad_enabled()
        or local_attention.recipe != "pet"
        or block.num_heads != 8
        or block.head_dim != 32
        or block.temperature != 1.0
        or not nodes.is_cuda
        or edges.device != nodes.device
        or nodes.dtype != torch.float32
        or edges.dtype != torch.float32
        or nodes.shape != (csr_meta.n_nodes, 1024)
        or edges.shape != (csr_meta.n_edges, 256)
        or torch.is_autocast_enabled("cuda")
        or (
            torch.get_float32_matmul_precision() not in ("high", "highest")
            if torch.backends.cuda.matmul.allow_tf32
            else torch.get_float32_matmul_precision() != "highest"
        )
        or not _no_hooks(local_attention)
        or not ensure_c_unpadded_loaded()
    ):
        return None

    nodes_c = nodes.contiguous()
    edges_c = edges.contiguous()
    eps = _FP32_EPS if local_attention.norm.eps is None else float(local_attention.norm.eps)

    if (
        not center_only
        and torch.backends.cuda.matmul.allow_tf32
        and hasattr(torch.ops.e113_unpadded_c, "get_megakernel2_mode")
        and torch.ops.e113_unpadded_c.get_megakernel2_mode() == 1
        and hasattr(torch.ops.e113_unpadded_c, "c_local_attention_tier1_autograd")
        and not any(
            getattr(m, "_e113_strict_fp32_linear", False)
            for m in (
                local_attention.contraction,
                block.input_linear,
                block.output_linear,
                local_attention.expansion,
            )
        )
        and local_attention.contraction.bias is not None
        and block.output_linear.bias is not None
        and local_attention.expansion.bias is not None
        and (nodes_c.data_ptr() & 15) == 0
        and (edges_c.data_ptr() & 15) == 0
        and _aligned_fp32_2d(local_attention.contraction.weight)
        and _aligned_fp32_1d(local_attention.contraction.bias)
        and _aligned_fp32_1d(local_attention.norm.weight)
        and _aligned_fp32_weight_2d(block.input_linear.weight)
        and (block.input_linear.bias is None or _aligned_fp32_1d(block.input_linear.bias))
        and block.output_linear.weight.shape == (256, 256)
        and _aligned_fp32_2d(block.output_linear.weight)
        and _aligned_fp32_1d(block.output_linear.bias)
        and local_attention.expansion.weight.shape == (1024, 256)
        and _aligned_fp32_2d(local_attention.expansion.weight)
        and _aligned_fp32_1d(local_attention.expansion.bias)
    ):
        return torch.ops.e113_unpadded_c.c_local_attention_tier1_autograd(
            nodes_c,
            edges_c,
            csr_meta.log_cutoff,
            local_attention.contraction.weight,
            local_attention.contraction.bias,
            local_attention.norm.weight,
            block.input_linear.weight,
            block.input_linear.bias,
            block.output_linear.weight,
            block.output_linear.bias,
            local_attention.expansion.weight,
            local_attention.expansion.bias,
            csr_meta.row_ptr,
            csr_meta.csr_edges,
            csr_meta.center_order,
            csr_meta.n_nodes,
            csr_meta.n_edges,
            csr_meta.n_gt128,
            csr_meta.n_gt64,
            csr_meta.n_gt32,
            csr_meta.max_len,
            csr_meta.max_len_gt64,
            eps,
        )

    nodes_256, nodes_link = c_linear_from_skip(nodes_c, local_attention.contraction)
    nodes_256 = nodes_256.contiguous()

    use_tier1 = (
        torch.backends.cuda.matmul.allow_tf32
        and hasattr(torch.ops.e113_unpadded_c, "get_megakernel2_mode")
        and torch.ops.e113_unpadded_c.get_megakernel2_mode() == 1
        and hasattr(torch.ops.e113_unpadded_c, "c_rms_inv_join_autograd")
        and not getattr(block.input_linear, "_e113_strict_fp32_linear", False)
        and (nodes_256.data_ptr() & 15) == 0
        and (edges_c.data_ptr() & 15) == 0
        and _aligned_fp32_1d(local_attention.norm.weight)
        and _aligned_fp32_weight_2d(block.input_linear.weight)
        and (block.input_linear.bias is None or _aligned_fp32_1d(block.input_linear.bias))
    )

    if use_tier1:
        if center_only:
            normed_token, inv_rms_det, edges_link = torch.ops.e113_unpadded_c.c_rms_inv_join_autograd(
                nodes_256, edges_c, local_attention.norm.weight, eps
            )
            q_nodes, kv_all = torch.ops.e113_unpadded_c.c_qkv_1q_rms_join_tier1_autograd(
                normed_token,
                nodes_256.detach(),
                edges_c.detach(),
                inv_rms_det,
                local_attention.norm.weight.detach(),
                block.input_linear.weight,
                block.input_linear.bias,
            )
            context_nodes = torch.ops.e113_unpadded_c.c_attn_1q_autograd(
                q_nodes,
                kv_all,
                csr_meta.log_cutoff,
                csr_meta.row_ptr,
                csr_meta.csr_edges,
                csr_meta.center_order,
                csr_meta.n_edges,
            )
            nd = c_linear_exact(context_nodes, block.output_linear)
            return c_linear_bias_residual(nd, local_attention.expansion, nodes_link), edges

        if hasattr(torch.ops.e113_unpadded_c, "c_qkv_rms_join_full_tier1_autograd"):
            qkv, edges_link, attn_slot = torch.ops.e113_unpadded_c.c_qkv_rms_join_full_tier1_autograd(
                nodes_256,
                edges_c,
                local_attention.norm.weight,
                block.input_linear.weight,
                block.input_linear.bias,
                eps,
            )
            context = torch.ops.e113_unpadded_c.c_attn_full_tier1_autograd(
                qkv,
                csr_meta.log_cutoff,
                csr_meta.row_ptr,
                csr_meta.csr_edges,
                csr_meta.center_order,
                csr_meta.n_nodes,
                csr_meta.n_edges,
                csr_meta.n_gt128,
                csr_meta.n_gt64,
                csr_meta.n_gt32,
                csr_meta.max_len,
                csr_meta.max_len_gt64,
                attn_slot,
            )
            nd, edges_next = c_linear_split_edge_residual(
                context, block.output_linear, edges_link, csr_meta.n_nodes
            )
            return c_linear_bias_residual(nd, local_attention.expansion, nodes_link), edges_next

        normed_token, inv_rms_det, edges_link = torch.ops.e113_unpadded_c.c_rms_inv_join_autograd(
            nodes_256, edges_c, local_attention.norm.weight, eps
        )
        qkv = torch.ops.e113_unpadded_c.c_qkv_rms_join_tier1_autograd(
            normed_token,
            nodes_256.detach(),
            edges_c.detach(),
            inv_rms_det,
            local_attention.norm.weight.detach(),
            block.input_linear.weight,
            block.input_linear.bias,
        )
    else:
        x_norm, edges_link = torch.ops.e113_unpadded_c.c_rms_join_autograd(
            nodes_256, edges_c, local_attention.norm.weight, eps
        )

        if center_only:
            n_nodes = csr_meta.n_nodes
            w_qkv = block.input_linear.weight
            b_qkv = block.input_linear.bias
            q_nodes = c_linear_weight_bias(
                x_norm.narrow(0, 0, n_nodes),
                w_qkv.narrow(0, 0, 256),
                None if b_qkv is None else b_qkv.narrow(0, 0, 256),
            ).contiguous()
            kv_all = c_linear_weight_bias(
                x_norm,
                w_qkv.narrow(0, 256, 512),
                None if b_qkv is None else b_qkv.narrow(0, 256, 512),
            ).contiguous()
            context_nodes = torch.ops.e113_unpadded_c.c_attn_1q_autograd(
                q_nodes,
                kv_all,
                csr_meta.log_cutoff,
                csr_meta.row_ptr,
                csr_meta.csr_edges,
                csr_meta.center_order,
                csr_meta.n_edges,
            )
            nd = c_linear_exact(context_nodes, block.output_linear)
            return c_linear_bias_residual(nd, local_attention.expansion, nodes_link), edges

        qkv = c_linear_exact(x_norm, block.input_linear).contiguous()
    context = torch.ops.e113_unpadded_c.c_attn_full_autograd(
        qkv,
        csr_meta.log_cutoff,
        csr_meta.row_ptr,
        csr_meta.csr_edges,
        csr_meta.center_order,
        csr_meta.quad_ptr,
        csr_meta.n_nodes,
        csr_meta.n_edges,
        csr_meta.n_gt128,
        csr_meta.n_gt64,
        csr_meta.n_gt32,
        csr_meta.max_len,
        csr_meta.max_len_gt64,
        csr_meta.quad_total,
    )
    nd, edges_next = c_linear_split_edge_residual(
        context, block.output_linear, edges_link, csr_meta.n_nodes
    )
    return c_linear_bias_residual(nd, local_attention.expansion, nodes_link), edges_next
