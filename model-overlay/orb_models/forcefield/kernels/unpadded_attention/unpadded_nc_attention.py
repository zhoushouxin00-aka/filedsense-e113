"""Strict-FP32 SM120 unpadded LocalAttention macro-operator for E113 NC stage."""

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
    / "nc-unpadded-attention-sm120.so"
)


def _sync_nc_mk2_mode() -> None:
    if hasattr(torch.ops.e113_unpadded_nc, "set_megakernel2_mode"):
        mk2_str = os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower() or "none"
        if mk2_str not in _MK2_MODES:
            raise ValueError(f"Unsupported E113_MEGAKERNEL2_MODE={mk2_str!r}")
        mode = _MK2_MODES[mk2_str]
        torch.ops.e113_unpadded_nc.set_megakernel2_mode(mode)


def ensure_nc_unpadded_loaded() -> bool:
    global _LOADED
    if _LOADED:
        return True
    if hasattr(torch.ops.e113_unpadded_nc, "attn_fwd"):
        _sync_nc_mk2_mode()
        _LOADED = True
        return True
    if _LIB_PATH.is_file():
        torch.ops.load_library(str(_LIB_PATH))
        _sync_nc_mk2_mode()
        _LOADED = True
        return True
    return False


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


def run_unpadded_nc_local_attention(
    local_attention: torch.nn.Module,
    nodes: torch.Tensor,
    edges: torch.Tensor,
    csr_meta,
    *,
    center_only: bool = False,
):
    """Execute one full or 1Q terminal unpadded LocalAttention layer in strict IEEE FP32."""
    block = local_attention.attention
    if (
        not local_attention.training
        or not torch.is_grad_enabled()
        or local_attention.recipe != "pet"
        or not local_attention.broadcast_bias
        or block.num_heads != 8
        or block.head_dim != 32
        or block.temperature != 1.0
        or csr_meta.log_cutoff.requires_grad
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
        or not ensure_nc_unpadded_loaded()
    ):
        return None

    nodes_c = nodes.contiguous()
    edges_c = edges.contiguous()
    eps = _FP32_EPS if local_attention.norm.eps is None else float(local_attention.norm.eps)

    if center_only:
        nodes_next = torch.ops.e113_unpadded_nc.nc_local_attention_1q_autograd(
            nodes_c,
            edges_c,
            local_attention.contraction.weight,
            local_attention.contraction.bias,
            local_attention.norm.weight,
            block.input_linear.weight,
            block.input_linear.bias,
            block.output_linear.weight,
            block.output_linear.bias,
            local_attention.expansion.weight,
            local_attention.expansion.bias,
            csr_meta.log_cutoff,
            csr_meta.row_ptr,
            csr_meta.csr_edges,
            csr_meta.center_order,
            eps,
        )
        return nodes_next, edges

    return torch.ops.e113_unpadded_nc.nc_local_attention_full_autograd(
        nodes_c,
        edges_c,
        local_attention.contraction.weight,
        local_attention.contraction.bias,
        local_attention.norm.weight,
        block.input_linear.weight,
        block.input_linear.bias,
        block.output_linear.weight,
        block.output_linear.bias,
        local_attention.expansion.weight,
        local_attention.expansion.bias,
        csr_meta.log_cutoff,
        csr_meta.row_ptr,
        csr_meta.csr_edges,
        csr_meta.center_order,
        eps,
        csr_meta.n_gt128,
        csr_meta.n_gt64,
        csr_meta.n_gt32,
        csr_meta.max_len,
        csr_meta.max_len_gt64,
    )


def _dense_aligned16(t: torch.Tensor, device: torch.device) -> bool:
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.device == device
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.is_conj()
        and not t.is_neg()
        and not t._is_zerotensor()
        and (t.data_ptr() & 15) == 0
    )


def _run_nc_ffn_branch_tf32(ffn_module: torch.nn.Module, x: torch.Tensor, *, is_edge: bool):
    if not torch.backends.cuda.matmul.allow_tf32:
        return None
    width = 256 if is_edge else 1024
    hidden = 512 if is_edge else 2048
    norm_mod = ffn_module.edge_norm if is_edge else ffn_module.node_norm
    branch = ffn_module.edge if is_edge else ffn_module.node
    if (
        not ffn_module.training
        or not torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.get_float32_matmul_precision() not in ("high", "highest")
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[1] != width
        or x.shape[0] < 1
        or not _dense_aligned16(x, x.device)
        or type(norm_mod) is not torch.nn.RMSNorm
        or tuple(norm_mod.normalized_shape) != (width,)
        or norm_mod.weight is None
        or not _dense_aligned16(norm_mod.weight, x.device)
        or not getattr(branch, "is_swiglu", False)
        or getattr(branch, "standard_swiglu", True)
        or type(branch.w_in) is not torch.nn.Linear
        or type(branch.w_out) is not torch.nn.Linear
        or branch.w_in.bias is None
        or branch.w_out.bias is None
        or branch.w_in.weight.shape != (2 * hidden, width)
        or branch.w_in.bias.shape != (2 * hidden,)
        or branch.w_out.weight.shape != (width, hidden)
        or branch.w_out.bias.shape != (width,)
        or not all(
            _dense_aligned16(p, x.device)
            for p in (branch.w_in.weight, branch.w_in.bias, branch.w_out.weight, branch.w_out.bias)
        )
        or not _no_hooks(norm_mod)
        or not _no_hooks(branch)
        or not ensure_nc_unpadded_loaded()
    ):
        return None
    eps = _FP32_EPS if norm_mod.eps is None else float(norm_mod.eps)
    return torch.ops.e113_unpadded_nc.nc_ffn_branch_tf32_autograd(
        x,
        norm_mod.weight,
        branch.w_in.weight,
        branch.w_in.bias,
        branch.w_out.weight,
        branch.w_out.bias,
        eps,
    )


def make_nc_ffn_edge_override(prev_edge_override):
    def _override(fallback_fn, ffn_module, edges):
        res = _run_nc_ffn_branch_tf32(ffn_module, edges, is_edge=True)
        if res is not None:
            return res
        if prev_edge_override is not None:
            return prev_edge_override(fallback_fn, ffn_module, edges)
        return fallback_fn(ffn_module, edges)

    return _override


def nc_ffn_node_tf32_override(fallback_fn, ffn_module, nodes):
    res = _run_nc_ffn_branch_tf32(ffn_module, nodes, is_edge=False)
    if res is not None:
        return res
    return fallback_fn(ffn_module, nodes)


def nc_pointwise_ffn_pair_tf32_override(ffn_module: torch.nn.Module, nodes: torch.Tensor, edges: torch.Tensor):
    if (
        not torch.backends.cuda.matmul.allow_tf32
        or not ffn_module.training
        or not torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.get_float32_matmul_precision() not in ("high", "highest")
        or type(nodes) is not torch.Tensor
        or type(edges) is not torch.Tensor
        or not nodes.is_cuda
        or edges.device != nodes.device
        or nodes.ndim != 2
        or edges.ndim != 2
        or nodes.shape[1] != 1024
        or edges.shape[1] != 256
        or nodes.shape[0] < 1
        or edges.shape[0] < 1
        or not ensure_nc_unpadded_loaded()
        or torch.ops.e113_unpadded_nc.get_megakernel2_mode() != 1
    ):
        return None
    dev = nodes.device
    if not (_dense_aligned16(nodes, dev) and _dense_aligned16(edges, dev)):
        return None
    n_norm, e_norm = ffn_module.node_norm, ffn_module.edge_norm
    n_br, e_br = ffn_module.node, ffn_module.edge
    if (
        type(n_norm) is not torch.nn.RMSNorm
        or type(e_norm) is not torch.nn.RMSNorm
        or tuple(n_norm.normalized_shape) != (1024,)
        or tuple(e_norm.normalized_shape) != (256,)
        or n_norm.weight is None
        or e_norm.weight is None
        or not getattr(n_br, "is_swiglu", False)
        or not getattr(e_br, "is_swiglu", False)
        or getattr(n_br, "standard_swiglu", True)
        or getattr(e_br, "standard_swiglu", True)
        or type(n_br.w_in) is not torch.nn.Linear
        or type(n_br.w_out) is not torch.nn.Linear
        or type(e_br.w_in) is not torch.nn.Linear
        or type(e_br.w_out) is not torch.nn.Linear
        or n_br.w_in.bias is None
        or n_br.w_out.bias is None
        or e_br.w_in.bias is None
        or e_br.w_out.bias is None
        or n_br.w_in.weight.shape != (4096, 1024)
        or n_br.w_out.weight.shape != (1024, 2048)
        or e_br.w_in.weight.shape != (1024, 256)
        or e_br.w_out.weight.shape != (256, 512)
        or not all(
            _dense_aligned16(p, dev)
            for p in (
                n_norm.weight, n_br.w_in.weight, n_br.w_in.bias, n_br.w_out.weight, n_br.w_out.bias,
                e_norm.weight, e_br.w_in.weight, e_br.w_in.bias, e_br.w_out.weight, e_br.w_out.bias,
            )
        )
        or not _no_hooks(n_norm)
        or not _no_hooks(e_norm)
        or not _no_hooks(n_br)
        or not _no_hooks(e_br)
    ):
        return None
    node_eps = _FP32_EPS if n_norm.eps is None else float(n_norm.eps)
    edge_eps = _FP32_EPS if e_norm.eps is None else float(e_norm.eps)
    return torch.ops.e113_unpadded_nc.nc_pointwise_ffn_dual_stream_autograd(
        nodes,
        edges,
        n_norm.weight,
        n_br.w_in.weight,
        n_br.w_in.bias,
        n_br.w_out.weight,
        n_br.w_out.bias,
        e_norm.weight,
        e_br.w_in.weight,
        e_br.w_in.bias,
        e_br.w_out.weight,
        e_br.w_out.bias,
        node_eps,
        edge_eps,
    )


def nc_reverse_fusion_full_mk2(
    reverse_fusion: torch.nn.Module,
    baseline: torch.Tensor,
    edges: torch.Tensor,
    reverse: torch.Tensor,
    valid: torch.Tensor,
    cutoff: torch.Tensor,
    *,
    verified: bool = False,
) -> torch.Tensor | None:
    # For Pure-TF32 Tier 1 (mk2 == 1), paired_reverse + NCReverseMLPTF32Node avoids
    # ephemeral hidden re-materialization in backward and is ~4.2 ms/step faster end-to-end.
    return None
    norm = reverse_fusion.norm
    mlp = reverse_fusion.mlp
    if (
        type(norm) is not torch.nn.LayerNorm
        or tuple(norm.normalized_shape) != (512,)
        or not norm.elementwise_affine
        or norm.weight is None
        or norm.bias is None
        or type(mlp) is not torch.nn.Sequential
        or len(mlp) != 3
        or type(mlp[0]) is not torch.nn.Linear
        or type(mlp[1]) is not torch.nn.SiLU
        or mlp[1].inplace
        or type(mlp[2]) is not torch.nn.Linear
        or any(getattr(m, "_e113_strict_fp32_linear", False) for m in (mlp[0], mlp[2]))
        or mlp[0].bias is None
        or mlp[2].bias is None
        or (mlp[0].out_features, mlp[0].in_features) != (512, 512)
        or (mlp[2].out_features, mlp[2].in_features) != (256, 512)
        or not _no_hooks(reverse_fusion)
    ):
        return None
    dev = edges.device
    if (
        not edges.is_cuda
        or edges.ndim != 2
        or edges.shape[1] != 256
        or not (0 < edges.shape[0] < 2**31 - 1024)
        or baseline.shape != edges.shape
        or type(cutoff) is not torch.Tensor
        or cutoff.device != dev
        or cutoff.dtype != torch.float32
        or not cutoff.is_contiguous()
        or cutoff.shape != (edges.shape[0],)
        or type(reverse) is not torch.Tensor
        or reverse.device != dev
        or reverse.dtype != torch.int64
        or not reverse.is_contiguous()
        or reverse.shape != (edges.shape[0],)
        or type(valid) is not torch.Tensor
        or valid.device != dev
        or valid.dtype != torch.bool
        or not valid.is_contiguous()
        or valid.shape != (edges.shape[0],)
        or not all(
            _dense_aligned16(t, dev)
            for t in (
                edges,
                baseline,
                norm.weight,
                norm.bias,
                mlp[0].weight,
                mlp[0].bias,
                mlp[2].weight,
                mlp[2].bias,
            )
        )
    ):
        return None
    from ..shape_routes import record

    record(
        "nc_reverse_pair",
        "F",
        "custom_kernel",
        "nc_reverse_fusion_full_tf32",
        (edges, baseline, cutoff, reverse, valid),
    )
    return torch.ops.e113_unpadded_nc.nc_reverse_fusion_full_tf32_autograd(
        edges,
        baseline,
        cutoff,
        reverse,
        valid,
        norm.weight,
        norm.bias,
        mlp[0].weight,
        mlp[0].bias,
        mlp[2].weight,
        mlp[2].bias,
        float(norm.eps),
    )
