"""Fused Triton projection kernels for BF16-resident NC LocalAttention (sm_120).

1. fused_qkv_bias_fwd:
   x_norm_bf16 [T, 256] @ w_qkv_bf16 [768, 256]^T + b_qkv_f32 [768] -> qkv [T, 768] (bf16 or fp32)
   Keeps b_qkv strictly in FP32 before final store (eliminates separate bias pass).

2. fused_attn_out_bias_split_res_fwd:
   context_bf16 [T, 256] @ w_out_bf16 [256, 256]^T + b_out_f32 [256]
     -> rows [0..N-1]: nd_f32 [N, 256]
     -> rows [N..T-1]: edges_next_f32 [E, 256] = edges_f32 + raw_out[N:] + b_out_f32
   Eliminates the [T, 256] FP32 raw_out DRAM round-trip completely while keeping b_out and
   the edges residual stream strictly in FP32.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
QKV_CANDIDATES = [
    (64, 128, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
    (128, 128, 64, 8, 8, 2),
    (128, 64, 32, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (64, 64, 64, 8, 4, 3),
    (256, 128, 32, 8, 8, 2),
]

OUT_CANDIDATES = [
    (64, 128, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
    (128, 128, 64, 8, 8, 2),
    (128, 64, 32, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (64, 64, 64, 8, 4, 3),
    (64, 256, 32, 8, 8, 3),
]

_QKV_CONFIG_CACHE: dict[tuple[int, bool], tuple[int, int, int, int, int, int]] = {}
_OUT_CONFIG_CACHE: dict[int, tuple[int, int, int, int, int, int]] = {}

# Measured sm_120 autotune winners (sm_120 autotuned across 65k/95k/131k):
DEFAULT_QKV_BF16_CFG = (64, 128, 32, 8, 4, 3)
DEFAULT_QKV_F32_CFG = (128, 64, 64, 8, 4, 3)
DEFAULT_QKV_CFG = DEFAULT_QKV_BF16_CFG
DEFAULT_OUT_CFG = (64, 64, 64, 8, 4, 3)


@triton.jit
def _fused_qkv_bias_fwd_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    T,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    OUT_BF16: tl.constexpr,
    EVEN_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(T, BLOCK_M)
    num_pid_n = 768 // BLOCK_N
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < T

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, 256, BLOCK_K):
        k_idx = k + offs_k
        if EVEN_M:
            a = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk)
        else:
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                mask=m_mask[:, None],
                other=0.0,
            )
        b = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_idx[:, None] * stride_wk)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]

    out_val = acc.to(tl.bfloat16) if OUT_BF16 else acc
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    if EVEN_M:
        tl.store(out_ptrs, out_val)
    else:
        tl.store(out_ptrs, out_val, mask=m_mask[:, None])


@triton.jit
def _fused_attn_out_bias_split_res_fwd_kernel(
    ctx_ptr, w_ptr, b_ptr, edges_ptr, nd_ptr, edges_next_ptr,
    n_nodes, T,
    stride_cm, stride_ck,
    stride_wn, stride_wk,
    stride_em, stride_en,
    stride_nm, stride_nn,
    stride_ym, stride_yn,
    EVEN_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(T, BLOCK_M)
    num_pid_n = 256 // BLOCK_N
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    row_start = pid_m * BLOCK_M
    offs_m = row_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < T

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, 256, BLOCK_K):
        k_idx = k + offs_k
        if EVEN_M:
            a = tl.load(ctx_ptr + offs_m[:, None] * stride_cm + k_idx[None, :] * stride_ck)
        else:
            a = tl.load(
                ctx_ptr + offs_m[:, None] * stride_cm + k_idx[None, :] * stride_ck,
                mask=m_mask[:, None],
                other=0.0,
            )
        b = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_idx[:, None] * stride_wk)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]

    # Uniform CTA checks: ~97% of CTAs are pure-edge, ~3% are pure-node, <=1 straddles n_nodes.
    if row_start < n_nodes:
        node_mask = offs_m < n_nodes
        tl.store(
            nd_ptr + offs_m[:, None] * stride_nm + offs_n[None, :] * stride_nn,
            acc,
            mask=node_mask[:, None],
        )
    if (row_start + BLOCK_M > n_nodes) and (T > n_nodes):
        edge_mask = (offs_m >= n_nodes) & m_mask
        e_rows = tl.where(edge_mask, offs_m - n_nodes, 0)
        res = tl.load(
            edges_ptr + e_rows[:, None] * stride_em + offs_n[None, :] * stride_en,
            mask=edge_mask[:, None],
            other=0.0,
        )
        tl.store(
            edges_next_ptr + e_rows[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc + res,
            mask=edge_mask[:, None],
        )


def _bucket_t(T: int) -> int:
    if T <= 4096:
        return 4096
    if T <= 75000:
        return 65536
    if T <= 110000:
        return 95744
    return 131072


def _launch_qkv(x_bf16, w_bf16, b_f32, out, out_bf16: bool, cfg):
    BM, BN, BK, GM, nw, ns = cfg
    T = x_bf16.shape[0]
    grid = (triton.cdiv(T, BM) * (768 // BN),)
    _fused_qkv_bias_fwd_kernel[grid](
        x_bf16, w_bf16, b_f32, out,
        T,
        x_bf16.stride(0), x_bf16.stride(1),
        w_bf16.stride(0), w_bf16.stride(1),
        out.stride(0), out.stride(1),
        OUT_BF16=out_bf16,
        EVEN_M=(T % BM == 0),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM,
        num_warps=nw, num_stages=ns,
    )


def _launch_out(ctx_bf16, w_bf16, b_f32, edges_f32, nd, edges_next, n_nodes: int, cfg):
    BM, BN, BK, GM, nw, ns = cfg
    T = ctx_bf16.shape[0]
    grid = (triton.cdiv(T, BM) * (256 // BN),)
    _fused_attn_out_bias_split_res_fwd_kernel[grid](
        ctx_bf16, w_bf16, b_f32, edges_f32, nd, edges_next,
        n_nodes, T,
        ctx_bf16.stride(0), ctx_bf16.stride(1),
        w_bf16.stride(0), w_bf16.stride(1),
        edges_f32.stride(0), edges_f32.stride(1),
        nd.stride(0), nd.stride(1),
        edges_next.stride(0), edges_next.stride(1),
        EVEN_M=(T % BM == 0),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM,
        num_warps=nw, num_stages=ns,
    )


def autotune_projections(T: int, n_nodes: int, device: torch.device) -> dict:
    """Benchmark all QKV (bf16 & fp32 out) and attn_out candidates and cache winners."""
    bkey = _bucket_t(T)
    n_edges = T - n_nodes
    x = torch.randn((T, 256), device=device, dtype=torch.bfloat16)
    wq = torch.randn((768, 256), device=device, dtype=torch.bfloat16)
    bq = torch.randn((768,), device=device, dtype=torch.float32)
    wo = torch.randn((256, 256), device=device, dtype=torch.bfloat16)
    bo = torch.randn((256,), device=device, dtype=torch.float32)
    edges = torch.randn((n_edges, 256), device=device, dtype=torch.float32)

    winners = {}
    for out_bf16 in (True, False):
        out = torch.empty((T, 768), device=device, dtype=torch.bfloat16 if out_bf16 else torch.float32)
        best_ms, best_cfg = 1e9, DEFAULT_QKV_CFG
        for cfg in QKV_CANDIDATES:
            try:
                _launch_qkv(x, wq, bq, out, out_bf16, cfg)
                torch.cuda.synchronize(device)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(8):
                    _launch_qkv(x, wq, bq, out, out_bf16, cfg)
                e.record()
                torch.cuda.synchronize(device)
                ms = s.elapsed_time(e) / 8.0
                if ms < best_ms:
                    best_ms, best_cfg = ms, cfg
            except Exception:
                continue
        _QKV_CONFIG_CACHE[(bkey, out_bf16)] = best_cfg
        winners[f"qkv_{'bf16' if out_bf16 else 'f32'}"] = {"cfg": list(best_cfg), "ms": round(best_ms, 4)}

    nd = torch.empty((n_nodes, 256), device=device, dtype=torch.float32)
    edges_next = torch.empty((n_edges, 256), device=device, dtype=torch.float32)
    best_ms, best_cfg = 1e9, DEFAULT_OUT_CFG
    for cfg in OUT_CANDIDATES:
        try:
            _launch_out(x, wo, bo, edges, nd, edges_next, n_nodes, cfg)
            torch.cuda.synchronize(device)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(8):
                _launch_out(x, wo, bo, edges, nd, edges_next, n_nodes, cfg)
            e.record()
            torch.cuda.synchronize(device)
            ms = s.elapsed_time(e) / 8.0
            if ms < best_ms:
                best_ms, best_cfg = ms, cfg
        except Exception:
            continue
    _OUT_CONFIG_CACHE[bkey] = best_cfg
    winners["attn_out_fused_res"] = {"cfg": list(best_cfg), "ms": round(best_ms, 4)}
    return winners


def fused_qkv_bias_fwd(
    x_norm_bf16: torch.Tensor,
    w_qkv_bf16: torch.Tensor,
    b_qkv_f32: torch.Tensor,
    *,
    out_bf16: bool = True,
) -> torch.Tensor:
    T = x_norm_bf16.shape[0]
    out = torch.empty((T, 768), device=x_norm_bf16.device, dtype=torch.bfloat16 if out_bf16 else torch.float32)
    if T == 0:
        return out
    default_cfg = DEFAULT_QKV_BF16_CFG if out_bf16 else DEFAULT_QKV_F32_CFG
    cfg = _QKV_CONFIG_CACHE.get((_bucket_t(T), out_bf16), default_cfg)
    _launch_qkv(x_norm_bf16, w_qkv_bf16, b_qkv_f32, out, out_bf16, cfg)
    return out


def fused_attn_out_bias_split_res_fwd(
    context_bf16: torch.Tensor,
    w_out_bf16: torch.Tensor,
    b_out_f32: torch.Tensor,
    edges_f32: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = context_bf16.shape[0]
    n_edges = edges_f32.shape[0]
    nd = torch.empty((n_nodes, 256), device=context_bf16.device, dtype=torch.float32)
    edges_next = torch.empty((n_edges, 256), device=context_bf16.device, dtype=torch.float32)
    if T == 0:
        return nd, edges_next
    cfg = _OUT_CONFIG_CACHE.get(_bucket_t(T), DEFAULT_OUT_CFG)
    _launch_out(context_bf16, w_out_bf16, b_out_f32, edges_f32, nd, edges_next, n_nodes, cfg)
    return nd, edges_next
