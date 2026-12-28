"""Fused Triton BF16 w_out + FP32 bias + FP32 residual kernel for NC edge-FFN (sm_120).

Replaces the slow cuBLASLt CUBLASLT_EPILOGUE_BIAS + beta=1.0 path (which fell back to a
separate cublasLt::epilogue::impl::globalKernel pass costing 7.2 ms/step in profiling).

Math (identical numeric contract):
  H_bf16 [E, 512] @ W2_bf16 [256, 512]^T  (BF16 tensor cores, FP32 accumulation)
  + b2_f32 [256] + X_f32 [E, 256] -> Y_f32 [E, 256]

DRAM traffic per row: read H_bf16 (1024 B) + read X_f32 (1024 B) + write Y_f32 (1024 B) = 3072 B/row
(roofline ~0.264 ms/layer at E=95k on RTX PRO 5000 vs ~0.758 ms/layer for cuBLASLt epilogue).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
WOUT_CANDIDATES = [
    (64, 64, 64, 8, 4, 3),
    (64, 128, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 64, 32, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
    (128, 128, 64, 8, 8, 2),
    (64, 256, 32, 8, 8, 3),
]

# Strong sm_120 default (36 KB smem -> 2 CTAs/SM, 2x H_bf16 tile reuse, optimal tile reuse).
DEFAULT_WOUT_CFG = (64, 128, 32, 8, 4, 3)

_WOUT_BEST: dict[int, tuple[int, int, int, int, int, int]] = {}


def _bucket_e(E: int) -> int:
    if E <= 4096:
        return 4096
    if E <= 75000:
        return 65536
    if E <= 110000:
        return 95744
    return 131072


@triton.jit
def _fused_wout_bias_res_fwd_kernel(
    H_ptr, W_ptr, B_ptr, X_ptr, Y_ptr,
    E,
    stride_hm, stride_hk,
    stride_wn, stride_wk,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    EVEN_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(E, BLOCK_M)
    num_pid_n = 256 // BLOCK_N
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    if not EVEN_M:
        mask_m = offs_m < E

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    h_ptrs = H_ptr + offs_m[:, None] * stride_hm + offs_k[None, :] * stride_hk
    w_ptrs = W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    for _ in tl.static_range(0, 512 // BLOCK_K):
        if EVEN_M:
            a = tl.load(h_ptrs)
        else:
            a = tl.load(h_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        h_ptrs += BLOCK_K * stride_hk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(B_ptr + offs_n).to(tl.float32)
    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    y_ptrs = Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    if EVEN_M:
        res = tl.load(x_ptrs)
        tl.store(y_ptrs, acc + bias[None, :] + res)
    else:
        res = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        tl.store(y_ptrs, acc + bias[None, :] + res, mask=mask_m[:, None])


@triton.jit
def _add_bias_res_w256_kernel(
    Raw_ptr, B_ptr, X_ptr, Y_ptr,
    E,
    BLOCK_M: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, 256)
    bias = tl.load(B_ptr + offs_n)
    idx = offs_m[:, None] * 256 + offs_n[None, :]
    if EVEN_M:
        val = tl.load(Raw_ptr + idx) + bias[None, :] + tl.load(X_ptr + idx)
        tl.store(Y_ptr + idx, val)
    else:
        mask = offs_m < E
        val = tl.load(Raw_ptr + idx, mask=mask[:, None], other=0.0) + bias[None, :] + tl.load(
            X_ptr + idx, mask=mask[:, None], other=0.0
        )
        tl.store(Y_ptr + idx, val, mask=mask[:, None])


def _launch_wout(
    h_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    b2_f32: torch.Tensor,
    x_f32: torch.Tensor,
    cfg: tuple[int, int, int, int, int, int],
) -> torch.Tensor:
    bm, bn, bk, gm, nw, ns = cfg
    E = h_bf16.shape[0]
    y = torch.empty((E, 256), dtype=torch.float32, device=h_bf16.device)
    if E == 0:
        return y
    grid = (triton.cdiv(E, bm) * (256 // bn),)
    _fused_wout_bias_res_fwd_kernel[grid](
        h_bf16, w2_bf16, b2_f32, x_f32, y,
        E,
        h_bf16.stride(0), h_bf16.stride(1),
        w2_bf16.stride(0), w2_bf16.stride(1),
        x_f32.stride(0), x_f32.stride(1),
        y.stride(0), y.stride(1),
        EVEN_M=(E % bm == 0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm,
        num_warps=nw, num_stages=ns,
    )
    return y


def fused_wout_bias_res_fwd(
    h_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    b2_f32: torch.Tensor,
    x_f32: torch.Tensor,
    *,
    cfg: tuple[int, int, int, int, int, int] | None = None,
) -> torch.Tensor:
    """Fused BF16 GEMM (FP32 acc) + FP32 bias + FP32 residual for edge-FFN w_out."""
    if cfg is None:
        cfg = _WOUT_BEST.get(_bucket_e(h_bf16.shape[0]), DEFAULT_WOUT_CFG)
    return _launch_wout(h_bf16, w2_bf16, b2_f32, x_f32, cfg)


def add_bias_res_w256_triton(
    raw_f32: torch.Tensor,
    b2_f32: torch.Tensor,
    x_f32: torch.Tensor,
) -> torch.Tensor:
    """2-kernel comparison helper: Y = raw_f32 + b2_f32 + x_f32."""
    E = raw_f32.shape[0]
    y = torch.empty((E, 256), dtype=torch.float32, device=raw_f32.device)
    if E == 0:
        return y
    bm = 4
    grid = (triton.cdiv(E, bm),)
    _add_bias_res_w256_kernel[grid](
        raw_f32, b2_f32, x_f32, y, E,
        BLOCK_M=bm, EVEN_M=(E % bm == 0),
        num_warps=4, num_stages=2,
    )
    return y


def autotune_wout(
    h_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    b2_f32: torch.Tensor,
    x_f32: torch.Tensor,
) -> dict:
    """Benchmark all WOUT_CANDIDATES on device and cache the fastest config for this E bucket."""
    E = h_bf16.shape[0]
    dev = h_bf16.device
    best_ms = float("inf")
    best_cfg = DEFAULT_WOUT_CFG
    timings = {}
    for cfg in WOUT_CANDIDATES:
        try:
            for _ in range(3):
                _launch_wout(h_bf16, w2_bf16, b2_f32, x_f32, cfg)
            torch.cuda.synchronize(dev)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(15):
                _launch_wout(h_bf16, w2_bf16, b2_f32, x_f32, cfg)
            e.record()
            torch.cuda.synchronize(dev)
            ms = s.elapsed_time(e) / 15.0
            timings[str(list(cfg))] = round(ms, 4)
            if ms < best_ms:
                best_ms = ms
                best_cfg = cfg
        except Exception as exc:
            timings[str(list(cfg))] = f"ERR: {exc}"
    _WOUT_BEST[_bucket_e(E)] = best_cfg
    return {"best_cfg": list(best_cfg), "best_ms": round(best_ms, 4), "all": timings}
