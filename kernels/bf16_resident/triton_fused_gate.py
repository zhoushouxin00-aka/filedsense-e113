"""Variant (d): Fused Triton w_in + bias + SwiGLU (fwd & recompute-bwd) for sm_120.

Forward:
  Reads x_hat_bf16 [E, 256], W1_bf16 [1024, 256], b1_f32 [1024].
  Accumulates value (v) and gate (g) tiles in FP32 via BF16 tensor cores,
  adds FP32 b1, computes h = v * sigmoid(g) in FP32, and writes ONLY h_bf16 [E, 512].
  Never materializes the [E, 1024] pre-activation tensor p -> saves 191 MB/layer VRAM
  and eliminates 4096 B/row of DRAM traffic in forward.

Backward:
  Reads x_hat_bf16 [E, 256], W1_bf16 [1024, 256], b1_f32 [1024], dh_bf16 [E, 512].
  Recomputes v and g in FP32 registers via BF16 tensor cores (K=256 is tiny on sm_120),
  computes dv = dh * sigma and dg = dh * v * (1 - sigma) * sigma in FP32,
  writes dp_bf16 [E, 1024] and deterministic per-tile FP32 db1 partials [grid_m, 1024]
  (reduced via reduce_partials_f32).
  DRAM traffic: 512 + 1024 + 2048 = 3584 B/row (less than reading p_bf16 at 5120 B/row!).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# Candidate configs carefully sized for two FP32 accumulators (acc_v, acc_g) per CTA on sm_120.
# Every config is exhaustively CPU-preflighted in preflight_compile.py for sm_120.
FWD_CANDIDATES = [
    # (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (64, 64, 32, 8, 4, 3),
    (128, 64, 64, 8, 8, 2),
    (128, 64, 64, 8, 8, 3),
    (128, 64, 32, 8, 8, 3),
    (128, 64, 32, 8, 4, 3),
    (64, 128, 64, 8, 8, 2),
    (64, 128, 32, 8, 8, 3),
]

BWD_CANDIDATES = [
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (64, 64, 32, 8, 4, 3),
    (128, 64, 64, 8, 8, 2),
    (128, 64, 64, 8, 8, 3),
    (128, 64, 32, 8, 8, 3),
    (64, 128, 64, 8, 8, 2),
    (64, 128, 32, 8, 8, 3),
]

_FWD_BEST: dict[int, tuple] = {}
_BWD_BEST: dict[int, tuple] = {}


@triton.jit
def _fused_win_gate_fwd_kernel(
    X_ptr, Wv_ptr, Wg_ptr, Bv_ptr, Bg_ptr, H_ptr,
    E,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(E, BLOCK_M)
    num_pid_n = 512 // BLOCK_N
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

    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_ptrs = X_ptr + offs_m[:, None] * 256 + offs_k[None, :]
    wv_ptrs = Wv_ptr + offs_n[None, :] * 256 + offs_k[:, None]
    wg_ptrs = Wg_ptr + offs_n[None, :] * 256 + offs_k[:, None]

    for _ in tl.static_range(0, 256 // BLOCK_K):
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        bv = tl.load(wv_ptrs)
        bg = tl.load(wg_ptrs)
        acc_v = tl.dot(a, bv, acc=acc_v, out_dtype=tl.float32)
        acc_g = tl.dot(a, bg, acc=acc_g, out_dtype=tl.float32)
        x_ptrs += BLOCK_K
        wv_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K

    bias_v = tl.load(Bv_ptr + offs_n).to(tl.float32)
    bias_g = tl.load(Bg_ptr + offs_n).to(tl.float32)
    v = acc_v + bias_v[None, :]
    g = acc_g + bias_g[None, :]
    sigma = tl.sigmoid(g)
    h = (v * sigma).to(tl.bfloat16)

    h_ptrs = H_ptr + offs_m[:, None] * 512 + offs_n[None, :]
    if EVEN_M:
        tl.store(h_ptrs, h)
    else:
        tl.store(h_ptrs, h, mask=mask_m[:, None])


@triton.jit
def _fused_win_gate_bwd_kernel(
    X_ptr, Wv_ptr, Wg_ptr, Bv_ptr, Bg_ptr, dH_ptr, dP_ptr, Partials_ptr,
    E,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(E, BLOCK_M)
    num_pid_n = 512 // BLOCK_N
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

    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_ptrs = X_ptr + offs_m[:, None] * 256 + offs_k[None, :]
    wv_ptrs = Wv_ptr + offs_n[None, :] * 256 + offs_k[:, None]
    wg_ptrs = Wg_ptr + offs_n[None, :] * 256 + offs_k[:, None]

    for _ in tl.static_range(0, 256 // BLOCK_K):
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        bv = tl.load(wv_ptrs)
        bg = tl.load(wg_ptrs)
        acc_v = tl.dot(a, bv, acc=acc_v, out_dtype=tl.float32)
        acc_g = tl.dot(a, bg, acc=acc_g, out_dtype=tl.float32)
        x_ptrs += BLOCK_K
        wv_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K

    bias_v = tl.load(Bv_ptr + offs_n).to(tl.float32)
    bias_g = tl.load(Bg_ptr + offs_n).to(tl.float32)
    v = acc_v + bias_v[None, :]
    g = acc_g + bias_g[None, :]

    dh_ptrs = dH_ptr + offs_m[:, None] * 512 + offs_n[None, :]
    if EVEN_M:
        dh = tl.load(dh_ptrs).to(tl.float32)
    else:
        dh = tl.load(dh_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    sigma = tl.sigmoid(g)
    dv = dh * sigma
    dg = (dh * v) * (1.0 - sigma) * sigma

    dp_v_ptrs = dP_ptr + offs_m[:, None] * 1024 + offs_n[None, :]
    dp_g_ptrs = dP_ptr + offs_m[:, None] * 1024 + 512 + offs_n[None, :]
    if EVEN_M:
        tl.store(dp_v_ptrs, dv.to(tl.bfloat16))
        tl.store(dp_g_ptrs, dg.to(tl.bfloat16))
        sum_dv = tl.sum(dv, axis=0)
        sum_dg = tl.sum(dg, axis=0)
    else:
        tl.store(dp_v_ptrs, dv.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(dp_g_ptrs, dg.to(tl.bfloat16), mask=mask_m[:, None])
        sum_dv = tl.sum(tl.where(mask_m[:, None], dv, 0.0), axis=0)
        sum_dg = tl.sum(tl.where(mask_m[:, None], dg, 0.0), axis=0)

    tl.store(Partials_ptr + pid_m * 1024 + offs_n, sum_dv)
    tl.store(Partials_ptr + pid_m * 1024 + 512 + offs_n, sum_dg)


def _launch_fwd(x_bf16: torch.Tensor, w1_bf16: torch.Tensor, b1_f32: torch.Tensor, cfg: tuple) -> torch.Tensor:
    bm, bn, bk, gm, nw, ns = cfg
    E = x_bf16.shape[0]
    h = torch.empty((E, 512), dtype=torch.bfloat16, device=x_bf16.device)
    if E == 0:
        return h
    wv = w1_bf16[:512]
    wg = w1_bf16[512:]
    bv = b1_f32[:512]
    bg = b1_f32[512:]
    grid = (triton.cdiv(E, bm) * (512 // bn),)
    even_m = (E % bm) == 0
    _fused_win_gate_fwd_kernel[grid](
        x_bf16, wv, wg, bv, bg, h,
        E,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m,
        num_warps=nw, num_stages=ns,
    )
    return h


def _launch_bwd(
    x_bf16: torch.Tensor,
    w1_bf16: torch.Tensor,
    b1_f32: torch.Tensor,
    dh_bf16: torch.Tensor,
    cfg: tuple,
) -> tuple[torch.Tensor, torch.Tensor]:
    bm, bn, bk, gm, nw, ns = cfg
    E = x_bf16.shape[0]
    dp = torch.empty((E, 1024), dtype=torch.bfloat16, device=x_bf16.device)
    if E == 0:
        return dp, torch.zeros((1024,), dtype=torch.float32, device=x_bf16.device)
    num_m = triton.cdiv(E, bm)
    partials = torch.empty((num_m, 1024), dtype=torch.float32, device=x_bf16.device)
    wv = w1_bf16[:512]
    wg = w1_bf16[512:]
    bv = b1_f32[:512]
    bg = b1_f32[512:]
    grid = (num_m * (512 // bn),)
    even_m = (E % bm) == 0
    _fused_win_gate_bwd_kernel[grid](
        x_bf16, wv, wg, bv, bg, dh_bf16, dp, partials,
        E,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m,
        num_warps=nw, num_stages=ns,
    )
    db1 = torch.ops.bf16_resident.reduce_partials_f32(partials)
    return dp, db1


def autotune_fused_gate(
    x_bf16: torch.Tensor,
    w1_bf16: torch.Tensor,
    b1_f32: torch.Tensor,
    dh_bf16: torch.Tensor,
) -> tuple[tuple, tuple]:
    """Quickly benchmark candidate configs for E and cache winners."""
    E = x_bf16.shape[0]
    dev = x_bf16.device

    def _bench_one(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize(dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(10):
            fn()
        e.record()
        torch.cuda.synchronize(dev)
        return s.elapsed_time(e) / 10.0

    best_fwd_cfg = FWD_CANDIDATES[0]
    best_fwd_ms = float("inf")
    for cfg in FWD_CANDIDATES:
        ms = _bench_one(lambda c=cfg: _launch_fwd(x_bf16, w1_bf16, b1_f32, c))
        if ms < best_fwd_ms:
            best_fwd_ms = ms
            best_fwd_cfg = cfg
    _FWD_BEST[E] = best_fwd_cfg

    best_bwd_cfg = BWD_CANDIDATES[0]
    best_bwd_ms = float("inf")
    for cfg in BWD_CANDIDATES:
        ms = _bench_one(lambda c=cfg: _launch_bwd(x_bf16, w1_bf16, b1_f32, dh_bf16, c))
        if ms < best_bwd_ms:
            best_bwd_ms = ms
            best_bwd_cfg = cfg
    _BWD_BEST[E] = best_bwd_cfg

    return best_fwd_cfg, best_bwd_cfg


# Measured sm_120 autotune winners across E in {65536, 93312, 131072}.
DEFAULT_FWD_CFG = (128, 64, 32, 8, 4, 3)
DEFAULT_BWD_CFG = (64, 64, 64, 8, 4, 2)


def fused_win_gate_fwd(x_bf16: torch.Tensor, w1_bf16: torch.Tensor, b1_f32: torch.Tensor) -> torch.Tensor:
    cfg = _FWD_BEST.get(x_bf16.shape[0], DEFAULT_FWD_CFG)
    return _launch_fwd(x_bf16, w1_bf16, b1_f32, cfg)


def fused_win_gate_bwd(
    x_bf16: torch.Tensor,
    w1_bf16: torch.Tensor,
    b1_f32: torch.Tensor,
    dh_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = _BWD_BEST.get(x_bf16.shape[0], DEFAULT_BWD_CFG)
    return _launch_bwd(x_bf16, w1_bf16, b1_f32, dh_bf16, cfg)
