"""Fused BF16-MMA / FP32-epilogue Triton kernels for NC Reverse-Edge (R) and Geometry (G) on sm_120.

Kernels:
  R (Reverse-Edge):
    1. _rev_mlp0_silu_fwd_kernel:       h_bf16 = silu(normed_bf16 @ W0_bf16^T + b0_f32)
    2. _rev_mlp0_silu_bwd_kernel:       recompute p0 in FP32, dp0_bf16 = silu_bwd(dh, p0), partials -> db0_f32
    3. _rev_mlp2_bias_res_fwd_kernel:   out_f32 = baseline + where(cutoff>0, edges, 0) + (h_bf16 @ W2_bf16^T + b2_f32)
  G (Geometry Re-injection):
    4. _geo_msg_add_silu_fwd_kernel:    preact = p_init[:, k] + messages_f32.bf16 @ W_msg_bf16^T (+ b0), hidden = silu(preact)
    5. _geo_mlp1_bias_fwd_kernel:       out_f32 = hidden_bf16 @ W1_bf16^T + b1_f32
    6. _geo_msg_wgrad_splitk_kernel:    dW_msg_f32 = dp_k_bf16^T @ messages_f32.bf16 (strided dp_k, split-K)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
REV_MLP0_FWD_CANDIDATES = [
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (128, 64, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
]

REV_MLP0_BWD_CANDIDATES = [
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (128, 64, 64, 8, 4, 2),
    (128, 64, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 2),
    (64, 128, 32, 8, 4, 3),
]

REV_MLP2_FWD_CANDIDATES = [
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (128, 64, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
]

GEO_MSG_FWD_CANDIDATES = [
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (128, 64, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
]

GEO_MLP1_FWD_CANDIDATES = [
    (64, 64, 64, 8, 4, 2),
    (64, 64, 64, 8, 4, 3),
    (128, 64, 64, 8, 4, 3),
    (128, 64, 32, 8, 4, 3),
    (64, 128, 64, 8, 4, 3),
    (128, 128, 32, 8, 8, 3),
]

# (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages)
GEO_MSG_WGRAD_CANDIDATES = [
    (64, 64, 64, 16, 4, 2),
    (64, 64, 64, 16, 4, 3),
    (64, 64, 64, 32, 4, 2),
    (64, 64, 32, 16, 4, 3),
    (64, 64, 32, 32, 4, 3),
]

_BEST_CONFIGS: dict[tuple[str, int], tuple] = {}


@triton.jit
def _rev_mlp0_silu_fwd_kernel(
    X_ptr, W_ptr, B_ptr, H_ptr,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_ptrs = X_ptr + offs_m[:, None].to(tl.int64) * 512 + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * 512 + offs_k[:, None]

    for _ in tl.static_range(0, 512 // BLOCK_K):
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B_ptr + offs_n).to(tl.float32)
    pre = acc + bias[None, :]
    h = (pre * tl.sigmoid(pre)).to(tl.bfloat16)

    h_ptrs = H_ptr + offs_m[:, None].to(tl.int64) * 512 + offs_n[None, :]
    if EVEN_M:
        tl.store(h_ptrs, h)
    else:
        tl.store(h_ptrs, h, mask=mask_m[:, None])


@triton.jit
def _rev_mlp0_silu_bwd_kernel(
    X_ptr, W_ptr, B_ptr, dH_ptr, dP_ptr, Partials_ptr,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_ptrs = X_ptr + offs_m[:, None].to(tl.int64) * 512 + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * 512 + offs_k[:, None]

    for _ in tl.static_range(0, 512 // BLOCK_K):
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B_ptr + offs_n).to(tl.float32)
    pre = acc + bias[None, :]

    dh_ptrs = dH_ptr + offs_m[:, None].to(tl.int64) * 512 + offs_n[None, :]
    if EVEN_M:
        dh = tl.load(dh_ptrs).to(tl.float32)
    else:
        dh = tl.load(dh_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    sig = tl.sigmoid(pre)
    dp = dh * sig * (1.0 + pre * (1.0 - sig))
    if not EVEN_M:
        dp = tl.where(mask_m[:, None], dp, 0.0)

    dp_ptrs = dP_ptr + offs_m[:, None].to(tl.int64) * 512 + offs_n[None, :]
    if EVEN_M:
        tl.store(dp_ptrs, dp.to(tl.bfloat16))
    else:
        tl.store(dp_ptrs, dp.to(tl.bfloat16), mask=mask_m[:, None])

    col_sum = tl.sum(dp, axis=0)
    tl.store(Partials_ptr + pid_m * 512 + offs_n, col_sum)


@triton.jit
def _rev_mlp2_bias_res_fwd_kernel(
    H_ptr, W_ptr, B_ptr, Base_ptr, Edge_ptr, Cutoff_ptr, Out_ptr,
    E,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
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
    h_ptrs = H_ptr + offs_m[:, None].to(tl.int64) * 512 + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * 512 + offs_k[:, None]

    for _ in tl.static_range(0, 512 // BLOCK_K):
        if EVEN_M:
            a = tl.load(h_ptrs)
        else:
            a = tl.load(h_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        h_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B_ptr + offs_n).to(tl.float32)
    base_ptrs = Base_ptr + offs_m[:, None].to(tl.int64) * 256 + offs_n[None, :]
    edge_ptrs = Edge_ptr + offs_m[:, None].to(tl.int64) * 256 + offs_n[None, :]
    if EVEN_M:
        base = tl.load(base_ptrs)
        edge = tl.load(edge_ptrs)
        cut = tl.load(Cutoff_ptr + offs_m)
    else:
        base = tl.load(base_ptrs, mask=mask_m[:, None], other=0.0)
        edge = tl.load(edge_ptrs, mask=mask_m[:, None], other=0.0)
        cut = tl.load(Cutoff_ptr + offs_m, mask=mask_m, other=0.0)

    masked_edge = tl.where((cut > 0.0)[:, None], edge, 0.0)
    out = (base + masked_edge) + (acc + bias[None, :])

    out_ptrs = Out_ptr + offs_m[:, None].to(tl.int64) * 256 + offs_n[None, :]
    if EVEN_M:
        tl.store(out_ptrs, out)
    else:
        tl.store(out_ptrs, out, mask=mask_m[:, None])


@triton.jit
def _geo_msg_add_silu_fwd_kernel(
    Msg_ptr, Wmsg_ptr, PInit_ptr, B0_ptr, Hidden_ptr, Preact_ptr,
    E,
    BLOCK_IDX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    ADD_BIAS: tl.constexpr,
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
    msg_ptrs = Msg_ptr + offs_m[:, None].to(tl.int64) * 256 + offs_k[None, :]
    w_ptrs = Wmsg_ptr + offs_n[None, :] * 256 + offs_k[:, None]

    for _ in tl.static_range(0, 256 // BLOCK_K):
        if EVEN_M:
            a = tl.load(msg_ptrs).to(tl.bfloat16)
        else:
            a = tl.load(msg_ptrs, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        msg_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    pinit_ptrs = PInit_ptr + offs_m[:, None].to(tl.int64) * 3840 + (BLOCK_IDX * 256 + offs_n[None, :])
    if EVEN_M:
        p_init = tl.load(pinit_ptrs).to(tl.float32)
    else:
        p_init = tl.load(pinit_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    if ADD_BIAS:
        b0 = tl.load(B0_ptr + offs_n).to(tl.float32)
        pre = (p_init + acc) + b0[None, :]
    else:
        pre = p_init + acc

    h = pre * tl.sigmoid(pre)

    out_off = offs_m[:, None].to(tl.int64) * 256 + offs_n[None, :]
    if EVEN_M:
        tl.store(Preact_ptr + out_off, pre.to(tl.bfloat16))
        tl.store(Hidden_ptr + out_off, h.to(tl.bfloat16))
    else:
        tl.store(Preact_ptr + out_off, pre.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(Hidden_ptr + out_off, h.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _geo_mlp1_bias_fwd_kernel(
    H_ptr, W1_ptr, B1_ptr, Out_ptr,
    E,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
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
    h_ptrs = H_ptr + offs_m[:, None].to(tl.int64) * 256 + offs_k[None, :]
    w_ptrs = W1_ptr + offs_n[None, :] * 256 + offs_k[:, None]

    for _ in tl.static_range(0, 256 // BLOCK_K):
        if EVEN_M:
            a = tl.load(h_ptrs)
        else:
            a = tl.load(h_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        h_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b1 = tl.load(B1_ptr + offs_n).to(tl.float32)
    out = acc + b1[None, :]

    out_ptrs = Out_ptr + offs_m[:, None].to(tl.int64) * 256 + offs_n[None, :]
    if EVEN_M:
        tl.store(out_ptrs, out)
    else:
        tl.store(out_ptrs, out, mask=mask_m[:, None])


@triton.jit
def _geo_msg_wgrad_splitk_kernel(
    DPInit_ptr, Msg_ptr, Partials_ptr,
    E,
    BLOCK_IDX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Computes dW_msg[256, 256] = dp_k[E, 256]^T @ msg_f32[E, 256].bf16
    # where dp_k is slice BLOCK_IDX of DPInit_ptr[E, 3840] (BF16).
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = 256 // BLOCK_N
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # output rows (dp col 0..255)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # output cols (msg col 0..255)

    chunk = tl.cdiv(tl.cdiv(E, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_k * chunk
    k_end = tl.minimum(E, k_start + chunk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dp_col_base = BLOCK_IDX * 256 + offs_m

    k = k_start
    while k < k_end:
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        # A = dp_k^T tile [BLOCK_M, BLOCK_K] from DPInit[offs_k, dp_col_base]
        dp_ptrs = DPInit_ptr + offs_k[None, :].to(tl.int64) * 3840 + dp_col_base[:, None]
        a = tl.load(dp_ptrs, mask=mask_k[None, :], other=0.0)
        # B = msg tile [BLOCK_K, BLOCK_N] from Msg[offs_k, offs_n]
        msg_ptrs = Msg_ptr + offs_k[:, None].to(tl.int64) * 256 + offs_n[None, :]
        b = tl.load(msg_ptrs, mask=mask_k[:, None], other=0.0).to(tl.bfloat16)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        k += BLOCK_K

    out_ptrs = Partials_ptr + pid_k * 65536 + offs_m[:, None] * 256 + offs_n[None, :]
    tl.store(out_ptrs, acc)


# -----------------------------------------------------------------------------
# Launch wrappers & autotuning
# -----------------------------------------------------------------------------

def _get_cfg(name: str, E: int, default: tuple) -> tuple:
    return _BEST_CONFIGS.get((name, E), default)


def triton_rev_mlp0_silu_fwd(
    normed_bf16: torch.Tensor, w0_bf16: torch.Tensor, b0_f32: torch.Tensor, cfg: tuple | None = None
) -> torch.Tensor:
    E = normed_bf16.shape[0]
    h = torch.empty((E, 512), device=normed_bf16.device, dtype=torch.bfloat16)
    if E == 0:
        return h
    bm, bn, bk, gm, nw, ns = cfg or _get_cfg("rev_mlp0_fwd", E, (128, 64, 64, 8, 4, 3))
    even_m = (E % bm) == 0
    grid = (triton.cdiv(E, bm) * (512 // bn),)
    _rev_mlp0_silu_fwd_kernel[grid](
        normed_bf16, w0_bf16, b0_f32, h, E,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m,
        num_warps=nw, num_stages=ns,
    )
    return h


def triton_rev_mlp0_silu_bwd(
    normed_bf16: torch.Tensor, w0_bf16: torch.Tensor, b0_f32: torch.Tensor, dh_bf16: torch.Tensor,
    cfg: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    E = normed_bf16.shape[0]
    dp = torch.empty((E, 512), device=normed_bf16.device, dtype=torch.bfloat16)
    if E == 0:
        return dp, torch.zeros((512,), device=normed_bf16.device, dtype=torch.float32)
    bm, bn, bk, gm, nw, ns = cfg or _get_cfg("rev_mlp0_bwd", E, (64, 64, 64, 8, 4, 3))
    even_m = (E % bm) == 0
    num_pid_m = triton.cdiv(E, bm)
    partials = torch.empty((num_pid_m, 512), device=normed_bf16.device, dtype=torch.float32)
    grid = (num_pid_m * (512 // bn),)
    _rev_mlp0_silu_bwd_kernel[grid](
        normed_bf16, w0_bf16, b0_f32, dh_bf16, dp, partials, E,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m,
        num_warps=nw, num_stages=ns,
    )
    db0 = torch.ops.bf16_rev_geo.reduce_partials_f32(partials)
    return dp, db0


def triton_rev_mlp2_bias_res_fwd(
    h_bf16: torch.Tensor, w2_bf16: torch.Tensor, b2_f32: torch.Tensor,
    baseline_f32: torch.Tensor, edges_f32: torch.Tensor, cutoff_f32: torch.Tensor,
    cfg: tuple | None = None,
) -> torch.Tensor:
    E = h_bf16.shape[0]
    out = torch.empty((E, 256), device=h_bf16.device, dtype=torch.float32)
    if E == 0:
        return out
    bm, bn, bk, gm, nw, ns = cfg or _get_cfg("rev_mlp2_fwd", E, (128, 64, 64, 8, 4, 3))
    even_m = (E % bm) == 0
    grid = (triton.cdiv(E, bm) * (256 // bn),)
    _rev_mlp2_bias_res_fwd_kernel[grid](
        h_bf16, w2_bf16, b2_f32, baseline_f32, edges_f32, cutoff_f32, out, E,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m,
        num_warps=nw, num_stages=ns,
    )
    return out


def triton_geo_msg_add_silu_fwd(
    messages_f32: torch.Tensor,
    w_msg_bf16: torch.Tensor,
    p_init_all: torch.Tensor,
    block_idx: int,
    b0_f32: torch.Tensor | None,
    cfg: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    E = messages_f32.shape[0]
    hidden = torch.empty((E, 256), device=messages_f32.device, dtype=torch.bfloat16)
    preact = torch.empty((E, 256), device=messages_f32.device, dtype=torch.bfloat16)
    if E == 0:
        return hidden, preact
    add_bias = b0_f32 is not None
    key = "geo_msg_fwd_bf16" if p_init_all.dtype == torch.bfloat16 else "geo_msg_fwd_f32"
    bm, bn, bk, gm, nw, ns = cfg or _get_cfg(key, E, (128, 64, 64, 8, 4, 3))
    even_m = (E % bm) == 0
    grid = (triton.cdiv(E, bm) * (256 // bn),)
    # When add_bias is False, pass a dummy pointer (messages_f32) — never dereferenced.
    b_ptr = b0_f32 if add_bias else messages_f32
    _geo_msg_add_silu_fwd_kernel[grid](
        messages_f32, w_msg_bf16, p_init_all, b_ptr, hidden, preact, E, block_idx,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m, ADD_BIAS=add_bias,
        num_warps=nw, num_stages=ns,
    )
    return hidden, preact


def triton_geo_mlp1_bias_fwd(
    hidden_bf16: torch.Tensor, w1_bf16: torch.Tensor, b1_f32: torch.Tensor, cfg: tuple | None = None
) -> torch.Tensor:
    E = hidden_bf16.shape[0]
    out = torch.empty((E, 256), device=hidden_bf16.device, dtype=torch.float32)
    if E == 0:
        return out
    bm, bn, bk, gm, nw, ns = cfg or _get_cfg("geo_mlp1_fwd", E, (128, 64, 64, 8, 4, 3))
    even_m = (E % bm) == 0
    grid = (triton.cdiv(E, bm) * (256 // bn),)
    _geo_mlp1_bias_fwd_kernel[grid](
        hidden_bf16, w1_bf16, b1_f32, out, E,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, EVEN_M=even_m,
        num_warps=nw, num_stages=ns,
    )
    return out


def triton_geo_msg_wgrad_splitk(
    dp_init_all_bf16: torch.Tensor,
    block_idx: int,
    messages_f32: torch.Tensor,
    cfg: tuple | None = None,
) -> torch.Tensor:
    E = messages_f32.shape[0]
    if E == 0:
        return torch.zeros((256, 256), device=messages_f32.device, dtype=torch.float32)
    bm, bn, bk, sk, nw, ns = cfg or _get_cfg("geo_msg_wgrad", E, (64, 64, 64, 16, 4, 2))
    partials = torch.empty((sk, 256, 256), device=messages_f32.device, dtype=torch.float32)
    grid = ((256 // bm) * (256 // bn), sk)
    _geo_msg_wgrad_splitk_kernel[grid](
        dp_init_all_bf16, messages_f32, partials, E, block_idx,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk,
        num_warps=nw, num_stages=ns,
    )
    return partials.sum(dim=0)


def _bench_fn_ms(fn, warmup: int = 3, iters: int = 8) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def autotune_for_rows(E: int, device: torch.device) -> dict[str, list]:
    """Autotune all 6 Triton kernels for row count E. Returns winner configs."""
    winners: dict[str, list] = {}

    # R tensors
    normed = torch.randn((E, 512), device=device, dtype=torch.bfloat16)
    w0 = torch.randn((512, 512), device=device, dtype=torch.bfloat16) * 0.05
    b0_512 = torch.zeros((512,), device=device, dtype=torch.float32)
    dh512 = torch.randn((E, 512), device=device, dtype=torch.bfloat16)
    h512 = torch.randn((E, 512), device=device, dtype=torch.bfloat16)
    w2 = torch.randn((256, 512), device=device, dtype=torch.bfloat16) * 0.05
    b2 = torch.zeros((256,), device=device, dtype=torch.float32)
    base = torch.randn((E, 256), device=device, dtype=torch.float32)
    edges = torch.randn((E, 256), device=device, dtype=torch.float32)
    cutoff = torch.ones((E,), device=device, dtype=torch.float32)

    best_cfg, best_ms = None, 1e9
    for cfg in REV_MLP0_FWD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_rev_mlp0_silu_fwd(normed, w0, b0_512, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("rev_mlp0_fwd", E)] = best_cfg
    winners["rev_mlp0_fwd"] = list(best_cfg)

    best_cfg, best_ms = None, 1e9
    for cfg in REV_MLP0_BWD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_rev_mlp0_silu_bwd(normed, w0, b0_512, dh512, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("rev_mlp0_bwd", E)] = best_cfg
    winners["rev_mlp0_bwd"] = list(best_cfg)

    best_cfg, best_ms = None, 1e9
    for cfg in REV_MLP2_FWD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_rev_mlp2_bias_res_fwd(h512, w2, b2, base, edges, cutoff, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("rev_mlp2_fwd", E)] = best_cfg
    winners["rev_mlp2_fwd"] = list(best_cfg)

    del normed, w0, b0_512, dh512, h512, w2, b2, base, edges, cutoff

    # G tensors
    msg = torch.randn((E, 256), device=device, dtype=torch.float32)
    w_msg = torch.randn((256, 256), device=device, dtype=torch.bfloat16) * 0.05
    p_init_bf16 = torch.randn((E, 3840), device=device, dtype=torch.bfloat16)
    p_init_f32 = torch.randn((E, 3840), device=device, dtype=torch.float32)
    b0_256 = torch.zeros((256,), device=device, dtype=torch.float32)
    h256 = torch.randn((E, 256), device=device, dtype=torch.bfloat16)
    w1 = torch.randn((256, 256), device=device, dtype=torch.bfloat16) * 0.05
    b1 = torch.zeros((256,), device=device, dtype=torch.float32)

    best_cfg, best_ms = None, 1e9
    for cfg in GEO_MSG_FWD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_geo_msg_add_silu_fwd(msg, w_msg, p_init_bf16, 0, b0_256, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("geo_msg_fwd_bf16", E)] = best_cfg
    winners["geo_msg_fwd_bf16"] = list(best_cfg)

    best_cfg, best_ms = None, 1e9
    for cfg in GEO_MSG_FWD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_geo_msg_add_silu_fwd(msg, w_msg, p_init_f32, 0, None, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("geo_msg_fwd_f32", E)] = best_cfg
    winners["geo_msg_fwd_f32"] = list(best_cfg)

    best_cfg, best_ms = None, 1e9
    for cfg in GEO_MLP1_FWD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_geo_mlp1_bias_fwd(h256, w1, b1, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("geo_mlp1_fwd", E)] = best_cfg
    winners["geo_mlp1_fwd"] = list(best_cfg)

    best_cfg, best_ms = None, 1e9
    for cfg in GEO_MSG_WGRAD_CANDIDATES:
        ms = _bench_fn_ms(lambda c=cfg: triton_geo_msg_wgrad_splitk(p_init_bf16, 0, msg, cfg=c))
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    _BEST_CONFIGS[("geo_msg_wgrad", E)] = best_cfg
    winners["geo_msg_wgrad"] = list(best_cfg)

    del msg, w_msg, p_init_bf16, p_init_f32, b0_256, h256, w1, b1
    torch.cuda.empty_cache()
    return winners
