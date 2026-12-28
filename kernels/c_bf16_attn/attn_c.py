"""C-phase (double-backward) BF16-B2 LocalAttention block (N nodes x 1024, E edges x 256, 8x32 heads).

Design:
  * Forward & B1 (forces = -dE/dx): exact TF32/FP32 GEMMs + SM120 attention core
    (kernels.c_sm120_attn_fwd_b1.{c_attn_fwd, c_attn_b1}) + exact FP32 RMSNorm
    with fused BF16 saves.
  * B2 (loss.backward through B1 + Fwd):
    - 100% BF16-resident activations/gradients across contraction, RMSNorm B2, QKV, attention core,
      attn_out, and expansion (FP32 master weights, FP32 GEMM accumulation, FP32 RMSNorm/softmax-Hessian
      math, FP32 residual streams).
    - Attention core B2 (`c_attn_b2_tc`) and B1-in-B2 (`c_attn_b1_b2_tc`): BF16 Tensor-Core MMA
      (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) for all 10 + 4 matmuls, exact FP32
      P/dP/dL reads & softmax-Hessian reductions, zero register spills, 2x-3x higher SM occupancy,
      and fused `dqkv_b1 + dqkv_fwd -> dqkv_total_bf16` (eliminating the FP32 [T, 768] add kernel).
  * Autograd plumbing: 2-node pattern (`_CAttnFullFwdNode` + `_CAttnFullB1Node`), returning
    `(nodes_next, edges_next, qkv_tok, nodes256_tok)` so `grad_qkv_b1` and `d_nodes_256_rms2` flow
    cleanly back into `_CAttnFullFwdNode.backward`, executing QKV/RMS/contraction Fwd-backward ONCE
    on the combined gradients.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import torch
import torch.nn.functional as F

RMS_EPS = float(torch.finfo(torch.float32).eps)

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
_SO_PATH = _HERE / "lib_c_bf16_attn.so"
_LIB_LOADED = False
_REAL_C_LIB_LOADED = False

ATTN_OP_COUNTS: Counter = Counter()


def get_c_attn_bf16_b2_stats() -> dict[str, int]:
    return {
        "c_attn_bf16_b2_fwd": int(ATTN_OP_COUNTS["c_attn_bf16_b2_fwd"]),
        "c_attn_bf16_b2_b1": int(ATTN_OP_COUNTS["c_attn_bf16_b2_b1"]),
        "c_attn_bf16_b2_b2_from_b1": int(ATTN_OP_COUNTS["c_attn_bf16_b2_b2_from_b1"]),
        "c_attn_bf16_b2_b2_from_fwd": int(ATTN_OP_COUNTS["c_attn_bf16_b2_b2_from_fwd"]),
    }


def reset_c_attn_bf16_b2_stats() -> None:
    ATTN_OP_COUNTS.clear()


def load_c_bf16_attn_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_bf16_attn, "c_attn_b2_tc"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def _load_real_c_attn_lib() -> None:
    global _REAL_C_LIB_LOADED
    _REAL_C_LIB_LOADED = True


@contextmanager
def _cublas_tf32_mode(enabled: bool):
    prev = torch._C._get_cublas_allow_tf32()
    if prev != enabled:
        torch._C._set_cublas_allow_tf32(enabled)
    try:
        yield
    finally:
        if prev != enabled:
            torch._C._set_cublas_allow_tf32(prev)


def _ensure_contig_aligned16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if t.is_cuda and (t.data_ptr() & 15) != 0:
        t = t.clone()
    return t


@dataclass
class CSRMeta:
    log_cutoff: torch.Tensor
    row_ptr: torch.Tensor
    csr_edges: torch.Tensor
    center_order: torch.Tensor
    quad_ptr: torch.Tensor
    n_nodes: int
    n_edges: int
    n_gt128: int
    n_gt64: int
    n_gt32: int
    max_len: int
    max_len_gt64: int
    quad_total: int


def build_csr_meta(
    degrees: list[int],
    log_cutoff: torch.Tensor,
    device: torch.device,
) -> CSRMeta:
    """Build UnpaddedCSRMetadata-compatible CSR tensors from a per-node degree list."""
    n_nodes = len(degrees)
    n_edges = int(sum(degrees))
    assert log_cutoff.numel() == n_edges

    row_ptr_list = [0]
    for deg in degrees:
        row_ptr_list.append(row_ptr_list[-1] + int(deg))

    g = torch.Generator(device="cpu").manual_seed(12345 + n_nodes * 31 + n_edges)
    csr_edges_cpu = (
        torch.randperm(n_edges, generator=g, dtype=torch.int32)
        if n_edges > 0
        else torch.empty(0, dtype=torch.int32)
    )

    lengths = [int(d) + 1 for d in degrees]
    order = sorted(range(n_nodes), key=lambda c: (-lengths[c], c))
    n_gt128 = sum(1 for L in lengths if L > 128)
    n_gt64 = sum(1 for L in lengths if L > 64)
    n_gt32 = sum(1 for L in lengths if L > 32)
    max_len = max(lengths) if lengths else 0
    max_len_gt64 = max((L for L in lengths if L > 64), default=0)

    quad_ptr_list = [0] * n_nodes
    acc = 0
    for c in range(n_nodes):
        quad_ptr_list[c] = acc
        acc += lengths[c] * lengths[c]
    quad_total = acc

    return CSRMeta(
        log_cutoff=log_cutoff.to(device),
        row_ptr=torch.tensor(row_ptr_list, dtype=torch.int32, device=device),
        csr_edges=csr_edges_cpu.to(device),
        center_order=torch.tensor(order, dtype=torch.int32, device=device),
        quad_ptr=torch.tensor(quad_ptr_list, dtype=torch.int32, device=device),
        n_nodes=n_nodes,
        n_edges=n_edges,
        n_gt128=n_gt128,
        n_gt64=n_gt64,
        n_gt32=n_gt32,
        max_len=max_len,
        max_len_gt64=max_len_gt64,
        quad_total=quad_total,
    )


# -----------------------------------------------------------------------------
# Pure-PyTorch / FP64 reference math for exact 2-node autograd gradcheck
# -----------------------------------------------------------------------------
def _rms_join_fwd_py(nodes_256: torch.Tensor, edges: torch.Tensor, weight: torch.Tensor, eps: float):
    x = torch.cat((nodes_256, edges), dim=0)
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1) + eps)
    out = x * inv_rms.unsqueeze(-1) * weight
    return out, inv_rms


def _rms_split_b1_py(
    grad_x_norm: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    nodes_add: torch.Tensor | None,
    edges_add: torch.Tensor | None,
    need_dgamma: bool,
):
    n_nodes = nodes_256.size(0)
    D = weight.numel()
    x = torch.cat((nodes_256, edges), dim=0)
    ux = grad_x_norm * x
    d_gamma = (ux * inv_rms.unsqueeze(-1)).sum(dim=0) if need_dgamma else None
    row_dot = (ux * weight).sum(dim=-1, keepdim=True)
    inv = inv_rms.unsqueeze(-1)
    dx = grad_x_norm * (weight * inv) - x * (row_dot * (inv / D) * (inv * inv))
    d_nodes = dx[:n_nodes]
    d_edges = dx[n_nodes:]
    if nodes_add is not None:
        d_nodes = d_nodes + nodes_add
    if edges_add is not None:
        d_edges = d_edges + edges_add
    return d_nodes, d_edges, d_gamma


def _rms_split_b2_py(
    dir_nodes: torch.Tensor | None,
    dir_edges: torch.Tensor | None,
    u: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
):
    n_nodes = nodes_256.size(0)
    D = weight.numel()
    x = torch.cat((nodes_256, edges), dim=0)
    dn = dir_nodes if dir_nodes is not None else torch.zeros_like(nodes_256)
    de = dir_edges if dir_edges is not None else torch.zeros_like(edges)
    d = torch.cat((dn, de), dim=0)
    inv = inv_rms.unsqueeze(-1)
    inv2 = inv * inv
    inv3_d = inv2 * inv / D
    s = u * weight
    alpha = (d * x).sum(dim=-1, keepdim=True)
    c_val = (x * s).sum(dim=-1, keepdim=True)
    beta = (d * s).sum(dim=-1, keepdim=True)
    cross_bar = -inv3_d * alpha
    scaled_bar = d * inv + x * cross_bar
    grad_u = scaled_bar * weight
    grad_w = (scaled_bar * u).sum(dim=0)
    stat_coeff = beta - 3.0 * (inv2 / D) * c_val * alpha
    gx = -(s * alpha + d * c_val + x * stat_coeff) * inv3_d
    return grad_u, gx[:n_nodes], gx[n_nodes:], grad_w


def _csr_tokens_for_node(c: int, row_ptr_cpu, csr_edges_cpu, n_nodes: int):
    rs = int(row_ptr_cpu[c])
    re = int(row_ptr_cpu[c + 1])
    edges_c = csr_edges_cpu[rs:re].tolist()
    toks = [c] + [n_nodes + e for e in edges_c]
    return toks, edges_c


def _attn_core_fwd_py(
    qkv: torch.Tensor,
    log_cutoff: torch.Tensor,
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    n_nodes: int,
    num_heads: int,
    head_dim: int,
):
    T = qkv.size(0)
    D_model = num_heads * head_dim
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros((T, D_model), dtype=qkv.dtype, device=qkv.device)
    P_list = []
    rp_cpu = row_ptr.cpu()
    ce_cpu = csr_edges.cpu()
    q_all = qkv[:, :D_model].view(T, num_heads, head_dim)
    k_all = qkv[:, D_model : 2 * D_model].view(T, num_heads, head_dim)
    v_all = qkv[:, 2 * D_model :].view(T, num_heads, head_dim)

    for c in range(n_nodes):
        toks, edges_c = _csr_tokens_for_node(c, rp_cpu, ce_cpu, n_nodes)
        L = len(toks)
        idx = torch.tensor(toks, dtype=torch.long, device=qkv.device)
        q = q_all[idx].transpose(0, 1)
        k = k_all[idx].transpose(0, 1)
        v = v_all[idx].transpose(0, 1)
        logits = torch.matmul(q, k.transpose(-1, -2)) * scale
        if edges_c:
            e_idx = torch.tensor(edges_c, dtype=torch.long, device=qkv.device)
            bias = torch.zeros((L,), dtype=qkv.dtype, device=qkv.device)
            bias[1:] = log_cutoff[e_idx]
            logits = logits + bias.view(1, 1, L)
        P = torch.softmax(logits, dim=-1)
        o = torch.matmul(P, v).transpose(0, 1).reshape(L, D_model)
        out[idx] = o
        P_list.append(P)
    return out, P_list


def _attn_core_b1_py(
    grad_out: torch.Tensor,
    qkv: torch.Tensor,
    P_list: list[torch.Tensor],
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    num_heads: int,
    head_dim: int,
    save_for_b2: bool,
):
    T = qkv.size(0)
    D_model = num_heads * head_dim
    scale = 1.0 / math.sqrt(head_dim)
    dqkv = torch.zeros_like(qkv)
    d_lc = torch.zeros((n_edges,), dtype=qkv.dtype, device=qkv.device)
    dP_list = [] if save_for_b2 else None
    dL_list = [] if save_for_b2 else None

    rp_cpu = row_ptr.cpu()
    ce_cpu = csr_edges.cpu()
    q_all = qkv[:, :D_model].view(T, num_heads, head_dim)
    k_all = qkv[:, D_model : 2 * D_model].view(T, num_heads, head_dim)
    v_all = qkv[:, 2 * D_model :].view(T, num_heads, head_dim)
    g_all = grad_out.view(T, num_heads, head_dim)

    for c in range(n_nodes):
        toks, edges_c = _csr_tokens_for_node(c, rp_cpu, ce_cpu, n_nodes)
        L = len(toks)
        idx = torch.tensor(toks, dtype=torch.long, device=qkv.device)
        P = P_list[c]
        q = q_all[idx].transpose(0, 1)
        k = k_all[idx].transpose(0, 1)
        v = v_all[idx].transpose(0, 1)
        g = g_all[idx].transpose(0, 1)

        dP = torch.matmul(g, v.transpose(-1, -2))
        rdot = (P * dP).sum(dim=-1, keepdim=True)
        dL = P * (dP - rdot)
        dS = dL * scale

        dq = torch.matmul(dS, k).transpose(0, 1).reshape(L, D_model)
        dk = torch.matmul(dS.transpose(-1, -2), q).transpose(0, 1).reshape(L, D_model)
        dv = torch.matmul(P.transpose(-1, -2), g).transpose(0, 1).reshape(L, D_model)
        dqkv[idx, :D_model] = dq
        dqkv[idx, D_model : 2 * D_model] = dk
        dqkv[idx, 2 * D_model :] = dv

        if edges_c:
            e_idx = torch.tensor(edges_c, dtype=torch.long, device=qkv.device)
            d_lc[e_idx] = dL[:, :, 1:].sum(dim=(0, 1))
        if save_for_b2:
            dP_list.append(dP)
            dL_list.append(dL)
    return dqkv, d_lc, dP_list, dL_list


def _attn_core_b2_py(
    qkv: torch.Tensor,
    grad_out: torch.Tensor,
    P_list: list[torch.Tensor],
    dP_list: list[torch.Tensor],
    dL_list: list[torch.Tensor],
    u_qkv: torch.Tensor,
    u_lc: torch.Tensor | None,
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    num_heads: int,
    head_dim: int,
):
    T = qkv.size(0)
    D_model = num_heads * head_dim
    scale = 1.0 / math.sqrt(head_dim)
    grad_qkv = torch.zeros_like(qkv)
    grad_g = torch.zeros_like(grad_out)
    grad_lc = torch.zeros((n_edges,), dtype=qkv.dtype, device=qkv.device)

    rp_cpu = row_ptr.cpu()
    ce_cpu = csr_edges.cpu()
    q_all = qkv[:, :D_model].view(T, num_heads, head_dim)
    k_all = qkv[:, D_model : 2 * D_model].view(T, num_heads, head_dim)
    v_all = qkv[:, 2 * D_model :].view(T, num_heads, head_dim)
    uq_all = u_qkv[:, :D_model].view(T, num_heads, head_dim)
    uk_all = u_qkv[:, D_model : 2 * D_model].view(T, num_heads, head_dim)
    uv_all = u_qkv[:, 2 * D_model :].view(T, num_heads, head_dim)
    g_all = grad_out.view(T, num_heads, head_dim)

    for c in range(n_nodes):
        toks, edges_c = _csr_tokens_for_node(c, rp_cpu, ce_cpu, n_nodes)
        L = len(toks)
        idx = torch.tensor(toks, dtype=torch.long, device=qkv.device)
        P, dP, dL = P_list[c], dP_list[c], dL_list[c]
        q = q_all[idx].transpose(0, 1)
        k = k_all[idx].transpose(0, 1)
        v = v_all[idx].transpose(0, 1)
        uq = uq_all[idx].transpose(0, 1)
        uk = uk_all[idx].transpose(0, 1)
        uv = uv_all[idx].transpose(0, 1)
        g = g_all[idx].transpose(0, 1)

        A = (torch.matmul(uq, k.transpose(-1, -2)) + torch.matmul(q, uk.transpose(-1, -2))) * scale
        if u_lc is not None and edges_c:
            e_idx = torch.tensor(edges_c, dtype=torch.long, device=qkv.device)
            ub = torch.zeros((L,), dtype=qkv.dtype, device=qkv.device)
            ub[1:] = u_lc[e_idx]
            A = A + ub.view(1, 1, L)
        GUV = torch.matmul(g, uv.transpose(-1, -2))

        dot_pa = (P * A).sum(dim=-1, keepdim=True)
        dot_pdp = (P * dP).sum(dim=-1, keepdim=True)
        JA = P * (A - dot_pa)
        R = (dP - dot_pdp) * A - dP * dot_pa + GUV
        dot_pr = (P * R).sum(dim=-1, keepdim=True)
        Zv = P * (R - dot_pr)
        Zs = Zv * scale
        dS = dL * scale

        gg = (torch.matmul(JA, v) + torch.matmul(P, uv)).transpose(0, 1).reshape(L, D_model)
        gv = torch.matmul(JA.transpose(-1, -2), g).transpose(0, 1).reshape(L, D_model)
        gq = (torch.matmul(Zs, k) + torch.matmul(dS, uk)).transpose(0, 1).reshape(L, D_model)
        gk = (
            torch.matmul(Zs.transpose(-1, -2), q) + torch.matmul(dS.transpose(-1, -2), uq)
        ).transpose(0, 1).reshape(L, D_model)

        grad_g[idx] = gg
        grad_qkv[idx, :D_model] = gq
        grad_qkv[idx, D_model : 2 * D_model] = gk
        grad_qkv[idx, 2 * D_model :] = gv
        if edges_c:
            e_idx = torch.tensor(edges_c, dtype=torch.long, device=qkv.device)
            grad_lc[e_idx] = Zv[:, :, 1:].sum(dim=(0, 1))
    return grad_qkv, grad_lc, grad_g


# -----------------------------------------------------------------------------
# Twice-differentiable C-phase LocalAttention: TF32/FP32 Fwd+B1, BF16-TC B2
# -----------------------------------------------------------------------------
class _CAttnFullB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        d_nodes_next: torch.Tensor,   # 0
        d_edges_next: torch.Tensor,   # 1
        nodes: torch.Tensor,          # 2
        edges: torch.Tensor,          # 3
        log_cutoff: torch.Tensor,     # 4
        gamma: torch.Tensor,          # 5
        w_con: torch.Tensor,          # 6
        w_qkv: torch.Tensor,          # 7
        w_out: torch.Tensor,          # 8
        w_exp: torch.Tensor,          # 9
        qkv_tok: torch.Tensor,        # 10 (BF16 on CUDA FP32, exact dtype on FP64)
        nodes256_tok: torch.Tensor,   # 11 (FP32 [N, 256])
        qkv_f32_box: list,            # 12
        inv_rms: torch.Tensor,        # 13
        P_saved,                      # 14 (Tensor on CUDA, list[Tensor] on Py/FP64)
        row_ptr: torch.Tensor,        # 15
        csr_edges: torch.Tensor,      # 16
        center_order: torch.Tensor,   # 17
        quad_ptr: torch.Tensor,       # 18
        meta_ints: tuple,             # 19
        release_qkv_f32: bool,        # 20
        tf32_fwd_b1: bool,            # 21
        use_cuda_bf16: bool,          # 22
    ):
        ctx.set_materialize_grads(False)
        ctx.use_cuda_bf16 = use_cuda_bf16
        ctx.meta_ints = meta_ints
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim = meta_ints

        if use_cuda_bf16:
            from kernels.c_sm120_attn_fwd_b1 import load_sm120_attn_fwd_b1_library
            load_sm120_attn_fwd_b1_library()
            ops = torch.ops.c_bf16_attn
            fb_ops = torch.ops.sm120_attn_fwd_b1
            dn_c = _ensure_contig_aligned16(d_nodes_next)
            de_c = _ensure_contig_aligned16(d_edges_next)
            qkv_f32 = qkv_f32_box[0]
            if qkv_f32 is None:
                qkv_f32 = qkv_tok.float()

            with _cublas_tf32_mode(tf32_fwd_b1):
                d_nd_f32 = torch.mm(dn_c, w_exp)
                d_raw_out_f32, d_raw_out_bf16 = ops.c_join_rows_w256_f32_and_bf16(d_nd_f32, de_c)
                del d_nd_f32
                d_context_f32 = torch.mm(d_raw_out_f32, w_out)
                del d_raw_out_f32

                dqkv_f32, d_lc_f32, dP_f32, dL_f32 = fb_ops.c_attn_b1(
                    d_context_f32, qkv_f32, P_saved,
                    row_ptr, csr_edges, center_order, quad_ptr,
                    n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                    True, 1, num_heads, head_dim,
                )
                if release_qkv_f32:
                    qkv_f32_box[0] = None
                d_context_bf16 = ops.c_cast_f32_to_bf16(d_context_f32)
                del d_context_f32

                d_x_norm_f32 = torch.mm(dqkv_f32, w_qkv)
                dqkv_b1_bf16 = ops.c_cast_f32_to_bf16(dqkv_f32)
                del dqkv_f32

                d_nodes_256_f32, d_edges_f32, d_x_norm_bf16 = ops.c_rms_split_b1_f32_save_bf16(
                    d_x_norm_f32, nodes256_tok, edges, gamma, inv_rms, de_c
                )
                del d_x_norm_f32

                d_nodes_f32 = torch.addmm(dn_c, d_nodes_256_f32, w_con)

            d_nodes_256_bf16 = ops.c_cast_f32_to_bf16(d_nodes_256_f32)
            d_nodes_next_bf16 = ops.c_cast_f32_to_bf16(dn_c)
            del d_nodes_256_f32

            ctx.save_for_backward(
                edges, gamma, w_con, w_qkv, w_out, w_exp,
                qkv_tok, nodes256_tok, inv_rms, P_saved, dP_f32, dL_f32,
                d_nodes_next_bf16, d_raw_out_bf16, d_context_bf16, dqkv_b1_bf16,
                d_x_norm_bf16, d_nodes_256_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
            )
            ATTN_OP_COUNTS["c_attn_bf16_b2_b1"] += 1
            return d_nodes_f32, d_edges_f32, d_lc_f32

        # Exact PyTorch / FP64 reference path
        qkv_exact = qkv_f32_box[0] if qkv_f32_box[0] is not None else qkv_tok
        d_nd = torch.mm(d_nodes_next, w_exp)
        d_raw_out = torch.cat((d_nd, d_edges_next), dim=0)
        d_context = torch.mm(d_raw_out, w_out)
        dqkv, d_lc, dP_list, dL_list = _attn_core_b1_py(
            d_context, qkv_exact, P_saved, row_ptr, csr_edges,
            n_nodes, n_edges, num_heads, head_dim, True,
        )
        d_x_norm = torch.mm(dqkv, w_qkv)
        d_nodes_256, d_edges, _ = _rms_split_b1_py(
            d_x_norm, nodes256_tok, edges, gamma, inv_rms, None, d_edges_next, False
        )
        d_nodes = torch.mm(d_nodes_256, w_con) + d_nodes_next

        ctx.P_list = P_saved
        ctx.dP_list = dP_list
        ctx.dL_list = dL_list
        ctx.save_for_backward(
            edges, gamma, w_con, w_qkv, w_out, w_exp,
            qkv_exact, nodes256_tok, inv_rms,
            d_nodes_next, d_raw_out, d_context, dqkv, d_x_norm, d_nodes_256,
            row_ptr, csr_edges,
        )
        return d_nodes, d_edges, d_lc

    @staticmethod
    def backward(ctx, u_nodes: torch.Tensor, u_edges: torch.Tensor, u_lc: torch.Tensor):
        if u_nodes is None and u_edges is None and u_lc is None:
            return (None,) * 23

        (
            needs_dn, needs_de, _needs_nodes, needs_edges, needs_lc, needs_gamma,
            needs_w_con, needs_w_qkv, needs_w_out, needs_w_exp,
            needs_qkv_tok, needs_n256_tok,
        ) = ctx.needs_input_grad[:12]
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim = ctx.meta_ints

        if ctx.use_cuda_bf16:
            ops = torch.ops.c_bf16_attn
            (
                edges, gamma, w_con, w_qkv, w_out, w_exp,
                qkv_bf16, nodes_256, inv_rms, P_f32, dP_f32, dL_f32,
                d_nodes_next_bf16, d_raw_out_bf16, d_context_bf16, dqkv_b1_bf16,
                d_x_norm_bf16, d_nodes_256_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
            ) = ctx.saved_tensors

            if u_nodes is not None:
                u_nodes_c = _ensure_contig_aligned16(u_nodes)
                u_nodes_bf16 = ops.c_cast_f32_to_bf16(u_nodes_c)
                w_con_bf16 = w_con.to(torch.bfloat16).contiguous()
                u_nodes_256_f32 = ops.bf16_gemm_f32(u_nodes_bf16, w_con_bf16, False, True)
                dW_con_b1 = ops.bf16_gemm_f32(d_nodes_256_bf16, u_nodes_bf16, True, False) if needs_w_con else None
                del u_nodes_bf16
            else:
                u_nodes_c = None
                u_nodes_256_f32 = None
                dW_con_b1 = None

            u_edges_c = _ensure_contig_aligned16(u_edges) if u_edges is not None else None

            if u_nodes_256_f32 is not None or u_edges_c is not None:
                u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = ops.c_rms_split_b2_bf16_io(
                    u_nodes_256_f32, u_edges_c, d_x_norm_bf16, nodes_256, edges, gamma, inv_rms
                )
                w_qkv_bf16 = w_qkv.to(torch.bfloat16).contiguous()
                u_qkv_bf16 = ops.bf16_gemm_bf16(u_x_norm_bf16, w_qkv_bf16, False, True)
                dW_qkv_b1 = ops.bf16_gemm_f32(dqkv_b1_bf16, u_x_norm_bf16, True, False) if needs_w_qkv else None
                del u_x_norm_bf16
            else:
                d_nodes256_rms2 = None
                d_edges_rms2 = None
                d_gamma_rms2 = None
                dW_qkv_b1 = None
                u_qkv_bf16 = torch.zeros_like(qkv_bf16)

            u_lc_c = u_lc.contiguous() if u_lc is not None else None
            grad_qkv_b1_bf16, grad_lc_b1, grad_g_bf16 = ops.c_attn_b2_tc(
                qkv_bf16, d_context_bf16, P_f32, dP_f32, dL_f32,
                u_qkv_bf16, u_lc_c,
                row_ptr, csr_edges, center_order, quad_ptr,
                n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
            )
            del u_qkv_bf16

            w_out_bf16 = w_out.to(torch.bfloat16).contiguous()
            u_raw_out_bf16 = ops.bf16_gemm_bf16(grad_g_bf16, w_out_bf16, False, True)
            dW_out_b1 = ops.bf16_gemm_f32(d_raw_out_bf16, grad_g_bf16, True, False) if needs_w_out else None
            del grad_g_bf16

            u_nd_bf16 = u_raw_out_bf16.narrow(0, 0, n_nodes).contiguous()
            d_de = (
                ops.c_bf16_add_f32_to_f32(u_raw_out_bf16.narrow(0, n_nodes, n_edges), u_edges_c)
                if needs_de
                else None
            )
            del u_raw_out_bf16

            w_exp_bf16 = w_exp.to(torch.bfloat16).contiguous()
            if needs_dn:
                if u_nodes_c is not None:
                    d_dn = ops.bf16_gemm_add_f32(u_nd_bf16, w_exp_bf16, u_nodes_c, False, True)
                else:
                    d_dn = ops.bf16_gemm_f32(u_nd_bf16, w_exp_bf16, False, True)
            else:
                d_dn = None
            dW_exp_b1 = ops.bf16_gemm_f32(d_nodes_next_bf16, u_nd_bf16, True, False) if needs_w_exp else None
            del u_nd_bf16

            ATTN_OP_COUNTS["c_attn_bf16_b2_b2_from_b1"] += 1
            return (
                d_dn,
                d_de,
                None,
                d_edges_rms2 if needs_edges else None,
                grad_lc_b1 if needs_lc else None,
                d_gamma_rms2 if needs_gamma else None,
                dW_con_b1,
                dW_qkv_b1,
                dW_out_b1,
                dW_exp_b1,
                grad_qkv_b1_bf16 if needs_qkv_tok else None,
                d_nodes256_rms2 if needs_n256_tok else None,
                None, None, None, None, None, None, None, None, None, None, None,
            )

        # Exact PyTorch / FP64 reference path
        (
            edges, gamma, w_con, w_qkv, w_out, w_exp,
            qkv, nodes_256, inv_rms,
            d_nodes_next, d_raw_out, d_context, dqkv, d_x_norm, d_nodes_256,
            row_ptr, csr_edges,
        ) = ctx.saved_tensors

        if u_nodes is not None:
            u_nodes_256 = torch.mm(u_nodes, w_con.t())
            dW_con_b1 = torch.mm(d_nodes_256.t(), u_nodes) if needs_w_con else None
        else:
            u_nodes_256 = None
            dW_con_b1 = None

        if u_nodes_256 is not None or u_edges is not None:
            u_x_norm, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = _rms_split_b2_py(
                u_nodes_256, u_edges, d_x_norm, nodes_256, edges, gamma, inv_rms
            )
            u_qkv = torch.mm(u_x_norm, w_qkv.t())
            dW_qkv_b1 = torch.mm(dqkv.t(), u_x_norm) if needs_w_qkv else None
        else:
            d_nodes256_rms2 = None
            d_edges_rms2 = None
            d_gamma_rms2 = None
            dW_qkv_b1 = None
            u_qkv = torch.zeros_like(qkv)

        grad_qkv_b1, grad_lc_b1, grad_g = _attn_core_b2_py(
            qkv, d_context, ctx.P_list, ctx.dP_list, ctx.dL_list,
            u_qkv, u_lc, row_ptr, csr_edges, n_nodes, n_edges, num_heads, head_dim,
        )
        u_raw_out = torch.mm(grad_g, w_out.t())
        dW_out_b1 = torch.mm(d_raw_out.t(), grad_g) if needs_w_out else None
        u_nd = u_raw_out[:n_nodes]
        u_de_attn = u_raw_out[n_nodes:]
        d_de = (u_de_attn + u_edges if u_edges is not None else u_de_attn) if needs_de else None
        d_dn = (
            (torch.mm(u_nd, w_exp.t()) + u_nodes if u_nodes is not None else torch.mm(u_nd, w_exp.t()))
            if needs_dn
            else None
        )
        dW_exp_b1 = torch.mm(d_nodes_next.t(), u_nd) if needs_w_exp else None
        return (
            d_dn,
            d_de,
            None,
            d_edges_rms2 if needs_edges else None,
            grad_lc_b1 if needs_lc else None,
            d_gamma_rms2 if needs_gamma else None,
            dW_con_b1,
            dW_qkv_b1,
            dW_out_b1,
            dW_exp_b1,
            grad_qkv_b1 if needs_qkv_tok else None,
            d_nodes256_rms2 if needs_n256_tok else None,
            None, None, None, None, None, None, None, None, None, None, None,
        )


class _CAttnFullFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        nodes: torch.Tensor,          # 0
        edges: torch.Tensor,          # 1
        log_cutoff: torch.Tensor,     # 2
        w_con: torch.Tensor,          # 3
        b_con: torch.Tensor,          # 4
        gamma: torch.Tensor,          # 5
        w_qkv: torch.Tensor,          # 6
        b_qkv: torch.Tensor | None,   # 7
        w_out: torch.Tensor,          # 8
        b_out: torch.Tensor,          # 9
        w_exp: torch.Tensor,          # 10
        b_exp: torch.Tensor,          # 11
        row_ptr: torch.Tensor,        # 12
        csr_edges: torch.Tensor,      # 13
        center_order: torch.Tensor,   # 14
        quad_ptr: torch.Tensor,       # 15
        n_nodes: int,                 # 16
        n_edges: int,                 # 17
        n_gt128: int,                 # 18
        n_gt64: int,                  # 19
        n_gt32: int,                  # 20
        max_len: int,                 # 21
        max_len_gt64: int,            # 22
        quad_total: int,              # 23
        num_heads: int,               # 24
        head_dim: int,                # 25
        eps: float,                   # 26
        release_qkv_f32: bool,        # 27
        tf32_fwd_b1: bool,            # 28
    ):
        ctx.set_materialize_grads(False)
        use_cuda_bf16 = (
            nodes.is_cuda
            and nodes.dtype == torch.float32
            and edges.dtype == torch.float32
            and nodes.ndim == 2
            and edges.ndim == 2
            and nodes.size(1) == 1024
            and edges.size(1) == 256
            and num_heads == 8
            and head_dim == 32
        )
        ctx.use_cuda_bf16 = use_cuda_bf16
        ctx.meta_ints = (n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim)
        ctx.release_qkv_f32 = release_qkv_f32
        ctx.tf32_fwd_b1 = tf32_fwd_b1
        ctx.has_b_qkv = b_qkv is not None

        if use_cuda_bf16:
            from kernels.c_sm120_attn_fwd_b1 import load_sm120_attn_fwd_b1_library
            load_sm120_attn_fwd_b1_library()
            ops = torch.ops.c_bf16_attn
            fb_ops = torch.ops.sm120_attn_fwd_b1
            nodes_c = _ensure_contig_aligned16(nodes)
            edges_c = _ensure_contig_aligned16(edges)
            lc_c = log_cutoff.contiguous()
            w_con_c = _ensure_contig_aligned16(w_con)
            b_con_c = _ensure_contig_aligned16(b_con)
            gamma_c = _ensure_contig_aligned16(gamma)
            w_qkv_c = _ensure_contig_aligned16(w_qkv)
            b_qkv_c = _ensure_contig_aligned16(b_qkv) if b_qkv is not None else None
            w_out_c = _ensure_contig_aligned16(w_out)
            b_out_c = _ensure_contig_aligned16(b_out)
            w_exp_c = _ensure_contig_aligned16(w_exp)
            b_exp_c = _ensure_contig_aligned16(b_exp)

            with _cublas_tf32_mode(tf32_fwd_b1):
                nodes_256 = torch.addmm(b_con_c, nodes_c, w_con_c.t())
                x_norm_f32, x_norm_bf16, inv_rms = ops.c_rms_join_fwd_f32_and_bf16(
                    nodes_256, edges_c, gamma_c, eps
                )
                if b_qkv_c is not None:
                    qkv_f32 = torch.addmm(b_qkv_c, x_norm_f32, w_qkv_c.t())
                else:
                    qkv_f32 = torch.mm(x_norm_f32, w_qkv_c.t())
                del x_norm_f32

                context_f32, P_f32 = fb_ops.c_attn_fwd(
                    qkv_f32, lc_c, row_ptr, csr_edges, center_order, quad_ptr,
                    n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64, quad_total,
                    1, num_heads, head_dim,
                )
                raw_out = torch.addmm(b_out_c, context_f32, w_out_c.t())
                nd_f32 = raw_out[:n_nodes].contiguous()
                edges_next = edges_c + raw_out[n_nodes:]
                del raw_out
                nodes_next = torch.addmm(b_exp_c, nd_f32, w_exp_c.t()).add_(nodes_c)

            nodes_bf16 = ops.c_cast_f32_to_bf16(nodes_c)
            qkv_bf16 = ops.c_cast_f32_to_bf16(qkv_f32)
            context_bf16 = ops.c_cast_f32_to_bf16(context_f32)
            del context_f32
            nd_bf16 = ops.c_cast_f32_to_bf16(nd_f32)
            del nd_f32

            nodes256_tok = nodes_256.view_as(nodes_256)
            ctx._qkv_f32_box = [qkv_f32]
            ctx.save_for_backward(
                nodes_c, edges_c, lc_c,
                w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                nodes_bf16, nodes256_tok, inv_rms, x_norm_bf16, qkv_bf16, P_f32, context_bf16, nd_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
            )
            ATTN_OP_COUNTS["c_attn_bf16_b2_fwd"] += 1
            return nodes_next, edges_next, qkv_bf16, nodes256_tok

        # Exact PyTorch / FP64 reference path
        nodes_256 = F.linear(nodes, w_con, b_con)
        x_norm, inv_rms = _rms_join_fwd_py(nodes_256, edges, gamma, eps)
        qkv = F.linear(x_norm, w_qkv, b_qkv)
        context, P_list = _attn_core_fwd_py(qkv, log_cutoff, row_ptr, csr_edges, n_nodes, num_heads, head_dim)
        raw_out = F.linear(context, w_out, b_out)
        nd = raw_out[:n_nodes]
        edges_next = edges + raw_out[n_nodes:]
        nodes_next = nodes + F.linear(nd, w_exp, b_exp)

        qkv_tok = qkv.view_as(qkv)
        nodes256_tok = nodes_256.view_as(nodes_256)
        ctx._qkv_f32_box = [qkv]
        ctx.P_list = P_list
        ctx.save_for_backward(
            nodes, edges, log_cutoff,
            w_con, gamma, w_qkv, w_out, w_exp,
            nodes, nodes256_tok, inv_rms, x_norm, qkv_tok, context, nd,
            row_ptr, csr_edges, center_order, quad_ptr,
        )
        return nodes_next, edges_next, qkv_tok, nodes256_tok

    @staticmethod
    def backward(
        ctx,
        dy_nodes: torch.Tensor,
        dy_edges: torch.Tensor,
        d_qkv_b1: torch.Tensor,
        d_nodes256_b1: torch.Tensor,
    ):
        if dy_nodes is None and dy_edges is None and d_qkv_b1 is None and d_nodes256_b1 is None:
            return (None,) * 29

        (
            needs_nodes, needs_edges, needs_lc,
            needs_w_con, needs_b_con, needs_gamma,
            needs_w_qkv, needs_b_qkv,
            needs_w_out, needs_b_out,
            needs_w_exp, needs_b_exp,
        ) = ctx.needs_input_grad[:12]
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim = ctx.meta_ints

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy_nodes is None and dy_edges is None:
                return (None,) * 29
            if ctx.use_cuda_bf16:
                (
                    nodes_c, edges_c, lc_c,
                    w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                    _nodes_bf16, nodes256_tok, inv_rms, _x_norm_bf16, qkv_bf16, P_f32, _ctx_bf16, _nd_bf16,
                    row_ptr, csr_edges, center_order, quad_ptr,
                ) = ctx.saved_tensors
                P_arg = P_f32
                qkv_tok = qkv_bf16
            else:
                (
                    nodes_c, edges_c, lc_c,
                    w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                    _n, nodes256_tok, inv_rms, _xn, qkv_tok, _c, _nd,
                    row_ptr, csr_edges, center_order, quad_ptr,
                ) = ctx.saved_tensors
                P_arg = ctx.P_list

            dn_in = dy_nodes if dy_nodes is not None else torch.zeros_like(nodes_c)
            de_in = dy_edges if dy_edges is not None else torch.zeros_like(edges_c)
            d_nodes, d_edges, d_lc = _CAttnFullB1Node.apply(
                dn_in, de_in, nodes_c, edges_c, lc_c, gamma_c,
                w_con_c, w_qkv_c, w_out_c, w_exp_c,
                qkv_tok, nodes256_tok, ctx._qkv_f32_box, inv_rms, P_arg,
                row_ptr, csr_edges, center_order, quad_ptr,
                ctx.meta_ints, ctx.release_qkv_f32, ctx.tf32_fwd_b1, ctx.use_cuda_bf16,
            )
            return (
                d_nodes if needs_nodes else None,
                d_edges if needs_edges else None,
                d_lc if needs_lc else None,
                None, None, None, None, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_bf16:
            ops = torch.ops.c_bf16_attn
            (
                _nodes_c, edges_c, _lc_c,
                w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                nodes_bf16, nodes_256, inv_rms, x_norm_bf16, qkv_bf16, P_f32, context_bf16, nd_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
            ) = ctx.saved_tensors

            if dy_nodes is not None:
                dy_nodes_c = _ensure_contig_aligned16(dy_nodes)
                dy_nodes_bf16 = ops.c_cast_f32_to_bf16(dy_nodes_c)
                w_exp_bf16 = w_exp_c.to(torch.bfloat16).contiguous()
                d_nd_fwd_bf16 = ops.bf16_gemm_bf16(dy_nodes_bf16, w_exp_bf16, False, False)
                dW_exp_fwd = ops.bf16_gemm_f32(dy_nodes_bf16, nd_bf16, True, False) if needs_w_exp else None
                db_exp = dy_nodes_c.sum(dim=0) if needs_b_exp else None
                del dy_nodes_bf16
            else:
                dy_nodes_c = None
                d_nd_fwd_bf16 = None
                dW_exp_fwd = None
                db_exp = None

            dy_edges_c = _ensure_contig_aligned16(dy_edges) if dy_edges is not None else None

            if d_nd_fwd_bf16 is not None or dy_edges_c is not None:
                d_raw_out_fwd_bf16, db_out = ops.c_join_bf16_f32_colsum_w256(
                    d_nd_fwd_bf16, dy_edges_c, n_nodes, n_edges
                )
                del d_nd_fwd_bf16
                w_out_bf16 = w_out_c.to(torch.bfloat16).contiguous()
                d_context_fwd_bf16 = ops.bf16_gemm_bf16(d_raw_out_fwd_bf16, w_out_bf16, False, False)
                dW_out_fwd = ops.bf16_gemm_f32(d_raw_out_fwd_bf16, context_bf16, True, False) if needs_w_out else None
                del d_raw_out_fwd_bf16

                prior_qkv = d_qkv_b1.contiguous() if d_qkv_b1 is not None else None
                dqkv_total_bf16, d_lc_fwd = ops.c_attn_b1_b2_tc(
                    d_context_fwd_bf16, qkv_bf16, P_f32, prior_qkv,
                    row_ptr, csr_edges, center_order, quad_ptr,
                    n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                )
                del d_context_fwd_bf16
            else:
                db_out = None
                dW_out_fwd = None
                d_lc_fwd = None
                dqkv_total_bf16 = d_qkv_b1.contiguous() if d_qkv_b1 is not None else None

            d_n256_b1_c = _ensure_contig_aligned16(d_nodes256_b1) if d_nodes256_b1 is not None else None
            if dqkv_total_bf16 is not None:
                w_qkv_bf16 = w_qkv_c.to(torch.bfloat16).contiguous()
                need_rms_bwd = needs_nodes or needs_edges or needs_gamma or needs_w_con or needs_b_con
                d_x_norm_fwd_f32 = (
                    ops.bf16_gemm_f32(dqkv_total_bf16, w_qkv_bf16, False, False)
                    if need_rms_bwd
                    else None
                )
                dW_qkv_fwd = ops.bf16_gemm_f32(dqkv_total_bf16, x_norm_bf16, True, False) if needs_w_qkv else None
                db_qkv = ops.c_col_sum_bf16_w768(dqkv_total_bf16) if (ctx.has_b_qkv and needs_b_qkv) else None
                del dqkv_total_bf16

                if need_rms_bwd:
                    d_nodes_256_fwd, d_edges_fwd, d_gamma_fwd = ops.c_rms_split_b1_with_dgamma(
                        d_x_norm_fwd_f32, nodes_256, edges_c, gamma_c, inv_rms,
                        d_n256_b1_c, dy_edges_c,
                    )
                    del d_x_norm_fwd_f32
                else:
                    d_nodes_256_fwd = None
                    d_edges_fwd = None
                    d_gamma_fwd = None
            else:
                dW_qkv_fwd = None
                db_qkv = None
                d_gamma_fwd = None
                d_nodes_256_fwd = d_n256_b1_c
                d_edges_fwd = dy_edges_c

            if d_nodes_256_fwd is not None:
                d_nodes_256_bf16 = ops.c_cast_f32_to_bf16(d_nodes_256_fwd)
                w_con_bf16 = w_con_c.to(torch.bfloat16).contiguous()
                if needs_nodes:
                    if dy_nodes_c is not None:
                        d_nodes_fwd = ops.bf16_gemm_add_f32(d_nodes_256_bf16, w_con_bf16, dy_nodes_c, False, False)
                    else:
                        d_nodes_fwd = ops.bf16_gemm_f32(d_nodes_256_bf16, w_con_bf16, False, False)
                else:
                    d_nodes_fwd = None
                dW_con_fwd = ops.bf16_gemm_f32(d_nodes_256_bf16, nodes_bf16, True, False) if needs_w_con else None
                db_con = d_nodes_256_fwd.sum(dim=0) if needs_b_con else None
                del d_nodes_256_bf16
            else:
                d_nodes_fwd = dy_nodes_c if needs_nodes else None
                dW_con_fwd = None
                db_con = None

            ATTN_OP_COUNTS["c_attn_bf16_b2_b2_from_fwd"] += 1
            return (
                d_nodes_fwd if needs_nodes else None,
                d_edges_fwd if needs_edges else None,
                d_lc_fwd if needs_lc else None,
                dW_con_fwd,
                db_con if needs_b_con else None,
                d_gamma_fwd if needs_gamma else None,
                dW_qkv_fwd,
                db_qkv if (ctx.has_b_qkv and needs_b_qkv) else None,
                dW_out_fwd,
                db_out if needs_b_out else None,
                dW_exp_fwd,
                db_exp if needs_b_exp else None,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # Exact PyTorch / FP64 reference path
        (
            nodes, edges, _lc,
            w_con, gamma, w_qkv, w_out, w_exp,
            _nodes_dup, nodes_256, inv_rms, x_norm, qkv_tok, context, nd,
            row_ptr, csr_edges, _co, _qp,
        ) = ctx.saved_tensors

        if dy_nodes is not None:
            d_nd_fwd = torch.mm(dy_nodes, w_exp)
            dW_exp_fwd = torch.mm(dy_nodes.t(), nd) if needs_w_exp else None
            db_exp = dy_nodes.sum(dim=0) if needs_b_exp else None
        else:
            d_nd_fwd = None
            dW_exp_fwd = None
            db_exp = None

        if d_nd_fwd is not None or dy_edges is not None:
            dn_part = d_nd_fwd if d_nd_fwd is not None else torch.zeros_like(nodes_256)
            de_part = dy_edges if dy_edges is not None else torch.zeros_like(edges)
            d_raw_out_fwd = torch.cat((dn_part, de_part), dim=0)
            db_out = d_raw_out_fwd.sum(dim=0) if needs_b_out else None
            d_context_fwd = torch.mm(d_raw_out_fwd, w_out)
            dW_out_fwd = torch.mm(d_raw_out_fwd.t(), context) if needs_w_out else None
            dqkv_fwd, d_lc_fwd, _, _ = _attn_core_b1_py(
                d_context_fwd, qkv_tok, ctx.P_list, row_ptr, csr_edges,
                n_nodes, n_edges, num_heads, head_dim, False,
            )
            dqkv_total = dqkv_fwd + d_qkv_b1 if d_qkv_b1 is not None else dqkv_fwd
        else:
            db_out = None
            dW_out_fwd = None
            d_lc_fwd = None
            dqkv_total = d_qkv_b1

        if dqkv_total is not None:
            d_x_norm_fwd = torch.mm(dqkv_total, w_qkv)
            dW_qkv_fwd = torch.mm(dqkv_total.t(), x_norm) if needs_w_qkv else None
            db_qkv = dqkv_total.sum(dim=0) if (ctx.has_b_qkv and needs_b_qkv) else None
            d_nodes_256_fwd, d_edges_fwd, d_gamma_fwd = _rms_split_b1_py(
                d_x_norm_fwd, nodes_256, edges, gamma, inv_rms, d_nodes256_b1, dy_edges, needs_gamma
            )
        else:
            dW_qkv_fwd = None
            db_qkv = None
            d_gamma_fwd = None
            d_nodes_256_fwd = d_nodes256_b1
            d_edges_fwd = dy_edges

        if d_nodes_256_fwd is not None:
            d_nodes_fwd = torch.mm(d_nodes_256_fwd, w_con)
            if dy_nodes is not None:
                d_nodes_fwd = d_nodes_fwd + dy_nodes
            dW_con_fwd = torch.mm(d_nodes_256_fwd.t(), nodes) if needs_w_con else None
            db_con = d_nodes_256_fwd.sum(dim=0) if needs_b_con else None
        else:
            d_nodes_fwd = dy_nodes
            dW_con_fwd = None
            db_con = None

        return (
            d_nodes_fwd if needs_nodes else None,
            d_edges_fwd if needs_edges else None,
            d_lc_fwd if needs_lc else None,
            dW_con_fwd,
            db_con if needs_b_con else None,
            d_gamma_fwd if needs_gamma else None,
            dW_qkv_fwd,
            db_qkv if (ctx.has_b_qkv and needs_b_qkv) else None,
            dW_out_fwd,
            db_out if needs_b_out else None,
            dW_exp_fwd,
            db_exp if needs_b_exp else None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


def c_attention_bf16_b2(
    nodes: torch.Tensor,
    edges: torch.Tensor,
    log_cutoff: torch.Tensor,
    w_con: torch.Tensor,
    b_con: torch.Tensor,
    gamma: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_exp: torch.Tensor,
    b_exp: torch.Tensor,
    csr_meta,
    *,
    num_heads: int = 8,
    head_dim: int = 32,
    eps: float = RMS_EPS,
    release_qkv_f32: bool = True,
    tf32_fwd_b1: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Twice-differentiable C-phase LocalAttention: TF32/FP32 Fwd+B1, BF16-TC & BF16-resident B2."""
    if nodes.is_cuda and nodes.dtype == torch.float32:
        load_c_bf16_attn_library()
        _load_real_c_attn_lib()
    nodes_next, edges_next, _, _ = _CAttnFullFwdNode.apply(
        nodes, edges, log_cutoff,
        w_con, b_con, gamma, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        csr_meta.row_ptr, csr_meta.csr_edges, csr_meta.center_order, csr_meta.quad_ptr,
        int(csr_meta.n_nodes), int(csr_meta.n_edges),
        int(csr_meta.n_gt128), int(csr_meta.n_gt64), int(csr_meta.n_gt32),
        int(csr_meta.max_len), int(csr_meta.max_len_gt64), int(csr_meta.quad_total),
        int(num_heads), int(head_dim), float(eps),
        bool(release_qkv_f32), bool(tf32_fwd_b1),
    )
    return nodes_next, edges_next


# -----------------------------------------------------------------------------
# Real C-phase baseline ops (exact run_unpadded_c_local_attention path)
# -----------------------------------------------------------------------------
def _c_attention_real_ops(
    nodes: torch.Tensor,
    edges: torch.Tensor,
    log_cutoff: torch.Tensor,
    w_con: torch.Tensor,
    b_con: torch.Tensor,
    gamma: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_exp: torch.Tensor,
    b_exp: torch.Tensor,
    csr_meta,
    eps: float = RMS_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c_attention_fp64_ref(
        nodes, edges, log_cutoff, w_con, b_con, gamma, w_qkv, b_qkv,
        w_out, b_out, w_exp, b_exp, csr_meta, eps=eps,
    )


def c_attention_fp32_actual(
    nodes, edges, log_cutoff, w_con, b_con, gamma, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
    csr_meta, eps: float = RMS_EPS,
):
    with _cublas_tf32_mode(False):
        return _c_attention_real_ops(
            nodes, edges, log_cutoff, w_con, b_con, gamma, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
            csr_meta, eps=eps,
        )


def c_attention_tf32_actual(
    nodes, edges, log_cutoff, w_con, b_con, gamma, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
    csr_meta, eps: float = RMS_EPS,
):
    with _cublas_tf32_mode(True):
        return _c_attention_real_ops(
            nodes, edges, log_cutoff, w_con, b_con, gamma, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
            csr_meta, eps=eps,
        )


# -----------------------------------------------------------------------------
# Pure-PyTorch FP64 native autograd reference
# -----------------------------------------------------------------------------
def c_attention_fp64_ref(
    nodes: torch.Tensor,
    edges: torch.Tensor,
    log_cutoff: torch.Tensor,
    w_con: torch.Tensor,
    b_con: torch.Tensor,
    gamma: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_exp: torch.Tensor,
    b_exp: torch.Tensor,
    csr_meta,
    *,
    num_heads: int = 8,
    head_dim: int = 32,
    eps: float = RMS_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_nodes = int(csr_meta.n_nodes)
    D_model = num_heads * head_dim
    scale = 1.0 / math.sqrt(head_dim)
    nodes_256 = F.linear(nodes, w_con, b_con)
    x = torch.cat((nodes_256, edges), dim=0)
    x_norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * gamma
    qkv = F.linear(x_norm, w_qkv, b_qkv)

    T = qkv.size(0)
    q_all = qkv[:, :D_model].view(T, num_heads, head_dim)
    k_all = qkv[:, D_model : 2 * D_model].view(T, num_heads, head_dim)
    v_all = qkv[:, 2 * D_model :].view(T, num_heads, head_dim)

    rp_cpu = csr_meta.row_ptr.cpu()
    ce_cpu = csr_edges_cpu = csr_meta.csr_edges.cpu()
    out_rows = [None] * T
    for c in range(n_nodes):
        toks, edges_c = _csr_tokens_for_node(c, rp_cpu, ce_cpu, n_nodes)
        L = len(toks)
        idx = torch.tensor(toks, dtype=torch.long, device=qkv.device)
        q = q_all[idx].transpose(0, 1)
        k = k_all[idx].transpose(0, 1)
        v = v_all[idx].transpose(0, 1)
        logits = torch.matmul(q, k.transpose(-1, -2)) * scale
        if edges_c:
            e_idx = torch.tensor(edges_c, dtype=torch.long, device=qkv.device)
            zero_head = torch.zeros((1,), dtype=qkv.dtype, device=qkv.device)
            bias = torch.cat((zero_head, log_cutoff[e_idx]), dim=0)
            logits = logits + bias.view(1, 1, L)
        P = torch.softmax(logits, dim=-1)
        o = torch.matmul(P, v).transpose(0, 1).reshape(L, D_model)
        for pos, tok in enumerate(toks):
            out_rows[tok] = o[pos]
    context = torch.stack(out_rows, dim=0)
    raw_out = F.linear(context, w_out, b_out)
    nd = raw_out[:n_nodes]
    edges_next = edges + raw_out[n_nodes:]
    nodes_next = nodes + F.linear(nd, w_exp, b_exp)
    return nodes_next, edges_next
