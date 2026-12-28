"""NC LocalAttention full-block implementations for variants (a), (b), (c), (d), plus FP64 ref.

Full NC LocalAttention math (D_node=1024, D_edge=256, H=8, Dh=32):
  nodes_256         = nodes @ W_con^T + b_con                         [N, 1024] -> [N, 256]
  x_norm, inv_rms   = RMSNorm(cat(nodes_256, edges), W_norm, eps)     [T, 256], T = N + E
  qkv               = x_norm @ W_qkv^T + b_qkv                        [T, 768]
  context, stats    = LocalAttn(qkv, log_cutoff, CSR)                 [T, 256]
  nd, edges_next    = split_edge_res(context @ W_out^T + b_out, edges) [N, 256], [E, 256]
  nodes_next        = nodes + (nd @ W_exp^T + b_exp)                  [N, 1024]

Variants:
  (a) fp32_actual        : Reference FP32 local attention
  (b) tf32_actual        : Reference TF32 local attention
  (c) bf16_proj_only     : BF16-I/O FP32-internal attention core + BF16 projections & saved x_norm/context
  (d) bf16_resident_full : Full BF16-resident attention: BF16-I/O attention core kernels (100% FP32
                           internal softmax/dot/VJP math), BF16 x_norm/qkv/context/d_out/d_context/dqkv/d_x_norm,
                           FP32 master weights, FP32 RMSNorm/bias/norm reductions, FP32 residual streams.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .triton_attn_projs import (
    fused_attn_out_bias_split_res_fwd,
    fused_qkv_bias_fwd,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

RMS_EPS = float(torch.finfo(torch.float32).eps)
VARIANTS = ("fp32_actual", "tf32_actual", "bf16_proj_only", "bf16_resident_full")

# Analytic per-token (T = N + E) DRAM bytes moved across edge/token-row operations (fwd + bwd).
# Excludes tiny weight matrices (<2 MB) and small N-row node_contract/node_expand (<20 MB).
BYTES_PER_TOKEN = {
    "fp32_actual":        {"fwd": 15428, "bwd": 29764, "total": 45192},
    "tf32_actual":        {"fwd": 15428, "bwd": 29764, "total": 45192},
    "bf16_proj_only":     {"fwd": 13380, "bwd": 23620, "total": 37000},
    "bf16_resident_full": {"fwd":  8260, "bwd": 16452, "total": 24712},
}

# Saved activation bytes per token (T = N + E) retained from forward to backward:
# edges(1024) + inv_rms(4) + stats(64) + x_norm + qkv + context
SAVED_BYTES_PER_TOKEN = {
    "fp32_actual":        1024 + 4 + 64 + 1024 + 3072 + 1024,  # 6,212 B/tok
    "tf32_actual":        1024 + 4 + 64 + 1024 + 3072 + 1024,  # 6,212 B/tok
    "bf16_proj_only":     1024 + 4 + 64 +  512 + 3072 +  512,  # 5,188 B/tok (-16%)
    "bf16_resident_full": 1024 + 4 + 64 +  512 + 1536 +  512,  # 3,652 B/tok (-41%)
}

_BF16_ATTN_LOADED = False
_LOADED = False

OP_COUNTS: dict[str, int] = {
    "bf16_full_fwd": 0,
    "bf16_full_bwd": 0,
    "bf16_proj_fwd": 0,
    "bf16_proj_bwd": 0,
}


def load_bf16_attention_library() -> None:
    """Load ONLY libbf16_attention.so (idempotent; safe when training runtime already loaded nc-unpadded-attention)."""
    global _BF16_ATTN_LOADED
    if _BF16_ATTN_LOADED:
        return
    if not (hasattr(torch.ops, "bf16_attention") and hasattr(torch.ops.bf16_attention, "attn_fwd_bf16io")):
        so_new = HERE / "libbf16_attention.so"
        if not so_new.is_file():
            raise FileNotFoundError(f"Missing {so_new}; run build.py first")
        torch.ops.load_library(str(so_new))
    _BF16_ATTN_LOADED = True


def get_bf16_attention_stats() -> dict[str, int]:
    """Return fwd/bwd op counts for bf16_full and bf16_proj."""
    return dict(OP_COUNTS)


def _ensure_contig_aligned16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if (t.data_ptr() & 15) != 0:
        t = t.clone()
    return t


@dataclass
class CSRMeta:
    n_nodes: int
    n_edges: int
    row_ptr: torch.Tensor
    csr_edges: torch.Tensor
    center_order: torch.Tensor
    log_cutoff: torch.Tensor
    n_gt128: int
    n_gt64: int
    n_gt32: int
    max_len: int
    max_len_gt64: int

    def to(self, device: torch.device) -> "CSRMeta":
        return CSRMeta(
            n_nodes=self.n_nodes,
            n_edges=self.n_edges,
            row_ptr=self.row_ptr.to(device).contiguous(),
            csr_edges=self.csr_edges.to(device).contiguous(),
            center_order=self.center_order.to(device).contiguous(),
            log_cutoff=self.log_cutoff.to(device).contiguous(),
            n_gt128=self.n_gt128,
            n_gt64=self.n_gt64,
            n_gt32=self.n_gt32,
            max_len=self.max_len,
            max_len_gt64=self.max_len_gt64,
        )


def make_synthetic_csr(
    n_nodes: int,
    target_edges: int,
    *,
    seed: int = 42,
    include_streaming: bool = True,
) -> CSRMeta:
    """Build realistic E113-like CSR neighborhoods covering all 4 kernel buckets (w32, w64, w128, >128).

    Every edge e in [0, E) appears in exactly one center's neighborhood (partition by center node),
    matching LocalRecipeProcessor's unpadded CSR layout.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    avg_deg = max(4.0, float(target_edges) / max(1, n_nodes))

    # Log-normal-like realistic degree spread around avg_deg (~38.4 in E113 OMat24)
    raw = torch.exp(torch.randn(n_nodes, generator=g) * 0.42)
    degs = torch.clamp((raw * (avg_deg / raw.mean().item())).round().to(torch.int64), min=2, max=160)

    # Guarantee coverage of all 4 kernel buckets when n_nodes >= 16 and include_streaming is True
    if include_streaming and n_nodes >= 16:
        n_stream = max(1, min(n_nodes // 40, 12))
        n_b128 = max(2, min(n_nodes // 15, 60))
        n_b64 = max(2, min(n_nodes // 3, n_nodes - n_stream - n_b128 - 2))
        degs[:n_stream] = torch.randint(130, 156, (n_stream,), generator=g)
        degs[n_stream : n_stream + n_b128] = torch.randint(68, 120, (n_b128,), generator=g)
        degs[n_stream + n_b128 : n_stream + n_b128 + n_b64] = torch.randint(34, 62, (n_b64,), generator=g)
        # Ensure remainder includes <=31 deg (L<=32)
        rem_start = n_stream + n_b128 + n_b64
        if rem_start < n_nodes:
            degs[rem_start:] = torch.clamp(degs[rem_start:], min=4, max=30)

    # Adjust degrees gently so sum(degs) == target_edges while preserving all 4 bucket invariants
    protected_lo = {}
    protected_hi = {}
    if include_streaming and n_nodes >= 16:
        n_stream = max(1, min(n_nodes // 40, 12))
        n_b128 = max(2, min(n_nodes // 15, 60))
        n_b64 = max(2, min(n_nodes // 3, n_nodes - n_stream - n_b128 - 2))
        # Pin at least 1..2 representative nodes per bucket inside their bucket bounds
        for c in range(0, n_stream):
            protected_lo[c], protected_hi[c] = 129, 158
        for c in range(n_stream, n_stream + min(2, n_b128)):
            protected_lo[c], protected_hi[c] = 65, 127
        for c in range(n_stream + n_b128, n_stream + n_b128 + min(2, n_b64)):
            protected_lo[c], protected_hi[c] = 33, 63
        for c in range(n_nodes - 2, n_nodes):
            protected_lo[c], protected_hi[c] = 3, 30

    diff = int(target_edges - int(degs.sum().item()))
    if diff != 0:
        order = torch.randperm(n_nodes, generator=g)
        step = 1 if diff > 0 else -1
        rem = abs(diff)
        idx = 0
        while rem > 0 and idx < n_nodes * 60:
            c = int(order[idx % n_nodes].item())
            idx += 1
            lo = protected_lo.get(c, 3)
            hi = protected_hi.get(c, 158)
            if step < 0 and degs[c] <= lo:
                continue
            if step > 0 and degs[c] >= hi:
                continue
            degs[c] += step
            rem -= 1

    n_edges = int(degs.sum().item())
    row_ptr = torch.zeros(n_nodes + 1, dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(degs, dim=0, dtype=torch.int32)
    # Random permutation of edges so gather access pattern matches real graphs
    csr_edges = torch.randperm(n_edges, generator=g, dtype=torch.int32)

    lens = degs + 1  # center token + deg neighbor edge tokens
    center_order = torch.argsort(lens, descending=True).to(torch.int32)
    n_gt128 = int((lens > 128).sum().item())
    n_gt64 = int((lens > 64).sum().item())
    n_gt32 = int((lens > 32).sum().item())
    max_len = int(lens.max().item()) if n_nodes > 0 else 0
    max_len_gt64 = int(lens[lens > 64].max().item()) if n_gt64 > 0 else 0

    # Smooth negative log_cutoff biases in [-3.5, 0.0] matching cosine cutoff behavior
    log_cutoff = -torch.rand(n_edges, generator=g, dtype=torch.float32) * 3.5

    return CSRMeta(
        n_nodes=n_nodes,
        n_edges=n_edges,
        row_ptr=row_ptr,
        csr_edges=csr_edges,
        center_order=center_order,
        log_cutoff=log_cutoff,
        n_gt128=n_gt128,
        n_gt64=n_gt64,
        n_gt32=n_gt32,
        max_len=max_len,
        max_len_gt64=max_len_gt64,
    )


def nc_attention_fp64_ref(
    nodes: torch.Tensor,
    edges: torch.Tensor,
    w_con: torch.Tensor, b_con: torch.Tensor,
    w_norm: torch.Tensor,
    w_qkv: torch.Tensor, b_qkv: torch.Tensor,
    w_out: torch.Tensor, b_out: torch.Tensor,
    w_exp: torch.Tensor, b_exp: torch.Tensor,
    csr: CSRMeta,
    eps: float = RMS_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 mathematical reference of NCLocalAttentionFullNode (CPU or CUDA)."""
    n_nodes = nodes.shape[0]
    nodes_256 = F.linear(nodes, w_con, b_con)
    joined = torch.cat([nodes_256, edges], dim=0)
    inv_rms = torch.rsqrt((joined * joined).mean(dim=-1, keepdim=True) + eps)
    x_norm = joined * inv_rms * w_norm
    qkv = F.linear(x_norm, w_qkv, b_qkv)

    # Exact local attention over each center c's CSR neighborhood
    rp = csr.row_ptr.tolist()
    ce = csr.csr_edges.tolist()
    lc = csr.log_cutoff.to(dtype=nodes.dtype, device=nodes.device)
    scale = 1.0 / (32.0 ** 0.5)
    context_rows = [None] * (n_nodes + csr.n_edges)
    context = torch.empty((n_nodes + csr.n_edges, 256), dtype=nodes.dtype, device=nodes.device)

    for c in range(n_nodes):
        s, e = rp[c], rp[c + 1]
        edge_ids = ce[s:e]
        tok_ids = [c] + [n_nodes + eid for eid in edge_ids]
        idx = torch.tensor(tok_ids, dtype=torch.long, device=nodes.device)
        tok_qkv = qkv.index_select(0, idx)  # [L, 768]
        q = tok_qkv[:, 0:256].view(-1, 8, 32).transpose(0, 1)    # [8, L, 32]
        k = tok_qkv[:, 256:512].view(-1, 8, 32).transpose(0, 1)  # [8, L, 32]
        v = tok_qkv[:, 512:768].view(-1, 8, 32).transpose(0, 1)  # [8, L, 32]
        bias = torch.zeros(len(tok_ids), dtype=nodes.dtype, device=nodes.device)
        if edge_ids:
            eidx = torch.tensor(edge_ids, dtype=torch.long, device=nodes.device)
            bias[1:] = lc.index_select(0, eidx)
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale + bias[None, None, :]
        probs = torch.softmax(logits, dim=-1)
        out = torch.matmul(probs, v).transpose(0, 1).contiguous().view(-1, 256)
        context.index_copy_(0, idx, out)

    raw_out = F.linear(context, w_out, b_out)
    nd = raw_out[:n_nodes]
    edges_next = edges + raw_out[n_nodes:]
    nodes_next = nodes + F.linear(nd, w_exp, b_exp)
    return nodes_next, edges_next


def _fp32_csr_attn_fwd(
    qkv_f32: torch.Tensor,
    log_cutoff: torch.Tensor,
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    """Exact FP32 CSR local attention core forward (used by bf16_proj FP32-core contract)."""
    rp = row_ptr.detach().cpu().tolist()
    ce = csr_edges.detach().cpu().tolist()
    scale = 1.0 / (32.0 ** 0.5)
    t_total = int(qkv_f32.size(0))
    with torch.amp.autocast(device_type=qkv_f32.device.type, enabled=False):
        qkv_f32 = qkv_f32.float()
        log_cutoff = log_cutoff.float()
        context = torch.empty((t_total, 256), dtype=torch.float32, device=qkv_f32.device)
        for c in range(n_nodes):
            s, e = rp[c], rp[c + 1]
            edge_ids = ce[s:e]
            tok_ids = [c] + [n_nodes + eid for eid in edge_ids]
            idx = torch.tensor(tok_ids, dtype=torch.long, device=qkv_f32.device)
            tok_qkv = qkv_f32.index_select(0, idx)
            q = tok_qkv[:, 0:256].view(-1, 8, 32).transpose(0, 1)
            k = tok_qkv[:, 256:512].view(-1, 8, 32).transpose(0, 1)
            v = tok_qkv[:, 512:768].view(-1, 8, 32).transpose(0, 1)
            bias = qkv_f32.new_zeros(len(tok_ids))
            if edge_ids:
                eidx = torch.tensor(edge_ids, dtype=torch.long, device=qkv_f32.device)
                bias[1:] = log_cutoff.index_select(0, eidx)
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale + bias[None, None, :]
            probs = torch.softmax(logits, dim=-1)
            out = torch.matmul(probs, v).transpose(0, 1).contiguous().view(-1, 256)
            context.index_copy_(0, idx, out)
        return context


def _fp32_csr_attn_b1(
    d_context_f32: torch.Tensor,
    qkv_f32: torch.Tensor,
    log_cutoff: torch.Tensor,
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    """Exact FP32 CSR local attention core backward (used by bf16_proj FP32-core contract)."""
    rp = row_ptr.detach().cpu().tolist()
    ce = csr_edges.detach().cpu().tolist()
    scale = 1.0 / (32.0 ** 0.5)
    t_total = int(qkv_f32.size(0))
    with torch.amp.autocast(device_type=qkv_f32.device.type, enabled=False), torch.enable_grad():
        qkv_f32 = qkv_f32.float()
        d_context_f32 = d_context_f32.float()
        log_cutoff = log_cutoff.float()
        dqkv = torch.zeros((t_total, 768), dtype=torch.float32, device=qkv_f32.device)
        for c in range(n_nodes):
            s, e = rp[c], rp[c + 1]
            edge_ids = ce[s:e]
            tok_ids = [c] + [n_nodes + eid for eid in edge_ids]
            idx = torch.tensor(tok_ids, dtype=torch.long, device=qkv_f32.device)
            tok_qkv = qkv_f32.index_select(0, idx).detach().requires_grad_(True)
            q = tok_qkv[:, 0:256].view(-1, 8, 32).transpose(0, 1)
            k = tok_qkv[:, 256:512].view(-1, 8, 32).transpose(0, 1)
            v = tok_qkv[:, 512:768].view(-1, 8, 32).transpose(0, 1)
            bias = qkv_f32.new_zeros(len(tok_ids))
            if edge_ids:
                eidx = torch.tensor(edge_ids, dtype=torch.long, device=qkv_f32.device)
                bias[1:] = log_cutoff.index_select(0, eidx)
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale + bias[None, None, :]
            probs = torch.softmax(logits, dim=-1)
            out = torch.matmul(probs, v).transpose(0, 1).contiguous().view(-1, 256)
            g_out = d_context_f32.index_select(0, idx)
            (g_tok,) = torch.autograd.grad(out, tok_qkv, g_out)
            dqkv.index_copy_(0, idx, g_tok)
    return dqkv


class _NCAttnBF16ProjOnlyFn(torch.autograd.Function):
    """Variant (c): FP32 attention core + BF16 projections & saved x_norm/context."""

    @staticmethod
    def forward(
        ctx,
        nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        log_cutoff, row_ptr, csr_edges, center_order,
        eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64,
    ):
        ctx.set_materialize_grads(False)
        bf_ops = torch.ops.bf16_attention
        nodes = _ensure_contig_aligned16(nodes)
        edges = _ensure_contig_aligned16(edges)
        w_norm = _ensure_contig_aligned16(w_norm)
        b_qkv = _ensure_contig_aligned16(b_qkv)
        b_out = _ensure_contig_aligned16(b_out)
        n_nodes = nodes.size(0)

        # Node contraction (small N rows -> native cuBLAS mode)
        nodes_256 = torch.addmm(b_con, nodes, w_con.t())
        # Fused RMSNorm join -> BF16 x_norm + FP32 inv_rms
        x_norm_bf16, inv_rms = bf_ops.rms_join_fwd_bf16(nodes_256, edges, w_norm, eps)

        w_qkv_bf16 = w_qkv.to(torch.bfloat16).contiguous()
        w_out_bf16 = w_out.to(torch.bfloat16).contiguous()

        # QKV GEMM: reads BF16 x_norm, writes FP32 qkv directly for FP32 attention core
        qkv_f32 = fused_qkv_bias_fwd(x_norm_bf16, w_qkv_bf16, b_qkv, out_bf16=False)
        context_f32 = _fp32_csr_attn_fwd(qkv_f32, log_cutoff, row_ptr, csr_edges, n_nodes)
        context_bf16 = bf_ops.cast_f32_to_bf16(context_f32)
        del context_f32

        # Fused Triton attn_out + FP32 bias + split + FP32 edge residual (zero raw_out DRAM!)
        nd, edges_next = fused_attn_out_bias_split_res_fwd(
            context_bf16, w_out_bf16, b_out, edges, n_nodes,
        )
        raw_exp = torch.mm(nd, w_exp.t())
        nodes_next = raw_exp.add_(b_exp).add_(nodes)

        ctx.save_for_backward(
            nodes, edges, nodes_256, x_norm_bf16, inv_rms, qkv_f32, context_bf16, nd,
            w_con, w_norm, w_qkv_bf16, w_out_bf16, w_exp, log_cutoff, row_ptr, csr_edges, center_order,
        )
        ctx.meta = (n_nodes, n_gt128, n_gt64, n_gt32, max_len)
        OP_COUNTS["bf16_proj_fwd"] += 1
        return nodes_next, edges_next

    @staticmethod
    def backward(ctx, d_nodes_in, d_edges_in):
        if d_nodes_in is None and d_edges_in is None:
            return (None,) * 21
        if torch.is_grad_enabled():
            raise RuntimeError("bf16_attention is first-order (NC) only (double backward unsupported)")
        (
            nodes, edges, nodes_256, x_norm_bf16, inv_rms, qkv_f32, context_bf16, nd,
            w_con, w_norm, w_qkv_bf16, w_out_bf16, w_exp, log_cutoff, row_ptr, csr_edges, center_order,
        ) = ctx.saved_tensors
        n_nodes, n_gt128, n_gt64, n_gt32, max_len = ctx.meta
        need = ctx.needs_input_grad
        bf_ops = torch.ops.bf16_attention

        dn = _ensure_contig_aligned16(d_nodes_in) if d_nodes_in is not None else torch.zeros_like(nodes)
        de = _ensure_contig_aligned16(d_edges_in) if d_edges_in is not None else torch.zeros_like(edges)

        # Node expansion backward (small N rows -> native cuBLAS mode)
        d_nd = torch.mm(dn, w_exp)
        dw_exp = torch.mm(dn.t(), nd) if need[9] else None
        db_exp = dn.sum(dim=0, dtype=torch.float32) if need[10] else None

        # Fused join + cast to BF16 + FP32 db_out colsum
        d_out_bf16, db_out = bf_ops.join_rows_cast_colsum_w256(d_nd, de)

        # Emit FP32 d_context for FP32 attention core backward
        d_context_f32 = bf_ops.bf16_gemm_f32(d_out_bf16, w_out_bf16, False, False)
        dw_out = bf_ops.bf16_gemm_f32(d_out_bf16, context_bf16, True, False) if need[7] else None

        dqkv_f32 = _fp32_csr_attn_b1(d_context_f32, qkv_f32, log_cutoff, row_ptr, csr_edges, n_nodes)
        del d_context_f32

        dqkv_bf16, db_qkv = bf_ops.cast_f32_to_bf16_colsum(dqkv_f32)
        del dqkv_f32

        d_x_norm_bf16 = bf_ops.bf16_gemm_bf16(dqkv_bf16, w_qkv_bf16, False, False)
        dw_qkv = bf_ops.bf16_gemm_f32(dqkv_bf16, x_norm_bf16, True, False) if need[5] else None
        del dqkv_bf16

        d_nodes_256, d_edges_total, dw_norm = bf_ops.rms_split_bwd_bf16in(
            d_x_norm_bf16, nodes_256, edges, w_norm, inv_rms, de,
        )
        d_nodes_total = torch.addmm(dn, d_nodes_256, w_con) if need[0] else None
        dw_con = torch.mm(d_nodes_256.t(), nodes) if need[2] else None
        db_con = d_nodes_256.sum(dim=0, dtype=torch.float32) if need[3] else None

        OP_COUNTS["bf16_proj_bwd"] += 1
        out = [None] * 21
        out[0] = d_nodes_total
        out[1] = d_edges_total if need[1] else None
        out[2], out[3] = dw_con, db_con
        out[4] = dw_norm if need[4] else None
        out[5], out[6] = dw_qkv, db_qkv if need[6] else None
        out[7], out[8] = dw_out, db_out if need[8] else None
        out[9], out[10] = dw_exp, db_exp
        return tuple(out)


class _NCAttnBF16ResidentFullFn(torch.autograd.Function):
    """Variant (d): Full BF16-resident NC attention (BF16-I/O attention core, 100% FP32 internal math)."""

    @staticmethod
    def forward(
        ctx,
        nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        log_cutoff, row_ptr, csr_edges, center_order,
        eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64,
    ):
        ctx.set_materialize_grads(False)
        bf_ops = torch.ops.bf16_attention
        nodes = _ensure_contig_aligned16(nodes)
        edges = _ensure_contig_aligned16(edges)
        w_norm = _ensure_contig_aligned16(w_norm)
        b_qkv = _ensure_contig_aligned16(b_qkv)
        b_out = _ensure_contig_aligned16(b_out)
        n_nodes = nodes.size(0)

        nodes_256 = torch.addmm(b_con, nodes, w_con.t())
        x_norm_bf16, inv_rms = bf_ops.rms_join_fwd_bf16(nodes_256, edges, w_norm, eps)

        w_qkv_bf16 = w_qkv.to(torch.bfloat16).contiguous()
        w_out_bf16 = w_out.to(torch.bfloat16).contiguous()

        # Fused Triton QKV: BF16 x_norm -> BF16 qkv (with FP32 accumulation & FP32 bias!)
        qkv_bf16 = fused_qkv_bias_fwd(x_norm_bf16, w_qkv_bf16, b_qkv, out_bf16=True)
        # BF16-I/O attention forward: reads BF16 qkv, 100% FP32 QK^T/softmax/PV, writes BF16 context!
        context_bf16, stats = bf_ops.attn_fwd_bf16io(
            qkv_bf16, log_cutoff, row_ptr, csr_edges, center_order,
            n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64,
        )
        # Fused Triton attn_out + FP32 bias + split + FP32 edge residual (zero raw_out!)
        nd, edges_next = fused_attn_out_bias_split_res_fwd(
            context_bf16, w_out_bf16, b_out, edges, n_nodes,
        )
        raw_exp = torch.mm(nd, w_exp.t())
        nodes_next = raw_exp.add_(b_exp).add_(nodes)

        ctx.save_for_backward(
            nodes, edges, nodes_256, x_norm_bf16, inv_rms, qkv_bf16, stats, context_bf16, nd,
            w_con, w_norm, w_qkv_bf16, w_out_bf16, w_exp, log_cutoff, row_ptr, csr_edges, center_order,
        )
        ctx.meta = (n_nodes, n_gt128, n_gt64, n_gt32, max_len)
        OP_COUNTS["bf16_full_fwd"] += 1
        return nodes_next, edges_next

    @staticmethod
    def backward(ctx, d_nodes_in, d_edges_in):
        if d_nodes_in is None and d_edges_in is None:
            return (None,) * 21
        if torch.is_grad_enabled():
            raise RuntimeError("bf16_attention is first-order (NC) only (double backward unsupported)")
        (
            nodes, edges, nodes_256, x_norm_bf16, inv_rms, qkv_bf16, stats, context_bf16, nd,
            w_con, w_norm, w_qkv_bf16, w_out_bf16, w_exp, log_cutoff, row_ptr, csr_edges, center_order,
        ) = ctx.saved_tensors
        n_nodes, n_gt128, n_gt64, n_gt32, max_len = ctx.meta
        need = ctx.needs_input_grad
        bf_ops = torch.ops.bf16_attention

        dn = _ensure_contig_aligned16(d_nodes_in) if d_nodes_in is not None else torch.zeros_like(nodes)
        de = _ensure_contig_aligned16(d_edges_in) if d_edges_in is not None else torch.zeros_like(edges)

        d_nd = torch.mm(dn, w_exp)
        dw_exp = torch.mm(dn.t(), nd) if need[9] else None
        db_exp = dn.sum(dim=0, dtype=torch.float32) if need[10] else None

        # Fused join + cast to BF16 + FP32 db_out
        d_out_bf16, db_out = bf_ops.join_rows_cast_colsum_w256(d_nd, de)

        # Emit BF16 d_context directly for BF16-I/O attn_b1
        d_context_bf16 = bf_ops.bf16_gemm_bf16(d_out_bf16, w_out_bf16, False, False)
        dw_out = bf_ops.bf16_gemm_f32(d_out_bf16, context_bf16, True, False) if need[7] else None

        # BF16-I/O attention backward: reads BF16 d_context + BF16 qkv, 100% FP32 math, writes BF16 dqkv!
        dqkv_bf16 = bf_ops.attn_b1_bf16io(
            d_context_bf16, qkv_bf16, log_cutoff, stats, row_ptr, csr_edges, center_order,
            n_nodes, n_gt128, n_gt64, n_gt32, max_len,
        )
        del d_context_bf16

        db_qkv = bf_ops.col_sum_bf16_to_fp32(dqkv_bf16) if need[6] else None
        d_x_norm_bf16 = bf_ops.bf16_gemm_bf16(dqkv_bf16, w_qkv_bf16, False, False)
        dw_qkv = bf_ops.bf16_gemm_f32(dqkv_bf16, x_norm_bf16, True, False) if need[5] else None
        del dqkv_bf16

        d_nodes_256, d_edges_total, dw_norm = bf_ops.rms_split_bwd_bf16in(
            d_x_norm_bf16, nodes_256, edges, w_norm, inv_rms, de,
        )
        d_nodes_total = torch.addmm(dn, d_nodes_256, w_con) if need[0] else None
        dw_con = torch.mm(d_nodes_256.t(), nodes) if need[2] else None
        db_con = d_nodes_256.sum(dim=0, dtype=torch.float32) if need[3] else None

        OP_COUNTS["bf16_full_bwd"] += 1
        out = [None] * 21
        out[0] = d_nodes_total
        out[1] = d_edges_total if need[1] else None
        out[2], out[3] = dw_con, db_con
        out[4] = dw_norm if need[4] else None
        out[5], out[6] = dw_qkv, db_qkv
        out[7], out[8] = dw_out, db_out if need[8] else None
        out[9], out[10] = dw_exp, db_exp
        return tuple(out)


def nc_attention_bf16_proj(
    nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
    log_cutoff, row_ptr, csr_edges, center_order,
    eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64,
):
    """Production NC training entrypoint for attn_impl=bf16_proj (does not mutate global TF32 flag)."""
    load_bf16_attention_library()
    return _NCAttnBF16ProjOnlyFn.apply(
        nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        log_cutoff, row_ptr, csr_edges, center_order,
        eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64,
    )


def nc_attention_bf16_full(
    nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
    log_cutoff, row_ptr, csr_edges, center_order,
    eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64,
):
    """Production NC training entrypoint for attn_impl=bf16_full (does not mutate global TF32 flag)."""
    load_bf16_attention_library()
    return _NCAttnBF16ResidentFullFn.apply(
        nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        log_cutoff, row_ptr, csr_edges, center_order,
        eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64,
    )


def nc_attention_block(
    variant: str,
    nodes: torch.Tensor,
    edges: torch.Tensor,
    w_con: torch.Tensor, b_con: torch.Tensor,
    w_norm: torch.Tensor,
    w_qkv: torch.Tensor, b_qkv: torch.Tensor,
    w_out: torch.Tensor, b_out: torch.Tensor,
    w_exp: torch.Tensor, b_exp: torch.Tensor,
    csr: CSRMeta,
    eps: float = RMS_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one of ('fp32_actual', 'tf32_actual', 'bf16_proj_only', 'bf16_resident_full')."""
    args = (
        nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        csr.log_cutoff, csr.row_ptr, csr.csr_edges, csr.center_order,
        eps, csr.n_gt128, csr.n_gt64, csr.n_gt32, csr.max_len, csr.max_len_gt64,
    )
    if variant == "fp32_actual":
        torch._C._set_cublas_allow_tf32(False)
        return nc_attention_fp64_ref(
            nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp, csr, eps=eps
        )
    if variant == "tf32_actual":
        torch._C._set_cublas_allow_tf32(True)
        return nc_attention_fp64_ref(
            nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp, csr, eps=eps
        )
    if variant == "bf16_proj_only":
        load_bf16_attention_library()
        torch._C._set_cublas_allow_tf32(True)
        return _NCAttnBF16ProjOnlyFn.apply(*args)
    if variant == "bf16_resident_full":
        load_bf16_attention_library()
        torch._C._set_cublas_allow_tf32(True)
        return _NCAttnBF16ResidentFullFn.apply(*args)
    raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
