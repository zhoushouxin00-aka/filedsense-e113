"""Strict-FP32 Inference-Time Unpadded CSR + SM120 3xFP16 Tensor Core Ops.

Numerical Contract:
  - Enforces `allow_tf32 == False` (both matmul and cudnn) and disables CUDA AMP
    autocast (`enabled=False`) inside every forward and first-order backward (B1).
  - Pre-split static weights use 22-bit centered RN 3xFP16 Tensor Core SGEMM with
    100% FP32 accumulation (`mma.f32`) for finite weights within the FP16 normal
    range (`max(|W|) <= 65504`). Out-of-range or non-finite weights automatically
    fall back to strict-FP32 cuBLAS (`allow_tf32 == False`).
  - Attention stores separate `(m, inv_l)` softmax statistics across all 3 kernels
    (`w32..w128`, `gt128`, `1Q`) and dynamically scales `dS` in short-bucket B1.
  - Strictly first-order B1 inference only (`create_graph=True` raises RuntimeError).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import torch

_SO_PATH = Path(__file__).resolve().parent / "lib_sm120_eval_fp32.so"
_LOADED = False


def load_ops():
    global _LOADED
    if not _LOADED:
        if not _SO_PATH.exists():
            raise RuntimeError(
                f"Missing {_SO_PATH}; run python kernels/c_sm120_eval_fp32/build.py first."
            )
        torch.ops.load_library(str(_SO_PATH))
        _LOADED = True
    return torch.ops.sm120_eval_fp32


def _assert_strict_fp32() -> None:
    cublas_tf32 = bool(
        hasattr(torch._C, "_get_cublas_allow_tf32") and torch._C._get_cublas_allow_tf32()
    )
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or cublas_tf32:
        raise RuntimeError(
            "Strict FP32 inference fast path requires allow_tf32 == False "
            "(both matmul and cudnn)."
        )


def _fp16_range_ok(t: torch.Tensor) -> bool:
    """Return True iff every element of `t` is finite and within FP16 normal range."""
    if t.numel() == 0:
        return True
    return bool((torch.isfinite(t).all() & (t.abs().max() <= 65504.0)).item())


def _reject_create_graph() -> None:
    if torch.is_grad_enabled():
        raise RuntimeError(
            "Strict-FP32 inference kernels support first-order B1 gradients only "
            "(create_graph=True is not supported)."
        )


def _ensure_aligned_contig(
    t: Optional[torch.Tensor], align_bytes: int = 16
) -> Optional[torch.Tensor]:
    if t is None:
        return None
    tc = t.contiguous()
    if tc.numel() > 0 and (int(tc.data_ptr()) & (align_bytes - 1)) != 0:
        tc = tc.clone()
    return tc


def _tensor_version_safe(t: torch.Tensor) -> Tuple[int, bool]:
    if t.is_inference():
        return -1, True
    return int(t._version), False


def _storage_ptr_safe(t: torch.Tensor) -> int:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:
        return int(t.data_ptr())


def _snapshot_weight_guard(w: Any) -> Tuple[Optional[torch.Tensor], int]:
    if isinstance(w, PreSplitWeight):
        w.ensure_fresh()
        ver, _ = _tensor_version_safe(w.src)
        return w.src, ver
    if isinstance(w, torch.Tensor):
        ver, _ = _tensor_version_safe(w)
        return w, ver
    return None, 0


def _check_weight_guard(
    w: Any, saved_src: Optional[torch.Tensor], saved_ver: int, name: str
) -> None:
    if isinstance(w, PreSplitWeight):
        live = w.resolve_live_source()
        if live is not saved_src:
            raise RuntimeError(
                f"Model weight '{name}' was replaced between forward and backward; "
                "cannot compute consistent B1 gradients."
            )
        cur_ver, cur_inf = _tensor_version_safe(live)
        if not cur_inf and saved_ver >= 0 and cur_ver != saved_ver:
            raise RuntimeError(
                f"Model weight '{name}' was modified in-place between forward and backward; "
                "cannot compute consistent B1 gradients."
            )
    elif isinstance(w, torch.Tensor) and saved_src is not None:
        cur_ver, cur_inf = _tensor_version_safe(w)
        if not cur_inf and saved_ver >= 0 and cur_ver != saved_ver:
            raise RuntimeError(
                f"Model weight '{name}' was modified in-place between forward and backward; "
                "cannot compute consistent B1 gradients."
            )


@dataclass
class PreSplitWeight:
    """Static pre-split 2xFP16 representation of an FP32 Linear weight [N, K].

    Stores contiguous [N, K] fp16 (w_hi, w_lo) for Forward and contiguous [K, N] fp16
    (wt_hi, wt_lo) for Backward. Automatically tracks live module ownership
    `(mod, attr_name)` as well as `(data_ptr, _version, shape, stride, dtype,
    device, storage_ptr)` so parameter replacement (`mod.weight = ...`,
    `load_state_dict(assign=True)`), in-place mutation, or device/dtype changes
    never read stale weights. Falls back cleanly to strict-FP32 cuBLAS when
    `max(|W|) > 65504` or non-finite values are present.
    """
    src: torch.Tensor
    src_ptr: int
    src_ver: int
    src_shape: Tuple[int, ...]
    src_stride: Tuple[int, ...]
    src_dtype: torch.dtype
    src_device: torch.device
    src_storage_ptr: int
    w_hi: Optional[torch.Tensor]
    w_lo: Optional[torch.Tensor]
    wt_hi: Optional[torch.Tensor]
    wt_lo: Optional[torch.Tensor]
    use_cublas_fallback: bool = False
    slice_bounds: Optional[Tuple[int, int, int]] = None  # (dim, start, end)
    owner: Optional[Tuple[torch.nn.Module, str]] = None  # (module, attr_name)
    is_inference: bool = False

    def resolve_live_source(self) -> torch.Tensor:
        if self.owner is not None:
            mod, attr = self.owner
            return getattr(mod, attr)
        return self.src

    def raw_weight(self) -> torch.Tensor:
        if self.slice_bounds is None:
            return self.src
        dim, s, e = self.slice_bounds
        return self.src[s:e, :] if dim == 0 else self.src[:, s:e]

    def ensure_fresh(self) -> None:
        live = self.resolve_live_source()
        cur_ptr = int(live.data_ptr())
        cur_ver, cur_inf = _tensor_version_safe(live)
        cur_shape = tuple(live.shape)
        cur_stride = tuple(live.stride())
        cur_dtype = live.dtype
        cur_device = live.device
        cur_sptr = _storage_ptr_safe(live)

        # Inference tensors have no version counter (cur_ver == -1): never reuse cached splits!
        if (
            not cur_inf
            and cur_ver >= 0
            and live is self.src
            and cur_ptr == self.src_ptr
            and cur_ver == self.src_ver
            and cur_inf == self.is_inference
            and cur_shape == self.src_shape
            and cur_stride == self.src_stride
            and cur_dtype == self.src_dtype
            and cur_device == self.src_device
            and cur_sptr == self.src_storage_ptr
        ):
            return

        self.src = live
        updated = presplit_weight(
            self.raw_weight(),
            src=live,
            slice_bounds=self.slice_bounds,
            owner=self.owner,
        )
        self.src_ptr = updated.src_ptr
        self.src_ver = updated.src_ver
        self.src_shape = updated.src_shape
        self.src_stride = updated.src_stride
        self.src_dtype = updated.src_dtype
        self.src_device = updated.src_device
        self.src_storage_ptr = updated.src_storage_ptr
        self.w_hi = updated.w_hi
        self.w_lo = updated.w_lo
        self.wt_hi = updated.wt_hi
        self.wt_lo = updated.wt_lo
        self.use_cublas_fallback = updated.use_cublas_fallback
        self.is_inference = updated.is_inference


def presplit_weight(
    w: torch.Tensor,
    *,
    src: Optional[torch.Tensor] = None,
    slice_bounds: Optional[Tuple[int, int, int]] = None,
    owner: Optional[Tuple[torch.nn.Module, str]] = None,
) -> PreSplitWeight:
    if src is not None and slice_bounds is None and w is not src:
        raise ValueError("presplit_weight: src != w requires explicit slice_bounds")
    base = w if src is None else src
    wc = w.detach().contiguous()
    w_hi = w_lo = wt_hi = wt_lo = None
    use_cublas_fallback = False

    if wc.is_cuda and wc.dtype == torch.float32 and wc.ndim == 2:
        if wc.numel() > 0:
            w_ok = bool((torch.isfinite(wc).all() & (wc.abs().max() <= 65504.0)).item())
        else:
            w_ok = True
        if not w_ok:
            use_cublas_fallback = True
        else:
            N, K = wc.shape
            if K >= 32 and (K % 32) == 0 and N >= 16 and (N % 16) == 0:
                w_hi = wc.to(torch.float16)
                w_lo = ((wc - w_hi.float()) * 2048.0).to(torch.float16)
            if N >= 32 and (N % 32) == 0 and K >= 16 and (K % 16) == 0:
                wtc = wc.t().contiguous()
                wt_hi = wtc.to(torch.float16)
                wt_lo = ((wtc - wt_hi.float()) * 2048.0).to(torch.float16)

    ver, is_inf = _tensor_version_safe(base)
    return PreSplitWeight(
        src=base,
        src_ptr=int(base.data_ptr()),
        src_ver=ver,
        src_shape=tuple(base.shape),
        src_stride=tuple(base.stride()),
        src_dtype=base.dtype,
        src_device=base.device,
        src_storage_ptr=_storage_ptr_safe(base),
        w_hi=w_hi,
        w_lo=w_lo,
        wt_hi=wt_hi,
        wt_lo=wt_lo,
        use_cublas_fallback=use_cublas_fallback,
        slice_bounds=slice_bounds,
        owner=owner,
        is_inference=is_inf,
    )


def _can_3xtf32(
    A: torch.Tensor,
    B: torch.Tensor,
    trans_b: bool,
    b: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> bool:
    M = A.size(0)
    K = A.size(1)
    N = B.size(0) if trans_b else B.size(1)
    if not (
        M >= 16
        and (K % 16) == 0
        and (N % 16) == 0
        and A.stride(1) == 1
        and B.stride(1) == 1
        and (A.stride(0) % 4) == 0
        and (B.stride(0) % 4) == 0
        and (A.data_ptr() & 15) == 0
        and (B.data_ptr() & 15) == 0
    ):
        return False
    if b is not None and not b.is_contiguous():
        return False
    if res is not None and (res.stride(1) != 1 or res.stride(0) < 0):
        return False
    if out is not None and (out.stride(1) != 1 or out.stride(0) < 0 or (M > 1 and out.stride(0) < N)):
        return False
    return True


def _can_presplit(
    A: torch.Tensor,
    B_hi: Optional[torch.Tensor],
    b: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> bool:
    if (
        B_hi is None
        or A.size(0) < 16
        or A.stride(1) != 1
        or (A.stride(0) % 4) != 0
        or (A.data_ptr() & 15) != 0
        or B_hi.device != A.device
    ):
        return False
    if b is not None and (not b.is_contiguous() or (b.data_ptr() & 7) != 0):
        return False
    if res is not None and (res.stride(1) != 1 or (res.stride(0) % 2) != 0 or (res.data_ptr() & 7) != 0):
        return False
    if out is not None and (out.stride(1) != 1 or (out.stride(0) % 2) != 0 or (out.data_ptr() & 7) != 0):
        return False
    return True


def _linear_fwd(
    ops,
    x: torch.Tensor,
    w,
    b: Optional[torch.Tensor],
    res: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    beta: float = 0.0,
) -> torch.Tensor:
    """Strict-FP32 linear: (beta * res) + scale * (x @ w.T + b)."""
    _assert_strict_fp32()
    with torch.amp.autocast(device_type="cuda", enabled=False):
        b_c = _ensure_aligned_contig(b, 8)
        force_cublas = False
        if isinstance(w, PreSplitWeight):
            w.ensure_fresh()
            if w.use_cublas_fallback:
                force_cublas = True
            elif _can_presplit(x, w.w_hi, b_c, res) and _fp16_range_ok(x):
                return ops.eval_sgemm_3xfp16_presplit.default(x, w.w_hi, w.w_lo, b_c, res, scale, beta)
            w = w.raw_weight()
        if not force_cublas and _can_3xtf32(x, w, True, b_c, res) and _fp16_range_ok(x) and _fp16_range_ok(w):
            return ops.eval_sgemm_3xtf32(x, w, b_c, res, True, scale, beta)
        y = torch.addmm(b_c, x, w.t()) if b_c is not None else torch.mm(x, w.t())
        if scale != 1.0:
            y = y * scale
        if res is not None and beta != 0.0:
            y = y + (res if beta == 1.0 else res * beta)
        return y


def _linear_b1(
    ops,
    dy: torch.Tensor,
    w,
    res: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    beta: float = 0.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strict-FP32 backward: (beta * res) + scale * (dy @ w)."""
    _assert_strict_fp32()
    with torch.amp.autocast(device_type="cuda", enabled=False):
        force_cublas = False
        if isinstance(w, PreSplitWeight):
            w.ensure_fresh()
            if w.use_cublas_fallback:
                force_cublas = True
            elif _can_presplit(dy, w.wt_hi, None, res, out) and _fp16_range_ok(dy):
                if out is not None:
                    return ops.eval_sgemm_3xfp16_presplit_out.default(dy, w.wt_hi, w.wt_lo, None, res, out, scale, beta)
                return ops.eval_sgemm_3xfp16_presplit.default(dy, w.wt_hi, w.wt_lo, None, res, scale, beta)
            w = w.raw_weight()
        if not force_cublas and _can_3xtf32(dy, w, False, None, res, out) and _fp16_range_ok(dy) and _fp16_range_ok(w):
            if out is not None:
                return ops.eval_sgemm_3xtf32_out(dy, w, None, res, out, False, scale, beta)
            return ops.eval_sgemm_3xtf32(dy, w, None, res, False, scale, beta)
        if out is not None and res is None and scale == 1.0:
            return torch.mm(dy, w, out=out)
        y = torch.mm(dy, w)
        if scale != 1.0:
            y = y * scale
        if res is not None and beta != 0.0:
            y = y + (res if beta == 1.0 else res * beta)
        if out is not None:
            out.copy_(y)
            return out
        return y


@dataclass
class CSRLayout:
    row_ptr: torch.Tensor
    csr_edges: torch.Tensor
    c32: torch.Tensor
    n32: int
    c64: torch.Tensor
    n64: int
    c128: torch.Tensor
    n128: int
    cgt128: torch.Tensor
    ngt128: int
    N: int
    E: int


@dataclass
class ReverseInfo:
    rev: torch.Tensor
    valid_u8: torch.Tensor
    missing_count: int


def _build_single_csr_gpu(endpoint: torch.Tensor, N: int, ops):
    E = int(endpoint.numel())
    device = endpoint.device
    if E == 0:
        row_ptr = torch.zeros(N + 1, dtype=torch.int32, device=device)
        csr_edges = torch.empty(0, dtype=torch.int32, device=device)
    else:
        # Safe clamp before bincount so out-of-range endpoints never OOB on GPU
        # before the unified host bounds check raises ValueError!
        ep_i32 = endpoint.clamp(0, N - 1).to(torch.int32)
        deg = torch.bincount(ep_i32, minlength=N)
        row_ptr = torch.empty(N + 1, dtype=torch.int32, device=device)
        row_ptr[0] = 0
        torch.cumsum(deg, dim=0, dtype=torch.int32, out=row_ptr[1:])
        csr_edges = torch.argsort(ep_i32, stable=True).to(torch.int32)
    c32, c64, c128, cgt128, counts = ops.classify_csr_buckets(row_ptr, N)
    return row_ptr, csr_edges, c32, c64, c128, cgt128, counts


def build_csr_and_reverse(
    senders: torch.Tensor,
    receivers: torch.Tensor,
    unit_shifts: Optional[torch.Tensor],
    N: int,
    need_d: bool = True,
    need_rev: bool = True,
    n_node: Optional[torch.Tensor] = None,
) -> Tuple[CSRLayout, Optional[CSRLayout], Optional[ReverseInfo]]:
    """Build S-CSR, optional D-CSR, and optional periodic reverse edges with ONE D2H sync."""
    ops = load_ops()
    if N < 0:
        raise ValueError(f"N must be non-negative, got {N}")
    if senders.ndim != 1 or receivers.ndim != 1:
        raise ValueError("senders and receivers must be 1D tensors")
    E = int(senders.numel())
    if int(receivers.numel()) != E:
        raise ValueError(f"senders/receivers length mismatch: {E} vs {receivers.numel()}")
    if N == 0 and E > 0:
        raise ValueError(f"Graph with N=0 cannot have E={E} edges")
    if E > 0:
        if senders.dtype != torch.long or receivers.dtype != torch.long:
            raise ValueError("senders and receivers must be int64")
        if senders.device != receivers.device or not senders.is_cuda:
            raise ValueError("senders and receivers must be on the same CUDA device")
        bad_ep = (
            (senders < 0) | (senders >= N) | (receivers < 0) | (receivers >= N)
        ).any().to(torch.int32).view(1)
    else:
        bad_ep = torch.zeros(1, dtype=torch.int32, device=senders.device)

    s_rp, s_ce, s_c32, s_c64, s_c128, s_cgt, s_cnt = _build_single_csr_gpu(senders, N, ops)

    cnt_parts = [bad_ep, s_cnt]
    if need_d:
        d_rp, d_ce, d_c32, d_c64, d_c128, d_cgt, d_cnt = _build_single_csr_gpu(receivers, N, ops)
        cnt_parts.append(d_cnt)
    if need_rev:
        if E == 0:
            rev = torch.empty(0, dtype=torch.int32, device=senders.device)
            valid_u8 = torch.empty(0, dtype=torch.uint8, device=senders.device)
            r_stats = torch.zeros(2, dtype=torch.int32, device=senders.device)
        else:
            if unit_shifts is None:
                raise ValueError("unit_shifts required when need_rev=True")
            if unit_shifts.ndim != 2 or unit_shifts.shape != (E, 3):
                raise ValueError(f"unit_shifts must have shape ({E}, 3), got {tuple(unit_shifts.shape)}")
            shifts_i64 = unit_shifts.to(torch.long).contiguous()
            rev, valid_u8, r_stats = ops.fast_reverse_edges(
                senders.contiguous(), receivers.contiguous(), shifts_i64, s_rp, s_ce
            )
        cnt_parts.append(r_stats)
    if n_node is not None:
        cnt_parts.append(n_node.to(device=senders.device, dtype=torch.int32).sum().view(1))

    meta_host = torch.cat(cnt_parts, dim=0).cpu().tolist()
    off = 0
    bad_ep_flag = meta_host[off]
    off += 1
    if bad_ep_flag != 0:
        raise ValueError(f"Edge endpoint out of bounds [0, {N})")

    s_n32, s_n64, s_n128, s_ngt = meta_host[off : off + 4]
    off += 4
    s_layout = CSRLayout(
        row_ptr=s_rp, csr_edges=s_ce,
        c32=s_c32, n32=s_n32, c64=s_c64, n64=s_n64,
        c128=s_c128, n128=s_n128, cgt128=s_cgt, ngt128=s_ngt,
        N=N, E=E,
    )
    d_layout = None
    if need_d:
        d_n32, d_n64, d_n128, d_ngt = meta_host[off : off + 4]
        off += 4
        d_layout = CSRLayout(
            row_ptr=d_rp, csr_edges=d_ce,
            c32=d_c32, n32=d_n32, c64=d_c64, n64=d_n64,
            c128=d_c128, n128=d_n128, cgt128=d_cgt, ngt128=d_ngt,
            N=N, E=E,
        )
    rev_info = None
    if need_rev:
        missing_cnt, dup_flag = meta_host[off : off + 2]
        off += 2
        if dup_flag == 1:
            raise ValueError("Duplicate directed periodic edge identity")
        if dup_flag != 0:
            raise ValueError("Invalid edge endpoint or shift in fast_reverse_edges")
        rev_info = ReverseInfo(rev=rev, valid_u8=valid_u8, missing_count=int(missing_cnt))
    if n_node is not None and meta_host[off] != N:
        raise ValueError("Node count mismatch")

    return s_layout, d_layout, rev_info


def _validate_csr_dims(csr: CSRLayout, N: int, E: int, label: str) -> None:
    if csr.N != N or csr.E != E:
        raise ValueError(
            f"{label}: CSR metadata (N={csr.N}, E={csr.E}) does not match inputs (N={N}, E={E})"
        )


# ============================================================================
# Standalone autograd.Function wrappers (for direct unit testing & reuse)
# ============================================================================

def _csr_attn_fp32_fallback(
    qkv: torch.Tensor,
    cutoff: torch.Tensor,
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    N: int,
    H: int,
    Dh: int,
    scale: float,
    eps: float,
) -> torch.Tensor:
    """Exact strict-FP32 PyTorch CSR local attention fallback when |qkv| > 65504."""
    D = H * Dh
    T = int(qkv.size(0))
    rp = row_ptr.detach().cpu().tolist()
    ce = csr_edges.detach().cpu().tolist()
    log_cut = torch.log(torch.clamp(cutoff, min=float(eps)))
    out_rows = [None] * T
    for c in range(N):
        s, e = rp[c], rp[c + 1]
        edge_ids = ce[s:e]
        tok_ids = [c] + [N + eid for eid in edge_ids]
        idx = torch.tensor(tok_ids, dtype=torch.long, device=qkv.device)
        tok = qkv.index_select(0, idx)
        q = tok[:, 0:D].view(-1, H, Dh).transpose(0, 1)
        k = tok[:, D:2 * D].view(-1, H, Dh).transpose(0, 1)
        v = tok[:, 2 * D:3 * D].view(-1, H, Dh).transpose(0, 1)
        bias = qkv.new_zeros(len(tok_ids))
        if edge_ids:
            eidx = torch.tensor(edge_ids, dtype=torch.long, device=qkv.device)
            bias = torch.cat([qkv.new_zeros(1), log_cut.index_select(0, eidx)], dim=0)
        logits = torch.matmul(q, k.transpose(-2, -1)) * float(scale) + bias[None, None, :]
        probs = torch.softmax(logits, dim=-1)
        ctx_c = torch.matmul(probs, v).transpose(0, 1).contiguous().view(-1, D)
        for loc, tid in enumerate(tok_ids):
            out_rows[tid] = ctx_c[loc]
    return torch.stack(out_rows, dim=0) if T > 0 else qkv.new_empty((0, D))


def _csr_attn_fp32_fallback_b1(
    qkv: torch.Tensor,
    cutoff: torch.Tensor,
    d_attn_out: torch.Tensor,
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    N: int,
    H: int,
    Dh: int,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        qkv_d = qkv.detach().requires_grad_(True)
        cut_d = cutoff.detach().requires_grad_(True)
        out = _csr_attn_fp32_fallback(qkv_d, cut_d, row_ptr, csr_edges, N, H, Dh, scale, eps)
        dqkv, dcut = torch.autograd.grad(out, (qkv_d, cut_d), d_attn_out, allow_unused=True)
    return (
        dqkv if dqkv is not None else torch.zeros_like(qkv),
        dcut if dcut is not None else torch.zeros_like(cutoff),
    )


class _EvalAttnCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cutoff, csr: CSRLayout, H: int, Dh: int, scale: float, eps: float):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            qkv_c = qkv.contiguous()
            cut_c = cutoff.contiguous()
            if cut_c.ndim != 1:
                raise ValueError(f"cutoff must be 1D, got shape {tuple(cut_c.shape)}")
            E = int(cut_c.size(0))
            N = int(qkv_c.size(0)) - E
            _validate_csr_dims(csr, N, E, "eval_attn_fwd_b1")
            use_fp32_fb = not _fp16_range_ok(qkv_c)
            if use_fp32_fb:
                out = _csr_attn_fp32_fallback(qkv_c, cut_c, csr.row_ptr, csr.csr_edges, N, H, Dh, scale, eps)
                lse = qkv_c.new_empty((0,))
            else:
                out, lse = ops.eval_attn_fwd(
                    qkv_c, cut_c, csr.row_ptr, csr.csr_edges,
                    csr.c32, csr.n32, csr.c64, csr.n64, csr.c128, csr.n128, csr.cgt128, csr.ngt128,
                    csr.N, H, Dh, scale, eps,
                )
            ctx.save_for_backward(
                qkv_c, cut_c, out, lse,
                csr.row_ptr, csr.csr_edges, csr.c32, csr.c64, csr.c128, csr.cgt128,
            )
            ctx.meta = (csr.N, csr.n32, csr.n64, csr.n128, csr.ngt128, H, Dh, scale, eps, use_fp32_fb)
            return out

    @staticmethod
    def backward(ctx, d_out):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            qkv, cutoff, out, lse, rp, ce, c32, c64, c128, cgt128 = ctx.saved_tensors
            N, n32, n64, n128, ngt128, H, Dh, scale, eps, use_fp32_fb = ctx.meta
            if use_fp32_fb or not _fp16_range_ok(d_out):
                d_qkv, d_cutoff = _csr_attn_fp32_fallback_b1(
                    qkv, cutoff, d_out.contiguous(), rp, ce, N, H, Dh, scale, eps
                )
            else:
                d_qkv, d_cutoff = ops.eval_attn_b1(
                    qkv, cutoff, out, lse, d_out.contiguous(),
                    rp, ce, c32, n32, c64, n64, c128, n128, cgt128, ngt128,
                    N, H, Dh, scale, eps,
                )
            return d_qkv, d_cutoff, None, None, None, None, None


def eval_attn_fwd_b1(qkv, cutoff, csr: CSRLayout, H: int, Dh: int, scale: float, eps: float):
    return _EvalAttnCoreFn.apply(qkv, cutoff, csr, H, Dh, scale, eps)


class _EvalAttn1QCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_nodes, kv, cutoff, csr: CSRLayout, H: int, Dh: int, scale: float, eps: float):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            qn = q_nodes.contiguous()
            kvc = kv.contiguous()
            cut = cutoff.contiguous()
            if cut.ndim != 1:
                raise ValueError(f"cutoff must be 1D, got shape {tuple(cut.shape)}")
            N = int(qn.size(0))
            E = int(cut.size(0))
            _validate_csr_dims(csr, N, E, "eval_attn_1q_fwd_b1")
            out, lse = ops.eval_attn_1q_fwd(
                qn, kvc, cut, csr.row_ptr, csr.csr_edges, csr.N, H, Dh, scale, eps
            )
            ctx.save_for_backward(qn, kvc, cut, out, lse, csr.row_ptr, csr.csr_edges)
            ctx.meta = (csr.N, H, Dh, scale, eps)
            return out

    @staticmethod
    def backward(ctx, d_out):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            qn, kvc, cut, out, lse, rp, ce = ctx.saved_tensors
            N, H, Dh, scale, eps = ctx.meta
            dq, dkv, dcut = ops.eval_attn_1q_b1(
                qn, kvc, cut, out, lse, d_out.contiguous(),
                rp, ce, N, H, Dh, scale, eps,
            )
            return dq, dkv, dcut, None, None, None, None, None


def eval_attn_1q_fwd_b1(q_nodes, kv, cutoff, csr: CSRLayout, H: int, Dh: int, scale: float, eps: float):
    return _EvalAttn1QCoreFn.apply(q_nodes, kv, cutoff, csr, H, Dh, scale, eps)


class _EvalRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps: float):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            xc = _ensure_aligned_contig(x, 16)
            wc = _ensure_aligned_contig(weight, 16)
            y, rstd = ops.rmsnorm_fwd(xc, wc, eps)
            ctx.save_for_backward(xc, rstd, wc)
            return y

    @staticmethod
    def backward(ctx, dy):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            x, rstd, weight = ctx.saved_tensors
            dx = ops.rmsnorm_b1(_ensure_aligned_contig(dy, 16), x, weight, rstd, None)
            return dx, None, None


def eval_rmsnorm_fwd_b1(x, weight, eps: float):
    return _EvalRMSNormFn.apply(x, weight, eps)


class _EvalSplitRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nodes, edges, weight, eps: float):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            nc = _ensure_aligned_contig(nodes, 16)
            ec = _ensure_aligned_contig(edges, 16)
            wc = _ensure_aligned_contig(weight, 16)
            y, rstd = ops.split_rmsnorm_fwd(nc, ec, wc, eps)
            ctx.save_for_backward(nc, ec, rstd, wc)
            return y

    @staticmethod
    def backward(ctx, dy):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            nodes, edges, rstd, weight = ctx.saved_tensors
            dn, de = ops.split_rmsnorm_b1(
                _ensure_aligned_contig(dy, 16), nodes, edges, weight, rstd, None
            )
            return dn, de, None, None


def eval_split_rmsnorm_fwd_b1(nodes, edges, weight, eps: float):
    return _EvalSplitRMSNormFn.apply(nodes, edges, weight, eps)


class _EvalSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vg, standard_swiglu: bool):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            vgc = _ensure_aligned_contig(vg, 16)
            out = ops.swiglu_fwd(vgc, standard_swiglu)
            ctx.save_for_backward(vgc)
            ctx.standard_swiglu = standard_swiglu
            return out

    @staticmethod
    def backward(ctx, dout):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            (vg,) = ctx.saved_tensors
            dvg = ops.swiglu_b1(_ensure_aligned_contig(dout, 16), vg, ctx.standard_swiglu)
            return dvg, None


def eval_swiglu_fwd_b1(vg, standard_swiglu: bool):
    return _EvalSwiGLUFn.apply(vg, standard_swiglu)


class _EvalSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            xc = _ensure_aligned_contig(x, 16)
            y = ops.silu_fwd(xc)
            ctx.save_for_backward(xc)
            return y

    @staticmethod
    def backward(ctx, dy):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            (x,) = ctx.saved_tensors
            return ops.silu_b1(_ensure_aligned_contig(dy, 16), x)


def eval_silu_fwd_b1(x):
    return _EvalSiLUFn.apply(x)


class _EvalReversePreNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, cutoff, rev_info: ReverseInfo, ln_w, ln_b, eps: float):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            ec = _ensure_aligned_contig(e, 16)
            cut = cutoff.contiguous()
            wc = _ensure_aligned_contig(ln_w, 16)
            bc = _ensure_aligned_contig(ln_b, 16)
            norm_out, mean, rstd = ops.reverse_prenorm_fwd(
                ec, cut, rev_info.rev, rev_info.valid_u8, wc, bc, eps
            )
            ctx.save_for_backward(ec, cut, mean, rstd, rev_info.rev, rev_info.valid_u8, wc)
            return norm_out

    @staticmethod
    def backward(ctx, d_norm):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            e, cut, mean, rstd, rev, valid_u8, ln_w = ctx.saved_tensors
            zeros = torch.zeros_like(e)
            d_e = ops.reverse_prenorm_b1(
                _ensure_aligned_contig(d_norm, 16), e, cut, rev, valid_u8, mean, rstd, ln_w, zeros
            )
            return d_e, None, None, None, None, None


def eval_reverse_prenorm_fwd_b1(e, cutoff, rev_info: ReverseInfo, ln_w, ln_b, eps: float):
    return _EvalReversePreNormFn.apply(e, cutoff, rev_info, ln_w, ln_b, eps)


# ============================================================================
# Macro-Block Fused Fwd+B1 Autograd Functions (3xFP16 FP32-Acc TC + Epilogues)
# ============================================================================

class _EvalAttnMacroFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        nodes, edges, cutoff,
        csr: CSRLayout,
        w_c, b_c, w_ex, b_ex,
        norm_w, norm_eps: float,
        w_in, b_in, w_out, b_out,
        H: int, Dh: int, attn_scale: float, attn_eps: float,
        op_scale: float,
    ):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            nodes_c = _ensure_aligned_contig(nodes, 16)
            edges_c = _ensure_aligned_contig(edges, 16)
            cut_c = cutoff.contiguous()
            norm_wc = _ensure_aligned_contig(norm_w, 16)
            N = int(nodes_c.size(0))
            E = int(edges_c.size(0))
            _validate_csr_dims(csr, N, E, "_EvalAttnMacroFn")

            nodes_de = _linear_fwd(ops, nodes_c, w_c, b_c)
            x_norm, rstd = ops.split_rmsnorm_fwd(nodes_de, edges_c, norm_wc, norm_eps)
            qkv = _linear_fwd(ops, x_norm, w_in, b_in)
            del x_norm

            use_fp32_attn_fb = not _fp16_range_ok(qkv)
            if use_fp32_attn_fb:
                attn_out = _csr_attn_fp32_fallback(qkv, cut_c, csr.row_ptr, csr.csr_edges, N, H, Dh, attn_scale, attn_eps)
                lse = qkv.new_empty((0,))
            else:
                attn_out, lse = ops.eval_attn_fwd(
                    qkv, cut_c, csr.row_ptr, csr.csr_edges,
                    csr.c32, csr.n32, csr.c64, csr.n64, csr.c128, csr.n128, csr.cgt128, csr.ngt128,
                    N, H, Dh, attn_scale, attn_eps,
                )
            nd = _linear_fwd(ops, attn_out[:N], w_out, b_out)
            nodes_out = _linear_fwd(ops, nd, w_ex, b_ex, res=nodes_c, scale=op_scale, beta=1.0)
            if E > 0:
                edges_out = _linear_fwd(ops, attn_out[N:], w_out, b_out, res=edges_c, scale=op_scale, beta=1.0)
            else:
                edges_out = edges_c.clone()
            del nd

            wc_s, wc_v = _snapshot_weight_guard(w_c)
            wex_s, wex_v = _snapshot_weight_guard(w_ex)
            win_s, win_v = _snapshot_weight_guard(w_in)
            wout_s, wout_v = _snapshot_weight_guard(w_out)
            ctx.save_for_backward(
                nodes_de, edges_c, cut_c, rstd, qkv, attn_out, lse, norm_wc,
                csr.row_ptr, csr.csr_edges, csr.c32, csr.c64, csr.c128, csr.cgt128,
                wc_s, wex_s, win_s, wout_s,
            )
            ctx.meta = (
                csr.n32, csr.n64, csr.n128, csr.ngt128,
                w_c, w_ex, w_in, w_out,
                wc_v, wex_v, win_v, wout_v,
                H, Dh, attn_scale, attn_eps, op_scale, use_fp32_attn_fb,
            )
            return nodes_out, edges_out

    @staticmethod
    def backward(ctx, d_nodes_out, d_edges_out):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            (
                nodes_de, edges_c, cut_c, rstd, qkv, attn_out, lse, norm_wc,
                rp, ce, c32, c64, c128, cgt128, wc_s, wex_s, win_s, wout_s,
            ) = ctx.saved_tensors
            (
                n32, n64, n128, ngt128,
                w_c, w_ex, w_in, w_out,
                wc_v, wex_v, win_v, wout_v,
                H, Dh, attn_scale, attn_eps, op_scale, use_fp32_attn_fb,
            ) = ctx.meta
            _check_weight_guard(w_c, wc_s, wc_v, "contraction.weight")
            _check_weight_guard(w_ex, wex_s, wex_v, "expansion.weight")
            _check_weight_guard(w_in, win_s, win_v, "attention.input_linear.weight")
            _check_weight_guard(w_out, wout_s, wout_v, "attention.output_linear.weight")
            N = int(nodes_de.size(0))
            E = int(edges_c.size(0))

            dn_o = _ensure_aligned_contig(d_nodes_out, 16)
            de_o = _ensure_aligned_contig(d_edges_out, 16)

            d_nd = _linear_b1(ops, dn_o, w_ex, scale=op_scale)
            d_attn_out = torch.empty_like(attn_out)
            if N > 0:
                _linear_b1(ops, d_nd, w_out, out=d_attn_out[:N])
            if E > 0:
                _linear_b1(ops, de_o, w_out, scale=op_scale, out=d_attn_out[N:])

            if use_fp32_attn_fb or not _fp16_range_ok(d_attn_out):
                d_qkv, d_cutoff = _csr_attn_fp32_fallback_b1(
                    qkv, cut_c, d_attn_out, rp, ce, N, H, Dh, attn_scale, attn_eps
                )
            else:
                d_qkv, d_cutoff = ops.eval_attn_b1(
                    qkv, cut_c, attn_out, lse, d_attn_out,
                    rp, ce, c32, n32, c64, n64, c128, n128, cgt128, ngt128,
                    N, H, Dh, attn_scale, attn_eps,
                )
            del d_attn_out
            d_x_norm = _linear_b1(ops, d_qkv, w_in)
            del d_qkv
            d_nodes_de, d_edges = ops.split_rmsnorm_b1(
                d_x_norm, nodes_de, edges_c, norm_wc, rstd, de_o if E > 0 else None
            )
            del d_x_norm
            d_nodes = _linear_b1(ops, d_nodes_de, w_c, res=dn_o, scale=1.0, beta=1.0)
            return (
                d_nodes, d_edges, d_cutoff,
                None, None, None, None, None, None, None, None, None, None, None,
                None, None, None, None, None,
            )


class _EvalAttn1QMacroFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        nodes, edges, cutoff,
        csr: CSRLayout,
        w_c, b_c, w_ex, b_ex,
        norm_w, norm_eps: float,
        w_in, b_in, w_out, b_out,
        H: int, Dh: int, attn_scale: float, attn_eps: float,
        op_scale: float,
    ):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            nodes_c = _ensure_aligned_contig(nodes, 16)
            edges_c = _ensure_aligned_contig(edges, 16)
            cut_c = cutoff.contiguous()
            norm_wc = _ensure_aligned_contig(norm_w, 16)
            N = int(nodes_c.size(0))
            E = int(edges_c.size(0))
            _validate_csr_dims(csr, N, E, "_EvalAttn1QMacroFn")
            De = H * Dh

            nodes_de = _linear_fwd(ops, nodes_c, w_c, b_c)
            x_norm, rstd = ops.split_rmsnorm_fwd(nodes_de, edges_c, norm_wc, norm_eps)

            if isinstance(w_in, tuple):
                w_q, w_kv = w_in
            else:
                w_q = w_in[:De]
                w_kv = w_in[De:]
            b_q = b_in[:De] if b_in is not None else None
            b_kv = b_in[De:] if b_in is not None else None

            q_nodes = _linear_fwd(ops, x_norm[:N], w_q, b_q)
            kv = _linear_fwd(ops, x_norm, w_kv, b_kv)
            del x_norm

            attn_out_n, lse_n = ops.eval_attn_1q_fwd(
                q_nodes, kv, cut_c, csr.row_ptr, csr.csr_edges, N, H, Dh, attn_scale, attn_eps
            )
            nd = _linear_fwd(ops, attn_out_n, w_out, b_out)
            nodes_out = _linear_fwd(ops, nd, w_ex, b_ex, res=nodes_c, scale=op_scale, beta=1.0)
            del nd

            wc_s, wc_v = _snapshot_weight_guard(w_c)
            wex_s, wex_v = _snapshot_weight_guard(w_ex)
            wq_s, wq_v = _snapshot_weight_guard(w_q)
            wkv_s, wkv_v = _snapshot_weight_guard(w_kv)
            wout_s, wout_v = _snapshot_weight_guard(w_out)
            ctx.save_for_backward(
                nodes_de, edges_c, cut_c, rstd, q_nodes, kv, attn_out_n, lse_n, norm_wc,
                csr.row_ptr, csr.csr_edges,
                wc_s, wex_s, wq_s, wkv_s, wout_s,
            )
            ctx.meta = (
                w_c, w_ex, w_q, w_kv, w_out,
                wc_v, wex_v, wq_v, wkv_v, wout_v,
                H, Dh, attn_scale, attn_eps, op_scale,
            )
            return nodes_out

    @staticmethod
    def backward(ctx, d_nodes_out):
        _reject_create_graph()
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            (
                nodes_de, edges_c, cut_c, rstd, q_nodes, kv, attn_out_n, lse_n, norm_wc,
                rp, ce, wc_s, wex_s, wq_s, wkv_s, wout_s,
            ) = ctx.saved_tensors
            (
                w_c, w_ex, w_q, w_kv, w_out,
                wc_v, wex_v, wq_v, wkv_v, wout_v,
                H, Dh, attn_scale, attn_eps, op_scale,
            ) = ctx.meta
            _check_weight_guard(w_c, wc_s, wc_v, "contraction.weight")
            _check_weight_guard(w_ex, wex_s, wex_v, "expansion.weight")
            _check_weight_guard(w_q, wq_s, wq_v, "attention.input_linear.weight[Q]")
            _check_weight_guard(w_kv, wkv_s, wkv_v, "attention.input_linear.weight[KV]")
            _check_weight_guard(w_out, wout_s, wout_v, "attention.output_linear.weight")
            N = int(nodes_de.size(0))

            dn_o = _ensure_aligned_contig(d_nodes_out, 16)
            d_nd = _linear_b1(ops, dn_o, w_ex, scale=op_scale)
            d_attn_n = _linear_b1(ops, d_nd, w_out)
            d_qn, d_kv, d_cutoff = ops.eval_attn_1q_b1(
                q_nodes, kv, cut_c, attn_out_n, lse_n, d_attn_n,
                rp, ce, N, H, Dh, attn_scale, attn_eps,
            )
            d_x_norm = _linear_b1(ops, d_kv, w_kv)
            if N > 0:
                # Avoid D==C __restrict__ aliasing: compute d_qn @ w_q separately and add_.
                d_x_norm[:N].add_(_linear_b1(ops, d_qn, w_q))
            del d_kv, d_qn
            d_nodes_de, d_edges = ops.split_rmsnorm_b1(
                d_x_norm, nodes_de, edges_c, norm_wc, rstd, None
            )
            del d_x_norm
            d_nodes = _linear_b1(ops, d_nodes_de, w_c, res=dn_o, scale=1.0, beta=1.0)
            return (
                d_nodes, d_edges, d_cutoff,
                None, None, None, None, None, None, None, None, None, None, None,
                None, None, None, None, None,
            )


class _EvalFFNMacroFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm_w, norm_eps: float, w_in, b_in, w_out, b_out, standard_swiglu: bool, scale: float):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            xc = _ensure_aligned_contig(x, 16)
            if xc.size(0) == 0:
                ctx.empty = True
                return xc.clone()
            ctx.empty = False
            norm_wc = _ensure_aligned_contig(norm_w, 16)
            x_norm, rstd = ops.rmsnorm_fwd(xc, norm_wc, norm_eps)
            vg = _linear_fwd(ops, x_norm, w_in, b_in)
            del x_norm
            act = ops.swiglu_fwd(vg, standard_swiglu)
            out = _linear_fwd(ops, act, w_out, b_out, res=xc, scale=scale, beta=1.0)
            del act
            win_s, win_v = _snapshot_weight_guard(w_in)
            wout_s, wout_v = _snapshot_weight_guard(w_out)
            ctx.save_for_backward(xc, rstd, vg, norm_wc, win_s, wout_s)
            ctx.meta = (w_in, w_out, win_v, wout_v, standard_swiglu, scale)
            return out

    @staticmethod
    def backward(ctx, d_out):
        _reject_create_graph()
        _assert_strict_fp32()
        if ctx.empty:
            return d_out, None, None, None, None, None, None, None, None
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            xc, rstd, vg, norm_wc, win_s, wout_s = ctx.saved_tensors
            w_in, w_out, win_v, wout_v, standard_swiglu, scale = ctx.meta
            _check_weight_guard(w_in, win_s, win_v, "ffn.w_in.weight")
            _check_weight_guard(w_out, wout_s, wout_v, "ffn.w_out.weight")
            do = _ensure_aligned_contig(d_out, 16)
            d_act = _linear_b1(ops, do, w_out, scale=scale)
            d_vg = ops.swiglu_b1(d_act, vg, standard_swiglu)
            del d_act
            d_x_norm = _linear_b1(ops, d_vg, w_in)
            del d_vg
            d_x = ops.rmsnorm_b1(d_x_norm, xc, norm_wc, rstd, do)
            return d_x, None, None, None, None, None, None, None, None


class _EvalReverseMacroFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, baseline, e, cutoff, rev_info: ReverseInfo, ln_w, ln_b, ln_eps: float, w1, b1, w2, b2):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            bc = _ensure_aligned_contig(baseline, 16)
            ec = _ensure_aligned_contig(e, 16)
            cut = cutoff.contiguous()
            if ec.size(0) == 0:
                ctx.empty = True
                return bc.clone()
            ctx.empty = False
            ln_wc = _ensure_aligned_contig(ln_w, 16)
            ln_bc = _ensure_aligned_contig(ln_b, 16)
            norm_out, mean, rstd = ops.reverse_prenorm_fwd(
                ec, cut, rev_info.rev, rev_info.valid_u8, ln_wc, ln_bc, ln_eps
            )
            h1 = _linear_fwd(ops, norm_out, w1, b1)
            del norm_out
            act = ops.silu_fwd(h1)
            mlp_out = _linear_fwd(ops, act, w2, b2)
            del act
            out = ops.reverse_postadd_fwd(bc, ec, mlp_out, cut)
            del mlp_out
            w1_s, w1_v = _snapshot_weight_guard(w1)
            w2_s, w2_v = _snapshot_weight_guard(w2)
            ctx.save_for_backward(
                ec, cut, mean, rstd, h1, rev_info.rev, rev_info.valid_u8, ln_wc,
                w1_s, w2_s,
            )
            ctx.meta = (w1, w2, w1_v, w2_v)
            return out

    @staticmethod
    def backward(ctx, d_out):
        _reject_create_graph()
        _assert_strict_fp32()
        if ctx.empty:
            return d_out, torch.zeros_like(d_out), None, None, None, None, None, None, None, None, None
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            ec, cut, mean, rstd, h1, rev, valid_u8, ln_wc, w1_s, w2_s = ctx.saved_tensors
            w1, w2, w1_v, w2_v = ctx.meta
            _check_weight_guard(w1, w1_s, w1_v, "reverse.mlp[0].weight")
            _check_weight_guard(w2, w2_s, w2_v, "reverse.mlp[2].weight")
            do = _ensure_aligned_contig(d_out, 16)
            d_act = _linear_b1(ops, do, w2)
            d_h1 = ops.silu_b1(d_act, h1)
            del d_act
            d_norm = _linear_b1(ops, d_h1, w1)
            del d_h1
            d_e = ops.reverse_prenorm_b1(
                d_norm, ec, cut, rev, valid_u8, mean, rstd, ln_wc, do
            )
            return do, d_e, None, None, None, None, None, None, None, None, None


class _EvalGeomMacroFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, initial, messages, w1, b1, w2, b2):
        _assert_strict_fp32()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            ic = _ensure_aligned_contig(initial, 16)
            mc = _ensure_aligned_contig(messages, 16)
            if ic.size(0) == 0:
                ctx.empty = True
                ctx.empty_dims = (int(ic.size(1)), int(mc.size(1)))
                w2_raw = w2.raw_weight() if isinstance(w2, PreSplitWeight) else w2
                out_dim = int(w2_raw.size(0))
                return ic.new_empty((0, out_dim))
            ctx.empty = False
            De = int(ic.size(1))
            if isinstance(w1, tuple):
                w1_init, w1_msg = w1
            else:
                w1_init = w1[:, :De]
                w1_msg = w1[:, De:]
            h1 = _linear_fwd(ops, ic, w1_init, b1)
            h1 = _linear_fwd(ops, mc, w1_msg, None, res=h1, scale=1.0, beta=1.0)
            act = ops.silu_fwd(h1)
            out = _linear_fwd(ops, act, w2, b2)
            del act
            w1i_s, w1i_v = _snapshot_weight_guard(w1_init)
            w1m_s, w1m_v = _snapshot_weight_guard(w1_msg)
            w2_s, w2_v = _snapshot_weight_guard(w2)
            ctx.save_for_backward(h1, w1i_s, w1m_s, w2_s)
            ctx.meta = (w1_init, w1_msg, w2, w1i_v, w1m_v, w2_v)
            return out

    @staticmethod
    def backward(ctx, d_out):
        _reject_create_graph()
        _assert_strict_fp32()
        if ctx.empty:
            d_init_dim, d_msg_dim = ctx.empty_dims
            return (
                d_out.new_zeros((0, d_init_dim)),
                d_out.new_zeros((0, d_msg_dim)),
                None, None, None, None,
            )
        with torch.amp.autocast(device_type="cuda", enabled=False):
            ops = load_ops()
            h1, w1i_s, w1m_s, w2_s = ctx.saved_tensors
            w1_init, w1_msg, w2, w1i_v, w1m_v, w2_v = ctx.meta
            _check_weight_guard(w1_init, w1i_s, w1i_v, "geom[0].weight[init]")
            _check_weight_guard(w1_msg, w1m_s, w1m_v, "geom[0].weight[msg]")
            _check_weight_guard(w2, w2_s, w2_v, "geom[2].weight")
            do = _ensure_aligned_contig(d_out, 16)
            d_act = _linear_b1(ops, do, w2)
            d_h1 = ops.silu_b1(d_act, h1)
            del d_act
            d_init = _linear_b1(ops, d_h1, w1_init)
            d_msg = _linear_b1(ops, d_h1, w1_msg)
            return d_init, d_msg, None, None, None, None
