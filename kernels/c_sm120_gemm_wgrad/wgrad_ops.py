"""SM120 Full-TMA (UTMALDG.2D + UTMASTG.2D + UTMAREDG.2D.ADD) Persistent Stream-K BF16->FP32 Wgrad ops."""
from __future__ import annotations

from collections import Counter
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Optional
import torch

_SO_PATH = Path(__file__).resolve().parent / "lib_c_sm120_gemm_wgrad.so"
_LIB_LOADED = False

# Policy / env toggle:
#   - E113_C_SM120_WGRAD=1 enables SM120 TMA wgrad globally (or set via mixprec policy c_sm120_wgrad=true)
#   - E113_C_SM120_WGRAD_DUAL=1 forces dual-pair stashing even on large-E edge tensors
#   - E113_C_SM120_WGRAD_DUAL_MAX_K controls K threshold for dual-pair stashing (default 4096 = all node layers)
_POLICY_ENABLED: Optional[bool] = None
_FP8_MODE: Optional[str] = None
_DUAL_STASH_ALL: bool = False
_DUAL_MAX_K: int = int(os.environ.get("E113_C_SM120_WGRAD_DUAL_MAX_K", "4096"))

SM120_WGRAD_COUNTS: Counter[str] = Counter()


def load_sm120_wgrad_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops, "c_sm120_gemm_wgrad") or not hasattr(
        torch.ops.c_sm120_gemm_wgrad, "wgrad_single"
    ):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {_SO_PATH}. Build it with: python kernels/c_sm120_gemm_wgrad/build.py"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def set_sm120_wgrad_enabled(enabled: bool, dual_stash_all: bool = False) -> None:
    global _POLICY_ENABLED, _DUAL_STASH_ALL
    _POLICY_ENABLED = bool(enabled)
    _DUAL_STASH_ALL = bool(dual_stash_all)
    if _POLICY_ENABLED:
        load_sm120_wgrad_library()


def set_sm120_wgrad_fp8_mode(mode: str) -> None:
    global _FP8_MODE
    m = str(mode).strip().lower()
    if m not in ("none", "mxfp8", "fp8_tile"):
        raise ValueError(f"c_sm120_wgrad_fp8 must be none|mxfp8|fp8_tile, got {mode!r}")
    from kernels.c_sm120_gemm_wgrad_fp8 import set_sm120_wgrad_fp8_mode as _set_fp8
    _set_fp8(m)
    _FP8_MODE = m


def get_sm120_wgrad_fp8_mode() -> str:
    if _FP8_MODE is not None:
        return _FP8_MODE
    v = os.environ.get("E113_C_SM120_WGRAD_FP8", "none").strip().lower()
    return v if v in ("mxfp8", "fp8_tile") else "none"


def is_sm120_wgrad_enabled() -> bool:
    if _POLICY_ENABLED is not None:
        return _POLICY_ENABLED
    v = os.environ.get("E113_C_SM120_WGRAD", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def _is_dual_stash_all() -> bool:
    if _DUAL_STASH_ALL:
        return True
    v = os.environ.get("E113_C_SM120_WGRAD_DUAL", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def reset_sm120_wgrad_counts() -> None:
    SM120_WGRAD_COUNTS.clear()


def _can_use_tma(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not (a.is_cuda and b.is_cuda):
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False
    if a.shape[0] != b.shape[0]:
        return False
    m = a.shape[1]
    n = b.shape[1]
    if m == 0 or n == 0 or (m & 63) != 0 or (n & 63) != 0:
        return False
    if not (a.is_contiguous() and b.is_contiguous()):
        return False
    if (a.data_ptr() & 15) != 0 or (b.data_ptr() & 15) != 0:
        return False
    return True


def _select_capped_cfg(m: int, n: int, k: int, sm_limit: int, beta_one: bool):
    div128 = (m % 128 == 0) and (n % 128 == 0)
    div128x256 = (m % 128 == 0) and (n % 256 == 0)
    if k <= 4096 and not beta_one:
        # Exact full-tile grid (grid_ctas == num_tiles) => has_splits=False:
        # ZERO cudaMemsetAsync, ZERO shared workspace, ZERO atomic UTMAREDG, 100% GreenCtx deadlock-free!
        if div128 and m * n >= 524288:
            tiles = (m // 128) * (n // 128)
            return (6, tiles, 0, 0)
        tiles = (m // 64) * (n // 64)
        return (0, tiles, 0, 0)
    if div128x256 and m * n >= 262144:
        return (7, sm_limit, 1, 0)
    if div128:
        return (5, sm_limit, 1, 0)
    return (0, sm_limit * 2, 1, 0)


def _is_mx_pair(x) -> bool:
    return isinstance(x, tuple) and len(x) == 2


def sm120_bf16_wgrad_f32(
    a,
    b,
    out: Optional[torch.Tensor] = None,
    beta_one: bool = False,
    sm_limit: Optional[int] = None,
) -> torch.Tensor:
    """Compute C = (beta_one ? C : 0) + a^T @ b where a, b are [K,MN] bf16 OR pre-quantized MXFP8 (fp8, sf) pairs."""
    if _is_mx_pair(a) and _is_mx_pair(b):
        from kernels.c_sm120_gemm_wgrad_fp8 import sm120_pure_mxfp8_wgrad_f32
        SM120_WGRAD_COUNTS["pure_mxfp8_b1" if beta_one else "pure_mxfp8_s"] += 1
        return sm120_pure_mxfp8_wgrad_f32(a, b, out=out, beta_one=beta_one, sm_limit=sm_limit)
    if _is_mx_pair(a) or _is_mx_pair(b):
        from kernels.c_sm120_gemm_wgrad_fp8 import quant_bf16_to_mxfp8, sm120_pure_mxfp8_wgrad_f32
        a_mx = a if _is_mx_pair(a) else quant_bf16_to_mxfp8(a)
        b_mx = b if _is_mx_pair(b) else quant_bf16_to_mxfp8(b)
        SM120_WGRAD_COUNTS["pure_mxfp8_b1" if beta_one else "pure_mxfp8_s"] += 1
        return sm120_pure_mxfp8_wgrad_f32(a_mx, b_mx, out=out, beta_one=beta_one, sm_limit=sm_limit)
    if _can_use_tma(a, b) and (
        out is None or (out.is_cuda and out.dtype == torch.float32 and out.is_contiguous() and (out.data_ptr() & 15) == 0)
    ):
        from kernels.c_sm120_gemm_wgrad_fp8 import is_sm120_mxfp8_wgrad_fused
        fp8_mode = get_sm120_wgrad_fp8_mode()
        if is_sm120_mxfp8_wgrad_fused() and (a.shape[1] * b.shape[1] >= 1048576) and (a.shape[0] >= 256):
            from kernels.c_sm120_gemm_wgrad_fp8 import can_use_sm120_wgrad_fp8, sm120_fp8_wgrad_f32
            if can_use_sm120_wgrad_fp8(a, b):
                suf = "b1" if beta_one else "s"
                SM120_WGRAD_COUNTS[f"fp8_prequant_{suf}"] += 1
                return sm120_fp8_wgrad_f32(a, b, out=out, beta_one=beta_one, mode="prequant", sm_limit=sm_limit)
        if fp8_mode != "none":
            from kernels.c_sm120_gemm_wgrad_fp8 import can_use_sm120_wgrad_fp8, sm120_fp8_wgrad_f32
            if can_use_sm120_wgrad_fp8(a, b):
                suf = "b1" if beta_one else "s"
                SM120_WGRAD_COUNTS[f"fp8_{fp8_mode}_{suf}"] += 1
                return sm120_fp8_wgrad_f32(a, b, out=out, beta_one=beta_one, mode=fp8_mode, sm_limit=sm_limit)
        load_sm120_wgrad_library()
        SM120_WGRAD_COUNTS["accum_b1" if beta_one else "single"] += 1
        if sm_limit is not None and sm_limit > 0:
            cfg, grid_ctas, use_atom, coop = _select_capped_cfg(a.shape[1], b.shape[1], a.shape[0], sm_limit, beta_one)
            return torch.ops.c_sm120_gemm_wgrad.wgrad_single_sk(a, b, out, 1 if beta_one else 0, cfg, grid_ctas, use_atom, coop)
        return torch.ops.c_sm120_gemm_wgrad.wgrad_single(a, b, out, 1 if beta_one else 0)

    SM120_WGRAD_COUNTS["fallback"] += 1
    k, m = a.shape
    n = b.shape[1]
    if k == 0 or m == 0 or n == 0:
        if out is not None:
            if not beta_one:
                out.zero_()
            return out
        return torch.zeros((m, n), dtype=torch.float32, device=a.device)
    res = torch.mm(a.t(), b, out_dtype=torch.float32)
    if out is not None:
        if beta_one:
            out.add_(res)
        else:
            out.copy_(res)
        return out
    return res


def sm120_bf16_wgrad_dual_f32(
    a1,
    b1,
    a2,
    b2,
    out: Optional[torch.Tensor] = None,
    beta_one: bool = False,
    sm_limit: Optional[int] = None,
) -> torch.Tensor:
    """Compute C = (beta_one ? C : 0) + a1^T @ b1 + a2^T @ b2 in a single SM120 TMA launch."""
    if _is_mx_pair(a1) or _is_mx_pair(b1) or _is_mx_pair(a2) or _is_mx_pair(b2):
        from kernels.c_sm120_gemm_wgrad_fp8 import quant_bf16_to_mxfp8, sm120_pure_mxfp8_wgrad_dual_f32
        a1_mx = a1 if _is_mx_pair(a1) else quant_bf16_to_mxfp8(a1)
        b1_mx = b1 if _is_mx_pair(b1) else quant_bf16_to_mxfp8(b1)
        a2_mx = a2 if _is_mx_pair(a2) else quant_bf16_to_mxfp8(a2)
        b2_mx = b2 if _is_mx_pair(b2) else quant_bf16_to_mxfp8(b2)
        SM120_WGRAD_COUNTS["pure_mxfp8_dual"] += 1
        return sm120_pure_mxfp8_wgrad_dual_f32(a1_mx, b1_mx, a2_mx, b2_mx, out=out, beta_one=beta_one, sm_limit=sm_limit)
    if (
        _can_use_tma(a1, b1)
        and _can_use_tma(a2, b2)
        and a1.shape[1] == a2.shape[1]
        and b1.shape[1] == b2.shape[1]
        and (
            out is None
            or (out.is_cuda and out.dtype == torch.float32 and out.is_contiguous() and (out.data_ptr() & 15) == 0)
        )
    ):
        from kernels.c_sm120_gemm_wgrad_fp8 import is_sm120_mxfp8_wgrad_fused
        fp8_mode = get_sm120_wgrad_fp8_mode()
        if is_sm120_mxfp8_wgrad_fused() and (a1.shape[1] * b1.shape[1] >= 1048576) and (a1.shape[0] >= 256 or a2.shape[0] >= 256):
            from kernels.c_sm120_gemm_wgrad_fp8 import can_use_sm120_wgrad_fp8, sm120_fp8_wgrad_dual_f32
            kt = a1.shape[0] + a2.shape[0]
            if can_use_sm120_wgrad_fp8(a1, b1, k_total=kt) and can_use_sm120_wgrad_fp8(a2, b2, k_total=kt):
                SM120_WGRAD_COUNTS["fp8_prequant_dual"] += 1
                return sm120_fp8_wgrad_dual_f32(a1, b1, a2, b2, out=out, beta_one=beta_one, mode="prequant", sm_limit=sm_limit)
        if fp8_mode != "none":
            from kernels.c_sm120_gemm_wgrad_fp8 import can_use_sm120_wgrad_fp8, sm120_fp8_wgrad_dual_f32
            kt = a1.shape[0] + a2.shape[0]
            if can_use_sm120_wgrad_fp8(a1, b1, k_total=kt) and can_use_sm120_wgrad_fp8(a2, b2, k_total=kt):
                SM120_WGRAD_COUNTS[f"fp8_{fp8_mode}_dual"] += 1
                return sm120_fp8_wgrad_dual_f32(a1, b1, a2, b2, out=out, beta_one=beta_one, mode=fp8_mode, sm_limit=sm_limit)
        load_sm120_wgrad_library()
        SM120_WGRAD_COUNTS["dual"] += 1
        if sm_limit is not None and sm_limit > 0:
            cfg, grid_ctas, use_atom, coop = _select_capped_cfg(a1.shape[1], b1.shape[1], a1.shape[0] + a2.shape[0], sm_limit, beta_one)
            return torch.ops.c_sm120_gemm_wgrad.wgrad_dual_sk(a1, b1, a2, b2, out, 1 if beta_one else 0, cfg, grid_ctas, use_atom, coop)
        return torch.ops.c_sm120_gemm_wgrad.wgrad_dual(a1, b1, a2, b2, out, 1 if beta_one else 0)

    SM120_WGRAD_COUNTS["fallback"] += 1
    c = sm120_bf16_wgrad_f32(a1, b1, out=out, beta_one=beta_one, sm_limit=sm_limit)
    return sm120_bf16_wgrad_f32(a2, b2, out=c, beta_one=True, sm_limit=sm_limit)


def _dequant_sfp16_g32_to_f32(xh: torch.Tensor, es: torch.Tensor) -> torch.Tensor:
    M, D = xh.shape
    if M == 0:
        return xh.new_empty((0, D), dtype=torch.float32)
    scale = (es.to(torch.int32) << 23).view(torch.float32)
    return (xh.to(torch.float32).view(M, D // 32, 32) * scale.unsqueeze(-1)).view(M, D).contiguous()


def _quant_f32_to_sfp16_g32_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = x.shape
    if M == 0:
        return x.new_empty((0, D), dtype=torch.float16), x.new_empty((0, D // 32), dtype=torch.uint8)
    xg = x.contiguous().view(M, D // 32, 32)
    amax = xg.abs().amax(dim=-1)
    em = (amax.view(torch.int32) >> 23) & 0xFF
    es = torch.where(em == 0, 127, torch.where(em > 15, torch.where(em < 254, em - 14, 240), 1)).to(torch.uint8)
    inv_s = ((254 - es.to(torch.int32)) << 23).view(torch.float32)
    xh = (xg * inv_s.unsqueeze(-1)).to(torch.float16).view(M, D).contiguous()
    return xh, es.contiguous()



_BETA1_GRAD_ACCUM: bool = False
_BETA1_SAFETY_LOCKOUT: bool = False
_BETA1_LOCK = threading.Lock()
_ACTIVE_BETA1_TASKS: set[int] = set()
SM120_WGRAD_BETA1_COUNTS: Counter[str] = Counter()


def _current_graph_task_id() -> int:
    try:
        return int(torch._C._current_graph_task_id())
    except Exception:
        return -1


def set_sm120_beta1_grad_accum(enabled: bool, *, safety_lockout: Optional[bool] = None) -> None:
    global _BETA1_GRAD_ACCUM, _BETA1_SAFETY_LOCKOUT
    _BETA1_GRAD_ACCUM = bool(enabled)
    if safety_lockout is not None:
        _BETA1_SAFETY_LOCKOUT = bool(safety_lockout)


def is_sm120_beta1_grad_accum_enabled() -> bool:
    if _BETA1_SAFETY_LOCKOUT:
        return False
    env = os.environ.get("E113_C_SM120_BETA1_GRAD_ACCUM", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    return _BETA1_GRAD_ACCUM


def _register_beta1_task(tid: int) -> None:
    with _BETA1_LOCK:
        _ACTIVE_BETA1_TASKS.add(tid)
    try:
        # NEW-P1-2: normal queue_callback ONLY discards tid (does NOT drain/swallow
        # _TASK_CLEANUP_FNS so PyTorch's normal queued _cleanup_tid callbacks run and
        # propagate any join_async_wgrad exceptions!).
        torch.autograd.Variable._execution_engine.queue_callback(
            lambda _t=tid: _unregister_beta1_task(_t, drain_cleanups=False, clear_cleanups=False)
        )
    except Exception:
        pass


_TASK_CLEANUP_FNS: dict[int, list] = {}


def _unregister_beta1_task(
    tid: int, *, drain_cleanups: bool = False, clear_cleanups: bool = True
) -> None:
    with _BETA1_LOCK:
        _ACTIVE_BETA1_TASKS.discard(tid)
        fns = _TASK_CLEANUP_FNS.pop(tid, None) if (drain_cleanups or clear_cleanups) else None
    if drain_cleanups and fns:
        for fn in fns:
            try:
                fn()
            except Exception:
                pass


class _Beta1RootScopeFn(torch.autograd.Function):
    """Pass-through root node placed strictly ABOVE loss so its backward runs FIRST (before any
    user hook registered on loss) and registers the exact root graph_task_id without lazy latching (P0-1)."""

    @staticmethod
    def forward(ctx, loss: torch.Tensor, tid_box: list) -> torch.Tensor:
        ctx.tid_box = tid_box
        return loss.view_as(loss)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tid = _current_graph_task_id()
        if tid >= 0:
            ctx.tid_box[0] = tid
            _register_beta1_task(tid)
        return grad_out, None


def beta1_grad_accum_backward(loss: torch.Tensor, *args, **kwargs):
    """Run loss.backward(*args, **kwargs) with exact root graph_task_id beta=1 scope (P0-1).

    Thread-safe & reentrancy-safe: ONLY the exact root graph_task_id of this backward() call is
    added to _ACTIVE_BETA1_TASKS (BEFORE any loss hook runs), so early nested torch.autograd.grad()
    in loss hooks or concurrent threads can NEVER hijack the scope!
    """
    if (
        not torch.is_grad_enabled()
        or not is_sm120_beta1_grad_accum_enabled()
        or not isinstance(loss, torch.Tensor)
        or not loss.requires_grad
    ):
        return loss.backward(*args, **kwargs)
    _inputs = kwargs.get("inputs", None)
    if _inputs is None and len(args) >= 4:
        _inputs = args[3]
    _cg_flag = bool(kwargs.get("create_graph", False))
    if not _cg_flag and len(args) >= 3:
        _cg_flag = bool(args[2])
    if _inputs is not None or _cg_flag:
        return loss.backward(*args, **kwargs)
    tid_box = [-1]
    scoped_loss = _Beta1RootScopeFn.apply(loss, tid_box)
    _aborted = True
    try:
        res = scoped_loss.backward(*args, **kwargs)
        _aborted = False
        return res
    finally:
        if tid_box[0] >= 0:
            _unregister_beta1_task(tid_box[0], drain_cleanups=_aborted)


def is_in_beta1_grad_accum_scope() -> bool:
    tid = _current_graph_task_id()
    if tid < 0:
        return False
    with _BETA1_LOCK:
        return (tid in _ACTIVE_BETA1_TASKS) and (len(_ACTIVE_BETA1_TASKS) == 1)


def get_sm120_beta1_grad_accum_stats() -> dict[str, int]:
    return dict(SM120_WGRAD_BETA1_COUNTS)


def reset_sm120_beta1_grad_accum_stats() -> None:
    SM120_WGRAD_BETA1_COUNTS.clear()


def restore_param_grad_if_missing(
    param: Optional[torch.Tensor], g: Optional[torch.Tensor]
) -> None:
    """P1-1: Reattach a popped param.grad if an exception aborts kernel launch."""
    if g is not None and param is not None and param.grad is None:
        param.grad = g


def pop_param_grad_for_beta1(param: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Pop an existing exclusive-storage FP32 leaf param.grad for direct beta=1 wgrad accum.

    Hardened against P0-1, P0-2, P0-3, P1-2:
      - Requires active beta1_grad_accum_scope() (Trainer full loss.backward() only)
      - Rejects create_graph=True (torch.is_grad_enabled()) and CUDA Graph stream capture
      - Rejects any param with registered tensor hooks (param._backward_hooks)
      - Requires exclusive contiguous FP32 CUDA storage (no flat-buffer or bucket-view slice)
    """
    tid = _current_graph_task_id()
    if tid < 0:
        return None
    if not is_sm120_beta1_grad_accum_enabled():
        return None
    if param is None or (not param.is_cuda) or torch.is_grad_enabled():
        return None
    if not param.is_leaf:
        return None
    if getattr(param, "_backward_hooks", None):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    with _BETA1_LOCK:
        if (tid not in _ACTIVE_BETA1_TASKS) or (len(_ACTIVE_BETA1_TASKS) != 1):
            return None
        g = param.grad
        if g is None or (not g.is_cuda) or g.dtype != torch.float32 or (not g.is_contiguous()):
            return None
        if g.shape != param.shape or g.requires_grad:
            return None
        if g._base is not None:
            return None
        if g.storage_offset() != 0:
            return None
        if g.untyped_storage().nbytes() != g.numel() * g.element_size():
            return None
        # Reject any address-range overlap with param (catches offset-storage / from_dlpack / strided aliases)
        g_lo = int(g.data_ptr())
        g_hi = g_lo + g.numel() * g.element_size()
        p_lo = int(param.data_ptr())
        if param.numel() == 0:
            p_hi = p_lo
        else:
            min_off = 0
            max_off = 0
            for sz, st in zip(param.shape, param.stride()):
                if sz > 1:
                    delta = (sz - 1) * st
                    if delta < 0:
                        min_off += delta
                    else:
                        max_off += delta
            es = param.element_size()
            p_hi = p_lo + (max_off + 1) * es
            p_lo = p_lo + min_off * es
        if g_lo < p_hi and p_lo < g_hi:
            return None
        param.grad = None
        SM120_WGRAD_BETA1_COUNTS["popped"] += 1
        return g


def _wgrad_stash_key(key: str):
    """P0-1: Scope B1 weight stash entries to the current graph_task_id so nested VJPs cannot steal them."""
    tid = _current_graph_task_id()
    return (tid, key) if tid >= 0 else key


def register_stash_cleanup(stash: dict, task_id: Optional[int] = None) -> None:
    """P0-1/P0-4: Clear transient per-backward stash entries for the finishing graph_task_id."""
    tid = _current_graph_task_id() if task_id is None else int(task_id)
    if tid >= 0:
        cbs = stash.setdefault("_task_cbs", set())
        if tid in cbs:
            return
        cbs.add(tid)

        def _cleanup_tid(_st: dict = stash, _tid: int = tid) -> None:
            first_err: Optional[BaseException] = None
            try:
                for k in [k for k in list(_st.keys()) if isinstance(k, tuple) and len(k) == 2 and k[0] == _tid]:
                    v = _st.pop(k, None)
                    if isinstance(v, tuple) and len(v) >= 3 and v[0] == "accum_async":
                        try:
                            from kernels.c_sm120_sm_sched.sm_sched import join_async_wgrad
                            join_async_wgrad(v[2], extra_outputs=(v[1],))
                        except Exception as exc:
                            if first_err is None:
                                first_err = exc
                        if len(v) >= 4 and v[3] is not None and v[3].grad is None:
                            v[3].grad = v[1]
                    elif isinstance(v, tuple) and len(v) >= 3 and v[0] == "accum":
                        if v[2] is not None and v[2].grad is None:
                            v[2].grad = v[1]
                if len(_st.get("_task_cbs", ())) <= 1:
                    for k in [k for k in list(_st.keys()) if not isinstance(k, tuple) and k not in ("_cb_registered", "_task_cbs")]:
                        _st.pop(k, None)
            finally:
                _st.get("_task_cbs", set()).discard(_tid)
            if first_err is not None:
                raise first_err

        with _BETA1_LOCK:
            if tid in _ACTIVE_BETA1_TASKS:
                _TASK_CLEANUP_FNS.setdefault(tid, []).append(_cleanup_tid)
        try:
            torch.autograd.Variable._execution_engine.queue_callback(_cleanup_tid)
        except Exception:
            cbs.discard(tid)
        return

    if stash.get("_cb_registered"):
        return
    stash["_cb_registered"] = True

    def _cleanup(_st: dict = stash) -> None:
        first_err: Optional[BaseException] = None
        try:
            for k, v in list(_st.items()):
                if k in ("_cb_registered", "_task_cbs"):
                    continue
                if isinstance(v, tuple) and len(v) >= 3 and v[0] == "accum_async":
                    try:
                        from kernels.c_sm120_sm_sched.sm_sched import join_async_wgrad
                        join_async_wgrad(v[2], extra_outputs=(v[1],))
                    except Exception as exc:
                        if first_err is None:
                            first_err = exc
                    if len(v) >= 4 and v[3] is not None and v[3].grad is None:
                        v[3].grad = v[1]
                elif isinstance(v, tuple) and len(v) >= 3 and v[0] == "accum":
                    if v[2] is not None and v[2].grad is None:
                        v[2].grad = v[1]
        finally:
            _st.clear()
        if first_err is not None:
            raise first_err

    try:
        torch.autograd.Variable._execution_engine.queue_callback(_cleanup)
    except Exception:
        stash.pop("_cb_registered", None)


def stash_b1_act(
    act_stash: dict,
    key: str,
    b1_ctx_id: int,
    val: Optional[torch.Tensor],
    scale: Optional[torch.Tensor] = None,
) -> None:
    """Deposit a B1 activation-gradient keyed by B1 ctx id for the current backward (P0-4 safe).
    Dict keying deduplicates reentrant tensor-hook re-executions of the same B1 ctx while
    accumulating distinct simultaneous VJPs and clearing pruned entries via queue_callback.
    """
    skey = _wgrad_stash_key(key)
    register_stash_cleanup(act_stash)
    slot = act_stash.get(skey)
    if slot is None:
        act_stash[skey] = {b1_ctx_id: (val, scale)}
    elif isinstance(slot, dict):
        slot[b1_ctx_id] = (val, scale)
    else:
        act_stash[skey] = {-1: slot, b1_ctx_id: (val, scale)}


def pop_b1_act(
    act_stash: Optional[dict],
    key: str,
    anchor_grad: Optional[torch.Tensor],
    *,
    want_sfp16: bool = False,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Consume B1 activation-gradient ONLY when autograd anchor_grad arrived (P0-4).
    - anchor_grad is None -> (None, None) (never leaks pruned-VJP state into energy-only backward).
    - 1 contributor -> zero-overhead passthrough.
    - >1 contributors -> additive FP32 sum (re-quantized to SFP16 if want_sfp16 and any SFP16).
    """
    if anchor_grad is None or act_stash is None:
        return None, None
    slot = act_stash.pop(_wgrad_stash_key(key), None)
    if slot is None:
        return None, None
    if not isinstance(slot, dict):
        return slot
    if len(slot) == 0:
        return None, None
    if len(slot) == 1:
        return next(iter(slot.values()))
    total_f32 = None
    any_sfp16 = False
    for val, scale in slot.values():
        if val is None:
            continue
        if scale is not None:
            any_sfp16 = True
            v_f32 = _dequant_sfp16_g32_to_f32(val, scale)
        else:
            v_f32 = val.float() if val.dtype != torch.float32 else val
        total_f32 = v_f32 if total_f32 is None else (total_f32 + v_f32)
    if total_f32 is None:
        return None, None
    if want_sfp16 and any_sfp16:
        return _quant_f32_to_sfp16_g32_ref(total_f32)
    return total_f32, None


def stash_b1_wgrad(
    stash: Optional[dict],
    key: str,
    a: torch.Tensor,
    b: torch.Tensor,
    sm_limit: Optional[int] = None,
    *,
    param: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """B1-node wgrad helper: either stash for Dual-Pair / beta=1 fusion in Fwd-node, or return directly.
    P0-4: if key is already stashed by an earlier B1 invocation on the same forward ctx, return dW directly
    so PyTorch autograd accumulates additively instead of overwriting.
    """
    skey = _wgrad_stash_key(key)
    if stash is not None and skey not in stash:
        register_stash_cleanup(stash)
        k_est = (a[0].shape[0] * 64) if _is_mx_pair(a) else a.shape[0]
        if k_est <= _DUAL_MAX_K or _is_dual_stash_all():
            stash[skey] = ("pair", a, b)
            return None
        g = pop_param_grad_for_beta1(param)
        if g is not None:
            try:
                dw = sm120_bf16_wgrad_f32(a, b, out=g, beta_one=True, sm_limit=sm_limit)
            except BaseException:
                restore_param_grad_if_missing(param, g)
                raise
            stash[skey] = ("accum", dw, param)
        else:
            dw = sm120_bf16_wgrad_f32(a, b, sm_limit=sm_limit)
            stash[skey] = ("accum", dw)
        return None
    g = pop_param_grad_for_beta1(param)
    if g is not None:
        try:
            return sm120_bf16_wgrad_f32(a, b, out=g, beta_one=True, sm_limit=sm_limit)
        except BaseException:
            restore_param_grad_if_missing(param, g)
            raise
    return sm120_bf16_wgrad_f32(a, b, sm_limit=sm_limit)


def finish_fwd_wgrad(
    stash: Optional[dict],
    key: str,
    a: Optional[torch.Tensor],
    b: Optional[torch.Tensor],
    sm_limit: Optional[int] = None,
    *,
    param: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fwd-node wgrad helper: fuse with stashed B1 wgrad via Dual-Pair TMA or beta=1 UTMAREDG.2D.ADD."""
    skey = _wgrad_stash_key(key)
    entry = stash.pop(skey, None) if stash is not None else None
    if entry is not None and entry[0] == "accum_async":
        from kernels.c_sm120_sm_sched.sm_sched import join_async_wgrad
        _orig_p = entry[3] if len(entry) >= 4 else None
        try:
            join_async_wgrad(entry[2], extra_outputs=(entry[1],))
        except BaseException:
            restore_param_grad_if_missing(_orig_p, entry[1])
            raise
        entry = ("accum", entry[1], _orig_p) if _orig_p is not None else ("accum", entry[1])
    if a is None or b is None:
        if entry is None:
            return None
        if entry[0] == "accum":
            return entry[1]
        g = pop_param_grad_for_beta1(param)
        if g is not None:
            try:
                return sm120_bf16_wgrad_f32(entry[1], entry[2], out=g, beta_one=True, sm_limit=sm_limit)
            except BaseException:
                restore_param_grad_if_missing(param, g)
                raise
        return sm120_bf16_wgrad_f32(entry[1], entry[2], sm_limit=sm_limit)

    if entry is None:
        g = pop_param_grad_for_beta1(param)
        if g is not None:
            try:
                return sm120_bf16_wgrad_f32(a, b, out=g, beta_one=True, sm_limit=sm_limit)
            except BaseException:
                restore_param_grad_if_missing(param, g)
                raise
        return sm120_bf16_wgrad_f32(a, b, sm_limit=sm_limit)
    if entry[0] == "accum":
        _orig_p = entry[2] if len(entry) >= 3 else None
        try:
            return sm120_bf16_wgrad_f32(a, b, out=entry[1], beta_one=True, sm_limit=sm_limit)
        except BaseException:
            restore_param_grad_if_missing(_orig_p, entry[1])
            raise
    g = pop_param_grad_for_beta1(param)
    if g is not None:
        try:
            return sm120_bf16_wgrad_dual_f32(entry[1], entry[2], a, b, out=g, beta_one=True, sm_limit=sm_limit)
        except BaseException:
            restore_param_grad_if_missing(param, g)
            raise
    return sm120_bf16_wgrad_dual_f32(entry[1], entry[2], a, b, sm_limit=sm_limit)
