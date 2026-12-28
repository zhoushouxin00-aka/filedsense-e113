"""SM120 SM-Level Scheduling Engine: Multi-Stream Co-Scheduling + CUDA Green Contexts.

Modes:
  - "none":      Serial execution on current stream (0 overhead).
  - "stream":    Dedicated low-priority aux stream for independent leaf wgrads running
                 concurrently with memory-bound attention core / norm / dgrad kernels
                 (zero host sync, full 110-SM dynamic work-stealing, CachingAllocator-safe).
  - "green_ctx": Hybrid CUDA Green Context SM partitioning (main stream stays full 110 SMs for
                 solo/long ops; secondary Green Context with capped SMs executes concurrent
                 wgrads without Split-K over-subscription or main-stream SM starvation).

Scopes:
  - "attn":      Default (Attention B2 dW_qkv_b1 + dW_out_fwd only).
  - "all":       full-network expansion across Attention, Edge-FFN, Rev-MLP, Geo-G,
                 and Node-FFN B2 wgrads.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Tuple
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_sm120_sm_sched.so"
_LIB_LOADED = False

VALID_SM_SCHED_MODES = ("none", "stream", "green_ctx")
VALID_SM_SCHED_SCOPES = ("attn", "all")
_EVENT_POOL_MASK = 255  # matches kEventPoolSize = 256 in ops.cpp

_MODE: str = "none"
_PRIMARY_SMS: int = 64  # gives 64 + 46 SM split on 110-SM RTX PRO 5000 Blackwell
_SCOPE: str = "attn"
_DEFER_B1_STASH: bool = False

# Persistent per-(device) stream & per-(device, primary_sms) GreenCtx ExternalStream wrappers.
# Never discarded destructively so PyTorch CUDACachingAllocator record_stream() refs remain valid.
_DEV_PRIO_STREAMS: dict[int, dict[str, Any]] = {}
_DEV_GCTX_STREAMS: dict[Tuple[int, int], dict[str, Any]] = {}
_DEV_EVENT_SLOTS: dict[int, int] = {}
SM120_SM_SCHED_COUNTS: Counter[str] = Counter()


def load_c_sm120_sm_sched_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_sm120_sm_sched, "init_green_ctx"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {_SO_PATH}; build with: python kernels/c_sm120_sm_sched/build.py"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def set_c_sm120_sm_sched_mode(
    mode: str,
    primary_sms: int = 64,
    scope: Optional[str] = None,
    defer_b1_stash: Optional[bool] = None,
) -> None:
    global _MODE, _PRIMARY_SMS, _SCOPE, _DEFER_B1_STASH
    mode = str(mode).strip().lower()
    if mode not in VALID_SM_SCHED_MODES:
        raise ValueError(f"Invalid c_sm120_sm_sched mode {mode!r}; expected one of {VALID_SM_SCHED_MODES}")
    norm_scope = None
    if scope is not None:
        norm_scope = str(scope).strip().lower()
        if norm_scope not in VALID_SM_SCHED_SCOPES:
            raise ValueError(f"Invalid c_sm120_sm_sched scope {norm_scope!r}; expected one of {VALID_SM_SCHED_SCOPES}")
    if mode != "none":
        load_c_sm120_sm_sched_library()
    _MODE = mode
    _PRIMARY_SMS = int(primary_sms)
    if norm_scope is not None:
        _SCOPE = norm_scope
    if defer_b1_stash is not None:
        _DEFER_B1_STASH = bool(defer_b1_stash)


def set_c_sm120_sm_sched_scope(scope: str) -> None:
    global _SCOPE
    scope = str(scope).strip().lower()
    if scope not in VALID_SM_SCHED_SCOPES:
        raise ValueError(f"Invalid c_sm120_sm_sched scope {scope!r}; expected one of {VALID_SM_SCHED_SCOPES}")
    _SCOPE = scope


def get_c_sm120_sm_sched_mode() -> str:
    env = os.environ.get("E113_C_SM120_SM_SCHED", "").strip().lower()
    if env in VALID_SM_SCHED_MODES:
        return env
    return _MODE


def get_c_sm120_sm_sched_scope() -> str:
    env = os.environ.get("E113_C_SM120_SM_SCHED_SCOPE", "").strip().lower()
    if env in VALID_SM_SCHED_SCOPES:
        return env
    return _SCOPE


def get_c_sm120_sm_sched_primary_sms() -> int:
    env = os.environ.get("E113_C_SM120_SM_SCHED_PRIMARY_SMS", "").strip()
    if env:
        try:
            v = int(env)
            if v > 0:
                return v
        except ValueError:
            pass
    return _PRIMARY_SMS


def is_defer_b1_stash_enabled() -> bool:
    env = os.environ.get("E113_C_SM120_SM_SCHED_DEFER_B1", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return _DEFER_B1_STASH


def is_sm_sched_enabled_for(site: str = "attn") -> bool:
    """Return True if async wgrad scheduling is active for the given network site."""
    if get_c_sm120_sm_sched_mode() == "none":
        return False
    sites_env = os.environ.get("E113_C_SM120_SM_SCHED_SITES", "").strip().lower()
    if sites_env:
        allowed = {s.strip() for s in sites_env.split(",") if s.strip()}
        return site in allowed
    if site == "attn":
        return True
    return get_c_sm120_sm_sched_scope() == "all"


def get_sm120_sm_sched_stats() -> dict[str, int]:
    return dict(SM120_SM_SCHED_COUNTS)


def reset_sm120_sm_sched_stats() -> None:
    SM120_SM_SCHED_COUNTS.clear()


def _get_prio_streams(dev: int) -> dict[str, Any]:
    st = _DEV_PRIO_STREAMS.get(dev)
    if st is not None:
        return st
    load_c_sm120_sm_sched_library()
    ops = torch.ops.c_sm120_sm_sched
    total_sms, hi_ptr, lo_ptr = ops.create_priority_streams(dev)
    st = {
        "total_sms": int(total_sms),
        "hi_ptr": int(hi_ptr),
        "lo_ptr": int(lo_ptr),
        "hi_stream": torch.cuda.ExternalStream(int(hi_ptr), device=torch.device("cuda", dev)),
        "lo_stream": torch.cuda.ExternalStream(int(lo_ptr), device=torch.device("cuda", dev)),
    }
    _DEV_PRIO_STREAMS[dev] = st
    return st


def _get_gctx_streams(dev: int, primary_sms: int) -> dict[str, Any]:
    key = (dev, int(primary_sms))
    st = _DEV_GCTX_STREAMS.get(key)
    if st is not None:
        return st
    # Ensure device state + event pool initialized first
    _get_prio_streams(dev)
    ops = torch.ops.c_sm120_sm_sched
    p_sms, s_sms, p_ptr, s_ptr = ops.init_green_ctx(dev, int(primary_sms))
    st = {
        "p_sms": int(p_sms),
        "s_sms": int(s_sms),
        "p_ptr": int(p_ptr),
        "s_ptr": int(s_ptr),
        "p_stream": torch.cuda.ExternalStream(int(p_ptr), device=torch.device("cuda", dev)),
        "s_stream": torch.cuda.ExternalStream(int(s_ptr), device=torch.device("cuda", dev)),
    }
    _DEV_GCTX_STREAMS[key] = st
    return st


def _alloc_event_pair(dev: int) -> Tuple[int, int]:
    slot_in = _DEV_EVENT_SLOTS.get(dev, 0) & _EVENT_POOL_MASK
    slot_out = (slot_in + 1) & _EVENT_POOL_MASK
    _DEV_EVENT_SLOTS[dev] = (slot_in + 2) & _EVENT_POOL_MASK
    return slot_in, slot_out


def get_aux_wgrad_sm_limit(dev: int) -> Optional[int]:
    """Return secondary Green Context SM count if green_ctx mode is active, else None."""
    if get_c_sm120_sm_sched_mode() != "green_ctx":
        return None
    gc = _get_gctx_streams(dev, get_c_sm120_sm_sched_primary_sms())
    return gc["s_sms"]


def _flatten_tensors(items: Iterable[Any]) -> Tuple[torch.Tensor, ...]:
    """Flatten Tensor / MXFP8 (fp8, sf) tuple / nested iterables into raw CUDA/CPU Tensors."""
    out = []
    for x in items:
        if x is None:
            continue
        if isinstance(x, torch.Tensor):
            out.append(x)
        elif isinstance(x, (tuple, list)):
            for sub in x:
                if isinstance(sub, torch.Tensor):
                    out.append(sub)
    return tuple(out)


def _operand_k_est(x: Any) -> int:
    if isinstance(x, tuple) and len(x) == 2:
        return int(x[0].shape[0]) * 64
    return int(x.shape[0])


def _operand_cuda_dev(x: Any) -> Tuple[bool, Optional[int]]:
    t = x[0] if (isinstance(x, tuple) and len(x) == 2) else x
    if isinstance(t, torch.Tensor) and t.is_cuda:
        return True, t.get_device()
    return False, None


def pin_stash_tensors(stash: Optional[dict], key: str) -> Tuple[torch.Tensor, ...]:
    """Return any CUDA tensors currently held in wgrad_stash[key] so callers can record_stream."""
    if stash is None:
        return ()
    from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key
    skey = _wgrad_stash_key(key)
    if skey not in stash:
        return ()
    entry = stash[skey]
    if not entry:
        return ()
    kind = entry[0]
    if kind == "pair":
        return _flatten_tensors((entry[1], entry[2]))
    if kind in ("accum", "accum_async"):
        return (entry[1],) if entry[1] is not None else ()
    return ()


def launch_async_wgrad(
    fn: Callable[[], Optional[torch.Tensor]],
    inputs: Iterable[Optional[torch.Tensor]],
    dev: Optional[int] = None,
    *,
    site: str = "attn",
) -> Tuple[Optional[torch.Tensor], Optional[Tuple[int, int, int, Optional[torch.Tensor]]]]:
    """Launch an independent leaf wgrad concurrently on the aux stream (stream or green_ctx).

    Returns (out_tensor, join_handle). Caller MUST pass join_handle to join_async_wgrad()
    before returning out_tensor to autograd / AccumulateGrad!
    """
    mode = get_c_sm120_sm_sched_mode()
    if mode == "none":
        return fn(), None

    # Materialize & flatten Tensor / MXFP8 (fp8, sf) pairs so device discovery
    # never consumes inputs and EVERY fp8+sf buffer gets record_stream(aux_stream)!
    inputs = _flatten_tensors(inputs)
    if dev is None:
        for t in inputs:
            if t is not None and t.is_cuda:
                dev = t.get_device()
                break
        if dev is None:
            return fn(), None

    if mode == "green_ctx":
        gc = _get_gctx_streams(dev, get_c_sm120_sm_sched_primary_sms())
        aux_stream = gc["s_stream"]
        aux_ptr = gc["s_ptr"]
        SM120_SM_SCHED_COUNTS["gctx_wgrad"] += 1
    else:
        pr = _get_prio_streams(dev)
        aux_stream = pr["lo_stream"]
        aux_ptr = pr["lo_ptr"]
        SM120_SM_SCHED_COUNTS["stream_wgrad"] += 1
    SM120_SM_SCHED_COUNTS[f"site_{site}"] += 1

    main_stream = torch.cuda.current_stream(dev)
    main_ptr = main_stream.cuda_stream
    slot_in, slot_out = _alloc_event_pair(dev)

    # Pure GPU-side event dependency: aux waits for main inputs to be ready
    torch.ops.c_sm120_sm_sched.record_and_wait(dev, main_ptr, aux_ptr, slot_in)
    for t in inputs:
        if t is not None and t.is_cuda:
            t.record_stream(aux_stream)

    with torch.cuda.stream(aux_stream):
        out = fn()

    return out, (dev, aux_ptr, slot_out, out)


def join_async_wgrad(
    handle: Optional[Tuple[int, int, int, Optional[torch.Tensor]]],
    *,
    extra_outputs: Iterable[Optional[torch.Tensor]] = (),
) -> None:
    """Pure GPU-side join: current main stream waits for aux wgrad completion (ZERO host sync)."""
    if handle is None:
        return
    dev, aux_ptr, slot_out, out = handle
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = main_stream.cuda_stream
    torch.ops.c_sm120_sm_sched.record_and_wait(dev, aux_ptr, main_ptr, slot_out)
    if out is not None and out.is_cuda:
        out.record_stream(main_stream)
    for t in extra_outputs:
        if t is not None and t.is_cuda:
            t.record_stream(main_stream)
    SM120_SM_SCHED_COUNTS["joins"] += 1


def join_stash_entry(stash: Optional[dict], key: str, handle: Optional[Tuple[int, int, int, Optional[torch.Tensor]]]) -> None:
    """Join an async stash_b1_wgrad launch and record_stream any stashed accum tensor on main_stream."""
    if handle is None:
        return
    extra = pin_stash_tensors(stash, key)
    join_async_wgrad(handle, extra_outputs=extra)


def launch_async_stash_wgrad(
    stash: Optional[dict],
    key: str,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    site: str,
    defer_if_stashed: bool = False,
    param: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[Tuple[int, int, int, Optional[torch.Tensor]]]]:
    """Async wrapper for kernels.c_sm120_gemm_wgrad.stash_b1_wgrad.

    Zero-overhead passthrough when stash_b1_wgrad will only stash Python refs (K <= _DUAL_MAX_K)
    or when sm_sched is inactive for `site`.
    When `defer_if_stashed=True` and `stash is not None`, stores `("accum_async", dw, handle)` in
    `stash[key]` and returns `(None, None)` so the wgrad keeps executing across autograd nodes
    until `launch_async_finish_wgrad` / `finish_fwd_wgrad` consumes it (still 100% joined before
    returning `dW` to autograd/DDP!).
    """
    from kernels.c_sm120_gemm_wgrad.wgrad_ops import (
        _DUAL_MAX_K,
        _is_dual_stash_all,
        _wgrad_stash_key,
        pop_param_grad_for_beta1,
        register_stash_cleanup,
        restore_param_grad_if_missing,
        sm120_bf16_wgrad_f32,
        stash_b1_wgrad,
    )

    skey = _wgrad_stash_key(key)
    can_stash = (stash is not None) and (skey not in stash)
    # Fast path: pair-stashing launches NO GPU kernel!
    if can_stash and (_operand_k_est(a) <= _DUAL_MAX_K or _is_dual_stash_all()):
        register_stash_cleanup(stash)
        stash[skey] = ("pair", a, b)
        return None, None

    a_cuda, dev = _operand_cuda_dev(a)
    if not is_sm_sched_enabled_for(site) or not a_cuda or dev is None:
        return stash_b1_wgrad(stash, key, a, b, param=param), None
    sm_lim = get_aux_wgrad_sm_limit(dev)
    g = pop_param_grad_for_beta1(param)
    if g is not None:
        try:
            dw, h = launch_async_wgrad(
                lambda _a=a, _b=b, _out=g, _lim=sm_lim: sm120_bf16_wgrad_f32(_a, _b, out=_out, beta_one=True, sm_limit=_lim),
                (a, b, g),
                dev=dev,
                site=site,
            )
        except BaseException:
            restore_param_grad_if_missing(param, g)
            raise
    else:
        dw, h = launch_async_wgrad(
            lambda _a=a, _b=b, _lim=sm_lim: sm120_bf16_wgrad_f32(_a, _b, sm_limit=_lim),
            (a, b),
            dev=dev,
            site=site,
        )
    if can_stash:
        register_stash_cleanup(stash)
        if defer_if_stashed and h is not None:
            stash[skey] = ("accum_async", dw, h, param) if g is not None else ("accum_async", dw, h)
            return None, None
        stash[skey] = ("accum", dw, param) if g is not None else ("accum", dw)
        return None, h
    return dw, h


def launch_async_finish_wgrad(
    stash: Optional[dict],
    key: str,
    a: Optional[torch.Tensor],
    b: Optional[torch.Tensor],
    *,
    site: str,
    param: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[Tuple[int, int, int, Optional[torch.Tensor]]]]:
    """Async wrapper for kernels.c_sm120_gemm_wgrad.finish_fwd_wgrad.

    Safely pins ALL stashed tensors (pair or accum) via record_stream BEFORE popping from `stash`,
    and handles `("accum_async", dw, prior_h)` seamlessly (FIFO on same aux_stream, or joins if
    running on main_stream / different stream).
    """
    from kernels.c_sm120_gemm_wgrad.wgrad_ops import (
        _wgrad_stash_key,
        pop_param_grad_for_beta1,
        restore_param_grad_if_missing,
        sm120_bf16_wgrad_dual_f32,
        sm120_bf16_wgrad_f32,
    )

    skey = _wgrad_stash_key(key)
    entry = stash.pop(skey, None) if stash is not None else None

    # No fwd operand (e.g. dy is None)
    if a is None or b is None:
        if entry is None:
            return None, None
        if entry[0] == "accum":
            return entry[1], None
        if entry[0] == "accum_async":
            # P1-1: Must join before returning dw to autograd, restoring param.grad on failure!
            _orig_p = entry[3] if len(entry) >= 4 else None
            try:
                join_async_wgrad(entry[2], extra_outputs=(entry[1],))
            except BaseException:
                restore_param_grad_if_missing(_orig_p, entry[1])
                raise
            return entry[1], None
        # entry is ("pair", a1, b1)
        a1, b1 = entry[1], entry[2]
        a1_cuda, dev = _operand_cuda_dev(a1)
        g = pop_param_grad_for_beta1(param)
        try:
            if not is_sm_sched_enabled_for(site) or not a1_cuda or dev is None:
                if g is not None:
                    return sm120_bf16_wgrad_f32(a1, b1, out=g, beta_one=True), None
                return sm120_bf16_wgrad_f32(a1, b1), None
            sm_lim = get_aux_wgrad_sm_limit(dev)
            if g is not None:
                return launch_async_wgrad(
                    lambda _a1=a1, _b1=b1, _out=g, _lim=sm_lim: sm120_bf16_wgrad_f32(_a1, _b1, out=_out, beta_one=True, sm_limit=_lim),
                    (a1, b1, g),
                    dev=dev,
                    site=site,
                )
        except BaseException:
            restore_param_grad_if_missing(param, g)
            raise
        return launch_async_wgrad(
            lambda _a1=a1, _b1=b1, _lim=sm_lim: sm120_bf16_wgrad_f32(_a1, _b1, sm_limit=_lim),
            (a1, b1),
            dev=dev,
            site=site,
        )

    # Fwd operand present
    a_cuda, dev = _operand_cuda_dev(a)
    if not is_sm_sched_enabled_for(site) or not a_cuda or dev is None:
        if entry is None:
            g = pop_param_grad_for_beta1(param)
            if g is not None:
                try:
                    return sm120_bf16_wgrad_f32(a, b, out=g, beta_one=True), None
                except BaseException:
                    restore_param_grad_if_missing(param, g)
                    raise
            return sm120_bf16_wgrad_f32(a, b), None
        if entry[0] == "accum_async":
            _orig_p = entry[3] if len(entry) >= 4 else None
            try:
                join_async_wgrad(entry[2], extra_outputs=(entry[1],))
                return sm120_bf16_wgrad_f32(a, b, out=entry[1], beta_one=True), None
            except BaseException:
                restore_param_grad_if_missing(_orig_p, entry[1])
                raise
        if entry[0] == "accum":
            _orig_p = entry[2] if len(entry) >= 3 else None
            try:
                return sm120_bf16_wgrad_f32(a, b, out=entry[1], beta_one=True), None
            except BaseException:
                restore_param_grad_if_missing(_orig_p, entry[1])
                raise
        g = pop_param_grad_for_beta1(param)
        if g is not None:
            try:
                return sm120_bf16_wgrad_dual_f32(entry[1], entry[2], a, b, out=g, beta_one=True), None
            except BaseException:
                restore_param_grad_if_missing(param, g)
                raise
        return sm120_bf16_wgrad_dual_f32(entry[1], entry[2], a, b), None
    sm_lim = get_aux_wgrad_sm_limit(dev)
    if entry is None:
        g = pop_param_grad_for_beta1(param)
        if g is not None:
            try:
                return launch_async_wgrad(
                    lambda _a=a, _b=b, _out=g, _lim=sm_lim: sm120_bf16_wgrad_f32(_a, _b, out=_out, beta_one=True, sm_limit=_lim),
                    (a, b, g),
                    dev=dev,
                    site=site,
                )
            except BaseException:
                restore_param_grad_if_missing(param, g)
                raise
        return launch_async_wgrad(
            lambda _a=a, _b=b, _lim=sm_lim: sm120_bf16_wgrad_f32(_a, _b, sm_limit=_lim),
            (a, b),
            dev=dev,
            site=site,
        )

    if entry[0] == "accum_async":
        dw_prev, prior_h = entry[1], entry[2]
        _orig_p = entry[3] if len(entry) >= 4 else None
        try:
            mode = get_c_sm120_sm_sched_mode()
            if mode == "green_ctx":
                target_ptr = _get_gctx_streams(dev, get_c_sm120_sm_sched_primary_sms())["s_ptr"]
            else:
                target_ptr = _get_prio_streams(dev)["lo_ptr"]
            if prior_h is not None and prior_h[1] != target_ptr:
                join_async_wgrad(prior_h, extra_outputs=(dw_prev,))
            return launch_async_wgrad(
                lambda _a=a, _b=b, _out=dw_prev, _lim=sm_lim: sm120_bf16_wgrad_f32(_a, _b, out=_out, beta_one=True, sm_limit=_lim),
                (a, b, dw_prev),
                dev=dev,
                site=site,
            )
        except BaseException:
            restore_param_grad_if_missing(_orig_p, dw_prev)
            raise

    if entry[0] == "accum":
        dw_prev = entry[1]
        _orig_p = entry[2] if len(entry) >= 3 else None
        try:
            return launch_async_wgrad(
                lambda _a=a, _b=b, _out=dw_prev, _lim=sm_lim: sm120_bf16_wgrad_f32(_a, _b, out=_out, beta_one=True, sm_limit=_lim),
                (a, b, dw_prev),
                dev=dev,
                site=site,
            )
        except BaseException:
            restore_param_grad_if_missing(_orig_p, dw_prev)
            raise

    # entry is ("pair", a1, b1)
    a1, b1 = entry[1], entry[2]
    g = pop_param_grad_for_beta1(param)
    if g is not None:
        try:
            return launch_async_wgrad(
                lambda _a1=a1, _b1=b1, _a2=a, _b2=b, _out=g, _lim=sm_lim: sm120_bf16_wgrad_dual_f32(_a1, _b1, _a2, _b2, out=_out, beta_one=True, sm_limit=_lim),
                (a1, b1, a, b, g),
                dev=dev,
                site=site,
            )
        except BaseException:
            restore_param_grad_if_missing(param, g)
            raise
    return launch_async_wgrad(
        lambda _a1=a1, _b1=b1, _a2=a, _b2=b, _lim=sm_lim: sm120_bf16_wgrad_dual_f32(_a1, _b1, _a2, _b2, sm_limit=_lim),
        (a1, b1, a, b),
        dev=dev,
        site=site,
    )
