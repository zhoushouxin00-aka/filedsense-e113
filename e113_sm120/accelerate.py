"""1-line model acceleration API: enable(), disable(), and accelerated() context manager."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import os
from pathlib import Path
from typing import Any, Iterator
import warnings
import weakref

import torch

from .device import device_info, ensure_repo_on_syspath, is_available
from .presets import PRESETS, build_policy, get_preset, resolve_preset_name
from .telemetry import record_sdk_fallback, record_sdk_hit

_ACTIVE_PRESET: str | None = None
_ACTIVE_POLICY: Any = None
_ACTIVE_PHASE: str | None = None
_MIXPREC_INSTALLED: bool = False
_MULTISCALE_INSTALLED_BY_SDK: dict[str, bool] = {}
_PENDING_RESTORE: dict[str, Any] | None = None


@dataclass(frozen=True)
class EnableResult:
    """Structured result returned by e113_sm120.enable()."""

    requested_preset: str
    active_preset: str
    phase: str
    policy: Any
    model_hooks_installed: bool
    sm120_active: bool
    fallback_used: bool
    fallback_reason: str | None = None


def current_preset() -> str | None:
    """Return the currently active preset name (or None if disabled)."""
    return _ACTIVE_PRESET


def current_policy() -> Any:
    """Return the currently active mixprec Policy (or None)."""
    return _ACTIVE_POLICY


def _is_mixprec_active() -> bool:
    if _MIXPREC_INSTALLED:
        return True
    try:
        from mixprec import install as mp_install

        return bool(mp_install._STATE.get("phase") is not None or mp_install._LIVE_TRAINERS)
    except Exception:
        return False


def _has_attached_cg_runner() -> bool:
    try:
        from mixprec import install as mp_install

        return any(getattr(tr, "_e113_cg_runner", None) is not None for tr in list(mp_install._LIVE_TRAINERS))
    except Exception:
        return False


def _set_attn_prec_mode(prec_mode: int) -> None:
    os.environ["SM120_ATTN_PREC_MODE"] = str(int(prec_mode))
    try:
        import kernels.c_bf16c_attn.attn_bf16c as ab

        ab._SM120_FWD_B1_PREC_MODE = int(prec_mode)
    except Exception:
        pass


def _apply_sm120_runtime_toggles(policy: Any, *, allow_load_binaries: bool = True) -> None:
    """Directly configure all SM120 subsystem runtime toggles to match `policy`."""
    ensure_repo_on_syspath()

    # 1. wgrad + wgrad_fp8 + fused pure-MXFP8 wgrad
    fp8_mode = str(getattr(policy, "c_sm120_wgrad_fp8", "none") or "none") if allow_load_binaries else "none"
    fused_mx = bool(getattr(policy, "c_sm120_mxfp8_wgrad_fused", False)) and allow_load_binaries
    want_wgrad = (
        bool(getattr(policy, "c_sm120_wgrad", False)) or fp8_mode != "none" or fused_mx
    ) and allow_load_binaries
    try:
        from kernels.c_sm120_gemm_wgrad import (
            set_sm120_wgrad_enabled,
            set_sm120_wgrad_fp8_mode,
            wgrad_ops as _wops,
        )

        dual_stash_all = (
            bool(getattr(policy, "c_sm120_wgrad_dual_stash_all", _wops._DUAL_STASH_ALL))
            if want_wgrad
            else False
        )
        set_sm120_wgrad_enabled(want_wgrad, dual_stash_all=dual_stash_all)
        set_sm120_wgrad_fp8_mode(fp8_mode if want_wgrad else "none")
        from kernels.c_sm120_gemm_wgrad import set_sm120_beta1_grad_accum
        cg = getattr(policy, "cuda_graph", None)
        want_cg = bool(cg is not None and getattr(cg, "enabled", False)) or _has_attached_cg_runner()
        b1_pol = getattr(policy, "c_sm120_beta1_grad_accum", None)
        want_b1 = bool(b1_pol is True) and want_wgrad and (not want_cg)
        set_sm120_beta1_grad_accum(want_b1, safety_lockout=want_cg)
    except Exception:
        pass
    try:
        from kernels.c_sm120_gemm_wgrad_fp8 import set_sm120_mxfp8_wgrad_fused

        set_sm120_mxfp8_wgrad_fused(fused_mx)
    except Exception:
        pass

    # 2. swiglu act_quant
    try:
        from kernels.c_sm120_gemm_swiglu import set_c_sm120_act_quant

        aq = str(getattr(policy, "c_sm120_act_quant", "none") or "none") if allow_load_binaries else "none"
        set_c_sm120_act_quant(aq)
    except Exception:
        pass

    # 3. silu + sfp16_rev_edge
    try:
        from kernels.c_sm120_gemm_silu import (
            set_c_sm120_sfp16_rev_edge_enabled,
            set_c_sm120_silu_enabled,
        )

        want = bool(getattr(policy, "c_sm120_silu", False)) and allow_load_binaries
        want_re = bool(getattr(policy, "c_sm120_sfp16_rev_edge", False)) and allow_load_binaries
        set_c_sm120_silu_enabled(want)
        set_c_sm120_sfp16_rev_edge_enabled(want_re)
    except Exception:
        pass

    # 4 & 5. attn_proj, attn_fwd_b1 & attn_recompute_dp
    try:
        from kernels.c_bf16c_attn.attn_bf16c import (
            set_c_sm120_attn_fwd_b1,
            set_c_sm120_attn_proj,
            set_c_sm120_attn_recompute_dp,
        )

        want_proj = bool(getattr(policy, "c_sm120_attn_proj", False)) and allow_load_binaries
        want_fb1 = bool(getattr(policy, "c_sm120_attn_fwd_b1", False)) and allow_load_binaries
        want_rdp = bool(getattr(policy, "c_sm120_attn_recompute_dp", False)) and allow_load_binaries
        set_c_sm120_attn_proj(want_proj)
        set_c_sm120_attn_fwd_b1(want_fb1)
        set_c_sm120_attn_recompute_dp(want_rdp)
    except Exception:
        pass

    # 6. attn_b2
    try:
        from kernels.c_sm120_attn_b2 import set_c_sm120_attn_b2_enabled

        want = bool(getattr(policy, "c_sm120_attn_b2", False)) and allow_load_binaries
        set_c_sm120_attn_b2_enabled(want)
    except Exception:
        pass

    # 7. sm_sched (init-once GreenCtx guard: set_c_sm120_sm_sched_mode never wipes live _DEV_*_STREAMS handles)
    try:
        from kernels.c_sm120_sm_sched import set_c_sm120_sm_sched_mode

        sched = str(getattr(policy, "c_sm120_sm_sched", "none") or "none") if allow_load_binaries else "none"
        scope = str(getattr(policy, "c_sm120_sm_sched_scope", "attn") or "attn")
        primary_sms = int(getattr(policy, "c_sm120_sm_sched_primary_sms", 64))
        defer_b1 = bool(getattr(policy, "c_sm120_sm_sched_defer_b1", False)) if allow_load_binaries else False
        set_c_sm120_sm_sched_mode(
            sched,
            primary_sms=primary_sms,
            scope=scope,
            defer_b1_stash=defer_b1,
        )
    except Exception:
        pass

    # 8. recompute
    try:
        from kernels.c_sm120_gemm_recompute import set_sm120_recompute_mode

        rec = str(getattr(policy, "c_sm120_recompute", "none") or "none") if allow_load_binaries else "none"
        set_sm120_recompute_mode(rec)
    except Exception:
        pass

    # 9. csr_scatter
    try:
        from kernels.c_sm120_csr_scatter import set_c_sm120_csr_scatter_enabled

        csr_pol = getattr(policy, "c_sm120_csr_scatter", None)
        csr_env_raw = os.environ.get("E113_C_SM120_CSR_SCATTER", "").strip().lower()
        if csr_pol is None:
            want_csr = csr_env_raw in ("1", "true", "yes", "on")
        elif csr_pol is True:
            want_csr = csr_env_raw not in ("0", "false", "no", "off")
        else:
            want_csr = False
        set_c_sm120_csr_scatter_enabled(want_csr and allow_load_binaries)
    except Exception:
        pass

    # cuBLAS TF32 flag
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high" if bool(getattr(policy, "native_tf32", False)) else "highest")


def _capture_runtime_state() -> dict[str, Any]:
    """Snapshot all global SM120 / mixprec runtime toggles for clean restoration."""
    ensure_repo_on_syspath()
    mp_policy = None
    try:
        from mixprec import policy as P

        mp_policy = P.current()
    except Exception:
        mp_policy = None
    if torch.cuda.is_available():
        try:
            cublas_tf32 = bool(torch._C._get_cublas_allow_tf32())
        except Exception:
            cublas_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    else:
        cublas_tf32 = False
    state: dict[str, Any] = {
        "active_preset": _ACTIVE_PRESET,
        "active_policy": _ACTIVE_POLICY,
        "mixprec_policy": mp_policy,
        "mixprec_was_installed": _is_mixprec_active(),
        "active_phase": _ACTIVE_PHASE,
        "attn_prec_env": os.environ.get("SM120_ATTN_PREC_MODE"),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "allow_tf32": cublas_tf32,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
        "allow_fp16_red": getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
        "allow_bf16_red": getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None),
    }
    try:
        from kernels.c_sm120_gemm_wgrad import (
            get_sm120_wgrad_fp8_mode,
            is_sm120_wgrad_enabled,
            wgrad_ops as _wops,
        )
        from kernels.c_sm120_gemm_wgrad import is_sm120_beta1_grad_accum_enabled
        state["wgrad"] = is_sm120_wgrad_enabled()
        state["wgrad_dual_stash_all"] = bool(_wops._DUAL_STASH_ALL)
        state["wgrad_fp8"] = get_sm120_wgrad_fp8_mode()
        state["beta1_grad_accum"] = bool(getattr(_wops, "_BETA1_GRAD_ACCUM", False))
        state["beta1_safety_lockout"] = bool(getattr(_wops, "_BETA1_SAFETY_LOCKOUT", False))
    except Exception:
        pass
    try:
        from kernels.c_sm120_gemm_wgrad_fp8 import is_sm120_mxfp8_wgrad_fused
        state["mxfp8_wgrad_fused"] = is_sm120_mxfp8_wgrad_fused()
    except Exception:
        pass
    try:
        from kernels.c_sm120_gemm_swiglu import get_c_sm120_act_quant
        state["act_quant"] = get_c_sm120_act_quant()
    except Exception:
        pass
    try:
        from kernels.c_sm120_gemm_silu import (
            is_c_sm120_sfp16_rev_edge_enabled,
            is_c_sm120_silu_enabled,
        )
        state["silu"] = is_c_sm120_silu_enabled()
        state["sfp16_rev_edge"] = is_c_sm120_sfp16_rev_edge_enabled()
    except Exception:
        pass
    try:
        from kernels.c_bf16c_attn.attn_bf16c import (
            get_c_sm120_attn_recompute_dp_policy,
            is_c_sm120_attn_fwd_b1_enabled,
            is_c_sm120_attn_proj_enabled,
        )
        state["attn_proj"] = is_c_sm120_attn_proj_enabled()
        state["attn_fwd_b1"] = is_c_sm120_attn_fwd_b1_enabled()
        state["attn_recompute_dp"] = get_c_sm120_attn_recompute_dp_policy()
    except Exception:
        pass
    try:
        from kernels.c_sm120_attn_b2 import attn_sm120 as _ab2_mod, is_c_sm120_attn_b2_enabled
        state["attn_b2"] = is_c_sm120_attn_b2_enabled()
        state["attn_b2_overlap"] = bool(getattr(_ab2_mod, "_OVERLAP_BUCKETS", False))
    except Exception:
        pass
    try:
        from kernels.c_sm120_sm_sched import (
            get_c_sm120_sm_sched_mode,
            get_c_sm120_sm_sched_primary_sms,
            get_c_sm120_sm_sched_scope,
            is_defer_b1_stash_enabled,
        )
        state["sm_sched"] = get_c_sm120_sm_sched_mode()
        state["sm_sched_scope"] = get_c_sm120_sm_sched_scope()
        state["sm_sched_primary_sms"] = get_c_sm120_sm_sched_primary_sms()
        state["sm_sched_defer_b1"] = is_defer_b1_stash_enabled()
    except Exception:
        pass
    try:
        from kernels.c_sm120_gemm_recompute import get_sm120_recompute_mode
        state["recompute"] = get_sm120_recompute_mode()
    except Exception:
        pass
    try:
        from kernels.c_sm120_csr_scatter import csr_scatter_ops as _csr_mod
        state["csr_scatter"] = bool(getattr(_csr_mod, "_ENABLED", False))
    except Exception:
        pass
    try:
        from mixprec.multiscale_compat import get_installed_guards
        state["multiscale_guards"] = get_installed_guards()
        state["multiscale_installed_by_sdk"] = dict(_MULTISCALE_INSTALLED_BY_SDK)
    except Exception:
        pass
    try:
        from mixprec import install as _mp_inst
        ema_snap = []
        for _tr in list(_mp_inst._LIVE_TRAINERS):
            _st = getattr(_tr, "_e113_ema_warmup_state", None)
            ema_snap.append((weakref.ref(_tr), _st is not None, float(_st["warmup_offset"]) if _st is not None else 10.0))
        state["ema_warmup_trainers"] = ema_snap
    except Exception:
        pass
    state["pending_restore"] = dict(_PENDING_RESTORE) if _PENDING_RESTORE is not None else None
    return state



def _policy_want_bucket_view(pol: Any) -> bool:
    if pol is None:
        return False
    cg = getattr(pol, "cuda_graph", None)
    want_cg = bool(cg is not None and getattr(cg, "enabled", False))
    bv = getattr(pol, "c_ddp_bucket_view", None)
    return bool((bv if bv is not None else bool(getattr(pol, "c_comm_sync_elim", False))) and not want_cg)


def _policy_snapshot(pol: Any) -> str:
    """Full value snapshot of `pol` (including `sync_elim`, `groups`, and every Policy field)."""
    try:
        groups = sorted((str(k), repr(v)) for k, v in getattr(pol, "groups", {}).items())
    except Exception:
        groups = []
    return repr((pol, groups))


def flush_pending_restore() -> bool:
    """Synchronously flush a deferred bucket-view restore once 0 live DDP trainers remain (P0-7).

    Zero async weakref.finalize / atexit side effects; runs deterministic `gc.collect()` before
    checking `_LIVE_TRAINERS` and is strictly guarded by monotonic `policy_gen` AND full policy
    value snapshot (including `sync_elim` & `groups`) so any subsequent policy publish or
    in-place mutation cancels the pending restore cleanly without clobbering user state.
    """
    global _PENDING_RESTORE, _ACTIVE_PRESET, _ACTIVE_POLICY, _ACTIVE_PHASE
    pr = _PENDING_RESTORE
    if pr is None:
        return False
    from mixprec import install as mp_install, policy as P

    cur = P.current()
    if int(P._STATE.get("policy_gen", 0)) != pr["gen"] or _policy_snapshot(cur) != pr["compat_snapshot"]:
        _PENDING_RESTORE = None
        return False

    gc.collect()
    # Re-verify after gc.collect() in case a GC callback published/mutated policy or cleared _PENDING_RESTORE.
    if _PENDING_RESTORE is not pr:
        return False
    cur = P.current()
    if int(P._STATE.get("policy_gen", 0)) != pr["gen"] or _policy_snapshot(cur) != pr["compat_snapshot"]:
        _PENDING_RESTORE = None
        return False
    live_ddp = [
        tr for tr in list(mp_install._LIVE_TRAINERS)
        if isinstance(getattr(tr, "model", None), torch.nn.parallel.DistributedDataParallel)
    ]
    if live_ddp:
        # Blocking DDP trainer(s) still alive: keep pending restore intact (do NOT discard!).
        return False

    _PENDING_RESTORE = None
    mp_install.set_policy(pr["target_pol"])
    _ACTIVE_PRESET = pr["desired_preset"]
    _ACTIVE_POLICY = pr["desired_policy"]
    _ACTIVE_PHASE = pr["desired_phase"]
    return True


def _try_restore_policy_coherent(
    target_pol: Any,
    *,
    desired_preset: str | None,
    desired_policy: Any,
    desired_phase: str | None,
) -> tuple[BaseException | None, Any]:
    """Attempt mp_install.set_policy(target_pol); on immutable DDP bucket-view conflict, publish
    a bucket-view-compatible policy with all mutable fields restored (incl. c_ema_warmup) AND
    record synchronous generation-checked `_PENDING_RESTORE` (no async weakref.finalize, P0-7).
    Returns (original_error_or_None, live_published_policy).
    """
    global _PENDING_RESTORE
    from dataclasses import replace as _dc_replace
    from mixprec import install as mp_install, policy as P

    try:
        mp_install.set_policy(target_pol)
        _PENDING_RESTORE = None
        return None, P.current()
    except Exception as orig_exc:
        live_trainers = list(mp_install._LIVE_TRAINERS)
        ddp_trainers = [
            tr for tr in live_trainers
            if isinstance(getattr(tr, "model", None), torch.nn.parallel.DistributedDataParallel)
        ]
        if ddp_trainers and "gradient_as_bucket_view" in str(orig_exc):
            actual_gvs = {bool(getattr(tr.model, "gradient_as_bucket_view", False)) for tr in ddp_trainers}
            if len(actual_gvs) == 1:
                live_gv = next(iter(actual_gvs))
                try:
                    compat_pol = _dc_replace(target_pol, c_ddp_bucket_view=live_gv)
                    mp_install.set_policy(compat_pol)
                    _PENDING_RESTORE = {
                        "gen": int(P._STATE.get("policy_gen", 0)),
                        "compat_snapshot": _policy_snapshot(P.current()),
                        "target_pol": target_pol,
                        "desired_preset": desired_preset,
                        "desired_policy": desired_policy,
                        "desired_phase": desired_phase,
                    }
                    return orig_exc, P.current()
                except Exception:
                    pass
        return orig_exc, P.current()


def _restore_runtime_state(state: dict[str, Any]) -> None:
    global _ACTIVE_PRESET, _ACTIVE_POLICY, _ACTIVE_PHASE, _MIXPREC_INSTALLED
    ensure_repo_on_syspath()
    prev_tf32 = None
    if torch.cuda.is_available():
        try:
            prev_tf32 = bool(torch._C._get_cublas_allow_tf32())
        except Exception:
            prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.set_float32_matmul_precision("high" if bool(state["allow_tf32"]) else "highest")

    set_policy_err: BaseException | None = None
    live_mp_pol = None
    if _is_mixprec_active():
        from mixprec import install as mp_install, policy as P

        if not state.get("mixprec_was_installed", False) and hasattr(mp_install, "uninstall"):
            try:
                mp_install.uninstall()
                _MIXPREC_INSTALLED = False
            except Exception as exc:
                set_policy_err = exc
                live_mp_pol = P.current()
        else:
            target_pol = state.get("mixprec_policy")
            if target_pol is None:
                target_pol = state["active_policy"] if state["active_policy"] is not None else P.Policy()
            set_policy_err, live_mp_pol = _try_restore_policy_coherent(
                target_pol,
                desired_preset=state["active_preset"],
                desired_policy=state["active_policy"],
                desired_phase=state["active_phase"],
            )
        if set_policy_err is not None and prev_tf32 is not None:
            torch.set_float32_matmul_precision("high" if prev_tf32 else "highest")

    if set_policy_err is None:
        if state.get("nvidia_tf32_override") is None:
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        else:
            os.environ["NVIDIA_TF32_OVERRIDE"] = str(state["nvidia_tf32_override"])
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high" if bool(state["allow_tf32"]) else "highest")
            if "cudnn_allow_tf32" in state:
                torch.backends.cudnn.allow_tf32 = bool(state["cudnn_allow_tf32"])
        if state.get("allow_fp16_red") is not None and hasattr(
            torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"
        ):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = bool(state["allow_fp16_red"])
        if state.get("allow_bf16_red") is not None and hasattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
        ):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bool(state["allow_bf16_red"])

    # P0-7: Keep SDK _ACTIVE_POLICY strictly coherent with mixprec.policy.current() on partial restore!
    if set_policy_err is not None and live_mp_pol is not None:
        _ACTIVE_PRESET = getattr(live_mp_pol, "name", state["active_preset"])
        _ACTIVE_POLICY = live_mp_pol
        _ACTIVE_PHASE = state["active_phase"] or _ACTIVE_PHASE
    else:
        _ACTIVE_PRESET = state["active_preset"]
        _ACTIVE_POLICY = state["active_policy"]
        _ACTIVE_PHASE = state["active_phase"]

    if state["attn_prec_env"] is None:
        os.environ.pop("SM120_ATTN_PREC_MODE", None)
    else:
        _set_attn_prec_mode(int(state["attn_prec_env"]))

    if "wgrad" in state:
        try:
            from kernels.c_sm120_gemm_wgrad import set_sm120_wgrad_enabled
            set_sm120_wgrad_enabled(
                bool(state["wgrad"]),
                dual_stash_all=bool(state.get("wgrad_dual_stash_all", False)),
            )
        except Exception:
            pass
    if "wgrad_fp8" in state:
        try:
            from kernels.c_sm120_gemm_wgrad import set_sm120_wgrad_fp8_mode
            set_sm120_wgrad_fp8_mode(str(state["wgrad_fp8"]))
        except Exception:
            pass
    if "beta1_grad_accum" in state:
        try:
            from kernels.c_sm120_gemm_wgrad import set_sm120_beta1_grad_accum
            cg_attached = _has_attached_cg_runner()
            set_sm120_beta1_grad_accum(
                bool(state["beta1_grad_accum"]) and (not cg_attached),
                safety_lockout=bool(state.get("beta1_safety_lockout", False) or cg_attached),
            )
        except Exception:
            pass
    if "mxfp8_wgrad_fused" in state:
        try:
            from kernels.c_sm120_gemm_wgrad_fp8 import set_sm120_mxfp8_wgrad_fused
            set_sm120_mxfp8_wgrad_fused(bool(state["mxfp8_wgrad_fused"]))
        except Exception:
            pass
    if "act_quant" in state:
        try:
            from kernels.c_sm120_gemm_swiglu import set_c_sm120_act_quant
            set_c_sm120_act_quant(str(state["act_quant"]))
        except Exception:
            pass
    if "silu" in state or "sfp16_rev_edge" in state:
        try:
            from kernels.c_sm120_gemm_silu import (
                set_c_sm120_sfp16_rev_edge_enabled,
                set_c_sm120_silu_enabled,
            )
            if "silu" in state:
                set_c_sm120_silu_enabled(bool(state["silu"]))
            if "sfp16_rev_edge" in state:
                set_c_sm120_sfp16_rev_edge_enabled(bool(state["sfp16_rev_edge"]))
        except Exception:
            pass
    if "attn_proj" in state or "attn_fwd_b1" in state or "attn_recompute_dp" in state:
        try:
            from kernels.c_bf16c_attn.attn_bf16c import (
                set_c_sm120_attn_fwd_b1,
                set_c_sm120_attn_proj,
                set_c_sm120_attn_recompute_dp,
            )
            if "attn_proj" in state:
                set_c_sm120_attn_proj(bool(state["attn_proj"]))
            if "attn_fwd_b1" in state:
                set_c_sm120_attn_fwd_b1(bool(state["attn_fwd_b1"]))
            if "attn_recompute_dp" in state:
                set_c_sm120_attn_recompute_dp(bool(state["attn_recompute_dp"]))
        except Exception:
            pass
    if "attn_b2" in state:
        try:
            from kernels.c_sm120_attn_b2 import set_c_sm120_attn_b2_enabled
            set_c_sm120_attn_b2_enabled(
                bool(state["attn_b2"]),
                overlap_buckets=bool(state.get("attn_b2_overlap", False)),
            )
        except Exception:
            pass
    if "sm_sched" in state:
        try:
            from kernels.c_sm120_sm_sched import set_c_sm120_sm_sched_mode
            set_c_sm120_sm_sched_mode(
                str(state["sm_sched"]),
                primary_sms=int(state.get("sm_sched_primary_sms", 64)),
                scope=str(state.get("sm_sched_scope", "attn")),
                defer_b1_stash=bool(state.get("sm_sched_defer_b1", False)),
            )
        except Exception:
            pass
    if "recompute" in state:
        try:
            from kernels.c_sm120_gemm_recompute import set_sm120_recompute_mode
            set_sm120_recompute_mode(str(state["recompute"]))
        except Exception:
            pass
    if "csr_scatter" in state:
        try:
            from kernels.c_sm120_csr_scatter import set_c_sm120_csr_scatter_enabled
            set_c_sm120_csr_scatter_enabled(bool(state["csr_scatter"]))
        except Exception:
            pass
    if "multiscale_guards" in state:
        try:
            from mixprec import multiscale_compat as _mc
            prev_g = state["multiscale_guards"]
            if not prev_g.get("cco_guard", False):
                _mc.uninstall_clean_c_overlap_guard()
            if not prev_g.get("csr_bridge", False):
                _mc.uninstall_csr_eager_bridge()
            if not prev_g.get("unpadded_guard", False):
                _mc.uninstall_unpadded_csr_guard()
            if not prev_g.get("config", False):
                _mc.uninstall_config_compat()
            if any(prev_g.values()):
                _mc.install_multiscale_compat(
                    install_config=bool(prev_g.get("config", False)),
                    install_unpadded_guard=bool(prev_g.get("unpadded_guard", False)),
                    install_csr_bridge=bool(prev_g.get("csr_bridge", False)),
                    install_cco_guard=bool(prev_g.get("cco_guard", False)),
                )
            _MULTISCALE_INSTALLED_BY_SDK.clear()
            _MULTISCALE_INSTALLED_BY_SDK.update(state.get("multiscale_installed_by_sdk", {}))
        except Exception:
            pass
    if "ema_warmup_trainers" in state:
        try:
            from mixprec import install as _mp_inst, multiscale_compat as _mc
            seen_ids = set()
            for _tr_ref, _was_on, _off in state["ema_warmup_trainers"]:
                _tr = _tr_ref()
                if _tr is None:
                    continue
                seen_ids.add(id(_tr))
                if _was_on:
                    _mc.install_ema_warmup(_tr, enabled=True, warmup_offset=_off, warn_cold_start=False)
                else:
                    _mc.uninstall_ema_warmup(_tr)
            # Any trainer created inside the block that wasn't snapshotted gets reconciled to target policy
            _tgt_pol = state.get("mixprec_policy") or state.get("active_policy")
            _want_ema = bool(getattr(_tgt_pol, "c_ema_warmup", False)) if _tgt_pol is not None else False
            for _tr in list(_mp_inst._LIVE_TRAINERS):
                if id(_tr) not in seen_ids:
                    if _want_ema:
                        _mc.install_ema_warmup(_tr, enabled=True, warn_cold_start=False)
                    else:
                        _mc.uninstall_ema_warmup(_tr)
            _tr = None
        except Exception:
            _tr = None
    if set_policy_err is None and state.get("pending_restore") is not None and _is_mixprec_active():
        global _PENDING_RESTORE
        from mixprec import policy as _P_pr

        _prev_pr = dict(state["pending_restore"])
        _cur_now = _P_pr.current()
        if _policy_snapshot(_cur_now) == _prev_pr["compat_snapshot"]:
            _prev_pr["gen"] = int(_P_pr._STATE.get("policy_gen", 0))
            _PENDING_RESTORE = _prev_pr
            flush_pending_restore()
    if set_policy_err is not None:
        raise set_policy_err


def _policy_uses_sm120(policy: Any) -> bool:
    return bool(
        getattr(policy, "c_sm120_wgrad", False)
        or getattr(policy, "c_sm120_wgrad_fp8", "none") != "none"
        or getattr(policy, "c_sm120_mxfp8_wgrad_fused", False)
        or getattr(policy, "c_sm120_swiglu", False)
        or getattr(policy, "c_sm120_silu", False)
        or getattr(policy, "c_sm120_attn_proj", False)
        or getattr(policy, "c_sm120_attn_fwd_b1", False)
        or getattr(policy, "c_sm120_attn_b2", False)
        or getattr(policy, "c_sm120_sfp16_rev_edge", False)
        or getattr(policy, "c_sm120_attn_recompute_dp", False)
        or bool(getattr(policy, "c_sm120_csr_scatter", False))
        or bool(getattr(policy, "c_sm120_beta1_grad_accum", False))
        or getattr(policy, "c_sm120_sm_sched", "none") != "none"
        or getattr(policy, "c_sm120_recompute", "none") != "none"
        or getattr(policy, "c_sm120_act_quant", "none") != "none"
    )


def _policy_uses_nc_bf16_kernels(policy: Any) -> bool:
    return bool(
        getattr(policy, "edge_ffn_impl", None) is not None
        or getattr(policy, "attn_impl", None) is not None
        or getattr(policy, "rev_impl", None) is not None
        or getattr(policy, "geo_impl", None) is not None
    )


def _call_mp_install(mp_install: Any, phase: str, policy: Any, *, any_shape: bool) -> None:
    import inspect

    sig = inspect.signature(mp_install.install)
    if "any_shape" in sig.parameters:
        mp_install.install(phase, policy, any_shape=bool(any_shape))
    else:
        mp_install.install(phase, policy)


def enable(
    preset: str | Path | dict[str, Any] | Any = "c-sm120",
    *,
    phase: str | None = None,
    any_shape: bool = False,
    fallback_on_unsupported: bool = True,
    verbose: bool = True,
) -> EnableResult:
    """Activate SM120 / mixed-precision acceleration for FieldSense E113 in one line.

    Supported named presets:
      - ``"c-sm120"`` (default): Flagship SM120a conservative (C-stage) mixed-precision training (5M to 1.16B)
      - ``"c-sm120-cudagraph"``: Flagship C-stage + bucketed full-microbatch CUDA Graph capture
      - ``"nc-bf16"``: Recommended NC-stage BF16-resident Edge-FFN + Reverse-Edge + TF32 trunk
      - ``"nc-bf16-all"``: High-throughput NC-stage BF16-resident Edge-FFN/Rev/Geo/Attn acceleration
      - ``"c-tf32"``: Native cuBLAS TF32 C-stage fallback with strict FP32 encoder/head islands
    """
    global _ACTIVE_PRESET, _ACTIVE_POLICY, _ACTIVE_PHASE, _MIXPREC_INSTALLED

    ensure_repo_on_syspath()
    flush_pending_restore()
    requested_label = preset if isinstance(preset, str) else getattr(preset, "name", str(preset))
    canonical_name: str | None = None
    attn_prec_mode = 1
    inferred_phase = phase
    if isinstance(preset, str) and not preset.endswith(".toml"):
        canonical_name = resolve_preset_name(preset)
        spec = get_preset(canonical_name)
        attn_prec_mode = spec.attn_prec_mode
        requested_label = canonical_name
        if spec.phase == "eval":
            raise ValueError(
                "Preset 'eval-fp32' is for FP32-equivalent inference; call "
                "e113_sm120.enable_fp32_inference(model) instead of e113_sm120.enable()."
            )
        if inferred_phase is None:
            inferred_phase = spec.phase

    eff_phase = inferred_phase or "c"
    if eff_phase not in ("c", "nc"):
        raise ValueError(f"Unsupported phase {eff_phase!r}; expected 'c' or 'nc'.")
    phase = eff_phase

    policy = build_policy(preset, phase=phase)
    needs_sm120 = _policy_uses_sm120(policy)
    needs_nc_bf16 = phase == "nc" and _policy_uses_nc_bf16_kernels(policy)
    fallback_used = False
    fallback_reason: str | None = None
    active_name = canonical_name or getattr(policy, "name", requested_label)

    if needs_sm120 and not is_available(min_sm=(12, 0), require_binaries=True, phase="c", exact_sm120a=True):
        info = device_info()
        if not info["cuda_available"]:
            reason = "no_cuda_device"
            msg = "CUDA device not available for SM120 acceleration"
        elif not info["sm_120_capable"]:
            reason = f"unsupported_sm_{info['compute_capability']}"
            msg = f"GPU compute capability {info['compute_capability']} != (12, 0) required for SM120a kernels"
        else:
            missing_all = list(info["missing_extensions"]) + list(info.get("missing_base_extensions", []))
            missing = ", ".join(missing_all)
            reason = "missing_binaries"
            msg = (
                f"Missing compiled SM120/C binaries ({missing}). "
                f"Run `e113_sm120.build_all()` or `python -m e113_sm120 build`."
            )
        if not fallback_on_unsupported:
            raise RuntimeError(f"e113_sm120.enable({requested_label!r}) failed: {msg}")
        fallback_used = True
        fallback_reason = reason
        record_sdk_fallback("enable", reason)
        fallback_preset = "c-tf32" if phase == "c" else "nc-bf16"
        warnings.warn(
            f"[e113_sm120] {msg}; gracefully falling back from {requested_label!r} to {fallback_preset!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        policy = build_policy(fallback_preset, phase=phase)
        active_name = fallback_preset
        needs_sm120 = False
    elif needs_nc_bf16:
        import importlib.util as _iu

        has_cuda = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
        has_triton = _iu.find_spec("triton") is not None
        has_nc_bins = is_available(min_sm=(8, 0), require_binaries=True, phase="nc", exact_sm120a=False)
        if not (has_cuda and has_triton and has_nc_bins):
            if not has_cuda:
                reason = "no_cuda_device"
                msg = "CUDA device not available for NC BF16 kernels"
            elif not has_triton:
                reason = "missing_triton"
                msg = "Triton is not installed for NC BF16 kernels"
            else:
                info = device_info()
                missing_nc = ", ".join(info.get("missing_nc_extensions", []))
                reason = "missing_nc_binaries"
                msg = (
                    f"Missing compiled NC binaries ({missing_nc}). "
                    f"Run `e113_sm120.build_all()` or `python -m e113_sm120 build`."
                )
            if not fallback_on_unsupported:
                raise RuntimeError(f"e113_sm120.enable({requested_label!r}) failed: {msg}")
            from mixprec import policy as P

            fallback_used = True
            fallback_reason = reason
            record_sdk_fallback("enable", reason)
            if has_cuda:
                policy = P.Policy(name="nc-tf32", native_tf32=True, groups={"other": P.EXACT})
                active_name = "nc-tf32"
            else:
                policy = P.Policy(name="fp32", native_tf32=False, groups={"other": P.EXACT})
                active_name = "fp32"
            warnings.warn(
                f"[e113_sm120] {msg}; falling back from {requested_label!r} to {active_name!r}.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Attempt full E113 mixprec model-hook installation if orb_models / orbv3_repro are importable
    hooks_installed = False
    try:
        from mixprec import install as mp_install, policy as P

        import importlib.util

        if importlib.util.find_spec("orb_models") is not None and importlib.util.find_spec("orbv3_repro") is not None:
            from mixprec import multiscale_compat as _mc
            _before_mc = _mc.get_installed_guards()
            try:
                _call_mp_install(mp_install, phase, policy, any_shape=bool(any_shape))
                if any_shape:
                    _mc.install_multiscale_compat()
            except BaseException:
                _mc._rollback_guards(_before_mc)
                raise
            _after_mc = _mc.get_installed_guards()
            for _gk, _gv in _after_mc.items():
                if _gv and not _before_mc.get(_gk, False):
                    _MULTISCALE_INSTALLED_BY_SDK[_gk] = True
            _MIXPREC_INSTALLED = True
            hooks_installed = True
        elif any_shape and (
            importlib.util.find_spec("orbv3_repro") is not None or importlib.util.find_spec("orb_models") is not None
        ):
            from mixprec import multiscale_compat as _mc
            _before_mc = _mc.get_installed_guards()
            try:
                _mc.install_multiscale_compat()
            except BaseException:
                _mc._rollback_guards(_before_mc)
                raise
            _after_mc = _mc.get_installed_guards()
            for _gk, _gv in _after_mc.items():
                if _gv and not _before_mc.get(_gk, False):
                    _MULTISCALE_INSTALLED_BY_SDK[_gk] = True
    except (ImportError, ModuleNotFoundError) as exc:
        if not fallback_on_unsupported:
            raise
        from mixprec import policy as P

        fallback_used = True
        fallback_reason = fallback_reason or "missing_model_deps"
        record_sdk_fallback("enable", fallback_reason)
        if not needs_sm120 and not torch.cuda.is_available():
            policy = P.current()
            active_name = getattr(policy, "name", "fp32")
        warnings.warn(
            f"[e113_sm120] E113 model hooks skipped ({exc}); active preset={active_name!r}.",
            RuntimeWarning,
            stacklevel=2,
        )

    _set_attn_prec_mode(attn_prec_mode)

    # Always apply SM120 runtime toggles directly so standalone ops & modules work even outside full Trainer
    _apply_sm120_runtime_toggles(
        policy,
        allow_load_binaries=needs_sm120 or is_available(require_binaries=False, exact_sm120a=False),
    )

    _ACTIVE_PRESET = active_name
    _ACTIVE_POLICY = policy
    _ACTIVE_PHASE = phase
    if not fallback_used:
        record_sdk_hit("enable")

    if verbose:
        mode_str = "model-hooks+ops" if hooks_installed else "standalone-ops"
        fb_str = f" (fallback from {requested_label}: {fallback_reason})" if fallback_used else ""
        print(
            f"[e113_sm120] Enabled preset={active_name!r} phase={phase!r} "
            f"sm120={'on' if needs_sm120 else 'off'} scope={mode_str}{fb_str}",
            flush=True,
        )

    return EnableResult(
        requested_preset=requested_label,
        active_preset=active_name,
        phase=phase,
        policy=policy,
        model_hooks_installed=hooks_installed,
        sm120_active=needs_sm120,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )


def disable(*, verbose: bool = False) -> None:
    """Disable SM120/mixprec acceleration and unwind all runtime patches & state cleanly."""
    global _ACTIVE_PRESET, _ACTIVE_POLICY, _ACTIVE_PHASE, _MIXPREC_INSTALLED
    ensure_repo_on_syspath()
    flush_pending_restore()
    from mixprec import install as mp_install, policy as P

    fp32_pol = P.Policy(name="fp32")
    set_policy_err: BaseException | None = None
    live_mp_pol = None
    try:
        if _is_mixprec_active():
            if hasattr(mp_install, "uninstall"):
                try:
                    mp_install.uninstall()
                    _MIXPREC_INSTALLED = False
                except Exception as exc:
                    set_policy_err, live_mp_pol = _try_restore_policy_coherent(
                        fp32_pol,
                        desired_preset=None,
                        desired_policy=None,
                        desired_phase=None,
                    )
                    if set_policy_err is None:
                        set_policy_err = exc
            else:
                set_policy_err, live_mp_pol = _try_restore_policy_coherent(
                    fp32_pol,
                    desired_preset=None,
                    desired_policy=None,
                    desired_phase=None,
                )
    finally:
        _apply_sm120_runtime_toggles(fp32_pol, allow_load_binaries=False)
        try:
            from mixprec import multiscale_compat as _mc
            _mc.reconcile_ema_warmup(list(mp_install._LIVE_TRAINERS), False)
        except Exception:
            pass
        if _MULTISCALE_INSTALLED_BY_SDK:
            try:
                from mixprec import multiscale_compat as _mc
                if _MULTISCALE_INSTALLED_BY_SDK.get("cco_guard"):
                    _mc.uninstall_clean_c_overlap_guard()
                if _MULTISCALE_INSTALLED_BY_SDK.get("csr_bridge"):
                    _mc.uninstall_csr_eager_bridge()
                if _MULTISCALE_INSTALLED_BY_SDK.get("unpadded_guard"):
                    _mc.uninstall_unpadded_csr_guard()
                if _MULTISCALE_INSTALLED_BY_SDK.get("config"):
                    _mc.uninstall_config_compat()
            except Exception:
                pass
            _MULTISCALE_INSTALLED_BY_SDK.clear()
        if set_policy_err is not None and live_mp_pol is not None:
            _ACTIVE_PRESET = getattr(live_mp_pol, "name", None)
            _ACTIVE_POLICY = live_mp_pol
        else:
            _ACTIVE_PRESET = None
            _ACTIVE_POLICY = None
            _ACTIVE_PHASE = None
            _MIXPREC_INSTALLED = False
    if set_policy_err is not None:
        raise set_policy_err
    if verbose:
        print("[e113_sm120] Disabled SM120 acceleration.", flush=True)


@contextmanager
def accelerated(
    preset: str | Path | dict[str, Any] | Any = "c-sm120",
    *,
    phase: str | None = None,
    any_shape: bool = False,
    fallback_on_unsupported: bool = True,
    verbose: bool = False,
) -> Iterator[EnableResult]:
    """Context manager that enables an SM120 preset and cleanly restores prior state on exit."""
    ensure_repo_on_syspath()
    flush_pending_restore()
    eff_phase = phase
    if eff_phase is None and isinstance(preset, str) and not preset.endswith(".toml"):
        spec = get_preset(preset)
        if spec.phase in ("c", "nc"):
            eff_phase = spec.phase
    eff_phase = eff_phase or "c"
    target_pol = build_policy(preset, phase=eff_phase)
    if (
        fallback_on_unsupported
        and _policy_uses_sm120(target_pol)
        and not is_available(min_sm=(12, 0), require_binaries=True, phase="c", exact_sm120a=True)
    ):
        target_pol = build_policy("c-tf32" if eff_phase == "c" else "nc-bf16", phase=eff_phase)
    phase = eff_phase
    if phase == "c":
        from mixprec import policy as _P_chk

        _cur_pol = _P_chk.current() if (_is_mixprec_active() or _ACTIVE_POLICY is None) else _ACTIVE_POLICY
        _cur_gv = _policy_want_bucket_view(_cur_pol)
        _tgt_gv = _policy_want_bucket_view(target_pol)
        if _tgt_gv != _cur_gv:
            raise RuntimeError(
                f"e113_sm120.accelerated({preset!r}): cannot temporarily toggle irreversible DDP "
                f"gradient_as_bucket_view ({_cur_gv} -> {_tgt_gv}) inside a scoped context "
                "(live DDP trainers created inside the block cannot revert bucket-view on exit); "
                "use e113_sm120.enable() instead"
            )
    if _has_attached_cg_runner():
        target_cg = getattr(target_pol, "cuda_graph", None)
        if not (target_cg is not None and getattr(target_cg, "enabled", False)):
            raise RuntimeError(
                f"e113_sm120.accelerated({preset!r}): cannot temporarily switch an attached CUDA Graph "
                "Trainer to a non-CUDA-Graph policy (context exit cannot re-attach CUDA Graph); "
                "use e113_sm120.disable() or create a fresh Trainer"
            )
        from mixprec import install as _mp_inst

        for _tr in list(_mp_inst._LIVE_TRAINERS):
            _r = getattr(_tr, "_e113_cg_runner", None)
            if _r is not None and target_cg != _r.cfg:
                raise RuntimeError(
                    f"e113_sm120.accelerated({preset!r}): cannot live-change CUDAGraphConfig on an "
                    "existing CUDA Graph Trainer; create a fresh Trainer"
                )
    prev = _capture_runtime_state()
    body_exc = False
    try:
        res = enable(
            preset,
            phase=phase,
            any_shape=any_shape,
            fallback_on_unsupported=fallback_on_unsupported,
            verbose=verbose,
        )
        yield res
    except BaseException:
        body_exc = True
        raise
    finally:
        try:
            _restore_runtime_state(prev)
        except Exception:
            if not body_exc:
                raise
