"""Unified telemetry & human-readable summary across all 8 SM120 subsystems + SDK ops."""
from __future__ import annotations

from collections import Counter
import os
import sys
from typing import Any, TextIO

from .device import ensure_repo_on_syspath

# SDK-level hit & fallback counters (for standalone functional ops & enable() fallbacks)
_SDK_HITS: Counter[str] = Counter()
_SDK_FALLBACKS: Counter[str] = Counter()
_SDK_FALLBACK_REASONS: Counter[str] = Counter()


def record_sdk_hit(op_name: str) -> None:
    _SDK_HITS[op_name] += 1


def record_sdk_fallback(op_name: str, reason: str) -> None:
    _SDK_FALLBACKS[op_name] += 1
    _SDK_FALLBACK_REASONS[f"{op_name}:{reason}"] += 1


def _safe_collect_subsystems() -> dict[str, dict[str, Any]]:
    """Collect counters & modes from all 8 kernels/c_sm120_* subsystems without crashing."""
    ensure_repo_on_syspath()
    out: dict[str, dict[str, Any]] = {}

    # 1. wgrad
    try:
        from kernels.c_sm120_gemm_wgrad import SM120_WGRAD_COUNTS, is_sm120_wgrad_enabled

        c = dict(SM120_WGRAD_COUNTS)
        hits = int(c.get("single", 0)) + int(c.get("accum_b1", 0)) + int(c.get("dual", 0))
        fb = int(c.get("fallback", 0))
        out["wgrad"] = {
            "mode": "on" if is_sm120_wgrad_enabled() else "off",
            "hits": hits,
            "fallbacks": fb,
            "counters": {
                "single": int(c.get("single", 0)),
                "accum_b1": int(c.get("accum_b1", 0)),
                "dual": int(c.get("dual", 0)),
                "fallback": fb,
            },
        }
    except Exception:
        out["wgrad"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 1b. wgrad_fp8 (Pure-MXFP8 QMMA.SF + FP8 wgrad + standalone quant counters)
    try:
        from kernels.c_sm120_gemm_wgrad_fp8 import (
            SM120_WGRAD_FP8_COUNTS,
            get_sm120_wgrad_fp8_mode,
            is_sm120_mxfp8_wgrad_fused,
        )

        c_fp8 = {k: int(v) for k, v in SM120_WGRAD_FP8_COUNTS.items()}
        fused_mx = bool(is_sm120_mxfp8_wgrad_fused())
        fp8_mode = str(get_sm120_wgrad_fp8_mode())
        if fused_mx and fp8_mode != "none":
            mode_str = f"fused_mxfp8+{fp8_mode}"
        elif fused_mx:
            mode_str = "fused_mxfp8"
        elif fp8_mode != "none":
            mode_str = fp8_mode
        else:
            mode_str = "off"

        pure_s = int(c_fp8.get("pure_s", 0))
        pure_b1 = int(c_fp8.get("pure_b1", 0))
        pure_dual = int(c_fp8.get("pure_dual", 0)) + int(c_fp8.get("pure_dual_b1", 0))
        q_bf16 = int(c_fp8.get("q_bf16", 0))
        q_f32 = int(c_fp8.get("q_f32", 0))
        other_fp8 = {
            k: int(v)
            for k, v in c_fp8.items()
            if k not in ("pure_s", "pure_b1", "pure_dual", "pure_dual_b1", "q_bf16", "q_f32")
        }
        hits_fp8 = pure_s + pure_b1 + pure_dual + sum(other_fp8.values())
        out["wgrad_fp8"] = {
            "mode": mode_str,
            "hits": hits_fp8,
            "fallbacks": 0,
            "counters": {
                "pure_mxfp8_s": pure_s,
                "pure_mxfp8_b1": pure_b1,
                "pure_mxfp8_dual": pure_dual,
                "q_bf16": q_bf16,
                "q_f32": q_f32,
                **other_fp8,
            },
        }
    except Exception:
        out["wgrad_fp8"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 2. swiglu (+ act_quant)
    try:
        from kernels.c_sm120_gemm_swiglu import get_c_sm120_act_quant, get_sm120_swiglu_stats

        st = get_sm120_swiglu_stats()
        fb = int(st.get("fallback", 0))
        hits = sum(int(v) for k, v in st.items() if k not in ("fallback", "act_quant_hits"))
        aq_mode = get_c_sm120_act_quant()
        out["swiglu"] = {
            "mode": f"act_quant={aq_mode}",
            "hits": hits,
            "fallbacks": fb,
            "act_quant_hits": int(st.get("act_quant_hits", 0)),
            "counters": st,
        }
    except Exception:
        out["swiglu"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 3. silu (+ sfp16_rev_edge)
    try:
        from kernels.c_sm120_gemm_silu import (
            get_c_sm120_silu_stats,
            is_c_sm120_sfp16_rev_edge_enabled,
            is_c_sm120_silu_enabled,
        )

        st = get_c_sm120_silu_stats()
        fb = int(st.get("fallback", 0))
        hits = sum(int(v) for k, v in st.items() if k != "fallback")
        silu_on = bool(is_c_sm120_silu_enabled())
        re_on = bool(is_c_sm120_sfp16_rev_edge_enabled())
        if silu_on and re_on:
            silu_mode = "on+sfp16_rev_edge"
        elif silu_on:
            silu_mode = "on"
        elif re_on:
            silu_mode = "sfp16_rev_edge"
        else:
            silu_mode = "off"
        out["silu"] = {
            "mode": silu_mode,
            "hits": hits,
            "fallbacks": fb,
            "counters": st,
        }
    except Exception:
        out["silu"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 4. attn_proj
    try:
        from kernels.c_sm120_gemm_attn import get_sm120_attn_proj_stats

        st = get_sm120_attn_proj_stats()
        fb = int(st.get("fallback", 0))
        hits = sum(int(v) for k, v in st.items() if k != "fallback")
        mode = "off"
        try:
            from kernels.c_bf16c_attn.attn_bf16c import is_c_sm120_attn_proj_enabled

            mode = "on" if is_c_sm120_attn_proj_enabled() else "off"
        except Exception:
            pass
        out["attn_proj"] = {
            "mode": mode,
            "hits": hits,
            "fallbacks": fb,
            "counters": st,
        }
    except Exception:
        out["attn_proj"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 5. attn_fwd_b1
    try:
        from kernels.c_sm120_attn_fwd_b1 import get_sm120_attn_fwd_b1_stats

        st = get_sm120_attn_fwd_b1_stats()
        fb = int(st.get("fallback", 0))
        hits = sum(int(v) for k, v in st.items() if k != "fallback")
        prec_env = os.environ.get("SM120_ATTN_PREC_MODE", "1")
        prec_label = "3xtf32" if str(prec_env) == "1" else "1xtf32"
        enabled = False
        try:
            from kernels.c_bf16c_attn.attn_bf16c import is_c_sm120_attn_fwd_b1_enabled

            enabled = bool(is_c_sm120_attn_fwd_b1_enabled())
        except Exception:
            pass
        out["attn_fwd_b1"] = {
            "mode": f"{'on' if enabled else 'off'}({prec_label})",
            "hits": hits,
            "fallbacks": fb,
            "counters": st,
        }
    except Exception:
        out["attn_fwd_b1"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 6. attn_b2 (+ recompute_dp)
    try:
        from kernels.c_sm120_attn_b2 import get_sm120_attn_b2_stats, is_c_sm120_attn_b2_enabled

        st = get_sm120_attn_b2_stats()
        fb = int(st.get("fallback", 0))
        hits = int(st.get("b2", 0)) + int(st.get("b1_b2", 0))
        ab2_on = bool(is_c_sm120_attn_b2_enabled())
        rdp_on = False
        try:
            from kernels.c_bf16c_attn.attn_bf16c import get_c_sm120_attn_recompute_dp_policy
            rdp_on = bool(get_c_sm120_attn_recompute_dp_policy())
        except Exception:
            pass
        if ab2_on and rdp_on:
            ab2_mode = "on+rdp"
        elif ab2_on:
            ab2_mode = "on"
        else:
            ab2_mode = "off"
        out["attn_b2"] = {
            "mode": ab2_mode,
            "hits": hits,
            "fallbacks": fb,
            "counters": {
                "b2": int(st.get("b2", 0)),
                "b1_b2": int(st.get("b1_b2", 0)),
                "fallback": fb,
            },
        }
    except Exception:
        out["attn_b2"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 7. sm_sched
    try:
        from kernels.c_sm120_sm_sched import get_c_sm120_sm_sched_mode, get_sm120_sm_sched_stats

        st = get_sm120_sm_sched_stats()
        hits = int(st.get("gctx_wgrad", 0)) + int(st.get("stream_wgrad", 0))
        out["sm_sched"] = {
            "mode": get_c_sm120_sm_sched_mode(),
            "hits": hits,
            "fallbacks": 0,
            "counters": {
                "gctx_wgrad": int(st.get("gctx_wgrad", 0)),
                "stream_wgrad": int(st.get("stream_wgrad", 0)),
                "joins": int(st.get("joins", 0)),
            },
        }
    except Exception:
        out["sm_sched"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 8. recompute
    try:
        from kernels.c_sm120_gemm_recompute import SM120_RECOMPUTE_COUNTS, get_sm120_recompute_mode

        c = {k: int(v) for k, v in SM120_RECOMPUTE_COUNTS.items()}
        fb = int(c.get("fallback", 0))
        hits = sum(v for k, v in c.items() if k != "fallback")
        out["recompute"] = {
            "mode": get_sm120_recompute_mode(),
            "hits": hits,
            "fallbacks": fb,
            "counters": c,
        }
    except Exception:
        out["recompute"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    # 9. csr_scatter
    try:
        from kernels.c_sm120_csr_scatter import (
            get_c_sm120_csr_scatter_stats,
            is_c_sm120_csr_scatter_enabled,
        )

        st = {k: int(v) for k, v in get_c_sm120_csr_scatter_stats().items()}
        fb = int(st.get("fallback", 0))
        hits = int(st.get("calls", 0))
        out["csr_scatter"] = {
            "mode": "on" if is_c_sm120_csr_scatter_enabled() else "off",
            "hits": hits,
            "fallbacks": fb,
            "counters": st,
        }
    except Exception:
        out["csr_scatter"] = {"mode": "unavailable", "hits": 0, "fallbacks": 0, "counters": {}}

    return out


def telemetry() -> dict[str, Any]:
    """Return a unified telemetry dictionary across all 8 SM120 subsystems and SDK ops."""
    from .accelerate import current_preset

    subsystems = _safe_collect_subsystems()
    sdk_hits = {k: int(v) for k, v in sorted(_SDK_HITS.items())}
    sdk_fb = {k: int(v) for k, v in sorted(_SDK_FALLBACKS.items())}
    sdk_reasons = {k: int(v) for k, v in sorted(_SDK_FALLBACK_REASONS.items())}

    sub_hits = sum(int(s["hits"]) for s in subsystems.values())
    sub_fb = sum(int(s["fallbacks"]) for s in subsystems.values())
    total_sdk_hits = sum(sdk_hits.values())
    total_sdk_fb = sum(sdk_fb.values())

    # Combine without double-counting: subsystem-backed functional ops increment both
    # their kernel-level counter and _SDK_HITS, so take max() for backed ops and add
    # standalone SDK ops (e.g. enable, eval_fp32, sm120_rmsnorm_residual) separately.
    _backed_ops = frozenset({
        "sm120_wgrad",
        "sm120_dual_wgrad",
        "sm120_swiglu_ffn",
        "sm120_silu_mlp",
        "sm120_local_attention",
    })
    backed_sdk_hits = sum(v for k, v in sdk_hits.items() if k in _backed_ops)
    standalone_sdk_hits = total_sdk_hits - backed_sdk_hits
    backed_sdk_fb = sum(v for k, v in sdk_fb.items() if k in _backed_ops)
    standalone_sdk_fb = total_sdk_fb - backed_sdk_fb

    total_hits = max(sub_hits, backed_sdk_hits) + standalone_sdk_hits
    total_fallbacks = max(sub_fb, backed_sdk_fb) + standalone_sdk_fb
    denom = total_hits + total_fallbacks
    hit_rate = (total_hits / denom) if denom > 0 else 1.0

    return {
        "active_preset": current_preset(),
        "subsystem_hits": sub_hits,
        "subsystem_fallbacks": sub_fb,
        "sdk_op_hits": total_sdk_hits,
        "sdk_op_fallbacks": total_sdk_fb,
        "total_hits": total_hits,
        "total_fallbacks": total_fallbacks,
        "hit_rate": hit_rate,
        "subsystems": subsystems,
        "sdk_ops": {
            "hits": sdk_hits,
            "fallbacks": sdk_fb,
            "fallback_reasons": sdk_reasons,
        },
    }


def reset_telemetry() -> None:
    """Zero all telemetry counters across all 8 SM120 subsystems and SDK ops."""
    ensure_repo_on_syspath()
    _SDK_HITS.clear()
    _SDK_FALLBACKS.clear()
    _SDK_FALLBACK_REASONS.clear()

    resetters = (
        ("kernels.c_sm120_gemm_wgrad", "reset_sm120_wgrad_counts"),
        ("kernels.c_sm120_gemm_wgrad_fp8", "reset_sm120_wgrad_fp8_counts"),
        ("kernels.c_sm120_gemm_swiglu", "reset_sm120_swiglu_stats"),
        ("kernels.c_sm120_gemm_silu", "reset_c_sm120_silu_stats"),
        ("kernels.c_sm120_gemm_attn", "reset_sm120_attn_proj_stats"),
        ("kernels.c_sm120_attn_fwd_b1", "reset_sm120_attn_fwd_b1_stats"),
        ("kernels.c_sm120_attn_b2", "reset_sm120_attn_b2_stats"),
        ("kernels.c_sm120_sm_sched", "reset_sm120_sm_sched_stats"),
        ("kernels.c_sm120_gemm_recompute", "reset_sm120_recompute_stats"),
        ("kernels.c_sm120_csr_scatter", "reset_c_sm120_csr_scatter_stats"),
    )
    for mod_name, fn_name in resetters:
        try:
            mod = __import__(mod_name, fromlist=[fn_name])
            getattr(mod, fn_name)()
        except Exception:
            pass


def format_summary(*, include_empty: bool = True) -> str:
    """Render a clean human-readable summary table of all 8 SM120 subsystems + SDK ops."""
    data = telemetry()
    preset = data["active_preset"] or "none"
    lines = [
        f"=== E113 SM120 Telemetry Summary (preset={preset}) ===",
        f"{'Subsystem':<14} {'Mode':<20} {'Hits':>8} {'Fallback':>9} {'Hit%':>7}  Details",
        "-" * 88,
    ]
    for name, st in data["subsystems"].items():
        hits = int(st["hits"])
        fb = int(st["fallbacks"])
        if not include_empty and hits == 0 and fb == 0 and st["mode"] in ("off", "none"):
            continue
        tot = hits + fb
        pct = f"{100.0 * hits / tot:6.1f}%" if tot > 0 else "   n/a"
        c_map = st.get("counters", {})
        if name == "wgrad_fp8" and (hits > 0 or c_map.get("q_bf16", 0) or c_map.get("q_f32", 0)):
            parts = [f"{k}={v}" for k, v in c_map.items() if v and k not in ("q_bf16", "q_f32")]
            parts.append(f"q_bf16={c_map.get('q_bf16', 0)}")
            parts.append(f"q_f32={c_map.get('q_f32', 0)}")
            detail = " ".join(parts[:6])
        else:
            nonzero = [f"{k}={v}" for k, v in c_map.items() if v]
            detail = " ".join(nonzero[:6]) if nonzero else "-"
        lines.append(f"{name:<14} {str(st['mode']):<20} {hits:>8d} {fb:>9d} {pct:>7}  {detail}")

    sdk = data["sdk_ops"]
    op_names = sorted(set(sdk["hits"]) | set(sdk["fallbacks"]))
    if op_names:
        lines.append("-" * 88)
        lines.append("SDK Functional Ops:")
        for op in op_names:
            h = sdk["hits"].get(op, 0)
            f = sdk["fallbacks"].get(op, 0)
            tot = h + f
            pct = f"{100.0 * h / tot:6.1f}%" if tot > 0 else "   n/a"
            reasons = [
                f"{k.split(':', 1)[1]}={v}"
                for k, v in sdk["fallback_reasons"].items()
                if k.startswith(f"{op}:")
            ]
            r_str = f"  reasons=({', '.join(reasons)})" if reasons else ""
            lines.append(f"  {op:<26} hits={h:<6d} fallback={f:<6d} ({pct.strip()}){r_str}")

    lines.append("=" * 88)
    return "\n".join(lines)


def print_summary(*, include_empty: bool = True, file: TextIO | None = None) -> str:
    """Print and return the unified SM120 telemetry summary."""
    text = format_summary(include_empty=include_empty)
    print(text, file=file or sys.stdout, flush=True)
    return text
