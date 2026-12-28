"""Self-contained mixed-precision and SM120 optimization presets for FieldSense E113."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .device import ensure_repo_on_syspath, repo_root


@dataclass(frozen=True)
class PresetSpec:
    """Declarative specification for a named E113 acceleration preset."""

    name: str
    phase: str  # "c" | "nc" | "eval"
    description: str
    requires_sm120: bool
    attn_prec_mode: int = 1  # 1 = 3xTF32 (default, exact), 0 = 1xTF32
    policy_kwargs: dict[str, Any] = field(default_factory=dict)
    toml_relpath: str | None = None


PRESETS: dict[str, PresetSpec] = {
    "c-sm120": PresetSpec(
        name="c-sm120",
        phase="c",
        description=(
            "Flagship SM120 (Blackwell) conservative (C-stage) mixed-precision training preset. "
            "Supports universal multi-scale widths/heads/layers (5M to 1.16B) with fused SM120a "
            "TMA+PTX SwiGLU/SiLU/Attention/MXFP8-Wgrad/CSR-Scatter kernels, Green Context "
            "overlap scheduling, selective FP32 heads/edge-encoder islands, and BF16 DDP comm."
        ),
        requires_sm120=True,
        attn_prec_mode=1,
        policy_kwargs=dict(
            native_tf32=True,
            c_edge_ffn_impl="b2_proj_bf16_up",
            c_rev_impl="b2_fused_ln_tf32dg_bf16wg",
            c_attn_impl="bf16_centered_meankv_proj_bf16gemm",
            c_node_ffn_impl="b2_tf32dg_bf16wg",
            c_geo_impl="b2_tf32dg_bf16wg",
            c_sm120_wgrad=True,
            c_sm120_mxfp8_wgrad_fused=True,
            c_sm120_swiglu=True,
            c_sm120_silu=True,
            c_sm120_sfp16_rev_edge=True,
            c_sm120_attn_proj=True,
            c_sm120_attn_fwd_b1=True,
            c_sm120_attn_b2=True,
            c_sm120_attn_recompute_dp=True,
            c_sm120_csr_scatter=True,
            c_sm120_beta1_grad_accum=True,
            c_sm120_sm_sched="green_ctx",
            c_sm120_sm_sched_scope="all",
            c_sm120_sm_sched_primary_sms=48,
            c_sm120_sm_sched_defer_b1=True,
            c_sm120_recompute="bf16_dh",
            c_sm120_act_quant="sfp16_all",
            sync_elim=True,
            c_ddp_comm_dtype="bf16",
            c_comm_sync_elim=True,
            c_ddp_bucket_view=False,
            groups={"other": "fp32", "other_enc_node": "tf32", "other_misc": "tf32"},
        ),
    ),
    "c-sm120-cudagraph": PresetSpec(
        name="c-sm120-cudagraph",
        phase="c",
        description=(
            "SM120 conservative (C-stage) mixed-precision training with bucketed full-microbatch "
            "CUDA Graph capture (static CSR bucketing, parallel PointwiseFFN DAG, capture-safe "
            "weight caches and stream synchronization)."
        ),
        requires_sm120=True,
        attn_prec_mode=1,
        policy_kwargs=dict(
            native_tf32=True,
            c_edge_ffn_impl="b2_proj_bf16_up",
            c_rev_impl="b2_fused_ln_tf32dg_bf16wg",
            c_attn_impl="bf16_centered_meankv_proj_bf16gemm",
            c_node_ffn_impl="b2_tf32dg_bf16wg",
            c_geo_impl="b2_tf32dg_bf16wg",
            c_sm120_wgrad=True,
            c_sm120_mxfp8_wgrad_fused=True,
            c_sm120_swiglu=True,
            c_sm120_silu=True,
            c_sm120_sfp16_rev_edge=True,
            c_sm120_attn_proj=True,
            c_sm120_attn_fwd_b1=True,
            c_sm120_attn_b2=True,
            c_sm120_attn_recompute_dp=True,
            c_sm120_csr_scatter=True,
            c_sm120_beta1_grad_accum=False,
            c_sm120_sm_sched="green_ctx",
            c_sm120_sm_sched_scope="all",
            c_sm120_sm_sched_primary_sms=48,
            c_sm120_sm_sched_defer_b1=True,
            c_sm120_recompute="bf16_dh",
            c_sm120_act_quant="sfp16_all",
            sync_elim=True,
            c_ddp_comm_dtype="bf16",
            c_comm_sync_elim=False,
            c_ddp_bucket_view=False,
            groups={"other": "fp32", "other_enc_node": "tf32", "other_misc": "tf32"},
            cuda_graph=dict(
                enabled=True,
                sync_elim=True,
                e_step=1024,
                n_step=128,
                e_max=38912,
                n_max=1024,
                max_buckets=40,
                warmup_iters=3,
                vram_headroom_gb=4.0,
                ddp_precapture=True,
                disable_parallel_pointwise=False,
                allow_c_geo_capture=True,
            ),
        ),
    ),
    "nc-bf16": PresetSpec(
        name="nc-bf16",
        phase="nc",
        description=(
            "Recommended non-conservative (NC-stage) mixed-precision preset: native TF32 trunk, "
            "strict FP32 encoder/head islands, and BF16-resident fused Edge-FFN + Reverse-Edge."
        ),
        requires_sm120=False,
        attn_prec_mode=1,
        policy_kwargs=dict(
            native_tf32=True,
            edge_ffn_impl="bf16_fused_gate",
            rev_impl="bf16",
            groups={"other": "fp32"},
        ),
    ),
    "nc-bf16-all": PresetSpec(
        name="nc-bf16-all",
        phase="nc",
        description=(
            "High-throughput non-conservative (NC-stage) mixed-precision preset: BF16-resident "
            "Edge-FFN, Reverse-Edge, Geometry Fusion, and LocalAttention (with Node-FFN on "
            "stock TF32 path and strict FP32 encoder/head islands)."
        ),
        requires_sm120=False,
        attn_prec_mode=1,
        policy_kwargs=dict(
            native_tf32=True,
            edge_ffn_impl="bf16_fused_gate",
            attn_impl="bf16_full",
            rev_impl="bf16",
            geo_impl="bf16_fused",
            groups={"other": "fp32"},
        ),
    ),
    "eval-fp32": PresetSpec(
        name="eval-fp32",
        phase="eval",
        description=(
            "High-precision FP32-equivalent inference acceleration on SM120 (3xFP16 22-bit "
            "mantissa split with FP32 accumulation, TF32/BF16 disabled, < 2e-6 E/F/S deviation) "
            "plus exact periodic radius graph construction."
        ),
        requires_sm120=True,
        attn_prec_mode=1,
        policy_kwargs=dict(
            native_tf32=False,
            groups={"other": "fp32"},
        ),
    ),
    "c-tf32": PresetSpec(
        name="c-tf32",
        phase="c",
        description=(
            "Native cuBLAS TF32 conservative (C-stage) fallback with strict FP32 encoder/head islands."
        ),
        requires_sm120=False,
        attn_prec_mode=1,
        policy_kwargs=dict(
            native_tf32=True,
            groups={"other": "fp32"},
        ),
    ),
}

_PRESET_ALIASES: dict[str, str] = {
    "c_sm120": "c-sm120",
    "c-sm120-cg": "c-sm120-cudagraph",
    "c_sm120_cudagraph": "c-sm120-cudagraph",
    "nc_bf16": "nc-bf16",
    "nc_bf16_all": "nc-bf16-all",
    "eval_fp32": "eval-fp32",
    "fp32-eval": "eval-fp32",
    "c_tf32": "c-tf32",
    "tf32": "c-tf32",
}


def list_presets() -> tuple[str, ...]:
    """Return canonical preset names."""
    return tuple(PRESETS.keys())


def resolve_preset_name(name: str) -> str:
    key = str(name).strip().lower()
    if key in PRESETS:
        return key
    if key in _PRESET_ALIASES:
        return _PRESET_ALIASES[key]
    valid_names = ", ".join(PRESETS.keys())
    raise ValueError(
        f"Unknown e113_sm120 preset {name!r}. Valid presets: {valid_names} "
        f"(or pass a .toml path, Policy, or dict)."
    )


def get_preset(name: str) -> PresetSpec:
    return PRESETS[resolve_preset_name(name)]


def build_policy(preset: str | Path | dict[str, Any] | Any, *, phase: str | None = None):
    """Resolve a preset name, .toml path, dict, or mixprec.Policy into a validated Policy."""
    ensure_repo_on_syspath()
    from mixprec import policy as P

    eff_phase = phase or "c"
    if isinstance(preset, P.Policy):
        P.validate_modes(preset, phase=eff_phase)
        return preset
    if isinstance(preset, dict):
        pol = P.from_dict(preset, eff_phase)
        P.validate_modes(pol, phase=eff_phase)
        return pol

    preset_str = str(preset)
    if isinstance(preset, Path) or preset_str.endswith(".toml"):
        path = Path(preset_str)
        if not path.is_file():
            cand = repo_root() / preset_str
            if cand.is_file():
                path = cand
        pol = P.load(str(path), eff_phase)
        P.validate_modes(pol, phase=eff_phase)
        return pol

    spec = get_preset(preset_str)
    if phase is None and spec.phase in ("c", "nc"):
        eff_phase = spec.phase

    kwargs = dict(spec.policy_kwargs)
    raw_groups = kwargs.pop("groups", {"other": P.EXACT})
    groups = {
        k: (P.Spec.parse(v) if isinstance(v, str) else v)
        for k, v in raw_groups.items()
    }
    if isinstance(kwargs.get("cuda_graph"), dict):
        from mixprec.cuda_graph_runner import CUDAGraphConfig

        kwargs["cuda_graph"] = CUDAGraphConfig.from_toml_dict(kwargs["cuda_graph"])
    pol = P.Policy(
        name=spec.name,
        groups=dict(groups),
        **kwargs,
    )
    if spec.phase in ("c", "nc"):
        P.validate_modes(pol, phase=eff_phase)
    return pol
