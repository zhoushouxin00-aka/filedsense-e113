"""Per-group GEMM precision policy for E113 (phase-agnostic groups -> Spec).

TOML format (all keys optional; missing groups are fp32):

    name = "bf16-edges"            # free text, printed in the install summary
    [groups]                       # applies to both phases
    edge_ffn_in = "bf16"           # "mode" | "fwd/bwd" | "fwd/dgrad/wgrad" | "fwd/b1/b2dgrad/b2wgrad"
    rev_mlp0 = "tf32"
    [nc]                           # optional per-phase overrides (same keys as [groups])
    attn_qkv = "bf16/fp32/fp32"
    [c]
    edge_ffn_in = "bf16/fp32/bf16/bf16"

Top-level group keys (without a [groups] table) are accepted too.
`native_tf32 = true` (top level): all GEMMs not listed run as cuBLAS TF32 inside the original fused
ops; listed groups become islands (an all-fp32 spec = strict-FP32 island).
`edge_ffn_impl = "bf16_fused_gate"` (top level, optional, NC-only): replace the NC edge-FFN block
with the BF16-resident fused-gate autograd op (keeps FP32 parameters and FP32 residual stream;
rejected in C phase).
`attn_impl = "bf16_full" | "bf16_proj"` (top level, optional, NC-only): replace the 15 full NC
LocalAttention layers with the BF16-resident full or projection-only autograd op (keeps FP32
parameters and FP32 residual streams; terminal 1Q layer unchanged; rejected in C phase).
`rev_impl = "bf16"` (top level, optional, NC-only): replace the 15 NC ReverseFusion layers with
the BF16-resident fused reverse-edge autograd op (keeps FP32 parameters, LayerNorm/SiLU math, and
FP32 residual stream; rejected in C phase).
`geo_impl = "bf16_fused" | "bf16_fused_fp32init"` (top level, optional, NC-only): replace the
15-block grouped NC Geometry Reinjection with the BF16-resident fused geometry autograd op
(keeps FP32 parameters and FP32 residual stream; `bf16_fused_fp32init` keeps the geometry-input
path in FP32/TF32; rejected in C phase).
Groups: the 12 block groups, `other` (alias for every OTHER_SUBGROUPS entry) and the sub-groups
themselves (an explicit sub-group entry overrides `other`).

Runtime state is process-global: `set_policy()` switches it at any time (probe mode);
call sites consult it per call. Parameters are mapped to groups by identity after the
model is built (`register_model`); unknown tensors (e.g. the EMA copy used for
validation) always take the original fp32 path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import tomllib
import weakref

import torch

from .cuda_graph_runner import CUDAGraphConfig
from .mp_linear import FP32, Spec, known_mode

GROUPS = (
    "attn_qkv", "attn_out", "node_contract", "node_expand",
    "edge_ffn_in", "edge_ffn_out", "node_ffn_in", "node_ffn_out",
    "rev_mlp0", "rev_mlp2", "geo_mlp0", "geo_mlp1", "other",
)

# `other` is an alias for all of these sub-groups (an explicit sub-group entry wins).
OTHER_SUBGROUPS = (
    "other_enc_node",   # _token_processor.node_in 184->1024 (+ node species embedding, not a GEMM)
    "other_enc_edge",   # _foundation_encoder.cartesian 4->184, compress.0 368->184, compress.2 184->184,
                        # _token_processor.edge_in 184->256 (+ neighbour species embedding)
    "other_out",        # _token_processor.node_out 1024->184
    "head_energy",      # heads.energy.mlp 184->128->1
    "head_energy_ref",  # heads.energy.reference.linear 118->1 (frozen per-element reference energies)
    "head_force",       # heads.forces.mlp 184->128->3 (NC direct force head; C auxiliary head)
    "head_stress",      # heads.stress.mlp 184->128->6 (NC direct stress head; C auxiliary head)
    "head_conf",        # heads.confidence.mlp 184->128->50 (loss weight 0)
    "other_misc",       # anything else: frozen denoising decoder (output unused), pruned edge_out 256->184
)
ALL_GROUPS = GROUPS + OTHER_SUBGROUPS

# Parameter-name rules (DDP / LossModule prefixes are irrelevant: search, not match).
_RULES = (
    (re.compile(r"\.attention\.input_linear\.weight$"), "attn_qkv"),
    (re.compile(r"\.attention\.output_linear\.weight$"), "attn_out"),
    (re.compile(r"macros\.\d+\.\d+\.contraction\.weight$"), "node_contract"),
    (re.compile(r"macros\.\d+\.\d+\.expansion\.weight$"), "node_expand"),
    (re.compile(r"macros\.\d+\.\d+\.edge\.w_in\.weight$"), "edge_ffn_in"),
    (re.compile(r"macros\.\d+\.\d+\.edge\.w_out\.weight$"), "edge_ffn_out"),
    (re.compile(r"macros\.\d+\.\d+\.node\.w_in\.weight$"), "node_ffn_in"),
    (re.compile(r"macros\.\d+\.\d+\.node\.w_out\.weight$"), "node_ffn_out"),
    (re.compile(r"macros\.\d+\.\d+\.mlp\.0\.weight$"), "rev_mlp0"),
    (re.compile(r"macros\.\d+\.\d+\.mlp\.2\.weight$"), "rev_mlp2"),
    (re.compile(r"geometry_fusion\.\d+\.0\.weight$"), "geo_mlp0"),
    (re.compile(r"geometry_fusion\.\d+\.2\.weight$"), "geo_mlp1"),
)


_OTHER_RULES = (
    (re.compile(r"_token_processor\.node_in\.weight$|_foundation_encoder\.node_species\."), "other_enc_node"),
    (re.compile(r"_foundation_encoder\.(cartesian|compress\.\d+|neighbor_species)\.|_token_processor\.edge_in\.weight$"),
     "other_enc_edge"),
    (re.compile(r"_token_processor\.node_out\.weight$"), "other_out"),
    (re.compile(r"(^|\.)heads\.energy\.reference\."), "head_energy_ref"),
    (re.compile(r"(^|\.)heads\.energy\."), "head_energy"),
    (re.compile(r"(^|\.)heads\.forces\."), "head_force"),
    (re.compile(r"(^|\.)heads\.stress\."), "head_stress"),
    (re.compile(r"(^|\.)heads\.confidence\."), "head_conf"),
)


def group_for_name(name: str) -> str:
    """Policy group of a weight name: one of the 12 block groups or an `other` sub-group."""
    for rx, group in _RULES:
        if rx.search(name):
            return group
    for rx, group in _OTHER_RULES:
        if rx.search(name):
            return group
    return "other_misc"


EXACT = Spec("exact", "exact", "exact", "exact")
VALID_EDGE_FFN_IMPLS = ("bf16_fused_gate",)
VALID_ATTN_IMPLS = ("bf16_full", "bf16_proj")
VALID_REV_IMPLS = ("bf16",)
VALID_GEO_IMPLS = ("bf16_fused", "bf16_fused_fp32init")
VALID_C_EDGE_FFN_IMPLS = ("bf16_b2", "b2_precise", "b2_tf32dg_bf16wg", "b2_proj_tf32dg_bf16wg", "b2_proj_bf16_gemm", "b2_proj_bf16_up")
VALID_C_REV_IMPLS = ("bf16_b2", "b2_precise", "b2_tf32dg_bf16wg", "b2_fused_ln_tf32dg_bf16wg")
VALID_C_ATTN_IMPLS = (
    "bf16_b2",
    "bf16_centered",
    "bf16_centered_tf32dg",
    "bf16_centered_mean",
    "bf16_centered_refq",
    "bf16_centered_ref",
    "bf16_centered_none",
    "bf16_centered_meankv",
    "bf16_centered_meankv_tf32dg",
    "bf16_centered_meankv_tf32dg_proj",
    "bf16_centered_meankv_proj_bf16gemm",
)
VALID_C_NODE_FFN_IMPLS = ("b2_tf32dg_bf16wg",)
VALID_C_SM120_RECOMPUTE = ("none", "tf32", "bf16", "bf16_dh")
VALID_C_GEO_IMPLS = ("b2_tf32dg_bf16wg",)
VALID_C_SM120_SM_SCHED = ("none", "stream", "green_ctx")
VALID_C_SM120_SM_SCHED_SCOPE = ("attn", "all")
VALID_C_DDP_COMM_DTYPE = ("none", "bf16", "fp16")


@dataclass
class Policy:
    """Group -> Spec. native_tf32=True: every GEMM not listed runs in cuBLAS TF32 inside the original
    fused ops (global flag, see install.py); listed groups are islands through the policy path, and a
    listed all-fp32 spec means a strict-FP32 island (mode "exact").
    edge_ffn_impl: optional NC-only fused edge-FFN block implementation (e.g. "bf16_fused_gate").
    attn_impl: optional NC-only BF16 LocalAttention implementation ("bf16_full" | "bf16_proj")."""
    name: str = "fp32"
    groups: dict[str, Spec] = field(default_factory=dict)
    native_tf32: bool = False
    edge_ffn_impl: str | None = None
    attn_impl: str | None = None
    rev_impl: str | None = None
    geo_impl: str | None = None
    c_edge_ffn_impl: str | None = None
    c_rev_impl: str | None = None
    c_attn_impl: str | None = None
    c_node_ffn_impl: str | None = None
    c_geo_impl: str | None = None
    c_sm120_swiglu: bool = False
    c_sm120_recompute: str = "none"
    c_sm120_attn_proj: bool = False
    c_sm120_attn_fwd_b1: bool = False
    sync_elim: bool = False
    c_sm120_wgrad: bool = False
    c_sm120_wgrad_fp8: str = "none"
    c_sm120_mxfp8_wgrad_fused: bool = False
    c_sm120_silu: bool = False
    c_sm120_sfp16_rev_edge: bool = False
    c_sm120_attn_b2: bool = False
    c_sm120_attn_recompute_dp: bool = False
    c_sm120_sm_sched: str = "none"
    c_sm120_sm_sched_scope: str = "attn"
    c_sm120_sm_sched_primary_sms: int = 64
    c_sm120_sm_sched_defer_b1: bool = False
    c_sm120_act_quant: str = "none"
    c_ddp_comm_dtype: str = "none"
    c_comm_sync_elim: bool = False
    c_ddp_bucket_view: bool | None = None
    c_sm120_csr_scatter: bool | None = None
    c_sm120_beta1_grad_accum: bool | None = None
    cuda_graph: CUDAGraphConfig | None = None
    c_ema_warmup: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.c_ddp_comm_dtype, str) or self.c_ddp_comm_dtype not in VALID_C_DDP_COMM_DTYPE:
            raise ValueError(
                f"mixprec policy {self.name!r}: c_ddp_comm_dtype must be one of {VALID_C_DDP_COMM_DTYPE}, "
                f"got {self.c_ddp_comm_dtype!r}"
            )
        if not isinstance(self.c_comm_sync_elim, bool):
            raise ValueError(
                f"mixprec policy {self.name!r}: c_comm_sync_elim must be true/false, got {self.c_comm_sync_elim!r}"
            )
        if self.c_comm_sync_elim and not self.sync_elim:
            raise ValueError(
                f"mixprec policy {self.name!r}: c_comm_sync_elim=true requires sync_elim=true"
            )
        if self.c_comm_sync_elim and self.cuda_graph is not None and self.cuda_graph.enabled:
            raise ValueError(
                f"mixprec policy {self.name!r}: c_comm_sync_elim=true is incompatible with [cuda_graph] enabled=true"
            )
        if self.c_ddp_bucket_view is not None and not isinstance(self.c_ddp_bucket_view, bool):
            raise ValueError(
                f"mixprec policy {self.name!r}: c_ddp_bucket_view must be true/false/None, got {self.c_ddp_bucket_view!r}"
            )
        if self.c_ddp_bucket_view is True and self.cuda_graph is not None and self.cuda_graph.enabled:
            raise ValueError(
                f"mixprec policy {self.name!r}: c_ddp_bucket_view=true is incompatible with [cuda_graph] enabled=true"
            )
        if self.c_sm120_csr_scatter is not None and not isinstance(self.c_sm120_csr_scatter, bool):
            raise ValueError(
                f"mixprec policy {self.name!r}: c_sm120_csr_scatter must be true/false/None, got {self.c_sm120_csr_scatter!r}"
            )
        if self.c_sm120_beta1_grad_accum is not None and not isinstance(self.c_sm120_beta1_grad_accum, bool):
            raise ValueError(
                f"mixprec policy {self.name!r}: c_sm120_beta1_grad_accum must be true/false/None, got {self.c_sm120_beta1_grad_accum!r}"
            )
        if self.c_sm120_beta1_grad_accum is True and self.cuda_graph is not None and self.cuda_graph.enabled:
            raise ValueError(
                f"mixprec policy {self.name!r}: c_sm120_beta1_grad_accum=true is incompatible with [cuda_graph] enabled=true"
            )
        if not isinstance(self.c_ema_warmup, bool):
            raise ValueError(
                f"mixprec policy {self.name!r}: c_ema_warmup must be true/false, got {self.c_ema_warmup!r}"
            )

    def is_fp32(self) -> bool:
        """Return True iff every configured group/subgroup is FP32 with no TF32/fused/reduced-precision overrides."""
        if self.native_tf32:
            return False
        if str(getattr(self, "c_ddp_comm_dtype", "none")).lower() != "none":
            return False
        if any(
            x is not None
            for x in (
                self.edge_ffn_impl,
                self.attn_impl,
                self.rev_impl,
                self.geo_impl,
                self.c_edge_ffn_impl,
                self.c_rev_impl,
                self.c_attn_impl,
                self.c_node_ffn_impl,
                self.c_geo_impl,
            )
        ):
            return False
        if any(
            bool(getattr(self, flag, False))
            for flag in (
                "c_sm120_swiglu",
                "c_sm120_attn_proj",
                "c_sm120_attn_fwd_b1",
                "c_sm120_wgrad",
                "c_sm120_mxfp8_wgrad_fused",
                "c_sm120_silu",
                "c_sm120_sfp16_rev_edge",
                "c_sm120_attn_b2",
                "c_sm120_attn_recompute_dp",
            )
        ):
            return False
        if any(
            str(getattr(self, field_name, "none")).lower() != "none"
            for field_name in ("c_sm120_recompute", "c_sm120_wgrad_fp8", "c_sm120_act_quant")
        ):
            return False
        return all(spec.is_fp32() for spec in self.groups.values())

    def _lookup(self, group: str) -> Spec | None:
        s = self.groups.get(group)
        if s is None and group in OTHER_SUBGROUPS:
            s = self.groups.get("other")
        return s

    def spec(self, group: str) -> Spec:
        s = self._lookup(group)
        return FP32 if s is None else s

    def active(self, group: str) -> Spec | None:
        s = self._lookup(group)
        if s is None:
            return None
        if s.is_fp32():
            return EXACT if self.native_tf32 else None
        return s

    def modes(self) -> set[str]:
        return {m for s in self.groups.values() for m in s.modes()} | ({"tf32"} if self.native_tf32 else set())

    def describe(self) -> str:
        pre = f"{self.name}: " + ("native_tf32 + islands " if self.native_tf32 else "")
        impl_tags = []
        if self.edge_ffn_impl:
            impl_tags.append(f"edge_ffn_impl={self.edge_ffn_impl}")
        if self.attn_impl:
            impl_tags.append(f"attn_impl={self.attn_impl}")
        if self.rev_impl:
            impl_tags.append(f"rev_impl={self.rev_impl}")
        if self.geo_impl:
            impl_tags.append(f"geo_impl={self.geo_impl}")
        if self.c_edge_ffn_impl:
            impl_tags.append(f"c_edge_ffn_impl={self.c_edge_ffn_impl}")
        if self.c_rev_impl:
            impl_tags.append(f"c_rev_impl={self.c_rev_impl}")
        if self.c_attn_impl:
            impl_tags.append(f"c_attn_impl={self.c_attn_impl}")
        if self.c_node_ffn_impl:
            impl_tags.append(f"c_node_ffn_impl={self.c_node_ffn_impl}")
        if self.c_geo_impl:
            impl_tags.append(f"c_geo_impl={self.c_geo_impl}")
        if self.c_sm120_swiglu:
            impl_tags.append("c_sm120_swiglu=true")
        if self.c_sm120_recompute != "none":
            impl_tags.append(f"c_sm120_recompute={self.c_sm120_recompute}")
        if self.c_sm120_attn_proj:
            impl_tags.append("c_sm120_attn_proj=true")
        if self.c_sm120_attn_fwd_b1:
            impl_tags.append("c_sm120_attn_fwd_b1=true")
        if self.sync_elim:
            impl_tags.append("sync_elim=true")
        if self.c_sm120_wgrad:
            impl_tags.append("c_sm120_wgrad=true")
        if self.c_sm120_wgrad_fp8 != "none":
            impl_tags.append(f"c_sm120_wgrad_fp8={self.c_sm120_wgrad_fp8}")
        if self.c_sm120_mxfp8_wgrad_fused:
            impl_tags.append("c_sm120_mxfp8_wgrad_fused=true")
        if self.c_sm120_silu:
            impl_tags.append("c_sm120_silu=true")
        if self.c_sm120_sfp16_rev_edge:
            impl_tags.append("c_sm120_sfp16_rev_edge=true")
        if self.c_sm120_attn_b2:
            impl_tags.append("c_sm120_attn_b2=true")
        if self.c_sm120_attn_recompute_dp:
            impl_tags.append("c_sm120_attn_recompute_dp=true")
        if self.c_sm120_sm_sched and self.c_sm120_sm_sched != "none":
            impl_tags.append(f"c_sm120_sm_sched={self.c_sm120_sm_sched}")
            if self.c_sm120_sm_sched_scope != "attn":
                impl_tags.append(f"c_sm120_sm_sched_scope={self.c_sm120_sm_sched_scope}")
            if self.c_sm120_sm_sched_primary_sms != 64:
                impl_tags.append(f"c_sm120_sm_sched_primary_sms={self.c_sm120_sm_sched_primary_sms}")
            if self.c_sm120_sm_sched_defer_b1:
                impl_tags.append("c_sm120_sm_sched_defer_b1=true")
        if self.c_sm120_act_quant != "none":
            impl_tags.append(f"c_sm120_act_quant={self.c_sm120_act_quant}")
        if self.c_ddp_comm_dtype != "none":
            impl_tags.append(f"c_ddp_comm_dtype={self.c_ddp_comm_dtype}")
        if self.c_comm_sync_elim:
            impl_tags.append("c_comm_sync_elim=true")
        if self.c_ddp_bucket_view is not None:
            impl_tags.append(f"c_ddp_bucket_view={str(self.c_ddp_bucket_view).lower()}")
        if self.c_sm120_csr_scatter is not None:
            impl_tags.append(f"c_sm120_csr_scatter={str(self.c_sm120_csr_scatter).lower()}")
        if self.c_sm120_beta1_grad_accum is not None:
            impl_tags.append(f"c_sm120_beta1_grad_accum={str(self.c_sm120_beta1_grad_accum).lower()}")
        if self.c_ema_warmup:
            impl_tags.append("c_ema_warmup=true")
        if self.cuda_graph is not None and self.cuda_graph.enabled:
            cg = self.cuda_graph
            impl_tags.append(f"cuda_graph=on(e={cg.e_step},n={cg.n_step},max={cg.max_buckets})")
        suffix = f" [{', '.join(impl_tags)}]" if impl_tags else ""
        specs = {str(self.spec(g)) for g in GROUPS}
        if len(specs) == 1 and len(self.groups) == len(GROUPS):
            return f"{pre}all={specs.pop()}{suffix}"
        items = [f"{g}={self.groups[g]}" for g in ALL_GROUPS
                 if g in self.groups and (self.native_tf32 or not self.groups[g].is_fp32())]
        body = ', '.join(items) if items else ("none" if self.native_tf32 else "all fp32")
        return f"{pre}{body}{suffix}"


def _parse_table(table: dict, where: str) -> dict[str, Spec]:
    out = {}
    for key, value in table.items():
        if key not in ALL_GROUPS:
            raise ValueError(f"mixprec policy {where}: unknown group {key!r} (known: {', '.join(ALL_GROUPS)})")
        if not isinstance(value, str):
            raise ValueError(f"mixprec policy {where}.{key}: spec must be a string")
        spec = Spec.parse(value)
        out[key] = spec
    return out


def from_dict(data: dict, phase: str | None = None, name: str | None = None) -> Policy:
    data = dict(data)
    pname = str(data.pop("name", name or "policy"))
    native = data.pop("native_tf32", False)
    if not isinstance(native, bool):
        raise ValueError("mixprec policy: native_tf32 must be true/false")
    edge_ffn_impl = data.pop("edge_ffn_impl", None)
    if edge_ffn_impl == "":
        edge_ffn_impl = None
    if edge_ffn_impl is not None:
        if not isinstance(edge_ffn_impl, str) or edge_ffn_impl not in VALID_EDGE_FFN_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown edge_ffn_impl={edge_ffn_impl!r} "
                f"(known: {', '.join(VALID_EDGE_FFN_IMPLS)})"
            )
    attn_impl = data.pop("attn_impl", None)
    if attn_impl == "":
        attn_impl = None
    if attn_impl is not None:
        if not isinstance(attn_impl, str) or attn_impl not in VALID_ATTN_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown attn_impl={attn_impl!r} "
                f"(known: {', '.join(VALID_ATTN_IMPLS)})"
            )
    rev_impl = data.pop("rev_impl", None)
    if rev_impl == "":
        rev_impl = None
    if rev_impl is not None:
        if not isinstance(rev_impl, str) or rev_impl not in VALID_REV_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown rev_impl={rev_impl!r} "
                f"(known: {', '.join(VALID_REV_IMPLS)})"
            )
    geo_impl = data.pop("geo_impl", None)
    if geo_impl == "":
        geo_impl = None
    if geo_impl is not None:
        if not isinstance(geo_impl, str) or geo_impl not in VALID_GEO_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown geo_impl={geo_impl!r} "
                f"(known: {', '.join(VALID_GEO_IMPLS)})"
            )
    c_edge_ffn_impl = data.pop("c_edge_ffn_impl", None)
    if c_edge_ffn_impl == "":
        c_edge_ffn_impl = None
    if c_edge_ffn_impl is not None:
        if not isinstance(c_edge_ffn_impl, str) or c_edge_ffn_impl not in VALID_C_EDGE_FFN_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown c_edge_ffn_impl={c_edge_ffn_impl!r} "
                f"(known: {', '.join(VALID_C_EDGE_FFN_IMPLS)})"
            )
    c_rev_impl = data.pop("c_rev_impl", None)
    if c_rev_impl == "":
        c_rev_impl = None
    if c_rev_impl is not None:
        if not isinstance(c_rev_impl, str) or c_rev_impl not in VALID_C_REV_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown c_rev_impl={c_rev_impl!r} "
                f"(known: {', '.join(VALID_C_REV_IMPLS)})"
            )
    c_attn_impl = data.pop("c_attn_impl", None)
    if c_attn_impl == "":
        c_attn_impl = None
    if c_attn_impl is not None:
        if not isinstance(c_attn_impl, str) or c_attn_impl not in VALID_C_ATTN_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown c_attn_impl={c_attn_impl!r} "
                f"(known: {', '.join(VALID_C_ATTN_IMPLS)})"
            )
    c_node_ffn_impl = data.pop("c_node_ffn_impl", None)
    if c_node_ffn_impl == "":
        c_node_ffn_impl = None
    if c_node_ffn_impl is not None:
        if not isinstance(c_node_ffn_impl, str) or c_node_ffn_impl not in VALID_C_NODE_FFN_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown c_node_ffn_impl={c_node_ffn_impl!r} "
                f"(known: {', '.join(VALID_C_NODE_FFN_IMPLS)})"
            )
    c_geo_impl = data.pop("c_geo_impl", None)
    if c_geo_impl == "":
        c_geo_impl = None
    if c_geo_impl is not None:
        if not isinstance(c_geo_impl, str) or c_geo_impl not in VALID_C_GEO_IMPLS:
            raise ValueError(
                f"mixprec policy: unknown c_geo_impl={c_geo_impl!r} "
                f"(known: {', '.join(VALID_C_GEO_IMPLS)})"
            )
    c_sm120_swiglu = data.pop("c_sm120_swiglu", False)
    if not isinstance(c_sm120_swiglu, bool):
        raise ValueError("mixprec policy: c_sm120_swiglu must be true/false")
    c_sm120_recompute = data.pop("c_sm120_recompute", "none")
    if c_sm120_recompute is None:
        c_sm120_recompute = "none"
    if not isinstance(c_sm120_recompute, str) or c_sm120_recompute not in VALID_C_SM120_RECOMPUTE:
        raise ValueError(f"mixprec policy: unknown c_sm120_recompute={c_sm120_recompute!r} (known: {', '.join(VALID_C_SM120_RECOMPUTE)})")
    c_sm120_attn_proj = data.pop("c_sm120_attn_proj", False)
    if not isinstance(c_sm120_attn_proj, bool):
        raise ValueError("mixprec policy: c_sm120_attn_proj must be true/false")
    c_sm120_attn_fwd_b1 = data.pop("c_sm120_attn_fwd_b1", False)
    if not isinstance(c_sm120_attn_fwd_b1, bool):
        raise ValueError("mixprec policy: c_sm120_attn_fwd_b1 must be true/false")
    sync_elim_top = data.pop("sync_elim", None)
    if sync_elim_top is not None and not isinstance(sync_elim_top, bool):
        raise ValueError("mixprec policy: sync_elim must be true/false")
    c_sm120_wgrad = data.pop("c_sm120_wgrad", False)
    if not isinstance(c_sm120_wgrad, bool):
        raise ValueError("mixprec policy: c_sm120_wgrad must be true/false")
    c_sm120_wgrad_fp8 = data.pop("c_sm120_wgrad_fp8", "none")
    if c_sm120_wgrad_fp8 not in ("none", "mxfp8", "fp8_tile"):
        raise ValueError(f"mixprec policy: c_sm120_wgrad_fp8 must be one of none|mxfp8|fp8_tile, got {c_sm120_wgrad_fp8!r}")
    c_sm120_mxfp8_wgrad_fused = data.pop("c_sm120_mxfp8_wgrad_fused", False)
    if not isinstance(c_sm120_mxfp8_wgrad_fused, bool):
        raise ValueError("mixprec policy: c_sm120_mxfp8_wgrad_fused must be true/false")
    c_sm120_silu = data.pop("c_sm120_silu", False)
    if not isinstance(c_sm120_silu, bool):
        raise ValueError("mixprec policy: c_sm120_silu must be true/false")
    c_sm120_sfp16_rev_edge = data.pop("c_sm120_sfp16_rev_edge", False)
    if not isinstance(c_sm120_sfp16_rev_edge, bool):
        raise ValueError("mixprec policy: c_sm120_sfp16_rev_edge must be true/false")
    c_sm120_attn_b2 = data.pop("c_sm120_attn_b2", False)
    if not isinstance(c_sm120_attn_b2, bool):
        raise ValueError("mixprec policy: c_sm120_attn_b2 must be true/false")
    c_sm120_attn_recompute_dp = data.pop("c_sm120_attn_recompute_dp", False)
    if not isinstance(c_sm120_attn_recompute_dp, bool):
        raise ValueError("mixprec policy: c_sm120_attn_recompute_dp must be true/false")
    c_sm120_sm_sched = data.pop("c_sm120_sm_sched", "none")
    if not isinstance(c_sm120_sm_sched, str) or c_sm120_sm_sched not in VALID_C_SM120_SM_SCHED:
        raise ValueError(f"mixprec policy: c_sm120_sm_sched must be one of {VALID_C_SM120_SM_SCHED}, got {c_sm120_sm_sched!r}")
    c_sm120_sm_sched_scope = data.pop("c_sm120_sm_sched_scope", "attn")
    if not isinstance(c_sm120_sm_sched_scope, str) or c_sm120_sm_sched_scope not in VALID_C_SM120_SM_SCHED_SCOPE:
        raise ValueError(f"mixprec policy: c_sm120_sm_sched_scope must be one of {VALID_C_SM120_SM_SCHED_SCOPE}, got {c_sm120_sm_sched_scope!r}")
    c_sm120_sm_sched_primary_sms = data.pop("c_sm120_sm_sched_primary_sms", 64)
    if isinstance(c_sm120_sm_sched_primary_sms, bool) or not isinstance(c_sm120_sm_sched_primary_sms, int) or c_sm120_sm_sched_primary_sms <= 0:
        raise ValueError(f"mixprec policy: c_sm120_sm_sched_primary_sms must be a positive int, got {c_sm120_sm_sched_primary_sms!r}")
    c_sm120_sm_sched_defer_b1 = data.pop("c_sm120_sm_sched_defer_b1", False)
    if not isinstance(c_sm120_sm_sched_defer_b1, bool):
        raise ValueError("mixprec policy: c_sm120_sm_sched_defer_b1 must be true/false")
    c_sm120_act_quant = data.pop("c_sm120_act_quant", "none")
    if c_sm120_act_quant not in ("none", "fp16_p", "sfp16_p_dh", "sfp16_all"):
        raise ValueError(f"mixprec policy: c_sm120_act_quant must be one of none|fp16_p|sfp16_p_dh|sfp16_all, got {c_sm120_act_quant!r}")
    c_ddp_comm_dtype = data.pop("c_ddp_comm_dtype", "none")
    if c_ddp_comm_dtype is None or c_ddp_comm_dtype == "":
        c_ddp_comm_dtype = "none"
    if not isinstance(c_ddp_comm_dtype, str) or c_ddp_comm_dtype not in VALID_C_DDP_COMM_DTYPE:
        raise ValueError(
            f"mixprec policy: c_ddp_comm_dtype must be one of {VALID_C_DDP_COMM_DTYPE}, got {c_ddp_comm_dtype!r}"
        )
    c_comm_sync_elim = data.pop("c_comm_sync_elim", False)
    if not isinstance(c_comm_sync_elim, bool):
        raise ValueError("mixprec policy: c_comm_sync_elim must be true/false")
    c_ddp_bucket_view = data.pop("c_ddp_bucket_view", None)
    if c_ddp_bucket_view is not None and not isinstance(c_ddp_bucket_view, bool):
        raise ValueError("mixprec policy: c_ddp_bucket_view must be true/false")
    c_sm120_csr_scatter = data.pop("c_sm120_csr_scatter", None)
    if c_sm120_csr_scatter is not None and not isinstance(c_sm120_csr_scatter, bool):
        raise ValueError("mixprec policy: c_sm120_csr_scatter must be true/false")
    c_sm120_beta1_grad_accum = data.pop("c_sm120_beta1_grad_accum", None)
    if c_sm120_beta1_grad_accum is not None and not isinstance(c_sm120_beta1_grad_accum, bool):
        raise ValueError("mixprec policy: c_sm120_beta1_grad_accum must be true/false")
    c_ema_warmup = data.pop("c_ema_warmup", False)
    if not isinstance(c_ema_warmup, bool):
        raise ValueError("mixprec policy: c_ema_warmup must be true/false")
    if phase == "nc" and c_ema_warmup:
        raise ValueError("mixprec policy: c_ema_warmup=true is C-only and cannot be used in NC phase")
    runtime_tbl = data.pop("runtime", None)
    sync_elim_runtime = None
    if runtime_tbl is not None:
        if not isinstance(runtime_tbl, dict):
            raise ValueError("mixprec policy: [runtime] must be a table")
        unknown_rt = set(runtime_tbl.keys()) - {"sync_elim"}
        if unknown_rt:
            raise ValueError(f"mixprec policy [runtime]: unknown keys {sorted(unknown_rt)}")
        if "sync_elim" in runtime_tbl:
            if not isinstance(runtime_tbl["sync_elim"], bool):
                raise ValueError("mixprec policy [runtime]: sync_elim must be true/false")
            sync_elim_runtime = runtime_tbl["sync_elim"]
    cg_raw = data.pop("cuda_graph", None)
    cuda_graph = CUDAGraphConfig.from_toml_dict(cg_raw) if cg_raw is not None else None
    if sync_elim_top is not None:
        sync_elim = sync_elim_top
    elif sync_elim_runtime is not None:
        sync_elim = sync_elim_runtime
    elif c_comm_sync_elim or (cuda_graph is not None and cuda_graph.enabled and cuda_graph.sync_elim):
        sync_elim = True
    else:
        sync_elim = False
    if c_comm_sync_elim and not sync_elim:
        raise ValueError("mixprec policy: c_comm_sync_elim=true is incompatible with sync_elim=false")
    if c_comm_sync_elim and cuda_graph is not None and cuda_graph.enabled:
        raise ValueError("mixprec policy: c_comm_sync_elim=true is incompatible with [cuda_graph] enabled=true")
    groups: dict[str, Spec] = {}
    top = {k: v for k, v in data.items() if k in ALL_GROUPS}
    groups.update(_parse_table(top, "top"))
    if "groups" in data:
        groups.update(_parse_table(data["groups"], "groups"))
    if phase is not None and phase in data:
        groups.update(_parse_table(data[phase], phase))
    unknown = set(data) - set(ALL_GROUPS) - {"groups", "nc", "c"}
    if unknown:
        raise ValueError(f"mixprec policy: unknown top-level keys {sorted(unknown)}")
    return Policy(
        pname, groups, native, edge_ffn_impl, attn_impl, rev_impl, geo_impl,
        c_edge_ffn_impl, c_rev_impl, c_attn_impl,
        c_node_ffn_impl=c_node_ffn_impl, c_geo_impl=c_geo_impl,
        c_sm120_swiglu=c_sm120_swiglu,
        c_sm120_recompute=c_sm120_recompute,
        c_sm120_attn_proj=c_sm120_attn_proj,
        c_sm120_attn_fwd_b1=c_sm120_attn_fwd_b1,
        sync_elim=sync_elim, c_sm120_wgrad=c_sm120_wgrad, c_sm120_wgrad_fp8=c_sm120_wgrad_fp8, c_sm120_mxfp8_wgrad_fused=c_sm120_mxfp8_wgrad_fused, c_sm120_silu=c_sm120_silu, c_sm120_sfp16_rev_edge=c_sm120_sfp16_rev_edge, c_sm120_attn_b2=c_sm120_attn_b2, c_sm120_attn_recompute_dp=c_sm120_attn_recompute_dp, c_sm120_sm_sched=c_sm120_sm_sched, c_sm120_sm_sched_scope=c_sm120_sm_sched_scope, c_sm120_sm_sched_primary_sms=c_sm120_sm_sched_primary_sms, c_sm120_sm_sched_defer_b1=c_sm120_sm_sched_defer_b1, c_sm120_act_quant=c_sm120_act_quant, c_ddp_comm_dtype=c_ddp_comm_dtype, c_comm_sync_elim=c_comm_sync_elim, c_ddp_bucket_view=c_ddp_bucket_view, c_sm120_csr_scatter=c_sm120_csr_scatter, c_sm120_beta1_grad_accum=c_sm120_beta1_grad_accum, c_ema_warmup=c_ema_warmup, cuda_graph=cuda_graph,
    )


def load(path: str | os.PathLike, phase: str | None = None) -> Policy:
    path = Path(path)
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return from_dict(data, phase, name=path.stem)


def validate_modes(policy: Policy, phase: str | None = None) -> None:
    if not isinstance(policy.c_ddp_comm_dtype, str) or policy.c_ddp_comm_dtype not in VALID_C_DDP_COMM_DTYPE:
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_ddp_comm_dtype must be one of {VALID_C_DDP_COMM_DTYPE}, "
            f"got {policy.c_ddp_comm_dtype!r}"
        )
    if not isinstance(policy.c_comm_sync_elim, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_comm_sync_elim must be true/false, got {policy.c_comm_sync_elim!r}"
        )
    if policy.c_comm_sync_elim and not policy.sync_elim:
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_comm_sync_elim=true requires sync_elim=true"
        )
    if policy.c_comm_sync_elim and policy.cuda_graph is not None and policy.cuda_graph.enabled:
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_comm_sync_elim=true is incompatible with [cuda_graph] enabled=true"
        )
    if policy.c_ddp_bucket_view is not None and not isinstance(policy.c_ddp_bucket_view, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_ddp_bucket_view must be true/false/None, got {policy.c_ddp_bucket_view!r}"
        )
    if policy.c_ddp_bucket_view is True and policy.cuda_graph is not None and policy.cuda_graph.enabled:
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_ddp_bucket_view=true is incompatible with [cuda_graph] enabled=true"
        )
    if policy.c_sm120_csr_scatter is not None and not isinstance(policy.c_sm120_csr_scatter, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_sm120_csr_scatter must be true/false/None, got {policy.c_sm120_csr_scatter!r}"
        )
    if policy.c_sm120_beta1_grad_accum is not None and not isinstance(policy.c_sm120_beta1_grad_accum, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_sm120_beta1_grad_accum must be true/false/None, got {policy.c_sm120_beta1_grad_accum!r}"
        )
    if policy.c_sm120_beta1_grad_accum is True and policy.cuda_graph is not None and policy.cuda_graph.enabled:
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_sm120_beta1_grad_accum=true is incompatible with [cuda_graph] enabled=true"
        )
    if not isinstance(policy.c_ema_warmup, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_ema_warmup must be true/false, got {policy.c_ema_warmup!r}"
        )
    if not isinstance(policy.c_sm120_sfp16_rev_edge, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_sm120_sfp16_rev_edge must be true/false, got {policy.c_sm120_sfp16_rev_edge!r}"
        )
    if not isinstance(policy.c_sm120_attn_recompute_dp, bool):
        raise ValueError(
            f"mixprec policy {policy.name!r}: c_sm120_attn_recompute_dp must be true/false, got {policy.c_sm120_attn_recompute_dp!r}"
        )
    bad = sorted(m for m in policy.modes() if not known_mode(m))
    if bad:
        raise ValueError(f"mixprec policy {policy.name!r}: unknown GEMM modes {bad}")
    eff_phase = phase if phase is not None else _STATE["phase"]
    if eff_phase == "nc":
        if policy.c_node_ffn_impl is not None:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_node_ffn_impl={policy.c_node_ffn_impl!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_geo_impl is not None:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_geo_impl={policy.c_geo_impl!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_swiglu:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_swiglu=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_recompute != "none":
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_recompute={policy.c_sm120_recompute!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_silu:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_silu=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_act_quant != "none":
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_act_quant={policy.c_sm120_act_quant!r} is C-only and cannot be used in NC phase"
            )
        if policy.sync_elim:
            raise ValueError(
                f"mixprec policy {policy.name!r}: sync_elim=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_wgrad:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_wgrad=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_wgrad_fp8 != "none":
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_wgrad_fp8={policy.c_sm120_wgrad_fp8!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_mxfp8_wgrad_fused:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_mxfp8_wgrad_fused=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_sfp16_rev_edge:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_sfp16_rev_edge=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_attn_b2:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_attn_b2=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_attn_recompute_dp:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_attn_recompute_dp=true is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_sm_sched and policy.c_sm120_sm_sched != "none":
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_sm_sched={policy.c_sm120_sm_sched!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_sm_sched_scope != "attn":
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_sm_sched_scope={policy.c_sm120_sm_sched_scope!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_ddp_comm_dtype != "none":
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_ddp_comm_dtype={policy.c_ddp_comm_dtype!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_comm_sync_elim:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_comm_sync_elim=true is C-only and cannot be used in NC phase"
            )
        if policy.c_ddp_bucket_view is not None:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_ddp_bucket_view={policy.c_ddp_bucket_view!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_csr_scatter is not None:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_csr_scatter={policy.c_sm120_csr_scatter!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_sm120_beta1_grad_accum is not None:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_sm120_beta1_grad_accum={policy.c_sm120_beta1_grad_accum!r} is C-only and cannot be used in NC phase"
            )
        if policy.c_ema_warmup:
            raise ValueError(
                f"mixprec policy {policy.name!r}: c_ema_warmup=true is C-only and cannot be used in NC phase"
            )
        if policy.cuda_graph is not None and policy.cuda_graph.enabled:
            raise ValueError(
                f"mixprec policy {policy.name!r}: [cuda_graph] enabled=true is C-only and cannot be used in NC phase"
            )


def uniform(mode: str, phase: str | None = None, name: str | None = None) -> Policy:
    """Every group in one spec string (probe helper)."""
    spec = Spec.parse(mode)
    return Policy(name or mode, {g: spec for g in GROUPS})


# ---------------------------------------------------------------- runtime state
_STATE = {"policy": Policy(), "phase": None, "param_group": {}, "model": None, "listeners": [], "pre_listeners": []}


def phase() -> str | None:
    return _STATE["phase"]


def current() -> Policy:
    return _STATE["policy"]


def set_policy(policy=None) -> Policy:
    """Switch the active policy (Policy | path | dict | mode string | None=fp32). Returns the previous one."""
    if policy is None:
        new = Policy()
    elif isinstance(policy, Policy):
        new = policy
    elif isinstance(policy, dict):
        new = from_dict(policy, _STATE["phase"])
    elif isinstance(policy, (str, os.PathLike)) and Path(policy).suffix == ".toml":
        new = load(policy, _STATE["phase"])
    elif isinstance(policy, str):
        new = uniform(policy)
    else:
        raise TypeError(f"cannot make a policy from {type(policy)}")
    validate_modes(new)
    old = _STATE["policy"]
    for fn in _STATE["pre_listeners"]:
        fn(old, new)
    _STATE["policy"] = new
    applied = []
    try:
        for fn in _STATE["listeners"]:
            applied.append(fn)
            fn(new)
    except Exception:
        _STATE["policy"] = old
        for fn in reversed(applied):
            try:
                fn(old)
            except Exception:
                pass
        raise
    _STATE["policy_gen"] = int(_STATE.get("policy_gen", 0)) + 1
    return old


class using:
    """Context manager: `with policy.using(p): ...`"""

    def __init__(self, policy):
        self.policy = policy

    def __enter__(self):
        self.old = set_policy(self.policy)
        return current()

    def __exit__(self, *exc):
        set_policy(self.old)


_MODEL_FINALIZER: weakref.finalize | None = None


def _evict_model_params(param_ids: tuple[int, ...], expected_table: dict[int, str]) -> None:
    if _STATE.get("param_group") is expected_table:
        for pid in param_ids:
            expected_table.pop(pid, None)
        if not expected_table:
            _STATE["model"] = None


def register_model(model: torch.nn.Module) -> dict[str, int]:
    """Map trainable weights to groups by identity (weakly holding model + GC finalizer)."""
    global _MODEL_FINALIZER
    if _MODEL_FINALIZER is not None:
        _MODEL_FINALIZER.detach()
        _MODEL_FINALIZER = None
    table: dict[int, str] = {}
    counts: dict[str, int] = {}
    for name, p in model.named_parameters():
        if p.ndim != 2:
            continue
        g = group_for_name(name)
        table[id(p)] = g
        counts[g] = counts.get(g, 0) + 1
    _STATE["param_group"] = table
    _STATE["model"] = weakref.ref(model)
    _MODEL_FINALIZER = weakref.finalize(model, _evict_model_params, tuple(table.keys()), table)
    return counts


def registered_model() -> torch.nn.Module | None:
    """Return the currently registered model if still alive, else None."""
    ref = _STATE.get("model")
    if ref is None:
        return None
    return ref() if isinstance(ref, weakref.ReferenceType) else ref


def clear_model_registration() -> None:
    """Clear registered model and parameter-group mapping."""
    global _MODEL_FINALIZER
    if _MODEL_FINALIZER is not None:
        _MODEL_FINALIZER.detach()
        _MODEL_FINALIZER = None
    _STATE["param_group"] = {}
    _STATE["model"] = None


def group_of(t: torch.Tensor) -> str | None:
    table = _STATE["param_group"]
    g = table.get(id(t))
    if g is None and t._base is not None:
        g = table.get(id(t._base))
    return g


def spec_for_tensor(w: torch.Tensor) -> tuple[str | None, Spec | None]:
    """(group, active non-fp32 spec or None) for a weight tensor (or a view of one)."""
    g = group_of(w)
    if g is None:
        return None, None
    return g, _STATE["policy"].active(g)


def spec_for_group(group: str) -> Spec | None:
    return _STATE["policy"].active(group)
