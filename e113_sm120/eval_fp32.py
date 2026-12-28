"""Inference-Time Unpadded CSR + Strict-FP32 Fused Fwd+B1 Fast Path (5.25M -> 1B+).

Zero-intrusion, reversible runtime installer for ORB-PET `LocalRecipeProcessor`
conservative inference (`energy`, `forces`, `stress` — Fwd + B1 ONLY, `create_graph=False`).

Strict-FP32 Numerical Contract:
  - Asserts `allow_tf32 == False` (both matmul and cudnn) on every fast-path call.
  - Disables CUDA AMP autocast (`enabled=False`) inside every patched forward & backward.
  - Pre-split static Linear weights use 22-bit centered RN 3xFP16 Tensor Core SGEMM
    with 100% FP32 accumulation (`mma.f32`) for finite weights in FP16 normal range
    (`max(|W|) <= 65504`), automatically falling back to strict-FP32 cuBLAS otherwise.
  - Zero BF16 / TF32 downcasting anywhere in attention, GEMM, RMSNorm, SwiGLU, or ReverseFusion.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
import types
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from .telemetry import record_sdk_hit
from kernels.c_sm120_eval_fp32.eval_fp32 import (
    _EvalAttn1QMacroFn,
    _EvalAttnMacroFn,
    _EvalFFNMacroFn,
    _EvalGeomMacroFn,
    _EvalReverseMacroFn,
    _assert_strict_fp32,
    build_csr_and_reverse,
    load_ops,
    presplit_weight,
)

_F32_EPS = float(torch.finfo(torch.float32).eps)
_PATCH_FLAG = "_fast_fp32_infer_enabled"
_ORIG_FWD_ATTR = "_fast_fp32_orig_forward"
_ORIG_FWD_HAD_INST_ATTR = "_fast_fp32_orig_fwd_had_inst"
_CACHE_ATTR = "_fast_fp32_cache"


@contextmanager
def _no_autocast():
    """Disable both CPU and CUDA AMP autocast cleanly."""
    with ExitStack() as stack:
        stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
        yield


@dataclass
class _CachedScalar:
    """Zero-sync cached scalar backed by a live module attribute (tensor or float).

    Detects in-place tensor mutation (`_version`), pointer change (`data_ptr`),
    and attribute replacement (`mod.attr = ...` / `load_state_dict(assign=True)`).
    """
    mod: torch.nn.Module
    attr: str
    src: Any
    ptr: int
    ver: int
    val: float

    @classmethod
    def from_attr(cls, mod: torch.nn.Module, attr: str) -> "_CachedScalar":
        raw = getattr(mod, attr)
        if isinstance(raw, torch.Tensor):
            ptr = int(raw.data_ptr())
            ver = -1 if raw.is_inference() else int(raw._version)
            val = float(raw.detach().cpu().item())
            return cls(mod=mod, attr=attr, src=raw, ptr=ptr, ver=ver, val=val)
        return cls(mod=mod, attr=attr, src=raw, ptr=0, ver=0, val=float(raw))

    def get(self) -> float:
        cur = getattr(self.mod, self.attr)
        if isinstance(cur, torch.Tensor):
            ptr = int(cur.data_ptr())
            ver = -1 if cur.is_inference() else int(cur._version)
            # Inference tensors lack version counters (ver == -1): always re-read live value!
            if ver < 0 or cur is not self.src or ptr != self.ptr or ver != self.ver:
                val = float(cur.detach().cpu().item())
                self.src = cur
                self.ptr = ptr
                self.ver = ver
                self.val = val
            return self.val
        if cur is not self.src:
            val = float(cur)
            self.src = cur
            self.ptr = 0
            self.ver = 0
            self.val = val
        return self.val


def _resolve_model_and_processor(obj: Any) -> Tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
    """Unwrap RotationalAverage / OrbPetCalculator / ConservativeForcefieldRegressor / MoleculeGNS / LocalRecipeProcessor."""
    cur = obj
    regressor = None
    # Unwrap RotationalAverage
    if hasattr(cur, "base_calculator"):
        cur = cur.base_calculator
    # Recognize ConservativeForcefieldRegressor BEFORE generic `.model` unwrapping!
    if hasattr(cur, "heads") and hasattr(cur, "model") and hasattr(cur.model, "_token_processor"):
        return cur, cur.model._token_processor
    # Unwrap OrbPetCalculator (or wrapper holding Regressor or MoleculeGNS in `.model`)
    if hasattr(cur, "model") and isinstance(getattr(cur, "model"), torch.nn.Module):
        cur = cur.model
        if hasattr(cur, "heads") and hasattr(cur, "model") and hasattr(cur.model, "_token_processor"):
            return cur, cur.model._token_processor
    if hasattr(cur, "_token_processor"):
        return regressor, cur._token_processor
    if hasattr(cur, "macros") and hasattr(cur, "kinds") and hasattr(cur, "recipe"):
        return regressor, cur
    return regressor, None


def _norm_eps(norm_mod: torch.nn.Module) -> float:
    eps = getattr(norm_mod, "eps", None)
    return _F32_EPS if eps is None else float(eps)


def _check_processor_eligible(tp: torch.nn.Module) -> Tuple[bool, str]:
    if not (hasattr(tp, "macros") and hasattr(tp, "kinds") and hasattr(tp, "recipe")):
        return False, "not a LocalRecipeProcessor"
    if getattr(tp, "recipe", None) != "pet":
        return False, f"unsupported recipe={getattr(tp, 'recipe', None)!r} (only 'pet' supported)"
    if len(tp.kinds) != len(tp.macros):
        return False, f"len(kinds)={len(tp.kinds)} != len(macros)={len(tp.macros)}"
    De = int(getattr(tp, "edge_width", 0))
    if De <= 0 or (De % 4) != 0:
        return False, f"edge_width={De} must be positive multiple of 4"
    node_in = getattr(tp, "node_in", None)
    if node_in is None or not isinstance(node_in, torch.nn.Linear):
        return False, "missing node_in Linear"
    Dn = int(node_in.out_features)
    if Dn <= 0 or (Dn % 4) != 0:
        return False, f"node_width={Dn} must be positive multiple of 4"

    for blk_idx, (kinds, ops) in enumerate(zip(tp.kinds, tp.macros)):
        if len(kinds) != len(ops):
            return False, f"block {blk_idx}: len(kinds)={len(kinds)} != len(ops)={len(ops)}"
        for kind, op in zip(kinds, ops):
            if kind in "SD":
                if not isinstance(getattr(op, "norm", None), torch.nn.RMSNorm):
                    return False, f"block {blk_idx}: attention norm is not nn.RMSNorm"
                attn = getattr(op, "attention", None)
                if attn is None:
                    return False, "missing attention block"
                H = int(attn.num_heads)
                Dh = int(attn.head_dim)
                if not (1 <= H <= 64 and 8 <= Dh <= 64 and H * Dh == De):
                    return False, f"unsupported attn dims H={H}, Dh={Dh}, De={De}"
            elif kind == "F":
                for norm_name, branch_name in (("node_norm", "node"), ("edge_norm", "edge")):
                    if not isinstance(getattr(op, norm_name, None), torch.nn.RMSNorm):
                        return False, f"block {blk_idx}: PointwiseFFN.{norm_name} is not nn.RMSNorm"
                    ffn = getattr(op, branch_name, None)
                    if ffn is None or not getattr(ffn, "is_swiglu", False):
                        return False, f"PointwiseFFN.{branch_name} is not SwiGLU"
                    if (ffn.w_in.out_features % 8) != 0:
                        return False, f"PointwiseFFN.{branch_name} hidden dim not multiple of 4"
            elif kind == "R":
                ln = getattr(op, "norm", None)
                if not isinstance(ln, torch.nn.LayerNorm) or ln.weight is None or ln.bias is None:
                    return False, f"block {blk_idx}: ReverseFusion norm must be affine nn.LayerNorm"
                mlp = getattr(op, "mlp", None)
                if (
                    mlp is None
                    or len(mlp) != 3
                    or not isinstance(mlp[0], torch.nn.Linear)
                    or not isinstance(mlp[1], torch.nn.SiLU)
                    or not isinstance(mlp[2], torch.nn.Linear)
                    or (mlp[0].out_features % 4) != 0
                ):
                    return False, "ReverseFusion mlp is not Linear->SiLU->Linear (hidden % 4 == 0)"
            else:
                return False, f"unknown op kind={kind!r}"

    if hasattr(tp, "geometry_fusion"):
        n_expected_gf = max(len(tp.macros) - 1, 0)
        if len(tp.geometry_fusion) < n_expected_gf:
            return False, f"geometry_fusion has {len(tp.geometry_fusion)} layers, need {n_expected_gf}"
        for gf_idx, gf in enumerate(tp.geometry_fusion):
            if (
                len(gf) != 3
                or not isinstance(gf[0], torch.nn.Linear)
                or not isinstance(gf[1], torch.nn.SiLU)
                or not isinstance(gf[2], torch.nn.Linear)
            ):
                return False, f"geometry_fusion[{gf_idx}] is not Linear->SiLU->Linear"
            if gf[0].in_features != 2 * De or (gf[0].out_features % 4) != 0 or gf[2].out_features != De:
                return False, (
                    f"geometry_fusion[{gf_idx}] dims mismatch: "
                    f"in={gf[0].in_features} (expected {2*De}), "
                    f"hid={gf[0].out_features}, out={gf[2].out_features} (expected {De})"
                )
    return True, "ok"


def _can_skip_unread_edges(regressor: Optional[torch.nn.Module], tp: torch.nn.Module) -> bool:
    if regressor is not None and hasattr(regressor, "heads"):
        for head in regressor.heads.values():
            if getattr(head, "uses_graph_features", False):
                return False
    sig = getattr(tp, "signature", {})
    if sig.get("final_edge_readout", True):
        return False
    if tp.edge_out.weight.requires_grad:
        return False
    if not tp.kinds or not tp.kinds[-1].endswith("F"):
        return False
    return True


def _build_static_cache(tp: torch.nn.Module, skip_unread_edges: bool) -> Dict[str, Any]:
    """Pre-extract metadata & pre-split static weights with live module ownership."""
    blocks_meta = []
    n_blocks = len(tp.macros)
    edge_width = int(tp.edge_width)
    for i, (kinds, ops) in enumerate(zip(tp.kinds, tp.macros)):
        is_last_block = (i == n_blocks - 1) and skip_unread_edges
        ops_meta = []
        for k_idx, (kind, op) in enumerate(zip(kinds, ops)):
            trailing_only_f = all(k == "F" for k in kinds[k_idx + 1 :])
            if kind in "SD":
                attn = op.attention
                H = int(attn.num_heads)
                Dh = int(attn.head_dim)
                use_1q = is_last_block and trailing_only_f
                De_a = H * Dh
                if use_1q:
                    pw_in = (
                        presplit_weight(
                            attn.input_linear.weight[:De_a],
                            src=attn.input_linear.weight,
                            slice_bounds=(0, 0, De_a),
                            owner=(attn.input_linear, "weight"),
                        ),
                        presplit_weight(
                            attn.input_linear.weight[De_a:],
                            src=attn.input_linear.weight,
                            slice_bounds=(0, De_a, 3 * De_a),
                            owner=(attn.input_linear, "weight"),
                        ),
                    )
                else:
                    pw_in = presplit_weight(
                        attn.input_linear.weight,
                        owner=(attn.input_linear, "weight"),
                    )
                ops_meta.append(
                    dict(
                        kind=kind,
                        op=op,
                        use_1q=use_1q,
                        H=H,
                        Dh=Dh,
                        inv_sqrt_dh=1.0 / math.sqrt(Dh),
                        temperature=_CachedScalar.from_attr(attn, "temperature"),
                        attn_eps=_CachedScalar.from_attr(attn, "epsilon"),
                        op_scale=_CachedScalar.from_attr(op, "scale"),
                        pw_c=presplit_weight(op.contraction.weight, owner=(op.contraction, "weight")),
                        pw_ex=presplit_weight(op.expansion.weight, owner=(op.expansion, "weight")),
                        pw_in=pw_in,
                        pw_out=presplit_weight(attn.output_linear.weight, owner=(attn.output_linear, "weight")),
                    )
                )
            elif kind == "F":
                skip_edge = is_last_block and trailing_only_f
                ops_meta.append(
                    dict(
                        kind=kind,
                        op=op,
                        skip_edge=skip_edge,
                        node_std_swiglu=bool(op.node.standard_swiglu),
                        edge_std_swiglu=bool(op.edge.standard_swiglu),
                        node_scale=_CachedScalar.from_attr(op, "node_scale"),
                        edge_scale=_CachedScalar.from_attr(op, "edge_scale"),
                        pw_n_in=presplit_weight(op.node.w_in.weight, owner=(op.node.w_in, "weight")),
                        pw_n_out=presplit_weight(op.node.w_out.weight, owner=(op.node.w_out, "weight")),
                        pw_e_in=None if skip_edge else presplit_weight(op.edge.w_in.weight, owner=(op.edge.w_in, "weight")),
                        pw_e_out=None if skip_edge else presplit_weight(op.edge.w_out.weight, owner=(op.edge.w_out, "weight")),
                    )
                )
            else:  # 'R'
                ops_meta.append(
                    dict(
                        kind=kind,
                        op=op,
                        pw_r1=presplit_weight(op.mlp[0].weight, owner=(op.mlp[0], "weight")),
                        pw_r2=presplit_weight(op.mlp[2].weight, owner=(op.mlp[2], "weight")),
                    )
                )
        gf = tp.geometry_fusion[i - 1] if i > 0 else None
        if gf is not None:
            # Always split at tp.edge_width (not gf[0].weight.shape[0]!)
            De_g = edge_width
            pw_g1 = (
                presplit_weight(
                    gf[0].weight[:, :De_g],
                    src=gf[0].weight,
                    slice_bounds=(1, 0, De_g),
                    owner=(gf[0], "weight"),
                ),
                presplit_weight(
                    gf[0].weight[:, De_g:],
                    src=gf[0].weight,
                    slice_bounds=(1, De_g, 2 * De_g),
                    owner=(gf[0], "weight"),
                ),
            )
            pw_g2 = presplit_weight(gf[2].weight, owner=(gf[2], "weight"))
        else:
            pw_g1 = pw_g2 = None
        blocks_meta.append(
            dict(
                kinds=kinds,
                is_last_block=is_last_block,
                ends_with_r=kinds.endswith("R"),
                ops_meta=ops_meta,
                geom=gf,
                pw_g1=pw_g1,
                pw_g2=pw_g2,
            )
        )
    all_kinds = "".join(tp.kinds)
    return dict(
        need_d=("D" in tp.sequence),
        need_rev=("R" in all_kinds),
        skip_unread_edges=skip_unread_edges,
        edge_out_dim=int(tp.edge_out.out_features),
        blocks_meta=blocks_meta,
    )


def _fast_fp32_forward(
    self,
    nodes: torch.Tensor,
    edges: torch.Tensor,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    cutoff: torch.Tensor,
    n_node: torch.Tensor,
    unit_shifts: torch.Tensor,
    *,
    layerwise_edges=None,
):
    orig_fwd = getattr(self, _ORIG_FWD_ATTR)
    with _no_autocast():
        if (
            layerwise_edges is not None
            or self.training
            or not nodes.is_cuda
            or nodes.dtype != torch.float32
            or edges.dtype != torch.float32
            or cutoff.dtype != torch.float32
            or nodes.ndim != 2
            or edges.ndim != 2
            or cutoff.ndim != 1
            or nodes.shape[0] == 0
            or cutoff.shape[0] != edges.shape[0]
            or any(
                (p.requires_grad or p.dtype != torch.float32 or p.device != nodes.device)
                for p in self.parameters()
            )
        ):
            return orig_fwd(
                nodes, edges, senders, receivers, cutoff, n_node, unit_shifts,
                layerwise_edges=layerwise_edges,
            )

        _assert_strict_fp32()
        record_sdk_hit("eval_fp32")
        cache = getattr(self, _CACHE_ATTR)
        N = int(nodes.shape[0])
        E = int(edges.shape[0])

        s_csr, d_csr, rev_info = build_csr_and_reverse(
            senders, receivers, unit_shifts, N,
            need_d=cache["need_d"], need_rev=cache["need_rev"], n_node=n_node,
        )
        if rev_info is not None:
            self.last_missing_reverse = rev_info.missing_count

        layouts = {"S": s_csr}
        if d_csr is not None:
            layouts["D"] = d_csr

        z = self.node_in(nodes)
        initial = self.edge_in(edges)
        messages = initial

        for blk in cache["blocks_meta"]:
            baseline = messages
            gf = blk["geom"]
            if gf is not None:
                e = _EvalGeomMacroFn.apply(
                    initial, messages,
                    blk["pw_g1"], gf[0].bias, blk["pw_g2"], gf[2].bias,
                )
            else:
                e = messages

            for om in blk["ops_meta"]:
                kind = om["kind"]
                op = om["op"]
                if kind in "SD":
                    csr = layouts[kind]
                    attn = op.attention
                    attn_scale = om["inv_sqrt_dh"] / om["temperature"].get()
                    attn_eps = om["attn_eps"].get()
                    op_scale = om["op_scale"].get()
                    if om["use_1q"]:
                        z = _EvalAttn1QMacroFn.apply(
                            z, e, cutoff, csr,
                            om["pw_c"], op.contraction.bias,
                            om["pw_ex"], op.expansion.bias,
                            op.norm.weight, _norm_eps(op.norm),
                            om["pw_in"], attn.input_linear.bias,
                            om["pw_out"], attn.output_linear.bias,
                            om["H"], om["Dh"], attn_scale, attn_eps,
                            op_scale,
                        )
                    else:
                        z, e = _EvalAttnMacroFn.apply(
                            z, e, cutoff, csr,
                            om["pw_c"], op.contraction.bias,
                            om["pw_ex"], op.expansion.bias,
                            op.norm.weight, _norm_eps(op.norm),
                            om["pw_in"], attn.input_linear.bias,
                            om["pw_out"], attn.output_linear.bias,
                            om["H"], om["Dh"], attn_scale, attn_eps,
                            op_scale,
                        )
                elif kind == "F":
                    z = _EvalFFNMacroFn.apply(
                        z, op.node_norm.weight, _norm_eps(op.node_norm),
                        om["pw_n_in"], op.node.w_in.bias,
                        om["pw_n_out"], op.node.w_out.bias,
                        om["node_std_swiglu"], om["node_scale"].get(),
                    )
                    if not om["skip_edge"]:
                        e = _EvalFFNMacroFn.apply(
                            e, op.edge_norm.weight, _norm_eps(op.edge_norm),
                            om["pw_e_in"], op.edge.w_in.bias,
                            om["pw_e_out"], op.edge.w_out.bias,
                            om["edge_std_swiglu"], om["edge_scale"].get(),
                        )
                else:  # 'R'
                    e = _EvalReverseMacroFn.apply(
                        baseline, e, cutoff, rev_info,
                        op.norm.weight, op.norm.bias, float(op.norm.eps),
                        om["pw_r1"], op.mlp[0].bias,
                        om["pw_r2"], op.mlp[2].bias,
                    )
                    baseline = e

            if not blk["is_last_block"]:
                messages = e if blk["ends_with_r"] else torch.where((cutoff > 0)[:, None], e, 0.0)

        z_out = self.node_out(z)
        if cache["skip_unread_edges"]:
            e_out = edges.new_zeros((E, cache["edge_out_dim"]))
        else:
            e_out = self.edge_out(messages)
        return z_out, e_out


def enable_fast_fp32_inference(
    model: Any,
    *,
    skip_unread_edges: Optional[bool] = None,
    strict: bool = True,
) -> bool:
    """Attach the strict-FP32 Unpadded CSR + Fused Fwd+B1 fast path reversibly to `model`.

    Installation is atomic: eligibility checks and static cache construction complete
    BEFORE `tp.forward` or `_PATCH_FLAG` is mutated.
    """
    regressor, tp = _resolve_model_and_processor(model)
    if tp is None:
        if strict:
            raise ValueError("Could not locate LocalRecipeProcessor on model")
        return False

    ok, reason = _check_processor_eligible(tp)
    if not ok:
        if strict:
            raise ValueError(f"Model ineligible for fast FP32 inference: {reason}")
        return False

    # P1-5: On CPU-only calculators, do NOT fail loading the CUDA .so before the CPU fallback is reachable.
    if not any(p.is_cuda for p in tp.parameters()):
        if strict:
            return False
        return False

    _assert_strict_fp32()
    load_ops()

    if skip_unread_edges is None:
        skip_unread_edges = _can_skip_unread_edges(regressor, tp)
    skip_flag = bool(skip_unread_edges)

    already_enabled = bool(getattr(tp, _PATCH_FLAG, False))
    existing_cache = getattr(tp, _CACHE_ATTR, None) if already_enabled else None
    if already_enabled and existing_cache is not None and existing_cache.get("skip_unread_edges") == skip_flag:
        return True

    # Build cache BEFORE mutating tp.forward / _PATCH_FLAG (atomic install!)
    new_cache = _build_static_cache(tp, skip_flag)
    setattr(tp, _CACHE_ATTR, new_cache)
    if not already_enabled:
        had_inst_fwd = "forward" in tp.__dict__
        setattr(tp, _ORIG_FWD_HAD_INST_ATTR, had_inst_fwd)
        setattr(tp, _ORIG_FWD_ATTR, tp.__dict__["forward"] if had_inst_fwd else tp.forward)
        tp.forward = types.MethodType(_fast_fp32_forward, tp)
        setattr(tp, _PATCH_FLAG, True)
    return True


def apply_fast_fp32_model_hook(calc: Any) -> Any:
    """Calculator-returning model_hook adapter for (`kappa_batched`) & (`wbm_fast`).

    `enable_fast_fp32_inference` returns `bool`, whereas multi-process evaluation runners
    treat any non-None hook return value as a replacement calculator object.
    On CPU-only calculators (P1-5), leaves stock CPU execution intact without loading the CUDA `.so`.
    """
    _, tp = _resolve_model_and_processor(calc)
    if tp is not None and not any(p.is_cuda for p in tp.parameters()):
        return calc
    enable_fast_fp32_inference(calc, strict=True)
    return calc


def disable_fast_fp32_inference(model: Any) -> bool:
    """Reversibly detach the fast FP32 inference path without shadowing class-level hooks."""
    _, tp = _resolve_model_and_processor(model)
    if tp is None or not getattr(tp, _PATCH_FLAG, False):
        return False
    had_inst_fwd = bool(getattr(tp, _ORIG_FWD_HAD_INST_ATTR, False))
    if had_inst_fwd:
        tp.forward = getattr(tp, _ORIG_FWD_ATTR)
    elif "forward" in tp.__dict__:
        del tp.__dict__["forward"]
    for attr in (_PATCH_FLAG, _ORIG_FWD_ATTR, _ORIG_FWD_HAD_INST_ATTR, _CACHE_ATTR):
        if hasattr(tp, attr):
            delattr(tp, attr)
    return True


def is_fast_fp32_enabled(model: Any) -> bool:
    _, tp = _resolve_model_and_processor(model)
    return bool(tp is not None and getattr(tp, _PATCH_FLAG, False))


@contextmanager
def fast_fp32_inference(model: Any, *, skip_unread_edges: Optional[bool] = None, strict: bool = True):
    _, tp = _resolve_model_and_processor(model)
    was_enabled = bool(tp is not None and getattr(tp, _PATCH_FLAG, False))
    prev_cache = getattr(tp, _CACHE_ATTR, None) if was_enabled else None
    enable_fast_fp32_inference(model, skip_unread_edges=skip_unread_edges, strict=strict)
    try:
        with _no_autocast():
            yield model
    finally:
        if not was_enabled:
            disable_fast_fp32_inference(model)
        elif tp is not None and prev_cache is not None:
            setattr(tp, _CACHE_ATTR, prev_cache)


def _validate_efs_tuple(
    label: str,
    n_atoms: int,
    e: Any,
    f: Any,
    s: Any,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Validate positive atom count, exact E/F/S shapes, and finiteness BEFORE comparison."""
    if n_atoms <= 0:
        raise ValueError(f"{label}: structure must have positive atom count, got {n_atoms}")
    e_arr = np.asarray(e, dtype=np.float64)
    if e_arr.ndim != 0 and e_arr.size != 1:
        raise ValueError(f"{label}: energy must be scalar, got shape {e_arr.shape}")
    e_val = float(e_arr.reshape(()))
    f_arr = np.asarray(f, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if f_arr.shape != (n_atoms, 3):
        raise ValueError(f"{label}: forces must have shape ({n_atoms}, 3), got {f_arr.shape}")
    if s_arr.shape != (6,):
        raise ValueError(f"{label}: stress must have shape (6,), got {s_arr.shape}")
    if not np.isfinite(e_val):
        raise ValueError(f"{label}: non-finite energy ({e_val})")
    if not np.all(np.isfinite(f_arr)):
        raise ValueError(f"{label}: non-finite forces detected")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError(f"{label}: non-finite stress detected")
    return e_val, f_arr, s_arr


def _eval_single_structure(calc_or_model: Any, atoms: Any) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate (energy [eV], forces [N, 3] eV/A, stress [6] eV/A^3) on one ASE Atoms object."""
    if hasattr(calc_or_model, "calculate") and not isinstance(calc_or_model, torch.nn.Module):
        a = atoms.copy()
        a.calc = calc_or_model
        e_raw = a.get_potential_energy()
        f_raw = np.asarray(a.get_forces(), dtype=np.float64)
        s_raw = np.asarray(a.get_stress(voigt=True), dtype=np.float64)
        return _validate_efs_tuple("ase_calc", len(atoms), e_raw, f_raw, s_raw)

    from orb_models.forcefield import atomic_system
    model = calc_or_model
    device = next(model.parameters()).device
    g = atomic_system.ase_atoms_to_atom_graphs(atoms, model.system_config, device=device)
    out = model.predict(g)
    e_t = out[model.energy_name].detach().cpu()
    if tuple(e_t.shape) not in ((), (1,)):
        raise ValueError(f"Expected scalar energy tensor of shape () or (1,), got {tuple(e_t.shape)}")
    e_val = float(e_t.reshape(()).item())
    f_arr = out[model.grad_forces_name].detach().cpu().numpy().astype(np.float64)
    s_t = out[model.grad_stress_name].detach().cpu()
    if tuple(s_t.shape) not in ((6,), (1, 6)):
        raise ValueError(f"Expected stress tensor of shape (6,) or (1, 6), got {tuple(s_t.shape)}")
    s_arr = s_t.reshape(6).numpy().astype(np.float64)
    return _validate_efs_tuple("model.predict", len(atoms), e_val, f_arr, s_arr)


def verify_efs_parity(
    calc_ref: Any,
    calc_fast: Any,
    atoms_list: Iterable[Any],
    *,
    e_tol: float = 2e-4,
    f_tol: float = 2e-4,
    s_tol: float = 2e-5,
) -> Dict[str, Any]:
    """Verify strict EFS parity against official qualification tolerances.

    Official tolerances: |dE/atom| < 2e-4 eV/atom, |dF| < 2e-4 eV/A, |dS| < 2e-5 eV/A^3.
    Raises ValueError on empty atoms_list, empty structures, malformed shapes, or ANY
    non-finite (NaN/Inf) reference or candidate E/F/S prediction.
    """
    atoms_seq = list(atoms_list)
    if len(atoms_seq) == 0:
        raise ValueError("atoms_list must be non-empty")

    max_de_per_atom = 0.0
    max_df = 0.0
    max_ds = 0.0
    per_structure: List[Dict[str, float]] = []

    for idx, atoms in enumerate(atoms_seq):
        n_at = len(atoms)
        if n_at <= 0:
            raise ValueError(f"Structure {idx} has non-positive atom count {n_at}")
        e_r, f_r, s_r = _validate_efs_tuple(
            f"ref[{idx}]", n_at, *_eval_single_structure(calc_ref, atoms)
        )
        e_f, f_f, s_f = _validate_efs_tuple(
            f"fast[{idx}]", n_at, *_eval_single_structure(calc_fast, atoms)
        )
        de = abs(e_f - e_r) / n_at
        df = float(np.max(np.abs(f_f - f_r)))
        ds = float(np.max(np.abs(s_f - s_r)))
        if not (math.isfinite(de) and math.isfinite(df) and math.isfinite(ds)):
            raise ValueError(f"Non-finite EFS delta at structure {idx}: de={de}, df={df}, ds={ds}")
        max_de_per_atom = max(max_de_per_atom, de)
        max_df = max(max_df, df)
        max_ds = max(max_ds, ds)
        per_structure.append(dict(n_atoms=n_at, dE_per_atom=de, dF=df, dS=ds))

    passed = (
        math.isfinite(max_de_per_atom)
        and math.isfinite(max_df)
        and math.isfinite(max_ds)
        and (max_de_per_atom < e_tol)
        and (max_df < f_tol)
        and (max_ds < s_tol)
    )
    return dict(
        passed=passed,
        max_abs_dE_per_atom=max_de_per_atom,
        max_abs_dF=max_df,
        max_abs_dS=max_ds,
        tolerances=dict(e_tol=e_tol, f_tol=f_tol, s_tol=s_tol),
        n_structures=len(per_structure),
        per_structure=per_structure,
    )
