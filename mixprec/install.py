"""Install the per-call-site GEMM & SM120 mixed-precision policy on FieldSense E113.

Usage:

    from mixprec.install import install, set_policy, uninstall
    install("c", policy)   # or "nc"

Zero-intrusion dispatch: every rebound site consults the active policy per call;
unregistered modules (e.g., EMA copies) and strict-FP32 policies fall back cleanly
to the original PyTorch path. ``uninstall()`` idempotently restores every
monkey-patch, precision flag, environment variable, and listener.
"""
from __future__ import annotations

import atexit
from collections import Counter
from functools import wraps
import math
import os
import sys
import types
import weakref

import torch
import torch.nn.functional as F

from . import policy as P
from .mp_linear import Spec, policy_linear, raw_mm

COUNTS: Counter = Counter()
_EDGE_FFN_FALLBACKS: Counter = Counter()
_ATTN_FALLBACKS: Counter = Counter()
_REV_FALLBACKS: Counter = Counter()
_GEO_FALLBACKS: Counter = Counter()
_C_EDGE_FFN_FALLBACKS: Counter = Counter()
_C_REV_FALLBACKS: Counter = Counter()
_C_ATTN_FALLBACKS: Counter = Counter()
_C_NODE_FFN_FALLBACKS: Counter = Counter()
_C_GEO_FALLBACKS: Counter = Counter()
_BF16_EDGE_FFN_FN = None
_BF16_ATTN_FNS: dict = {}
_BF16_REV_FN = None
_BF16_GEO_PREPARE_FN = None
_BF16_GEO_RUN_FN = None
_BF16_GEO_PLAN_CLS = None
_BF16_GEO_CLEAR_FN = None
_C_EDGE_FFN_FN = None
_C_EDGE_FFN_PRECISE_FN = None
_C_EDGE_FFN_TF32DG_FN = None
_C_EDGE_FFN_PROJ_TF32DG_FN = None
_C_EDGE_FFN_PROJ_BF16_FN = None
_C_EDGE_FFN_PROJ_BF16_UP_FN = None
_C_REV_FN = None
_C_REV_PRECISE_FN = None
_C_REV_TF32DG_FN = None
_C_REV_FUSED_LN_FN = None
_C_ATTN_FN = None
_C_ATTN_PRECISE_FN = None
_C_ATTN_PRECISE_TF32DG_FN = None
_C_ATTN_CENTERED_FNS = {}
_C_ATTN_TF32C_FNS = {}
_C_NODE_FFN_FN = None
_C_GEO_PREPARE_FN = None
_C_GEO_RUN_FN = None
_C_GEO_PLAN_CLS = None
_STATE = {"phase": None, "sites": [], "tf32": False, "other_installed": False, "native": False,
          "native_reporting": False, "bf16_edge_ffn_loaded": False, "bf16_attn_loaded": False,
          "bf16_rev_loaded": False, "bf16_geo_loaded": False, "geo_impl_active": None,
          "c_bf16_b2_loaded": False, "c_b2_precise_loaded": False, "c_rev_fusion_loaded": False, "c_rmsnorm_proj_loaded": False,
          "c_bf16_attn_loaded": False,
          "c_bf16c_attn_loaded": False, "c_sm120_attn_proj_loaded": False, "c_sm120_attn_fwd_b1_loaded": False,
          "c_geo_node_b2_loaded": False,
          "c_sm120_swiglu_loaded": False, "c_sm120_silu_loaded": False, "c_sm120_attn_b2_loaded": False, "c_sm120_sm_sched_mode": "none", "c_sm120_act_quant_loaded": False, "c_sm120_wgrad_fp8_loaded": False, "c_sm120_recompute_loaded": False,
          "sync_elim_installed": False, "cuda_graph_installed": False}
_INSTALL_UNWINDS: list = []
_TF32_UNWINDS: list = []
_INSTALLED_LISTENERS: list = []
_INSTALLED_PRE_LISTENERS: list = []
_SAVED_PRECISION_FLAGS: tuple | None = None
_ATEXIT_REGISTERED = False


def set_policy(policy=None):
    """Switch the active policy at runtime (Policy | .toml path | dict | mode string | None=fp32)."""
    old_pol = P.current()
    try:
        old = P.set_policy(policy)
    except Exception:
        P._STATE["policy"] = old_pol
        try:
            _apply_c_sm120_wgrad(old_pol)
        except Exception:
            pass
        raise
    if _STATE["tf32"] is False and "tf32" in P.current().modes():
        P.set_policy(old)
        raise RuntimeError("tf32 policy activated but the TF32 contract was not prepared at install "
                           "(set MIXPREC_ALLOW_TF32=1 and drop NVIDIA_TF32_OVERRIDE for probe use)")
    return old


CAPTURE: dict | None = None  # site -> (x, w): first real operand pair seen (probe TF32 rounding check)


def _lin(x, w, b, spec, site):
    COUNTS[site] += 1
    if CAPTURE is not None and site not in CAPTURE and x.ndim == 2 and x.shape[0] >= 256:
        CAPTURE[site] = (x.detach()[:16384].clone(), w.detach().clone())
    return policy_linear(x, w, b, spec, site)


# ------------------------------------------------------------------------------------ C phase


def _preflight_install_c_imports():
    import importlib

    mod = importlib.import_module("orb_models.forcefield.local_recipe_processor")
    for attr in ("LocalAttention", "LocalRecipeProcessor", "PointwiseFFN", "ReverseFusion"):
        getattr(mod, attr)


def _install_c(*, _unwind_out: list | None = None):
    _preflight_install_c_imports()
    from . import csr_runtime as _CSR

    return _CSR.install_stock_c(sys.modules[__name__], _unwind_out=_unwind_out)


# ----------------------------------------------------------------------------------- NC phase
def _install_nc(*, _unwind_out: list | None = None):
    from . import csr_runtime as _CSR

    return _CSR.install_stock_nc(sys.modules[__name__], _unwind_out=_unwind_out)






# ---------------------------------------------------------------- NC edge_ffn_impl (bf16_fused_gate)
def _apply_edge_ffn_impl(policy):
    global _BF16_EDGE_FFN_FN
    impl = getattr(policy, "edge_ffn_impl", None)
    if impl is None:
        return
    if P.phase() == "c":
        raise ValueError(
            f"mixprec: edge_ffn_impl={impl!r} is NC-only (once-differentiable) and cannot be used in C phase"
        )
    if impl == "bf16_fused_gate":
        from kernels.bf16_resident.edge_ffn import edge_ffn_bf16_fused_gate, load_bf16_resident_library

        load_bf16_resident_library()
        _BF16_EDGE_FFN_FN = edge_ffn_bf16_fused_gate
        _STATE["bf16_edge_ffn_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown edge_ffn_impl={impl!r}")


def _apply_attn_impl(policy):
    impl = getattr(policy, "attn_impl", None)
    if impl is None:
        return
    if P.phase() == "c":
        raise ValueError(
            f"mixprec: attn_impl={impl!r} is NC-only (once-differentiable) and cannot be used in C phase"
        )
    if impl in ("bf16_full", "bf16_proj"):
        from kernels.bf16_attention.nc_attn_block import (
            load_bf16_attention_library,
            nc_attention_bf16_full,
            nc_attention_bf16_proj,
        )

        load_bf16_attention_library()
        _BF16_ATTN_FNS["bf16_full"] = nc_attention_bf16_full
        _BF16_ATTN_FNS["bf16_proj"] = nc_attention_bf16_proj
        _STATE["bf16_attn_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown attn_impl={impl!r}")


def _apply_rev_impl(policy):
    global _BF16_REV_FN
    impl = getattr(policy, "rev_impl", None)
    if impl is None:
        return
    if P.phase() == "c":
        raise ValueError(
            f"mixprec: rev_impl={impl!r} is NC-only (once-differentiable) and cannot be used in C phase"
        )
    if impl == "bf16":
        from kernels.bf16_rev_geo.rev_geo_blocks import load_bf16_rev_geo_library, rev_bf16_fused

        load_bf16_rev_geo_library()
        _BF16_REV_FN = rev_bf16_fused
        _STATE["bf16_rev_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown rev_impl={impl!r}")


def _apply_geo_impl(policy):
    global _BF16_GEO_PREPARE_FN, _BF16_GEO_RUN_FN, _BF16_GEO_PLAN_CLS, _BF16_GEO_CLEAR_FN
    impl = getattr(policy, "geo_impl", None)
    prev_impl = _STATE.get("geo_impl_active")
    if impl is None:
        if prev_impl is not None and _BF16_GEO_CLEAR_FN is not None:
            _BF16_GEO_CLEAR_FN()
        _STATE["geo_impl_active"] = None
        return
    if P.phase() == "c":
        raise ValueError(
            f"mixprec: geo_impl={impl!r} is NC-only (once-differentiable) and cannot be used in C phase"
        )
    if impl in P.VALID_GEO_IMPLS:
        from kernels.bf16_rev_geo.rev_geo_blocks import (
            BF16GeoPlan,
            clear_geo_static_buffers,
            load_bf16_rev_geo_library,
            prepare_geo_bf16,
            run_geo_bf16_block,
        )

        load_bf16_rev_geo_library()
        if prev_impl is not None and prev_impl != impl:
            clear_geo_static_buffers()
        _BF16_GEO_PREPARE_FN = prepare_geo_bf16
        _BF16_GEO_RUN_FN = run_geo_bf16_block
        _BF16_GEO_PLAN_CLS = BF16GeoPlan
        _BF16_GEO_CLEAR_FN = clear_geo_static_buffers
        _STATE["bf16_geo_loaded"] = True
        _STATE["geo_impl_active"] = impl
    else:
        raise ValueError(f"mixprec: unknown geo_impl={impl!r}")


def _bf16_geo_extract_weights(processor, initial):
    if not (
        processor.training
        and torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    if getattr(processor, "recipe", None) != "pet" or getattr(processor, "num_gnn_blocks", None) != 16:
        return None
    if not (
        type(initial) is torch.Tensor
        and initial.is_cuda
        and initial.dtype == torch.float32
        and initial.ndim == 2
        and initial.shape[1] == 256
    ):
        return None
    geom = getattr(processor, "geometry_fusion", None)
    if geom is None or len(geom) != 15:
        return None
    dev = initial.device
    w0_list = []
    b0_list = []
    for unit in geom:
        if type(unit) is not torch.nn.Sequential or len(unit) != 3:
            return None
        first, act, second = unit
        if (
            type(first) is not torch.nn.Linear
            or type(act) is not torch.nn.SiLU
            or act.inplace
            or type(second) is not torch.nn.Linear
        ):
            return None
        w0, b0 = first.weight, first.bias
        w1, b1 = second.weight, second.bias
        if b0 is None or b1 is None:
            return None
        if not (
            w0.shape == (256, 512)
            and b0.shape == (256,)
            and w1.shape == (256, 256)
            and b1.shape == (256,)
        ):
            return None
        if not (
            w0.device == dev
            and b0.device == dev
            and w1.device == dev
            and b1.device == dev
        ):
            return None
        if not (
            w0.dtype == torch.float32
            and b0.dtype == torch.float32
            and w1.dtype == torch.float32
            and b1.dtype == torch.float32
        ):
            return None
        if not w0.requires_grad:
            return None
        if P.group_of(w0) != "geo_mlp0" or P.group_of(w1) != "geo_mlp1":
            return None
        w0_list.append(w0)
        b0_list.append(b0)
    return w0_list, b0_list




def _bf16_rev_eligible(module, baseline, edges, reverse, valid, cutoff, live_pair_plan, prepare_live_pairs) -> bool:
    if cutoff is None:
        return False
    if not (module.training and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")):
        return False
    norm = getattr(module, "norm", None)
    if type(norm) is not torch.nn.LayerNorm or tuple(norm.normalized_shape) != (512,) or not norm.elementwise_affine:
        return False
    ln_w, ln_b = norm.weight, norm.bias
    if ln_w is None or ln_b is None:
        return False
    mlp = getattr(module, "mlp", None)
    if not (isinstance(mlp, torch.nn.Sequential) and len(mlp) == 3):
        return False
    first, act, final = mlp
    if (type(first) is not torch.nn.Linear or type(act) is not torch.nn.SiLU or act.inplace
            or type(final) is not torch.nn.Linear):
        return False
    w0, b0 = first.weight, first.bias
    w2, b2 = final.weight, final.bias
    if w0 is None or b0 is None or w2 is None or b2 is None:
        return False
    if not (type(edges) is torch.Tensor and type(baseline) is torch.Tensor and type(cutoff) is torch.Tensor):
        return False
    if not (edges.is_cuda and baseline.is_cuda and cutoff.is_cuda):
        return False
    if not (edges.dtype == torch.float32 and baseline.dtype == torch.float32 and cutoff.dtype == torch.float32):
        return False
    if not (edges.ndim == 2 and edges.shape[1] == 256 and baseline.shape == edges.shape
            and cutoff.ndim == 1 and cutoff.shape[0] == edges.shape[0]):
        return False
    dev = edges.device
    if not (baseline.device == dev and cutoff.device == dev
            and ln_w.device == dev and ln_b.device == dev
            and w0.device == dev and b0.device == dev
            and w2.device == dev and b2.device == dev):
        return False
    if not (ln_w.dtype == torch.float32 and ln_b.dtype == torch.float32
            and w0.dtype == torch.float32 and b0.dtype == torch.float32
            and w2.dtype == torch.float32 and b2.dtype == torch.float32):
        return False
    if not (ln_w.shape == (512,) and ln_b.shape == (512,)
            and w0.shape == (512, 512) and b0.shape == (512,)
            and w2.shape == (256, 512) and b2.shape == (256,)):
        return False
    plan = live_pair_plan(reverse, valid, prepare_live_pairs)
    if plan is None:
        return False
    return (plan.reverse.device == dev and plan.valid.device == dev
            and plan.reverse.shape == (edges.shape[0],) and plan.valid.shape == (edges.shape[0],))




def _bf16_edge_ffn_eligible(module, edges) -> bool:
    edge = getattr(module, "edge", None)
    norm = getattr(module, "edge_norm", None)
    if edge is None or norm is None:
        return False
    if not (getattr(edge, "is_swiglu", False) and not getattr(edge, "standard_swiglu", True)):
        return False
    w_in = getattr(edge, "w_in", None)
    w_out = getattr(edge, "w_out", None)
    if w_in is None or w_out is None:
        return False
    w1, b1 = w_in.weight, w_in.bias
    w2, b2 = w_out.weight, w_out.bias
    gamma = getattr(norm, "weight", None)
    if w1 is None or b1 is None or w2 is None or b2 is None or gamma is None:
        return False
    # Only replace the registered training model's edge FFN (never an EMA copy or unknown module).
    if P.group_of(w1) != "edge_ffn_in":
        return False
    if not (module.training and norm.training and torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")):
        return False
    if type(norm) is not torch.nn.RMSNorm or tuple(norm.normalized_shape) != (256,):
        return False
    scale = getattr(module, "edge_scale", None)
    if isinstance(scale, torch.nn.Parameter) or (scale is not None and scale.requires_grad):
        return False
    if not (type(edges) is torch.Tensor and edges.is_cuda and edges.ndim == 2
            and edges.shape[1] == 256 and edges.dtype == torch.float32):
        return False
    dev = edges.device
    if not (gamma.device == dev and w1.device == dev and b1.device == dev
            and w2.device == dev and b2.device == dev):
        return False
    if not (gamma.dtype == torch.float32 and w1.dtype == torch.float32 and b1.dtype == torch.float32
            and w2.dtype == torch.float32 and b2.dtype == torch.float32):
        return False
    return (gamma.shape == (256,) and w1.shape == (1024, 256) and b1.shape == (1024,)
            and w2.shape == (256, 512) and b2.shape == (256,))




# ---------------------------------------------------------------- C c_edge_ffn_impl (bf16_b2)
def _propagate_geo_lineage(edges: torch.Tensor, out_e: torch.Tensor) -> None:
    """P0-4: Propagate 5-tuple _e113_geo_lineage across EdgeFFN/Attn only when grad_fn matches."""
    _lin = getattr(edges, "_e113_geo_lineage", None)
    if (
        _lin is not None
        and len(_lin) == 5
        and edges.requires_grad
        and edges.grad_fn is not None
        and edges.grad_fn is _lin[3]()
        and out_e.requires_grad
        and out_e.grad_fn is not None
    ):
        try:
            out_e._e113_geo_lineage = (_lin[0], _lin[1], _lin[2], weakref.ref(out_e.grad_fn), _lin[4])
        except TypeError:
            pass


def _resolve_geo_rev_bridge(edges: torch.Tensor, baseline: torch.Tensor):
    """P0-4: Resolve (dp_stash, block_idx) iff BOTH edges and baseline autograd histories match."""
    if (
        edges.requires_grad
        and edges.grad_fn is not None
        and baseline.requires_grad
        and not baseline.is_inference()
    ):
        _lin = getattr(edges, "_e113_geo_lineage", None)
        if _lin is not None and len(_lin) == 5 and edges.grad_fn is _lin[3]():
            _base_ref, _stash_ref, _bidx, _, _base_sig = _lin
            _st = _stash_ref()
            if _base_ref() is baseline and _st is not None:
                _exp_leaf, _exp_ver, (_gkind, _gval) = _base_sig
                _bgfn = baseline.grad_fn
                _gfn_ok = (
                    (_gkind == 0 and _bgfn is None)
                    or (_gkind == 1 and _bgfn is not None and _bgfn is _gval())
                    or (_gkind == 2 and _bgfn is _gval)
                )
                if (
                    _gfn_ok
                    and bool(baseline.is_leaf) == _exp_leaf
                    and int(baseline._version) == _exp_ver
                ):
                    return _st, _bidx
    return None, -1


def _apply_c_edge_ffn_impl(policy):
    global _C_EDGE_FFN_FN, _C_EDGE_FFN_PRECISE_FN, _C_EDGE_FFN_TF32DG_FN
    global _C_EDGE_FFN_PROJ_TF32DG_FN, _C_EDGE_FFN_PROJ_BF16_FN, _C_EDGE_FFN_PROJ_BF16_UP_FN
    impl = getattr(policy, "c_edge_ffn_impl", None)
    if impl is None:
        return
    if P.phase() == "nc":
        raise ValueError(
            f"mixprec: c_edge_ffn_impl={impl!r} is C-only (double-backward BF16-B2) "
            "and cannot be used in NC phase"
        )
    if impl == "bf16_b2":
        from kernels.c_bf16_b2.edge_ffn_c import edge_ffn_c_bf16_b2, load_c_bf16_b2_library

        load_c_bf16_b2_library()
        _C_EDGE_FFN_FN = edge_ffn_c_bf16_b2
        _STATE["c_bf16_b2_loaded"] = True
    elif impl in ("b2_precise", "b2_tf32dg_bf16wg", "b2_proj_tf32dg_bf16wg", "b2_proj_bf16_gemm", "b2_proj_bf16_up"):
        from kernels.c_b2_precise.edge_ffn_precise import (
            edge_ffn_c_b2_precise,
            edge_ffn_c_b2_proj_bf16_gemm,
            edge_ffn_c_b2_proj_bf16_up,
            edge_ffn_c_b2_proj_tf32dg_bf16wg,
            edge_ffn_c_b2_tf32dg_bf16wg,
            load_c_b2_precise_library,
        )

        load_c_b2_precise_library()
        _C_EDGE_FFN_PRECISE_FN = edge_ffn_c_b2_precise
        _C_EDGE_FFN_TF32DG_FN = edge_ffn_c_b2_tf32dg_bf16wg
        _C_EDGE_FFN_PROJ_TF32DG_FN = edge_ffn_c_b2_proj_tf32dg_bf16wg
        _C_EDGE_FFN_PROJ_BF16_FN = edge_ffn_c_b2_proj_bf16_gemm
        _C_EDGE_FFN_PROJ_BF16_UP_FN = edge_ffn_c_b2_proj_bf16_up
        _STATE["c_b2_precise_loaded"] = True
        if impl in ("b2_proj_tf32dg_bf16wg", "b2_proj_bf16_gemm", "b2_proj_bf16_up"):
            from kernels.c_rmsnorm_proj import load_rmsnorm_proj_library

            load_rmsnorm_proj_library()
            _STATE["c_rmsnorm_proj_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown c_edge_ffn_impl={impl!r}")


def _c_bf16_edge_ffn_eligible(module, edges) -> bool:
    norm = getattr(module, "edge_norm", None)
    branch = getattr(module, "edge", None)
    if norm is None or branch is None or not getattr(branch, "is_swiglu", False):
        return False
    if getattr(branch, "standard_swiglu", False):
        return False
    w_in = getattr(branch, "w_in", None)
    w_out = getattr(branch, "w_out", None)
    if type(w_in) is not torch.nn.Linear or type(w_out) is not torch.nn.Linear:
        return False
    w1, b1 = w_in.weight, w_in.bias
    w2, b2 = w_out.weight, w_out.bias
    gamma = getattr(norm, "weight", None)
    if w1 is None or b1 is None or w2 is None or b2 is None or gamma is None:
        return False
    if P.group_of(w1) != "edge_ffn_in" or P.group_of(w2) != "edge_ffn_out":
        return False
    if not (module.training and norm.training and torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")):
        return False
    if not (type(edges) is torch.Tensor and edges.is_cuda and edges.ndim == 2
            and edges.shape[0] > 0 and 64 <= edges.shape[1] <= 4096 and (edges.shape[1] % 16 == 0)
            and edges.dtype == torch.float32):
        return False
    d = int(edges.shape[1])
    if type(norm) is not torch.nn.RMSNorm or tuple(norm.normalized_shape) != (d,):
        return False
    import math
    _eps = float(norm.eps) if norm.eps is not None else float(torch.finfo(edges.dtype).eps)
    if not (math.isfinite(_eps) and _eps > 0.0):
        return False
    scale = getattr(module, "edge_scale", None)
    if isinstance(scale, torch.nn.Parameter) or (scale is not None and scale.requires_grad):
        return False
    dev = edges.device
    if not (gamma.device == dev and w1.device == dev and b1.device == dev
            and w2.device == dev and b2.device == dev):
        return False
    if not (gamma.dtype == torch.float32 and w1.dtype == torch.float32 and b1.dtype == torch.float32
            and w2.dtype == torch.float32 and b2.dtype == torch.float32):
        return False
    return (gamma.shape == (d,) and w1.shape == (4 * d, d) and b1.shape == (4 * d,)
            and w2.shape == (d, 2 * d) and b2.shape == (d,))





# ---------------------------------------------------------------- C c_rev_impl (bf16_b2)
def _apply_c_rev_impl(policy):
    global _C_REV_FN, _C_REV_PRECISE_FN, _C_REV_TF32DG_FN, _C_REV_FUSED_LN_FN
    impl = getattr(policy, "c_rev_impl", None)
    if impl is None:
        return
    if P.phase() == "nc":
        raise ValueError(
            f"mixprec: c_rev_impl={impl!r} is C-only (double-backward BF16-B2) "
            "and cannot be used in NC phase"
        )
    if impl == "bf16_b2":
        from kernels.c_bf16_b2.edge_ffn_c import load_c_bf16_b2_library
        from kernels.c_bf16_b2.rev_mlp_c import rev_mlp_c_bf16_b2

        load_c_bf16_b2_library()
        _C_REV_FN = rev_mlp_c_bf16_b2
        _STATE["c_bf16_b2_loaded"] = True
    elif impl in ("b2_precise", "b2_tf32dg_bf16wg"):
        from kernels.c_b2_precise.edge_ffn_precise import load_c_b2_precise_library
        from kernels.c_b2_precise.rev_mlp_precise import (
            rev_mlp_c_b2_precise,
            rev_mlp_c_b2_tf32dg_bf16wg,
        )

        load_c_b2_precise_library()
        _C_REV_PRECISE_FN = rev_mlp_c_b2_precise
        _C_REV_TF32DG_FN = rev_mlp_c_b2_tf32dg_bf16wg
        _STATE["c_b2_precise_loaded"] = True
    elif impl == "b2_fused_ln_tf32dg_bf16wg":
        from kernels.c_rev_fusion import (
            load_c_rev_fusion_library,
            rev_fusion_c_b2_fused_ln,
            rev_fusion_c_b2_fused_ln_raw,
        )

        load_c_rev_fusion_library()
        _C_REV_FUSED_LN_FN = rev_fusion_c_b2_fused_ln
        _STATE["c_rev_fused_ln_raw_fn"] = rev_fusion_c_b2_fused_ln_raw
        _STATE["c_rev_fusion_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown c_rev_impl={impl!r}")


def _c_bf16_rev_mlp_eligible(module, dev: torch.device, edge_dim: int | None = None) -> bool:
    if not (module.training and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")):
        return False
    mlp = getattr(module, "mlp", None)
    if not (type(mlp) is torch.nn.Sequential and len(mlp) == 3):
        return False
    first, act, final = mlp
    if (type(first) is not torch.nn.Linear or type(act) is not torch.nn.SiLU or act.inplace
            or type(final) is not torch.nn.Linear):
        return False
    w1, b1 = first.weight, first.bias
    w2, b2 = final.weight, final.bias
    if w1 is None or b1 is None or w2 is None or b2 is None:
        return False
    if P.group_of(w1) != "rev_mlp0" or P.group_of(w2) != "rev_mlp2":
        return False
    if not (w1.device == dev and b1.device == dev and w2.device == dev and b2.device == dev):
        return False
    if not (w1.dtype == torch.float32 and b1.dtype == torch.float32
            and w2.dtype == torch.float32 and b2.dtype == torch.float32):
        return False
    if w2.ndim != 2:
        return False
    d_e = int(w2.shape[0])
    if edge_dim is not None and d_e != int(edge_dim):
        return False
    if d_e < 64 or (d_e % 16 != 0):
        return False
    w_dim = 2 * d_e
    return (w1.shape == (w_dim, w_dim) and b1.shape == (w_dim,)
            and w2.shape == (d_e, w_dim) and b2.shape == (d_e,))


def _c_bf16_rev_norm_eligible(norm, dev: torch.device, width: int | None = None) -> bool:
    if type(norm) is not torch.nn.LayerNorm or len(norm.normalized_shape) != 1:
        return False
    w_dim = int(norm.normalized_shape[0])
    if width is not None and w_dim != int(width):
        return False
    if w_dim < 128 or (w_dim % 32 != 0):
        return False
    eps_v = float(getattr(norm, "eps", 0.0))
    if not (math.isfinite(eps_v) and eps_v > 0.0):
        return False
    return (
        norm.weight is not None
        and norm.bias is not None
        and norm.weight.device == dev
        and norm.bias.device == dev
        and norm.weight.dtype == torch.float32
        and norm.bias.dtype == torch.float32
        and norm.weight.shape == (w_dim,)
        and norm.bias.shape == (w_dim,)
    )


def _c_bf16_rev_eligible(module, normalized, residual, *, allow_multiscale: bool = False) -> bool:
    if not (type(normalized) is torch.Tensor and type(residual) is torch.Tensor):
        return False
    if not (normalized.is_cuda and residual.is_cuda):
        return False
    if not (normalized.dtype == torch.float32 and residual.dtype == torch.float32):
        return False
    if not (normalized.ndim == 2 and normalized.shape[0] > 0 and residual.ndim == 2):
        return False
    d_e = int(residual.shape[1])
    w_dim = int(normalized.shape[1])
    if allow_multiscale:
        if d_e < 64 or (d_e % 16 != 0) or w_dim != 2 * d_e:
            return False
    else:
        if d_e != 256 or w_dim != 512:
            return False
    if residual.shape != (normalized.shape[0], d_e):
        return False
    dev = normalized.device
    if residual.device != dev:
        return False
    return _c_bf16_rev_mlp_eligible(module, dev, edge_dim=d_e)





# ---------------------------------------------------------------- C c_attn_impl (bf16_b2)
def _reset_c_sm120_attn_subsystems() -> None:
    if _STATE.get("c_bf16c_attn_loaded") or _STATE.get("c_sm120_attn_proj_loaded") or _STATE.get("c_sm120_attn_fwd_b1_loaded"):
        from kernels.c_bf16c_attn.attn_bf16c import (
            set_c_sm120_attn_fwd_b1,
            set_c_sm120_attn_proj,
            set_c_sm120_attn_recompute_dp,
        )
        set_c_sm120_attn_proj(False)
        set_c_sm120_attn_fwd_b1(False)
        set_c_sm120_attn_recompute_dp(False)
    if _STATE.get("c_sm120_attn_b2_loaded"):
        from kernels.c_sm120_attn_b2 import set_c_sm120_attn_b2_enabled
        set_c_sm120_attn_b2_enabled(False)
    if _STATE.get("c_sm120_sm_sched_mode", "none") != "none":
        from kernels.c_sm120_sm_sched import set_c_sm120_sm_sched_mode
        set_c_sm120_sm_sched_mode("none", primary_sms=64, scope="attn", defer_b1_stash=False)
        _STATE["c_sm120_sm_sched_mode"] = "none"
        _STATE["c_sm120_sm_sched_scope"] = "attn"
        _STATE["c_sm120_sm_sched_primary_sms"] = 64
        _STATE["c_sm120_sm_sched_defer_b1"] = False


def _apply_c_attn_impl(policy):
    global _C_ATTN_FN, _C_ATTN_PRECISE_FN, _C_ATTN_PRECISE_TF32DG_FN
    impl = getattr(policy, "c_attn_impl", None)
    if impl is None:
        _reset_c_sm120_attn_subsystems()
        return
    if P.phase() == "nc":
        raise ValueError(
            f"mixprec: c_attn_impl={impl!r} is C-only (double-backward BF16-B2) "
            "and cannot be used in NC phase"
        )
    if not impl.startswith("bf16_centered"):
        _reset_c_sm120_attn_subsystems()
    if impl == "bf16_b2":
        from kernels.c_bf16_attn.attn_c import c_attention_bf16_b2, load_c_bf16_attn_library

        load_c_bf16_attn_library()
        _C_ATTN_FN = c_attention_bf16_b2
        _STATE["c_bf16_attn_loaded"] = True
    elif impl.startswith("bf16_centered"):
        from kernels.c_bf16c_attn.attn_bf16c import (
            c_attention_bf16_centered_variant,
            load_c_bf16c_attn_library,
        )

        load_c_bf16c_attn_library()
        if "tf32dg" in impl or "proj" in impl:
            from kernels.c_attn_epilogue import load_c_attn_epilogue_library

            load_c_attn_epilogue_library()
        if "proj" in impl:
            from kernels.c_rmsnorm_proj import load_rmsnorm_proj_library

            load_rmsnorm_proj_library()
            _STATE["c_rmsnorm_proj_loaded"] = True
        use_sm120_proj = bool(getattr(policy, "c_sm120_attn_proj", False))
        use_sm120_fwd_b1 = bool(getattr(policy, "c_sm120_attn_fwd_b1", False))
        use_sm120_attn_b2 = bool(getattr(policy, "c_sm120_attn_b2", False))
        # P0-4: Load all required native libraries BEFORE flipping runtime flags.
        if use_sm120_proj:
            from kernels.c_sm120_gemm_attn import load_sm120_gemm_attn_library
            load_sm120_gemm_attn_library()
        if use_sm120_fwd_b1:
            from kernels.c_sm120_attn_fwd_b1 import load_sm120_attn_fwd_b1_library
            load_sm120_attn_fwd_b1_library()
        if use_sm120_attn_b2:
            from kernels.c_sm120_attn_b2 import load_c_sm120_attn_b2_library
            load_c_sm120_attn_b2_library()
        from kernels.c_bf16c_attn.attn_bf16c import set_c_sm120_attn_proj, set_c_sm120_attn_fwd_b1
        set_c_sm120_attn_proj(use_sm120_proj)
        if use_sm120_proj:
            _STATE["c_sm120_attn_proj_loaded"] = True
        set_c_sm120_attn_fwd_b1(use_sm120_fwd_b1)
        if use_sm120_fwd_b1:
            _STATE["c_sm120_attn_fwd_b1_loaded"] = True
        from kernels.c_sm120_attn_b2 import set_c_sm120_attn_b2_enabled
        if use_sm120_attn_b2:
            set_c_sm120_attn_b2_enabled(True, overlap_buckets=True)
            _STATE["c_sm120_attn_b2_loaded"] = True
        else:
            set_c_sm120_attn_b2_enabled(False)
        use_sm120_attn_recompute_dp = bool(getattr(policy, "c_sm120_attn_recompute_dp", False))
        from kernels.c_bf16c_attn.attn_bf16c import (
            get_c_sm120_attn_recompute_dp_policy,
            set_c_sm120_attn_recompute_dp,
        )
        prev_recompute_dp = get_c_sm120_attn_recompute_dp_policy()
        try:
            sm_sched_mode = str(getattr(policy, "c_sm120_sm_sched", "none") or "none")
            sm_sched_scope = str(getattr(policy, "c_sm120_sm_sched_scope", "attn") or "attn")
            sm_sched_primary_sms = int(getattr(policy, "c_sm120_sm_sched_primary_sms", 64))
            sm_sched_defer_b1 = bool(getattr(policy, "c_sm120_sm_sched_defer_b1", False))
            from kernels.c_sm120_sm_sched import set_c_sm120_sm_sched_mode
            set_c_sm120_sm_sched_mode(
                sm_sched_mode,
                primary_sms=sm_sched_primary_sms,
                scope=sm_sched_scope,
                defer_b1_stash=sm_sched_defer_b1,
            )
            _STATE["c_sm120_sm_sched_mode"] = sm_sched_mode
            _STATE["c_sm120_sm_sched_scope"] = sm_sched_scope
            _STATE["c_sm120_sm_sched_primary_sms"] = sm_sched_primary_sms
            _STATE["c_sm120_sm_sched_defer_b1"] = sm_sched_defer_b1
            _C_ATTN_CENTERED_FNS[impl] = c_attention_bf16_centered_variant(impl)
            set_c_sm120_attn_recompute_dp(use_sm120_attn_recompute_dp)
            _STATE["c_bf16c_attn_loaded"] = True
        except Exception:
            set_c_sm120_attn_recompute_dp(prev_recompute_dp)
            raise
    else:
        raise ValueError(f"mixprec: unknown c_attn_impl={impl!r}")


def _c_bf16_attn_eligible(local_attention, nodes, edges, csr_meta, no_hooks_fn, ensure_loaded_fn, impl: str | None = None) -> bool:
    block = getattr(local_attention, "attention", None)
    norm = getattr(local_attention, "norm", None)
    con = getattr(local_attention, "contraction", None)
    exp = getattr(local_attention, "expansion", None)
    if block is None or norm is None or con is None or exp is None:
        return False
    num_heads = getattr(block, "num_heads", None)
    head_dim = getattr(block, "head_dim", None)
    # P0-3: Only Mean-KV variants (cmode=3, qside=False) have generalized SM120 B2 kernels.
    allow_multiscale = impl in (
        "bf16_centered_meankv",
        "bf16_centered_meankv_tf32dg",
        "bf16_centered_meankv_tf32dg_proj",
        "bf16_centered_meankv_proj_bf16gemm",
    )
    if allow_multiscale:
        if not (
            isinstance(num_heads, int) and not isinstance(num_heads, bool) and 1 <= num_heads <= 64
            and isinstance(head_dim, int) and not isinstance(head_dim, bool) and 8 <= head_dim <= 64
        ):
            return False
        d_e = num_heads * head_dim
        if (d_e % 8) != 0 or d_e > 2048:
            return False
        if (num_heads != 8 or head_dim != 32):
            from kernels.c_bf16c_attn.attn_bf16c import is_c_sm120_attn_fwd_b1_enabled
            from kernels.c_sm120_attn_b2 import is_c_sm120_attn_b2_enabled
            if not (is_c_sm120_attn_fwd_b1_enabled() and is_c_sm120_attn_b2_enabled()):
                return False
            if csr_meta.n_gt128 > 0 and (csr_meta.n_gt128 * num_heads > 65535):
                return False
    else:
        if num_heads != 8 or head_dim != 32:
            return False
        d_e = 256
    if (
        not local_attention.training
        or not torch.is_grad_enabled()
        or getattr(local_attention, "recipe", None) != "pet"
        or getattr(block, "temperature", None) != 1.0
        or torch.is_autocast_enabled("cuda")
        or not no_hooks_fn(local_attention)
        or not ensure_loaded_fn()
    ):
        return False
    if (
        type(con) is not torch.nn.Linear
        or type(exp) is not torch.nn.Linear
        or type(block.input_linear) is not torch.nn.Linear
        or type(block.output_linear) is not torch.nn.Linear
        or type(norm) is not torch.nn.RMSNorm
    ):
        return False
    if not (
        type(nodes) is torch.Tensor
        and type(edges) is torch.Tensor
        and nodes.is_cuda
        and edges.device == nodes.device
        and nodes.dtype == torch.float32
        and edges.dtype == torch.float32
        and nodes.ndim == 2
        and edges.ndim == 2
        and nodes.shape[0] == csr_meta.n_nodes
        and edges.shape == (csr_meta.n_edges, d_e)
        and csr_meta.log_cutoff.is_cuda
        and csr_meta.log_cutoff.device == nodes.device
        and csr_meta.log_cutoff.dtype == torch.float32
        and csr_meta.log_cutoff.ndim == 1
        and csr_meta.log_cutoff.shape == (csr_meta.n_edges,)
    ):
        return False
    d_n = int(nodes.shape[1])
    if allow_multiscale:
        if d_n <= 0 or (d_n % 8) != 0:
            return False
    elif d_n != 1024:
        return False
    w_con, b_con = con.weight, con.bias
    gamma = norm.weight
    w_qkv, b_qkv = block.input_linear.weight, block.input_linear.bias
    w_out, b_out = block.output_linear.weight, block.output_linear.bias
    w_exp, b_exp = exp.weight, exp.bias
    if any(t is None for t in (w_con, b_con, gamma, w_qkv, w_out, b_out, w_exp, b_exp)):
        return False
    dev = nodes.device
    tensors = [w_con, b_con, gamma, w_qkv, w_out, b_out, w_exp, b_exp]
    if b_qkv is not None:
        tensors.append(b_qkv)
    if any(t.device != dev or t.dtype != torch.float32 for t in tensors):
        return False
    return (
        w_con.shape == (d_e, d_n) and b_con.shape == (d_e,)
        and gamma.shape == (d_e,)
        and w_qkv.shape == (3 * d_e, d_e) and (b_qkv is None or b_qkv.shape == (3 * d_e,))
        and w_out.shape == (d_e, d_e) and b_out.shape == (d_e,)
        and w_exp.shape == (d_n, d_e) and b_exp.shape == (d_n,)
    )



# ---------------------------------------------------------------- C c_node_ffn_impl (b2_tf32dg_bf16wg)
def _apply_c_node_ffn_impl(policy):
    global _C_NODE_FFN_FN
    impl = getattr(policy, "c_node_ffn_impl", None)
    if impl is None:
        return
    if P.phase() == "nc":
        raise ValueError(
            f"mixprec: c_node_ffn_impl={impl!r} is C-only (double-backward) "
            "and cannot be used in NC phase"
        )
    if impl == "b2_tf32dg_bf16wg":
        from kernels.c_geo_node_b2 import (
            load_c_geo_node_b2_library,
            node_ffn_c_b2_tf32dg_bf16wg,
        )

        load_c_geo_node_b2_library()
        _C_NODE_FFN_FN = node_ffn_c_b2_tf32dg_bf16wg
        _STATE["c_geo_node_b2_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown c_node_ffn_impl={impl!r}")


def _c_node_ffn_eligible(module, nodes) -> bool:
    norm = getattr(module, "node_norm", None)
    branch = getattr(module, "node", None)
    if norm is None or branch is None or not getattr(branch, "is_swiglu", False):
        return False
    if getattr(branch, "standard_swiglu", False):
        return False
    w_in = getattr(branch, "w_in", None)
    w_out = getattr(branch, "w_out", None)
    if type(w_in) is not torch.nn.Linear or type(w_out) is not torch.nn.Linear:
        return False
    w1, b1 = w_in.weight, w_in.bias
    w2, b2 = w_out.weight, w_out.bias
    gamma = getattr(norm, "weight", None)
    if w1 is None or b1 is None or w2 is None or b2 is None or gamma is None:
        return False
    if P.group_of(w1) != "node_ffn_in" or P.group_of(w2) != "node_ffn_out":
        return False
    if not (
        module.training
        and norm.training
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
    ):
        return False
    if not (
        type(nodes) is torch.Tensor
        and nodes.is_cuda
        and nodes.ndim == 2
        and nodes.shape[0] > 0
        and 128 <= nodes.shape[1] <= 16384
        and (nodes.shape[1] % 16 == 0)
        and nodes.dtype == torch.float32
    ):
        return False
    d = int(nodes.shape[1])
    if type(norm) is not torch.nn.RMSNorm or tuple(norm.normalized_shape) != (d,):
        return False
    import math
    _eps = float(norm.eps) if norm.eps is not None else float(torch.finfo(nodes.dtype).eps)
    if not (math.isfinite(_eps) and _eps > 0.0):
        return False
    scale = getattr(module, "node_scale", None)
    if isinstance(scale, torch.nn.Parameter) or (scale is not None and scale.requires_grad):
        return False
    dev = nodes.device
    if not (
        gamma.device == dev
        and w1.device == dev
        and b1.device == dev
        and w2.device == dev
        and b2.device == dev
    ):
        return False
    if not (
        gamma.dtype == torch.float32
        and w1.dtype == torch.float32
        and b1.dtype == torch.float32
        and w2.dtype == torch.float32
        and b2.dtype == torch.float32
    ):
        return False
    return (
        gamma.shape == (d,)
        and w1.shape == (4 * d, d)
        and b1.shape == (4 * d,)
        and w2.shape == (d, 2 * d)
        and b2.shape == (d,)
    )






# ---------------------------------------------------------------- C c_sm120_silu (SM120 TMA+PTX Rev/Geo)

def _apply_c_sm120_act_quant(policy):
    mode = str(getattr(policy, "c_sm120_act_quant", "none")) if policy is not None else "none"
    if mode != "none" and _STATE["phase"] == "nc":
        raise ValueError(f"mixprec: c_sm120_act_quant={mode!r} is C-only and cannot be used in NC phase")
    if mode != "none" or _STATE["c_sm120_act_quant_loaded"]:
        from kernels.c_sm120_gemm_swiglu import set_c_sm120_act_quant
        set_c_sm120_act_quant(mode)
        if mode != "none":
            _STATE["c_sm120_act_quant_loaded"] = True

def _apply_c_sm120_silu(policy):
    enabled = bool(getattr(policy, "c_sm120_silu", False))
    rev_edge_sfp16 = bool(getattr(policy, "c_sm120_sfp16_rev_edge", False))
    if (enabled or rev_edge_sfp16) and P.phase() == "nc":
        raise ValueError("mixprec: c_sm120_silu / c_sm120_sfp16_rev_edge is C-only and cannot be used in NC phase")
    if enabled or rev_edge_sfp16 or _STATE["c_sm120_silu_loaded"]:
        from kernels.c_sm120_gemm_silu import set_c_sm120_silu_enabled, set_c_sm120_sfp16_rev_edge_enabled
        set_c_sm120_silu_enabled(enabled)
        set_c_sm120_sfp16_rev_edge_enabled(rev_edge_sfp16)
        if enabled or rev_edge_sfp16:
            _STATE["c_sm120_silu_loaded"] = True


def _apply_c_sm120_recompute(policy):
    mode = str(getattr(policy, "c_sm120_recompute", "none") or "none")
    if mode != "none" and P.phase() == "nc":
        raise ValueError(f"mixprec: c_sm120_recompute={mode!r} is C-only and cannot be used in NC phase")
    if mode != "none" or _STATE["c_sm120_recompute_loaded"]:
        from kernels.c_sm120_gemm_recompute import set_sm120_recompute_mode
        set_sm120_recompute_mode(mode)
        if mode != "none":
            _STATE["c_sm120_recompute_loaded"] = True


# ---------------------------------------------------------------- C c_geo_impl (b2_tf32dg_bf16wg)
def _apply_c_geo_impl(policy):
    global _C_GEO_PREPARE_FN, _C_GEO_RUN_FN, _C_GEO_PLAN_CLS
    impl = getattr(policy, "c_geo_impl", None)
    if impl is None:
        return
    if P.phase() == "nc":
        raise ValueError(
            f"mixprec: c_geo_impl={impl!r} is C-only (double-backward) "
            "and cannot be used in NC phase"
        )
    if impl == "b2_tf32dg_bf16wg":
        from kernels.c_geo_node_b2 import (
            CGeoB2Plan,
            load_c_geo_node_b2_library,
            prepare_c_geo_b2,
            run_c_geo_b2_block,
        )

        load_c_geo_node_b2_library()
        _C_GEO_PLAN_CLS = CGeoB2Plan
        _C_GEO_PREPARE_FN = prepare_c_geo_b2
        _C_GEO_RUN_FN = run_c_geo_b2_block
        _STATE["c_geo_node_b2_loaded"] = True
    else:
        raise ValueError(f"mixprec: unknown c_geo_impl={impl!r}")


def _c_geo_b2_extract_weights(processor, initial):
    if not (
        processor.training
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
    ):
        return None
    if not (
        type(initial) is torch.Tensor
        and initial.is_cuda
        and initial.dtype == torch.float32
        and initial.ndim == 2
        and initial.shape[0] > 0
        and initial.shape[1] >= 64
        and (initial.shape[1] % 16 == 0)
        and initial.requires_grad
    ):
        return None
    d_e = int(initial.shape[1])
    geom = getattr(processor, "geometry_fusion", None)
    if geom is None or len(geom) < 1:
        return None
    dev = initial.device
    w0_list = []
    b0_list = []
    for unit in geom:
        if type(unit) is not torch.nn.Sequential or len(unit) != 3:
            return None
        first, act, second = unit
        if (
            type(first) is not torch.nn.Linear
            or type(act) is not torch.nn.SiLU
            or act.inplace
            or type(second) is not torch.nn.Linear
        ):
            return None
        w0, b0 = first.weight, first.bias
        w1, b1 = second.weight, second.bias
        if w0 is None or b0 is None or w1 is None or b1 is None:
            return None
        if (
            w0.device != dev
            or b0.device != dev
            or w1.device != dev
            or b1.device != dev
        ):
            return None
        if (
            w0.dtype != torch.float32
            or b0.dtype != torch.float32
            or w1.dtype != torch.float32
            or b1.dtype != torch.float32
        ):
            return None
        if (
            w0.shape != (d_e, 2 * d_e)
            or b0.shape != (d_e,)
            or w1.shape != (d_e, d_e)
            or b1.shape != (d_e,)
        ):
            return None
        if P.group_of(w0) != "geo_mlp0" or P.group_of(w1) != "geo_mlp1":
            return None
        w0_list.append(w0)
        b0_list.append(b0)
    return w0_list, b0_list




# --------------------------------------------------------------------- 'other' nn.Linear sites
_OTHER_PATCHED_MODELS: "weakref.WeakSet[torch.nn.Module]" = weakref.WeakSet()
_OTHER_PATCHED_LINEARS: "weakref.WeakSet[torch.nn.Linear]" = weakref.WeakSet()
_LIVE_TRAINERS: "weakref.WeakSet[object]" = weakref.WeakSet()


def _other_forward(self, input):
    g, s = P.spec_for_tensor(self.weight)
    if s is None:
        return F.linear(input, self.weight, self.bias)
    if (
        _STATE["native"]
        and s.fwd == "tf32"
        and s.b1_mode == "tf32"
        and s.dgrad == "tf32"
        and s.wgrad == "tf32"
        and input.dtype == torch.float32
        and self.weight.dtype == torch.float32
        and not torch.is_autocast_enabled()
        and not torch.is_autocast_cpu_enabled()
    ):
        COUNTS[f"other.{g}.tf32"] += 1
        return F.linear(input, self.weight, self.bias)
    return _lin(input, self.weight, self.bias, s, f"other.{g}")


def _install_other(policy):
    """Instance-level forward override for registered 'other' Linear modules (encoders, io, heads).
    Installed lazily per model once a policy with a non-fp32 'other' spec is active."""
    if all(policy.active(g) is None for g in P.OTHER_SUBGROUPS):
        return
    model = P.registered_model()
    if model is None or model in _OTHER_PATCHED_MODELS:
        return  # done at register time
    n = 0
    for _, m in model.named_modules():
        if type(m) is torch.nn.Linear and P.group_of(m.weight) in P.OTHER_SUBGROUPS:
            m.forward = types.MethodType(_other_forward, m)
            _OTHER_PATCHED_LINEARS.add(m)
            n += 1
    _OTHER_PATCHED_MODELS.add(model)
    _STATE["other_installed"] = True
    print(f"MIXPREC_OTHER rank={os.environ.get('RANK', '0')} linear_modules={n}", flush=True)


def _policy_is_strict_fp32(pol: P.Policy) -> bool:
    return (
        not bool(getattr(pol, "native_tf32", False))
        and pol.is_fp32()
        and pol.edge_ffn_impl is None
        and pol.attn_impl is None
        and pol.rev_impl is None
        and pol.geo_impl is None
        and pol.c_edge_ffn_impl is None
        and pol.c_rev_impl is None
        and pol.c_attn_impl is None
        and pol.c_node_ffn_impl is None
        and pol.c_geo_impl is None
    )


# -------------------------------------------------------------------------------- TF32 contract
def _prepare_tf32():
    if _STATE["tf32"]:
        return
    _SENTINEL = object()
    prev_env = os.environ.get("NVIDIA_TF32_OVERRIDE", _SENTINEL)
    leftover = os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
    if leftover is not None:
        print(
            f"MIXPREC_TF32 rank={os.environ.get('RANK', '0')} removed NVIDIA_TF32_OVERRIDE={leftover!r} "
            "(launcher should not export it when tf32 sites are configured); effect verified at model build",
            flush=True,
        )

    def _restore_env():
        if prev_env is _SENTINEL:
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        else:
            os.environ["NVIDIA_TF32_OVERRIDE"] = str(prev_env)

    _TF32_UNWINDS.append(_restore_env)

    from orbv3_repro import cli
    from orbv3_repro.training import precision as PR

    orig_errors = PR._strict_fp32_errors

    def strict_errors(state):
        pol = P.current()
        allow_tf32 = bool(getattr(pol, "native_tf32", False))
        errs = [e for e in orig_errors(state) if not e.startswith("nvidia_tf32_override=")]
        if allow_tf32:
            errs = [
                e for e in errs
                if not e.startswith((
                    "float32_matmul_precision=",
                    "cuda_matmul_allow_tf32=",
                    "cudnn_allow_tf32=",
                ))
            ]
        return errs

    orig_configure = cli.configure_training_precision

    def configure(amp_dtype):
        if amp_dtype != "none":
            return orig_configure(amp_dtype)
        pol = P.current()
        allow_tf32 = bool(getattr(pol, "native_tf32", False))
        strict_fp32 = _policy_is_strict_fp32(pol)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        torch.backends.cudnn.allow_tf32 = allow_tf32
        state = PR.precision_state()
        if strict_fp32:
            errors = strict_errors(state)
            if errors:
                raise RuntimeError("strict FP32 setup failed: " + "; ".join(errors))
            return {
                "contract": "strict-fp32-v1",
                "amp_dtype": amp_dtype,
                "strict_fp32": True,
                "allow_tf32": False,
                "mixprec_policy": pol.name,
                "pre_distributed_state": state,
            }
        return {
            "contract": f"mixprec:{pol.name}",
            "amp_dtype": amp_dtype,
            "strict_fp32": False,
            "allow_tf32": allow_tf32,
            "mixprec_policy": pol.name,
            "pre_distributed_state": state,
        }

    PR._strict_fp32_errors = strict_errors
    cli.configure_training_precision = configure
    _TF32_UNWINDS.append(lambda: setattr(cli, "configure_training_precision", orig_configure))
    _TF32_UNWINDS.append(lambda: setattr(PR, "_strict_fp32_errors", orig_errors))
    _STATE["tf32"] = True


def _unwind_tf32() -> None:
    while _TF32_UNWINDS:
        cb = _TF32_UNWINDS.pop()
        try:
            cb()
        except Exception:
            pass
    _STATE["tf32"] = False


def _tf32_selfcheck(device):
    if not _STATE["tf32"] or device.type != "cuda":
        return
    if "tf32" not in P.current().modes() and not bool(getattr(P.current(), "native_tf32", False)):
        return
    g = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(256, 512, device=device, generator=g)
    b = torch.randn(512, 256, device=device, generator=g)
    exact, tf32 = raw_mm(a, b, "fp32"), raw_mm(a, b, "tf32")
    if torch.equal(exact, tf32):
        raise RuntimeError(
            "mixprec: tf32 mode gives bit-identical results to fp32 - TF32 is disabled "
            "(NVIDIA_TF32_OVERRIDE=0 was present when cuBLAS initialised?)"
        )
    rel = ((tf32 - exact).norm() / exact.norm()).item()
    print(f"MIXPREC_TF32 rank={os.environ.get('RANK', '0')} effective rel_err={rel:.2e}", flush=True)


# ------------------------------------------------------------------------------- native TF32
def _apply_native(policy):
    """Apply policy.native_tf32 honestly to PyTorch & cuBLAS TF32 flags (zero state spoofing)."""
    on = bool(getattr(policy, "native_tf32", False))
    _STATE["native"] = on
    torch.set_float32_matmul_precision("high" if on else "highest")
    torch.backends.cudnn.allow_tf32 = on


def _native_selfcheck(device):
    if not _STATE["native"] or device.type != "cuda":
        return
    g = torch.Generator(device=device).manual_seed(1)
    a = torch.randn(256, 512, device=device, generator=g)
    b = torch.randn(512, 256, device=device, generator=g)
    native, strict = torch.mm(a, b), raw_mm(a, b, "fp32")
    if torch.equal(native, strict) or not torch._C._get_cublas_allow_tf32():
        raise RuntimeError("mixprec native_tf32: plain torch.mm is not TF32 (NVIDIA_TF32_OVERRIDE active?)")
    if not torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("mixprec native_tf32: torch.backends.cuda.matmul.allow_tf32 is unexpectedly False")
    rel = ((native - strict).norm() / strict.norm()).item()
    print(f"MIXPREC_NATIVE_TF32 rank={os.environ.get('RANK', '0')} on rel_err={rel:.2e}", flush=True)


# ---------------------------------------------------------------- C sync_elim & cuda_graph
def _apply_c_sm120_wgrad(policy):
    want = bool(getattr(policy, "c_sm120_wgrad", False))
    fp8_mode = str(getattr(policy, "c_sm120_wgrad_fp8", "none")) if policy is not None else "none"
    fused_mx = bool(getattr(policy, "c_sm120_mxfp8_wgrad_fused", False))
    if fp8_mode != "none" or fused_mx:
        if P.phase() == "nc":
            raise ValueError(f"mixprec: c_sm120_wgrad_fp8={fp8_mode!r} / fused={fused_mx} is C-only")
        want = True
    any_cg_attached = any(getattr(tr, "_e113_cg_runner", None) is not None for tr in list(_LIVE_TRAINERS))
    if want:
        if P.phase() == "nc":
            raise ValueError("mixprec: c_sm120_wgrad=true is C-only")
        from kernels.c_sm120_gemm_wgrad import (
            load_sm120_wgrad_library,
            set_sm120_beta1_grad_accum,
            set_sm120_wgrad_enabled,
            set_sm120_wgrad_fp8_mode,
        )
        from kernels.c_sm120_gemm_wgrad_fp8 import (
            load_sm120_wgrad_fp8_library,
            set_sm120_mxfp8_wgrad_fused,
        )
        # P0-4: Load all required native binaries BEFORE flipping runtime toggles.
        load_sm120_wgrad_library()
        if fp8_mode != "none" or fused_mx:
            load_sm120_wgrad_fp8_library()
        cg = getattr(policy, "cuda_graph", None)
        want_cg = (cg is not None and cg.enabled) or any_cg_attached
        # P1-1: Omitted (None) c_sm120_beta1_grad_accum defaults to False (explicit opt-in ONLY,
        # preserving backward compatibility for policies that omit it).
        b1_pol = getattr(policy, "c_sm120_beta1_grad_accum", None)
        want_beta1 = bool(b1_pol is True) and (not want_cg)
        set_sm120_wgrad_fp8_mode(fp8_mode)
        set_sm120_wgrad_enabled(True)
        set_sm120_beta1_grad_accum(want_beta1, safety_lockout=want_cg)
        _STATE["c_sm120_wgrad_loaded"] = True
        if fp8_mode != "none":
            _STATE["c_sm120_wgrad_fp8_loaded"] = True
        if fused_mx:
            set_sm120_mxfp8_wgrad_fused(True)
            _STATE["c_sm120_wgrad_fp8_loaded"] = True
        else:
            set_sm120_mxfp8_wgrad_fused(False)
    else:
        if _STATE.get("c_sm120_wgrad_loaded", False):
            from kernels.c_sm120_gemm_wgrad import (
                set_sm120_beta1_grad_accum,
                set_sm120_wgrad_enabled,
                set_sm120_wgrad_fp8_mode,
            )
            set_sm120_wgrad_enabled(False)
            set_sm120_wgrad_fp8_mode("none")
            set_sm120_beta1_grad_accum(False, safety_lockout=any_cg_attached)
        elif any_cg_attached:
            from kernels.c_sm120_gemm_wgrad import set_sm120_beta1_grad_accum
            set_sm120_beta1_grad_accum(False, safety_lockout=True)
        from kernels.c_sm120_gemm_wgrad_fp8 import set_sm120_mxfp8_wgrad_fused
        set_sm120_mxfp8_wgrad_fused(False)

def _validate_live_c_runtime_transition(old_policy, new_policy):
    """Reject incompatible live policy switches BEFORE publishing the new policy (P0-5, NEW P0-B)."""
    if _STATE["tf32"] is False and "tf32" in new_policy.modes():
        raise RuntimeError(
            "tf32 policy activated but the TF32 contract was not prepared at install "
            "(set MIXPREC_ALLOW_TF32=1 and drop NVIDIA_TF32_OVERRIDE for probe use)"
        )
    if P.phase() != "c":
        return
    live_trainers = list(_LIVE_TRAINERS)
    if not live_trainers:
        return
    new_cg = getattr(new_policy, "cuda_graph", None)
    new_want_cg = new_cg is not None and new_cg.enabled
    new_cs = bool(getattr(new_policy, "c_comm_sync_elim", False))
    new_bv = getattr(new_policy, "c_ddp_bucket_view", None)
    new_want_gv = bool((new_bv if new_bv is not None else new_cs) and not new_want_cg)
    new_comm = str(getattr(new_policy, "c_ddp_comm_dtype", "none"))
    for tr in live_trainers:
        cg_runner = getattr(tr, "_e113_cg_runner", None)
        if new_want_cg and cg_runner is None:
            raise RuntimeError(
                f"mixprec: cannot live-switch an eager Trainer from {old_policy.name!r} to "
                f"cuda_graph=true policy {new_policy.name!r}; create a fresh Trainer/process"
            )
        if new_want_cg and cg_runner is not None and new_cg != cg_runner.cfg:
            raise RuntimeError(
                f"mixprec: cannot live-change CUDAGraphConfig from {old_policy.name!r} to "
                f"{new_policy.name!r} on an existing CUDA Graph Trainer; create a fresh Trainer/process"
            )
        model = getattr(tr, "model", None)
        is_ddp = isinstance(model, torch.nn.parallel.DistributedDataParallel)
        if is_ddp:
            actual_gv = bool(getattr(model, "gradient_as_bucket_view", False))
            if actual_gv != new_want_gv:
                raise RuntimeError(
                    f"mixprec: cannot live-switch policy from {old_policy.name!r} to {new_policy.name!r} "
                    f"on an existing DDP Trainer (gradient_as_bucket_view={actual_gv} != required {new_want_gv}); "
                    "create a fresh Trainer/process"
                )
        if new_comm != "none":
            from . import sync_elim as SE

            SE.validate_ddp_comm_safety(tr, new_comm)


def _apply_c_runtime_opts(policy):
    cg = getattr(policy, "cuda_graph", None)
    want_cg = cg is not None and cg.enabled
    want_comm_sync = bool(getattr(policy, "c_comm_sync_elim", False))
    want_sync = bool(getattr(policy, "sync_elim", False)) or want_comm_sync or (want_cg and cg.sync_elim)
    comm_dtype = str(getattr(policy, "c_ddp_comm_dtype", "none"))
    # P1-1: Omitted (None) c_sm120_csr_scatter defaults to False unless explicit env=1,
    # preserving backward compatibility for policies that omit it.
    csr_pol = getattr(policy, "c_sm120_csr_scatter", None)
    csr_env_raw = os.environ.get("E113_C_SM120_CSR_SCATTER", "").strip().lower()
    if csr_pol is None:
        want_csr = csr_env_raw in ("1", "true", "yes", "on")
    elif csr_pol is True:
        want_csr = csr_env_raw not in ("0", "false", "no", "off")
    else:
        want_csr = False
    if P.phase() == "nc":
        if want_sync or want_cg or comm_dtype != "none" or want_csr:
            raise ValueError(
                "mixprec: sync_elim, c_comm_sync_elim, c_ddp_comm_dtype, and [cuda_graph] are C-only and cannot be used in NC phase"
            )
        return
    # P0-4: Pre-load CSR scatter binary BEFORE mutating Trainer._train_step or sync_elim state.
    if want_csr:
        from kernels.c_sm120_csr_scatter import load_c_sm120_csr_scatter_library
        load_c_sm120_csr_scatter_library()
    if want_sync and not _STATE["sync_elim_installed"]:
        from . import sync_elim as SE

        SE.install()
        _STATE["sync_elim_installed"] = True
    if want_sync or comm_dtype != "none":
        from . import sync_elim as SE

        if not getattr(SE, "_TRAINER_HOOKS_INSTALLED", False):
            try:
                from orbv3_repro.training import trainer as _T
                SE.wrap_trainer_step_sync_elim(_T.Trainer)
            except ImportError:
                pass
    # Synchronize any already-live Trainers with the newly published policy (P0-2, P0-5, NEW P0-B).
    # Run all fallible sync_elim / comm_hook setups BEFORE detaching/invalidating CG runners!
    for tr in list(_LIVE_TRAINERS):
        if want_sync:
            from . import sync_elim as SE

            SE.install_sync_elim(tr, comm_sync_elim=want_comm_sync)
        elif hasattr(tr, "_e113_sync_elim_state"):
            from . import sync_elim as SE

            SE.sync_trainer_comm_sync_policy(tr, enabled=False)
        if comm_dtype != "none":
            from . import sync_elim as SE

            SE.install_ddp_comm_hook(tr, comm_dtype)
    detached_any_cg = False
    for tr in list(_LIVE_TRAINERS):
        if getattr(tr, "_e113_cg_runner", None) is not None:
            from . import cuda_graph_runner as CGR

            if not want_cg:
                if CGR.detach_cuda_graph_runner(tr):
                    detached_any_cg = True
            else:
                CGR.invalidate_cuda_graph_runner(tr, policy)
    if detached_any_cg:
        # Refresh beta1 safety_lockout now that CG runner(s) have been cleanly detached.
        _apply_c_sm120_wgrad(policy)
    from . import multiscale_compat as _MC

    _MC.reconcile_ema_warmup(list(_LIVE_TRAINERS), bool(getattr(policy, "c_ema_warmup", False)))
    # P1-13: Gate SM120 CSR scatter to SM120 wgrad / explicit policy (never load .so on legacy policies or when env=0)
    if want_csr:
        from kernels.c_sm120_csr_scatter import set_c_sm120_csr_scatter_enabled
        set_c_sm120_csr_scatter_enabled(True)
        _STATE["c_sm120_csr_scatter_loaded"] = True
    elif _STATE.get("c_sm120_csr_scatter_loaded", False):
        from kernels.c_sm120_csr_scatter import set_c_sm120_csr_scatter_enabled
        set_c_sm120_csr_scatter_enabled(False)


# ------------------------------------------------------------------------------------- install
def _register_hook(phase: str, initial_policy: P.Policy):
    from orbv3_repro.training import trainer as T

    orig_ddp = T.DistributedDataParallel

    def _ddp_with_policy(*args, **kwargs):
        _acc = sys.modules.get("e113_sm120.accelerate")
        if _acc is not None and hasattr(_acc, "flush_pending_restore"):
            _acc.flush_pending_restore()
        pol = P.current()
        cg = getattr(pol, "cuda_graph", None)
        want_cg = cg is not None and cg.enabled
        bv = getattr(pol, "c_ddp_bucket_view", None)
        want_gv = bool((bv if bv is not None else bool(getattr(pol, "c_comm_sync_elim", False))) and not want_cg)
        if P.phase() == "c" and want_gv:
            kwargs.setdefault("gradient_as_bucket_view", True)
        return orig_ddp(*args, **kwargs)

    T.DistributedDataParallel = _ddp_with_policy

    orig_init = T.Trainer.__init__

    @wraps(orig_init)
    def __init__(self, *args, **kwargs):
        _acc = sys.modules.get("e113_sm120.accelerate")
        if _acc is not None and hasattr(_acc, "flush_pending_restore"):
            _acc.flush_pending_restore()
        orig_init(self, *args, **kwargs)
        counts = P.register_model(self.model)
        _LIVE_TRAINERS.add(self)
        pol = P.current()
        _has_ddp_bucket_view = any(
            bool(getattr(m, "gradient_as_bucket_view", False)) for m in self.model.modules()
        )
        from . import weight_epoch as _WE
        _WE.install_weight_epoch_hooks(trainer=self)
        _install_other(pol)
        _tf32_selfcheck(self.distributed.device)
        _apply_native(pol)  # configure_training_precision (inside cli.main) reset the real flag
        _native_selfcheck(self.distributed.device)
        if P.phase() == "c":
            cg = getattr(pol, "cuda_graph", None)
            want_cg = cg is not None and cg.enabled
            want_comm_sync = bool(getattr(pol, "c_comm_sync_elim", False))
            want_sync = bool(getattr(pol, "sync_elim", False)) or want_comm_sync or (want_cg and cg.sync_elim)
            comm_dtype = str(getattr(pol, "c_ddp_comm_dtype", "none"))
            if want_sync:
                from . import sync_elim as SE

                SE.install_sync_elim(self, comm_sync_elim=want_comm_sync)
                _STATE["sync_elim_installed"] = True
            if comm_dtype != "none":
                from . import sync_elim as SE

                SE.install_ddp_comm_hook(self, comm_dtype)
            if want_cg:
                from . import cuda_graph_runner as CGR

                CGR.install_cuda_graph(self, cg)
                _STATE["cuda_graph_installed"] = True
            if bool(getattr(pol, "c_ema_warmup", False)):
                from . import multiscale_compat as _MC

                _MC.install_ema_warmup(self, enabled=True, warn_cold_start=False)
            if (not want_cg) and (not _has_ddp_bucket_view) and not getattr(self.scaler.scale, "_e113_beta1_wrapped", False):
                _orig_scale = self.scaler.scale
                _trainer_ref = self

                class _Beta1ScopedBackwardHandle:
                    __slots__ = ("_t",)
                    def __init__(self, t):
                        self._t = t
                    def backward(self, *b_args, **b_kwargs):
                        # P0-1/P0-3/P1-2: ONLY run root-task beta=1 backward when inputs=None,
                        # create_graph=False, no DDP bucket view, and no CUDA Graph runner (_e113_cg_runner)!
                        _inputs = b_kwargs.get("inputs", None)
                        if _inputs is None and len(b_args) >= 4:
                            _inputs = b_args[3]
                        _cg_flag = bool(b_kwargs.get("create_graph", False))
                        if not _cg_flag and len(b_args) >= 3:
                            _cg_flag = bool(b_args[2])
                        _model_ok = not any(
                            bool(getattr(m, "gradient_as_bucket_view", False))
                            for m in _trainer_ref.model.modules()
                        )
                        _cg_runner_active = getattr(_trainer_ref, "_e113_cg_runner", None) is not None
                        if _inputs is None and (not _cg_flag) and _model_ok and (not _cg_runner_active):
                            from kernels.c_sm120_gemm_wgrad import beta1_grad_accum_backward
                            return beta1_grad_accum_backward(self._t, *b_args, **b_kwargs)
                        return self._t.backward(*b_args, **b_kwargs)
                    def __getattr__(self, name):
                        return getattr(self._t, name)

                @wraps(_orig_scale)
                def _beta1_scale(outputs):
                    res = _orig_scale(outputs)
                    if isinstance(res, torch.Tensor) and _STATE.get("c_sm120_wgrad_loaded", False):
                        from kernels.c_sm120_gemm_wgrad import is_sm120_beta1_grad_accum_enabled
                        if (
                            is_sm120_beta1_grad_accum_enabled()
                            and getattr(_trainer_ref, "_e113_cg_runner", None) is None
                        ):
                            return _Beta1ScopedBackwardHandle(res)
                    return res

                _beta1_scale._e113_beta1_wrapped = True
                self.scaler.scale = _beta1_scale
        if self.distributed.is_primary:
            print("MIXPREC_PARAMS " + " ".join(f"{g}={counts.get(g, 0)}" for g in P.ALL_GROUPS if g != "other"),
                  flush=True)

    T.Trainer.__init__ = __init__

    orig_step = T.Trainer._train_step

    @wraps(orig_step)
    def _train_step(self, *args, **kwargs):
        # keep the real cuBLAS flag consistent with the active policy at every optimizer step
        if hasattr(torch._C, "_get_cublas_allow_tf32") and torch._C._get_cublas_allow_tf32() != _STATE["native"]:
            _apply_native(P.current())
        return orig_step(self, *args, **kwargs)

    T.Trainer._train_step = _train_step

    def _unwind_trainer_hooks():
        T.DistributedDataParallel = orig_ddp
        T.Trainer.__init__ = orig_init
        T.Trainer._train_step = orig_step

    _INSTALL_UNWINDS.append(_unwind_trainer_hooks)

    if phase == "c":
        cg = getattr(initial_policy, "cuda_graph", None)
        want_cg = cg is not None and cg.enabled
        want_comm_sync = bool(getattr(initial_policy, "c_comm_sync_elim", False))
        want_sync = bool(getattr(initial_policy, "sync_elim", False)) or want_comm_sync or (want_cg and cg.sync_elim)
        if want_cg:
            from . import cuda_graph_runner as CGR

            CGR.hook_ddp_init_stream()
            CGR.wrap_trainer_step_cuda_graph(T.Trainer)
        if want_sync:
            from . import sync_elim as SE

            SE.wrap_trainer_step_sync_elim(T.Trainer)


def _snapshot_precision_flags() -> tuple:
    cublas_tf32 = (
        bool(torch._C._get_cublas_allow_tf32())
        if hasattr(torch._C, "_get_cublas_allow_tf32")
        else bool(torch.backends.cuda.matmul.allow_tf32)
    )
    try:
        prec = str(torch.get_float32_matmul_precision())
    except RuntimeError:
        prec = "high" if cublas_tf32 else "highest"
    return (
        bool(torch.backends.cuda.matmul.allow_tf32),
        bool(torch.backends.cudnn.allow_tf32),
        prec,
        bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
        cublas_tf32,
    )


def _restore_precision_flags(snap: tuple | None) -> None:
    if snap is None:
        return
    _mm_tf32, cudnn_tf32, prec, bf16_red, fp16_red, _cublas_tf32 = snap
    torch.set_float32_matmul_precision(prec)
    torch.backends.cudnn.allow_tf32 = cudnn_tf32
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bf16_red
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = fp16_red


def uninstall() -> None:
    """Idempotently unwind every mixprec monkey-patch, hook, env var, flag, and registration."""
    global _SAVED_PRECISION_FLAGS

    # 1. Detach any attached CUDA Graph runners on live trainers first.
    if "mixprec.cuda_graph_runner" in sys.modules:
        from . import cuda_graph_runner as CGR

        for tr in list(_LIVE_TRAINERS):
            if getattr(tr, "_e113_cg_runner", None) is not None:
                try:
                    CGR.detach_cuda_graph_runner(tr)
                except Exception:
                    pass
        try:
            CGR.uninstall_cuda_graph_hooks()
        except Exception:
            pass

    # 2. Disable all active SM120 / C / NC runtime toggles cleanly.
    fp32_pol = P.Policy()
    for _reset in (
        _apply_c_sm120_wgrad,
        _apply_c_sm120_silu,
        _apply_c_sm120_act_quant,
        _apply_c_sm120_recompute,
    ):
        try:
            _reset(fp32_pol)
        except Exception:
            pass
    try:
        _reset_c_sm120_attn_subsystems()
    except Exception:
        pass
    if _STATE.get("c_sm120_csr_scatter_loaded", False) or "kernels.c_sm120_csr_scatter" in sys.modules:
        try:
            from kernels.c_sm120_csr_scatter import set_c_sm120_csr_scatter_enabled
            set_c_sm120_csr_scatter_enabled(False)
        except Exception:
            pass
    if _BF16_GEO_CLEAR_FN is not None:
        try:
            _BF16_GEO_CLEAR_FN()
        except Exception:
            pass

    # 3. Restore sync_elim, weight_epoch, & multiscale_compat hooks.
    if "mixprec.sync_elim" in sys.modules:
        try:
            from . import sync_elim as SE

            SE.uninstall()
        except Exception:
            pass
    if "mixprec.weight_epoch" in sys.modules:
        try:
            from . import weight_epoch as _WE

            _WE.uninstall_weight_epoch_hooks()
        except Exception:
            pass
    if "mixprec.multiscale_compat" in sys.modules:
        try:
            from . import multiscale_compat as _MC

            _MC.reconcile_ema_warmup(list(_LIVE_TRAINERS), False)
            _MC._rollback_guards({"config": False, "unpadded_guard": False, "csr_bridge": False, "cco_guard": False})
        except Exception:
            pass

    # 4. Restore per-module 'other' nn.Linear.forward overrides.
    for lin in list(_OTHER_PATCHED_LINEARS):
        try:
            if "forward" in lin.__dict__:
                del lin.forward
        except Exception:
            pass
    _OTHER_PATCHED_LINEARS.clear()
    _OTHER_PATCHED_MODELS.clear()

    # 5. Unwind install() hooks (LocalRecipeProcessor.forward, Trainer hooks) and TF32 hooks.
    while _INSTALL_UNWINDS:
        cb = _INSTALL_UNWINDS.pop()
        try:
            cb()
        except Exception:
            pass
    _unwind_tf32()

    # 6. Restore original TF32 & reduced-precision reduction flags.
    _restore_precision_flags(_SAVED_PRECISION_FLAGS)
    _SAVED_PRECISION_FLAGS = None

    # 7. Remove ONLY listeners registered by mixprec.install (preserve user listeners!).
    while _INSTALLED_LISTENERS:
        fn = _INSTALLED_LISTENERS.pop()
        try:
            P._STATE["listeners"].remove(fn)
        except ValueError:
            pass
    while _INSTALLED_PRE_LISTENERS:
        fn = _INSTALLED_PRE_LISTENERS.pop()
        try:
            P._STATE["pre_listeners"].remove(fn)
        except ValueError:
            pass
    P.clear_model_registration()
    P._STATE["phase"] = None
    P._STATE["policy"] = P.Policy()
    _LIVE_TRAINERS.clear()
    _STATE["phase"] = None
    _STATE["sites"] = []
    _STATE["tf32"] = False
    _STATE["native"] = False
    _STATE["native_reporting"] = False
    _STATE["other_installed"] = False
    _STATE["sync_elim_installed"] = False
    _STATE["cuda_graph_installed"] = False
    _STATE["geo_impl_active"] = None


def install(phase: str, policy=None, *, force: bool = False, any_shape: bool = False):
    """Rebind the GEMM call sites for `phase` ("nc" | "c") and activate the policy.

    policy: Policy | .toml path | dict | mode string; default $MIXPREC_POLICY. Without a policy and
    without force=True this is a no-op (zero behavioural change). Idempotent: a second call only
    switches the policy. Pass ``any_shape=True`` to opt into multi-scale shape guards.
    """
    global _SAVED_PRECISION_FLAGS, _ATEXIT_REGISTERED
    if phase not in ("nc", "c"):
        raise ValueError(phase)
    if policy is None:
        policy = os.environ.get("MIXPREC_POLICY") or None
        if policy is None and not force:
            return None
    from . import weight_epoch as _WE
    _WE.install_weight_epoch_hooks()
    if _STATE["phase"] is not None:
        if _STATE["phase"] != phase:
            raise RuntimeError(f"mixprec already installed for {_STATE['phase']}")
        from . import multiscale_compat as _MC

        _prev_mc = _MC.get_installed_guards()
        if any_shape:
            _MC.install_multiscale_compat()
        try:
            set_policy(policy)
        except BaseException:
            if any_shape:
                _MC._rollback_guards(_prev_mc)
            raise
        return P.current()

    # parse/validate without activating yet (so the tf32 contract can be prepared first)
    if policy is None:
        new = P.Policy()
    elif isinstance(policy, P.Policy):
        new = policy
    elif isinstance(policy, dict):
        new = P.from_dict(policy, phase)
    elif str(policy).endswith(".toml"):
        new = P.load(policy, phase)
    else:
        new = P.uniform(str(policy))
    P.validate_modes(new, phase=phase)
    if phase == "c" and new.edge_ffn_impl is not None:
        raise ValueError(
            f"mixprec: edge_ffn_impl={new.edge_ffn_impl!r} is NC-only (once-differentiable) "
            "and cannot be used in C phase (double backward)"
        )
    if phase == "c" and new.attn_impl is not None:
        raise ValueError(
            f"mixprec: attn_impl={new.attn_impl!r} is NC-only (once-differentiable) "
            "and cannot be used in C phase (double backward)"
        )
    if phase == "c" and new.rev_impl is not None:
        raise ValueError(
            f"mixprec: rev_impl={new.rev_impl!r} is NC-only (once-differentiable) "
            "and cannot be used in C phase (double backward)"
        )
    if phase == "c" and new.geo_impl is not None:
        raise ValueError(
            f"mixprec: geo_impl={new.geo_impl!r} is NC-only (once-differentiable) "
            "and cannot be used in C phase (double backward)"
        )
    if phase == "nc" and new.c_edge_ffn_impl is not None:
        raise ValueError(
            f"mixprec: c_edge_ffn_impl={new.c_edge_ffn_impl!r} is C-only (double-backward BF16-B2) "
            "and cannot be used in NC phase"
        )
    if phase == "nc" and new.c_rev_impl is not None:
        raise ValueError(
            f"mixprec: c_rev_impl={new.c_rev_impl!r} is C-only (double-backward BF16-B2) "
            "and cannot be used in NC phase"
        )
    if phase == "nc" and new.c_attn_impl is not None:
        raise ValueError(
            f"mixprec: c_attn_impl={new.c_attn_impl!r} is C-only (double-backward BF16-B2) "
            "and cannot be used in NC phase"
        )
    if phase == "nc" and new.c_node_ffn_impl is not None:
        raise ValueError(
            f"mixprec: c_node_ffn_impl={new.c_node_ffn_impl!r} is C-only (double-backward) "
            "and cannot be used in NC phase"
        )
    if phase == "nc" and new.c_geo_impl is not None:
        raise ValueError(
            f"mixprec: c_geo_impl={new.c_geo_impl!r} is C-only (double-backward) "
            "and cannot be used in NC phase"
        )
    if phase == "nc" and getattr(new, "c_sm120_act_quant", "none") != "none":
        raise ValueError("mixprec: c_sm120_act_quant is C-only and cannot be used in NC phase")
    if phase == "nc" and new.c_sm120_silu:
        raise ValueError(
            "mixprec: c_sm120_silu=true is C-only (double-backward) and cannot be used in NC phase"
        )
    from . import multiscale_compat as _MC

    _prev_p_phase = P._STATE["phase"]
    _prev_p_policy = P.current()
    _prev_listeners_n = len(P._STATE["listeners"])
    _prev_pre_listeners_n = len(P._STATE["pre_listeners"])
    _prev_mc_guards = _MC.get_installed_guards()
    _prev_csr_loaded = bool(_STATE.get("c_sm120_csr_scatter_loaded", False))
    _csr_ops_mod = sys.modules.get("kernels.c_sm120_csr_scatter.csr_scatter_ops")
    _prev_csr_enabled = bool(getattr(_csr_ops_mod, "_ENABLED", False)) if _csr_ops_mod is not None else False
    _prev_sync_elim_installed = bool(_STATE.get("sync_elim_installed", False))
    _se_mod_prev = sys.modules.get("mixprec.sync_elim")
    _prev_se_trainer_hooks = bool(getattr(_se_mod_prev, "_TRAINER_HOOKS_INSTALLED", False)) if _se_mod_prev is not None else False
    _trainer_mod_snap = None
    _trainer_attrs_snap = None
    try:
        from orbv3_repro.training import trainer as _T_snap
        _trainer_mod_snap = _T_snap
        _trainer_attrs_snap = (
            _T_snap.DistributedDataParallel,
            _T_snap.Trainer.__init__,
            _T_snap.Trainer._train_step,
        )
    except Exception:
        pass
    _prec_snap = _snapshot_precision_flags()
    _c_unwinds: list = []
    _prev_install_unwinds_n = len(_INSTALL_UNWINDS)
    _added_listeners = [
        _install_other,
        _apply_native,
        _apply_edge_ffn_impl,
        _apply_attn_impl,
        _apply_rev_impl,
        _apply_geo_impl,
        _apply_c_edge_ffn_impl,
        _apply_c_rev_impl,
        _apply_c_attn_impl,
        _apply_c_node_ffn_impl,
        _apply_c_geo_impl,
        _apply_c_sm120_wgrad,
        _apply_c_sm120_silu,
        _apply_c_sm120_act_quant,
        _apply_c_sm120_recompute,
        _apply_c_runtime_opts,
    ]
    _added_pre_listeners = [_validate_live_c_runtime_transition]
    try:
        P._STATE["phase"] = phase
        P._STATE["listeners"].extend(_added_listeners)
        P._STATE["pre_listeners"].extend(_added_pre_listeners)
        if (
            "tf32" in new.modes()
            or not _policy_is_strict_fp32(new)
            or os.environ.get("MIXPREC_ALLOW_TF32") == "1"
        ):
            _prepare_tf32()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        # Preflight optional multiscale guards & C-phase imports BEFORE mutating runtime state.
        if any_shape:
            _MC.install_multiscale_compat()
        if phase == "c":
            _preflight_install_c_imports()
        # Install Trainer._train_step base hook BEFORE set_policy(new) so sync_elim / cuda_graph
        # wrap strictly on top (LIFO unwind restores cuda_graph -> sync_elim -> base hook -> orig!).
        _register_hook(phase, new)
        set_policy(new)
        sites = _install_c(_unwind_out=_c_unwinds) if phase == "c" else _install_nc(_unwind_out=_c_unwinds)
        _INSTALL_UNWINDS.extend(_c_unwinds)
        _INSTALLED_LISTENERS.extend(_added_listeners)
        _INSTALLED_PRE_LISTENERS.extend(_added_pre_listeners)
        _SAVED_PRECISION_FLAGS = _prec_snap
        _STATE.update(phase=phase, sites=sites)
    except BaseException:
        for _cb in reversed(_c_unwinds):
            try:
                _cb()
            except Exception:
                pass
        if "mixprec.cuda_graph_runner" in sys.modules:
            try:
                from . import cuda_graph_runner as _CGR_rb
                _CGR_rb.uninstall_cuda_graph_hooks()
            except Exception:
                pass
        if "mixprec.sync_elim" in sys.modules:
            try:
                from . import sync_elim as _SE_rb
                if not _prev_sync_elim_installed:
                    _SE_rb.uninstall()
                else:
                    _SE_rb._TRAINER_HOOKS_INSTALLED = _prev_se_trainer_hooks
            except Exception:
                pass
        while len(_INSTALL_UNWINDS) > _prev_install_unwinds_n:
            _cb = _INSTALL_UNWINDS.pop()
            try:
                _cb()
            except Exception:
                pass
        _unwind_tf32()
        if _trainer_mod_snap is not None and _trainer_attrs_snap is not None:
            try:
                (
                    _trainer_mod_snap.DistributedDataParallel,
                    _trainer_mod_snap.Trainer.__init__,
                    _trainer_mod_snap.Trainer._train_step,
                ) = _trainer_attrs_snap
            except Exception:
                pass
        _STATE["sync_elim_installed"] = _prev_sync_elim_installed
        if _STATE.get("c_sm120_csr_scatter_loaded", False) or "kernels.c_sm120_csr_scatter" in sys.modules:
            try:
                from kernels.c_sm120_csr_scatter import set_c_sm120_csr_scatter_enabled
                set_c_sm120_csr_scatter_enabled(_prev_csr_enabled)
            except Exception:
                pass
        _STATE["c_sm120_csr_scatter_loaded"] = _prev_csr_loaded
        _MC._rollback_guards(_prev_mc_guards)
        try:
            P._STATE["policy"] = _prev_p_policy
            for _unwind in (
                _apply_c_sm120_wgrad,
                _apply_c_sm120_silu,
                _apply_c_sm120_act_quant,
                _apply_c_sm120_recompute,
            ):
                try:
                    _unwind(_prev_p_policy)
                except Exception:
                    pass
        except Exception:
            pass
        # Restore exact pre-install precision flags LAST so cudnn.allow_tf32 is never clobbered!
        _STATE["native"] = bool(getattr(_prev_p_policy, "native_tf32", False))
        _restore_precision_flags(_prec_snap)
        del P._STATE["listeners"][_prev_listeners_n:]
        del P._STATE["pre_listeners"][_prev_pre_listeners_n:]
        P._STATE["phase"] = _prev_p_phase
        raise
    rank = os.environ.get("RANK", "0")
    print(f"MIXPREC_INSTALL rank={rank} phase={phase} policy=[{new.describe()}] tf32_contract={_STATE['tf32']} "
          f"native_tf32={_STATE['native']} "
          f"sites={len(sites)}: " + " | ".join(sites), flush=True)
    if not _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED = True
        owner = os.getpid()

        @atexit.register
        def _report():
            cur_phase = _STATE.get("phase")
            if os.getpid() == owner and cur_phase is not None:
                print(f"MIXPREC_SITES rank={rank} " + " ".join(f"{k}={v}" for k, v in sorted(COUNTS.items())),
                      flush=True)
                if cur_phase == "nc":
                    fb = _EDGE_FFN_FALLBACKS["bf16_fused_gate"]
                    if _STATE["bf16_edge_ffn_loaded"]:
                        from kernels.bf16_resident.edge_ffn import get_bf16_fused_gate_stats

                        st = get_bf16_fused_gate_stats()
                    else:
                        st = {"fwd": 0, "bwd": 0, "wout_fused": 0, "wout_triton": 0, "wout_cublaslt": 0, "wout_fallback": 0}
                    print(
                        f"E113_BF16_EDGE_FFN rank={rank} fwd={st['fwd']} bwd={st['bwd']} "
                        f"fallback={fb} wout_fused={st['wout_fused']} wout_triton={st['wout_triton']} "
                        f"wout_cublaslt={st['wout_cublaslt']} wout_fallback={st['wout_fallback']}",
                        flush=True,
                    )
                    afb = _ATTN_FALLBACKS["bf16_full"] + _ATTN_FALLBACKS["bf16_proj"]
                    if _STATE["bf16_attn_loaded"]:
                        from kernels.bf16_attention.nc_attn_block import get_bf16_attention_stats

                        ast = get_bf16_attention_stats()
                    else:
                        ast = {"bf16_full_fwd": 0, "bf16_full_bwd": 0, "bf16_proj_fwd": 0, "bf16_proj_bwd": 0}
                    print(
                        f"E113_BF16_ATTN rank={rank} full_fwd={ast['bf16_full_fwd']} full_bwd={ast['bf16_full_bwd']} "
                        f"proj_fwd={ast['bf16_proj_fwd']} proj_bwd={ast['bf16_proj_bwd']} fallback={afb}",
                        flush=True,
                    )
                    rfb = _REV_FALLBACKS["bf16"]
                    if _STATE["bf16_rev_loaded"]:
                        from kernels.bf16_rev_geo.rev_geo_blocks import get_bf16_rev_stats

                        rst = get_bf16_rev_stats()
                    else:
                        rst = {"fwd": 0, "bwd": 0}
                    print(
                        f"E113_BF16_REV rank={rank} fwd={rst['fwd']} bwd={rst['bwd']} fallback={rfb}",
                        flush=True,
                    )
                    gfb = _GEO_FALLBACKS["bf16_fused"] + _GEO_FALLBACKS["bf16_fused_fp32init"]
                    if _STATE["bf16_geo_loaded"]:
                        from kernels.bf16_rev_geo.rev_geo_blocks import get_bf16_geo_stats

                        gst = get_bf16_geo_stats()
                    else:
                        gst = {
                            "fused_plans": 0, "fused_fwd": 0, "fused_bwd": 0,
                            "fp32init_plans": 0, "fp32init_fwd": 0, "fp32init_bwd": 0,
                        }
                    print(
                        f"E113_BF16_GEO rank={rank} fused_plans={gst['fused_plans']} fused_fwd={gst['fused_fwd']} "
                        f"fused_bwd={gst['fused_bwd']} fp32init_plans={gst['fp32init_plans']} "
                        f"fp32init_fwd={gst['fp32init_fwd']} fp32init_bwd={gst['fp32init_bwd']} fallback={gfb}",
                        flush=True,
                    )
                elif cur_phase == "c":
                    efb = _C_EDGE_FFN_FALLBACKS["bf16_b2"]
                    rfb = _C_REV_FALLBACKS["bf16_b2"]
                    if _STATE["c_bf16_b2_loaded"]:
                        from kernels.c_bf16_b2.edge_ffn_c import get_c_bf16_b2_stats
                        from kernels.c_bf16_b2.rev_mlp_c import get_c_rev_bf16_b2_stats

                        est = get_c_bf16_b2_stats()
                        rst = get_c_rev_bf16_b2_stats()
                    else:
                        est = {
                            "c_bf16_b2_fwd": 0, "c_bf16_b2_b1": 0,
                            "c_bf16_b2_b2_from_b1": 0, "c_bf16_b2_b2_from_fwd": 0,
                        }
                        rst = {
                            "c_rev_bf16_b2_fwd": 0, "c_rev_bf16_b2_b1": 0,
                            "c_rev_bf16_b2_b2_from_b1": 0, "c_rev_bf16_b2_b2_from_fwd": 0,
                        }
                    print(
                        f"E113_C_BF16_B2 rank={rank} "
                        f"edge_fwd={est['c_bf16_b2_fwd']} edge_b1={est['c_bf16_b2_b1']} "
                        f"edge_b2_b1={est['c_bf16_b2_b2_from_b1']} edge_b2_fwd={est['c_bf16_b2_b2_from_fwd']} "
                        f"edge_fallback={efb} "
                        f"rev_fwd={rst['c_rev_bf16_b2_fwd']} rev_b1={rst['c_rev_bf16_b2_b1']} "
                        f"rev_b2_b1={rst['c_rev_bf16_b2_b2_from_b1']} rev_b2_fwd={rst['c_rev_bf16_b2_b2_from_fwd']} "
                        f"rev_fallback={rfb}",
                        flush=True,
                    )
                    afb = _C_ATTN_FALLBACKS["bf16_b2"]
                    if _STATE["c_bf16_attn_loaded"]:
                        from kernels.c_bf16_attn.attn_c import get_c_attn_bf16_b2_stats

                        ast = get_c_attn_bf16_b2_stats()
                    else:
                        ast = {
                            "c_attn_bf16_b2_fwd": 0, "c_attn_bf16_b2_b1": 0,
                            "c_attn_bf16_b2_b2_from_b1": 0, "c_attn_bf16_b2_b2_from_fwd": 0,
                        }
                    print(
                        f"E113_C_BF16_ATTN rank={rank} "
                        f"fwd={ast['c_attn_bf16_b2_fwd']} b1={ast['c_attn_bf16_b2_b1']} "
                        f"b2_b1={ast['c_attn_bf16_b2_b2_from_b1']} b2_fwd={ast['c_attn_bf16_b2_b2_from_fwd']} "
                        f"fallback={afb}",
                        flush=True,
                    )
                    if _STATE["c_bf16c_attn_loaded"]:
                        from kernels.c_bf16c_attn.attn_bf16c import get_c_attn_bf16c_stats

                        kst = get_c_attn_bf16c_stats()
                        kfb = sum(v for k, v in _C_ATTN_FALLBACKS.items() if str(k).startswith("bf16_centered"))
                        print(
                            f"E113_C_BF16C_ATTN rank={rank} "
                            f"fwd={kst['c_attn_bf16c_fwd']} b1={kst['c_attn_bf16c_b1']} "
                            f"b2_b1={kst['c_attn_bf16c_b2_from_b1']} b2_fwd={kst['c_attn_bf16c_b2_from_fwd']} "
                            f"fallback={kfb}",
                            flush=True,
                        )
                    if _STATE["c_sm120_attn_proj_loaded"]:
                        from kernels.c_sm120_gemm_attn import get_sm120_attn_proj_stats
                        sst = get_sm120_attn_proj_stats()
                        print(
                            f"E113_C_SM120_ATTN_PROJ rank={rank} "
                            f"smallm={sst['smallm_tf32']} out_nt={sst['attn_out_nt_fused']} "
                            f"out_nn={sst['attn_out_nn_fused']} qkv_tf32={sst['attn_qkv_tf32']} "
                            f"qkv_bf16={sst['attn_qkv_bf16']} qkv_bwd={sst['attn_qkv_bwd_fused']} "
                            f"fallback={sst['fallback']}",
                            flush=True,
                        )
                    if _STATE["c_sm120_attn_fwd_b1_loaded"]:
                        from kernels.c_sm120_attn_fwd_b1 import get_sm120_attn_fwd_b1_stats
                        fst = get_sm120_attn_fwd_b1_stats()
                        print(
                            f"E113_C_SM120_ATTN_FWD_B1 rank={rank} "
                            f"fwd={fst.get('fwd', 0)} b1={fst.get('b1', 0)} "
                            f"fallback={fst.get('fallback', 0)}",
                            flush=True,
                        )
                    if _STATE.get("c_sm120_attn_b2_loaded"):
                        from kernels.c_sm120_attn_b2 import get_sm120_attn_b2_stats
                        ab2 = get_sm120_attn_b2_stats()
                        print(f"E113_C_SM120_ATTN_B2 rank={rank} b2={ab2.get('b2',0)} b1_b2={ab2.get('b1_b2',0)} fallback={ab2.get('fallback',0)}", flush=True)
                    if _STATE.get("c_sm120_sm_sched_mode", "none") != "none":
                        from kernels.c_sm120_sm_sched import get_sm120_sm_sched_stats
                        sch = get_sm120_sm_sched_stats()
                        print(
                            f"E113_C_SM120_SM_SCHED rank={rank} mode={_STATE['c_sm120_sm_sched_mode']} "
                            f"scope={_STATE.get('c_sm120_sm_sched_scope','attn')} "
                            f"primary_sms={_STATE.get('c_sm120_sm_sched_primary_sms',64)} "
                            f"defer_b1={int(_STATE.get('c_sm120_sm_sched_defer_b1',False))} "
                            f"stream_wgrad={sch.get('stream_wgrad',0)} gctx_wgrad={sch.get('gctx_wgrad',0)} "
                            f"joins={sch.get('joins',0)} "
                            f"attn={sch.get('site_attn',0)} attn_extra={sch.get('site_attn_extra',0)} "
                            f"edge={sch.get('site_edge',0)} rev={sch.get('site_rev',0)} "
                            f"geo={sch.get('site_geo',0)} node={sch.get('site_node',0)}",
                            flush=True,
                        )
                    if _STATE["c_b2_precise_loaded"]:
                        from kernels.c_b2_precise.edge_ffn_precise import get_c_edge_b2_precise_stats
                        from kernels.c_b2_precise.rev_mlp_precise import get_c_rev_b2_precise_stats

                        epst = get_c_edge_b2_precise_stats()
                        rpst = get_c_rev_b2_precise_stats()
                        epfb = sum(v for k, v in _C_EDGE_FFN_FALLBACKS.items() if str(k).startswith("b2_"))
                        rpfb = _C_REV_FALLBACKS["b2_precise"]
                        print(
                            f"E113_C_B2_PRECISE rank={rank} "
                            f"edge_fwd={epst['c_edge_b2_precise_fwd']} edge_b1={epst['c_edge_b2_precise_b1']} "
                            f"edge_b2_b1={epst['c_edge_b2_precise_b2_from_b1']} edge_b2_fwd={epst['c_edge_b2_precise_b2_from_fwd']} "
                            f"edge_fallback={epfb} "
                            f"rev_fwd={rpst['c_rev_b2_precise_fwd']} rev_b1={rpst['c_rev_b2_precise_b1']} "
                            f"rev_b2_b1={rpst['c_rev_b2_precise_b2_from_b1']} rev_b2_fwd={rpst['c_rev_b2_precise_b2_from_fwd']} "
                            f"rev_fallback={rpfb}",
                            flush=True,
                        )
                    if _STATE["c_rev_fusion_loaded"]:
                        from kernels.c_rev_fusion import format_c_rev_fusion_stats

                        rfb = _C_REV_FALLBACKS["b2_fused_ln_tf32dg_bf16wg"]
                        print(format_c_rev_fusion_stats(rank=rank, fallback=rfb), flush=True)
                    if _STATE["c_geo_node_b2_loaded"]:
                        from kernels.c_geo_node_b2 import format_c_geo_b2_stats, format_c_node_ffn_stats

                        nfb = sum(_C_NODE_FFN_FALLBACKS.values())
                        gfb = sum(_C_GEO_FALLBACKS.values())
                        print(format_c_node_ffn_stats(rank=rank, fallback=nfb), flush=True)
                        print(format_c_geo_b2_stats(rank=rank, fallback=gfb), flush=True)
                    if _STATE.get("c_sm120_wgrad_loaded", False):
                        from kernels.c_sm120_gemm_wgrad import SM120_WGRAD_COUNTS

                        _mx_extra = ""
                        if (
                            SM120_WGRAD_COUNTS["pure_mxfp8_s"]
                            or SM120_WGRAD_COUNTS["pure_mxfp8_b1"]
                            or SM120_WGRAD_COUNTS["pure_mxfp8_dual"]
                            or SM120_WGRAD_COUNTS["fp8_prequant_dual"]
                            or SM120_WGRAD_COUNTS["fp8_prequant_s"]
                            or SM120_WGRAD_COUNTS["fp8_prequant_b1"]
                        ):
                            from kernels.c_sm120_gemm_wgrad_fp8 import SM120_WGRAD_FP8_COUNTS
                            _mx_extra = (
                                f" pure_mxfp8_s={SM120_WGRAD_COUNTS['pure_mxfp8_s']}"
                                f" pure_mxfp8_b1={SM120_WGRAD_COUNTS['pure_mxfp8_b1']}"
                                f" pure_mxfp8_dual={SM120_WGRAD_COUNTS['pure_mxfp8_dual']}"
                                f" fp8_pq_s={SM120_WGRAD_COUNTS['fp8_prequant_s']}"
                                f" fp8_pq_b1={SM120_WGRAD_COUNTS['fp8_prequant_b1']}"
                                f" fp8_pq_dual={SM120_WGRAD_COUNTS['fp8_prequant_dual']}"
                                f" q_bf16={SM120_WGRAD_FP8_COUNTS['q_bf16']}"
                                f" q_f32={SM120_WGRAD_FP8_COUNTS['q_f32']}"
                            )
                        print(
                            f"E113_C_SM120_WGRAD rank={rank} "
                            f"single={SM120_WGRAD_COUNTS['single']} "
                            f"accum_b1={SM120_WGRAD_COUNTS['accum_b1']} "
                            f"dual={SM120_WGRAD_COUNTS['dual']}"
                            f"{_mx_extra} "
                            f"fallback={SM120_WGRAD_COUNTS['fallback']}",
                            flush=True,
                        )
                        from kernels.c_sm120_gemm_wgrad import get_sm120_beta1_grad_accum_stats
                        _b1_st = get_sm120_beta1_grad_accum_stats()
                        print(f"E113_C_SM120_BETA1_ACCUM rank={rank} popped={_b1_st.get('popped', 0)}", flush=True)
                    if _STATE.get("c_sm120_csr_scatter_loaded", False):
                        from kernels.c_sm120_csr_scatter import get_c_sm120_csr_scatter_stats
                        _csr_st = get_c_sm120_csr_scatter_stats()
                        print(f"E113_C_SM120_CSR_SCATTER rank={rank} calls={_csr_st.get('calls', 0)} fallback={_csr_st.get('fallback', 0)} validated_hit={_csr_st.get('validated_hit', 0)} validated_miss={_csr_st.get('validated_miss', 0)}", flush=True)
                    if _STATE.get("c_sm120_swiglu_loaded", False):
                        from kernels.c_sm120_gemm_swiglu import format_sm120_swiglu_stats

                        print(format_sm120_swiglu_stats(rank=rank), flush=True)
                    if _STATE.get("c_sm120_recompute_loaded", False):
                        from kernels.c_sm120_gemm_recompute import format_sm120_recompute_stats

                        print(format_sm120_recompute_stats(rank=rank), flush=True)
                    if _STATE.get("c_sm120_silu_loaded", False):
                        from kernels.c_sm120_gemm_silu import format_c_sm120_silu_stats

                        print(format_c_sm120_silu_stats(rank=rank), flush=True)

    return new
