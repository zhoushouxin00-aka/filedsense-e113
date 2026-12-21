"""Strict-FP32 SM120 force-grad B1 scope and pure-functional 15-block C Grouped Geometry (F + B1 + B2)."""

from __future__ import annotations

import ast
import atexit
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
import inspect
import os

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.modules import module as module_api

from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded
from ..rms_norm.statistic_terminal_kernels import _ensure_exact_rms_lib
from ..shape_routes import enabled as shape_routes_enabled
from .unpadded_c_attention import (
    c_linear_bias_residual,
    c_linear_exact,
    c_linear_weight_bias,
    ensure_c_unpadded_loaded,
)


IN_FORCE_GRAD_B1: ContextVar[bool] = ContextVar("e113_in_force_grad_b1", default=False)

_FP32_EPS = float(torch.finfo(torch.float32).eps)
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_BLOCKS = 15
_WIDTH = 256
_PREP_NAME = "_e113_c_geometry_group_prepare"
_RUN_NAME = "_e113_c_geometry_group_run"
_PLAN_VAR = "_e113_c_geo_group_plan"


def _strict_fp32() -> bool:
    if torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda"):
        return False
    prec = torch.get_float32_matmul_precision()
    if torch.backends.cuda.matmul.allow_tf32:
        return prec in ("high", "highest")
    return prec == "highest"


@contextmanager
def _temporary_strict_fp32_matmul():
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    if not prev_matmul and not prev_cudnn:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _dense_aligned_fp32(t: torch.Tensor, device: torch.device) -> bool:
    return (
        type(t) in (torch.Tensor, nn.Parameter)
        and t.device == device
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.is_conj()
        and not t.is_neg()
        and not t._is_zerotensor()
        and t.data_ptr() % 16 == 0
    )


def _no_module_hooks(module: nn.Module) -> bool:
    for sub in module.modules():
        if any(getattr(sub, h, None) for h in _HOOKS):
            return False
    return not any(getattr(module_api, f"_global{h}", None) for h in _HOOKS)


# =============================================================================
# Pure-Functional 15-Block C Grouped Geometry (F + B1 + B2) using C++ Autograd
# =============================================================================
@dataclass
class CGeometryGroupPlan:
    p_slices: list[torch.Tensor | None]
    p_init_detached: torch.Tensor | None
    strict_fp32_geo: bool = False
    group_handle: torch.Tensor | None = None


def prepare_c_geometry_group(processor, initial: torch.Tensor) -> CGeometryGroupPlan | None:
    if (
        not processor.training
        or not torch.is_grad_enabled()
        or not _strict_fp32()
        or type(initial) is not torch.Tensor
        or not initial.is_cuda
        or initial.ndim != 2
        or initial.shape[1] != _WIDTH
        or initial.shape[0] < 1
        or not initial.requires_grad
        or not _dense_aligned_fp32(initial, initial.device)
        or processor.recipe != "pet"
        or processor.sequence != "SFR-DFR"
        or processor.attention_kernel not in ("math", "sdpa")
        or processor.num_gnn_blocks != 16
        or len(processor.geometry_fusion) != _BLOCKS
        or torch.cuda.is_current_stream_capturing()
        or not ensure_c_unpadded_loaded()
        or not ensure_c_pointwise_loaded()
    ):
        return None

    device = initial.device
    w_inits = []
    biases = []
    for unit in processor.geometry_fusion:
        if type(unit) is not nn.Sequential or len(unit) != 3 or not _no_module_hooks(unit):
            return None
        first, act, second = unit
        if (
            type(first) is not nn.Linear
            or type(act) is not nn.SiLU
            or type(second) is not nn.Linear
            or act.inplace
            or (first.in_features, first.out_features) != (2 * _WIDTH, _WIDTH)
            or (second.in_features, second.out_features) != (_WIDTH, _WIDTH)
            or first.bias is None
            or second.bias is None
            or not _dense_aligned_fp32(first.weight, device)
            or not _dense_aligned_fp32(first.bias, device)
            or not _dense_aligned_fp32(second.weight, device)
            or not _dense_aligned_fp32(second.bias, device)
        ):
            return None
        w_inits.append(first.weight.narrow(1, 0, _WIDTH))
        biases.append(first.bias)

    w_init_stacked = torch.cat(w_inits, dim=0)
    b_stacked = torch.cat(biases, dim=0)
    strict_fp32_geo = any(
        getattr(u[0], "_e113_strict_fp32_linear", False) or getattr(u[2], "_e113_strict_fp32_linear", False)
        for u in processor.geometry_fusion
    )
    if strict_fp32_geo:
        with _temporary_strict_fp32_matmul():
            p_init_all = F.linear(initial, w_init_stacked, b_stacked).contiguous()
    else:
        p_init_all = c_linear_weight_bias(initial, w_init_stacked, b_stacked).contiguous()
    p_init_detached = p_init_all.detach()
    use_tier1_geo = (
        not strict_fp32_geo
        and torch.backends.cuda.matmul.allow_tf32
        and hasattr(torch.ops.e113_unpadded_c, "get_megakernel2_mode")
        and torch.ops.e113_unpadded_c.get_megakernel2_mode() == 1
        and hasattr(torch.ops.e113_unpadded_c, "c_split15_tier1_autograd")
    )
    if use_tier1_geo:
        outs = list(torch.ops.e113_unpadded_c.c_split15_tier1_autograd(p_init_all))
        return CGeometryGroupPlan(
            p_slices=outs[:_BLOCKS],
            p_init_detached=p_init_detached,
            strict_fp32_geo=False,
            group_handle=outs[_BLOCKS],
        )
    p_slices = list(torch.ops.e113_unpadded_c.c_split15_autograd(p_init_all))
    return CGeometryGroupPlan(p_slices=p_slices, p_init_detached=p_init_detached, strict_fp32_geo=strict_fp32_geo)


def run_c_geometry_block(
    processor,
    plan: CGeometryGroupPlan | None,
    block_idx: int,
    initial: torch.Tensor,
    messages: torch.Tensor,
) -> torch.Tensor:
    unit = processor.geometry_fusion[block_idx]
    if (
        plan is None
        or plan.p_init_detached is None
        or plan.p_slices[block_idx] is None
        or type(messages) is not torch.Tensor
        or messages.shape != initial.shape
        or not _dense_aligned_fp32(messages, initial.device)
    ):
        return unit(torch.cat((initial, messages), dim=-1))

    first, _, second = unit
    p_slice = plan.p_slices[block_idx]
    plan.p_slices[block_idx] = None
    p_init_detached = plan.p_init_detached
    group_handle = plan.group_handle
    if block_idx == _BLOCKS - 1:
        plan.p_init_detached = None
        plan.group_handle = None

    w_msg = first.weight.narrow(1, _WIDTH, _WIDTH)
    if group_handle is not None:
        return torch.ops.e113_unpadded_c.c_geo_block_tier1_autograd(
            p_slice, messages, w_msg, second.weight, second.bias, group_handle, block_idx
        )
    if plan.strict_fp32_geo:
        with _temporary_strict_fp32_matmul():
            p_msg = F.linear(messages, w_msg, None).contiguous()
    else:
        p_msg = c_linear_weight_bias(messages, w_msg, None).contiguous()
    hidden = torch.ops.e113_unpadded_c.c_geo_add_silu_autograd(
        p_slice, p_msg, p_init_detached, block_idx
    )
    return c_linear_exact(hidden, second)


def c_reverse_prep_ln_mk2(
    reverse_fusion: nn.Module,
    baseline: torch.Tensor,
    edges: torch.Tensor,
    reverse: torch.Tensor,
    valid: torch.Tensor,
    cutoff: torch.Tensor,
    *,
    verified: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not verified
        or not reverse_fusion.training
        or not torch.is_grad_enabled()
        or not _strict_fp32()
        or shape_routes_enabled()
        or not torch.backends.cuda.matmul.allow_tf32
        or not ensure_c_unpadded_loaded()
        or not hasattr(torch.ops.e113_unpadded_c, "c_reverse_prep_ln_mk2_autograd")
        or torch.ops.e113_unpadded_c.get_megakernel2_mode() != 1
    ):
        return None
    norm = reverse_fusion.norm
    if (
        type(norm) is not nn.LayerNorm
        or tuple(norm.normalized_shape) != (512,)
        or not norm.elementwise_affine
        or norm.weight is None
        or norm.bias is None
        or not _no_module_hooks(norm)
    ):
        return None
    dev = edges.device
    if (
        not edges.is_cuda
        or edges.ndim != 2
        or edges.shape[1] != 256
        or not (0 < edges.shape[0] < 2**31 - 1024)
        or baseline.shape != edges.shape
        or type(cutoff) is not torch.Tensor
        or cutoff.device != dev
        or cutoff.dtype != torch.float32
        or not cutoff.is_contiguous()
        or cutoff.shape != (edges.shape[0],)
        or type(reverse) is not torch.Tensor
        or reverse.device != dev
        or reverse.dtype != torch.int64
        or not reverse.is_contiguous()
        or reverse.shape != (edges.shape[0],)
        or type(valid) is not torch.Tensor
        or valid.device != dev
        or valid.dtype != torch.bool
        or not valid.is_contiguous()
        or valid.shape != (edges.shape[0],)
        or not all(_dense_aligned_fp32(t, dev) for t in (edges, baseline, norm.weight, norm.bias))
    ):
        return None
    return torch.ops.e113_unpadded_c.c_reverse_prep_ln_mk2_autograd(
        edges,
        baseline,
        cutoff,
        reverse,
        valid,
        norm.weight,
        norm.bias,
        float(norm.eps),
    )


def c_reverse_fusion_full_mk2(
    reverse_fusion: nn.Module,
    baseline: torch.Tensor,
    edges: torch.Tensor,
    reverse: torch.Tensor,
    valid: torch.Tensor,
    cutoff: torch.Tensor,
    *,
    verified: bool = False,
) -> torch.Tensor | None:
    if (
        not verified
        or not reverse_fusion.training
        or not torch.is_grad_enabled()
        or not _strict_fp32()
        or shape_routes_enabled()
        or not torch.backends.cuda.matmul.allow_tf32
        or not ensure_c_unpadded_loaded()
        or not hasattr(torch.ops.e113_unpadded_c, "c_reverse_fusion_full_mk2_autograd")
        or torch.ops.e113_unpadded_c.get_megakernel2_mode() not in (1, 2)
    ):
        return None
    norm = reverse_fusion.norm
    mlp = reverse_fusion.mlp
    if (
        type(norm) is not nn.LayerNorm
        or tuple(norm.normalized_shape) != (512,)
        or not norm.elementwise_affine
        or norm.weight is None
        or norm.bias is None
        or type(mlp) is not nn.Sequential
        or len(mlp) != 3
        or type(mlp[0]) is not nn.Linear
        or type(mlp[1]) is not nn.SiLU
        or mlp[1].inplace
        or type(mlp[2]) is not nn.Linear
        or any(getattr(m, "_e113_strict_fp32_linear", False) for m in (mlp[0], mlp[2]))
        or mlp[0].bias is None
        or mlp[2].bias is None
        or (mlp[0].out_features, mlp[0].in_features) != (512, 512)
        or (mlp[2].out_features, mlp[2].in_features) != (256, 512)
        or not _no_module_hooks(reverse_fusion)
    ):
        return None
    dev = edges.device
    if (
        not edges.is_cuda
        or edges.ndim != 2
        or edges.shape[1] != 256
        or not (0 < edges.shape[0] < 2**31 - 1024)
        or baseline.shape != edges.shape
        or type(cutoff) is not torch.Tensor
        or cutoff.device != dev
        or cutoff.dtype != torch.float32
        or not cutoff.is_contiguous()
        or cutoff.shape != (edges.shape[0],)
        or type(reverse) is not torch.Tensor
        or reverse.device != dev
        or reverse.dtype != torch.int64
        or not reverse.is_contiguous()
        or reverse.shape != (edges.shape[0],)
        or type(valid) is not torch.Tensor
        or valid.device != dev
        or valid.dtype != torch.bool
        or not valid.is_contiguous()
        or valid.shape != (edges.shape[0],)
        or not all(
            _dense_aligned_fp32(t, dev)
            for t in (
                edges,
                baseline,
                norm.weight,
                norm.bias,
                mlp[0].weight,
                mlp[0].bias,
                mlp[2].weight,
                mlp[2].bias,
            )
        )
    ):
        return None
    if (
        torch.ops.e113_unpadded_c.get_megakernel2_mode() == 1
        and hasattr(torch.ops.e113_unpadded_c, "c_reverse_fusion_tier1_autograd")
    ):
        return torch.ops.e113_unpadded_c.c_reverse_fusion_tier1_autograd(
            edges,
            baseline,
            cutoff,
            reverse,
            valid,
            norm.weight,
            norm.bias,
            mlp[0].weight,
            mlp[0].bias,
            mlp[2].weight,
            mlp[2].bias,
            float(norm.eps),
        )
    return torch.ops.e113_unpadded_c.c_reverse_fusion_full_mk2_autograd(
        edges,
        baseline,
        cutoff,
        reverse,
        valid,
        norm.weight,
        norm.bias,
        mlp[0].weight,
        mlp[0].bias,
        mlp[2].weight,
        mlp[2].bias,
        float(norm.eps),
    )


def c_reverse_mlp_residual(reverse_fusion: nn.Module, normalized: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    mlp = reverse_fusion.mlp
    if (
        reverse_fusion.training
        and torch.is_grad_enabled()
        and _strict_fp32()
        and type(mlp) is nn.Sequential
        and len(mlp) == 3
        and type(mlp[0]) is nn.Linear
        and type(mlp[2]) is nn.Linear
        and _no_module_hooks(mlp)
        and ensure_c_unpadded_loaded()
    ):
        if (
            torch.backends.cuda.matmul.allow_tf32
            and hasattr(torch.ops.e113_unpadded_c, "get_megakernel2_mode")
            and torch.ops.e113_unpadded_c.get_megakernel2_mode() in (1, 2)
            and not any(getattr(m, "_e113_strict_fp32_linear", False) for m in (mlp[0], mlp[2]))
            and not shape_routes_enabled()
            and type(mlp[1]) is nn.SiLU
            and not mlp[1].inplace
            and mlp[0].bias is not None
            and mlp[2].bias is not None
            and normalized.is_cuda
            and residual.is_cuda
            and normalized.dtype == torch.float32
            and residual.dtype == torch.float32
            and normalized.ndim == 2
            and residual.ndim == 2
            and normalized.shape[0] == residual.shape[0]
            and normalized.shape[0] > 0
            and (mlp[0].out_features, mlp[0].in_features) == (512, 512)
            and (mlp[2].out_features, mlp[2].in_features) == (256, 512)
            and normalized.shape[1] == 512
            and residual.shape[1] == 256
            and all(
                _dense_aligned_fp32(p, normalized.device)
                for p in (mlp[0].weight, mlp[0].bias, mlp[2].weight, mlp[2].bias)
            )
        ):
            mk2_mode = torch.ops.e113_unpadded_c.get_megakernel2_mode()
            if mk2_mode == 1 and hasattr(torch.ops.e113_unpadded_c, "c_reverse_mlp_residual_tier1_autograd"):
                return torch.ops.e113_unpadded_c.c_reverse_mlp_residual_tier1_autograd(
                    normalized, mlp[0].weight, mlp[0].bias, mlp[2].weight, mlp[2].bias, residual
                )
            if mk2_mode == 2:
                return torch.ops.e113_unpadded_c.c_reverse_mlp_residual_mk2_autograd(
                    normalized, mlp[0].weight, mlp[0].bias, mlp[2].weight, mlp[2].bias, residual
                )
        h = mlp[1](c_linear_exact(normalized, mlp[0]))
        return c_linear_bias_residual(h, mlp[2], residual)
    return residual + mlp(normalized)


def _c_ffn_branch_residual(fallback_fn, ffn_module: nn.Module, x: torch.Tensor, *, is_edge: bool) -> torch.Tensor:
    norm_mod = ffn_module.edge_norm if is_edge else ffn_module.node_norm
    branch = ffn_module.edge if is_edge else ffn_module.node
    gate_fn = branch.forward.__globals__.get("_e113_kernel_gate")
    if (
        gate_fn is not None
        and ffn_module.training
        and torch.is_grad_enabled()
        and _strict_fp32()
        and getattr(branch, "is_swiglu", False)
        and type(branch.w_in) is nn.Linear
        and type(branch.w_out) is nn.Linear
        and _no_module_hooks(norm_mod)
        and _no_module_hooks(branch)
        and ensure_c_unpadded_loaded()
    ):
        width = 256 if is_edge else 1024
        hidden = 512 if is_edge else 2048
        if (
            torch.backends.cuda.matmul.allow_tf32
            and hasattr(torch.ops.e113_unpadded_c, "get_megakernel2_mode")
            and torch.ops.e113_unpadded_c.get_megakernel2_mode() in (1, 2)
            and not getattr(branch, "standard_swiglu", True)
            and type(norm_mod) is nn.RMSNorm
            and tuple(norm_mod.normalized_shape) == (width,)
            and norm_mod.weight is not None
            and not shape_routes_enabled()
            and x.is_cuda
            and x.dtype == torch.float32
            and x.ndim == 2
            and x.shape[1] == width
            and 0 < x.numel() < 2**31 - 1024
            and branch.w_in.bias is not None
            and branch.w_out.bias is not None
            and branch.w_in.weight.shape == (2 * hidden, width)
            and branch.w_out.weight.shape == (width, hidden)
            and all(
                _dense_aligned_fp32(p, x.device)
                for p in (
                    norm_mod.weight,
                    branch.w_in.weight,
                    branch.w_in.bias,
                    branch.w_out.weight,
                    branch.w_out.bias,
                )
            )
        ):
            eps_val = _FP32_EPS if norm_mod.eps is None else float(norm_mod.eps)
            mk2_mode = torch.ops.e113_unpadded_c.get_megakernel2_mode()
            if mk2_mode == 1 and hasattr(torch.ops.e113_unpadded_c, "c_ffn_tier1_full_autograd"):
                return torch.ops.e113_unpadded_c.c_ffn_tier1_full_autograd(
                    x,
                    norm_mod.weight,
                    branch.w_in.weight,
                    branch.w_in.bias,
                    branch.w_out.weight,
                    branch.w_out.bias,
                    eps_val,
                )
            if mk2_mode == 1 and _ensure_exact_rms_lib():
                x_c = x.contiguous()
                if (x_c.data_ptr() & 15) == 0:
                    normed_token, inv_rms_det, x_link = (
                        torch.ops.e113_c_rms_input_exact.rms_inv_only_skip_autograd(
                            x_c, norm_mod.weight, eps_val
                        )
                    )
                    return torch.ops.e113_unpadded_c.c_ffn_fused_tier1_autograd(
                        normed_token,
                        x_c.detach(),
                        inv_rms_det,
                        norm_mod.weight.detach(),
                        branch.w_in.weight,
                        branch.w_in.bias,
                        branch.w_out.weight,
                        branch.w_out.bias,
                        x_link,
                    )
            elif mk2_mode == 2:
                return torch.ops.e113_unpadded_c.c_ffn_branch_mk2_autograd(
                    x,
                    norm_mod.weight,
                    branch.w_in.weight,
                    branch.w_in.bias,
                    branch.w_out.weight,
                    branch.w_out.bias,
                    eps_val,
                )
        normed = None
        x_link = x
        if (
            type(norm_mod) is nn.RMSNorm
            and norm_mod.normalized_shape in ((256,), (1024,))
            and norm_mod.weight is not None
            and not shape_routes_enabled()
            and x.is_cuda
            and x.dtype == torch.float32
            and x.ndim == 2
            and 0 < x.numel() < 2**31 - 1024
            and (norm_mod.weight.data_ptr() & 15) == 0
            and _ensure_exact_rms_lib()
        ):
            x_c = x.contiguous()
            if (x_c.data_ptr() & 15) == 0:
                eps_val = _FP32_EPS if norm_mod.eps is None else float(norm_mod.eps)
                normed, x_link = torch.ops.e113_c_rms_input_exact.rms_input_skip_autograd(
                    x_c, norm_mod.weight, eps_val
                )
        if normed is None:
            normed = norm_mod(x)
        pre = c_linear_exact(normed, branch.w_in)
        gated = gate_fn(pre, branch.standard_swiglu)
        return c_linear_bias_residual(gated, branch.w_out, x_link)
    return fallback_fn(ffn_module, x)


def c_ffn_edge_residual_override(fallback_fn, ffn_module: nn.Module, edges: torch.Tensor) -> torch.Tensor:
    return _c_ffn_branch_residual(fallback_fn, ffn_module, edges, is_edge=True)


def c_ffn_node_residual_override(fallback_fn, ffn_module: nn.Module, nodes: torch.Tensor) -> torch.Tensor:
    return _c_ffn_branch_residual(fallback_fn, ffn_module, nodes, is_edge=False)


def c_pointwise_ffn_pair_tier1_override(
    ffn_module: nn.Module, nodes: torch.Tensor, edges: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not ffn_module.training
        or not torch.is_grad_enabled()
        or not _strict_fp32()
        or not torch.backends.cuda.matmul.allow_tf32
        or shape_routes_enabled()
        or not nodes.is_cuda
        or edges.device != nodes.device
        or nodes.dtype != torch.float32
        or edges.dtype != torch.float32
        or nodes.ndim != 2
        or edges.ndim != 2
        or nodes.shape[1] != 1024
        or edges.shape[1] != 256
        or not (0 < nodes.numel() < 2**31 - 1024)
        or not (0 < edges.numel() < 2**31 - 1024)
        or not ensure_c_unpadded_loaded()
        or not hasattr(torch.ops.e113_unpadded_c, "c_pointwise_ffn_dual_stream_tier1_autograd")
        or torch.ops.e113_unpadded_c.get_megakernel2_mode() != 1
    ):
        return None
    n_norm, e_norm = ffn_module.node_norm, ffn_module.edge_norm
    n_br, e_br = ffn_module.node, ffn_module.edge
    gate_fn = n_br.forward.__globals__.get("_e113_kernel_gate")
    dev = nodes.device
    if (
        gate_fn is None
        or type(n_norm) is not nn.RMSNorm
        or type(e_norm) is not nn.RMSNorm
        or tuple(n_norm.normalized_shape) != (1024,)
        or tuple(e_norm.normalized_shape) != (256,)
        or n_norm.weight is None
        or e_norm.weight is None
        or not getattr(n_br, "is_swiglu", False)
        or not getattr(e_br, "is_swiglu", False)
        or getattr(n_br, "standard_swiglu", True)
        or getattr(e_br, "standard_swiglu", True)
        or type(n_br.w_in) is not nn.Linear
        or type(n_br.w_out) is not nn.Linear
        or type(e_br.w_in) is not nn.Linear
        or type(e_br.w_out) is not nn.Linear
        or n_br.w_in.bias is None
        or n_br.w_out.bias is None
        or e_br.w_in.bias is None
        or e_br.w_out.bias is None
        or n_br.w_in.weight.shape != (4096, 1024)
        or n_br.w_out.weight.shape != (1024, 2048)
        or e_br.w_in.weight.shape != (1024, 256)
        or e_br.w_out.weight.shape != (256, 512)
        or not all(
            _dense_aligned_fp32(p, dev)
            for p in (
                n_norm.weight, n_br.w_in.weight, n_br.w_in.bias, n_br.w_out.weight, n_br.w_out.bias,
                e_norm.weight, e_br.w_in.weight, e_br.w_in.bias, e_br.w_out.weight, e_br.w_out.bias,
            )
        )
        or not _no_module_hooks(n_norm)
        or not _no_module_hooks(e_norm)
        or not _no_module_hooks(n_br)
        or not _no_module_hooks(e_br)
    ):
        return None
    node_eps = _FP32_EPS if n_norm.eps is None else float(n_norm.eps)
    edge_eps = _FP32_EPS if e_norm.eps is None else float(e_norm.eps)
    return torch.ops.e113_unpadded_c.c_pointwise_ffn_dual_stream_tier1_autograd(
        nodes,
        edges,
        n_norm.weight,
        n_br.w_in.weight,
        n_br.w_in.bias,
        n_br.w_out.weight,
        n_br.w_out.bias,
        e_norm.weight,
        e_br.w_in.weight,
        e_br.w_in.bias,
        e_br.w_out.weight,
        e_br.w_out.bias,
        node_eps,
        edge_eps,
    )


def _patched_processor_tree(function):
    from ..geometry_cat_adjoint.install import _G_PACK, _active_tree

    tree, first = _active_tree(function)
    (definition,) = tree.body

    inserted = False
    for idx, stmt in enumerate(definition.body):
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt) == "messages = initial":
            prep_stmt = ast.parse(f"{_PLAN_VAR} = {_PREP_NAME}(self, initial)").body[0]
            definition.body.insert(idx + 1, ast.copy_location(prep_stmt, stmt))
            inserted = True
            break
    if not inserted:
        raise RuntimeError("Could not find `messages = initial` in LocalRecipeProcessor.forward")

    replaced = 0
    for parent in ast.walk(tree):
        for field_name, value in ast.iter_fields(parent):
            if isinstance(value, ast.Call) and ast.unparse(value) == _G_PACK:
                call_stmt = ast.parse(
                    f"{_RUN_NAME}(self, {_PLAN_VAR}, i - 1, initial, messages)",
                    mode="eval",
                ).body
                setattr(parent, field_name, ast.copy_location(call_stmt, value))
                replaced += 1
    if replaced != 1:
        raise RuntimeError(f"Expected 1 geometry fusion call site, found {replaced}")
    return tree, first


def _prepare_with_counts(processor, initial, *, counts: Counter):
    plan = prepare_c_geometry_group(processor, initial)
    counts["plans" if plan is not None else "plan_fallbacks"] += 1
    return plan


def _run_with_counts(processor, plan, block_idx, initial, messages, *, counts: Counter):
    active = (
        plan is not None
        and plan.p_init_detached is not None
        and plan.p_slices[block_idx] is not None
        and type(messages) is torch.Tensor
        and messages.shape == initial.shape
        and _dense_aligned_fp32(messages, initial.device)
    )
    counts["active_blocks" if active else "fallback_blocks"] += 1
    return run_c_geometry_block(processor, plan, block_idx, initial, messages)


def install_c_fast_blocks(*, report: bool = True, shape_sites: bool = False) -> None:
    """Install IN_FORCE_GRAD_B1 scope and 15-block C Grouped Geometry."""
    from orb_models.forcefield import conservative_regressor
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
    from ..final_edge_tail.install import _compile
    from ..integration import _add_operator_sites
    from ..shape_routes import operator_site

    if not ensure_c_unpadded_loaded() or not ensure_c_pointwise_loaded():
        raise RuntimeError("Required C unpadded and pointwise native libraries are missing")

    # 1. Mark ConservativeForcefieldRegressor force-gradient B1 scope
    orig_compute_grad = conservative_regressor.compute_gradient_forces_and_stress
    if not getattr(orig_compute_grad, "_e113_force_b1_scoped", False):
        @wraps(orig_compute_grad)
        def scoped_compute_grad(*args, **kwargs):
            if kwargs.get("training", False) and torch.is_grad_enabled():
                token = IN_FORCE_GRAD_B1.set(True)
                has_rms = _ensure_exact_rms_lib()
                torch.ops.e113_unpadded_c.set_in_force_grad_b1(True)
                if has_rms:
                    torch.ops.e113_c_rms_input_exact.set_in_force_grad_b1(True)
                try:
                    return orig_compute_grad(*args, **kwargs)
                finally:
                    if has_rms:
                        torch.ops.e113_c_rms_input_exact.set_in_force_grad_b1(False)
                    torch.ops.e113_unpadded_c.set_in_force_grad_b1(False)
                    IN_FORCE_GRAD_B1.reset(token)
            return orig_compute_grad(*args, **kwargs)

        scoped_compute_grad._e113_force_b1_scoped = True
        conservative_regressor.compute_gradient_forces_and_stress = scoped_compute_grad

    # 2. Install 15-block C Grouped Geometry on LocalRecipeProcessor.forward
    raw = inspect.unwrap(LocalRecipeProcessor.forward)
    if _PREP_NAME in raw.__globals__:
        raise RuntimeError("C grouped geometry is already installed")
    tree, first = _patched_processor_tree(raw)
    apply_topology = getattr(LocalRecipeProcessor.forward, "_e113_apply_topology_sites", None) or getattr(
        raw, "_e113_apply_topology_sites", None
    )
    if apply_topology is not None and not shape_sites:
        apply_topology(tree, first, raw)
    if shape_sites:
        _add_operator_sites(tree)
    code = _compile(raw, tree, first)
    counts = Counter() if report else None
    raw.__globals__[_PREP_NAME] = (
        partial(_prepare_with_counts, counts=counts) if report else prepare_c_geometry_group
    )
    raw.__globals__[_RUN_NAME] = (
        partial(_run_with_counts, counts=counts) if report else run_c_geometry_block
    )
    if shape_sites:
        raw.__globals__["_e113_operator_site"] = operator_site
    raw.__code__ = code

    if report:
        owner = os.getpid()

        @atexit.register
        def _report():
            if os.getpid() == owner:
                rank = os.environ.get("RANK", "0")
                print(
                    f"E113_C_GEOMETRY_GROUP rank={rank} plans={counts['plans']} "
                    f"active_blocks={counts['active_blocks']} "
                    f"plan_fallbacks={counts['plan_fallbacks']} "
                    f"fallback_blocks={counts['fallback_blocks']}",
                    flush=True,
                )
