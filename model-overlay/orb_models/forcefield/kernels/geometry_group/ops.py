"""Strict-FP32 grouped Geometry Reinjection (15 blocks) with fused Add + SiLU + dbias."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..rms_norm_columns.nc_fused_b1 import fast_linear_module


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_BLOCKS = 15
_WIDTH = 256
_STACKED = _BLOCKS * _WIDTH  # 3840


@lru_cache(maxsize=1)
def load_library(path: str | Path | None = None):
    if path is None:
        path = (
            Path(__file__).resolve().parents[5]
            / "other-optimization"
            / "captures"
            / "nc-geometry-group-sm120.so"
        )
    resolved = Path(path).resolve(strict=True)
    torch.ops.load_library(str(resolved))
    return torch.ops.e113_geometry_group


_STATIC_BUFFERS: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}


def _get_static_stacked_buffer(name: str, rows: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    pool = _STATIC_BUFFERS.setdefault(key, {})
    buf = pool.get(name)
    if buf is None or buf.shape[0] < rows:
        # Allocate once with headroom (rounded to 16,384 rows, min 131,072) to eliminate
        # multi-GiB variable-shape caching-allocator fragmentation and cudaFree stalls!
        cap = max(131072, ((rows + 16383) // 16384) * 16384)
        pool[name] = None
        buf = torch.empty((cap, _STACKED), device=device, dtype=dtype)
        pool[name] = buf
    return buf[:rows]


def _get_static_dw_buffer(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    pool = _STATIC_BUFFERS.setdefault(key, {})
    buf = pool.get("dw_full")
    if buf is None:
        buf = torch.empty((_BLOCKS, _WIDTH, 2 * _WIDTH), device=device, dtype=dtype)
        pool["dw_full"] = buf
    return buf


@dataclass
class GeometryGroupState:
    rows: int
    device: torch.device
    p_init_all: torch.Tensor | None = None
    dp_init_all: torch.Tensor | None = None
    dw_full: torch.Tensor | None = None
    seen_blocks: list[bool] = field(default_factory=lambda: [False] * _BLOCKS)

    def ensure_backward_buffers(self, dtype: torch.dtype) -> None:
        if self.dp_init_all is None:
            self.dp_init_all = _get_static_stacked_buffer("dp_init_all", self.rows, self.device, dtype)
            self.dw_full = _get_static_dw_buffer(self.device, dtype)


@dataclass(frozen=True)
class GeometryGroupPlan:
    anchor: torch.Tensor
    state: GeometryGroupState


class _GeometryInitPrecompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: GeometryGroupState, initial: torch.Tensor, *weights_and_biases: torch.Tensor):
        ctx.set_materialize_grads(False)
        weights = weights_and_biases[:_BLOCKS]
        biases = weights_and_biases[_BLOCKS:]
        w_init_stacked = torch.cat([w[:, :_WIDTH] for w in weights], dim=0).contiguous()
        b_stacked = torch.cat(biases, dim=0).contiguous()
        p_out = _get_static_stacked_buffer("p_init_all", initial.shape[0], initial.device, initial.dtype)
        use_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        if use_tf32:
            load_library().lt_fwd_out(initial, w_init_stacked, b_stacked, p_out)
        else:
            torch.addmm(b_stacked, initial, w_init_stacked.t(), out=p_out)
        state.p_init_all = p_out
        ctx.save_for_backward(initial, w_init_stacked)
        ctx.state = state
        ctx.use_tf32 = use_tf32
        return initial.new_zeros((1,))

    @staticmethod
    def backward(ctx, grad_anchor):
        initial, w_init_stacked = ctx.saved_tensors
        state: GeometryGroupState = ctx.state
        dp_init_all = state.dp_init_all
        dw_full = state.dw_full
        state.p_init_all = None
        state.dp_init_all = None
        state.dw_full = None

        if dp_init_all is None or dw_full is None or not all(state.seen_blocks):
            raise RuntimeError("Incomplete grouped geometry backward execution")

        ops = load_library()
        grad_initial = None
        if ctx.needs_input_grad[1]:
            grad_initial = (
                ops.lt_bwd_dx(dp_init_all, w_init_stacked)
                if ctx.use_tf32
                else torch.mm(dp_init_all, w_init_stacked)
            )

        if ctx.use_tf32:
            dw_init_all = torch.empty(
                (_STACKED, _WIDTH), device=initial.device, dtype=initial.dtype
            )
            ops.lt_bwd_dw_out(dp_init_all, initial, dw_init_all)
        else:
            dw_init_all = torch.mm(dp_init_all.t(), initial)
        dw_full[:, :, :_WIDTH].copy_(dw_init_all.view(_BLOCKS, _WIDTH, _WIDTH))
        bias_grads = (None,) * _BLOCKS

        weight_grads = tuple(
            dw_full[i].clone() if ctx.needs_input_grad[2 + i] else None
            for i in range(_BLOCKS)
        )
        return None, grad_initial, *weight_grads, *bias_grads


class _GeometryBlockFused(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        anchor: torch.Tensor,
        messages: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        state: GeometryGroupState,
        block_idx: int,
    ):
        ctx.set_materialize_grads(False)
        ops = load_library()
        w_msg = weight[:, _WIDTH:]  # [256, 256] strided view (stride=(512, 1))
        use_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        if use_tf32:
            p_msg = torch.empty_like(messages)
            ops.lt_fwd_out(messages, w_msg, None, p_msg)
        else:
            p_msg = torch.mm(messages, w_msg.t())
        hidden, preact = ops.add_silu_forward(state.p_init_all, block_idx, p_msg)
        if block_idx == _BLOCKS - 1:
            state.p_init_all = None
        ctx.save_for_backward(messages, weight, preact)
        ctx.state = state
        ctx.block_idx = block_idx
        ctx.use_tf32 = use_tf32
        return hidden

    @staticmethod
    def backward(ctx, grad_hidden):
        if grad_hidden is None:
            return (None,) * 6
        if torch.is_grad_enabled():
            raise RuntimeError("Grouped geometry CUDA backward is first-order NC only")
        messages, weight, preact = ctx.saved_tensors
        state: GeometryGroupState = ctx.state
        block_idx: int = ctx.block_idx
        state.ensure_backward_buffers(preact.dtype)
        ops = load_library()
        dp_msg, dbias = ops.silu_backward_scatter_dbias(
            grad_hidden, preact, state.dp_init_all, block_idx
        )
        grad_messages = None
        if ctx.needs_input_grad[1]:
            grad_messages = (
                ops.lt_bwd_dx(dp_msg, weight[:, _WIDTH:])
                if ctx.use_tf32
                else torch.mm(dp_msg, weight[:, _WIDTH:])
            )
        if ctx.use_tf32:
            ops.lt_bwd_dw_out(dp_msg, messages, state.dw_full[block_idx, :, _WIDTH:])
        else:
            torch.mm(dp_msg.t(), messages, out=state.dw_full[block_idx, :, _WIDTH:])
        state.seen_blocks[block_idx] = True
        grad_anchor = preact.new_zeros((1,))
        grad_bias = dbias if ctx.needs_input_grad[3] else None
        return grad_anchor, grad_messages, None, grad_bias, None, None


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


def prepare_geometry_group(processor, initial: torch.Tensor) -> GeometryGroupPlan | None:
    if (
        not processor.training
        or not torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
        or type(initial) is not torch.Tensor
        or not initial.is_cuda
        or initial.ndim != 2
        or initial.shape[1] != _WIDTH
        or initial.shape[0] < 1
        or not initial.requires_grad
        or not _dense_aligned_fp32(initial, initial.device)
        or (
            torch.get_float32_matmul_precision() not in ("high", "highest")
            if torch.backends.cuda.matmul.allow_tf32
            else torch.get_float32_matmul_precision() != "highest"
        )
        or processor.recipe != "pet"
        or processor.sequence != "SFR-DFR"
        or processor.attention_kernel != "sdpa"
        or processor.num_gnn_blocks != 16
        or len(processor.geometry_fusion) != _BLOCKS
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    device = initial.device
    weights = []
    biases = []
    for unit in processor.geometry_fusion:
        if type(unit) is not nn.Sequential or len(unit) != 3:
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
            or not first.weight.requires_grad
            or not first.bias.requires_grad
            or not _dense_aligned_fp32(first.weight, device)
            or not _dense_aligned_fp32(first.bias, device)
        ):
            return None
        weights.append(first.weight)
        biases.append(first.bias)

    load_library()
    state = GeometryGroupState(rows=initial.shape[0], device=device)
    anchor = _GeometryInitPrecompute.apply(state, initial, *weights, *biases)
    return GeometryGroupPlan(anchor=anchor, state=state)


def run_geometry_block(
    processor,
    plan: GeometryGroupPlan | None,
    block_idx: int,
    initial: torch.Tensor,
    messages: torch.Tensor,
) -> torch.Tensor:
    unit = processor.geometry_fusion[block_idx]
    if (
        plan is None
        or type(messages) is not torch.Tensor
        or messages.shape != initial.shape
        or not _dense_aligned_fp32(messages, initial.device)
    ):
        return unit(torch.cat((initial, messages), dim=-1))
    first, _, second = unit
    hidden = _GeometryBlockFused.apply(plan.anchor, messages, first.weight, first.bias, plan.state, block_idx)
    return fast_linear_module(second, hidden)
