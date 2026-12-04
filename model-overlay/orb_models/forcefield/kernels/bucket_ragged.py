"""Route verified C width-32 neighborhoods through compact attention."""

import atexit
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os
from pathlib import Path

import torch

from .ragged_attention_op import compact_attention, dense_sdpa_compact_adjoint


@dataclass(frozen=True)
class _Bucket:
    live: torch.Tensor
    lengths: torch.Tensor
    offsets: torch.Tensor
    rows: torch.Tensor
    stream: torch.cuda.Stream
    ready: torch.cuda.Event
    center_rows: torch.Tensor | None
    edge_rows: torch.Tensor | None
    ghost: object = None

    def wait(self):
        consumer = torch.cuda.current_stream(self.live.device)
        if consumer != self.stream:
            consumer.wait_event(self.ready)
            for tensor in (self.live, self.lengths, self.offsets, self.rows, self.center_rows, self.edge_rows):
                if tensor is not None:
                    tensor.record_stream(consumer)
            if self.ghost is not None:
                self.ghost.record_stream(consumer)


def _use_ghost(group, positions, narrow, wide):
    batch, width = group.weights.shape
    live_rows = len(positions) + batch
    if group.weights.requires_grad or not 0 < batch <= 65535 or (live_rows + batch) * 768 >= 2**31:
        return False
    medium = width == 64 and live_rows * 5 <= batch * width * 4
    small = narrow and width == 32 and batch >= 512 and live_rows * 100 <= batch * width * 82
    larger = wide and 80 <= width <= 96 and batch >= 200 and live_rows * 10 <= batch * width * 9
    return (small or medium or larger) and torch.backends.cuda.mem_efficient_sdp_enabled()


def _prepare(group, positions, *, routed, ghost_projection=False):
    batch, width = group.weights.shape
    rows = torch.arange(batch, device=positions.device, dtype=torch.int32)
    center_slots = rows.to(torch.int64) * width
    live = torch.cat((center_slots, positions)).sort().values
    mask = torch.zeros(batch * width, device=positions.device, dtype=torch.bool)
    mask.index_fill_(0, live, True)
    lengths = mask.view(batch, width).sum(1, dtype=torch.int32)
    offsets = lengths.cumsum(0, dtype=torch.int32) - lengths
    center_rows = torch.searchsorted(live, center_slots) if routed else None
    edge_rows = torch.searchsorted(live, positions) if routed else None
    ghost = None
    if ghost_projection:
        from .ragged_attention.efficient_ghost import prepare_ghost_rows

        key_bias = torch.log(torch.clamp(group.weights, 1e-15))
        ghost = prepare_ghost_rows(lengths, key_bias, len(live))
    stream = torch.cuda.current_stream(positions.device)
    return _Bucket(live, lengths, offsets, rows, stream, stream.record_event(), center_rows, edge_rows, ghost)


def install(*, compact_output=False, efficient=False, routed=False, dense_nc=False,
            dense_nc_state=False, dense_nc_wide_split=False, dense_nc_ghost=False,
            dense_nc_ghost_small=False, dense_nc_ghost_wide=False, widths=(32,),
            nc_live_output=False, dense_c_w32=False, dense_c_w32_second_warps=8):
    from orb_models.forcefield.local_recipe_processor import LocalAttention, LocalRecipeProcessor

    current = ContextVar("e113_compact_attention_buckets", default=None)
    original_forward = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata
    original_deltas = LocalAttention.deltas
    attention_kernel = "sdpa" if efficient else "math"
    live_projection = None
    if nc_live_output:
        if not (efficient and dense_nc and dense_nc_ghost and 64 in widths) or compact_output or routed:
            raise ValueError("NC live output requires the dense NC W64 ghost route")
        from .nc_live_output.ops import project_ghost

        live_projection = project_ghost
    dense_w32 = None
    if dense_c_w32:
        if efficient or dense_nc or compact_output or routed or 32 not in widths:
            raise ValueError("Dense W32 requires the C ragged route and native dense output Linear")
        from .c_dense_w32.ops import make_training_runner

        dense_w32 = make_training_runner(second_warps=dense_c_w32_second_warps, report=True)
    output_projection = None
    if compact_output:
        from . import compact_projection_op

        library = (Path(__file__).resolve().parents[4] / "other-optimization" / "captures"
                   / "compact-projection-build-v1" / "e113_compact_projection_native.so")
        compact_projection_op.install(library)
        output_projection = compact_projection_op.compact_projection
    calls = compact_projection_calls = ghost_calls = small_ghost_calls = wide_ghost_calls = 0
    owner = os.getpid()

    @atexit.register
    def report():
        if os.getpid() == owner:
            fields = f"calls={calls}"
            if compact_output:
                fields += f" compact_projection_calls={compact_projection_calls}"
            if dense_nc_ghost:
                fields += f" ghost_calls={ghost_calls}"
            if dense_nc_ghost_small:
                fields += f" small_ghost_calls={small_ghost_calls}"
            if dense_nc_ghost_wide:
                fields += f" wide_ghost_calls={wide_ghost_calls}"
            print(f"E113_RAGGED_ATTENTION rank={os.environ.get('RANK', '0')} {fields}", flush=True)

    @wraps(original_forward)
    def processor_forward(self, *args, **kwargs):
        eligible = (type(self) is LocalRecipeProcessor and self.training and self.recipe == "pet"
                    and self.attention_layout == "bucket32" and self.attention_kernel == attention_kernel)
        token = current.set({} if eligible else None)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        result = original_metadata(self, endpoint, n, weights)
        entries = current.get()
        if entries is not None:
            for group, _, _, positions in result[0]:
                width = group.weights.shape[1]
                ghost = dense_nc_ghost and _use_ghost(group, positions, dense_nc_ghost_small, dense_nc_ghost_wide)
                eligible_width = (width in widths or (dense_nc_wide_split and 65 <= width <= 96
                                                      and torch.backends.cuda.mem_efficient_sdp_enabled())
                                  or ghost)
                if (eligible_width and positions.is_cuda
                        and group.weights.dtype == torch.float32 and positions.dtype == torch.int64
                        and not torch.is_autocast_enabled("cuda")
                        and not torch.backends.cuda.matmul.allow_tf32):
                    entries[id(group.weights)] = group.weights, _prepare(
                        group, positions, routed=routed, ghost_projection=ghost,
                    )
        return result

    @wraps(original_deltas)
    def deltas(self, tokens, weights, manual):
        nonlocal calls, compact_projection_calls, ghost_calls, small_ghost_calls, wide_ghost_calls
        entries = current.get()
        entry = None if entries is None else entries.get(id(weights))
        attention = self.attention
        if (entry is None or entry[0] is not weights or manual is efficient or self.recipe != "pet"
                or tokens.dtype != torch.float32 or not tokens.is_contiguous()
                or attention.temperature != 1.0 or attention.num_heads != 8 or attention.head_dim != 32
                or attention.input_linear.bias is None or not torch.is_grad_enabled()):
            return original_deltas(self, tokens, weights, manual)

        plan = entry[1]
        plan.wait()
        batch, width, features = tokens.shape
        if dense_nc and (batch > attention.max_cuda_grid_dim
                         or width > 64 and not torch.backends.cuda.mem_efficient_sdp_enabled()):
            return original_deltas(self, tokens, weights, manual)
        if dense_nc_ghost and plan.ghost is not None and attention.epsilon == 1e-15:
            from .ragged_attention.efficient_ghost import ghost_attention

            normalized = self.norm(tokens).view(-1, features)
            compact = normalized.index_select(0, plan.ghost.input_rows)
            projection = attention.input_linear(compact).view(-1, 3, 8, 32)
            attended = ghost_attention(projection, plan.ghost)
            calls += 1
            ghost_calls += 1
            small_ghost_calls += int(width == 32)
            wide_ghost_calls += int(width > 64)
            if live_projection is not None and width == 64:
                output = live_projection(attention.output_linear, attended, plan, weights)
                if output is not None:
                    return output
            return attention.output_linear(attended.reshape(batch, width, features))
        if width not in widths and not dense_nc_wide_split:
            return original_deltas(self, tokens, weights, manual)
        projection = attention.input_linear(self.norm(tokens)).view(batch * width, 3, 8, 32)
        padding = attention.input_linear.bias.view(3, 8, 32)[1:]
        key_bias = torch.log(torch.clamp(weights, attention.epsilon))
        if dense_nc:
            attended = dense_sdpa_compact_adjoint(projection, key_bias, padding, plan.live,
                                                   plan.lengths, plan.offsets, plan.rows,
                                                   optimized=dense_nc_state)
            calls += 1
            return attention.output_linear(attended.reshape(batch, width, features))
        if dense_w32 is not None and width == 32:
            attended = dense_w32(projection, key_bias, padding, plan.lengths, plan.offsets, plan.rows,
                                 plan.live, verified_prefix=True)
            if attended is not None:
                calls += 1
                return attention.output_linear(attended.reshape(batch, width, features))
        compact = projection.index_select(0, plan.live)
        result = compact_attention(compact, key_bias, padding, plan.lengths, plan.offsets, plan.rows,
                                   verified=True, efficient=efficient)
        result = result.reshape(-1, features)
        layer = attention.output_linear
        use_compact_output = output_projection is not None and layer.bias is not None
        if use_compact_output:
            result = output_projection(result, layer.weight, layer.bias, plan.live, batch * width, verified=True)
            if result.grad_fn is not None and "CompactProjection" in result.grad_fn.name():
                compact_projection_calls += 1
            if routed:
                calls += 1
                return result.index_select(0, plan.center_rows), result.index_select(0, plan.edge_rows)
        dense = tokens.new_zeros((batch * width, features)).index_copy_(0, plan.live, result).view(batch, width, features)
        output = dense if use_compact_output else layer(dense)
        calls += 1
        return output

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    LocalAttention.deltas = deltas
