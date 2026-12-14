"""Route verified C width-32 neighborhoods through compact attention."""

import atexit
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
import os
from pathlib import Path

import torch

from .ragged_attention_op import compact_attention, dense_sdpa_compact_adjoint
from .shape_routes import enabled, observe_routes, record


_ATTENTION_ROUTES = frozenset(("bucket_attention", "c_w32", "c_manual_attention", "c_wide_attention",
                               "c_manual_fallback", "nc_dense_attention", "nc_ghost_attention",
                               "nc_shared_attention"))
_ROUTE_ORDER = {"delegated": 0, "native": 1, "custom_graph": 2, "custom_kernel": 3}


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
        consumer = torch.cuda.current_stream(self.lengths.device)
        if consumer != self.stream:
            consumer.wait_event(self.ready)
            for tensor in (self.live, self.lengths, self.offsets, self.rows, self.center_rows, self.edge_rows):
                if tensor is not None:
                    tensor.record_stream(consumer)
            if self.ghost is not None:
                self.ghost.record_stream(consumer)


def _use_ghost(group, positions, narrow, wide, *, self_adjoint_all=False):
    batch, width = group.weights.shape
    live_rows = len(positions) + batch
    if group.weights.requires_grad or not 0 < batch <= 65535 or (live_rows + batch) * 768 >= 2**31:
        return False
    if self_adjoint_all:
        return (1 <= width <= 160 and live_rows < batch * width
                and torch.backends.cuda.mem_efficient_sdp_enabled())
    medium = width == 64 and live_rows * 5 <= batch * width * 4
    small = narrow and width == 32 and batch >= 512 and live_rows * 100 <= batch * width * 82
    larger = wide and 80 <= width <= 96 and batch >= 200 and live_rows * 10 <= batch * width * 9
    return (small or medium or larger) and torch.backends.cuda.mem_efficient_sdp_enabled()


def _prepare(group, positions, *, routed, ghost_projection=False, dense_only=False):
    batch, width = group.weights.shape
    mask = torch.zeros((batch, width), device=positions.device, dtype=torch.bool)
    mask[:, 0] = True
    mask.view(-1).index_fill_(0, positions, True)
    lengths = mask.sum(1, dtype=torch.int32)
    if dense_only and not routed and not ghost_projection:
        rows = torch.arange(batch, device=positions.device, dtype=torch.int32)
        stream = torch.cuda.current_stream(positions.device)
        return _Bucket(None, lengths, None, rows, stream, stream.record_event(), None, None, None)
    live = mask.view(-1).nonzero(as_tuple=False).squeeze(-1)
    offsets = lengths.cumsum(0, dtype=torch.int32) - lengths
    rows = torch.arange(batch, device=positions.device, dtype=torch.int32) if (routed or not ghost_projection) else lengths
    center_rows = offsets.to(torch.int64) if routed else None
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
            nc_live_output=False, dense_c_w32=False, dense_c_w32_second_warps=8,
            native_nc_cached=False, native_nc_shared=False, native_nc_prepad=False,
            self_adjoint_ghost=False, compact_ghost_norm=False, ghost_tile32=False):
    from orb_models.forcefield.local_recipe_processor import LocalAttention, LocalRecipeProcessor

    current = ContextVar("e113_compact_attention_buckets", default=None)
    original_forward = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata
    original_deltas = LocalAttention.deltas
    attention_kernel = "sdpa" if efficient else "math"
    if native_nc_cached:
        if not (efficient and dense_nc) or routed or compact_output or (nc_live_output and not self_adjoint_ghost):
            raise ValueError("Cached native bias requires the NC dense attention layout")
        from .ragged_attention.native_cached import cached_deltas, prepare_key_bias
        if native_nc_shared:
            from .ragged_attention.native_shared_adjoint import native_shared_context

            cached_deltas = partial(cached_deltas, attention_context=native_shared_context,
                                    use_efficient_padding=native_nc_prepad)
            if native_nc_prepad:
                prepare_key_bias = partial(prepare_key_bias, cache_efficient_padding=True)
    elif native_nc_shared:
        raise ValueError("The shared SDPA adjoint requires cached native bias")
    live_projection = None
    can_direct_compact = None
    if nc_live_output:
        if not (efficient and dense_nc and dense_nc_ghost and 64 in widths) or compact_output or routed:
            raise ValueError("NC live output requires the dense NC W64 ghost route")
        from .nc_live_output.ops import can_project_compact_direct, project_ghost

        live_projection = project_ghost
        can_direct_compact = can_project_compact_direct
    dense_w32 = None
    if dense_c_w32:
        if efficient or dense_nc or compact_output or routed or 32 not in widths:
            raise ValueError("Dense W32 requires the C ragged route and native dense output Linear")
        from .c_dense_w32.ops import make_training_runner

        strict_w32_bmm = os.getenv("E113_TRY_C_W32_STRICT_BMM") == "1"
        dense_w32 = make_training_runner(second_warps=dense_c_w32_second_warps, report=True,
                                         native_prefix=strict_w32_bmm or os.getenv("E113_TRY_C_W32_NATIVE_PREFIX") == "1",
                                         strict_bmm=strict_w32_bmm)
    output_projection = None
    if compact_output:
        from . import compact_projection_op

        library = (Path(__file__).resolve().parents[4] / "other-optimization" / "captures"
                   / "compact-projection-build-v1" / "e113_compact_projection_native.so")
        compact_projection_op.install(library)
        output_projection = compact_projection_op.compact_projection
    calls = compact_projection_calls = ghost_calls = small_ghost_calls = wide_ghost_calls = 0
    cached_native_calls = 0
    owner = os.getpid()

    @atexit.register
    def report():
        if os.getpid() == owner:
            fields = f"calls={calls}"
            if native_nc_cached:
                fields += f" cached_native_calls={cached_native_calls}"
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
        if entries is not None and isinstance(result, tuple):
            for group, _, _, positions in result[0]:
                bucket_weights = group.weights
                width = bucket_weights.shape[1]
                inputs = bucket_weights, positions
                ghost = dense_nc_ghost and _use_ghost(
                    group, positions, dense_nc_ghost_small, dense_nc_ghost_wide,
                    self_adjoint_all=self_adjoint_ghost,
                )
                if native_nc_cached and not ghost:
                    if (width > 0 and bucket_weights.is_cuda and bucket_weights.dtype == torch.float32
                            and not bucket_weights.requires_grad and bucket_weights.is_contiguous()
                            and not bucket_weights.is_inference()
                            and not torch.is_autocast_enabled("cuda")
                            and not torch.backends.cuda.matmul.allow_tf32):
                        entries[id(bucket_weights)] = bucket_weights, ("cached_native", prepare_key_bias(bucket_weights))
                        record("bucket_plan", "prepare", "custom_graph", "cached_key_bias", inputs)
                    else:
                        record("bucket_plan", "prepare", "delegated", "cached_bias_input_guard", inputs)
                    continue
                eligible_width = (width in widths or (dense_nc_wide_split and 65 <= width <= 96
                                                      and torch.backends.cuda.mem_efficient_sdp_enabled())
                                  or ghost)
                if not eligible_width:
                    record("bucket_plan", "prepare", "delegated", "bucket_width", inputs)
                elif (positions.is_cuda and bucket_weights.dtype == torch.float32
                        and positions.dtype == torch.int64
                        and not torch.is_autocast_enabled("cuda")
                        and not torch.backends.cuda.matmul.allow_tf32):
                    use_dense_only = (
                        dense_c_w32
                        and width == 32
                        and not routed
                        and not ghost
                        and os.getenv("E113_TRY_C_W32_NATIVE_PREFIX") != "1"
                        and os.getenv("E113_TRY_C_W32_STRICT_BMM") != "1"
                    )
                    entries[id(bucket_weights)] = bucket_weights, _prepare(
                        group, positions, routed=routed, ghost_projection=ghost, dense_only=use_dense_only,
                    )
                    record("bucket_plan", "prepare", "custom_graph", "ghost" if ghost else "compact", inputs)
                else:
                    record("bucket_plan", "prepare", "delegated", "precision_or_metadata", inputs)
        return result

    def dispatch(self, tokens, weights, manual):
        nonlocal calls, compact_projection_calls, ghost_calls, small_ghost_calls, wide_ghost_calls
        nonlocal cached_native_calls
        entries = current.get()
        entry = None if entries is None else entries.get(id(weights))
        attention = self.attention
        if entry is None or entry[0] is not weights:
            if (entries is not None and manual and not efficient
                    and os.getenv("E113_TRY_C_CUDA_ATTENTION_ALL") == "1"
                    and self.recipe == "pet" and not self.broadcast_bias and torch.is_grad_enabled()):
                from .c_manual_attention.c_attention_exact import run_c_dense_attention_block

                fast_out = run_c_dense_attention_block(self, tokens, weights)
                if fast_out is not None:
                    record("bucket_attention", "F", "custom_kernel", "c_cuda_attention_all", (tokens, weights))
                    calls += 1
                    return fast_out
            record("bucket_attention", "F", "delegated", "missing_bucket_plan", (tokens, weights))
            return original_deltas(self, tokens, weights, manual)
        if (manual is efficient or self.recipe != "pet" or tokens.dtype != torch.float32
                or not tokens.is_contiguous() or attention.temperature != 1.0 or attention.num_heads != 8
                or attention.head_dim != 32 or attention.input_linear.bias is None or not torch.is_grad_enabled()):
            record("bucket_attention", "F", "delegated", "runtime_guard", (tokens, weights))
            return original_deltas(self, tokens, weights, manual)

        plan = entry[1]
        if type(plan) is tuple and plan[0] == "cached_native":
            result = cached_deltas(self, tokens, weights, plan[1])
            if result is None:
                record("bucket_attention", "F", "delegated", "cached_bias_guard", (tokens, weights))
                return original_deltas(self, tokens, weights, manual)
            record("bucket_attention", "F", "custom_graph", "nc_cached_bias", (tokens, weights))
            calls += 1
            cached_native_calls += 1
            return result
        plan.wait()
        batch, width, features = tokens.shape
        if dense_nc and (batch > attention.max_cuda_grid_dim
                         or width > 64 and not torch.backends.cuda.mem_efficient_sdp_enabled()):
            record("bucket_attention", "F", "delegated", "dense_sdpa_guard", (tokens, weights))
            return original_deltas(self, tokens, weights, manual)
        if dense_nc_ghost and plan.ghost is not None and attention.epsilon == 1e-15:
            from .ragged_attention.efficient_ghost import ghost_attention

            if compact_ghost_norm:
                if self_adjoint_ghost:
                    from .rms_norm_columns.nc_fused_b1 import injective_gather_w256

                    gathered = injective_gather_w256(
                        tokens.view(-1, features), plan.ghost.input_rows, starts=plan.ghost.starts
                    )
                    compact = self.norm(gathered)
                else:
                    compact = self.norm(tokens.view(-1, features).index_select(0, plan.ghost.input_rows))
            else:
                normalized = self.norm(tokens).view(-1, features)
                compact = normalized.index_select(0, plan.ghost.input_rows)
            if self_adjoint_ghost:
                from .rms_norm_columns.nc_fused_b1 import fast_linear_module

                projection = fast_linear_module(attention.input_linear, compact).view(-1, 3, 8, 32)
            else:
                projection = attention.input_linear(compact).view(-1, 3, 8, 32)
            direct_live = (
                self_adjoint_ghost
                and live_projection is not None
                and can_direct_compact is not None
                and can_direct_compact(attention.output_linear, plan, weights, tokens.device)
            )
            attended = ghost_attention(
                projection,
                plan.ghost,
                self_adjoint_cutlass=self_adjoint_ghost,
                live_offsets=plan.offsets if direct_live else None,
                live_rows=len(plan.live) if direct_live else 0,
                return_compact_live=direct_live,
                allow_tile32=ghost_tile32,
            )
            record("bucket_attention", "F", "custom_graph",
                   "nc_self_adjoint_ghost" if self_adjoint_ghost else "nc_ghost",
                   (tokens, weights))
            calls += 1
            ghost_calls += 1
            small_ghost_calls += int(width == 32)
            wide_ghost_calls += int(width > 64)
            if direct_live:
                output = live_projection(attention.output_linear, attended, plan, weights, already_compact=True)
                if output is not None:
                    return output
            elif live_projection is not None and (self_adjoint_ghost or width == 64):
                output = live_projection(attention.output_linear, attended, plan, weights)
                if output is not None:
                    return output
            return attention.output_linear(attended.reshape(batch, width, features))
        if width not in widths and not dense_nc_wide_split:
            record("bucket_attention", "F", "delegated", "bucket_width", (tokens, weights))
            return original_deltas(self, tokens, weights, manual)
        projection = attention.input_linear(self.norm(tokens)).view(batch * width, 3, 8, 32)
        padding = attention.input_linear.bias.view(3, 8, 32)[1:]
        key_bias = torch.log(torch.clamp(weights, attention.epsilon))
        if dense_nc:
            attended = dense_sdpa_compact_adjoint(projection, key_bias, padding, plan.live,
                                                   plan.lengths, plan.offsets, plan.rows,
                                                   optimized=dense_nc_state)
            record("bucket_attention", "F", "custom_graph", "nc_dense", (tokens, weights))
            calls += 1
            return attention.output_linear(attended.reshape(batch, width, features))
        if dense_w32 is not None and width == 32:
            attended = dense_w32(projection, key_bias, padding, plan.lengths, plan.offsets, plan.rows,
                                 plan.live, verified_prefix=True)
            if attended is not None:
                record("bucket_attention", "F", "custom_graph", "c_w32", (tokens, weights))
                calls += 1
                return attention.output_linear(attended.reshape(batch, width, features))
        compact = projection.index_select(0, plan.live)
        result = compact_attention(compact, key_bias, padding, plan.lengths, plan.offsets, plan.rows,
                                   verified=True, efficient=efficient)
        record("bucket_attention", "F", "custom_graph", "c_compact", (tokens, weights))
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

    @wraps(original_deltas)
    def deltas(self, tokens, weights, manual):
        if not enabled():
            return dispatch(self, tokens, weights, manual)
        with observe_routes(_ATTENTION_ROUTES, "F") as routes:
            output = dispatch(self, tokens, weights, manual)
        route, operator, implementation = max(
            routes, key=lambda entry: _ROUTE_ORDER[entry[0]], default=("native", "stock", "unobserved"),
        )
        # A top-level delegation can still reach a specialized kernel.
        kind = "native" if route == "delegated" else route
        record("bucket_attention_effective", "F", kind, f"{operator}/{implementation}", (tokens, weights))
        return output

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    LocalAttention.deltas = deltas
