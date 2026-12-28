"""C-stage (double-backward) 15-Block Grouped Geometry G (W=256):
1xTF32 Fwd/B1/B2-dgrad + exact FP32 SiLU + BF16 TC leaf B2-wgrad.

Precision contract:
  * Forward, B1 (forces = -dE/dx), and B2-dgrad GEMMs: 100% 1xTF32 (or FP32 if tf32_fwd_b1=False).
  * SiLU Fwd/B1/B2 & bias col-sum: 100% exact FP32 math.
  * Leaf B2-wgrad GEMMs (dW0_init_b1, dW0_init_fwd, dW0_msg_b1, dW0_msg_fwd, dW1_b1, dW1_fwd):
    BF16 Tensor Core with FP32 accum via native zero-miss `torch.mm(..., out_dtype=torch.float32)`.
  * Zero-copy strided u_p_init slicing in B2-from-B1 (saves 737 MB DRAM traffic & VRAM per step!).
  * Exact FP64/FP32 PyTorch fallback on CPU / non-FP32 for analytical `gradgradcheck`.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional
import weakref

import torch
import torch.nn.functional as F

from kernels.c_sm120_gemm_wgrad_fp8 import (
    is_sm120_mxfp8_wgrad_fused as _sm120_mx_fused,
    load_sm120_wgrad_fp8_library as _load_mx_lib,
)
from kernels.c_sm120_gemm_wgrad import (
    finish_fwd_wgrad as _sm120_finish_wgrad,
    is_sm120_wgrad_enabled as _sm120_wgrad_on,
    pop_b1_act as _pop_b1_act,
    stash_b1_act as _stash_b1_act,
    stash_b1_wgrad as _sm120_stash_wgrad,
)
from kernels.c_sm120_sm_sched import (
    is_defer_b1_stash_enabled as _sm_sched_defer_b1,
    is_sm_sched_enabled_for as _sm_sched_on,
    join_async_wgrad as _sm_sched_join,
    join_stash_entry as _sm_sched_join_stash,
    launch_async_finish_wgrad as _sm_sched_finish_wgrad,
    launch_async_stash_wgrad as _sm_sched_stash_wgrad,
)
from .node_ffn_b2 import (
    _cublas_tf32_mode,
    _ensure_contig_a16,
    bf16_mm_f32,
    load_c_geo_node_b2_library,
)
from kernels.c_sm120_gemm_swiglu import (
    get_c_sm120_act_quant_modes as _sm120_aq_modes,
    get_f16_weight as _get_w_f16,
    SM120_SWIGLU_COUNTS as _SM120_AQ_COUNTS,
)
from kernels.c_sm120_gemm_silu import (
    is_c_sm120_silu_enabled,
    record_hit as _sm120_hit,
)

_GEO_BLOCKS = 15
_GEO_WIDTH = 256

GEO_B2_OP_COUNTS: Counter = Counter()


def get_c_geo_b2_stats() -> dict[str, int]:
    return {
        "c_geo_b2_plans": int(GEO_B2_OP_COUNTS["plans"]),
        "c_geo_b2_fwd": int(GEO_B2_OP_COUNTS["fwd"]),
        "c_geo_b2_b1": int(GEO_B2_OP_COUNTS["b1"]),
        "c_geo_b2_b2_from_b1": int(GEO_B2_OP_COUNTS["b2_b1"]),
        "c_geo_b2_b2_from_fwd": int(GEO_B2_OP_COUNTS["b2_fwd"]),
    }


def reset_c_geo_b2_stats() -> None:
    GEO_B2_OP_COUNTS.clear()


def format_c_geo_b2_stats(rank: str = "0", fallback: int = 0) -> str:
    st = get_c_geo_b2_stats()
    return (
        f"E113_C_GEO_B2 rank={rank} "
        f"plans={st['c_geo_b2_plans']} fwd={st['c_geo_b2_fwd']} b1={st['c_geo_b2_b1']} "
        f"b2_b1={st['c_geo_b2_b2_from_b1']} b2_fwd={st['c_geo_b2_b2_from_fwd']} "
        f"fallback={int(fallback)}"
    )


def _silu_fwd_py(p: torch.Tensor) -> torch.Tensor:
    return p * torch.sigmoid(p)


def _silu_b1_py(p: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(p)
    return dh * s * (1.0 + p * (1.0 - s))


def _silu_b2_py(p: torch.Tensor, dh: torch.Tensor, u_p: torch.Tensor):
    s = torch.sigmoid(p)
    c = 1.0 - s
    u_h = u_p * s * (1.0 + p * c)
    d_p = u_p * dh * s * c * (2.0 + p * (1.0 - 2.0 * s))
    return u_h, d_p



def _quant_f32_to_sfp16_g32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = x.shape
    if M == 0:
        return x.new_empty((0, D), dtype=torch.float16), x.new_empty((0, D // 32), dtype=torch.uint8)
    xg = x.contiguous().view(M, D // 32, 32)
    amax = xg.abs().amax(dim=-1)
    em = (amax.view(torch.int32) >> 23) & 0xFF
    es = torch.where(em == 0, 127, torch.where(em > 15, torch.where(em < 254, em - 14, 240), 1)).to(torch.uint8)
    inv_s = ((254 - es.to(torch.int32)) << 23).view(torch.float32)
    xh = (xg * inv_s.unsqueeze(-1)).to(torch.float16).view(M, D).contiguous()
    return xh, es.contiguous()

# -----------------------------------------------------------------------------
# Stacked Init Projection (15 x [E, 256] <-> [E, 3840])
# -----------------------------------------------------------------------------
class _GeoDpStash(dict):
    """Weakref-capable dict for dp_stash lineage tracking (P0-4/P2-2)."""
    pass


def _current_task_id() -> int:
    try:
        return int(torch._C._current_graph_task_id())
    except Exception:
        return -1


def _tensors_overlap_py(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> bool:
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return False
    if a.device != b.device:
        return False

    def _span(t: torch.Tensor) -> tuple[int, int]:
        base = int(t.data_ptr())
        es = int(t.element_size())
        min_off = 0
        max_off = 0
        for sz, st in zip(t.shape, t.stride()):
            if sz > 1:
                ext = (sz - 1) * st
                if ext >= 0:
                    max_off += ext
                else:
                    min_off += ext
        return base + min_off * es, base + (max_off + 1) * es

    a0, a1 = _span(a)
    b0, b1 = _span(b)
    return a0 < b1 and b0 < a1


def _dp_stash_put(bucket: dict, key, items: tuple) -> None:
    """P0-A: Store DP16 stash tuple together with producer CUDA stream."""
    prod_stream = None
    for x in items:
        if isinstance(x, torch.Tensor) and x.is_cuda:
            prod_stream = torch.cuda.current_stream(x.device)
            break
    bucket[key] = (items, prod_stream)


def _dp_stash_pop(bucket: dict, key):
    """P0-A: Pop DP16 stash tuple and synchronize cross-stream access via wait_stream/record_stream."""
    entry = bucket.pop(key, None)
    if entry is None:
        return None
    items, prod_stream = entry
    if prod_stream is not None:
        for x in items:
            if isinstance(x, torch.Tensor) and x.is_cuda:
                cur_stream = torch.cuda.current_stream(x.device)
                if cur_stream != prod_stream:
                    cur_stream.wait_stream(prod_stream)
                    x.record_stream(cur_stream)
    return items


def _geo_needs_bf16_split_for_fp8_parity(stash: Optional[dict], name: str, a, b) -> bool:
    """P0-9: Under explicit fp8_mode != 'none', keep BF16 single/dual precision consistent
    when each individual term has K <= 1600 and M*N <= 393216 (preventing k_total=2E > 1600 flip)."""
    if (
        stash is None
        or a is None
        or b is None
        or isinstance(a, tuple)
        or isinstance(b, tuple)
    ):
        return False
    from kernels.c_sm120_gemm_wgrad import get_sm120_wgrad_fp8_mode
    from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key
    if get_sm120_wgrad_fp8_mode() == "none":
        return False
    if a.shape[0] > 1600 or (a.shape[1] * b.shape[1]) > 393216:
        return False
    entry = stash.get(_wgrad_stash_key(name))
    if entry is None or entry[0] != "pair":
        return False
    a1, b1 = entry[1], entry[2]
    if isinstance(a1, tuple) or isinstance(b1, tuple):
        return False
    return a1.shape[0] <= 1600 and (a1.shape[1] * b1.shape[1]) <= 393216


def _any_tensor_overlaps_py(target: Optional[torch.Tensor], candidates) -> bool:
    if target is None or target.numel() == 0:
        return False
    for c in candidates:
        if isinstance(c, torch.Tensor):
            if _tensors_overlap_py(target, c):
                return True
        elif isinstance(c, (tuple, list)):
            if _any_tensor_overlaps_py(target, c):
                return True
        elif isinstance(c, dict):
            if _any_tensor_overlaps_py(target, c.values()):
                return True
    return False


def _geo_finish_wgrad_parity(stash: Optional[dict], name: str, a, b, *, param: Optional[torch.Tensor] = None):
    if _geo_needs_bf16_split_for_fp8_parity(stash, name, a, b):
        from kernels.c_sm120_gemm_wgrad import sm120_bf16_wgrad_f32
        from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key, restore_param_grad_if_missing
        entry = stash.pop(_wgrad_stash_key(name))
        a1, b1 = entry[1], entry[2]
        res = _sm120_finish_wgrad(None, name, a, b, param=param)
        try:
            sm120_bf16_wgrad_f32(a1, b1, out=res, beta_one=True)
        except BaseException:
            if param is not None and res is not None:
                restore_param_grad_if_missing(param, res)
            raise
        return res
    return _sm120_finish_wgrad(stash, name, a, b, param=param)


def _stash_rev_res(dp_stash: dict, slot: str, block_idx: int, tensor: torch.Tensor) -> bool:
    """P0-5/P1-3: Store a Geo<-Rev residual keyed by (graph_task_id, block_idx) + producer stream."""
    tid = _current_task_id()
    if tid < 0:
        return False
    bucket = dp_stash.get(slot)
    if not isinstance(bucket, dict):
        return False
    key = (tid, int(block_idx))
    if key in bucket:
        return False
    if not _register_rev_res_task_cleanup(dp_stash, tid):
        return False
    prod_stream = torch.cuda.current_stream(tensor.device) if tensor.is_cuda else None
    bucket[key] = (tensor, prod_stream)
    return True


def _pop_rev_res(dp_stash: Optional[dict], slot: str, block_idx: int) -> Optional[torch.Tensor]:
    """P0-5/P1-3: Consume residual strictly matching current graph_task_id & synchronize streams."""
    if dp_stash is None:
        return None
    n_blocks = int(dp_stash.get("n_blocks", _GEO_BLOCKS))
    if not (0 <= block_idx < n_blocks):
        return None
    tid = _current_task_id()
    if tid < 0:
        return None
    bucket = dp_stash.get(slot)
    if not isinstance(bucket, dict):
        return None
    item = bucket.pop((tid, int(block_idx)), None)
    if item is None:
        return None
    tensor, prod_stream = item
    if tensor.is_cuda and prod_stream is not None:
        cur_stream = torch.cuda.current_stream(tensor.device)
        if cur_stream != prod_stream:
            cur_stream.wait_stream(prod_stream)
            tensor.record_stream(cur_stream)
    return tensor


def _register_rev_res_task_cleanup(dp_stash: dict, task_id: int) -> bool:
    cbs = dp_stash.setdefault("_rev_task_cbs", set())
    if task_id in cbs:
        return True
    cbs.add(task_id)

    def _cleanup_task(_ds: dict = dp_stash, _tid: int = task_id) -> None:
        for _slot in ("rev_res_b1", "rev_res_b2"):
            _b = _ds.get(_slot)
            if isinstance(_b, dict):
                for _k in [k for k in _b if k[0] == _tid]:
                    _b.pop(_k, None)
        _ds.get("_rev_task_cbs", set()).discard(_tid)

    try:
        torch.autograd.Variable._execution_engine.queue_callback(_cleanup_task)
        return True
    except Exception:
        cbs.discard(task_id)
        return False


def _dp_slot_key(block_idx: int) -> tuple[int, int]:
    return (_current_task_id(), int(block_idx))


def _register_dp_stash_cleanup(dp_stash: dict, task_id: Optional[int] = None) -> None:
    """P0-1/P0-5: Reset transient per-task dp_stash slots (b1, up_init, b2) when backward ends."""
    tid = _current_task_id() if task_id is None else int(task_id)
    cbs = dp_stash.setdefault("_dp_task_cbs", set())
    if tid in cbs:
        return
    cbs.add(tid)

    def _cleanup(_ds: dict = dp_stash, _tid: int = tid) -> None:
        for _slot in ("b1", "up_init", "b2"):
            _b = _ds.get(_slot)
            if isinstance(_b, dict):
                for _k in [k for k in _b if k[0] == _tid]:
                    _b.pop(_k, None)
        _ds.get("_dp_task_cbs", set()).discard(_tid)

    try:
        torch.autograd.Variable._execution_engine.queue_callback(_cleanup)
    except Exception:
        cbs.discard(tid)


class _GeoInitGroupB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        w_init_stacked: torch.Tensor,  # 0 [n_blocks * D, D]
        rows: int,                     # 1
        tf32_fwd_b1: bool,             # 2
        use_cuda: bool,                # 3
        wgrad_stash: dict | None,      # 4
        dp_stash: dict | None,         # 5
        *dp_list: Optional[torch.Tensor],  # 6..5+n_blocks (n_blocks tensors of [E, D] or 1-elem anchor or None)
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.use_cuda = bool(use_cuda)
        ctx.rows = int(rows)
        n_blocks = len(dp_list)
        width = int(w_init_stacked.shape[1])
        ctx.n_blocks = n_blocks
        ctx.width = width
        ctx.wgrad_stash = wgrad_stash
        ctx.dp_stash = dp_stash
        _b1_ids = [getattr(g, "_e113_b1_id", None) if g is not None else None for g in dp_list]
        ctx._b1_ids = tuple(_b1_ids)

        if use_cuda:
            dp_all_fp8 = dp_all_sf = None
            _silu_ok = bool(
                dp_stash["use_silu"]
                if (dp_stash is not None and "use_silu" in dp_stash)
                else (tf32_fwd_b1 and is_c_sm120_silu_enabled() and (width % 256 == 0) and (1 <= n_blocks <= 64))
            )
            _wgrad_sm120_ok = bool((width % 64 == 0) and _sm120_wgrad_on())
            ctx._silu_ok = _silu_ok
            ctx._wgrad_sm120_ok = _wgrad_sm120_ok
            ctx._mx_fused = bool(_silu_ok and _wgrad_sm120_ok and (width % 128 == 0) and _sm120_mx_fused())
            _is_fast15 = (n_blocks == _GEO_BLOCKS and width == _GEO_WIDTH)
            if dp_stash is not None and tf32_fwd_b1 and dp_stash.get("use_silu", True) and _silu_ok:
                b1_slots = dp_stash["b1"]
                _tid_b1 = _current_task_id()
                dp_f16_list = []
                dp_scale_list = []
                for i in range(n_blocks):
                    slot = _dp_stash_pop(b1_slots, (_tid_b1, i))
                    if dp_list[i] is not None and slot is not None and slot[0] is not None and slot[1] is not None:
                        dp_f16_list.append(slot[0])
                        dp_scale_list.append(slot[1])
                        if _b1_ids[i] is None and len(slot) >= 3:
                            _b1_ids[i] = slot[2]
                    elif dp_list[i] is not None and dp_list[i].dim() == 2 and dp_list[i].shape == (rows, width):
                        q_f16, q_sc = _quant_f32_to_sfp16_g32(dp_list[i])
                        dp_f16_list.append(q_f16)
                        dp_scale_list.append(q_sc)
                    else:
                        dp_f16_list.append(None)
                        dp_scale_list.append(None)
                ctx._b1_ids = tuple(_b1_ids)
                if ctx._mx_fused:
                    _load_mx_lib()
                    if _is_fast15:
                        d_initial, dp_all_fp8, dp_all_sf, _ = torch.ops.c_sm120_gemm_silu.geo_init_pack15_sfp16_gemm_mxfp8(
                            dp_f16_list, dp_scale_list, dp_stash["w_init_f16"], int(rows), True, False
                        )
                    else:
                        d_initial, dp_all_fp8, dp_all_sf, _ = torch.ops.c_sm120_gemm_silu.geo_init_packN_sfp16_gemm_mxfp8(
                            dp_f16_list, dp_scale_list, dp_stash["w_init_f16"], int(rows), True, False
                        )
                    dp_all_bf16 = w_init_stacked.new_empty(1, dtype=torch.bfloat16)
                else:
                    if _is_fast15:
                        d_initial, dp_all_bf16, _ = torch.ops.c_sm120_gemm_silu.geo_init_pack15_sfp16_gemm(
                            dp_f16_list, dp_scale_list, dp_stash["w_init_f16"], int(rows), True, False
                        )
                    else:
                        d_initial, dp_all_bf16, _ = torch.ops.c_sm120_gemm_silu.geo_init_packN_sfp16_gemm(
                            dp_f16_list, dp_scale_list, dp_stash["w_init_f16"], int(rows), True, False
                        )
                _sm120_hit("geo_init_b1")
                _SM120_AQ_COUNTS["act_quant_hits"] += 1
            elif ctx._mx_fused:
                _load_mx_lib()
                if _is_fast15:
                    d_initial, dp_all_fp8, dp_all_sf, _ = torch.ops.c_sm120_gemm_silu.geo_init_pack15_gemm_mxfp8(
                        list(dp_list), w_init_stacked, int(rows), True, False
                    )
                else:
                    d_initial, dp_all_fp8, dp_all_sf, _ = torch.ops.c_sm120_gemm_silu.geo_init_packN_gemm_mxfp8(
                        list(dp_list), w_init_stacked, int(rows), True, False
                    )
                dp_all_bf16 = w_init_stacked.new_empty(1, dtype=torch.bfloat16)
                _sm120_hit("geo_init_b1")
            elif _silu_ok:
                if _is_fast15:
                    d_initial, dp_all_bf16, _ = torch.ops.c_sm120_gemm_silu.geo_init_pack15_gemm(
                        list(dp_list), w_init_stacked, int(rows), True, False
                    )
                else:
                    d_initial, dp_all_bf16, _ = torch.ops.c_sm120_gemm_silu.geo_init_packN_gemm(
                        list(dp_list), w_init_stacked, int(rows), True, False
                    )
                _sm120_hit("geo_init_b1")
            else:
                ops = torch.ops.c_geo_node_b2
                if _is_fast15:
                    dp_all_f32, dp_all_bf16 = ops.geo_pack15_w256(
                        list(dp_list), int(rows), w_init_stacked.device
                    )
                else:
                    dp_all_f32, dp_all_bf16 = ops.geo_packN_generic(
                        list(dp_list), int(rows), int(width), w_init_stacked.device
                    )
                with _cublas_tf32_mode(tf32_fwd_b1):
                    d_initial = torch.mm(dp_all_f32, w_init_stacked)
                del dp_all_f32
            ctx.save_for_backward(w_init_stacked, dp_all_bf16, dp_all_fp8, dp_all_sf)
            return d_initial

        dtype = w_init_stacked.dtype
        dev = w_init_stacked.device
        zero = None
        parts = []
        for g in dp_list:
            if g is None:
                if zero is None:
                    zero = torch.zeros((rows, width), dtype=dtype, device=dev)
                parts.append(zero)
            else:
                parts.append(g)
        dp_all = torch.cat(parts, dim=1)
        d_initial = torch.mm(dp_all, w_init_stacked)
        ctx.save_for_backward(w_init_stacked, dp_all, None, None)
        return d_initial

    @staticmethod
    def backward(ctx, u_initial: torch.Tensor):
        n_blocks = ctx.n_blocks
        width = ctx.width
        if u_initial is None:
            return (None,) * (6 + n_blocks)
        w_init_stacked, dp_all_s, dp_all_fp8, dp_all_sf = ctx.saved_tensors
        needs_w = ctx.needs_input_grad[0]
        needs_dps = ctx.needs_input_grad[6:]

        if ctx.use_cuda:
            ops = torch.ops.c_geo_node_b2
            u_init_c = _ensure_contig_a16(u_initial)
            _has_dps = any(needs_dps)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            _geo_sched = _wgrad_sm120 and _sm_sched_on("geo")
            _defer_b1 = _sm_sched_defer_b1()
            _st_b1 = ctx.wgrad_stash if _has_dps else None
            _h_w0_init = None
            try:
                _mx_init = getattr(ctx, "_mx_fused", False)
                _w_init_f16 = ctx.dp_stash.get("w_init_f16") if (ctx.dp_stash is not None) else None
                _use_fused_gi_b2 = bool(
                    _mx_init and _has_dps and ctx.tf32_fwd_b1 and getattr(ctx, "_silu_ok", False)
                    and _w_init_f16 is not None
                )
                if _use_fused_gi_b2:
                    u_p_init_all, _ui_fp8, _ui_sf = torch.ops.c_sm120_gemm_silu.tn_sfp16_bias_a_mxfp8(
                        u_init_c, _w_init_f16, None, bool(needs_w)
                    )
                    _sm120_hit("geo_init_b2")
                    if needs_w:
                        if _geo_sched:
                            dW0_init_b1, _h_w0_init = _sm_sched_stash_wgrad(
                                _st_b1, "w0_init", (dp_all_fp8, dp_all_sf), (_ui_fp8, _ui_sf),
                                site="geo", defer_if_stashed=_defer_b1,
                            )
                        else:
                            dW0_init_b1 = _sm120_stash_wgrad(
                                _st_b1, "w0_init", (dp_all_fp8, dp_all_sf), (_ui_fp8, _ui_sf)
                            )
                        del _ui_fp8, _ui_sf
                        _w0_done = True
                    else:
                        _w0_done = False
                    _up_done = True
                else:
                    _up_done = False
                    if needs_w and _geo_sched and (_has_dps or (_defer_b1 and _st_b1 is not None)):
                        if _mx_init:
                            u_init_w = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(u_init_c)
                            dp_all_w = (dp_all_fp8, dp_all_sf)
                        else:
                            u_init_w = ops.cast_f32_to_bf16(u_init_c)
                            dp_all_w = dp_all_s
                        dW0_init_b1, _h_w0_init = _sm_sched_stash_wgrad(
                            _st_b1, "w0_init", dp_all_w, u_init_w, site="geo", defer_if_stashed=_defer_b1
                        )
                        del u_init_w, dp_all_w
                        _w0_done = True
                    else:
                        _w0_done = False
                if _has_dps:
                    if not _up_done:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            u_p_init_all = torch.mm(u_init_c, w_init_stacked.t())
                    slices = u_p_init_all.split(width, dim=1)
                    if ctx.dp_stash is not None:
                        _tid_up = _current_task_id()
                        _register_dp_stash_cleanup(ctx.dp_stash, _tid_up)
                        up_slots = ctx.dp_stash["up_init"]
                        b1_ids = getattr(ctx, "_b1_ids", None)
                        dp_grads_list = []
                        for i in range(n_blocks):
                            if needs_dps[i]:
                                _bid = b1_ids[i] if (b1_ids is not None and i < len(b1_ids)) else None
                                _uk = (_tid_up, i, _bid)
                                prev_u_tup = _dp_stash_pop(up_slots, _uk)
                                prev_u = prev_u_tup[0] if prev_u_tup is not None else None
                                _dp_stash_put(up_slots, _uk, (slices[i] if prev_u is None else (prev_u + slices[i]),))
                                dp_grads_list.append(u_init_c.new_zeros(1))
                            else:
                                dp_grads_list.append(None)
                        dp_grads = tuple(dp_grads_list)
                    else:
                        dp_grads = tuple(slices[i] if needs_dps[i] else None for i in range(n_blocks))
                else:
                    dp_grads = (None,) * n_blocks
                if not _w0_done:
                    if needs_w:
                        if _mx_init:
                            u_init_w = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(u_init_c)
                            dp_all_w = (dp_all_fp8, dp_all_sf)
                            dW0_init_b1 = _sm120_stash_wgrad(_st_b1, "w0_init", dp_all_w, u_init_w)
                            del u_init_w, dp_all_w
                        else:
                            u_init_bf16 = ops.cast_f32_to_bf16(u_init_c)
                            if _wgrad_sm120:
                                dW0_init_b1 = _sm120_stash_wgrad(_st_b1, "w0_init", dp_all_s, u_init_bf16)
                            else:
                                dW0_init_b1 = bf16_mm_f32(dp_all_s, u_init_bf16, True, False)
                            del u_init_bf16
                    else:
                        dW0_init_b1 = None
            finally:
                if _h_w0_init is not None:
                    _sm_sched_join_stash(_st_b1, "w0_init", _h_w0_init)
            return (dW0_init_b1, None, None, None, None, None, *dp_grads)

        u_p_init_all = torch.mm(u_initial, w_init_stacked.t())
        slices = u_p_init_all.split(width, dim=1)
        dp_grads = tuple(slices[i] if needs_dps[i] else None for i in range(n_blocks))
        dW0_init_b1 = torch.mm(dp_all_s.t(), u_initial) if needs_w else None
        return (dW0_init_b1, None, None, None, None, None, *dp_grads)


class _GeoInitGroupFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        initial: torch.Tensor,         # 0 [E, D]
        w_init_stacked: torch.Tensor,  # 1 [n_blocks * D, D]
        b_stacked: torch.Tensor,       # 2 [n_blocks * D]
        tf32_fwd_b1: bool,             # 3
        dp_stash: dict | None = None,  # 4
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.rows = int(initial.shape[0])
        width = int(initial.shape[1]) if initial.ndim == 2 else 0
        n_blocks = int(w_init_stacked.shape[0] // width) if (width > 0 and w_init_stacked.ndim == 2) else 0
        ctx.width = width
        ctx.n_blocks = n_blocks
        use_cuda = (
            initial.is_cuda
            and initial.dtype == torch.float32
            and initial.ndim == 2
            and width >= 64
            and (width % 16 == 0)
            and n_blocks >= 1
            and w_init_stacked.shape == (n_blocks * width, width)
            and b_stacked.shape == (n_blocks * width,)
        )
        ctx.use_cuda = use_cuda
        ctx.dp_stash = dp_stash if use_cuda else None

        if use_cuda:
            load_c_geo_node_b2_library()
            ops = torch.ops.c_geo_node_b2
            init_c = _ensure_contig_a16(initial)
            init_fp8 = init_sf = None
            _silu_ok = bool(tf32_fwd_b1 and is_c_sm120_silu_enabled() and (width % 256 == 0) and (1 <= n_blocks <= 64))
            _wgrad_sm120_ok = bool((width % 64 == 0) and _sm120_wgrad_on())
            ctx._silu_ok = _silu_ok
            ctx._wgrad_sm120_ok = _wgrad_sm120_ok
            ctx._mx_fused = bool(_silu_ok and _wgrad_sm120_ok and (width % 128 == 0) and _sm120_mx_fused())
            w_init_f16 = w_init_stacked.detach().to(torch.float16).contiguous() if dp_stash is not None else None
            if ctx._mx_fused and w_init_f16 is not None:
                _load_mx_lib()
                p_init_all, init_fp8, init_sf = torch.ops.c_sm120_gemm_silu.tn_sfp16_bias_a_mxfp8(
                    init_c, w_init_f16, b_stacked, True
                )
                init_bf16 = init_c.new_empty(1, dtype=torch.bfloat16)
                _sm120_hit("geo_init_fwd")
            else:
                with _cublas_tf32_mode(tf32_fwd_b1):
                    p_init_all = F.linear(init_c, w_init_stacked, b_stacked).contiguous()
                if ctx._mx_fused:
                    _load_mx_lib()
                    init_fp8, init_sf = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(init_c)
                    init_bf16 = init_c.new_empty(1, dtype=torch.bfloat16)
                else:
                    init_bf16 = ops.cast_f32_to_bf16(init_c)
            ctx.save_for_backward(w_init_stacked, init_bf16, w_init_f16, init_fp8, init_sf)
            p_init_detached = p_init_all.detach()
            ctx.mark_non_differentiable(p_init_detached)
            if dp_stash is not None:
                dp_stash["w_init_f16"] = w_init_f16
                p_slices = tuple(init_c.new_empty(1) for _ in range(n_blocks))
            else:
                p_slices = p_init_all.split(width, dim=1)
            GEO_B2_OP_COUNTS["plans"] += 1
            return (p_init_detached, *p_slices)

        p_init_all = F.linear(initial, w_init_stacked, b_stacked)
        ctx.save_for_backward(w_init_stacked, initial, None, None, None)
        p_init_detached = p_init_all.detach()
        ctx.mark_non_differentiable(p_init_detached)
        p_slices = p_init_all.split(width, dim=1)
        return (p_init_detached, *p_slices)

    @staticmethod
    def backward(ctx, _grad_detached, *dp_list: Optional[torch.Tensor]):
        if all(g is None for g in dp_list):
            return (None, None, None, None, None)
        w_init_stacked, init_s, w_init_f16_saved, init_fp8, init_sf = ctx.saved_tensors
        needs_init, needs_w, needs_b = ctx.needs_input_grad[:3]
        n_blocks = ctx.n_blocks
        width = ctx.width

        # ---- B1 path (create_graph=True) ----
        if torch.is_grad_enabled():
            if not needs_init:
                return (None, None, None, None, None)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            stash = ctx._wgrad_stash if (ctx.use_cuda and (getattr(ctx, "_mx_fused", False) or _wgrad_sm120)) else None
            if ctx.dp_stash is not None and ctx.dp_stash.get("w_init_f16") is None:
                ctx.dp_stash["w_init_f16"] = w_init_f16_saved if w_init_f16_saved is not None else w_init_stacked.detach().to(torch.float16).contiguous()
            d_initial = _GeoInitGroupB1Node.apply(
                w_init_stacked, ctx.rows, ctx.tf32_fwd_b1, ctx.use_cuda, stash, ctx.dp_stash, *dp_list
            )
            return (d_initial, None, None, None, None)

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda:
            mx_on = getattr(ctx, "_mx_fused", False)
            _silu_ok = getattr(ctx, "_silu_ok", False)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            _is_fast15 = (n_blocks == _GEO_BLOCKS and width == _GEO_WIDTH)
            if ctx.dp_stash is not None and ctx.tf32_fwd_b1 and ctx.dp_stash.get("use_silu", True) and _silu_ok:
                b2_slots = ctx.dp_stash["b2"]
                _tid_b2 = _current_task_id()
                dp_f16_list = []
                dp_scale_list = []
                for i in range(n_blocks):
                    slot = _dp_stash_pop(b2_slots, (_tid_b2, i))
                    if dp_list[i] is not None and slot is not None and slot[0] is not None and slot[1] is not None:
                        dp_f16_list.append(slot[0])
                        dp_scale_list.append(slot[1])
                    elif dp_list[i] is not None and dp_list[i].dim() == 2 and dp_list[i].shape == (ctx.rows, width):
                        q_f16, q_sc = _quant_f32_to_sfp16_g32(dp_list[i])
                        dp_f16_list.append(q_f16)
                        dp_scale_list.append(q_sc)
                    else:
                        dp_f16_list.append(None)
                        dp_scale_list.append(None)
                w_init_f16 = w_init_f16_saved if w_init_f16_saved is not None else ctx.dp_stash.get("w_init_f16")
                if w_init_f16 is None:
                    w_init_f16 = w_init_stacked.detach().to(torch.float16).contiguous()
                if mx_on:
                    if _is_fast15:
                        d_initial_fwd, dp_all_fp8, dp_all_sf, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_pack15_sfp16_gemm_mxfp8(
                            dp_f16_list, dp_scale_list, w_init_f16, int(ctx.rows), bool(needs_init), bool(needs_b)
                        )
                    else:
                        d_initial_fwd, dp_all_fp8, dp_all_sf, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_packN_sfp16_gemm_mxfp8(
                            dp_f16_list, dp_scale_list, w_init_f16, int(ctx.rows), bool(needs_init), bool(needs_b)
                        )
                    dp_all_bf16 = (dp_all_fp8, dp_all_sf)
                else:
                    if _is_fast15:
                        d_initial_fwd, dp_all_bf16, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_pack15_sfp16_gemm(
                            dp_f16_list, dp_scale_list, w_init_f16, int(ctx.rows), bool(needs_init), bool(needs_b)
                        )
                    else:
                        d_initial_fwd, dp_all_bf16, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_packN_sfp16_gemm(
                            dp_f16_list, dp_scale_list, w_init_f16, int(ctx.rows), bool(needs_init), bool(needs_b)
                        )
                _sm120_hit("geo_init_b2_fwd")
                _SM120_AQ_COUNTS["act_quant_hits"] += 1
            elif mx_on:
                if _is_fast15:
                    d_initial_fwd, dp_all_fp8, dp_all_sf, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_pack15_gemm_mxfp8(
                        list(dp_list), w_init_stacked, int(ctx.rows), bool(needs_init), bool(needs_b)
                    )
                else:
                    d_initial_fwd, dp_all_fp8, dp_all_sf, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_packN_gemm_mxfp8(
                        list(dp_list), w_init_stacked, int(ctx.rows), bool(needs_init), bool(needs_b)
                    )
                dp_all_bf16 = (dp_all_fp8, dp_all_sf)
                _sm120_hit("geo_init_b2_fwd")
            elif _silu_ok:
                if _is_fast15:
                    d_initial_fwd, dp_all_bf16, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_pack15_gemm(
                        list(dp_list), w_init_stacked, int(ctx.rows), bool(needs_init), bool(needs_b)
                    )
                else:
                    d_initial_fwd, dp_all_bf16, db0_stacked = torch.ops.c_sm120_gemm_silu.geo_init_packN_gemm(
                        list(dp_list), w_init_stacked, int(ctx.rows), bool(needs_init), bool(needs_b)
                    )
                _sm120_hit("geo_init_b2_fwd")
            else:
                ops = torch.ops.c_geo_node_b2
                if _is_fast15:
                    dp_all_f32, dp_all_bf16, db0_stacked = ops.geo_pack15_w256_colsum(
                        list(dp_list), ctx.rows, w_init_stacked.device
                    )
                else:
                    dp_all_f32, dp_all_bf16, db0_stacked = ops.geo_packN_generic_colsum(
                        list(dp_list), ctx.rows, int(width), w_init_stacked.device
                    )
                if needs_init:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        d_initial_fwd = torch.mm(dp_all_f32, w_init_stacked)
                else:
                    d_initial_fwd = None
                del dp_all_f32
            stash = getattr(ctx, "_wgrad_stash", None)
            if needs_w:
                init_w = (init_fp8, init_sf) if mx_on else init_s
                if mx_on or _wgrad_sm120 or bool(stash):
                    # Join any deferred B1 accum_async entry, then run final solo wgrad at full 110 SMs!
                    from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key as _wg_skey
                    _wk_wi = _wg_skey("w0_init")
                    if stash is not None and _wk_wi in stash and stash[_wk_wi][0] == "accum_async":
                        _e = stash[_wk_wi]
                        _sm_sched_join(_e[2], extra_outputs=(_e[1],))
                        stash[_wk_wi] = ("accum", _e[1], _e[3]) if len(_e) >= 4 else ("accum", _e[1])
                    dW0_init_fwd = _geo_finish_wgrad_parity(stash, "w0_init", dp_all_bf16, init_w)
                else:
                    dW0_init_fwd = bf16_mm_f32(dp_all_bf16, init_s, True, False)
                del init_w
            else:
                dW0_init_fwd = None
            del dp_all_bf16
            return (
                d_initial_fwd,
                dW0_init_fwd,
                db0_stacked if needs_b else None,
                None,
                None,
            )

        dtype = w_init_stacked.dtype
        dev = w_init_stacked.device
        zero = None
        parts = []
        for g in dp_list:
            if g is None:
                if zero is None:
                    zero = torch.zeros((ctx.rows, width), dtype=dtype, device=dev)
                parts.append(zero)
            else:
                parts.append(g)
        dp_all = torch.cat(parts, dim=1)
        d_initial_fwd = torch.mm(dp_all, w_init_stacked) if needs_init else None
        dW0_init_fwd = torch.mm(dp_all.t(), init_s) if needs_w else None
        db0_stacked = dp_all.sum(dim=0) if needs_b else None
        return (d_initial_fwd, dW0_init_fwd, db0_stacked, None, None)


# -----------------------------------------------------------------------------
# Per-Block Geometry MLP (p_init_i + messages @ W0_msg^T -> SiLU -> @ W1^T + b1)
# -----------------------------------------------------------------------------
class _GeoBlockB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,      # 0 [E, 256]
        w0_msg: torch.Tensor,  # 1 [256, 256] (may be strided narrow view)
        w1: torch.Tensor,      # 2 [256, 256]
        p_f32: torch.Tensor,   # 3 [E, 256] token
        tf32_fwd_b1: bool,     # 4
        use_cuda: bool,        # 5
        wgrad_stash: dict | None = None,  # 6
        p_data: Optional[torch.Tensor] = None,
        p_scale: Optional[torch.Tensor] = None,
        act_stash: dict | None = None,
        aq_modes: tuple[int, int, int] = (0, 0, 0),
        dp_stash: dict | None = None,
        block_idx: int = -1,
        d_res_b1: Optional[torch.Tensor] = None,
        silu_ok_frozen: Optional[bool] = None,
    ):
        ctx.set_materialize_grads(False)
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.use_cuda = bool(use_cuda)
        ctx.wgrad_stash = wgrad_stash
        ctx.act_stash = act_stash
        ctx.aq_modes = aq_modes
        ctx.dp_stash = dp_stash
        ctx.block_idx = int(block_idx)
        width = int(w1.shape[0])
        ctx.width = width

        if use_cuda:
            ops = torch.ops.c_geo_node_b2
            dy_c = _ensure_contig_a16(dy)
            _silu_ok = (
                bool(silu_ok_frozen)
                if silu_ok_frozen is not None
                else bool(tf32_fwd_b1 and is_c_sm120_silu_enabled() and (width % 256 == 0))
            )
            _wgrad_sm120_ok = bool((width % 64 == 0) and _sm120_wgrad_on())
            ctx._silu_ok = _silu_ok
            ctx._wgrad_sm120_ok = _wgrad_sm120_ok
            with _cublas_tf32_mode(tf32_fwd_b1):
                dh_scale = None
                p_store = p_f32
                ctx._mx_fused = bool(_silu_ok and aq_modes == (2, 2, 2) and _wgrad_sm120_ok and _sm120_mx_fused())
                dp_fp8 = dp_sf = dy_fp8 = dy_sf = None
                if dp_stash is not None and _silu_ok and dp_stash.get("use_silu", True) and aq_modes[0] == 2 and aq_modes[1] == 2:
                    p_store = p_data
                    if ctx._mx_fused:
                        _load_mx_lib()
                        if width == _GEO_WIDTH:
                            dh_f32, dh_scale, dp_f16, dp_scale, dp_fp8, dp_sf, dy_fp8, dy_sf = torch.ops.c_sm120_gemm_silu.nn_silu_b1_save_q_dp16_mxfp8(
                                dy_c, w1, p_data, p_scale
                            )
                        else:
                            dh_f32, dh_scale, dp_f16, dp_scale, dp_fp8, dp_sf, dy_fp8, dy_sf = torch.ops.c_sm120_gemm_silu.sfp16_nn_silu_b1_save_q_dp16_mxfp8(
                                dy_c, _get_w_f16(w1), p_data, p_scale
                            )
                        dp_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                        dy_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                    else:
                        dh_f32, dh_scale, dp_f16, dp_scale, dp_bf16, dy_bf16 = torch.ops.c_sm120_gemm_silu.nn_silu_b1_save_q_dp16(
                            dy_c, w1, p_data, p_scale
                        )
                    if d_res_b1 is not None:
                        d_msg = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm_add(
                            dp_f16, dp_scale, _get_w_f16(w0_msg), _ensure_contig_a16(d_res_b1), False, -1
                        )
                    else:
                        d_msg = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm(
                            dp_f16, dp_scale, _get_w_f16(w0_msg), -1
                        )
                    _tid_blk_b1 = _current_task_id()
                    ctx._b1_id = id(ctx)
                    _dp_stash_put(dp_stash["b1"], (_tid_blk_b1, ctx.block_idx), (dp_f16, dp_scale, ctx._b1_id))
                    _register_dp_stash_cleanup(dp_stash, _tid_blk_b1)
                    dp_ret = dy_c.new_zeros(1)
                    dp_ret._e113_b1_id = ctx._b1_id
                    _sm120_hit("geo_blk_b1")
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                else:
                    if _silu_ok:
                        if ctx._mx_fused:
                            _load_mx_lib()
                            p_store = p_data
                            dh_f32, dh_scale, dp_f32, dp_fp8, dp_sf, dy_fp8, dy_sf = torch.ops.c_sm120_gemm_silu.nn_silu_b1_save_q2_mxfp8(
                                dy_c, w1, p_data, p_scale
                            )
                            dp_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                            dy_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                        elif aq_modes[0] != 0:
                            p_store = p_data
                            dh_f32, dh_scale, dp_f32, dp_bf16, dy_bf16 = torch.ops.c_sm120_gemm_silu.nn_silu_b1_save_q(
                                dy_c, w1, p_data, p_scale, aq_modes[0], aq_modes[1]
                            )
                            _SM120_AQ_COUNTS["act_quant_hits"] += 1
                        else:
                            dh_f32, dp_f32, dp_bf16, dy_bf16 = torch.ops.c_sm120_gemm_silu.nn_silu_b1_save(
                                dy_c, w1, p_f32
                            )
                        _sm120_hit("geo_blk_b1")
                    else:
                        dh_f32 = torch.mm(dy_c, w1)
                        if width == _GEO_WIDTH:
                            dp_f32, dp_bf16, dy_bf16 = ops.geo_silu_b1_w256(p_f32, dh_f32, dy_c)
                        else:
                            dp_f32, dp_bf16, dy_bf16 = ops.geo_silu_b1_generic(p_f32, dh_f32, dy_c)
                    d_msg = torch.mm(dp_f32, w0_msg)
                    if d_res_b1 is not None:
                        d_msg = d_msg + d_res_b1
                    dp_ret = dp_f32
            ctx._p_scale = p_scale
            ctx._dh_scale = dh_scale
            ctx.save_for_backward(w0_msg, w1, p_store, dh_f32, dp_bf16, dy_bf16, dp_fp8, dp_sf, dy_fp8, dy_sf)
            GEO_B2_OP_COUNTS["b1"] += 1
            return dp_ret, d_msg

        dh = torch.mm(dy, w1)
        dp = _silu_b1_py(p_f32, dh)
        d_msg = torch.mm(dp, w0_msg)
        if d_res_b1 is not None:
            d_msg = d_msg + d_res_b1
        ctx.save_for_backward(w0_msg, w1, p_f32, dh, dp, dy, None, None, None, None)
        return dp, d_msg

    @staticmethod
    def backward(ctx, u_p_init: Optional[torch.Tensor], u_msg: Optional[torch.Tensor]):
        if u_p_init is None and u_msg is None:
            return (None,) * len(ctx.needs_input_grad)
        w0_msg, w1, p_f32, dh_f32, dp_s, dy_s, dp_fp8, dp_sf, dy_fp8, dy_sf = ctx.saved_tensors
        needs_dy, needs_w0m, needs_w1, needs_p = ctx.needs_input_grad[:4]

        if ctx.use_cuda:
            if ctx.dp_stash is not None and u_p_init is not None:
                _tid_b = _current_task_id()
                _bid = getattr(ctx, "_b1_id", None)
                _up_tup = _dp_stash_pop(ctx.dp_stash["up_init"], (_tid_b, ctx.block_idx, _bid))
                if _up_tup is None and _bid is not None:
                    _up_tup = _dp_stash_pop(ctx.dp_stash["up_init"], (_tid_b, ctx.block_idx, None))
                if _up_tup is None:
                    _up_tup = _dp_stash_pop(ctx.dp_stash["up_init"], (_tid_b, ctx.block_idx))
                u_p_init = _up_tup[0] if _up_tup is not None else None
            if u_p_init is None and u_msg is None:
                return (None,) * len(ctx.needs_input_grad)
            ops = torch.ops.c_geo_node_b2
            d_p_b1_scale = None
            mx_on = getattr(ctx, "_mx_fused", False)
            _silu_ok = getattr(ctx, "_silu_ok", False)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            _u_dy_fused = None
            u_h_f16 = u_h_scale = None
            if (u_msg is not None or u_p_init is not None) and _silu_ok:
                # P0-2b: Route u_msg=None (when u_p_init is not None) through the exact same fused producer
                # as u_msg=zeros, with save_a_mx/save_a_bf16=False so u_msg_bf16 & dW0_msg_b1 stay None.
                if u_msg is not None:
                    u_msg_c = _ensure_contig_a16(u_msg)
                else:
                    u_msg_c = u_p_init.new_zeros(u_p_init.shape, dtype=torch.float32)
                _save_u_msg = bool(needs_w0m and u_msg is not None)
                if mx_on and ctx.aq_modes[2] == 2:
                    if ctx.width == _GEO_WIDTH:
                        _u_dy_fused, u_h_fp8, u_h_sf, d_p_b1, d_p_b1_scale, u_msg_fp8, u_msg_sf = torch.ops.c_sm120_gemm_silu.tn_geo_silu_b2_w2_dual_q_mxfp8(
                            u_msg_c, w0_msg, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                            u_p_init, _get_w_f16(w1), _save_u_msg
                        )
                        u_h_f32 = None
                    else:
                        u_h_f16, u_h_scale, u_h_fp8, u_h_sf, d_p_b1, d_p_b1_scale, u_msg_fp8, u_msg_sf = torch.ops.c_sm120_gemm_silu.tn_silu_b2_dual_q_uh16_mxfp8(
                            u_msg_c, w0_msg, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                            u_p_init, _save_u_msg
                        )
                        u_h_f32 = None
                    u_h_bf16 = (u_h_fp8, u_h_sf)
                    u_msg_bf16 = (u_msg_fp8, u_msg_sf) if (u_msg is not None and u_msg_fp8 is not None) else None
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                elif mx_on:
                    u_h_f32, u_h_fp8, u_h_sf, d_p_b1, d_p_b1_scale, u_msg_fp8, u_msg_sf = torch.ops.c_sm120_gemm_silu.tn_silu_b2_dual_q_mxfp8(
                        u_msg_c, w0_msg, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                        u_p_init, _save_u_msg, ctx.aq_modes[2]
                    )
                    u_h_bf16 = (u_h_fp8, u_h_sf)
                    u_msg_bf16 = (u_msg_fp8, u_msg_sf) if (u_msg is not None and u_msg_fp8 is not None) else None
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                elif ctx.aq_modes[0] != 0:
                    u_h_f32, u_h_bf16, d_p_b1, d_p_b1_scale, u_msg_bf16 = torch.ops.c_sm120_gemm_silu.tn_silu_b2_dual_q(
                        u_msg_c, w0_msg, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                        u_p_init, _save_u_msg, ctx.aq_modes[0], ctx.aq_modes[1], ctx.aq_modes[2]
                    )
                    if u_msg is None:
                        u_msg_bf16 = None
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                else:
                    u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16 = torch.ops.c_sm120_gemm_silu.tn_silu_b2_dual(
                        u_msg_c, w0_msg, p_f32, dh_f32, u_p_init, _save_u_msg
                    )
                    if u_msg is None:
                        u_msg_bf16 = None
                _sm120_hit("geo_blk_b2_b1")
            else:
                if ctx.aq_modes[0] != 0:
                    M_g, N_g = p_f32.shape
                    if ctx.aq_modes[0] == 2:
                        p_f32 = (p_f32.float().reshape(M_g, N_g // 32, 32) * (ctx._p_scale.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)).reshape(M_g, N_g)
                    else:
                        p_f32 = p_f32.float()
                    if ctx.aq_modes[1] == 2:
                        dh_f32 = (dh_f32.float().reshape(M_g, N_g // 32, 32) * (ctx._dh_scale.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)).reshape(M_g, N_g)
                if u_msg is not None:
                    u_msg_c = _ensure_contig_a16(u_msg)
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        u_p_msg = torch.mm(u_msg_c, w0_msg.t())
                else:
                    u_msg_c = None
                    u_p_msg = None

                if ctx.width == _GEO_WIDTH:
                    u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16 = ops.geo_silu_b2_w256(
                        p_f32,
                        dh_f32,
                        u_p_init,
                        u_p_msg,
                        u_msg_c if needs_w0m else None,
                    )
                else:
                    u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16 = ops.geo_silu_b2_generic(
                        p_f32,
                        dh_f32,
                        u_p_init,
                        u_p_msg,
                        u_msg_c if needs_w0m else None,
                    )
                del u_p_msg

            _geo_sched = _wgrad_sm120 and _sm_sched_on("geo")
            _defer_b1 = _sm_sched_defer_b1()
            _st_b1 = ctx.wgrad_stash if needs_p else None
            _h_w1_b1 = None
            _h_w0m_b1 = None
            try:
                dy_w = (dy_fp8, dy_sf) if mx_on else dy_s
                dp_w = (dp_fp8, dp_sf) if mx_on else dp_s
                # Launch dW1_b1 & dW0_msg_b1 async BEFORE u_dy = u_h @ w1^T!
                if _geo_sched and (needs_dy or (_defer_b1 and _st_b1 is not None)):
                    if needs_w1:
                        dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                            _st_b1, "w1", dy_w, u_h_bf16, site="geo", defer_if_stashed=_defer_b1, param=w1)
                    else:
                        dW1_b1 = None
                    del u_h_bf16, dy_w
                    if needs_w0m and u_msg_bf16 is not None:
                        dW0_msg_b1, _h_w0m_b1 = _sm_sched_stash_wgrad(
                            _st_b1, "w0m", dp_w, u_msg_bf16, site="geo", defer_if_stashed=_defer_b1, param=w0_msg)
                    else:
                        dW0_msg_b1 = None
                    del u_msg_bf16, dp_w
                    _geo_b1_w_done = True
                else:
                    _geo_b1_w_done = False

                if needs_dy and _u_dy_fused is not None:
                    u_dy = _u_dy_fused
                elif needs_dy and u_h_f16 is not None:
                    u_dy = torch.ops.c_sm120_gemm_silu.sfp16_tn_bias_residual(
                        u_h_f16, u_h_scale, _get_w_f16(w1), None, None
                    )
                elif needs_dy:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        u_dy = torch.mm(u_h_f32, w1.t())
                else:
                    u_dy = None
                del u_h_f32, u_h_f16, u_h_scale

                if not _geo_b1_w_done:
                    if needs_w1:
                        dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dy_w, u_h_bf16, param=w1) if (_st_b1 is not None or mx_on or _wgrad_sm120) else bf16_mm_f32(dy_s, u_h_bf16, True, False)
                    else:
                        dW1_b1 = None
                    del u_h_bf16, dy_w
                    if needs_w0m and u_msg_bf16 is not None:
                        dW0_msg_b1 = _sm120_stash_wgrad(_st_b1, "w0m", dp_w, u_msg_bf16, param=w0_msg) if (mx_on or _wgrad_sm120) else bf16_mm_f32(dp_s, u_msg_bf16, True, False)
                    else:
                        dW0_msg_b1 = None
                    del u_msg_bf16, dp_w
            finally:
                _err_j = None
                if _h_w1_b1 is not None:
                    try:
                        _sm_sched_join_stash(_st_b1, "w1", _h_w1_b1)
                    except BaseException as exc:
                        _err_j = exc
                if _h_w0m_b1 is not None:
                    try:
                        _sm_sched_join_stash(_st_b1, "w0m", _h_w0m_b1)
                    except BaseException as exc:
                        if _err_j is None:
                            _err_j = exc
                if _err_j is not None:
                    raise _err_j
            GEO_B2_OP_COUNTS["b2_b1"] += 1
            if ctx.aq_modes[0] != 0:
                if needs_p and ctx.act_stash is not None:
                    # If fell back to FP32 d_p_b1 when dp_mode==2, mark scale None so consumer handles both
                    _stash_b1_act(ctx.act_stash, "d_p_b1", id(ctx), d_p_b1, d_p_b1_scale)
                    p_grad_ret = w0_msg.new_zeros(1)
                else:
                    p_grad_ret = None
            else:
                p_grad_ret = d_p_b1 if needs_p else None
            return (
                u_dy,
                dW0_msg_b1,
                dW1_b1,
                p_grad_ret,
                None, None, None, None, None, None, None, None, None,
                u_msg if ctx.needs_input_grad[13] else None,
                None,
            )

        u_p = None
        if u_p_init is not None:
            u_p = u_p_init
        if u_msg is not None:
            u_p_msg = torch.mm(u_msg, w0_msg.t())
            u_p = u_p_msg if u_p is None else (u_p + u_p_msg)
        u_h, d_p_b1 = _silu_b2_py(p_f32, dh_f32, u_p)
        u_dy = torch.mm(u_h, w1.t()) if needs_dy else None
        dW1_b1 = torch.mm(dy_s.t(), u_h) if needs_w1 else None
        dW0_msg_b1 = torch.mm(dp_s.t(), u_msg) if (needs_w0m and u_msg is not None) else None
        return (
            u_dy,
            dW0_msg_b1,
            dW1_b1,
            d_p_b1 if needs_p else None,
            None, None, None, None, None, None, None, None, None,
            u_msg if ctx.needs_input_grad[13] else None,
            None,
        )


class _GeoBlockFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        p_slice: torch.Tensor,          # 0 [E, 256] (carries grad to _GeoInitGroupFwdNode)
        messages: torch.Tensor,         # 1 [E, 256]
        p_init_detached: torch.Tensor,  # 2 [E, 3840] (non-diff)
        block_idx: int,                 # 3
        w0_msg: torch.Tensor,           # 4 [256, 256]
        w1: torch.Tensor,               # 5 [256, 256]
        b1: torch.Tensor,               # 6 [256]
        tf32_fwd_b1: bool,              # 7
        dp_stash: dict | None = None,   # 8
        silu_ok_frozen: Optional[bool] = None,  # 9
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        ctx._act_stash = {}
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.block_idx = int(block_idx)
        ctx.dp_stash = dp_stash
        ctx._b1_param = b1
        width = int(messages.shape[1]) if messages.ndim == 2 else 0
        ctx.width = width
        if messages.is_cuda and (
            p_slice.device != messages.device
            or p_init_detached.device != messages.device
            or w0_msg.device != messages.device
            or w1.device != messages.device
            or b1.device != messages.device
        ):
            raise RuntimeError(
                f"mixprec: Geo block {block_idx} device mismatch "
                f"(messages={messages.device}, p_slice={p_slice.device}, p_init={p_init_detached.device}, w0={w0_msg.device}, w1={w1.device}, b1={b1.device})"
            )
        use_cuda = (
            messages.is_cuda
            and messages.dtype == torch.float32
            and messages.ndim == 2
            and width >= 64
            and (width % 16 == 0)
            and w0_msg.shape == (width, width)
            and w1.shape == (width, width)
            and b1.shape == (width,)
        )
        ctx.use_cuda = use_cuda
        if dp_stash is not None and (not use_cuda or not tf32_fwd_b1):
            raise RuntimeError(
                "mixprec: mid-plan switch to non-CUDA/non-TF32 Geo block is incompatible with active dp_stash"
            )

        if use_cuda:
            load_c_geo_node_b2_library()
            ops = torch.ops.c_geo_node_b2
            msg_c = _ensure_contig_a16(messages)
            if dp_stash is not None and "use_silu" in dp_stash:
                _silu_ok = bool(dp_stash["use_silu"])
            elif silu_ok_frozen is not None:
                _silu_ok = bool(silu_ok_frozen)
            else:
                _silu_ok = bool(tf32_fwd_b1 and is_c_sm120_silu_enabled() and (width % 256 == 0))
            _wgrad_sm120_ok = bool((width % 64 == 0) and _sm120_wgrad_on())
            ctx._silu_ok = _silu_ok
            ctx._wgrad_sm120_ok = _wgrad_sm120_ok
            with _cublas_tf32_mode(tf32_fwd_b1):
                aq_modes = (
                    dp_stash.get("aq_modes", (0, 0, 0))
                    if (dp_stash is not None and _silu_ok)
                    else (_sm120_aq_modes() if _silu_ok else (0, 0, 0))
                )
                ctx.aq_modes = aq_modes
                p_scale = None
                h_fp8 = h_sf = msg_fp8 = msg_sf = None
                ctx._mx_fused = bool(_silu_ok and aq_modes == (2, 2, 2) and _wgrad_sm120_ok and _sm120_mx_fused())
                _y_fused = None
                if ctx._mx_fused:
                    _load_mx_lib()
                    if width == _GEO_WIDTH:
                        p_f32, p_scale, _y_fused, h_fp8, h_sf, msg_fp8, msg_sf = torch.ops.c_sm120_gemm_silu.tn_geo_add_silu_w2_fwd_ps16_mxfp8(
                            msg_c, w0_msg, p_init_detached, int(block_idx), _get_w_f16(w1), b1
                        )
                    else:
                        p_f32, p_scale, h_f16, h_scale, h_fp8, h_sf, msg_fp8, msg_sf = torch.ops.c_sm120_gemm_silu.tn_geo_add_silu_fwd_ps16_h16_mxfp8(
                            msg_c, w0_msg, p_init_detached, int(block_idx)
                        )
                        _y_fused = torch.ops.c_sm120_gemm_silu.sfp16_tn_bias_residual(
                            h_f16, h_scale, _get_w_f16(w1), b1, None
                        )
                        del h_f16, h_scale
                    h_bf16 = msg_c.new_empty(1, dtype=torch.bfloat16)
                    msg_bf16 = msg_c.new_empty(1, dtype=torch.bfloat16)
                    _sm120_hit("geo_blk_fwd")
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    p_anchor = msg_c.new_empty(1)
                elif _silu_ok and aq_modes[0] != 0:
                    p_f32, p_scale, h_f32, h_bf16, msg_bf16 = torch.ops.c_sm120_gemm_silu.tn_geo_add_silu_fwd_q(
                        msg_c, w0_msg, p_init_detached, int(block_idx), aq_modes[0]
                    )
                    _sm120_hit("geo_blk_fwd")
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    p_anchor = msg_c.new_empty(1)
                elif _silu_ok:
                    p_f32, h_f32, h_bf16, msg_bf16 = torch.ops.c_sm120_gemm_silu.tn_geo_add_silu_fwd(
                        msg_c, w0_msg, p_init_detached, int(block_idx)
                    )
                    _sm120_hit("geo_blk_fwd")
                    p_anchor = p_f32
                else:
                    p_msg = torch.mm(msg_c, w0_msg.t())
                    if width == _GEO_WIDTH and p_init_detached.shape[1] == _GEO_BLOCKS * _GEO_WIDTH:
                        p_f32, h_f32, h_bf16, msg_bf16 = ops.geo_add_silu_fwd_w256(
                            p_init_detached, int(block_idx), p_msg, msg_c
                        )
                    else:
                        p_f32, h_f32, h_bf16, msg_bf16 = ops.geo_add_silu_fwd_generic(
                            p_init_detached, int(block_idx), p_msg, msg_c
                        )
                    del p_msg
                    p_anchor = p_f32
                if _y_fused is not None:
                    y = _y_fused
                else:
                    y = F.linear(h_f32, w1, b1)
                    del h_f32
            ctx._p_scale = p_scale
            ctx.save_for_backward(w0_msg, w1, msg_bf16, h_bf16, p_f32, p_anchor, h_fp8, h_sf, msg_fp8, msg_sf)
            GEO_B2_OP_COUNTS["fwd"] += 1
            return y, p_anchor

        p = p_slice + torch.mm(messages, w0_msg.t())
        h = _silu_fwd_py(p)
        y = F.linear(h, w1, b1)
        p_tok = p.view_as(p)
        ctx.save_for_backward(w0_msg, w1, messages, h, p_tok, p_tok, None, None, None, None)
        return y, p_tok

    @staticmethod
    def backward(ctx, dy: Optional[torch.Tensor], d_p_b1: Optional[torch.Tensor]):
        if dy is None and d_p_b1 is None:
            return (None,) * len(ctx.needs_input_grad)
        w0_msg, w1, msg_s, h_s, p_tok, p_anchor, h_fp8, h_sf, msg_fp8, msg_sf = ctx.saved_tensors
        needs_pslice, needs_msg, _, _, needs_w0m, needs_w1, needs_b1 = ctx.needs_input_grad[:7]

        # ---- B1 path (create_graph=True) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * len(ctx.needs_input_grad)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            stash = ctx._wgrad_stash if (ctx.use_cuda and (getattr(ctx, "_mx_fused", False) or _wgrad_sm120)) else None
            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            act_stash = ctx._act_stash if aq_modes[0] != 0 else None
            _d_res_b1 = _pop_rev_res(ctx.dp_stash, "rev_res_b1", ctx.block_idx) if ctx.use_cuda else None
            dp_ret, d_msg = _GeoBlockB1Node.apply(
                dy, w0_msg, w1,
                p_anchor if aq_modes[0] != 0 else p_tok,
                ctx.tf32_fwd_b1, ctx.use_cuda, stash,
                p_tok if aq_modes[0] != 0 else None,
                getattr(ctx, "_p_scale", None),
                act_stash, aq_modes,
                ctx.dp_stash if ctx.use_cuda else None,
                ctx.block_idx,
                _d_res_b1,
                getattr(ctx, "_silu_ok", False),
            )
            return (
                dp_ret if needs_pslice else None,
                d_msg if needs_msg else None,
                None, None, None, None, None, None, None, None,
            )

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda:
            ops = torch.ops.c_geo_node_b2
            mx_on = getattr(ctx, "_mx_fused", False)
            _silu_ok = getattr(ctx, "_silu_ok", False)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            msg_bf16, h_bf16, p_f32 = msg_s, h_s, p_tok
            _geo_sched = _wgrad_sm120 and _sm_sched_on("geo")
            _h_w1_fwd = None
            _h_w0m_fwd = None
            _b1p_pop = None
            _gb1_pop = None
            _rest_b1_fn = None
            try:
                stash = getattr(ctx, "_wgrad_stash", None) if (d_p_b1 is not None) else None
                _has_stash = bool(stash)
                _act_stash_cur = getattr(ctx, "_act_stash", None) if (d_p_b1 is not None) else None
                _d_res_b2 = _pop_rev_res(ctx.dp_stash, "rev_res_b2", ctx.block_idx)
                if dy is not None:
                    dy_c = _ensure_contig_a16(dy)
                    if mx_on:
                        _b1p = getattr(ctx, "_b1_param", None)
                        ctx._b1_param = None
                        _gb1 = None
                        if needs_b1:
                            from kernels.c_sm120_gemm_wgrad.wgrad_ops import (
                                pop_param_grad_for_beta1 as _pop_b1,
                                restore_param_grad_if_missing as _rest_b1,
                            )
                            _rest_b1_fn = _rest_b1
                            _gb1 = _pop_b1(_b1p)
                            _live_bwd = (
                                dy, dy_c, d_p_b1, _d_res_b2, stash, _act_stash_cur,
                                w0_msg, w1, msg_s, h_s, p_tok, p_anchor,
                                h_fp8, h_sf, msg_fp8, msg_sf, getattr(ctx, "_p_scale", None),
                            )
                            if _gb1 is not None and _any_tensor_overlaps_py(_gb1, _live_bwd):
                                _rest_b1(_b1p, _gb1)
                                _gb1 = None
                            elif _gb1 is not None:
                                _b1p_pop = _b1p
                                _gb1_pop = _gb1
                        if ctx.width == _GEO_WIDTH:
                            if _gb1 is not None:
                                dy_fp8, dy_sf, db1 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8_beta1(dy_c, _gb1)
                            else:
                                dy_fp8, dy_sf, db1 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8(dy_c)
                        else:
                            if _gb1 is not None:
                                dy_fp8, dy_sf, db1 = torch.ops.c_sm120_gemm_silu.cast_dy_colsum_mxfp8_beta1(dy_c, _gb1)
                            else:
                                dy_fp8, dy_sf, db1 = torch.ops.c_sm120_gemm_silu.cast_dy_colsum_mxfp8(dy_c)
                        dy_bf16 = (dy_fp8, dy_sf)
                        h_w = (h_fp8, h_sf)
                    else:
                        if ctx.width == _GEO_WIDTH:
                            dy_bf16, db1 = ops.geo_cast_dy_colsum_w256(dy_c)
                        else:
                            dy_bf16, db1 = ops.geo_cast_dy_colsum_generic(dy_c)
                        h_w = h_bf16
                    if needs_w1:
                        if _geo_sched and not _geo_needs_bf16_split_for_fp8_parity(stash, "w1", dy_bf16, h_w):
                            dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dy_bf16, h_w, site="geo", param=w1)
                        elif mx_on or _wgrad_sm120 or _has_stash:
                            dW1_fwd = _geo_finish_wgrad_parity(stash, "w1", dy_bf16, h_w, param=w1)
                        else:
                            dW1_fwd = bf16_mm_f32(dy_bf16, h_bf16, True, False)
                    else:
                        dW1_fwd = None
                    del dy_bf16
                    dp_total_f16 = None
                    dp_total_scale = None
                    dp_total_f32 = None
                    aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
                    if ctx.dp_stash is not None and _silu_ok and aq_modes[0] == 2:
                        act_stash = getattr(ctx, "_act_stash", None)
                        prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
                        eff_prior_mode = aq_modes[2] if (prior_data is None or prior_data.dtype == torch.float16) else 0
                        if mx_on:
                            if ctx.width == _GEO_WIDTH or eff_prior_mode != 2:
                                dp_total_f16, dp_total_scale, dp_total_fp8, dp_total_sf, _ = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_dp16_mxfp8(
                                    dy_c, w1, p_f32, getattr(ctx, "_p_scale", None),
                                    prior_data, prior_scale, False, eff_prior_mode
                                )
                            else:
                                dp_total_f16, dp_total_scale, dp_total_fp8, dp_total_sf, _ = torch.ops.c_sm120_gemm_silu.sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8(
                                    dy_c, _get_w_f16(w1), p_f32, getattr(ctx, "_p_scale", None),
                                    prior_data, prior_scale, False, eff_prior_mode
                                )
                            dp_total_bf16 = (dp_total_fp8, dp_total_sf)
                        else:
                            dp_total_f16, dp_total_scale, dp_total_bf16, _ = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_dp16(
                                dy_c, w1, p_f32, getattr(ctx, "_p_scale", None),
                                prior_data, prior_scale, False, eff_prior_mode
                            )
                        _sm120_hit("geo_blk_b2_fwd")
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif mx_on and aq_modes[0] == 2:
                        act_stash = getattr(ctx, "_act_stash", None)
                        prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
                        eff_prior_mode = aq_modes[2] if (prior_data is None or prior_data.dtype == torch.float16) else 0
                        dp_total_f32, dp_total_fp8, dp_total_sf, _ = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_mxfp8(
                            dy_c, w1, p_f32, getattr(ctx, "_p_scale", None),
                            prior_data, prior_scale, False, eff_prior_mode
                        )
                        dp_total_bf16 = (dp_total_fp8, dp_total_sf)
                        _sm120_hit("geo_blk_b2_fwd")
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif _silu_ok and aq_modes[0] != 0:
                        act_stash = getattr(ctx, "_act_stash", None)
                        prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
                        eff_prior_mode = aq_modes[2] if (prior_data is None or prior_data.dtype == torch.float16) else 0
                        dp_total_f32, dp_total_bf16, _ = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q(
                            dy_c, w1, p_f32, getattr(ctx, "_p_scale", None),
                            prior_data, prior_scale, False, aq_modes[0], eff_prior_mode
                        )
                        _sm120_hit("geo_blk_b2_fwd")
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif _silu_ok:
                        prior_c = _ensure_contig_a16(d_p_b1) if d_p_b1 is not None else None
                        dp_total_f32, dp_total_bf16, _ = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual(
                            dy_c, w1, p_f32, prior_c, False
                        )
                        _sm120_hit("geo_blk_b2_fwd")
                    else:
                        prior_c = _ensure_contig_a16(d_p_b1) if d_p_b1 is not None else None
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            dh_b2 = torch.mm(dy_c, w1)
                        if ctx.width == _GEO_WIDTH:
                            dp_total_f32, dp_total_bf16 = ops.geo_silu_bwd_accum_w256(
                                p_f32, dh_b2, prior_c
                            )
                        else:
                            dp_total_f32, dp_total_bf16 = ops.geo_silu_bwd_accum_generic(
                                p_f32, dh_b2, prior_c
                            )
                        del dh_b2
                else:
                    if needs_w1 and (mx_on or _wgrad_sm120 or _has_stash):
                        if _geo_sched:
                            dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", None, None, site="geo", param=w1)
                        else:
                            dW1_fwd = _sm120_finish_wgrad(stash, "w1", None, None, param=w1)
                    else:
                        dW1_fwd = None
                    db1 = None
                    dp_total_f16 = None
                    dp_total_scale = None
                    dp_total_f32 = None
                    aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
                    if aq_modes[0] != 0:
                        act_stash = getattr(ctx, "_act_stash", None)
                        prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
                        if prior_data is not None and prior_data.dtype == torch.float16:
                            dp_deq_f32, dp_total_bf16, _ = torch.ops.c_sm120_gemm_swiglu.dequant_sfp16_colsum_bf16(prior_data, prior_scale)
                            if mx_on:
                                dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_deq_f32)
                            if ctx.dp_stash is not None:
                                dp_total_f16, dp_total_scale = prior_data, prior_scale
                                del dp_deq_f32
                            else:
                                dp_total_f32 = dp_deq_f32
                        else:
                            dp_total_f32 = _ensure_contig_a16(prior_data)
                            if mx_on:
                                dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_total_f32)
                            else:
                                dp_total_bf16 = ops.cast_f32_to_bf16(dp_total_f32)
                            if ctx.dp_stash is not None:
                                dp_total_f16, dp_total_scale = _quant_f32_to_sfp16_g32(dp_total_f32)
                                dp_total_f32 = None
                    else:
                        dp_total_f32 = _ensure_contig_a16(d_p_b1)
                        if mx_on:
                            dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_total_f32)
                        else:
                            dp_total_bf16 = ops.cast_f32_to_bf16(dp_total_f32)

                msg_w = (msg_fp8, msg_sf) if mx_on else msg_bf16
                # Launch dW0_msg_fwd async BEFORE d_msg_fwd = dp_total @ w0_msg when needs_msg!
                if needs_w0m and _geo_sched and needs_msg and not _geo_needs_bf16_split_for_fp8_parity(stash, "w0m", dp_total_bf16, msg_w):
                    dW0_msg_fwd, _h_w0m_fwd = _sm_sched_finish_wgrad(stash, "w0m", dp_total_bf16, msg_w, site="geo", param=w0_msg)
                    del dp_total_bf16, msg_w
                    _w0m_fwd_done = True
                else:
                    _w0m_fwd_done = False

                if needs_msg:
                    if dp_total_f16 is not None:
                        if _d_res_b2 is not None:
                            d_msg_fwd = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm_add(
                                dp_total_f16, dp_total_scale, _get_w_f16(w0_msg), _ensure_contig_a16(_d_res_b2), False, -1
                            )
                        else:
                            d_msg_fwd = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm(
                                dp_total_f16, dp_total_scale, _get_w_f16(w0_msg), -1
                            )
                    else:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            d_msg_fwd = torch.mm(dp_total_f32, w0_msg)
                        if _d_res_b2 is not None:
                            d_msg_fwd = d_msg_fwd.add_(_d_res_b2)
                else:
                    d_msg_fwd = _d_res_b2
                if not _w0m_fwd_done:
                    if needs_w0m:
                        if mx_on or _wgrad_sm120 or _has_stash:
                            from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key as _wg_skey
                            _wk_w0m = _wg_skey("w0m")
                            if stash is not None and _wk_w0m in stash and stash[_wk_w0m][0] == "accum_async":
                                _e = stash[_wk_w0m]
                                _sm_sched_join(_e[2], extra_outputs=(_e[1],))
                                stash[_wk_w0m] = ("accum", _e[1], _e[3]) if len(_e) >= 4 else ("accum", _e[1])
                            dW0_msg_fwd = _geo_finish_wgrad_parity(stash, "w0m", dp_total_bf16, msg_w, param=w0_msg)
                        else:
                            dW0_msg_fwd = bf16_mm_f32(dp_total_bf16, msg_bf16, True, False)
                    else:
                        dW0_msg_fwd = None
                    del dp_total_bf16, msg_w

                if ctx.dp_stash is not None:
                    if needs_pslice:
                        if dp_total_f16 is None and dp_total_f32 is not None:
                            dp_total_f16, dp_total_scale = _quant_f32_to_sfp16_g32(dp_total_f32)
                        _tid_blk_b2 = _current_task_id()
                        _register_dp_stash_cleanup(ctx.dp_stash, _tid_blk_b2)
                        _dp_stash_put(ctx.dp_stash["b2"], (_tid_blk_b2, ctx.block_idx), (dp_total_f16, dp_total_scale))
                        pslice_ret = w0_msg.new_zeros(1)
                    else:
                        pslice_ret = None
                else:
                    pslice_ret = dp_total_f32 if needs_pslice else None
            except BaseException:
                if _gb1_pop is not None and _rest_b1_fn is not None:
                    _rest_b1_fn(_b1p_pop, _gb1_pop)
                raise
            finally:
                _err_j = None
                if _h_w1_fwd is not None:
                    try:
                        _sm_sched_join(_h_w1_fwd)
                    except BaseException as exc:
                        _err_j = exc
                if _h_w0m_fwd is not None:
                    try:
                        _sm_sched_join(_h_w0m_fwd)
                    except BaseException as exc:
                        if _err_j is None:
                            _err_j = exc
                if _err_j is not None:
                    raise _err_j
            GEO_B2_OP_COUNTS["b2_fwd"] += 1
            return (
                pslice_ret,
                d_msg_fwd,
                None, None,
                dW0_msg_fwd,
                dW1_fwd,
                db1 if needs_b1 else None,
                None,
                None,
                None,
            )

        # Exact FP64/FP32 reference path
        messages, h = msg_s, h_s
        if dy is not None:
            dh = torch.mm(dy, w1)
            dW1_fwd = torch.mm(dy.t(), h) if needs_w1 else None
            db1 = dy.sum(dim=0) if needs_b1 else None
            dp_total = _silu_b1_py(p_tok, dh)
            if d_p_b1 is not None:
                dp_total = dp_total + d_p_b1
        else:
            dW1_fwd = None
            db1 = None
            dp_total = d_p_b1

        d_msg_fwd = torch.mm(dp_total, w0_msg) if needs_msg else None
        dW0_msg_fwd = torch.mm(dp_total.t(), messages) if needs_w0m else None
        return (
            dp_total if needs_pslice else None,
            d_msg_fwd,
            None, None,
            dW0_msg_fwd,
            dW1_fwd,
            db1 if needs_b1 else None,
            None,
            None,
            None,
        )


# -----------------------------------------------------------------------------
# Public Plan + Prepare / Run API (drop-in for LocalRecipeProcessor C geometry)
# -----------------------------------------------------------------------------
@dataclass
class CGeoB2Plan:
    p_slices: list[Optional[torch.Tensor]]
    p_init_detached: Optional[torch.Tensor]
    tf32_fwd_b1: bool
    impl: str = "b2_tf32dg_bf16wg"
    dp_stash: Optional[dict] = None
    n_blocks: int = _GEO_BLOCKS
    width: int = _GEO_WIDTH
    silu_ok: bool = False


def prepare_c_geo_b2(
    initial: torch.Tensor,
    w0_list: list[torch.Tensor],
    b0_list: list[torch.Tensor],
    *,
    tf32_fwd_b1: bool = True,
) -> CGeoB2Plan:
    """Prepare N-block grouped C geometry plan (stacked init projection) for arbitrary depth & width."""
    n_blocks = len(w0_list)
    if n_blocks < 1 or len(b0_list) != n_blocks:
        raise ValueError(f"Expected >=1 geometry blocks with matching b0_list, got {n_blocks}/{len(b0_list)}")
    if initial.ndim != 2:
        raise ValueError(f"Expected 2D initial tensor, got shape={tuple(initial.shape)}")
    width = int(initial.shape[1])
    if width < 64 or (width % 16 != 0):
        raise ValueError(f"Expected 2D initial with width>=64 and width%16==0, got shape={tuple(initial.shape)}")
    w_inits = [w.narrow(1, 0, width) for w in w0_list]
    w_init_stacked = torch.cat(w_inits, dim=0)
    b_stacked = torch.cat(b0_list, dim=0)
    _silu_ok = bool(bool(tf32_fwd_b1) and is_c_sm120_silu_enabled() and (width % 256 == 0) and (1 <= n_blocks <= 64))
    aq = _sm120_aq_modes() if _silu_ok else (0, 0, 0)
    use_dp16 = (
        initial.is_cuda
        and initial.dtype == torch.float32
        and initial.ndim == 2
        and _silu_ok
        and aq[0] == 2
        and aq[1] == 2
    )
    dp_stash = (
        _GeoDpStash({
            "b1": {},
            "b2": {},
            "up_init": {},
            "w_init_f16": None,
            "rev_res_b1": {},
            "rev_res_b2": {},
            "use_silu": _silu_ok,
            "aq_modes": aq,
            "n_blocks": n_blocks,
            "width": width,
        })
        if use_dp16 else None
    )
    outs = _GeoInitGroupFwdNode.apply(initial, w_init_stacked, b_stacked, bool(tf32_fwd_b1), dp_stash)
    p_init_detached = outs[0]
    p_slices = list(outs[1:])
    return CGeoB2Plan(
        p_slices=p_slices,
        p_init_detached=p_init_detached,
        tf32_fwd_b1=bool(tf32_fwd_b1),
        dp_stash=dp_stash,
        n_blocks=n_blocks,
        width=width,
        silu_ok=_silu_ok,
    )


def run_c_geo_b2_block(
    plan: CGeoB2Plan,
    block_idx: int,
    messages: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> torch.Tensor:
    """Run one geometry block (block_idx in 0..n_blocks-1) using the prepared plan."""
    if not (0 <= block_idx < plan.n_blocks):
        raise IndexError(f"CGeoB2Plan block_idx {block_idx} out of range [0, {plan.n_blocks})")
    p_slice = plan.p_slices[block_idx]
    if p_slice is None or plan.p_init_detached is None:
        raise RuntimeError(f"CGeoB2Plan block {block_idx} already consumed or invalid")
    p_init_detached = plan.p_init_detached
    if (
        p_slice.device != p_init_detached.device
        or messages.device != p_init_detached.device
        or w0.device != p_init_detached.device
        or w1.device != p_init_detached.device
        or b1.device != p_init_detached.device
    ):
        raise RuntimeError(
            f"CGeoB2Plan block {block_idx} device mismatch: plan={p_init_detached.device}, "
            f"p_slice={p_slice.device}, messages={messages.device}, w0={w0.device}, w1={w1.device}, b1={b1.device}"
        )
    w0_msg = w0.narrow(1, plan.width, plan.width)
    y, _ = _GeoBlockFwdNode.apply(
        p_slice, messages, p_init_detached, int(block_idx), w0_msg, w1, b1,
        plan.tf32_fwd_b1, plan.dp_stash, plan.silu_ok,
    )
    plan.p_slices[block_idx] = None
    if block_idx == plan.n_blocks - 1:
        plan.p_init_detached = None
    if (
        plan.dp_stash is not None
        and 0 <= block_idx < plan.n_blocks - 1
        and y.requires_grad
        and y.grad_fn is not None
        and messages.requires_grad
    ):
        try:
            _gfn_ref = weakref.ref(y.grad_fn)
        except TypeError:
            _gfn_ref = None
        if _gfn_ref is not None and not messages.is_inference():
            _mgfn = messages.grad_fn
            if _mgfn is None:
                _m_gfn_spec = (0, None)
            else:
                try:
                    _m_gfn_spec = (1, weakref.ref(_mgfn))
                except TypeError:
                    _m_gfn_spec = (2, _mgfn)
            y._e113_geo_lineage = (
                weakref.ref(messages),
                weakref.ref(plan.dp_stash),
                int(block_idx),
                _gfn_ref,
                (bool(messages.is_leaf), int(messages._version), _m_gfn_spec),
            )
    return y
