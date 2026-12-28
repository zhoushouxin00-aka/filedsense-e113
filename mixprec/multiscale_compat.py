"""Universal multi-scale runtime & unpadded CSR compatibility layer for E113.

Zero-intrusion, transactional, fully restorable runtime guards enabling ALL E113 model scales
(5.25M -> 20M -> 35M -> 33M -> 66M -> 97M -> 130M -> 320M -> 1B+) and arbitrary
gradient accumulation factors (grad_accum in {1, 2, 4, ...}) across FP32, TF32, and SM120 mixed-precision
without modifying source/.

Provides:
  1. Capability-aware unpadded CSR layout guard (`supports_unpadded_c_attention` +
     `matches_model_config` guard on both `unpadded_csr_layout` and `unpadded_attention_runtime`)
     plus a double-differentiable (`manual=True`) UnpaddedCSRMetadata-to-eager attention fallback
     bridge so `UnpaddedCSRMetadata` NEVER crashes `LocalAttention.forward` (including terminal
     1Q layers with QKV biases, E == 0 isolated-atom graphs, FP16/BF16/FP32/FP64, and hooked
     `AttentionBlock` modules).
  2. Multi-scale config validation guard allowing arbitrary `latent_dim` (e.g. 512 for 320M/1B),
     arbitrary `processor_heads` (when `pet_edge_width % processor_heads == 0`), and
     `conservative + scratch` while preserving all structural model checks and exact `config`
     keyword-argument signature.
  3. Clean `clean_c_overlap` compatibility guard keeping overlap active for effective physical
     `grad_accum == 2` and transparently bypassing overlap (without crashing with ValueError)
     otherwise, fully order-independent with `mixprec.sync_elim` and cleanly restorable.
  4. Opt-in cold-start scratch EMA decay warmup helper (`c_ema_warmup`, default OFF), live-
     reconcilable across `_LIVE_TRAINERS`, multi-trainer reference-counted on shared
     `FusedAdamWEmaRunner`, and sync-free on the update stream.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
import importlib
import math
import sys
from typing import Any, Callable, Iterable, Iterator
import warnings
import weakref

import torch
import torch.nn.functional as F
from torch.nn.modules import module as module_hooks

STOCK_UNPADDED_SHAPE: tuple[int, int, int, int] = (1024, 256, 8, 32)

_COUNTS: Counter = Counter()

# Capability registries for generalized unpadded C-attention kernels.
_C_ATTN_CAPABILITY_FNS: list[Callable[[int, int, int, int], bool]] = []
_C_ATTN_1Q_CAPABILITY_FNS: list[Callable[[int, int, int, int], bool]] = []

# Multi-trainer ownership tracking for shared FusedAdamWEmaRunner instances (P1-10).
_FUSED_RUNNER_OWNERS: "dict[int, set[int]]" = {}
_FUSED_RUNNER_WRAP: "dict[int, tuple[Any, Any]]" = {}

# Transactional patch state for exact restoration on uninstall_multiscale_compat().
_STATE: dict[str, Any] = {
    "config_installed": False,
    "config_orig_cfg": None,
    "config_orig_models": None,
    "config_wrapper": None,
    "unpadded_guard_installed": False,
    "unpadded_orig_ucl": None,
    "unpadded_orig_uar": None,
    "unpadded_wrapper": None,
    "csr_bridge_installed": False,
    "csr_bridge_orig_forward": None,
    "csr_bridge_wrapper": None,
    "cco_guard_installed": False,
    "cco_patch_info": None,
}


def get_multiscale_compat_stats() -> dict[str, int]:
    """Return a snapshot of runtime multi-scale compatibility counters."""
    return dict(_COUNTS)


def reset_multiscale_compat_stats() -> None:
    """Reset runtime multi-scale compatibility counters."""
    _COUNTS.clear()


def _is_valid_int(val: Any) -> bool:
    return type(val) is int and val > 0


# ---------------------------------------------------------------------------
# 1. Capability predicate for unpadded C-attention
# ---------------------------------------------------------------------------
def register_unpadded_c_attention_capability(
    fn: Callable[[int, int, int, int], bool],
    *,
    supports_1q: bool = False,
) -> None:
    """Register an authoritative predicate `(node_width, edge_width, num_heads, head_dim) -> bool`.

    Used by generalized SM120 attention modules to advertise
    supported non-(1024, 256, 8, 32) widths to `unpadded_csr_layout` and `mixprec`.
    """
    if not callable(fn):
        raise TypeError("capability predicate must be callable")
    if fn not in _C_ATTN_CAPABILITY_FNS:
        _C_ATTN_CAPABILITY_FNS.append(fn)
    if supports_1q and fn not in _C_ATTN_1Q_CAPABILITY_FNS:
        _C_ATTN_1Q_CAPABILITY_FNS.append(fn)


def unregister_unpadded_c_attention_capability(
    fn: Callable[[int, int, int, int], bool],
) -> None:
    """Remove a previously registered capability predicate."""
    if fn in _C_ATTN_CAPABILITY_FNS:
        _C_ATTN_CAPABILITY_FNS.remove(fn)
    if fn in _C_ATTN_1Q_CAPABILITY_FNS:
        _C_ATTN_1Q_CAPABILITY_FNS.remove(fn)


def _active_mixprec_policy(policy: Any | None = None) -> Any | None:
    if policy is not None:
        return policy
    p_mod = sys.modules.get("mixprec.policy")
    if p_mod is None:
        return None
    try:
        return p_mod.current()
    except Exception:
        return None


def _query_kernel_module_capability(
    mod: Any,
    node_width: int,
    edge_width: int,
    num_heads: int,
    head_dim: int,
    *,
    want_1q: bool = False,
    policy: Any | None = None,
) -> bool | None:
    """Query module capability; returns bool if authoritative predicate exists, else None (P1-2)."""
    if mod is None:
        return None
    fn_names = (
        ("supports_unpadded_c_attention_1q", "supports_shape_1q")
        if want_1q
        else ("supports_unpadded_c_attention", "supports_shape")
    )
    for name in fn_names:
        fn = getattr(mod, name, None)
        if callable(fn):
            try:
                try:
                    return bool(fn(node_width, edge_width, num_heads, head_dim, policy=policy))
                except TypeError:
                    return bool(fn(node_width, edge_width, num_heads, head_dim))
            except Exception:
                return False
    if not want_1q:
        supported_dh = getattr(mod, "SUPPORTED_HEAD_DIMS", None)
        if supported_dh is not None:
            try:
                return bool(head_dim in supported_dh and node_width == 4 * edge_width)
            except Exception:
                return False
    return None


def _backend_modules_for_impl(pol: Any, impl: str) -> tuple[str, ...]:
    """Return kernel modules authoritative for the active `c_attn_impl` backend (P1-2)."""
    s = str(impl)
    mods: list[str] = []
    if s.startswith("bf16_centered"):
        mods.extend(("kernels.c_bf16c_attn.attn_bf16c", "kernels.c_bf16c_attn"))
        if bool(getattr(pol, "c_sm120_attn_fwd_b1", False)):
            mods.append("kernels.c_sm120_attn_fwd_b1")
    elif s == "bf16_b2":
        mods.extend(("kernels.c_bf16_attn.attn_c", "kernels.c_bf16_attn"))
    return tuple(mods)


def supports_unpadded_c_attention(
    node_width: int,
    edge_width: int,
    num_heads: int,
    head_dim: int | None = None,
    *,
    policy: Any | None = None,
) -> bool:
    """Return True iff unpadded CSR C-attention supports `(node_width, edge_width, num_heads, head_dim)`.

    - Always returns True for the stock strict-FP32 shape `(1024, 256, 8, 32)`.
    - Returns False for other widths when strict FP32 or TF32 (no `c_attn_impl`) is active,
      preventing unnecessary CSR overhead / fallback crashes on 5M/20M/35M/320M/1B.
    - When a `mixprec` C-attention policy (`c_attn_impl`) is active, queries explicitly
      registered capability callbacks and authoritative predicates on the active backend's
      kernel module(s) only (P1-2).
    """
    if not (_is_valid_int(node_width) and _is_valid_int(edge_width) and _is_valid_int(num_heads)):
        return False
    if edge_width % num_heads != 0:
        return False
    inferred_dh = edge_width // num_heads
    if head_dim is None:
        head_dim = inferred_dh
    elif not _is_valid_int(head_dim) or head_dim != inferred_dh:
        return False

    if (node_width, edge_width, num_heads, head_dim) == STOCK_UNPADDED_SHAPE:
        return True

    pol = _active_mixprec_policy(policy)
    if pol is None:
        return False
    impl = getattr(pol, "c_attn_impl", None)
    if not impl:
        return False

    for fn in tuple(_C_ATTN_CAPABILITY_FNS):
        try:
            if bool(fn(node_width, edge_width, num_heads, head_dim)):
                return True
        except Exception:
            pass

    for mod_name in _backend_modules_for_impl(pol, str(impl)):
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                mod = None
        verdict = _query_kernel_module_capability(mod, node_width, edge_width, num_heads, head_dim, want_1q=False, policy=pol)
        if verdict is not None:
            return verdict

    return False


def supports_unpadded_c_attention_1q(
    node_width: int,
    edge_width: int,
    num_heads: int,
    head_dim: int | None = None,
    *,
    policy: Any | None = None,
) -> bool:
    """Return True iff native unpadded 1Q terminal C-attention supports this shape."""
    if not (_is_valid_int(node_width) and _is_valid_int(edge_width) and _is_valid_int(num_heads)):
        return False
    if edge_width % num_heads != 0:
        return False
    inferred_dh = edge_width // num_heads
    if head_dim is None:
        head_dim = inferred_dh
    elif not _is_valid_int(head_dim) or head_dim != inferred_dh:
        return False

    if (node_width, edge_width, num_heads, head_dim) == STOCK_UNPADDED_SHAPE:
        return True

    pol = _active_mixprec_policy(policy)
    if pol is None or not getattr(pol, "c_attn_impl", None):
        return False

    for fn in tuple(_C_ATTN_1Q_CAPABILITY_FNS):
        try:
            if bool(fn(node_width, edge_width, num_heads, head_dim)):
                return True
        except Exception:
            pass

    for mod_name in _backend_modules_for_impl(pol, str(pol.c_attn_impl)):
        mod = sys.modules.get(mod_name)
        verdict = _query_kernel_module_capability(mod, node_width, edge_width, num_heads, head_dim, want_1q=True, policy=pol)
        if verdict is not None:
            return verdict

    return False


# ---------------------------------------------------------------------------
# 2. Universal UnpaddedCSRMetadata -> Eager Attention Fallback Bridge
# ---------------------------------------------------------------------------
def _bucket_width_for_length(length: int, min_bucket_width: int = 32) -> int:
    if length <= min_bucket_width:
        return min_bucket_width
    return 1 << (length - 1).bit_length()


def _sdpa_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    scale: float,
    max_chunk: int,
) -> torch.Tensor:
    b = q.size(0)
    if b <= max_chunk:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)
    outs = []
    for start in range(0, b, max_chunk):
        end = start + max_chunk
        outs.append(
            F.scaled_dot_product_attention(
                q[start:end],
                k[start:end],
                v[start:end],
                attn_mask=attn_mask[start:end],
                scale=scale,
            )
        )
    return torch.cat(outs, dim=0)


def _has_attention_block_hooks(local_attention: torch.nn.Module) -> bool:
    block = getattr(local_attention, "attention", None)
    if block is not None and (
        block._forward_pre_hooks
        or block._forward_hooks
        or block._backward_pre_hooks
        or block._backward_hooks
    ):
        return True
    return any(
        getattr(module_hooks, h)
        for h in (
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
        )
    )


def run_unpadded_csr_eager_attention(
    local_attention: torch.nn.Module,
    nodes: torch.Tensor,
    edges: torch.Tensor,
    csr_meta: Any,
    *,
    manual: bool = True,
    center_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager PyTorch LocalAttention directly consuming UnpaddedCSRMetadata.

    Guarantees mathematically identical outputs and first/second derivatives (`manual=True`)
    to `LocalAttention.forward` across arbitrary `(node_width, edge_width, num_heads, head_dim)`,
    arbitrary node/edge counts (including `E == 0` with full autograd graph preservation and
    `N == 1`), both `center_only=False/True` (preserving biased QKV pad semantics), FP16/BF16/
    FP32/FP64 padding masks, and hooked `AttentionBlock` modules. Supports `recipe == "pet"`.
    """
    from orb_models.forcefield._pet_transformer import manual_attention

    if nodes.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "mixprec.multiscale_compat: run_unpadded_csr_eager_attention cannot run inside "
            "CUDA Graph capture (uses host-side CSR bucketing); disable CUDA Graph or restrict "
            "graph capture to natively supported unpadded attention shapes."
        )

    recipe = getattr(local_attention, "recipe", "pet")
    if recipe != "pet":
        raise ValueError(
            f"mixprec.multiscale_compat: UnpaddedCSRMetadata eager bridge only supports "
            f"recipe='pet' (got recipe={recipe!r}; recipe='all' requires exact unlogged zero masks)"
        )

    n_nodes = int(csr_meta.n_nodes)
    n_edges = int(csr_meta.n_edges)
    block = local_attention.attention
    num_heads = int(block.num_heads)
    head_dim = int(block.head_dim)
    edge_width = num_heads * head_dim

    # Validate CSR & tensor dimensions upfront (P2-2).
    if nodes.ndim != 2 or edges.ndim != 2:
        raise ValueError(f"Expected 2D nodes/edges tensors, got {nodes.ndim}D / {edges.ndim}D")
    if nodes.shape[0] != n_nodes:
        raise ValueError(f"nodes.shape[0]={nodes.shape[0]} != csr_meta.n_nodes={n_nodes}")
    if edges.shape[0] != n_edges or edges.shape[1] != edge_width:
        raise ValueError(
            f"edges.shape={tuple(edges.shape)} incompatible with (n_edges={n_edges}, edge_width={edge_width})"
        )
    if csr_meta.row_ptr.numel() != n_nodes + 1:
        raise ValueError(f"csr_meta.row_ptr.numel()={csr_meta.row_ptr.numel()} != n_nodes+1={n_nodes + 1}")
    if csr_meta.csr_edges.numel() != n_edges or csr_meta.log_cutoff.numel() != n_edges:
        raise ValueError("csr_meta.csr_edges/log_cutoff length mismatch with csr_meta.n_edges")

    if n_nodes == 0:
        return nodes, edges

    dev = nodes.device
    dtype = nodes.dtype
    temperature = float(block.temperature)
    eps = float(block.epsilon)
    row_ptr = csr_meta.row_ptr.to(device=dev, dtype=torch.long)
    csr_edges = csr_meta.csr_edges.to(device=dev, dtype=torch.long)
    # Preserve csr_meta.log_cutoff.dtype (NEW P1: mixed FP16 features + FP32 cutoff parity).
    log_cutoff = csr_meta.log_cutoff.to(device=dev)
    # Match baseline `torch.log(torch.clamp(0.0, self.epsilon))` in cutoff dtype (P1-4: FP16 -> -inf).
    log_eps_scalar = torch.log(torch.clamp(log_cutoff.new_zeros(()), min=eps))
    scale = 1.0 / (head_dim ** 0.5 * temperature)
    max_chunk = int(getattr(block, "max_cuda_grid_dim", 65535))
    degrees = row_ptr[1:] - row_ptr[:-1]
    lengths = degrees + 1

    lengths_cpu = lengths.detach().cpu().tolist()
    if int(row_ptr[0].item()) != 0 or int(row_ptr[-1].item()) != n_edges or any(l < 1 for l in lengths_cpu):
        raise ValueError("Invalid monotonic CSR row_ptr in UnpaddedCSRMetadata")

    buckets_map: dict[int, list[int]] = {}
    for c_id, length in enumerate(lengths_cpu):
        buckets_map.setdefault(_bucket_width_for_length(int(length), 32), []).append(c_id)

    # Always run contraction & norm on both nodes and edges (even when n_edges == 0)
    # so the autograd graph stays connected to edges and norm weights (P0-2).
    n_tok_raw = local_attention.contraction(nodes)
    n_tok = local_attention.norm(n_tok_raw)
    e_tok = local_attention.norm(edges)

    empty_long = torch.empty(0, device=dev, dtype=torch.long)

    # P1-5: When AttentionBlock has forward/backward hooks (full or 1Q), delegate directly
    # through `block(...)` so every hook executes identically to baseline.
    if _has_attention_block_hooks(local_attention):
        weights_edges = torch.exp(log_cutoff)
        nout_list = []
        eout_list = []
        center_ids_list = []
        edge_ids_list = []
        for _, c_list in buckets_map.items():
            b = len(c_list)
            c_idx = torch.tensor(c_list, device=dev, dtype=torch.long)
            b_degs = degrees.index_select(0, c_idx)
            w = int(b_degs.max().item()) + 1
            b_starts = row_ptr.index_select(0, c_idx)
            total_b_edges = int(b_degs.sum().item())
            center_pos = torch.arange(b, device=dev, dtype=torch.long) * w
            if total_b_edges > 0:
                row_ids = torch.repeat_interleave(torch.arange(b, device=dev, dtype=torch.long), b_degs)
                cum_degs = torch.cumsum(b_degs, 0) - b_degs
                local_pos = torch.arange(total_b_edges, device=dev, dtype=torch.long) - torch.repeat_interleave(
                    cum_degs, b_degs
                )
                csr_pos = torch.repeat_interleave(b_starts, b_degs) + local_pos
                e_ids = csr_edges.index_select(0, csr_pos)
                edge_pos = row_ids * w + (local_pos + 1)
            else:
                e_ids = empty_long
                edge_pos = empty_long
            x_pack = nodes.new_zeros((b * w, edge_width)).index_copy(
                0, center_pos, n_tok.index_select(0, c_idx)
            ).index_copy(0, edge_pos, e_tok.index_select(0, e_ids))
            w_pack = log_cutoff.new_zeros((b * w,)).index_copy(
                0, center_pos, log_cutoff.new_ones(b)
            ).index_copy(0, edge_pos, weights_edges.index_select(0, e_ids))
            factors = w_pack.reshape(b, 1, w)
            if not getattr(local_attention, "broadcast_bias", True):
                factors = factors.expand(-1, w, -1)
            out_b = block(x_pack.reshape(b, w, edge_width), factors, manual)
            nout_list.append(out_b[:, 0])
            center_ids_list.append(c_idx)
            eout_list.append(out_b.flatten(0, 1).index_select(0, edge_pos))
            edge_ids_list.append(e_ids)
        nout_cat = torch.cat(nout_list, dim=0)
        nd = nout_cat.new_zeros((n_nodes, edge_width)).index_copy(
            0, torch.cat(center_ids_list, dim=0), nout_cat
        )
        if center_only:
            return nodes + local_attention.scale * local_attention.expansion(nd), edges
        ed = torch.zeros_like(edges).index_copy(
            0, torch.cat(edge_ids_list, dim=0), torch.cat(eout_list, dim=0)
        )
        return nodes + local_attention.scale * local_attention.expansion(nd), edges + local_attention.scale * ed

    if center_only:
        w_qkv = block.input_linear.weight
        b_qkv = block.input_linear.bias
        qkv_n = block.input_linear(n_tok).reshape(n_nodes, 3, num_heads, head_dim)
        q_n_all = qkv_n[:, 0]
        k_n_all = qkv_n[:, 1]
        v_n_all = qkv_n[:, 2]
        # Run edge KV projection even for n_edges == 0 to preserve autograd graph (P0-2).
        kv_e = F.linear(
            e_tok,
            w_qkv.narrow(0, edge_width, 2 * edge_width),
            None if b_qkv is None else b_qkv.narrow(0, edge_width, 2 * edge_width),
        ).reshape(n_edges, 2, num_heads, head_dim)
        k_e_all = kv_e[:, 0]
        v_e_all = kv_e[:, 1]

        # P0-1: Padded zero tokens project through biased input_linear to K_pad = b_K, V_pad = b_V!
        if b_qkv is not None:
            b_k_pad = b_qkv.narrow(0, edge_width, edge_width).to(dtype=k_n_all.dtype).reshape(1, num_heads, head_dim)
            b_v_pad = b_qkv.narrow(0, 2 * edge_width, edge_width).to(dtype=v_n_all.dtype).reshape(1, num_heads, head_dim)
        else:
            b_k_pad = None
            b_v_pad = None

        nout_list = []
        center_ids_list = []
        for _, c_list in buckets_map.items():
            b = len(c_list)
            c_idx = torch.tensor(c_list, device=dev, dtype=torch.long)
            b_degs = degrees.index_select(0, c_idx)
            w = int(b_degs.max().item()) + 1
            b_starts = row_ptr.index_select(0, c_idx)
            total_b_edges = int(b_degs.sum().item())
            center_pos = torch.arange(b, device=dev, dtype=torch.long) * w

            if total_b_edges > 0:
                row_ids = torch.repeat_interleave(torch.arange(b, device=dev, dtype=torch.long), b_degs)
                cum_degs = torch.cumsum(b_degs, 0) - b_degs
                local_pos = torch.arange(total_b_edges, device=dev, dtype=torch.long) - torch.repeat_interleave(
                    cum_degs, b_degs
                )
                csr_pos = torch.repeat_interleave(b_starts, b_degs) + local_pos
                e_ids = csr_edges.index_select(0, csr_pos)
                edge_pos = row_ids * w + (local_pos + 1)
            else:
                e_ids = empty_long
                edge_pos = empty_long

            if b_k_pad is not None:
                k_pack = b_k_pad.expand(b * w, num_heads, head_dim).clone()
                v_pack = b_v_pad.expand(b * w, num_heads, head_dim).clone()
            else:
                k_pack = k_n_all.new_zeros((b * w, num_heads, head_dim))
                v_pack = v_n_all.new_zeros((b * w, num_heads, head_dim))

            # Always execute edge index_copy (even when empty) so autograd links to edges & log_cutoff (P0-2).
            k_pack = k_pack.index_copy(0, center_pos, k_n_all.index_select(0, c_idx)).index_copy(
                0, edge_pos, k_e_all.index_select(0, e_ids)
            )
            v_pack = v_pack.index_copy(0, center_pos, v_n_all.index_select(0, c_idx)).index_copy(
                0, edge_pos, v_e_all.index_select(0, e_ids)
            )
            bias_flat = (
                log_eps_scalar.expand(b * w)
                .clone()
                .index_copy(0, center_pos, log_cutoff.new_zeros(b))
                .index_copy(0, edge_pos, log_cutoff.index_select(0, e_ids))
            )

            q_b = q_n_all.index_select(0, c_idx).unsqueeze(2)  # [B, H, 1, Dh]
            k_b = k_pack.reshape(b, w, num_heads, head_dim).transpose(1, 2)  # [B, H, W, Dh]
            v_b = v_pack.reshape(b, w, num_heads, head_dim).transpose(1, 2)  # [B, H, W, Dh]
            bias_b = bias_flat.reshape(b, 1, 1, w)
            if manual:
                ctx_b = manual_attention(q_b, k_b, v_b, bias_b, temperature)
            else:
                ctx_b = _sdpa_chunked(q_b, k_b, v_b, bias_b.to(q_b.dtype), scale, max_chunk)
            out_b = block.output_linear(ctx_b.squeeze(2).reshape(b, edge_width))
            nout_list.append(out_b)
            center_ids_list.append(c_idx)

        nout_cat = torch.cat(nout_list, dim=0)
        nd = nout_cat.new_zeros((n_nodes, edge_width)).index_copy(
            0, torch.cat(center_ids_list, dim=0), nout_cat
        )
        return nodes + local_attention.scale * local_attention.expansion(nd), edges

    # Full attention (center + edge queries)
    nout_list = []
    eout_list = []
    center_ids_list = []
    edge_ids_list = []
    for _, c_list in buckets_map.items():
        b = len(c_list)
        c_idx = torch.tensor(c_list, device=dev, dtype=torch.long)
        b_degs = degrees.index_select(0, c_idx)
        w = int(b_degs.max().item()) + 1
        b_starts = row_ptr.index_select(0, c_idx)
        total_b_edges = int(b_degs.sum().item())
        center_pos = torch.arange(b, device=dev, dtype=torch.long) * w

        if total_b_edges > 0:
            row_ids = torch.repeat_interleave(torch.arange(b, device=dev, dtype=torch.long), b_degs)
            cum_degs = torch.cumsum(b_degs, 0) - b_degs
            local_pos = torch.arange(total_b_edges, device=dev, dtype=torch.long) - torch.repeat_interleave(
                cum_degs, b_degs
            )
            csr_pos = torch.repeat_interleave(b_starts, b_degs) + local_pos
            e_ids = csr_edges.index_select(0, csr_pos)
            edge_pos = row_ids * w + (local_pos + 1)
        else:
            e_ids = empty_long
            edge_pos = empty_long

        # Always execute edge index_copy (even when empty) to keep autograd connected to edges & log_cutoff (P0-2).
        x_pack = (
            n_tok.new_zeros((b * w, edge_width))
            .index_copy(0, center_pos, n_tok.index_select(0, c_idx))
            .index_copy(0, edge_pos, e_tok.index_select(0, e_ids).to(dtype=n_tok.dtype))
        )
        bias_flat = (
            log_eps_scalar.expand(b * w)
            .clone()
            .index_copy(0, center_pos, log_cutoff.new_zeros(b))
            .index_copy(0, edge_pos, log_cutoff.index_select(0, e_ids))
        )

        x_b = x_pack.reshape(b, w, edge_width)
        qkv = block.input_linear(x_b).reshape(b, w, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q_b, k_b, v_b = qkv[0], qkv[1], qkv[2]
        bias_b = bias_flat.reshape(b, 1, 1, w)
        if manual:
            ctx_b = manual_attention(q_b, k_b, v_b, bias_b, temperature)
        else:
            ctx_b = _sdpa_chunked(q_b, k_b, v_b, bias_b.to(q_b.dtype), scale, max_chunk)
        out_b = block.output_linear(ctx_b.transpose(1, 2).reshape(b, w, edge_width))
        nout_list.append(out_b[:, 0])
        center_ids_list.append(c_idx)
        eout_list.append(out_b.flatten(0, 1).index_select(0, edge_pos))
        edge_ids_list.append(e_ids)

    nout_cat = torch.cat(nout_list, dim=0)
    eout_cat = torch.cat(eout_list, dim=0)
    nd = nout_cat.new_zeros((n_nodes, edge_width)).index_copy(
        0, torch.cat(center_ids_list, dim=0), nout_cat
    )
    ed = eout_cat.new_zeros((n_edges, edge_width)).index_copy(
        0, torch.cat(edge_ids_list, dim=0), eout_cat
    )
    return nodes + local_attention.scale * local_attention.expansion(nd), edges + local_attention.scale * ed


# ---------------------------------------------------------------------------
# 3. Runtime Patch 1: Unpadded CSR Layout Guard (unpadded_csr_layout + unpadded_attention_runtime)
# ---------------------------------------------------------------------------
def _splice_out_wrapped(owner: Any, attr: str, target_wrapper: Any, replacement: Any) -> bool:
    """Safely remove `target_wrapper` from `owner.attr` without clobbering outer wrappers (P1-6)."""
    cur = getattr(owner, attr, None)
    if cur is target_wrapper:
        setattr(owner, attr, replacement)
        return True
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        nxt = getattr(cur, "__wrapped__", None)
        if nxt is target_wrapper:
            replaced = False
            for cell in getattr(cur, "__closure__", None) or ():
                try:
                    if cell.cell_contents is target_wrapper:
                        cell.cell_contents = replacement
                        replaced = True
                except ValueError:
                    continue
            if replaced:
                cur.__wrapped__ = replacement
                return True
            return False
        cur = nxt
    return False


def install_unpadded_csr_guard() -> bool:
    """Install capability-aware guard on `matches_model_config` in both CSR modules."""
    if _STATE["unpadded_guard_installed"]:
        # Re-sync late-imported unpadded_attention_runtime alias if needed (P1-14a).
        uar = sys.modules.get("unpadded_attention_runtime")
        wrapper = _STATE["unpadded_wrapper"]
        if uar is not None and wrapper is not None and getattr(uar, "matches_model_config", None) is _STATE["unpadded_orig_ucl"]:
            _STATE["unpadded_orig_uar"] = uar.matches_model_config
            uar.matches_model_config = wrapper
        return True
    ucl = sys.modules.get("unpadded_csr_layout")
    if ucl is None:
        return False

    orig_ucl = getattr(ucl, "matches_model_config", None)
    if orig_ucl is None or not callable(orig_ucl):
        raise RuntimeError("unpadded_csr_layout.matches_model_config is missing or not callable")
    uar = sys.modules.get("unpadded_attention_runtime")
    orig_uar = getattr(uar, "matches_model_config", None) if uar is not None else None

    @wraps(orig_ucl)
    def _guarded_matches_model_config(model: dict) -> bool:
        if not orig_ucl(model):
            return False
        node_width = model.get("pet_node_width", 384)
        edge_width = model.get("pet_edge_width", 96)
        num_heads = model.get("processor_heads", 8)
        if not (_is_valid_int(node_width) and _is_valid_int(edge_width) and _is_valid_int(num_heads)):
            return False
        if edge_width % num_heads != 0:
            return False
        head_dim = edge_width // num_heads
        arch = model.get("architecture")
        if arch == "direct":
            ok = (node_width, edge_width, num_heads, head_dim) == STOCK_UNPADDED_SHAPE
        else:
            ok = supports_unpadded_c_attention(node_width, edge_width, num_heads, head_dim)
        if ok:
            _COUNTS["unpadded_guard_allow"] += 1
        else:
            _COUNTS["unpadded_guard_block"] += 1
        return ok

    _guarded_matches_model_config._e113_multiscale_guard = True
    ucl.matches_model_config = _guarded_matches_model_config
    if uar is not None and orig_uar is not None:
        uar.matches_model_config = _guarded_matches_model_config

    _STATE["unpadded_orig_ucl"] = orig_ucl
    _STATE["unpadded_orig_uar"] = orig_uar
    _STATE["unpadded_wrapper"] = _guarded_matches_model_config
    _STATE["unpadded_guard_installed"] = True
    return True


def uninstall_unpadded_csr_guard() -> None:
    if not _STATE["unpadded_guard_installed"]:
        return
    wrapper = _STATE["unpadded_wrapper"]
    orig_ucl = _STATE["unpadded_orig_ucl"]
    orig_uar = _STATE["unpadded_orig_uar"]
    ucl = sys.modules.get("unpadded_csr_layout")
    ucl_ok = True
    if ucl is not None and orig_ucl is not None and wrapper is not None:
        ucl_ok = _splice_out_wrapped(ucl, "matches_model_config", wrapper, orig_ucl)
        if not ucl_ok:
            warnings.warn(
                "[e113_multiscale] Outer wrapper on unpadded_csr_layout.matches_model_config prevented clean removal.",
                RuntimeWarning,
                stacklevel=2,
            )
    # P1-14a: Restore unpadded_attention_runtime even if it was imported AFTER install!
    uar = sys.modules.get("unpadded_attention_runtime")
    uar_ok = True
    if uar is not None and wrapper is not None:
        uar_replacement = orig_uar if orig_uar is not None else orig_ucl
        if uar_replacement is not None:
            # Always attempt splice if our wrapper appears anywhere in uar's chain (handles late wrapped alias, P1-14a).
            cur_u = getattr(uar, "matches_model_config", None)
            has_ours = False
            seen_u: set[int] = set()
            while cur_u is not None and id(cur_u) not in seen_u:
                seen_u.add(id(cur_u))
                if cur_u is wrapper:
                    has_ours = True
                    break
                cur_u = getattr(cur_u, "__wrapped__", None)
            if has_ours or orig_uar is not None:
                uar_ok = _splice_out_wrapped(uar, "matches_model_config", wrapper, uar_replacement)
            if not uar_ok:
                warnings.warn(
                    "[e113_multiscale] Outer wrapper on unpadded_attention_runtime.matches_model_config prevented clean removal.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    if ucl_ok and uar_ok:
        _STATE["unpadded_orig_ucl"] = None
        _STATE["unpadded_orig_uar"] = None
        _STATE["unpadded_wrapper"] = None
        _STATE["unpadded_guard_installed"] = False


# ---------------------------------------------------------------------------
# 4. Runtime Patch 2: Fallback-safe LocalAttention.forward UnpaddedCSR bridge
# ---------------------------------------------------------------------------
def _is_unpadded_csr_metadata(obj: Any) -> bool:
    return (
        type(obj).__name__ in ("CSRMeta", "UnpaddedCSRMetadata")
        and hasattr(obj, "row_ptr")
        and hasattr(obj, "csr_edges")
    )


def _detect_center_only(local_attention: torch.nn.Module, nodes: torch.Tensor, edges: torch.Tensor) -> bool:
    return False


def install_csr_eager_bridge() -> bool:
    """Wrap `LocalAttention.forward` so UnpaddedCSRMetadata NEVER crashes on fallback."""
    if _STATE["csr_bridge_installed"]:
        return True
    try:
        from orb_models.forcefield.local_recipe_processor import LocalAttention
    except Exception:
        return False

    orig_forward = LocalAttention.forward

    @wraps(orig_forward)
    def _multiscale_safe_forward(self, nodes, edges, metadata, manual):
        if not _is_unpadded_csr_metadata(metadata):
            return orig_forward(self, nodes, edges, metadata, manual)
        try:
            return orig_forward(self, nodes, edges, metadata, manual)
        except RuntimeError as exc:
            if "UnpaddedCSRMetadata reached fallback LocalAttention.forward unexpectedly" not in str(exc):
                raise
            is_1q = _detect_center_only(self, nodes, edges)
            _COUNTS["csr_eager_bridge_calls"] += 1
            if is_1q:
                _COUNTS["csr_eager_bridge_1q_calls"] += 1
            return run_unpadded_csr_eager_attention(
                self, nodes, edges, metadata, manual=bool(manual), center_only=is_1q
            )
        except TypeError as exc:
            # P2-3: Standalone LocalAttention.forward (without unpadded_attention_runtime)
            # raises TypeError when unpacking UnpaddedCSRMetadata.
            if "cannot unpack" not in str(exc) and "UnpaddedCSRMetadata" not in str(exc):
                raise
            is_1q = _detect_center_only(self, nodes, edges)
            _COUNTS["csr_eager_bridge_calls"] += 1
            if is_1q:
                _COUNTS["csr_eager_bridge_1q_calls"] += 1
            return run_unpadded_csr_eager_attention(
                self, nodes, edges, metadata, manual=bool(manual), center_only=is_1q
            )

    _multiscale_safe_forward._e113_multiscale_csr_bridge = True
    LocalAttention.forward = _multiscale_safe_forward
    _STATE["csr_bridge_orig_forward"] = orig_forward
    _STATE["csr_bridge_wrapper"] = _multiscale_safe_forward
    _STATE["csr_bridge_installed"] = True
    return True


def uninstall_csr_eager_bridge() -> None:
    if not _STATE["csr_bridge_installed"]:
        return
    wrapper = _STATE["csr_bridge_wrapper"]
    orig_fwd = _STATE["csr_bridge_orig_forward"]
    restored = True
    try:
        from orb_models.forcefield.local_recipe_processor import LocalAttention

        if orig_fwd is not None and wrapper is not None:
            restored = _splice_out_wrapped(LocalAttention, "forward", wrapper, orig_fwd)
            if not restored:
                warnings.warn(
                    "[e113_multiscale] Outer wrapper on LocalAttention.forward prevented clean removal.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    except Exception:
        pass
    if restored:
        _STATE["csr_bridge_orig_forward"] = None
        _STATE["csr_bridge_wrapper"] = None
        _STATE["csr_bridge_installed"] = False


# ---------------------------------------------------------------------------
# 5. Runtime Patch 3: Multi-scale config validation (arbitrary latent_dim / heads / scratch)
# ---------------------------------------------------------------------------
def install_config_compat() -> bool:
    """Allow arbitrary `latent_dim` (e.g. 512), `processor_heads`, and `conservative+scratch`."""
    if _STATE["config_installed"]:
        return True
    try:
        from orbv3_repro import config as cfg_mod
        from orbv3_repro import models as models_mod
    except Exception:
        return False

    orig_cfg = cfg_mod.validate_processor_config
    orig_models = models_mod.validate_processor_config

    # P1-13: Preserve exact upstream parameter name `config` for keyword-argument callers!
    @wraps(orig_cfg)
    def _multiscale_validate_processor_config(config, *, checkpoint_reconstruction: bool = False):
        if type(config.latent_dim) is not int or config.latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer")
        if type(config.processor_heads) is not int or config.processor_heads <= 0:
            raise ValueError("processor_heads must be a positive integer")

        proc = getattr(config, "processor", "baseline")
        if proc == "pet_local_v1":
            ew = getattr(config, "pet_edge_width", 0)
            nw = getattr(config, "pet_node_width", 0)
            if type(ew) is not int or type(nw) is not int or ew <= 0 or nw != 4 * ew:
                raise ValueError("PET widths require positive edge width and node:edge 4:1")
            if ew % config.processor_heads != 0:
                raise ValueError("pet_edge_width must be divisible by processor_heads")

            # Preserve strict upstream checks for special research readouts / p0107 ablations.
            readout_variant = getattr(config, "pet_readout_variant", "e61")
            indep = getattr(config, "pet_independent_reencoding", False)
            rem184 = getattr(config, "pet_remove_d184", False)
            if readout_variant != "e61" or indep or rem184:
                return orig_cfg(config, checkpoint_reconstruction=checkpoint_reconstruction)

            allow_recon = checkpoint_reconstruction or (
                getattr(config, "architecture", None) == "conservative"
                and getattr(config, "initialization", None) == "scratch"
            )
            normalized = replace(
                config,
                latent_dim=184,
                processor_heads=8,
                pet_edge_width=96,
                pet_node_width=384,
            )
            _COUNTS["config_multiscale_validated"] += 1
            return orig_cfg(normalized, checkpoint_reconstruction=allow_recon)

        if proc == "local_tokens_v1":
            # P2-7: Preserve positive integer depth validation for local_tokens_v1.
            steps = getattr(config, "num_message_passing_steps", 0)
            if type(steps) is not int or steps <= 0:
                raise ValueError("num_message_passing_steps must be a positive integer")
            if config.latent_dim % config.processor_heads != 0:
                raise ValueError("latent_dim must be divisible by processor_heads")
            allow_recon = checkpoint_reconstruction or (
                getattr(config, "architecture", None) == "conservative"
                and getattr(config, "initialization", None) == "scratch"
            )
            return orig_cfg(config, checkpoint_reconstruction=allow_recon)

        return orig_cfg(config, checkpoint_reconstruction=checkpoint_reconstruction)

    _multiscale_validate_processor_config._e113_multiscale_config = True
    cfg_mod.validate_processor_config = _multiscale_validate_processor_config
    models_mod.validate_processor_config = _multiscale_validate_processor_config
    _STATE["config_orig_cfg"] = orig_cfg
    _STATE["config_orig_models"] = orig_models
    _STATE["config_wrapper"] = _multiscale_validate_processor_config
    _STATE["config_installed"] = True
    return True


def uninstall_config_compat() -> None:
    if not _STATE["config_installed"]:
        return
    wrapper = _STATE["config_wrapper"]
    orig_cfg = _STATE["config_orig_cfg"]
    orig_models = _STATE["config_orig_models"]
    ok_cfg = True
    ok_mod = True
    try:
        from orbv3_repro import config as cfg_mod
        from orbv3_repro import models as models_mod

        if orig_cfg is not None and wrapper is not None:
            ok_cfg = _splice_out_wrapped(cfg_mod, "validate_processor_config", wrapper, orig_cfg)
        if orig_models is not None and wrapper is not None:
            ok_mod = _splice_out_wrapped(models_mod, "validate_processor_config", wrapper, orig_models)
        if not (ok_cfg and ok_mod):
            warnings.warn(
                "[e113_multiscale] Outer wrapper on validate_processor_config prevented clean removal.",
                RuntimeWarning,
                stacklevel=2,
            )
    except Exception:
        pass
    if ok_cfg and ok_mod:
        _STATE["config_orig_cfg"] = None
        _STATE["config_orig_models"] = None
        _STATE["config_wrapper"] = None
        _STATE["config_installed"] = False


# ---------------------------------------------------------------------------
# 6. Runtime Patch 4: clean_c_overlap arbitrary grad_accum compatibility guard
# ---------------------------------------------------------------------------
def _is_clean_c_overlap_fn(fn: Any) -> bool:
    if fn is None:
        return False
    g = getattr(fn, "__globals__", None)
    if isinstance(g, dict) and g.get("__name__") == "clean_c_overlap":
        return True
    code = getattr(fn, "__code__", None)
    return code is not None and "clean_c_overlap.py" in getattr(code, "co_filename", "")


def _is_sync_elim_cco_gate(fn: Any) -> bool:
    if fn is None:
        return False
    if getattr(fn, "_e113_sync_elim_cco_gate", False):
        return True
    code = getattr(fn, "__code__", None)
    if code is None:
        return False
    return (
        code.co_name == "gated_cco_step"
        and "sync_elim.py" in getattr(code, "co_filename", "")
    )


def _clean_c_overlap_eligible(trainer: Any, batches: Any = None) -> bool:
    """Return True iff clean_c_overlap's exact 2-microbatch contract holds (P1-8)."""
    import torch.distributed as dist

    model = trainer.config.get("model", {})
    rt = trainer.runtime
    if (
        model.get("architecture") != "conservative"
        or bool(model.get("normalizer_online", False))
        or int(rt.gradient_accumulation_steps) != 2
        or int(getattr(rt, "pet_physical_merge_factor", 1)) != 1
        or not bool(rt.verify_distributed_invariants)
        or not bool(trainer.distributed.enabled)
        or not dist.is_initialized()
    ):
        return False
    if batches is not None:
        # P1-8: Guard PlannedBatches or single AtomGraphs whose physical microbatch count != 2.
        if hasattr(batches, "n_node"):
            return False
        if type(batches).__name__ == "PlannedBatches" or isinstance(batches, (list, tuple)):
            if len(batches) != 2:
                return False
    return True


def _find_cco_splice_site(top: Any) -> tuple[str, Any, Any, Any] | None:
    """Locate clean_c_overlap.train_step in `Trainer._train_step` regardless of `sync_elim` order (P0-3).

    Returns:
      - ("direct", None, None, cco_fn) if `top` is directly `clean_c_overlap.train_step`
      - ("cell", parent_fn, cell, cco_fn) if `parent_fn`'s closure `cell` holds `cco_fn`
    """
    if _is_clean_c_overlap_fn(top):
        return ("direct", None, None, top)

    # BFS/DFS through both __wrapped__ AND closure cells so even unsynced __wrapped__ is handled.
    queue: list[Any] = [top]
    visited: set[int] = set()
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in visited or not callable(cur):
            continue
        visited.add(id(cur))

        # Check closure cells first (authoritative runtime execution target!)
        for cell in getattr(cur, "__closure__", None) or ():
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if _is_clean_c_overlap_fn(val):
                return ("cell", cur, cell, val)
            if callable(val) and (_is_sync_elim_cco_gate(val) or hasattr(val, "__wrapped__")):
                if id(val) not in visited:
                    queue.append(val)

        nxt = getattr(cur, "__wrapped__", None)
        if nxt is not None and id(nxt) not in visited:
            queue.append(nxt)
    return None


def install_clean_c_overlap_guard() -> bool:
    """Keep clean_c_overlap active when physical grad_accum == 2; cleanly bypass otherwise.

    Order-independent with `mixprec.sync_elim` (P0-3) and cleanly restorable (P1-7).
    """
    if _STATE["cco_guard_installed"]:
        return True
    if "clean_c_overlap" not in sys.modules:
        return False
    try:
        from orbv3_repro.training import trainer as trainer_mod
    except Exception:
        return False

    trainer_cls = trainer_mod.Trainer
    top = trainer_cls._train_step
    site = _find_cco_splice_site(top)
    if site is None:
        return False

    mode, parent_fn, target_cell, orig_cco_step = site
    cco_native_step = getattr(orig_cco_step, "__wrapped__", None)
    if cco_native_step is None:
        return False

    @wraps(orig_cco_step)
    def _guarded_cco_step(self, *args, **kwargs):
        batches = args[0] if args else kwargs.get("batches")
        if _clean_c_overlap_eligible(self, batches):
            return orig_cco_step(self, *args, **kwargs)
        _COUNTS["clean_c_overlap_bypassed_steps"] += 1
        return cco_native_step(self, *args, **kwargs)

    _guarded_cco_step._e113_multiscale_cco_guard = True

    if mode == "direct":
        trainer_cls._train_step = _guarded_cco_step
        _STATE["cco_patch_info"] = {
            "trainer_cls": trainer_cls,
            "guarded": _guarded_cco_step,
            "orig_cco_step": orig_cco_step,
        }
        _STATE["cco_guard_installed"] = True
        return True

    target_cell.cell_contents = _guarded_cco_step
    parent_fn.__wrapped__ = _guarded_cco_step
    _STATE["cco_patch_info"] = {
        "trainer_cls": trainer_cls,
        "guarded": _guarded_cco_step,
        "orig_cco_step": orig_cco_step,
    }
    _STATE["cco_guard_installed"] = True
    return True


def _locate_and_unlink_guarded_cco(trainer_cls: Any, guarded: Any, inner_fn: Any) -> bool:
    """Locate `guarded` anywhere in the live `Trainer._train_step` chain and unlink cleanly (P0-3, P1-7)."""
    top = trainer_cls._train_step
    if top is guarded:
        trainer_cls._train_step = inner_fn
        return True

    queue: list[Any] = [top]
    visited: set[int] = set()
    unlinked = False
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in visited or not callable(cur):
            continue
        visited.add(id(cur))
        for cell in getattr(cur, "__closure__", None) or ():
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if val is guarded:
                cell.cell_contents = inner_fn
                # Keep __wrapped__ strictly synchronized with the live cell target (P0-3)!
                if getattr(cur, "__wrapped__", None) is guarded:
                    cur.__wrapped__ = inner_fn
                unlinked = True
            elif callable(val) and id(val) not in visited and (_is_sync_elim_cco_gate(val) or hasattr(val, "__wrapped__")):
                queue.append(val)
        nxt = getattr(cur, "__wrapped__", None)
        if nxt is not None and id(nxt) not in visited:
            queue.append(nxt)
    return unlinked


def uninstall_clean_c_overlap_guard() -> None:
    if not _STATE["cco_guard_installed"]:
        return
    info = _STATE["cco_patch_info"]
    if info is None:
        _STATE["cco_guard_installed"] = False
        return
    guarded = info["guarded"]
    inner_fn = info["orig_cco_step"]
    for name, cell in zip(
        getattr(guarded.__code__, "co_freevars", ()),
        getattr(guarded, "__closure__", None) or (),
    ):
        if name == "orig_cco_step":
            try:
                inner_fn = cell.cell_contents
            except ValueError:
                pass
            break
    if _locate_and_unlink_guarded_cco(info["trainer_cls"], guarded, inner_fn):
        _STATE["cco_patch_info"] = None
        _STATE["cco_guard_installed"] = False
    else:
        warnings.warn(
            "[e113_multiscale] Unable to unlink clean_c_overlap guard from Trainer._train_step; retaining installed state.",
            RuntimeWarning,
            stacklevel=2,
        )


# ---------------------------------------------------------------------------
# 7. Combined transactional install / uninstall / context manager (P0-4)
# ---------------------------------------------------------------------------
def _rollback_guards(prev: dict[str, bool]) -> None:
    if not prev.get("cco_guard", False):
        uninstall_clean_c_overlap_guard()
    if not prev.get("csr_bridge", False):
        uninstall_csr_eager_bridge()
    if not prev.get("unpadded_guard", False):
        uninstall_unpadded_csr_guard()
    if not prev.get("config", False):
        uninstall_config_compat()


def install_multiscale_compat(
    *,
    install_config: bool = True,
    install_unpadded_guard: bool = True,
    install_csr_bridge: bool = True,
    install_cco_guard: bool = True,
) -> dict[str, bool]:
    """Transactionally install available multi-scale compatibility guards (idempotent, P0-4).

    If any sub-installer raises, all guards newly installed during this call are rolled back
    before re-raising so no partial guard mutation can ever leak.
    """
    prev = get_installed_guards()
    res = {
        "config": prev["config"],
        "unpadded_guard": prev["unpadded_guard"],
        "csr_bridge": prev["csr_bridge"],
        "cco_guard": prev["cco_guard"],
    }
    try:
        if install_config:
            res["config"] = install_config_compat()
        if install_unpadded_guard:
            res["unpadded_guard"] = install_unpadded_csr_guard()
        if install_csr_bridge:
            res["csr_bridge"] = install_csr_eager_bridge()
        if install_cco_guard:
            res["cco_guard"] = install_clean_c_overlap_guard()
    except BaseException:
        _rollback_guards(prev)
        raise
    return res


def uninstall_multiscale_compat() -> None:
    """Restore all runtime patches installed by `install_multiscale_compat()`."""
    uninstall_clean_c_overlap_guard()
    uninstall_csr_eager_bridge()
    uninstall_unpadded_csr_guard()
    uninstall_config_compat()


def get_installed_guards() -> dict[str, bool]:
    """Return which multi-scale runtime guards are currently active."""
    return {
        "config": bool(_STATE["config_installed"]),
        "unpadded_guard": bool(_STATE["unpadded_guard_installed"]),
        "csr_bridge": bool(_STATE["csr_bridge_installed"]),
        "cco_guard": bool(_STATE["cco_guard_installed"]),
    }


def is_multiscale_compat_installed() -> bool:
    """Return True if any multi-scale runtime guard is currently installed."""
    return any(get_installed_guards().values())


@contextmanager
def multiscale_compat_context(
    *,
    install_config: bool = True,
    install_unpadded_guard: bool = True,
    install_csr_bridge: bool = True,
    install_cco_guard: bool = True,
) -> Iterator[dict[str, bool]]:
    """Scoped context manager that installs guards and restores prior guard state on exit."""
    prev = get_installed_guards()
    try:
        yield install_multiscale_compat(
            install_config=install_config,
            install_unpadded_guard=install_unpadded_guard,
            install_csr_bridge=install_csr_bridge,
            install_cco_guard=install_cco_guard,
        )
    finally:
        _rollback_guards(prev)


# ---------------------------------------------------------------------------
# 8. Optional Cold-Start Scratch Scaling Safety (`c_ema_warmup`, default OFF)
# ---------------------------------------------------------------------------
def compute_ema_warmup_decay(
    base_decay: float,
    step: int,
    *,
    warmup_offset: float = 10.0,
) -> float:
    """Compute warmed-up EMA decay `min(decay, (1 + step) / (warmup_offset + step))`."""
    d = float(base_decay)
    if d <= 0.0:
        return 0.0
    s = max(0, int(step))
    off = max(1.0, float(warmup_offset))
    return min(d, (1.0 + s) / (off + s))


def check_cold_start_ema_config(
    trainer_or_config: Any,
    *,
    emit_warning: bool = True,
) -> dict[str, Any]:
    """Inspect cold-start scratch conservative EMA + clip settings and optionally warn."""
    if isinstance(trainer_or_config, dict):
        model_cfg = trainer_or_config.get("model", {})
        runtime_cfg = trainer_or_config.get("runtime", {})
        init_mode = str(model_cfg.get("initialization", ""))
        ema_decay = float(runtime_cfg.get("ema_decay", 0.0))
        clip_norm = float(runtime_cfg.get("gradient_clip_norm", 0.0))
    else:
        cfg = getattr(trainer_or_config, "config", {}) or {}
        model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
        rt = getattr(trainer_or_config, "runtime", None)
        init_mode = str(model_cfg.get("initialization", ""))
        ema_decay = float(getattr(rt, "ema_decay", 0.0) if rt is not None else 0.0)
        clip_norm = float(getattr(rt, "gradient_clip_norm", 0.0) if rt is not None else 0.0)

    advisory = (
        init_mode == "scratch"
        and ema_decay >= 0.999
        and clip_norm >= 1.0
    )
    info = {
        "initialization": init_mode,
        "ema_decay": ema_decay,
        "gradient_clip_norm": clip_norm,
        "cold_start_ema_advisory": advisory,
    }
    if advisory:
        _COUNTS["cold_start_ema_advisories"] += 1
        if emit_warning:
            warnings.warn(
                f"[e113_multiscale] Cold-start scratch run with high ema_decay={ema_decay} and "
                f"gradient_clip_norm={clip_norm}; consider enabling opt-in c_ema_warmup=true "
                "or lowering gradient_clip_norm to prevent slow early EMA tracking.",
                RuntimeWarning,
                stacklevel=2,
            )
    return info


def make_warmup_ema_multi_avg_fn(
    base_decay: float,
    *,
    warmup_offset: float = 10.0,
    active_flag: list[bool] | None = None,
    fallback_fn: Callable[..., Any] | None = None,
) -> Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor | int], None]:
    """Create a PyTorch AveragedModel multi_avg_fn using `min(decay, (1+step)/(10+step))`.

    Supports immediate deactivation via `active_flag[0] = False` (P0-6) so even an opaque
    outer `functools.wraps` forwarding wrapper reverts instantaneously to `fallback_fn` / SWA.
    """
    d_val = float(base_decay)
    off_val = float(warmup_offset)
    if not math.isfinite(off_val) or off_val <= 0.0:
        raise ValueError(f"warmup_offset must be finite and > 0, got {warmup_offset!r}")
    _active = active_flag if active_flag is not None else [True]

    @torch.no_grad()
    def _ema_warmup_update(
        averaged_param_list: list[torch.Tensor],
        current_param_list: list[torch.Tensor],
        num_averaged: torch.Tensor | int,
    ) -> None:
        if not _active[0]:
            if fallback_fn is not None:
                fallback_fn(averaged_param_list, current_param_list, num_averaged)
                return
            # Default PyTorch AveragedModel SWA average when original multi_avg_fn was None.
            if averaged_param_list:
                n_val = float(num_averaged.item()) if isinstance(num_averaged, torch.Tensor) else float(num_averaged)
                torch._foreach_lerp_(averaged_param_list, current_param_list, 1.0 / (n_val + 1.0))
            return
        step = int(num_averaged.item()) if isinstance(num_averaged, torch.Tensor) else int(num_averaged)
        decay = compute_ema_warmup_decay(d_val, step, warmup_offset=off_val)
        torch._foreach_lerp_(averaged_param_list, current_param_list, 1.0 - decay)
        _COUNTS["ema_warmup_eager_updates"] += 1

    _ema_warmup_update._e113_ema_warmup = True
    _ema_warmup_update._e113_base_decay = d_val
    return _ema_warmup_update


def _find_fused_adamw_ema_runner() -> Any | None:
    try:
        from . import sync_elim as _se

        _, fused_runner, _ = _se._find_update_stream_state()
        return fused_runner
    except Exception:
        return None


def _ensure_fused_runner_wrapped(fused_runner: Any, trainer: Any) -> None:
    """Reference-counted, sync-free `FusedAdamWEmaRunner.step_both` wrapping (P1-10, P1-12)."""
    rid = id(fused_runner)
    tid = id(trainer)
    owners = _FUSED_RUNNER_OWNERS.get(rid)
    if owners is None:
        owners = set()
        _FUSED_RUNNER_OWNERS[rid] = owners
    owners.add(tid)
    try:
        r_ref = weakref.ref(fused_runner)
        def _on_tr_gc(_rid=rid, _tid=tid, _rref=r_ref):
            s = _FUSED_RUNNER_OWNERS.get(_rid)
            if s is not None:
                s.discard(_tid)
                if not s:
                    r_obj = _rref()
                    if r_obj is not None:
                        _maybe_unwrap_fused_runner(r_obj)
                    else:
                        _FUSED_RUNNER_OWNERS.pop(_rid, None)
                        _FUSED_RUNNER_WRAP.pop(_rid, None)
        weakref.finalize(trainer, _on_tr_gc)
    except TypeError:
        pass

    if rid in _FUSED_RUNNER_WRAP:
        return

    orig_step_both = fused_runner.step_both

    @wraps(orig_step_both)
    def _warmup_step_both(tr, raw_model):
        st = getattr(tr, "_e113_ema_warmup_state", None)
        if st is None or tr.ema_model is None:
            return orig_step_both(tr, raw_model)

        # P1-12: Track EMA step count on CPU using (id(n_avg), _version) to avoid GPU D2H sync
        # while still invalidating on load_state_dict(assign=True) tensor replacement!
        n_avg = tr.ema_model.n_averaged
        cur_key = (id(n_avg), n_avg._version)
        if st["cached_step"] is None or cur_key != st["cached_key"]:
            st["cached_step"] = int(n_avg.item())
            st["cached_key"] = cur_key
        step = st["cached_step"]

        orig_rt = tr.runtime
        cur_base_decay = float(orig_rt.ema_decay)
        eff_decay = compute_ema_warmup_decay(
            cur_base_decay, step, warmup_offset=st["warmup_offset"]
        )
        if abs(eff_decay - cur_base_decay) <= 1e-12:
            res = orig_step_both(tr, raw_model)
            if res:
                st["cached_step"] = step + 1
                st["cached_key"] = (id(n_avg), n_avg._version)
            return res

        # Temporarily override runtime.ema_decay and restore exact pre-step decay (P2-5).
        used_replace = False
        try:
            tr.runtime = replace(orig_rt, ema_decay=eff_decay)
            used_replace = True
        except Exception:
            object.__setattr__(orig_rt, "ema_decay", eff_decay)
        _COUNTS["ema_warmup_fused_updates"] += 1
        try:
            res = orig_step_both(tr, raw_model)
            if res:
                st["cached_step"] = step + 1
                st["cached_key"] = (id(n_avg), n_avg._version)
            return res
        finally:
            if used_replace:
                tr.runtime = orig_rt
            else:
                object.__setattr__(orig_rt, "ema_decay", cur_base_decay)

    _warmup_step_both._e113_ema_warmup_wrapped = True
    fused_runner.step_both = _warmup_step_both
    _FUSED_RUNNER_WRAP[rid] = (_warmup_step_both, orig_step_both)


def _maybe_unwrap_fused_runner(fused_runner: Any) -> None:
    rid = id(fused_runner)
    owners = _FUSED_RUNNER_OWNERS.get(rid)
    if owners:
        return
    _FUSED_RUNNER_OWNERS.pop(rid, None)
    wrap_info = _FUSED_RUNNER_WRAP.get(rid)
    if wrap_info is not None:
        wrapper_fn, orig_step_both = wrap_info
        # P1-10: Only unwrap if no outer wrapper (e.g. lazy_step_both) sits above us;
        # otherwise splice out cleanly or let empty-owner pass-through handle it.
        if _splice_out_wrapped(fused_runner, "step_both", wrapper_fn, orig_step_both):
            _FUSED_RUNNER_WRAP.pop(rid, None)


def _release_fused_runner_owner(fused_runner: Any, trainer: Any) -> None:
    rid = id(fused_runner)
    owners = _FUSED_RUNNER_OWNERS.get(rid)
    if owners is not None:
        owners.discard(id(trainer))
        if len(owners) > 0:
            return
    _maybe_unwrap_fused_runner(fused_runner)


def install_ema_warmup(
    trainer: Any,
    *,
    enabled: bool = False,
    warmup_offset: float = 10.0,
    warn_cold_start: bool = False,
) -> bool:
    """Opt-in EMA decay warmup for cold-start scratch runs (default OFF -> 0 production impact).

    When `enabled=True`, wraps both `trainer.ema_model.multi_avg_fn` and (if present)
    `FusedAdamWEmaRunner.step_both` (reference-counted across trainers, sync-free on GPU)
    so EMA decay follows `min(decay, (1+step)/(warmup_offset+step))`.
    Restorable via `uninstall_ema_warmup(trainer)`.
    """
    if warn_cold_start and not enabled:
        check_cold_start_ema_config(trainer, emit_warning=True)
    if not enabled:
        return False

    # Validate arguments BEFORE mutating trainer/EMA state (P2-5).
    off_val = float(warmup_offset)
    if not math.isfinite(off_val) or off_val <= 0.0:
        raise ValueError(f"warmup_offset must be finite and > 0, got {warmup_offset!r}")

    ema_model = getattr(trainer, "ema_model", None)
    rt = getattr(trainer, "runtime", None)
    if ema_model is None or rt is None:
        return False
    base_decay = float(getattr(rt, "ema_decay", 0.0))
    if not (0.0 < base_decay < 1.0):
        return False
    existing_st = getattr(trainer, "_e113_ema_warmup_state", None)
    if existing_st is not None:
        if abs(float(existing_st["warmup_offset"]) - off_val) > 1e-12:
            uninstall_ema_warmup(trainer)
        else:
            return True

    active_flag = [True]
    orig_multi_avg_fn = getattr(ema_model, "multi_avg_fn", None)
    new_avg_fn = make_warmup_ema_multi_avg_fn(
        base_decay, warmup_offset=off_val, active_flag=active_flag, fallback_fn=orig_multi_avg_fn
    )

    fused_runner = _find_fused_adamw_ema_runner()
    ema_model.multi_avg_fn = new_avg_fn
    try:
        if fused_runner is not None:
            _ensure_fused_runner_wrapped(fused_runner, trainer)
    except BaseException:
        ema_model.multi_avg_fn = orig_multi_avg_fn
        raise

    trainer._e113_ema_warmup_state = {
        "base_decay": base_decay,
        "warmup_offset": off_val,
        "active_flag": active_flag,
        "orig_multi_avg_fn": orig_multi_avg_fn,
        "new_multi_avg_fn": new_avg_fn,
        "fused_runner": fused_runner,
        "cached_step": None,
        "cached_key": None,
    }
    return True


def uninstall_ema_warmup(trainer: Any) -> None:
    """Restore original EMA behavior on `trainer` (including `orig_multi_avg_fn=None` & wrapped callbacks, P0-6/P1-11)."""
    st = getattr(trainer, "_e113_ema_warmup_state", None)
    if st is None:
        return
    # P0-6: Immediately deactivate closure so even an opaque outer forwarding wrapper reverts cleanly!
    af = st.get("active_flag")
    if af is not None:
        af[0] = False
    ema_model = getattr(trainer, "ema_model", None)
    if ema_model is not None:
        orig_fn = st["orig_multi_avg_fn"]
        new_fn = st["new_multi_avg_fn"]
        if getattr(ema_model, "multi_avg_fn", None) is new_fn:
            # P1-11: Unconditionally restore outermost callback (both callable and None SWA).
            ema_model.multi_avg_fn = orig_fn
        elif orig_fn is not None:
            # P0-6: Splice out of outer functools.wraps wrapper when original is callable.
            _splice_out_wrapped(ema_model, "multi_avg_fn", new_fn, orig_fn)
        # Else: orig_fn is None AND externally wrapped -> keep deactivated callable in place
        # (never splice literal None into outer closure cell; active_flag[0]=False delegates to SWA).
    fused_runner = st.get("fused_runner")
    if fused_runner is not None:
        _release_fused_runner_owner(fused_runner, trainer)
    delattr(trainer, "_e113_ema_warmup_state")


def reconcile_ema_warmup(
    trainers: Iterable[Any],
    enabled: bool,
    *,
    warmup_offset: float | None = None,
) -> None:
    """Reconcile live trainers' EMA warmup hooks with `enabled` (P0-6).

    When `warmup_offset is None` (default), preserves any custom per-trainer `warmup_offset`
    already active on live trainers instead of resetting it back to 10.0.
    """
    for tr in list(trainers):
        if enabled:
            existing_st = getattr(tr, "_e113_ema_warmup_state", None)
            if warmup_offset is None and existing_st is not None:
                continue
            off = 10.0 if warmup_offset is None else float(warmup_offset)
            install_ema_warmup(tr, enabled=True, warmup_offset=off, warn_cold_start=False)
        else:
            uninstall_ema_warmup(tr)
