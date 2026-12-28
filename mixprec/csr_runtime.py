"""Self-contained unpadded CSR layout & zero-intrusion LocalRecipeProcessor dispatch.

Routes stock ``orb_models.forcefield.local_recipe_processor.LocalRecipeProcessor``
directly through the SM120a C-stage and BF16-resident NC-stage CUDA/PTX/Triton
kernels without modifying any file under ``source/``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import math
from typing import Any

import torch

from . import policy as P


@dataclass
class CSRMeta:
    """Unpadded CSR neighborhood metadata for LocalAttention CUDA kernels."""

    log_cutoff: torch.Tensor
    row_ptr: torch.Tensor
    csr_edges: torch.Tensor
    center_order: torch.Tensor
    quad_ptr: torch.Tensor
    n_nodes: int
    n_edges: int
    n_gt128: int
    n_gt64: int
    n_gt32: int
    max_len: int
    max_len_gt64: int
    quad_total: int
    gt64_quad_ptr: torch.Tensor | None = None
    gt64_quad_total: int = 0


def compute_log_cutoff(cutoff: torch.Tensor, eps: float = 1e-15) -> torch.Tensor:
    """Differentiable log(clamp(cutoff, min=eps)) matching stock AttentionBlock.forward."""
    return torch.log(torch.clamp(cutoff, min=float(eps)))


def _first_attn_epsilon(proc: Any) -> float:
    for kinds, ops in zip(getattr(proc, "kinds", ()), getattr(proc, "macros", ())):
        for kind, op in zip(kinds, ops):
            if kind in "SD":
                attn = getattr(op, "attention", None)
                if attn is not None and hasattr(attn, "epsilon"):
                    return float(attn.epsilon)
    return 1e-15


_INT32_MAX = (1 << 31) - 1
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def build_csr_meta(endpoint: torch.Tensor, n_nodes: int, log_cutoff: torch.Tensor) -> CSRMeta:
    """Build unpadded CSR metadata directly on the graph tensor's device."""
    if endpoint.dtype not in _INT_DTYPES:
        raise TypeError(f"build_csr_meta: endpoint must have an integer dtype, got {endpoint.dtype}")
    if endpoint.ndim != 1:
        raise ValueError(f"build_csr_meta: endpoint must be 1-D, got shape {tuple(endpoint.shape)}")
    dev = endpoint.device
    if log_cutoff.device != dev:
        raise ValueError(
            f"build_csr_meta: endpoint device ({dev}) != log_cutoff device ({log_cutoff.device})"
        )
    n_nodes_i = int(n_nodes)
    n_edges_i = int(endpoint.numel())
    if n_nodes_i < 0:
        raise ValueError(f"build_csr_meta: n_nodes must be >= 0, got {n_nodes_i}")
    if n_nodes_i == 0 and n_edges_i > 0:
        raise ValueError(f"build_csr_meta: n_edges ({n_edges_i}) > 0 when n_nodes == 0")
    if n_edges_i > _INT32_MAX or n_nodes_i > _INT32_MAX:
        raise OverflowError(
            f"build_csr_meta: n_nodes={n_nodes_i}, n_edges={n_edges_i} exceeds int32 index range"
        )

    if n_nodes_i == 0:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=dev)
        zero_rp = torch.zeros(1, dtype=torch.int32, device=dev)
        return CSRMeta(
            log_cutoff=log_cutoff,
            row_ptr=zero_rp,
            csr_edges=empty_i32,
            center_order=empty_i32,
            quad_ptr=zero_rp,
            n_nodes=0,
            n_edges=0,
            n_gt128=0,
            n_gt64=0,
            n_gt32=0,
            max_len=0,
            max_len_gt64=0,
            quad_total=0,
        )

    ep = endpoint.to(torch.int64)
    if n_edges_i > 0:
        ep_min_t = ep.min()
        ep_max_t = ep.max()
        csr_edges = torch.argsort(ep, stable=True).to(torch.int32).contiguous()
        degs = torch.bincount(ep.clamp(0, n_nodes_i - 1), minlength=n_nodes_i)
    else:
        ep_min_t = torch.zeros((), dtype=torch.int64, device=dev)
        ep_max_t = torch.zeros((), dtype=torch.int64, device=dev)
        csr_edges = torch.empty(0, dtype=torch.int32, device=dev)
        degs = torch.zeros(n_nodes_i, dtype=torch.int64, device=dev)

    row_ptr = torch.zeros(n_nodes_i + 1, dtype=torch.int32, device=dev)
    row_ptr[1:] = torch.cumsum(degs, dim=0, dtype=torch.int64).to(torch.int32)

    lens = degs + 1  # self center token + deg neighbor edge tokens
    center_order = torch.argsort(lens, descending=True, stable=True).to(torch.int32).contiguous()

    quad_sizes = lens * lens
    quad_cumsum = torch.cumsum(quad_sizes, dim=0, dtype=torch.int64)

    gt128_mask = lens > 128
    gt64_mask = lens > 64
    gt32_mask = lens > 32
    max_len_t = lens.max()
    max_len_gt64_t = torch.where(gt64_mask, lens, torch.zeros_like(lens)).max()
    quad_total_t = quad_cumsum[-1]

    # Pack all 8 scalar stats/bounds into a single tiny 64-byte D2H sync.
    stats = torch.stack(
        (
            gt128_mask.sum(),
            gt64_mask.sum(),
            gt32_mask.sum(),
            max_len_t,
            max_len_gt64_t,
            quad_total_t,
            ep_min_t,
            ep_max_t,
        )
    ).tolist()

    if n_edges_i > 0 and (int(stats[6]) < 0 or int(stats[7]) >= n_nodes_i):
        raise ValueError(
            f"build_csr_meta: endpoint index out of range [0, {n_nodes_i}) "
            f"(min={int(stats[6])}, max={int(stats[7])})"
        )
    quad_total_i = int(stats[5])
    if quad_total_i > _INT32_MAX:
        raise OverflowError(
            f"build_csr_meta: quad_total ({quad_total_i}) exceeds int32 range ({_INT32_MAX})"
        )
    quad_ptr = torch.zeros(n_nodes_i + 1, dtype=torch.int32, device=dev)
    quad_ptr[1:] = quad_cumsum.to(torch.int32)

    return CSRMeta(
        log_cutoff=log_cutoff,
        row_ptr=row_ptr,
        csr_edges=csr_edges,
        center_order=center_order,
        quad_ptr=quad_ptr,
        n_nodes=n_nodes_i,
        n_edges=n_edges_i,
        n_gt128=int(stats[0]),
        n_gt64=int(stats[1]),
        n_gt32=int(stats[2]),
        max_len=int(stats[3]),
        max_len_gt64=int(stats[4]),
        quad_total=quad_total_i,
    )


def _has_verified_reverse_pairs(reverse: torch.Tensor, valid: torch.Tensor) -> bool:
    """Quick structural sanity check for reverse-edge pairing tensors."""
    if reverse is None or valid is None:
        return False
    return (
        reverse.ndim == 1
        and valid.ndim == 1
        and reverse.shape == valid.shape
        and reverse.dtype == torch.int64
        and valid.dtype == torch.bool
    )


def _c_policy_wants_fast_blocks(pol: P.Policy) -> bool:
    return bool(
        pol.c_attn_impl is not None
        or pol.c_edge_ffn_impl is not None
        or pol.c_rev_impl is not None
        or pol.c_node_ffn_impl is not None
        or pol.c_geo_impl is not None
    )


def _nc_policy_wants_fast_blocks(pol: P.Policy) -> bool:
    return bool(
        pol.attn_impl is not None
        or pol.edge_ffn_impl is not None
        or pol.rev_impl is not None
        or pol.geo_impl is not None
    )


def install_stock_c(install_mod: Any, *, _unwind_out: list | None = None) -> list[str]:
    """Install zero-intrusion C-stage SM120a hooks directly on stock LocalRecipeProcessor."""
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
    from orb_models.forcefield.pet_processor import reverse_edges

    orig_lrp_fwd = LocalRecipeProcessor.forward
    rms_eps_default = float(torch.finfo(torch.float32).eps)

    def _unwind():
        LocalRecipeProcessor.forward = orig_lrp_fwd

    if _unwind_out is not None:
        _unwind_out.append(_unwind)

    def _no_hooks(mod: torch.nn.Module) -> bool:
        return (
            not getattr(mod, "_forward_hooks", None)
            and not getattr(mod, "_forward_pre_hooks", None)
            and not getattr(mod, "_backward_hooks", None)
            and not getattr(mod, "_backward_pre_hooks", None)
        )

    def _run_c_attn(op, z, e, csr_meta, pol):
        impl = pol.c_attn_impl
        if impl is None:
            return None
        w_qkv = getattr(op.attention.input_linear, "weight", None)
        if w_qkv is None or P.group_of(w_qkv) != "attn_qkv":
            return None
        if not install_mod._c_bf16_attn_eligible(
            op, z, e, csr_meta, _no_hooks, lambda: True, impl=impl
        ):
            return None
        if impl.startswith("bf16_centered"):
            fn = install_mod._C_ATTN_CENTERED_FNS.get(impl)
        else:
            fn = install_mod._C_ATTN_FN
        if fn is None:
            return None
        eps = float(op.norm.eps) if op.norm.eps is not None else rms_eps_default
        install_mod.COUNTS[f"c.attn.{impl}"] += 1
        out_z, out_e = fn(
            z,
            e,
            csr_meta.log_cutoff,
            op.contraction.weight,
            op.contraction.bias,
            op.norm.weight,
            op.attention.input_linear.weight,
            op.attention.input_linear.bias,
            op.attention.output_linear.weight,
            op.attention.output_linear.bias,
            op.expansion.weight,
            op.expansion.bias,
            csr_meta,
            num_heads=int(op.attention.num_heads),
            head_dim=int(op.attention.head_dim),
            eps=eps,
            tf32_fwd_b1=bool(pol.native_tf32),
        )
        install_mod._propagate_geo_lineage(e, out_e)
        return out_z, out_e

    def _run_c_node_ffn(op, z, pol):
        impl = pol.c_node_ffn_impl
        if impl != "b2_tf32dg_bf16wg":
            return None
        fn = install_mod._C_NODE_FFN_FN
        if fn is None:
            return None
        w1 = getattr(getattr(op.node, "w_in", None), "weight", None)
        if w1 is None or P.group_of(w1) != "node_ffn_in":
            return None
        if not install_mod._c_node_ffn_eligible(op, z):
            return None
        eps = rms_eps_default if op.node_norm.eps is None else float(op.node_norm.eps)
        sm120_sw = bool(getattr(pol, "c_sm120_swiglu", False))
        if sm120_sw:
            install_mod._STATE["c_sm120_swiglu_loaded"] = True
        install_mod.COUNTS[f"c.node_ffn.{impl}"] += 1
        return fn(
            z,
            op.node_norm.weight,
            op.node.w_in.weight,
            op.node.w_in.bias,
            op.node.w_out.weight,
            op.node.w_out.bias,
            eps=eps,
            tf32_fwd_b1=bool(pol.native_tf32),
            sm120_swiglu=sm120_sw,
        )

    def _run_c_edge_ffn(op, e, pol):
        impl = pol.c_edge_ffn_impl
        if impl is None:
            return None
        w1 = getattr(getattr(op.edge, "w_in", None), "weight", None)
        if w1 is None or P.group_of(w1) != "edge_ffn_in":
            return None
        if (not install_mod._c_bf16_edge_ffn_eligible(op, e)) or (
            impl == "bf16_b2" and e.shape[1] != 256
        ):
            return None
        eps = float(op.edge_norm.eps) if op.edge_norm.eps is not None else rms_eps_default
        fn_map = {
            "bf16_b2": install_mod._C_EDGE_FFN_FN,
            "b2_tf32dg_bf16wg": install_mod._C_EDGE_FFN_TF32DG_FN,
            "b2_proj_tf32dg_bf16wg": install_mod._C_EDGE_FFN_PROJ_TF32DG_FN,
            "b2_proj_bf16_gemm": install_mod._C_EDGE_FFN_PROJ_BF16_FN,
            "b2_proj_bf16_up": install_mod._C_EDGE_FFN_PROJ_BF16_UP_FN,
        }
        fn_edge = fn_map.get(impl, install_mod._C_EDGE_FFN_PRECISE_FN)
        if fn_edge is None:
            return None
        kw: dict[str, Any] = {"eps": eps, "tf32_fwd_b1": bool(pol.native_tf32)}
        if impl in (
            "b2_precise",
            "b2_tf32dg_bf16wg",
            "b2_proj_tf32dg_bf16wg",
            "b2_proj_bf16_gemm",
            "b2_proj_bf16_up",
        ):
            if getattr(pol, "c_sm120_swiglu", False):
                kw["sm120_swiglu"] = True
                install_mod._STATE["c_sm120_swiglu_loaded"] = True
            rec_mode = getattr(pol, "c_sm120_recompute", "none")
            if rec_mode and rec_mode != "none" and impl in ("b2_precise", "b2_proj_bf16_up"):
                kw["sm120_recompute"] = rec_mode
                install_mod._STATE["c_sm120_recompute_loaded"] = True
        install_mod.COUNTS[f"c.edge_ffn.{impl}"] += 1
        out_e = fn_edge(
            e,
            op.edge_norm.weight,
            op.edge.w_in.weight,
            op.edge.w_in.bias,
            op.edge.w_out.weight,
            op.edge.w_out.bias,
            **kw,
        )
        install_mod._propagate_geo_lineage(e, out_e)
        return out_e

    def _run_c_rev(op, baseline, e, reverse, valid, cutoff, pol):
        impl = pol.c_rev_impl
        if impl != "b2_fused_ln_tf32dg_bf16wg":
            return None
        raw_fn = install_mod._STATE.get("c_rev_fused_ln_raw_fn")
        if raw_fn is None or pol.c_sm120_act_quant == "none":
            return None
        norm = getattr(op, "norm", None)
        mlp = getattr(op, "mlp", None)
        if not (
            isinstance(norm, torch.nn.LayerNorm)
            and isinstance(mlp, torch.nn.Sequential)
            and len(mlp) == 3
            and norm.weight is not None
            and norm.bias is not None
        ):
            return None
        first, act, final = mlp
        if not (
            isinstance(first, torch.nn.Linear)
            and isinstance(act, torch.nn.SiLU)
            and isinstance(final, torch.nn.Linear)
            and first.bias is not None
            and final.bias is not None
        ):
            return None
        if P.group_of(first.weight) != "rev_mlp0":
            return None
        w_dim = int(norm.normalized_shape[0])
        d_e = w_dim // 2
        if not (
            w_dim % 2 == 0
            and _has_verified_reverse_pairs(reverse, valid)
            and type(e) is torch.Tensor
            and e.is_cuda
            and e.dtype == torch.float32
            and e.ndim == 2
            and e.shape[0] > 0
            and e.shape[1] == d_e
            and type(baseline) is torch.Tensor
            and baseline.is_cuda
            and baseline.device == e.device
            and baseline.dtype == torch.float32
            and baseline.shape == e.shape
            and cutoff.is_cuda
            and cutoff.dtype == torch.float32
            and cutoff.shape == (e.shape[0],)
            and install_mod._c_bf16_rev_norm_eligible(norm, e.device, width=w_dim)
            and install_mod._c_bf16_rev_mlp_eligible(op, e.device, edge_dim=d_e)
        ):
            return None
        install_mod.COUNTS["c.rev.b2_fused_ln_tf32dg_bf16wg"] += 1
        rec_mode = getattr(pol, "c_sm120_recompute", "none")
        if rec_mode and rec_mode != "none":
            install_mod._STATE["c_sm120_recompute_loaded"] = True
        _br_stash, _br_idx = install_mod._resolve_geo_rev_bridge(e, baseline)
        return raw_fn(
            e,
            baseline,
            cutoff,
            reverse,
            valid,
            norm.weight,
            norm.bias,
            first.weight,
            first.bias,
            final.weight,
            final.bias,
            eps=float(norm.eps),
            tf32_fwd_b1=bool(pol.native_tf32),
            dgrad_tf32=True,
            res_bridge=_br_stash,
            res_bridge_idx=_br_idx,
        )

    @wraps(orig_lrp_fwd)
    def _stock_c_lrp_forward(
        self,
        nodes,
        edges,
        senders,
        receivers,
        cutoff,
        n_node,
        unit_shifts,
        *,
        layerwise_edges=None,
    ):
        pol = P.current()
        if (
            layerwise_edges is not None
            or self.recipe != "pet"
            or (not nodes.is_cuda)
            or (not _c_policy_wants_fast_blocks(pol))
            or (not torch.is_grad_enabled())
        ):
            return orig_lrp_fwd(
                self,
                nodes,
                edges,
                senders,
                receivers,
                cutoff,
                n_node,
                unit_shifts,
                layerwise_edges=layerwise_edges,
            )

        from . import cuda_graph_runner as _cg_mod

        cg_buf = _cg_mod._ACTIVE_CG_CTX.get()
        use_cg_static = (
            cg_buf is not None
            and senders is cg_buf.senders
            and receivers is cg_buf.receivers
        )

        attn_eps = _first_attn_epsilon(self)
        log_cutoff = compute_log_cutoff(cutoff, eps=attn_eps)
        if use_cg_static:
            spec = cg_buf.spec
            n = spec.n_nodes
            csr_layouts = {
                "S": CSRMeta(
                    log_cutoff=log_cutoff,
                    row_ptr=cg_buf.s_row_ptr,
                    csr_edges=cg_buf.s_csr_edges,
                    center_order=cg_buf.s_center_order,
                    quad_ptr=cg_buf.s_quad_ptr,
                    gt64_quad_ptr=cg_buf.s_gt64_quad_ptr,
                    n_nodes=spec.n_nodes,
                    n_edges=spec.n_edges,
                    n_gt128=0,
                    n_gt64=spec.b_gt64,
                    n_gt32=spec.b_gt32,
                    max_len=128,
                    max_len_gt64=128 if spec.b_gt64 > 0 else 0,
                    quad_total=spec.quad_total,
                    gt64_quad_total=0,
                )
            }
            if "D" in self.sequence:
                csr_layouts["D"] = CSRMeta(
                    log_cutoff=log_cutoff,
                    row_ptr=cg_buf.d_row_ptr,
                    csr_edges=cg_buf.d_csr_edges,
                    center_order=cg_buf.d_center_order,
                    quad_ptr=cg_buf.d_quad_ptr,
                    gt64_quad_ptr=cg_buf.d_gt64_quad_ptr,
                    n_nodes=spec.n_nodes,
                    n_edges=spec.n_edges,
                    n_gt128=0,
                    n_gt64=spec.b_gt64,
                    n_gt32=spec.b_gt32,
                    max_len=128,
                    max_len_gt64=128 if spec.b_gt64 > 0 else 0,
                    quad_total=spec.quad_total,
                    gt64_quad_total=0,
                )
        else:
            n = len(nodes)
            if int(n_node.sum()) != n:
                raise ValueError("Node count mismatch")
            csr_layouts = {"S": build_csr_meta(senders, n, log_cutoff)}
            if "D" in self.sequence:
                csr_layouts["D"] = build_csr_meta(receivers, n, log_cutoff)

        stock_layouts: dict[str, Any] = {}

        def _get_stock_layout(kind: str):
            if kind not in stock_layouts:
                weights = torch.cat((cutoff.new_ones(n), cutoff))
                ep = senders if kind == "S" else receivers
                stock_layouts[kind] = self._metadata(ep, n, weights)
            return stock_layouts[kind]

        reverse = valid = None
        if "R" in "".join(self.kinds):
            if use_cg_static and cg_buf.reverse_verified and unit_shifts is cg_buf.unit_shifts:
                reverse, valid = cg_buf.reverse_idx, cg_buf.reverse_valid
                self.last_missing_reverse = cg_buf.host_missing_reverse
            else:
                reverse, valid = reverse_edges(senders, receivers, unit_shifts)
                self.last_missing_reverse = int((~valid).sum())

        z, initial = self.node_in(nodes), self.edge_in(edges)
        messages = initial

        geo_plan = None
        if (
            pol.c_geo_impl == "b2_tf32dg_bf16wg"
            and install_mod._C_GEO_PREPARE_FN is not None
            and len(self.geometry_fusion) >= 1
        ):
            unit0 = self.geometry_fusion[0]
            w0_0 = (
                getattr(unit0[0], "weight", None)
                if (type(unit0) is torch.nn.Sequential and len(unit0) == 3)
                else None
            )
            if w0_0 is not None and P.group_of(w0_0) == "geo_mlp0":
                extracted = install_mod._c_geo_b2_extract_weights(self, initial)
                if extracted is not None:
                    w0_list, b0_list = extracted
                    install_mod.COUNTS["c.geo.b2_tf32dg_bf16wg.plan"] += 1
                    geo_plan = install_mod._C_GEO_PREPARE_FN(
                        initial, w0_list, b0_list, tf32_fwd_b1=bool(pol.native_tf32)
                    )

        n_blocks = len(self.macros)
        for i, (kinds, ops) in enumerate(zip(self.kinds, self.macros)):
            baseline = messages
            if i > 0:
                if geo_plan is not None and install_mod._C_GEO_RUN_FN is not None:
                    first_g, _, second_g = self.geometry_fusion[i - 1]
                    install_mod.COUNTS["c.geo.b2_tf32dg_bf16wg"] += 1
                    e = install_mod._C_GEO_RUN_FN(
                        geo_plan, i - 1, messages, first_g.weight, second_g.weight, second_g.bias
                    )
                else:
                    e = self.geometry_fusion[i - 1](torch.cat((initial, messages), -1))
            else:
                e = messages

            is_last_block = i == n_blocks - 1
            for kind, op in zip(kinds, ops):
                if kind in "SD":
                    out_attn = _run_c_attn(op, z, e, csr_layouts[kind], pol)
                    if out_attn is not None:
                        z, e = out_attn
                    else:
                        z, e = op(z, e, _get_stock_layout(kind), self.attention_kernel == "math")
                elif kind == "F":
                    z_next = _run_c_node_ffn(op, z, pol)
                    if z_next is None:
                        z_next = z + op.node_scale * op.node(op.node_norm(z))
                    e_next = _run_c_edge_ffn(op, e, pol)
                    if e_next is None:
                        e_next = e + op.edge_scale * op.edge(op.edge_norm(e))
                    z, e = z_next, e_next
                else:
                    e_rev = _run_c_rev(op, baseline, e, reverse, valid, cutoff, pol)
                    if e_rev is None:
                        e = torch.where((cutoff > 0)[:, None], e, 0.0)
                        e = op(baseline, e, reverse, valid)
                    else:
                        e = e_rev
                    baseline = e

            messages = e if kinds.endswith("R") else torch.where((cutoff > 0)[:, None], e, 0.0)

        return self.node_out(z), self.edge_out(messages)

    LocalRecipeProcessor.forward = _stock_c_lrp_forward
    return [
        "LocalRecipeProcessor.forward -> stock SM120a C-stage CSR + FFN + Rev + Geo dispatch",
        "nn.Linear -> selective FP32/TF32 other precision islands",
    ]


def install_stock_nc(install_mod: Any, *, _unwind_out: list | None = None) -> list[str]:
    """Install zero-intrusion NC-stage BF16 hooks directly on stock LocalRecipeProcessor."""
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
    from orb_models.forcefield.pet_processor import reverse_edges

    orig_lrp_fwd = LocalRecipeProcessor.forward
    rms_eps_default = float(torch.finfo(torch.float32).eps)

    def _unwind():
        LocalRecipeProcessor.forward = orig_lrp_fwd

    if _unwind_out is not None:
        _unwind_out.append(_unwind)

    @wraps(orig_lrp_fwd)
    def _stock_nc_lrp_forward(
        self,
        nodes,
        edges,
        senders,
        receivers,
        cutoff,
        n_node,
        unit_shifts,
        *,
        layerwise_edges=None,
    ):
        pol = P.current()
        if (
            layerwise_edges is not None
            or self.recipe != "pet"
            or (not nodes.is_cuda)
            or (not _nc_policy_wants_fast_blocks(pol))
        ):
            return orig_lrp_fwd(
                self,
                nodes,
                edges,
                senders,
                receivers,
                cutoff,
                n_node,
                unit_shifts,
                layerwise_edges=layerwise_edges,
            )

        n = len(nodes)
        if int(n_node.sum()) != n:
            raise ValueError("Node count mismatch")

        csr_layouts: dict[str, CSRMeta] = {}
        stock_layouts: dict[str, Any] = {}
        attn_eps = _first_attn_epsilon(self)
        bf16_attn_fn = (
            install_mod._BF16_ATTN_FNS.get(pol.attn_impl)
            if pol.attn_impl in ("bf16_proj", "bf16_full")
            else None
        )
        want_bf16_attn = bf16_attn_fn is not None and (not cutoff.requires_grad)

        def _get_csr_layout(kind: str) -> CSRMeta:
            if kind not in csr_layouts:
                lc = compute_log_cutoff(cutoff, eps=attn_eps)
                ep = senders if kind == "S" else receivers
                csr_layouts[kind] = build_csr_meta(ep, n, lc)
            return csr_layouts[kind]

        def _get_stock_layout(kind: str):
            if kind not in stock_layouts:
                weights = torch.cat((cutoff.new_ones(n), cutoff))
                ep = senders if kind == "S" else receivers
                stock_layouts[kind] = self._metadata(ep, n, weights)
            return stock_layouts[kind]

        reverse = valid = None
        if "R" in "".join(self.kinds):
            reverse, valid = reverse_edges(senders, receivers, unit_shifts)
            self.last_missing_reverse = int((~valid).sum())

        z, initial = self.node_in(nodes), self.edge_in(edges)
        messages = initial

        geo_plan = None
        if (
            pol.geo_impl is not None
            and install_mod._BF16_GEO_PREPARE_FN is not None
            and len(self.geometry_fusion) == 15
        ):
            unit0 = self.geometry_fusion[0]
            first0 = unit0[0] if isinstance(unit0, torch.nn.Sequential) and len(unit0) == 3 else None
            w0_0 = getattr(first0, "weight", None)
            if w0_0 is not None and P.group_of(w0_0) == "geo_mlp0":
                extracted = install_mod._bf16_geo_extract_weights(self, initial)
                if extracted is not None:
                    w0_list, b0_list = extracted
                    install_mod.COUNTS[f"nc.geo.{pol.geo_impl}.plan"] += 1
                    geo_plan = install_mod._BF16_GEO_PREPARE_FN(pol.geo_impl, initial, w0_list, b0_list)

        n_blocks = len(self.macros)
        for i, (kinds, ops) in enumerate(zip(self.kinds, self.macros)):
            baseline = messages
            if i > 0:
                if geo_plan is not None and install_mod._BF16_GEO_RUN_FN is not None:
                    first_g, _, second_g = self.geometry_fusion[i - 1]
                    install_mod.COUNTS[f"nc.geo.{pol.geo_impl}"] += 1
                    e = install_mod._BF16_GEO_RUN_FN(
                        geo_plan,
                        i - 1,
                        messages,
                        first_g.weight,
                        first_g.bias,
                        second_g.weight,
                        second_g.bias,
                    )
                else:
                    e = self.geometry_fusion[i - 1](torch.cat((initial, messages), -1))
            else:
                e = messages

            is_last_block = i == n_blocks - 1
            for kind, op in zip(kinds, ops):
                if kind in "SD":
                    used_bf16_attn = False
                    if (
                        want_bf16_attn
                        and op.attention.num_heads == 8
                        and op.attention.head_dim == 32
                        and z.shape[1] == 1024
                        and e.shape[1] == 256
                        and P.group_of(op.attention.input_linear.weight) == "attn_qkv"
                        and op.contraction.bias is not None
                        and op.attention.input_linear.bias is not None
                        and op.attention.output_linear.bias is not None
                        and op.expansion.bias is not None
                    ):
                        csr = _get_csr_layout(kind)
                        eps = float(op.norm.eps) if op.norm.eps is not None else rms_eps_default
                        install_mod.COUNTS[f"nc.attn.{pol.attn_impl}"] += 1
                        z, e = bf16_attn_fn(
                            z,
                            e,
                            op.contraction.weight,
                            op.contraction.bias,
                            op.norm.weight,
                            op.attention.input_linear.weight,
                            op.attention.input_linear.bias,
                            op.attention.output_linear.weight,
                            op.attention.output_linear.bias,
                            op.expansion.weight,
                            op.expansion.bias,
                            csr.log_cutoff,
                            csr.row_ptr,
                            csr.csr_edges,
                            csr.center_order,
                            eps,
                            csr.n_gt128,
                            csr.n_gt64,
                            csr.n_gt32,
                            csr.max_len,
                            csr.max_len_gt64,
                        )
                        used_bf16_attn = True
                    if not used_bf16_attn:
                        z, e = op(z, e, _get_stock_layout(kind), self.attention_kernel == "math")
                elif kind == "F":
                    z_next = z + op.node_scale * op.node(op.node_norm(z))
                    if (
                        pol.edge_ffn_impl == "bf16_fused_gate"
                        and install_mod._BF16_EDGE_FFN_FN is not None
                        and install_mod._bf16_edge_ffn_eligible(op, e)
                    ):
                        eps = float(op.edge_norm.eps) if op.edge_norm.eps is not None else rms_eps_default
                        install_mod.COUNTS["nc.edge_ffn.bf16_fused_gate"] += 1
                        e_next = install_mod._BF16_EDGE_FFN_FN(
                            e,
                            op.edge_norm.weight,
                            op.edge.w_in.weight,
                            op.edge.w_in.bias,
                            op.edge.w_out.weight,
                            op.edge.w_out.bias,
                            eps=eps,
                        )
                    else:
                        e_next = e + op.edge_scale * op.edge(op.edge_norm(e))
                    z, e = z_next, e_next
                else:
                    if (
                        pol.rev_impl == "bf16"
                        and install_mod._BF16_REV_FN is not None
                        and isinstance(op.norm, torch.nn.LayerNorm)
                        and isinstance(op.mlp, torch.nn.Sequential)
                        and len(op.mlp) == 3
                        and P.group_of(op.mlp[0].weight) == "rev_mlp0"
                        and e.is_cuda
                        and e.dtype == torch.float32
                        and e.ndim == 2
                        and e.shape[1] == 256
                        and baseline.shape == e.shape
                        and _has_verified_reverse_pairs(reverse, valid)
                    ):
                        first_r, _, final_r = op.mlp
                        install_mod.COUNTS["nc.rev.bf16"] += 1
                        e = install_mod._BF16_REV_FN(
                            e,
                            baseline,
                            op.norm.weight,
                            op.norm.bias,
                            first_r.weight,
                            first_r.bias,
                            final_r.weight,
                            final_r.bias,
                            cutoff,
                            reverse,
                            valid,
                            eps=float(op.norm.eps),
                        )
                    else:
                        e = torch.where((cutoff > 0)[:, None], e, 0.0)
                        e = op(baseline, e, reverse, valid)
                    baseline = e

            messages = e if kinds.endswith("R") else torch.where((cutoff > 0)[:, None], e, 0.0)

        return self.node_out(z), self.edge_out(messages)

    LocalRecipeProcessor.forward = _stock_nc_lrp_forward
    return [
        "LocalRecipeProcessor.forward -> stock BF16-resident NC-stage CSR + FFN + Rev + Geo dispatch",
        "nn.Linear -> selective FP32 other precision islands",
    ]
