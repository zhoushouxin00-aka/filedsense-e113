"""FlashAttention-style standalone twice-differentiable SM120 functional operators.

Every operator in this module:
  1. Validates input tensor ranks and logical shapes strictly (raising ValueError on shape bugs).
  2. Performs strict pre-dispatch hardware/shape/contiguity/16B-alignment guards in Python BEFORE
     invoking any SM120a C++/PTX extension (preventing silent OOB or alignment corruption).
  3. Automatically and gracefully falls back to an exact twice-differentiable PyTorch reference
     on CPU, non-SM120 GPUs, unsupported hidden sizes, odd/empty batches, non-contiguous tensors,
     or missing binaries — ALWAYS incrementing telemetry fallback counters with the exact reason.
  4. Supports first-order (`loss.backward()`) and second-order (`create_graph=True` conservative
     force training) differentiation seamlessly.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from .device import ensure_repo_on_syspath, extension_ready, is_available
from .telemetry import record_sdk_fallback, record_sdk_hit

_VALID_SWIGLU_MODES = ("auto", "recompute", "recompute_tf32", "act_quant", "standard")
_VALID_SILU_MODES = ("act_quant", "standard")
_VALID_ATTN_PREC = ("3xtf32", "1xtf32")
_VALID_SM_SCHED = ("auto", "green_ctx", "stream", "none")


# ---------------------------------------------------------------------------
# Common pre-dispatch guards & scoped helpers
# ---------------------------------------------------------------------------
def _is_aligned16(t: torch.Tensor) -> bool:
    return (t.data_ptr() & 15) == 0


def _check_cuda_sm120_tensors(
    tensors: tuple[torch.Tensor, ...],
    *,
    dtype: torch.dtype,
    require_aligned16: bool = True,
) -> tuple[bool, str | None]:
    """Return (ok, fallback_reason) checking SM120 GPU, device agreement, dtype, contiguity, alignment."""
    if not tensors:
        return False, "empty_inputs"
    first = tensors[0]
    if not first.is_cuda:
        return False, "cpu_tensor"
    dev = first.device
    for t in tensors[1:]:
        if not t.is_cuda:
            return False, "cpu_tensor"
        if t.device != dev:
            return False, "device_mismatch"
    if not is_available(min_sm=(12, 0), require_binaries=False, device=dev):
        return False, "non_sm120_gpu"
    for t in tensors:
        if t.dtype != dtype:
            dt_name = str(t.dtype).replace("torch.", "")
            return False, f"dtype_{dt_name}"
    for t in tensors:
        if not t.is_contiguous():
            return False, "non_contiguous"
    if require_aligned16:
        for t in tensors:
            if t.numel() > 0 and not _is_aligned16(t):
                return False, "unaligned_16b"
    return True, None


@contextmanager
def _scoped_act_quant(mode: str) -> Iterator[None]:
    ensure_repo_on_syspath()
    from kernels.c_sm120_gemm_swiglu import get_c_sm120_act_quant, set_c_sm120_act_quant

    prev = get_c_sm120_act_quant()
    if prev != mode:
        set_c_sm120_act_quant(mode)
    try:
        yield
    finally:
        if prev != mode:
            set_c_sm120_act_quant(prev)


@contextmanager
def _scoped_silu_enabled(enabled: bool) -> Iterator[None]:
    ensure_repo_on_syspath()
    from kernels.c_sm120_gemm_silu import is_c_sm120_silu_enabled, set_c_sm120_silu_enabled

    prev = is_c_sm120_silu_enabled()
    if prev != enabled:
        set_c_sm120_silu_enabled(enabled)
    try:
        yield
    finally:
        if prev != enabled:
            set_c_sm120_silu_enabled(prev)


def _safe_select_sm_sched_mode(mode: str) -> str:
    """Safely switch SM scheduling mode WITHOUT destroying live GreenCtx / ExternalStream handles.

    Hot QA Guard: never call destroy_green_ctx() or wipe cached stream handles while tensors with
    record_stream() may still be alive in PyTorch's CUDACachingAllocator.
    """
    ensure_repo_on_syspath()
    from kernels.c_sm120_sm_sched import sm_sched as _ss

    prev = _ss._MODE
    if mode != prev:
        if mode != "none":
            _ss.load_c_sm120_sm_sched_library()
        _ss._MODE = mode
    return prev


@contextmanager
def _cublas_tf32(enable: bool) -> Iterator[None]:
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(enable)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


# ---------------------------------------------------------------------------
# 1. sm120_swiglu_ffn
# ---------------------------------------------------------------------------
def _swiglu_ffn_ref(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact twice-differentiable PyTorch reference for FieldSense RMSNorm + GLU/SwiGLU + Residual."""
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_hat = x * inv * gamma
    p = F.linear(x_hat, w1, b1)
    v, g = p.chunk(2, dim=-1)
    h = v * torch.sigmoid(g)
    return x + F.linear(h, w2, b2)


def resolve_swiglu_mode(dim: int, mode: str) -> str:
    """Resolve `mode="auto"` using the SM120 hardware crossover law.

    - D <= 384: Micro-Recompute wins 1.22x-1.58x and saves 5.5-44 GiB VRAM.
    - D >= 512: SFP16-E8M0-G32 Act-Quant avoids the compute wall and wins 1.11x-1.48x.
    """
    if mode not in _VALID_SWIGLU_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {_VALID_SWIGLU_MODES}")
    if mode == "auto":
        return "recompute" if dim <= 384 else "act_quant"
    return mode


def sm120_swiglu_ffn(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    mode: str = "recompute",
    eps: float = 1e-5,
) -> torch.Tensor:
    """Twice-differentiable SM120a fused RMSNorm + GLU/SwiGLU FFN + Residual.

    Computes::

        x_hat = x * rsqrt(mean(x^2, dim=-1) + eps) * gamma
        v, g  = split(x_hat @ w1.T + b1, dim=-1)
        y     = x + (v * sigmoid(g)) @ w2.T + b2

    Args:
        x: Input activations of shape ``(M, D)``.
        gamma: RMSNorm scale of shape ``(D,)``.
        w1: Up-projection weight of shape ``(2*H, D)``.
        b1: Up-projection bias of shape ``(2*H,)``.
        w2: Down-projection weight of shape ``(D, H)``.
        b2: Down-projection bias of shape ``(D,)``.
        mode: SM120 execution strategy:
            - ``"auto"``: Hardware crossover law — selects ``"recompute"`` for ``D <= 384``
              and ``"act_quant"`` for ``D >= 512``.
            - ``"recompute"`` (default): On-the-fly BF16 micro-recomputation (fastest & lowest VRAM for D<=384).
            - ``"recompute_tf32"``: Exact-TF32 micro-recomputation (zero-error vs TF32 baseline).
            - ``"act_quant"``: SFP16-E8M0-G32 activation quantization + FP16-TC W1-Bwd.
            - ``"standard"``: SM120a TMA+PTX SwiGLU without recompute or act-quant.
        eps: RMSNorm numerical stability epsilon (default: ``1e-5``; E113 uses ``1e-6``).

    Returns:
        Output tensor of shape ``(M, D)``, supporting both 1st-order and 2nd-order (`create_graph=True`) autograd.

    SM120 Fast-Path Shapes:
        - ``(D=256, H=512)`` (Edge-FFN): Full SM120a TMA+PTX path (recompute / act_quant / standard).
        - ``(D=1024, H=2048)`` (Node-FFN): Full SM120a TMA+PTX SwiGLU path.
        - All other shapes, ``M=0``, CPU, non-FP32, non-contiguous, or non-16B-aligned tensors
          automatically fall back to the exact PyTorch reference and record a telemetry fallback.
    """
    if mode not in _VALID_SWIGLU_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {_VALID_SWIGLU_MODES}")
    if x.ndim != 2:
        raise ValueError(f"sm120_swiglu_ffn expects 2D x (M, D), got shape {tuple(x.shape)}")
    M, D = x.shape
    if gamma.ndim != 1 or gamma.shape[0] != D:
        raise ValueError(f"gamma shape {tuple(gamma.shape)} does not match D={D}")
    if w1.ndim != 2 or w1.shape[1] != D or (w1.shape[0] % 2) != 0:
        raise ValueError(f"w1 shape {tuple(w1.shape)} invalid for D={D} (expected (2*H, D))")
    H = w1.shape[0] // 2
    if b1.ndim != 1 or b1.shape[0] != 2 * H:
        raise ValueError(f"b1 shape {tuple(b1.shape)} does not match 2*H={2 * H}")
    if w2.ndim != 2 or w2.shape != (D, H):
        raise ValueError(f"w2 shape {tuple(w2.shape)} does not match (D, H)=({D}, {H})")
    if b2.ndim != 1 or b2.shape[0] != D:
        raise ValueError(f"b2 shape {tuple(b2.shape)} does not match D={D}")

    if M == 0:
        record_sdk_fallback("sm120_swiglu_ffn", "empty_batch")
        return _swiglu_ffn_ref(x, gamma, w1, b1, w2, b2, eps)

    eff_mode = resolve_swiglu_mode(D, mode)

    ok, reason = _check_cuda_sm120_tensors((x, gamma, w1, b1, w2, b2), dtype=torch.float32)
    if not ok:
        record_sdk_fallback("sm120_swiglu_ffn", reason or "ineligible")
        return _swiglu_ffn_ref(x, gamma, w1, b1, w2, b2, eps)

    ensure_repo_on_syspath()

    # Fast Path A: Edge-FFN (D=256, H=512)
    if D == 256 and H == 512:
        need_exts = ["c_b2_precise", "c_rmsnorm_proj", "swiglu"]
        if eff_mode in ("recompute", "recompute_tf32"):
            need_exts.append("recompute")
        if not all(extension_ready(k) for k in need_exts):
            record_sdk_fallback("sm120_swiglu_ffn", "missing_binaries")
            return _swiglu_ffn_ref(x, gamma, w1, b1, w2, b2, eps)

        from kernels.c_b2_precise.edge_ffn_precise import edge_ffn_c_b2_proj_bf16_up

        rec_arg = (
            "bf16_dh" if eff_mode == "recompute"
            else ("tf32" if eff_mode == "recompute_tf32" else "none")
        )
        aq_arg = "sfp16_all" if eff_mode == "act_quant" else "none"
        record_sdk_hit("sm120_swiglu_ffn")
        with _scoped_act_quant(aq_arg):
            return edge_ffn_c_b2_proj_bf16_up(
                x, gamma, w1, b1, w2, b2,
                eps=float(eps),
                tf32_fwd_b1=True,
                sm120_swiglu=True,
                sm120_recompute=rec_arg,
            )

    # Fast Path B: Node-FFN (D=1024, H=2048)
    if D == 1024 and H == 2048:
        if not (extension_ready("c_geo_node_b2") and extension_ready("swiglu")):
            record_sdk_fallback("sm120_swiglu_ffn", "missing_binaries")
            return _swiglu_ffn_ref(x, gamma, w1, b1, w2, b2, eps)

        from kernels.c_geo_node_b2.node_ffn_b2 import node_ffn_c_b2_tf32dg_bf16wg

        record_sdk_hit("sm120_swiglu_ffn")
        return node_ffn_c_b2_tf32dg_bf16wg(
            x, gamma, w1, b1, w2, b2,
            eps=float(eps),
            tf32_fwd_b1=True,
            sm120_swiglu=True,
        )

    record_sdk_fallback("sm120_swiglu_ffn", f"unsupported_shape_{D}x{H}")
    return _swiglu_ffn_ref(x, gamma, w1, b1, w2, b2, eps)


# ---------------------------------------------------------------------------
# 2. sm120_silu_mlp & sm120_rev_silu_mlp
# ---------------------------------------------------------------------------
def _silu_mlp_ref(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    y = F.linear(F.silu(F.linear(x, w1, b1)), w2, b2)
    return y + residual if residual is not None else y


def _rev_silu_mlp_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    n = F.layer_norm(x, (x.shape[-1],), ln_w, ln_b, eps)
    return residual + F.linear(F.silu(F.linear(n, w1, b1)), w2, b2)


def _bf16_wgrad_or_mm(a_bf16: torch.Tensor, b_bf16: torch.Tensor) -> torch.Tensor:
    """Compute a_bf16.T @ b_bf16 -> FP32 using SM120 TMA wgrad when eligible, else torch.mm."""
    from kernels.c_sm120_gemm_wgrad import sm120_bf16_wgrad_f32

    return sm120_bf16_wgrad_f32(a_bf16, b_bf16)


class _SM120SiLUMLPB1Node(torch.autograd.Function):
    """Differentiable B1 node with per-invocation stash for SFP16-E8M0-G32 scale handoff."""

    @staticmethod
    def forward(ctx, dy, x_bf16, w1, w2, p_data, p_scale, use_aq, has_residual, b2_stash):
        ctx.set_materialize_grads(False)
        ops_s = torch.ops.c_sm120_gemm_silu
        dy_c = dy.contiguous()
        if use_aq:
            dh_data, dh_scale, dp_f32, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save_q(
                dy_c, w2, p_data, p_scale, 2, 2
            )
        else:
            dh_data, dp_f32, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save(dy_c, w2, p_data)
            dh_scale = None
        dx = ops_s.nn_gemm_f32(dp_f32, w1)
        d_res = dy_c if has_residual else None

        ctx.use_aq = use_aq
        ctx.has_residual = has_residual
        ctx._p_scale = p_scale
        ctx._dh_scale = dh_scale
        ctx._b2_stash = b2_stash
        ctx.save_for_backward(w1, w2, p_data, dh_data, dp_bf16, dy_bf16)
        return dx, d_res, dp_bf16, dy_bf16

    @staticmethod
    def backward(ctx, u_x, u_res, _u_dp, _u_dy):
        w1, w2, p_data, dh_data, dp_bf16, dy_bf16 = ctx.saved_tensors
        ops_s = torch.ops.c_sm120_gemm_silu
        D_hid = w1.shape[0]
        D_out = w2.shape[0]
        needs_dy = ctx.needs_input_grad[0]
        needs_w1 = ctx.needs_input_grad[2]
        needs_w2 = ctx.needs_input_grad[3]
        needs_p = ctx.needs_input_grad[4]

        d_dy = None
        dW1_b1 = None
        dW2_b1 = None
        d_p_b1 = None

        if u_x is not None:
            u_x_c = u_x.contiguous()
            # Hot QA Guard: tn_silu_b2_dual[_q] with save_a_bf16=True uses 64x256 tiles (requires N%256==0)
            can_save_a = (D_hid % 256) == 0
            if ctx.use_aq:
                u_h_f32, u_h_bf16, d_p_b1, d_p_b1_scale, u_x_bf16 = ops_s.tn_silu_b2_dual_q(
                    u_x_c, w1, p_data, ctx._p_scale, dh_data, ctx._dh_scale,
                    None, can_save_a, 2, 2, 2,
                )
                if d_p_b1_scale is not None:
                    ctx._b2_stash["d_p_b1_scale"] = d_p_b1_scale
            else:
                u_h_f32, u_h_bf16, d_p_b1, u_x_bf16 = ops_s.tn_silu_b2_dual(
                    u_x_c, w1, p_data, dh_data, None, can_save_a,
                )
            if needs_w1:
                if u_x_bf16 is None:
                    u_x_bf16 = u_x_c.to(torch.bfloat16)
                dW1_b1 = _bf16_wgrad_or_mm(dp_bf16, u_x_bf16)
            if needs_w2:
                dW2_b1 = _bf16_wgrad_or_mm(dy_bf16, u_h_bf16)
            if needs_dy:
                if u_res is not None and (D_out % 256) == 0:
                    d_dy = ops_s.tn_bias_residual(u_h_f32, w2, None, u_res.contiguous())
                else:
                    with _cublas_tf32(True):
                        if u_res is not None:
                            d_dy = torch.addmm(u_res.contiguous(), u_h_f32, w2.t())
                        else:
                            d_dy = torch.mm(u_h_f32, w2.t())
        elif u_res is not None and needs_dy:
            d_dy = u_res.contiguous()

        return (
            d_dy if needs_dy else None,
            None,
            dW1_b1 if needs_w1 else None,
            dW2_b1 if needs_w2 else None,
            d_p_b1 if needs_p else None,
            None,
            None,
            None,
            None,
        )


class _SM120SiLUMLPFwdNode(torch.autograd.Function):
    """Twice-differentiable standalone SM120a TMA+PTX SiLU MLP."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        residual: torch.Tensor | None,
        use_aq: bool,
    ):
        ctx.set_materialize_grads(False)
        ops_s = torch.ops.c_sm120_gemm_silu
        D_out = w2.shape[0]
        if use_aq:
            p_data, p_scale, h_f32, h_bf16 = ops_s.tn_bias_silu_fwd_dual_q(x, w1, b1, 2)
        else:
            p_data, h_f32, h_bf16 = ops_s.tn_bias_silu_fwd_dual(x, w1, b1)
            p_scale = None

        if residual is not None and (D_out % 256) == 0:
            y = ops_s.tn_bias_residual(h_f32, w2, b2, residual)
        else:
            with _cublas_tf32(True):
                y = torch.addmm(b2, h_f32, w2.t())
            if residual is not None:
                y = y + residual

        x_bf16 = x.to(torch.bfloat16)
        ctx.use_aq = use_aq
        ctx.has_residual = residual is not None
        ctx._p_scale = p_scale
        ctx._b2_stash: dict[str, Any] = {}
        p_anchor = p_data
        ctx.save_for_backward(x_bf16, w1, w2, h_bf16, p_data, p_anchor)
        return y, p_anchor

    @staticmethod
    def backward(ctx, dy, d_p_b1):
        x_bf16, w1, w2, h_bf16, p_data, p_anchor = ctx.saved_tensors
        ops_s = torch.ops.c_sm120_gemm_silu
        needs_x = ctx.needs_input_grad[0]
        needs_w1 = ctx.needs_input_grad[1]
        needs_b1 = ctx.needs_input_grad[2]
        needs_w2 = ctx.needs_input_grad[3]
        needs_b2 = ctx.needs_input_grad[4]
        needs_res = ctx.has_residual and ctx.needs_input_grad[5]

        if torch.is_grad_enabled() and dy is not None:
            dx, d_res, _dp_bf16, _dy_bf16 = _SM120SiLUMLPB1Node.apply(
                dy, x_bf16, w1, w2, p_anchor, ctx._p_scale, ctx.use_aq, ctx.has_residual, ctx._b2_stash
            )
            return (
                dx if needs_x else None,
                None,
                None,
                None,
                None,
                d_res if needs_res else None,
                None,
            )

        if dy is None and d_p_b1 is None:
            return None, None, None, None, None, None, None

        dW2 = None
        db2 = None
        if dy is not None:
            dy_c = dy.contiguous()
            if needs_w2:
                dW2 = _bf16_wgrad_or_mm(dy_c.to(torch.bfloat16), h_bf16)
            if needs_b2:
                db2 = dy_c.sum(dim=0)
            if ctx.use_aq:
                prior_scale = ctx._b2_stash.pop("d_p_b1_scale", None)
                prior_mode = 2 if (d_p_b1 is not None and prior_scale is not None) else 0
                dp_f32, dp_bf16, db1 = ops_s.nn_silu_bwd_accum_dual_q(
                    dy_c, w2, p_data, ctx._p_scale,
                    d_p_b1 if prior_mode == 2 else None, prior_scale,
                    bool(needs_b1), 2, prior_mode,
                )
            else:
                dp_f32, dp_bf16, db1 = ops_s.nn_silu_bwd_accum_dual(
                    dy_c, w2, p_data, d_p_b1, bool(needs_b1)
                )
        else:
            if ctx.use_aq:
                prior_scale = ctx._b2_stash.pop("d_p_b1_scale", None)
                if prior_scale is not None:
                    M_rows, N_cols = d_p_b1.shape
                    exp_f32 = torch.pow(2.0, prior_scale.to(torch.float32) - 127.0).unsqueeze(-1)
                    dp_f32 = (d_p_b1.to(torch.float32).view(M_rows, N_cols // 32, 32) * exp_f32).view(M_rows, N_cols)
                else:
                    dp_f32 = d_p_b1.to(torch.float32)
            else:
                dp_f32 = d_p_b1
            dp_bf16 = dp_f32.to(torch.bfloat16)
            db1 = dp_f32.sum(dim=0) if needs_b1 else None

        dx = ops_s.nn_gemm_f32(dp_f32, w1) if needs_x else None
        dW1 = _bf16_wgrad_or_mm(dp_bf16, x_bf16) if needs_w1 else None
        d_res = dy.contiguous() if (needs_res and dy is not None) else None
        return (
            dx,
            dW1,
            db1 if needs_b1 else None,
            dW2,
            db2 if needs_b2 else None,
            d_res,
            None,
        )


def sm120_silu_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    mode: str = "act_quant",
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Twice-differentiable SM120a TMA+PTX 2-layer SiLU MLP (+ optional residual).

    Computes ``(residual +) Linear(SiLU(Linear(x, w1, b1)), w2, b2)``.

    Args:
        x: Input tensor of shape ``(M, D_in)``.
        w1: First-layer weight ``(D_hid, D_in)``.
        b1: First-layer bias ``(D_hid,)``.
        w2: Second-layer weight ``(D_out, D_hid)``.
        b2: Second-layer bias ``(D_out,)``.
        mode: ``"act_quant"`` (SFP16-E8M0-G32 activation compression) or ``"standard"`` (FP32 saved activations).
        residual: Optional residual tensor of shape ``(M, D_out)`` added to output.

    SM120 Fast-Path Shapes:
        Any ``D_in % 128 == 0``, ``D_hid % 128 == 0``, ``D_out % 64 == 0`` (e.g. D=128, 256, 384, 512, 1024),
        arbitrary ``M >= 1``, CUDA FP32 contiguous 16B-aligned. All other shapes/devices/dtypes gracefully
        fall back to exact twice-differentiable PyTorch.
    """
    if mode not in _VALID_SILU_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {_VALID_SILU_MODES}")
    if x.ndim != 2:
        raise ValueError(f"sm120_silu_mlp expects 2D x (M, D_in), got shape {tuple(x.shape)}")
    M, D_in = x.shape
    if w1.ndim != 2 or w1.shape[1] != D_in:
        raise ValueError(f"w1 shape {tuple(w1.shape)} invalid for D_in={D_in}")
    D_hid = w1.shape[0]
    if b1.ndim != 1 or b1.shape[0] != D_hid:
        raise ValueError(f"b1 shape {tuple(b1.shape)} does not match D_hid={D_hid}")
    if w2.ndim != 2 or w2.shape[1] != D_hid:
        raise ValueError(f"w2 shape {tuple(w2.shape)} does not match D_hid={D_hid}")
    D_out = w2.shape[0]
    if b2.ndim != 1 or b2.shape[0] != D_out:
        raise ValueError(f"b2 shape {tuple(b2.shape)} does not match D_out={D_out}")
    if residual is not None and residual.shape != (M, D_out):
        raise ValueError(f"residual shape {tuple(residual.shape)} does not match (M, D_out)=({M}, {D_out})")

    if M == 0:
        record_sdk_fallback("sm120_silu_mlp", "empty_batch")
        return _silu_mlp_ref(x, w1, b1, w2, b2, residual)

    tensors = (x, w1, b1, w2, b2) + ((residual,) if residual is not None else ())
    ok, reason = _check_cuda_sm120_tensors(tensors, dtype=torch.float32)
    if not ok:
        record_sdk_fallback("sm120_silu_mlp", reason or "ineligible")
        return _silu_mlp_ref(x, w1, b1, w2, b2, residual)

    if (D_in % 128) != 0 or (D_hid % 128) != 0 or (D_out % 64) != 0:
        record_sdk_fallback("sm120_silu_mlp", f"unsupported_shape_{D_in}x{D_hid}x{D_out}")
        return _silu_mlp_ref(x, w1, b1, w2, b2, residual)

    if not (extension_ready("silu") and extension_ready("wgrad")):
        record_sdk_fallback("sm120_silu_mlp", "missing_binaries")
        return _silu_mlp_ref(x, w1, b1, w2, b2, residual)

    ensure_repo_on_syspath()
    from kernels.c_sm120_gemm_silu import load_c_sm120_gemm_silu_library, record_hit as silu_hit
    from kernels.c_sm120_gemm_wgrad import load_sm120_wgrad_library

    load_c_sm120_gemm_silu_library()
    load_sm120_wgrad_library()
    record_sdk_hit("sm120_silu_mlp")
    silu_hit("rev_fwd")
    y, _ = _SM120SiLUMLPFwdNode.apply(x, w1, b1, w2, b2, residual, mode == "act_quant")
    return y


def sm120_rev_silu_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    eps: float = 1e-5,
    mode: str = "act_quant",
) -> torch.Tensor:
    """Twice-differentiable SM120a Fused LayerNorm + SiLU MLP + Residual (Rev-MLP variant).

    Computes ``residual + Linear(SiLU(Linear(LayerNorm(x, ln_w, ln_b, eps), w1, b1)), w2, b2)``.

    SM120 Fast-Path Shape: ``D_in=512, D_hid=512, D_out=256``, CUDA FP32 contiguous 16B-aligned.
    All other shapes/devices gracefully fall back to exact twice-differentiable PyTorch.
    """
    if mode not in _VALID_SILU_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {_VALID_SILU_MODES}")
    if x.ndim != 2:
        raise ValueError(f"sm120_rev_silu_mlp expects 2D x (M, D_in), got {tuple(x.shape)}")
    M, D_in = x.shape
    if ln_w.shape != (D_in,) or ln_b.shape != (D_in,):
        raise ValueError(f"ln_w/ln_b must have shape ({D_in},)")
    if w1.ndim != 2 or w1.shape[1] != D_in:
        raise ValueError(f"w1 shape {tuple(w1.shape)} invalid for D_in={D_in}")
    D_hid = w1.shape[0]
    if b1.shape != (D_hid,):
        raise ValueError(f"b1 shape {tuple(b1.shape)} invalid for D_hid={D_hid}")
    if w2.ndim != 2 or w2.shape[1] != D_hid:
        raise ValueError(f"w2 shape {tuple(w2.shape)} invalid for D_hid={D_hid}")
    D_out = w2.shape[0]
    if b2.shape != (D_out,) or residual.shape != (M, D_out):
        raise ValueError(f"b2/residual shape mismatch for (M={M}, D_out={D_out})")

    if M == 0:
        record_sdk_fallback("sm120_rev_silu_mlp", "empty_batch")
        return _rev_silu_mlp_ref(x, residual, ln_w, ln_b, w1, b1, w2, b2, eps)

    ok, reason = _check_cuda_sm120_tensors(
        (x, residual, ln_w, ln_b, w1, b1, w2, b2), dtype=torch.float32
    )
    if not ok:
        record_sdk_fallback("sm120_rev_silu_mlp", reason or "ineligible")
        return _rev_silu_mlp_ref(x, residual, ln_w, ln_b, w1, b1, w2, b2, eps)

    if not (D_in == 512 and D_hid == 512 and D_out == 256):
        record_sdk_fallback("sm120_rev_silu_mlp", f"unsupported_shape_{D_in}x{D_hid}x{D_out}")
        return _rev_silu_mlp_ref(x, residual, ln_w, ln_b, w1, b1, w2, b2, eps)

    if not (extension_ready("c_rev_fusion") and extension_ready("c_b2_precise") and extension_ready("silu") and extension_ready("swiglu")):
        record_sdk_fallback("sm120_rev_silu_mlp", "missing_binaries")
        return _rev_silu_mlp_ref(x, residual, ln_w, ln_b, w1, b1, w2, b2, eps)

    ensure_repo_on_syspath()
    from kernels.c_rev_fusion import rev_fusion_c_b2_tf32dg_bf16wg

    aq_arg = "sfp16_all" if mode == "act_quant" else "none"
    record_sdk_hit("sm120_rev_silu_mlp")
    with _scoped_silu_enabled(True), _scoped_act_quant(aq_arg):
        return rev_fusion_c_b2_tf32dg_bf16wg(
            x, residual, ln_w, ln_b, w1, b1, w2, b2,
            eps=float(eps), tf32_fwd_b1=True,
        )


# ---------------------------------------------------------------------------
# 3. sm120_local_attention
# ---------------------------------------------------------------------------
def resolve_sm_sched_mode(dim: int, sm_sched: str) -> str:
    """Resolve `sm_sched="auto"` per SM120 multi-size scaling law.

    - D <= 256: `green_ctx` (isolates small-M attention from leaf wgrad interference).
    - D >= 512: `stream` (wgrad FLOPs grow as O(D^2 M), so 46-SM pinning regresses while priority
      streams still gain 1.10x-1.13x).
    """
    if sm_sched not in _VALID_SM_SCHED:
        raise ValueError(f"Invalid sm_sched={sm_sched!r}; expected one of {_VALID_SM_SCHED}")
    if sm_sched == "auto":
        return "green_ctx" if dim <= 256 else "stream"
    return sm_sched


def _extract_csr_meta(csr_meta: Any) -> dict[str, Any]:
    if isinstance(csr_meta, dict):
        out = dict(csr_meta)
    else:
        keys = (
            "row_ptr", "csr_edges", "center_order", "quad_ptr",
            "n_nodes", "n_edges", "n_gt128", "n_gt64", "n_gt32",
            "max_len", "max_len_gt64", "quad_total",
        )
        out = {k: getattr(csr_meta, k) for k in keys if hasattr(csr_meta, k)}
    if "row_ptr" not in out or "csr_edges" not in out:
        raise ValueError("csr_meta must provide at least row_ptr and csr_edges (e.g. from build_csr_meta).")
    out.setdefault("n_nodes", int(out["row_ptr"].numel()) - 1)
    out.setdefault("n_edges", int(out["csr_edges"].numel()))
    return out


def _local_attention_ref(
    qkv: torch.Tensor,
    log_cutoff: torch.Tensor,
    meta: dict[str, Any],
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Exact twice-differentiable pure PyTorch CSR LocalAttention reference."""
    T = qkv.size(0)
    D_model = num_heads * head_dim
    n_nodes = int(meta["n_nodes"])
    if T == 0 or n_nodes == 0:
        return qkv.new_zeros((T, D_model))

    scale = 1.0 / math.sqrt(head_dim)
    rp_cpu = meta["row_ptr"].detach().cpu().tolist()
    ce_cpu = meta["csr_edges"].detach().cpu().tolist()
    q_all = qkv[:, :D_model].view(T, num_heads, head_dim)
    k_all = qkv[:, D_model : 2 * D_model].view(T, num_heads, head_dim)
    v_all = qkv[:, 2 * D_model :].view(T, num_heads, head_dim)

    out_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for c in range(n_nodes):
        s, e = int(rp_cpu[c]), int(rp_cpu[c + 1])
        edges_c = ce_cpu[s:e]
        toks = [c] + [n_nodes + ei for ei in edges_c]
        L = len(toks)
        idx = torch.tensor(toks, dtype=torch.long, device=qkv.device)
        q = q_all[idx].transpose(0, 1)  # [H, L, d]
        k = k_all[idx].transpose(0, 1)
        v = v_all[idx].transpose(0, 1)
        logits = torch.matmul(q, k.transpose(-1, -2)) * scale
        if edges_c:
            e_idx = torch.tensor(edges_c, dtype=torch.long, device=qkv.device)
            bias_zero = torch.zeros((1,), dtype=qkv.dtype, device=qkv.device)
            bias = torch.cat((bias_zero, log_cutoff[e_idx]), dim=0)
            logits = logits + bias.view(1, 1, L)
        P = torch.softmax(logits, dim=-1)
        o = torch.matmul(P, v).transpose(0, 1).reshape(L, D_model)
        out_chunks.append((idx, o))

    out = qkv.new_zeros((T, D_model))
    for idx, o in out_chunks:
        out = out.index_copy(0, idx, o)
    return out


class _SM120LocalAttnB1Node(torch.autograd.Function):
    """Differentiable B1 node for SM120a LocalAttention core (dispatches B2 to c_sm120_attn_b2)."""

    @staticmethod
    def forward(
        ctx,
        grad_out: torch.Tensor,
        qkv: torch.Tensor,
        log_cutoff: torch.Tensor,
        P: torch.Tensor,
        row_ptr: torch.Tensor,
        csr_edges: torch.Tensor,
        center_order: torch.Tensor,
        quad_ptr: torch.Tensor,
        n_nodes: int,
        n_edges: int,
        n_gt128: int,
        n_gt64: int,
        n_gt32: int,
        max_len: int,
        quad_total: int,
        prec_code: int,
    ):
        ctx.set_materialize_grads(False)
        from kernels.c_sm120_attn_fwd_b1 import SM120_ATTN_FWD_B1_COUNTS

        go_c = grad_out.contiguous()
        dqkv, d_lc, dP, dL = torch.ops.sm120_attn_fwd_b1.c_attn_b1(
            go_c, qkv, P, row_ptr, csr_edges, center_order, quad_ptr,
            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
            True, prec_code,
        )
        SM120_ATTN_FWD_B1_COUNTS["b1"] += 1
        ctx.meta_ints = (n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total)
        ctx.save_for_backward(qkv, go_c, P, dP, dL, row_ptr, csr_edges, center_order, quad_ptr)
        return dqkv, d_lc

    @staticmethod
    def backward(ctx, u_qkv, u_lc):
        qkv, go_c, P, dP, dL, row_ptr, csr_edges, center_order, quad_ptr = ctx.saved_tensors
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total = ctx.meta_ints

        if u_qkv is None and u_lc is None:
            return (None,) * 16

        u_qkv_c = u_qkv.contiguous() if u_qkv is not None else torch.zeros_like(qkv)
        u_lc_c = u_lc.contiguous() if u_lc is not None else None

        from kernels.c_bf16c_attn.attn_bf16c import load_c_bf16c_attn_library
        from kernels.c_sm120_attn_b2 import run_c_attn_b2_sm120

        load_c_bf16c_attn_library()
        grad_qkv_b2, grad_lc_b2, grad_go_b2 = run_c_attn_b2_sm120(
            qkv, go_c, P, dP, dL, u_qkv_c, u_lc_c,
            row_ptr, csr_edges, center_order, quad_ptr,
            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
            False, 3, False,
        )
        return (
            grad_go_b2 if ctx.needs_input_grad[0] else None,
            grad_qkv_b2 if ctx.needs_input_grad[1] else None,
            grad_lc_b2 if ctx.needs_input_grad[2] else None,
            None, None, None, None, None,
            None, None, None, None, None, None, None, None,
        )


class _SM120LocalAttnFwdNode(torch.autograd.Function):
    """Twice-differentiable SM120a LocalAttention core (1D-TMA Fwd/B1 + Mean-KV B2)."""

    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        log_cutoff: torch.Tensor,
        row_ptr: torch.Tensor,
        csr_edges: torch.Tensor,
        center_order: torch.Tensor,
        quad_ptr: torch.Tensor,
        n_nodes: int,
        n_edges: int,
        n_gt128: int,
        n_gt64: int,
        n_gt32: int,
        max_len: int,
        max_len_gt64: int,
        quad_total: int,
        prec_code: int,
    ):
        ctx.set_materialize_grads(False)
        from kernels.c_sm120_attn_fwd_b1 import SM120_ATTN_FWD_B1_COUNTS

        out, P = torch.ops.sm120_attn_fwd_b1.c_attn_fwd(
            qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr,
            n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64, quad_total, prec_code,
        )
        SM120_ATTN_FWD_B1_COUNTS["fwd"] += 1
        ctx.meta_ints = (n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, prec_code)
        ctx.save_for_backward(qkv, log_cutoff, P, row_ptr, csr_edges, center_order, quad_ptr)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 15
        qkv, log_cutoff, P, row_ptr, csr_edges, center_order, quad_ptr = ctx.saved_tensors
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, prec_code = ctx.meta_ints

        if torch.is_grad_enabled():
            dqkv, d_lc = _SM120LocalAttnB1Node.apply(
                grad_out, qkv, log_cutoff, P,
                row_ptr, csr_edges, center_order, quad_ptr,
                n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, prec_code,
            )
        else:
            from kernels.c_sm120_attn_fwd_b1 import SM120_ATTN_FWD_B1_COUNTS

            dqkv, d_lc, _, _ = torch.ops.sm120_attn_fwd_b1.c_attn_b1(
                grad_out.contiguous(), qkv, P,
                row_ptr, csr_edges, center_order, quad_ptr,
                n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                False, prec_code,
            )
            SM120_ATTN_FWD_B1_COUNTS["b1"] += 1

        return (
            dqkv if ctx.needs_input_grad[0] else None,
            d_lc if ctx.needs_input_grad[1] else None,
            None, None, None, None,
            None, None, None, None, None, None, None, None, None,
        )


def sm120_local_attention(
    qkv: torch.Tensor,
    log_cutoff: torch.Tensor,
    csr_meta: Any,
    *,
    prec_mode: str = "3xtf32",
    sm_sched: str = "green_ctx",
    num_heads: int = 8,
    head_dim: int = 32,
) -> torch.Tensor:
    """Twice-differentiable SM120a CSR LocalAttention core (Fwd + B1 + Mean-KV B2).

    Args:
        qkv: Packed query/key/value tensor of shape ``(N + E, 3 * H * d)``.
        log_cutoff: Per-edge attention logit bias of shape ``(E,)``.
        csr_meta: CSR graph metadata (from ``e113_sm120.build_csr_meta`` or a matching dict).
        prec_mode: ``"3xtf32"`` (default, ~1e-6 FP32 accuracy at 0ms overhead) or ``"1xtf32"``.
        sm_sched: SM scheduling hint ``"auto"`` | ``"green_ctx"`` | ``"stream"`` | ``"none"``.
            When ``"auto"``, selects ``"green_ctx"`` for ``D <= 256`` and ``"stream"`` for ``D >= 512``.
        num_heads: Number of attention heads (SM120 fast path requires ``8``).
        head_dim: Per-head dimension (SM120 fast path requires ``32``, i.e. ``D = 256``).

    Returns:
        Context tensor of shape ``(N + E, H * d)`` supporting both 1st- and 2nd-order autograd.

    Safety Guards (Hot QA Guards):
        1. Strictly enforces ``D == 256``, ``num_heads == 8``, ``head_dim == 32``, FP32, contiguous,
           and 16-byte pointer alignment in Python BEFORE invoking ``sm120_attn_fwd_b1`` or ``c_sm120_attn_b2``.
        2. Never destroys or re-creates GreenCtx handles dynamically (preventing CUDACachingAllocator SIGABRT).
        3. Any ineligible input gracefully falls back to exact PyTorch CSR attention and logs telemetry.
    """
    if prec_mode not in _VALID_ATTN_PREC:
        raise ValueError(f"Invalid prec_mode={prec_mode!r}; expected one of {_VALID_ATTN_PREC}")
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError(f"num_heads ({num_heads}) and head_dim ({head_dim}) must be positive")
    D_model = num_heads * head_dim
    eff_sched = resolve_sm_sched_mode(D_model, sm_sched)

    if qkv.ndim != 2 or qkv.shape[1] != 3 * D_model:
        raise ValueError(
            f"qkv shape {tuple(qkv.shape)} does not match (T, 3 * num_heads * head_dim) = (T, {3 * D_model})"
        )
    meta = _extract_csr_meta(csr_meta)
    n_nodes = int(meta["n_nodes"])
    n_edges = int(meta["n_edges"])
    if qkv.shape[0] != n_nodes + n_edges:
        raise ValueError(f"qkv rows ({qkv.shape[0]}) != n_nodes + n_edges ({n_nodes + n_edges})")
    if log_cutoff.ndim != 1 or log_cutoff.shape[0] != n_edges:
        raise ValueError(f"log_cutoff shape {tuple(log_cutoff.shape)} != (n_edges={n_edges},)")

    if n_nodes == 0:
        record_sdk_fallback("sm120_local_attention", "empty_graph")
        return _local_attention_ref(qkv, log_cutoff, meta, num_heads, head_dim)

    # Strict Python pre-dispatch QA guards (prevent silent corruption in C++ extensions!)
    if num_heads != 8 or head_dim != 32 or D_model != 256:
        record_sdk_fallback("sm120_local_attention", f"unsupported_head_cfg_H{num_heads}_d{head_dim}")
        return _local_attention_ref(qkv, log_cutoff, meta, num_heads, head_dim)

    ok, reason = _check_cuda_sm120_tensors((qkv, log_cutoff), dtype=torch.float32, require_aligned16=True)
    if not ok:
        record_sdk_fallback("sm120_local_attention", reason or "ineligible")
        return _local_attention_ref(qkv, log_cutoff, meta, num_heads, head_dim)

    required_meta_keys = (
        "center_order", "quad_ptr", "n_gt128", "n_gt64", "n_gt32",
        "max_len", "max_len_gt64", "quad_total",
    )
    if not all(k in meta for k in required_meta_keys):
        record_sdk_fallback("sm120_local_attention", "incomplete_csr_meta")
        return _local_attention_ref(qkv, log_cutoff, meta, num_heads, head_dim)

    idx_tensors = (meta["row_ptr"], meta["csr_edges"], meta["center_order"], meta["quad_ptr"])
    for it in idx_tensors:
        if (not it.is_cuda) or it.device != qkv.device or it.dtype != torch.int32 or (not it.is_contiguous()):
            record_sdk_fallback("sm120_local_attention", "invalid_csr_meta_tensors")
            return _local_attention_ref(qkv, log_cutoff, meta, num_heads, head_dim)

    if not (extension_ready("attn_fwd_b1") and extension_ready("attn_b2") and extension_ready("c_bf16c_attn")):
        record_sdk_fallback("sm120_local_attention", "missing_binaries")
        return _local_attention_ref(qkv, log_cutoff, meta, num_heads, head_dim)

    ensure_repo_on_syspath()
    from kernels.c_sm120_attn_fwd_b1 import load_sm120_attn_fwd_b1_library
    from kernels.c_sm120_attn_b2 import load_c_sm120_attn_b2_library

    load_sm120_attn_fwd_b1_library()
    load_c_sm120_attn_b2_library()
    prec_code = 1 if prec_mode == "3xtf32" else 0
    record_sdk_hit("sm120_local_attention")

    if extension_ready("sm_sched"):
        prev_sched = _safe_select_sm_sched_mode(eff_sched)
        try:
            return _SM120LocalAttnFwdNode.apply(
                qkv, log_cutoff,
                meta["row_ptr"], meta["csr_edges"], meta["center_order"], meta["quad_ptr"],
                n_nodes, n_edges,
                int(meta["n_gt128"]), int(meta["n_gt64"]), int(meta["n_gt32"]),
                int(meta["max_len"]), int(meta["max_len_gt64"]), int(meta["quad_total"]),
                prec_code,
            )
        finally:
            _safe_select_sm_sched_mode(prev_sched)

    return _SM120LocalAttnFwdNode.apply(
        qkv, log_cutoff,
        meta["row_ptr"], meta["csr_edges"], meta["center_order"], meta["quad_ptr"],
        n_nodes, n_edges,
        int(meta["n_gt128"]), int(meta["n_gt64"]), int(meta["n_gt32"]),
        int(meta["max_len"]), int(meta["max_len_gt64"]), int(meta["quad_total"]),
        prec_code,
    )


# ---------------------------------------------------------------------------
# 4. sm120_wgrad & sm120_dual_wgrad
# ---------------------------------------------------------------------------
def _wgrad_ref(
    grad_out: torch.Tensor,
    inp: torch.Tensor,
    accumulate_to: torch.Tensor | None,
) -> torch.Tensor:
    k, m = grad_out.shape
    n = inp.shape[1]
    if k == 0 or m == 0 or n == 0:
        if accumulate_to is not None:
            return accumulate_to
        return torch.zeros((m, n), dtype=torch.float32, device=grad_out.device)
    res = torch.mm(grad_out.t().float(), inp.float())
    if accumulate_to is not None:
        return accumulate_to + res if accumulate_to.requires_grad else accumulate_to.add_(res)
    return res


def sm120_wgrad(
    grad_out: torch.Tensor,
    inp: torch.Tensor,
    *,
    accumulate_to: torch.Tensor | None = None,
    sm_limit: int = 0,
) -> torch.Tensor:
    """SM120a Full-TMA Persistent Stream-K BF16->FP32 leaf weight gradient GEMM.

    Computes ``C = (accumulate_to +) grad_out.T @ inp`` where ``grad_out: (K, M)`` and
    ``inp: (K, N)`` produce ``C: (M, N)`` in FP32.

    SM120 Fast-Path Requirements:
        CUDA SM >= 12.0, BF16 inputs, contiguous, 16B-aligned, ``K > 0``, ``M % 64 == 0``, ``N % 64 == 0``,
        and (if provided) ``accumulate_to`` is FP32 CUDA contiguous 16B-aligned ``(M, N)``.
    """
    if grad_out.ndim != 2 or inp.ndim != 2:
        raise ValueError(f"sm120_wgrad expects 2D tensors, got {tuple(grad_out.shape)} and {tuple(inp.shape)}")
    if grad_out.shape[0] != inp.shape[0]:
        raise ValueError(f"K dimension mismatch: grad_out {tuple(grad_out.shape)} vs inp {tuple(inp.shape)}")
    K, M = grad_out.shape
    N = inp.shape[1]
    if accumulate_to is not None and accumulate_to.shape != (M, N):
        raise ValueError(f"accumulate_to shape {tuple(accumulate_to.shape)} != (M, N)=({M}, {N})")

    if K == 0 or M == 0 or N == 0:
        record_sdk_fallback("sm120_wgrad", "empty_dim")
        return _wgrad_ref(grad_out, inp, accumulate_to)

    ok, reason = _check_cuda_sm120_tensors((grad_out, inp), dtype=torch.bfloat16)
    if not ok:
        record_sdk_fallback("sm120_wgrad", reason or "ineligible")
        return _wgrad_ref(grad_out, inp, accumulate_to)

    if (M % 64) != 0 or (N % 64) != 0:
        record_sdk_fallback("sm120_wgrad", f"unaligned_shape_{M}x{N}")
        return _wgrad_ref(grad_out, inp, accumulate_to)

    if accumulate_to is not None:
        acc_ok, acc_reason = _check_cuda_sm120_tensors((accumulate_to,), dtype=torch.float32)
        if not acc_ok or accumulate_to.device != grad_out.device:
            tag = acc_reason or "device"
            record_sdk_fallback("sm120_wgrad", f"accum_{tag}")
            return _wgrad_ref(grad_out, inp, accumulate_to)

    if not extension_ready("wgrad"):
        record_sdk_fallback("sm120_wgrad", "missing_binaries")
        return _wgrad_ref(grad_out, inp, accumulate_to)

    ensure_repo_on_syspath()
    from kernels.c_sm120_gemm_wgrad import sm120_bf16_wgrad_f32

    record_sdk_hit("sm120_wgrad")
    return sm120_bf16_wgrad_f32(
        grad_out,
        inp,
        out=accumulate_to,
        beta_one=(accumulate_to is not None),
        sm_limit=int(sm_limit) if sm_limit and sm_limit > 0 else None,
    )


def sm120_dual_wgrad(
    grad_out1: torch.Tensor,
    inp1: torch.Tensor,
    grad_out2: torch.Tensor,
    inp2: torch.Tensor,
    *,
    accumulate_to: torch.Tensor | None = None,
    sm_limit: int = 0,
) -> torch.Tensor:
    """SM120a Dual-Pair Fused Stream-K BF16->FP32 Wgrad: ``(accumulate_to +) g1.T@x1 + g2.T@x2``.

    Fuses B1 + Fwd leaf wgrad pairs into a single persistent CTA launch with zero extra HBM round-trip.
    """
    for name, g, x in (("pair1", grad_out1, inp1), ("pair2", grad_out2, inp2)):
        if g.ndim != 2 or x.ndim != 2 or g.shape[0] != x.shape[0]:
            raise ValueError(f"sm120_dual_wgrad invalid {name} shapes {tuple(g.shape)}, {tuple(x.shape)}")
    K1, M = grad_out1.shape
    N = inp1.shape[1]
    K2, M2 = grad_out2.shape
    N2 = inp2.shape[1]
    if M != M2 or N != N2:
        raise ValueError(f"Output shape mismatch between pair1 ({M},{N}) and pair2 ({M2},{N2})")
    if accumulate_to is not None and accumulate_to.shape != (M, N):
        raise ValueError(f"accumulate_to shape {tuple(accumulate_to.shape)} != ({M}, {N})")

    def _ref() -> torch.Tensor:
        out = _wgrad_ref(grad_out1, inp1, accumulate_to)
        return _wgrad_ref(grad_out2, inp2, out)

    if K1 == 0 or K2 == 0 or M == 0 or N == 0:
        record_sdk_fallback("sm120_dual_wgrad", "empty_dim")
        return _ref()

    ok, reason = _check_cuda_sm120_tensors((grad_out1, inp1, grad_out2, inp2), dtype=torch.bfloat16)
    if not ok:
        record_sdk_fallback("sm120_dual_wgrad", reason or "ineligible")
        return _ref()

    if (M % 64) != 0 or (N % 64) != 0:
        record_sdk_fallback("sm120_dual_wgrad", f"unaligned_shape_{M}x{N}")
        return _ref()

    if accumulate_to is not None:
        acc_ok, acc_reason = _check_cuda_sm120_tensors((accumulate_to,), dtype=torch.float32)
        if not acc_ok or accumulate_to.device != grad_out1.device:
            tag = acc_reason or "device"
            record_sdk_fallback("sm120_dual_wgrad", f"accum_{tag}")
            return _ref()

    if not extension_ready("wgrad"):
        record_sdk_fallback("sm120_dual_wgrad", "missing_binaries")
        return _ref()

    ensure_repo_on_syspath()
    from kernels.c_sm120_gemm_wgrad import sm120_bf16_wgrad_dual_f32

    record_sdk_hit("sm120_dual_wgrad")
    if sm_limit and sm_limit > 0:
        from kernels.c_sm120_gemm_wgrad import load_sm120_wgrad_library
        from kernels.c_sm120_gemm_wgrad.wgrad_ops import SM120_WGRAD_COUNTS, _select_capped_cfg

        load_sm120_wgrad_library()
        SM120_WGRAD_COUNTS["dual"] += 1
        cfg, grid_ctas, use_atom, coop = _select_capped_cfg(M, N, K1 + K2, int(sm_limit), accumulate_to is not None)
        return torch.ops.c_sm120_gemm_wgrad.wgrad_dual_sk(
            grad_out1, inp1, grad_out2, inp2,
            accumulate_to, 1 if accumulate_to is not None else 0,
            cfg, grid_ctas, use_atom, coop,
        )
    return sm120_bf16_wgrad_dual_f32(
        grad_out1, inp1, grad_out2, inp2,
        out=accumulate_to,
        beta_one=(accumulate_to is not None),
    )


# ---------------------------------------------------------------------------
# 5. sm120_rmsnorm_residual
# ---------------------------------------------------------------------------
def _rmsnorm_residual_ref(
    x: torch.Tensor,
    gamma: torch.Tensor,
    residual: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x + residual if residual is not None else x
    rstd = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + eps)
    z = (h * rstd) * gamma
    return z, h


def sm120_rmsnorm_residual(
    x: torch.Tensor,
    gamma: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    eps: float = 1e-5,
    save_xbar: bool = True,
    quantize_u_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Twice-differentiable SM120a Projection-Residual RMSNorm returning ``(normed, x_skip)``.

    When ``residual`` is None (pre-norm fork):
        ``h = x``; returns ``(RMSNorm(h, gamma, eps), h)`` fused through SM120a Projection-Residual
        B1/B2 kernels so downstream ``y = x_skip + sublayer(normed)`` fuses both residual & norm B2.
    When ``residual`` is provided (fused Add+RMSNorm):
        ``h = x + residual``; returns ``(RMSNorm(h, gamma, eps), h)``.

    SM120 Fast-Path Shape: ``D == 256``, CUDA FP32 contiguous 16B-aligned, ``M >= 1``.
    """
    if x.ndim != 2:
        raise ValueError(f"sm120_rmsnorm_residual expects 2D x (M, D), got shape {tuple(x.shape)}")
    M, D = x.shape
    if gamma.ndim != 1 or gamma.shape[0] != D:
        raise ValueError(f"gamma shape {tuple(gamma.shape)} does not match D={D}")
    if residual is not None and residual.shape != (M, D):
        raise ValueError(f"residual shape {tuple(residual.shape)} does not match (M, D)=({M}, {D})")

    if M == 0:
        record_sdk_fallback("sm120_rmsnorm_residual", "empty_batch")
        return _rmsnorm_residual_ref(x, gamma, residual, eps)

    tensors = (x, gamma) + ((residual,) if residual is not None else ())
    ok, reason = _check_cuda_sm120_tensors(tensors, dtype=torch.float32)
    if not ok:
        record_sdk_fallback("sm120_rmsnorm_residual", reason or "ineligible")
        return _rmsnorm_residual_ref(x, gamma, residual, eps)

    if D != 256:
        record_sdk_fallback("sm120_rmsnorm_residual", f"unsupported_dim_{D}")
        return _rmsnorm_residual_ref(x, gamma, residual, eps)

    if not extension_ready("c_rmsnorm_proj"):
        record_sdk_fallback("sm120_rmsnorm_residual", "missing_binaries")
        return _rmsnorm_residual_ref(x, gamma, residual, eps)

    ensure_repo_on_syspath()
    from kernels.c_rmsnorm_proj.rmsnorm_proj_ops import load_rmsnorm_proj_library, rms_res_proj

    load_rmsnorm_proj_library()
    h = x + residual if residual is not None else x
    record_sdk_hit("sm120_rmsnorm_residual")
    return rms_res_proj(
        h,
        gamma,
        eps=float(eps),
        save_xbar=bool(save_xbar),
        quantize_u_bf16=bool(quantize_u_bf16),
    )


def build_csr_meta(endpoint: torch.Tensor, n_nodes: int, log_cutoff: torch.Tensor):
    """Build real CSR metadata for `sm120_local_attention` from graph edge endpoints, node count & log_cutoff."""
    ensure_repo_on_syspath()
    from mixprec.csr_runtime import build_csr_meta as _build

    return _build(endpoint, int(n_nodes), log_cutoff)
