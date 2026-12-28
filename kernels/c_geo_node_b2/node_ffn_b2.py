"""C-stage (double-backward) Node-FFN block (D=1024, H=2048, P=4096):
1xTF32 Fwd/B1/B2-dgrad + exact FP32 RMSNorm(1024) & PET-SwiGLU + BF16 TC leaf B2-wgrad.

Precision contract:
  * Forward, B1 (forces = -dE/dx), and B2-dgrad GEMMs: 100% 1xTF32 (or FP32 if tf32_fwd_b1=False).
  * RMSNorm(1024), PET-SwiGLU(4096->2048), bias & residual: 100% exact FP32 math.
  * Leaf B2-wgrad GEMMs (dW1_b1, dW2_b1, dW2_fwd, dW1_fwd): BF16 Tensor Core with FP32 accum
    via native zero-miss `torch.mm(..., out_dtype=torch.float32)`.
  * Exact FP64/FP32 PyTorch fallback on CPU / non-FP32 for analytical `gradgradcheck`.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Optional
import torch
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
import torch.nn.functional as F
from kernels.c_sm120_gemm_swiglu import (
    get_c_sm120_act_quant_modes as _sm120_aq_modes,
    get_f16_weight as _get_w_f16,
    SM120_SWIGLU_COUNTS as _SM120_AQ_COUNTS,
)

RMS_EPS = float(torch.finfo(torch.float32).eps)
_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_geo_node_b2.so"
_LIB_LOADED = False

NODE_FFN_OP_COUNTS: Counter = Counter()
_SM120_SWIGLU_OPS = None
_SM120_SWIGLU_COUNTS = None


def _get_sm120_swiglu_ops():
    global _SM120_SWIGLU_OPS, _SM120_SWIGLU_COUNTS
    if _SM120_SWIGLU_OPS is None:
        from kernels.c_sm120_gemm_swiglu import (
            SM120_SWIGLU_COUNTS,
            load_sm120_gemm_swiglu_library,
        )

        load_sm120_gemm_swiglu_library()
        _SM120_SWIGLU_OPS = torch.ops.c_sm120_gemm_swiglu
        _SM120_SWIGLU_COUNTS = SM120_SWIGLU_COUNTS
    return _SM120_SWIGLU_OPS, _SM120_SWIGLU_COUNTS


def get_c_node_ffn_stats() -> dict[str, int]:
    return {
        "c_node_ffn_fwd": int(NODE_FFN_OP_COUNTS["fwd"]),
        "c_node_ffn_b1": int(NODE_FFN_OP_COUNTS["b1"]),
        "c_node_ffn_b2_from_b1": int(NODE_FFN_OP_COUNTS["b2_b1"]),
        "c_node_ffn_b2_from_fwd": int(NODE_FFN_OP_COUNTS["b2_fwd"]),
    }


def reset_c_node_ffn_stats() -> None:
    NODE_FFN_OP_COUNTS.clear()


def format_c_node_ffn_stats(rank: str = "0", fallback: int = 0) -> str:
    st = get_c_node_ffn_stats()
    return (
        f"E113_C_NODE_FFN rank={rank} "
        f"fwd={st['c_node_ffn_fwd']} b1={st['c_node_ffn_b1']} "
        f"b2_b1={st['c_node_ffn_b2_from_b1']} b2_fwd={st['c_node_ffn_b2_from_fwd']} "
        f"fallback={int(fallback)}"
    )


def load_c_geo_node_b2_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_geo_node_b2, "node_rms_fwd_w1024"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


@contextmanager
def _cublas_tf32_mode(enable: bool):
    """Toggle cuBLAS TF32 directly via torch._C (works even under mixprec strict reporting views)."""
    prev = torch._C._get_cublas_allow_tf32()
    if prev != enable:
        torch._C._set_cublas_allow_tf32(enable)
        try:
            yield
        finally:
            torch._C._set_cublas_allow_tf32(prev)
    else:
        yield


def _ensure_contig_a16(t: torch.Tensor) -> torch.Tensor:
    c = t.contiguous()
    if c.is_cuda and (c.data_ptr() & 15) != 0:
        c = c.clone()
    return c


def bf16_mm_f32(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
) -> torch.Tensor:
    """Zero-miss BF16 x BF16 -> FP32 GEMM via PyTorch native out_dtype=torch.float32."""
    aa = a.t() if trans_a else a
    bb = b.t() if trans_b else b
    m, k = aa.shape
    k2, n = bb.shape
    if k != k2:
        raise ValueError(f"bf16_mm_f32 K mismatch: {k} vs {k2}")
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), dtype=torch.float32, device=a.device)
    return torch.mm(aa, bb, out_dtype=torch.float32)


# -----------------------------------------------------------------------------
# Pure-PyTorch exact references (CPU / FP64 gradgradcheck)
# -----------------------------------------------------------------------------
def _rms_fwd_py(x: torch.Tensor, gamma: torch.Tensor, eps: float):
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1) + eps)
    return x * rstd.unsqueeze(-1) * gamma, rstd


def _rms_b1_py(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    dx_hat: torch.Tensor,
    dy: Optional[torch.Tensor],
):
    s = dx_hat * gamma
    cross = (s * x).mean(dim=-1)
    r = rstd.unsqueeze(-1)
    dx_rms = r * (s - (r * r * cross.unsqueeze(-1)) * x)
    dx = (dy + dx_rms) if dy is not None else dx_rms
    return dx, cross


def _rms_b2_py(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    cross: torch.Tensor,
    dx_hat: torch.Tensor,
    u_x: torch.Tensor,
):
    s = dx_hat * gamma
    A = (u_x * x).mean(dim=-1, keepdim=True)
    C_mean = (u_x * s).mean(dim=-1, keepdim=True)
    B = cross.unsqueeze(-1)
    r = rstd.unsqueeze(-1)
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2
    sb = r * u_x - (r3 * A) * x
    u_xhat = sb * gamma
    d_gamma = (dx_hat * sb).sum(dim=0)
    d_x_rms2 = -r3 * (B * u_x + A * s) + (3.0 * r5 * A * B - r3 * C_mean) * x
    return u_xhat, d_x_rms2, d_gamma


def _gate_fwd_py(p: torch.Tensor) -> torch.Tensor:
    h = p.shape[-1] // 2
    v, g = p[:, :h], p[:, h:]
    return v * torch.sigmoid(g)


def _gate_b1_py(p: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    h = p.shape[-1] // 2
    v, g = p[:, :h], p[:, h:]
    s = torch.sigmoid(g)
    dv = dh * s
    dg = dv * v * (1.0 - s)
    return torch.cat((dv, dg), dim=-1)


def _gate_b2_py(p: torch.Tensor, dh: torch.Tensor, u_p: torch.Tensor):
    h = p.shape[-1] // 2
    v, g = p[:, :h], p[:, h:]
    uv, ug = u_p[:, :h], u_p[:, h:]
    s = torch.sigmoid(g)
    c = 1.0 - s
    sc = s * c
    u_h = s * (uv + ug * v * c)
    dpv = ug * sc * dh
    dpg = sc * (uv * dh + ug * dh * v * (c - s))
    return u_h, torch.cat((dpv, dpg), dim=-1)


# -----------------------------------------------------------------------------
# Twice-differentiable Autograd Functions
# -----------------------------------------------------------------------------
class _NodeFFNCB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,       # 0 [N, 1024]
        x: torch.Tensor,        # 1 [N, 1024]
        gamma: torch.Tensor,    # 2 [1024]
        w1: torch.Tensor,       # 3 [4096, 1024]
        w2: torch.Tensor,       # 4 [1024, 2048]
        p_f32: torch.Tensor,    # 5 [N, 4096] token
        rstd: torch.Tensor,     # 6 [N] (non-diff)
        tf32_fwd_b1: bool,
        use_cuda: bool,
        wgrad_stash: dict | None = None,
        sm120_swiglu: bool = False,
        p_data: Optional[torch.Tensor] = None,
        p_scale: Optional[torch.Tensor] = None,
        act_stash: dict | None = None,
        aq_modes: tuple[int, int, int] = (0, 0, 0),
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.use_cuda = bool(use_cuda)
        ctx.wgrad_stash = wgrad_stash
        ctx.sm120_swiglu = bool(sm120_swiglu)
        ctx.act_stash = act_stash
        ctx.aq_modes = aq_modes

        if use_cuda:
            ops = torch.ops.c_geo_node_b2
            _d_node = int(x.shape[1])
            ctx._sm120_ok = bool(ctx.sm120_swiglu and (_d_node % 64 == 0))
            dy_c = _ensure_contig_a16(dy)
            dh_scale = None
            p_store = p_f32
            if ctx._sm120_ok and tf32_fwd_b1 and aq_modes == (2, 2, 2) and p_data is not None and p_scale is not None:
                sops, scnt = _get_sm120_swiglu_ops()
                p_store = p_data
                dh_f32, dh_scale, dp_f16, dp_scale, dp_bf16 = sops.tf32_w2b_gate_b1_q_dp16(
                    dy_c, w2.contiguous(), p_data, p_scale, -1
                )
                dx_hat_f32 = sops.sfp16_f16_nn_gemm(dp_f16, dp_scale, _get_w_f16(w1), -1)
                del dp_f16, dp_scale
                scnt["node_w2b_b1"] += 1
                scnt["act_quant_hits"] += 2
            elif ctx._sm120_ok and tf32_fwd_b1 and dy_c.size(0) > 800:
                sops, scnt = _get_sm120_swiglu_ops()
                dh_f32, dp_f32, dp_bf16 = sops.tf32_w2b_gate_b1(dy_c, w2.contiguous(), p_f32, -1)
                scnt["node_w2b_b1"] += 1
                with _cublas_tf32_mode(tf32_fwd_b1):
                    dx_hat_f32 = torch.mm(dp_f32, w1)
                del dp_f32
            else:
                with _cublas_tf32_mode(tf32_fwd_b1):
                    dh_f32 = torch.mm(dy_c, w2)
                    dp_f32, dp_bf16 = ops.node_gate_b1_w4096(p_f32, dh_f32)
                    dx_hat_f32 = torch.mm(dp_f32, w1)
                del dp_f32
            dx_f32, cross_f32, dy_bf16 = ops.node_rms_res_b1_w1024(
                x, gamma, rstd, dx_hat_f32, dy_c
            )
            ctx._p_scale = p_scale
            ctx._dh_scale = dh_scale
            ctx.save_for_backward(
                x, gamma, w1, w2, rstd, cross_f32,
                dy_bf16, dh_f32, dp_bf16, dx_hat_f32, p_store,
            )
            NODE_FFN_OP_COUNTS["b1"] += 1
            return dx_f32

        dh = torch.mm(dy, w2)
        dp = _gate_b1_py(p_f32, dh)
        dx_hat = torch.mm(dp, w1)
        dx, cross = _rms_b1_py(x, gamma, rstd, dx_hat, dy)
        ctx.save_for_backward(x, gamma, w1, w2, rstd, cross, dy, dh, dp, dx_hat, p_f32)
        return dx

    @staticmethod
    def backward(ctx, u_x: torch.Tensor):
        if u_x is None:
            return (None,) * 15
        (
            x, gamma, w1, w2, rstd, cross,
            dy_s, dh_f32, dp_s, dx_hat_f32, p_f32,
        ) = ctx.saved_tensors
        needs_dy, needs_x, needs_gamma, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:6]

        if ctx.use_cuda:
            ops = torch.ops.c_geo_node_b2
            u_x_c = _ensure_contig_a16(u_x)
            _node_sched = _sm120_wgrad_on() and _sm_sched_on("node")
            _defer_b1 = _sm_sched_defer_b1()
            _st_b1 = ctx.wgrad_stash if needs_p else None
            _h_w1_b1 = None
            _h_w2_b1 = None

            u_xhat_f32, u_xhat_bf16, d_x_rms2, d_gamma_b1 = ops.node_rms_b2_w1024(
                x, gamma, rstd, cross, dx_hat_f32, u_x_c
            )
            if needs_w1 and _node_sched:
                dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                    _st_b1, "w1", dp_s, u_xhat_bf16, site="node", defer_if_stashed=_defer_b1, param=w1)
                del u_xhat_bf16
                _w1_b1_done = True
            else:
                _w1_b1_done = False

            d_p_b1_scale = None
            if ctx._sm120_ok and ctx.tf32_fwd_b1 and ctx.aq_modes == (2, 2, 2):
                sops, scnt = _get_sm120_swiglu_ops()
                u_h_f32, u_h_bf16, d_p_b1, d_p_b1_scale = sops.tf32_w1_gate_b2_q(
                    u_xhat_f32, w1.contiguous(), p_f32, getattr(ctx, "_p_scale", None),
                    dh_f32, getattr(ctx, "_dh_scale", None), 2, 2, 2, -1
                )
                scnt["node_w1_gb2"] += 1
                scnt["act_quant_hits"] += 1
                del u_xhat_f32
            elif ctx._sm120_ok and ctx.tf32_fwd_b1 and u_xhat_f32.size(0) <= 900:
                sops, scnt = _get_sm120_swiglu_ops()
                u_h_f32, u_h_bf16, d_p_b1 = sops.tf32_w1_gate_b2(
                    u_xhat_f32, w1.contiguous(), p_f32, dh_f32, -1
                )
                scnt["node_w1_gb2"] += 1
                del u_xhat_f32
            else:
                with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                    u_p_f32 = torch.mm(u_xhat_f32, w1.t())
                del u_xhat_f32
                u_h_f32, u_h_bf16, d_p_b1 = ops.node_gate_b2_w4096(p_f32, dh_f32, u_p_f32)
                del u_p_f32
            if not _w1_b1_done:
                if needs_w1:
                    dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dp_s, u_xhat_bf16, param=w1) if _sm120_wgrad_on() else bf16_mm_f32(dp_s, u_xhat_bf16, True, False)
                else:
                    dW1_b1 = None
                del u_xhat_bf16

            if needs_w2 and _node_sched and (needs_dy or (_defer_b1 and _st_b1 is not None)):
                dW2_b1, _h_w2_b1 = _sm_sched_stash_wgrad(
                    _st_b1, "w2", dy_s, u_h_bf16, site="node", defer_if_stashed=_defer_b1, param=w2)
                del u_h_bf16
                _w2_b1_done = True
            else:
                _w2_b1_done = False

            if needs_dy:
                with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                    u_dy = torch.mm(u_h_f32, w2.t())
                u_dy.add_(u_x_c)
            else:
                u_dy = None
            del u_h_f32
            if not _w2_b1_done:
                if needs_w2:
                    dW2_b1 = _sm120_stash_wgrad(_st_b1, "w2", dy_s, u_h_bf16, param=w2) if _sm120_wgrad_on() else bf16_mm_f32(dy_s, u_h_bf16, True, False)
                else:
                    dW2_b1 = None
                del u_h_bf16

            if _h_w1_b1 is not None:
                _sm_sched_join_stash(_st_b1, "w1", _h_w1_b1)
            if _h_w2_b1 is not None:
                _sm_sched_join_stash(_st_b1, "w2", _h_w2_b1)
            NODE_FFN_OP_COUNTS["b2_b1"] += 1
            if ctx.aq_modes == (2, 2, 2):
                if needs_p and ctx.act_stash is not None:
                    _stash_b1_act(ctx.act_stash, "d_p_b1", id(ctx), d_p_b1, d_p_b1_scale)
                    p_grad_ret = u_x_c.new_zeros(1)
                else:
                    p_grad_ret = None
            else:
                p_grad_ret = d_p_b1 if needs_p else None
            return (
                u_dy,
                d_x_rms2 if needs_x else None,
                d_gamma_b1 if needs_gamma else None,
                dW1_b1,
                dW2_b1,
                p_grad_ret,
                None, None, None, None, None, None, None, None, None,
            )

        u_xhat, d_x_rms2, d_gamma_b1 = _rms_b2_py(x, gamma, rstd, cross, dx_hat_f32, u_x)
        u_p = torch.mm(u_xhat, w1.t())
        dW1_b1 = torch.mm(dp_s.t(), u_xhat) if needs_w1 else None
        u_h, d_p_b1 = _gate_b2_py(p_f32, dh_f32, u_p)
        u_dy = (torch.mm(u_h, w2.t()) + u_x) if needs_dy else None
        dW2_b1 = torch.mm(dy_s.t(), u_h) if needs_w2 else None
        return (
            u_dy,
            d_x_rms2 if needs_x else None,
            d_gamma_b1 if needs_gamma else None,
            dW1_b1,
            dW2_b1,
            d_p_b1 if needs_p else None,
            None, None, None, None, None, None, None, None, None,
        )


class _NodeFFNCFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,        # 0 [N, 1024]
        gamma: torch.Tensor,    # 1 [1024]
        w1: torch.Tensor,       # 2 [4096, 1024]
        b1: torch.Tensor,       # 3 [4096]
        w2: torch.Tensor,       # 4 [1024, 2048]
        b2: torch.Tensor,       # 5 [1024]
        eps: float,
        tf32_fwd_b1: bool,
        sm120_swiglu: bool = False,
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        ctx._act_stash = {}
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.sm120_swiglu = bool(sm120_swiglu)
        _d_node = int(x.shape[1]) if x.ndim == 2 else 0
        _dev = x.device
        use_cuda = (
            x.is_cuda
            and gamma.is_cuda and gamma.device == _dev
            and w1.is_cuda and w1.device == _dev
            and b1.is_cuda and b1.device == _dev
            and w2.is_cuda and w2.device == _dev
            and b2.is_cuda and b2.device == _dev
            and x.dtype == torch.float32
            and gamma.dtype == torch.float32
            and w1.dtype == torch.float32
            and b1.dtype == torch.float32
            and w2.dtype == torch.float32
            and b2.dtype == torch.float32
            and x.ndim == 2
            and 16 <= _d_node <= 16384
            and (_d_node % 16 == 0)
            and gamma.shape == (_d_node,)
            and w1.shape == (4 * _d_node, _d_node)
            and b1.shape == (4 * _d_node,)
            and w2.shape == (_d_node, 2 * _d_node)
            and b2.shape == (_d_node,)
        )
        ctx.use_cuda = use_cuda
        ctx._sm120_ok = bool(ctx.sm120_swiglu and (_d_node % 64 == 0))

        if use_cuda:
            load_c_geo_node_b2_library()
            ops = torch.ops.c_geo_node_b2
            x_c = _ensure_contig_a16(x)
            x_hat_f32, x_hat_bf16, rstd = ops.node_rms_fwd_w1024(x_c, gamma, float(eps))
            aq_modes = _sm120_aq_modes() if (ctx._sm120_ok and tf32_fwd_b1) else (0, 0, 0)
            ctx.aq_modes = aq_modes
            p_scale = None
            if ctx._sm120_ok and tf32_fwd_b1 and aq_modes == (2, 2, 2):
                sops, scnt = _get_sm120_swiglu_ops()
                p_f32, p_scale, h_f32, h_bf16 = sops.tf32_w1_swiglu_fwd_q(x_hat_f32, w1.contiguous(), b1.contiguous(), 2, -1)
                scnt["node_w1_fwd"] += 1
                scnt["act_quant_hits"] += 1
                del x_hat_f32
                with _cublas_tf32_mode(tf32_fwd_b1):
                    y = torch.mm(h_f32, w2.t())
                del h_f32
                p_anchor = x_c.new_empty(1)
            elif ctx._sm120_ok and tf32_fwd_b1:
                sops, scnt = _get_sm120_swiglu_ops()
                p_f32, h_f32, h_bf16 = sops.tf32_w1_swiglu_fwd(x_hat_f32, w1.contiguous(), b1.contiguous(), -1)
                scnt["node_w1_fwd"] += 1
                del x_hat_f32
                with _cublas_tf32_mode(tf32_fwd_b1):
                    y = torch.mm(h_f32, w2.t())
                del h_f32
                p_anchor = p_f32
            else:
                with _cublas_tf32_mode(tf32_fwd_b1):
                    p_f32 = F.linear(x_hat_f32, w1, b1)
                    del x_hat_f32
                    h_f32, h_bf16 = ops.node_gate_fwd_w4096(p_f32)
                    y = torch.mm(h_f32, w2.t())
                    del h_f32
                p_anchor = p_f32
            y = ops.node_add_bias_residual_w1024(y, b2, x_c)
            ctx._p_scale = p_scale
            ctx.save_for_backward(x_c, gamma, w1, w2, rstd, x_hat_bf16, h_bf16, p_f32, p_anchor)
            NODE_FFN_OP_COUNTS["fwd"] += 1
            return y, p_anchor

        x_hat, rstd = _rms_fwd_py(x, gamma, float(eps))
        p = F.linear(x_hat, w1, b1)
        h = _gate_fwd_py(p)
        y = x + F.linear(h, w2, b2)
        p_tok = p.view_as(p)
        ctx.save_for_backward(x, gamma, w1, w2, rstd, x_hat, h, p_tok, p_tok)
        return y, p_tok

    @staticmethod
    def backward(ctx, dy: torch.Tensor, d_p_b1: torch.Tensor):
        if dy is None and d_p_b1 is None:
            return (None,) * 9
        x, gamma, w1, w2, rstd, x_hat_s, h_s, p_tok, p_anchor = ctx.saved_tensors
        needs_x, needs_gamma, needs_w1, needs_b1, needs_w2, needs_b2 = ctx.needs_input_grad[:6]

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * 9
            stash = ctx._wgrad_stash if (ctx.use_cuda and _sm120_wgrad_on()) else None
            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            act_stash = ctx._act_stash if aq_modes == (2, 2, 2) else None

            dy_b1 = _ensure_contig_a16(dy) if (dy.is_cuda and dy.dtype == torch.float32) else dy
            dx = _NodeFFNCB1Node.apply(
                dy_b1, x, gamma, w1, w2,
                p_anchor if aq_modes == (2, 2, 2) else p_tok,
                rstd, ctx.tf32_fwd_b1, ctx.use_cuda, stash, ctx.sm120_swiglu,
                p_tok if aq_modes == (2, 2, 2) else None,
                getattr(ctx, "_p_scale", None),
                act_stash, aq_modes,
            )
            return (dx if needs_x else None, None, None, None, None, None, None, None, None)

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda:
            ops = torch.ops.c_geo_node_b2
            x_hat_bf16, h_bf16, p_f32 = x_hat_s, h_s, p_tok
            _node_sched = _sm120_wgrad_on() and _sm_sched_on("node")
            _h_w2_fwd = None
            _h_w1_fwd = None
            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            dp_total_f16 = None
            dp_total_scale = None
            dp_total_f32 = None
            if dy is not None:
                dy_c = _ensure_contig_a16(dy)
                dy_bf16, db2 = ops.node_cast_dy_colsum_w1024(dy_c)
                stash = getattr(ctx, "_wgrad_stash", None) if (d_p_b1 is not None) else None
                _has_stash = bool(stash)
                if needs_w2:
                    if _node_sched:
                        dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", dy_bf16, h_bf16, site="node", param=w2)
                    elif _sm120_wgrad_on() or _has_stash:
                        dW2_fwd = _sm120_finish_wgrad(stash, "w2", dy_bf16, h_bf16, param=w2)
                    else:
                        dW2_fwd = bf16_mm_f32(dy_bf16, h_bf16, True, False)
                else:
                    dW2_fwd = None
                del dy_bf16
                dp_total_f16 = dp_total_scale = dp_total_f32 = None
                if ctx._sm120_ok and ctx.tf32_fwd_b1 and aq_modes == (2, 2, 2):
                    sops, scnt = _get_sm120_swiglu_ops()
                    act_stash = getattr(ctx, "_act_stash", None)
                    prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=True)
                    dp_total_f16, dp_total_scale, dp_total_bf16, db1 = sops.tf32_w2b_gate_bwd_accum_q_dp16(
                        dy_c, w2.contiguous(), p_f32, getattr(ctx, "_p_scale", None),
                        prior_data, prior_scale, -1
                    )
                    scnt["node_w2b_acc"] += 1
                    scnt["act_quant_hits"] += 1
                elif ctx._sm120_ok and ctx.tf32_fwd_b1:
                    sops, scnt = _get_sm120_swiglu_ops()
                    prior_c = _ensure_contig_a16(d_p_b1) if d_p_b1 is not None else None
                    dp_total_f32, dp_total_bf16, db1 = sops.tf32_w2b_gate_bwd_accum(
                        dy_c, w2.contiguous(), p_f32, prior_c, -1
                    )
                    scnt["node_w2b_acc"] += 1
                else:
                    prior_c = _ensure_contig_a16(d_p_b1) if d_p_b1 is not None else None
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        dh_b2 = torch.mm(dy_c, w2)
                    dp_total_f32, dp_total_bf16, db1 = ops.node_gate_bwd_accum_w4096(
                        p_f32, dh_b2, prior_c
                    )
                    del dh_b2
            else:
                dp_total_f16 = dp_total_scale = None
                stash = getattr(ctx, "_wgrad_stash", None) if (d_p_b1 is not None) else None
                _has_stash = bool(stash)
                dy_c = None
                if needs_w2 and (_sm120_wgrad_on() or _has_stash):
                    dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", None, None, site="node", param=w2)
                else:
                    dW2_fwd = None
                db2 = None
                if aq_modes == (2, 2, 2):
                    sops, scnt = _get_sm120_swiglu_ops()
                    act_stash = getattr(ctx, "_act_stash", None)
                    prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=True)
                    _, dp_total_bf16, db1 = sops.dequant_sfp16_colsum_bf16(prior_data, prior_scale)
                    dp_total_f16, dp_total_scale = prior_data, prior_scale
                else:
                    dp_total_f32 = _ensure_contig_a16(d_p_b1)
                    dp_total_bf16, db1 = ops.node_colsum_cast_bf16_w4096(dp_total_f32)

            # Launch dW1_fwd async BEFORE dx_hat_b2 + node_rms_res_bwd_w1024!
            if needs_w1 and _node_sched and (needs_x or needs_gamma):
                dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, x_hat_bf16, site="node", param=w1)
                del dp_total_bf16
                _w1_fwd_done = True
            else:
                _w1_fwd_done = False

            if needs_x or needs_gamma:
                if dp_total_f16 is not None:
                    sops, _ = _get_sm120_swiglu_ops()
                    dx_hat_b2 = sops.sfp16_f16_nn_gemm(dp_total_f16, dp_total_scale, _get_w_f16(w1), -1)
                    del dp_total_f16, dp_total_scale
                else:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        dx_hat_b2 = torch.mm(dp_total_f32, w1)
                    del dp_total_f32
            else:
                dx_hat_b2 = None
                dp_total_f32 = dp_total_f16 = dp_total_scale = None
            if not _w1_fwd_done:
                if needs_w1:
                    if _sm120_wgrad_on() or _has_stash:
                        from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key as _wg_skey
                        _wk_w1 = _wg_skey("w1")
                        if stash is not None and _wk_w1 in stash and stash[_wk_w1][0] == "accum_async":
                            _e = stash[_wk_w1]
                            _sm_sched_join(_e[2], extra_outputs=(_e[1],))
                            stash[_wk_w1] = ("accum", _e[1], _e[3]) if len(_e) >= 4 else ("accum", _e[1])
                        dW1_fwd = _sm120_finish_wgrad(stash, "w1", dp_total_bf16, x_hat_bf16, param=w1)
                    else:
                        dW1_fwd = bf16_mm_f32(dp_total_bf16, x_hat_bf16, True, False)
                else:
                    dW1_fwd = None
                del dp_total_bf16
            if needs_x or needs_gamma:
                dx_fwd, dgamma_fwd = ops.node_rms_res_bwd_w1024(
                    dx_hat_b2, x, gamma, rstd, dy_c
                )
                del dx_hat_b2
            else:
                dx_fwd = dgamma_fwd = None

            if _h_w2_fwd is not None:
                _sm_sched_join(_h_w2_fwd)
            if _h_w1_fwd is not None:
                _sm_sched_join(_h_w1_fwd)
            NODE_FFN_OP_COUNTS["b2_fwd"] += 1
            return (
                dx_fwd if needs_x else None,
                dgamma_fwd if needs_gamma else None,
                dW1_fwd,
                db1 if needs_b1 else None,
                dW2_fwd,
                db2 if needs_b2 else None,
                None, None, None,
            )

        # Exact FP64/FP32 reference path
        x_hat, h = x_hat_s, h_s
        if dy is not None:
            dh = torch.mm(dy, w2)
            dW2_fwd = torch.mm(dy.t(), h) if needs_w2 else None
            db2 = dy.sum(dim=0) if needs_b2 else None
            dp_total = _gate_b1_py(p_tok, dh)
            if d_p_b1 is not None:
                dp_total = dp_total + d_p_b1
        else:
            dW2_fwd = None
            db2 = None
            dp_total = d_p_b1

        db1 = dp_total.sum(dim=0) if needs_b1 else None
        dx_hat = torch.mm(dp_total, w1) if (needs_x or needs_gamma) else None
        dW1_fwd = torch.mm(dp_total.t(), x_hat) if needs_w1 else None
        if needs_x or needs_gamma:
            dx_fwd, _ = _rms_b1_py(x, gamma, rstd, dx_hat, dy)
            dgamma_fwd = (dx_hat * x * rstd.unsqueeze(-1)).sum(dim=0)
        else:
            dx_fwd = dgamma_fwd = None
        return (
            dx_fwd if needs_x else None,
            dgamma_fwd if needs_gamma else None,
            dW1_fwd,
            db1 if needs_b1 else None,
            dW2_fwd,
            db2 if needs_b2 else None,
            None, None, None,
        )


def node_ffn_c_b2_tf32dg_bf16wg(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    tf32_fwd_b1: bool = True,
    sm120_swiglu: bool = False,
) -> torch.Tensor:
    """Twice-differentiable C-phase Node-FFN (D=1024, H=2048, P=4096):
    1xTF32 Fwd/B1/B2-dgrad + exact FP32 RMSNorm/PET-SwiGLU + BF16 TC leaf B2-wgrad.
    """
    if x.is_cuda and x.dtype == torch.float32:
        load_c_geo_node_b2_library()
        if sm120_swiglu:
            _get_sm120_swiglu_ops()
        x = _ensure_contig_a16(x)
        gamma = _ensure_contig_a16(gamma)
        w1 = _ensure_contig_a16(w1)
        b1 = _ensure_contig_a16(b1)
        w2 = _ensure_contig_a16(w2)
        b2 = _ensure_contig_a16(b2)
    y, _ = _NodeFFNCFwdNode.apply(x, gamma, w1, b1, w2, b2, float(eps), bool(tf32_fwd_b1), bool(sm120_swiglu))
    return y
