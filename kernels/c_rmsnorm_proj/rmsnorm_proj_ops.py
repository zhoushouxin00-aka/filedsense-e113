"""Projection-Residual Mixed-Precision RMSNorm Double Backward (D=256) Python bindings & references.

Provides:
  * Lazy loader for `lib_rmsnorm_proj.so` (`torch.ops.rmsnorm_proj`).
  * Thin wrappers for Edge-FFN and Attention Split-RMSNorm B1/B2 CUDA ops (including pure-BF16-out variants).
  * Exact pure-PyTorch reference implementations (FP64 exact and FP32/BF16-simulated) for CPU gradgradcheck
    and GPU gate verification.
  * Twice-differentiable `torch.autograd.Function` wrappers (`rms_res_proj`, `split_rms_proj`) ready for
    both FP64 CPU gradgradcheck and CUDA integration.
"""
from __future__ import annotations

from pathlib import Path
import weakref
from typing import Optional
import torch

RMS_EPS = 1e-6
_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_rmsnorm_proj.so"
_LIB_LOADED = False


def load_rmsnorm_proj_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.rmsnorm_proj, "rms_b2_proj_bf16"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


# -----------------------------------------------------------------------------
# Pure-PyTorch exact & BF16-simulated references (works in FP64 on CPU & FP32/BF16 on GPU)
# -----------------------------------------------------------------------------
def rms_res_b1_proj_py(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    dx_hat: torch.Tensor,
    dy: Optional[torch.Tensor],
    *,
    save_xbar: bool = False,
    quantize_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Projection-residual B1 for Edge-FFN RMSNorm + residual.

    Returns (dx, alpha, dy_saved, proj_saved) where:
      y = a * x, g = gamma * dx_hat, alpha = mean(y * g), G = g - alpha * y, xbar = a * G,
      dx = (dy + xbar) if dy is not None else xbar,
      proj_saved = xbar if save_xbar else G (cast to bfloat16 when quantize_bf16=True).
    """
    a = rstd.unsqueeze(-1)
    y = a * x
    g = dx_hat * gamma
    alpha = (y * g).mean(dim=-1)
    G = g - alpha.unsqueeze(-1) * y
    xbar = a * G
    dx = (dy + xbar) if dy is not None else xbar
    proj = xbar if save_xbar else G
    if quantize_bf16:
        proj = proj.to(torch.bfloat16)
        dy_saved = dy.to(torch.bfloat16) if dy is not None else None
    else:
        dy_saved = dy
    return dx, alpha, dy_saved, proj


def rms_b2_proj_py(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    alpha: torch.Tensor,
    proj_saved: torch.Tensor,
    u_x: torch.Tensor,
    *,
    eps: float = RMS_EPS,
    saved_is_xbar: bool = False,
    quantize_u_bf16: bool = False,
    output_f32_uxhat: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projection-residual B2 for Edge-FFN RMSNorm.

    Returns (u_xhat_f32_or_empty, u_xhat_bf16_or_same, d_x_rms2, d_gamma).
    When inputs are float64 (for gradgradcheck), keeps exact float64 without BF16 rounding.
    """
    dtype = x.dtype
    a = rstd.unsqueeze(-1)
    a2 = a * a
    y = a * x
    beta = (y * u_x).mean(dim=-1, keepdim=True)
    U = u_x - beta * y
    if quantize_u_bf16 and dtype != torch.float64:
        U = U.to(torch.bfloat16).to(dtype)

    G = proj_saved.to(dtype)
    if saved_is_xbar:
        G = G / a

    al = alpha.unsqueeze(-1)
    c = (G * U).mean(dim=-1, keepdim=True) + (eps * a2) * al * beta
    d_x_rms2 = -a2 * (beta * G + al * U + c * y)
    u_xhat = a * gamma * U
    inv_g = torch.where(gamma.abs() > 1e-12, 1.0 / gamma, torch.zeros_like(gamma))
    d_gamma = ((G + al * y) * (a * U)).sum(dim=0) * inv_g

    if dtype == torch.float64:
        u_out = u_xhat if output_f32_uxhat else torch.empty((0, x.shape[1]), dtype=dtype, device=x.device)
        return u_out, u_xhat, d_x_rms2, d_gamma

    u_out_f32 = u_xhat if output_f32_uxhat else torch.empty((0, x.shape[1]), dtype=dtype, device=x.device)
    u_out_bf16 = u_xhat.to(torch.bfloat16)
    return u_out_f32, u_out_bf16, d_x_rms2, d_gamma


def c_rms_split_b1_proj_py(
    grad_x_norm: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    edges_skip: Optional[torch.Tensor] = None,
    *,
    save_edges_xbar: bool = False,
    quantize_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projection-residual B1 for Attention Split-RMSNorm.

    Returns (d_nodes_f32, d_nodes_bf16, d_edges_f32, edges_proj_bf16, alpha_f32).
    For nodes (no residual), d_nodes_bf16 = bf16(a * G) is reused directly as xbar_nodes_bf16 in B2!
    """
    n_nodes = nodes_256.shape[0]
    x_all = torch.cat((nodes_256, edges), dim=0)
    a = inv_rms.unsqueeze(-1)
    y = a * x_all
    g = grad_x_norm * weight
    alpha = (y * g).mean(dim=-1)
    G = g - alpha.unsqueeze(-1) * y
    xbar = a * G

    d_nodes = xbar[:n_nodes]
    xbar_edges = xbar[n_nodes:]
    G_edges = G[n_nodes:]
    d_edges = (xbar_edges + edges_skip) if edges_skip is not None else xbar_edges
    edges_proj = xbar_edges if save_edges_xbar else G_edges

    if quantize_bf16:
        d_nodes_saved = d_nodes.to(torch.bfloat16)
        edges_proj_saved = edges_proj.to(torch.bfloat16)
    else:
        d_nodes_saved = d_nodes
        edges_proj_saved = edges_proj
    return d_nodes, d_nodes_saved, d_edges, edges_proj_saved, alpha


def c_rms_split_b2_proj_py(
    dir_nodes: Optional[torch.Tensor],
    dir_edges: Optional[torch.Tensor],
    nodes_xbar: torch.Tensor,
    edges_proj: torch.Tensor,
    alpha: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    *,
    eps: float = RMS_EPS,
    edges_is_xbar: bool = False,
    quantize_u_bf16: bool = False,
    output_f32_uxnorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projection-residual B2 for Attention Split-RMSNorm.

    Reuses B1's `d_nodes_256_bf16` (xbar = a * G) directly for node rows (row < n_nodes),
    and `edges_proj` (G or xbar) for edge rows (row >= n_nodes).
    Returns (u_xnorm_f32_or_empty, u_xnorm_bf16_or_same, d_nodes, d_edges, d_gamma).
    """
    dtype = nodes_256.dtype
    n_nodes = nodes_256.shape[0]
    n_edges = edges.shape[0]
    total_rows = n_nodes + n_edges
    dev = nodes_256.device

    if total_rows == 0 or (dir_nodes is None and dir_edges is None):
        u_f32 = (
            torch.zeros((total_rows, 256), dtype=dtype, device=dev)
            if output_f32_uxnorm
            else torch.empty((0, 256), dtype=dtype, device=dev)
        )
        u_bf16 = torch.zeros(
            (total_rows, 256),
            dtype=(dtype if dtype == torch.float64 else torch.bfloat16),
            device=dev,
        )
        return (
            u_f32,
            u_bf16,
            torch.zeros((n_nodes, 256), dtype=dtype, device=dev),
            torch.zeros((n_edges, 256), dtype=dtype, device=dev),
            torch.zeros((256,), dtype=dtype, device=dev),
        )

    x_all = torch.cat((nodes_256, edges), dim=0)
    u_n = dir_nodes if dir_nodes is not None else torch.zeros_like(nodes_256)
    u_e = dir_edges if dir_edges is not None else torch.zeros_like(edges)
    u_all = torch.cat((u_n, u_e), dim=0)

    a = inv_rms.unsqueeze(-1)
    a2 = a * a
    y = a * x_all
    beta = (y * u_all).mean(dim=-1, keepdim=True)
    U = u_all - beta * y
    if quantize_u_bf16 and dtype != torch.float64:
        U = U.to(torch.bfloat16).to(dtype)

    G_nodes = nodes_xbar.to(dtype) / a[:n_nodes]
    G_edges = edges_proj.to(dtype)
    if edges_is_xbar:
        G_edges = G_edges / a[n_nodes:]
    G = torch.cat((G_nodes, G_edges), dim=0)

    al = alpha.unsqueeze(-1)
    c = (G * U).mean(dim=-1, keepdim=True) + (eps * a2) * al * beta
    dx_all = -a2 * (beta * G + al * U + c * y)
    u_xnorm = a * weight * U

    # Zero out masked slices cleanly if dir_nodes or dir_edges is None
    if dir_nodes is None:
        u_xnorm[:n_nodes] = 0
        dx_all[:n_nodes] = 0
        U = U.clone()
        U[:n_nodes] = 0
    if dir_edges is None:
        u_xnorm[n_nodes:] = 0
        dx_all[n_nodes:] = 0
        U = U.clone()
        U[n_nodes:] = 0

    inv_g = torch.where(weight.abs() > 1e-12, 1.0 / weight, torch.zeros_like(weight))
    d_gamma = ((G + al * y) * (a * U)).sum(dim=0) * inv_g

    d_nodes = dx_all[:n_nodes]
    d_edges = dx_all[n_nodes:]
    if dtype == torch.float64:
        u_out = u_xnorm if output_f32_uxnorm else torch.empty((0, 256), dtype=dtype, device=dev)
        return u_out, u_xnorm, d_nodes, d_edges, d_gamma

    u_out_f32 = u_xnorm if output_f32_uxnorm else torch.empty((0, 256), dtype=dtype, device=dev)
    u_out_bf16 = u_xnorm.to(torch.bfloat16)
    return u_out_f32, u_out_bf16, d_nodes, d_edges, d_gamma


# -----------------------------------------------------------------------------
# CUDA op wrappers
# -----------------------------------------------------------------------------
def rms_res_b1_proj_bf16(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    dx_hat_f32: torch.Tensor,
    dy_f32: torch.Tensor,
    *,
    save_xbar: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.rms_res_b1_proj_bf16(
        x.contiguous(), gamma.contiguous(), rstd.contiguous(),
        dx_hat_f32.contiguous(), dy_f32.contiguous(), save_xbar,
    )


def rms_b2_proj_bf16(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    alpha_f32: torch.Tensor,
    proj_saved_bf16: torch.Tensor,
    u_x: torch.Tensor,
    *,
    eps: float = RMS_EPS,
    saved_is_xbar: bool = False,
    quantize_u_bf16: bool = False,
    output_f32_uxhat: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.rms_b2_proj_bf16(
        x.contiguous(), gamma.contiguous(), rstd.contiguous(),
        alpha_f32.contiguous(), proj_saved_bf16.contiguous(), u_x.contiguous(),
        float(eps), saved_is_xbar, quantize_u_bf16, output_f32_uxhat,
    )


def rms_b2_proj_bf16_only(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    alpha_f32: torch.Tensor,
    proj_saved_bf16: torch.Tensor,
    u_x: torch.Tensor,
    *,
    eps: float = RMS_EPS,
    saved_is_xbar: bool = False,
    quantize_u_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.rms_b2_proj_bf16_only(
        x.contiguous(), gamma.contiguous(), rstd.contiguous(),
        alpha_f32.contiguous(), proj_saved_bf16.contiguous(), u_x.contiguous(),
        float(eps), saved_is_xbar, quantize_u_bf16,
    )


def c_rms_split_b1_proj_bf16(
    grad_x_norm: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    edges_skip: Optional[torch.Tensor] = None,
    *,
    save_edges_xbar: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.c_rms_split_b1_proj_bf16(
        grad_x_norm.contiguous(), nodes_256.contiguous(), edges.contiguous(),
        weight.contiguous(), inv_rms.contiguous(),
        edges_skip.contiguous() if edges_skip is not None else None,
        save_edges_xbar,
    )


def c_rms_split_b2_proj_bf16(
    dir_nodes: Optional[torch.Tensor],
    dir_edges: Optional[torch.Tensor],
    nodes_xbar_bf16: torch.Tensor,
    edges_proj_bf16: torch.Tensor,
    alpha_f32: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    *,
    eps: float = RMS_EPS,
    edges_is_xbar: bool = False,
    quantize_u_bf16: bool = False,
    output_f32_uxnorm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.c_rms_split_b2_proj_bf16(
        dir_nodes.contiguous() if dir_nodes is not None else None,
        dir_edges.contiguous() if dir_edges is not None else None,
        nodes_xbar_bf16.contiguous(), edges_proj_bf16.contiguous(),
        alpha_f32.contiguous(), nodes_256.contiguous(), edges.contiguous(),
        weight.contiguous(), inv_rms.contiguous(),
        float(eps), edges_is_xbar, quantize_u_bf16, output_f32_uxnorm,
    )


def c_rms_split_b2_proj_bf16_only(
    dir_nodes: Optional[torch.Tensor],
    dir_edges: Optional[torch.Tensor],
    nodes_xbar_bf16: torch.Tensor,
    edges_proj_bf16: torch.Tensor,
    alpha_f32: torch.Tensor,
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    *,
    eps: float = RMS_EPS,
    edges_is_xbar: bool = False,
    quantize_u_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.c_rms_split_b2_proj_bf16_only(
        dir_nodes.contiguous() if dir_nodes is not None else None,
        dir_edges.contiguous() if dir_edges is not None else None,
        nodes_xbar_bf16.contiguous(), edges_proj_bf16.contiguous(),
        alpha_f32.contiguous(), nodes_256.contiguous(), edges.contiguous(),
        weight.contiguous(), inv_rms.contiguous(),
        float(eps), edges_is_xbar, quantize_u_bf16,
    )


# -----------------------------------------------------------------------------
# Twice-differentiable autograd.Function wrappers (for exact FP64 gradgradcheck & CUDA)
# -----------------------------------------------------------------------------
class _RMSResProjB1Node(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dx_hat, dy, x, gamma, rstd, eps: float, save_xbar: bool, quantize_u_bf16: bool):
        ctx.eps = eps
        ctx.save_xbar = save_xbar
        ctx.quantize_u_bf16 = quantize_u_bf16
        use_cuda = x.is_cuda and x.dtype == torch.float32 and x.shape[1] == 256
        ctx.use_cuda = use_cuda
        if use_cuda:
            dx, alpha, _dy_bf16, proj_saved = rms_res_b1_proj_bf16(
                x, gamma, rstd, dx_hat, dy, save_xbar=save_xbar
            )
        else:
            dx, alpha, _dy_s, proj_saved = rms_res_b1_proj_py(
                x, gamma, rstd, dx_hat, dy, save_xbar=save_xbar, quantize_bf16=False
            )
        ctx.save_for_backward(x, gamma, rstd, alpha, proj_saved)
        return dx

    @staticmethod
    def backward(ctx, u_x):
        x, gamma, rstd, alpha, proj_saved = ctx.saved_tensors
        if ctx.use_cuda:
            u_xhat, _u_xhat_bf16, d_x_rms2, d_gamma = rms_b2_proj_bf16(
                x, gamma, rstd, alpha, proj_saved, u_x,
                eps=ctx.eps, saved_is_xbar=ctx.save_xbar, quantize_u_bf16=ctx.quantize_u_bf16,
                output_f32_uxhat=True,
            )
        else:
            u_xhat, _u_xhat_b, d_x_rms2, d_gamma = rms_b2_proj_py(
                x, gamma, rstd, alpha, proj_saved, u_x,
                eps=ctx.eps, saved_is_xbar=ctx.save_xbar, quantize_u_bf16=ctx.quantize_u_bf16,
                output_f32_uxhat=True,
            )
        return u_xhat, u_x, d_x_rms2, d_gamma, None, None, None, None


class _RMSResProjFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, eps: float, save_xbar: bool, quantize_u_bf16: bool):
        rstd = torch.rsqrt((x * x).mean(dim=-1) + eps)
        z = (x * rstd.unsqueeze(-1)) * gamma
        ctx.eps = eps
        ctx.save_xbar = save_xbar
        ctx.quantize_u_bf16 = quantize_u_bf16
        ctx.save_for_backward(x, gamma, rstd)
        return z, x

    @staticmethod
    def backward(ctx, dz, dy):
        x, gamma, rstd = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(x)
        if dz is None:
            dz = torch.zeros_like(x)
        if torch.is_grad_enabled():
            dx = _RMSResProjB1Node.apply(
                dz, dy, x, gamma, rstd, ctx.eps, ctx.save_xbar, ctx.quantize_u_bf16
            )
            return dx, None, None, None, None
        dx, _, _, _ = rms_res_b1_proj_py(x, gamma, rstd, dz, dy, save_xbar=False, quantize_bf16=False)
        dgamma = (dz * x * rstd.unsqueeze(-1)).sum(dim=0)
        return dx, dgamma, None, None, None


def rms_res_proj(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    save_xbar: bool = False,
    quantize_u_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Twice-differentiable RMSNorm+residual returning (z, x_skip) for testing B1+B2."""
    return _RMSResProjFwdNode.apply(x, gamma, eps, save_xbar, quantize_u_bf16)


class _SplitRMSProjB1Node(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_x_norm, edges_skip, nodes_256, edges, weight, inv_rms,
                eps: float, save_edges_xbar: bool, quantize_u_bf16: bool):
        ctx.eps = eps
        ctx.save_edges_xbar = save_edges_xbar
        ctx.quantize_u_bf16 = quantize_u_bf16
        ctx.has_skip = edges_skip is not None
        use_cuda = nodes_256.is_cuda and nodes_256.dtype == torch.float32 and nodes_256.shape[1] == 256
        ctx.use_cuda = use_cuda
        if use_cuda:
            d_nodes, d_nodes_bf16, d_edges, edges_proj, alpha = c_rms_split_b1_proj_bf16(
                grad_x_norm, nodes_256, edges, weight, inv_rms, edges_skip,
                save_edges_xbar=save_edges_xbar,
            )
        else:
            d_nodes, d_nodes_bf16, d_edges, edges_proj, alpha = c_rms_split_b1_proj_py(
                grad_x_norm, nodes_256, edges, weight, inv_rms, edges_skip,
                save_edges_xbar=save_edges_xbar, quantize_bf16=False,
            )
        ctx.save_for_backward(nodes_256, edges, weight, inv_rms, d_nodes_bf16, edges_proj, alpha)
        return d_nodes, d_edges

    @staticmethod
    def backward(ctx, u_nodes, u_edges):
        nodes_256, edges, weight, inv_rms, nodes_xbar, edges_proj, alpha = ctx.saved_tensors
        if ctx.use_cuda:
            u_xnorm, _u_xnorm_b, d_nodes, d_edges, d_gamma = c_rms_split_b2_proj_bf16(
                u_nodes, u_edges, nodes_xbar, edges_proj, alpha, nodes_256, edges, weight, inv_rms,
                eps=ctx.eps, edges_is_xbar=ctx.save_edges_xbar, quantize_u_bf16=ctx.quantize_u_bf16,
                output_f32_uxnorm=True,
            )
        else:
            u_xnorm, _u_xnorm_b, d_nodes, d_edges, d_gamma = c_rms_split_b2_proj_py(
                u_nodes, u_edges, nodes_xbar, edges_proj, alpha, nodes_256, edges, weight, inv_rms,
                eps=ctx.eps, edges_is_xbar=ctx.save_edges_xbar, quantize_u_bf16=ctx.quantize_u_bf16,
                output_f32_uxnorm=True,
            )
        d_skip = u_edges if ctx.has_skip else None
        return u_xnorm, d_skip, d_nodes, d_edges, d_gamma, None, None, None, None


class _SplitRMSProjFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nodes_256, edges, weight, eps: float, save_edges_xbar: bool, quantize_u_bf16: bool):
        x_all = torch.cat((nodes_256, edges), dim=0)
        inv_rms = torch.rsqrt((x_all * x_all).mean(dim=-1) + eps)
        x_norm = (x_all * inv_rms.unsqueeze(-1)) * weight
        ctx.eps = eps
        ctx.save_edges_xbar = save_edges_xbar
        ctx.quantize_u_bf16 = quantize_u_bf16
        ctx.save_for_backward(nodes_256, edges, weight, inv_rms)
        return x_norm, edges

    @staticmethod
    def backward(ctx, grad_x_norm, edges_skip):
        nodes_256, edges, weight, inv_rms = ctx.saved_tensors
        if grad_x_norm is None:
            grad_x_norm = torch.zeros((nodes_256.shape[0] + edges.shape[0], 256), dtype=nodes_256.dtype, device=nodes_256.device)
        if torch.is_grad_enabled():
            d_nodes, d_edges = _SplitRMSProjB1Node.apply(
                grad_x_norm, edges_skip, nodes_256, edges, weight, inv_rms,
                ctx.eps, ctx.save_edges_xbar, ctx.quantize_u_bf16,
            )
            return d_nodes, d_edges, None, None, None, None
        d_nodes, _, d_edges, _, _ = c_rms_split_b1_proj_py(
            grad_x_norm, nodes_256, edges, weight, inv_rms, edges_skip,
            save_edges_xbar=False, quantize_bf16=False,
        )
        x_all = torch.cat((nodes_256, edges), dim=0)
        d_weight = (grad_x_norm * x_all * inv_rms.unsqueeze(-1)).sum(dim=0)
        return d_nodes, d_edges, d_weight, None, None, None


def split_rms_proj(
    nodes_256: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    save_edges_xbar: bool = False,
    quantize_u_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Twice-differentiable Attention Split-RMSNorm returning (x_norm, edges_skip) for testing B1+B2."""
    return _SplitRMSProjFwdNode.apply(nodes_256, edges, weight, eps, save_edges_xbar, quantize_u_bf16)

# -----------------------------------------------------------------------------
# Step-level BF16 transposed weight cache (SM120 NN GEMM fast path) & zero-miss BF16->FP32 mm
# -----------------------------------------------------------------------------
try:
    from mixprec.weight_epoch import get_weight_epoch as _get_weight_epoch
except Exception:
    def _get_weight_epoch() -> int:
        return 0

# Cache entry: id(w) -> (weakref.ref(w), device_index, data_ptr, _version, weight_epoch, shape, wt_buf)
_BF16_WT_CACHE: dict[int, tuple[weakref.ReferenceType, int, int, int, int, tuple[int, ...], torch.Tensor]] = {}
_BF16_WT_CACHE_MAX = 256


def clear_bf16_weight_t_cache() -> None:
    """Clear cached transposed BF16 weight buffers."""
    _BF16_WT_CACHE.clear()


def get_bf16_weight_t(w: torch.Tensor) -> torch.Tensor:
    """Return contiguous BF16 transposed weight [K, N] for an FP32 weight [N, K].

    On Blackwell sm_120 (CUDA 12.8 cuBLAS), BF16 NN GEMM (A[M,K] @ W_T[K,N]) is
    1.62x-1.76x faster than NT GEMM (A[M,K] @ W[N,K]^T). We cache the transposed
    BF16 buffer keyed by (weakref(w), device, data_ptr, _version, shape) and reuse
    the buffer in-place via a single fused copy_(w.t()) kernel when optimizer.step()
    bumps w._version. Bypasses cache during CUDA Graph capture so captured graphs
    always refresh from the live FP32 parameter.
    """
    if w.ndim != 2:
        raise ValueError(f"get_bf16_weight_t expects 2D weight, got shape={tuple(w.shape)}")
    if not w.is_cuda or torch.cuda.is_current_stream_capturing():
        out = torch.empty((w.shape[1], w.shape[0]), dtype=torch.bfloat16, device=w.device)
        out.copy_(w.t())
        return out

    wid = id(w)
    dev_idx = w.device.index
    ptr = w.data_ptr()
    ver = w._version
    epoch = _get_weight_epoch()
    shp = (int(w.shape[0]), int(w.shape[1]))
    entry = _BF16_WT_CACHE.get(wid)
    if entry is not None:
        wref, e_dev, e_ptr, e_ver, e_epoch, e_shp, e_buf = entry
        if wref() is w and e_dev == dev_idx and e_ptr == ptr and e_shp == shp:
            if e_ver == ver and e_epoch == epoch:
                return e_buf
            # Parameter updated in-place (e.g. optimizer.step() / fused_adamw_ema): refresh in-place, zero malloc.
            e_buf.copy_(w.t())
            _BF16_WT_CACHE[wid] = (wref, dev_idx, ptr, ver, epoch, shp, e_buf)
            return e_buf

    out = torch.empty((shp[1], shp[0]), dtype=torch.bfloat16, device=w.device)
    out.copy_(w.t())
    if len(_BF16_WT_CACHE) >= _BF16_WT_CACHE_MAX:
        # Prune dead weakrefs first; if still full, clear.
        dead = [k for k, v in _BF16_WT_CACHE.items() if v[0]() is None]
        for k in dead:
            _BF16_WT_CACHE.pop(k, None)
        if len(_BF16_WT_CACHE) >= _BF16_WT_CACHE_MAX:
            _BF16_WT_CACHE.clear()
    _BF16_WT_CACHE[wid] = (weakref.ref(w), dev_idx, ptr, ver, epoch, shp, out)
    return out


def bf16_mm_f32(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
) -> torch.Tensor:
    """BF16 x BF16 -> FP32 GEMM via PyTorch native out_dtype=float32 (zero per-E cuBLASLt plan leak)."""
    aa = a.t() if trans_a else a
    bb = b.t() if trans_b else b
    m, k = aa.shape
    k2, n = bb.shape
    if k != k2:
        raise ValueError(f"bf16_mm_f32 K mismatch: {k} vs {k2}")
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), dtype=torch.float32, device=a.device)
    return torch.mm(aa, bb, out_dtype=torch.float32)


def gate_b2_bf16_up_dual(
    p_f32: torch.Tensor,
    dh_f32: torch.Tensor,
    u_p_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SwiGLU B2 reading BF16 u_p directly (halving u_p DRAM traffic), exact FP32 gate math."""
    load_rmsnorm_proj_library()
    return torch.ops.rmsnorm_proj.gate_b2_bf16_up_dual(p_f32, dh_f32, u_p_bf16)
