"""Per-call-site GEMM precision for E113 (twice differentiable).

Activations and parameters stay FP32 everywhere (so all fused strict-FP32 kernels
remain on their fast paths); only the GEMM *compute* uses a lower precision and
returns FP32. Backward GEMMs are themselves MPMatmul calls, so create_graph=True
(C phase double backward) works and every GEMM of B1/B2 obeys the policy too.

Modes: fp32 | tf32 | bf16 | fp16 | fp8r (e4m3, row/col-wise scales) | fp8t (tensorwise)
       mxfp8 (1x32 e8m0 block scales; only if supported by torch scaled_mm on this GPU)
A GEMM spec is (fwd, dgrad, wgrad[, b1]) modes, see Spec.
       exact: strict fp32 through the policy path (for plumbing tests)
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import torch

_F32 = torch.float32
_STATS = {"calls": {}, "nonfinite": 0}
COUNT = os.environ.get("MIXPREC_COUNT", "0") == "1"


@contextlib.contextmanager
def _tf32(on: bool):
    # Real cuBLAS flag via torch._C: mixprec's native-TF32 mode reports a strict view through
    # torch.backends.cuda.matmul (see mixprec/install.py), which must not leak into this toggle.
    old = torch._C._get_cublas_allow_tf32()
    torch._C._set_cublas_allow_tf32(on)
    try:
        yield
    finally:
        torch._C._set_cublas_allow_tf32(old)


def _low_mm(a: torch.Tensor, b: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    a, b = a.to(dt), b.to(dt)
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=_F32)
    return torch.mm(a, b).to(_F32)  # CPU test path


E4M3_MAX = 448.0


def _fp8_rowwise_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a[M,K] rows scaled, b[K,N] cols scaled, e4m3, fp32 out."""
    sa = a.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / E4M3_MAX
    sb = b.abs().amax(dim=0, keepdim=True).clamp_min(1e-12) / E4M3_MAX
    qa = (a / sa).to(torch.float8_e4m3fn)
    qb = (b / sb).to(torch.float8_e4m3fn)
    if not a.is_cuda:
        return (qa.to(_F32) * sa) @ (qb.to(_F32) * sb)
    # scaled_mm wants b column-major
    qb = qb.t().contiguous().t()
    # torch 2.11 row-wise scaled_mm only supports bf16/fp16 output; upcast (adds one bf16 rounding of the output)
    return torch._scaled_mm(qa.contiguous(), qb, scale_a=sa.float(), scale_b=sb.float(), out_dtype=torch.bfloat16).to(_F32)


def _fp8_tensor_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    sa = (a.abs().amax().clamp_min(1e-12) / E4M3_MAX).float()
    sb = (b.abs().amax().clamp_min(1e-12) / E4M3_MAX).float()
    qa = (a / sa).to(torch.float8_e4m3fn)
    qb = (b / sb).to(torch.float8_e4m3fn)
    if not a.is_cuda:
        return (qa.to(_F32) * sa) @ (qb.to(_F32) * sb)
    qb = qb.t().contiguous().t()
    return torch._scaled_mm(qa.contiguous(), qb, scale_a=sa, scale_b=sb, out_dtype=_F32)


def _pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Power-of-two scale s with amax/s <= 448 (e8m0-like); exact in bf16."""
    s = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(2.0 ** -126) / E4M3_MAX)))
    return s


def _qdq_blocks_k(x: torch.Tensor, block: int, kdim: int) -> torch.Tensor:
    """Quantize-dequantize x to e4m3 with one pow2 scale per `block` contiguous elements along kdim.
    Result is exactly representable in bf16 (3-bit mantissa x 2^k)."""
    x = x.float()
    if kdim == 0:
        return _qdq_blocks_k(x.t(), block, 1).t()
    m, k = x.shape
    pad = (-k) % block
    xp = torch.nn.functional.pad(x, (0, pad)) if pad else x
    xb = xp.reshape(m, -1, block)
    s = _pow2_scale(xb.abs().amax(dim=2, keepdim=True))
    q = (xb / s).to(torch.float8_e4m3fn).float() * s
    return q.reshape(m, -1)[:, :k]


def _qdq_tiles(x: torch.Tensor, tile: int = 128) -> torch.Tensor:
    """128x128 tile scaling (DeepSeek weight-style)."""
    x = x.float()
    m, k = x.shape
    pm, pk = (-m) % tile, (-k) % tile
    xp = torch.nn.functional.pad(x, (0, pk, 0, pm))
    xb = xp.reshape(xp.shape[0] // tile, tile, xp.shape[1] // tile, tile)
    s = _pow2_scale(xb.abs().amax(dim=(1, 3), keepdim=True))
    q = (xb / s).to(torch.float8_e4m3fn).float() * s
    return q.reshape(xp.shape)[:m, :k]


def _emu_mm(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
    return _low_mm(qa, qb, torch.bfloat16)  # exact: qdq values are bf16-representable


def _mx8_emulated(a, b):
    """MXFP8 numerics: e4m3, 1x32 pow2 scales along the contraction dim for both operands."""
    return _emu_mm(_qdq_blocks_k(a, 32, 1), _qdq_blocks_k(b, 32, 0))


def _fp8b_emulated(a, b):
    """DeepSeek-V3 numerics: a (activation/grad) 1x128 along K, b 128x128 tiles."""
    return _emu_mm(_qdq_blocks_k(a, 128, 1), _qdq_tiles(b, 128))


def _exact_mm(a, b):
    """Strict IEEE fp32 GEMM (no TF32) - forces the policy code path with fp32 numerics."""
    with _tf32(False):
        return torch.mm(a, b)


_EXTRA_MODES: dict = {  # name -> fn(a, b) -> fp32; kernel modules register more (e.g. bf16f)
    "exact": _exact_mm,
    "mx8e": _mx8_emulated,
    "fp8be": _fp8b_emulated,
}


def raw_mm(a: torch.Tensor, b: torch.Tensor, mode: str) -> torch.Tensor:
    """Non-differentiable a@b computed in `mode`, returns fp32."""
    if a.shape[0] == 0 or a.shape[1] == 0 or b.shape[1] == 0:
        if not known_mode(mode):
            raise ValueError(f"unknown GEMM mode {mode}")
        return torch.zeros((a.shape[0], b.shape[1]), dtype=_F32, device=a.device)
    if mode == "fp32":
        with _tf32(False):
            return torch.mm(a, b)
    if mode == "tf32":
        with _tf32(True):
            return torch.mm(a, b)
    if mode == "bf16":
        return _low_mm(a, b, torch.bfloat16)
    if mode == "fp16":
        return _low_mm(a, b, torch.float16)
    if mode == "fp8r":
        return _fp8_rowwise_mm(a, b)
    if mode == "fp8t":
        return _fp8_tensor_mm(a, b)
    if mode in _EXTRA_MODES:
        return _EXTRA_MODES[mode](a, b)
    raise ValueError(f"unknown GEMM mode {mode}")


BUILTIN_MODES = ("fp32", "tf32", "bf16", "fp16", "fp8r", "fp8t")


def known_mode(mode: str) -> bool:
    return mode in BUILTIN_MODES or mode in _EXTRA_MODES


@dataclass(frozen=True)
class Spec:
    """GEMM modes per pass.

    fwd   : forward product
    dgrad : activation-gradient product of a first-order backward run with grad mode off
            (NC loss backward; C B2 = loss backward through the double-backward graph)
    wgrad : weight-gradient product of such a backward
    b1    : activation-gradient product of a backward run with grad mode ON, i.e. a
            create_graph=True backward (C B1: forces/stress = -dE/dr). None => dgrad.

    String forms (parse): "m" (all), "fwd/bwd", "fwd/dgrad/wgrad" (NC style, b1=dgrad),
    "fwd/b1/dgrad/wgrad" (C style: fwd, B1, B2 dgrad, B2 wgrad).
    """
    fwd: str = "fp32"
    dgrad: str = "fp32"
    wgrad: str = "fp32"
    b1: str | None = None

    @property
    def b1_mode(self) -> str:
        return self.dgrad if self.b1 is None else self.b1

    @staticmethod
    def parse(s: str) -> "Spec":
        p = [x.strip() for x in s.split("/")]
        if len(p) == 1:
            return Spec(p[0], p[0], p[0])
        if len(p) == 2:  # fwd/bwd
            return Spec(p[0], p[1], p[1])
        if len(p) == 3:
            return Spec(p[0], p[1], p[2])
        if len(p) == 4:  # fwd/b1/b2_dgrad/b2_wgrad
            return Spec(p[0], p[2], p[3], p[1])
        raise ValueError(f"bad GEMM spec {s!r}")

    def modes(self) -> tuple[str, ...]:
        return (self.fwd, self.b1_mode, self.dgrad, self.wgrad)

    def is_fp32(self) -> bool:
        return all(m == "fp32" for m in self.modes())

    def __str__(self) -> str:
        if self.b1 is None or self.b1 == self.dgrad:
            if self.fwd == self.dgrad == self.wgrad:
                return self.fwd
            return f"{self.fwd}/{self.dgrad}/{self.wgrad}"
        return f"{self.fwd}/{self.b1}/{self.dgrad}/{self.wgrad}"


FP32 = Spec()


def _edge(t: torch.Tensor):
    """Gradient edge of `t` (used to skip weight grads a create_graph backward does not need)."""
    if not t.requires_grad:
        return None
    try:
        return torch.autograd.graph.get_gradient_edge(t)
    except Exception:  # pragma: no cover - defensive
        return None


def _will_execute(edge) -> bool:
    if edge is None:
        return True
    try:
        return bool(torch._C._will_engine_execute_node(edge.node))
    except Exception:  # pragma: no cover - outside a graph task
        return True


class MPMatmul(torch.autograd.Function):
    """y = a @ b, a:[M,K] (activation-like), b:[K,N] (weight-like), fp32 result.

    Backward with grad mode ON (a create_graph backward, i.e. C-phase B1):
      da = g @ b^T in spec.b1 mode through MPMatmul again (so B2 can differentiate it:
      its own backward uses dgrad for the activation-shaped and wgrad for the
      weight-shaped product); db only if the engine will actually use it (in B1 the
      gradient is taken wrt positions/strain only, so the weight-gradient GEMM is
      skipped, like the C++ CLinear*FwdNode).
    Backward with grad mode OFF (NC backward, C B2): plain GEMMs in dgrad / wgrad mode.
    """

    @staticmethod
    def forward(ctx, a, b, spec: Spec, tag: str, b_edge=None):
        ctx.save_for_backward(a, b)
        ctx.spec, ctx.tag, ctx.b_edge = spec, tag, b_edge
        y = raw_mm(a, b, spec.fwd)
        if COUNT:
            _STATS["calls"][tag] = _STATS["calls"].get(tag, 0) + 1
        return y

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        s = ctx.spec
        da = db = None
        if torch.is_grad_enabled():
            if ctx.needs_input_grad[0]:
                bt = b.t()
                da = MPMatmul.apply(g, bt, Spec(s.b1_mode, s.dgrad, s.wgrad, s.b1_mode),
                                    ctx.tag + ".b1", _edge(bt))
            if ctx.needs_input_grad[1] and _will_execute(ctx.b_edge):
                at = a.t()
                db = MPMatmul.apply(at, g, Spec(s.wgrad, s.dgrad, s.wgrad, s.b1_mode),
                                    ctx.tag + ".b1w", _edge(g))
        else:
            if ctx.needs_input_grad[0]:
                da = raw_mm(g, b.t(), s.dgrad)
            if ctx.needs_input_grad[1]:
                db = raw_mm(a.t(), g, s.wgrad)
        return da, db, None, None, None


def mp_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
              spec: Spec, tag: str = "?") -> torch.Tensor:
    """F.linear under `spec`; returns a fresh contiguous fp32 tensor. fp32 spec => F.linear."""
    if spec.is_fp32():
        return torch.nn.functional.linear(x, weight, bias)
    return policy_linear(x, weight, bias, spec, tag)


def policy_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                  spec: Spec, tag: str = "?") -> torch.Tensor:
    """Always routes through MPMatmul (also for fp32/'exact' specs)."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    wt = weight.t()
    y = MPMatmul.apply(x2, wt, spec, tag, _edge(wt))
    if bias is not None:
        y = torch.add(y, bias)
    return y.reshape(*shp[:-1], weight.shape[0])


def mp_matmul(a: torch.Tensor, b: torch.Tensor, spec: Spec, tag: str = "?") -> torch.Tensor:
    """2-D a@b under spec (for call sites that use torch.mm/addmm directly)."""
    if spec.is_fp32():
        return a @ b
    return MPMatmul.apply(a, b, spec, tag, _edge(b))


def stats() -> dict:
    return dict(_STATS)
