"""Use the native SiLU forward and fuse its differentiable FP32 backward."""

from functools import partial
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded
from ..shape_routes import capture_site, enabled, record


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_HAS_TRITON = find_spec("triton") is not None
_activity = None


def _record(stage, x):
    if _activity is not None:
        _activity[x.shape[-1], stage] += 1


def _native_first(x, upstream):
    sigmoid = x.sigmoid()
    return (upstream * sigmoid) * (1.0 + x * (1.0 - sigmoid))


def _native_second(x, upstream, direction):
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        x = x if x.requires_grad else x.detach().requires_grad_()
        upstream = upstream if upstream.requires_grad else upstream.detach().requires_grad_()
        return torch.autograd.grad(_native_first(x, upstream), (x, upstream), direction, create_graph=create_graph)


def _plain(tensor, like):
    return (type(tensor) is torch.Tensor and tensor.device == like.device and tensor.dtype == torch.float32
            and tensor.is_contiguous() and not tensor.is_neg() and not tensor.is_conj() and not tensor._is_zerotensor())


def _native_output_backward(upstream, *, x, reason, site):
    record("c_silu_adjoint", "B1", "native", "torch_silu_autograd", (x, upstream),
           context=(reason, torch.is_grad_enabled()), site=site)


def _native_second_entry(directions, *, x, upstream, reason, site, output_nr):
    direction = directions[output_nr]
    if direction is not None:
        record("c_silu_adjoint", "B2", "native", "torch_silu_autograd_double", (x, upstream, direction),
               context=(reason, torch.is_grad_enabled()), site=site)


def _observe_native_second(grad_inputs, grad_outputs, *, x, reason, site):
    if not torch.is_grad_enabled():
        return
    first, = grad_inputs
    upstream, = grad_outputs
    node = None if first is None else first.grad_fn
    if node is not None:
        # The native SiLU B1 can create an ATen graph, with no dedicated B2 node.
        node.register_prehook(partial(_native_second_entry, x=x, upstream=upstream, reason=reason, site=site,
                                      output_nr=first.output_nr))


def _native_first_backward(direction, *, x, upstream, site):
    record("c_silu_adjoint", "B2", "custom_graph", "eager_silu_first_derivative",
           (x, upstream, direction), context=("upstream_layout", torch.is_grad_enabled()), site=site)


def _native_forward(x, reason, fn=None):
    site = capture_site()
    result = F.silu(x) if fn is None else fn(x)
    record("c_silu_adjoint", "F", "native", "torch_silu", (x,), context=(reason,), site=site)
    if site is not None and result.requires_grad:
        result.register_hook(partial(_native_output_backward, x=x, reason=reason, site=site))
        node = result.grad_fn
        if site and node is not None and node.name() == "SiluBackward0":
            node.register_hook(partial(_observe_native_second, x=x, reason=reason, site=site))
    return result


class _First(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, upstream, projected=None, audit_site=None):
        ctx.audit_site = capture_site() if audit_site is None else audit_site
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, upstream)
        _record("b1", x)
        if projected is not None:
            # Stage 1 supplies dY without an extra autograd input edge.
            result, = projected
            record("c_silu_adjoint", "B1", "delegated", "precomputed_silu_vjp",
                   (x, upstream, result), context=("projected",), site=ctx.audit_site or ())
            return result
        from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

        if x.is_cuda and x.numel() % 4 == 0 and ensure_c_pointwise_loaded():
            result = torch.ops.e113_c_pointwise_exact.silu_first(x, upstream)
        else:
            from .triton_impl import first

            result = first(x, upstream)
        record("c_silu_adjoint", "B1", "custom_kernel", "triton_silu_first", (x, upstream),
               context=("graph_building",), site=ctx.audit_site or ())
        return result

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            grads = (None, None)
        else:
            x, upstream = ctx.saved_tensors
            if torch.is_grad_enabled() or not _plain(direction, x):
                reason = "higher_order" if torch.is_grad_enabled() else "direction_layout"
                grads = _native_second(x, upstream, direction)
                record("c_silu_adjoint", "B2", "custom_graph", "eager_silu_second",
                       (x, upstream, direction), context=(reason,), site=ctx.audit_site or ())
            else:
                from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

                _record("b2", x)
                need_x, need_up = ctx.needs_input_grad[:2]
                if x.is_cuda and x.numel() % 4 == 0 and ensure_c_pointwise_loaded():
                    dx, dg = torch.ops.e113_c_pointwise_exact.silu_second(
                        x, upstream, direction, bool(need_x), bool(need_up)
                    )
                    grads = (dx if need_x else None, dg if need_up else None)
                else:
                    from .triton_impl import second

                    grads = second(x, upstream, direction, need_x, need_up)
                record("c_silu_adjoint", "B2", "custom_kernel", "triton_silu_second",
                       (x, upstream, direction), context=ctx.needs_input_grad[:2], site=ctx.audit_site or ())
        return grads + (None,) * (len(ctx.needs_input_grad) - 2)


class _SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projected=None):
        ctx.audit_site = capture_site()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x)
        _record("forward", x)
        if projected is None:
            record("c_silu_adjoint", "F", "native", "torch_silu", (x,), context=("custom_derivatives",))
            return F.silu(x)
        # The C W1 epilogue supplies a detached buffer in a non-Tensor
        # payload. Only x is a differentiable input to the SiLU node.
        result, = projected
        record("c_silu_adjoint", "F", "delegated", "precomputed_silu", (x, result), context=("projected",))
        return result

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            grad = None
        else:
            x, = ctx.saved_tensors
            site = ctx.audit_site or ()
            if not torch.is_grad_enabled():
                from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

                if _plain(upstream, x) and x.is_cuda and x.numel() % 4 == 0 and ensure_c_pointwise_loaded():
                    grad = torch.ops.e113_c_pointwise_exact.silu_first(x, upstream)
                else:
                    grad = torch.ops.aten.silu_backward.default(upstream, x)
                record("c_silu_adjoint", "B1", "native", "aten_silu_backward", (x, upstream),
                       context=("terminal",), site=site)
            elif not _plain(upstream, x):
                grad = _native_first(x, upstream)
                record("c_silu_adjoint", "B1", "custom_graph", "eager_silu_first", (x, upstream),
                       context=("upstream_layout",), site=site)
                if (ctx.audit_site is not None or enabled()) and grad.requires_grad:
                    grad.register_hook(partial(_native_first_backward, x=x, upstream=upstream, site=site))
            elif ctx.audit_site is not None or enabled():
                grad = _First.apply(x, upstream, None, site)
            else:
                grad = _First.apply(x, upstream)
        return grad if len(ctx.needs_input_grad) == 1 else (grad, None)


def silu(x):
    """Use the fused derivative chain on large measured FP32 matrices."""
    if not _HAS_TRITON or torch.version.git_version != _TORCH_COMMIT:
        return _native_forward(x, "runtime")
    if not _plain(x, x) or not x.is_cuda:
        return _native_forward(x, "tensor_layout_or_device")
    if x.ndim != 2 or x.shape[-1] not in (256, 512) or not 4096 <= x.numel() < 2**31:
        return _native_forward(x, "tensor_shape")
    if not x.requires_grad or not torch.is_grad_enabled() or torch.is_autocast_enabled("cuda"):
        return _native_forward(x, "autograd_or_autocast")
    if not enabled() and x.numel() % 4 == 0 and ensure_c_pointwise_loaded():
        return torch.ops.e113_c_pointwise_exact.silu_autograd(x)
    return _SiLU.apply(x)
