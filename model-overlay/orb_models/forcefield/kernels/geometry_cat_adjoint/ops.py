"""One differentiable split for the two input slices of E113 geometry fusion."""

from functools import partial

import torch
from ..shape_routes import capture_site, record


def _record_split_vjp(grad_inputs, grad_outputs, *, site, widths):
    record("geometry_cat", "B2", "native", "aten_split_vjp", (*grad_outputs, *grad_inputs),
           context=widths, site=site)


class _GeometryCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, initial, messages):
        ctx.set_materialize_grads(False)
        ctx.widths = initial.shape[-1], messages.shape[-1]
        ctx.origin = capture_site()
        return torch.cat((initial, messages), dim=-1)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None
        # Both branches are disjoint views of one adjoint. A single split
        # lets its own VJP concatenate their directions directly.
        first, second = upstream.split(ctx.widths, dim=-1)
        record("geometry_cat", "B1", "custom_graph", "shared_split", (upstream,),
               context=ctx.widths, site=ctx.origin or ())
        if ctx.origin is not None:
            node = first.grad_fn
            if node is not None and node.name() == "SplitWithSizesBackward0":
                node.register_hook(partial(_record_split_vjp, site=ctx.origin, widths=ctx.widths))
        return (first if ctx.needs_input_grad[0] else None,
                second if ctx.needs_input_grad[1] else None)


def geometry_cat(initial, messages):
    """Keep the G forward pack and share the input-slice autograd node."""
    if (type(initial) is torch.Tensor and type(messages) is torch.Tensor
            and initial.ndim == 2 and initial.shape[-1] == 256 and initial.shape == messages.shape
            and initial.device == messages.device and initial.device.type in {"cpu", "cuda"}
            and initial.dtype == messages.dtype == torch.float32
            and initial.layout == messages.layout == torch.strided
            and torch.is_grad_enabled() and not torch.is_autocast_enabled(initial.device.type)):
        record("geometry_cat", "F", "custom_graph", "shared_split_adjoint", (initial, messages))
        return _GeometryCat.apply(initial, messages)
    record("geometry_cat", "F", "native", "runtime_guard", (initial, messages))
    return torch.cat((initial, messages), dim=-1)
