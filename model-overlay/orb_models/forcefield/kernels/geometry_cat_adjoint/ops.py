"""One differentiable split for the two input slices of E113 geometry fusion."""

import torch


class _GeometryCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, initial, messages):
        ctx.set_materialize_grads(False)
        ctx.widths = initial.shape[-1], messages.shape[-1]
        return torch.cat((initial, messages), dim=-1)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None
        # Both branches are disjoint views of one adjoint. A single split
        # lets its own VJP concatenate their directions directly.
        first, second = upstream.split(ctx.widths, dim=-1)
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
        return _GeometryCat.apply(initial, messages)
    return torch.cat((initial, messages), dim=-1)
