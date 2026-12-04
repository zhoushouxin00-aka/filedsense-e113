"""Reference for the derivative of pinned CUDA RMSNorm."""

import torch
from torch.nn import functional as F


def first_vjp(upstream, x, weight, inv_rms, needs_x=True, needs_weight=True):
    inv_rms = inv_rms.reshape(*x.shape[:-1], 1)
    grad_x = grad_weight = None
    if needs_x:
        grad_scaled = upstream * weight
        cross_sum = (x * grad_scaled).sum(dim=-1, keepdim=True)
        grad_x = inv_rms * grad_scaled - ((x * inv_rms.pow(3)) / x.shape[-1]) * cross_sum
    if needs_weight:
        grad_weight = (upstream * (x * inv_rms)).sum(dim=tuple(range(x.ndim - 1)))
    return grad_x, grad_weight


def higher_vjp(x, weight, upstream, dx_direction, weight_direction, eps):
    """Recreate PyTorch's derivative graph for uncommon layouts or gradgradgrad."""
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        variables = tuple(t if t.requires_grad else t.detach().requires_grad_()
                          for t in (x, weight, upstream))
        inputs, scale, grad = variables
        output = F.rms_norm(inputs, [x.shape[-1]], scale, eps)
        first = torch.autograd.grad(output, (inputs, scale), grad, create_graph=True)
        active = [(value, direction) for value, direction in zip(first, (dx_direction, weight_direction), strict=True)
                  if direction is not None]
        values, directions = zip(*active, strict=True)
        return torch.autograd.grad(values, variables, directions, create_graph=create_graph, allow_unused=True)
