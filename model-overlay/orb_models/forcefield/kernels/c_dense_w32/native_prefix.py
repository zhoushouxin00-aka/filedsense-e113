"""W32 experiment that retains the native score graph and reuses its prefix plan."""

from functools import partial

import torch

from ..shape_routes import capture_site, observe_gradient, record


def _observe_value_adjoint(grad_inputs, grad_outputs, *, site, geometry, strict_bmm):
    grad_inputs = grad_inputs[:2]
    if all(gradient is None for gradient in grad_inputs):
        return
    creating_graph = torch.is_grad_enabled()
    route, implementation = ("custom_graph", "strict_bmm") if strict_bmm else ("native", "aten_bmm")
    record("c_w32_native_prefix_value", "B1", route, implementation, (*grad_outputs, *grad_inputs),
           context=(*geometry, creating_graph), site=site)
    if creating_graph:
        for operand, gradient in zip(("probability", "value"), grad_inputs, strict=True):
            observe_gradient(gradient, "c_w32_native_prefix", "B2", "custom_graph", "value_adjoint_entry",
                             site=site, context=(*geometry, operand))


def _observe_value_product(product, *, site, geometry):
    # Tensor hooks on P or V would also see their use as saved operands in B2.
    node = product.grad_fn
    while node is not None and node.name() in ("UnsafeViewBackward0", "ViewBackward0", "ReshapeAliasBackward0"):
        (node, _), = node.next_functions
    if node is not None and node.name() in ("BmmBackward0", "_StrictBmmBackward"):
        node.register_hook(partial(_observe_value_adjoint, site=site, geometry=geometry,
                                   strict_bmm=node.name() == "_StrictBmmBackward"))


def attention(qkv, key_bias, padding, lengths, live, *, mask_materialization=False, packed_prefix=False,
              fuse_prefix_adjoint=False, strict_bmm=False, vector_bmm=None, probability_fn=None,
              paired_adjoint=None):
    """Evaluate verified prefix buckets using explicit dense FP32 PyTorch math."""
    batch, width = key_bias.shape
    real = torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]
    packed_prefix = packed_prefix and width == 32
    if packed_prefix:
        from .native_prefix_pack import eligible, pack_prefix

        packed_prefix = eligible(qkv, padding, lengths)
    if packed_prefix:
        q, kt, v = pack_prefix(qkv, padding, lengths, real, fuse_adjoint=fuse_prefix_adjoint)
    else:
        padding_qkv = torch.cat((torch.zeros_like(padding[:1]), padding))
        if mask_materialization:
            dense = torch.where(real.flatten()[:, None, None, None], qkv, padding_qkv)
        else:
            dense = padding_qkv.expand_as(qkv).index_copy(0, live, qkv.index_select(0, live))
        q, k, v = dense.reshape(batch, width, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind()
        kt = k.transpose(-1, -2)
    bias = torch.where(real, key_bias, key_bias.detach())[:, None, None, :]
    use_strict_bmm = strict_bmm and width == 32
    if use_strict_bmm:
        from .strict_bmm import dense_product

        scores = dense_product(q, kt, vector_bmm=vector_bmm, paired_adjoint=paired_adjoint)
    else:
        scores = q @ kt
    logits = scores / (32**0.5) + bias
    probability = logits.softmax(-1) if probability_fn is None else probability_fn(logits)
    if use_strict_bmm:
        product = dense_product(probability, v, vector_bmm=vector_bmm, paired_adjoint=paired_adjoint)
    else:
        product = probability @ v
    output = product.permute(0, 2, 1, 3)
    if mask_materialization:
        result = torch.where(real[..., None, None], output, 0.0).reshape(-1, 8, 32)
    else:
        flat = output.reshape(-1, 8, 32)
        result = flat.new_zeros(flat.shape).index_copy_(0, live, flat.index_select(0, live))
    site = capture_site()
    if site is not None:
        prefix = "where_mask" if mask_materialization else "index_copy"
        if packed_prefix:
            prefix = "packed_planes"
        geometry = batch, width, prefix
        record("c_w32_native_prefix", "F", "custom_graph", "prefix_attention",
               (qkv, key_bias, padding, lengths, live), context=geometry, site=site)
        observe_gradient(result, "c_w32_native_prefix", "B1", "custom_graph", "output_adjoint",
                         site=site, context=geometry)
        _observe_value_product(product, site=site, geometry=geometry)
    return result
