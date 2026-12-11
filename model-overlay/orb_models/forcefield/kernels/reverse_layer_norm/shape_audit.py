"""Observe backward dispatch inside the frozen reverse LayerNorm libraries."""

from threading import local

import torch

from ..shape_routes import capture_site, enabled, record


def _dense_fp32(value):
    return (value is not None and value.layout == torch.strided and value.dtype == torch.float32
            and value.is_contiguous() and not value.is_neg() and not value.is_conj() and not value._is_zerotensor())


def _observe_double(node, packed, weight, grad, rows, *, site):
    state = local()
    extension_node = "ReverseNormBackward" in node.name()

    def before(_):
        if enabled() and rows is not None:
            state.rows = rows()

    def after(_, directions):
        if not enabled():
            return
        incoming = directions[0]
        operands = (packed, weight, grad, *directions)
        if rows is not None:
            initial = getattr(state, "rows", None)
            if initial is not None:
                del state.rows
            difference = None if initial is None else rows() - initial
            if difference == 1:
                record("reverse_layer_norm", "B2", "custom_kernel", "fused_rows", operands, site=site)
                return
            if difference != 0:
                record("reverse_layer_norm", "B2", "delegated", "ambiguous_row_counter", operands, site=site)
                return
        if (not extension_node or torch.is_grad_enabled() or not packed.is_cuda
                or any(direction is not None for direction in directions[1:])
                or not all(_dense_fp32(value) for value in (packed, weight, grad, incoming))
                or incoming.shape != packed.shape or grad.shape != packed.shape
                or not 0 < packed.numel() <= 2**31 - 1):
            record("reverse_layer_norm", "B2", "native", "native_double_backward", operands, site=site)
        elif rows is None or packed.numel() // 512 < 32 or any(
            value.data_ptr() % 16 for value in (packed, weight, grad, incoming)
        ):
            record("reverse_layer_norm", "B2", "custom_kernel", "unfused_row_finish", operands, site=site)
        else:
            record("reverse_layer_norm", "B2", "delegated", "uncounted_row_fallback", operands, site=site)

    node.register_prehook(before)
    node.register_hook(after)


def observe_layer_norm(output, packed, weight, bias, *, implementation, rows=None, terminal=None):
    """Attach audit-only hooks to native nodes without modifying their gradients."""
    site = capture_site()
    if site is None:
        return
    record("reverse_layer_norm", "F", "native", implementation, (packed, weight, bias), site=site)
    node = output.grad_fn
    if node is None:
        return
    state = local()

    def before(_):
        if enabled() and terminal is not None:
            state.terminal = tuple(counter() for counter in terminal)

    def after(gradients, upstream):
        if not enabled():
            return
        grad = upstream[0]
        operands = (packed, grad, weight, bias)
        if torch.is_grad_enabled():
            record("reverse_layer_norm", "B1", "native", "differentiable_layer_norm_vjp", operands, site=site)
            second = next((value.grad_fn for value in gradients if value is not None and value.grad_fn is not None
                           and ("ReverseNormBackward" in value.grad_fn.name()
                                or "NativeLayerNormBackwardBackward" in value.grad_fn.name())), None)
            if second is not None:
                _observe_double(second, packed, weight, grad, rows, site=site)
            return
        if terminal is not None:
            initial = getattr(state, "terminal", None)
            if initial is not None:
                del state.terminal
            difference = (None if initial is None else
                          tuple(counter() - base for counter, base in zip(terminal, initial, strict=True)))
            if difference == (1, 0):
                record("reverse_layer_norm", "B1", "custom_graph", "native_input_and_terminal_affine", operands,
                       site=site)
                record("norm_affine_small", "B1", "custom_kernel", "terminal_affine", operands, site=site)
                return
            if difference == (0, 1):
                record("norm_affine_small", "B1", "native", "terminal_guard", operands, site=site)
            else:
                record("norm_affine_small", "B1", "delegated", "ambiguous_terminal_counter", operands, site=site)
        record("reverse_layer_norm", "B1", "native", "terminal_layer_norm_vjp", operands, site=site)

    node.register_prehook(before)
    node.register_hook(after)
