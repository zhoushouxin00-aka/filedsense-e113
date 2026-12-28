"""Reuse the bucket readout adjoints on the already-gathered attention inputs."""

from functools import cache

import torch

from ..joint_bucket_readout.ops import (
    ReadoutPlan, _JointBucketReadout, _HAS_TRITON, _supported_grad,
)
from ..shape_routes import capture_site, enabled, record


def _native_pad(compact, positions, rows, width):
    return compact.new_zeros((rows * width, compact.shape[1])).index_copy(
        0, positions, compact).reshape(rows, width, compact.shape[1])


def _native_finish(center, padded):
    return torch.cat((center[:, None], padded[:, 1:]), dim=1)


def native_bucket_inputs(compact, positions, rows, width, project_centers):
    padded = _native_pad(compact, positions, rows, width)
    return _native_finish(project_centers(), padded)


@cache
def _native_center_is_view():
    # CatBackward has used both compact and view gradients across PyTorch
    # releases. Detect the native layout once and keep the GEMM input the same.
    with torch.enable_grad():
        center = torch.zeros((2, 256), dtype=torch.float32, device="cpu", requires_grad=True)
        compact = torch.zeros_like(center, requires_grad=True)
        positions = torch.tensor([1, 4], dtype=torch.long, device="cpu")
        tokens = native_bucket_inputs(compact, positions, 2, 3, lambda: center)
        direction = torch.zeros_like(tokens, requires_grad=True)
        center_grad, _ = torch.autograd.grad(tokens, (center, compact), direction, create_graph=True)
    return center_grad.stride() == direction[:, 0].stride()


class _BucketInputAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, compact, padded, plan, config):
        ctx.plan, ctx.config = plan, config
        ctx.origin = capture_site() or ()
        ctx.center_is_view = _native_center_is_view()
        ctx.set_materialize_grads(False)
        if padded is None:
            from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

            plan.wait()
            if center.is_cuda and ensure_c_pointwise_loaded():
                return torch.ops.e113_c_pointwise_exact.bucket_pack_d256(
                    center, compact, plan.inverse, plan.rows, plan.width, False
                )
            padded = _native_pad(compact, plan.positions, plan.rows, plan.width)
        return _native_finish(center, padded)

    @staticmethod
    def backward(ctx, grad_tokens):
        if grad_tokens is None:
            return None, None, None, None, None
        plan = ctx.plan
        if not plan.stable():
            raise RuntimeError("The verified E113 bucket positions changed after forward")
        plan.wait()
        if all(ctx.needs_input_grad[:2]):
            center, compact = _JointBucketReadout.apply(
                grad_tokens, plan, ctx.config, "bucket_input_adjoint", ctx.origin,
            )
            implementation = "readout_with_verified_second"
        elif ctx.needs_input_grad[0]:
            center, compact = grad_tokens[:, 0], None
            implementation = "center_only"
        else:
            center, compact = None, grad_tokens.flatten(0, 1).index_select(0, plan.positions)
            implementation = "edges_only"
        if center is not None and not ctx.center_is_view:
            center = center.contiguous()
        record("bucket_input_adjoint", "B1", "native", implementation, (grad_tokens, plan.positions),
               context=(ctx.center_is_view,), site=ctx.origin)
        return center, compact, None, None, None


def _route_allowed(center, compact, positions, rows, width, plan):
    return (type(plan) is ReadoutPlan and plan.positions is positions and plan.stable()
            and (plan.rows, plan.width) == (rows, width)
            and (center.requires_grad or compact.requires_grad) and torch.is_grad_enabled()
            and (not compact.is_cuda or _HAS_TRITON)
            and not torch.is_autocast_enabled(compact.device.type)
            and _supported_grad(center, (rows, 256), compact.device)
            and _supported_grad(compact, (positions.numel(), 256), positions.device))


def finish_bucket_inputs(center, compact, padded, positions, *, plan=None, config=(8, 4)):
    """Consume the already-issued native padding (or None for direct C++ pack) and center projection."""
    if padded is None:
        if type(plan) is ReadoutPlan:
            rows, width = plan.rows, plan.width
        else:
            raise ValueError("Direct bucket input packing requires a valid ReadoutPlan")
        tensors = center, compact, positions
    else:
        rows, width = padded.shape[:2]
        tensors = padded, center, compact, positions
    if not _route_allowed(center, compact, positions, rows, width, plan):
        if padded is None:
            padded = _native_pad(compact, positions, rows, width)
        if enabled():
            if (type(plan) is not ReadoutPlan or plan.positions is not positions or not plan.stable()
                    or (plan.rows, plan.width) != (rows, width)):
                reason = "plan_unavailable_or_mismatch"
            elif not (center.requires_grad or compact.requires_grad) or not torch.is_grad_enabled():
                reason = "autograd"
            elif torch.is_autocast_enabled(compact.device.type) or (compact.is_cuda and not _HAS_TRITON):
                reason = "precision_or_backend"
            else:
                reason = "tensor_layout"
            record("bucket_input_adjoint", "F", "native", reason, tensors)
        return _native_finish(center, padded)
    # The compact rows still own their original edges.index_select gradient.
    # The detached view prevents the old local pad graph from retaining a second route.
    result = _BucketInputAdjoint.apply(
        center, compact, None if padded is None else padded.detach(), plan, config
    )
    record("bucket_input_adjoint", "F", "custom_kernel" if padded is None else "native",
           "direct_pack_d256" if padded is None else "cat_with_verified_adjoint", tensors)
    return result


def bucket_inputs(compact, positions, rows, width, project_centers, *, plan=None, config=(8, 4)):
    """Retain the original padding, projection and concatenation issue order."""
    if type(plan) is ReadoutPlan and positions is plan.positions and plan.stable():
        plan.wait()
    padded = _native_pad(compact, positions, rows, width)
    center = project_centers()
    return finish_bucket_inputs(center, compact, padded, positions, plan=plan, config=config)
