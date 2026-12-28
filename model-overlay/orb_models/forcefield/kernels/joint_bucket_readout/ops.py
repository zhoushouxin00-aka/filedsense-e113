"""Join the center and edge adjoints of one projected E113 attention bucket."""

from dataclasses import dataclass
from importlib.util import find_spec

import torch

from ..shape_routes import capture_site, record


_FEATURES = 256
_OFFSET_LIMIT = 2**31
_HAS_TRITON = find_spec("triton") is not None


def native_readout(output, positions):
    if (output.is_cuda and output.is_contiguous() and output.dtype == torch.float32
            and output.shape[-1] == _FEATURES and positions.is_cuda and positions.is_contiguous()
            and positions.dtype == torch.int64):
        from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

        if ensure_c_pointwise_loaded():
            return output[:, 0], torch.ops.e113_c_pointwise_exact.bucket_unpack_edges_d256(output, positions)
    return output[:, 0], output.flatten(0, 1).index_select(0, positions)


@dataclass(frozen=True, eq=False)
class ReadoutPlan:
    rows: int
    width: int
    positions: torch.Tensor
    inverse: torch.Tensor
    versions: tuple[int, int]
    producer_stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None

    def stable(self):
        return self.versions == (self.positions._version, self.inverse._version)

    def wait(self):
        if self.ready is not None:
            stream = torch.cuda.current_stream(self.positions.device)
            if stream != self.producer_stream:
                stream.wait_event(self.ready)
                self.positions.record_stream(stream)
                self.inverse.record_stream(stream)


def validate_positions(rows, width, positions):
    """Check the producer's unique, non-center, in-bounds positions offline."""
    host = positions.detach().cpu()
    if (host.ndim != 1 or host.dtype != torch.int64 or host.numel() == 0
            or torch.any(host < 0) or torch.any(host >= rows * width)
            or torch.any(host.remainder(width) == 0)
            or host.unique().numel() != host.numel()):
        raise ValueError("Expected a unique non-center slot for each edge")


def prepare_readout(rows, width, positions, *, verified=False):
    """Create one immutable lookup per bucket in verified S or D metadata."""
    if (not verified or type(rows) is not int or type(width) is not int
            or rows <= 0 or width <= 1 or rows * width * _FEATURES >= _OFFSET_LIMIT
            or type(positions) is not torch.Tensor or positions.ndim != 1
            or positions.dtype != torch.int64 or not positions.is_contiguous()
            or not 0 < positions.numel() <= rows * (width - 1)
            or positions.device.type not in {"cpu", "cuda"} or positions.is_inference()
            or torch.is_inference_mode_enabled()):
        return None
    if not positions.is_cuda:
        validate_positions(rows, width, positions)
    ids = torch.arange(positions.numel(), dtype=torch.int32, device=positions.device)
    inverse = ids.new_full((rows * width,), -1).index_copy_(0, positions, ids)
    stream = torch.cuda.current_stream(positions.device) if positions.is_cuda else None
    return ReadoutPlan(rows, width, positions, inverse,
                       (positions._version, inverse._version), stream,
                       stream.record_event() if stream is not None else None)


def _supported_grad(grad, size, device):
    return (grad is None or (type(grad) is torch.Tensor and grad.shape == size
            and grad.device == device and grad.dtype == torch.float32
            and grad.layout == torch.strided and not grad.is_conj() and not grad.is_neg()
            and sum(max(0, n - 1) * s for n, s in zip(grad.shape, grad.stride())) < _OFFSET_LIMIT))


def native_adjoint(center, edges, plan):
    template = center if center is not None else edges
    shape = plan.rows, plan.width, _FEATURES
    center_part = edge_part = None
    if center is not None:
        center_part = template.new_zeros(shape)
        center_part[:, 0].copy_(center)
    if edges is not None:
        edge_part = template.new_zeros((plan.rows * plan.width, _FEATURES))
        edge_part.index_add_(0, plan.positions, edges)
        edge_part = edge_part.view(shape)
    if edge_part is None:
        return center_part
    return edge_part if center_part is None else center_part + edge_part


def _torch_joint_adjoint(center, edges, plan):
    """Use the same writes and FP32 signed-zero rules as the one-pass kernel."""
    template = center if center is not None else edges
    output = template.new_zeros((plan.rows, plan.width, _FEATURES))
    if center is not None:
        values = center if edges is None else center + 0.0
        output[:, 0].copy_(values)
    if edges is not None:
        output.flatten(0, 1).index_copy_(0, plan.positions, edges + 0.0)
    return output


def _stable(plan):
    if not plan.stable():
        raise RuntimeError("The verified E113 bucket positions changed after forward")
    plan.wait()


class _ReadoutAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, edges, plan, config, site="joint_bucket_readout", origin=None):
        ctx.set_materialize_grads(False)
        ctx.plan, ctx.site = plan, site
        ctx.origin = (capture_site() or ()) if origin is None else origin
        _stable(plan)
        template = center if center is not None else edges
        stage = "B1" if site == "joint_bucket_readout" else "B2"
        tensors = center, edges, plan.positions
        shape = plan.rows, plan.width
        if (not _supported_grad(center, (plan.rows, _FEATURES), template.device)
                or not _supported_grad(edges, (plan.positions.numel(), _FEATURES), template.device)):
            record(site, stage, "native", "gradient_layout", tensors, context=shape, site=origin)
            return native_adjoint(center, edges, plan)
        if template.is_cuda:
            from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

            if ensure_c_pointwise_loaded():
                output = torch.ops.e113_c_pointwise_exact.bucket_pack_d256(
                    center, edges, plan.inverse, plan.rows, plan.width, True
                )
            else:
                from .triton_impl import launch_adjoint

                output = launch_adjoint(center, edges, plan, config)
            record(site, stage, "custom_kernel", "join_verified", tensors, context=(*shape, *config), site=origin)
            return output
        record(site, stage, "native", "backend", tensors, context=shape, site=origin)
        return _torch_joint_adjoint(center, edges, plan)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return (None,) * len(ctx.needs_input_grad)
        plan = ctx.plan
        _stable(plan)
        center = direction[:, 0] if ctx.needs_input_grad[0] else None
        edges = (direction.flatten(0, 1).index_select(0, plan.positions)
                 if ctx.needs_input_grad[1] else None)
        if ctx.site == "joint_bucket_readout":
            record(ctx.site, "B2", "native", "readout_transpose", (direction, plan.positions),
                   context=ctx.needs_input_grad[:2], site=ctx.origin)
        return (center, edges, None, None, None, None)[:len(ctx.needs_input_grad)]


class _JointBucketReadout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, plan, config, site="joint_bucket_readout", origin=None):
        ctx.set_materialize_grads(False)
        ctx.plan, ctx.config, ctx.site = plan, config, site
        ctx.origin = (capture_site() or ()) if origin is None else origin
        plan.wait()
        return native_readout(output, plan.positions)

    @staticmethod
    def backward(ctx, center, edges):
        if not ctx.needs_input_grad[0] or (center is None and edges is None):
            return (None,) * len(ctx.needs_input_grad)
        output = _ReadoutAdjoint.apply(center, edges, ctx.plan, ctx.config, ctx.site, ctx.origin)
        return (output, None, None, None, None)[:len(ctx.needs_input_grad)]


def joint_bucket_readout(output, positions, *, plan=None, config=(8, 4)):
    """Keep the ordinary forward readout and opt into one-write B1 with a plan."""
    tensors = output, positions
    if type(plan) is not ReadoutPlan or positions is not plan.positions or not plan.stable():
        reason = "plan_unavailable_or_stale"
    elif (type(output) is not torch.Tensor or output.device != positions.device
          or output.dtype != torch.float32 or output.layout != torch.strided
          or output.shape != (plan.rows, plan.width, _FEATURES) or not output.is_contiguous()
          or output.is_conj() or output.is_neg()):
        reason = "output_layout"
    elif not output.requires_grad or not torch.is_grad_enabled():
        reason = "autograd"
    elif torch.is_autocast_enabled(output.device.type) or (output.is_cuda and not _HAS_TRITON):
        reason = "precision_or_backend"
    else:
        result = _JointBucketReadout.apply(output, plan, config, "joint_bucket_readout")
        record("joint_bucket_readout", "F", "native", "readout_with_verified_adjoint", tensors)
        return result
    record("joint_bucket_readout", "F", "native", reason, tensors)
    return native_readout(output, positions)
