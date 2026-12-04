"""Join the center and edge adjoints of one projected E113 attention bucket."""

from dataclasses import dataclass
from importlib.util import find_spec

import torch


_FEATURES = 256
_OFFSET_LIMIT = 2**31
_HAS_TRITON = find_spec("triton") is not None


def native_readout(output, positions):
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
    def forward(ctx, center, edges, plan, config):
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        _stable(plan)
        template = center if center is not None else edges
        if (not _supported_grad(center, (plan.rows, _FEATURES), template.device)
                or not _supported_grad(edges, (plan.positions.numel(), _FEATURES), template.device)):
            return native_adjoint(center, edges, plan)
        if template.is_cuda:
            from .triton_impl import launch_adjoint

            return launch_adjoint(center, edges, plan, config)
        return _torch_joint_adjoint(center, edges, plan)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None, None, None
        plan = ctx.plan
        _stable(plan)
        center = direction[:, 0] if ctx.needs_input_grad[0] else None
        edges = (direction.flatten(0, 1).index_select(0, plan.positions)
                 if ctx.needs_input_grad[1] else None)
        return center, edges, None, None


class _JointBucketReadout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, plan, config):
        ctx.set_materialize_grads(False)
        ctx.plan, ctx.config = plan, config
        plan.wait()
        return native_readout(output, plan.positions)

    @staticmethod
    def backward(ctx, center, edges):
        if not ctx.needs_input_grad[0] or (center is None and edges is None):
            return None, None, None
        return _ReadoutAdjoint.apply(center, edges, ctx.plan, ctx.config), None, None


def joint_bucket_readout(output, positions, *, plan=None, config=(8, 4)):
    """Keep the ordinary forward readout and opt into one-write B1 with a plan."""
    if (type(plan) is ReadoutPlan and positions is plan.positions and plan.stable()
            and type(output) is torch.Tensor and output.device == positions.device
            and output.dtype == torch.float32 and output.layout == torch.strided
            and output.shape == (plan.rows, plan.width, _FEATURES) and output.is_contiguous()
            and output.requires_grad and torch.is_grad_enabled()
            and not torch.is_autocast_enabled(output.device.type)
            and not output.is_conj() and not output.is_neg() and (not output.is_cuda or _HAS_TRITON)):
        return _JointBucketReadout.apply(output, plan, config)
    return native_readout(output, positions)
