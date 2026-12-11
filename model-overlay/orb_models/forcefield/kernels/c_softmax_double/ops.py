"""Keep native F, B1 and direct B2 and substitute only the native softmax A2 row VJP."""

from collections import Counter

import torch
from ..shape_routes import capture_site, record


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


def native_adjoint(grad, probability):
    return torch.ops.aten._softmax_backward_data.default(
        grad, probability, -1, probability.dtype
    )


def native_probability_adjoint(grad, probability, direction):
    sum_grad = (probability * grad).sum(-1, True)
    sum_direction = (probability * direction).sum(-1, True)
    return (grad * direction - sum_grad * direction) - grad * sum_direction


def emulate_reduce32(product):
    width = product.shape[-1]
    if not 32 <= width < 128:
        raise ValueError("Expected a 32-lane nonvectorized ATen reduction")
    padded = torch.nn.functional.pad(product, (0, 128 - width))
    lanes = padded.unflatten(-1, (4, 32))
    zero = torch.zeros_like(lanes[..., 0, :])
    total = zero + (zero + lanes[..., 0, :])
    for chunk in range(1, 4):
        total = total + (zero + lanes[..., chunk, :])
    for distance in (16, 8, 4, 2, 1):
        total = total[..., :distance] + total[..., distance : 2 * distance]
    return total


def emulate_probability_adjoint(grad, probability, direction):
    sum_grad = emulate_reduce32(probability * grad)
    sum_direction = emulate_reduce32(probability * direction)
    return (grad * direction - sum_grad * direction) - grad * sum_direction


def _dense_row_layout(probability, grad, direction):
    # R35 row sums use 32 x 16 threads. Require a dense row and enough rows to
    # obtain that block width without splitting one output across warps/CTAs.
    if (
        probability.ndim != 4
        or not 32 <= probability.shape[-1] < 128
        or probability.numel() // probability.shape[-1] < 16
        or probability.numel() >= 2**31
    ):
        return False
    return all(
        type(x) is torch.Tensor
        and x.dtype == torch.float32
        and x.device == probability.device
        and x.shape == probability.shape
        and x.is_contiguous()
        and not x.is_neg()
        and not x.is_conj()
        and not x._is_zerotensor()
        for x in (probability, grad, direction)
    )


def _cuda_row_layout(probability, grad, direction):
    return (
        probability.is_cuda
        and torch.version.git_version == _TORCH_COMMIT
        and not torch.is_autocast_enabled("cuda")
        and _dense_row_layout(probability, grad, direction)
    )


def _joint_shape(probability):
    width = probability.shape[-1]
    return 79 <= width <= 96 or (50 <= width <= 64 and probability.numel() >= 8_000_000)


class _SoftmaxLineage:
    def __init__(self):
        self.higher_seen = False
        self.audit_site = capture_site()


class _FirstAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, probability, policy, lineage):
        ctx.save_for_backward(grad, probability)
        ctx.policy = policy
        ctx.lineage = lineage
        ctx.set_materialize_grads(False)
        record("c_softmax", "B1", "native", "aten_adjoint", (grad, probability), site=lineage.audit_site)
        return native_adjoint(grad, probability)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None, None, None
        grad, probability = ctx.saved_tensors
        need_grad, need_probability = ctx.needs_input_grad[:2]
        policy = ctx.policy
        creating_graph = torch.is_grad_enabled()
        site = ctx.lineage.audit_site
        if creating_graph:
            ctx.lineage.higher_seen = True
        width = probability.shape[-1]
        if policy.record_layout:
            key = (width, grad.stride(), probability.stride(), direction.stride())
            policy.layouts[key] += 1
        if (policy.joint_rows and need_grad and need_probability and not ctx.lineage.higher_seen
                and _joint_shape(probability) and _cuda_row_layout(probability, grad, direction)):
            from .joint_kernel import launch_joint

            grad_result, probability_result = launch_joint(grad, probability, direction)
            policy.counts["cuda_joint", width] += 1
            record("c_softmax_probability", "B2", "custom_kernel", "joint_adjoint",
                   (grad, probability, direction), site=site)
            return grad_result, probability_result, None, None
        grad_result = native_adjoint(direction, probability) if need_grad else None
        if need_grad:
            record("c_softmax_upstream", "B2", "native", "aten_adjoint", (grad, probability, direction),
                   site=site)
        probability_result = None
        if need_probability:
            if creating_graph:
                policy.counts["higher_native", width] += 1
                record("c_softmax_probability", "B2", "native", "higher_order", (grad, probability, direction),
                       site=site)
                probability_result = native_probability_adjoint(
                    grad, probability, direction
                )
            elif ctx.lineage.higher_seen:
                # An earlier create_graph=True application can be traversed
                # again by a terminal third derivative with grad mode disabled.
                policy.counts["higher_reentry_native", width] += 1
                record("c_softmax_probability", "B2", "native", "higher_reentry", (grad, probability, direction),
                       site=site)
                probability_result = native_probability_adjoint(
                    grad, probability, direction
                )
            elif policy.mode == "cuda" and _cuda_row_layout(
                probability, grad, direction
            ):
                if policy.tiled_rows:
                    from .rows_tiled import launch_probability_adjoint

                    counter, implementation = "cuda_tiled", "tiled_rows"
                else:
                    from .rows import launch_probability_adjoint

                    counter, implementation = "cuda_fused", "fused_rows"
                policy.counts[counter, width] += 1
                record("c_softmax_probability", "B2", "custom_kernel", implementation,
                       (grad, probability, direction), site=site)
                probability_result = launch_probability_adjoint(
                    grad, probability, direction
                )
            elif policy.general_rows and probability.is_cuda:
                from .general_rows import eligible, launch_probability_adjoint

                if eligible(grad, probability, direction):
                    policy.counts["cuda_general", width] += 1
                    record("c_softmax_probability", "B2", "custom_kernel", "general_rows",
                           (grad, probability, direction), site=site)
                    probability_result = launch_probability_adjoint(grad, probability, direction)
                else:
                    policy.counts["native_probability", width] += 1
                    record("c_softmax_probability", "B2", "native", "general_rows_layout",
                           (grad, probability, direction), site=site)
                    probability_result = native_probability_adjoint(grad, probability, direction)
            elif (
                policy.mode == "emulate"
                and probability.device.type == "cpu"
                and 32 <= width < 128
            ):
                policy.counts["cpu_emulated_cuda_tree", width] += 1
                record("c_softmax_probability", "B2", "custom_graph", "emulated_rows", (grad, probability, direction),
                       site=site)
                probability_result = emulate_probability_adjoint(
                    grad, probability, direction
                )
            else:
                policy.counts["native_probability", width] += 1
                record("c_softmax_probability", "B2", "native", "layout_or_mode", (grad, probability, direction),
                       site=site)
                probability_result = native_probability_adjoint(
                    grad, probability, direction
                )
        else:
            policy.counts["unused_probability", width] += 1
        return grad_result, probability_result, None, None


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, policy):
        record("c_softmax", "F", "native", "aten_softmax", (logits,))
        probability = torch.ops.aten._softmax.default(logits, -1, False)
        ctx.save_for_backward(probability)
        ctx.policy = policy
        ctx.lineage = _SoftmaxLineage()
        ctx.set_materialize_grads(False)
        return probability

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None, None
        (probability,) = ctx.saved_tensors
        width = probability.shape[-1]
        if torch.is_grad_enabled():
            if ctx.lineage.higher_seen:
                ctx.policy.counts["higher_softmax_native", width] += 1
                record("c_softmax", "B1", "native", "higher_order", (grad, probability),
                       site=ctx.lineage.audit_site)
                return native_adjoint(grad, probability), None
            ctx.policy.counts["native_b1", width] += 1
            return _FirstAdjoint.apply(grad, probability, ctx.policy, ctx.lineage), None
        ctx.policy.counts["native_direct_b2", width] += 1
        record("c_softmax", "B1", "native", "aten_terminal_adjoint", (grad, probability),
               site=ctx.lineage.audit_site)
        return native_adjoint(grad, probability), None


class SoftmaxExperiment:
    def __init__(self, mode, *, record_layout=False, joint_rows=False, general_rows=False, tiled_rows=False):
        if mode not in {"native", "emulate", "cuda"}:
            raise ValueError("Choose native, emulate or cuda")
        if (joint_rows or general_rows or tiled_rows) and mode != "cuda":
            raise ValueError("The selected row kernels require CUDA mode")
        self.mode = mode
        self.counts = Counter()
        self.record_layout = record_layout
        self.joint_rows = joint_rows
        self.general_rows = general_rows
        self.tiled_rows = tiled_rows
        self.layouts = Counter()

    def __call__(self, logits):
        if (
            type(logits) is not torch.Tensor
            or logits.ndim != 4
            or logits.dtype != torch.float32
            or (not self.general_rows and not 32 <= logits.shape[-1] < 128)
            or not logits.is_contiguous()
            or torch.is_autocast_enabled(logits.device.type)
        ):
            self.counts["stock_forward_fallback", None] += 1
            record("c_softmax", "F", "native", "runtime_guard", (logits,))
            return logits.softmax(-1)
        return _Softmax.apply(logits, self)

    def attention(self, q, k, v, bias, temperature):
        # Matches the native fallback. Manual-deep and ragged routes remain
        # outside this experiment and should keep their current dispatch.
        logits = (q @ k.transpose(-2, -1)) / (k.shape[-1] ** 0.5 * temperature)
        return self(logits + bias) @ v
