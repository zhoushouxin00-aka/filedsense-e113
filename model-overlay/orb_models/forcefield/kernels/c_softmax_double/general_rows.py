"""Shape-general terminal probability adjoint with the native row sums."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=("count",))
def _probability_products(Grad, Probability, Direction, ForGrad, ForDirection, count, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    active = index < count
    probability = tl.load(Probability + index, active, other=0.0)
    grad = tl.load(Grad + index, active, other=0.0)
    direction = tl.load(Direction + index, active, other=0.0)
    tl.store(ForGrad + index, probability * grad, active)
    tl.store(ForDirection + index, probability * direction, active)


@triton.jit(do_not_specialize=("count", "width"))
def _probability_epilogue(Grad, Direction, GradSum, DirectionSum, Output, count, width, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    active = index < count
    row = index // width
    grad = tl.load(Grad + index, active, other=0.0)
    direction = tl.load(Direction + index, active, other=0.0)
    grad_sum = tl.load(GradSum + row, active, other=0.0)
    direction_sum = tl.load(DirectionSum + row, active, other=0.0)
    value = (grad * direction - grad_sum * direction) - grad * direction_sum
    tl.store(Output + index, value, active)


def eligible(grad, probability, direction):
    return (type(probability) is torch.Tensor and probability.is_cuda
            and probability.ndim >= 1 and probability.numel() < 2**31
            and all(type(t) is torch.Tensor and t.dtype == torch.float32 and t.layout == torch.strided
                    and t.device == probability.device and t.shape == probability.shape and t.is_contiguous()
                    and not t.is_neg() and not t.is_conj() and not t._is_zerotensor()
                    for t in (grad, probability, direction)))


def launch_probability_adjoint(grad, probability, direction):
    """Use a common elementwise kernel for all dense FP32 row lengths."""
    if not eligible(grad, probability, direction):
        raise ValueError("Expected matching contiguous CUDA FP32 rows.")
    result = torch.empty_like(grad)
    count = grad.numel()
    if count == 0:
        return result
    block = 256
    grid = (triton.cdiv(count, block),)
    left, right = torch.empty_like(grad), torch.empty_like(direction)
    with torch.cuda.device(grad.device):
        _probability_products[grid](
            grad, probability, direction, left, right, count, block, enable_fp_fusion=False,
        )
        grad_sum = left.sum(dim=-1, keepdim=True)
        direction_sum = right.sum(dim=-1, keepdim=True)
        _probability_epilogue[grid](
            grad, direction, grad_sum, direction_sum, result, count, grad.size(-1), block, enable_fp_fusion=False,
        )
    return result
