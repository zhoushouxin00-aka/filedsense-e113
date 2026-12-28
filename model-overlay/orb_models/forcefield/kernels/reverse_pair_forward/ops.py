"""Prepare the five exact NC reverse forward tensors for the existing paired VJP."""

from pathlib import Path

import torch

from ..reverse_neighborhood.ops import prepare_reverse
from ..reverse_pair_norm.ops import LiveCudaPairPlan, PairPlan, _TORCH_COMMIT, _plain
from ..shape_routes import record


def build(directory):
    from torch.utils.cpp_extension import load

    path = Path(directory).resolve(strict=True)
    return load(name="e113_reverse_pair_forward", sources=[str(Path(__file__).with_name("paired.cu"))],
                build_directory=str(path), extra_cuda_cflags=["-O3", "--ftz=false"], is_python_module=False)


def native(edge, baseline, weight, bias, cutoff, reverse, valid, eps=1e-5):
    packed, residual = prepare_reverse(edge, baseline, cutoff, reverse, valid, verified=True)
    normalized, mean, inverse = torch.ops.aten.native_layer_norm.default(packed, [512], weight, bias, eps)
    return packed, residual, normalized, mean, inverse


def _eligible(edge, baseline, weight, bias, cutoff, eps):
    rows = len(edge)
    return (edge.is_cuda and hasattr(torch.ops.e113_reverse_pair_forward, "launch")
            and torch.version.git_version == _TORCH_COMMIT and torch.cuda.get_device_capability(edge.device) == (12, 0)
            and not torch.is_autocast_enabled("cuda") and 0 < rows and rows * 512 < 2**31 and eps == 1e-5
            and edge.shape == baseline.shape == (rows, 256) and weight is not None and bias is not None
            and weight.shape == bias.shape == (512,) and cutoff.shape == (rows,)
            and all(_plain(value, edge.device) and value.data_ptr() % 16 == 0
                    for value in (edge, baseline, weight, bias)) and _plain(cutoff, edge.device))


@torch.no_grad()
def forward(edge, baseline, weight, bias, cutoff, plan, *, eps=1e-5):
    """Raw forward primitive for replay and the forward of a custom autograd node."""
    if type(plan) not in (PairPlan, LiveCudaPairPlan):
        raise ValueError("Expected the existing verified reverse pair plan")
    metadata = (plan.reverse, plan.valid) if plan.owners is None else (plan.reverse, plan.valid, plan.owners)
    if (len(plan.reverse) != len(edge) or any(value.device != edge.device
                                             or value._version != version
                                             for value, version in zip(metadata, plan.versions, strict=True))):
        raise ValueError("Reverse pair metadata changed or does not match the edge rows")
    if _eligible(edge, baseline, weight, bias, cutoff, eps):
        result = torch.ops.e113_reverse_pair_forward.launch(
            edge, baseline, weight, bias, cutoff, plan.reverse, plan.valid, plan.owners, eps)
        record("reverse_pair_forward", "F", "custom_kernel", "paired_layer_norm",
               (edge, baseline, weight, bias, cutoff, *metadata))
        return result
    record("reverse_pair_forward", "F", "native", "layout_guard", (edge, baseline, weight, bias, cutoff, *metadata))
    return native(edge, baseline, weight, bias, cutoff, plan.reverse, plan.valid, eps)
