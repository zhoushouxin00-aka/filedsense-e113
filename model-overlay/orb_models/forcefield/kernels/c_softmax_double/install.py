"""Production entry for the native fallback inside the C manual attention route."""

import atexit
from importlib.util import find_spec
import os

import torch

from ..c_manual_attention.ops import native_manual_attention
from ..shape_routes import record
from .ops import _TORCH_COMMIT, SoftmaxExperiment


def _eligible(q, k, v, bias, temperature, *, general_rows=False):
    if (
        not torch.is_grad_enabled()
        or type(temperature) not in (int, float)
        or temperature != 1.0
        or type(q) is not torch.Tensor
        or not q.is_cuda
        or q.ndim != 4
        or torch.is_autocast_enabled("cuda")
        or torch.backends.cuda.matmul.allow_tf32
    ):
        return False
    batch, heads, width, depth = q.shape
    if not (
        batch > 0
        and (heads, depth) == (8, 32)
        and (width > 0 if general_rows else 32 <= width < 128)
        and batch * heads * width * width < 2**31
    ):
        return False
    if not all(
        type(value) is torch.Tensor
        and value.device == q.device
        and value.dtype == torch.float32
        and value.layout == torch.strided
        and value.requires_grad
        and not value.is_neg()
        and not value.is_conj()
        and not value._is_zerotensor()
        for value in (q, k, v, bias)
    ):
        return False
    stride = (3 * width * heads * depth, depth, 3 * heads * depth, 1)
    return (
        all(value.shape == q.shape and value.stride() == stride for value in (q, k, v))
        and bias.shape == (batch, 1, width, width)
        and bias.is_contiguous()
    )


def _report_fields(counts):
    totals = dict(
        selected=0,
        stock_fallback=0,
        native_b1=0,
        fused_a2=0,
        general_a2=0,
        tiled_a2=0,
        joint_a2=0,
        native_a2=0,
        direct_b2=0,
        higher_a2=0,
        unused_a2=0,
    )
    names = {
        "eligible_forward": "selected",
        "stock_attention_fallback": "stock_fallback",
        "stock_forward_fallback": "stock_fallback",
        "native_b1": "native_b1",
        "cuda_fused": "fused_a2",
        "cuda_general": "general_a2",
        "cuda_tiled": "tiled_a2",
        "cuda_joint": "joint_a2",
        "native_probability": "native_a2",
        "native_direct_b2": "direct_b2",
        "higher_native": "higher_a2",
        "higher_reentry_native": "higher_a2",
        "unused_probability": "unused_a2",
    }
    widths = {}
    for (name, width), count in counts.items():
        if name in names:
            totals[names[name]] += count
        if name == "cuda_fused":
            widths[width] = count
    totals.update({f"w{width}_fused_a2": widths[width] for width in sorted(widths)})
    return " ".join(f"{name}={count}" for name, count in totals.items())


def make_native_fallback(phase, *, report=True, joint_rows=False, general_rows=False, tiled_rows=False):
    """Make a worker-local callable for the native branch of manual-deep."""
    if phase != "c":
        raise ValueError("Native softmax A2 fusion is available only for C")

    experiment = SoftmaxExperiment("cuda", joint_rows=joint_rows, general_rows=general_rows, tiled_rows=tiled_rows)
    runtime_supported = (
        torch.version.git_version == _TORCH_COMMIT and find_spec("triton") is not None
    )

    def native_fallback(q, k, v, bias, temperature):
        if runtime_supported and _eligible(q, k, v, bias, temperature, general_rows=general_rows):
            experiment.counts["eligible_forward", q.shape[2]] += 1
            return experiment.attention(q, k, v, bias, temperature)
        experiment.counts["stock_attention_fallback", None] += 1
        record("c_manual_fallback", "F", "native",
               "stock_runtime_guard" if runtime_supported else "stock_runtime_unavailable", (q, k, v, bias))
        return native_manual_attention(q, k, v, bias, temperature)

    if report:
        owner = os.getpid()

        @atexit.register
        def summary():
            if os.getpid() == owner:
                fields = _report_fields(experiment.counts)
                print(
                    f"E113_C_SOFTMAX_DOUBLE rank={os.getenv('RANK', '0')} {fields}",
                    flush=True,
                )

    return native_fallback
