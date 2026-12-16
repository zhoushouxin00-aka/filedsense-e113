"""Attach the owned-bias producer at the frozen edge FeedForward gate."""

import atexit
from collections import Counter
from functools import cache
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from ..ffn_gate import triton_kernel
from ..ffn_gate_op import _GateBackward, _reference_backward, ffn_gate
from ..ffn_rms_residual.route import _dense
from ..reverse_silu_bias.runtime import _GLOBAL_HOOKS, _hooks_active, _native_method, _unsafe_tensor
from ..rms_norm_columns import TORCH_COMMIT
from ..shape_routes import enabled, record


NATIVE_COUNTS = ("paired_forward", "fused_backward", "native_backward", "owned_bias", "native_bias")


def register_incumbent():
    registration = torch.library.Library("e113_ffn_gate_bias_exact", "IMPL", "CompositeImplicitAutograd")
    registration.impl("incumbent_forward", triton_kernel.forward)

    def backward(projected, upstream):
        if upstream.layout != torch.strided:
            return _reference_backward(projected, upstream)
        return _GateBackward.apply(projected, upstream)

    registration.impl("incumbent_backward", backward)
    return registration


@cache
def _supported_device(device):
    props = torch.cuda.get_device_properties(device)
    blocks = props.multi_processor_count * (props.max_threads_per_multi_processor // 128)
    return (props.major, props.minor) == (12, 0) and (blocks + 7) // 8 == 165


@cache
def _load(library):
    torch.ops.load_library(str(library))
    if not torch._C._dispatch_has_kernel_for_dispatch_key("e113_ffn_gate_bias_exact::stage", "CUDA"):
        raise RuntimeError("Expected the CUDA edge gate and bias producer")
    operators = torch.ops.e113_ffn_gate_bias_exact
    if len(operators.counts()) != len(NATIVE_COUNTS):
        raise RuntimeError("Unexpected edge gate activity counters")
    return operators, register_incumbent()


def make(feed_forward_type, library, *, report=False):
    if torch.version.git_version != TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("The edge gate bias producer requires the pinned PyTorch CUDA build")
    operators, _ = _load(Path(library).resolve(strict=True))
    native_linear = _native_method(nn.Linear, ("return F.linear(input, self.weight, self.bias)",))
    counts = Counter()
    owner = os.getpid()

    use_fast_linear = os.getenv("E113_NC_TRY_RMS_NORM_COLUMNS") == "1"
    fast_mod = None
    if use_fast_linear:
        from ..rms_norm_columns.nc_fused_b1 import fast_linear_module

        fast_mod = fast_linear_module

    def fallback(ffn, value):
        proj = fast_mod(ffn.w_in, value) if fast_mod is not None else ffn.w_in(value)
        return ffn_gate(proj, ffn.standard_swiglu)

    def operation(ffn, value):
        first = ffn.w_in
        if (type(ffn) is not feed_forward_type or not ffn.training or ffn.standard_swiglu
                or type(first) is not nn.Linear or (first.in_features, first.out_features) != (256, 1024)):
            if enabled():
                record("nc_edge_gate_bias", "F", "delegated", "module_guard",
                       (value, getattr(first, "weight", None), getattr(first, "bias", None)))
            return fallback(ffn, value)
        counts["attempted"] += 1
        operands = value, first.weight, first.bias
        if (native_linear is None or getattr(first.forward, "__func__", None) is not native_linear
                or F.linear is not torch._C._nn.linear or not first.training or first._compiled_call_impl
                or any(name in vars(first) for name in ("_call_impl", "_wrapped_call_impl"))
                or _hooks_active(first) or _hooks_active(ffn)
                or any(getattr(module_hooks, name, None) for name in _GLOBAL_HOOKS)
                or type(value) is not torch.Tensor or not value.is_cuda or value.ndim != 2
                or not 1024 <= value.shape[0] <= 524288 or value.shape[1] != 256
                or not torch.is_grad_enabled() or torch.is_inference_mode_enabled()
                or torch.is_autocast_enabled("cuda")
                or (
                    torch.get_float32_matmul_precision() not in ("high", "highest")
                    if torch.backends.cuda.matmul.allow_tf32
                    else torch.get_float32_matmul_precision() != "highest"
                )
                or torch.compiler.is_compiling() or torch.autograd.forward_ad._current_level >= 0
                or torch._C._are_functorch_transforms_active() or torch._C._len_torch_function_stack()
                or is_in_torch_dispatch_mode() or torch.autograd.graph._allow_mutation_on_saved_tensors_enabled
                or torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
                or torch.cuda.current_device() != value.device.index or not _supported_device(value.device)
                or torch.cuda.is_current_stream_capturing()):
            record("nc_edge_gate_bias", "F", "delegated", "runtime_or_input_guard", operands)
            return fallback(ffn, value)
        weight, bias = first.weight, first.bias
        if (type(weight) is not nn.Parameter or type(bias) is not nn.Parameter
                or not weight.is_leaf or not bias.is_leaf or not bias.requires_grad
                or weight.shape != (1024, 256) or bias.shape != (1024,)
                or any(not _dense(tensor, value.device) or _unsafe_tensor(tensor)
                       for tensor in (value, weight, bias))):
            record("nc_edge_gate_bias", "F", "delegated", "parameter_or_tensor_layout", operands)
            return fallback(ffn, value)
        counts["accepted"] += 1
        audit = enabled()
        paired_before = operators.counts()[0] if audit else 0
        result = operators.linear_gate(value, weight, bias, True, 1)
        if audit:
            if operators.counts()[0] > paired_before:
                record("nc_edge_gate_bias", "F", "custom_graph", "owned_bias_graph", operands)
            else:
                record("nc_edge_gate_bias", "F", "delegated", "native_bias_graph", operands)
        return result

    if report:
        @atexit.register
        def report_activity():
            if os.getpid() == owner:
                native = dict(zip(NATIVE_COUNTS, operators.counts(), strict=True))
                fields = " ".join(f"{name}={value}" for name, value in
                                  {"attempted": counts["attempted"], "accepted": counts["accepted"], **native}.items())
                print(f"E113_NC_EDGE_GATE_BIAS rank={os.getenv('RANK', '0')} {fields}", flush=True)

    return operation
