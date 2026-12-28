"""Guard the optional NC ReverseFusion MLP path without patching any modules."""

import ast
import atexit
from collections import Counter
from functools import lru_cache
import inspect
import os
from pathlib import Path
from textwrap import dedent

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from ..rms_norm_columns.nc_fused_b1 import fast_linear


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_WIDTH = 512
_NATIVE_COUNTS = (
    "b1_launched", "b1_native_upstream", "b1_native_higher",
    "bias_owned", "bias_native", "f_native_addmm",
)
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_GLOBAL_HOOKS = tuple(f"_global{name}" for name in _HOOKS)
_TENSOR_HOOKS = ("_backward_hooks", "_post_accumulate_grad_hooks", "retains_grad")
_EXPECTED_FORWARDS = {
    nn.Sequential: ("for module in self:\n    input = module(input)", "return input"),
    nn.Linear: ("return F.linear(input, self.weight, self.bias)",),
    nn.SiLU: ("return F.silu(input, inplace=self.inplace)",),
}


@lru_cache(maxsize=None)
def _device_supported(device):
    props = torch.cuda.get_device_properties(device)
    blocks = props.multi_processor_count * (props.max_threads_per_multi_processor // 128)
    return (props.major, props.minor) == (12, 0) and (blocks + 3) // 4 == 330


def _native_method(module_type, expected):
    method = module_type.forward
    try:
        function, = ast.parse(dedent(inspect.getsource(method))).body
    except (OSError, TypeError, ValueError, SyntaxError):
        return None
    if not isinstance(function, ast.FunctionDef) or function.decorator_list:
        return None
    body = function.body[1:] if ast.get_docstring(function) is not None else function.body
    if tuple(map(ast.unparse, body)) != expected:
        return None
    if module_type is not nn.Sequential and method.__globals__.get("F") is not F:
        return None
    return method


@lru_cache(maxsize=None)
def _load_library(library, owned):
    torch.ops.load_library(str(library))
    namespace = "e113_reverse_silu_bias_owned" if owned else "e113_reverse_silu_bias"
    names = ("backward", "stage", "finish") if owned else ("backward",)
    if not all(torch._C._dispatch_has_kernel_for_dispatch_key(f"{namespace}::{name}", "CUDA") for name in names):
        raise RuntimeError("The NC ReverseFusion SiLU bias library did not register its CUDA backward")
    operators = getattr(torch.ops, namespace)
    if len(operators.counts()) != len(_NATIVE_COUNTS):
        raise RuntimeError("The NC ReverseFusion SiLU bias library has incompatible activity counters")
    return operators


def load(library, *, phase, owned=False):
    """Load the optional pinned library once during NC startup."""
    if phase != "nc" or torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("ReverseFusion SiLU bias is supported by pinned NC PyTorch 2.11.0+cu128")
    return _load_library(Path(library).resolve(strict=True), owned)


def _hooks_active(module):
    return any(getattr(module, name, None) for name in _HOOKS)


def _unsafe_tensor(value):
    return any(getattr(value, name, None) for name in _TENSOR_HOOKS)


def _dense_owned_fp32(value, device):
    return (
        value.device == device and value.layout == torch.strided and value.dtype == torch.float32
        and value.is_contiguous() and value.requires_grad and not value.is_conj() and not value.is_neg()
        and not value._is_zerotensor() and value._base is None and value.storage_offset() == 0
        and value.untyped_storage().nbytes() == value.numel() * value.element_size()
        and value.data_ptr() % 16 == 0
    )


class _Route:
    def __init__(self, reverse_type, operators):
        self.reverse_type = reverse_type
        self.operators = operators
        self.forward_counts = Counter()
        self.forwards = {kind: _native_method(kind, body) for kind, body in _EXPECTED_FORWARDS.items()}
        self.native_silu = F.silu

    def _module_matches(self, module, kind):
        method = self.forwards[kind]
        return (
            type(module) is kind and method is not None
            and getattr(module.forward, "__func__", None) is method
            and module.training and not module._compiled_call_impl and not _hooks_active(module)
            and not any(name in vars(module) for name in ("_call_impl", "_wrapped_call_impl"))
        )

    def _miss(self, reason, mlp, value):
        self.forward_counts[f"f_fallback_{reason}"] += 1
        return mlp(value)

    def __call__(self, reverse, value):
        mlp = reverse.mlp
        if type(reverse) is not self.reverse_type or not reverse.training or not self._module_matches(mlp, nn.Sequential):
            return self._miss("module", mlp, value)
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            return self._miss("grad_mode", mlp, value)
        if type(value) is not torch.Tensor or not value.is_cuda or value.ndim != 2:
            return self._miss("input", mlp, value)
        if value.shape[1] != _WIDTH or not 1024 <= value.shape[0] <= 524288:
            return self._miss("shape", mlp, value)
        if (torch.is_autocast_enabled("cuda") or (
                torch.get_float32_matmul_precision() not in ("high", "highest")
                if torch.backends.cuda.matmul.allow_tf32
                else torch.get_float32_matmul_precision() != "highest")):
            return self._miss("precision", mlp, value)
        if (torch.compiler.is_compiling() or torch.autograd.forward_ad._current_level >= 0
                or torch._C._are_functorch_transforms_active() or torch._C._len_torch_function_stack()
                or is_in_torch_dispatch_mode() or torch.autograd.graph._allow_mutation_on_saved_tensors_enabled
                or torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
                or _hooks_active(reverse) or any(getattr(module_hooks, key, None) for key in _GLOBAL_HOOKS)):
            return self._miss("autograd", mlp, value)
        if (torch.cuda.current_device() != value.device.index or not _device_supported(value.device)
                or torch.cuda.is_current_stream_capturing()):
            return self._miss("device", mlp, value)
        if len(mlp) != 3 or F.linear is not torch._C._nn.linear or F.silu is not self.native_silu:
            return self._miss("mlp", mlp, value)
        first, activation, final = mlp
        if (not self._module_matches(first, nn.Linear) or not self._module_matches(activation, nn.SiLU)
                or not self._module_matches(final, nn.Linear) or activation.inplace
                or (first.in_features, first.out_features, final.in_features, final.out_features)
                != (_WIDTH, _WIDTH, _WIDTH, 256)):
            return self._miss("mlp", mlp, value)
        parameters = first.weight, first.bias, final.weight, final.bias
        shapes = (_WIDTH, _WIDTH), (_WIDTH,), (256, _WIDTH), (256,)
        if any(type(item) is not nn.Parameter or not item.is_leaf or tuple(item.shape) != shape
               for item, shape in zip(parameters, shapes, strict=True)):
            return self._miss("parameters", mlp, value)
        if any(_unsafe_tensor(item) or not _dense_owned_fp32(item, value.device) for item in (value, *parameters)):
            return self._miss("storage", mlp, value)

        if (
            torch.backends.cuda.matmul.allow_tf32
            and hasattr(torch.ops.e113_unpadded_nc, "nc_reverse_mlp_tf32_autograd")
        ):
            self.forward_counts["f_accepted"] += 1
            return torch.ops.e113_unpadded_nc.nc_reverse_mlp_tf32_autograd(
                value, first.weight, first.bias, final.weight, final.bias
            )

        hidden = self.operators.linear_silu(value, first.weight, first.bias, True)
        self.forward_counts["f_accepted"] += 1
        return fast_linear(hidden, final.weight, final.bias)

    def call_residual(self, reverse, value, residual):
        if (
            torch.backends.cuda.matmul.allow_tf32
            and hasattr(torch.ops.e113_unpadded_nc, "get_megakernel2_mode")
            and torch.ops.e113_unpadded_nc.get_megakernel2_mode() >= 1
            and hasattr(torch.ops.e113_unpadded_nc, "nc_reverse_mlp_residual_tf32_autograd")
            and type(residual) is torch.Tensor
            and residual.device == value.device
            and residual.dtype == torch.float32
            and residual.ndim == 2
            and residual.shape == (value.shape[0], 256)
            and residual.is_contiguous()
            and not _unsafe_tensor(residual)
            and (residual.data_ptr() & 15) == 0
        ):
            mlp = reverse.mlp
            if (
                type(reverse) is self.reverse_type
                and reverse.training
                and self._module_matches(mlp, nn.Sequential)
                and torch.is_grad_enabled()
                and not torch.is_inference_mode_enabled()
                and type(value) is torch.Tensor
                and value.is_cuda
                and value.ndim == 2
                and value.shape[1] == _WIDTH
                and 1024 <= value.shape[0] <= 524288
                and not torch.is_autocast_enabled("cuda")
                and torch.get_float32_matmul_precision() in ("high", "highest")
                and not (
                    torch.compiler.is_compiling()
                    or torch.autograd.forward_ad._current_level >= 0
                    or torch._C._are_functorch_transforms_active()
                    or torch._C._len_torch_function_stack()
                    or is_in_torch_dispatch_mode()
                    or torch.autograd.graph._allow_mutation_on_saved_tensors_enabled
                    or torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
                    or _hooks_active(reverse)
                    or any(getattr(module_hooks, key, None) for key in _GLOBAL_HOOKS)
                )
                and torch.cuda.current_device() == value.device.index
                and _device_supported(value.device)
                and not torch.cuda.is_current_stream_capturing()
                and len(mlp) == 3
                and F.linear is torch._C._nn.linear
                and F.silu is self.native_silu
            ):
                first, activation, final = mlp
                if (
                    self._module_matches(first, nn.Linear)
                    and self._module_matches(activation, nn.SiLU)
                    and self._module_matches(final, nn.Linear)
                    and not activation.inplace
                    and (first.in_features, first.out_features, final.in_features, final.out_features)
                    == (_WIDTH, _WIDTH, _WIDTH, 256)
                ):
                    parameters = first.weight, first.bias, final.weight, final.bias
                    shapes = (_WIDTH, _WIDTH), (_WIDTH,), (256, _WIDTH), (256,)
                    if all(
                        type(item) is nn.Parameter and item.is_leaf and tuple(item.shape) == shape
                        for item, shape in zip(parameters, shapes, strict=True)
                    ) and not any(
                        _unsafe_tensor(item) or not _dense_owned_fp32(item, value.device)
                        for item in (value, *parameters)
                    ):
                        self.forward_counts["f_accepted"] += 1
                        return torch.ops.e113_unpadded_nc.nc_reverse_mlp_residual_tf32_autograd(
                            value, first.weight, first.bias, final.weight, final.bias, residual
                        )
        return residual + self(reverse, value)

    def snapshot(self):
        native = dict(zip(_NATIVE_COUNTS, self.operators.counts(), strict=True))
        misses = sum(value for key, value in self.forward_counts.items() if key.startswith("f_fallback_"))
        return {"f_accepted": self.forward_counts["f_accepted"], "f_fallback": misses,
                **self.forward_counts, **native}


def make(reverse_type, operators, *, report=False):
    """Return a callable for one installed ReverseFusion forward."""
    route = _Route(reverse_type, operators)
    if report:
        owner = os.getpid()

        @atexit.register
        def report_activity():
            if os.getpid() == owner:
                summary = " ".join(f"{name}={value}" for name, value in route.snapshot().items())
                print(f"E113_NC_REVERSE_SILU_BIAS rank={os.getenv('RANK', '0')} {summary}", flush=True)

    return route
