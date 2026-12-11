"""Opt in to fused reductions at the existing conservative ReverseFusion boundary."""

import atexit
from functools import wraps
from pathlib import Path
import os

import torch

from .shape_audit import observe_layer_norm

_SYMBOL = "_e113_exact_reverse_norm"
_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


def install(library):
    """Call after the conservative exact norm install, before kernel overlays."""
    from orb_models.forcefield import local_recipe_processor

    reverse = local_recipe_processor.ReverseFusion.forward
    incumbent = reverse.__globals__.get(_SYMBOL)
    if (torch.version.git_version != _TORCH_COMMIT or not callable(incumbent)
            or _SYMBOL not in reverse.__code__.co_names or hasattr(incumbent, "_e113_reduce_rows")):
        raise RuntimeError("Expected the frozen conservative ReverseFusion exact LayerNorm route")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    variant = torch.ops.e113_reverse_norm_rows
    initial_hits = variant.activation_count()
    owner = os.getpid()

    @wraps(incumbent)
    def fused_rows(layer, tensor):
        if (type(layer) is torch.nn.LayerNorm and layer.training and tuple(layer.normalized_shape) == (512,)
                and type(tensor) is torch.Tensor and tensor.is_cuda and tensor.dtype == torch.float32
                and tensor.ndim == 2 and tensor.shape[-1] == 512 and tensor.shape[0] >= 32
                and tensor.is_contiguous() and tensor.requires_grad and not tensor.is_neg() and not tensor.is_conj()
                and layer.weight is not None and layer.bias is not None
                and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")):
            result = variant.layer_norm(tensor, layer.weight, layer.bias, layer.eps)
            observe_layer_norm(result, tensor, layer.weight, layer.bias, implementation="row_variant_native_forward",
                               rows=variant.activation_count)
            return result
        result = incumbent(layer, tensor)
        observe_layer_norm(result, tensor, layer.weight, layer.bias, implementation="conservative_callback")
        return result

    fused_rows._e113_reduce_rows = True
    reverse.__globals__[_SYMBOL] = fused_rows

    @atexit.register
    def report():
        if os.getpid() == owner:
            count = torch.ops.e113_reverse_norm_rows.activation_count() - initial_hits
            print(f"E113_REVERSE_NORM_ROWS rank={os.getenv('RANK', '0')} b2_calls={count}", flush=True)
