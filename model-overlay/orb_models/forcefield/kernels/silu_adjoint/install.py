"""Opt in to the conservative E113 R and G SiLU derivatives."""

import atexit
from collections import Counter
from functools import wraps
import os

import torch

from . import ops


def _register_activation(mlp, input_width, hidden_width, output_width):
    if type(mlp) is not torch.nn.Sequential or len(mlp) != 3:
        raise RuntimeError("Expected a frozen three-stage E113 R or G projection")
    before, activation, after = mlp
    if (type(before) is not torch.nn.Linear or type(after) is not torch.nn.Linear
            or type(activation) is not torch.nn.SiLU or activation.inplace
            or before.in_features != input_width or before.out_features != hidden_width
            or after.in_features != hidden_width or after.out_features != output_width):
        raise RuntimeError("E113 R or G activation shape changed")
    original = activation.forward

    @wraps(original)
    def forward(value):
        if not activation.training:
            return ops._native_forward(value, "module_eval", original)
        if value.ndim != 2 or value.shape[-1] != hidden_width:
            return ops._native_forward(value, "module_tensor_shape", original)
        return ops.silu(value)

    activation.forward = forward


def install(phase):
    """Call during C worker setup before building the model."""
    from orb_models.forcefield import local_recipe_processor as recipe

    if phase != "c" or torch.version.git_version != ops._TORCH_COMMIT or ops._activity is not None:
        raise RuntimeError("Expected one installation in a frozen conservative E113 worker")
    original = recipe.LocalRecipeProcessor.__init__
    ops._activity = Counter()
    owner = os.getpid()

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if (type(self) is not recipe.LocalRecipeProcessor or self.sequence != "SFR-DFR"
                or self.recipe != "pet" or self.attention_kernel != "math"
                or self.edge_width != 256 or self.num_gnn_blocks != 16):
            return
        reverse = [layer for macro in self.macros for layer in macro if type(layer) is recipe.ReverseFusion]
        if len(reverse) != 15 or len(self.geometry_fusion) != 15:
            raise RuntimeError("Expected 15 reverse and geometry units in E113")
        for unit in reverse:
            _register_activation(unit.mlp, 512, 512, 256)
        for unit in self.geometry_fusion:
            _register_activation(unit, 512, 256, 256)

    recipe.LocalRecipeProcessor.__init__ = initialize

    @atexit.register
    def report():
        if os.getpid() == owner:
            counts = " ".join(f"d{width}_{stage}={ops._activity[width, stage]}"
                              for width in (256, 512) for stage in ("forward", "b1", "b2"))
            print(f"E113_SILU_ADJOINT rank={os.getenv('RANK', '0')} {counts}", flush=True)
