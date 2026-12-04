"""Opt-in exact second derivative for C's reverse-fusion LayerNorm."""

import argparse
import ast
import inspect
import os
from pathlib import Path
from textwrap import dedent

import torch


def build(directory):
    from torch.utils.cpp_extension import load

    if not os.getenv('TORCH_CUDA_ARCH_LIST'):
        raise ValueError('Set the target CUDA architecture before compiling')
    source = Path(__file__)
    return load(name='e113_reverse_norm_exact', is_python_module=False,
                build_directory=str(Path(directory).resolve(strict=True)),
                sources=[str(source.with_suffix(suffix)) for suffix in ('.cpp', '.cu')],
                extra_cuda_cflags=['-O3', '--fmad=false', '--ftz=false'])


def exact_norm(layer, tensor):
    if (type(layer) is torch.nn.LayerNorm and tuple(layer.normalized_shape) == (512,)
            and type(tensor) is torch.Tensor and tensor.is_cuda and tensor.dtype == torch.float32
            and tensor.ndim == 2 and tensor.is_contiguous() and tensor.size(0) > 0
            and layer.weight is not None and layer.bias is not None and layer.training
            and tensor.requires_grad and torch.is_grad_enabled() and not torch.is_autocast_enabled('cuda')):
        return torch.ops.e113_reverse_norm.layer_norm(tensor, layer.weight, layer.bias, layer.eps)
    return layer(tensor)


def install(path):
    from orb_models.forcefield.local_recipe_processor import ReverseFusion

    torch.ops.load_library(str(Path(path).resolve(strict=True)))
    original = ReverseFusion.forward
    namespace = original.__globals__
    symbol = '_e113_exact_reverse_norm'
    if symbol in namespace or original.__closure__:
        raise RuntimeError('Unexpected reverse-fusion function or LayerNorm already installed')
    source, first = inspect.getsourcelines(original)
    tree = ast.parse(dedent(''.join(source)))
    calls = [x for x in ast.walk(tree) if isinstance(x, ast.Call) and ast.unparse(x.func) == 'self.norm']
    if len(calls) != 1 or len(calls[0].args) != 1 or calls[0].keywords:
        raise RuntimeError('Frozen reverse-fusion normalization changed')
    call, = calls
    call.args.insert(0, call.func)
    call.func = ast.copy_location(ast.Name(symbol, ast.Load()), call.func)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    result = {}
    exec(compile(tree, original.__code__.co_filename, 'exec'), namespace, result)
    namespace[symbol] = exact_norm
    original.__code__ = result['forward'].__code__


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    print(build(parser.parse_args().build_dir))
