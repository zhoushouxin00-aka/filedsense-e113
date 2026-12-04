"""Build the optional reverse LayerNorm row-fusion library."""

import argparse
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


def build(directory):
    if torch.version.git_version != _TORCH_COMMIT:
        raise ValueError("Build with the frozen E113 PyTorch. The row reduction order depends on its ATen implementation.")
    if not os.getenv("TORCH_CUDA_ARCH_LIST"):
        raise ValueError("Set the CUDA architecture explicitly for the target GPU.")
    source = Path(__file__).resolve()
    previous = source.parents[5] / "other-optimization" / "kernel-sources" / "reverse_norm_exact"
    return load(name="e113_reverse_norm_rows", is_python_module=False,
                build_directory=str(Path(directory).resolve(strict=True)),
                sources=[str(previous.with_suffix(".cpp")), str(previous.with_suffix(".cu")),
                         str(source.with_name("row_cuda.cu"))],
                extra_cflags=["-O3", "-DE113_REVERSE_NORM_FUSE_ROWS"],
                extra_cuda_cflags=["-O3", "--fmad=false", "--ftz=false", "-Xptxas=-v"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.build_dir))
