#!/usr/bin/env python3
"""Build the native operators and CUPTI collector for the retained E113 presets."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "other-optimization"
KERNELS = ROOT / "model-overlay" / "orb_models" / "forcefield" / "kernels"
OBJECTS = Path(os.environ.get("E113_BUILD_OBJECTS_DIR", str(RUNTIME / "build-kernel-objects")))
CAPTURES = RUNTIME / "captures"
COLLECTOR = RUNTIME / "libe113_cupti_kernels.so"
TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
CUDA_FLAGS = ("-O3", "--ftz=false")
EXACT_FLAGS = ("-O3", "--fmad=false", "--ftz=false")
REVERSE_BASELINE = (RUNTIME / "reverse_norm_exact.cpp", RUNTIME / "reverse_norm_exact.cu")
REVERSE_ROWS = (
    RUNTIME / "kernel-sources" / "reverse_norm_exact.cpp",
    RUNTIME / "kernel-sources" / "reverse_norm_exact.cu",
    KERNELS / "reverse_layer_norm" / "row_cuda.cu",
)


@dataclass(frozen=True)
class Extension:
    name: str
    destination: Path
    sources: tuple[Path, ...]
    cuda_flags: tuple[str, ...] = CUDA_FLAGS
    cxx_flags: tuple[str, ...] = ()
    include_dirs: tuple[str, ...] = ()
    ldflags: tuple[str, ...] = ()


CUTLASS_INCLUDE = "/usr/local/lib/python3.12/dist-packages/flashinfer/data/cutlass/include"

NC = (
    Extension(
        "e113_reverse_pair_forward", CAPTURES / "nc-reverse-pair-forward-sm120-r75.so",
        (KERNELS / "reverse_pair_forward" / "paired.cu",),
    ),
    Extension(
        "e113_norm_affine_large", CAPTURES / "nc-norm-affine-large-sm120-r81.so",
        (KERNELS / "norm_affine_large" / "affine.cu",),
    ),
    Extension(
        "e113_reverse_pair_raw", CAPTURES / "nc-reverse-pair-raw" / "e113_reverse_pair_raw.so",
        (KERNELS / "reverse_pair_raw" / "forward.cu", KERNELS / "reverse_pair_raw" / "affine.cu"),
    ),
    Extension(
        "e113_reverse_pair_raw_unsplit", CAPTURES / "nc-reverse-pair-raw" / "e113_reverse_pair_raw_unsplit.so",
        (KERNELS / "reverse_pair_raw" / "affine_unsplit.cu",),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_ffn_gate_bias_exact", CAPTURES / "nc-ffn-gate-bias-training-sm120-r113.so",
        (KERNELS / "ffn_gate_bias_exact" / "bias_edge.cpp", KERNELS / "ffn_gate_bias_exact" / "gate_bias.cu"),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_ffn_rms_residual", CAPTURES / "nc-ffn-rms-residual-sm120.so",
        (KERNELS / "ffn_rms_residual" / "rows.cpp", KERNELS / "ffn_rms_residual" / "rows.cu"),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_reverse_silu_bias_owned", CAPTURES / "nc-reverse-silu-bias-owned-training-sm120.so",
        (KERNELS / "reverse_silu_bias" / "bias_edge.cpp", KERNELS / "reverse_silu_bias" / "silu_bias.cu"),
        (*EXACT_FLAGS, "-DE113_REVERSE_SILU_BIAS_OWNED"),
        ("-O3", "-DE113_REVERSE_SILU_BIAS_OWNED"),
    ),
    Extension(
        "e113_ghost_cutlass_b1", CAPTURES / "nc-ghost-cutlass-b1-sm120.so",
        (KERNELS / "ragged_attention" / "ghost_cutlass_b1.cu",),
        (*CUDA_FLAGS, "--expt-relaxed-constexpr"),
        ("-O3",),
        (CUTLASS_INCLUDE,),
    ),
    Extension(
        "e113_geometry_group", CAPTURES / "nc-geometry-group-sm120.so",
        (KERNELS / "geometry_group" / "geometry_group.cu",),
        (*EXACT_FLAGS, "--expt-relaxed-constexpr"),
        ("-O3",),
        (CUTLASS_INCLUDE,),
        ldflags=("-lcublasLt",),
    ),
    Extension(
        "e113_fused_adamw_ema", CAPTURES / "nc-fused-adamw-ema-sm120.so",
        (RUNTIME / "fused_adamw_ema.cu",),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_nc_rms_norm_b1", CAPTURES / "nc-rms-norm-b1-sm120.so",
        (KERNELS / "rms_norm_columns" / "nc_fused_b1.cu",),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_unpadded_nc", CAPTURES / "nc-unpadded-attention-sm120.so",
        (KERNELS / "unpadded_attention" / "unpadded_nc_attention.cu",),
        (*CUDA_FLAGS, "--expt-relaxed-constexpr"),
        ("-O3",),
        (CUTLASS_INCLUDE,),
        ldflags=("-lcublasLt",),
    ),
)
C = (
    Extension(
        "e113_reverse_norm_exact", RUNTIME / "build-reverse-norm-v211" / "e113_reverse_norm_exact.so",
        REVERSE_BASELINE, EXACT_FLAGS,
    ),
    Extension(
        "e113_reverse_norm_rows", RUNTIME / "build-reverse-norm-rows-v211" / "e113_reverse_norm_rows.so",
        REVERSE_ROWS, (*EXACT_FLAGS, "-Xptxas=-v"), ("-O3", "-DE113_REVERSE_NORM_FUSE_ROWS"),
    ),
    Extension(
        "e113_rms_norm_columns", RUNTIME / "build-rms-norm-columns-v211" / "e113_rms_norm_columns.so",
        (KERNELS / "rms_norm_columns" / "columns.cpp", KERNELS / "rms_norm_columns" / "columns.cu"),
    ),
    Extension(
        "e113_norm_affine_small", CAPTURES / "c-norm-affine-small-sm120-r87.so",
        (KERNELS / "norm_affine_large" / "affine_small.cu",),
    ),
    Extension(
        "e113_reverse_norm_terminal_affine", CAPTURES / "c-reverse-norm-terminal-affine-r88.so",
        REVERSE_ROWS, EXACT_FLAGS, ("-O3", "-DE113_REVERSE_NORM_FUSE_ROWS", "-DE113_REVERSE_NORM_TERMINAL_AFFINE"),
    ),
    Extension(
        "e113_norm_affine_small_tail",
        CAPTURES / "c-reverse-terminal-affine-tail" / "e113_norm_affine_small_tail.so",
        (KERNELS / "norm_affine_large" / "affine_small.cu",),
        (*EXACT_FLAGS, "-DE113_NORM_AFFINE_SMALL_TAIL"),
    ),
    Extension(
        "e113_reverse_norm_terminal_affine_tail",
        CAPTURES / "c-reverse-terminal-affine-tail" / "e113_reverse_norm_terminal_affine_tail.so",
        REVERSE_ROWS,
        EXACT_FLAGS,
        (
            "-O3",
            "-DE113_REVERSE_NORM_FUSE_ROWS",
            "-DE113_REVERSE_NORM_TERMINAL_AFFINE",
            "-DE113_REVERSE_NORM_TERMINAL_AFFINE_SMALL_TAIL",
        ),
    ),
    Extension(
        "e113_c_rms_input_exact",
        CAPTURES / "c-rms-input-exact-sm120.so",
        (KERNELS / "rms_norm" / "c_rms_input_exact.cu",),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_c_pointwise_exact",
        CAPTURES / "c-pointwise-exact-sm120.so",
        (KERNELS / "ffn_gate" / "c_pointwise_exact.cu",),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_c_attention_exact",
        CAPTURES / "c-attention-exact-sm120.so",
        (KERNELS / "c_manual_attention" / "c_attention_exact.cu",),
        EXACT_FLAGS,
    ),
    Extension(
        "e113_unpadded_c",
        CAPTURES / "c-unpadded-attention-sm120.so",
        (KERNELS / "unpadded_attention" / "unpadded_c_attention.cu",),
        (*CUDA_FLAGS, "--expt-relaxed-constexpr"),
        ("-O3",),
        (CUTLASS_INCLUDE,),
        ldflags=("-lcublasLt",),
    ),
)


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".so", delete=False) as output:
        temporary = Path(output.name)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def build_extensions(extensions, verbose):
    import torch
    from torch.utils.cpp_extension import load

    if torch.version.git_version != TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError(f"Use E113 PyTorch 2.11.0+cu128 ({TORCH_COMMIT}) to build the kernels")
    for extension in extensions:
        print(f"Building {extension.name}", flush=True)
        build_directory = OBJECTS / extension.name
        build_directory.mkdir(parents=True, exist_ok=True)
        library = load(
            name=extension.name,
            sources=[str(path) for path in extension.sources],
            build_directory=str(build_directory),
            is_python_module=False,
            extra_cflags=list(extension.cxx_flags),
            extra_cuda_cflags=list(extension.cuda_flags),
            extra_include_paths=list(extension.include_dirs),
            extra_ldflags=list(extension.ldflags),
            verbose=verbose,
        )
        publish(Path(library), extension.destination)


def build_collector(toolkit):
    include_dirs = [toolkit / "extras" / "CUPTI" / "include", toolkit / "include"]
    library_dirs = [toolkit / "extras" / "CUPTI" / "lib64", toolkit / "lib64"]
    for target in sorted((toolkit / "targets").glob("*-linux")):
        include_dirs.append(target / "include")
        library_dirs.append(target / "lib")
    include = next((path for path in include_dirs if (path / "cupti.h").is_file()), None)
    library = next((path for path in library_dirs if (path / "libcupti.so").is_file()), None)
    if include is None or library is None:
        raise RuntimeError(f"CUPTI headers and linker library are required under CUDA_HOME={toolkit}")
    print("Building the CUPTI collector", flush=True)
    with tempfile.TemporaryDirectory(dir=OBJECTS, prefix="cupti-") as directory:
        output = Path(directory) / COLLECTOR.name
        command = shlex.split(os.environ.get("CXX", "c++"))
        command.extend((
            "-std=c++17", "-O3", "-shared", "-fPIC", "-pthread", f"-I{include}",
            str(RUNTIME / "cupti_kernels.cpp"), f"-L{library}", f"-Wl,-rpath,{library}", "-lcupti",
            "-o", str(output),
        ))
        subprocess.run(command, check=True)
        publish(output, COLLECTOR)


def check_libraries(paths):
    missing = [path for path in paths if not path.is_file()]
    if missing:
        names = "\n".join(str(path.relative_to(ROOT)) for path in missing)
        raise SystemExit(f"Missing native libraries. Run build-kernels.py first.\n{names}")
    for path in paths:
        with path.open("rb") as library:
            if library.read(4) != b"\x7fELF":
                raise SystemExit(f"Invalid native library {path}")
    print(f"Verified {len(paths)} native libraries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "nc", "c", "cupti"),
                        nargs="?", default="all")
    parser.add_argument("--check", action="store_true", help="check the selected libraries without rebuilding")
    parser.add_argument("--only", action="append", default=[], help="build only the named extension(s)")
    parser.add_argument("--verbose", action="store_true", help="print the native extension compiler commands")
    options = parser.parse_args()
    extensions = {"all": NC + C, "nc": NC, "c": C, "cupti": ()}[options.phase]
    if options.only:
        wanted = set(options.only)
        unknown = wanted - {ext.name for ext in extensions}
        if unknown:
            parser.error(f"Unknown extension(s) for phase {options.phase}: {sorted(unknown)}")
        extensions = tuple(ext for ext in extensions if ext.name in wanted)
    if not options.check:
        toolkit = Path(os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")).resolve(strict=True)
        if extensions and os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0") != "12.0":
            parser.error("E113 kernels require TORCH_CUDA_ARCH_LIST=12.0")
        temporary_directory = OBJECTS / "tmp"
        temporary_directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TMPDIR", str(temporary_directory))
        if not options.only:
            build_collector(toolkit)
        if extensions:
            build_extensions(extensions, options.verbose)
    check_libraries(([COLLECTOR] if not options.only else []) + [extension.destination for extension in extensions])


if __name__ == "__main__":
    main()
