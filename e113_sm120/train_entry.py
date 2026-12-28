"""Thin CLI wrapper that enables an e113_sm120 preset before running orbv3_repro.cli."""
from __future__ import annotations

import argparse
import os
import sys

import torch

import e113_sm120


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        split_idx = raw.index("--")
        own_args, cli_args = raw[:split_idx], raw[split_idx + 1 :]
    else:
        own_args, cli_args = raw, []

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        required=True,
        choices=("c-sm120", "c-sm120-cudagraph", "c-tf32", "nc-bf16", "nc-bf16-all"),
        help="Mixed-precision acceleration preset to enable before launching training.",
    )
    parser.add_argument(
        "--any-shape",
        action="store_true",
        help="Enable multi-scale width/head/layer compatibility guards.",
    )
    args = parser.parse_args(own_args)

    # Set CUDA device from LOCAL_RANK BEFORE probing GPU in e113_sm120.enable() so
    # DDP rank != 0 never creates a stray CUDA context on GPU 0.
    lr = os.environ.get("LOCAL_RANK")
    if lr is not None and lr.strip().isdigit() and torch.cuda.is_available():
        idx = int(lr.strip())
        if 0 <= idx < torch.cuda.device_count():
            torch.cuda.set_device(idx)

    e113_sm120.enable(args.preset, any_shape=bool(args.any_shape))

    from orbv3_repro import cli as orb_cli

    rc = orb_cli.main(cli_args)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
