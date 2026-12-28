"""Train the original E113 NC or C configuration on local data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def demo_database(path):
    import numpy as np
    from ase.build import bulk
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.db import connect

    with connect(path) as database:
        for index in range(8):
            atoms = bulk("Si", "diamond", a=5.36 + 0.02 * index)
            displacement = 0.01 * (index + 1)
            atoms.positions[0, 0] += displacement
            forces = np.zeros((len(atoms), 3))
            forces[:, 0] = (-displacement, displacement)
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=-8.0 + displacement**2,
                forces=forces,
                stress=np.zeros(6),
            )
            database.write(atoms)


def write_config(args, output, staging):
    with (CONFIGS / f"{args.phase}.toml").open("rb") as stream:
        config = tomllib.load(stream)

    model = config["model"]
    model["reference_path"] = str(CONFIGS / "pet-statistics.json")
    if args.c_parent:
        with args.c_parent.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        model.update(
            backbone_checkpoint=str(args.c_parent),
            warmstart_checkpoint_sha256=checksum,
        )

    data = config["data"]
    runtime = config["runtime"]
    device = args.device or ("cpu" if args.demo else "auto")
    runtime.update(output_dir=str(output), device=device)
    config["distributed"]["enabled"] = args.gpus > 1
    if args.demo:
        database = staging / "demo.db"
        demo_database(database)
        data.update(
            train_path=str(database), max_structures_per_batch=1,
            num_workers=0, train_augmentation=False,
        )
        model.update(num_message_passing_steps=2, pet_node_width=128, pet_edge_width=32)
        runtime.update(epochs=1, log_every_steps=1)
    elif args.train_db:
        data.update(
            train_path=str(args.train_db),
            validation_path=str(args.validation_db) if args.validation_db else "",
        )
    if args.manifest:
        data["manifest_path"] = str(args.manifest)
    else:
        data.update(dataset_name="local", dataset_scope="explicit-paths", manifest_path="")
    if args.batch_size:
        data["max_structures_per_batch"] = args.batch_size

    path = staging / "train.toml"
    sections = []
    for section, values in config.items():
        fields = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in values.items()]
        sections.append("\n".join([f"[{section}]", *fields]))
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("nc", "c"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--train-db", type=Path, help="ASE database file or directory of databases")
    inputs.add_argument("--manifest", type=Path, help="local OMat24 1M manifest")
    inputs.add_argument("--demo", action="store_true", help="generate toy data and use a small CPU model")
    parser.add_argument("--validation-db", type=Path, help="separate ASE validation database")
    parser.add_argument("--c-parent", type=Path, help="NC checkpoint containing EMA weights")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--gpus", type=positive_int, default=1)
    parser.add_argument("--batch-size", type=positive_int, help="per-device microbatch size")
    parser.add_argument("--steps", type=positive_int, help="stop after this many optimizer updates")
    parser.add_argument(
        "--mixprec",
        choices=("c-sm120", "c-sm120-cudagraph", "c-tf32", "nc-bf16", "nc-bf16-all"),
        default=None,
        help="opt-in SM120 / mixed-precision acceleration preset (omitting runs stock strict FP32)",
    )
    parser.add_argument(
        "--any-shape",
        action="store_true",
        help="enable multi-scale width/head/layer compatibility when used with --mixprec",
    )
    args = parser.parse_args()

    if bool(args.c_parent) != (args.phase == "c"):
        parser.error("--c-parent is required for C and applies only to C")
    if args.any_shape and args.mixprec is None:
        parser.error("--any-shape requires --mixprec")
    if args.mixprec is not None:
        if args.phase == "c" and not args.mixprec.startswith("c-"):
            parser.error(f"--mixprec {args.mixprec!r} is for NC phase, not C phase")
        if args.phase == "nc" and not args.mixprec.startswith("nc-"):
            parser.error(f"--mixprec {args.mixprec!r} is for C phase, not NC phase")
    if args.validation_db and not args.train_db:
        parser.error("--validation-db requires --train-db")
    if args.gpus > 1 and (args.device == "cpu" or args.demo):
        parser.error("multiple GPUs require a CUDA run on local training data")
    for field in ("train_db", "validation_db", "manifest", "c_parent"):
        value = getattr(args, field)
        if value is not None:
            resolved = value.expanduser().resolve()
            if not resolved.exists():
                parser.error(f"path does not exist: {resolved}")
            setattr(args, field, resolved)

    output = args.output_dir.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e113-input-", dir=output.parent) as temporary:
        config = write_config(args, output, Path(temporary))
        command = [sys.executable, "-m"]
        if args.gpus > 1:
            command += [
                "torch.distributed.run", "--standalone", f"--nproc-per-node={args.gpus}", "-m",
            ]
        if args.mixprec is not None:
            command += ["e113_sm120.train_entry", "--preset", args.mixprec]
            if args.any_shape:
                command += ["--any-shape"]
            command += ["--", "--config", str(config)]
        else:
            command += ["orbv3_repro.cli", "--config", str(config)]
        steps = args.steps or (1 if args.demo else None)
        if steps is not None:
            command += ["--stop-after-steps", str(steps)]

        env = os.environ.copy()
        if args.mixprec is None:
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        else:
            env.pop("NVIDIA_TF32_OVERRIDE", None)
        if args.demo:
            env.setdefault("OMP_NUM_THREADS", "2")
        return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
