"""Run the frozen NC→C FieldSense recipe with one of three CUDA precisions."""

import argparse
from collections.abc import Mapping
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from time import monotonic, time_ns

from train_worker import GATE_UPDATES, GATE_VALIDATION_STRUCTURES, HANDOFF_ROOT, PRECISIONS, SOURCE, worker_environment


ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "train_worker.py"
LOCAL_SOURCE_CACHE = Path("/tmp") / f"fieldsense-e113-source-{os.getuid()}"


def load_handoff():
    spec = importlib.util.spec_from_file_location("fieldsense_handoff", HANDOFF_ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_frozen_source(handoff):
    """Cache the pinned training archive and source privately on local storage."""
    archive_sha = handoff.SOURCE_SHA
    if not re.fullmatch(r"[0-9a-f]{64}", archive_sha):
        raise ValueError("Invalid pinned FieldSense archive SHA-256")
    cache = LOCAL_SOURCE_CACHE
    cache.mkdir(mode=0o700, exist_ok=True)
    metadata = cache.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise PermissionError(f"Local FieldSense cache must be a private directory owned by this process: {cache}")
    staged = cache / archive_sha
    started = monotonic()
    with (cache / f"{archive_sha}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        restored = staged.is_dir()
        if not restored:
            with tempfile.TemporaryDirectory(dir=cache) as directory:
                temporary = Path(directory)
                archive_path = temporary / "source.tar"
                shutil.copyfile(HANDOFF_ROOT / "source.tar", archive_path)
                if handoff.sha256(archive_path) != archive_sha:
                    raise ValueError("Cannot stage the FieldSense archive because its SHA-256 differs from the handoff")
                source = temporary / "source"
                source.mkdir()
                with tarfile.open(archive_path, mode="r:") as archive:
                    members = archive.getmembers()
                    names = set()
                    for member in members:
                        name = PurePosixPath(member.name)
                        if name.is_absolute() or ".." in name.parts or name in names or not (member.isdir() or member.isfile()):
                            raise ValueError(f"Unsafe or duplicate member in the pinned FieldSense archive: {member.name}")
                        names.add(name)
                    archive.extractall(source, members=members, filter="data")
                temporary.replace(staged)
    message = "Reused" if restored else "Staged"
    print(f"{message} pinned FieldSense source {archive_sha[:12]} in {monotonic() - started:.1f}s at {staged}",
          file=sys.stderr, flush=True)

    # train.py verifies ROOT/source.tar and SOURCE separately. HANDOFF and
    # INPUTS retain their original canonical paths for both checks and configs.
    handoff.ROOT = staged
    handoff.SOURCE = staged / "source"
    return handoff.SOURCE


def resolved_config(handoff, phase, args, run, parent):
    gate = args.mode == "gpu-gate"
    base_args = argparse.Namespace(**{**vars(args), "mode": "full"}) if gate else args
    config = handoff.prepare_config(phase, base_args, run, args.gpus, parent)
    runtime = config["runtime"]
    runtime["amp_dtype"] = "bfloat16" if args.precision == "bf16" else "none"
    if gate:
        runtime["explicit_validation_steps"] = [GATE_UPDATES, *runtime["explicit_validation_steps"]]
        runtime["log_every_steps"] = 1
    return config


def get_resume_checkpoint(output):
    path = output / "checkpoints" / "last.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    checkpoint = (path.parent / record["checkpoint"]).resolve()
    if checkpoint.parent != path.parent.resolve() or not checkpoint.is_file():
        raise ValueError(f"Invalid checkpoint reference in {path}")
    if checkpoint.name != f"step-{record['step']:08d}.pt":
        raise ValueError(f"Checkpoint step and filename differ in {path}")
    return checkpoint, record["step"]


def atomic_json(path, record):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def recover_metrics(run, output, step):
    path = output / "metrics.jsonl"
    rows = path.read_text().splitlines(keepends=True)
    kept, validation_scores = [], []
    for index, line in enumerate(rows):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(rows) - 1:
                raise
            break  # The previous process can be killed mid-write.
        if row["step"] > step:
            continue
        kept.append(line if line.endswith("\n") else line + "\n")
        if row["event"] == "validation":
            values = row["values"]
            score = values["primary_energy_mae"] * values["primary_force_mae"] * values["primary_stress_mae"]
            if values["weights_source_ema"] != 1 or not math.isfinite(score):
                raise ValueError(f"Invalid validation score at step {row['step']} in {path}")
            validation_scores.append((score, row["step"]))
    if rows != kept:
        attempts = run / "attempts"
        attempts.mkdir(exist_ok=True)
        previous = attempts / f"{output.name}-metrics-{time_ns()}.jsonl"
        previous.write_text("".join(rows))
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(kept))
        temporary.replace(path)

    # A native checkpoint can finish saving just before the best pointer is
    # committed. Recreate the pointer from the logged EMA metric in that case.
    if validation_scores:
        score, best_step = min(validation_scores)
        name = f"step-{best_step:08d}.pt"
        checkpoint_dir = output / "checkpoints"
        best = checkpoint_dir / "best.json"
        expected = {"checkpoint": name, "step": best_step, "metric": score, "weights_source": "ema"}
        if not best.exists() or json.loads(best.read_text()) != expected:
            if not (checkpoint_dir / name).is_file():
                raise FileNotFoundError(checkpoint_dir / name)
            atomic_json(best, expected)


def recover_phase_checkpoint(output, checkpoint, step, phase_limits, mode, smoke_steps):
    epochs, total_steps = phase_limits
    expected_step = total_steps if mode == "full" else smoke_steps
    snapshot = checkpoint.parent / "ema" / checkpoint.name
    missing_snapshot = not snapshot.is_file()
    if not missing_snapshot and step != expected_step:
        return
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    trainer = state["trainer_state"]
    if trainer["global_step"] != step or state.get("evaluation_only"):
        raise ValueError(f"Resume pointer does not identify a full checkpoint at step {step}: {checkpoint}")
    if missing_snapshot:
        config = state["config"]
        version = state["schema_version"]
        raw, ema = state["model"], state["ema_model"]
        if (
            type(version) is not int or version not in (1, 2)
            or (version == 2 and "pair_repulsion" not in state)
            or config["model"]["loss_recipe"] != "pet_efs_v1"
            or Path(config["runtime"]["output_dir"]).resolve() != output.resolve()
            or not isinstance(raw, Mapping) or not isinstance(ema, Mapping)
            or not ema or raw.keys() != ema.keys()
        ):
            raise ValueError(f"Full checkpoint cannot restore its e113 EMA snapshot: {checkpoint}")
        # Match the frozen CheckpointManager.save snapshot format. Replaying
        # save would also rewrite the committed full state and its last pointer.
        payload = {
            key: state[key] for key in (
                "schema_version", "config", "config_hash", "data_fingerprint",
                "provenance", "trainer_state", "ema_updates",
            )
        }
        payload.update(model=ema, ema_model=ema, evaluation_only=True)
        if "pair_repulsion" in state:
            payload["pair_repulsion"] = state["pair_repulsion"]
        snapshot.parent.mkdir(exist_ok=True)
        temporary = snapshot.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(snapshot)
        print(f"Recovered EMA snapshot from committed checkpoint at step {step}: {snapshot}", flush=True)

    if step != expected_step:
        return
    schedule = state["provenance"]["schedule"]
    if mode == "full" and schedule["total_steps"] != step:
        raise ValueError(f"Completed checkpoint disagrees with the saved schedule: {checkpoint}")
    epoch, batch = trainer["epoch"], trainer["batch_in_epoch"]
    if schedule["source"] == "epochs":
        by_epoch = schedule["local_batches_by_epoch"]
        if epoch < len(by_epoch) and batch == by_epoch[epoch]:
            epoch, batch = epoch + 1, 0
    if mode == "full" and (epoch, batch) != (epochs, 0):
        raise ValueError(f"Completed checkpoint has inconsistent epoch or batch: {checkpoint}")
    status = output / ("completed.json" if mode == "full" else "interrupted.json")
    atomic_json(status, {"global_step": step, "epoch": epoch, "batch_in_epoch": batch,
                         "best_validation_loss": trainer["best_validation_loss"], "schedule": schedule})


def verify_gpu_gate(output, phase_limits):
    epochs, steps = phase_limits
    stopped = json.loads((output / "interrupted.json").read_text())
    schedule = stopped["schedule"]
    if (schedule["source"], schedule["epochs"], schedule["total_steps"]) != ("epochs", epochs, steps):
        raise ValueError(f"Gate did not preserve the full training schedule: {output}")
    if (stopped["global_step"], stopped["epoch"], stopped["batch_in_epoch"]) != (GATE_UPDATES, 0, GATE_UPDATES):
        raise ValueError(f"Gate did not stop after {GATE_UPDATES} updates: {output}")
    repro = json.loads((output / "repro.json").read_text())
    ranks = repro["provenance"]["precision"]["rank_verification"]
    if ranks["status"] != "passed" or ranks["world_size"] != 8 or sorted(
        state["rank"] for state in ranks["states"]
    ) != list(range(8)):
        raise ValueError(f"Gate did not verify precision on all eight ranks: {output}")
    with (output / "metrics.jsonl").open() as metrics:
        rows = [json.loads(line) for line in metrics]
    train = {row["step"]: row["values"] for row in rows if row["event"] == "train" and "loss" in row["values"]}
    if sorted(train) != list(range(1, GATE_UPDATES + 1)) or any(
        values["gradients_all_finite"] != 1
        or not all(math.isfinite(values[key]) for key in ("loss", "gradient_norm_before_clip", "gradient_norm_after_clip"))
        for values in train.values()
    ):
        raise ValueError(f"Gate did not verify live finite loss and gradient norms at every update: {output}")
    validation = [row for row in rows if row["event"] == "validation"]
    if len(validation) != 1 or validation[0]["step"] != GATE_UPDATES:
        raise ValueError(f"Gate did not validate once, at step {GATE_UPDATES}: {output}")
    values = validation[0]["values"]
    if (values["gate_validation_structures"], values["ema_updates"], values["weights_source_ema"]) != (
        GATE_VALIDATION_STRUCTURES, GATE_UPDATES, 1
    ) or not math.isfinite(values["loss"]):
        raise ValueError(f"Gate did not validate the full inventory with the step-{GATE_UPDATES} EMA: {output}")
    return {"checked_training_steps": sorted(train), "verified_ranks": ranks["world_size"],
            "validation_structures": values["gate_validation_structures"], "schedule": schedule}


def launch(handoff, phase, args, run, env, parent=None):
    output = run / phase
    config_path = run / f"{phase}.toml"
    parent_record = run / "c-parent.json"
    config = resolved_config(handoff, phase, args, run, parent)
    if config_path.exists():
        import tomllib

        if tomllib.loads(config_path.read_text()) != config:
            raise ValueError(f"Existing config differs from the requested run: {config_path}")
    else:
        handoff.write_config(config_path, config)
    if phase == "c":
        expected_parent = {**parent, "resolved_c_config_sha256": handoff.sha256(config_path)}
        if parent_record.exists():
            if json.loads(parent_record.read_text()) != expected_parent:
                raise ValueError("Existing C parent record differs from this NC EMA")
        else:
            handoff.write_json(parent_record, expected_parent)

    status = "completed.json" if args.mode == "full" else "interrupted.json"
    if not (output / status).exists():
        resume = get_resume_checkpoint(output)
        checkpoint = None
        if resume:
            checkpoint, step = resume
            recover_metrics(run, output, step)
            recover_phase_checkpoint(output, checkpoint, step, handoff.PHASES[phase], args.mode, args.steps)
        if not checkpoint and output.exists() and any(output.iterdir()):
            previous = run / "attempts" / f"{phase}-{time_ns()}"
            previous.parent.mkdir(exist_ok=True)
            output.rename(previous)
            print(f"Preserved incomplete {phase} attempt at {previous}", flush=True)

    if not (output / status).exists():
        command = [sys.executable, "-B"]
        if args.gpus > 1:
            command += ["-m", "torch.distributed.run", "--standalone", "--max_restarts=0",
                        f"--nproc_per_node={args.gpus}"]
        command += [str(WORKER), "--precision", args.precision, "--config", str(config_path)]
        if args.mode == "gpu-gate":
            command.append("--gpu-gate")
        if args.mode != "full":
            command += ["--stop-after-steps", str(args.steps)]
        if checkpoint:
            command += ["--resume-from", str(checkpoint)]
        print(shlex.join(command), flush=True)
        log_path = run / f"{phase}-console.log"
        with log_path.open("a") as log:
            print(shlex.join(command), file=log, flush=True)
            result = subprocess.run(command, cwd=HANDOFF_ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            from collections import deque

            with log_path.open() as log:
                sys.stderr.writelines(deque(log, maxlen=40))
            result.check_returncode()

    best = handoff.get_best(output, phase, args.mode, args.steps)
    if phase == "c":
        handoff.verify_c_parent(output, parent)
    if args.mode == "gpu-gate":
        best["gate"] = verify_gpu_gate(output, handoff.PHASES[phase])
    phase_result = run / f"{phase}-result.json"
    if not phase_result.exists():
        handoff.write_json(phase_result, best)
    print(f"{phase.upper()} completed {best['completed_steps']} updates; EMA {best['checkpoint']}",
          flush=True)
    return best


def run_probe(env, source=SOURCE):
    env = dict(env, PYTHONPATH=f"{source / 'src'}:{source / 'orb-models'}")
    probe = subprocess.run(
        [sys.executable, "-B", "-c",
         "import json, platform, torch; import orbv3_repro.cli; "
         "print(json.dumps(dict(python=platform.python_version(), torch=torch.__version__, "
         "cuda=torch.version.cuda, visible_gpus=torch.cuda.device_count())))"],
        env=env, cwd=HANDOFF_ROOT, capture_output=True, text=True,
    )
    if probe.returncode:
        sys.stderr.write(probe.stderr)
        probe.check_returncode()
    return json.loads(probe.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "cpu-smoke", "gpu-smoke", "gpu-gate", "full"))
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--gpus", type=int, choices=range(1, 9))
    parser.add_argument("--steps", type=int, default=GATE_UPDATES, help="Updates per phase for smoke mode")
    parser.add_argument("--local-batch", type=int, default=128, help="NC microbatch for smoke mode")
    parser.add_argument("--resume", action="store_true", help="Continue an existing matching run")
    args = parser.parse_args()
    eight_rank = args.mode in ("full", "gpu-gate")
    if args.gpus is None:
        args.gpus = 8 if eight_rank else 1
    if eight_rank and args.gpus != 8:
        parser.error(f"{args.mode} mode requires exactly eight GPUs on one host")
    if args.mode != "preflight" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_name or ""):
        parser.error("supply --run-name with letters, digits, dashes, underscores or periods")
    if args.mode == "cpu-smoke" and (args.gpus != 1 or args.precision != "fp32"):
        parser.error("cpu-smoke is available for the single-process FP32 path")
    if args.mode == "gpu-gate" and (args.steps != GATE_UPDATES or not args.run_name.startswith("gate-")):
        parser.error(f"gpu-gate requires exactly {GATE_UPDATES} updates and a run name beginning with gate-")
    if args.steps < 1 or args.local_batch < 2 or args.local_batch % 2:
        parser.error("smoke needs positive --steps and an even --local-batch of at least 2")
    handoff = load_handoff()
    env = worker_environment(args.precision)
    source = stage_frozen_source(handoff)
    env["FIELDSENSE_TRAINING_SOURCE"] = str(source)
    print("Verifying frozen FieldSense source, inputs and dataset metadata", file=sys.stderr, flush=True)
    started = monotonic()
    provenance = handoff.verify_inputs()
    print(f"Frozen FieldSense verification finished in {monotonic() - started:.1f}s",
          file=sys.stderr, flush=True)
    print(f"Probing the training runtime at {sys.executable}", file=sys.stderr, flush=True)
    started = monotonic()
    provenance["runtime"] = run_probe(env, source)
    print(f"Training runtime probe finished in {monotonic() - started:.1f}s",
          file=sys.stderr, flush=True)
    if args.mode == "preflight":
        print(json.dumps(provenance, indent=2))
        return
    if args.mode != "cpu-smoke" and provenance["runtime"]["visible_gpus"] < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} GPU(s) but found {provenance['runtime']['visible_gpus']}")
    launch_record = {
        **provenance, "mode": args.mode, "precision": args.precision, "ranks": args.gpus,
        "smoke_updates_per_phase": None if eight_rank else args.steps,
        "smoke_nc_microbatch": None if eight_rank else args.local_batch,
        "original_ranks": 8,
    }
    if args.mode == "gpu-gate":
        launch_record.update(gate_updates_per_phase=GATE_UPDATES, gate_validation_structures=GATE_VALIDATION_STRUCTURES)
    run = ROOT / "runs" / args.run_name
    run.parent.mkdir(exist_ok=True)
    run.mkdir(exist_ok=args.resume)
    with (run / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch_path = run / "launch.json"
        if launch_path.exists():
            prior = json.loads(launch_path.read_text())
            if prior != launch_record:
                raise ValueError(f"Cannot resume with different run settings: {launch_path}")
        else:
            handoff.write_json(launch_path, launch_record)
        nc = launch(handoff, "nc", args, run, env)
        c = launch(handoff, "c", args, run, env, parent=nc)
        result = run / "workflow-result.json"
        if not result.exists():
            handoff.write_json(result, {"mode": args.mode, "precision": args.precision, "nc": nc, "c": c})


if __name__ == "__main__":
    main()
