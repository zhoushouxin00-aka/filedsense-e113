"""Filesystem-only checkpoint routing; does not change the training configuration."""

from pathlib import Path


def checkpoint_directory(run_dir: Path, explicit: str | None, *, resume: bool) -> Path:
    directory = Path(explicit).expanduser() if explicit else run_dir / "checkpoints"
    if explicit and not directory.is_absolute():
        raise ValueError("--checkpoint-dir must be an absolute physical path")
    if explicit and directory.resolve() != directory:
        raise ValueError("--checkpoint-dir must not contain symlinks or parent traversal")
    directory = directory.resolve()
    run_dir = run_dir.resolve()
    if directory == run_dir or directory in run_dir.parents:
        raise ValueError("checkpoint directory must not contain the run metadata directory")
    if explicit and directory.exists():
        if not directory.is_dir():
            raise ValueError("checkpoint output is not a directory")
        if any(directory.iterdir()) and not resume:
            raise FileExistsError("checkpoint directory is not empty; choose a new run ID")
    return directory
