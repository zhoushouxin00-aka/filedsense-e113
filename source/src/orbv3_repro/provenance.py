"""Run provenance and append-only metric records."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

import torch


_GIT_OBJECT_ID = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_directory(path: Path) -> Path:
    git_entry = path / ".git"
    if git_entry.is_dir():
        return git_entry.resolve()
    payload = git_entry.read_text(encoding="utf-8").strip()
    prefix = "gitdir:"
    if not payload.lower().startswith(prefix):
        raise ValueError(f"invalid gitdir file: {git_entry}")
    target = Path(payload[len(prefix) :].strip())
    if not target.is_absolute():
        target = git_entry.parent / target
    resolved = target.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    return resolved


def _git_reference_roots(git_dir: Path) -> tuple[Path, ...]:
    roots = [git_dir]
    common_dir_file = git_dir / "commondir"
    if common_dir_file.is_file():
        common_dir = Path(common_dir_file.read_text(encoding="utf-8").strip())
        if not common_dir.is_absolute():
            common_dir = git_dir / common_dir
        resolved = common_dir.resolve()
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _validate_reference_name(reference: str) -> None:
    candidate = Path(reference)
    if (
        not reference.startswith("refs/")
        or candidate.is_absolute()
        or ".." in candidate.parts
    ):
        raise ValueError(f"unsafe git reference: {reference}")


def _read_packed_reference(root: Path, reference: str) -> str | None:
    packed_refs = root / "packed-refs"
    if not packed_refs.is_file():
        return None
    for line in packed_refs.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "^")):
            continue
        object_id, separator, name = line.partition(" ")
        if separator and name == reference and _GIT_OBJECT_ID.fullmatch(object_id):
            return object_id.lower()
    return None


def _read_git_head(path: Path) -> str:
    git_dir = _git_directory(path)
    roots = _git_reference_roots(git_dir)
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if _GIT_OBJECT_ID.fullmatch(head):
        return head.lower()
    prefix = "ref:"
    if not head.startswith(prefix):
        raise ValueError(f"invalid Git HEAD: {git_dir / 'HEAD'}")
    reference = head[len(prefix) :].strip()
    _validate_reference_name(reference)
    for root in roots:
        loose_ref = root / reference
        if loose_ref.is_file():
            object_id = loose_ref.read_text(encoding="utf-8").strip()
            if _GIT_OBJECT_ID.fullmatch(object_id):
                return object_id.lower()
            raise ValueError(f"invalid loose Git reference: {loose_ref}")
    for root in roots:
        object_id = _read_packed_reference(root, reference)
        if object_id is not None:
            return object_id
    raise FileNotFoundError(f"unresolved Git reference: {reference}")


def _read_bundle_source(
    path: Path,
) -> tuple[str, str | None, Path, Mapping[str, Any] | None]:
    """Recover immutable source identity from an exported source bundle."""
    if path.name == "orb-models":
        bundle_path = path.parent / "BUNDLE_INFO.json"
        section_name = "official_source"
    else:
        bundle_path = path / "BUNDLE_INFO.json"
        section_name = "project"
    payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    section = payload.get(section_name)
    if not isinstance(section, Mapping):
        raise ValueError(f"bundle source section is missing: {section_name}")
    commit = section.get("commit")
    if not isinstance(commit, str) or not _GIT_OBJECT_ID.fullmatch(commit):
        raise ValueError(f"bundle source commit is invalid: {section_name}")
    describe = section.get("tag")
    if describe is not None and not isinstance(describe, str):
        raise ValueError(f"bundle source tag is invalid: {section_name}")
    overlay = payload.get("aliyun_overlay")
    if overlay is not None:
        if not isinstance(overlay, Mapping):
            raise ValueError("bundle overlay record is invalid")
        files = overlay.get("files")
        if not isinstance(files, Mapping) or not files:
            raise ValueError("bundle overlay file manifest is invalid")
        for relative, expected_sha256 in files.items():
            if not isinstance(relative, str) or not isinstance(expected_sha256, str):
                raise ValueError("bundle overlay file entry is invalid")
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"unsafe bundle overlay path: {relative}")
            candidate = (bundle_path.parent / relative_path).resolve()
            candidate.relative_to(bundle_path.parent.resolve())
            if sha256_file(candidate) != expected_sha256:
                raise ValueError(f"bundle overlay hash differs: {relative}")
    return commit.lower(), describe, bundle_path.resolve(), overlay


def git_record(path: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    try:
        return {
            "path": str(path.resolve()),
            "commit": run("rev-parse", "HEAD"),
            "describe": run("describe", "--tags", "--always", "--dirty"),
            "dirty": bool(run("status", "--porcelain")),
            "collection_method": "git-cli",
            "git_cli_error": None,
        }
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        error_code = (
            "git-cli-unavailable"
            if isinstance(error, FileNotFoundError)
            else "git-cli-failed"
        )
    try:
        commit = _read_git_head(path)
        method = "git-metadata-fallback"
    except (OSError, ValueError):
        error_code += ";git-metadata-unreadable"
        try:
            commit, describe, bundle_path, overlay = _read_bundle_source(path)
        except (OSError, ValueError, json.JSONDecodeError):
            commit = None
            method = "unavailable"
        else:
            record = {
                "path": str(path.resolve()),
                "commit": commit,
                "describe": describe,
                "dirty": overlay is not None,
                "collection_method": "bundle-info-fallback",
                "git_cli_error": error_code,
                "bundle_info_path": str(bundle_path),
                "bundle_info_sha256": sha256_file(bundle_path),
            }
            if overlay is not None:
                record["bundle_overlay"] = dict(overlay)
            return record
    return {
        "path": str(path.resolve()),
        "commit": commit,
        "describe": None,
        "dirty": None,
        "collection_method": method,
        "git_cli_error": error_code,
    }


def environment_record() -> dict[str, Any]:
    return {
        "created_at": utc_now(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


class EventLogger(Protocol):
    def log(self, event: str, step: int, values: Mapping[str, Any]) -> None: ...

    def finish(self, exit_code: int = 0) -> None: ...


class JsonlLogger:
    """Minimal rank-zero append-only event logger."""

    def __init__(self, path: Path, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, step: int, values: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        record = {
            "time": utc_now(),
            "event": event,
            "step": step,
            "values": dict(values),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def finish(self, exit_code: int = 0) -> None:
        del exit_code


class CompositeLogger:
    """Fan out one rank-zero event stream to independent logging sinks."""

    def __init__(self, loggers: Sequence[EventLogger]):
        self.loggers = tuple(loggers)

    def log(self, event: str, step: int, values: Mapping[str, Any]) -> None:
        for logger in self.loggers:
            logger.log(event, step, values)

    def finish(self, exit_code: int = 0) -> None:
        for logger in reversed(self.loggers):
            logger.finish(exit_code)
