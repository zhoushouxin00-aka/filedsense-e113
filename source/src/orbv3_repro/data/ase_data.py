"""ASE database datasets, stable splitting, fingerprints, and loaders."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import hashlib
import json
import os
import random
import zipfile

import ase
import ase.db
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from orb_models.dataset import augmentations
from orb_models.dataset.base_datasets import AtomsDataset
from orb_models.forcefield import atomic_system, base, property_definitions
from orb_models.forcefield.atomic_system import SystemConfig
from orb_models import utils

from orbv3_repro.config import (
    DataConfig,
    DenoisingConfig,
    LEGACY_DENOISING_HYPOTHESIS,
    ORB_V2_DENOISING_HYPOTHESIS,
    denoising_config_record,
)
from orbv3_repro.data.denoising import (
    GaussianDenoisingDataset,
    OrbV2DenoisingCollator,
)
from orbv3_repro.data.omat24_manifest import load_manifest, select_shards
from orbv3_repro.data.sampler import (
    AtomBudgetBatchSampler,
    StreamingShardBatchSampler,
)
from orbv3_repro.provenance import sha256_file


_DATABASE_SUFFIXES = {".aselmdb", ".db"}


def _validation_balance_policy(
    scope: str, manifest: dict[str, Any] | None, training_policy: str
) -> str:
    """Keep every OMat24 validation structure without changing training tails.

    Validation is finite and deterministic, so dropping its last distributed
    group would silently change the reported metric.  ``rebalance`` splits that
    group across ranks without padding or duplication.  Training continues to
    use the caller's policy (normally ``drop``), preserving fixed-size update
    windows and the established step count.
    """
    del manifest  # Scope is the stable contract; subset identifiers are optional.
    return "rebalance" if scope in {"omat24-1m", "omat24-aimd", "omat24-local-full"} else training_policy


def _connect_database(path: Path):
    """Open supported ASE databases without ever enabling LMDB writes."""
    try:
        if path.suffix == ".aselmdb":
            return ase.db.connect(
                str(path), readonly=True, use_lock_file=False
            )
        return ase.db.connect(str(path), serial=True, type="db")
    except (ModuleNotFoundError, ValueError) as exc:
        if path.suffix == ".aselmdb":
            raise RuntimeError(
                "ASE-LMDB support is unavailable; sync the locked project "
                "environment containing ase-db-backends==0.10.0"
            ) from exc
        raise


def _close_database(database: Any) -> None:
    closer = getattr(database, "close", None)
    if closer is not None:
        closer()


def _resolve_database_files(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        if path.suffix not in _DATABASE_SUFFIXES:
            raise ValueError(
                f"unsupported ASE database suffix for {path}; expected .db or .aselmdb"
            )
        return (path.resolve(),)
    if not path.is_dir():
        raise FileNotFoundError(f"ASE database source not found: {path}")
    files = tuple(
        sorted(
            candidate.resolve()
            for candidate in path.rglob("*")
            if candidate.is_file() and candidate.suffix in _DATABASE_SUFFIXES
        )
    )
    if not files:
        raise FileNotFoundError(f"no .db or .aselmdb files found under: {path}")
    return files


def _database_length(path: Path) -> int:
    database = _connect_database(path)
    try:
        return int(len(database))
    finally:
        _close_database(database)


def _scan_structure_sizes(path: Path, expected_count: int) -> np.ndarray:
    database = _connect_database(path)
    try:
        sizes = np.fromiter(
            (int(row.natoms) for row in database.select()),
            dtype=np.int32,
            count=expected_count,
        )
    finally:
        _close_database(database)
    if len(sizes) != expected_count:
        raise ValueError(
            f"database row count changed while inspecting {path}: "
            f"expected {expected_count}, found {len(sizes)}"
        )
    return sizes


@dataclass(frozen=True)
class ResolvedAseSource:
    root: Path
    files: tuple[Path, ...]
    shard_lengths: tuple[int, ...]
    cumulative_lengths: tuple[int, ...]
    structure_sizes: np.ndarray | None
    metadata_files: tuple[Path, ...]
    shard_metadata_files: tuple[Path | None, ...]
    shard_metadata_offsets: tuple[int | None, ...]
    shard_fingerprints: tuple[str, ...] = ()

    @property
    def sample_count(self) -> int:
        return int(self.cumulative_lengths[-1])


def _load_structure_sizes(
    files: tuple[Path, ...], shard_lengths: tuple[int, ...]
) -> tuple[np.ndarray, tuple[Path, ...]]:
    """Use per-directory metadata when exact, otherwise scan database rows."""
    arrays: list[np.ndarray] = []
    metadata_files: list[Path] = []
    parents: list[Path] = []
    for path in files:
        if path.parent not in parents:
            parents.append(path.parent)

    for parent in parents:
        group = [index for index, path in enumerate(files) if path.parent == parent]
        expected_count = sum(shard_lengths[index] for index in group)
        metadata_path = parent / "metadata.npz"
        metadata_sizes: np.ndarray | None = None
        if metadata_path.is_file():
            with np.load(metadata_path, allow_pickle=False) as metadata:
                if "natoms" in metadata:
                    candidate = np.asarray(metadata["natoms"])
                    if (
                        candidate.ndim == 1
                        and np.issubdtype(candidate.dtype, np.integer)
                        and len(candidate) == expected_count
                        and np.all(candidate > 0)
                    ):
                        metadata_sizes = candidate.astype(np.int32, copy=False)
                        metadata_files.append(metadata_path.resolve())
        if metadata_sizes is not None:
            arrays.append(metadata_sizes)
            continue
        arrays.extend(
            _scan_structure_sizes(files[index], shard_lengths[index]) for index in group
        )

    sizes = np.concatenate(arrays) if len(arrays) > 1 else arrays[0]
    expected_total = sum(shard_lengths)
    if len(sizes) != expected_total:
        raise ValueError(
            f"structure-size metadata has {len(sizes)} rows, expected {expected_total}"
        )
    return sizes, tuple(metadata_files)


def _resolve_source(path: Path) -> ResolvedAseSource:
    files = _resolve_database_files(path)
    shard_lengths = tuple(_database_length(database) for database in files)
    if any(length < 1 for length in shard_lengths):
        empty = files[shard_lengths.index(0)]
        raise ValueError(f"ASE database is empty: {empty}")
    cumulative_lengths = tuple(
        int(value) for value in np.cumsum(shard_lengths, dtype=np.int64)
    )
    structure_sizes, metadata_files = _load_structure_sizes(files, shard_lengths)
    return ResolvedAseSource(
        root=path.resolve(),
        files=files,
        shard_lengths=shard_lengths,
        cumulative_lengths=cumulative_lengths,
        structure_sizes=structure_sizes,
        metadata_files=metadata_files,
        shard_metadata_files=tuple(None for _ in files),
        shard_metadata_offsets=tuple(None for _ in files),
    )


def _limited_manifest_records(
    records: list[dict[str, Any]],
    *,
    shard_limit: int,
    sample_limit: int,
    samples_per_shard_limit: int,
) -> list[dict[str, Any]]:
    selected = records[:shard_limit] if shard_limit else records
    output: list[dict[str, Any]] = []
    remaining = sample_limit
    for record in selected:
        count = int(record["sample_count"])
        if samples_per_shard_limit:
            count = min(count, samples_per_shard_limit)
        if sample_limit:
            if remaining <= 0:
                break
            count = min(count, remaining)
            remaining -= count
        updated = dict(record)
        updated["selected_sample_count"] = count
        output.append(updated)
    if not output or sum(int(record["selected_sample_count"]) for record in output) < 1:
        raise ValueError("manifest selection contains no samples")
    return output


def _manifest_source(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    scope: str,
    split: str,
    shard_limit: int,
    sample_limit: int,
    samples_per_shard_limit: int,
) -> tuple[ResolvedAseSource, list[dict[str, Any]]]:
    records = _limited_manifest_records(
        select_shards(manifest, scope=scope, split=split),
        shard_limit=shard_limit,
        sample_limit=sample_limit,
        samples_per_shard_limit=samples_per_shard_limit,
    )
    root = Path(manifest["inventory_root"]).expanduser().resolve()
    files = tuple((root / record["file"]).resolve() for record in records)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"manifest database not found: {path}")
    shard_lengths = tuple(int(record["selected_sample_count"]) for record in records)
    cumulative_lengths = tuple(
        int(value) for value in np.cumsum(shard_lengths, dtype=np.int64)
    )
    shard_metadata_files: list[Path | None] = []
    shard_metadata_offsets: list[int | None] = []
    for record in records:
        relative = str(record.get("metadata_file", ""))
        path = (root / relative).resolve() if relative else None
        shard_metadata_files.append(path if path is not None and path.is_file() else None)
        offset = record.get("metadata_offset")
        shard_metadata_offsets.append(int(offset) if offset is not None else None)
    metadata_files = tuple(
        dict.fromkeys(path for path in shard_metadata_files if path is not None)
    )
    return (
        ResolvedAseSource(
            root=root,
            files=files,
            shard_lengths=shard_lengths,
            cumulative_lengths=cumulative_lengths,
            structure_sizes=None,
            metadata_files=metadata_files,
            shard_metadata_files=tuple(shard_metadata_files),
            shard_metadata_offsets=tuple(shard_metadata_offsets),
            shard_fingerprints=tuple(str(record["fingerprint"]) for record in records),
        ),
        records,
    )


def _shard_structure_sizes(source: ResolvedAseSource, shard_index: int) -> np.ndarray:
    expected_count = source.shard_lengths[shard_index]
    if source.structure_sizes is not None:
        start = source.cumulative_lengths[shard_index - 1] if shard_index else 0
        return source.structure_sizes[start : start + expected_count]
    metadata_path = source.shard_metadata_files[shard_index]
    metadata_offset = source.shard_metadata_offsets[shard_index]
    if metadata_path is not None and metadata_offset is not None:
        return _stored_npz_integer_slice(
            metadata_path,
            key="natoms",
            start=metadata_offset,
            count=expected_count,
        )
    exact_metadata = metadata_path is not None and (
        metadata_path.name.startswith("metadata_db_")
        or metadata_path.name
        == f"metadata_{source.files[shard_index].stem}.npz"
        or sum(path.parent == source.files[shard_index].parent for path in source.files)
        == 1
    )
    if exact_metadata:
        assert metadata_path is not None
        with np.load(metadata_path, allow_pickle=False) as metadata:
            if "natoms" not in metadata:
                raise ValueError(f"metadata has no natoms array: {metadata_path}")
            sizes = np.asarray(metadata["natoms"])
        if len(sizes) < expected_count:
            raise ValueError(
                f"metadata {metadata_path} has {len(sizes)} rows, "
                f"below selected count {expected_count}"
            )
        sizes = sizes[:expected_count]
        if len(sizes) and (
            not np.issubdtype(sizes.dtype, np.integer) or np.any(sizes < 1)
        ):
            raise ValueError(f"invalid natoms metadata: {metadata_path}")
        return sizes.astype(np.int32, copy=False)
    # A small number of training shards only have family-wide metadata. Scan
    # that shard alone when it is reached; memory remains bounded by one shard.
    return _scan_structure_sizes(source.files[shard_index], expected_count)


def _stored_npz_integer_slice(
    path: Path, *, key: str, start: int, count: int
) -> np.ndarray:
    """Read one shard from an uncompressed NPZ member without loading all rows."""
    if start < 0 or count < 0:
        raise ValueError("metadata slice start/count cannot be negative")
    member_name = f"{key}.npy"
    with zipfile.ZipFile(path) as archive:
        try:
            member = archive.getinfo(member_name)
        except KeyError as exc:
            raise ValueError(f"metadata has no {key} array: {path}") from exc
        if member.compress_type != zipfile.ZIP_STORED:
            raise ValueError(
                f"aggregate metadata must store {member_name} uncompressed for "
                f"bounded-memory shard reads: {path}"
            )

    with path.open("rb") as handle:
        handle.seek(member.header_offset + 26)
        name_length = int.from_bytes(handle.read(2), "little")
        extra_length = int.from_bytes(handle.read(2), "little")
        handle.seek(member.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            shape, fortran_order, dtype = np.lib.format._read_array_header(
                handle, version
            )
        data_offset = handle.tell()
    if len(shape) != 1 or not np.issubdtype(dtype, np.integer):
        raise ValueError(f"metadata {key} must be a one-dimensional integer array: {path}")
    if start + count > int(shape[0]):
        raise ValueError(
            f"metadata slice [{start}:{start + count}] exceeds {key} length "
            f"{shape[0]}: {path}"
        )
    mapped = np.memmap(
        path,
        mode="r",
        dtype=dtype,
        offset=data_offset,
        shape=shape,
        order="F" if fortran_order else "C",
    )
    try:
        result = np.asarray(mapped[start : start + count], dtype=np.int32).copy()
    finally:
        mmap_handle = getattr(mapped, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
    if len(result) and np.any(result < 1):
        raise ValueError(f"metadata contains non-positive atom counts: {path}")
    return result


class DeterministicAseDatabaseDataset(AtomsDataset):
    """Read SQLite or ASE-LMDB shards with deterministic augmentation."""

    def __init__(
        self,
        name: str,
        source: ResolvedAseSource,
        *,
        system_config: SystemConfig,
        target_config: property_definitions.PropertyConfig,
        augmentations: list[Callable[[ase.Atoms], None]],
        base_seed: int,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            name=name,
            system_config=system_config,
            augmentations=augmentations,
        )
        self.source = source
        self.target_config = target_config
        self.base_seed = int(base_seed)
        self.epoch = 0
        self.dtype = dtype if dtype is not None else torch.get_default_dtype()
        self.constraints: list[Callable[..., None]] = []
        # A mixed/reweighted manifest may list the same LMDB path more than
        # once. LMDB refuses opening one environment twice in a process, so
        # share one read-only handle per resolved path rather than per logical
        # shard occurrence.
        self._databases: dict[Path, Any] = {}
        self._database_pid = os.getpid()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _close_connections(self) -> None:
        for database in getattr(self, "_databases", {}).values():
            _close_database(database)
        self._databases = {}

    def _database(self, shard_index: int):
        pid = os.getpid()
        if pid != self._database_pid:
            self._close_connections()
            self._database_pid = pid
        path = self.source.files[shard_index]
        if path not in self._databases:
            self._databases[path] = _connect_database(path)
        return self._databases[path]

    def _row(self, index: int):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_index = bisect_right(self.source.cumulative_lengths, index)
        previous = (
            self.source.cumulative_lengths[shard_index - 1]
            if shard_index > 0
            else 0
        )
        local_index = index - previous
        return self._database(shard_index).get(local_index + 1)

    def _item_from_row(self, index: int, row: Any):
        atoms = row.toatoms()
        atoms.info = {}
        atoms.info.update(self.target_config.extract(row, self.name, "targets"))
        for augmentation in self.augmentations:
            augmentation(atoms)
        atoms.set_constraint(None)
        for constraint_fn in self.constraints:
            constraint_fn(atoms, row.data, self.name)
        return atomic_system.ase_atoms_to_atom_graphs(
            atoms=atoms,
            system_config=self.system_config,
            edge_method="knn_scipy",
            device=torch.device("cpu"),
            wrap=True,
            system_id=index,
            output_dtype=self.dtype,
            graph_construction_dtype=self.dtype,
        )

    def __getitem__(self, index: int):
        sample_seed = _sample_seed(self.base_seed, self.epoch, index)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        with torch.random.fork_rng(devices=[]):
            random.seed(sample_seed)
            np.random.seed(sample_seed % (2**32))
            torch.random.default_generator.manual_seed(sample_seed)
            try:
                return self._item_from_row(index, self._row(index))
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)

    def get_atom(self, index: int) -> ase.Atoms:
        return self._row(index).toatoms()

    def get_atom_and_metadata(self, index: int) -> tuple[ase.Atoms, dict[str, Any]]:
        row = self._row(index)
        metadata = row.data if isinstance(row.data, dict) else {}
        return row.toatoms(), metadata

    def __len__(self) -> int:
        return self.source.sample_count

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_databases"] = {}
        state["_database_pid"] = os.getpid()
        return state

    def __del__(self) -> None:
        self._close_connections()


def _sample_seed(base_seed: int, epoch: int, index: int) -> int:
    payload = f"{base_seed}:{epoch}:{index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


@dataclass
class DataBundle:
    train_dataset: Dataset
    validation_dataset: Dataset | None
    train_sampler: Sampler[list[int]]
    validation_sampler: Sampler[list[int]] | None
    train_loader: DataLoader
    validation_loader: DataLoader | None
    train_generator: torch.Generator
    validation_generator: torch.Generator | None
    manifest: dict[str, Any]
    train_indices: list[int] | None
    validation_indices: list[int] | None


def _file_record(path: Path, mode: str) -> dict[str, Any]:
    stat = path.stat()
    record: dict[str, Any] = {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if mode == "sha256":
        record["sha256"] = sha256_file(path)
    return record


def _source_record(source: ResolvedAseSource, mode: str) -> dict[str, Any]:
    return {
        "path": str(source.root),
        "kind": "file" if source.root.is_file() else "directory",
        "sample_count": source.sample_count,
        "databases": [_file_record(path, mode) for path in source.files],
        "metadata": [_file_record(path, mode) for path in source.metadata_files],
    }


def _split_indices(length: int, fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if fraction <= 0.0:
        return list(range(length)), []
    validation_count = max(1, round(length * fraction))
    if validation_count >= length:
        raise ValueError("validation split would leave no training samples")
    order = list(range(length))
    random.Random(seed).shuffle(order)
    validation = sorted(order[:validation_count])
    training = sorted(order[validation_count:])
    return training, validation


def _index_fingerprint(indices: list[int]) -> str:
    payload = json.dumps(indices, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _set_dataset_epoch(dataset: Dataset, epoch: int) -> None:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    setter = getattr(dataset, "set_epoch", None)
    if setter is not None:
        setter(epoch)


def set_bundle_epoch(bundle: DataBundle, epoch: int) -> None:
    _set_dataset_epoch(bundle.train_dataset, epoch)
    collate_setter = getattr(bundle.train_loader.collate_fn, "set_epoch", None)
    if collate_setter is not None:
        collate_setter(epoch)
    bundle.train_sampler.set_epoch(epoch)


def _wrap_denoising_dataset(
    dataset: Dataset,
    config: DenoisingConfig,
    *,
    base_seed: int,
    vary_by_epoch: bool,
) -> Dataset:
    if config.hypothesis_id == LEGACY_DENOISING_HYPOTHESIS:
        return GaussianDenoisingDataset(
            dataset,
            config,
            base_seed=base_seed,
            vary_by_epoch=vary_by_epoch,
        )
    if config.hypothesis_id == ORB_V2_DENOISING_HYPOTHESIS:
        # Orb-v2 timesteps must be coordinated across the final dynamic batch,
        # so corruption is deferred to the collator below.
        return dataset
    raise ValueError(f"unsupported denoising hypothesis: {config.hypothesis_id}")


def _make_dataset(
    source: ResolvedAseSource,
    config: DataConfig,
    system_config: SystemConfig,
    *,
    augmentation: bool,
    base_seed: int,
    supervised_targets: bool,
) -> DeterministicAseDatabaseDataset:
    target_config = property_definitions.instantiate_property_config(
        {"graph": ["energy", "stress"], "node": ["forces"]}
        if supervised_targets
        else None
    )
    if supervised_targets and config.dataset_name.lower() in {
        "mptrj",
        "mptrj+salex",
    }:
        target_config.graph_properties["stress"] = (
            property_definitions.PropertyDefinition(
                name="stress",
                dim=6,
                domain="real",
                row_to_property_fn=_periodic_stress_row_fn,
            )
        )
    transform = augmentations.rotate_randomly
    if config.augmentation_group == "o3":
        from .orthogonal import rotate_and_invert_randomly
        transform = rotate_and_invert_randomly
    transforms = [transform] if augmentation else []
    return DeterministicAseDatabaseDataset(
        config.dataset_name,
        source,
        system_config=system_config,
        target_config=target_config,
        augmentations=transforms,
        base_seed=base_seed,
    )


def _periodic_stress_row_fn(row: Any, dataset: str) -> torch.Tensor:
    """Convert MPTrj matrices or sAlex Voigt vectors to ORB ordering."""
    del dataset
    if not hasattr(row, "stress"):
        raise ValueError(f"periodic row {row.id} has no stress attribute")
    stress = np.asarray(row.stress, dtype=np.float64)
    if stress.shape == (6,):
        voigt = stress.copy()
    elif stress.shape == (3, 3):
        stress = 0.5 * (stress + stress.T)
        voigt = np.asarray(
            [
                stress[0, 0],
                stress[1, 1],
                stress[2, 2],
                stress[1, 2],
                stress[0, 2],
                stress[0, 1],
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(
            f"periodic row {row.id} stress has shape {stress.shape}, "
            "expected (3, 3) or (6,)"
        )
    if not np.isfinite(voigt).all():
        raise ValueError(f"periodic row {row.id} stress contains non-finite values")
    return torch.from_numpy(voigt)


def _mptrj_stress_row_fn(row: Any, dataset: str) -> torch.Tensor:
    """Backward-compatible name for the periodic stress conversion."""
    return _periodic_stress_row_fn(row, dataset)


def build_data_bundle(
    config: DataConfig,
    system_config: SystemConfig,
    *,
    seed: int,
    rank: int,
    world_size: int,
    balance_policy: str,
    task: str = "supervised",
    denoising_config: DenoisingConfig | None = None,
) -> DataBundle:
    if task not in {"supervised", "denoising"}:
        raise ValueError("task must be supervised or denoising")
    if task == "denoising" and (
        denoising_config is None or not denoising_config.enabled
    ):
        raise ValueError("the denoising task requires an enabled denoising config")
    manifest_mode = config.dataset_scope != "explicit-paths"
    inventory_manifest: dict[str, Any] | None = None
    manifest_path: Path | None = None
    selected_train_records: list[dict[str, Any]] = []
    selected_validation_records: list[dict[str, Any]] = []
    if manifest_mode:
        manifest_path = Path(config.manifest_path).expanduser().resolve()
        inventory_manifest = load_manifest(manifest_path)
        train_source, selected_train_records = _manifest_source(
            inventory_manifest,
            manifest_path=manifest_path,
            scope=config.dataset_scope,
            split="train",
            shard_limit=config.train_shard_limit,
            sample_limit=config.train_sample_limit,
            samples_per_shard_limit=config.train_samples_per_shard_limit,
        )
        validation_source, selected_validation_records = _manifest_source(
            inventory_manifest,
            manifest_path=manifest_path,
            scope=config.dataset_scope,
            split="validation",
            shard_limit=config.validation_shard_limit,
            sample_limit=config.validation_sample_limit,
            samples_per_shard_limit=config.validation_samples_per_shard_limit,
        )
        validation_path: Path | None = validation_source.root
    else:
        train_path = Path(config.train_path).expanduser().resolve()
        train_source = _resolve_source(train_path)
        validation_path = (
            Path(config.validation_path).expanduser().resolve()
            if config.validation_path
            else None
        )
        if validation_path == train_path:
            raise ValueError(
                "train_path and validation_path resolve to the same database; leave "
                "validation_path empty and use validation_fraction for a disjoint split"
            )
        validation_source = (
            _resolve_source(validation_path) if validation_path is not None else None
        )
        if validation_source is not None and set(train_source.files).intersection(
            validation_source.files
        ):
            raise ValueError(
                "training and validation sources contain overlapping databases"
            )

    train_base = _make_dataset(
        train_source,
        config,
        system_config,
        augmentation=config.train_augmentation,
        base_seed=seed,
        supervised_targets=task == "supervised",
    )
    if task == "denoising":
        train_base = _wrap_denoising_dataset(
            train_base,
            denoising_config,
            base_seed=seed,
            vary_by_epoch=True,
        )
    if manifest_mode:
        assert validation_source is not None
        train_indices = None
        validation_indices = None
        train_dataset = train_base
        validation_dataset = _make_dataset(
            validation_source,
            config,
            system_config,
            augmentation=False,
            base_seed=seed,
            supervised_targets=task == "supervised",
        )
        if task == "denoising":
            validation_dataset = _wrap_denoising_dataset(
                validation_dataset,
                denoising_config,
                base_seed=seed + 10_000,
                vary_by_epoch=False,
            )
        validation_source_record = None
        train_sizes = None
        validation_sizes = None
    else:
        assert train_source.structure_sizes is not None
        raw_train_sizes = train_source.structure_sizes
        train_count = (
            min(len(raw_train_sizes), config.train_sample_limit)
            if config.train_sample_limit
            else len(raw_train_sizes)
        )
        raw_train_sizes = raw_train_sizes[:train_count]
    if not manifest_mode and validation_path is None:
        train_indices, validation_indices = _split_indices(
            len(raw_train_sizes), config.validation_fraction, config.split_seed
        )
        validation_base = _make_dataset(
            train_source,
            config,
            system_config,
            augmentation=False,
            base_seed=seed,
            supervised_targets=task == "supervised",
        )
        if task == "denoising":
            validation_base = _wrap_denoising_dataset(
                validation_base,
                denoising_config,
                base_seed=seed + 10_000,
                vary_by_epoch=False,
            )
        train_dataset: Dataset = Subset(train_base, train_indices)
        validation_dataset: Dataset | None = (
            Subset(validation_base, validation_indices) if validation_indices else None
        )
        train_sizes = raw_train_sizes[train_indices]
        validation_sizes = raw_train_sizes[validation_indices]
        validation_source_record = None
    elif not manifest_mode:
        assert validation_source is not None
        assert validation_source.structure_sizes is not None
        raw_validation_sizes = validation_source.structure_sizes
        validation_count = (
            min(len(raw_validation_sizes), config.validation_sample_limit)
            if config.validation_sample_limit
            else len(raw_validation_sizes)
        )
        validation_sizes = raw_validation_sizes[:validation_count]
        train_indices = list(range(train_count))
        validation_indices = list(range(validation_count))
        train_sizes = raw_train_sizes
        train_dataset = (
            Subset(train_base, train_indices)
            if train_count < train_source.sample_count
            else train_base
        )
        validation_dataset = _make_dataset(
            validation_source,
            config,
            system_config,
            augmentation=False,
            base_seed=seed,
            supervised_targets=task == "supervised",
        )
        if task == "denoising":
            validation_dataset = _wrap_denoising_dataset(
                validation_dataset,
                denoising_config,
                base_seed=seed + 10_000,
                vary_by_epoch=False,
            )
        if validation_count < validation_source.sample_count:
            validation_dataset = Subset(validation_dataset, validation_indices)
        validation_source_record = _source_record(
            validation_source, config.fingerprint_mode
        )

    sampler_kwargs = {
        "max_structures": config.max_structures_per_batch,
        "max_atoms": config.max_atoms_per_batch,
        "max_edges": config.max_edges_per_batch,
        "max_num_neighbors": system_config.max_num_neighbors,
        "seed": seed,
        "rank": rank,
        "world_size": world_size,
        "balance_policy": balance_policy,
        "logical_world_size": config.logical_batch_world_size,
        "require_full_batches": config.require_full_train_batches,
    }
    if manifest_mode:
        train_sampler = StreamingShardBatchSampler(
            train_source.shard_lengths,
            lambda shard: _shard_structure_sizes(train_source, shard),
            shuffle=True,
            sampling_mode=config.train_sampling_mode,
            **sampler_kwargs,
        )
    else:
        assert train_sizes is not None
        train_sampler = AtomBudgetBatchSampler(
            train_sizes,
            shuffle=True,
            **sampler_kwargs,
        )
    validation_sampler = None
    if validation_dataset is not None:
        # OMat validation always includes the final non-divisible rank group;
        # training still uses the independently configured balance policy.
        validation_kwargs = dict(sampler_kwargs)
        validation_kwargs["logical_world_size"] = 0
        validation_kwargs["require_full_batches"] = False
        validation_kwargs["balance_policy"] = _validation_balance_policy(
            config.dataset_scope, inventory_manifest, balance_policy
        )
        if manifest_mode:
            assert validation_source is not None
            validation_sampler = StreamingShardBatchSampler(
                validation_source.shard_lengths,
                lambda shard: _shard_structure_sizes(validation_source, shard),
                shuffle=False,
                sampling_mode="shard_sequential",
                **validation_kwargs,
            )
        else:
            assert validation_sizes is not None
            validation_sampler = AtomBudgetBatchSampler(
                validation_sizes,
                shuffle=False,
                **validation_kwargs,
            )

    if manifest_mode:
        train_batch_record = {
            "mode": (
                "streaming-global-permutation-cursor"
                if config.train_sampling_mode == "global_permutation"
                else "streaming-shard-cursor"
            ),
            "sampling_mode": config.train_sampling_mode,
            "without_replacement": True,
            "per_rank": "determined-during-streaming",
        }
        validation_batch_record = (
            {
                "mode": "streaming-shard-cursor",
                "per_rank": "determined-during-streaming",
                "balance_policy": validation_sampler.balance_policy,
                "tail_semantics": (
                    "split-final-incomplete-rank-group-without-omission-duplication-padding"
                    if validation_sampler.balance_policy == "rebalance"
                    else validation_sampler.balance_policy
                ),
            }
            if validation_sampler is not None
            else None
        )
    else:
        assert isinstance(train_sampler, AtomBudgetBatchSampler)
        train_global_batches = train_sampler.global_batches()
        train_balanced_batches = train_sampler.balanced_global_batches()
        train_batch_record = {
            "global_before_balance": len(train_global_batches),
            "global_after_balance": len(train_balanced_batches),
            "per_rank": len(train_balanced_batches) // world_size,
            "balance_adjustment": train_sampler.last_balance_adjustment,
        }
        validation_batch_record = None
        if isinstance(validation_sampler, AtomBudgetBatchSampler):
            validation_global_batches = validation_sampler.global_batches()
            validation_balanced_batches = validation_sampler.balanced_global_batches()
            validation_batch_record = {
                "global_before_balance": len(validation_global_batches),
                "global_after_balance": len(validation_balanced_batches),
                "per_rank": len(validation_balanced_batches) // world_size,
                "balance_adjustment": validation_sampler.last_balance_adjustment,
                "balance_policy": validation_sampler.balance_policy,
                "tail_semantics": (
                    "split-final-incomplete-rank-group-without-omission-duplication-padding"
                    if validation_sampler.balance_policy == "rebalance"
                    else validation_sampler.balance_policy
                ),
            }

    train_generator = torch.Generator().manual_seed(seed + rank)
    validation_generator = (
        torch.Generator().manual_seed(seed + 10_000 + rank)
        if validation_dataset is not None
        else None
    )
    train_collate_fn: Callable = base.batch_graphs
    validation_collate_fn: Callable = base.batch_graphs
    if (
        task == "denoising"
        and denoising_config is not None
        and denoising_config.hypothesis_id == ORB_V2_DENOISING_HYPOTHESIS
    ):
        train_collate_fn = OrbV2DenoisingCollator(
            denoising_config,
            base_seed=seed,
            rank=rank,
            vary_by_epoch=True,
        )
        validation_collate_fn = OrbV2DenoisingCollator(
            denoising_config,
            base_seed=seed + 10_000,
            rank=rank,
            vary_by_epoch=False,
        )
    loader_kwargs = {
        "num_workers": config.num_workers,
        "worker_init_fn": utils.worker_init_fn,
        "timeout": 10 * 60 if config.num_workers > 0 else 0,
        # Workers restart each epoch so the dataset's deterministic epoch value
        # is copied into every process. This favors exact resume over startup speed.
        "persistent_workers": False,
        "pin_memory": torch.cuda.is_available(),
    }
    if config.num_workers > 0:
        loader_kwargs["prefetch_factor"] = config.prefetch_factor
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        generator=train_generator,
        collate_fn=train_collate_fn,
        **loader_kwargs,
    )
    validation_loader = (
        DataLoader(
            validation_dataset,
            batch_sampler=validation_sampler,
            generator=validation_generator,
            collate_fn=validation_collate_fn,
            **loader_kwargs,
        )
        if validation_dataset is not None
        else None
    )

    if manifest_mode:
        assert inventory_manifest is not None and manifest_path is not None
        train_source_record: dict[str, Any] = {
            "inventory_manifest": str(manifest_path),
            "inventory_manifest_sha256": sha256_file(manifest_path),
            "inventory_fingerprint": inventory_manifest["fingerprint"],
            "scope": config.dataset_scope,
            "shards": [
                {
                    "file": record["file"],
                    "fingerprint": record["fingerprint"],
                    "selected_sample_count": record["selected_sample_count"],
                }
                for record in selected_train_records
            ],
        }
        validation_source_record = {
            "inventory_manifest": str(manifest_path),
            "inventory_fingerprint": inventory_manifest["fingerprint"],
            "scope": config.dataset_scope,
            "shards": [
                {
                    "file": record["file"],
                    "fingerprint": record["fingerprint"],
                    "selected_sample_count": record["selected_sample_count"],
                }
                for record in selected_validation_records
            ],
        }
        train_sample_count = train_source.sample_count
        validation_sample_count = validation_source.sample_count
        index_fingerprints = None
        selection_policy = "manifest-shards-with-deterministic-prefix-limits"
        split_namespace = "manifest-explicit-train-validation"
    else:
        train_source_record = _source_record(train_source, config.fingerprint_mode)
        train_sample_count = len(train_indices)
        validation_sample_count = len(validation_indices)
        index_fingerprints = {
            "train": _index_fingerprint(train_indices),
            "validation": _index_fingerprint(validation_indices),
        }
        selection_policy = "deterministic-prefix-before-split"
        split_namespace = (
            "single-database-disjoint"
            if validation_path is None
            else "separate-databases"
        )

    manifest = {
        "schema_version": 3,
        "task": task,
        "denoising_hypothesis": (
            {
                **denoising_config_record(denoising_config),
                "official_status": (
                    "public-orb-v2-math-with-undisclosed-values-as-project-assumptions"
                    if denoising_config.hypothesis_id
                    == ORB_V2_DENOISING_HYPOTHESIS
                    else "reproduction-assumption-not-official-schedule"
                ),
            }
            if task == "denoising" and denoising_config is not None
            else None
        ),
        "train_source": train_source_record,
        "validation_source": validation_source_record,
        "selection": {
            "train_sample_limit": config.train_sample_limit,
            "validation_sample_limit": config.validation_sample_limit,
            "train_shard_limit": config.train_shard_limit,
            "validation_shard_limit": config.validation_shard_limit,
            "train_samples_per_shard_limit": config.train_samples_per_shard_limit,
            "validation_samples_per_shard_limit": (
                config.validation_samples_per_shard_limit
            ),
            "policy": selection_policy,
        },
        "train_sample_count": train_sample_count,
        "validation_sample_count": validation_sample_count,
        "index_fingerprints": index_fingerprints,
        "split_seed": config.split_seed,
        "validation_fraction": config.validation_fraction,
        "train_augmentation": config.train_augmentation,
        **({"augmentation_group": config.augmentation_group} if config.augmentation_group != "so3" else {}),
        "train_sampling_mode": config.train_sampling_mode,
        "validation_augmentation": False,
        "split_namespace": split_namespace,
        "budget": {
            "max_structures": config.max_structures_per_batch,
            "max_atoms": config.max_atoms_per_batch,
            "max_edges_estimate": config.max_edges_per_batch,
            "edge_estimate_multiplier": system_config.max_num_neighbors,
        },
        "distributed_batch_plan": {
            "world_size": world_size,
            "balance_policy": balance_policy,
        "logical_world_size": config.logical_batch_world_size,
            "tail_semantics": (
                "split-final-incomplete-rank-group-without-omission-duplication-padding"
                if balance_policy == "rebalance"
                else balance_policy
            ),
            "train": train_batch_record,
            "validation": validation_batch_record,
        },
    }
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return DataBundle(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        train_sampler=train_sampler,
        validation_sampler=validation_sampler,
        train_loader=train_loader,
        validation_loader=validation_loader,
        train_generator=train_generator,
        validation_generator=validation_generator,
        manifest=manifest,
        train_indices=train_indices,
        validation_indices=validation_indices,
    )
