"""Deterministic coordinate corruption for evidence-bounded denoising stages."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch
from torch.utils.data import Dataset

from orb_models.forcefield import base, featurization_utilities

from orbv3_repro.config import DenoisingConfig


class GaussianDenoisingDataset(Dataset):
    """Add fixed-scale Gaussian coordinate noise and a ``noise_target``.

    This is reproduction hypothesis ``gaussian-added-noise-v1``. The public 0.5.4
    source confirms the target name and MSE objective but does not publish the
    original corruption schedule.
    """

    def __init__(
        self,
        dataset: Dataset,
        config: DenoisingConfig,
        *,
        base_seed: int,
        vary_by_epoch: bool,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.base_seed = int(base_seed)
        self.vary_by_epoch = vary_by_epoch
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch) if self.vary_by_epoch else 0
        setter = getattr(self.dataset, "set_epoch", None)
        if setter is not None:
            setter(self.epoch)

    def __getitem__(self, index: int):
        graph = self.dataset[index]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_noise_seed(self.base_seed, self.epoch, index))
        noise = torch.randn(
            graph.positions.shape,
            generator=generator,
            dtype=graph.positions.dtype,
            device="cpu",
        ).to(graph.positions.device)
        noise = noise * self.config.noise_std

        movable = torch.ones(len(noise), dtype=torch.bool, device=noise.device)
        if graph.fix_atoms is not None:
            movable &= ~graph.fix_atoms.bool()
            noise = noise.masked_fill(~movable[:, None], 0.0)
        if self.config.remove_mean and movable.any():
            noise[movable] -= noise[movable].mean(dim=0, keepdim=True)

        noisy = _apply_coordinate_noise(
            graph,
            noise,
            map_to_cell=self.config.recompute_neighbors,
        )
        if (
            self.config.recompute_neighbors
            and self.config.neighbor_rebuild_mode == "worker_cpu"
        ):
            # Explicit CPU placement prevents DataLoader workers from touching
            # CUDA after the rank process has already initialized it.
            noisy = rebuild_noisy_neighbors(noisy, device=torch.device("cpu"))
        target = noise if self.config.target == "added_noise" else -noise
        return noisy._replace(node_targets={"noise_target": target})


class OrbV2DenoisingCollator:
    """Batch-aware multi-scale corruption following Orb-v2's public equations.

    Orb-v2 discloses time-conditioned, multi-scale Gaussian corruption and a
    low-discrepancy timestep sampler, but not the timestep count, sigma endpoints,
    schedule, time embedding, or lambda(t). Those undisclosed choices remain
    explicit project configuration in ``orb-v2-public-math-v1``.
    """

    def __init__(
        self,
        config: DenoisingConfig,
        *,
        base_seed: int,
        rank: int,
        vary_by_epoch: bool,
    ) -> None:
        self.config = config
        self.base_seed = int(base_seed)
        self.rank = int(rank)
        self.vary_by_epoch = bool(vary_by_epoch)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch) if self.vary_by_epoch else 0

    def __call__(self, graphs: Sequence[base.AtomGraphs]) -> base.AtomGraphs:
        if not graphs:
            raise ValueError("cannot collate an empty denoising batch")
        system_ids = [_single_system_id(graph) for graph in graphs]
        timesteps = batch_stratified_timesteps(
            len(graphs),
            self.config.num_diffusion_timesteps,
            seed=_seed_from_parts(
                "orbv2-timestep",
                self.base_seed,
                self.epoch,
                self.rank,
                *system_ids,
            ),
        )
        sigmas = sigma_for_timesteps(timesteps, self.config)
        corrupted = [
            self._corrupt_graph(graph, system_id, int(timestep), float(sigma))
            for graph, system_id, timestep, sigma in zip(
                graphs, system_ids, timesteps.tolist(), sigmas.tolist()
            )
        ]
        return base.batch_graphs(corrupted)

    def _corrupt_graph(
        self,
        graph: base.AtomGraphs,
        system_id: int,
        timestep: int,
        sigma: float,
    ) -> base.AtomGraphs:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            _seed_from_parts(
                "orbv2-noise",
                self.base_seed,
                self.epoch,
                self.rank,
                system_id,
                timestep,
            )
        )
        epsilon = torch.randn(
            graph.positions.shape,
            generator=generator,
            dtype=graph.positions.dtype,
            device="cpu",
        ).to(graph.positions.device)

        movable = torch.ones(
            len(epsilon), dtype=torch.bool, device=epsilon.device
        )
        if graph.fix_atoms is not None:
            movable &= ~graph.fix_atoms.bool()
            epsilon = epsilon.masked_fill(~movable[:, None], 0.0)
        if self.config.remove_mean and movable.any():
            epsilon[movable] -= epsilon[movable].mean(dim=0, keepdim=True)

        noise = epsilon * sigma
        noisy = _apply_coordinate_noise(graph, noise, map_to_cell=True)
        if self.config.neighbor_rebuild_mode == "worker_cpu":
            noisy = rebuild_noisy_neighbors(noisy, device=torch.device("cpu"))

        node_count = len(noise)
        scalar_dtype = noisy.positions.dtype
        scalar_device = noisy.positions.device
        node_features = dict(noisy.node_features)
        node_features.update(
            {
                "denoising_timestep": torch.full(
                    (node_count, 1),
                    float(timestep),
                    dtype=scalar_dtype,
                    device=scalar_device,
                ),
                "denoising_sigma": torch.full(
                    (node_count, 1),
                    sigma,
                    dtype=scalar_dtype,
                    device=scalar_device,
                ),
            }
        )
        node_targets = {
            "noise_target": -noise,
            "noise_sigma": torch.full(
                (node_count, 1),
                sigma,
                dtype=scalar_dtype,
                device=scalar_device,
            ),
            "noise_mask": movable[:, None].to(dtype=scalar_dtype),
        }
        return noisy._replace(
            node_features=node_features,
            node_targets=node_targets,
        )


def batch_stratified_timesteps(
    batch_size: int,
    num_timesteps: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Choose one randomized low-discrepancy stratum per batch member."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_timesteps < 2:
        raise ValueError("num_timesteps must be at least 2")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    rotation = torch.rand((), generator=generator, dtype=torch.float64)
    strata = (
        torch.arange(batch_size, dtype=torch.float64) + rotation
    ) / batch_size
    timesteps = torch.floor(strata * num_timesteps).to(torch.long)
    permutation = torch.randperm(batch_size, generator=generator)
    return timesteps[permutation].clamp_(0, num_timesteps - 1)


def sigma_for_timesteps(
    timesteps: torch.Tensor,
    config: DenoisingConfig,
) -> torch.Tensor:
    """Map discrete timesteps to the configured log-linear sigma schedule."""
    if config.sigma_schedule != "log_linear":
        raise ValueError(f"unsupported sigma schedule: {config.sigma_schedule}")
    time = timesteps.to(torch.float64) / (config.num_diffusion_timesteps - 1)
    log_min = torch.log(torch.tensor(config.sigma_min, dtype=torch.float64))
    log_max = torch.log(torch.tensor(config.sigma_max, dtype=torch.float64))
    return torch.exp(log_min + time * (log_max - log_min))


def _apply_coordinate_noise(
    graph, noise: torch.Tensor, *, map_to_cell: bool
):
    """Update noisy positions without selecting the final neighbor backend."""
    positions = graph.positions + noise
    if map_to_cell:
        positions = featurization_utilities.batch_map_to_pbc_cell(
            positions,
            graph.cell,
            graph.n_node,
        )
    updates = positions - graph.positions
    noisy = graph.clone()
    noisy.positions = positions
    noisy.edge_features["vectors"] = base.recompute_edge_vectors(
        graph, updates
    ).to(graph.positions.device)
    return noisy


def rebuild_noisy_neighbors(graph, *, device: torch.device):
    """Rebuild a noisy batched graph on one explicit CPU or rank device.

    The official 0.5.4 helper leaves device selection implicit, which selects
    CUDA whenever it is visible. Explicit placement is required so forked
    DataLoader workers remain CPU-only while an optional rank-main path can be
    measured on the rank's training GPU.
    """
    original_device = graph.positions.device
    original_dtype = graph.positions.dtype
    working = graph.to(device=device, dtype=original_dtype)
    if working.radius is None or working.max_num_neighbors is None:
        raise ValueError("neighbor rebuild requires radius and max_num_neighbors")
    edge_index, vectors, unit_shifts, n_edge = (
        featurization_utilities.batch_compute_pbc_radius_graph(
            positions=working.positions,
            cells=working.cell,
            pbc=working.pbc,
            radius=working.radius,
            n_node=working.n_node,
            max_number_neighbors=working.max_num_neighbors,
            half_supercell=working.half_supercell,
            device=device,
        )
    )
    rebuilt = working._replace(
        senders=edge_index[0],
        receivers=edge_index[1],
        n_edge=n_edge,
        edge_features={"vectors": vectors, "unit_shifts": unit_shifts},
    )
    return rebuilt.to(device=original_device, dtype=original_dtype)


def _noise_seed(base_seed: int, epoch: int, index: int) -> int:
    payload = f"denoise:{base_seed}:{epoch}:{index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _seed_from_parts(namespace: str, *parts: int) -> int:
    payload = ":".join([namespace, *[str(int(part)) for part in parts]]).encode()
    # Torch accepts signed 64-bit generator seeds consistently across platforms.
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (
        2**63 - 1
    )


def _single_system_id(graph: base.AtomGraphs) -> int:
    if graph.system_id is None or graph.system_id.numel() != 1:
        raise ValueError(
            "batch-aware Orb-v2 corruption requires one stable system_id per graph"
        )
    return int(graph.system_id.reshape(-1)[0].item())
