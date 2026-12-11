#!/usr/bin/env python3
"""Run the original E113 models on one synthetic structure using CPU."""

from argparse import ArgumentParser
import json
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def run_phase(phase, config_path, statistics_path, expected_parameters):
    import torch
    from ase import Atoms
    from orb_models.forcefield.atomic_system import ase_atoms_to_atom_graphs
    from orbv3_repro.config import ModelConfig
    from orbv3_repro.models import build_supervised_model
    from orbv3_repro.training.pet_recipe import loss as pet_loss

    with config_path.open("rb") as config:
        model_settings = tomllib.load(config)["model"]
    model_settings.update(
        reference_path=str(statistics_path),
        initialization="scratch",
        backbone_checkpoint="",
        warmstart_checkpoint_sha256="",
    )
    torch.manual_seed(113)
    cpu = torch.device("cpu")
    # Reconstruct the conservative architecture without its historical EMA.
    model = build_supervised_model(
        ModelConfig(**model_settings), cpu, checkpoint_reconstruction=(phase == "c")
    ).train()
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != expected_parameters:
        raise RuntimeError(
            f"{phase}: expected {expected_parameters:,} parameters, found {count:,}"
        )

    atoms = Atoms(
        "Si3",
        positions=[(2.0, 2.0, 2.0), (4.3, 2.4, 2.1), (2.2, 4.2, 2.3)],
        cell=[9.0, 9.0, 9.0],
        pbc=True,
    )
    # Synthetic labels exercise all three terms of the original training loss.
    atoms.info["graph_targets"] = {"energy": torch.zeros(1), "stress": torch.zeros(6)}
    atoms.info["node_targets"] = {"forces": torch.zeros(len(atoms), 3)}
    graph = ase_atoms_to_atom_graphs(atoms, model.system_config, device=cpu)
    result = pet_loss(model, graph)
    if not torch.isfinite(result.loss):
        raise RuntimeError(f"{phase}: non-finite loss")
    result.loss.backward()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError(f"{phase}: missing or non-finite gradients")
    print(
        f"{phase.upper()}: {count:,} parameters, "
        f"loss={result.loss.detach().item():.6g}, finite gradients",
        flush=True,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("nc", "c", "both"), default="both")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    phases = ("nc", "c") if args.phase == "both" else (args.phase,)
    for phase in phases:
        evidence_path = ROOT / "evidence" / f"{phase}-profile-model.json"
        expected_parameters = json.loads(evidence_path.read_text())["parameter_count"]
        run_phase(
            phase,
            ROOT / "configs" / f"{phase}.toml",
            ROOT / "configs/pet-statistics.json",
            expected_parameters,
        )


if __name__ == "__main__":
    main()
