"""Project-owned ORB 0.5.4 ZBL with explicit stress batch cardinality.

Copied from orb_models/forcefield/pair_repulsion.py, official commit
718f3297a4026b042e8fb92e09b8b311adfec8bf. The potential, cutoff, energy and
forces are unchanged; only the stress reduction has an explicit output size.
The fixed official source copy is not modified. The helpers below preserve the
non-tensor ZBL aggregation semantics across project checkpoint boundaries.
"""

from collections.abc import Mapping

import ase
import torch

from orb_models.forcefield.forcefield_utils import torch_full_3x3_to_voigt_6_stress
from orb_models.forcefield import base, segment_ops


LEGACY_Z = "legacy-argmax-plus-one-v1"
PHYSICAL_Z = "physical-z-v1"
SIGNED_VOLUME = "signed-legacy-v1"
ABSOLUTE_VOLUME = "absolute-v1"


class BatchSafeZBLBasis(torch.nn.Module):
    """Implementation of the Ziegler-Biersack-Littmark (ZBL) potential.

    with a polynomial cutoff envelope.
    Includes direct calculation of forces and virial stress.
    """

    p: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor
    a_exp: torch.Tensor
    a_prefactor: torch.Tensor
    covalent_radii: torch.Tensor

    def __init__(
        self,
        p: int = 6,
        node_aggregation: str = "mean",
        compute_gradients: bool = False,
        atomic_number_mode: str = LEGACY_Z,
        volume_mode: str = SIGNED_VOLUME,
    ):
        super().__init__()
        self.node_aggregation = node_aggregation
        self.compute_gradients = compute_gradients
        if atomic_number_mode not in {LEGACY_Z, PHYSICAL_Z}:
            raise ValueError("unsupported ZBL atomic-number mode")
        self.atomic_number_mode = atomic_number_mode
        if volume_mode not in {SIGNED_VOLUME, ABSOLUTE_VOLUME}:
            raise ValueError("unsupported ZBL volume mode")
        self.volume_mode = volume_mode

        # Pre-calculate the p coefficients for the ZBL potential
        self.register_buffer(
            "c",
            torch.tensor(
                [0.1818, 0.5099, 0.2802, 0.02817], dtype=torch.get_default_dtype()
            ).unsqueeze(1),
            persistent=False,
        )
        # Exponential factors for ZBL
        self.register_buffer(
            "d",
            torch.tensor(
                [3.2, 0.9423, 0.4028, 0.2016], dtype=torch.get_default_dtype()
            ).unsqueeze(1),
            persistent=False,
        )
        self.register_buffer("p", torch.tensor(p, dtype=torch.int), persistent=False)
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.get_default_dtype(),
            ),
            persistent=False,
        )
        self.register_buffer("a_exp", torch.tensor(0.300), persistent=False)
        self.register_buffer("a_prefactor", torch.tensor(0.4543), persistent=False)

    def forward(
        self,
        batch: base.AtomGraphs,
    ) -> dict:
        """Forward pass with energy, forces, and stress calculation.

        Args:
            batch: The input atom graphs.

        Returns:
            dict: Dictionary containing energy, forces, and stress tensor.
        """
        if "zbl_original_edge" in batch.edge_features:
            from orbv3_repro.foundation import edge_subset
            batch = edge_subset(batch, batch.edge_features["zbl_original_edge"].bool())
        senders = batch.senders
        receivers = batch.receivers
        one_hot = batch.node_features["atomic_numbers_embedding"]
        if self.atomic_number_mode == PHYSICAL_Z:
            atomic_numbers = batch.atomic_numbers
            if (atomic_numbers.dtype == torch.bool
                or not bool(torch.isfinite(atomic_numbers).all())
                or bool((atomic_numbers != atomic_numbers.round()).any())
                or bool(((atomic_numbers < 1) | (atomic_numbers > 99)).any())):
                raise ValueError("physical-Z ZBL requires integer atomic numbers 1..99")
            Z_u = atomic_numbers[senders].long()
            Z_v = atomic_numbers[receivers].long()
        else:
            atomic_numbers = torch.argmax(one_hot, dim=1)
            Z_u = atomic_numbers[senders] + 1
            Z_v = atomic_numbers[receivers] + 1

        # Calculate ZBL screening distance
        a = (
            self.a_prefactor  # type: ignore
            * 0.529
            / (torch.pow(Z_u, self.a_exp) + torch.pow(Z_v, self.a_exp))  # type: ignore
        )

        # Get pairwise distances and unit vectors
        vectors = batch.edge_features["vectors"]
        x = vectors.norm(dim=1)  # distances between atoms

        # Unit vectors from atom i to atom j
        r_hat = vectors / x.unsqueeze(1)

        # ZBL potential calculation
        r_over_a = x / a

        # Calculate phi and its derivative
        phi = torch.zeros_like(x)
        dphi_dr_over_a = torch.zeros_like(x)

        exp_term = torch.exp(-self.d * r_over_a.unsqueeze(0))
        phi = torch.sum(self.c * exp_term, dim=0)

        # Potential without envelope
        coulomb_term = 14.3996 * Z_u * Z_v / x
        v_edges_raw = coulomb_term * phi

        # Cutoff envelope
        r_max = self.covalent_radii[Z_u] + self.covalent_radii[Z_v]
        envelope, denvelope_dr = self._polynomial_cutoff_with_derivative(
            x, r_max, self.p
        )

        # Apply envelope to potential and its derivative (product rule)
        v_edges = 0.5 * v_edges_raw * envelope

        V_ZBL = segment_ops.segment_sum(
            v_edges,
            senders,
            one_hot.shape[0],
        )
        energy = segment_ops.aggregate_nodes(
            V_ZBL,
            batch.n_node,
            reduction=self.node_aggregation,
        )

        output = {"energy": energy}

        if self.compute_gradients:
            # Derivative of potential without envelope
            # d/dr(1/r * phi) = -1/r^2 * phi + 1/r * dphi/dr
            # dphi/dr = dphi/d(r/a) * d(r/a)/dr = dphi/d(r/a) * 1/a
            dphi_dr_over_a = torch.sum(-self.d * self.c * exp_term, dim=0)
            dphi_dr = dphi_dr_over_a / a

            dv_dr_raw = -coulomb_term / x * phi + coulomb_term * dphi_dr
            dv_dr = 0.5 * (dv_dr_raw * envelope + v_edges_raw * denvelope_dr)

            # Calculate per-edge forces (magnitude of force along the bond)
            force_magnitudes = -dv_dr  # Force = -∇V

            # Calculate force vectors (F_ij is force on atom i due to atom j)
            force_vectors = force_magnitudes.unsqueeze(1) * r_hat

            # Accumulate forces for each atom (F_i = sum_j F_ij)
            # Need to handle both sender and receiver contributions
            n_nodes = one_hot.shape[0]
            forces = torch.zeros(
                (n_nodes, 3), device=force_vectors.device, dtype=force_vectors.dtype
            )

            # Force on sender from receiver
            forces.index_add_(0, senders, -force_vectors)
            # Force on receiver from sender (equal and opposite)
            forces.index_add_(0, receivers, force_vectors)

            # Calculate virial stress tensor
            # σ = -1/V ∑_{i<j} r_ij ⊗ F_ij
            # Get unit cell and compute volume
            cell = batch.system_features["cell"]
            volume = torch.linalg.det(cell)
            if self.volume_mode == ABSOLUTE_VOLUME:
                volume = volume.abs()
                # Periodic training cells must be nonsingular; do not clamp a
                # malformed cell into a seemingly finite physical stress.
                torch._assert_async(torch.isfinite(volume).all() & (volume > 0).all(),
                                    "absolute ZBL volume requires finite nonsingular cells")

            # Compute outer products for stress tensor
            # Create stress tensor of shape [batch_size, 3, 3]
            stress_per_edge = -torch.einsum("bi,bj->bij", vectors, force_vectors)

            # Sum stress over all edges and divide by volume
            num_graphs = batch.n_node.numel()
            if batch.n_edge.shape != batch.n_node.shape or cell.shape != (num_graphs, 3, 3):
                raise ValueError("ZBL node/edge/cell graph counts are inconsistent")
            edge_graph = torch.arange(
                num_graphs, device=batch.n_edge.device
            ).repeat_interleave(batch.n_edge)
            stress = segment_ops.segment_sum(
                stress_per_edge,
                edge_graph,
                num_graphs,
            )
            stress = torch_full_3x3_to_voigt_6_stress(stress) / volume.unsqueeze(1)

            output["forces"] = forces
            output["stress"] = stress

        return output

    def _polynomial_cutoff_with_derivative(self, r, r_max, p):
        """Polynomial cutoff function with its derivative.

        Implements the specific polynomial cutoff:
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * (r / r_max)^p
            + p * (p + 2.0) * (r / r_max)^(p + 1)
            - (p * (p + 1.0) / 2) * (r / r_max)^(p + 2)
        )

        Args:
            r: Distances
            r_max: Cutoff radius
            p: Polynomial power

        Returns:
            tuple: (envelope, derivative)
        """
        # Convert p to float for calculations
        p_float = float(p)

        # Mask for r < r_max
        mask = (r < r_max).float()
        r_ratio = r / r_max

        # Calculate envelope according to the specified formula
        envelope = (
            1.0
            - ((p_float + 1.0) * (p_float + 2.0) / 2.0) * torch.pow(r_ratio, p_float)
            + p_float * (p_float + 2.0) * torch.pow(r_ratio, p_float + 1.0)
            - (p_float * (p_float + 1.0) / 2.0) * torch.pow(r_ratio, p_float + 2.0)
        ) * mask

        # Calculate derivative of envelope with respect to r
        term1_deriv = (
            -((p_float + 1.0) * (p_float + 2.0) * p_float / 2.0)
            * torch.pow(r_ratio, p_float - 1.0)
            * (1.0 / r_max)
        )

        term2_deriv = (
            p_float
            * (p_float + 2.0)
            * (p_float + 1.0)
            * torch.pow(r_ratio, p_float)
            * (1.0 / r_max)
        )

        term3_deriv = (
            -(p_float * (p_float + 1.0) * (p_float + 2.0) / 2.0)
            * torch.pow(r_ratio, p_float + 1.0)
            * (1.0 / r_max)
        )

        denvelope_dr = (term1_deriv + term2_deriv + term3_deriv) * mask

        return envelope, denvelope_dr

    def __repr__(self):
        """Text representation of module."""
        return f"{self.__class__.__name__}(c={self.c})"


def install_batch_safe_pair_repulsion(model: torch.nn.Module) -> bool:
    """Replace only direct ZBL, retaining buffers, mode and checkpoint keys.

    Legacy conservative models remain unchanged. Physical-Z conservative models
    reuse the identical physical energy formula with compute_gradients=False;
    their force and stress are derivatives of the complete energy.
    """
    from orb_models.forcefield.pair_repulsion import ZBLBasis

    original = getattr(model, "pair_repulsion_fn", None)
    if original is None:
        return False
    if isinstance(original, BatchSafeZBLBasis):
        return True
    if type(original) is not ZBLBasis:
        raise TypeError("unrecognized pair-repulsion implementation; refusing to replace it")
    if (not original.compute_gradients
        and getattr(model, "_orbv3_zbl_atomic_number_mode", LEGACY_Z) != PHYSICAL_Z
        and getattr(model, "_orbv3_zbl_volume_mode", SIGNED_VOLUME) == SIGNED_VOLUME):
        return False
    replacement = BatchSafeZBLBasis(
        p=int(original.p),
        node_aggregation=original.node_aggregation,
        compute_gradients=original.compute_gradients,
        atomic_number_mode=getattr(model, "_orbv3_zbl_atomic_number_mode", LEGACY_Z),
        volume_mode=getattr(model, "_orbv3_zbl_volume_mode", SIGNED_VOLUME),
    ).to(device=original.c.device, dtype=original.c.dtype)
    for name, value in original.named_buffers():
        replacement.get_buffer(name).copy_(value)
    replacement.train(original.training)
    model.pair_repulsion_fn = replacement
    return True


def _validate_pair_repulsion_record(record: object) -> dict:
    """Reject malformed metadata rather than silently selecting legacy mean."""
    if not isinstance(record, Mapping):
        raise ValueError("invalid pair_repulsion metadata fields")
    base_fields = {"schema_version", "enabled", "node_aggregation"}
    version = record.get("schema_version")
    if type(version) is not int or version not in {1, 3, 4}:
        raise ValueError("unsupported pair_repulsion metadata schema")
    if version == 1:
        if set(record) != base_fields:
            raise ValueError("invalid legacy pair_repulsion metadata")
    elif version == 4:
        if (set(record) != base_fields | {"atomic_number_mode", "volume_mode"}
            or record["atomic_number_mode"] not in {LEGACY_Z, PHYSICAL_Z}
            or record["volume_mode"] != ABSOLUTE_VOLUME or record["enabled"] is not True):
            raise ValueError("invalid absolute-volume pair_repulsion metadata")
    elif (set(record) != base_fields | {"atomic_number_mode", "compute_stress"}
          or record["atomic_number_mode"] != PHYSICAL_Z
          or record["compute_stress"] is not True or record["enabled"] is not True):
        raise ValueError("invalid periodic physical-Z pair_repulsion metadata")
    if type(record["enabled"]) is not bool:
        raise ValueError("pair_repulsion enabled must be a boolean")
    aggregation = record["node_aggregation"]
    if record["enabled"]:
        if not isinstance(aggregation, str) or aggregation not in {"sum", "mean"}:
            raise ValueError("pair_repulsion node_aggregation must be sum or mean")
    elif aggregation is not None:
        raise ValueError("disabled pair_repulsion must have null node_aggregation")
    return dict(record)


def _pair_repulsion_basis(model: torch.nn.Module) -> torch.nn.Module:
    basis = getattr(model, "pair_repulsion_fn", None)
    # The evaluation-only zero-edge stress adapter wraps the same ZBL basis.
    if isinstance(basis, torch.nn.Module) and not hasattr(basis, "node_aggregation"):
        basis = getattr(basis, "pair_repulsion", None)
    if not isinstance(basis, torch.nn.Module) or not hasattr(basis, "node_aggregation"):
        raise ValueError("enabled pair_repulsion has no recognized ZBL basis")
    return basis


def pair_repulsion_record(model: torch.nn.Module) -> dict | None:
    """Read actual forward semantics; ZBL settings are absent from state_dict.

    None denotes a non-pair model (e.g. a denoiser or unit-test toy), not an
    instruction to change the semantics of a supervised checkpoint.
    """
    if not hasattr(model, "pair_repulsion") and not hasattr(model, "pair_repulsion_fn"):
        return None
    enabled = getattr(model, "pair_repulsion", True)
    if type(enabled) is not bool:
        raise ValueError("model pair_repulsion flag must be a boolean")
    if enabled and getattr(_pair_repulsion_basis(model), "volume_mode", SIGNED_VOLUME) == ABSOLUTE_VOLUME:
        basis = _pair_repulsion_basis(model)
        return _validate_pair_repulsion_record(dict(schema_version=4, enabled=True,
            node_aggregation=basis.node_aggregation, atomic_number_mode=basis.atomic_number_mode,
            volume_mode=ABSOLUTE_VOLUME))
    physical = enabled and getattr(_pair_repulsion_basis(model), "atomic_number_mode", LEGACY_Z) == PHYSICAL_Z
    return _validate_pair_repulsion_record({
        "schema_version": 3 if physical else 1,
        **({"atomic_number_mode": PHYSICAL_Z, "compute_stress": True} if physical else {}),
        "enabled": enabled,
        "node_aggregation": (
            _pair_repulsion_basis(model).node_aggregation if enabled else None
        ),
    })


def checkpoint_pair_repulsion_record(payload: Mapping) -> dict | None:
    """Explicit metadata wins; only an absent field permits legacy defaults."""
    if "pair_repulsion" in payload:
        return _validate_pair_repulsion_record(payload["pair_repulsion"])
    if payload.get("schema_version") == 2:
        raise ValueError("schema-2 checkpoint requires pair_repulsion metadata")
    config = payload.get("config", {})
    provenance = payload.get("provenance", {})
    if isinstance(provenance, Mapping) and provenance.get("stage") == "denoising":
        return None
    # Denoising uses ModelConfig.architecture='direct' too, but serializes only
    # the headless backbone. Older payloads can lack the stage provenance.
    denoising = config.get("denoising", {}) if isinstance(config, Mapping) else {}
    state = payload.get("model")
    if (
        isinstance(denoising, Mapping) and denoising.get("enabled") is True
        and isinstance(state, Mapping) and bool(state)
        and not any(str(key).startswith("heads.") for key in state)
    ):
        return None
    raw_model = config.get("model", {}) if isinstance(config, Mapping) else {}
    architecture = raw_model.get("architecture") if isinstance(raw_model, Mapping) else None
    if architecture not in {"direct", "conservative"}:
        return None
    return {
        "schema_version": 1,
        "enabled": True,
        "node_aggregation": "sum" if architecture == "direct" else "mean",
    }


def apply_checkpoint_pair_repulsion(model: torch.nn.Module, payload: Mapping) -> None:
    """Restore a known checkpoint's aggregation, never enable/disable a term."""
    expected = checkpoint_pair_repulsion_record(payload)
    actual = pair_repulsion_record(model)
    if actual is None or expected is None:
        if actual != expected:
            raise ValueError("checkpoint pair_repulsion presence mismatch")
        return
    if actual["enabled"] != expected["enabled"]:
        raise ValueError("checkpoint pair_repulsion enabled mismatch")
    if actual.get("atomic_number_mode", LEGACY_Z) != expected.get("atomic_number_mode", LEGACY_Z):
        raise ValueError("checkpoint ZBL atomic-number mode mismatch; silent migration forbidden")
    if actual.get("volume_mode", SIGNED_VOLUME) != expected.get("volume_mode", SIGNED_VOLUME):
        raise ValueError("checkpoint ZBL volume-mode mismatch; silent migration forbidden")
    if expected["enabled"]:
        _pair_repulsion_basis(model).node_aggregation = expected["node_aggregation"]
    validate_checkpoint_pair_repulsion(model, payload)


def validate_checkpoint_pair_repulsion(model: torch.nn.Module, payload: Mapping) -> None:
    """Fail before loading weights/optimizer if resume changes the energy term."""
    expected = checkpoint_pair_repulsion_record(payload)
    actual = pair_repulsion_record(model)
    if actual != expected:
        raise ValueError(
            f"checkpoint pair_repulsion mismatch: model={actual}, checkpoint={expected}; "
            "use matching source/semantics, not a silent resume migration"
        )
