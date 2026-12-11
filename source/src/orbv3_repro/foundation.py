"""Single-factor e23 foundation experiments (p0053).

Graph: full 8 A periodic candidate edges, PET symmetric adaptive24 + Bump0.5.
ORB encoder (including its original envelope), heads, and original6A/cap120
ZBL edge set are preserved. Adaptive solver is source-identical PET with its
known higher-order implicit-AD limitation; this is parity, not an AD repair.
Readout: move only the energy MLP before reduction; normalization unchanged.
Encoding: PET Cartesian+distance+neighbor-species, projected to the existing
D184 boundary. Four PET blocks and all boundary projections remain unchanged.
ZBL: disable both energy and direct force/stress pair terms, leaving legacy Z
semantics unchanged for the other arms. p0067 adds only two approved pairs.
"""
import copy
import numpy as np
import torch
from torch import nn
from ase.neighborlist import neighbor_list
from .pet_adaptive import get_adaptive_cutoffs_solver
from .pet_cutoff import cutoff_func_bump

VARIANTS = {"none", "graph", "readout", "encoding", "zbl-off", "encoding-readout", "encoding-graph", "encoding-readout-zbl-off", "encoding-graph-readout", "encoding-graph-readout-zbl-off"}
VARIANTS.add("readout-zbl-off")
COMPONENTS = {variant: set(variant.split("-")) for variant in VARIANTS}


def pet_candidate_graph(atoms, positions, cell, index, vectors, shifts, backend="ase"):
    """Preserve original ORB edge order exactly, then append missing candidates.

    Geometry is rebuilt from the same wrapped positions as the native graph.
    AtomicSystem construction is a worker-side, nondifferentiable operation;
    conservative_regressor reconstructs differentiable vectors as usual.
    """
    a = atoms.copy()
    a.positions = positions.cpu().numpy()
    if backend == "ase":
        i, j, s = neighbor_list("ijS", a, 8.0, self_interaction=False)
    elif backend == "vesin":
        from vesin import ase_neighbor_list
        i, j, s = ase_neighbor_list("ijS", a, 8.0, self_interaction=False)
    else:
        raise ValueError(f"Unknown PET candidate backend {backend!r}")
    candidates = set(map(tuple, np.column_stack((i, j, s)).tolist()))
    original = torch.cat((index.T, shifts.to(index.device).long()), dim=1).cpu().tolist()
    keys = set(map(tuple, original))
    if len(keys) != len(original) or not keys.issubset(candidates):
        raise ValueError("Original ORB graph is not a unique subset of PET candidates")
    extra = sorted(candidates - keys)
    if not extra:
        return index, vectors, shifts, torch.ones(len(original), dtype=torch.bool, device=index.device)
    k = torch.tensor(extra, dtype=torch.long, device=index.device)
    pos = positions.to(device=vectors.device, dtype=vectors.dtype)
    c = cell.to(device=vectors.device, dtype=vectors.dtype)
    extra_vectors = pos[k[:, 1]] - pos[k[:, 0]] + k[:, 2:].to(c) @ c
    return (torch.cat((index, k[:, :2].T), dim=1), torch.cat((vectors, extra_vectors)),
            torch.cat((shifts, k[:, 2:].to(shifts))),
            torch.cat((torch.ones(len(original), dtype=torch.bool, device=index.device),
                       torch.zeros(len(extra), dtype=torch.bool, device=index.device))))


def edge_subset(batch, keep):
    """Differentiable edge view, retaining all nodes and empty system rows."""
    graph_ids = torch.repeat_interleave(torch.arange(len(batch.n_edge), device=keep.device), batch.n_edge)
    return batch._replace(
        senders=batch.senders[keep], receivers=batch.receivers[keep],
        edge_features={k: v[keep] for k, v in batch.edge_features.items()},
        edge_targets={k: v[keep] for k, v in batch.edge_targets.items()} if batch.edge_targets else batch.edge_targets,
        n_edge=torch.bincount(graph_ids[keep], minlength=len(batch.n_edge)),
    )


class PETMessageGraph(nn.Module):
    def __init__(self, num_neighbors_adaptive=24.0):
        super().__init__()
        self.num_neighbors_adaptive = float(num_neighbors_adaptive)

    def forward(self, batch):
        d = torch.norm(batch.edge_features['vectors'], dim=-1) + 1e-15
        r = get_adaptive_cutoffs_solver(batch.senders, d, self.num_neighbors_adaptive,
                                       int(batch.n_node.sum()), 8., 1.)
        pair = (r[batch.senders] + r[batch.receivers]) / 2
        keep = d <= pair
        weights = cutoff_func_bump(d, pair, .5)
        return edge_subset(batch, keep), weights[keep]


class PETInputEncoder(nn.Module):
    def __init__(self, width, node_width=None):
        super().__init__()
        self.include_center = False
        self.node_species = nn.Embedding(119, width if node_width is None else node_width)
        self.neighbor_species = nn.Embedding(119, width)
        self.cartesian = nn.Linear(4, width)
        self.compress = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))

    def encode_edges(self, batch):
        z = batch.atomic_numbers.long()
        v = batch.edge_features['vectors']
        d = torch.sqrt((v ** 2).sum(-1) + 1e-15)
        geometry = self.cartesian(torch.cat((v, d[:, None]), dim=-1))
        parts = [geometry, self.neighbor_species(z[batch.receivers])]
        if self.include_center:
            parts.append(self.neighbor_species(z[batch.senders]))
        edges = self.compress(torch.cat(parts, dim=-1))
        return edges

    def forward(self, batch):
        return self.node_species(batch.atomic_numbers.long()), self.encode_edges(batch)


class ORBGeometryOnly(nn.Module):
    """Original radial-times-angular encoder, with no initial cutoff envelope."""
    def __init__(self, gns):
        super().__init__()
        self.radial = copy.deepcopy(gns.rbf_transform)
        self.angular = copy.deepcopy(gns.angular_transform)
        self.edge_mlp = copy.deepcopy(gns._encoder._edge_fn)

    def forward(self, vectors_and_distance):
        vectors = vectors_and_distance[:, :3]
        # Match the original ORB norm exactly; PET's Cartesian distance includes epsilon.
        radial = self.radial(torch.linalg.vector_norm(vectors, dim=-1))
        angular = self.angular(vectors)
        geometry = (radial[:, :, None] * angular[:, None, :]).flatten(1)
        return self.edge_mlp(geometry)


class ElementEdgeFusion(nn.Module):
    """Frozen e48 center/neighbor fusion, retaining the original ORB node path."""
    def __init__(self, width, include_center=False):
        super().__init__()
        self.neighbor_species = nn.Embedding(119, width)
        self.include_center = include_center
        self.compress = nn.Sequential(nn.Linear((3 if include_center else 2) * width, width),
                                      nn.SiLU(), nn.Linear(width, width))

    def forward(self, geometry, batch):
        z = batch.atomic_numbers.long()
        parts = [geometry, self.neighbor_species(z[batch.receivers])]
        if self.include_center:
            parts.append(self.neighbor_species(z[batch.senders]))
        return self.compress(torch.cat(parts, dim=-1))


def install_foundation_ablation(model, config):
    variant = config.foundation_ablation
    if variant not in VARIANTS:
        raise ValueError(f"Unknown foundation ablation {variant!r}")
    if variant == 'none':
        return
    if config.processor != 'pet_local_v1':
        raise ValueError("Foundation ablations require the fixed e23 PET4local processor")
    if not config.orb_encoder_envelope:
        if 'graph' not in COMPONENTS[variant] and not (variant == 'readout-zbl-off' and
                config.initial_edge_encoding == 'radial-neighbor-center'):
            raise ValueError("Envelope-off requires the approved e28 graph background")
        if not model.model.outer_product_with_cutoff:
            raise ValueError("Envelope ablation must retain the original outer-product encoding")
    model.model._orb_encoder_envelope = config.orb_encoder_envelope
    model.model._token_processor.signature = dict(
        model.model._token_processor.signature, foundation_ablation=variant,
        input_encoding="pet-cartesian-species-D184" if "encoding" in COMPONENTS[variant] else "orb-original",
        message_graph="pet-adaptive-v1" if "graph" in COMPONENTS[variant] else "orb-original",
    )
    components = COMPONENTS[variant]
    if 'graph' in components and config.pet_num_neighbors_adaptive != 24.0:
        model.model._token_processor.signature["pet_num_neighbors_adaptive"] = float(config.pet_num_neighbors_adaptive)
    else:
        model.model._token_processor.signature.pop("pet_num_neighbors_adaptive", None)
    if not config.orb_encoder_envelope:
        model.model._token_processor.signature["orb_encoder_envelope"] = False
    else:
        model.model._token_processor.signature.pop("orb_encoder_envelope", None)
    device = next(model.parameters()).device
    if config.initial_edge_encoding == 'radial-neighbor-center':
        model.model._edge_element_fusion = ElementEdgeFusion(config.latent_dim, include_center=True).to(device)
        model.model._token_processor.signature['initial_edge_encoding'] = 'radial-neighbor-center'
        model.model._token_processor.signature['input_encoding'] = 'e48-complete-orb-node-radial-neighbor-center'
    if 'graph' in components:
        model.system_config.message_graph = 'pet-adaptive-v1'
        model.system_config.pet_candidate_backend = config.pet_candidate_backend
        model.model._message_graph_adapter = PETMessageGraph(config.pet_num_neighbors_adaptive)
        if not model._orbv3_pair_repulsion_batch_fix:
            raise ValueError('Graph arm requires project-owned batch-safe ZBL')
    if 'readout' in components:
        model.heads['energy'].nodewise_readout = True
    if 'encoding' in components:
        encoder = PETInputEncoder(
            config.pet_edge_width if config.pet_remove_d184 else config.latent_dim,
            node_width=config.pet_node_width if config.pet_remove_d184 else None).to(device)
        if config.initial_edge_encoding == 'pet-orb-geometry':
            encoder.cartesian = ORBGeometryOnly(model.model).to(device)
        elif config.initial_edge_encoding == 'pet-center-element':
            encoder.include_center = True
            # Preserve the baseline map at initialization; new columns can learn.
            original = encoder.compress[0]
            with torch.random.fork_rng(devices=[]):
                extended = nn.Linear(3 * config.latent_dim, config.latent_dim).to(device)
            with torch.no_grad():
                extended.weight.zero_()
                extended.weight[:, :2 * config.latent_dim].copy_(original.weight)
                extended.bias.copy_(original.bias)
            encoder.compress[0] = extended
        if config.initial_edge_encoding in ('pet-orb-geometry', 'pet-center-element'):
            model.model._token_processor.signature['initial_edge_encoding'] = config.initial_edge_encoding
            model.model._token_processor.signature['input_encoding'] = config.initial_edge_encoding + '-D184-no-initial-envelope'
        model.model._foundation_encoder = encoder
        processor = model.model._token_processor
        if config.pet_independent_reencoding:
            # Clone values, never Parameters: unchanged initial function/RNG stream.
            encoders = nn.ModuleList()
            for _ in range(config.num_message_passing_steps - 1):
                extra = copy.deepcopy(encoder)
                extra.node_species = nn.Identity()  # only the initial central node table is used
                encoders.append(extra)
            model.model._layerwise_edge_encoders = encoders
            processor.signature.update(pet_independent_reencoding=True,
                geometry='independent per-block Cartesian/species/fusion; same differentiable geometry',
                initialization='cloned initial values; independent Parameters')
        if config.pet_remove_d184:
            for name in ('node_in', 'edge_in', 'node_out', 'edge_out'):
                setattr(processor, name, nn.Identity())
            processor.signature.update(pet_remove_d184=True,
                input_encoding='direct-node384-edge96-cartesian-species',
                output_encoding='direct-node384-edge96-no-D184')
        # Remove the original, now unreachable trainable embedding and encoder.
        model.model._encoder = nn.Identity()
        if hasattr(model.model, 'atom_emb'):
            model.model.atom_emb = nn.Identity()
    if 'zbl' in components and 'off' in components:
        model.pair_repulsion = False
