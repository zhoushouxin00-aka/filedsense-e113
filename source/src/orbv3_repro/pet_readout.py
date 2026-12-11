"""Approved e61 readout conditions. Defaults and archived state keys are unchanged."""
from __future__ import annotations
import copy
import torch
from torch import nn
from orb_models.forcefield import segment_ops
from orb_models.forcefield.forcefield_heads import EnergyHead, ForceHead, StressHead, maybe_remove_net_force_and_torque
from orbv3_repro.pet_cutoff import cutoff_func_bump


def edge_atomic(head, features, batch):
    nodes = features['node_features']
    pred = head.edge_mlp(features['edge_features'])
    distance = batch.edge_features['vectors'].norm(dim=-1)
    # Gate the entire prediction including biases; retain the differentiable path.
    weights = cutoff_func_bump(distance, distance.new_tensor(6.0), 0.5)
    weighted = pred * weights[:, None]
    return nodes.new_zeros((len(nodes), pred.shape[-1])).index_add(0, batch.senders, weighted)


class NodeStress(StressHead):
    def forward(self, features, batch):
        return segment_ops.aggregate_nodes(self.mlp(features), batch.n_node, reduction='mean')


class EdgeEnergy(EnergyHead):
    uses_graph_features = True
    def forward(self, features, batch):
        atomic = self.mlp(features['node_features']) + edge_atomic(self, features, batch)
        # Existing energy denormalization multiplies by N and adds references.
        return segment_ops.aggregate_nodes(atomic, batch.n_node, reduction='mean').squeeze(-1)


class EdgeForce(ForceHead):
    uses_graph_features = True
    def forward(self, features, batch):
        pred = self.mlp(features['node_features']) + edge_atomic(self, features, batch)
        return maybe_remove_net_force_and_torque(batch, pred, self.remove_mean, self.remove_torque_for_nonpbc_systems)


class EdgeStress(StressHead):
    uses_graph_features = True
    def forward(self, features, batch):
        atomic = self.mlp(features['node_features']) + edge_atomic(self, features, batch)
        if not self.native_virial:
            return segment_ops.aggregate_nodes(atomic, batch.n_node, reduction='mean')
        total = segment_ops.aggregate_nodes(atomic, batch.n_node, reduction='sum').reshape(-1, 3, 3)
        volume = torch.linalg.det(batch.system_features['cell']).abs()
        volume = torch.where(volume == 0, torch.full_like(volume, torch.inf), volume)
        stress = (total + total.transpose(-1, -2)) / (2 * volume[:, None, None])
        # ORB/ASE Voigt order: xx yy zz yz xz xy. Its normalizers remain fixed.
        return torch.stack((stress[:, 0, 0], stress[:, 1, 1], stress[:, 2, 2],
                            stress[:, 1, 2], stress[:, 0, 2], stress[:, 0, 1]), dim=-1)


class UnusedDecoder(nn.Module):
    def forward(self, nodes):
        return nodes.new_zeros((len(nodes), 3))


def adapt(head, cls):
    # A behavior-only subclass preserves registered parameters, buffers, initial
    # weights and reference/normalizer contracts without rerunning initialization.
    result = copy.deepcopy(head)
    result.__class__ = cls
    return result


def mlp(width, hidden, output, depth):
    modules = []
    for _ in range(depth):
        modules.extend([nn.Linear(width, hidden), nn.SiLU()])
        width = hidden
    modules.append(nn.Linear(width, output))
    return nn.Sequential(*modules)


def install_readout(model, config):
    variant = config.pet_readout_variant
    if variant == 'e61':
        return
    processor = model.model._token_processor
    processor.signature['readout_variant'] = variant
    if variant == 'node-stress':
        model.heads['stress'] = adapt(model.heads['stress'], NodeStress)
        return
    native = variant == 'pet-native'
    processor.edge_out = nn.Identity()
    # Added parameters must not shift any original RNG stream (including O3).
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed((torch.initial_seed() + 0x113EAD) % (2**63 - 1))
        for name, cls, output in [('energy', EdgeEnergy, 1), ('forces', EdgeForce, 3),
                                  ('stress', EdgeStress, 9 if native else 6)]:
            head = adapt(model.heads[name], cls)
            if native:
                head.mlp = mlp(384, 96, output, 2)
            head.edge_mlp = mlp(96, 96 if native else 128, output, 2 if native else 1)
            if name == 'stress':
                head.native_virial = native
            if native and name == 'forces':
                head.remove_mean = False
                head.remove_torque_for_nonpbc_systems = False
            model.heads[name] = head.to(device)
        if native:
            # Native PET feedforward reads edges after the LAST reverse fusion.
            processor.final_edge_fusion = True
            processor.combination_norms.append(nn.LayerNorm(192).to(device))
            processor.combination_mlps.append(mlp(192, 192, 96, 1).to(device))
            processor.node_out = nn.Identity()
            model.model._decoder = UnusedDecoder()
            if 'confidence' in model.heads:
                del model.heads['confidence']
            if hasattr(model, 'extra_properties'):
                model.extra_properties = [k for k in model.extra_properties if k != 'confidence']
