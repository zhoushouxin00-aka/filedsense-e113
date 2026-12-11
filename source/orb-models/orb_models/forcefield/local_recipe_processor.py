"""Opt-in S/D/F/R recipes on the frozen e61 D184 host (p0117).

Canonical edge identity never changes. D changes grouping, not geometry or graph.
All recipes retain the wide node residual; only attention uses edge-width tokens.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from ._pet_transformer import AttentionBlock, FeedForward
from .token_processor import TokenLayout, NodeAttentionBatch, weighted_softmax
from .pet_processor import reverse_edges

SEQUENCES = {'SFR', 'SFSFR', 'SDF', 'SDFR', 'SFDFR', 'SSFR', 'SFRDFR', 'SFRSFR', 'SFR-DFR'}

class LocalAttention(nn.Module):
    def __init__(self, node_width, edge_width, heads, recipe, scale, broadcast_bias=True):
        super().__init__()
        self.recipe = recipe
        self.broadcast_bias = broadcast_bias
        self.contraction = nn.Linear(node_width, edge_width)
        self.expansion = nn.Linear(edge_width, node_width)
        self.norm = nn.RMSNorm(edge_width)
        self.attention = AttentionBlock(edge_width, heads, 1.)
        if recipe == 'all':
            self.scale = nn.Parameter(torch.tensor(float(scale)))
        else:
            self.register_buffer('scale', torch.tensor(1.), persistent=False)

    def deltas(self, tokens, weights, manual):
        if self.recipe == 'pet':
            factors = weights[:, None, :]
            if not self.broadcast_bias: factors = factors.expand(-1, tokens.shape[1], -1)
            return self.attention(self.norm(tokens), factors, manual)
        # All recipe: exact zero mask, including contents before projection.
        # Self key weight one prevents all-masked neighborhoods.
        active = weights > 0
        x = self.norm(torch.where(active[..., None], tokens, 0.))
        b, k, d = x.shape
        a = self.attention
        q, key, v = a.input_linear(x).reshape(b, k, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if manual:
            p = weighted_softmax(q @ key.transpose(-2, -1) / math.sqrt(a.head_dim), weights)
            update = p @ v
        else:
            safe = torch.where(active, weights, torch.ones_like(weights))
            bias = safe.log().masked_fill(~active, -torch.inf)[:, None, None, :]
            update = torch.nn.functional.scaled_dot_product_attention(q, key, v, attn_mask=bias, dropout_p=0.)
        out = a.output_linear(update.transpose(1, 2).reshape(b, k, d))
        return torch.where(active[..., None], out, 0.)

    def forward(self, nodes, edges, metadata, manual):
        entries, center_ids, edge_ids = metadata
        nout, eout = [], []
        for group, centers, ids, positions in entries:
            b, width = group.weights.shape
            packed = edges.new_zeros((group.weights.numel(), edges.shape[1])).index_copy(
                0, positions, edges.index_select(0, ids)).reshape(b, width, edges.shape[1])
            tokens = torch.cat((self.contraction(nodes.index_select(0, centers))[:, None], packed[:, 1:]), 1)
            out = self.deltas(tokens, group.weights, manual)
            nout.append(out[:, 0])
            eout.append(out.flatten(0, 1).index_select(0, positions))
        nd = edges.new_zeros((len(nodes), edges.shape[1])).index_copy(0, center_ids, torch.cat(nout))
        ed = torch.zeros_like(edges).index_copy(0, edge_ids, torch.cat(eout))
        return nodes + self.scale * self.expansion(nd), edges + self.scale * ed

class PointwiseFFN(nn.Module):
    def __init__(self, node_width, edge_width, recipe, scale):
        super().__init__()
        self.node_norm = nn.RMSNorm(node_width)
        self.edge_norm = nn.RMSNorm(edge_width)
        activation = 'GELU' if recipe == 'all' else 'SwiGLU'
        self.node = FeedForward(node_width, 2 * node_width, activation)
        self.edge = FeedForward(edge_width, 2 * edge_width, activation)
        for name in ('node_scale', 'edge_scale'):
            if recipe == 'all':
                setattr(self, name, nn.Parameter(torch.tensor(float(scale))))
            else:
                self.register_buffer(name, torch.tensor(1.), persistent=False)

    def forward(self, nodes, edges):
        return (nodes + self.node_scale * self.node(self.node_norm(nodes)),
                edges + self.edge_scale * self.edge(self.edge_norm(edges)))

class ReverseFusion(nn.Module):
    def __init__(self, edge_width):
        super().__init__()
        self.norm = nn.LayerNorm(2 * edge_width)
        self.mlp = nn.Sequential(nn.Linear(2 * edge_width, 2 * edge_width), nn.SiLU(), nn.Linear(2 * edge_width, edge_width))

    def forward(self, baseline, edges, reverse, valid):
        opposite = torch.where(valid[:, None], edges[reverse], 0.) if len(edges) else edges
        return baseline + edges + self.mlp(self.norm(torch.cat((edges, opposite), -1)))

class LocalRecipeProcessor(nn.Module):
    def __init__(self, dim=184, blocks=2, heads=8, *, node_width=384, edge_width=96,
                 sequence='SDF', recipe='pet', attention_layout='bucket32', attention_kernel='math', broadcast_bias=True, **unused):
        super().__init__()
        if sequence not in SEQUENCES or recipe not in ('pet', 'all'):
            raise ValueError('Unknown local recipe')
        if recipe == 'all' and sequence != 'SDF':
            raise ValueError('Whole All recipe is SDF only')
        if blocks < 1 or node_width != 4 * edge_width or edge_width % heads:
            raise ValueError('Invalid width/depth/head configuration')
        if sequence == 'SFR-DFR' and blocks % 2:
            raise ValueError('Alternating SFR-DFR requires an even number of small blocks')
        self.num_gnn_blocks = blocks
        self.node_width, self.edge_width = node_width, edge_width
        self.sequence, self.recipe = sequence, recipe
        self.attention_layout, self.attention_kernel = attention_layout, attention_kernel
        self.signature = dict(kind='local-recipe-v1', dim=dim, blocks=blocks, heads=heads,
                              node_width=node_width, edge_width=edge_width, sequence=sequence, recipe=recipe,
                              geometry='shared-initial-per-macro' if recipe == 'pet' else 'initial-only',
                              reverse='periodic-identity-masked-native-residual', final_edge_readout=False)
        self.node_in = nn.Linear(dim, node_width)
        self.edge_in = nn.Linear(dim, edge_width)
        self.node_out = nn.Linear(node_width, dim)
        self.edge_out = nn.Linear(edge_width, dim)
        self.geometry_fusion = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * edge_width, edge_width), nn.SiLU(), nn.Linear(edge_width, edge_width))
            for _ in range(blocks-1 if recipe == 'pet' else 0)])
        self.macros = nn.ModuleList()
        self.kinds = []
        scale = 1. / blocks if recipe == 'all' else 1.
        for i in range(blocks):
            # Each SFR/DFR is a complete e61-sized block: it gets its own
            # geometry reinjection and outer edge residual baseline. Only
            # the canonical endpoint used by its attention changes.
            block_sequence = ('SFR' if i % 2 == 0 else 'DFR') if sequence == 'SFR-DFR' else sequence
            kinds = block_sequence[:-1] if i == blocks-1 and block_sequence.endswith('R') else block_sequence
            ops = nn.ModuleList()
            for op in kinds:
                if op in 'SD': ops.append(LocalAttention(node_width, edge_width, heads, recipe, scale, broadcast_bias=broadcast_bias))
                elif op == 'F': ops.append(PointwiseFFN(node_width, edge_width, recipe, scale))
                else: ops.append(ReverseFusion(edge_width))
            self.macros.append(ops); self.kinds.append(kinds)
        if recipe == 'all':
            # All block recipe initialization only; e61 input/head/projections unchanged.
            for module in self.macros.modules():
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.freeze_unread_edges()
        self.last_missing_reverse = 0

    def freeze_unread_edges(self):
        self.edge_out.requires_grad_(False)
        # Every supported sequence ends in F (after discarding unread final R).
        last = self.macros[-1][-1]
        if not isinstance(last, PointwiseFFN): raise ValueError('Final operation must be F')
        last.edge.requires_grad_(False); last.edge_norm.requires_grad_(False)
        if isinstance(last.edge_scale, nn.Parameter): last.edge_scale.requires_grad_(False)

    def get_extra_state(self): return self.signature
    def set_extra_state(self, state):
        if state != self.signature: raise ValueError('Local recipe checkpoint signature mismatch')

    def _metadata(self, endpoint, n, weights):
        layout = TokenLayout.build(endpoint, n)
        if self.attention_layout == 'bucket32':
            groups = layout.attention_batches(weights, min_bucket_width=32)
        elif self.attention_layout == 'dense':
            groups = [NodeAttentionBatch(torch.arange(layout.token_count, device=endpoint.device),
                                         layout.flat_positions, layout.pack(weights))]
        else: raise ValueError('Unknown attention layout')
        entries = []
        for g in groups:
            edge = g.node_ids >= n
            entries.append((g, g.node_ids[~edge], g.node_ids[edge]-n, g.positions[edge]))
        return entries, torch.cat([e[1] for e in entries]), torch.cat([e[2] for e in entries])

    def forward(self, nodes, edges, senders, receivers, cutoff, n_node, unit_shifts, *, layerwise_edges=None):
        if layerwise_edges is not None: raise ValueError('Independent reencoding is a separate experiment')
        n = len(nodes)
        if int(n_node.sum()) != n: raise ValueError('Node count mismatch')
        weights = torch.cat((cutoff.new_ones(n), cutoff))
        # Build each orientation once per forward, never cap incoming degrees.
        layouts = {'S': self._metadata(senders, n, weights)}
        if 'D' in self.sequence: layouts['D'] = self._metadata(receivers, n, weights)
        reverse = valid = None
        if 'R' in ''.join(self.kinds):
            reverse, valid = reverse_edges(senders, receivers, unit_shifts)
            self.last_missing_reverse = int((~valid).sum())
        z, initial = self.node_in(nodes), self.edge_in(edges)
        messages = initial
        for i, (kinds, ops) in enumerate(zip(self.kinds, self.macros)):
            baseline = messages
            e = self.geometry_fusion[i-1](torch.cat((initial, messages), -1)) if i and self.recipe == 'pet' else messages
            for kind, op in zip(kinds, ops):
                if kind in 'SD':
                    z, e = op(z, e, layouts[kind], self.attention_kernel == 'math')
                    if self.recipe == 'all': e = torch.where((cutoff > 0)[:, None], e, 0.)
                elif kind == 'F': z, e = op(z, e)
                else:
                    e = torch.where((cutoff > 0)[:, None], e, 0.)
                    e = op(baseline, e, reverse, valid)
                    baseline = e  # Each internal R begins the next residual segment.
            # Native PET masks immediately before R, not after R's outer skip.
            messages = e if kinds.endswith('R') else torch.where((cutoff > 0)[:, None], e, 0.)
        return self.node_out(z), self.edge_out(messages)
