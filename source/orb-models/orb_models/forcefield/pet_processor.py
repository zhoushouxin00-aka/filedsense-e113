"""Four PET local blocks on the original ORB graph/encoded geometry.

ORB encoder and heads remain D184. Linear boundary projections adapt to PET's
node384/edge96. Later blocks fuse the static ORB edge embedding with messages;
no PET Cartesian input, adaptive cutoff, global attention, or graph rebuilding.
"""
from __future__ import annotations
import torch
from torch import nn
from ._pet_transformer import TransformerLayer
from .token_processor import TokenLayout, NodeAttentionBatch, WeightedAttention


def reverse_edges(senders, receivers, shifts):
    """Match full directed periodic identities; absent reverses remain masked."""
    if senders.numel()==0:
        return senders.clone(), torch.zeros_like(senders,dtype=torch.bool)
    keys=torch.cat((senders[:,None],receivers[:,None],shifts.to(torch.long)),dim=1)
    reverse=torch.cat((receivers[:,None],senders[:,None],-shifts.to(torch.long)),dim=1)
    _, inverse, counts=torch.unique(torch.cat((keys,reverse)),dim=0,return_inverse=True,return_counts=True)
    n=senders.numel(); original=inverse[:n];wanted=inverse[n:]
    if torch.unique(original).numel()!=n:
        raise ValueError('Duplicate directed periodic edge identity')
    lookup=torch.full((counts.numel(),),-1,dtype=torch.long,device=senders.device)
    lookup[original]=torch.arange(n,device=senders.device)
    result=lookup[wanted]
    return result.clamp_min(0),result>=0


class PETLocalProcessor(nn.Module):
    def __init__(self,dim=184,blocks=4,heads=8,attention_layout="dense", *, broadcast_bias=False, cache_bucket_indices=False, flat_ffn=False, attention_kernel="math", node_width=384, edge_width=96, sandwich_norm=False, terminal_global=False, attention_layers=1):
        super().__init__()
        if type(blocks) is not int or blocks<=0 or heads!=8 or edge_width<=0 or edge_width%heads or node_width!=4*edge_width:
            raise ValueError('PET requires positive depth, eight heads and node:edge4:1 widths')
        if type(attention_layers) is not int or attention_layers not in (1,2):
            raise ValueError('PET attention_layers must be one or two')
        self.num_gnn_blocks = blocks
        self.attention_layers = attention_layers
        self.edge_width=edge_width
        self.signature=dict(processor='pet_local_v1',dim=dim,blocks=blocks,heads=heads,node_width=node_width,edge_width=edge_width,geometry='static ORB encoder edges fused at each block',reverse='full periodic key; missing masked',global_attention=False)
        if attention_layers != 1:self.signature['attention_layers'] = attention_layers
        if sandwich_norm:self.signature['sandwich_norm']='pre-rms-in-branch-rms-out-v1'
        if terminal_global:self.signature['terminal_global']='node184-pre-rms-mhsa-gate0-v1'
        self.node_in=nn.Linear(dim,node_width)
        self.edge_in=nn.Linear(dim,edge_width)
        self.node_out=nn.Linear(node_width,dim)
        self.edge_out=nn.Linear(edge_width,dim)
        # Flat storage retains every historical T=1 state key and RNG order.
        self.blocks=nn.ModuleList([TransformerLayer(edge_width,8,node_width,2*edge_width,'RMSNorm','SwiGLU','PreLN',1.0,sandwich_norm=sandwich_norm) for _ in range(blocks*attention_layers)])
        self.geometry_fusion=nn.ModuleList([nn.Sequential(nn.Linear(2*edge_width,edge_width),nn.SiLU(),nn.Linear(edge_width,edge_width)) for _ in range(blocks-1)])
        self.combination_norms=nn.ModuleList([nn.LayerNorm(2*edge_width) for _ in range(blocks-1)])
        self.combination_mlps=nn.ModuleList([nn.Sequential(nn.Linear(2*edge_width,2*edge_width),nn.SiLU(),nn.Linear(2*edge_width,edge_width)) for _ in range(blocks-1)])
        # Final edge state is returned for diagnostics but has no ORB node-head path.
        for module in [self.edge_out,self.blocks[-1].norm_mlp,self.blocks[-1].mlp,
                       self.blocks[-1].norm_edge_attention_out,self.blocks[-1].norm_edge_ffn_out]:
            module.requires_grad_(False)
        self.terminal_global = None
        if terminal_global:
            # The additional module must not shift any baseline/head RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((torch.initial_seed()+0x103A77E) % (2**63-1))
                self.terminal_global = WeightedAttention(dim,heads,residual_scale=0.0)
            self.terminal_global.attention_kernel = attention_kernel
        if attention_layout not in ("dense", "bucket32"):
            raise ValueError("Unknown PET attention layout")
        self.attention_layout = attention_layout
        if attention_kernel not in ("math", "sdpa"):
            raise ValueError("Unknown PET attention kernel")
        if (cache_bucket_indices or flat_ffn) and attention_layout != "bucket32":
            raise ValueError("Bucket index reuse and flat FFN require bucket32")
        self.broadcast_bias = broadcast_bias
        self.cache_bucket_indices = cache_bucket_indices
        self.flat_ffn = flat_ffn
        self.attention_kernel = attention_kernel
        self.last_missing_reverse=0

    def get_extra_state(self):
        return self.signature

    def set_extra_state(self,state):
        if state!=self.signature:
            raise ValueError('PET processor checkpoint signature mismatch')

    def forward(self,nodes,edges,senders,receivers,cutoff,n_node,unit_shifts, *, layerwise_edges=None):
        n=nodes.shape[0]
        if int(n_node.sum())!=n:
            raise ValueError('node count mismatch')
        layout=TokenLayout.build(senders,n)
        ri,valid_reverse=reverse_edges(senders,receivers,unit_shifts)
        self.last_missing_reverse=int((~valid_reverse).sum())
        if layerwise_edges is not None and len(layerwise_edges) != self.num_gnn_blocks-1:
            raise ValueError('Expected one independent edge encoding for each later block')
        z=self.node_in(nodes);initial=self.edge_in(edges);messages=initial
        weights=torch.cat((cutoff.new_ones(n),cutoff))
        groups=layout.attention_batches(weights, min_bucket_width=32) if self.attention_layout == "bucket32" else None
        packed_weights=layout.pack(weights)
        # PET's per-key cutoff factors, with central self token weight one.
        factors=packed_weights[:,None,:].expand(-1,packed_weights.shape[1],-1)
        # Topology only, local to this forward. Cutoff weights retain their graph.
        metadata = self._bucket_indices(groups, n) if groups is not None and self.cache_bucket_indices else None
        bucket_block = self._bucket_block if (self.broadcast_bias or self.cache_bucket_indices or self.flat_ffn) else self._bucket_block_legacy
        for i in range(self.num_gnn_blocks):
            if i and layerwise_edges is not None:
                initial = self.edge_in(layerwise_edges[i-1])
            edge_tokens=messages if i==0 else self.geometry_fusion[i-1](torch.cat((initial,messages),dim=-1))
            # An inner layer reuses the same local token group. Geometry injection
            # and reverse-edge message exchange happen only at GNN boundaries.
            for j in range(self.attention_layers):
                block = self.blocks[i*self.attention_layers+j]
                if groups is None:
                    packed=layout.pack(torch.cat((z.new_zeros(n,self.edge_width),edge_tokens)))[:,1:]
                    node_update,edge_update=block(z[:,None],packed,factors[:, :1] if self.broadcast_bias else factors,self.attention_kernel=='math')
                    z=node_update[:,0]
                    flat=layout.unpack(torch.cat((z.new_zeros(n,1,self.edge_width),edge_update),dim=1))[n:]
                else:
                    z,flat=bucket_block(block,z,edge_tokens,groups,metadata)
                edge_tokens = flat
            flat=torch.where((cutoff>0)[:,None],flat,0.)
            if i<self.num_gnn_blocks-1 or getattr(self, "final_edge_fusion", False):
                opposite=torch.where(valid_reverse[:,None],flat[ri],0.) if len(flat) else flat
                pair=torch.cat((flat,opposite),dim=-1)
                messages=messages+flat+self.combination_mlps[i](self.combination_norms[i](pair))
            else:
                messages=flat
        nodes=self.node_out(z)
        if self.terminal_global is not None:
            updated=torch.zeros_like(nodes)
            for group in NodeAttentionBatch.build(n_node,nodes):
                updated=updated.index_copy(0,group.node_ids,group.apply(self.terminal_global,nodes))
            nodes=updated
        return nodes,self.edge_out(messages)

    @staticmethod
    def _bucket_indices(groups, n):
        entries = []
        for group in groups:
            is_edge = group.node_ids >= n
            centers = group.node_ids[~is_edge]
            ids = group.node_ids[is_edge] - n
            positions = group.positions[is_edge]
            entries.append((group, centers, ids, positions))
        return entries, torch.cat([e[1] for e in entries]), torch.cat([e[2] for e in entries])

    def _bucket_block(self, block, nodes, edges, groups, metadata=None):
        """Restore real tokens before optional pointwise FFNs; keep attention padding."""
        if metadata is None:
            # Preserve the reference's per-bucket index work for independent ablations.
            def uncached_entries():
                for group in groups:
                    is_edge = group.node_ids >= nodes.shape[0]
                    yield (group, group.node_ids[~is_edge], group.node_ids[is_edge] - nodes.shape[0],
                           group.positions[is_edge])
            entries = uncached_entries()
        else:
            entries, center_ids, edge_ids = metadata
        node_outputs, edge_outputs, centers_list, ids_list = [], [], [], []
        for group, centers, ids, positions in entries:
            b, width = group.weights.shape
            packed = edges.new_zeros((group.weights.numel(), edges.shape[1])).index_copy(
                0, positions, edges.index_select(0, ids)).reshape(b, width, edges.shape[1])
            factors = group.weights[:, None, :]
            if not self.broadcast_bias:
                factors = factors.expand(-1, width, -1)
            fn = block.pre_ln_attention if self.flat_ffn else block
            node_out, edge_out = fn(nodes.index_select(0, centers)[:, None],
                                   packed[:, 1:], factors, self.attention_kernel == 'math')
            full_out = torch.cat((edges.new_zeros(b, 1, edges.shape[1]), edge_out), dim=1)
            if metadata is None:
                centers_list.append(centers); ids_list.append(ids)
            node_outputs.append(node_out[:, 0])
            edge_outputs.append(full_out.flatten(0, 1).index_select(0, positions))
        if metadata is None:
            center_ids, edge_ids = torch.cat(centers_list), torch.cat(ids_list)
        node_updates = nodes.new_zeros((nodes.shape[0], node_outputs[0].shape[-1])).index_copy(
            0, center_ids, torch.cat(node_outputs))
        edge_updates = torch.zeros_like(edges).index_copy(0, edge_ids, torch.cat(edge_outputs))
        if self.flat_ffn:
            # Includes real zero-cutoff edges; only padding is removed here.
            # Their original zeroing and reverse-edge mixing still happen outside.
            return block.pre_ln_finish(nodes, edges, node_updates, edge_updates)
        return node_updates, edge_updates

    def _bucket_block_legacy(self, block, nodes, edges, groups, metadata=None):
        """Frozen b429 default path; opt-in operators use _bucket_block."""
        n = nodes.shape[0]
        center_ids, edge_ids, node_outputs, edge_outputs = [], [], [], []
        for group in groups:
            is_edge = group.node_ids >= n
            centers = group.node_ids[~is_edge]
            ids = group.node_ids[is_edge] - n
            positions = group.positions[is_edge]
            b, width = group.weights.shape
            packed = edges.new_zeros((group.weights.numel(), edges.shape[1])).index_copy(
                0, positions, edges.index_select(0, ids)).reshape(b, width, edges.shape[1])
            factors = group.weights[:, None, :].expand(-1, width, -1)
            node_out, edge_out = block(nodes.index_select(0, centers)[:, None],
                                      packed[:, 1:], factors, self.attention_kernel == 'math')
            full_out = torch.cat((edges.new_zeros(b, 1, edges.shape[1]), edge_out), dim=1)
            center_ids.append(centers); edge_ids.append(ids)
            node_outputs.append(node_out[:, 0])
            edge_outputs.append(full_out.flatten(0, 1).index_select(0, positions))
        return (torch.zeros_like(nodes).index_copy(0, torch.cat(center_ids), torch.cat(node_outputs)),
                torch.zeros_like(edges).index_copy(0, torch.cat(edge_ids), torch.cat(edge_outputs)))
