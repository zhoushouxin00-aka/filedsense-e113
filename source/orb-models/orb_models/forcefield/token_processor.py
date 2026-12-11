"""Stage-1 ORB/AllScAIP hybrid; no graph rebuilding or reverse-edge assumption.

Canonical token IDs: nodes [0,N), directed periodic edges [N,N+E).
The two layouts only permute these IDs; edge images are never deduplicated.
Inspired by the frozen AllScAIP source/destination pre-norm residual updates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


def orb_distance_weights(lengths: torch.Tensor) -> torch.Tensor:
    """ORB p=4, rmax=6 envelope in cancellation-resistant factored form.

    Algebraically 1-15*x**4+24*x**5-10*x**6. Exact zero at/outside 6A.
    Do not change the original encoder/baseline cutoff implementation.
    """
    x = (lengths / 6.0).clamp(0, 1)
    return (1 - x).pow(3) * (1 + 3*x + 6*x.square() + 10*x.pow(3))


@dataclass
class TokenLayout:
    ids: torch.Tensor
    rows: torch.Tensor
    slots: torch.Tensor
    token_count: int
    flat_positions: torch.Tensor

    @classmethod
    def build(cls, centers: torch.Tensor, num_nodes: int, extra_padding: int = 0):
        """Allocate actual degree independently for each orientation, without caps."""
        if num_nodes < 1 or extra_padding < 0:
            raise ValueError("nonempty node set and nonnegative padding required")
        if centers.ndim != 1 or centers.dtype != torch.long:
            raise ValueError("centers must be a 1D int64 tensor")
        if centers.numel() and (int(centers.min()) < 0 or int(centers.max()) >= num_nodes):
            raise ValueError("edge endpoint outside graph")
        count = torch.bincount(centers, minlength=num_nodes)
        width = 1 + int(count.max()) + extra_padding
        total = num_nodes + centers.numel()
        ids = torch.full((num_nodes, width), total, device=centers.device, dtype=torch.long)
        nodes = torch.arange(num_nodes, device=centers.device)
        ids[:, 0] = nodes
        order = torch.argsort(centers, stable=True)
        starts = torch.cumsum(count, 0) - count
        sorted_slots = torch.arange(centers.numel(), device=centers.device) - starts[centers[order]] + 1
        edge_slots = torch.empty_like(centers)
        edge_slots[order] = sorted_slots
        ids[centers, edge_slots] = num_nodes + torch.arange(centers.numel(), device=centers.device)
        rows = torch.cat((nodes, centers))
        slots = torch.cat((torch.zeros_like(nodes), edge_slots))
        return cls(ids, rows, slots, total, rows * width + slots)

    def attention_batches(self, weights, min_bucket_width=1):
        """Bucket whole local neighborhoods by slot count without dropping edges."""
        if min_bucket_width not in (1, 32, 64):
            raise ValueError("min_bucket_width must be 1, 32 or 64")
        counts = (self.ids < self.token_count).sum(dim=1).tolist()
        buckets = {}
        for row, count in enumerate(counts):
            buckets.setdefault(max((min_bucket_width - 1).bit_length(), (count - 1).bit_length()), []).append(row)
        groups = []
        for rows in buckets.values():
            width = max(counts[row] for row in rows)
            indices = torch.tensor(rows, device=self.ids.device, dtype=torch.long)
            ids = self.ids.index_select(0, indices)[:, :width].flatten()
            positions = torch.nonzero(ids < self.token_count, as_tuple=False).flatten()
            real_ids = ids.index_select(0, positions)
            packed_weights = weights.new_zeros(ids.numel()).index_copy(
                0, positions, weights.index_select(0, real_ids)).reshape(len(rows), width)
            groups.append(NodeAttentionBatch(real_ids, positions, packed_weights))
        return groups

    def pack(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[0] != self.token_count:
            raise ValueError("token count mismatch")
        # Each real token has one unique destination. Copy into those slots
        # instead of gathering a shared padding sentinel: the latter's backward
        # atomically accumulates every padded gradient into the same dummy row.
        shape = (self.ids.numel(),) + tokens.shape[1:]
        packed = tokens.new_zeros(shape).index_copy(0, self.flat_positions, tokens)
        return packed.reshape(tuple(self.ids.shape) + tokens.shape[1:])

    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        # Direct gather back to canonical order, each real ID exactly once.
        return packed.flatten(0, 1).index_select(0, self.flat_positions)


@dataclass
class NodeAttentionBatch:
    """One size-compatible batch of independent token groups, never mixed keys.

    Every canonical token appears once per orientation. The global builder uses
    whole structures with unit node weights; local callers supply ORB cutoff
    weights for directed edge tokens. Padding has exact zero weight. Empty global
    structures are skipped. Unique writes avoid padding-gradient contention.
    """
    node_ids: torch.Tensor
    positions: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def build(cls, n_node: torch.Tensor, nodes: torch.Tensor):
        counts = n_node.tolist()  # one host transfer, reused across all blocks
        entries = []
        start = 0
        for count in counts:
            if count:
                entries.append((start, count))
            start += count
        # Avoid a large padding blow-up for heterogeneous/large structures.
        # The common small-structure case uses one batch; otherwise power-of-two
        # size buckets bound each group's padded quadratic work to <4x real work.
        max_count = max(count for _, count in entries)
        dense_cost = len(entries) * max_count**2
        real_cost = sum(count**2 for _, count in entries)
        groups = {}
        for entry in entries:
            key = 0 if dense_cost <= 4 * real_cost else (entry[1] - 1).bit_length()
            groups.setdefault(key, []).append(entry)
        result = []
        for group in groups.values():
            width = max(count for _, count in group)
            node_ids = [i for start, count in group for i in range(start, start + count)]
            positions = [row * width + j for row, (_, count) in enumerate(group) for j in range(count)]
            ids = torch.tensor(node_ids, device=nodes.device, dtype=torch.long)
            pos = torch.tensor(positions, device=nodes.device, dtype=torch.long)
            weights = nodes.new_zeros(len(group) * width).index_fill(0, pos, 1).reshape(len(group), width)
            result.append(cls(ids, pos, weights))
        return result

    def apply(self, attention, nodes):
        packed = nodes.new_zeros((self.weights.numel(), nodes.shape[1])).index_copy(
            0, self.positions, nodes.index_select(0, self.node_ids))
        updated = attention(packed.reshape(*self.weights.shape, nodes.shape[1]), self.weights)
        return updated.flatten(0, 1).index_select(0, self.positions)


def weighted_softmax(scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """P_ab = c_b exp(s_ab) / sum_j c_j exp(s_aj), zero means strict mask.

    Every neighborhood has its self key of weight one. Never evaluate log(0),
    including in an unselected torch.where branch, so zero-weight gradients
    remain finite. No epsilon leakage into absent keys.
    """
    active = weights > 0
    safe = torch.where(active, weights, torch.ones_like(weights))
    bias = safe.log().masked_fill(~active, -torch.inf)
    return (scores + bias[:, None, None, :]).softmax(dim=-1)


class WeightedAttention(nn.Module):
    def __init__(self, dim: int, heads: int, residual_scale: float = 1.0):
        super().__init__()
        if heads <= 0 or dim % heads:
            raise ValueError("latent dimension must be divisible by positive heads")
        self.residual_scale = nn.Parameter(torch.tensor(residual_scale))
        self.heads = heads
        self.attention_kernel = "sdpa"  # mathematically identical reference is available for audits
        self.norm = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        active = weights > 0
        # Remove padding/zero-weight contents before projections as well as keys.
        x = torch.where(active[..., None], x, torch.zeros_like(x))
        b, k, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, k, 3, self.heads, d // self.heads)
        q, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.attention_kernel == "sdpa":
            # Avoid explicitly materializing the H*K*K probability matrix when
            # PyTorch has an optimized kernel. Exact zero mask; no epsilon.
            safe = torch.where(active, weights, torch.ones_like(weights))
            bias = safe.log().masked_fill(~active, -torch.inf)[:, None, None, :]
            update = F.scaled_dot_product_attention(q, key, value, attn_mask=bias, dropout_p=0.0)
        elif self.attention_kernel == "math":
            probabilities = weighted_softmax(q @ key.transpose(-2, -1) / math.sqrt(d // self.heads), weights)
            update = probabilities @ value
        else:
            raise ValueError("attention_kernel must be sdpa or math")
        update = update.transpose(1, 2).reshape(b, k, d)
        result = x + self.residual_scale * self.proj(update)
        return torch.where(active[..., None], result, torch.zeros_like(result))


class ResidualFFN(nn.Module):
    def __init__(self, dim: int, hidden: int, residual_scale: float = 1.0):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.residual_scale = nn.Parameter(torch.tensor(residual_scale))
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return x + self.residual_scale * self.ffn(self.norm(x))


class TokenBlock(nn.Module):
    def __init__(self, dim, hidden, heads, global_attention, residual_scale):
        super().__init__()
        self.source = WeightedAttention(dim, heads, residual_scale)
        self.destination = WeightedAttention(dim, heads, residual_scale)
        self.edge_ffn = ResidualFFN(dim, hidden, residual_scale)
        self.node_ffn = ResidualFFN(dim, hidden, residual_scale)
        self.global_attention = WeightedAttention(dim, heads, residual_scale) if global_attention else None
        self.global_execution = "batched"  # execution only; checkpoint/math unchanged

    def forward(self, tokens, weights, source, destination, n_node, node_batches=None, local_batches=None):
        for i, (layout, attention) in enumerate(((source, self.source), (destination, self.destination))):
            if local_batches is None:
                tokens = layout.unpack(attention(layout.pack(tokens), layout.pack(weights)))
            else:
                updated = torch.zeros_like(tokens)
                for group in local_batches[i]:
                    updated = updated.index_copy(0, group.node_ids, group.apply(attention, tokens))
                tokens = updated
        n = source.ids.shape[0]
        nodes, edges = tokens[:n], self.edge_ffn(tokens[n:])
        if self.global_attention is not None:
            if self.global_execution == "sequential":
                # Frozen reference execution retained for matched performance audits.
                nodes = torch.cat([
                    self.global_attention(part[None], part.new_ones((1, part.shape[0])))[0]
                    for part in nodes.split(n_node.tolist()) if part.shape[0]
                ], dim=0)
            elif self.global_execution == "batched":
                if node_batches is None:
                    node_batches = NodeAttentionBatch.build(n_node, nodes)
                updated = torch.zeros_like(nodes)
                for group in node_batches:
                    updated = updated.index_copy(0, group.node_ids, group.apply(self.global_attention, nodes))
                nodes = updated
            else:
                raise ValueError("global_execution must be sequential or batched")
        nodes = self.node_ffn(nodes)
        edges = torch.where((weights[n:] > 0)[:, None], edges, torch.zeros_like(edges))
        return torch.cat((nodes, edges), dim=0)


class LocalTokenProcessor(nn.Module):
    """Encoded h is self slot zero; encoded e is one slot per directed image.

    FFNs and attention each own exactly one residual. No extra input MLP,
    rank smoothing, frequency mask, KNN replacement or reverse-edge synthesis.
    """
    def __init__(self, dim=128, hidden=512, blocks=4, heads=8, global_attention=False):
        super().__init__()
        if blocks <= 0 or hidden <= 0:
            raise ValueError("positive blocks and FFN width required")
        self.local_execution = "bucketed" if global_attention else "dense"
        self.local_min_bucket_width = 32
        self.signature = dict(version=1, dim=dim, hidden=hidden, blocks=blocks,
                              heads=heads, global_attention=global_attention,
                              activation="gelu", residual_scaling="learned_1_over_blocks",
                              linear_bias_init="zero")
        self.blocks = nn.ModuleList([TokenBlock(dim, hidden, heads, global_attention, 1.0 / blocks) for _ in range(blocks)])
        # AllScAIPBackbone.init_weights zeroes every Linear bias. Apply only
        # inside this new processor; ORB encoder/decoder/head initialization stays intact.
        for module in self.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_extra_state(self):
        return dict(self.signature)

    def set_extra_state(self, state):
        if state != self.signature:
            raise ValueError(f"processor checkpoint/config mismatch: {state} != {self.signature}")

    def forward(self, nodes, edges, senders, receivers, cutoff, n_node, unit_shifts):
        n, e = nodes.shape[0], edges.shape[0]
        if senders.shape != (e,) or receivers.shape != (e,) or unit_shifts.shape != (e, 3):
            raise ValueError("each directed edge must retain endpoints and its unit_shift")
        if int(n_node.sum()) != n or bool((n_node < 0).any()):
            raise ValueError("n_node does not describe this batch")
        graph = torch.repeat_interleave(torch.arange(n_node.numel(), device=nodes.device), n_node)
        source = TokenLayout.build(senders, n)
        destination = TokenLayout.build(receivers, n)
        if bool((graph[senders] != graph[receivers]).any()):
            raise ValueError("cross-structure edge is forbidden")
        # unit_shifts stays aligned to the canonical edge IDs; no pair-key mapping.
        c = cutoff.reshape(e).clamp(0, 1)
        weights = torch.cat((nodes.new_ones(n), c))
        tokens = torch.cat((nodes, edges), dim=0)
        node_batches = None
        if self.signature["global_attention"] and any(b.global_execution == "batched" for b in self.blocks):
            node_batches = NodeAttentionBatch.build(n_node, nodes)
        local_batches = None
        if self.local_execution == "bucketed":
            local_batches = [layout.attention_batches(weights, self.local_min_bucket_width) for layout in (source, destination)]
        elif self.local_execution != "dense":
            raise ValueError("local_execution must be dense or bucketed")
        for block in self.blocks:
            tokens = block(tokens, weights, source, destination, n_node, node_batches, local_batches)
        # Gate exposed edge outputs too; heads use only nodes in the ORB contract.
        return tokens[:n], tokens[n:] * c[:, None]
