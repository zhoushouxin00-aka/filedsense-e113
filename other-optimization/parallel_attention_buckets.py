"""Overlap a local-attention bucket without reordering the eager tensor calls."""

import ast
import atexit
from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
import inspect
import os
from textwrap import dedent

import torch


def _scheduled_forward(function, *, full_bucket=False, lease_outputs=False):
    lines, first = inspect.getsourcelines(function)
    tree = ast.parse(dedent("".join(lines)))
    definition, = tree.body
    if (not isinstance(definition, ast.FunctionDef) or definition.decorator_list
            or [arg.arg for arg in definition.args.args] != ["self", "nodes", "edges", "metadata", "manual"]):
        raise ValueError("Expected the frozen local-attention forward signature")
    body = definition.body
    if (len(body) != 6 or not isinstance(body[2], ast.For) or body[2].orelse
            or ast.unparse(body[2].target) != "(group, centers, ids, positions)"
            or ast.unparse(body[2].iter) != "entries" or len(body[2].body) != 6):
        raise ValueError("Expected the ordered frozen local-attention bucket loop")
    loop = body[2]
    if ([ast.unparse(statement.targets[0]) for statement in loop.body[:4] if isinstance(statement, ast.Assign)]
            != ["(b, width)", "packed", "tokens", "out"]
            or ast.unparse(loop.body[3].value) != "self.deltas(tokens, group.weights, manual)"
            or ast.unparse(loop.body[4]) != "nout.append(out[:, 0])"
            or ast.unparse(loop.body[5]) != "eout.append(out.flatten(0, 1).index_select(0, positions))"
            or not isinstance(body[5], ast.Return)):
        raise ValueError("Expected the frozen gather, attention and scatter ordering")
    if lease_outputs:
        node_scatter = "nd = edges.new_zeros((len(nodes), edges.shape[1])).index_copy(0, center_ids, torch.cat(nout))"
        edge_scatter = "ed = torch.zeros_like(edges).index_copy(0, edge_ids, torch.cat(eout))"
        if (ast.unparse(body[3]) != node_scatter or ast.unparse(body[4]) != edge_scatter
                or any(isinstance(node, ast.Name) and node.id in {"nout", "eout"} for node in ast.walk(body[5]))):
            raise ValueError("Cannot release the side outputs without the frozen last-consumer sites")
        release = ast.parse("schedule.release_outputs()").body[0]
        body.insert(5, ast.copy_location(release, body[4]))

    definition.args.args.append(ast.arg(arg="schedule"))
    loop.target = ast.Tuple(elts=[ast.Name("bucket_index", ast.Store()), loop.target], ctx=ast.Store())
    loop.iter = ast.Call(func=ast.Name("enumerate", ast.Load()), args=[loop.iter], keywords=[])
    output = ast.parse("schedule.outputs(bucket_index, nout[-1], eout[-1])").body[0]
    ast.copy_location(output, loop.body[-1])
    if full_bucket:
        context = ast.parse("with schedule.bucket(bucket_index):\n    pass").body[0]
        context.body = loop.body
        ast.copy_location(context, loop.body[0])
        loop.body = [context, output]
        prime = ast.parse("schedule.prime(nodes, edges, entries)").body[0]
        body.insert(2, ast.copy_location(prime, loop))
    else:
        context = ast.parse("with schedule.bucket(bucket_index, tokens, group.weights, positions):\n    pass").body[0]
        context.body = loop.body[3:]
        ast.copy_location(context, loop.body[3])
        loop.body = [*loop.body[:3], context, output]
    join = ast.parse("schedule.join()").body[0]
    after_loop = body.index(loop) + 1
    body.insert(after_loop, ast.copy_location(join, body[after_loop]))
    ast.increment_lineno(ast.fix_missing_locations(tree), first - 1)
    destination = {}
    exec(compile(tree, function.__code__.co_filename, "exec"), function.__globals__, destination)
    return destination[function.__name__]


class BucketStreams:
    def __init__(self, parent, side, parameters, *, lease_outputs=False):
        self.parent = parent
        self.side = side
        self.parameters = parameters
        self.pending = False
        self.lease_outputs = lease_outputs
        self.leased = None

    def bucket(self, index, tokens, weights, positions):
        if index != 0:
            return nullcontext()
        # Parent gathered and packed this bucket immediately before the fork.
        self.side.wait_stream(self.parent)
        self.pending = True
        for tensor in (tokens, weights, positions, *self.parameters):
            tensor.record_stream(self.side)
        return torch.cuda.stream(self.side)

    def outputs(self, index, nodes, edges):
        if index == 0:
            if self.lease_outputs:
                self.leased = (nodes, edges)
            else:
                nodes.record_stream(self.parent)
                edges.record_stream(self.parent)

    def join(self):
        if self.pending:
            self.parent.wait_stream(self.side)
            self.pending = False

    def release_outputs(self):
        if self.leased is None:
            return
        # The only parent reads of the side allocations are the two forward
        # cats. CatBackward uses shape/dtype metadata, not those values. Place
        # reuse on the owning side stream after the parent reads are queued.
        try:
            self.side.wait_stream(self.parent)
        except Exception:
            for tensor in self.leased:
                tensor.record_stream(self.parent)
            self.leased = None
            raise
        self.leased = None


class FullBucketStreams(BucketStreams):
    def __init__(self, parent, side, parameters, selected, *, lease_outputs=False):
        super().__init__(parent, side, parameters, lease_outputs=lease_outputs)
        self.selected = selected

    def prime(self, nodes, edges, entries):
        # All bucket inputs exist on the parent before the native loop starts.
        group, centers, ids, positions = entries[self.selected]
        inputs = (nodes, edges, group.weights, centers, ids, positions, *self.parameters)
        self.side.wait_stream(self.parent)
        self.pending = True
        for tensor in inputs:
            tensor.record_stream(self.side)

    def bucket(self, index):
        return torch.cuda.stream(self.side) if index == self.selected else nullcontext()

    def outputs(self, index, nodes, edges):
        if index == self.selected:
            super().outputs(0, nodes, edges)


def _balanced_bucket(entries, node_width, edge_width):
    # Compare center contraction, QKV/output projections, and score/value products.
    costs = []
    for group, *_ in entries:
        rows, width = group.weights.shape
        costs.append(rows * edge_width * (node_width + width * (4 * edge_width + 2 * width)))
    total = sum(costs)
    return min(range(len(costs)), key=lambda index: (abs(total - 2 * costs[index]), index))


def _strict_fp32():
    return (torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
            and torch.get_float32_matmul_precision() == "highest"
            and not torch.backends.cuda.matmul.allow_tf32
            and not torch.backends.cudnn.allow_tf32)


def _eligible(model, architecture="conservative"):
    return (model.get("architecture") == architecture
            and model.get("pet_local_sequence") == "SFR-DFR"
            and model.get("pet_block_recipe", "pet") == "pet"
            and model.get("pet_attention_layout") == "bucket32"
            and (architecture == "conservative" or model.get("pet_attention_kernel") == "sdpa"))


def install(trainer_module=None, *, architecture="conservative", full_bucket=None, lease_outputs=False, streams=None):
    """Enable partial routing by default, or opt into full 'first'/'balanced' routing."""
    from orb_models.forcefield.local_recipe_processor import LocalAttention
    if trainer_module is None:
        from orbv3_repro.training import trainer as trainer_module
    if architecture not in {"conservative", "direct"}:
        raise ValueError("Expected conservative or direct bucket scheduling")
    if full_bucket not in {None, "first", "balanced"}:
        raise ValueError("Expected None, first, or balanced full-bucket scheduling")
    manual_attention = architecture == "conservative"

    trainer = trainer_module.Trainer
    original_step = trainer._train_step
    original_forward = LocalAttention.forward
    if hasattr(original_forward, "__wrapped__"):
        raise ValueError("Install the bucket scheduling before local-attention profiling")
    run = _scheduled_forward(original_forward, full_bucket=full_bucket is not None, lease_outputs=lease_outputs)
    active = ContextVar("e113_parallel_attention_buckets", default=False)
    streams = {} if streams is None else streams
    count = {"calls": 0, "buckets": 0, "side_buckets": 0}
    if lease_outputs:
        count["leased_buckets"] = 0
    owner = os.getpid()

    @atexit.register
    def report_activation():
        if os.getpid() == owner:
            fields = " ".join(f"{key}={value}" for key, value in count.items())
            print(f"E113_PARALLEL_ATTENTION_BUCKETS rank={os.environ.get('RANK', '0')} {fields}", flush=True)

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        enabled = self._strict_fp32_first_step_checked and _eligible(self.config.get("model", {}), architecture)
        if (enabled and torch.are_deterministic_algorithms_enabled()
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG on both sides of deterministic validation")
        token = active.set(enabled)
        try:
            return original_step(self, *args, **kwargs)
        finally:
            active.reset(token)

    @wraps(original_forward)
    def forward(self, nodes, edges, metadata, manual):
        if (not active.get() or not self.training or manual is not manual_attention or self.recipe != "pet"
                or not nodes.is_cuda or edges.device != nodes.device
                or nodes.dtype != torch.float32 or edges.dtype != torch.float32
                or not _strict_fp32() or len(metadata[0]) < 2):
            return original_forward(self, nodes, edges, metadata, manual)
        entries = metadata[0]
        selected = _balanced_bucket(entries, nodes.shape[-1], edges.shape[-1]) if full_bucket == "balanced" else 0
        group, centers, ids, positions = entries[selected]
        device = nodes.device
        parameters = (*self.norm.parameters(), *self.attention.parameters())
        if full_bucket is not None:
            parameters += tuple(self.contraction.parameters())
            if any(t.device != device or t.dtype != torch.long for t in (centers, ids)):
                return original_forward(self, nodes, edges, metadata, manual)
        if (group.weights.dtype != torch.float32 or group.weights.device != device
                or positions.device != device or positions.dtype != torch.long
                or any(t.device != device or t.dtype != torch.float32 for t in parameters)
                or torch.cuda.is_current_stream_capturing()):
            return original_forward(self, nodes, edges, metadata, manual)

        parent = torch.cuda.current_stream(device)
        side = streams.get(device)
        if side is None:
            side = streams[device] = torch.cuda.Stream(device=device)
        schedule = (BucketStreams(parent, side, parameters, lease_outputs=lease_outputs) if full_bucket is None
                    else FullBucketStreams(parent, side, parameters, selected, lease_outputs=lease_outputs))
        try:
            result = run(self, nodes, edges, metadata, manual, schedule)
        finally:
            schedule.join()
            if lease_outputs:
                # On an exception, a partial parent consumer may already be
                # enqueued. Retain the outputs until that stream is ordered.
                schedule.release_outputs()
        count["calls"] += 1
        count["buckets"] += len(metadata[0])
        count["side_buckets"] += 1
        if lease_outputs:
            count["leased_buckets"] += 1
        if full_bucket is not None:
            key = f"selected_bucket_{selected}"
            count[key] = count.get(key, 0) + 1
        return result

    trainer._train_step = train_step
    LocalAttention.forward = forward
    return count
