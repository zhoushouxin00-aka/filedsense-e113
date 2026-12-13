"""Overlap a local-attention bucket without reordering the eager tensor calls."""

import ast
import atexit
from contextlib import nullcontext
from contextvars import ContextVar
from functools import partial, wraps
import inspect
import os
from textwrap import dedent

import torch


def _scheduled_forward(function, *, full_bucket=False, lease_outputs=False, pack_inputs=None,
                       route_outputs=False, scheduled=True, readout_edges=None, canonical_inputs=False,
                       joint_input_pack=False, input_adjoint=None, center_delta=None, nc_live_output=False):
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
    bindings = function.__globals__
    parent_statements = 3
    if nc_live_output:
        if not scheduled or readout_edges is None or full_bucket or route_outputs or center_delta is not None:
            raise ValueError("NC live output requires the partial canonical edge readout")
        from orb_models.forcefield.kernels.nc_live_output.ops import center_output, run_bucket

        projection, centers = ast.parse(
            "out = _e113_live_bucket(readout_plan[2], self, tokens, group.weights, manual, edges)\n"
            "nout.append(_e113_live_centers(out))"
        ).body
        loop.body[3:5] = [ast.copy_location(projection, loop.body[3]), ast.copy_location(centers, loop.body[4])]
        bindings = dict(bindings, _e113_live_bucket=run_bucket, _e113_live_centers=center_output)
    if pack_inputs is not None or canonical_inputs or input_adjoint is not None:
        reference_pack = ("edges.new_zeros((group.weights.numel(), edges.shape[1]))"
                          ".index_copy(0, positions, edges.index_select(0, ids)).reshape(b, width, edges.shape[1])")
        reference_tokens = "torch.cat((self.contraction(nodes.index_select(0, centers))[:, None], packed[:, 1:]), 1)"
        if (ast.unparse(loop.body[1].value) != reference_pack
                or ast.unparse(loop.body[2].value) != reference_tokens):
            raise ValueError("Expected the frozen attention token construction")
    if canonical_inputs:
        if full_bucket or pack_inputs is not None:
            raise ValueError("Canonical inputs require parent-stream native packing")
        definition.args.args.append(ast.arg(arg="gathered"))
        for statement, reference, parts in (
            (loop.body[1], "edges.index_select(0, ids)", "gathered[1]"),
            (loop.body[2], "nodes.index_select(0, centers)", "gathered[0]"),
        ):
            rewritten = ast.unparse(statement).replace(
                reference, f"({parts}[bucket_index] if {parts} is not None else {reference})",
            )
            loop.body[loop.body.index(statement)] = ast.copy_location(ast.parse(rewritten).body[0], statement)
    if pack_inputs is not None:
        if nc_live_output and os.getenv("E113_NC_TRY_RMS_NORM_COLUMNS") == "1":
            from orb_models.forcefield.kernels.rms_norm_columns.nc_fused_b1 import fast_linear_module

            statement = ast.parse("projected = _e113_fast_mod(self.contraction, nodes.index_select(0, centers))").body[0]
            bindings = dict(bindings, _e113_fast_mod=fast_linear_module)
        else:
            statement = ast.parse("projected = self.contraction(nodes.index_select(0, centers))").body[0]
        pack = "_e113_bucket_pack(projected, edges, ids, positions, width)"
        if joint_input_pack:
            pack = f"joint_input.pack(projected, bucket_index) if joint_input is not None else {pack}"
        replacement = ast.parse(f"tokens = {pack}").body[0]
        loop.body[1:3] = [ast.copy_location(statement, loop.body[1]),
                          ast.copy_location(replacement, loop.body[2])]
        bindings = dict(bindings, _e113_bucket_pack=pack_inputs)
    if input_adjoint is not None:
        if full_bucket or pack_inputs is not None or canonical_inputs or joint_input_pack or route_outputs:
            raise ValueError("The input adjoint requires the original parent-stream pack")
        definition.args.args.append(ast.arg(arg="input_plans"))
        if os.getenv("E113_TRY_C_FAST_BUCKET_PACK") == "1":
            fast_pack, = ast.parse(
                "tokens = _e113_c_bucket_input_adjoint(self.contraction(nodes.index_select(0, centers)), "
                "edges.index_select(0, ids), None, positions, input_plans[bucket_index])"
            ).body
            loop.body[1:3] = [ast.copy_location(fast_pack, loop.body[1])]
            parent_statements = 2
        else:
            # Python evaluates the new_zeros receiver before the compact gather.
            # Bind the compact input for the alternate adjoint without moving its launch.
            assignment = ast.unparse(loop.body[1]).replace(
                "edges.index_select(0, ids)", "(compact := edges.index_select(0, ids))")
            padding = ast.parse(assignment).body[0]
            finish, release = ast.parse(
                "tokens = _e113_c_bucket_input_adjoint(self.contraction(nodes.index_select(0, centers)), "
                "compact, packed, positions, input_plans[bucket_index])\ndel compact"
            ).body
            loop.body[1:3] = [ast.copy_location(padding, loop.body[1]),
                              ast.copy_location(finish, loop.body[2]),
                              ast.copy_location(release, loop.body[2])]
            parent_statements = 4
        bindings = dict(bindings, _e113_c_bucket_input_adjoint=input_adjoint)
    if route_outputs:
        route = ast.parse("if isinstance(out, tuple):\n    nout.append(out[0])\n    eout.append(out[1])").body[0]
        route.orelse = loop.body[4:]
        loop.body[4:] = [ast.copy_location(route, route.orelse[0])]
    if (scheduled and lease_outputs) or readout_edges is not None:
        node_scatter = "nd = edges.new_zeros((len(nodes), edges.shape[1])).index_copy(0, center_ids, torch.cat(nout))"
        edge_scatter = "ed = torch.zeros_like(edges).index_copy(0, edge_ids, torch.cat(eout))"
        if (ast.unparse(body[3]) != node_scatter or ast.unparse(body[4]) != edge_scatter
                or any(isinstance(node, ast.Name) and node.id in {"nout", "eout"} for node in ast.walk(body[5]))):
            raise ValueError("Cannot release the side outputs without the frozen last-consumer sites")
        if scheduled and lease_outputs:
            release = ast.parse("schedule.release_outputs()").body[0]
            body.insert(5, ast.copy_location(release, body[4]))

    if readout_edges is not None:
        if route_outputs or ast.unparse(body[-1]) != "return (nodes + self.scale * self.expansion(nd), edges + self.scale * ed)":
            raise ValueError("Canonical edge readout requires the frozen dense output path")
        bindings = dict(bindings, _e113_edge_readout=readout_edges)
        loop.body[-1] = ast.copy_location(ast.parse("eout.append(out)").body[0], loop.body[-1])
        residual = "(joint_input.residual if joint_input is not None else edges)" if joint_input_pack else "edges"
        edge_update = ast.parse(f"ed = _e113_edge_readout({residual}, self.scale, eout, readout_plan)").body[0]
        body[4] = ast.copy_location(edge_update, body[4])
        body[-1].value.elts[1] = ast.copy_location(ast.Name("ed", ast.Load()), body[-1].value.elts[1])
        if nc_live_output and os.getenv("E113_NC_TRY_RMS_NORM_COLUMNS") == "1" and "_e113_fast_mod" in bindings:
            node_upd = ast.parse("nodes + self.scale * _e113_fast_mod(self.expansion, nd)").body[0].value
            body[-1].value.elts[0] = ast.copy_location(node_upd, body[-1].value.elts[0])
        definition.args.args.append(ast.arg(arg="readout_plan"))
        if joint_input_pack:
            definition.args.args.append(ast.arg(arg="joint_input"))
    if center_delta is not None:
        expected_return = "return (nodes + self.scale * self.expansion(nd), edges + self.scale * ed)"
        if ast.unparse(body[-1]) != expected_return or ast.unparse(body[4]) != (
                "ed = torch.zeros_like(edges).index_copy(0, edge_ids, torch.cat(eout))"):
            raise ValueError("Terminal attention requires the frozen dense output path")
        loop.body[parent_statements:] = ast.parse(
            "out = _e113_center_delta(self, tokens, group.weights, verified_node_only=True)\n"
            "nout.append(out)"
        ).body
        body.pop(4)
        body[-1].value.elts[1] = ast.Name("edges", ast.Load())
        bindings = dict(bindings, _e113_center_delta=center_delta)
    if scheduled or canonical_inputs or input_adjoint is not None:
        loop.target = ast.Tuple(elts=[ast.Name("bucket_index", ast.Store()), loop.target], ctx=ast.Store())
        loop.iter = ast.Call(func=ast.Name("enumerate", ast.Load()), args=[loop.iter], keywords=[])
    if not scheduled:
        ast.increment_lineno(ast.fix_missing_locations(tree), first - 1)
        destination = {}
        exec(compile(tree, function.__code__.co_filename, "exec"), bindings, destination)
        return destination[function.__name__]

    definition.args.args.append(ast.arg(arg="schedule"))
    edge_output = "eout[-1]" if center_delta is None else "None"
    output = ast.parse(f"schedule.outputs(bucket_index, nout[-1], {edge_output})").body[0]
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
        context.body = loop.body[parent_statements:]
        ast.copy_location(context, loop.body[parent_statements])
        loop.body = [*loop.body[:parent_statements], context, output]
    join = ast.parse("schedule.join()").body[0]
    after_loop = body.index(loop) + 1
    body.insert(after_loop, ast.copy_location(join, body[after_loop]))
    ast.increment_lineno(ast.fix_missing_locations(tree), first - 1)
    destination = {}
    exec(compile(tree, function.__code__.co_filename, "exec"), bindings, destination)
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
                self.leased = (nodes, edges) if edges is not None else (nodes,)
            else:
                nodes.record_stream(self.parent)
                if edges is not None:
                    edges.record_stream(self.parent)

    def join(self):
        if self.pending:
            self.parent.wait_stream(self.side)
            self.pending = False

    def release_outputs(self):
        if self.leased is None:
            return
        # The parent consumes these allocations during node concatenation and
        # edge assembly. Queue reuse after both reads have been issued.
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


def _edge_layout(metadata):
    return tuple((*group.weights.shape, ids, positions) for group, _, ids, positions in metadata[0])


def _configure_edge_readout(active, count, attention_kernel, *, nc_live_output=False):
    from orb_models.forcefield.kernels.attention_edge_readout_op import attention_edge_readout, prepare_edge_readout
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor

    current = ContextVar("e113_attention_edge_readout_layout", default=None)
    original_forward = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata
    if nc_live_output:
        from orb_models.forcefield.kernels.nc_live_output.ops import (
            CompactOutput, merge_live_outputs, prepare_live_output,
        )

        count.update(nc_live_output_plans=0, nc_live_output_hits=0, nc_live_output_fallbacks=0)

    @wraps(original_forward)
    def processor_forward(self, nodes, *args, **kwargs):
        enabled = (active.get() and type(self) is LocalRecipeProcessor and self.training and nodes.is_cuda
                   and self.sequence == "SFR-DFR" and self.recipe == "pet" and self.attention_layout == "bucket32"
                   and self.attention_kernel == attention_kernel and _strict_fp32()
                   and not torch.cuda.is_current_stream_capturing())
        token = current.set({} if enabled else None)
        try:
            return original_forward(self, nodes, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        result = original_metadata(self, endpoint, n, weights)
        plans = current.get()
        if plans is not None:
            buckets = _edge_layout(result)
            plan = prepare_edge_readout(endpoint.numel(), buckets, verified=True)
            if plan is not None:
                if nc_live_output:
                    live = prepare_live_output(result, plan)
                    plans[id(result)] = result, plan, live
                    count["nc_live_output_plans"] += int(live is not None)
                else:
                    plans[id(result)] = result, plan
                count["edge_readout_plans"] += 1
        return result

    def lookup(metadata, edges):
        plans = current.get()
        saved = None if plans is None else plans.get(id(metadata))
        if saved is not None and saved[0] is metadata and edges.is_contiguous():
            if nc_live_output:
                return _edge_layout(metadata), saved[1], saved[2]
            return _edge_layout(metadata), saved[1]
        return None

    def merge(edges, scale, outputs, readout_plan):
        if nc_live_output:
            buckets, plan, live = readout_plan
            result = merge_live_outputs(edges, scale, outputs, buckets, plan)
            if live is not None:
                key = "nc_live_output_hits" if type(outputs[live.index]) is CompactOutput else "nc_live_output_fallbacks"
                count[key] += 1
        else:
            buckets, plan = readout_plan
            result = attention_edge_readout(edges, scale, outputs, buckets, plan=plan)
        field = "edge_readout_calls" if type(result.grad_fn).__name__ == "_EdgeReadoutBackward" else "edge_readout_fallbacks"
        count[field] += 1
        return result

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    return lookup, merge


def _configure_canonical_inputs(active, count):
    from orb_models.forcefield.local_recipe_processor import LocalAttention, LocalRecipeProcessor
    from orb_models.forcefield.kernels.canonical_attention_inputs.ops import gathered_inputs, prepare

    current = ContextVar("e113_canonical_attention_inputs", default=None)
    original_processor = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata

    @wraps(original_processor)
    def processor_forward(self, *args, **kwargs):
        eligible = (active.get() and type(self) is LocalRecipeProcessor and self.training
                    and self.recipe == "pet" and self.attention_layout == "bucket32"
                    and self.attention_kernel == "math" and self.sequence == "SFR-DFR"
                    and self.num_gnn_blocks == 16 and self.edge_width == 256)
        first = self.macros[0][0] if eligible else None
        token = current.set((first, {}) if type(first) is LocalAttention else None)
        try:
            return original_processor(self, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        result = original_metadata(self, endpoint, n, weights)
        scope = current.get()
        if scope is not None:
            part = prepare(result, verified=True)
            if any(plan is not None for plan in part):
                scope[1][id(result)] = result, part
                count["canonical_input_plans"] += 1
        return result

    def lookup(layer, nodes, edges, metadata):
        scope = current.get()
        saved = None if scope is None else scope[1].get(id(metadata))
        if saved is None or saved[0] is not metadata:
            count["canonical_input_fallbacks"] += 1
            return None
        # Initial edges also feed later geometry reinjections. Keep that
        # tensor's original fan-in and accumulation order in the first block.
        first = layer is scope[0]
        parts = gathered_inputs(nodes, edges, metadata, saved[1], include_edges=not first)
        count["canonical_input_first_edge_native"] += int(first)
        count["canonical_input_node_calls"] += int(parts[0] is not None)
        count["canonical_input_edge_calls"] += int(parts[1] is not None)
        if all(part is None for part in parts):
            count["canonical_input_fallbacks"] += 1
            return None
        return parts

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    return lookup


def _configure_c_input_adjoint(active, count):
    from orb_models.forcefield.kernels.bucket_input_adjoint.ops import _native_center_is_view, finish_bucket_inputs
    from orb_models.forcefield.kernels.joint_bucket_readout.ops import prepare_readout
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor

    _native_center_is_view()
    current = ContextVar("e113_c_attention_input_adjoint", default=None)
    original_forward = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata

    @wraps(original_forward)
    def processor_forward(self, nodes, *args, **kwargs):
        enabled = (active.get() and type(self) is LocalRecipeProcessor and self.training and nodes.is_cuda
                   and self.sequence == "SFR-DFR" and self.recipe == "pet" and self.attention_layout == "bucket32"
                   and self.attention_kernel == "math" and self.edge_width == 256 and _strict_fp32()
                   and not torch.cuda.is_current_stream_capturing())
        token = current.set({} if enabled else None)
        try:
            return original_forward(self, nodes, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        result = original_metadata(self, endpoint, n, weights)
        scope = current.get()
        if scope is not None:
            plans = tuple(prepare_readout(*group.weights.shape, positions, verified=True)
                          for group, _, _, positions in result[0])
            prepared = sum(plan is not None for plan in plans)
            scope[id(result)] = result, plans
            count["c_input_adjoint_plans"] += prepared
        return result

    def lookup(metadata):
        scope = current.get()
        saved = None if scope is None else scope.get(id(metadata))
        if saved is None or saved[0] is not metadata or all(plan is None for plan in saved[1]):
            count["c_input_adjoint_layout_fallbacks"] += 1
            return None
        return saved[1]

    def finish(center, compact, padded, positions, plan):
        result = finish_bucket_inputs(center, compact, padded, positions, plan=plan)
        field = ("c_input_adjoint_calls" if type(result.grad_fn).__name__ == "_BucketInputAdjointBackward"
                 else "c_input_adjoint_bucket_fallbacks")
        count[field] += 1
        return result

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    return lookup, finish


def install(trainer_module=None, *, architecture="conservative", full_bucket=None, lease_outputs=False,
            streams=None, pack_inputs=None, route_outputs=False, edge_readout=False, canonical_inputs=False,
            joint_input_pack=False, c_input_adjoint=False, final_center=False, wide_final_center=False,
            compact_final_output=False, nc_live_output=False):
    """Enable partial routing by default, or opt into full 'first'/'balanced' routing."""
    from orb_models.forcefield.local_recipe_processor import LocalAttention

    audit_routes = None
    if os.getenv("E113_SHAPE_ROUTE_DIR"):
        from orb_models.forcefield.kernels import shape_routes as audit_routes
    if trainer_module is None:
        from orbv3_repro.training import trainer as trainer_module
    if architecture not in {"conservative", "direct"}:
        raise ValueError("Expected conservative or direct bucket scheduling")
    if full_bucket not in {None, "first", "balanced"}:
        raise ValueError("Expected None, first, or balanced full-bucket scheduling")
    if edge_readout and route_outputs:
        raise ValueError("Canonical edge readout requires dense bucket outputs")
    if nc_live_output and (architecture != "direct" or full_bucket is not None or not edge_readout or route_outputs):
        raise ValueError("NC live output requires direct partial buckets and canonical edge readout")
    if canonical_inputs and (architecture != "conservative" or full_bucket is not None or pack_inputs is not None):
        raise ValueError("Canonical inputs require conservative partial buckets with native packing")
    if joint_input_pack and (architecture != "direct" or full_bucket is not None or pack_inputs is None
                             or not edge_readout):
        raise ValueError("Joint input pack requires the NC schedule with fused input and output packing")
    if c_input_adjoint and (architecture != "conservative" or full_bucket is not None or pack_inputs is not None
                            or canonical_inputs or route_outputs or joint_input_pack):
        raise ValueError("The C input adjoint requires conservative partial buckets and native input packing")
    if final_center and (full_bucket is not None or route_outputs
                         or (architecture == "direct" and pack_inputs is None)
                         or (architecture == "conservative" and (pack_inputs is not None or wide_final_center))):
        raise ValueError("Terminal center attention requires the matching partial bucket schedule")
    if compact_final_output and (not final_center or architecture != "conservative"):
        raise ValueError("Compact terminal output requires conservative terminal center attention")
    manual_attention = architecture == "conservative"

    trainer = trainer_module.Trainer
    original_step = trainer._train_step
    original_forward = LocalAttention.forward
    if hasattr(original_forward, "__wrapped__"):
        raise ValueError("Install the bucket scheduling before local-attention profiling")
    run = _scheduled_forward(original_forward, full_bucket=full_bucket is not None,
                             lease_outputs=lease_outputs, pack_inputs=pack_inputs, route_outputs=route_outputs)
    serial = (_scheduled_forward(original_forward, pack_inputs=pack_inputs, route_outputs=route_outputs, scheduled=False)
              if pack_inputs is not None or route_outputs else original_forward)
    fallback = serial if route_outputs else original_forward
    active = ContextVar("e113_parallel_attention_buckets", default=False)
    inactive_reason = ContextVar("e113_parallel_attention_inactive_reason", default="outside_train_step")
    cold = None
    trial = os.getenv("E113_BUCKET_COLD_DISPATCH_TRIAL")
    if trial:
        from cold_bucket_scope import configure

        ordinary_partial = (full_bucket is None and not lease_outputs and not route_outputs and not canonical_inputs
                            and not wide_final_center and not compact_final_output
                            and (not nc_live_output or os.getenv("E113_NC_TRY_LIVE_OUTPUT_ALL") == "1"))
        direct_graph = (trial == "nc" and architecture == "direct" and pack_inputs is not None
                        and edge_readout and joint_input_pack and final_center and not c_input_adjoint)
        conservative_graph = (trial == "c" and architecture == "conservative" and pack_inputs is None
                              and c_input_adjoint and not joint_input_pack)
        cold = configure(trainer_module, active, trial,
                         exact_graph=ordinary_partial and (direct_graph or conservative_graph))
    streams = {} if streams is None else streams
    count = {"calls": 0, "buckets": 0, "side_buckets": 0}
    if lease_outputs:
        count["leased_buckets"] = 0
    if final_center:
        from orb_models.forcefield.kernels.final_edge_tail.install import center_eligible

        if manual_attention:
            from orb_models.forcefield.kernels.final_c_center_attention.ops import center_deltas

            count["terminal_c_rectangular_buckets"] = 0
            if compact_final_output:
                count["terminal_c_compact_output_buckets"] = 0
            center_delta = partial(center_deltas, activity=count, compact_output=compact_final_output)
        else:
            from orb_models.forcefield.kernels.final_center_attention.ops import center_deltas

            center_delta = center_deltas
            if os.getenv("E113_NC_TRY_FINAL_CENTER_1Q_ALL") == "1":
                center_delta = partial(center_deltas, center_1q_all_widths=True)
            elif os.getenv("E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS") == "1":
                center_delta = partial(center_deltas, exact_all_widths=True)
            elif wide_final_center:
                count["terminal_center_wide_buckets"] = 0
                center_delta = partial(center_deltas, wide=True, activity=count)
        count["terminal_center_calls"] = 0
        run_center = _scheduled_forward(original_forward, lease_outputs=lease_outputs, pack_inputs=pack_inputs,
                                        center_delta=center_delta)
        serial_center = _scheduled_forward(original_forward, pack_inputs=pack_inputs, scheduled=False,
                                           center_delta=center_delta)
    lookup_joint, joint_counts = None, {}
    if joint_input_pack:
        from orb_models.forcefield.kernels.joint_bucket_input.hook import configure_joint_bucket_inputs

        retain_center_view = os.getenv("E113_NC_TRY_JOINT_CENTER_VIEW") == "1"
        lookup_joint, joint_counts = configure_joint_bucket_inputs(active, retain_center_view=retain_center_view)
    lookup_readout = None
    if edge_readout:
        count.update(edge_readout_plans=0, edge_readout_calls=0, edge_readout_fallbacks=0)
        attention_kernel = "math" if manual_attention else "sdpa"
        lookup_readout, merge = _configure_edge_readout(active, count, attention_kernel, nc_live_output=nc_live_output)
        run_readout = _scheduled_forward(original_forward, full_bucket=full_bucket is not None,
                                         lease_outputs=lease_outputs, pack_inputs=pack_inputs, readout_edges=merge,
                                         joint_input_pack=joint_input_pack, nc_live_output=nc_live_output)
        serial_readout = _scheduled_forward(original_forward, pack_inputs=pack_inputs, scheduled=False,
                                            readout_edges=merge)
    lookup_canonical = None
    if canonical_inputs:
        count.update(canonical_input_plans=0, canonical_input_node_calls=0, canonical_input_edge_calls=0,
                     canonical_input_first_edge_native=0, canonical_input_fallbacks=0)
        lookup_canonical = _configure_canonical_inputs(active, count)
        run_canonical = _scheduled_forward(original_forward, lease_outputs=lease_outputs,
                                           route_outputs=route_outputs, canonical_inputs=True)
        if edge_readout:
            run_combined = _scheduled_forward(original_forward, lease_outputs=lease_outputs,
                                              readout_edges=merge, canonical_inputs=True)
    lookup_c_input = None
    if c_input_adjoint:
        count.update(c_input_adjoint_plans=0, c_input_adjoint_calls=0,
                     c_input_adjoint_layout_fallbacks=0, c_input_adjoint_bucket_fallbacks=0)
        lookup_c_input, finish_input = _configure_c_input_adjoint(active, count)
        run_c_input = _scheduled_forward(original_forward, lease_outputs=lease_outputs, input_adjoint=finish_input)
        serial_c_input = _scheduled_forward(original_forward, scheduled=False, input_adjoint=finish_input)
        if final_center:
            run_c_center = _scheduled_forward(original_forward, lease_outputs=lease_outputs,
                                             input_adjoint=finish_input, center_delta=center_delta)
            serial_c_center = _scheduled_forward(original_forward, scheduled=False,
                                                input_adjoint=finish_input, center_delta=center_delta)
        if edge_readout:
            run_c_readout = _scheduled_forward(original_forward, lease_outputs=lease_outputs, readout_edges=merge,
                                               input_adjoint=finish_input)
            serial_c_readout = _scheduled_forward(original_forward, scheduled=False, readout_edges=merge,
                                                  input_adjoint=finish_input)
    owner = os.getpid()

    @atexit.register
    def report_activation():
        if os.getpid() == owner:
            counters = {**count, **{f"joint_input_{key}": value for key, value in joint_counts.items()}}
            fields = " ".join(f"{key}={value}" for key, value in counters.items())
            print(f"E113_PARALLEL_ATTENTION_BUCKETS rank={os.environ.get('RANK', '0')} {fields}", flush=True)

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        first_step_checked = self._strict_fp32_first_step_checked
        eligible = (first_step_checked or cold is not None) and _eligible(self.config.get("model", {}), architecture)
        enabled = first_step_checked and eligible
        cold_enabled = not first_step_checked and eligible
        if ((enabled or cold_enabled) and torch.are_deterministic_algorithms_enabled()
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG on both sides of deterministic validation")
        token = active.set(enabled)
        inactive_token = None
        if not enabled and audit_routes is not None:
            inactive_token = inactive_reason.set(
                "model_configuration" if first_step_checked else "strict_fp32_startup_pending",
            )
        try:
            if cold_enabled:
                return cold.run(self, original_step, args, kwargs)
            return original_step(self, *args, **kwargs)
        finally:
            if inactive_token is not None:
                inactive_reason.reset(inactive_token)
            active.reset(token)

    def dispatch_fallback(self, nodes, edges, metadata, manual, reason, trigger_bucket=None):
        observing = audit_routes is not None and audit_routes.enabled()
        site = audit_routes.capture_site() if observing else None
        result = fallback(self, nodes, edges, metadata, manual)
        if observing:
            # This is the outer packing/readout dispatch. Deltas can still
            # select a separately observed attention kernel inside this path.
            route, path = ("delegated", "serial_routed") if route_outputs else ("native", "original_forward")
            for index, (group, centers, ids, positions) in enumerate(metadata[0]):
                audit_routes.record("parallel_attention_buckets", "F", route, reason,
                                    (nodes, edges, group.weights, centers, ids, positions),
                                    context=(index, architecture, path, trigger_bucket), site=site)
        return result

    @wraps(original_forward)
    def forward(self, nodes, edges, metadata, manual):
        if not active.get():
            return dispatch_fallback(self, nodes, edges, metadata, manual, inactive_reason.get())
        if not self.training:
            return dispatch_fallback(self, nodes, edges, metadata, manual, "module_not_training")
        if manual is not manual_attention or self.recipe != "pet":
            return dispatch_fallback(self, nodes, edges, metadata, manual, "attention_configuration")
        if not nodes.is_cuda or edges.device != nodes.device:
            return dispatch_fallback(self, nodes, edges, metadata, manual, "tensor_device")
        if nodes.dtype != torch.float32 or edges.dtype != torch.float32:
            return dispatch_fallback(self, nodes, edges, metadata, manual, "tensor_dtype")
        if not _strict_fp32():
            return dispatch_fallback(self, nodes, edges, metadata, manual, "runtime_fp32")
        center_only = final_center and center_eligible(self, nodes, edges)
        readout_plan = None if center_only or lookup_readout is None else lookup_readout(metadata, edges)
        input_plans = None if lookup_c_input is None else lookup_c_input(metadata)
        if len(metadata[0]) < 2:
            if center_only:
                count["terminal_center_calls"] += 1
                if input_plans is not None:
                    return serial_c_center(self, nodes, edges, metadata, manual, input_plans)
                return serial_center(self, nodes, edges, metadata, manual)
            if input_plans is not None:
                if readout_plan is not None:
                    return serial_c_readout(self, nodes, edges, metadata, manual, input_plans, readout_plan)
                return serial_c_input(self, nodes, edges, metadata, manual, input_plans)
            if readout_plan is not None:
                return serial_readout(self, nodes, edges, metadata, manual, readout_plan)
            return serial(self, nodes, edges, metadata, manual)
        entries = metadata[0]
        selected = _balanced_bucket(entries, nodes.shape[-1], edges.shape[-1]) if full_bucket == "balanced" else 0
        group, centers, ids, positions = entries[selected]
        device = nodes.device
        parameters = (*self.norm.parameters(), *self.attention.parameters())
        if full_bucket is not None:
            parameters += tuple(self.contraction.parameters())
            if any(t.device != device or t.dtype != torch.long for t in (centers, ids)):
                return dispatch_fallback(self, nodes, edges, metadata, manual, "bucket_index_layout", selected)
        if group.weights.dtype != torch.float32 or group.weights.device != device:
            return dispatch_fallback(self, nodes, edges, metadata, manual, "bucket_weight_layout", selected)
        if positions.device != device or positions.dtype != torch.long:
            return dispatch_fallback(self, nodes, edges, metadata, manual, "bucket_position_layout", selected)
        if any(t.device != device or t.dtype != torch.float32 for t in parameters):
            return dispatch_fallback(self, nodes, edges, metadata, manual, "parameter_layout", selected)
        if torch.cuda.is_current_stream_capturing():
            return dispatch_fallback(self, nodes, edges, metadata, manual, "cuda_graph_capture", selected)

        parent = torch.cuda.current_stream(device)
        side = streams.get(device)
        if side is None:
            side = streams[device] = torch.cuda.Stream(device=device)
        schedule = (BucketStreams(parent, side, parameters, lease_outputs=lease_outputs) if full_bucket is None
                    else FullBucketStreams(parent, side, parameters, selected, lease_outputs=lease_outputs))
        try:
            gathered = None if lookup_canonical is None else lookup_canonical(self, nodes, edges, metadata)
            if center_only:
                if input_plans is not None:
                    result = run_c_center(self, nodes, edges, metadata, manual, input_plans, schedule)
                else:
                    result = run_center(self, nodes, edges, metadata, manual, schedule)
                count["terminal_center_calls"] += 1
            elif input_plans is not None:
                if readout_plan is None:
                    result = run_c_input(self, nodes, edges, metadata, manual, input_plans, schedule)
                else:
                    result = run_c_readout(self, nodes, edges, metadata, manual, input_plans, readout_plan, schedule)
            elif gathered is None:
                if readout_plan is None:
                    result = run(self, nodes, edges, metadata, manual, schedule)
                elif lookup_joint is not None:
                    linked = lookup_joint(self, edges, metadata)
                    result = run_readout(self, nodes, edges, metadata, manual, readout_plan, linked, schedule)
                else:
                    result = run_readout(self, nodes, edges, metadata, manual, readout_plan, schedule)
            elif readout_plan is None:
                result = run_canonical(self, nodes, edges, metadata, manual, gathered, schedule)
            else:
                result = run_combined(self, nodes, edges, metadata, manual, gathered, readout_plan, schedule)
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
