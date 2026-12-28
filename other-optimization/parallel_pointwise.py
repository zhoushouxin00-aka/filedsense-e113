"""Overlap the independent C node and edge FFN branches on CUDA."""

import ast
from functools import wraps
import inspect
from textwrap import dedent

import torch


def _split_native(function):
    source, first = inspect.getsourcelines(function)
    tree = ast.parse(dedent(''.join(source)))
    definition, = tree.body
    statement, = definition.body
    if not isinstance(statement, ast.Return) or not isinstance(statement.value, ast.Tuple):
        raise RuntimeError('Expected the two independent frozen FFN return values')
    nodes, edges = statement.value.elts
    for expr, tensor in ((nodes, 'nodes'), (edges, 'edges')):
        names = {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)}
        if names != {'self', tensor}:
            raise RuntimeError('A frozen FFN branch uses both inputs')

    scope = {}
    for expr, name, argument in ((nodes, 'node_ffn', 'nodes'), (edges, 'edge_ffn', 'edges')):
        branch = ast.parse(f'def {name}(self, {argument}):\n    return None\n')
        branch.body[0].body[0].value = expr
        ast.fix_missing_locations(branch)
        ast.increment_lineno(branch, first - 1)
        exec(compile(branch, function.__code__.co_filename, 'exec'), function.__globals__, scope)
    return scope['node_ffn'], scope['edge_ffn']


def install(*, streams=None, edge_override=None, node_override=None, pair_override=None, single_stream=False):
    from orb_models.forcefield.local_recipe_processor import PointwiseFFN

    original = inspect.unwrap(PointwiseFFN.forward)
    node_ffn, edge_ffn = _split_native(original)
    streams = {} if streams is None else streams

    def _unit_node_ffn(self, nodes):
        return nodes + self.node(self.node_norm(nodes))

    def _unit_edge_ffn(self, edges):
        return edges + self.edge(self.edge_norm(edges))

    @wraps(original)
    def forward(self, nodes, edges):
        if (not self.training or not nodes.is_cuda or edges.device != nodes.device
                or nodes.dtype != torch.float32 or edges.dtype != torch.float32
                or not torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')):
            return original(self, nodes, edges)
        unit_node = not isinstance(self.node_scale, torch.nn.Parameter) and not self.node_scale.requires_grad
        unit_edge = not isinstance(self.edge_scale, torch.nn.Parameter) and not self.edge_scale.requires_grad
        if pair_override is not None and unit_node and unit_edge:
            paired = pair_override(self, nodes, edges)
            if paired is not None:
                return paired
        n_fn = _unit_node_ffn if unit_node else node_ffn
        e_fn = _unit_edge_ffn if unit_edge else edge_ffn
        if single_stream:
            node_result = (
                n_fn(self, nodes)
                if (node_override is None or not unit_node)
                else node_override(n_fn, self, nodes)
            )
            edge_result = (
                e_fn(self, edges)
                if (edge_override is None or not unit_edge)
                else edge_override(e_fn, self, edges)
            )
            return node_result, edge_result
        device = nodes.device
        node_stream = streams.get(device)
        if node_stream is None:
            node_stream = streams[device] = torch.cuda.Stream(device=device)
        main = torch.cuda.current_stream(device)
        node_stream.wait_stream(main)
        nodes.record_stream(node_stream)
        for param in (*self.node_norm.parameters(), *self.node.parameters()):
            param.record_stream(node_stream)
        with torch.cuda.stream(node_stream):
            node_result = (
                n_fn(self, nodes)
                if (node_override is None or not unit_node)
                else node_override(n_fn, self, nodes)
            )
        edge_result = (
            e_fn(self, edges)
            if (edge_override is None or not unit_edge)
            else edge_override(e_fn, self, edges)
        )
        main.wait_stream(node_stream)
        # Subsequent native blocks consume this allocation on their usual stream.
        node_result.record_stream(main)
        return node_result, edge_result

    PointwiseFFN.forward = forward
