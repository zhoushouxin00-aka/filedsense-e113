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


def install(*, streams=None, edge_override=None):
    from orb_models.forcefield.local_recipe_processor import PointwiseFFN

    original = inspect.unwrap(PointwiseFFN.forward)
    node_ffn, edge_ffn = _split_native(original)
    streams = {} if streams is None else streams

    @wraps(original)
    def forward(self, nodes, edges):
        if (not self.training or not nodes.is_cuda or edges.device != nodes.device
                or nodes.dtype != torch.float32 or edges.dtype != torch.float32
                or not torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')):
            return original(self, nodes, edges)
        device = nodes.device
        node_stream = streams.get(device)
        if node_stream is None:
            node_stream = streams[device] = torch.cuda.Stream(device=device)
        main = torch.cuda.current_stream(device)
        node_stream.wait_stream(main)
        with torch.cuda.stream(node_stream):
            node_result = node_ffn(self, nodes)
        edge_result = edge_ffn(self, edges) if edge_override is None else edge_override(edge_ffn, self, edges)
        main.wait_stream(node_stream)
        # Subsequent native blocks consume this allocation on their usual stream.
        node_result.record_stream(main)
        return node_result, edge_result

    PointwiseFFN.forward = forward
