"""Prune the unread edge-only tail inside the frozen E113 supervised loss."""

import __future__
import ast
import atexit
from collections import Counter
from contextvars import ContextVar
import dis
from functools import wraps
import inspect
import os

import torch
from torch import nn

from ..integration import _add_operator_sites, _reverse_mask_branch, _tree
from ..shape_routes import enabled, operator_site, record


_ROUTE = "_e113_supervised_final_edge_tail"
_CENTER = ContextVar("e113_supervised_final_center", default=None)


def _compile(function, tree, first):
    ast.increment_lineno(ast.fix_missing_locations(tree), first - 1)
    scope = {}
    flags = function.__code__.co_flags & __future__.annotations.compiler_flag
    exec(compile(tree, function.__code__.co_filename, "exec", flags, dont_inherit=True), function.__globals__, scope)
    return scope[function.__name__].__code__


def _same_body(left, right):
    fields = ("co_names", "co_consts", "co_varnames", "co_freevars", "co_cellvars", "co_flags", "co_exceptiontable")
    if any(getattr(left, field) != getattr(right, field) for field in fields):
        return False
    # AST recompilation may encode calls to torch module members using the
    # attribute-call bit instead of the global-call bit on Python 3.12.
    left_ops = [(op.opname, op.argval) for op in dis.get_instructions(left)]
    right_ops = [(op.opname, op.argval) for op in dis.get_instructions(right)]
    return left_ops == right_ops


def _new_processor_code(function, *, shape_sites=False):
    tree, first = _tree(function)
    reference, _ = _tree(function)
    if not _same_body(function.__code__, _compile(function, reference, first)):
        reference, _ = _tree(function)
        reverse = _reverse_mask_branch(reference)
        reverse[:2] = ast.parse("e = op(baseline, e, reverse, valid, cutoff=cutoff)").body
        if not _same_body(function.__code__, _compile(function, reference, first)):
            raise RuntimeError("Final edge pruning requires the frozen or neighborhood processor body")
        reverse = _reverse_mask_branch(tree)
        reverse[:2] = ast.parse("e = op(baseline, e, reverse, valid, cutoff=cutoff)").body

    definition, = tree.body
    expected_tail = "return (self.node_out(z), self.edge_out(messages))"
    if ast.unparse(definition.body[-1]) != expected_tail:
        raise RuntimeError("The frozen processor outputs changed")
    ffns = [branch for branch in ast.walk(tree) if isinstance(branch, ast.If)
            and ast.unparse(branch.test) == "kind == 'F'"
            and [ast.unparse(stmt) for stmt in branch.body] == ["z, e = op(z, e)"]]
    if len(ffns) != 1:
        raise RuntimeError("The frozen pointwise FFN call changed")
    branch, = ffns
    fast_return = ast.parse(
        f"if {_ROUTE}(self, op, z, e):\n"
        "    z = z + op.node_scale * op.node(op.node_norm(z))\n"
        "    return self.node_out(z), None"
    ).body[0]
    branch.body.insert(0, ast.copy_location(fast_return, branch.body[0]))
    if shape_sites:
        _add_operator_sites(tree)
    return _compile(function, tree, first)


def _plain_module_tree(module):
    return all(not item._forward_pre_hooks and not item._forward_hooks for item in module.modules())


def _loss_processor(loss_module, *, regressor_types, backbone_type, processor_type, ffn_type, head_types):
    model = loss_module.model
    if (not loss_module.training or not model.training or type(model) not in regressor_types
            or getattr(model, "_loss_recipe", None) != "pet_efs_v1" or type(model.model) is not backbone_type
            or model._forward_hooks or model.model._forward_hooks or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks or torch.compiler.is_compiling()):
        return None
    from orb_models.forcefield.conservative_regressor import ConservativeForcefieldRegressor
    is_conservative = type(model) is ConservativeForcefieldRegressor
    required_heads = {"energy"} if is_conservative else {"energy", "forces", "stress"}
    if (set(model.heads) - {"energy", "forces", "stress", "confidence"}
            or not required_heads <= set(model.heads)
            or (is_conservative and getattr(model, "distill_direct_heads", False))
            or any(type(head) not in head_types or getattr(head, "uses_graph_features", False)
                   for head in model.heads.values())):
        return None
    proc = getattr(model.model, "_token_processor", None)
    if (type(proc) is not processor_type or not proc.training or proc.recipe != "pet"
            or proc.sequence != "SFR-DFR" or proc.attention_layout != "bucket32"
            or proc.attention_kernel not in {"sdpa", "math"} or proc.signature.get("readout_variant", "e61") != "e61"
            or proc.kinds[-1] != "DF" or proc._forward_hooks or type(proc.edge_out) is not nn.Linear
            or getattr(model.model, "_layerwise_edge_encoders", None) is not None):
        return None
    final = proc.macros[-1][-1]
    if (type(final) is not ffn_type or final._forward_pre_hooks or final._forward_hooks
            or not all(_plain_module_tree(module) for module in (final.edge_norm, final.edge, proc.edge_out))
            or any(param.requires_grad for module in (final.edge_norm, final.edge, proc.edge_out)
                   for param in module.parameters()) or final.edge_scale.requires_grad):
        return None
    return proc, final


def _plain_fp32_pair(nodes, edges):
    device = nodes.device.type
    return (type(nodes) is torch.Tensor and type(edges) is torch.Tensor
            and nodes.dtype == torch.float32 and edges.dtype == torch.float32 and nodes.device == edges.device
            and device in {"cpu", "cuda"} and not torch.is_autocast_enabled(device)
            and (device != "cuda" or (
                torch.get_float32_matmul_precision() in ("high", "highest")
                if torch.backends.cuda.matmul.allow_tf32
                else torch.get_float32_matmul_precision() == "highest"
            )))


def center_eligible(attention, nodes, edges):
    return _CENTER.get() is attention and _plain_fp32_pair(nodes, edges)


def install(trainer_module, *, report=False, center=False, conservative_center=False, shape_sites=False):
    """Install after model-kernel rewrites, before construction of E113 LossModule."""
    from orb_models.forcefield.conservative_regressor import ConservativeForcefieldRegressor
    from orb_models.forcefield.direct_regressor import DirectForcefieldRegressor
    from orb_models.forcefield.forcefield_heads import ConfidenceHead, EnergyHead, ForceHead, StressHead
    from orb_models.forcefield.gns import MoleculeGNS
    from orb_models.forcefield.local_recipe_processor import LocalAttention, LocalRecipeProcessor, PointwiseFFN
    from orbv3_repro.training.confidence import DistributedSafeConfidenceHead

    loss_class = trainer_module.LossModule
    original_loss = loss_class.forward
    raw_processor = inspect.unwrap(LocalRecipeProcessor.forward)
    if _ROUTE in raw_processor.__globals__:
        raise RuntimeError("Final edge pruning is already installed")
    code = _new_processor_code(raw_processor, shape_sites=shape_sites)
    scope = ContextVar(_ROUTE, default=(None, None))
    counts = Counter()
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                print(f"E113_FINAL_EDGE_TAIL rank={os.environ.get('RANK', '0')} pruned={counts['pruned_final_edges']}",
                      flush=True)

    types = dict(regressor_types=(DirectForcefieldRegressor, ConservativeForcefieldRegressor),
                 backbone_type=MoleculeGNS, processor_type=LocalRecipeProcessor, ffn_type=PointwiseFFN,
                 head_types=(EnergyHead, ForceHead, StressHead, ConfidenceHead, DistributedSafeConfidenceHead))

    def eligible_tail(processor, ffn, nodes, edges):
        target, final = scope.get()
        if target is not processor or final is not ffn:
            if enabled() and processor.macros and processor.macros[-1] and processor.macros[-1][-1] is ffn:
                record("nc_final_edge_tail", "F", "delegated", "full_edge_readout",
                       (nodes, edges), context=("supervised_loss_or_module_guard",))
            return False
        if not _plain_fp32_pair(nodes, edges):
            record("nc_final_edge_tail", "F", "delegated", "full_edge_readout",
                   (nodes, edges), context=("tensor_precision_or_device",))
            return False
        counts["pruned_final_edges"] += 1
        record("nc_final_edge_tail", "F", "custom_graph", "prune_frozen_edge_branch",
               (nodes, edges), context=("final_ffn",))
        return True

    @wraps(original_loss)
    def forward(self, batch):
        target = _loss_processor(self, **types) if torch.is_grad_enabled() else None
        token = scope.set(target if target is not None else (None, None))
        center_token = None
        if center:
            attention = None
            regressor = ConservativeForcefieldRegressor if conservative_center else DirectForcefieldRegressor
            kernel = "math" if conservative_center else "sdpa"
            if target is not None and type(self.model) is regressor:
                proc, _ = target
                final_attention = proc.macros[-1][0]
                if (proc.attention_kernel == kernel and type(final_attention) is LocalAttention
                        and _plain_module_tree(final_attention) and not proc._forward_pre_hooks):
                    attention = final_attention
            center_token = _CENTER.set(attention)
        try:
            return original_loss(self, batch)
        finally:
            if center_token is not None:
                _CENTER.reset(center_token)
            scope.reset(token)

    raw_processor.__globals__[_ROUTE] = eligible_tail
    if shape_sites:
        raw_processor.__globals__["_e113_operator_site"] = operator_site
    raw_processor.__code__ = code
    loss_class.forward = forward
    return counts
