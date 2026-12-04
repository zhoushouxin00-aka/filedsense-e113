"""Skip two training-log object gathers for the fixed global-valid E113 schema."""

from __future__ import annotations

import ast
import inspect
from textwrap import dedent

import torch
import torch.distributed as dist


GRADIENT_AND_BATCH_KEYS = (
    "batch_edges", "batch_nodes", "batch_structures",
    "confidence_gradient_max_abs", "confidence_gradient_norm",
    "confidence_parameters_with_grad", "confidence_parameters_without_grad",
    "gradient_accumulation_steps", "gradient_clip_threshold", "gradient_clip_triggered",
    "gradient_norm_after_clip", "gradient_norm_before_clip", "learning_rate",
)
BASE_MEASURES = (
    "primary_energy", "primary_force", "primary_stress", "non_conservative_forces_per_atom",
    "non_conservative_stress", "stress",
)
FORCE_MEASURES = ("mae_x", "mae_y", "mae_z", "cosine_similarity")
BASE_KEYS = (
    "energy_loss", "forces_loss", "stress_loss", "energy_mae_per_atom_raw", "loss",
    *GRADIENT_AND_BATCH_KEYS,
    *(f"{name}_{metric}" for name in BASE_MEASURES for metric in ("mae", "mse")),
    *(f"non_conservative_forces_{metric}" for metric in FORCE_MEASURES),
)
KEYS = {
    1: tuple(sorted(BASE_KEYS)),
    2: tuple(sorted((*BASE_KEYS, "aux_forces_loss", "aux_stress_loss", "rotational_grad_norm",
                    *(f"forces_{metric}" for metric in FORCE_MEASURES)))),
}
KEY_SETS = {code: frozenset(keys) for code, keys in KEYS.items()}
SCHEMA = {"direct": 1, "conservative": 2}


def fixed_schema(trainer, sums, counts, empty_buckets):
    runtime = trainer.runtime
    model = trainer.config["model"]
    code = SCHEMA.get(model.get("architecture"), 0)
    if (not code or model.get("loss_recipe") != "pet_efs_v1"
            or getattr(runtime, "pet_loss_normalization", "rank-local-v1") != "global-valid-v1"
            or not runtime.verify_distributed_invariants
            or empty_buckets or (sums.keys() | counts.keys()) != KEY_SETS[code]):
        return 0
    return code


def reduce_step_metrics(trainer, sums, counts, empty_buckets, *, include_counts):
    """All ranks use the same branch, keeping the original FP64 SUM unchanged."""
    from orbv3_repro.training.metric_reduction import metric_count_key

    context = trainer.distributed
    if not context.enabled:
        return context.reduce_metrics(sums, counts, include_counts=include_counts), True

    # MIN(code) and MAX(code) in one independent integer collective. Any rank
    # with schema drift or an actual empty-bucket entry makes the whole step
    # fall back before the native object-gather sites are reached.
    code = fixed_schema(trainer, sums, counts, empty_buckets)
    extrema = torch.tensor([-code, code], dtype=torch.int32, device=context.device)
    dist.all_reduce(extrema, op=dist.ReduceOp.MAX)
    negative_min, maximum = extrema.tolist()
    if maximum not in KEYS or negative_min != -maximum:
        return context.reduce_metrics(sums, counts, include_counts=include_counts), True

    keys = KEYS[maximum]
    values = torch.tensor(
        [[float(sums.get(key, 0.0)), float(counts.get(key, 0))] for key in keys],
        dtype=torch.float64,
        device=context.device,
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    output = {}
    for key, (total, count) in zip(keys, values.tolist(), strict=True):
        if count > 0:
            output[key] = total / count
            if include_counts:
                output[metric_count_key(key)] = count
    return output, False


def gather_empty_buckets(gathered, local, use_native):
    if use_native:
        dist.all_gather_object(gathered, local)
    else:
        gathered[:] = [[] for _ in gathered]


REDUCE_CALL = ast.parse("self.distributed.reduce_metrics(accumulator.sums, accumulator.counts, include_counts=True)", mode="eval").body
BUCKET_CALL = ast.parse("dist.all_gather_object(gathered_empty_buckets, empty_bucket_metrics)", mode="eval").body
REDUCE_IMPL = "_e113_reduce_fixed_training_metrics"
BUCKET_IMPL = "_e113_gather_fixed_empty_buckets"


class RewriteMetricCalls(ast.NodeTransformer):
    def __init__(self):
        self.reductions = 0
        self.bucket_gathers = 0

    def visit_AnnAssign(self, node):
        if (isinstance(node.target, ast.Name) and node.target.id == "metrics"
                and ast.dump(node.value) == ast.dump(REDUCE_CALL)):
            self.reductions += 1
            replacement = ast.parse(
                f"metrics, use_native_metric_objects = {REDUCE_IMPL}("
                "self, accumulator.sums, accumulator.counts, empty_bucket_metrics, include_counts=True)"
            ).body[0]
            return ast.copy_location(replacement, node)
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if ast.dump(node.value) == ast.dump(BUCKET_CALL):
            self.bucket_gathers += 1
            replacement = ast.parse(
                f"{BUCKET_IMPL}(gathered_empty_buckets, empty_bucket_metrics, use_native_metric_objects)"
            ).body[0]
            return ast.copy_location(replacement, node)
        return self.generic_visit(node)


def install(trainer_module):
    """Replace only the two native training call sites, below existing wrappers."""
    original = inspect.unwrap(trainer_module.Trainer._train_step)
    namespace = original.__globals__
    if original.__closure__ or REDUCE_IMPL in namespace or BUCKET_IMPL in namespace:
        raise ValueError("unexpected native training function or metric synchronization already installed")
    lines, first = inspect.getsourcelines(original)
    tree = ast.parse(dedent("".join(lines)))
    transform = RewriteMetricCalls()
    transform.visit(tree)
    if (transform.reductions, transform.bucket_gathers) != (1, 1):
        raise ValueError("native training metric call sites do not match the audited source")
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    compiled = {}
    exec(compile(tree, original.__code__.co_filename, "exec"), namespace, compiled)
    replacement = compiled[original.__name__]
    if replacement.__code__.co_freevars or inspect.signature(replacement) != inspect.signature(original):
        raise ValueError("native trainer signature changed during metric call rewrite")
    namespace[REDUCE_IMPL] = reduce_step_metrics
    namespace[BUCKET_IMPL] = gather_empty_buckets
    # Existing metric-readback and profiling wrappers retain the same original
    # function object. Updating that object's body preserves their behavior.
    original.__code__ = replacement.__code__
