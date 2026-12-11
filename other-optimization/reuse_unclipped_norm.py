"""Reuse the checked pre-clip norm when native clipping provably scaled by one."""

from __future__ import annotations

import ast
import inspect
from math import isfinite
from textwrap import dedent

import torch


def after_clip(trainer, metrics, clip_total):
    ceiling = float(trainer.runtime.gradient_clip_norm)
    if (trainer.runtime.verify_distributed_invariants
            and trainer.runtime.amp_dtype == "none"
            and isfinite(ceiling) and ceiling >= 4e-6
            and type(clip_total) is torch.Tensor
            and clip_total.dtype == torch.float32 and clip_total.ndim == 0
            and 0 <= clip_total.detach().item() <= ceiling * 0.5):
        # Native clip still executed. This conservative bound keeps the actual
        # float32 coefficient strictly on the clamped side of max_norm/(norm+eps).
        # The finite gradients were multiplied by exactly +1 in their own dtype.
        return metrics["gradient_norm_before_clip"]
    return trainer._gradient_metrics()["gradient_norm"]


CLIP = ast.parse("torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.runtime.gradient_clip_norm)", mode="eval").body
SECOND_NORM = ast.parse('self._gradient_metrics()["gradient_norm"]', mode="eval").body
IMPL = "_e113_reuse_unclipped_post_norm"
CLIP_IMPL = "_e113_clip_with_checked_norm"
COUNTS = "_e113_batch_size_from_raw_host_graph"
COUNT_FIELDS = {
    ast.dump(ast.parse(f"sum(batch.{field}.sum().item() for batch in prepared_batches)", mode="eval").body): field
    for field in ("n_node", "n_edge")
}


def batch_count(trainer, raw_batches, prepared_batches, field):
    """Avoid reading back topology sizes when prepare only copies the graph."""
    model = trainer.config["model"]
    denoising = trainer.config.get("denoising", {})
    if (model.get("loss_recipe") == "pet_efs_v1" and not denoising.get("enabled")
            and type(raw_batches) in (list, tuple) and len(raw_batches) == len(prepared_batches)):
        sources = [getattr(batch, field) for batch in raw_batches]
        if all(src.device.type == "cpu" and src.dtype in (torch.int64, torch.int32)
               and src.shape == getattr(dst, field).shape and src.dtype == getattr(dst, field).dtype
               for src, dst in zip(sources, prepared_batches, strict=True)):
            return sum(src.sum().item() for src in sources)
    return sum(getattr(batch, field).sum().item() for batch in prepared_batches)


class RewritePostClip(ast.NodeTransformer):
    def __init__(self, host_counts, custom_clip):
        self.clips = 0
        self.norms = 0
        self.counts = 0
        self.host_counts = host_counts
        self.custom_clip = custom_clip

    def visit_If(self, node):
        if len(node.body) == 1 and isinstance(node.body[0], ast.Expr) and ast.dump(node.body[0].value) == ast.dump(CLIP):
            if node.orelse:
                raise ValueError("Unexpected native gradient clipping fallback")
            self.clips += 1
            call = node.body[0]
            clip = (ast.parse(f"{CLIP_IMPL}(self)", mode="eval").body
                    if self.custom_clip else call.value)
            node.body = [ast.copy_location(
                ast.Assign([ast.Name(id="clip_total", ctx=ast.Store())], clip), call)]
            node.orelse = [ast.copy_location(
                ast.Assign([ast.Name(id="clip_total", ctx=ast.Store())], ast.Constant(None)), call)]
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if ast.dump(node.value) == ast.dump(SECOND_NORM):
            self.norms += 1
            call = ast.parse(f"{IMPL}(self, gradient_metrics, clip_total)", mode="eval").body
            node.value = ast.copy_location(call, node.value)
        return self.generic_visit(node)

    def visit_Call(self, node):
        field = COUNT_FIELDS.get(ast.dump(node)) if self.host_counts else None
        if field is None:
            return self.generic_visit(node)
        self.counts += 1
        replacement = ast.parse(f"{COUNTS}(self, batches, prepared_batches, {field!r})", mode="eval").body
        return ast.copy_location(replacement, node)


def install(trainer_module, *, host_counts=False, clip=None, post_clip=after_clip):
    original = inspect.unwrap(trainer_module.Trainer._train_step)
    namespace = original.__globals__
    if original.__closure__ or IMPL in namespace:
        raise ValueError("Unexpected native trainer function or native clip already patched")
    lines, first = inspect.getsourcelines(original)
    tree = ast.parse(dedent("".join(lines)))
    transform = RewritePostClip(host_counts, custom_clip=clip is not None)
    transform.visit(tree)
    if (transform.clips, transform.norms, transform.counts) != (1, 1, 2 if host_counts else 0):
        raise ValueError("Native clip and post-clip norm sites differ from the audited source")
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    compiled = {}
    exec(compile(tree, original.__code__.co_filename, "exec"), namespace, compiled)
    replacement = compiled[original.__name__]
    if replacement.__code__.co_freevars or inspect.signature(replacement) != inspect.signature(original):
        raise ValueError("Native trainer signature changed during norm rewrite")
    namespace[IMPL] = post_clip
    if clip is not None:
        namespace[CLIP_IMPL] = clip
    if host_counts:
        namespace[COUNTS] = batch_count
    original.__code__ = replacement.__code__
