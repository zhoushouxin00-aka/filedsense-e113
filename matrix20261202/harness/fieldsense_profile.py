"""Opt-in profiling for the frozen FieldSense trainer."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import functools
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

import torch


_MODE = None
_OUTPUT = None
_RANK = 0
_WARMUP = 0
_STEPS = 0
_STACK = None
_RANGES = None
_WORKER_SPANS = None
_CONSUMED = None
_FFNS = None
_KERNEL_TRACE = None
_CUPTI_MODES = {"cupti", "cupti-minimal"}


def _append(name, value):
    with (_OUTPUT / name).open("a") as out:
        out.write(json.dumps(value, separators=(",", ":")) + "\n")


@contextmanager
def _range(name, *, cuda=True):
    if _STACK is None:
        yield
        return
    path = "/".join((*_STACK, name))
    events = None
    if _MODE == "nsys":
        torch.cuda.nvtx.range_push(f"fieldsense/{path}")
    elif _MODE == "events" and cuda:
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        events[0].record()
    started = time.monotonic_ns()
    _STACK.append(name)
    try:
        yield
    finally:
        ended = time.monotonic_ns()
        _STACK.pop()
        if _MODE == "nsys":
            torch.cuda.nvtx.range_pop()
        if events is not None:
            events[1].record()
        _RANGES.append((path, started, ended, events))


@contextmanager
def _step(trainer):
    global _STACK, _RANGES, _CONSUMED
    index = trainer.state.global_step + 1
    if not _WARMUP < index <= _WARMUP + _STEPS:
        yield
        return
    device = trainer.distributed.device
    if device.type != "cuda":
        raise RuntimeError("FieldSense step profiling requires CUDA")
    if index == _WARMUP + 1 and _MODE in {"nsys", "events"} | _CUPTI_MODES:
        torch.cuda.synchronize(device)
        if _MODE == "nsys":
            torch.cuda.profiler.start()
        elif _MODE in _CUPTI_MODES:
            _KERNEL_TRACE.start()
    _STACK = []
    _RANGES = []
    _CONSUMED = []
    started = time.monotonic_ns()
    complete = False
    try:
        with _range(f"step-{index:06d}", cuda=False):
            yield
        complete = trainer.state.global_step == index
    finally:
        ended = time.monotonic_ns()
        ranges, consumed = _RANGES, _CONSUMED
        _CONSUMED = None
        _STACK = None
        _RANGES = None
        if _MODE == "events" or (_MODE in {"nsys"} | _CUPTI_MODES and index == _WARMUP + _STEPS):
            torch.cuda.synchronize(device)
        if _MODE == "nsys" and index == _WARMUP + _STEPS:
            torch.cuda.profiler.stop()
        elif _MODE in _CUPTI_MODES and index == _WARMUP + _STEPS:
            _KERNEL_TRACE.stop(_OUTPUT)
        if complete:
            _append(f"steps-rank-{_RANK}.jsonl", {
                "step": index, "start_ns": started, "end_ns": ended, "consumed": consumed,
                "ranges": [[path, begin, end, events[0].elapsed_time(events[1]) if events else None]
                           for path, begin, end, events in ranges],
            })


def _patch_fit(trainer_module):
    """Place a step range around next(loader) through its optimizer update."""
    fit = trainer_module.Trainer.fit
    lines, first_line = inspect.getsourcelines(fit)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.While)
               and isinstance(node.test, ast.Constant) and node.test.value is True
               and any(isinstance(item, ast.Attribute) and item.attr == "_train_step"
                       for item in ast.walk(node))]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen optimizer loop but found {len(matches)}")
    loop = matches[0]
    marker = ast.parse("with _fieldsense_profile_step(self):\n    pass").body[0]
    marker.body = loop.body
    ast.copy_location(marker, loop.body[0])
    for node in ast.walk(marker.items[0]):
        if hasattr(node, "lineno"):
            ast.copy_location(node, loop.body[0])
    loop.body = [marker]
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    namespace = vars(trainer_module)
    namespace["_fieldsense_profile_step"] = _step
    result = {}
    exec(compile(tree, inspect.getsourcefile(fit), "exec"), namespace, result)
    trainer_module.Trainer.fit = result["fit"]


def _tag(owner, attribute, name, *, cuda=True):
    method = getattr(owner, attribute)

    @functools.wraps(method)
    def profiled(*args, **kwargs):
        with _range(name, cuda=cuda):
            return method(*args, **kwargs)

    setattr(owner, attribute, profiled)


def _patch_loader(atomic_system, foundation, ase_data, *, record_worker_spans=True):
    from torch.utils.data._utils.fetch import _MapDatasetFetcher
    from torch.utils.data.dataloader import _BaseDataLoaderIter

    next_batch = _BaseDataLoaderIter.__next__

    @functools.wraps(next_batch)
    def profiled_next(self):
        started = time.monotonic_ns()
        with _range("data_wait", cuda=False):
            result = next_batch(self)
        if _CONSUMED is not None:
            _CONSUMED.append({"start_ns": started, "end_ns": time.monotonic_ns(),
                              "system_ids": result.system_id.reshape(-1).tolist()})
        return result

    _BaseDataLoaderIter.__next__ = profiled_next
    if not record_worker_spans:
        return
    fetch = _MapDatasetFetcher.fetch

    @functools.wraps(fetch)
    def profiled_fetch(self, indices):
        global _WORKER_SPANS
        started = time.monotonic_ns()
        process_started = time.process_time_ns()
        _WORKER_SPANS = []
        try:
            result = fetch(self, indices)
            ended = time.monotonic_ns()
            if _WORKER_SPANS:
                _append(f"loader-rank-{_RANK}-pid-{os.getpid()}.jsonl", {
                    "start_ns": started, "end_ns": ended,
                    "cpu_ns": time.process_time_ns() - process_started,
                    "system_ids": result.system_id.reshape(-1).tolist(),
                    "spans": _WORKER_SPANS,
                })
            return result
        finally:
            _WORKER_SPANS = None

    _MapDatasetFetcher.fetch = profiled_fetch

    def tag_worker(owner, attribute, name):
        method = getattr(owner, attribute)

        @functools.wraps(method)
        def profiled(*args, **kwargs):
            if _WORKER_SPANS is None:
                return method(*args, **kwargs)
            started = time.monotonic_ns()
            process_started = time.process_time_ns()
            try:
                return method(*args, **kwargs)
            finally:
                _WORKER_SPANS.append([name, started, time.monotonic_ns(),
                                      time.process_time_ns() - process_started])

        setattr(owner, attribute, profiled)

    tag_worker(atomic_system, "ase_atoms_to_atom_graphs", "graph")
    tag_worker(atomic_system.feat_util, "compute_pbc_radius_graph", "orb_radius")
    tag_worker(foundation, "pet_candidate_graph", "pet_candidate")
    tag_worker(ase_data.DeterministicAseDatabaseDataset, "_row", "read_row")


def _patch_local_recipe(recipe, transformer):
    processor = recipe.LocalRecipeProcessor
    init = processor.__init__

    @functools.wraps(init)
    def profiled_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        for index, macro in enumerate(self.macros, start=1):
            for op in macro:
                op._fieldsense_block = index

    processor.__init__ = profiled_init
    _tag(processor, "forward", "pet_processor")
    _tag(processor, "_metadata", "gpu_bucket_metadata")
    _tag(recipe, "reverse_edges", "gpu_reverse_edge_index")
    _tag(transformer.AttentionBlock, "forward", "attention_qkv_core_output")
    _tag(transformer, "manual_attention", "attention_scores")
    _tag(torch.nn.functional, "scaled_dot_product_attention", "attention_scores")

    def macro_range(cls, name):
        original = cls.forward

        @functools.wraps(original)
        def profiled(self, *args, **kwargs):
            index = getattr(self, "_fieldsense_block", None)
            if _STACK is None or index is None:
                return original(self, *args, **kwargs)
            with _range(f"block-{index}"), _range(name):
                return original(self, *args, **kwargs)

        cls.forward = profiled

    macro_range(recipe.LocalAttention, "edge_attention")
    macro_range(recipe.PointwiseFFN, "ffn")
    macro_range(recipe.ReverseFusion, "reverse_fusion")
    ffn_forward = recipe.PointwiseFFN.forward

    @functools.wraps(ffn_forward)
    def profiled_pointwise_ffn(self, *args, **kwargs):
        global _FFNS
        prior = _FFNS
        _FFNS = (self.edge, self.node)
        try:
            return ffn_forward(self, *args, **kwargs)
        finally:
            _FFNS = prior

    recipe.PointwiseFFN.forward = profiled_pointwise_ffn
    ffn = transformer.FeedForward.forward

    @functools.wraps(ffn)
    def profiled_ffn(self, *args, **kwargs):
        if _FFNS is None or self not in _FFNS:
            return ffn(self, *args, **kwargs)
        with _range("edge_ffn" if self is _FFNS[0] else "center_ffn"):
            return ffn(self, *args, **kwargs)

    transformer.FeedForward.forward = profiled_ffn

def install():
    global _MODE, _OUTPUT, _RANK, _WARMUP, _STEPS, _KERNEL_TRACE
    from orb_models.forcefield import _pet_transformer, atomic_system, local_recipe_processor
    from orbv3_repro import foundation
    from orbv3_repro.data import ase_data
    from orbv3_repro.training import trainer

    _MODE = os.environ["FIELDSENSE_PROFILE"]
    if _MODE not in {"nsys", "events", "wall"} | _CUPTI_MODES:
        raise ValueError(f"Unsupported FIELDSENSE_PROFILE mode: {_MODE}")
    if _MODE in _CUPTI_MODES:
        from cupti_kernels import KernelTrace

        _KERNEL_TRACE = KernelTrace()
    _OUTPUT = Path(os.environ["FIELDSENSE_PROFILE_PATH"])
    _OUTPUT.mkdir(parents=True, exist_ok=True)
    _RANK = int(os.environ.get("RANK", "0"))
    _WARMUP = int(os.environ.get("FIELDSENSE_PROFILE_WARMUP", "5"))
    _STEPS = int(os.environ.get("FIELDSENSE_PROFILE_STEPS", "10"))
    minimal = os.environ.get("FIELDSENSE_PROFILE_BACKEND") == "cupti-minimal"
    _patch_loader(atomic_system, foundation, ase_data, record_worker_spans=not minimal)
    _patch_fit(trainer)
    if minimal:
        return
    _tag(trainer.Trainer, "_train_step", "train")
    _tag(trainer.Trainer, "_prepare_batch", "h2d")
    _tag(trainer.Trainer, "_verify_batch_targets", "input_checks")
    _tag(trainer.Trainer, "_verify_gradients", "gradient_checks")
    _tag(trainer.Trainer, "_gradient_metrics", "gradient_metrics")
    _tag(trainer.Trainer, "_log_training_metric_window", "logging")
    _tag(trainer.LossModule, "forward", "forward_and_loss")
    _tag(torch.autograd, "backward", "loss_backward")
    _tag(torch.autograd, "grad", "autograd_grad")
    _tag(torch.amp.GradScaler, "step", "adamw")
    _tag(torch.nn.utils, "clip_grad_norm_", "gradient_clip")
    _tag(torch.optim.swa_utils.AveragedModel, "update_parameters", "ema")
    _patch_local_recipe(local_recipe_processor, _pet_transformer)
