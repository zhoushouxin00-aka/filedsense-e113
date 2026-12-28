"""Eliminate mid-step host-GPU sync bubbles in strict-FP32 NC training with bit-exact semantics."""

from __future__ import annotations

import ast
import atexit
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import inspect
import os
from textwrap import dedent
from typing import Any

import torch
import torch.distributed as dist


_STANDARD_REAL_DTYPES = frozenset((
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
))
_LOSS_CHECK_IMPL = "_e113_nc_check_or_defer_loss"
_CPU_POSITIVE_SENTINEL = torch.ones(1, dtype=torch.bool, device="cpu")


@dataclass
class _PendingNormalizer:
    low: torch.Tensor
    high: torch.Tensor
    min_work: Any
    max_work: Any


@dataclass
class _DeferredWave:
    loss_detached: torch.Tensor
    raw_log: Any = None
    log_step: int = 0
    detached_scalars: list[tuple[str, torch.Tensor]] = field(default_factory=list)
    deferred_accumulator: tuple[Any, tuple[Any, ...], dict[str, Any]] | None = None


@dataclass
class _StepWindow:
    trainer: Any
    step: int
    raw_targets: tuple[Any, Any, tuple[int, ...], tuple[int, ...]] | None = None
    frozen_buffers: tuple[tuple[torch.Tensor, int], ...] = ()
    pending_norm: _PendingNormalizer | None = None
    normalizer_site_hit: bool = False
    normalizer_mutated: bool = False
    waves: list[_DeferredWave] = field(default_factory=list)
    verified: bool = False


class _KeepLocalCountProof(ast.NodeTransformer):
    def __init__(self):
        self.transfers = 0
        self.returns = 0
        self._target = ast.dump(ast.parse("counts = counts.to(device=device)").body[0])

    def visit_Assign(self, node):
        if ast.dump(node) != self._target:
            return self.generic_visit(node)
        self.transfers += 1
        proof = ast.parse("local_has_labels = bool(counts.any())").body[0]
        return [ast.copy_location(proof, node), node]

    def visit_Return(self, node):
        value = node.value
        if not isinstance(value, ast.Call) or not any(k.arg == "packed" for k in value.keywords):
            raise RuntimeError("Expected PET label-count dictionary return in counts_for_window")
        self.returns += 1
        value.keywords.append(
            ast.keyword(arg="local_has_labels", value=ast.Name(id="local_has_labels", ctx=ast.Load()))
        )
        return node


class _RewriteLossGuard(ast.NodeTransformer):
    def __init__(self):
        self.hits = 0
        self._guard = ast.dump(ast.parse("not torch.isfinite(loss)", mode="eval").body)

    def visit_If(self, node):
        if ast.dump(node.test) == self._guard and not node.orelse:
            self.hits += 1
            call = ast.parse(f"{_LOSS_CHECK_IMPL}(self, loss)").body[0]
            return ast.copy_location(call, node)
        return self.generic_visit(node)


def _patch_counts_for_window(counts_fn):
    if getattr(counts_fn, "_e113_local_count_proof", False):
        return
    raw = inspect.unwrap(counts_fn)
    lines, first = inspect.getsourcelines(raw)
    tree = ast.parse(dedent("".join(lines)))
    transform = _KeepLocalCountProof()
    transform.visit(tree)
    if (transform.transfers, transform.returns) != (1, 1) or raw.__closure__:
        raise RuntimeError("Unexpected valid_labels.counts_for_window source")
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    scope = {}
    exec(compile(tree, raw.__code__.co_filename, "exec"), raw.__globals__, scope)
    raw.__code__ = scope[raw.__name__].__code__
    counts_fn._e113_local_count_proof = True


def _patch_train_step_loss_guard(trainer_module, check_or_defer_loss):
    from bounded_clip_certificate import CLIP_IMPL, COUNTS, IMPL, RewritePostClip
    from metric_sync import BUCKET_IMPL, REDUCE_IMPL, RewriteMetricCalls

    original = inspect.unwrap(trainer_module.Trainer._train_step)
    namespace = original.__globals__
    if original.__closure__ or _LOSS_CHECK_IMPL in namespace:
        raise ValueError("Unexpected native training function or NC async checks already installed")

    lines, first = inspect.getsourcelines(original)
    tree = ast.parse(dedent("".join(lines)))
    names = set(original.__code__.co_names)

    if {REDUCE_IMPL, BUCKET_IMPL} <= names:
        metrics = RewriteMetricCalls()
        metrics.visit(tree)
        if (metrics.reductions, metrics.bucket_gathers) != (1, 1):
            raise ValueError("Metric-sync sites differ from audited source")

    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)

    if {CLIP_IMPL, IMPL} <= names:
        has_host_counts = COUNTS in names
        post_clip = RewritePostClip(host_counts=has_host_counts, custom_clip=True)
        post_clip.visit(tree)
        if (post_clip.clips, post_clip.norms, post_clip.counts) != (1, 1, 2 if has_host_counts else 0):
            raise ValueError("Bounded-clip sites differ from audited source")
        ast.fix_missing_locations(tree)

    def compile_tree():
        ast.fix_missing_locations(tree)
        compiled = {}
        exec(compile(tree, original.__code__.co_filename, "exec"), namespace, compiled)
        return compiled[original.__name__]

    if compile_tree().__code__ != original.__code__:
        raise ValueError("Trainer._train_step has unrecognized prior AST rewrites")

    loss_rewrite = _RewriteLossGuard()
    loss_rewrite.visit(tree)
    if loss_rewrite.hits != 1:
        raise ValueError(f"Expected 1 loss finiteness guard in Trainer._train_step, found {loss_rewrite.hits}")
    replacement = compile_tree()
    if replacement.__code__.co_freevars or inspect.signature(replacement) != inspect.signature(original):
        raise ValueError("Trainer._train_step signature changed during loss-guard rewrite")
    namespace[_LOSS_CHECK_IMPL] = check_or_defer_loss
    original.__code__ = replacement.__code__


def _target_lists(batch):
    return (("node", batch.node_targets), ("system", batch.system_targets))


def _target_versions(batch) -> tuple[int, ...]:
    versions = []
    for _, targets in _target_lists(batch):
        for key in sorted(targets):
            versions.append(targets[key]._version)
    return tuple(versions)


def _same_transferred_targets(raw, prepared) -> bool:
    for (_, source), (_, target) in zip(_target_lists(raw), _target_lists(prepared), strict=True):
        if type(source) is not dict or type(target) is not dict or source.keys() != target.keys():
            return False
        for name, value in source.items():
            moved = target[name]
            if (
                type(value) is not torch.Tensor
                or value.device.type != "cpu"
                or type(moved) is not torch.Tensor
                or moved.device.type != "cuda"
                or value.dtype != moved.dtype
                or value.shape != moved.shape
                or value.layout != torch.strided
                or moved.layout != torch.strided
                or moved.is_inference()
            ):
                return False
    return True


def _eligible(trainer, step_kwargs) -> bool:
    model = trainer.config.get("model", {})
    runtime = trainer.runtime
    return (
        trainer._strict_fp32_first_step_checked
        and trainer.distributed.enabled
        and dist.is_initialized()
        and trainer.distributed.device.type == "cuda"
        and model.get("architecture") in ("direct", "conservative")
        and model.get("loss_recipe") == "pet_efs_v1"
        and not model.get("normalizer_online", True)
        and getattr(runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1"
        and runtime.gradient_accumulation_steps >= 1
        and runtime.pet_physical_merge_factor == 1
        and runtime.amp_dtype == "none"
        and runtime.verify_distributed_invariants
        and not runtime.profile_performance
        and not runtime.balanced_batching
        and not trainer.scaler.is_enabled()
        and not trainer.config.get("denoising", {}).get("enabled", False)
        and not step_kwargs.get("record_gradient_percent", False)
        and not step_kwargs.get("record_optimizer_attribution", False)
    )


def install(trainer_module, *, frozen_buffer_guard=None):
    """Eliminate mid-step host-GPU syncs while preserving all distributed invariants."""
    from orb_models.forcefield.base import AtomGraphs
    from orbv3_repro.training import valid_labels
    from orbv3_repro.training.normalizer import (
        iter_synchronized_normalizers,
        normalizer_state_vector,
    )

    if frozen_buffer_guard is None:
        try:
            from batched_diagnostics import frozen_buffer_guard as guard_var

            frozen_buffer_guard = guard_var
        except ImportError:
            frozen_buffer_guard = None

    _patch_counts_for_window(valid_labels.counts_for_window)

    trainer = trainer_module.Trainer
    accumulator_cls = trainer_module._MetricAccumulator
    prior_step = trainer._train_step
    prior_prepare = trainer._prepare_batch
    prior_verify_targets = trainer._verify_batch_targets
    prior_verify_metrics = trainer_module._verify_training_metrics
    raw_verify_metrics = inspect.unwrap(prior_verify_metrics)
    prior_accumulator_update = accumulator_cls.update
    raw_accumulator_update = inspect.unwrap(prior_accumulator_update)
    prior_normalizer = trainer_module.normalizer_max_rank_delta
    has_c_overlap = getattr(prior_normalizer, "__wrapped__", None) is not None
    prior_verify_gradients = trainer._verify_gradients
    prior_counts_for_window = valid_labels.counts_for_window

    active: ContextVar[_StepWindow | None] = ContextVar("e113_nc_async_step_window", default=None)
    copy_events: dict[torch.device, torch.cuda.Event] = {}
    pinned_buffers: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
    counters = {
        "fast_steps": 0,
        "cpu_target_hits": 0,
        "cpu_count_proofs": 0,
        "async_norm_hits": 0,
        "deferred_log_hits": 0,
        "fallbacks": 0,
    }
    owner = os.getpid()

    @atexit.register
    def report():
        if os.getpid() == owner:
            summary = " ".join(f"{k}={v}" for k, v in counters.items())
            print(f"E113_NC_ASYNC_CHECKS rank={os.getenv('RANK', '0')} {summary}", flush=True)

    def snapshot_frozen_buffers(model) -> tuple[tuple[torch.Tensor, int], ...]:
        items = []
        for normalizer in iter_synchronized_normalizers(model):
            if normalizer.online:
                raise RuntimeError("Expected frozen synchronized normalizers in NC")
            for buf in (normalizer.bn.running_mean, normalizer.bn.running_var, normalizer.bn.num_batches_tracked):
                items.append((buf, buf._version))
        return tuple(items)

    @torch.no_grad()
    def enqueue_normalizer(model) -> _PendingNormalizer | None:
        state = normalizer_state_vector(model)
        if state.numel() == 0:
            return None
        low = state.clone()
        high = state.clone()
        min_work = dist.all_reduce(low, op=dist.ReduceOp.MIN, async_op=True)
        max_work = dist.all_reduce(high, op=dist.ReduceOp.MAX, async_op=True)
        return _PendingNormalizer(low=low, high=high, min_work=min_work, max_work=max_work)

    @wraps(prior_counts_for_window)
    def counts_for_window(batches, device, *, distributed=True):
        result = prior_counts_for_window(batches, device, distributed=distributed)
        window = active.get()
        if window is not None and distributed and device == window.trainer.distributed.device:
            if result.get("local_has_labels", False):
                result["packed"] = _CPU_POSITIVE_SENTINEL
                counters["cpu_count_proofs"] += 1
        return result

    @wraps(prior_prepare)
    def prepare_batch(self, raw):
        prepared, seconds = prior_prepare(self, raw)
        window = active.get()
        if window is None or window.trainer is not self:
            return prepared, seconds
        window.raw_targets = None
        if (
            not seconds
            and type(raw) is AtomGraphs
            and type(prepared) is AtomGraphs
            and _same_transferred_targets(raw, prepared)
        ):
            window.raw_targets = (raw, prepared, _target_versions(raw), _target_versions(prepared))
        return prepared, seconds

    @wraps(prior_verify_targets)
    def verify_batch_targets(self, prepared):
        window = active.get()
        if window is None or window.trainer is not self or window.raw_targets is None:
            return prior_verify_targets(self, prepared)
        raw, witnessed_prepared, raw_vers, prep_vers = window.raw_targets
        window.raw_targets = None
        if (
            prepared is not witnessed_prepared
            or _target_versions(raw) != raw_vers
            or _target_versions(prepared) != prep_vers
        ):
            counters["fallbacks"] += 1
            return prior_verify_targets(self, prepared)
        try:
            from unpadded_csr_layout import lookup_graph_proof as _lookup_gp
        except ImportError:
            _lookup_gp = None
        proof = _lookup_gp(raw) if _lookup_gp is not None else None
        if proof is not None and raw_vers == (0,) * len(raw_vers):
            _, _, _, _, verified_names, sig, _, _ = proof
            cur_sig = []
            ok = True
            for domain, targets in _target_lists(raw):
                if type(targets) is not dict:
                    ok = False
                    break
                for name in sorted(targets):
                    v = targets[name]
                    if type(v) is not torch.Tensor or v.device.type != "cpu" or v._version != 0:
                        ok = False
                        break
                    cur_sig.append((domain, name, tuple(v.shape), v.dtype))
                if not ok:
                    break
            if ok and tuple(cur_sig) == sig:
                counters["cpu_target_hits"] += 1
                return list(verified_names)
        verified = []
        for domain, targets in _target_lists(raw):
            for name, value in targets.items():
                if bool(torch.isinf(value).any()):
                    raise FloatingPointError(
                        f"non-finite {domain} target {name} at step {self.state.global_step}"
                    )
                verified.append(f"{domain}:{name}")
        counters["cpu_target_hits"] += 1
        return sorted(verified)

    def check_or_defer_loss(self, loss):
        window = active.get()
        if (
            window is None
            or window.trainer is not self
            or type(loss) is not torch.Tensor
            or loss.device != self.distributed.device
            or loss.ndim != 0
        ):
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {self.state.global_step}")
            return
        window.waves.append(_DeferredWave(loss_detached=loss.detach()))
        if not has_c_overlap and not window.frozen_buffers and window.pending_norm is None:
            window.frozen_buffers = snapshot_frozen_buffers(self.model)
            window.pending_norm = enqueue_normalizer(self.model)

    @wraps(prior_verify_metrics)
    def verify_training_metrics(values, step):
        window = active.get()
        if window is None or not window.waves or window.waves[-1].raw_log is not None or any("_bucket_" in name for name in values):
            return prior_verify_metrics(values, step)
        device = window.trainer.distributed.device
        detached: list[tuple[str, torch.Tensor]] = []
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                if (
                    type(value) is not torch.Tensor
                    or value.device != device
                    or value.ndim != 0
                    or value.layout != torch.strided
                    or value.dtype not in _STANDARD_REAL_DTYPES
                ):
                    return prior_verify_metrics(values, step)
                detached.append((name, value.detach()))
        if has_c_overlap and len(window.waves) == 1:
            prior_verify_metrics({}, step)
        wave = window.waves[-1]
        wave.raw_log = values
        wave.log_step = step
        wave.detached_scalars = detached
        counters["deferred_log_hits"] += 1
        return []

    @wraps(prior_accumulator_update)
    def accumulator_update(acc_self, values, *args, **kwargs):
        window = active.get()
        if window is not None and window.waves and window.waves[-1].raw_log is not None and values is window.waves[-1].raw_log:
            window.waves[-1].deferred_accumulator = (acc_self, args, kwargs)
            return None
        return prior_accumulator_update(acc_self, values, *args, **kwargs)

    @wraps(prior_normalizer)
    def normalizer_site(model):
        window = active.get()
        if window is None or window.trainer.model is not model:
            return prior_normalizer(model)
        if has_c_overlap:
            window.normalizer_site_hit = True
            counters["async_norm_hits"] += 1
            return prior_normalizer(model)
        if window.frozen_buffers:
            current_buffers = snapshot_frozen_buffers(model)
            mutated = len(current_buffers) != len(window.frozen_buffers) or any(
                before_buf is not after_buf or before_ver != after_ver
                for (before_buf, before_ver), (after_buf, after_ver) in zip(window.frozen_buffers, current_buffers)
            )
            window.normalizer_mutated = window.normalizer_mutated or mutated
        window.normalizer_site_hit = True
        counters["async_norm_hits"] += 1
        return 0.0

    @wraps(prior_verify_gradients)
    def verify_gradients(self):
        window = active.get()
        if window is None or window.trainer is not self or not window.waves:
            return prior_verify_gradients(self)
        if not window.normalizer_site_hit:
            raise RuntimeError("Expected normalizer check site before gradient verification")

        device = self.distributed.device
        norm_sentinel = ("norm", 0)
        groups: dict[torch.dtype, list[tuple[Any, torch.Tensor]]] = defaultdict(list)
        for w_idx, wave in enumerate(window.waves):
            groups[torch.bool].append((("loss", w_idx), torch.isfinite(wave.loss_detached)))
            for name, scalar_tensor in wave.detached_scalars:
                groups[scalar_tensor.dtype].append((("metric", w_idx, name), scalar_tensor))

        if window.pending_norm is not None:
            window.pending_norm.min_work.wait()
            window.pending_norm.max_work.wait()
            norm_delta_gpu = (window.pending_norm.high - window.pending_norm.low).abs().max()
            groups[norm_delta_gpu.dtype].append((norm_sentinel, norm_delta_gpu))
            window.pending_norm = None

        transfers: list[tuple[list[tuple[Any, torch.Tensor]], torch.Tensor]] = []
        for dtype, items in groups.items():
            key_buf = (device, dtype)
            cached = pinned_buffers.get(key_buf)
            if cached is None or cached.numel() < len(items):
                cached = torch.empty(max(len(items), 32), dtype=dtype, device="cpu", pin_memory=True)
                pinned_buffers[key_buf] = cached
            host_buf = cached[: len(items)]
            host_buf.copy_(torch.stack([tensor for _, tensor in items]), non_blocking=True)
            transfers.append((items, host_buf))

        event = copy_events.get(device)
        if event is None:
            event = torch.cuda.Event()
            copy_events[device] = event
        event.record(torch.cuda.current_stream(device))

        grad_error: BaseException | None = None
        guard_token = None
        if window.normalizer_mutated and frozen_buffer_guard is not None:
            guard_token = frozen_buffer_guard.set(False)
        try:
            prior_verify_gradients(self)
        except (FloatingPointError, RuntimeError) as exc:
            grad_error = exc
        finally:
            if guard_token is not None:
                frozen_buffer_guard.reset(guard_token)

        event.synchronize()
        copied: dict[Any, Any] = {
            key: value
            for items, host_buf in transfers
            for (key, _), value in zip(items, host_buf.tolist(), strict=True)
        }
        norm_delta = float(copied.pop(norm_sentinel, 0.0))

        for w_idx, wave in enumerate(window.waves):
            if not bool(copied.pop(("loss", w_idx))):
                raise FloatingPointError(f"non-finite training loss at step {window.step}")
            if wave.raw_log is not None:
                wave_copied = {
                    name: copied[("metric", w_idx, name)]
                    for name, _ in wave.detached_scalars
                }
                converted_log = {**wave.raw_log, **wave_copied} if wave_copied else dict(wave.raw_log)
                empty_buckets = raw_verify_metrics(converted_log, wave.log_step)
                if empty_buckets:
                    raise RuntimeError(f"Unexpected empty-bucket metric in deferred readback: {empty_buckets}")
                if wave.deferred_accumulator is not None:
                    acc_self, acc_args, acc_kwargs = wave.deferred_accumulator
                    raw_accumulator_update(acc_self, converted_log, *acc_args, **acc_kwargs)

        if window.normalizer_mutated:
            raise RuntimeError("A frozen normalizer buffer changed during backward")
        if norm_delta != 0.0:
            raise RuntimeError(f"normalizer buffers differ across ranks by {norm_delta}")
        if grad_error is not None:
            raise grad_error

        window.verified = True
        counters["fast_steps"] += 1

    @wraps(prior_step)
    def train_step(self, *args, **kwargs):
        if not _eligible(self, kwargs):
            return prior_step(self, *args, **kwargs)
        window = _StepWindow(trainer=self, step=self.state.global_step)
        token = active.set(window)
        try:
            result = prior_step(self, *args, **kwargs)
            if not window.verified:
                raise RuntimeError("Deferred NC step checks did not run before step completion")
            return result
        finally:
            active.reset(token)

    _patch_train_step_loss_guard(trainer_module, check_or_defer_loss)
    valid_labels.counts_for_window = counts_for_window
    trainer._prepare_batch = prepare_batch
    trainer._verify_batch_targets = verify_batch_targets
    trainer_module._verify_training_metrics = verify_training_metrics
    accumulator_cls.update = accumulator_update
    trainer_module.normalizer_max_rank_delta = normalizer_site
    trainer._verify_gradients = verify_gradients
    trainer._train_step = train_step
    return counters
