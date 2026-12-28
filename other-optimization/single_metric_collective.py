"""Preserve the fixed E113 metric tensor and check its schema in the SUM."""

import atexit
import inspect
import os

import torch
import torch.distributed as dist

from metric_sync import KEYS, REDUCE_IMPL, SCHEMA, fixed_schema, reduce_step_metrics


PROOF_KEY = "gradient_accumulation_steps"


def make_reducer(architecture):
    from orbv3_repro.training.metric_reduction import metric_count_key

    code = SCHEMA[architecture]
    keys = KEYS[code]
    n_keys = len(keys)
    proof_index = keys.index(PROOF_KEY)
    counter = {"fixed": 0, "fallback": 0}
    buffers: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.cuda.Stream, torch.cuda.Event]] = {}

    def _get_buffers(device: torch.device):
        entry = buffers.get(device)
        if entry is None:
            pin_in = torch.empty((n_keys, 2), dtype=torch.float64, device="cpu", pin_memory=True)
            pin_out = torch.empty((n_keys, 2), dtype=torch.float64, device="cpu", pin_memory=True)
            gpu_buf = torch.empty((n_keys, 2), dtype=torch.float64, device=device)
            hp_stream = torch.cuda.Stream(device=device, priority=-1)
            done_event = torch.cuda.Event()
            entry = (pin_in, pin_out, gpu_buf, hp_stream, done_event)
            buffers[device] = entry
        return entry

    def reduce(trainer, sums, counts, empty_buckets, *, include_counts):
        context = trainer.distributed
        if not context.enabled:
            return reduce_step_metrics(trainer, sums, counts, empty_buckets, include_counts=include_counts)

        # All ranks in this explicit phase use the same fixed tensor shape. The
        # expected single observation of gradient_accumulation_steps doubles as
        # a schema check. Its published value and count keep the stock slots.
        valid = fixed_schema(trainer, sums, counts, empty_buckets) == code and counts.get(PROOF_KEY) == 1.0
        host = [[float(sums.get(key, 0.0)), float(counts.get(key, 0))] for key in keys] if valid else [[0.0, 0.0]] * n_keys
        device = context.device
        if device.type == "cuda":
            pin_in, pin_out, gpu_buf, hp_stream, done_event = _get_buffers(device)
            pin_in.copy_(torch.tensor(host, dtype=torch.float64))
            with torch.cuda.stream(hp_stream):
                gpu_buf.copy_(pin_in, non_blocking=True)
                dist.all_reduce(gpu_buf, op=dist.ReduceOp.SUM)
                pin_out.copy_(gpu_buf, non_blocking=True)
                done_event.record(hp_stream)
            done_event.synchronize()
            result = pin_out.tolist()
        else:
            values = torch.tensor(host, dtype=torch.float64, device=device)
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
            result = values.tolist()
        if result[proof_index][1] != context.world_size:
            # The proof count is an exact integer. All ranks now use original
            # variable-schema collectives, discarding the provisional sum.
            counter["fallback"] += 1
            return context.reduce_metrics(sums, counts, include_counts=include_counts), True

        counter["fixed"] += 1
        output = {}
        for key, (total, count) in zip(keys, result, strict=True):
            if count > 0:
                output[key] = total / count
                if include_counts:
                    output[metric_count_key(key)] = count
        return output, False

    return reduce, counter


def install(trainer_module, architecture):
    native = inspect.unwrap(trainer_module.Trainer._train_step)
    if native.__globals__.get(REDUCE_IMPL) is not reduce_step_metrics or REDUCE_IMPL not in native.__code__.co_names:
        raise ValueError("One-collective metrics require the existing fixed-metric rewrite")
    replacement, counts = make_reducer(architecture)
    native.__globals__[REDUCE_IMPL] = replacement
    owner = os.getpid()

    @atexit.register
    def report():
        if os.getpid() == owner:
            print(
                f"E113_SINGLE_METRIC rank={os.getenv('RANK', '0')} "
                f"fixed={counts['fixed']} fallback={counts['fallback']}",
                flush=True,
            )
