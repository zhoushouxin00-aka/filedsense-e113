"""C width-32 attention with the existing dense QKV and output Linear layouts."""

import atexit
from collections import Counter
from functools import cache
import os

import torch

from ..ragged_attention.ops import _CompactAttention, compact_attention, native_compact_attention
from ..ragged_attention.triton_backward import first_vjp
from . import kernels


def _reference(qkv, bias, padding, lengths, offsets, rows, live, *, triton):
    compact = qkv.index_select(0, live)
    if triton:
        output = _CompactAttention.apply(compact, bias, padding, lengths, offsets, rows, False)
    else:
        output = native_compact_attention(compact, bias, padding, lengths)
    return output.new_zeros((len(qkv), 8, 32)).index_copy_(0, live, output)


class _FirstAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, bias, padding, upstream, lengths, offsets, rows, live, warps, counts):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(qkv, bias, padding, upstream, lengths, offsets, rows, live)
        ctx.warps = warps
        ctx.counts = counts
        return first_vjp(qkv, bias, padding, upstream.contiguous(), (lengths, offsets, ((32, rows),)),
                         key_bias_only=True, dense=True)

    @staticmethod
    def backward(ctx, qkv_direction, bias_direction, pad_direction):
        counts = ctx.counts
        if all(item is None for item in (qkv_direction, bias_direction, pad_direction)):
            if counts is not None:
                counts["second_no_direction"] += 1
            return (None,) * 10
        qkv, bias, padding, upstream, lengths, offsets, rows, live = ctx.saved_tensors
        directions = tuple(torch.zeros_like(value) if item is None else item.contiguous()
                           for value, item in zip((qkv, bias, padding), (qkv_direction, bias_direction, pad_direction),
                                                  strict=True))
        if torch.is_grad_enabled():
            leaves = tuple(value if value.requires_grad else value.detach().requires_grad_()
                           for value in (qkv, bias, padding, upstream))
            result = _reference(*leaves[:3], lengths, offsets, rows, live, triton=False)
            first = torch.autograd.grad(result, leaves[:3], leaves[3], create_graph=True)
            grads = torch.autograd.grad(first, leaves, directions, create_graph=True, allow_unused=True)
            if counts is not None:
                counts["second_higher_order"] += 1
        else:
            grads = kernels.second(qkv, bias, padding, upstream.contiguous(), *directions, lengths, rows,
                                   warps=ctx.warps)
            if counts is not None:
                counts["second_launched"] += 1
        return (*grads, None, None, None, None, None, None)


class _DenseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, bias, padding, lengths, offsets, rows, live, warps, counts):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(qkv, bias, padding, lengths, offsets, rows, live)
        ctx.warps = warps
        ctx.counts = counts
        return kernels.forward(qkv, bias, padding, lengths, rows)

    @staticmethod
    def backward(ctx, upstream):
        counts = ctx.counts
        if upstream is None:
            if counts is not None:
                counts["first_no_upstream"] += 1
            return (None,) * 9
        qkv, bias, padding, lengths, offsets, rows, live = ctx.saved_tensors
        dqkv, dbias, dpad = _FirstAdjoint.apply(qkv, bias, padding, upstream, lengths, offsets, rows, live,
                                              ctx.warps, counts)
        if counts is not None:
            counts["first_recorded" if torch.is_grad_enabled() else "first_terminal"] += 1
        return dqkv, dbias, dpad, None, None, None, None, None, None


@cache
def _supports_training_device(device):
    return torch.cuda.get_device_capability(device) == (12, 0)


def _input_miss(qkv, bias, padding, lengths, offsets, rows, live, verified_prefix):
    count = len(lengths)
    if not verified_prefix:
        return "prefix"
    if not qkv.is_cuda:
        return "device"
    if torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32:
        return "precision"
    if (count == 0 or qkv.numel() >= 2**31 or qkv.shape != (count * 32, 3, 8, 32)
            or bias.shape != (count, 32) or padding.shape != (2, 8, 32)):
        return "shape"
    if not all(value.device == qkv.device and value.dtype == torch.float32 and value.is_contiguous()
               and not value.is_conj() and not value.is_neg() and not value._is_zerotensor()
               for value in (qkv, bias, padding)):
        return "layout"
    if (live.device != qkv.device or live.dtype != torch.int64 or live.ndim != 1 or not live.is_contiguous()
            or not count <= live.numel() <= count * 32
            or not all(value.device == qkv.device and value.dtype == torch.int32 and value.is_contiguous()
                       and value.shape == (count,) for value in (lengths, offsets, rows))):
        return "metadata"
    return None


def attention(qkv, bias, padding, lengths, offsets, rows, live, *, verified_prefix=False, warps=4):
    """Return dense output with positive zero at all padded query positions."""
    if warps in (4, 8) and _input_miss(qkv, bias, padding, lengths, offsets, rows, live, verified_prefix) is None:
        return _DenseAttention.apply(qkv, bias, padding, lengths, offsets, rows, live, warps, None)
    output = compact_attention(qkv.index_select(0, live), bias, padding, lengths, offsets, rows,
                               verified=verified_prefix)
    return output.new_zeros((len(qkv), 8, 32)).index_copy_(0, live, output)


class _TrainingRunner:
    def __init__(self, second_warps):
        self.second_warps = second_warps
        self.counts = Counter()

    def miss(self, reason):
        self.counts["forward_attempted"] += 1
        self.counts[f"forward_fallback_{reason}"] += 1

    def __call__(self, qkv, bias, padding, lengths, offsets, rows, live, *, verified_prefix=False):
        reason = _input_miss(qkv, bias, padding, lengths, offsets, rows, live, verified_prefix)
        if reason is None:
            if not torch.is_grad_enabled():
                reason = "no_grad"
            elif not _supports_training_device(qkv.device):
                reason = "architecture"
        if reason is not None:
            self.miss(reason)
            return None
        self.counts["forward_attempted"] += 1
        result = _DenseAttention.apply(qkv, bias, padding, lengths, offsets, rows, live,
                                       self.second_warps, self.counts)
        self.counts["forward_launched"] += 1
        return result

    def report(self):
        counts = self.counts
        reasons = sorted((name, value) for name, value in counts.items() if name.startswith("forward_fallback_"))
        fields = [f"forward_attempted={counts['forward_attempted']}", f"forward_launched={counts['forward_launched']}",
                  f"forward_fallback={sum(value for _, value in reasons)}"]
        names = ("first_recorded", "first_terminal", "first_no_upstream", "second_launched", "second_higher_order",
                 "second_no_direction")
        fields.extend(f"{name}={counts[name]}" for name in names)
        fields.extend(f"{name}={value}" for name, value in reasons)
        print(f"E113_C_DENSE_W32 rank={os.getenv('RANK', '0')} " + " ".join(fields)
              + f" second_warps={self.second_warps}", flush=True)


def make_training_runner(*, second_warps=8, report=False):
    """Create a runner returning None so unsupported calls retain the caller's compact branch."""
    if second_warps not in (4, 8):
        raise ValueError("Dense W32 second derivative supports four or eight warps")
    runner = _TrainingRunner(second_warps)
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                runner.report()

    return runner
