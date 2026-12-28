"""Pack W32 prefix data directly into the ATen GEMM operand layouts."""

import torch
import triton
import triton.language as tl

from ..shape_routes import record


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


@triton.jit(do_not_specialize=("batch_count",))
def _prefix_planes(qkv, padding, lengths, output, batch_count, ADD_MASKED_ZERO: tl.constexpr):
    batch, plane_head = tl.program_id(0), tl.program_id(1)
    plane, head = plane_head // 8, plane_head % 8
    token = tl.arange(0, 32)
    channel = tl.arange(0, 32)
    live = token < tl.load(lengths + batch)
    offset = ((batch * 32 + token[:, None]) * 24 + plane_head) * 32 + channel[None, :]
    values = tl.load(qkv + offset, live[:, None], other=0.0)
    pad = tl.load(padding + (plane_head - 8) * 32 + channel, plane > 0, other=0.0)
    values = tl.where(live[:, None], values, pad[None, :])
    if ADD_MASKED_ZERO:
        # The adjoint of the two output masks adds the other branch's +0.
        values = values + 0.0
    tile = ((plane * batch_count + batch) * 8 + head) * 1024
    if plane == 1:
        tl.store(output + tile + channel[:, None] * 32 + token[None, :], tl.trans(values))
    else:
        tl.store(output + tile + token[:, None] * 32 + channel[None, :], values)


@triton.jit
def _gradient_plane(gradient, batch, head, token, channel, stride_b, stride_h, stride_t, stride_d):
    offset = batch * stride_b + head * stride_h + token[:, None] * stride_t + channel[None, :] * stride_d
    return tl.load(gradient + offset)


@triton.jit
def _unpack_adjoint(dq, dkt, dv, lengths, dqkv, dpad_rows,
                    qb, qh, qt, qd, kb, kh, kd, kt, vb, vh, vt, vd):
    batch, plane_head = tl.program_id(0), tl.program_id(1)
    plane, head = plane_head // 8, plane_head % 8
    token = tl.arange(0, 32)
    channel = tl.arange(0, 32)
    if plane == 0:
        source = _gradient_plane(dq, batch, head, token, channel, qb, qh, qt, qd)
    elif plane == 1:
        source = _gradient_plane(dkt, batch, head, token, channel, kb, kh, kt, kd)
    else:
        source = _gradient_plane(dv, batch, head, token, channel, vb, vh, vt, vd)
    live = token[:, None] < tl.load(lengths + batch)
    offset = ((batch * 32 + token[:, None]) * 24 + plane_head) * 32 + channel[None, :]
    tl.store(dqkv + offset, tl.where(live, source, 0.0))
    tl.store(dpad_rows + offset, tl.where(live, 0.0, source))


def eligible(qkv, padding, lengths):
    batch = lengths.numel()
    return (
        qkv.is_cuda and torch.version.git_version == _TORCH_COMMIT
        and not torch.is_autocast_enabled("cuda") and not torch.backends.cuda.matmul.allow_tf32
        and batch > 1 and qkv.shape == (batch * 32, 3, 8, 32) and qkv.numel() < 2**31
        and padding.shape == (2, 8, 32) and lengths.shape == (batch,) and lengths.dtype == torch.int32
        and lengths.device == qkv.device and lengths.is_contiguous()
        and all(type(x) in (torch.Tensor, torch.nn.Parameter) and x.dtype == torch.float32 and x.device == qkv.device
                and x.layout == torch.strided and x.is_contiguous() and not x.is_neg() and not x.is_conj()
                and not x._is_zerotensor() for x in (qkv, padding))
    )


def launch_prefix_planes(qkv, padding, lengths, *, add_masked_zero=False):
    batch = lengths.numel()
    packed = qkv.new_empty((3, batch, 8, 32, 32))
    _prefix_planes[(batch, 24)](qkv, padding, lengths, packed, batch, add_masked_zero,
                                num_warps=4, enable_fp_fusion=False)
    return packed.unbind(0)


def _eligible_adjoint(dq, dkt, dv, lengths):
    return all(
        type(value) is torch.Tensor and value.device == lengths.device and value.dtype == torch.float32
        and value.layout == torch.strided and value.shape == (lengths.numel(), 8, 32, 32)
        and not value.is_neg() and not value.is_conj() and not value._is_zerotensor()
        and sum((size - 1) * stride for size, stride in zip(value.shape, value.stride())) < 2**31
        for value in (dq, dkt, dv)
    )


def launch_unpack_adjoint(dq, dkt, dv, lengths):
    batch = lengths.numel()
    dqkv = dq.new_empty((batch * 32, 3, 8, 32))
    dpad_rows = torch.empty_like(dqkv)
    _unpack_adjoint[(batch, 24)](
        dq, dkt, dv, lengths, dqkv, dpad_rows, *dq.stride(), *dkt.stride(), *dv.stride(),
        num_warps=4, enable_fp_fusion=False,
    )
    return dqkv, dpad_rows


class _PrefixAdjointMasks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dq, dkt, dv, lengths, real):
        ctx.save_for_backward(lengths, real)
        return launch_unpack_adjoint(dq, dkt, dv, lengths)

    @staticmethod
    def backward(ctx, qkv_direction, pad_row_direction):
        lengths, real = ctx.saved_tensors
        # The consumer sums the padding rows and drops the Q plane. Its VJP
        # broadcasts the same K/V padding direction into each dense row.
        if not torch.is_grad_enabled() and pad_row_direction.stride() == (0, 256, 32, 1):
            padding = pad_row_direction[0, 1:]
            if eligible(qkv_direction, padding, lengths):
                q, kt, v = launch_prefix_planes(qkv_direction, padding, lengths, add_masked_zero=True)
                record("c_w32_prefix_pack", "B2", "custom_kernel", "dense_gemm_planes",
                       (qkv_direction, pad_row_direction, lengths))
                return q, kt, v, None, None
        live = real.flatten()[:, None, None, None]
        dense = torch.where(live, qkv_direction, 0.0) + torch.where(live, 0.0, pad_row_direction)
        q, k, v = dense.reshape(len(lengths), 32, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind()
        record("c_w32_prefix_pack", "B2", "native", "prefix_adjoint_pullback",
               (qkv_direction, pad_row_direction, lengths))
        return q, k.transpose(-1, -2), v, None, None


class _PrefixPlanes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, padding, lengths, real, fuse_adjoint):
        ctx.save_for_backward(lengths, real)
        ctx.fuse_adjoint = fuse_adjoint
        return launch_prefix_planes(qkv, padding, lengths)

    @staticmethod
    def backward(ctx, dq, dkt, dv):
        lengths, real = ctx.saved_tensors
        need_qkv, need_padding = ctx.needs_input_grad[:2]
        if ctx.fuse_adjoint and need_qkv and need_padding and _eligible_adjoint(dq, dkt, dv, lengths):
            dqkv, dpad_rows = _PrefixAdjointMasks.apply(dq, dkt, dv, lengths, real)
            record("c_w32_prefix_pack", "B1", "custom_kernel", "unpack_adjoint_masks", (dq, dkt, dv, lengths))
            return dqkv, dpad_rows.sum(0)[1:], None, None, None
        dqkv = dpad = None
        if need_qkv or need_padding:
            # Restore token-major rows before the original dim-0 FP32
            # padding reduction. Keeping the zero rows preserves its tree.
            joined = torch.stack((dq.transpose(1, 2), dkt.permute(0, 3, 1, 2), dv.transpose(1, 2)), dim=2)
            joined = joined.flatten(0, 1)
            live = real.flatten()[:, None, None, None]
            if need_qkv:
                dqkv = torch.where(live, joined, 0.0)
            if need_padding:
                dpad = torch.where(live, 0.0, joined).sum(0)[1:]
        return dqkv, dpad, None, None, None


def pack_prefix(qkv, padding, lengths, real, *, fuse_adjoint=False):
    result = _PrefixPlanes.apply(qkv, padding, lengths, real, fuse_adjoint)
    record("c_w32_prefix_pack", "F", "custom_kernel", "dense_gemm_planes", (qkv, padding, lengths))
    return result
