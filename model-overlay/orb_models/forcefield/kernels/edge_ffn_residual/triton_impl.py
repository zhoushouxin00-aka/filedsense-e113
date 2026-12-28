"""Single-pass FP32 edge residual with two rounded arithmetic operations."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count"])
def _scaled_add(skip, delta, scale, out, count, block: tl.constexpr):
    position = tl.program_id(0) * block + tl.arange(0, block)
    active = position < count
    base = tl.load(skip + position, active, other=0.0)
    update = tl.load(delta + position, active, other=0.0)
    value = tl.inline_asm_elementwise(
        "{ .reg .f32 scaled; mul.rn.f32 scaled, $1, $2; add.rn.f32 $0, $3, scaled; }",
        constraints="=f,f,f,f", args=[tl.load(scale), update, base],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(out + position, value, active)


def launch(skip, delta, scale, config):
    output = torch.empty_like(skip)
    block, warps = config
    count = skip.numel()
    with torch.cuda.device(skip.device):
        _scaled_add[(triton.cdiv(count, block),)](
            skip, delta, scale, output, count, block, num_warps=warps, enable_fp_fusion=False)
    return output
