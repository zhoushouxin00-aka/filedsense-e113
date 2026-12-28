"""One dense adjoint write per center, edge or padding slot."""

import torch
import triton
import triton.language as tl


@triton.jit
def _positive_zero_add(value):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, 0f00000000;", constraints="=f,f",
        args=[value], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _joint_adjoint(center, edges, inverse, output, slots, width,
                   cs0, cs1, es0, es1, BLOCK_ROWS: tl.constexpr,
                   FEATURES: tl.constexpr, HAS_CENTER: tl.constexpr, HAS_EDGES: tl.constexpr):
    slot = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, FEATURES)
    row = slot // width
    is_center = slot % width == 0
    if HAS_CENTER:
        value = tl.load(center + row[:, None] * cs0 + col[None, :] * cs1,
                        mask=(slot < slots)[:, None] & is_center[:, None], other=0.0)
        if HAS_EDGES:
            value = _positive_zero_add(value)
    else:
        value = tl.full((BLOCK_ROWS, FEATURES), 0, tl.float32)
    if HAS_EDGES:
        edge = tl.load(inverse + slot, mask=slot < slots, other=-1)
        is_edge = edge >= 0
        edge_value = tl.load(edges + edge[:, None] * es0 + col[None, :] * es1,
                             mask=is_edge[:, None], other=0.0)
        value = tl.where(is_edge[:, None], _positive_zero_add(edge_value), value)
    tl.store(output + slot[:, None] * FEATURES + col[None, :], value,
             mask=(slot < slots)[:, None])


def launch_adjoint(center, edges, plan, config):
    feature_count = 256
    template = center if center is not None else edges
    slots = plan.rows * plan.width
    output = torch.empty((plan.rows, plan.width, feature_count),
                         dtype=template.dtype, device=template.device)
    center_strides = center.stride() if center is not None else (0, 0)
    edge_strides = edges.stride() if edges is not None else (0, 0)
    rows_per_program, warps = config
    with torch.cuda.device(template.device):
        _joint_adjoint[(triton.cdiv(slots, rows_per_program),)](
            template if center is None else center, template if edges is None else edges,
            plan.inverse, output, slots, plan.width, *center_strides, *edge_strides,
            rows_per_program, feature_count, center is not None, edges is not None,
            num_warps=warps, enable_fp_fusion=False,
        )
    return output
