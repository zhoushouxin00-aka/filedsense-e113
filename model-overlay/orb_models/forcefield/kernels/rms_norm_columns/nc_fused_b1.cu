#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>

namespace {

template <bool NeedsInput>
__global__ __launch_bounds__(256) void rms_bwd_w256_partials_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ input4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int rows,
    float4* __restrict__ dx4,
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..63 (64 * float4 = 256 cols)
  const int ty = threadIdx.y;  // 0..3  (4 row lanes)
  const float4 g4 = weight4[tx];
  float4 acc_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float inv = 0.0f;
    float dot = 0.0f;

    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * 64 + tx;
      dy4 = grad4[off];
      x4 = input4[off];
      inv = inv_rms[r];

      const float ux = __fmul_rn(dy4.x, x4.x);
      const float uy = __fmul_rn(dy4.y, x4.y);
      const float uz = __fmul_rn(dy4.z, x4.z);
      const float uw = __fmul_rn(dy4.w, x4.w);

      acc_dg.x = __fadd_rn(acc_dg.x, __fmul_rn(ux, inv));
      acc_dg.y = __fadd_rn(acc_dg.y, __fmul_rn(uy, inv));
      acc_dg.z = __fadd_rn(acc_dg.z, __fmul_rn(uz, inv));
      acc_dg.w = __fadd_rn(acc_dg.w, __fmul_rn(uw, inv));

      if constexpr (NeedsInput) {
        dot = __fadd_rn(__fadd_rn(__fmul_rn(ux, g4.x), __fmul_rn(uy, g4.y)),
                        __fadd_rn(__fmul_rn(uz, g4.z), __fmul_rn(uw, g4.w)));
      }
    }

    if constexpr (NeedsInput) {
      #pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffff, dot, delta));
      }
      if ((tx & 31) == 0) {
        warp_dots[ty][tx >> 5] = dot;
      }
      __syncthreads();

      if (r < rows) {
        const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
        const float inv_sq = __fmul_rn(inv, inv);
        const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), inv_sq);
        float4 out4;
        out4.x = __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(x4.x, c2));
        out4.y = __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(x4.y, c2));
        out4.z = __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(x4.z, c2));
        out4.w = __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(x4.w, c2));
        dx4[static_cast<int64_t>(r) * 64 + tx] = out4;
      }
      __syncthreads();
    }
  }

  __shared__ float4 smem_dg[4][64];
  smem_dg[ty][tx] = acc_dg;
  __syncthreads();
  if (ty == 0) {
    float4 s01, s23, tot;
    s01.x = __fadd_rn(smem_dg[0][tx].x, smem_dg[1][tx].x);
    s01.y = __fadd_rn(smem_dg[0][tx].y, smem_dg[1][tx].y);
    s01.z = __fadd_rn(smem_dg[0][tx].z, smem_dg[1][tx].z);
    s01.w = __fadd_rn(smem_dg[0][tx].w, smem_dg[1][tx].w);
    s23.x = __fadd_rn(smem_dg[2][tx].x, smem_dg[3][tx].x);
    s23.y = __fadd_rn(smem_dg[2][tx].y, smem_dg[3][tx].y);
    s23.z = __fadd_rn(smem_dg[2][tx].z, smem_dg[3][tx].z);
    s23.w = __fadd_rn(smem_dg[2][tx].w, smem_dg[3][tx].w);
    tot.x = __fadd_rn(s01.x, s23.x);
    tot.y = __fadd_rn(s01.y, s23.y);
    tot.z = __fadd_rn(s01.z, s23.z);
    tot.w = __fadd_rn(s01.w, s23.w);
    partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = tot;
  }
}

template <bool NeedsInput>
__global__ __launch_bounds__(256) void rms_bwd_w1024_partials_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ input4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int rows,
    float4* __restrict__ dx4,
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..255 (256 * float4 = 1024 cols)
  const float4 g4 = weight4[tx];
  float4 acc_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ float warp_dots[8];

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const int64_t off = static_cast<int64_t>(r) * 256 + tx;
    const float4 dy4 = grad4[off];
    const float4 x4 = input4[off];
    const float inv = inv_rms[r];

    const float ux = __fmul_rn(dy4.x, x4.x);
    const float uy = __fmul_rn(dy4.y, x4.y);
    const float uz = __fmul_rn(dy4.z, x4.z);
    const float uw = __fmul_rn(dy4.w, x4.w);

    acc_dg.x = __fadd_rn(acc_dg.x, __fmul_rn(ux, inv));
    acc_dg.y = __fadd_rn(acc_dg.y, __fmul_rn(uy, inv));
    acc_dg.z = __fadd_rn(acc_dg.z, __fmul_rn(uz, inv));
    acc_dg.w = __fadd_rn(acc_dg.w, __fmul_rn(uw, inv));

    if constexpr (NeedsInput) {
      float dot = __fadd_rn(__fadd_rn(__fmul_rn(ux, g4.x), __fmul_rn(uy, g4.y)),
                            __fadd_rn(__fmul_rn(uz, g4.z), __fmul_rn(uw, g4.w)));
      #pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffff, dot, delta));
      }
      if ((tx & 31) == 0) {
        warp_dots[tx >> 5] = dot;
      }
      __syncthreads();

      float row_dot = (tx < 8) ? warp_dots[tx] : 0.0f;
      if (tx < 32) {
        #pragma unroll
        for (int delta = 4; delta > 0; delta >>= 1) {
          row_dot = __fadd_rn(row_dot, __shfl_down_sync(0xffffffff, row_dot, delta));
        }
        if (tx == 0) {
          warp_dots[0] = row_dot;
        }
      }
      __syncthreads();

      const float total_dot = warp_dots[0];
      const float inv_sq = __fmul_rn(inv, inv);
      const float c2 = __fmul_rn(__fmul_rn(total_dot, __fmul_rn(inv, 1.0f / 1024.0f)), inv_sq);
      float4 out4;
      out4.x = __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(x4.x, c2));
      out4.y = __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(x4.y, c2));
      out4.z = __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(x4.z, c2));
      out4.w = __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(x4.w, c2));
      dx4[off] = out4;
      __syncthreads();
    }
  }

  partials4[static_cast<int64_t>(blockIdx.x) * 256 + tx] = acc_dg;
}

__global__ __launch_bounds__(256) void reduce_float4_partials_kernel(
    const float4* __restrict__ partials4,
    int num_splits,
    int vec_cols,
    float4* __restrict__ out4) {
  const int vcol = blockIdx.x * 32 + threadIdx.x;
  const int wy = threadIdx.y;  // 0..7
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (vcol < vec_cols) {
    for (int s = wy; s < num_splits; s += 8) {
      const float4 v = partials4[static_cast<int64_t>(s) * vec_cols + vcol];
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
      acc.z = __fadd_rn(acc.z, v.z);
      acc.w = __fadd_rn(acc.w, v.w);
    }
  }
  __shared__ float4 smem[8][32];
  smem[wy][threadIdx.x] = acc;
  for (int offset = 4; offset > 0; offset >>= 1) {
    __syncthreads();
    if (wy < offset) {
      const float4 other = smem[wy + offset][threadIdx.x];
      acc = make_float4(__fadd_rn(acc.x, other.x), __fadd_rn(acc.y, other.y),
                        __fadd_rn(acc.z, other.z), __fadd_rn(acc.w, other.w));
      smem[wy][threadIdx.x] = acc;
    }
  }
  if (wy == 0 && vcol < vec_cols) {
    out4[vcol] = acc;
  }
}

__global__ __launch_bounds__(256) void col_sum_contiguous_partials_kernel(
    const float4* __restrict__ grad4,
    int rows,
    int vec_cols,
    int rows_per_split,
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int vcol = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = split * rows_per_split;
  const int row_end = min(rows, row_begin + rows_per_split);

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (vcol < vec_cols) {
    int r = row_begin + ty;
    for (; r + 12 < row_end; r += 16) {
      const float4 v0 = grad4[static_cast<int64_t>(r) * vec_cols + vcol];
      const float4 v1 = grad4[static_cast<int64_t>(r + 4) * vec_cols + vcol];
      const float4 v2 = grad4[static_cast<int64_t>(r + 8) * vec_cols + vcol];
      const float4 v3 = grad4[static_cast<int64_t>(r + 12) * vec_cols + vcol];
      const float4 s01 = make_float4(__fadd_rn(v0.x, v1.x), __fadd_rn(v0.y, v1.y),
                                     __fadd_rn(v0.z, v1.z), __fadd_rn(v0.w, v1.w));
      const float4 s23 = make_float4(__fadd_rn(v2.x, v3.x), __fadd_rn(v2.y, v3.y),
                                     __fadd_rn(v2.z, v3.z), __fadd_rn(v2.w, v3.w));
      acc.x = __fadd_rn(acc.x, __fadd_rn(s01.x, s23.x));
      acc.y = __fadd_rn(acc.y, __fadd_rn(s01.y, s23.y));
      acc.z = __fadd_rn(acc.z, __fadd_rn(s01.z, s23.z));
      acc.w = __fadd_rn(acc.w, __fadd_rn(s01.w, s23.w));
    }
    for (; r < row_end; r += 4) {
      const float4 v = grad4[static_cast<int64_t>(r) * vec_cols + vcol];
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
      acc.z = __fadd_rn(acc.z, v.z);
      acc.w = __fadd_rn(acc.w, v.w);
    }
  }

  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && vcol < vec_cols) {
    float4 s01, s23, tot;
    s01.x = __fadd_rn(smem[0][tx].x, smem[1][tx].x);
    s01.y = __fadd_rn(smem[0][tx].y, smem[1][tx].y);
    s01.z = __fadd_rn(smem[0][tx].z, smem[1][tx].z);
    s01.w = __fadd_rn(smem[0][tx].w, smem[1][tx].w);
    s23.x = __fadd_rn(smem[2][tx].x, smem[3][tx].x);
    s23.y = __fadd_rn(smem[2][tx].y, smem[3][tx].y);
    s23.z = __fadd_rn(smem[2][tx].z, smem[3][tx].z);
    s23.w = __fadd_rn(smem[2][tx].w, smem[3][tx].w);
    tot.x = __fadd_rn(s01.x, s23.x);
    tot.y = __fadd_rn(s01.y, s23.y);
    tot.z = __fadd_rn(s01.z, s23.z);
    tot.w = __fadd_rn(s01.w, s23.w);
    partials4[static_cast<int64_t>(split) * vec_cols + vcol] = tot;
  }
}

__global__ __launch_bounds__(256) void gather_rows_w256_kernel(
    const float4* __restrict__ src4,
    const int64_t* __restrict__ indices,
    int num_indices,
    float4* __restrict__ dst4) {
  const int tx = threadIdx.x;  // 0..63
  const int i = blockIdx.x * 4 + threadIdx.y;
  if (i >= num_indices) {
    return;
  }
  const int64_t src_row = indices[i];
  dst4[static_cast<int64_t>(i) * 64 + tx] = src4[src_row * 64 + tx];
}

__global__ __launch_bounds__(256) void injective_scatter_w256_kernel(
    const float4* __restrict__ grad4,
    const int64_t* __restrict__ indices,
    const int32_t* __restrict__ starts,
    int batch,
    int num_indices,
    float4* __restrict__ dst4) {
  const int tx = threadIdx.x;  // 0..63
  const int i = blockIdx.x * 4 + threadIdx.y;
  const int limit = (starts != nullptr) ? starts[batch] : num_indices;
  if (i >= limit) {
    return;
  }
  const int64_t dst_row = indices[i];
  dst4[dst_row * 64 + tx] = grad4[static_cast<int64_t>(i) * 64 + tx];
}

__global__ __launch_bounds__(64) void accumulate_tail_row0_w256_kernel(
    const float4* __restrict__ grad4,
    const int32_t* __restrict__ starts,
    int batch,
    int num_indices,
    float4* __restrict__ dst4) {
  const int used = starts[batch];
  if (used >= num_indices) {
    return;
  }
  const int tx = threadIdx.x;  // 0..63
  float4 acc = dst4[tx];
  for (int i = used; i < num_indices; ++i) {
    const float4 v = grad4[static_cast<int64_t>(i) * 64 + tx];
    acc.x = __fadd_rn(acc.x, v.x);
    acc.y = __fadd_rn(acc.y, v.y);
    acc.z = __fadd_rn(acc.z, v.z);
    acc.w = __fadd_rn(acc.w, v.w);
  }
  dst4[tx] = acc;
}

__global__ __launch_bounds__(256) void scaled_add_float4_kernel(
    const float4* __restrict__ skip4,
    const float4* __restrict__ delta4,
    const float* __restrict__ scale_ptr,
    int64_t vec_count,
    float4* __restrict__ out4) {
  const float s = *scale_ptr;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= vec_count) {
    return;
  }
  const float4 a = skip4[idx];
  const float4 b = delta4[idx];
  out4[idx] = make_float4(
      __fadd_rn(a.x, __fmul_rn(s, b.x)),
      __fadd_rn(a.y, __fmul_rn(s, b.y)),
      __fadd_rn(a.z, __fmul_rn(s, b.z)),
      __fadd_rn(a.w, __fmul_rn(s, b.w)));
}

std::tuple<at::Tensor, at::Tensor> rms_norm_backward(
    const at::Tensor& grad_out,
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    bool needs_input) {
  TORCH_CHECK(grad_out.is_cuda() && input.is_cuda() && weight.is_cuda() && inv_rms.is_cuda(),
              "rms_norm_backward requires CUDA tensors");
  TORCH_CHECK(grad_out.is_contiguous() && input.is_contiguous() && weight.is_contiguous() && inv_rms.is_contiguous(),
              "rms_norm_backward requires contiguous tensors");
  TORCH_CHECK(grad_out.scalar_type() == at::kFloat && input.scalar_type() == at::kFloat &&
              weight.scalar_type() == at::kFloat && inv_rms.scalar_type() == at::kFloat,
              "rms_norm_backward requires float32 tensors");
  TORCH_CHECK(grad_out.sizes() == input.sizes() && weight.dim() == 1, "mismatched shapes in rms_norm_backward");
  const int64_t width = weight.size(0);
  TORCH_CHECK(width == 256 || width == 1024, "rms_norm_backward supports width 256 or 1024");
  const int64_t rows = input.numel() / width;
  TORCH_CHECK(rows >= 1 && rows <= 524288 && inv_rms.numel() == rows, "invalid row count in rms_norm_backward");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(grad_out.const_data_ptr<float>()) % 16 == 0) &&
              (reinterpret_cast<uintptr_t>(input.const_data_ptr<float>()) % 16 == 0) &&
              (reinterpret_cast<uintptr_t>(weight.const_data_ptr<float>()) % 16 == 0),
              "16-byte alignment required in rms_norm_backward");

  const c10::cuda::CUDAGuard guard(input.device());
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

  at::Tensor dx = needs_input ? at::empty_like(input) : at::Tensor();
  auto dgamma = at::empty_like(weight);

  const int vec_cols = static_cast<int>(width / 4);
  if (width == 256) {
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 15) / 16)), 560);
    auto partials = at::empty({num_ctas, width}, input.options());
    const dim3 block(64, 4);
    const dim3 grid(static_cast<unsigned>(num_ctas));
    if (needs_input) {
      rms_bwd_w256_partials_kernel<true><<<grid, block, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.data_ptr<float>()),
          reinterpret_cast<float4*>(partials.data_ptr<float>()));
    } else {
      rms_bwd_w256_partials_kernel<false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          static_cast<int>(rows),
          nullptr,
          reinterpret_cast<float4*>(partials.data_ptr<float>()));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_float4_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_ctas,
        vec_cols,
        reinterpret_cast<float4*>(dgamma.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 3) / 4)), 280);
    auto partials = at::empty({num_ctas, width}, input.options());
    const dim3 block(256, 1);
    const dim3 grid(static_cast<unsigned>(num_ctas));
    if (needs_input) {
      rms_bwd_w1024_partials_kernel<true><<<grid, block, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.data_ptr<float>()),
          reinterpret_cast<float4*>(partials.data_ptr<float>()));
    } else {
      rms_bwd_w1024_partials_kernel<false><<<grid, block, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          static_cast<int>(rows),
          nullptr,
          reinterpret_cast<float4*>(partials.data_ptr<float>()));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_float4_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_ctas,
        vec_cols,
        reinterpret_cast<float4*>(dgamma.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dx, dgamma};
}

at::Tensor col_sum_fp32(const at::Tensor& grad_out) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "col_sum_fp32 requires contiguous CUDA float32 tensor");
  TORCH_CHECK(grad_out.dim() >= 2, "col_sum_fp32 requires at least 2D tensor");
  const int64_t cols = grad_out.size(-1);
  TORCH_CHECK(cols >= 4 && cols % 4 == 0, "col_sum_fp32 requires cols divisible by 4");
  const int64_t rows = grad_out.numel() / cols;
  const c10::cuda::CUDAGuard guard(grad_out.device());
  if (rows == 0) {
    return at::zeros({cols}, grad_out.options());
  }
  if (reinterpret_cast<uintptr_t>(grad_out.const_data_ptr<float>()) % 16 != 0) {
    return grad_out.reshape({rows, cols}).sum(0);
  }
  const auto stream = at::cuda::getCurrentCUDAStream(grad_out.get_device());
  const int vec_cols = static_cast<int>(cols / 4);
  const int x_blocks = (vec_cols + 63) / 64;
  const int max_splits = std::max<int>(1, 140 / x_blocks);
  const int target_splits = std::min<int>(max_splits, std::max<int>(1, static_cast<int>((rows + 511) / 512)));
  const int rows_per_split = static_cast<int>((rows + target_splits - 1) / target_splits);
  const int num_splits = static_cast<int>((rows + rows_per_split - 1) / rows_per_split);

  auto out = at::empty({cols}, grad_out.options());
  const dim3 block(64, 4);
  const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(num_splits));
  if (num_splits == 1) {
    col_sum_contiguous_partials_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
        static_cast<int>(rows),
        vec_cols,
        rows_per_split,
        reinterpret_cast<float4*>(out.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  auto partials = at::empty({num_splits, cols}, grad_out.options());
  col_sum_contiguous_partials_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
      static_cast<int>(rows),
      vec_cols,
      rows_per_split,
      reinterpret_cast<float4*>(partials.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  reduce_float4_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
      reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
      num_splits,
      vec_cols,
      reinterpret_cast<float4*>(out.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor injective_gather_w256_forward(const at::Tensor& src, const at::Tensor& indices) {
  TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.scalar_type() == at::kFloat &&
              src.dim() == 2 && src.size(1) == 256,
              "injective_gather_w256_forward requires [M, 256] contiguous CUDA float32");
  TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && indices.scalar_type() == at::kLong &&
              indices.dim() == 1,
              "injective_gather_w256_forward requires 1D int64 CUDA indices");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(src.const_data_ptr<float>()) % 16 == 0,
              "16-byte alignment required");
  const c10::cuda::CUDAGuard guard(src.device());
  const int64_t n = indices.size(0);
  auto out = at::empty({n, 256}, src.options());
  if (n == 0) {
    return out;
  }
  const auto stream = at::cuda::getCurrentCUDAStream(src.get_device());
  const dim3 block(64, 4);
  const dim3 grid(static_cast<unsigned>((n + 3) / 4));
  gather_rows_w256_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const float4*>(src.const_data_ptr<float>()),
      indices.const_data_ptr<int64_t>(),
      static_cast<int>(n),
      reinterpret_cast<float4*>(out.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor injective_gather_w256_backward(
    const at::Tensor& grad_out,
    const at::Tensor& indices,
    const std::optional<at::Tensor>& starts_opt,
    int64_t dense_rows) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat &&
              grad_out.dim() == 2 && grad_out.size(1) == 256,
              "injective_gather_w256_backward requires [N, 256] contiguous CUDA float32");
  TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && indices.scalar_type() == at::kLong &&
              indices.dim() == 1 && indices.size(0) == grad_out.size(0),
              "invalid indices in injective_gather_w256_backward");
  const c10::cuda::CUDAGuard guard(grad_out.device());
  auto out = at::zeros({dense_rows, 256}, grad_out.options());
  const int64_t n = indices.size(0);
  if (n == 0 || dense_rows == 0) {
    return out;
  }
  const auto stream = at::cuda::getCurrentCUDAStream(grad_out.get_device());
  const int32_t* starts_ptr = nullptr;
  int batch = 0;
  if (starts_opt.has_value() && starts_opt->defined()) {
    TORCH_CHECK(starts_opt->is_cuda() && starts_opt->is_contiguous() &&
                starts_opt->scalar_type() == at::kInt && starts_opt->dim() == 1 && starts_opt->size(0) >= 2,
                "invalid starts in injective_gather_w256_backward");
    starts_ptr = starts_opt->const_data_ptr<int32_t>();
    batch = static_cast<int>(starts_opt->size(0) - 1);
  }
  const dim3 block(64, 4);
  const dim3 grid(static_cast<unsigned>((n + 3) / 4));
  injective_scatter_w256_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
      indices.const_data_ptr<int64_t>(),
      starts_ptr,
      batch,
      static_cast<int>(n),
      reinterpret_cast<float4*>(out.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (starts_ptr != nullptr) {
    accumulate_tail_row0_w256_kernel<<<1, 64, 0, stream>>>(
        reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
        starts_ptr,
        batch,
        static_cast<int>(n),
        reinterpret_cast<float4*>(out.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

at::Tensor scaled_add_fp32(const at::Tensor& skip, const at::Tensor& delta, const at::Tensor& scale) {
  TORCH_CHECK(skip.is_cuda() && delta.is_cuda() && scale.is_cuda() &&
              skip.is_contiguous() && delta.is_contiguous() && scale.is_contiguous() &&
              skip.scalar_type() == at::kFloat && delta.scalar_type() == at::kFloat && scale.scalar_type() == at::kFloat &&
              skip.sizes() == delta.sizes() && scale.numel() == 1 && skip.numel() % 4 == 0,
              "invalid operands for scaled_add_fp32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(skip.const_data_ptr<float>()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(delta.const_data_ptr<float>()) % 16 == 0,
              "16-byte alignment required for scaled_add_fp32");
  const c10::cuda::CUDAGuard guard(skip.device());
  auto out = at::empty_like(skip);
  const int64_t vec_count = skip.numel() / 4;
  if (vec_count == 0) {
    return out;
  }
  const auto stream = at::cuda::getCurrentCUDAStream(skip.get_device());
  const unsigned blocks = static_cast<unsigned>((vec_count + 255) / 256);
  scaled_add_float4_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const float4*>(skip.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(delta.const_data_ptr<float>()),
      scale.const_data_ptr<float>(),
      vec_count,
      reinterpret_cast<float4*>(out.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

TORCH_LIBRARY(e113_nc_rms_norm_b1, m) {
  m.def("rms_norm_backward(Tensor grad_out, Tensor input, Tensor weight, Tensor inv_rms, bool needs_input) -> (Tensor, Tensor)");
  m.def("col_sum_fp32(Tensor grad_out) -> Tensor");
  m.def("injective_gather_w256_forward(Tensor src, Tensor indices) -> Tensor");
  m.def("injective_gather_w256_backward(Tensor grad_out, Tensor indices, Tensor? starts, int dense_rows) -> Tensor");
  m.def("scaled_add_fp32(Tensor skip, Tensor delta, Tensor scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(e113_nc_rms_norm_b1, CUDA, m) {
  m.impl("rms_norm_backward", TORCH_FN(rms_norm_backward));
  m.impl("col_sum_fp32", TORCH_FN(col_sum_fp32));
  m.impl("injective_gather_w256_forward", TORCH_FN(injective_gather_w256_forward));
  m.impl("injective_gather_w256_backward", TORCH_FN(injective_gather_w256_backward));
  m.impl("scaled_add_fp32", TORCH_FN(scaled_add_fp32));
}
