#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <vector>

#include "unpadded_c_attn_tf32.cuh"

namespace {

std::atomic<bool> g_c_unpadded_in_force_grad_b1{false};

void set_in_force_grad_b1(bool active) {
  g_c_unpadded_in_force_grad_b1.store(active, std::memory_order_relaxed);
}

constexpr float kDivisor = 5.656854248046875f;  // float(sqrt(32.0))
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float warp_reduce_max(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    float other = __shfl_xor_sync(kFullMask, val, mask);
    val = (val > other) ? val : other;
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val = __fadd_rn(val, __shfl_xor_sync(kFullMask, val, mask));
  }
  return val;
}

__device__ __forceinline__ float dot4_fma(const float4& a, const float4& b, float acc) {
  acc = __fmaf_rn(a.x, b.x, acc);
  acc = __fmaf_rn(a.y, b.y, acc);
  acc = __fmaf_rn(a.z, b.z, acc);
  acc = __fmaf_rn(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                     __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_sub(float4 a, float4 b) {
  return make_float4(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y),
                     __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
  return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y),
                     __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_scale(float4 a, float s) {
  return make_float4(__fmul_rn(a.x, s), __fmul_rn(a.y, s),
                     __fmul_rn(a.z, s), __fmul_rn(a.w, s));
}

__device__ __forceinline__ float f4_sum(float4 v) {
  return __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w));
}

bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<std::uintptr_t>(t.const_data_ptr<float>()) % 16 == 0;
}

at::Tensor prep_aligned16(const at::Tensor& t) {
  auto c = t.contiguous();
  if (!aligned16(c)) c = c.clone();
  return c;
}

// =============================================================================
// 1. Unpadded RMSNorm(256) Join F + B1 + B2 (Strict IEEE FP32, 0 cat/split)
// =============================================================================
__global__ __launch_bounds__(128) void c_rms_join_w256_fwd_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    float4* __restrict__ out4,
    float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float eps) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;  // 0..31
  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];

  const float4* src = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * 64)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
  const float4 x0 = src[lane];
  const float4 x1 = src[lane + 32];

  float sq = 0.0f;
  sq = __fmaf_rn(x0.x, x0.x, sq); sq = __fmaf_rn(x0.y, x0.y, sq);
  sq = __fmaf_rn(x0.z, x0.z, sq); sq = __fmaf_rn(x0.w, x0.w, sq);
  sq = __fmaf_rn(x1.x, x1.x, sq); sq = __fmaf_rn(x1.y, x1.y, sq);
  sq = __fmaf_rn(x1.z, x1.z, sq); sq = __fmaf_rn(x1.w, x1.w, sq);
  sq = warp_reduce_sum(sq);

  const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 256.0f), eps)));
  if (lane == 0) inv_rms[row] = inv;

  float4* dst = out4 + static_cast<int64_t>(row) * 64;
  dst[lane] = f4_mul(f4_scale(x0, inv), w0);
  dst[lane + 32] = f4_mul(f4_scale(x1, inv), w1);
}

template <bool NeedsWeight>
__global__ __launch_bounds__(256) void c_rms_split_w256_b1_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add1_4,
    const float4* __restrict__ edges_add2_4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const float4 g4 = weight4[tx];
  float4 acc_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float dot = 0.0f;

    if (r < total_rows) {
      dy4 = grad4[static_cast<int64_t>(r) * 64 + tx];
      x4 = (r < n_nodes)
          ? nodes4[static_cast<int64_t>(r) * 64 + tx]
          : edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      inv = inv_rms[r];
      const float4 ux = f4_mul(dy4, x4);
      if constexpr (NeedsWeight) {
        acc_dg = f4_add(acc_dg, f4_scale(ux, inv));
      }
      dot = f4_sum(f4_mul(ux, g4));
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot = __fadd_rn(dot, __shfl_down_sync(kFullMask, dot, delta));
    }
    if ((tx & 31) == 0) warp_dots[ty][tx >> 5] = dot;
    __syncthreads();

    if (r < total_rows) {
      const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
      const float inv_sq = __fmul_rn(inv, inv);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), inv_sq);
      float4 out4 = f4_sub(f4_mul(dy4, f4_scale(g4, inv)), f4_scale(x4, c2));
      if (r < n_nodes) {
        const int64_t n_off = static_cast<int64_t>(r) * 64 + tx;
        if (nodes_add4 != nullptr) out4 = f4_add(out4, nodes_add4[n_off]);
        d_nodes4[n_off] = out4;
      } else {
        const int64_t e_off = static_cast<int64_t>(r - n_nodes) * 64 + tx;
        if (edges_add1_4 != nullptr) out4 = f4_add(out4, edges_add1_4[e_off]);
        if (edges_add2_4 != nullptr) out4 = f4_add(out4, edges_add2_4[e_off]);
        d_edges4[e_off] = out4;
      }
    }
    __syncthreads();
  }

  if constexpr (NeedsWeight) {
    __shared__ float4 smem_dg[4][64];
    smem_dg[ty][tx] = acc_dg;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] =
          f4_add(f4_add(smem_dg[0][tx], smem_dg[1][tx]),
                 f4_add(smem_dg[2][tx], smem_dg[3][tx]));
    }
  }
}

template <bool NeedsU, bool NeedsX, bool NeedsW>
__global__ __launch_bounds__(256) void c_rms_split_w256_b2_kernel(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const float4* __restrict__ u4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float4* __restrict__ grad_u4,
    float4* __restrict__ grad_nodes4,
    float4* __restrict__ grad_edges4,
    float4* __restrict__ partials_w4) {
  constexpr float kInvD = 1.0f / 256.0f;
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const float4 w4 = weight4[tx];
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);

  __shared__ float sC[4][2];
  __shared__ float sAlpha[4][2];
  __shared__ float sBeta[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 d4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ur4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float c_part = 0.0f, a_part = 0.0f, b_part = 0.0f;

    if (r < total_rows) {
      d4 = (r < n_nodes)
          ? dir_nodes4[static_cast<int64_t>(r) * 64 + tx]
          : dir_edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      ur4 = u4[static_cast<int64_t>(r) * 64 + tx];
      x4 = (r < n_nodes)
          ? nodes4[static_cast<int64_t>(r) * 64 + tx]
          : edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      inv = inv_rms[r];
      s4 = f4_mul(ur4, w4);
      a_part = f4_sum(f4_mul(d4, x4));
      if constexpr (NeedsX) {
        c_part = f4_sum(f4_mul(x4, s4));
        b_part = f4_sum(f4_mul(d4, s4));
      }
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      a_part = __fadd_rn(a_part, __shfl_down_sync(kFullMask, a_part, delta));
      if constexpr (NeedsX) {
        c_part = __fadd_rn(c_part, __shfl_down_sync(kFullMask, c_part, delta));
        b_part = __fadd_rn(b_part, __shfl_down_sync(kFullMask, b_part, delta));
      }
    }
    if ((tx & 31) == 0) {
      const int wid = tx >> 5;
      sAlpha[ty][wid] = a_part;
      if constexpr (NeedsX) {
        sC[ty][wid] = c_part;
        sBeta[ty][wid] = b_part;
      }
    }
    __syncthreads();

    if (r < total_rows) {
      const float alpha = __fadd_rn(sAlpha[ty][0], sAlpha[ty][1]);
      const float inv2 = __fmul_rn(inv, inv);
      const float inv3_d = __fmul_rn(__fmul_rn(inv2, inv), kInvD);
      const float cross_bar = -__fmul_rn(inv3_d, alpha);

      if constexpr (NeedsU || NeedsW) {
        const float4 scaled_bar = f4_add(f4_scale(d4, inv), f4_scale(x4, cross_bar));
        if constexpr (NeedsU) {
          grad_u4[static_cast<int64_t>(r) * 64 + tx] = f4_mul(scaled_bar, w4);
        }
        if constexpr (NeedsW) {
          acc_dw = f4_add(acc_dw, f4_mul(scaled_bar, ur4));
        }
      }
      if constexpr (NeedsX) {
        const float c_val = __fadd_rn(sC[ty][0], sC[ty][1]);
        const float beta = __fadd_rn(sBeta[ty][0], sBeta[ty][1]);
        const float three_inv2_d = __fmul_rn(3.0f, __fmul_rn(inv2, kInvD));
        const float stat_coeff = __fsub_rn(beta, __fmul_rn(three_inv2_d, __fmul_rn(c_val, alpha)));
        const float4 inner = f4_add(
            f4_add(f4_scale(s4, alpha), f4_scale(d4, c_val)),
            f4_scale(x4, stat_coeff));
        const float4 gx = f4_scale(inner, -inv3_d);
        if (r < n_nodes) {
          grad_nodes4[static_cast<int64_t>(r) * 64 + tx] = gx;
        } else {
          grad_edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx] = gx;
        }
      }
    }
    __syncthreads();
  }

  if constexpr (NeedsW) {
    __shared__ float4 smem_dw[4][64];
    smem_dw[ty][tx] = acc_dw;
    __syncthreads();
    if (ty == 0) {
      partials_w4[static_cast<int64_t>(blockIdx.x) * 64 + tx] =
          f4_add(f4_add(smem_dw[0][tx], smem_dw[1][tx]),
                 f4_add(smem_dw[2][tx], smem_dw[3][tx]));
    }
  }
}

__global__ __launch_bounds__(256) void reduce_float4_partials_kernel(
    const float4* __restrict__ partials4,
    int num_splits,
    int vec_cols,
    float4* __restrict__ out4) {
  const int vcol = blockIdx.x * 32 + threadIdx.x;
  const int wy = threadIdx.y;  // 0..7
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (vcol < vec_cols) {
    for (int s = wy; s < num_splits; s += 8) {
      acc = f4_add(acc, partials4[static_cast<int64_t>(s) * vec_cols + vcol]);
    }
  }
  __shared__ float4 smem[8][32];
  smem[wy][threadIdx.x] = acc;
  for (int offset = 4; offset > 0; offset >>= 1) {
    __syncthreads();
    if (wy < offset) {
      acc = f4_add(acc, smem[wy + offset][threadIdx.x]);
      smem[wy][threadIdx.x] = acc;
    }
  }
  if (wy == 0 && vcol < vec_cols) out4[vcol] = acc;
}

__global__ __launch_bounds__(256) void c_join_rows_w256_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    float4* __restrict__ out4,
    int n_a,
    int total_rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  out4[static_cast<int64_t>(row) * 64 + tx] = (row < n_a)
      ? a4[static_cast<int64_t>(row) * 64 + tx]
      : b4[static_cast<int64_t>(row - n_a) * 64 + tx];
}

__global__ __launch_bounds__(256) void sum_heads8_kernel(
    const float* __restrict__ bias8,
    float* __restrict__ out_bias,
    int n_edges) {
  const int e = blockIdx.x * 256 + threadIdx.x;
  if (e >= n_edges) return;
  const float4 lo = *reinterpret_cast<const float4*>(bias8 + static_cast<int64_t>(e) * 8);
  const float4 hi = *reinterpret_cast<const float4*>(bias8 + static_cast<int64_t>(e) * 8 + 4);
  out_bias[e] = __fadd_rn(f4_sum(lo), f4_sum(hi));
}

__global__ __launch_bounds__(256) void c_bias_residual_inplace_kernel(
    float4* __restrict__ gemm4,
    const float4* __restrict__ bias4,
    const float4* __restrict__ skip4,
    int vec_cols,
    int vec_mask,
    int64_t total_vec) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_vec) return;
  const int vcol = (vec_mask >= 0)
      ? static_cast<int>(idx & vec_mask)
      : static_cast<int>(idx % vec_cols);
  gemm4[idx] = f4_add(skip4[idx], f4_add(gemm4[idx], bias4[vcol]));
}

__global__ __launch_bounds__(256) void c_bias_split_edge_residual_w256_kernel(
    const float4* __restrict__ raw_out4,
    const float4* __restrict__ bias4,
    const float4* __restrict__ edges4,
    float4* __restrict__ nd4,
    float4* __restrict__ edges_next4,
    int n_nodes,
    int total_rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const float4 b = bias4[tx];
  const float4 v = f4_add(raw_out4[static_cast<int64_t>(row) * 64 + tx], b);
  if (row < n_nodes) {
    nd4[static_cast<int64_t>(row) * 64 + tx] = v;
  } else {
    const int64_t e_off = static_cast<int64_t>(row - n_nodes) * 64 + tx;
    edges_next4[e_off] = f4_add(edges4[e_off], v);
  }
}

__global__ __launch_bounds__(256) void c_col_sum_contiguous_partials_kernel(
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
      acc = f4_add(acc, f4_add(f4_add(v0, v1), f4_add(v2, v3)));
    }
    for (; r < row_end; r += 4) {
      acc = f4_add(acc, grad4[static_cast<int64_t>(r) * vec_cols + vcol]);
    }
  }

  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && vcol < vec_cols) {
    partials4[static_cast<int64_t>(split) * vec_cols + vcol] =
        f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
  }
}

struct Ptr15 {
  const float4* p[15];
};

__global__ __launch_bounds__(256) void c_pack15_w256_kernel(
    Ptr15 src,
    float4* __restrict__ dst4,
    int rows) {
  const int tx = threadIdx.x;  // 0..63
  const int b = blockIdx.x;    // 0..14
  const int row = blockIdx.y * 4 + threadIdx.y;
  if (row >= rows) return;
  dst4[(static_cast<int64_t>(row) * 15 + b) * 64 + tx] =
      src.p[b][static_cast<int64_t>(row) * 64 + tx];
}

__global__ __launch_bounds__(256) void c_add_slice_silu_fwd_kernel(
    const float4* __restrict__ p_init4,
    int block_idx,
    const float4* __restrict__ p_msg4,
    float4* __restrict__ hidden4,
    float4* __restrict__ preact4,
    int rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;
  const int64_t off256 = static_cast<int64_t>(row) * 64 + tx;
  const int64_t off3840 = (static_cast<int64_t>(row) * 15 + block_idx) * 64 + tx;
  const float4 pre = f4_add(p_init4[off3840], p_msg4[off256]);
  float4 hid;
  hid.x = __fdiv_rn(pre.x, __fadd_rn(1.0f, expf(-pre.x)));
  hid.y = __fdiv_rn(pre.y, __fadd_rn(1.0f, expf(-pre.y)));
  hid.z = __fdiv_rn(pre.z, __fadd_rn(1.0f, expf(-pre.z)));
  hid.w = __fdiv_rn(pre.w, __fadd_rn(1.0f, expf(-pre.w)));
  preact4[off256] = pre;
  hidden4[off256] = hid;
}

__global__ __launch_bounds__(256) void c_add_slice_w256_kernel(
    const float4* __restrict__ stacked4,
    int block_idx,
    const float4* __restrict__ other4,
    float4* __restrict__ out4,
    int rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;
  const int64_t off256 = static_cast<int64_t>(row) * 64 + tx;
  const int64_t off3840 = (static_cast<int64_t>(row) * 15 + block_idx) * 64 + tx;
  out4[off256] = f4_add(stacked4[off3840], other4[off256]);
}

__device__ __forceinline__ float c_exact_sigmoid(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float c_silu_b1_scalar(float x, float g) {
  const float s = c_exact_sigmoid(x);
  const float comp = __fsub_rn(1.0f, s);
  const float factor = __fadd_rn(1.0f, __fmul_rn(x, comp));
  return __fmul_rn(__fmul_rn(g, s), factor);
}

__global__ __launch_bounds__(256) void c_silu_first_vec4_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ G,
    float4* __restrict__ DX,
    int64_t n4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n4) return;
  const float4 x = X[i];
  const float4 g = G[i];
  DX[i] = make_float4(
      c_silu_b1_scalar(x.x, g.x),
      c_silu_b1_scalar(x.y, g.y),
      c_silu_b1_scalar(x.z, g.z),
      c_silu_b1_scalar(x.w, g.w));
}

template <bool kNeedsX, bool kNeedsUp>
__device__ __forceinline__ void c_silu_b2_scalar(
    float x, float g, float v, float& dx, float& dg) {
  const float s = c_exact_sigmoid(x);
  const float comp = __fsub_rn(1.0f, s);
  const float factor = __fadd_rn(1.0f, __fmul_rn(x, comp));
  const float toward_product = __fmul_rn(v, factor);
  if constexpr (kNeedsUp) {
    dg = __fmul_rn(toward_product, s);
  }
  if constexpr (kNeedsX) {
    const float toward_factor = __fmul_rn(v, __fmul_rn(g, s));
    const float direct = __fmul_rn(toward_factor, comp);
    const float from_product = __fmul_rn(toward_product, g);
    const float from_factor = -__fmul_rn(toward_factor, x);
    const float toward_sigmoid = __fadd_rn(from_factor, from_product);
    const float via_sigmoid = __fmul_rn(__fmul_rn(toward_sigmoid, comp), s);
    dx = __fadd_rn(direct, via_sigmoid);
  }
}

template <bool kNeedsX, bool kNeedsUp>
__global__ __launch_bounds__(256) void c_silu_second_vec4_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ G,
    const float4* __restrict__ V,
    float4* __restrict__ DX,
    float4* __restrict__ DG,
    int64_t n4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n4) return;
  const float4 x = X[i];
  const float4 v = V[i];
  const float4 g = kNeedsX ? G[i] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dx = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg = make_float4(0.f, 0.f, 0.f, 0.f);
  c_silu_b2_scalar<kNeedsX, kNeedsUp>(x.x, g.x, v.x, dx.x, dg.x);
  c_silu_b2_scalar<kNeedsX, kNeedsUp>(x.y, g.y, v.y, dx.y, dg.y);
  c_silu_b2_scalar<kNeedsX, kNeedsUp>(x.z, g.z, v.z, dx.z, dg.z);
  c_silu_b2_scalar<kNeedsX, kNeedsUp>(x.w, g.w, v.w, dx.w, dg.w);
  if constexpr (kNeedsX) DX[i] = dx;
  if constexpr (kNeedsUp) DG[i] = dg;
}

template <bool kWritePacked, bool kWriteResidual, bool kHasBaseline>
__global__ __launch_bounds__(256) void c_reverse_prepare_w256_kernel(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    float4* __restrict__ packed4,
    float4* __restrict__ residual4,
    int rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;
  const bool active = (cutoff[row] > 0.0f);
  const float4 direct = active
      ? edges4[static_cast<int64_t>(row) * 64 + tx]
      : make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (kWritePacked) {
    const bool is_valid = valid[row];
    const int64_t opp = is_valid ? reverse[row] : 0;
    const bool opp_active = is_valid && (cutoff[opp] > 0.0f);
    const float4 refl = opp_active
        ? edges4[opp * 64 + tx]
        : make_float4(0.f, 0.f, 0.f, 0.f);
    const int64_t dst_base = static_cast<int64_t>(row) * 128 + tx;
    packed4[dst_base] = direct;
    packed4[dst_base + 64] = refl;
  }
  if constexpr (kWriteResidual) {
    const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
    residual4[r_off] = kHasBaseline ? f4_add(baseline4[r_off], direct) : direct;
  }
}

template <bool kHasPacked, bool kHasResidual>
__global__ __launch_bounds__(256) void c_reverse_transpose_w256_kernel(
    const float4* __restrict__ packed_grad4,
    const float4* __restrict__ residual_grad4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    float4* __restrict__ edge_grad4,
    int rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;
  float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
  if (cutoff[row] > 0.0f) {
    const float4 rg = kHasResidual
        ? residual_grad4[static_cast<int64_t>(row) * 64 + tx]
        : make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (kHasPacked) {
      const float4 dg = packed_grad4[static_cast<int64_t>(row) * 128 + tx];
      float4 refg = valid[row]
          ? packed_grad4[reverse[row] * 128 + 64 + tx]
          : make_float4(0.f, 0.f, 0.f, 0.f);
      if (refg.x == 0.0f) refg.x = 0.0f;
      if (refg.y == 0.0f) refg.y = 0.0f;
      if (refg.z == 0.0f) refg.z = 0.0f;
      if (refg.w == 0.0f) refg.w = 0.0f;
      eg = kHasResidual ? f4_add(f4_add(rg, dg), refg) : f4_add(dg, refg);
    } else {
      eg = rg;
    }
  }
  edge_grad4[static_cast<int64_t>(row) * 64 + tx] = eg;
}

// =============================================================================
// 2. Unpadded C Varlen Attention Forward (Writes context [N+E, 256] + CSR P)
// =============================================================================
template <int kTiles>
__global__ void __launch_bounds__(128, (kTiles == 1 ? 6 : (kTiles == 2 ? 3 : 2))) c_attn_fwd_small_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P,
    int n_nodes,
    int start_ord) {
  constexpr int kMaxW = kTiles * 32;
  alignas(16) __shared__ float sK[kMaxW][36];
  alignas(16) __shared__ float sV[kMaxW][36];
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sWarpP[16][kMaxW + 4];
  __shared__ int sTok[kMaxW];
  __shared__ float sBias[kMaxW];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) {
        sTok[0] = c;
        sBias[0] = 0.0f;
      } else {
        const int e = csr_edges[row_start + tid - 1];
        sTok[tid] = n_nodes + e;
        sBias[tid] = log_cutoff[e];
      }
    } else {
      sTok[tid] = -1;
      sBias[tid] = 0.0f;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < kMaxW; rr += 4) {
    if (rr < L) {
      const int64_t t = sTok[rr];
      sK[rr][lane] = qkv[t * 768 + 256 + h * 32 + lane];
      sV[rr][lane] = qkv[t * 768 + 512 + h * 32 + lane];
    } else {
      sK[rr][lane] = 0.0f;
      sV[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  for (int q_base = 0; q_base < L; q_base += 16) {
    const int i_base = q_base + w4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = w4 + r;
      const int q_idx = q_base + row;
      sQ[row][lane] = (q_idx < L)
          ? qkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane]
          : 0.0f;
    }
    __syncthreads();

    float logits[4][kTiles];
    #pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      const int j = tile * 32 + lane;
      if (j < L) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int d = 0; d < 32; d += 4) {
          const float4 kj4 = *reinterpret_cast<const float4*>(&sK[j][d]);
          s0 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s0);
          s1 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s1);
          s2 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s2);
          s3 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s3);
        }
        const float bj = sBias[j];
        logits[0][tile] = __fadd_rn(__fdiv_rn(s0, kDivisor), bj);
        logits[1][tile] = __fadd_rn(__fdiv_rn(s1, kDivisor), bj);
        logits[2][tile] = __fadd_rn(__fdiv_rn(s2, kDivisor), bj);
        logits[3][tile] = __fadd_rn(__fdiv_rn(s3, kDivisor), bj);
      } else {
        logits[0][tile] = logits[1][tile] = logits[2][tile] = logits[3][tile] = -INFINITY;
      }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int q_idx = i_base + r;
      if (q_idx < L) {
        float lmax = -INFINITY;
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
          if (logits[r][tile] > lmax) lmax = logits[r][tile];
        }
        const float rmax = warp_reduce_max(lmax);

        float exps[kTiles];
        float lsum = 0.0f;
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
          const int j = tile * 32 + lane;
          const float e = (j < L) ? expf(__fsub_rn(logits[r][tile], rmax)) : 0.0f;
          exps[tile] = e;
          lsum = __fadd_rn(lsum, e);
        }
        const float rsum = warp_reduce_sum(lsum);

        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
          const int j = tile * 32 + lane;
          if (j < L) {
            const float pv = __fdiv_rn(exps[tile], rsum);
            sWarpP[w4 + r][j] = pv;
            P[row_off + j] = pv;
          } else {
            sWarpP[w4 + r][j] = 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
          sWarpP[w4 + r][tile * 32 + lane] = 0.0f;
        }
      }
    }
    __syncthreads();

    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (int col = 0; col < L; col += 4) {
      const float4 p0 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 0][col]);
      const float4 p1 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 1][col]);
      const float4 p2 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 2][col]);
      const float4 p3 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 3][col]);
      const float4 v4 = make_float4(
          sV[col + 0][lane], sV[col + 1][lane], sV[col + 2][lane], sV[col + 3][lane]);
      o0 = dot4_fma(p0, v4, o0);
      o1 = dot4_fma(p1, v4, o1);
      o2 = dot4_fma(p2, v4, o2);
      o3 = dot4_fma(p3, v4, o3);
    }

    if (i_base + 0 < L) out[(static_cast<int64_t>(sTok[i_base + 0]) * 8 + h) * 32 + lane] = o0;
    if (i_base + 1 < L) out[(static_cast<int64_t>(sTok[i_base + 1]) * 8 + h) * 32 + lane] = o1;
    if (i_base + 2 < L) out[(static_cast<int64_t>(sTok[i_base + 2]) * 8 + h) * 32 + lane] = o2;
    if (i_base + 3 < L) out[(static_cast<int64_t>(sTok[i_base + 3]) * 8 + h) * 32 + lane] = o3;
    __syncthreads();
  }
}

__global__ void __launch_bounds__(128, 5) c_attn_fwd_streaming_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P,
    int n_nodes) {
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpP[16][36];
  __shared__ int sQTok[16];
  __shared__ int sKTok[32];
  __shared__ float sBias[32];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_block * 16 >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sQ[w4 + r][lane] = (t_q >= 0) ? qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane] : 0.0f;
  }
  __syncthreads();

  float rmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    if (tile_base + lane < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float l = __fadd_rn(__fdiv_rn(s[r], kDivisor), bj);
        if (l > rmax[r]) rmax[r] = l;
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rmax[r] = warp_reduce_max(rmax[r]);

  float rsum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    if (tile_base + lane < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          rsum[r] = __fadd_rn(rsum[r], expf(__fsub_rn(__fadd_rn(__fdiv_rn(s[r], kDivisor), bj), rmax[r])));
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rsum[r] = warp_reduce_sum(rsum[r]);

  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    float p_lane[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s[r], kDivisor), bj), rmax[r])), rsum[r]);
          p_lane[r] = pv;
          P[p_head_base + static_cast<int64_t>(i_base + r) * L + j] = pv;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane] = (t_v >= 0) ? qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    sWarpP[w4 + 0][lane] = p_lane[0];
    sWarpP[w4 + 1][lane] = p_lane[1];
    sWarpP[w4 + 2][lane] = p_lane[2];
    sWarpP[w4 + 3][lane] = p_lane[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 p0 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 0][col]);
      const float4 p1 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 1][col]);
      const float4 p2 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 2][col]);
      const float4 p3 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 3][col]);
      const float4 v4 = make_float4(
          sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      o0 = dot4_fma(p0, v4, o0);
      o1 = dot4_fma(p1, v4, o1);
      o2 = dot4_fma(p2, v4, o2);
      o3 = dot4_fma(p3, v4, o3);
    }
    __syncthreads();
  }

  if (i_base + 0 < L) out[(static_cast<int64_t>(sQTok[w4 + 0]) * 8 + h) * 32 + lane] = o0;
  if (i_base + 1 < L) out[(static_cast<int64_t>(sQTok[w4 + 1]) * 8 + h) * 32 + lane] = o1;
  if (i_base + 2 < L) out[(static_cast<int64_t>(sQTok[w4 + 2]) * 8 + h) * 32 + lane] = o2;
  if (i_base + 3 < L) out[(static_cast<int64_t>(sQTok[w4 + 3]) * 8 + h) * 32 + lane] = o3;
}

// =============================================================================
// 3. Unpadded C Varlen Attention B1:
//    - Single-CTA Fused W32 (1..32, reads CSR P, writes CSR dP/dL if SaveB2)
//    - General Streaming Pass 1 + Pass 2 (>=33, arbitrary L, 0 spill, 0 atomics)
// =============================================================================
template <bool kSaveB2>
__global__ void __launch_bounds__(128, 3) c_attn_b1_w32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sK[32][36];
  alignas(16) __shared__ float sV[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sP[32][36];
  alignas(16) __shared__ float sDS[32][36];
  __shared__ float sBiasAcc[4][33];
  __shared__ int sTok[32];
  __shared__ int sEdge[32];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  sBiasAcc[warp][lane] = 0.0f;
  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sEdge[0] = -1;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sEdge[tid] = e;
    }
  } else if (tid < 32) {
    sTok[tid] = -1;
    sEdge[tid] = -1;
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < 32; rr += 4) {
    if (rr < L) {
      const int64_t t = sTok[rr];
      sQ[rr][lane] = qkv[t * 768 + h * 32 + lane];
      sK[rr][lane] = qkv[t * 768 + 256 + h * 32 + lane];
      sV[rr][lane] = qkv[t * 768 + 512 + h * 32 + lane];
      sG[rr][lane] = grad_out[(t * 8 + h) * 32 + lane];
    } else {
      sQ[rr][lane] = sK[rr][lane] = sV[rr][lane] = sG[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  const bool j_ok = (lane < L);
  float bias_acc = 0.0f;
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L) {
      float dp = 0.0f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        dp = dot4_fma(*reinterpret_cast<const float4*>(&sG[q_idx][d]),
                      *reinterpret_cast<const float4*>(&sV[lane][d]), dp);
      }
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
      const float pv = j_ok ? P[row_off + lane] : 0.0f;
      const float rdot = warp_reduce_sum(j_ok ? __fmul_rn(pv, dp) : 0.0f);
      const float dl = j_ok ? __fmul_rn(pv, __fsub_rn(dp, rdot)) : 0.0f;
      const float ds = __fdiv_rn(dl, kDivisor);
      sP[q_idx][lane] = pv;
      sDS[q_idx][lane] = ds;
      if (j_ok) {
        bias_acc = __fadd_rn(bias_acc, dl);
        if constexpr (kSaveB2) {
          dP_out[row_off + lane] = dp;
          dL_out[row_off + lane] = dl;
        }
      }
    } else {
      sP[q_idx][lane] = 0.0f;
      sDS[q_idx][lane] = 0.0f;
    }
  }
  sBiasAcc[warp][lane] = bias_acc;
  __syncthreads();

  if (warp == 0 && lane >= 1 && lane < L) {
    const float bsum = __fadd_rn(
        __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]),
        __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]));
    d_bias8[static_cast<int64_t>(sEdge[lane]) * 8 + h] = bsum;
  }

  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L) {
      float dq = 0.0f;
      #pragma unroll
      for (int col = 0; col < 32; col += 4) {
        const float4 ds4 = *reinterpret_cast<const float4*>(&sDS[q_idx][col]);
        const float4 k4 = make_float4(
            sK[col + 0][lane], sK[col + 1][lane], sK[col + 2][lane], sK[col + 3][lane]);
        dq = dot4_fma(ds4, k4, dq);
      }
      dqkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane] = dq;
    }
  }

  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;
  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);

  for (int ii = 0; ii < L; ++ii) {
    const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
    const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
    const float4 ds4 = *reinterpret_cast<const float4*>(&sDS[ii][sub_j * 4]);
    const float4 p4  = *reinterpret_cast<const float4*>(&sP[ii][sub_j * 4]);

    dk0.x = __fmaf_rn(ds4.x, q2.x, dk0.x); dk0.y = __fmaf_rn(ds4.x, q2.y, dk0.y);
    dk1.x = __fmaf_rn(ds4.y, q2.x, dk1.x); dk1.y = __fmaf_rn(ds4.y, q2.y, dk1.y);
    dk2.x = __fmaf_rn(ds4.z, q2.x, dk2.x); dk2.y = __fmaf_rn(ds4.z, q2.y, dk2.y);
    dk3.x = __fmaf_rn(ds4.w, q2.x, dk3.x); dk3.y = __fmaf_rn(ds4.w, q2.y, dk3.y);

    dv0.x = __fmaf_rn(p4.x, g2.x, dv0.x);  dv0.y = __fmaf_rn(p4.x, g2.y, dv0.y);
    dv1.x = __fmaf_rn(p4.y, g2.x, dv1.x);  dv1.y = __fmaf_rn(p4.y, g2.y, dv1.y);
    dv2.x = __fmaf_rn(p4.z, g2.x, dv2.x);  dv2.y = __fmaf_rn(p4.z, g2.y, dv2.y);
    dv3.x = __fmaf_rn(p4.w, g2.x, dv3.x);  dv3.y = __fmaf_rn(p4.w, g2.y, dv3.y);
  }

  const float2 dks[4] = {dk0, dk1, dk2, dk3};
  const float2 dvs[4] = {dv0, dv1, dv2, dv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = sub_j * 4 + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&dqkv[base + 256]) = dks[r];
      *reinterpret_cast<float2*>(&dqkv[base + 512]) = dvs[r];
    }
  }
}

template <bool kSaveB2>
__global__ void __launch_bounds__(256, 2) c_attn_b1_w64_fused_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord) {
  // 256 threads (8 warps, 2 queries/warp, 16 accumulators/thread), 31.0 KB smem -> 2 CTAs/SM, 0 spills!
  alignas(16) __shared__ float sK[64][36];
  alignas(16) __shared__ float sV[64][36];
  alignas(16) __shared__ float sQ[16][36];  // reused as [8][64] sBiasAcc after q_base loop
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sP[16][64];
  alignas(16) __shared__ float sDS[16][64];
  __shared__ int sTok[64];
  __shared__ int sEdge[64];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;           // 0..31
  const int w2 = warp * 2;             // 0, 2, ..., 14
  const int tile_id = tid >> 7;        // 0 -> keys 0..31, 1 -> keys 32..63
  const int sub_j = (tid & 127) >> 4;  // 0..7 -> 4 keys
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30 -> 2 dims
  const int key_off = tile_id * 32 + sub_j * 4;

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sEdge[0] = -1;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sEdge[tid] = e;
    }
  } else if (tid < 64) {
    sTok[tid] = -1;
    sEdge[tid] = -1;
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < 64; rr += 8) {
    if (rr < L) {
      const int64_t t = sTok[rr];
      sK[rr][lane] = qkv[t * 768 + 256 + h * 32 + lane];
      sV[rr][lane] = qkv[t * 768 + 512 + h * 32 + lane];
    } else {
      sK[rr][lane] = 0.0f;
      sV[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);

  const bool j1_ok = (32 + lane < L);
  float bias_acc0 = 0.0f;
  float bias_acc1 = 0.0f;

  for (int q_base = 0; q_base < L; q_base += 16) {
    const int i_base = q_base + w2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      if (q_idx < L) {
        const int64_t t = sTok[q_idx];
        sQ[w2 + r][lane] = qkv[t * 768 + h * 32 + lane];
        sG[w2 + r][lane] = grad_out[(t * 8 + h) * 32 + lane];
      } else {
        sQ[w2 + r][lane] = 0.0f;
        sG[w2 + r][lane] = 0.0f;
      }
    }
    __syncthreads();

    float dp_t0[2] = {0.f, 0.f};
    #pragma unroll
    for (int d = 0; d < 32; d += 4) {
      const float4 vj4 = *reinterpret_cast<const float4*>(&sV[lane][d]);
      dp_t0[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 0][d]), vj4, dp_t0[0]);
      dp_t0[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 1][d]), vj4, dp_t0[1]);
    }

    float dp_t1[2] = {0.f, 0.f};
    if (j1_ok) {
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 vj4 = *reinterpret_cast<const float4*>(&sV[32 + lane][d]);
        dp_t1[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 0][d]), vj4, dp_t1[0]);
        dp_t1[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 1][d]), vj4, dp_t1[1]);
      }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      float pv0 = 0.f, pv1 = 0.f, ds0 = 0.f, ds1 = 0.f;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        pv0 = P[row_off + lane];
        pv1 = j1_ok ? P[row_off + 32 + lane] : 0.0f;
        float lsum = __fmul_rn(pv0, dp_t0[r]);
        if (j1_ok) lsum = __fmaf_rn(pv1, dp_t1[r], lsum);
        const float rdot = warp_reduce_sum(lsum);
        const float dl0 = __fmul_rn(pv0, __fsub_rn(dp_t0[r], rdot));
        const float dl1 = j1_ok ? __fmul_rn(pv1, __fsub_rn(dp_t1[r], rdot)) : 0.0f;
        ds0 = __fdiv_rn(dl0, kDivisor);
        ds1 = __fdiv_rn(dl1, kDivisor);
        bias_acc0 = __fadd_rn(bias_acc0, dl0);
        if (j1_ok) bias_acc1 = __fadd_rn(bias_acc1, dl1);
        if constexpr (kSaveB2) {
          dP_out[row_off + lane] = dp_t0[r];
          dL_out[row_off + lane] = dl0;
          if (j1_ok) {
            dP_out[row_off + 32 + lane] = dp_t1[r];
            dL_out[row_off + 32 + lane] = dl1;
          }
        }
      }
      sP[w2 + r][lane] = pv0;
      sP[w2 + r][32 + lane] = pv1;
      sDS[w2 + r][lane] = ds0;
      sDS[w2 + r][32 + lane] = ds1;
    }
    __syncthreads();

    float dq0 = 0.f, dq1 = 0.f;
    #pragma unroll 4
    for (int col = 0; col < L; col += 4) {
      const float4 ds0 = *reinterpret_cast<const float4*>(&sDS[w2 + 0][col]);
      const float4 ds1 = *reinterpret_cast<const float4*>(&sDS[w2 + 1][col]);
      const float4 k4 = make_float4(
          sK[col + 0][lane], sK[col + 1][lane], sK[col + 2][lane], sK[col + 3][lane]);
      dq0 = dot4_fma(ds0, k4, dq0);
      dq1 = dot4_fma(ds1, k4, dq1);
    }
    if (i_base + 0 < L) dqkv[static_cast<int64_t>(sTok[i_base + 0]) * 768 + h * 32 + lane] = dq0;
    if (i_base + 1 < L) dqkv[static_cast<int64_t>(sTok[i_base + 1]) * 768 + h * 32 + lane] = dq1;

    const int q_cnt = (q_base + 16 <= L) ? 16 : (L - q_base);
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sDS[ii][key_off]);
      const float4 p4  = *reinterpret_cast<const float4*>(&sP[ii][key_off]);

      dk0.x = __fmaf_rn(ds4.x, q2.x, dk0.x); dk0.y = __fmaf_rn(ds4.x, q2.y, dk0.y);
      dk1.x = __fmaf_rn(ds4.y, q2.x, dk1.x); dk1.y = __fmaf_rn(ds4.y, q2.y, dk1.y);
      dk2.x = __fmaf_rn(ds4.z, q2.x, dk2.x); dk2.y = __fmaf_rn(ds4.z, q2.y, dk2.y);
      dk3.x = __fmaf_rn(ds4.w, q2.x, dk3.x); dk3.y = __fmaf_rn(ds4.w, q2.y, dk3.y);

      dv0.x = __fmaf_rn(p4.x, g2.x, dv0.x);  dv0.y = __fmaf_rn(p4.x, g2.y, dv0.y);
      dv1.x = __fmaf_rn(p4.y, g2.x, dv1.x);  dv1.y = __fmaf_rn(p4.y, g2.y, dv1.y);
      dv2.x = __fmaf_rn(p4.z, g2.x, dv2.x);  dv2.y = __fmaf_rn(p4.z, g2.y, dv2.y);
      dv3.x = __fmaf_rn(p4.w, g2.x, dv3.x);  dv3.y = __fmaf_rn(p4.w, g2.y, dv3.y);
    }
    __syncthreads();
  }

  auto sBiasAcc = reinterpret_cast<float(*)[64]>(&sQ[0][0]);
  sBiasAcc[warp][lane] = bias_acc0;
  sBiasAcc[warp][32 + lane] = bias_acc1;
  __syncthreads();
  if (warp == 0) {
    if (lane >= 1 && lane < L) {
      const float b01 = __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]);
      const float b23 = __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]);
      const float b45 = __fadd_rn(sBiasAcc[4][lane], sBiasAcc[5][lane]);
      const float b67 = __fadd_rn(sBiasAcc[6][lane], sBiasAcc[7][lane]);
      d_bias8[static_cast<int64_t>(sEdge[lane]) * 8 + h] =
          __fadd_rn(__fadd_rn(b01, b23), __fadd_rn(b45, b67));
    }
    if (j1_ok) {
      const int j1 = 32 + lane;
      const float b01 = __fadd_rn(sBiasAcc[0][j1], sBiasAcc[1][j1]);
      const float b23 = __fadd_rn(sBiasAcc[2][j1], sBiasAcc[3][j1]);
      const float b45 = __fadd_rn(sBiasAcc[4][j1], sBiasAcc[5][j1]);
      const float b67 = __fadd_rn(sBiasAcc[6][j1], sBiasAcc[7][j1]);
      d_bias8[static_cast<int64_t>(sEdge[j1]) * 8 + h] =
          __fadd_rn(__fadd_rn(b01, b23), __fadd_rn(b45, b67));
    }
  }

  const float2 dks[4] = {dk0, dk1, dk2, dk3};
  const float2 dvs[4] = {dv0, dv1, dv2, dv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = key_off + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&dqkv[base + 256]) = dks[r];
      *reinterpret_cast<float2*>(&dqkv[base + 512]) = dvs[r];
    }
  }
}

template <bool kSaveB2>
__global__ void __launch_bounds__(256, 2) c_attn_b1_w128_fused_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord) {
  // 256 threads (8 warps, 1 query/warp, 8 keys x 2 dims/thread), 48,384 B static smem -> 2 CTAs/SM, 0 spills!
  alignas(16) __shared__ float sK[128][36];
  alignas(16) __shared__ float sV[128][36];
  alignas(16) __shared__ float sQ[8][36];
  alignas(16) __shared__ float sG[8][36];
  alignas(16) __shared__ float sP[8][128];   // reused as [8][128] sBiasAcc after q_base loop
  alignas(16) __shared__ float sDS[8][128];
  __shared__ int sTok[128];
  __shared__ int sEdge[128];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;           // 0..31
  const int key_off = (tid >> 4) * 8;  // 0, 8, ..., 120
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sEdge[0] = -1;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sEdge[tid] = e;
    }
  } else if (tid < 128) {
    sTok[tid] = -1;
    sEdge[tid] = -1;
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < 128; rr += 8) {
    if (rr < L) {
      const int64_t t = sTok[rr];
      sK[rr][lane] = qkv[t * 768 + 256 + h * 32 + lane];
      sV[rr][lane] = qkv[t * 768 + 512 + h * 32 + lane];
    } else {
      sK[rr][lane] = 0.0f;
      sV[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dk4 = make_float2(0.f, 0.f), dk5 = make_float2(0.f, 0.f);
  float2 dk6 = make_float2(0.f, 0.f), dk7 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);
  float2 dv4 = make_float2(0.f, 0.f), dv5 = make_float2(0.f, 0.f);
  float2 dv6 = make_float2(0.f, 0.f), dv7 = make_float2(0.f, 0.f);
  float bias_acc[4] = {0.f, 0.f, 0.f, 0.f};

  for (int q_base = 0; q_base < L; q_base += 8) {
    const int q_idx = q_base + warp;
    if (q_idx < L) {
      const int64_t t = sTok[q_idx];
      sQ[warp][lane] = qkv[t * 768 + h * 32 + lane];
      sG[warp][lane] = grad_out[(t * 8 + h) * 32 + lane];
    } else {
      sQ[warp][lane] = 0.0f;
      sG[warp][lane] = 0.0f;
    }
    __syncthreads();

    if (q_idx < L) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
      float dp_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float pv_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float lsum = 0.0f;
      #pragma unroll 1
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        if (j < L) {
          float dp = 0.0f;
          #pragma unroll 1
          for (int d = 0; d < 32; d += 4) {
            dp = dot4_fma(*reinterpret_cast<const float4*>(&sG[warp][d]),
                          *reinterpret_cast<const float4*>(&sV[j][d]), dp);
          }
          const float pv = P[row_off + j];
          dp_tile[tile] = dp;
          pv_tile[tile] = pv;
          lsum = __fmaf_rn(pv, dp, lsum);
        }
      }
      const float rdot = warp_reduce_sum(lsum);
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        float ds = 0.0f;
        if (j < L) {
          const float dl = __fmul_rn(pv_tile[tile], __fsub_rn(dp_tile[tile], rdot));
          ds = __fdiv_rn(dl, kDivisor);
          bias_acc[tile] = __fadd_rn(bias_acc[tile], dl);
          if constexpr (kSaveB2) {
            dP_out[row_off + j] = dp_tile[tile];
            dL_out[row_off + j] = dl;
          }
        }
        sP[warp][j] = pv_tile[tile];
        sDS[warp][j] = ds;
      }
    } else {
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        sP[warp][j] = 0.0f;
        sDS[warp][j] = 0.0f;
      }
    }
    __syncthreads();

    if (q_idx < L) {
      float dq = 0.0f;
      #pragma unroll 1
      for (int col = 0; col < L; col += 4) {
        const float4 ds4 = *reinterpret_cast<const float4*>(&sDS[warp][col]);
        const float4 k4 = make_float4(
            sK[col + 0][lane], sK[col + 1][lane], sK[col + 2][lane], sK[col + 3][lane]);
        dq = dot4_fma(ds4, k4, dq);
      }
      dqkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane] = dq;
    }

    const int q_cnt = (q_base + 8 <= L) ? 8 : (L - q_base);
    #pragma unroll 1
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2    = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 g2    = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ds_lo = *reinterpret_cast<const float4*>(&sDS[ii][key_off]);
      const float4 ds_hi = *reinterpret_cast<const float4*>(&sDS[ii][key_off + 4]);
      const float4 p_lo  = *reinterpret_cast<const float4*>(&sP[ii][key_off]);
      const float4 p_hi  = *reinterpret_cast<const float4*>(&sP[ii][key_off + 4]);

      dk0.x = __fmaf_rn(ds_lo.x, q2.x, dk0.x); dk0.y = __fmaf_rn(ds_lo.x, q2.y, dk0.y);
      dk1.x = __fmaf_rn(ds_lo.y, q2.x, dk1.x); dk1.y = __fmaf_rn(ds_lo.y, q2.y, dk1.y);
      dk2.x = __fmaf_rn(ds_lo.z, q2.x, dk2.x); dk2.y = __fmaf_rn(ds_lo.z, q2.y, dk2.y);
      dk3.x = __fmaf_rn(ds_lo.w, q2.x, dk3.x); dk3.y = __fmaf_rn(ds_lo.w, q2.y, dk3.y);
      dk4.x = __fmaf_rn(ds_hi.x, q2.x, dk4.x); dk4.y = __fmaf_rn(ds_hi.x, q2.y, dk4.y);
      dk5.x = __fmaf_rn(ds_hi.y, q2.x, dk5.x); dk5.y = __fmaf_rn(ds_hi.y, q2.y, dk5.y);
      dk6.x = __fmaf_rn(ds_hi.z, q2.x, dk6.x); dk6.y = __fmaf_rn(ds_hi.z, q2.y, dk6.y);
      dk7.x = __fmaf_rn(ds_hi.w, q2.x, dk7.x); dk7.y = __fmaf_rn(ds_hi.w, q2.y, dk7.y);

      dv0.x = __fmaf_rn(p_lo.x, g2.x, dv0.x); dv0.y = __fmaf_rn(p_lo.x, g2.y, dv0.y);
      dv1.x = __fmaf_rn(p_lo.y, g2.x, dv1.x); dv1.y = __fmaf_rn(p_lo.y, g2.y, dv1.y);
      dv2.x = __fmaf_rn(p_lo.z, g2.x, dv2.x); dv2.y = __fmaf_rn(p_lo.z, g2.y, dv2.y);
      dv3.x = __fmaf_rn(p_lo.w, g2.x, dv3.x); dv3.y = __fmaf_rn(p_lo.w, g2.y, dv3.y);
      dv4.x = __fmaf_rn(p_hi.x, g2.x, dv4.x); dv4.y = __fmaf_rn(p_hi.x, g2.y, dv4.y);
      dv5.x = __fmaf_rn(p_hi.y, g2.x, dv5.x); dv5.y = __fmaf_rn(p_hi.y, g2.y, dv5.y);
      dv6.x = __fmaf_rn(p_hi.z, g2.x, dv6.x); dv6.y = __fmaf_rn(p_hi.z, g2.y, dv6.y);
      dv7.x = __fmaf_rn(p_hi.w, g2.x, dv7.x); dv7.y = __fmaf_rn(p_hi.w, g2.y, dv7.y);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int tile = 0; tile < 4; ++tile) {
    sP[warp][tile * 32 + lane] = bias_acc[tile];
  }
  __syncthreads();
  if (warp < 4) {
    const int j = warp * 32 + lane;
    if (j >= 1 && j < L) {
      const float b01 = __fadd_rn(sP[0][j], sP[1][j]);
      const float b23 = __fadd_rn(sP[2][j], sP[3][j]);
      const float b45 = __fadd_rn(sP[4][j], sP[5][j]);
      const float b67 = __fadd_rn(sP[6][j], sP[7][j]);
      d_bias8[static_cast<int64_t>(sEdge[j]) * 8 + h] =
          __fadd_rn(__fadd_rn(b01, b23), __fadd_rn(b45, b67));
    }
  }

  const float2 dks[8] = {dk0, dk1, dk2, dk3, dk4, dk5, dk6, dk7};
  const float2 dvs[8] = {dv0, dv1, dv2, dv3, dv4, dv5, dv6, dv7};
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int j = key_off + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&dqkv[base + 256]) = dks[r];
      *reinterpret_cast<float2*>(&dqkv[base + 512]) = dvs[r];
    }
  }
}

template <bool kSaveB2>
__global__ void __launch_bounds__(128, 5) c_attn_b1_stream_pass1_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ dP_out,
    float* __restrict__ dL_buf,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpDS[16][36];
  __shared__ int sQTok[16];
  __shared__ int sKTok[32];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_block * 16 >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sG[w4 + r][lane] = (t_q >= 0) ? grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane] : 0.0f;
  }
  __syncthreads();

  // Sweep 1: compute dP = dO @ V^T (write to dP_out if SaveB2, or temp into dL_buf!) and rdot
  float ldot[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int v_idx = tile_base + tid;
      sKTok[tid] = (v_idx < L) ? ((v_idx == 0) ? c : (n_nodes + csr_edges[row_start + v_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane] = (t_v >= 0) ? qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    if (j < L) {
      float p[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 vj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        p[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, p[0]);
        p[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, p[1]);
        p[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, p[2]);
        p[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, p[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          ldot[r] = __fmaf_rn(pv, p[r], ldot[r]);
          if constexpr (kSaveB2) {
            dP_out[off] = p[r];
          } else {
            dL_buf[off] = p[r];
          }
        }
      }
    }
    __syncthreads();
  }

  float rdot[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) rdot[r] = warp_reduce_sum(ldot[r]);

  // Sweep 2: read dP (no V reload!), compute dL, write dL_buf, and accumulate dQ = (dL/sqrt(32)) @ K
  float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }

    const int j = tile_base + lane;
    float ds_lane[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          const float dpv = kSaveB2 ? dP_out[off] : dL_buf[off];
          const float dl = __fmul_rn(pv, __fsub_rn(dpv, rdot[r]));
          dL_buf[off] = dl;
          ds_lane[r] = __fdiv_rn(dl, kDivisor);
        }
      }
    }
    sWarpDS[w4 + 0][lane] = ds_lane[0];
    sWarpDS[w4 + 1][lane] = ds_lane[1];
    sWarpDS[w4 + 2][lane] = ds_lane[2];
    sWarpDS[w4 + 3][lane] = ds_lane[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 ds0 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 0][col]);
      const float4 ds1 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 1][col]);
      const float4 ds2 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 2][col]);
      const float4 ds3 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 3][col]);
      const float4 k4 = make_float4(
          sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      dq0 = dot4_fma(ds0, k4, dq0);
      dq1 = dot4_fma(ds1, k4, dq1);
      dq2 = dot4_fma(ds2, k4, dq2);
      dq3 = dot4_fma(ds3, k4, dq3);
    }
    __syncthreads();
  }

  if (i_base + 0 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 0]) * 768 + h * 32 + lane] = dq0;
  if (i_base + 1 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 1]) * 768 + h * 32 + lane] = dq1;
  if (i_base + 2 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 2]) * 768 + h * 32 + lane] = dq2;
  if (i_base + 3 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 3]) * 768 + h * 32 + lane] = dq3;
}

__global__ void __launch_bounds__(128, 5) c_attn_b1_stream_pass2_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const float* __restrict__ dL_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sTileP[32][36];
  alignas(16) __shared__ float sTileDS[32][36];
  __shared__ float sBiasAcc[4][33];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[32];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);

  const int j_col = j_base + lane;
  float bias_acc = 0.0f;

  for (int i_base = 0; i_base < L; i_base += 32) {
    if (tid < 32) {
      const int q_idx = i_base + tid;
      sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int i_row = i_base + rr;
      const int t_q = sQTok[rr];
      if (t_q >= 0) {
        sQ[rr][lane] = qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sG[rr][lane] = grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
      } else {
        sQ[rr][lane] = 0.0f;
        sG[rr][lane] = 0.0f;
      }
      if (i_row < L && j_col < L) {
        const int64_t m_off = p_head_base + static_cast<int64_t>(i_row) * L + j_col;
        const float dl = dL_buf[m_off];
        bias_acc = __fadd_rn(bias_acc, dl);
        sTileP[rr][lane] = P[m_off];
        sTileDS[rr][lane] = __fdiv_rn(dl, kDivisor);
      } else {
        sTileP[rr][lane] = 0.0f;
        sTileDS[rr][lane] = 0.0f;
      }
    }
    __syncthreads();

    const int q_cnt = (i_base + 32 <= L) ? 32 : (L - i_base);
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sTileDS[ii][sub_j * 4]);
      const float4 p4  = *reinterpret_cast<const float4*>(&sTileP[ii][sub_j * 4]);

      dk0.x = __fmaf_rn(ds4.x, q2.x, dk0.x); dk0.y = __fmaf_rn(ds4.x, q2.y, dk0.y);
      dk1.x = __fmaf_rn(ds4.y, q2.x, dk1.x); dk1.y = __fmaf_rn(ds4.y, q2.y, dk1.y);
      dk2.x = __fmaf_rn(ds4.z, q2.x, dk2.x); dk2.y = __fmaf_rn(ds4.z, q2.y, dk2.y);
      dk3.x = __fmaf_rn(ds4.w, q2.x, dk3.x); dk3.y = __fmaf_rn(ds4.w, q2.y, dk3.y);

      dv0.x = __fmaf_rn(p4.x, g2.x, dv0.x);  dv0.y = __fmaf_rn(p4.x, g2.y, dv0.y);
      dv1.x = __fmaf_rn(p4.y, g2.x, dv1.x);  dv1.y = __fmaf_rn(p4.y, g2.y, dv1.y);
      dv2.x = __fmaf_rn(p4.z, g2.x, dv2.x);  dv2.y = __fmaf_rn(p4.z, g2.y, dv2.y);
      dv3.x = __fmaf_rn(p4.w, g2.x, dv3.x);  dv3.y = __fmaf_rn(p4.w, g2.y, dv3.y);
    }
    __syncthreads();
  }

  sBiasAcc[warp][lane] = bias_acc;
  __syncthreads();
  if (warp == 0 && j_col < L && sKEdge[lane] >= 0) {
    const float bsum = __fadd_rn(
        __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]),
        __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]));
    d_bias8[static_cast<int64_t>(sKEdge[lane]) * 8 + h] = bsum;
  }

  const float2 dks[4] = {dk0, dk1, dk2, dk3};
  const float2 dvs[4] = {dv0, dv1, dv2, dv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int k_local = sub_j * 4 + r;
    if (j_base + k_local < L) {
      const int64_t base = static_cast<int64_t>(sKTok[k_local]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&dqkv[base + 256]) = dks[r];
      *reinterpret_cast<float2*>(&dqkv[base + 512]) = dvs[r];
    }
  }
}

// =============================================================================
// 4. Unpadded C Varlen Attention B2:
//    - Single-CTA Fused W32 (1..32, 0 JA/Zv global buffers!)
//    - Streaming Stage 1 + Stage 2 (>=33, arbitrary L, 0 spill, 0 atomics!)
// =============================================================================
__global__ void __launch_bounds__(128, 2) c_attn_b2_w32_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sUQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sT0[32][36];   // sK / sV
  alignas(16) __shared__ float sT1[32][36];   // sUK / sUV
  alignas(16) __shared__ float sT2[32][36];   // sP / sDS
  alignas(16) __shared__ float sJA[32][36];
  alignas(16) __shared__ float sZs[32][36];
  __shared__ float sBiasAcc[4][33];
  __shared__ int sTok[32];
  __shared__ int sEdge[32];
  __shared__ float sUB[32];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sEdge[0] = -1;
      sUB[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sEdge[tid] = e;
      sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < 32) {
    sTok[tid] = -1;
    sEdge[tid] = -1;
    sUB[tid] = 0.0f;
  }
  __syncthreads();

  // Load Q, UQ, G, K (sT0), UK (sT1)
  #pragma unroll
  for (int rr = warp; rr < 32; rr += 4) {
    if (rr < L) {
      const int64_t t = sTok[rr];
      sQ[rr][lane]  = qkv[t * 768 + h * 32 + lane];
      sUQ[rr][lane] = u_qkv[t * 768 + h * 32 + lane];
      sG[rr][lane]  = grad_out[(t * 8 + h) * 32 + lane];
      sT0[rr][lane] = qkv[t * 768 + 256 + h * 32 + lane];
      sT1[rr][lane] = u_qkv[t * 768 + 256 + h * 32 + lane];
    } else {
      sQ[rr][lane] = sUQ[rr][lane] = sG[rr][lane] = sT0[rr][lane] = sT1[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  // Store A[q_idx][lane] temporarily into sJA
  const bool j_ok = (lane < L);
  const float ubj = sUB[lane];
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L && j_ok) {
      float a = 0.0f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4  = *reinterpret_cast<const float4*>(&sT0[lane][d]);
        const float4 ukj4 = *reinterpret_cast<const float4*>(&sT1[lane][d]);
        a = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[q_idx][d]), kj4,
            dot4_fma(*reinterpret_cast<const float4*>(&sQ[q_idx][d]), ukj4, a));
      }
      sJA[q_idx][lane] = __fadd_rn(__fdiv_rn(a, kDivisor), ubj);
    } else {
      sJA[q_idx][lane] = 0.0f;
    }
  }
  __syncthreads();

  // Load UV into sT1 (keep K in sT0 for grad_Q right after, then load V into sT0 for grad_G!)
  #pragma unroll
  for (int rr = warp; rr < 32; rr += 4) {
    sT1[rr][lane] = (rr < L) ? u_qkv[static_cast<int64_t>(sTok[rr]) * 768 + 512 + h * 32 + lane] : 0.0f;
  }
  __syncthreads();

  float bias_acc = 0.0f;
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L) {
      float guv = 0.0f;
      if (j_ok) {
        #pragma unroll
        for (int d = 0; d < 32; d += 4) {
          guv = dot4_fma(*reinterpret_cast<const float4*>(&sG[q_idx][d]),
                         *reinterpret_cast<const float4*>(&sT1[lane][d]), guv);
        }
      }
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
      const float pv  = j_ok ? P[row_off + lane] : 0.0f;
      const float dpv = j_ok ? dP[row_off + lane] : 0.0f;
      const float av  = sJA[q_idx][lane];

      const float dot_pa  = warp_reduce_sum(j_ok ? __fmul_rn(pv, av) : 0.0f);
      const float dot_pdp = warp_reduce_sum(j_ok ? __fmul_rn(pv, dpv) : 0.0f);

      const float ja = j_ok ? __fmul_rn(pv, __fsub_rn(av, dot_pa)) : 0.0f;
      const float term1 = __fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp, av));
      const float rv = j_ok ? __fadd_rn(__fsub_rn(term1, __fmul_rn(dpv, dot_pa)), guv) : 0.0f;
      const float dot_pr = warp_reduce_sum(j_ok ? __fmul_rn(pv, rv) : 0.0f);
      const float zv = j_ok ? __fmul_rn(pv, __fsub_rn(rv, dot_pr)) : 0.0f;

      sJA[q_idx][lane] = ja;
      sZs[q_idx][lane] = __fdiv_rn(zv, kDivisor);
      sT2[q_idx][lane] = pv;
      if (j_ok) bias_acc = __fadd_rn(bias_acc, zv);
    } else {
      sJA[q_idx][lane] = 0.0f;
      sZs[q_idx][lane] = 0.0f;
      sT2[q_idx][lane] = 0.0f;
    }
  }
  sBiasAcc[warp][lane] = bias_acc;
  __syncthreads();

  if (warp == 0 && lane >= 1 && lane < L) {
    const float bsum = __fadd_rn(
        __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]),
        __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]));
    grad_bias8[static_cast<int64_t>(sEdge[lane]) * 8 + h] = bsum;
  }

  // Load V into sT0 (sT1 already holds UV, sT2 holds P!) -> compute grad_G = JA @ V + P @ UV
  #pragma unroll
  for (int rr = warp; rr < 32; rr += 4) {
    sT0[rr][lane] = (rr < L) ? qkv[static_cast<int64_t>(sTok[rr]) * 768 + 512 + h * 32 + lane] : 0.0f;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L) {
      float gg = 0.0f;
      #pragma unroll
      for (int col = 0; col < 32; col += 4) {
        const float4 ja4 = *reinterpret_cast<const float4*>(&sJA[q_idx][col]);
        const float4 p4  = *reinterpret_cast<const float4*>(&sT2[q_idx][col]);
        const float4 v4  = make_float4(sT0[col + 0][lane], sT0[col + 1][lane], sT0[col + 2][lane], sT0[col + 3][lane]);
        const float4 uv4 = make_float4(sT1[col + 0][lane], sT1[col + 1][lane], sT1[col + 2][lane], sT1[col + 3][lane]);
        gg = dot4_fma(ja4, v4, dot4_fma(p4, uv4, gg));
      }
      grad_grad_out[(static_cast<int64_t>(sTok[q_idx]) * 8 + h) * 32 + lane] = gg;
    }
  }
  __syncthreads();

  // Reload K into sT0, UK into sT1, and dS into sT2 -> compute grad_Q = Zs @ K + dS @ UK, then grad_K / grad_V!
  #pragma unroll
  for (int rr = warp; rr < 32; rr += 4) {
    if (rr < L) {
      const int64_t t = sTok[rr];
      sT0[rr][lane] = qkv[t * 768 + 256 + h * 32 + lane];
      sT1[rr][lane] = u_qkv[t * 768 + 256 + h * 32 + lane];
      sT2[rr][lane] = j_ok ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(rr) * L + lane], kDivisor) : 0.0f;
    } else {
      sT0[rr][lane] = sT1[rr][lane] = sT2[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L) {
      float gq = 0.0f;
      #pragma unroll
      for (int col = 0; col < 32; col += 4) {
        const float4 zs4 = *reinterpret_cast<const float4*>(&sZs[q_idx][col]);
        const float4 ds4 = *reinterpret_cast<const float4*>(&sT2[q_idx][col]);
        const float4 k4  = make_float4(sT0[col + 0][lane], sT0[col + 1][lane], sT0[col + 2][lane], sT0[col + 3][lane]);
        const float4 uk4 = make_float4(sT1[col + 0][lane], sT1[col + 1][lane], sT1[col + 2][lane], sT1[col + 3][lane]);
        gq = dot4_fma(zs4, k4, dot4_fma(ds4, uk4, gq));
      }
      grad_qkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane] = gq;
    }
  }

  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;
  float2 gk0 = make_float2(0.f, 0.f), gk1 = make_float2(0.f, 0.f);
  float2 gk2 = make_float2(0.f, 0.f), gk3 = make_float2(0.f, 0.f);
  float2 gv0 = make_float2(0.f, 0.f), gv1 = make_float2(0.f, 0.f);
  float2 gv2 = make_float2(0.f, 0.f), gv3 = make_float2(0.f, 0.f);

  for (int ii = 0; ii < L; ++ii) {
    const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
    const float2 uq2 = *reinterpret_cast<const float2*>(&sUQ[ii][sub_d]);
    const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
    const float4 zs4 = *reinterpret_cast<const float4*>(&sZs[ii][sub_j * 4]);
    const float4 ds4 = *reinterpret_cast<const float4*>(&sT2[ii][sub_j * 4]);
    const float4 ja4 = *reinterpret_cast<const float4*>(&sJA[ii][sub_j * 4]);

    gk0.x = __fmaf_rn(zs4.x, q2.x, __fmaf_rn(ds4.x, uq2.x, gk0.x));
    gk0.y = __fmaf_rn(zs4.x, q2.y, __fmaf_rn(ds4.x, uq2.y, gk0.y));
    gk1.x = __fmaf_rn(zs4.y, q2.x, __fmaf_rn(ds4.y, uq2.x, gk1.x));
    gk1.y = __fmaf_rn(zs4.y, q2.y, __fmaf_rn(ds4.y, uq2.y, gk1.y));
    gk2.x = __fmaf_rn(zs4.z, q2.x, __fmaf_rn(ds4.z, uq2.x, gk2.x));
    gk2.y = __fmaf_rn(zs4.z, q2.y, __fmaf_rn(ds4.z, uq2.y, gk2.y));
    gk3.x = __fmaf_rn(zs4.w, q2.x, __fmaf_rn(ds4.w, uq2.x, gk3.x));
    gk3.y = __fmaf_rn(zs4.w, q2.y, __fmaf_rn(ds4.w, uq2.y, gk3.y));

    gv0.x = __fmaf_rn(ja4.x, g2.x, gv0.x); gv0.y = __fmaf_rn(ja4.x, g2.y, gv0.y);
    gv1.x = __fmaf_rn(ja4.y, g2.x, gv1.x); gv1.y = __fmaf_rn(ja4.y, g2.y, gv1.y);
    gv2.x = __fmaf_rn(ja4.z, g2.x, gv2.x); gv2.y = __fmaf_rn(ja4.z, g2.y, gv2.y);
    gv3.x = __fmaf_rn(ja4.w, g2.x, gv3.x); gv3.y = __fmaf_rn(ja4.w, g2.y, gv3.y);
  }

  const float2 gks[4] = {gk0, gk1, gk2, gk3};
  const float2 gvs[4] = {gv0, gv1, gv2, gv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = sub_j * 4 + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&grad_qkv[base + 256]) = gks[r];
      *reinterpret_cast<float2*>(&grad_qkv[base + 512]) = gvs[r];
    }
  }
}

__device__ __forceinline__ int swiz32(int row, int col) {
  return col ^ ((row & 7) << 2);
}

__global__ void __launch_bounds__(256, 2) c_attn_b2_w64_fused_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  // 256 threads (8 warps, 2 queries/warp, 16 accumulators/thread), 47.5 KB smem -> 2 CTAs/SM, 0 spills!
  alignas(16) __shared__ float sK[64][32];
  alignas(16) __shared__ float sUK[64][32];
  alignas(16) __shared__ float sV[64][32];
  alignas(16) __shared__ float sUV[64][32];
  alignas(16) __shared__ float sQ[16][36];    // reused as [8][64] sBiasAcc after q_base loop
  alignas(16) __shared__ float sUQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sM0[16][64];   // holds JA, then Zs
  alignas(16) __shared__ float sM1[16][64];   // holds P,  then dS
  __shared__ int sTok[64];
  __shared__ int sEdge[64];
  __shared__ float sUB[64];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;           // 0..31
  const int w2 = warp * 2;             // 0, 2, ..., 14
  const int tile_id = tid >> 7;        // 0 -> keys 0..31, 1 -> keys 32..63
  const int sub_j = (tid & 127) >> 4;  // 0..7 -> 4 keys
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30 -> 2 dims
  const int key_off = tile_id * 32 + sub_j * 4;

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sEdge[0] = -1;
      sUB[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sEdge[tid] = e;
      sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < 64) {
    sTok[tid] = -1;
    sEdge[tid] = -1;
    sUB[tid] = 0.0f;
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < 64; rr += 8) {
    const int sw_c = swiz32(rr, lane);
    if (rr < L) {
      const int64_t t = sTok[rr];
      sK[rr][sw_c]  = qkv[t * 768 + 256 + h * 32 + lane];
      sUK[rr][sw_c] = u_qkv[t * 768 + 256 + h * 32 + lane];
      sV[rr][sw_c]  = qkv[t * 768 + 512 + h * 32 + lane];
      sUV[rr][sw_c] = u_qkv[t * 768 + 512 + h * 32 + lane];
    } else {
      sK[rr][sw_c] = sUK[rr][sw_c] = sV[rr][sw_c] = sUV[rr][sw_c] = 0.0f;
    }
  }
  __syncthreads();

  float2 gk0 = make_float2(0.f, 0.f), gk1 = make_float2(0.f, 0.f);
  float2 gk2 = make_float2(0.f, 0.f), gk3 = make_float2(0.f, 0.f);
  float2 gv0 = make_float2(0.f, 0.f), gv1 = make_float2(0.f, 0.f);
  float2 gv2 = make_float2(0.f, 0.f), gv3 = make_float2(0.f, 0.f);

  const bool j1_ok = (32 + lane < L);
  float bias_acc0 = 0.0f;
  float bias_acc1 = 0.0f;

  for (int q_base = 0; q_base < L; q_base += 16) {
    const int i_base = q_base + w2;
    const int q_cnt = (q_base + 16 <= L) ? 16 : (L - q_base);

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      if (q_idx < L) {
        const int64_t t = sTok[q_idx];
        sQ[w2 + r][lane]  = qkv[t * 768 + h * 32 + lane];
        sUQ[w2 + r][lane] = u_qkv[t * 768 + h * 32 + lane];
        sG[w2 + r][lane]  = grad_out[(t * 8 + h) * 32 + lane];
      } else {
        sQ[w2 + r][lane] = sUQ[w2 + r][lane] = sG[w2 + r][lane] = 0.0f;
      }
    }
    __syncthreads();

    {
      float a0 = 0.f, a1 = 0.f;
      #pragma unroll 1
      for (int d = 0; d < 32; d += 4) {
        const int sd = swiz32(lane, d);
        const float4 kj4  = *reinterpret_cast<const float4*>(&sK[lane][sd]);
        const float4 ukj4 = *reinterpret_cast<const float4*>(&sUK[lane][sd]);
        a0 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w2 + 0][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 0][d]), ukj4, a0));
        a1 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w2 + 1][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 1][d]), ukj4, a1));
      }
      const float ub0 = sUB[lane];
      sM0[w2 + 0][lane] = __fadd_rn(__fdiv_rn(a0, kDivisor), ub0);
      sM0[w2 + 1][lane] = __fadd_rn(__fdiv_rn(a1, kDivisor), ub0);
    }

    if (j1_ok) {
      float a0 = 0.f, a1 = 0.f;
      const int j1 = 32 + lane;
      #pragma unroll 1
      for (int d = 0; d < 32; d += 4) {
        const int sd = swiz32(j1, d);
        const float4 kj4  = *reinterpret_cast<const float4*>(&sK[j1][sd]);
        const float4 ukj4 = *reinterpret_cast<const float4*>(&sUK[j1][sd]);
        a0 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w2 + 0][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 0][d]), ukj4, a0));
        a1 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w2 + 1][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 1][d]), ukj4, a1));
      }
      const float ub1 = sUB[j1];
      sM0[w2 + 0][j1] = __fadd_rn(__fdiv_rn(a0, kDivisor), ub1);
      sM0[w2 + 1][j1] = __fadd_rn(__fdiv_rn(a1, kDivisor), ub1);
    } else {
      sM0[w2 + 0][32 + lane] = 0.f;
      sM0[w2 + 1][32 + lane] = 0.f;
    }

    {
      float g0 = 0.f, g1 = 0.f;
      #pragma unroll 1
      for (int d = 0; d < 32; d += 4) {
        const int sd = swiz32(lane, d);
        const float4 uvj4 = *reinterpret_cast<const float4*>(&sUV[lane][sd]);
        g0 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 0][d]), uvj4, g0);
        g1 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 1][d]), uvj4, g1);
      }
      sM1[w2 + 0][lane] = g0;
      sM1[w2 + 1][lane] = g1;
    }

    if (j1_ok) {
      float g0 = 0.f, g1 = 0.f;
      const int j1 = 32 + lane;
      #pragma unroll 1
      for (int d = 0; d < 32; d += 4) {
        const int sd = swiz32(j1, d);
        const float4 uvj4 = *reinterpret_cast<const float4*>(&sUV[j1][sd]);
        g0 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 0][d]), uvj4, g0);
        g1 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 1][d]), uvj4, g1);
      }
      sM1[w2 + 0][j1] = g0;
      sM1[w2 + 1][j1] = g1;
    } else {
      sM1[w2 + 0][32 + lane] = 0.f;
      sM1[w2 + 1][32 + lane] = 0.f;
    }

    float zs0_reg[2] = {0.f, 0.f};
    float zs1_reg[2] = {0.f, 0.f};
    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      float ja0 = 0.f, ja1 = 0.f, pv0 = 0.f, pv1 = 0.f;
      if (q_idx < L) {
        const float a0 = sM0[w2 + r][lane];
        const float a1 = sM0[w2 + r][32 + lane];
        const float guv0 = sM1[w2 + r][lane];
        const float guv1 = sM1[w2 + r][32 + lane];
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        pv0 = P[row_off + lane];
        const float dpv0 = dP[row_off + lane];
        pv1 = j1_ok ? P[row_off + 32 + lane] : 0.0f;
        const float dpv1 = j1_ok ? dP[row_off + 32 + lane] : 0.0f;

        float lpa = __fmul_rn(pv0, a0);
        float lpdp = __fmul_rn(pv0, dpv0);
        if (j1_ok) {
          lpa  = __fmaf_rn(pv1, a1, lpa);
          lpdp = __fmaf_rn(pv1, dpv1, lpdp);
        }
        const float dot_pa  = warp_reduce_sum(lpa);
        const float dot_pdp = warp_reduce_sum(lpdp);

        ja0 = __fmul_rn(pv0, __fsub_rn(a0, dot_pa));
        ja1 = j1_ok ? __fmul_rn(pv1, __fsub_rn(a1, dot_pa)) : 0.0f;

        const float t1_0 = __fsub_rn(__fmul_rn(dpv0, a0), __fmul_rn(dot_pdp, a0));
        const float rv0  = __fadd_rn(__fsub_rn(t1_0, __fmul_rn(dpv0, dot_pa)), guv0);
        float rv1 = 0.0f;
        if (j1_ok) {
          const float t1_1 = __fsub_rn(__fmul_rn(dpv1, a1), __fmul_rn(dot_pdp, a1));
          rv1 = __fadd_rn(__fsub_rn(t1_1, __fmul_rn(dpv1, dot_pa)), guv1);
        }

        float lpr = __fmul_rn(pv0, rv0);
        if (j1_ok) lpr = __fmaf_rn(pv1, rv1, lpr);
        const float dot_pr = warp_reduce_sum(lpr);

        const float zv0 = __fmul_rn(pv0, __fsub_rn(rv0, dot_pr));
        const float zv1 = j1_ok ? __fmul_rn(pv1, __fsub_rn(rv1, dot_pr)) : 0.0f;

        bias_acc0 = __fadd_rn(bias_acc0, zv0);
        if (j1_ok) bias_acc1 = __fadd_rn(bias_acc1, zv1);
        zs0_reg[r] = __fdiv_rn(zv0, kDivisor);
        zs1_reg[r] = __fdiv_rn(zv1, kDivisor);
      }
      sM0[w2 + r][lane]      = ja0;
      sM0[w2 + r][32 + lane] = ja1;
      sM1[w2 + r][lane]      = pv0;
      sM1[w2 + r][32 + lane] = pv1;
    }
    __syncthreads();

    // 1) grad_G = JA @ V + P @ UV
    float gg0 = 0.f, gg1 = 0.f;
    #pragma unroll 1
    for (int col = 0; col < L; col += 4) {
      const float4 ja0 = *reinterpret_cast<const float4*>(&sM0[w2 + 0][col]);
      const float4 ja1 = *reinterpret_cast<const float4*>(&sM0[w2 + 1][col]);
      const float4 p0  = *reinterpret_cast<const float4*>(&sM1[w2 + 0][col]);
      const float4 p1  = *reinterpret_cast<const float4*>(&sM1[w2 + 1][col]);
      const int c0 = swiz32(col + 0, lane);
      const int c1 = swiz32(col + 1, lane);
      const int c2 = swiz32(col + 2, lane);
      const int c3 = swiz32(col + 3, lane);
      const float4 v4  = make_float4(sV[col + 0][c0], sV[col + 1][c1], sV[col + 2][c2], sV[col + 3][c3]);
      const float4 uv4 = make_float4(sUV[col + 0][c0], sUV[col + 1][c1], sUV[col + 2][c2], sUV[col + 3][c3]);
      gg0 = dot4_fma(ja0, v4, dot4_fma(p0, uv4, gg0));
      gg1 = dot4_fma(ja1, v4, dot4_fma(p1, uv4, gg1));
    }
    if (i_base + 0 < L) grad_grad_out[(static_cast<int64_t>(sTok[i_base + 0]) * 8 + h) * 32 + lane] = gg0;
    if (i_base + 1 < L) grad_grad_out[(static_cast<int64_t>(sTok[i_base + 1]) * 8 + h) * 32 + lane] = gg1;

    // 2) Accumulate grad_V += JA^T @ G while sM0 holds JA
    #pragma unroll 1
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ja4 = *reinterpret_cast<const float4*>(&sM0[ii][key_off]);
      gv0.x = __fmaf_rn(ja4.x, g2.x, gv0.x); gv0.y = __fmaf_rn(ja4.x, g2.y, gv0.y);
      gv1.x = __fmaf_rn(ja4.y, g2.x, gv1.x); gv1.y = __fmaf_rn(ja4.y, g2.y, gv1.y);
      gv2.x = __fmaf_rn(ja4.z, g2.x, gv2.x); gv2.y = __fmaf_rn(ja4.z, g2.y, gv2.y);
      gv3.x = __fmaf_rn(ja4.w, g2.x, gv3.x); gv3.y = __fmaf_rn(ja4.w, g2.y, gv3.y);
    }
    __syncthreads();

    // 3) Stage Zs into sM0 and dS into sM1
    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      float ds0 = 0.f, ds1 = 0.f;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        ds0 = __fdiv_rn(dL[row_off + lane], kDivisor);
        if (j1_ok) ds1 = __fdiv_rn(dL[row_off + 32 + lane], kDivisor);
      }
      sM0[w2 + r][lane]      = zs0_reg[r];
      sM0[w2 + r][32 + lane] = zs1_reg[r];
      sM1[w2 + r][lane]      = ds0;
      sM1[w2 + r][32 + lane] = ds1;
    }
    __syncthreads();

    // 4) grad_Q = Zs @ K + dS @ UK
    float gq0 = 0.f, gq1 = 0.f;
    #pragma unroll 1
    for (int col = 0; col < L; col += 4) {
      const float4 zs0 = *reinterpret_cast<const float4*>(&sM0[w2 + 0][col]);
      const float4 zs1 = *reinterpret_cast<const float4*>(&sM0[w2 + 1][col]);
      const float4 ds0 = *reinterpret_cast<const float4*>(&sM1[w2 + 0][col]);
      const float4 ds1 = *reinterpret_cast<const float4*>(&sM1[w2 + 1][col]);
      const int c0 = swiz32(col + 0, lane);
      const int c1 = swiz32(col + 1, lane);
      const int c2 = swiz32(col + 2, lane);
      const int c3 = swiz32(col + 3, lane);
      const float4 k4  = make_float4(sK[col + 0][c0], sK[col + 1][c1], sK[col + 2][c2], sK[col + 3][c3]);
      const float4 uk4 = make_float4(sUK[col + 0][c0], sUK[col + 1][c1], sUK[col + 2][c2], sUK[col + 3][c3]);
      gq0 = dot4_fma(zs0, k4, dot4_fma(ds0, uk4, gq0));
      gq1 = dot4_fma(zs1, k4, dot4_fma(ds1, uk4, gq1));
    }
    if (i_base + 0 < L) grad_qkv[static_cast<int64_t>(sTok[i_base + 0]) * 768 + h * 32 + lane] = gq0;
    if (i_base + 1 < L) grad_qkv[static_cast<int64_t>(sTok[i_base + 1]) * 768 + h * 32 + lane] = gq1;

    // 5) Accumulate grad_K += Zs^T @ Q + dS^T @ UQ
    #pragma unroll 1
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 uq2 = *reinterpret_cast<const float2*>(&sUQ[ii][sub_d]);
      const float4 zs4 = *reinterpret_cast<const float4*>(&sM0[ii][key_off]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sM1[ii][key_off]);

      gk0.x = __fmaf_rn(zs4.x, q2.x, __fmaf_rn(ds4.x, uq2.x, gk0.x));
      gk0.y = __fmaf_rn(zs4.x, q2.y, __fmaf_rn(ds4.x, uq2.y, gk0.y));
      gk1.x = __fmaf_rn(zs4.y, q2.x, __fmaf_rn(ds4.y, uq2.x, gk1.x));
      gk1.y = __fmaf_rn(zs4.y, q2.y, __fmaf_rn(ds4.y, uq2.y, gk1.y));
      gk2.x = __fmaf_rn(zs4.z, q2.x, __fmaf_rn(ds4.z, uq2.x, gk2.x));
      gk2.y = __fmaf_rn(zs4.z, q2.y, __fmaf_rn(ds4.z, uq2.y, gk2.y));
      gk3.x = __fmaf_rn(zs4.w, q2.x, __fmaf_rn(ds4.w, uq2.x, gk3.x));
      gk3.y = __fmaf_rn(zs4.w, q2.y, __fmaf_rn(ds4.w, uq2.y, gk3.y));
    }
    __syncthreads();
  }

  auto sBiasAcc = reinterpret_cast<float(*)[64]>(&sQ[0][0]);
  sBiasAcc[warp][lane] = bias_acc0;
  sBiasAcc[warp][32 + lane] = bias_acc1;
  __syncthreads();
  if (warp == 0) {
    if (lane >= 1 && lane < L) {
      const float b01 = __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]);
      const float b23 = __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]);
      const float b45 = __fadd_rn(sBiasAcc[4][lane], sBiasAcc[5][lane]);
      const float b67 = __fadd_rn(sBiasAcc[6][lane], sBiasAcc[7][lane]);
      grad_bias8[static_cast<int64_t>(sEdge[lane]) * 8 + h] =
          __fadd_rn(__fadd_rn(b01, b23), __fadd_rn(b45, b67));
    }
    if (j1_ok) {
      const int j1 = 32 + lane;
      const float b01 = __fadd_rn(sBiasAcc[0][j1], sBiasAcc[1][j1]);
      const float b23 = __fadd_rn(sBiasAcc[2][j1], sBiasAcc[3][j1]);
      const float b45 = __fadd_rn(sBiasAcc[4][j1], sBiasAcc[5][j1]);
      const float b67 = __fadd_rn(sBiasAcc[6][j1], sBiasAcc[7][j1]);
      grad_bias8[static_cast<int64_t>(sEdge[j1]) * 8 + h] =
          __fadd_rn(__fadd_rn(b01, b23), __fadd_rn(b45, b67));
    }
  }

  const float2 gks[4] = {gk0, gk1, gk2, gk3};
  const float2 gvs[4] = {gv0, gv1, gv2, gv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = key_off + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&grad_qkv[base + 256]) = gks[r];
      *reinterpret_cast<float2*>(&grad_qkv[base + 512]) = gvs[r];
    }
  }
}

constexpr int kB2W128SmemBytes = 78720;

__global__ void __launch_bounds__(256, 1) c_attn_b2_w128_fused_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  // 256 threads (8 warps, 1 query/warp, 8 keys x 2 dims/thread), 78,720 B dynamic smem -> 1 CTA/SM, 0 spills!
  extern __shared__ char smem_raw[];
  auto sK    = reinterpret_cast<float(*)[32]>(smem_raw + 0);       // [128][32] = 16384 B
  auto sUK   = reinterpret_cast<float(*)[32]>(smem_raw + 16384);   // [128][32] = 16384 B
  auto sV    = reinterpret_cast<float(*)[32]>(smem_raw + 32768);   // [128][32] = 16384 B
  auto sUV   = reinterpret_cast<float(*)[32]>(smem_raw + 49152);   // [128][32] = 16384 B
  auto sQ    = reinterpret_cast<float(*)[36]>(smem_raw + 65536);   // [8][36]   =  1152 B
  auto sUQ   = reinterpret_cast<float(*)[36]>(smem_raw + 66688);   // [8][36]   =  1152 B
  auto sG    = reinterpret_cast<float(*)[36]>(smem_raw + 67840);   // [8][36]   =  1152 B
  auto sM0   = reinterpret_cast<float(*)[128]>(smem_raw + 68992);  // [8][128]  =  4096 B (JA -> Zs -> sBiasAcc)
  auto sM1   = reinterpret_cast<float(*)[128]>(smem_raw + 73088);  // [8][128]  =  4096 B (P -> dS)
  auto sUB   = reinterpret_cast<float*>(smem_raw + 77184);         // [128]     =   512 B
  auto sTok  = reinterpret_cast<int*>(smem_raw + 77696);           // [128]     =   512 B
  auto sEdge = reinterpret_cast<int*>(smem_raw + 78208);           // [128]     =   512 B

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;           // 0..31
  const int key_off = (tid >> 4) * 8;  // 0, 8, ..., 120
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sEdge[0] = -1;
      sUB[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sEdge[tid] = e;
      sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < 128) {
    sTok[tid] = -1;
    sEdge[tid] = -1;
    sUB[tid] = 0.0f;
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < 128; rr += 8) {
    const int sw_c = swiz32(rr, lane);
    if (rr < L) {
      const int64_t t = sTok[rr];
      sK[rr][sw_c]  = qkv[t * 768 + 256 + h * 32 + lane];
      sUK[rr][sw_c] = u_qkv[t * 768 + 256 + h * 32 + lane];
      sV[rr][sw_c]  = qkv[t * 768 + 512 + h * 32 + lane];
      sUV[rr][sw_c] = u_qkv[t * 768 + 512 + h * 32 + lane];
    } else {
      sK[rr][sw_c] = sUK[rr][sw_c] = sV[rr][sw_c] = sUV[rr][sw_c] = 0.0f;
    }
  }
  __syncthreads();

  float2 gk0 = make_float2(0.f, 0.f), gk1 = make_float2(0.f, 0.f);
  float2 gk2 = make_float2(0.f, 0.f), gk3 = make_float2(0.f, 0.f);
  float2 gk4 = make_float2(0.f, 0.f), gk5 = make_float2(0.f, 0.f);
  float2 gk6 = make_float2(0.f, 0.f), gk7 = make_float2(0.f, 0.f);
  float2 gv0 = make_float2(0.f, 0.f), gv1 = make_float2(0.f, 0.f);
  float2 gv2 = make_float2(0.f, 0.f), gv3 = make_float2(0.f, 0.f);
  float2 gv4 = make_float2(0.f, 0.f), gv5 = make_float2(0.f, 0.f);
  float2 gv6 = make_float2(0.f, 0.f), gv7 = make_float2(0.f, 0.f);
  float bias_acc[4] = {0.f, 0.f, 0.f, 0.f};

  for (int q_base = 0; q_base < L; q_base += 8) {
    const int q_idx = q_base + warp;
    const int q_cnt = (q_base + 8 <= L) ? 8 : (L - q_base);

    if (q_idx < L) {
      const int64_t t = sTok[q_idx];
      sQ[warp][lane]  = qkv[t * 768 + h * 32 + lane];
      sUQ[warp][lane] = u_qkv[t * 768 + h * 32 + lane];
      sG[warp][lane]  = grad_out[(t * 8 + h) * 32 + lane];
    } else {
      sQ[warp][lane] = sUQ[warp][lane] = sG[warp][lane] = 0.0f;
    }
    __syncthreads();

    float zs_reg[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_idx < L) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
      float a_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float g_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float pv_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float dp_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float lpa = 0.0f, lpdp = 0.0f;

      #pragma unroll 1
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        if (j < L) {
          float a = 0.0f, g = 0.0f;
          #pragma unroll 1
          for (int d = 0; d < 32; d += 4) {
            const int sd = swiz32(j, d);
            const float4 kj4  = *reinterpret_cast<const float4*>(&sK[j][sd]);
            const float4 ukj4 = *reinterpret_cast<const float4*>(&sUK[j][sd]);
            const float4 uvj4 = *reinterpret_cast<const float4*>(&sUV[j][sd]);
            a = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[warp][d]), kj4,
                dot4_fma(*reinterpret_cast<const float4*>(&sQ[warp][d]), ukj4, a));
            g = dot4_fma(*reinterpret_cast<const float4*>(&sG[warp][d]), uvj4, g);
          }
          const float av = __fadd_rn(__fdiv_rn(a, kDivisor), sUB[j]);
          const float pv = P[row_off + j];
          const float dpv = dP[row_off + j];
          a_tile[tile] = av;
          g_tile[tile] = g;
          pv_tile[tile] = pv;
          dp_tile[tile] = dpv;
          lpa  = __fmaf_rn(pv, av, lpa);
          lpdp = __fmaf_rn(pv, dpv, lpdp);
        }
      }
      const float dot_pa  = warp_reduce_sum(lpa);
      const float dot_pdp = warp_reduce_sum(lpdp);

      float rv_tile[4] = {0.f, 0.f, 0.f, 0.f};
      float lpr = 0.0f;
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        float ja = 0.0f;
        if (j < L) {
          ja = __fmul_rn(pv_tile[tile], __fsub_rn(a_tile[tile], dot_pa));
          const float t1 = __fsub_rn(__fmul_rn(dp_tile[tile], a_tile[tile]),
                                     __fmul_rn(dot_pdp, a_tile[tile]));
          const float rv = __fadd_rn(__fsub_rn(t1, __fmul_rn(dp_tile[tile], dot_pa)), g_tile[tile]);
          rv_tile[tile] = rv;
          lpr = __fmaf_rn(pv_tile[tile], rv, lpr);
        }
        sM0[warp][j] = ja;
        sM1[warp][j] = pv_tile[tile];
      }
      const float dot_pr = warp_reduce_sum(lpr);

      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        if (j < L) {
          const float zv = __fmul_rn(pv_tile[tile], __fsub_rn(rv_tile[tile], dot_pr));
          bias_acc[tile] = __fadd_rn(bias_acc[tile], zv);
          zs_reg[tile] = __fdiv_rn(zv, kDivisor);
        }
      }
    } else {
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        sM0[warp][j] = 0.0f;
        sM1[warp][j] = 0.0f;
      }
    }
    __syncthreads();

    // 1) grad_G = JA @ V + P @ UV
    if (q_idx < L) {
      float gg = 0.0f;
      #pragma unroll 1
      for (int col = 0; col < L; col += 4) {
        const float4 ja4 = *reinterpret_cast<const float4*>(&sM0[warp][col]);
        const float4 p4  = *reinterpret_cast<const float4*>(&sM1[warp][col]);
        const int c0 = swiz32(col + 0, lane);
        const int c1 = swiz32(col + 1, lane);
        const int c2 = swiz32(col + 2, lane);
        const int c3 = swiz32(col + 3, lane);
        const float4 v4  = make_float4(sV[col + 0][c0], sV[col + 1][c1], sV[col + 2][c2], sV[col + 3][c3]);
        const float4 uv4 = make_float4(sUV[col + 0][c0], sUV[col + 1][c1], sUV[col + 2][c2], sUV[col + 3][c3]);
        gg = dot4_fma(ja4, v4, dot4_fma(p4, uv4, gg));
      }
      grad_grad_out[(static_cast<int64_t>(sTok[q_idx]) * 8 + h) * 32 + lane] = gg;
    }

    // 2) Accumulate grad_V += JA^T @ G while sM0 holds JA
    #pragma unroll 1
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 g2    = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ja_lo = *reinterpret_cast<const float4*>(&sM0[ii][key_off]);
      const float4 ja_hi = *reinterpret_cast<const float4*>(&sM0[ii][key_off + 4]);
      gv0.x = __fmaf_rn(ja_lo.x, g2.x, gv0.x); gv0.y = __fmaf_rn(ja_lo.x, g2.y, gv0.y);
      gv1.x = __fmaf_rn(ja_lo.y, g2.x, gv1.x); gv1.y = __fmaf_rn(ja_lo.y, g2.y, gv1.y);
      gv2.x = __fmaf_rn(ja_lo.z, g2.x, gv2.x); gv2.y = __fmaf_rn(ja_lo.z, g2.y, gv2.y);
      gv3.x = __fmaf_rn(ja_lo.w, g2.x, gv3.x); gv3.y = __fmaf_rn(ja_lo.w, g2.y, gv3.y);
      gv4.x = __fmaf_rn(ja_hi.x, g2.x, gv4.x); gv4.y = __fmaf_rn(ja_hi.x, g2.y, gv4.y);
      gv5.x = __fmaf_rn(ja_hi.y, g2.x, gv5.x); gv5.y = __fmaf_rn(ja_hi.y, g2.y, gv5.y);
      gv6.x = __fmaf_rn(ja_hi.z, g2.x, gv6.x); gv6.y = __fmaf_rn(ja_hi.z, g2.y, gv6.y);
      gv7.x = __fmaf_rn(ja_hi.w, g2.x, gv7.x); gv7.y = __fmaf_rn(ja_hi.w, g2.y, gv7.y);
    }
    __syncthreads();

    // 3) Stage Zs into sM0 and dS into sM1
    if (q_idx < L) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        sM0[warp][j] = zs_reg[tile];
        sM1[warp][j] = (j < L) ? __fdiv_rn(dL[row_off + j], kDivisor) : 0.0f;
      }
    } else {
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        sM0[warp][j] = 0.0f;
        sM1[warp][j] = 0.0f;
      }
    }
    __syncthreads();

    // 4) grad_Q = Zs @ K + dS @ UK
    if (q_idx < L) {
      float gq = 0.0f;
      #pragma unroll 1
      for (int col = 0; col < L; col += 4) {
        const float4 zs4 = *reinterpret_cast<const float4*>(&sM0[warp][col]);
        const float4 ds4 = *reinterpret_cast<const float4*>(&sM1[warp][col]);
        const int c0 = swiz32(col + 0, lane);
        const int c1 = swiz32(col + 1, lane);
        const int c2 = swiz32(col + 2, lane);
        const int c3 = swiz32(col + 3, lane);
        const float4 k4  = make_float4(sK[col + 0][c0], sK[col + 1][c1], sK[col + 2][c2], sK[col + 3][c3]);
        const float4 uk4 = make_float4(sUK[col + 0][c0], sUK[col + 1][c1], sUK[col + 2][c2], sUK[col + 3][c3]);
        gq = dot4_fma(zs4, k4, dot4_fma(ds4, uk4, gq));
      }
      grad_qkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane] = gq;
    }

    // 5) Accumulate grad_K += Zs^T @ Q + dS^T @ UQ
    #pragma unroll 1
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2    = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 uq2   = *reinterpret_cast<const float2*>(&sUQ[ii][sub_d]);
      const float4 zs_lo = *reinterpret_cast<const float4*>(&sM0[ii][key_off]);
      const float4 zs_hi = *reinterpret_cast<const float4*>(&sM0[ii][key_off + 4]);
      const float4 ds_lo = *reinterpret_cast<const float4*>(&sM1[ii][key_off]);
      const float4 ds_hi = *reinterpret_cast<const float4*>(&sM1[ii][key_off + 4]);

      gk0.x = __fmaf_rn(zs_lo.x, q2.x, __fmaf_rn(ds_lo.x, uq2.x, gk0.x));
      gk0.y = __fmaf_rn(zs_lo.x, q2.y, __fmaf_rn(ds_lo.x, uq2.y, gk0.y));
      gk1.x = __fmaf_rn(zs_lo.y, q2.x, __fmaf_rn(ds_lo.y, uq2.x, gk1.x));
      gk1.y = __fmaf_rn(zs_lo.y, q2.y, __fmaf_rn(ds_lo.y, uq2.y, gk1.y));
      gk2.x = __fmaf_rn(zs_lo.z, q2.x, __fmaf_rn(ds_lo.z, uq2.x, gk2.x));
      gk2.y = __fmaf_rn(zs_lo.z, q2.y, __fmaf_rn(ds_lo.z, uq2.y, gk2.y));
      gk3.x = __fmaf_rn(zs_lo.w, q2.x, __fmaf_rn(ds_lo.w, uq2.x, gk3.x));
      gk3.y = __fmaf_rn(zs_lo.w, q2.y, __fmaf_rn(ds_lo.w, uq2.y, gk3.y));
      gk4.x = __fmaf_rn(zs_hi.x, q2.x, __fmaf_rn(ds_hi.x, uq2.x, gk4.x));
      gk4.y = __fmaf_rn(zs_hi.x, q2.y, __fmaf_rn(ds_hi.x, uq2.y, gk4.y));
      gk5.x = __fmaf_rn(zs_hi.y, q2.x, __fmaf_rn(ds_hi.y, uq2.x, gk5.x));
      gk5.y = __fmaf_rn(zs_hi.y, q2.y, __fmaf_rn(ds_hi.y, uq2.y, gk5.y));
      gk6.x = __fmaf_rn(zs_hi.z, q2.x, __fmaf_rn(ds_hi.z, uq2.x, gk6.x));
      gk6.y = __fmaf_rn(zs_hi.z, q2.y, __fmaf_rn(ds_hi.z, uq2.y, gk6.y));
      gk7.x = __fmaf_rn(zs_hi.w, q2.x, __fmaf_rn(ds_hi.w, uq2.x, gk7.x));
      gk7.y = __fmaf_rn(zs_hi.w, q2.y, __fmaf_rn(ds_hi.w, uq2.y, gk7.y));
    }
    __syncthreads();
  }

  #pragma unroll
  for (int tile = 0; tile < 4; ++tile) {
    sM0[warp][tile * 32 + lane] = bias_acc[tile];
  }
  __syncthreads();
  if (warp < 4) {
    const int j = warp * 32 + lane;
    if (j >= 1 && j < L) {
      const float b01 = __fadd_rn(sM0[0][j], sM0[1][j]);
      const float b23 = __fadd_rn(sM0[2][j], sM0[3][j]);
      const float b45 = __fadd_rn(sM0[4][j], sM0[5][j]);
      const float b67 = __fadd_rn(sM0[6][j], sM0[7][j]);
      grad_bias8[static_cast<int64_t>(sEdge[j]) * 8 + h] =
          __fadd_rn(__fadd_rn(b01, b23), __fadd_rn(b45, b67));
    }
  }

  const float2 gks[8] = {gk0, gk1, gk2, gk3, gk4, gk5, gk6, gk7};
  const float2 gvs[8] = {gv0, gv1, gv2, gv3, gv4, gv5, gv6, gv7};
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int j = key_off + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&grad_qkv[base + 256]) = gks[r];
      *reinterpret_cast<float2*>(&grad_qkv[base + 512]) = gvs[r];
    }
  }
}

void ensure_b2_w128_smem(int dev) {
  static std::mutex mu;
  static std::atomic<uint64_t> initialized_mask{0};
  TORCH_CHECK(dev >= 0 && dev < 64, "Invalid CUDA device index");
  const uint64_t bit = (uint64_t{1} << dev);
  if ((initialized_mask.load(std::memory_order_acquire) & bit) != 0) return;
  std::lock_guard<std::mutex> lock(mu);
  if ((initialized_mask.load(std::memory_order_relaxed) & bit) == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        c_attn_b2_w128_fused_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kB2W128SmemBytes));
    initialized_mask.fetch_or(bit, std::memory_order_release);
  }
}

__global__ void __launch_bounds__(128, 4) c_attn_b2_stream_stage1_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ JA_buf,
    float* __restrict__ Zv_buf,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sUQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile0[32][36];
  alignas(16) __shared__ float sTile1[32][36];
  alignas(16) __shared__ float sWarpM0[16][36];
  alignas(16) __shared__ float sWarpM1[16][36];
  __shared__ int sQTok[16];
  __shared__ int sKTok[32];
  __shared__ float sUB[32];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_block * 16 >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    if (t_q >= 0) {
      sQ[w4 + r][lane]  = qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
      sUQ[w4 + r][lane] = u_qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
      sG[w4 + r][lane]  = grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
    } else {
      sQ[w4 + r][lane] = sUQ[w4 + r][lane] = sG[w4 + r][lane] = 0.0f;
    }
  }
  __syncthreads();

  // Sweep 1: compute A -> store temporarily in JA_buf; GUV -> store temporarily in Zv_buf; accumulate dot_pa & dot_pdp
  float sum_pa[4] = {0.f, 0.f, 0.f, 0.f};
  float sum_pdp[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sUB[tid] = 0.0f; }
        else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
        }
      } else { sKTok[tid] = -1; sUB[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile0[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
      sTile1[rr][lane] = (t_k >= 0) ? u_qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    float a_r[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4  = *reinterpret_cast<const float4*>(&sTile0[lane][d]);
        const float4 ukj4 = *reinterpret_cast<const float4*>(&sTile1[lane][d]);
        a_r[0] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 0][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), ukj4, a_r[0]));
        a_r[1] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 1][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), ukj4, a_r[1]));
        a_r[2] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 2][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), ukj4, a_r[2]));
        a_r[3] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 3][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), ukj4, a_r[3]));
      }
      const float ubj = sUB[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) a_r[r] = __fadd_rn(__fdiv_rn(a_r[r], kDivisor), ubj);
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile0[rr][lane] = (t_v >= 0) ? u_qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    if (j < L) {
      float v_r[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 uvj4 = *reinterpret_cast<const float4*>(&sTile0[lane][d]);
        v_r[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), uvj4, v_r[0]);
        v_r[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), uvj4, v_r[1]);
        v_r[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), uvj4, v_r[2]);
        v_r[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), uvj4, v_r[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          const float dpv = dP[off];
          JA_buf[off] = a_r[r];
          Zv_buf[off] = v_r[r];
          sum_pa[r]  = __fmaf_rn(pv, a_r[r], sum_pa[r]);
          sum_pdp[r] = __fmaf_rn(pv, dpv, sum_pdp[r]);
        }
      }
    }
    __syncthreads();
  }

  float dot_pa[4], dot_pdp[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    dot_pa[r]  = warp_reduce_sum(sum_pa[r]);
    dot_pdp[r] = warp_reduce_sum(sum_pdp[r]);
  }

  // Sweep 2: convert JA_buf(A) -> JA and Zv_buf(GUV) -> R, accumulate dot_pr (pure 1D L2 sweep, 0 matmul!)
  float sum_pr[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    const int j = tile_base + lane;
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv  = P[off];
          const float dpv = dP[off];
          const float av  = JA_buf[off];
          const float guv = Zv_buf[off];
          const float ja  = __fmul_rn(pv, __fsub_rn(av, dot_pa[r]));
          const float term1 = __fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp[r], av));
          const float rv = __fadd_rn(__fsub_rn(term1, __fmul_rn(dpv, dot_pa[r])), guv);
          JA_buf[off] = ja;
          Zv_buf[off] = rv;
          sum_pr[r] = __fmaf_rn(pv, rv, sum_pr[r]);
        }
      }
    }
  }
  float dot_pr[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) dot_pr[r] = warp_reduce_sum(sum_pr[r]);

  // Sweep 3: finalize Zv_buf(R) -> Zv, and fuse both grad_G = JA @ V + P @ UV and grad_Q = Zs @ K + dS @ UK!
  float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
  float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();

    const int j = tile_base + lane;
    float ja_r[4] = {0.f, 0.f, 0.f, 0.f};
    float pv_r[4] = {0.f, 0.f, 0.f, 0.f};
    float zs_r[4] = {0.f, 0.f, 0.f, 0.f};
    float ds_r[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          const float ja = JA_buf[off];
          const float rv = Zv_buf[off];
          const float zv = __fmul_rn(pv, __fsub_rn(rv, dot_pr[r]));
          Zv_buf[off] = zv;
          ja_r[r] = ja;
          pv_r[r] = pv;
          zs_r[r] = __fdiv_rn(zv, kDivisor);
          ds_r[r] = __fdiv_rn(dL[off], kDivisor);
        }
      }
    }

    // 3a) grad_G += JA @ V + P @ UV
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile0[rr][lane] = (t_v >= 0) ? qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
      sTile1[rr][lane] = (t_v >= 0) ? u_qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    sWarpM0[w4 + 0][lane] = ja_r[0]; sWarpM0[w4 + 1][lane] = ja_r[1];
    sWarpM0[w4 + 2][lane] = ja_r[2]; sWarpM0[w4 + 3][lane] = ja_r[3];
    sWarpM1[w4 + 0][lane] = pv_r[0]; sWarpM1[w4 + 1][lane] = pv_r[1];
    sWarpM1[w4 + 2][lane] = pv_r[2]; sWarpM1[w4 + 3][lane] = pv_r[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 v4  = make_float4(sTile0[col+0][lane], sTile0[col+1][lane], sTile0[col+2][lane], sTile0[col+3][lane]);
      const float4 uv4 = make_float4(sTile1[col+0][lane], sTile1[col+1][lane], sTile1[col+2][lane], sTile1[col+3][lane]);
      gg0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 0][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 0][col]), uv4, gg0));
      gg1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 1][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 1][col]), uv4, gg1));
      gg2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 2][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 2][col]), uv4, gg2));
      gg3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 3][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 3][col]), uv4, gg3));
    }
    __syncthreads();

    // 3b) grad_Q += Zs @ K + dS @ UK
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile0[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
      sTile1[rr][lane] = (t_k >= 0) ? u_qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    sWarpM0[w4 + 0][lane] = zs_r[0]; sWarpM0[w4 + 1][lane] = zs_r[1];
    sWarpM0[w4 + 2][lane] = zs_r[2]; sWarpM0[w4 + 3][lane] = zs_r[3];
    sWarpM1[w4 + 0][lane] = ds_r[0]; sWarpM1[w4 + 1][lane] = ds_r[1];
    sWarpM1[w4 + 2][lane] = ds_r[2]; sWarpM1[w4 + 3][lane] = ds_r[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 k4  = make_float4(sTile0[col+0][lane], sTile0[col+1][lane], sTile0[col+2][lane], sTile0[col+3][lane]);
      const float4 uk4 = make_float4(sTile1[col+0][lane], sTile1[col+1][lane], sTile1[col+2][lane], sTile1[col+3][lane]);
      gq0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 0][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 0][col]), uk4, gq0));
      gq1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 1][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 1][col]), uk4, gq1));
      gq2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 2][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 2][col]), uk4, gq2));
      gq3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 3][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 3][col]), uk4, gq3));
    }
    __syncthreads();
  }

  if (i_base + 0 < L) {
    grad_grad_out[(static_cast<int64_t>(sQTok[w4 + 0]) * 8 + h) * 32 + lane] = gg0;
    grad_qkv[static_cast<int64_t>(sQTok[w4 + 0]) * 768 + h * 32 + lane] = gq0;
  }
  if (i_base + 1 < L) {
    grad_grad_out[(static_cast<int64_t>(sQTok[w4 + 1]) * 8 + h) * 32 + lane] = gg1;
    grad_qkv[static_cast<int64_t>(sQTok[w4 + 1]) * 768 + h * 32 + lane] = gq1;
  }
  if (i_base + 2 < L) {
    grad_grad_out[(static_cast<int64_t>(sQTok[w4 + 2]) * 8 + h) * 32 + lane] = gg2;
    grad_qkv[static_cast<int64_t>(sQTok[w4 + 2]) * 768 + h * 32 + lane] = gq2;
  }
  if (i_base + 3 < L) {
    grad_grad_out[(static_cast<int64_t>(sQTok[w4 + 3]) * 8 + h) * 32 + lane] = gg3;
    grad_qkv[static_cast<int64_t>(sQTok[w4 + 3]) * 768 + h * 32 + lane] = gq3;
  }
}

__global__ void __launch_bounds__(128, 3) c_attn_b2_stream_stage2_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ u_qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ dL,
    const float* __restrict__ JA_buf,
    const float* __restrict__ Zv_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sUQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sTileZs[32][36];
  alignas(16) __shared__ float sTileDS[32][36];
  alignas(16) __shared__ float sTileJA[32][36];
  __shared__ float sBiasAcc[4][33];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[32];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float2 gk0 = make_float2(0.f, 0.f), gk1 = make_float2(0.f, 0.f);
  float2 gk2 = make_float2(0.f, 0.f), gk3 = make_float2(0.f, 0.f);
  float2 gv0 = make_float2(0.f, 0.f), gv1 = make_float2(0.f, 0.f);
  float2 gv2 = make_float2(0.f, 0.f), gv3 = make_float2(0.f, 0.f);

  const int j_col = j_base + lane;
  float bias_acc = 0.0f;

  for (int i_base = 0; i_base < L; i_base += 32) {
    if (tid < 32) {
      const int q_idx = i_base + tid;
      sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int i_row = i_base + rr;
      const int t_q = sQTok[rr];
      if (t_q >= 0) {
        sQ[rr][lane]  = qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sUQ[rr][lane] = u_qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sG[rr][lane]  = grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
      } else {
        sQ[rr][lane] = sUQ[rr][lane] = sG[rr][lane] = 0.0f;
      }
      if (i_row < L && j_col < L) {
        const int64_t m_off = p_head_base + static_cast<int64_t>(i_row) * L + j_col;
        const float zv = Zv_buf[m_off];
        bias_acc = __fadd_rn(bias_acc, zv);
        sTileZs[rr][lane] = __fdiv_rn(zv, kDivisor);
        sTileDS[rr][lane] = __fdiv_rn(dL[m_off], kDivisor);
        sTileJA[rr][lane] = JA_buf[m_off];
      } else {
        sTileZs[rr][lane] = sTileDS[rr][lane] = sTileJA[rr][lane] = 0.0f;
      }
    }
    __syncthreads();

    const int q_cnt = (i_base + 32 <= L) ? 32 : (L - i_base);
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 uq2 = *reinterpret_cast<const float2*>(&sUQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 zs4 = *reinterpret_cast<const float4*>(&sTileZs[ii][sub_j * 4]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sTileDS[ii][sub_j * 4]);
      const float4 ja4 = *reinterpret_cast<const float4*>(&sTileJA[ii][sub_j * 4]);

      gk0.x = __fmaf_rn(zs4.x, q2.x, __fmaf_rn(ds4.x, uq2.x, gk0.x));
      gk0.y = __fmaf_rn(zs4.x, q2.y, __fmaf_rn(ds4.x, uq2.y, gk0.y));
      gk1.x = __fmaf_rn(zs4.y, q2.x, __fmaf_rn(ds4.y, uq2.x, gk1.x));
      gk1.y = __fmaf_rn(zs4.y, q2.y, __fmaf_rn(ds4.y, uq2.y, gk1.y));
      gk2.x = __fmaf_rn(zs4.z, q2.x, __fmaf_rn(ds4.z, uq2.x, gk2.x));
      gk2.y = __fmaf_rn(zs4.z, q2.y, __fmaf_rn(ds4.z, uq2.y, gk2.y));
      gk3.x = __fmaf_rn(zs4.w, q2.x, __fmaf_rn(ds4.w, uq2.x, gk3.x));
      gk3.y = __fmaf_rn(zs4.w, q2.y, __fmaf_rn(ds4.w, uq2.y, gk3.y));

      gv0.x = __fmaf_rn(ja4.x, g2.x, gv0.x); gv0.y = __fmaf_rn(ja4.x, g2.y, gv0.y);
      gv1.x = __fmaf_rn(ja4.y, g2.x, gv1.x); gv1.y = __fmaf_rn(ja4.y, g2.y, gv1.y);
      gv2.x = __fmaf_rn(ja4.z, g2.x, gv2.x); gv2.y = __fmaf_rn(ja4.z, g2.y, gv2.y);
      gv3.x = __fmaf_rn(ja4.w, g2.x, gv3.x); gv3.y = __fmaf_rn(ja4.w, g2.y, gv3.y);
    }
    __syncthreads();
  }

  sBiasAcc[warp][lane] = bias_acc;
  __syncthreads();
  if (warp == 0 && j_col < L && sKEdge[lane] >= 0) {
    const float bsum = __fadd_rn(
        __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]),
        __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]));
    grad_bias8[static_cast<int64_t>(sKEdge[lane]) * 8 + h] = bsum;
  }

  const float2 gks[4] = {gk0, gk1, gk2, gk3};
  const float2 gvs[4] = {gv0, gv1, gv2, gv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int k_local = sub_j * 4 + r;
    if (j_base + k_local < L) {
      const int64_t base = static_cast<int64_t>(sKTok[k_local]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&grad_qkv[base + 256]) = gks[r];
      *reinterpret_cast<float2*>(&grad_qkv[base + 512]) = gvs[r];
    }
  }
}

// =============================================================================
// 5. Terminal Layer-15 1-Query Conservative Center Attention (F + B1 + B2)
// =============================================================================
__global__ void __launch_bounds__(128) c_attn_1q_fwd_kernel(
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out_nodes,
    float* __restrict__ P_1q,
    int n_nodes) {
  __shared__ float sScore[4][128];

  const int bh = blockIdx.x * 4 + threadIdx.y;
  if (bh >= n_nodes * 8) return;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const float q_d = q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];

  float rmax = -INFINITY;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float bj = 0.0f;
    if (j > 0) { const int e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; bj = log_cutoff[e]; }
    const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float sc = __fadd_rn(__fdiv_rn(warp_reduce_sum(__fmul_rn(q_d, k_d)), kDivisor), bj);
    if (j < 128 && lane == 0) sScore[wy][j] = sc;
    if (sc > rmax) rmax = sc;
  }

  float rsum = 0.0f;
  for (int j = 0; j < L; ++j) {
    float sc;
    if (j < 128) {
      sc = __shfl_sync(kFullMask, (lane == 0) ? sScore[wy][j] : 0.0f, 0);
    } else {
      const int e = csr_edges[row_start + j - 1];
      const int t_j = n_nodes + e;
      const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
      sc = __fadd_rn(__fdiv_rn(warp_reduce_sum(__fmul_rn(q_d, k_d)), kDivisor), log_cutoff[e]);
    }
    rsum = __fadd_rn(rsum, expf(__fsub_rn(sc, rmax)));
  }

  float o_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float sc;
    if (j == 0) {
      sc = __shfl_sync(kFullMask, (lane == 0) ? sScore[wy][0] : 0.0f, 0);
    } else {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      if (j < 128) {
        sc = __shfl_sync(kFullMask, (lane == 0) ? sScore[wy][j] : 0.0f, 0);
      } else {
        const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
        sc = __fadd_rn(__fdiv_rn(warp_reduce_sum(__fmul_rn(q_d, k_d)), kDivisor), log_cutoff[e]);
      }
    }
    const float pv = __fdiv_rn(expf(__fsub_rn(sc, rmax)), rsum);
    if (lane == 0) P_1q[static_cast<int64_t>(t_j) * 8 + h] = pv;
    const float v_d = kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
    o_d = __fmaf_rn(pv, v_d, o_d);
  }
  out_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = o_d;
}

template <bool kSaveB2>
__global__ void __launch_bounds__(128) c_attn_1q_b1_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ P_1q,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dq_nodes,
    float* __restrict__ dkv_all,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_1q,
    float* __restrict__ dL_1q,
    int n_nodes) {
  const int bh = blockIdx.x * 4 + threadIdx.y;
  if (bh >= n_nodes * 8) return;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;
  const int lane = threadIdx.x;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const float q_d = q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];
  const float do_d = grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];

  float rdot = 0.0f;
  for (int j = 0; j < L; ++j) {
    const int t_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const float pv = P_1q[static_cast<int64_t>(t_j) * 8 + h];
    const float v_d = kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
    const float dp = warp_reduce_sum(__fmul_rn(do_d, v_d));
    if (lane == 0) {
      if constexpr (kSaveB2) dP_1q[static_cast<int64_t>(t_j) * 8 + h] = dp;
      else dL_1q[static_cast<int64_t>(t_j) * 8 + h] = dp;
    }
    rdot = __fmaf_rn(pv, dp, rdot);
  }

  float dq_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int e = -1;
    int t_j = c;
    if (j > 0) { e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; }
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv = P_1q[th];
    const float dp = kSaveB2 ? dP_1q[th] : dL_1q[th];
    const float dl = __fmul_rn(pv, __fsub_rn(dp, rdot));
    const float ds = __fdiv_rn(dl, kDivisor);
    if (lane == 0) {
      if constexpr (kSaveB2) dL_1q[th] = dl;
      if (e >= 0) d_bias8[static_cast<int64_t>(e) * 8 + h] = dl;
    }
    const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    dq_d = __fmaf_rn(ds, k_d, dq_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane] = __fmul_rn(ds, q_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane] = __fmul_rn(pv, do_d);
  }
  dq_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = dq_d;
}

__global__ void __launch_bounds__(128) c_attn_1q_b2_kernel(
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ grad_out,
    const float* __restrict__ P_1q,
    const float* __restrict__ dP_1q,
    const float* __restrict__ dL_1q,
    const float* __restrict__ uq_nodes,
    const float* __restrict__ ukv_all,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ grad_q_nodes,
    float* __restrict__ grad_kv_all,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    float* __restrict__ tmp_A,
    float* __restrict__ tmp_R,
    int n_nodes) {
  const int bh = blockIdx.x * 4 + threadIdx.y;
  if (bh >= n_nodes * 8) return;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;
  const int lane = threadIdx.x;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;

  const float q_d  = q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];
  const float uq_d = uq_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];
  const float g_d  = grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];

  float dot_pa = 0.0f;
  float dot_pdp = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float ub = 0.0f;
    if (j > 0) {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      ub = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float k_d  = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float uk_d = ukv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float uv_d = ukv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
    const float a_raw = warp_reduce_sum(__fmaf_rn(uq_d, k_d, __fmul_rn(q_d, uk_d)));
    const float av = __fadd_rn(__fdiv_rn(a_raw, kDivisor), ub);
    const float guv = warp_reduce_sum(__fmul_rn(g_d, uv_d));
    const float pv = P_1q[th];
    const float dpv = dP_1q[th];
    if (lane == 0) {
      tmp_A[th] = av;
      tmp_R[th] = guv;
    }
    dot_pa  = __fmaf_rn(pv, av, dot_pa);
    dot_pdp = __fmaf_rn(pv, dpv, dot_pdp);
  }

  float dot_pr = 0.0f;
  for (int j = 0; j < L; ++j) {
    const int t_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv  = P_1q[th];
    const float dpv = dP_1q[th];
    const float av  = tmp_A[th];
    const float guv = tmp_R[th];
    const float ja  = __fmul_rn(pv, __fsub_rn(av, dot_pa));
    const float term1 = __fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp, av));
    const float rv = __fadd_rn(__fsub_rn(term1, __fmul_rn(dpv, dot_pa)), guv);
    if (lane == 0) {
      tmp_A[th] = ja;
      tmp_R[th] = rv;
    }
    dot_pr = __fmaf_rn(pv, rv, dot_pr);
  }

  float gg_d = 0.0f;
  float gq_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int e = -1;
    int t_j = c;
    if (j > 0) { e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; }
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv = P_1q[th];
    const float ja = tmp_A[th];
    const float rv = tmp_R[th];
    const float zv = __fmul_rn(pv, __fsub_rn(rv, dot_pr));
    const float zs = __fdiv_rn(zv, kDivisor);
    const float ds = __fdiv_rn(dL_1q[th], kDivisor);
    if (lane == 0 && e >= 0) grad_bias8[static_cast<int64_t>(e) * 8 + h] = zv;

    const float k_d  = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float v_d  = kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
    const float uk_d = ukv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float uv_d = ukv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];

    gg_d = __fmaf_rn(ja, v_d, __fmaf_rn(pv, uv_d, gg_d));
    gq_d = __fmaf_rn(zs, k_d, __fmaf_rn(ds, uk_d, gq_d));

    grad_kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane] = __fmaf_rn(zs, q_d, __fmul_rn(ds, uq_d));
    grad_kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane] = __fmul_rn(ja, g_d);
  }
  grad_grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = gg_d;
  grad_q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = gq_d;
}

// =============================================================================
// Host Entrypoints
// =============================================================================
std::tuple<at::Tensor, at::Tensor> c_rms_join_fwd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    double eps) {
  TORCH_CHECK(nodes_256.is_cuda() && edges.is_cuda() && weight.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(nodes_256.is_contiguous() && edges.is_contiguous() && weight.is_contiguous(), "Contiguous tensors required");
  TORCH_CHECK(aligned16(nodes_256) && aligned16(edges) && aligned16(weight), "16-byte alignment required");
  const c10::cuda::CUDAGuard guard(nodes_256.device());
  const int64_t n = nodes_256.size(0);
  const int64_t total = n + edges.size(0);
  auto out = at::empty({total, 256}, nodes_256.options());
  auto inv = at::empty({total}, nodes_256.options());
  if (total == 0) return {out, inv};
  const auto stream = at::cuda::getCurrentCUDAStream(nodes_256.get_device());
  c_rms_join_w256_fwd_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(32, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      inv.mutable_data_ptr<float>(),
      static_cast<int>(n), static_cast<int>(total), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, inv};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_impl(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    bool needs_weight,
    const at::Tensor& nodes_add,
    bool has_na,
    const at::Tensor& edges_add1,
    bool has_ea1,
    const at::Tensor& edges_add2,
    bool has_ea2) {
  TORCH_CHECK(grad_x_norm.is_cuda() && grad_x_norm.is_contiguous() && aligned16(grad_x_norm) &&
              (!has_na || (nodes_add.is_contiguous() && aligned16(nodes_add))) &&
              (!has_ea1 || (edges_add1.is_contiguous() && aligned16(edges_add1))) &&
              (!has_ea2 || (edges_add2.is_contiguous() && aligned16(edges_add2))),
              "c_rms_split_b1_impl requires 16B-aligned contiguous CUDA FP32");
  const c10::cuda::CUDAGuard guard(nodes_256.device());
  const int64_t n = nodes_256.size(0);
  const int64_t total = n + edges.size(0);
  auto d_nodes = at::empty_like(nodes_256);
  auto d_edges = at::empty_like(edges);
  if (total == 0) return {d_nodes, d_edges, needs_weight ? at::zeros_like(weight) : at::Tensor()};
  auto d_weight = needs_weight ? at::empty_like(weight) : at::Tensor();

  const float4* na_p = has_na ? reinterpret_cast<const float4*>(nodes_add.const_data_ptr<float>()) : nullptr;
  const float4* ea1_p = has_ea1 ? reinterpret_cast<const float4*>(edges_add1.const_data_ptr<float>()) : nullptr;
  const float4* ea2_p = has_ea2 ? reinterpret_cast<const float4*>(edges_add2.const_data_ptr<float>()) : nullptr;

  const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((total + 15) / 16)), 560);
  const auto stream = at::cuda::getCurrentCUDAStream(nodes_256.get_device());
  if (needs_weight) {
    auto partials = at::empty({num_ctas, 256}, nodes_256.options());
    c_rms_split_w256_b1_kernel<true><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        na_p, ea1_p, ea2_p,
        static_cast<int>(n), static_cast<int>(total),
        reinterpret_cast<float4*>(d_nodes.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_float4_partials_kernel<<<2, dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_ctas, 64, reinterpret_cast<float4*>(d_weight.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    c_rms_split_w256_b1_kernel<false><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        na_p, ea1_p, ea2_p,
        static_cast<int>(n), static_cast<int>(total),
        reinterpret_cast<float4*>(d_nodes.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()),
        nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {d_nodes, d_edges, d_weight};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    bool needs_weight) {
  return c_rms_split_b1_impl(
      grad_x_norm, nodes_256, edges, weight, inv_rms, needs_weight,
      at::Tensor(), false, at::Tensor(), false, at::Tensor(), false);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2(
    const at::Tensor& dir_nodes,
    const at::Tensor& dir_edges,
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    bool needs_u,
    bool needs_x,
    bool needs_w) {
  TORCH_CHECK(dir_nodes.is_cuda() && dir_edges.is_cuda() && dir_nodes.is_contiguous() && dir_edges.is_contiguous() &&
              aligned16(dir_nodes) && aligned16(dir_edges) && aligned16(grad_x_norm),
              "c_rms_split_b2 requires 16B-aligned contiguous CUDA FP32");
  const c10::cuda::CUDAGuard guard(nodes_256.device());
  const int64_t n = nodes_256.size(0);
  const int64_t total = n + edges.size(0);
  auto grad_u = needs_u ? at::empty_like(grad_x_norm) : at::Tensor();
  auto grad_nodes = needs_x ? at::empty_like(nodes_256) : at::Tensor();
  auto grad_edges = needs_x ? at::empty_like(edges) : at::Tensor();
  if (total == 0) return {grad_u, grad_nodes, grad_edges, needs_w ? at::zeros_like(weight) : at::Tensor()};
  auto grad_w = needs_w ? at::empty_like(weight) : at::Tensor();

  const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((total + 15) / 16)), 560);
  auto partials = needs_w ? at::empty({num_ctas, 256}, nodes_256.options()) : at::Tensor();
  const auto stream = at::cuda::getCurrentCUDAStream(nodes_256.get_device());

  const auto* dn_p = reinterpret_cast<const float4*>(dir_nodes.const_data_ptr<float>());
  const auto* de_p = reinterpret_cast<const float4*>(dir_edges.const_data_ptr<float>());
  const auto* u_p  = reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>());
  const auto* n_p  = reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>());
  const auto* e_p  = reinterpret_cast<const float4*>(edges.const_data_ptr<float>());
  const auto* w_p  = reinterpret_cast<const float4*>(weight.const_data_ptr<float>());
  const auto* i_p  = inv_rms.const_data_ptr<float>();
  auto* gu_p = needs_u ? reinterpret_cast<float4*>(grad_u.mutable_data_ptr<float>()) : nullptr;
  auto* gn_p = needs_x ? reinterpret_cast<float4*>(grad_nodes.mutable_data_ptr<float>()) : nullptr;
  auto* ge_p = needs_x ? reinterpret_cast<float4*>(grad_edges.mutable_data_ptr<float>()) : nullptr;
  auto* pw_p = needs_w ? reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()) : nullptr;

  const int mask = (needs_u ? 4 : 0) | (needs_x ? 2 : 0) | (needs_w ? 1 : 0);
  #define CASE_B2(M, NU, NX, NW) \
    case M: \
      c_rms_split_w256_b2_kernel<NU, NX, NW><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>( \
          dn_p, de_p, u_p, n_p, e_p, w_p, i_p, static_cast<int>(n), static_cast<int>(total), \
          gu_p, gn_p, ge_p, pw_p); \
      break;
  switch (mask) {
    CASE_B2(0, false, false, false)
    CASE_B2(1, false, false, true)
    CASE_B2(2, false, true,  false)
    CASE_B2(3, false, true,  true)
    CASE_B2(4, true,  false, false)
    CASE_B2(5, true,  false, true)
    CASE_B2(6, true,  true,  false)
    CASE_B2(7, true,  true,  true)
  }
  #undef CASE_B2
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (needs_w) {
    reduce_float4_partials_kernel<<<2, dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_ctas, 64, reinterpret_cast<float4*>(grad_w.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_u, grad_nodes, grad_edges, grad_w};
}

at::Tensor c_join_rows_w256(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous() && aligned16(a) && aligned16(b),
              "16B-aligned contiguous CUDA tensors required");
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t na = a.size(0);
  const int64_t total = na + b.size(0);
  auto out = at::empty({total, 256}, a.options());
  if (total == 0) return out;
  const auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
  c_join_rows_w256_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(64, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      static_cast<int>(na), static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor c_bias_residual_inplace(at::Tensor& gemm, const at::Tensor& bias, const at::Tensor& skip) {
  TORCH_CHECK(gemm.is_cuda() && bias.is_cuda() && skip.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(gemm.is_contiguous() && bias.is_contiguous() && skip.is_contiguous(), "Contiguous tensors required");
  TORCH_CHECK(gemm.sizes() == skip.sizes() && gemm.dim() == 2 && bias.dim() == 1 && gemm.size(1) == bias.size(0),
              "c_bias_residual_inplace shape mismatch");
  TORCH_CHECK(gemm.size(1) % 4 == 0 && aligned16(gemm) && aligned16(bias) && aligned16(skip),
              "16-byte alignment and width % 4 == 0 required");
  const c10::cuda::CUDAGuard guard(gemm.device());
  const int64_t rows = gemm.size(0);
  if (rows == 0) return gemm;
  const int vec_cols = static_cast<int>(gemm.size(1) / 4);
  const auto stream = at::cuda::getCurrentCUDAStream(gemm.get_device());
  const int64_t total_vec = rows * vec_cols;
  const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
  const unsigned blocks = static_cast<unsigned>((total_vec + 255) / 256);
  c_bias_residual_inplace_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<float4*>(gemm.mutable_data_ptr<float>()),
      reinterpret_cast<const float4*>(bias.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(skip.const_data_ptr<float>()),
      vec_cols, vec_mask, total_vec);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return gemm;
}

std::tuple<at::Tensor, at::Tensor> c_bias_split_edge_residual_w256(
    const at::Tensor& raw_out,
    const at::Tensor& bias,
    const at::Tensor& edges,
    int64_t n_nodes) {
  TORCH_CHECK(raw_out.is_cuda() && bias.is_cuda() && edges.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(raw_out.is_contiguous() && bias.is_contiguous() && edges.is_contiguous(), "Contiguous tensors required");
  TORCH_CHECK(aligned16(raw_out) && aligned16(bias) && aligned16(edges), "16-byte alignment required");
  const c10::cuda::CUDAGuard guard(raw_out.device());
  const int64_t e = edges.size(0);
  const int64_t total = n_nodes + e;
  TORCH_CHECK(raw_out.size(0) == total && raw_out.size(1) == 256 && bias.numel() == 256 && edges.size(1) == 256,
              "c_bias_split_edge_residual_w256 shape mismatch");
  auto nd = at::empty({n_nodes, 256}, raw_out.options());
  auto edges_next = at::empty_like(edges);
  if (total == 0) return {nd, edges_next};
  const auto stream = at::cuda::getCurrentCUDAStream(raw_out.get_device());
  c_bias_split_edge_residual_w256_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(64, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(raw_out.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(bias.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
      reinterpret_cast<float4*>(nd.mutable_data_ptr<float>()),
      reinterpret_cast<float4*>(edges_next.mutable_data_ptr<float>()),
      static_cast<int>(n_nodes),
      static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {nd, edges_next};
}

at::Tensor c_col_sum_fp32(const at::Tensor& grad_out) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "c_col_sum_fp32 requires contiguous CUDA FP32");
  const int64_t cols = grad_out.size(-1);
  TORCH_CHECK(cols >= 4 && cols % 4 == 0, "c_col_sum_fp32 requires cols divisible by 4");
  const int64_t rows = grad_out.numel() / cols;
  const c10::cuda::CUDAGuard guard(grad_out.device());
  if (rows == 0) return at::zeros({cols}, grad_out.options());
  if (!aligned16(grad_out)) return grad_out.reshape({rows, cols}).sum(0);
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
    c_col_sum_contiguous_partials_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
        static_cast<int>(rows), vec_cols, rows_per_split,
        reinterpret_cast<float4*>(out.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  auto partials = at::empty({num_splits, cols}, grad_out.options());
  c_col_sum_contiguous_partials_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
      static_cast<int>(rows), vec_cols, rows_per_split,
      reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  reduce_float4_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
      reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
      num_splits, vec_cols, reinterpret_cast<float4*>(out.mutable_data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor c_pack15_w256(at::TensorList parts) {
  TORCH_CHECK(parts.size() == 15, "c_pack15_w256 requires exactly 15 tensors");
  const auto& first = parts[0];
  TORCH_CHECK(first.is_cuda() && first.dim() == 2 && first.size(1) == 256, "Expected [rows, 256] CUDA FP32");
  const int64_t rows = first.size(0);
  const c10::cuda::CUDAGuard guard(first.device());
  auto out = at::empty({rows, 3840}, first.options());
  if (rows == 0) return out;
  Ptr15 src{};
  for (int i = 0; i < 15; ++i) {
    TORCH_CHECK(parts[i].is_cuda() && parts[i].is_contiguous() && aligned16(parts[i]) &&
                parts[i].sizes() == first.sizes() && parts[i].scalar_type() == at::kFloat,
                "All 15 parts must be 16B-aligned contiguous [rows, 256] CUDA FP32");
    src.p[i] = reinterpret_cast<const float4*>(parts[i].const_data_ptr<float>());
  }
  const auto stream = at::cuda::getCurrentCUDAStream(first.get_device());
  c_pack15_w256_kernel<<<dim3(15, static_cast<unsigned>((rows + 3) / 4)), dim3(64, 4), 0, stream>>>(
      src, reinterpret_cast<float4*>(out.mutable_data_ptr<float>()), static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<at::Tensor, at::Tensor> c_add_slice_silu_fwd(
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& p_msg) {
  TORCH_CHECK(p_init_all.is_cuda() && p_msg.is_cuda() && p_init_all.is_contiguous() && p_msg.is_contiguous() &&
              aligned16(p_init_all) && aligned16(p_msg) && p_init_all.size(1) == 3840 && p_msg.size(1) == 256 &&
              p_init_all.size(0) == p_msg.size(0) && block_idx >= 0 && block_idx < 15,
              "c_add_slice_silu_fwd invalid arguments");
  const c10::cuda::CUDAGuard guard(p_msg.device());
  const int64_t rows = p_msg.size(0);
  auto hidden = at::empty_like(p_msg);
  auto preact = at::empty_like(p_msg);
  if (rows == 0) return {hidden, preact};
  const auto stream = at::cuda::getCurrentCUDAStream(p_msg.get_device());
  c_add_slice_silu_fwd_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(64, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(p_init_all.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      reinterpret_cast<const float4*>(p_msg.const_data_ptr<float>()),
      reinterpret_cast<float4*>(hidden.mutable_data_ptr<float>()),
      reinterpret_cast<float4*>(preact.mutable_data_ptr<float>()),
      static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {hidden, preact};
}

at::Tensor c_add_slice_w256(
    const at::Tensor& stacked_15,
    int64_t block_idx,
    const at::Tensor& other_256) {
  TORCH_CHECK(stacked_15.is_cuda() && other_256.is_cuda() && stacked_15.is_contiguous() && other_256.is_contiguous() &&
              aligned16(stacked_15) && aligned16(other_256) && stacked_15.size(1) == 3840 && other_256.size(1) == 256 &&
              stacked_15.size(0) == other_256.size(0) && block_idx >= 0 && block_idx < 15,
              "c_add_slice_w256 invalid arguments");
  const c10::cuda::CUDAGuard guard(other_256.device());
  const int64_t rows = other_256.size(0);
  auto out = at::empty_like(other_256);
  if (rows == 0) return out;
  const auto stream = at::cuda::getCurrentCUDAStream(other_256.get_device());
  c_add_slice_w256_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(64, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(stacked_15.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      reinterpret_cast<const float4*>(other_256.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor c_silu_first_local(const at::Tensor& x, const at::Tensor& upstream) {
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty_like(x);
  const int64_t n4 = x.numel() / 4;
  if (n4 > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    c_silu_first_vec4_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()),
        reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
        n4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor> c_silu_second_local(
    const at::Tensor& x,
    const at::Tensor& upstream,
    const at::Tensor& direction,
    bool needs_x,
    bool needs_up) {
  const c10::cuda::CUDAGuard guard(x.device());
  auto dx = needs_x ? at::empty_like(x) : at::Tensor();
  auto dg = needs_up ? at::empty_like(upstream) : at::Tensor();
  const int64_t n4 = x.numel() / 4;
  if (n4 > 0 && (needs_x || needs_up)) {
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
    const auto* xp = reinterpret_cast<const float4*>(x.const_data_ptr<float>());
    const auto* gp = needs_x ? reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()) : nullptr;
    const auto* vp = reinterpret_cast<const float4*>(direction.const_data_ptr<float>());
    auto* dxp = needs_x ? reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()) : nullptr;
    auto* dgp = needs_up ? reinterpret_cast<float4*>(dg.mutable_data_ptr<float>()) : nullptr;
    if (needs_x && needs_up) {
      c_silu_second_vec4_kernel<true, true><<<blocks, 256, 0, stream>>>(xp, gp, vp, dxp, dgp, n4);
    } else if (needs_x) {
      c_silu_second_vec4_kernel<true, false><<<blocks, 256, 0, stream>>>(xp, gp, vp, dxp, dgp, n4);
    } else {
      c_silu_second_vec4_kernel<false, true><<<blocks, 256, 0, stream>>>(xp, gp, vp, dxp, dgp, n4);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dx, dg};
}

std::tuple<at::Tensor, at::Tensor> c_reverse_prepare_w256(
    const at::Tensor& edges,
    const c10::optional<at::Tensor>& baseline_opt,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    bool write_packed,
    bool write_residual) {
  const c10::cuda::CUDAGuard guard(edges.device());
  const int64_t rows = edges.size(0);
  auto packed = write_packed ? at::empty({rows, 512}, edges.options()) : at::Tensor();
  auto residual = write_residual ? at::empty({rows, 256}, edges.options()) : at::Tensor();
  if (rows == 0 || (!write_packed && !write_residual)) return {packed, residual};

  const bool has_base = baseline_opt.has_value() && baseline_opt->defined();
  const auto* e_p = reinterpret_cast<const float4*>(edges.const_data_ptr<float>());
  const auto* b_p = has_base ? reinterpret_cast<const float4*>(baseline_opt->const_data_ptr<float>()) : nullptr;
  const auto* c_p = cutoff.const_data_ptr<float>();
  const auto* r_p = reverse.const_data_ptr<int64_t>();
  const auto* v_p = valid.const_data_ptr<bool>();
  auto* pk_p = write_packed ? reinterpret_cast<float4*>(packed.mutable_data_ptr<float>()) : nullptr;
  auto* rs_p = write_residual ? reinterpret_cast<float4*>(residual.mutable_data_ptr<float>()) : nullptr;

  const auto stream = at::cuda::getCurrentCUDAStream(edges.get_device());
  const unsigned blocks = static_cast<unsigned>((rows + 3) / 4);
  const int mask = (write_packed ? 4 : 0) | (write_residual ? 2 : 0) | (has_base ? 1 : 0);
  #define CASE_REV_PREP(M, WP, WR, HB) \
    case M: \
      c_reverse_prepare_w256_kernel<WP, WR, HB><<<blocks, dim3(64, 4), 0, stream>>>( \
          e_p, b_p, c_p, r_p, v_p, pk_p, rs_p, static_cast<int>(rows)); \
      break;
  switch (mask) {
    CASE_REV_PREP(2, false, true,  false)
    CASE_REV_PREP(3, false, true,  true)
    CASE_REV_PREP(4, true,  false, false)
    CASE_REV_PREP(5, true,  false, true)
    CASE_REV_PREP(6, true,  true,  false)
    CASE_REV_PREP(7, true,  true,  true)
    default: break;
  }
  #undef CASE_REV_PREP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, residual};
}

at::Tensor c_reverse_transpose_w256(
    const c10::optional<at::Tensor>& packed_opt,
    const c10::optional<at::Tensor>& residual_opt,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid) {
  const c10::cuda::CUDAGuard guard(cutoff.device());
  const int64_t rows = cutoff.size(0);
  auto edge_grad = at::empty({rows, 256}, cutoff.options());
  if (rows == 0) return edge_grad;

  const bool has_p = packed_opt.has_value() && packed_opt->defined();
  const bool has_r = residual_opt.has_value() && residual_opt->defined();
  at::Tensor p_c, r_c;
  if (has_p) {
    p_c = packed_opt->contiguous();
    if (!aligned16(p_c)) p_c = p_c.clone();
  }
  if (has_r) {
    r_c = residual_opt->contiguous();
    if (!aligned16(r_c)) r_c = r_c.clone();
  }
  const auto* p_p = has_p ? reinterpret_cast<const float4*>(p_c.const_data_ptr<float>()) : nullptr;
  const auto* r_p = has_r ? reinterpret_cast<const float4*>(r_c.const_data_ptr<float>()) : nullptr;
  const auto* c_p = cutoff.const_data_ptr<float>();
  const auto* rev_p = reverse.const_data_ptr<int64_t>();
  const auto* val_p = valid.const_data_ptr<bool>();
  auto* eg_p = reinterpret_cast<float4*>(edge_grad.mutable_data_ptr<float>());

  const auto stream = at::cuda::getCurrentCUDAStream(cutoff.get_device());
  const unsigned blocks = static_cast<unsigned>((rows + 3) / 4);
  if (has_p && has_r) {
    c_reverse_transpose_w256_kernel<true, true><<<blocks, dim3(64, 4), 0, stream>>>(
        p_p, r_p, c_p, rev_p, val_p, eg_p, static_cast<int>(rows));
  } else if (has_p) {
    c_reverse_transpose_w256_kernel<true, false><<<blocks, dim3(64, 4), 0, stream>>>(
        p_p, nullptr, c_p, rev_p, val_p, eg_p, static_cast<int>(rows));
  } else if (has_r) {
    c_reverse_transpose_w256_kernel<false, true><<<blocks, dim3(64, 4), 0, stream>>>(
        nullptr, r_p, c_p, rev_p, val_p, eg_p, static_cast<int>(rows));
  } else {
    edge_grad.zero_();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return edge_grad;
}

std::tuple<at::Tensor, at::Tensor> c_attn_fwd(
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len_gt64,
    int64_t quad_total) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == at::kFloat, "qkv must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t total_tokens = qkv.size(0);
  auto out = at::empty({total_tokens, 256}, qkv.options());
  auto P = at::empty({quad_total * 8}, qkv.options());
  if (n_nodes == 0) return {out, P};

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;
  const auto stream = at::cuda::getCurrentCUDAStream(dev);

  if (e113_lt::tf32_enabled()) {
    if (n_gt128 > 0) {
      const unsigned q_blocks = static_cast<unsigned>((max_len_gt64 + 63) / 64);
      e113_c_tf32::c_attn_fwd_tf32_stream_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
          qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(), static_cast<int>(n_nodes));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w128 > 0) {
      e113_c_tf32::c_attn_fwd_tf32_small_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 128, 0, stream>>>(
          qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt128));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w64 > 0) {
      e113_c_tf32::c_attn_fwd_tf32_small_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
          qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt64));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w32 > 0) {
      const int total_bh = static_cast<int>(count_w32 * 8);
      e113_c_tf32::c_attn_fwd_tf32_w32_warp_kernel<<<static_cast<unsigned>((total_bh + 3) / 4), dim3(32, 4), 0, stream>>>(
          qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt32), total_bh);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {out, P};
  }

  if (n_gt128 > 0) {
    const unsigned q_blocks = static_cast<unsigned>((max_len_gt64 + 15) / 16);
    c_attn_fwd_streaming_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(), static_cast<int>(n_nodes));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    c_attn_fwd_small_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    c_attn_fwd_small_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    c_attn_fwd_small_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), P.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {out, P};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_attn_b1(
    const at::Tensor& grad_out,
    const at::Tensor& qkv,
    const at::Tensor& P,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t quad_total,
    bool save_for_b2) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "grad_out must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto dqkv = at::empty_like(qkv);
  auto dP = save_for_b2 ? at::empty({quad_total * 8}, qkv.options()) : at::Tensor();
  auto dL = (save_for_b2 || n_gt128 > 0) ? at::empty({quad_total * 8}, qkv.options()) : at::Tensor();
  if (n_nodes == 0) return {dqkv, at::zeros({n_edges}, qkv.options()), dP, save_for_b2 ? dL : at::Tensor()};
  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, qkv.options()) : at::zeros({n_edges}, qkv.options());

  auto d_bias8 = at::zeros({n_edges, 8}, qkv.options());
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (e113_lt::tf32_enabled()) {
    if (n_gt128 > 0) {
      const unsigned q_blocks = static_cast<unsigned>((max_len + 63) / 64);
      const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
      if (save_for_b2) {
        e113_c_tf32::c_attn_b1_tf32_stream_pass1_kernel<true><<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
            static_cast<int>(n_nodes), 0);
      } else {
        e113_c_tf32::c_attn_b1_tf32_stream_pass1_kernel<false><<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), nullptr, dL.mutable_data_ptr<float>(),
            static_cast<int>(n_nodes), 0);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      e113_c_tf32::c_attn_b1_tf32_stream_pass2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 64, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          dL.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w128 > 0) {
      if (save_for_b2) {
        e113_c_tf32::c_attn_b1_tf32_keyowner_kernel<4, true><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
            dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
            static_cast<int>(n_nodes), static_cast<int>(n_gt128));
      } else {
        e113_c_tf32::c_attn_b1_tf32_keyowner_kernel<4, false><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
            nullptr, nullptr,
            static_cast<int>(n_nodes), static_cast<int>(n_gt128));
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w64 > 0) {
      if (save_for_b2) {
        e113_c_tf32::c_attn_b1_tf32_keyowner_kernel<2, true><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
            dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
            static_cast<int>(n_nodes), static_cast<int>(n_gt64));
      } else {
        e113_c_tf32::c_attn_b1_tf32_keyowner_kernel<2, false><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
            nullptr, nullptr,
            static_cast<int>(n_nodes), static_cast<int>(n_gt64));
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w32 > 0) {
      if (save_for_b2) {
        e113_c_tf32::c_attn_b1_tf32_keyowner_kernel<1, true><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
            dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
            static_cast<int>(n_nodes), static_cast<int>(n_gt32));
      } else {
        e113_c_tf32::c_attn_b1_tf32_keyowner_kernel<1, false><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
            grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
            row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
            center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
            dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
            nullptr, nullptr,
            static_cast<int>(n_nodes), static_cast<int>(n_gt32));
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (n_edges > 0) {
      sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
          d_bias8.const_data_ptr<float>(), d_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dqkv, d_bias, dP, save_for_b2 ? dL : at::Tensor()};
  }

  if (n_gt128 > 0) {
    const unsigned q_blocks = static_cast<unsigned>((max_len + 15) / 16);
    const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    if (save_for_b2) {
      c_attn_b1_stream_pass1_kernel<true><<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), 0);
    } else {
      c_attn_b1_stream_pass1_kernel<false><<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), nullptr, dL.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), 0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    c_attn_b1_stream_pass2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
        dL.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (count_w128 > 0) {
    if (save_for_b2) {
      c_attn_b1_w128_fused_kernel<true><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    } else {
      c_attn_b1_w128_fused_kernel<false><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          nullptr, nullptr,
          static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (count_w64 > 0) {
    if (save_for_b2) {
      c_attn_b1_w64_fused_kernel<true><<<static_cast<unsigned>(count_w64 * 8), 256, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    } else {
      c_attn_b1_w64_fused_kernel<false><<<static_cast<unsigned>(count_w64 * 8), 256, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          nullptr, nullptr,
          static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (count_w32 > 0) {
    if (save_for_b2) {
      c_attn_b1_w32_kernel<true><<<static_cast<unsigned>(count_w32 * 8), 128, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          dP.mutable_data_ptr<float>(), dL.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    } else {
      c_attn_b1_w32_kernel<false><<<static_cast<unsigned>(count_w32 * 8), 128, 0, stream>>>(
          grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), P.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(),
          nullptr, nullptr,
          static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (n_edges > 0) {
    sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
        d_bias8.const_data_ptr<float>(), d_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dqkv, d_bias, dP, save_for_b2 ? dL : at::Tensor()};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_attn_b2(
    const at::Tensor& qkv,
    const at::Tensor& grad_out,
    const at::Tensor& P,
    const at::Tensor& dP,
    const at::Tensor& dL,
    const at::Tensor& u_qkv,
    const c10::optional<at::Tensor>& u_log_cutoff_opt,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t quad_total) {
  TORCH_CHECK(u_qkv.is_cuda() && u_qkv.is_contiguous() && u_qkv.scalar_type() == at::kFloat,
              "u_qkv must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto grad_qkv = at::empty_like(qkv);
  auto grad_g = at::empty_like(grad_out);
  if (n_nodes == 0) return {grad_qkv, at::zeros({n_edges}, qkv.options()), grad_g};
  auto grad_bias = (n_edges > 0) ? at::empty({n_edges}, qkv.options()) : at::zeros({n_edges}, qkv.options());

  const bool has_ub = u_log_cutoff_opt.has_value() && u_log_cutoff_opt->defined();
  const float* ub_p = has_ub ? u_log_cutoff_opt->const_data_ptr<float>() : nullptr;
  auto grad_bias8 = at::zeros({n_edges, 8}, qkv.options());
  const auto stream = at::cuda::getCurrentCUDAStream(dev);

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (e113_lt::tf32_enabled()) {
    if (n_gt128 > 0) {
      auto JA_buf = at::empty({quad_total * 8}, qkv.options());
      auto Zv_buf = at::empty({quad_total * 8}, qkv.options());
      const unsigned q_blocks = static_cast<unsigned>((max_len + 63) / 64);
      const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
      e113_c_tf32::c_attn_b2_tf32_stream_stage1_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
          qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
          P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
          u_qkv.const_data_ptr<float>(), ub_p, has_ub,
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
          JA_buf.mutable_data_ptr<float>(), Zv_buf.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      e113_c_tf32::c_attn_b2_tf32_stream_stage2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 64, 0, stream>>>(
          qkv.const_data_ptr<float>(), u_qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
          dL.const_data_ptr<float>(), JA_buf.const_data_ptr<float>(), Zv_buf.const_data_ptr<float>(),
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          grad_qkv.mutable_data_ptr<float>(), grad_bias8.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w128 > 0) {
      e113_c_tf32::ensure_b2_tf32_dyn_smem(dev);
      e113_c_tf32::c_attn_b2_tf32_keyowner_dyn_kernel<4><<<
          static_cast<unsigned>(count_w128 * 8), 256,
          sizeof(e113_c_tf32::CB2KeyOwnerSmem<4>), stream>>>(
          qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
          P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
          u_qkv.const_data_ptr<float>(), ub_p, has_ub,
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
          grad_bias8.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt128));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w64 > 0) {
      e113_c_tf32::c_attn_b2_tf32_keyowner_static_kernel<2><<<
          static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
          qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
          P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
          u_qkv.const_data_ptr<float>(), ub_p, has_ub,
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
          grad_bias8.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt64));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w32 > 0) {
      e113_c_tf32::c_attn_b2_tf32_keyowner_static_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
          qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
          P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
          u_qkv.const_data_ptr<float>(), ub_p, has_ub,
          row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
          grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
          grad_bias8.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes), static_cast<int>(n_gt32));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (n_edges > 0) {
      sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
          grad_bias8.const_data_ptr<float>(), grad_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {grad_qkv, grad_bias, grad_g};
  }

  if (n_gt128 > 0) {
    auto JA_buf = at::empty({quad_total * 8}, qkv.options());
    auto Zv_buf = at::empty({quad_total * 8}, qkv.options());
    const unsigned q_blocks = static_cast<unsigned>((max_len + 15) / 16);
    const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    c_attn_b2_stream_stage1_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        JA_buf.mutable_data_ptr<float>(), Zv_buf.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    c_attn_b2_stream_stage2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), u_qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        dL.const_data_ptr<float>(), JA_buf.const_data_ptr<float>(), Zv_buf.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_bias8.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (count_w128 > 0) {
    ensure_b2_w128_smem(dev);
    c_attn_b2_w128_fused_kernel<<<static_cast<unsigned>(count_w128 * 8), 256, kB2W128SmemBytes, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (count_w64 > 0) {
    c_attn_b2_w64_fused_kernel<<<static_cast<unsigned>(count_w64 * 8), 256, 0, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (count_w32 > 0) {
    c_attn_b2_w32_kernel<<<static_cast<unsigned>(count_w32 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        P.const_data_ptr<float>(), dP.const_data_ptr<float>(), dL.const_data_ptr<float>(),
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), quad_ptr.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (n_edges > 0) {
    sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
        grad_bias8.const_data_ptr<float>(), grad_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_qkv, grad_bias, grad_g};
}

std::tuple<at::Tensor, at::Tensor> c_attn_1q_fwd(
    const at::Tensor& q_nodes,
    const at::Tensor& kv_all,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order) {
  const c10::cuda::CUDAGuard guard(q_nodes.device());
  const int64_t n_nodes = q_nodes.size(0);
  const int64_t total_tokens = kv_all.size(0);
  auto out_nodes = at::empty({n_nodes, 256}, q_nodes.options());
  auto P_1q = at::empty({total_tokens, 8}, q_nodes.options());
  if (n_nodes == 0) return {out_nodes, P_1q};
  const auto stream = at::cuda::getCurrentCUDAStream(q_nodes.get_device());
  if (e113_lt::tf32_enabled()) {
    e113_c_tf32::c_attn_1q_fwd_tf32_kernel<<<static_cast<unsigned>((n_nodes * 8 + 3) / 4), dim3(32, 4), 0, stream>>>(
        q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        out_nodes.mutable_data_ptr<float>(), P_1q.mutable_data_ptr<float>(), static_cast<int>(n_nodes));
  } else {
    c_attn_1q_fwd_kernel<<<static_cast<unsigned>((n_nodes * 8 + 3) / 4), dim3(32, 4), 0, stream>>>(
        q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        out_nodes.mutable_data_ptr<float>(), P_1q.mutable_data_ptr<float>(), static_cast<int>(n_nodes));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_nodes, P_1q};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_attn_1q_b1(
    const at::Tensor& grad_out,
    const at::Tensor& q_nodes,
    const at::Tensor& kv_all,
    const at::Tensor& P_1q,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_edges,
    bool save_for_b2) {
  const c10::cuda::CUDAGuard guard(q_nodes.device());
  const int64_t n_nodes = q_nodes.size(0);
  auto dq_nodes = at::empty_like(q_nodes);
  auto dkv_all = at::empty_like(kv_all);
  auto dP_1q = save_for_b2 ? at::empty_like(P_1q) : at::Tensor();
  auto dL_1q = at::empty_like(P_1q);
  if (n_nodes == 0) return {dq_nodes, dkv_all, at::zeros({n_edges}, q_nodes.options()), dP_1q, save_for_b2 ? dL_1q : at::Tensor()};
  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, q_nodes.options()) : at::zeros({n_edges}, q_nodes.options());

  auto d_bias8 = at::zeros({n_edges, 8}, q_nodes.options());
  const auto stream = at::cuda::getCurrentCUDAStream(q_nodes.get_device());
  const unsigned blocks = static_cast<unsigned>((n_nodes * 8 + 3) / 4);
  if (e113_lt::tf32_enabled()) {
    if (save_for_b2) {
      e113_c_tf32::c_attn_1q_b1_tf32_kernel<true><<<blocks, dim3(32, 4), 0, stream>>>(
          grad_out.const_data_ptr<float>(), q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(),
          P_1q.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), dq_nodes.mutable_data_ptr<float>(), dkv_all.mutable_data_ptr<float>(),
          d_bias8.mutable_data_ptr<float>(), dP_1q.mutable_data_ptr<float>(), dL_1q.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes));
    } else {
      e113_c_tf32::c_attn_1q_b1_tf32_kernel<false><<<blocks, dim3(32, 4), 0, stream>>>(
          grad_out.const_data_ptr<float>(), q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(),
          P_1q.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
          center_order.const_data_ptr<int32_t>(), dq_nodes.mutable_data_ptr<float>(), dkv_all.mutable_data_ptr<float>(),
          d_bias8.mutable_data_ptr<float>(), nullptr, dL_1q.mutable_data_ptr<float>(),
          static_cast<int>(n_nodes));
    }
  } else if (save_for_b2) {
    c_attn_1q_b1_kernel<true><<<blocks, dim3(32, 4), 0, stream>>>(
        grad_out.const_data_ptr<float>(), q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(),
        P_1q.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), dq_nodes.mutable_data_ptr<float>(), dkv_all.mutable_data_ptr<float>(),
        d_bias8.mutable_data_ptr<float>(), dP_1q.mutable_data_ptr<float>(), dL_1q.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes));
  } else {
    c_attn_1q_b1_kernel<false><<<blocks, dim3(32, 4), 0, stream>>>(
        grad_out.const_data_ptr<float>(), q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(),
        P_1q.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(), dq_nodes.mutable_data_ptr<float>(), dkv_all.mutable_data_ptr<float>(),
        d_bias8.mutable_data_ptr<float>(), nullptr, dL_1q.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (n_edges > 0) {
    sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
        d_bias8.const_data_ptr<float>(), d_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dq_nodes, dkv_all, d_bias, dP_1q, save_for_b2 ? dL_1q : at::Tensor()};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_attn_1q_b2(
    const at::Tensor& q_nodes,
    const at::Tensor& kv_all,
    const at::Tensor& grad_out,
    const at::Tensor& P_1q,
    const at::Tensor& dP_1q,
    const at::Tensor& dL_1q,
    const at::Tensor& uq_nodes,
    const at::Tensor& ukv_all,
    const c10::optional<at::Tensor>& u_log_cutoff_opt,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_edges) {
  const c10::cuda::CUDAGuard guard(q_nodes.device());
  const int64_t n_nodes = q_nodes.size(0);
  auto grad_q = at::empty_like(q_nodes);
  auto grad_kv = at::empty_like(kv_all);
  auto grad_g = at::empty_like(grad_out);
  if (n_nodes == 0) return {grad_q, grad_kv, at::zeros({n_edges}, q_nodes.options()), grad_g};
  auto grad_bias = (n_edges > 0) ? at::empty({n_edges}, q_nodes.options()) : at::zeros({n_edges}, q_nodes.options());

  const bool has_ub = u_log_cutoff_opt.has_value() && u_log_cutoff_opt->defined();
  const float* ub_p = has_ub ? u_log_cutoff_opt->const_data_ptr<float>() : nullptr;
  auto grad_bias8 = at::zeros({n_edges, 8}, q_nodes.options());
  auto tmp_A = at::empty_like(P_1q);
  auto tmp_R = at::empty_like(P_1q);
  const auto stream = at::cuda::getCurrentCUDAStream(q_nodes.get_device());
  if (e113_lt::tf32_enabled()) {
    e113_c_tf32::c_attn_1q_b2_tf32_kernel<<<static_cast<unsigned>((n_nodes * 8 + 3) / 4), dim3(32, 4), 0, stream>>>(
        q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        P_1q.const_data_ptr<float>(), dP_1q.const_data_ptr<float>(), dL_1q.const_data_ptr<float>(),
        uq_nodes.const_data_ptr<float>(), ukv_all.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_q.mutable_data_ptr<float>(), grad_kv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(), tmp_A.mutable_data_ptr<float>(), tmp_R.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes));
  } else {
    c_attn_1q_b2_kernel<<<static_cast<unsigned>((n_nodes * 8 + 3) / 4), dim3(32, 4), 0, stream>>>(
        q_nodes.const_data_ptr<float>(), kv_all.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        P_1q.const_data_ptr<float>(), dP_1q.const_data_ptr<float>(), dL_1q.const_data_ptr<float>(),
        uq_nodes.const_data_ptr<float>(), ukv_all.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_q.mutable_data_ptr<float>(), grad_kv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(), tmp_A.mutable_data_ptr<float>(), tmp_R.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (n_edges > 0) {
    sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
        grad_bias8.const_data_ptr<float>(), grad_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_q, grad_kv, grad_bias, grad_g};
}

// =============================================================================
// 6. Pure C++ Autograd Nodes (F + B1 + B2, Zero Python GIL / PyNode crossings)
// =============================================================================
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

class CRMSJoinB1Node : public torch::autograd::Function<CRMSJoinB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& grad_x_norm,
      const at::Tensor& nodes_256,
      const at::Tensor& edges,
      const at::Tensor& weight,
      const at::Tensor& inv_rms) {
    ctx->set_materialize_grads(false);
    auto [dn, de, dw_unused] = c_rms_split_b1_impl(
        grad_x_norm, nodes_256, edges, weight, inv_rms, false,
        at::Tensor(), false, at::Tensor(), false, at::Tensor(), false);
    (void)dw_unused;
    ctx->save_for_backward({grad_x_norm, nodes_256, edges, weight, inv_rms});
    return {dn, de};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dir_nodes = grads[0];
    const auto& dir_edges = grads[1];
    if (!dir_nodes.defined() && !dir_edges.defined()) {
      return variable_list(5);
    }
    const auto s = ctx->get_saved_variables();
    const auto& grad_x_norm = s[0];
    const auto& nodes_256 = s[1];
    const auto& edges = s[2];
    const auto& weight = s[3];
    const auto& inv_rms = s[4];
    auto dn_c = dir_nodes.defined() ? prep_aligned16(dir_nodes) : at::zeros_like(nodes_256);
    auto de_c = dir_edges.defined() ? prep_aligned16(dir_edges) : at::zeros_like(edges);
    const bool needs_u = ctx->needs_input_grad(0);
    const bool needs_n = ctx->needs_input_grad(1);
    const bool needs_e = ctx->needs_input_grad(2);
    const bool needs_x = needs_n || needs_e;
    const bool needs_w = ctx->needs_input_grad(3);
    auto [grad_u, grad_nodes, grad_edges, grad_w] = c_rms_split_b2(
        dn_c, de_c, grad_x_norm, nodes_256, edges, weight, inv_rms, needs_u, needs_x, needs_w);
    return {
        needs_u ? grad_u : at::Tensor(),
        needs_n ? grad_nodes : at::Tensor(),
        needs_e ? grad_edges : at::Tensor(),
        needs_w ? grad_w : at::Tensor(),
        at::Tensor()};
  }
};

class CRMSJoinSkipB1Node : public torch::autograd::Function<CRMSJoinSkipB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& grad_x_norm,
      const at::Tensor& d_edges_skip,
      const at::Tensor& nodes_256,
      const at::Tensor& edges,
      const at::Tensor& weight,
      const at::Tensor& inv_rms) {
    ctx->set_materialize_grads(false);
    auto [dn, de, dw_unused] = c_rms_split_b1_impl(
        grad_x_norm, nodes_256, edges, weight, inv_rms, false,
        at::Tensor(), false, d_edges_skip, true, at::Tensor(), false);
    (void)dw_unused;
    ctx->save_for_backward({grad_x_norm, nodes_256, edges, weight, inv_rms});
    return {dn, de};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dir_nodes = grads[0];
    const auto& dir_edges = grads[1];
    if (!dir_nodes.defined() && !dir_edges.defined()) {
      return variable_list(6);
    }
    const auto s = ctx->get_saved_variables();
    const auto& grad_x_norm = s[0];
    const auto& nodes_256 = s[1];
    const auto& edges = s[2];
    const auto& weight = s[3];
    const auto& inv_rms = s[4];
    auto dn_c = dir_nodes.defined() ? prep_aligned16(dir_nodes) : at::zeros_like(nodes_256);
    auto de_c = dir_edges.defined() ? prep_aligned16(dir_edges) : at::zeros_like(edges);
    const bool needs_u = ctx->needs_input_grad(0);
    const bool needs_es = ctx->needs_input_grad(1);
    const bool needs_n = ctx->needs_input_grad(2);
    const bool needs_e = ctx->needs_input_grad(3);
    const bool needs_x = needs_n || needs_e;
    const bool needs_w = ctx->needs_input_grad(4);
    at::Tensor grad_u, grad_nodes, grad_edges, grad_w;
    if (needs_u || needs_x || needs_w) {
      std::tie(grad_u, grad_nodes, grad_edges, grad_w) = c_rms_split_b2(
          dn_c, de_c, grad_x_norm, nodes_256, edges, weight, inv_rms, needs_u, needs_x, needs_w);
    }
    return {
        needs_u ? grad_u : at::Tensor(),
        needs_es && dir_edges.defined() ? de_c : at::Tensor(),
        needs_n ? grad_nodes : at::Tensor(),
        needs_e ? grad_edges : at::Tensor(),
        needs_w ? grad_w : at::Tensor(),
        at::Tensor()};
  }
};

class CRMSJoinFwdNode : public torch::autograd::Function<CRMSJoinFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes_256,
      const at::Tensor& edges,
      const at::Tensor& weight,
      double eps) {
    ctx->set_materialize_grads(false);
    auto [x_norm, inv_rms] = c_rms_join_fwd(nodes_256, edges, weight, eps);
    auto edges_skip = edges.view_as(edges);
    auto nodes_b1 = nodes_256.view_as(nodes_256);
    auto edges_b1 = edges.view_as(edges);
    ctx->save_for_backward({nodes_b1, edges_b1, weight, inv_rms});
    return {x_norm, edges_skip, nodes_b1, edges_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& grad_x_norm = grads[0];
    const auto& d_edges_skip = grads[1];
    const auto& b2_nodes = grads[2];
    const auto& b2_edges = grads[3];
    if (!grad_x_norm.defined() && !d_edges_skip.defined() && !b2_nodes.defined() && !b2_edges.defined()) {
      return variable_list(4);
    }
    const auto s = ctx->get_saved_variables();
    const auto& nodes_256 = s[0];
    const auto& edges = s[1];
    const auto& weight = s[2];
    const auto& inv_rms = s[3];
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool nn = ctx->needs_input_grad(0);
    const bool ne = ctx->needs_input_grad(1);
    const bool nw = !in_b1 && ctx->needs_input_grad(2);

    if (!grad_x_norm.defined()) {
      at::Tensor dn = (nn && b2_nodes.defined()) ? b2_nodes : at::Tensor();
      at::Tensor de;
      if (ne) {
        if (d_edges_skip.defined() && b2_edges.defined()) de = d_edges_skip + b2_edges;
        else if (d_edges_skip.defined()) de = d_edges_skip;
        else de = b2_edges;
      }
      return {dn, de, at::Tensor(), at::Tensor()};
    }

    auto g_c = prep_aligned16(grad_x_norm);

    if (!at::GradMode::is_enabled()) {
      const bool has_na = b2_nodes.defined();
      const bool has_ea1 = d_edges_skip.defined();
      const bool has_ea2 = b2_edges.defined();
      at::Tensor na_c = has_na ? prep_aligned16(b2_nodes) : at::Tensor();
      at::Tensor ea1_c = has_ea1 ? prep_aligned16(d_edges_skip) : at::Tensor();
      at::Tensor ea2_c = has_ea2 ? prep_aligned16(b2_edges) : at::Tensor();
      auto [dn, de, dw] = c_rms_split_b1_impl(
          g_c, nodes_256, edges, weight, inv_rms, nw,
          na_c, has_na, ea1_c, has_ea1, ea2_c, has_ea2);
      return {
          nn ? dn : at::Tensor(),
          ne ? de : at::Tensor(),
          nw ? dw : at::Tensor(),
          at::Tensor()};
    }

    at::Tensor dn, de, dw;
    if (nn || ne) {
      if (d_edges_skip.defined()) {
        auto outs = CRMSJoinSkipB1Node::apply(
            g_c, prep_aligned16(d_edges_skip), nodes_256, edges, weight, inv_rms);
        if (nn) dn = outs[0];
        if (ne) de = outs[1];
      } else {
        auto outs = CRMSJoinB1Node::apply(g_c, nodes_256, edges, weight, inv_rms);
        if (nn) dn = outs[0];
        if (ne) de = outs[1];
      }
      if (nn && b2_nodes.defined()) dn = dn.defined() ? (dn + b2_nodes) : b2_nodes;
      if (ne && b2_edges.defined()) de = de.defined() ? (de + b2_edges) : b2_edges;
    }
    if (nw) {
      auto x_cat = at::cat({nodes_256, edges}, 0);
      dw = (g_c * x_cat * inv_rms.unsqueeze(-1)).sum(0);
    }
    return {dn, de, dw, at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> c_rms_join_autograd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    double eps) {
  auto outs = CRMSJoinFwdNode::apply(nodes_256, edges, weight, eps);
  return {outs[0], outs[1]};
}

class CLinearB1Node : public torch::autograd::Function<CLinearB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,
      const at::Tensor& w) {
    ctx->set_materialize_grads(false);
    auto dx = e113_lt::lt_linear_bwd_dx(dy_c, w);
    ctx->save_for_backward({dy_c, w});
    return dx;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    if (!u_x.defined()) return variable_list(2);
    const auto s = ctx->get_saved_variables();
    auto ux_c = u_x.contiguous();
    at::Tensor d_dy = ctx->needs_input_grad(0) ? e113_lt::lt_linear_fwd(ux_c, s[1]) : at::Tensor();
    at::Tensor d_w = ctx->needs_input_grad(1)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(s[0], ux_c, true, false, c_col_sum_fp32))
        : at::Tensor();
    return {d_dy, d_w};
  }
};

class CLinearFwdNode : public torch::autograd::Function<CLinearFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& w,
      const std::optional<at::Tensor>& b_opt) {
    ctx->set_materialize_grads(false);
    auto x_c = x.contiguous();
    const bool has_b = b_opt.has_value() && b_opt->defined();
    auto y = e113_lt::lt_linear_fwd(
        x_c, w, has_b ? c10::optional<at::Tensor>(*b_opt) : c10::nullopt);
    ctx->save_for_backward({x_c, w});
    ctx->saved_data["has_b"] = has_b;
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(3);
    const auto s = ctx->get_saved_variables();
    const auto& x_c = s[0];
    const auto& w = s[1];
    auto dy_c = dy.contiguous();
    const bool has_b = ctx->saved_data["has_b"].toBool();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && has_b && ctx->needs_input_grad(2);

    if (!at::GradMode::is_enabled()) {
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_c, need_w, need_b, c_col_sum_fp32);
      return {
          need_x ? e113_lt::lt_linear_bwd_dx(dy_c, w) : at::Tensor(),
          dw,
          db};
    }

    at::Tensor dx = need_x ? CLinearB1Node::apply(dy_c, w) : at::Tensor();
    at::Tensor dw = need_w ? at::mm(dy_c.t(), x_c) : at::Tensor();
    at::Tensor db = need_b ? dy_c.sum(0) : at::Tensor();
    return {dx, dw, db};
  }
};

at::Tensor c_linear_autograd(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& b_opt) {
  return CLinearFwdNode::apply(x, w, b_opt);
}

class CLinearSkipB1Node : public torch::autograd::Function<CLinearSkipB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,
      const at::Tensor& w,
      const at::Tensor& d_skip_c) {
    ctx->set_materialize_grads(false);
    auto dx = e113_lt::lt_linear_bwd_dx(dy_c, w, d_skip_c);
    ctx->save_for_backward({dy_c, w});
    return dx;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    if (!u_x.defined()) return variable_list(3);
    const auto s = ctx->get_saved_variables();
    auto ux_c = u_x.contiguous();
    at::Tensor d_dy = ctx->needs_input_grad(0) ? e113_lt::lt_linear_fwd(ux_c, s[1]) : at::Tensor();
    at::Tensor d_w = ctx->needs_input_grad(1)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(s[0], ux_c, true, false, c_col_sum_fp32))
        : at::Tensor();
    at::Tensor d_ds = ctx->needs_input_grad(2) ? ux_c : at::Tensor();
    return {d_dy, d_w, d_ds};
  }
};

class CLinearSkipFwdNode : public torch::autograd::Function<CLinearSkipFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& w,
      const at::Tensor& b) {
    ctx->set_materialize_grads(false);
    auto x_c = x.contiguous();
    auto y = e113_lt::lt_linear_fwd(x_c, w, b);
    auto x_skip = x.view_as(x);
    ctx->save_for_backward({x_c, w});
    return {y, x_skip};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    const auto& d_skip = grads[1];
    if (!dy.defined() && !d_skip.defined()) return variable_list(3);
    const auto s = ctx->get_saved_variables();
    const auto& x_c = s[0];
    const auto& w = s[1];
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && ctx->needs_input_grad(2);

    if (!dy.defined()) {
      return {need_x ? d_skip : at::Tensor(), at::Tensor(), at::Tensor()};
    }

    auto dy_c = dy.contiguous();
    if (!at::GradMode::is_enabled()) {
      at::Tensor dx;
      if (need_x) {
        dx = d_skip.defined()
            ? e113_lt::lt_linear_bwd_dx(dy_c, w, d_skip.contiguous())
            : e113_lt::lt_linear_bwd_dx(dy_c, w);
      }
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_c, need_w, need_b, c_col_sum_fp32);
      return {dx, dw, db};
    }

    at::Tensor dx;
    if (need_x) {
      dx = d_skip.defined()
          ? CLinearSkipB1Node::apply(dy_c, w, d_skip.contiguous())
          : CLinearB1Node::apply(dy_c, w);
    }
    at::Tensor dw = need_w ? at::mm(dy_c.t(), x_c) : at::Tensor();
    at::Tensor db = need_b ? dy_c.sum(0) : at::Tensor();
    return {dx, dw, db};
  }
};

std::tuple<at::Tensor, at::Tensor> c_linear_skip_autograd(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& b) {
  auto outs = CLinearSkipFwdNode::apply(x, w, b);
  return {outs[0], outs[1]};
}

class CLinearBiasResidualB1Node : public torch::autograd::Function<CLinearBiasResidualB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,
      const at::Tensor& w) {
    ctx->set_materialize_grads(false);
    auto dx = e113_lt::lt_linear_bwd_dx(dy_c, w);
    auto d_skip = dy_c.view_as(dy_c);
    ctx->save_for_backward({dy_c, w});
    return {dx, d_skip};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    const auto& u_skip = grads[1];
    if (!u_x.defined() && !u_skip.defined()) {
      return variable_list(2);
    }
    const auto s = ctx->get_saved_variables();
    const auto& dy_c = s[0];
    const auto& w = s[1];
    at::Tensor ux_c = u_x.defined() ? u_x.contiguous() : at::Tensor();
    at::Tensor d_dy;
    if (ctx->needs_input_grad(0)) {
      if (ux_c.defined() && u_skip.defined()) {
        d_dy = e113_lt::lt_linear_fwd(ux_c, w, c10::nullopt, u_skip.contiguous());
      } else if (ux_c.defined()) {
        d_dy = e113_lt::lt_linear_fwd(ux_c, w);
      } else {
        d_dy = u_skip;
      }
    }
    at::Tensor d_w = (ctx->needs_input_grad(1) && ux_c.defined())
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, ux_c, true, false, c_col_sum_fp32))
        : at::Tensor();
    return {d_dy, d_w};
  }
};

class CLinearBiasResidualFwdNode : public torch::autograd::Function<CLinearBiasResidualFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& w,
      const at::Tensor& b,
      const at::Tensor& skip) {
    ctx->set_materialize_grads(false);
    auto x_c = x.contiguous();
    auto skip_c = skip.contiguous();
    if (!aligned16(skip_c)) skip_c = skip_c.clone();
    at::Tensor y;
    if (e113_lt::tf32_enabled()) {
      y = e113_lt::lt_linear_fwd(x_c, w, b, skip_c);
    } else {
      auto raw = at::mm(x_c, w.t());
      y = c_bias_residual_inplace(raw, b, skip_c);
    }
    ctx->save_for_backward({x_c, w});
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(4);
    const auto s = ctx->get_saved_variables();
    const auto& x_c = s[0];
    const auto& w = s[1];
    auto dy_c = dy.contiguous();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && ctx->needs_input_grad(2);
    const bool need_s = ctx->needs_input_grad(3);

    if (!at::GradMode::is_enabled()) {
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_c, need_w, need_b, c_col_sum_fp32);
      return {
          need_x ? e113_lt::lt_linear_bwd_dx(dy_c, w) : at::Tensor(),
          dw,
          db,
          need_s ? dy_c : at::Tensor()};
    }

    at::Tensor dx, ds;
    if (need_x || need_s) {
      auto outs = CLinearBiasResidualB1Node::apply(dy_c, w);
      if (need_x) dx = outs[0];
      if (need_s) ds = outs[1];
    }
    at::Tensor dw = need_w ? at::mm(dy_c.t(), x_c) : at::Tensor();
    at::Tensor db = need_b ? dy_c.sum(0) : at::Tensor();
    return {dx, dw, db, ds};
  }
};

at::Tensor c_linear_bias_residual_autograd(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& b,
    const at::Tensor& skip) {
  return CLinearBiasResidualFwdNode::apply(x, w, b, skip);
}

class CLinearSplitEdgeResidualB1Node : public torch::autograd::Function<CLinearSplitEdgeResidualB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& d_nd_c,
      const at::Tensor& d_e_c,
      const at::Tensor& w_out) {
    ctx->set_materialize_grads(false);
    auto d_out = c_join_rows_w256(d_nd_c, d_e_c);
    auto d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
    auto d_edges = d_e_c.view_as(d_e_c);
    ctx->save_for_backward({d_out, w_out});
    ctx->saved_data["n_nodes"] = d_nd_c.size(0);
    ctx->saved_data["n_edges"] = d_e_c.size(0);
    return {d_context, d_edges};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_context = grads[0];
    const auto& u_edges = grads[1];
    if (!u_context.defined() && !u_edges.defined()) {
      return variable_list(3);
    }
    const auto s = ctx->get_saved_variables();
    const auto& d_out = s[0];
    const auto& w_out = s[1];
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const bool n0 = ctx->needs_input_grad(0);
    const bool n1 = ctx->needs_input_grad(1);
    const bool n2 = ctx->needs_input_grad(2);

    if (u_context.defined()) {
      auto uc_c = u_context.contiguous();
      at::Tensor d_d_nd, d_d_e;
      if (n0 || n1) {
        auto g_dout = e113_lt::lt_linear_fwd(uc_c, w_out);
        if (u_edges.defined() && n1) {
          g_dout.narrow(0, n_nodes, n_edges).add_(u_edges);
        }
        if (n0) d_d_nd = g_dout.narrow(0, 0, n_nodes);
        if (n1) d_d_e = g_dout.narrow(0, n_nodes, n_edges);
      }
      at::Tensor d_w = n2
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, uc_c, true, false, c_col_sum_fp32))
          : at::Tensor();
      return {d_d_nd, d_d_e, d_w};
    }
    return {at::Tensor(), n1 ? u_edges : at::Tensor(), at::Tensor()};
  }
};

class CLinearSplitEdgeResidualFwdNode : public torch::autograd::Function<CLinearSplitEdgeResidualFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& context,
      const at::Tensor& w_out,
      const at::Tensor& b_out,
      const at::Tensor& edges,
      int64_t n_nodes) {
    ctx->set_materialize_grads(false);
    auto context_c = context.contiguous();
    auto edges_c = edges.contiguous();
    if (!aligned16(edges_c)) edges_c = edges_c.clone();
    auto raw_out = e113_lt::lt_linear_fwd(context_c, w_out);
    auto [nd, edges_next] = c_bias_split_edge_residual_w256(raw_out, b_out, edges_c, n_nodes);
    ctx->save_for_backward({context_c, w_out});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = edges_c.size(0);
    return {nd, edges_next};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_nd = grads[0];
    const auto& d_edges_next = grads[1];
    if (!d_nd.defined() && !d_edges_next.defined()) {
      return variable_list(5);
    }
    const auto s = ctx->get_saved_variables();
    const auto& context_c = s[0];
    const auto& w_out = s[1];
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();

    auto d_nd_c = d_nd.defined() ? d_nd.contiguous() : at::zeros({n_nodes, 256}, context_c.options());
    auto d_e_c = d_edges_next.defined() ? d_edges_next.contiguous() : at::zeros({n_edges, 256}, context_c.options());
    if (!aligned16(d_nd_c)) d_nd_c = d_nd_c.clone();
    if (!aligned16(d_e_c)) d_e_c = d_e_c.clone();

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_c = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && ctx->needs_input_grad(2);
    const bool need_e = ctx->needs_input_grad(3);

    if (!at::GradMode::is_enabled()) {
      auto d_out = c_join_rows_w256(d_nd_c, d_e_c);
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(d_out, context_c, need_w, need_b, c_col_sum_fp32);
      return {
          need_c ? e113_lt::lt_linear_bwd_dx(d_out, w_out) : at::Tensor(),
          dw,
          db,
          need_e ? d_e_c : at::Tensor(),
          at::Tensor()};
    }

    at::Tensor d_context, de, dw, db;
    if (need_c || need_e) {
      auto outs = CLinearSplitEdgeResidualB1Node::apply(d_nd_c, d_e_c, w_out);
      if (need_c) d_context = outs[0];
      if (need_e) de = outs[1];
    }
    if (need_w || need_b) {
      auto d_out = at::cat({d_nd_c, d_e_c}, 0);
      if (need_w) dw = at::mm(d_out.t(), context_c);
      if (need_b) db = d_out.sum(0);
    }
    return {d_context, dw, db, de, at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> c_linear_split_edge_residual_autograd(
    const at::Tensor& context,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& edges,
    int64_t n_nodes) {
  auto outs = CLinearSplitEdgeResidualFwdNode::apply(context, w_out, b_out, edges, n_nodes);
  return {outs[0], outs[1]};
}

class CUnpaddedAttnB1Node : public torch::autograd::Function<CUnpaddedAttnB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& grad_c,       // 0
      const at::Tensor& qkv,          // 1
      const at::Tensor& log_cutoff,   // 2
      const at::Tensor& P,            // 3
      const at::Tensor& row_ptr,      // 4
      const at::Tensor& csr_edges,    // 5
      const at::Tensor& center_order, // 6
      const at::Tensor& quad_ptr,     // 7
      int64_t n_nodes,                // 8
      int64_t n_edges,                // 9
      int64_t n_gt128,                // 10
      int64_t n_gt64,                 // 11
      int64_t n_gt32,                 // 12
      int64_t max_len,                // 13
      int64_t quad_total) {           // 14
    (void)log_cutoff;
    ctx->set_materialize_grads(false);
    auto [dqkv, d_lc, dP, dL] = c_attn_b1(
        grad_c, qkv, P, row_ptr, csr_edges, center_order, quad_ptr,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, true);
    ctx->save_for_backward({qkv, grad_c, P, dP, dL, row_ptr, csr_edges, center_order, quad_ptr});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["quad_total"] = quad_total;
    return {dqkv, d_lc};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_qkv = grads[0];
    const auto& u_lc = grads[1];
    if (!u_qkv.defined() && !u_lc.defined()) {
      return variable_list(15);
    }
    const auto s = ctx->get_saved_variables();
    auto u_qkv_c = u_qkv.defined() ? u_qkv.contiguous() : at::zeros_like(s[0]);
    c10::optional<at::Tensor> u_lc_opt = u_lc.defined()
        ? c10::optional<at::Tensor>(u_lc.contiguous())
        : c10::nullopt;
    auto [grad_qkv, grad_lc, grad_g] = c_attn_b2(
        s[0], s[1], s[2], s[3], s[4], u_qkv_c, u_lc_opt,
        s[5], s[6], s[7], s[8],
        ctx->saved_data["n_nodes"].toInt(),
        ctx->saved_data["n_edges"].toInt(),
        ctx->saved_data["n_gt128"].toInt(),
        ctx->saved_data["n_gt64"].toInt(),
        ctx->saved_data["n_gt32"].toInt(),
        ctx->saved_data["max_len"].toInt(),
        ctx->saved_data["quad_total"].toInt());
    variable_list out(15);
    if (ctx->needs_input_grad(0)) out[0] = grad_g;
    if (ctx->needs_input_grad(1)) out[1] = grad_qkv;
    if (ctx->needs_input_grad(2)) out[2] = grad_lc;
    return out;
  }
};

class CUnpaddedAttnFwdNode : public torch::autograd::Function<CUnpaddedAttnFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& qkv,          // 0
      const at::Tensor& log_cutoff,   // 1
      const at::Tensor& row_ptr,      // 2
      const at::Tensor& csr_edges,    // 3
      const at::Tensor& center_order, // 4
      const at::Tensor& quad_ptr,     // 5
      int64_t n_nodes,                // 6
      int64_t n_edges,                // 7
      int64_t n_gt128,                // 8
      int64_t n_gt64,                 // 9
      int64_t n_gt32,                 // 10
      int64_t max_len,                // 11
      int64_t max_len_gt64,           // 12
      int64_t quad_total) {           // 13
    ctx->set_materialize_grads(false);
    auto [context, P] = c_attn_fwd(
        qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64, quad_total);
    ctx->save_for_backward({qkv, log_cutoff, P, row_ptr, csr_edges, center_order, quad_ptr});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["quad_total"] = quad_total;
    return context;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& grad_out = grads[0];
    if (!grad_out.defined()) {
      return variable_list(14);
    }
    const auto s = ctx->get_saved_variables();
    auto grad_c = grad_out.contiguous();
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64 = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32 = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();
    const int64_t quad_total = ctx->saved_data["quad_total"].toInt();

    variable_list out(14);
    if (!at::GradMode::is_enabled()) {
      auto [dqkv, d_lc, dP, dL] = c_attn_b1(
          grad_c, s[0], s[2], s[3], s[4], s[5], s[6],
          n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, false);
      (void)dP;
      (void)dL;
      if (ctx->needs_input_grad(0)) out[0] = dqkv;
      if (ctx->needs_input_grad(1)) out[1] = d_lc;
      return out;
    }
    auto outs = CUnpaddedAttnB1Node::apply(
        grad_c, s[0], s[1], s[2], s[3], s[4], s[5], s[6],
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total);
    if (ctx->needs_input_grad(0)) out[0] = outs[0];
    if (ctx->needs_input_grad(1)) out[1] = outs[1];
    return out;
  }
};

at::Tensor c_attn_full_autograd(
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t max_len_gt64,
    int64_t quad_total) {
  return CUnpaddedAttnFwdNode::apply(
      qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr,
      n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64, quad_total);
}

class CUnpaddedAttn1QB1Node : public torch::autograd::Function<CUnpaddedAttn1QB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& grad_c,       // 0
      const at::Tensor& q_nodes,      // 1
      const at::Tensor& kv_all,       // 2
      const at::Tensor& log_cutoff,   // 3
      const at::Tensor& P_1q,         // 4
      const at::Tensor& row_ptr,      // 5
      const at::Tensor& csr_edges,    // 6
      const at::Tensor& center_order, // 7
      int64_t n_edges) {              // 8
    (void)log_cutoff;
    ctx->set_materialize_grads(false);
    auto [dq_nodes, dkv_all, d_lc, dP_1q, dL_1q] = c_attn_1q_b1(
        grad_c, q_nodes, kv_all, P_1q, row_ptr, csr_edges, center_order, n_edges, true);
    ctx->save_for_backward({q_nodes, kv_all, grad_c, P_1q, dP_1q, dL_1q, row_ptr, csr_edges, center_order});
    ctx->saved_data["n_edges"] = n_edges;
    return {dq_nodes, dkv_all, d_lc};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& uq_nodes = grads[0];
    const auto& ukv_all = grads[1];
    const auto& u_lc = grads[2];
    if (!uq_nodes.defined() && !ukv_all.defined() && !u_lc.defined()) {
      return variable_list(9);
    }
    const auto s = ctx->get_saved_variables();
    auto uq_c = uq_nodes.defined() ? uq_nodes.contiguous() : at::zeros_like(s[0]);
    auto ukv_c = ukv_all.defined() ? ukv_all.contiguous() : at::zeros_like(s[1]);
    c10::optional<at::Tensor> ulc_opt = u_lc.defined()
        ? c10::optional<at::Tensor>(u_lc.contiguous())
        : c10::nullopt;
    auto [grad_q, grad_kv, grad_lc, grad_g] = c_attn_1q_b2(
        s[0], s[1], s[2], s[3], s[4], s[5], uq_c, ukv_c, ulc_opt,
        s[6], s[7], s[8], ctx->saved_data["n_edges"].toInt());
    variable_list out(9);
    if (ctx->needs_input_grad(0)) out[0] = grad_g;
    if (ctx->needs_input_grad(1)) out[1] = grad_q;
    if (ctx->needs_input_grad(2)) out[2] = grad_kv;
    if (ctx->needs_input_grad(3)) out[3] = grad_lc;
    return out;
  }
};

class CUnpaddedAttn1QFwdNode : public torch::autograd::Function<CUnpaddedAttn1QFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& q_nodes,      // 0
      const at::Tensor& kv_all,       // 1
      const at::Tensor& log_cutoff,   // 2
      const at::Tensor& row_ptr,      // 3
      const at::Tensor& csr_edges,    // 4
      const at::Tensor& center_order, // 5
      int64_t n_edges) {              // 6
    ctx->set_materialize_grads(false);
    auto [out_nodes, P_1q] = c_attn_1q_fwd(
        q_nodes, kv_all, log_cutoff, row_ptr, csr_edges, center_order);
    ctx->save_for_backward({q_nodes, kv_all, log_cutoff, P_1q, row_ptr, csr_edges, center_order});
    ctx->saved_data["n_edges"] = n_edges;
    return out_nodes;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& grad_out = grads[0];
    if (!grad_out.defined()) return variable_list(7);
    const auto s = ctx->get_saved_variables();
    auto grad_c = grad_out.contiguous();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    variable_list out(7);
    if (!at::GradMode::is_enabled()) {
      auto [dq_nodes, dkv_all, d_lc, dP, dL] = c_attn_1q_b1(
          grad_c, s[0], s[1], s[3], s[4], s[5], s[6], n_edges, false);
      (void)dP;
      (void)dL;
      if (ctx->needs_input_grad(0)) out[0] = dq_nodes;
      if (ctx->needs_input_grad(1)) out[1] = dkv_all;
      if (ctx->needs_input_grad(2)) out[2] = d_lc;
      return out;
    }
    auto outs = CUnpaddedAttn1QB1Node::apply(
        grad_c, s[0], s[1], s[2], s[3], s[4], s[5], s[6], n_edges);
    if (ctx->needs_input_grad(0)) out[0] = outs[0];
    if (ctx->needs_input_grad(1)) out[1] = outs[1];
    if (ctx->needs_input_grad(2)) out[2] = outs[2];
    return out;
  }
};

at::Tensor c_attn_1q_autograd(
    const at::Tensor& q_nodes,
    const at::Tensor& kv_all,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_edges) {
  return CUnpaddedAttn1QFwdNode::apply(
      q_nodes, kv_all, log_cutoff, row_ptr, csr_edges, center_order, n_edges);
}

class CSplit15B1Node : public torch::autograd::Function<CSplit15B1Node> {
 public:
  static at::Tensor forward(AutogradContext* ctx, at::TensorList dps) {
    ctx->set_materialize_grads(false);
    return c_pack15_w256(dps);
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_p_init_all = grads[0];
    variable_list out(15);
    if (!u_p_init_all.defined()) return out;
    for (int k = 0; k < 15; ++k) {
      if (ctx->needs_input_grad(k)) {
        out[k] = u_p_init_all.narrow(1, 256 * k, 256);
      }
    }
    return out;
  }
};

class CSplit15FwdNode : public torch::autograd::Function<CSplit15FwdNode> {
 public:
  static variable_list forward(AutogradContext* ctx, const at::Tensor& p_init_all) {
    ctx->set_materialize_grads(false);
    ctx->saved_data["rows"] = p_init_all.size(0);
    ctx->saved_data["device"] = p_init_all.device();
    variable_list outs(15);
    for (int k = 0; k < 15; ++k) {
      outs[k] = p_init_all.narrow(1, 256 * k, 256);
    }
    return outs;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!ctx->needs_input_grad(0)) return {at::Tensor()};
    bool any_defined = false;
    for (int k = 0; k < 15; ++k) {
      if (grads[k].defined()) {
        any_defined = true;
        break;
      }
    }
    if (!any_defined) return {at::Tensor()};
    const int64_t rows = ctx->saved_data["rows"].toInt();
    const auto dev = ctx->saved_data["device"].toDevice();
    const auto opts = at::TensorOptions().dtype(at::kFloat).device(dev);
    std::vector<at::Tensor> dps_c(15);
    for (int k = 0; k < 15; ++k) {
      if (grads[k].defined()) {
        dps_c[k] = grads[k].contiguous();
        if (!aligned16(dps_c[k])) dps_c[k] = dps_c[k].clone();
      } else {
        dps_c[k] = at::zeros({rows, 256}, opts);
      }
    }
    if (!at::GradMode::is_enabled()) {
      return {c_pack15_w256(dps_c)};
    }
    return {CSplit15B1Node::apply(at::TensorList(dps_c))};
  }
};

std::vector<at::Tensor> c_split15_autograd(const at::Tensor& p_init_all) {
  return CSplit15FwdNode::apply(p_init_all);
}

class CGeoSiluB1Node : public torch::autograd::Function<CGeoSiluB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& preact,
      const at::Tensor& grad_hidden) {
    ctx->set_materialize_grads(false);
    auto dp = c_silu_first_local(preact, grad_hidden);
    ctx->save_for_backward({preact, grad_hidden});
    return dp;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_preact = grads[0];
    if (!u_preact.defined()) return {at::Tensor(), at::Tensor()};
    const auto s = ctx->get_saved_variables();
    const bool nx = ctx->needs_input_grad(0);
    const bool ng = ctx->needs_input_grad(1);
    auto [dx, dg] = c_silu_second_local(s[0], s[1], u_preact.contiguous(), nx, ng);
    return {dx, dg};
  }
};

class CGeoAddSiluFwdNode : public torch::autograd::Function<CGeoAddSiluFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& p_slice,
      const at::Tensor& p_msg,
      const at::Tensor& p_init_detached,
      int64_t block_idx) {
    (void)p_slice;
    ctx->set_materialize_grads(false);
    auto [hidden, preact] = c_add_slice_silu_fwd(p_init_detached, block_idx, p_msg);
    ctx->save_for_backward({preact});
    return {hidden, preact};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& grad_hidden = grads[0];
    const auto& grad_preact_b2 = grads[1];
    if (!grad_hidden.defined() && !grad_preact_b2.defined()) {
      return variable_list(4);
    }
    const bool n0 = ctx->needs_input_grad(0);
    const bool n1 = ctx->needs_input_grad(1);
    if (!n0 && !n1) {
      return variable_list(4);
    }
    const auto s = ctx->get_saved_variables();
    const auto& preact = s[0];
    at::Tensor dp;
    if (!at::GradMode::is_enabled()) {
      if (!grad_hidden.defined()) {
        dp = grad_preact_b2.contiguous();
      } else {
        dp = c_silu_first_local(preact, grad_hidden.contiguous());
        if (grad_preact_b2.defined()) {
          dp = dp + grad_preact_b2;
        }
      }
    } else {
      if (!grad_hidden.defined()) {
        dp = grad_preact_b2;
      } else {
        dp = CGeoSiluB1Node::apply(preact, grad_hidden.contiguous());
        if (grad_preact_b2.defined()) {
          dp = dp + grad_preact_b2;
        }
      }
    }
    return {
        n0 ? dp : at::Tensor(),
        n1 ? dp : at::Tensor(),
        at::Tensor(),
        at::Tensor()};
  }
};

at::Tensor c_geo_add_silu_autograd(
    const at::Tensor& p_slice,
    const at::Tensor& p_msg,
    const at::Tensor& p_init_detached,
    int64_t block_idx) {
  return CGeoAddSiluFwdNode::apply(p_slice, p_msg, p_init_detached, block_idx)[0];
}

class CReverseTransposeBothB1Node : public torch::autograd::Function<CReverseTransposeBothB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& packed,
      const at::Tensor& residual,
      const at::Tensor& cutoff,
      const at::Tensor& reverse,
      const at::Tensor& valid) {
    ctx->set_materialize_grads(false);
    ctx->save_for_backward({cutoff, reverse, valid});
    return c_reverse_transpose_w256(packed, residual, cutoff, reverse, valid);
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& direction = grads[0];
    if (!direction.defined()) return variable_list(5);
    const auto s = ctx->get_saved_variables();
    auto dir_c = direction.contiguous();
    if (!aligned16(dir_c)) dir_c = dir_c.clone();
    const bool np = ctx->needs_input_grad(0);
    const bool nr = ctx->needs_input_grad(1);
    auto [pk, rs] = c_reverse_prepare_w256(dir_c, c10::nullopt, s[0], s[1], s[2], np, nr);
    return {pk, rs, at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CReverseTransposePackedB1Node : public torch::autograd::Function<CReverseTransposePackedB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& packed,
      const at::Tensor& cutoff,
      const at::Tensor& reverse,
      const at::Tensor& valid) {
    ctx->set_materialize_grads(false);
    ctx->save_for_backward({cutoff, reverse, valid});
    return c_reverse_transpose_w256(packed, c10::nullopt, cutoff, reverse, valid);
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& direction = grads[0];
    if (!direction.defined()) return variable_list(4);
    const auto s = ctx->get_saved_variables();
    auto dir_c = direction.contiguous();
    if (!aligned16(dir_c)) dir_c = dir_c.clone();
    const bool np = ctx->needs_input_grad(0);
    auto [pk, rs] = c_reverse_prepare_w256(dir_c, c10::nullopt, s[0], s[1], s[2], np, false);
    (void)rs;
    return {pk, at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CReverseTransposeResidualB1Node : public torch::autograd::Function<CReverseTransposeResidualB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& residual,
      const at::Tensor& cutoff,
      const at::Tensor& reverse,
      const at::Tensor& valid) {
    ctx->set_materialize_grads(false);
    ctx->save_for_backward({cutoff, reverse, valid});
    return c_reverse_transpose_w256(c10::nullopt, residual, cutoff, reverse, valid);
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& direction = grads[0];
    if (!direction.defined()) return variable_list(4);
    const auto s = ctx->get_saved_variables();
    auto dir_c = direction.contiguous();
    if (!aligned16(dir_c)) dir_c = dir_c.clone();
    const bool nr = ctx->needs_input_grad(0);
    auto [pk, rs] = c_reverse_prepare_w256(dir_c, c10::nullopt, s[0], s[1], s[2], false, nr);
    (void)pk;
    return {rs, at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CReversePrepareFwdNode : public torch::autograd::Function<CReversePrepareFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& edges,
      const at::Tensor& baseline,
      const at::Tensor& cutoff,
      const at::Tensor& reverse,
      const at::Tensor& valid) {
    ctx->set_materialize_grads(false);
    auto e_c = edges.contiguous();
    auto b_c = baseline.contiguous();
    if (!aligned16(e_c)) e_c = e_c.clone();
    if (!aligned16(b_c)) b_c = b_c.clone();
    auto [packed, residual] = c_reverse_prepare_w256(e_c, b_c, cutoff, reverse, valid, true, true);
    ctx->save_for_backward({cutoff, reverse, valid});
    return {packed, residual};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& packed = grads[0];
    const auto& residual = grads[1];
    const bool need_e = ctx->needs_input_grad(0);
    const bool need_b = ctx->needs_input_grad(1);
    if (!need_e || (!packed.defined() && !residual.defined())) {
      return {at::Tensor(), need_b ? residual : at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }
    const auto s = ctx->get_saved_variables();
    if (!at::GradMode::is_enabled()) {
      auto eg = c_reverse_transpose_w256(
          packed.defined() ? c10::optional<at::Tensor>(packed) : c10::nullopt,
          residual.defined() ? c10::optional<at::Tensor>(residual) : c10::nullopt,
          s[0], s[1], s[2]);
      return {eg, need_b ? residual : at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }
    at::Tensor eg;
    if (packed.defined() && residual.defined()) {
      eg = CReverseTransposeBothB1Node::apply(packed, residual, s[0], s[1], s[2]);
    } else if (packed.defined()) {
      eg = CReverseTransposePackedB1Node::apply(packed, s[0], s[1], s[2]);
    } else {
      eg = CReverseTransposeResidualB1Node::apply(residual, s[0], s[1], s[2]);
    }
    return {eg, need_b ? residual : at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> c_reverse_prepare_autograd(
    const at::Tensor& edges,
    const at::Tensor& baseline,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid) {
  auto outs = CReversePrepareFwdNode::apply(edges, baseline, cutoff, reverse, valid);
  return {outs[0], outs[1]};
}

}  // namespace

TORCH_LIBRARY(e113_unpadded_c, m) {
  m.def("c_rms_join_fwd(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("c_rms_split_b1(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, bool needs_weight) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b2(Tensor dir_nodes, Tensor dir_edges, Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, bool needs_u, bool needs_x, bool needs_w) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("c_join_rows_w256(Tensor a, Tensor b) -> Tensor");
  m.def("c_bias_residual_inplace(Tensor(a!) gemm, Tensor bias, Tensor skip) -> Tensor(a!)");
  m.def("c_bias_split_edge_residual_w256(Tensor raw_out, Tensor bias, Tensor edges, int n_nodes) -> (Tensor, Tensor)");
  m.def("c_col_sum_fp32(Tensor grad_out) -> Tensor");
  m.def("c_pack15_w256(Tensor[] parts) -> Tensor");
  m.def("c_add_slice_silu_fwd(Tensor p_init_all, int block_idx, Tensor p_msg) -> (Tensor, Tensor)");
  m.def("c_add_slice_w256(Tensor stacked_15, int block_idx, Tensor other_256) -> Tensor");
  m.def("c_attn_fwd(Tensor qkv, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_gt128, int n_gt64, int n_gt32, int max_len_gt64, int quad_total) -> (Tensor, Tensor)");
  m.def("c_attn_b1(Tensor grad_out, Tensor qkv, Tensor P, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total, bool save_for_b2) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("c_attn_b2(Tensor qkv, Tensor grad_out, Tensor P, Tensor dP, Tensor dL, Tensor u_qkv, Tensor? u_log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total) -> (Tensor, Tensor, Tensor)");
  m.def("c_attn_1q_fwd(Tensor q_nodes, Tensor kv_all, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order) -> (Tensor, Tensor)");
  m.def("c_attn_1q_b1(Tensor grad_out, Tensor q_nodes, Tensor kv_all, Tensor P_1q, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_edges, bool save_for_b2) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_attn_1q_b2(Tensor q_nodes, Tensor kv_all, Tensor grad_out, Tensor P_1q, Tensor dP_1q, Tensor dL_1q, Tensor uq_nodes, Tensor ukv_all, Tensor? u_log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_edges) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_join_autograd(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("c_linear_autograd(Tensor x, Tensor w, Tensor? b) -> Tensor");
  m.def("c_linear_skip_autograd(Tensor x, Tensor w, Tensor b) -> (Tensor, Tensor)");
  m.def("c_linear_bias_residual_autograd(Tensor x, Tensor w, Tensor b, Tensor skip) -> Tensor");
  m.def("c_linear_split_edge_residual_autograd(Tensor context, Tensor w_out, Tensor b_out, Tensor edges, int n_nodes) -> (Tensor, Tensor)");
  m.def("c_attn_full_autograd(Tensor qkv, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int max_len_gt64, int quad_total) -> Tensor");
  m.def("c_attn_1q_autograd(Tensor q_nodes, Tensor kv_all, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_edges) -> Tensor");
  m.def("c_split15_autograd(Tensor p_init_all) -> Tensor[]");
  m.def("c_geo_add_silu_autograd(Tensor p_slice, Tensor p_msg, Tensor p_init_detached, int block_idx) -> Tensor");
  m.def("c_reverse_prepare_autograd(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid) -> (Tensor, Tensor)");
  m.def("set_in_force_grad_b1(bool active) -> ()");
}

TORCH_LIBRARY_IMPL(e113_unpadded_c, CUDA, m) {
  m.impl("c_rms_join_fwd", TORCH_FN(c_rms_join_fwd));
  m.impl("c_rms_split_b1", TORCH_FN(c_rms_split_b1));
  m.impl("c_rms_split_b2", TORCH_FN(c_rms_split_b2));
  m.impl("c_join_rows_w256", TORCH_FN(c_join_rows_w256));
  m.impl("c_bias_residual_inplace", TORCH_FN(c_bias_residual_inplace));
  m.impl("c_bias_split_edge_residual_w256", TORCH_FN(c_bias_split_edge_residual_w256));
  m.impl("c_col_sum_fp32", TORCH_FN(c_col_sum_fp32));
  m.impl("c_pack15_w256", TORCH_FN(c_pack15_w256));
  m.impl("c_add_slice_silu_fwd", TORCH_FN(c_add_slice_silu_fwd));
  m.impl("c_add_slice_w256", TORCH_FN(c_add_slice_w256));
  m.impl("c_attn_fwd", TORCH_FN(c_attn_fwd));
  m.impl("c_attn_b1", TORCH_FN(c_attn_b1));
  m.impl("c_attn_b2", TORCH_FN(c_attn_b2));
  m.impl("c_attn_1q_fwd", TORCH_FN(c_attn_1q_fwd));
  m.impl("c_attn_1q_b1", TORCH_FN(c_attn_1q_b1));
  m.impl("c_attn_1q_b2", TORCH_FN(c_attn_1q_b2));
}

TORCH_LIBRARY_IMPL(e113_unpadded_c, CompositeImplicitAutograd, m) {
  m.impl("c_rms_join_autograd", TORCH_FN(c_rms_join_autograd));
  m.impl("c_linear_autograd", TORCH_FN(c_linear_autograd));
  m.impl("c_linear_skip_autograd", TORCH_FN(c_linear_skip_autograd));
  m.impl("c_linear_bias_residual_autograd", TORCH_FN(c_linear_bias_residual_autograd));
  m.impl("c_linear_split_edge_residual_autograd", TORCH_FN(c_linear_split_edge_residual_autograd));
  m.impl("c_attn_full_autograd", TORCH_FN(c_attn_full_autograd));
  m.impl("c_attn_1q_autograd", TORCH_FN(c_attn_1q_autograd));
  m.impl("c_split15_autograd", TORCH_FN(c_split15_autograd));
  m.impl("c_geo_add_silu_autograd", TORCH_FN(c_geo_add_silu_autograd));
  m.impl("c_reverse_prepare_autograd", TORCH_FN(c_reverse_prepare_autograd));
  m.impl("set_in_force_grad_b1", TORCH_FN(set_in_force_grad_b1));
}
