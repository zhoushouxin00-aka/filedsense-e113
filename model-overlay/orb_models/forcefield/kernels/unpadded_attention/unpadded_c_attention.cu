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
  return reinterpret_cast<std::uintptr_t>(t.const_data_ptr()) % 16 == 0;
}

std::atomic<int> g_c_mk2_mode{0};

void set_megakernel2_mode(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 3, "Invalid C megakernel2 mode: ", mode);
  g_c_mk2_mode.store(static_cast<int>(mode), std::memory_order_relaxed);
}

int64_t get_megakernel2_mode() {
  return static_cast<int64_t>(g_c_mk2_mode.load(std::memory_order_relaxed));
}

void bump_weight_cache_epoch() {
  if (g_c_mk2_mode.load(std::memory_order_relaxed) == 2) {
    e113_lt::bump_fp16_weight_cache_epoch();
  }
}

inline int active_c_mk2_mode() {
  return e113_lt::tf32_enabled() ? g_c_mk2_mode.load(std::memory_order_relaxed) : 0;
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
    float4* __restrict__ partials4,
    uint32_t* __restrict__ retire_cnt = nullptr,
    float4* __restrict__ d_weight4 = nullptr) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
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
      const float4 s_dg = f4_add(f4_add(smem_dg[0][tx], smem_dg[1][tx]),
                                 f4_add(smem_dg[2][tx], smem_dg[3][tx]));
      if (partials4 != nullptr) {
        partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = s_dg;
        if (retire_cnt != nullptr) __threadfence();
      } else if (d_weight4 != nullptr) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(d_weight4), tx, s_dg);
      }
    }
    if (partials4 != nullptr && retire_cnt != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, d_weight4, retire_cnt);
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
    float4* __restrict__ partials_w4,
    uint32_t* __restrict__ retire_cnt = nullptr,
    float4* __restrict__ grad_w4 = nullptr) {
  constexpr float kInvD = 1.0f / 256.0f;
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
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
      const float4 s_dw = f4_add(f4_add(smem_dw[0][tx], smem_dw[1][tx]),
                                 f4_add(smem_dw[2][tx], smem_dw[3][tx]));
      if (partials_w4 != nullptr) {
        partials_w4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = s_dw;
        if (retire_cnt != nullptr) __threadfence();
      } else if (grad_w4 != nullptr) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(grad_w4), tx, s_dw);
      }
    }
    if (partials_w4 != nullptr && retire_cnt != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials_w4, grad_w4, retire_cnt);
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

__global__ __launch_bounds__(256) void c_col_sum_singlepass_w1024_kernel(
    const float4* __restrict__ grad4,
    int rows,
    float4* __restrict__ partials4,
    float4* __restrict__ out4,
    uint32_t* __restrict__ retire_cnt) {
  const int tid = threadIdx.x;  // 0..255
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  int r = r_begin;
  for (; r + 3 < r_end; r += 4) {
    const float4 v0 = grad4[static_cast<int64_t>(r) * 256 + tid];
    const float4 v1 = grad4[static_cast<int64_t>(r + 1) * 256 + tid];
    const float4 v2 = grad4[static_cast<int64_t>(r + 2) * 256 + tid];
    const float4 v3 = grad4[static_cast<int64_t>(r + 3) * 256 + tid];
    acc = f4_add(acc, f4_add(f4_add(v0, v1), f4_add(v2, v3)));
  }
  for (; r < r_end; ++r) {
    acc = f4_add(acc, grad4[static_cast<int64_t>(r) * 256 + tid]);
  }
  partials4[static_cast<int64_t>(bid) * 256 + tid] = acc;
  __threadfence();
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 256, partials4, out4, retire_cnt);
}

__global__ __launch_bounds__(256) void c_col_sum_singlepass_general_kernel(
    const float4* __restrict__ grad4,
    int rows,
    int vec_cols,
    float4* __restrict__ partials4,
    float4* __restrict__ out4,
    uint32_t* __restrict__ retire_cnt) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  __shared__ float4 smem[4][64];
  for (int c_base = 0; c_base < vec_cols; c_base += 64) {
    const int vcol = c_base + tx;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (vcol < vec_cols) {
      int r = r_begin + ty;
      for (; r + 12 < r_end; r += 16) {
        const float4 v0 = grad4[static_cast<int64_t>(r) * vec_cols + vcol];
        const float4 v1 = grad4[static_cast<int64_t>(r + 4) * vec_cols + vcol];
        const float4 v2 = grad4[static_cast<int64_t>(r + 8) * vec_cols + vcol];
        const float4 v3 = grad4[static_cast<int64_t>(r + 12) * vec_cols + vcol];
        acc = f4_add(acc, f4_add(f4_add(v0, v1), f4_add(v2, v3)));
      }
      for (; r < r_end; r += 4) {
        acc = f4_add(acc, grad4[static_cast<int64_t>(r) * vec_cols + vcol]);
      }
    }
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && vcol < vec_cols) {
      partials4[static_cast<int64_t>(bid) * vec_cols + vcol] =
          f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    }
    __syncthreads();
  }
  __threadfence();
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, vec_cols, partials4, out4, retire_cnt);
}

__global__ __launch_bounds__(256) void c_col_sum_2d_atomic_kernel(
    const float4* __restrict__ grad4,
    int rows,
    int vec_cols,
    int rows_per_split,
    float* __restrict__ out_ptr) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int vcol = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = min(rows, split * rows_per_split);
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
  if (ty == 0 && vcol < vec_cols && row_begin < row_end) {
    const float4 s = f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    e113_lt::f4_atomic_add(out_ptr, vcol, s);
  }
}

__global__ __launch_bounds__(256) void c_join_rows_colsum_w256_atomic_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    float4* __restrict__ out4,
    float* __restrict__ db_ptr,
    int n_a,
    int total_rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(total_rows, bid * rows_per_cta);
  const int r_end = min(total_rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 4) {
    const float4 v = (r < n_a)
        ? a4[static_cast<int64_t>(r) * 64 + tx]
        : b4[static_cast<int64_t>(r - n_a) * 64 + tx];
    out4[static_cast<int64_t>(r) * 64 + tx] = v;
    acc = f4_add(acc, v);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && r_begin < r_end) {
    const float4 s = f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    e113_lt::f4_atomic_add(db_ptr, tx, s);
  }
}

__global__ __launch_bounds__(256) void c_join_rows_colsum_w256_singlepass_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    float4* __restrict__ out4,
    float4* __restrict__ partials4,
    float4* __restrict__ db4,
    uint32_t* __restrict__ retire_cnt,
    int n_a,
    int total_rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(total_rows, bid * rows_per_cta);
  const int r_end = min(total_rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 4) {
    const float4 v = (r < n_a)
        ? a4[static_cast<int64_t>(r) * 64 + tx]
        : b4[static_cast<int64_t>(r - n_a) * 64 + tx];
    out4[static_cast<int64_t>(r) * 64 + tx] = v;
    acc = f4_add(acc, v);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(bid) * 64 + tx] =
        f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    __threadfence();
  }
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, db4, retire_cnt);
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
  const int mk2 = active_c_mk2_mode();
  const bool atomic_mode = false;
  const bool singlepass = (needs_weight && mk2 >= 2);
  auto d_weight = needs_weight ? (atomic_mode ? at::zeros_like(weight) : at::empty_like(weight)) : at::Tensor();

  const float4* na_p = has_na ? reinterpret_cast<const float4*>(nodes_add.const_data_ptr<float>()) : nullptr;
  const float4* ea1_p = has_ea1 ? reinterpret_cast<const float4*>(edges_add1.const_data_ptr<float>()) : nullptr;
  const float4* ea2_p = has_ea2 ? reinterpret_cast<const float4*>(edges_add2.const_data_ptr<float>()) : nullptr;

  const int max_ctas = singlepass
      ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas)
      : 440;
  const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((total + (atomic_mode ? 31 : 15)) / (atomic_mode ? 32 : 16))), max_ctas);
  const int dev = nodes_256.get_device();
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  if (needs_weight) {
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      float4* stream_partials = arena.get_stream_partials_ptr(dev, stream.stream());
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
          stream_partials,
          arena.alloc_retire_slot(),
          reinterpret_cast<float4*>(d_weight.mutable_data_ptr<float>()));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* partials4 = reinterpret_cast<float4*>(
          e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>());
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
          partials4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      e113_fused_tf32::launch_reduce_partials_fp64(
          partials4, num_ctas, 64, 0, 64,
          reinterpret_cast<float4*>(d_weight.mutable_data_ptr<float>()), false, stream.stream());
    }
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
  const int mk2 = active_c_mk2_mode();
  const bool atomic_mode = false;
  const bool singlepass = (needs_w && mk2 >= 2);
  auto grad_w = needs_w ? (atomic_mode ? at::zeros_like(weight) : at::empty_like(weight)) : at::Tensor();

  const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
  const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((total + (atomic_mode ? 31 : 15)) / (atomic_mode ? 32 : 16))), max_ctas);
  const int dev = nodes_256.get_device();
  const auto stream = at::cuda::getCurrentCUDAStream(dev);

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
  float4* pw_p = nullptr;
  uint32_t* ret_p = nullptr;
  float4* gw_p = nullptr;
  if (singlepass) {
    auto& arena = e113_lt::get_dev_arena(dev);
    pw_p = arena.get_stream_partials_ptr(dev, stream.stream());
    ret_p = arena.alloc_retire_slot();
    gw_p = reinterpret_cast<float4*>(grad_w.mutable_data_ptr<float>());
  } else if (needs_w) {
    pw_p = reinterpret_cast<float4*>(
        e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>());
  }

  const int mask = (needs_u ? 4 : 0) | (needs_x ? 2 : 0) | (needs_w ? 1 : 0);
  #define CASE_B2(M, NU, NX, NW) \
    case M: \
      c_rms_split_w256_b2_kernel<NU, NX, NW><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>( \
          dn_p, de_p, u_p, n_p, e_p, w_p, i_p, static_cast<int>(n), static_cast<int>(total), \
          gu_p, gn_p, ge_p, pw_p, ret_p, gw_p); \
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

  if (needs_w && !singlepass && !atomic_mode) {
    e113_fused_tf32::launch_reduce_partials_fp64(
        pw_p, num_ctas, 64, 0, 64,
        reinterpret_cast<float4*>(grad_w.mutable_data_ptr<float>()), false, stream.stream());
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

std::tuple<at::Tensor, at::Tensor> c_join_rows_colsum_fp32_w256(
    const at::Tensor& a,
    const at::Tensor& b,
    bool need_db) {
  if (!need_db) {
    return {c_join_rows_w256(a, b), at::Tensor()};
  }
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous() && aligned16(a) && aligned16(b),
              "16B-aligned contiguous CUDA tensors required");
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t na = a.size(0);
  const int64_t total = na + b.size(0);
  auto out = at::empty({total, 256}, a.options());
  if (total == 0) return {out, at::zeros({256}, a.options())};
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  auto db = at::empty({256}, a.options());
  auto& arena = e113_lt::get_dev_arena(dev);
  float4* stream_partials = arena.get_stream_partials_ptr(dev, stream.stream());
  const int num_ctas = std::min<int>(
      static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
      std::max<int>(1, static_cast<int>((total + 15) / 16)));
  c_join_rows_colsum_w256_singlepass_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      stream_partials,
      reinterpret_cast<float4*>(db.mutable_data_ptr<float>()),
      arena.alloc_retire_slot(),
      static_cast<int>(na),
      static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, db};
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
  const int mk2 = active_c_mk2_mode();
  if (mk2 == 1) {
    return e113_fused_tf32::col_sum_fp64_singlepass(grad_out.reshape({rows, cols}));
  }
  if (mk2 >= 2 && cols <= e113_lt::DevFp16Arena::kMaxColSumCols) {
    auto out = at::empty({cols}, grad_out.options());
    auto& arena = e113_lt::get_dev_arena(grad_out.get_device());
    if (vec_cols == 256) {
      const int num_ctas = std::min<int>(
          static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
          std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      c_col_sum_singlepass_w1024_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          static_cast<int>(rows),
          arena.partials_ptr(),
          reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
          arena.alloc_retire_slot());
    } else {
      const int num_ctas = std::min<int>(
          static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
          std::max<int>(1, static_cast<int>((rows + 31) / 32)));
      c_col_sum_singlepass_general_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          static_cast<int>(rows),
          vec_cols,
          arena.partials_ptr(),
          reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
          arena.alloc_retire_slot());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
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

std::tuple<at::Tensor, at::Tensor> c_attn_fwd_stats(
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len_gt64) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == at::kFloat,
              "qkv must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t total_tokens = qkv.size(0);
  auto out = at::empty({total_tokens, 256}, qkv.options());
  auto stats = at::empty({total_tokens, 8, 2}, qkv.options());
  if (n_nodes == 0) return {out, stats};

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  auto* stats_p = reinterpret_cast<float2*>(stats.mutable_data_ptr<float>());

  if (n_gt128 > 0) {
    const unsigned q_blocks = static_cast<unsigned>((max_len_gt64 + 63) / 64);
    e113_c_tf32::c_attn_fwd_tf32_stream_stats_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), stats_p, static_cast<int>(n_nodes));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    e113_c_tf32::c_attn_fwd_tf32_small_stats_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), stats_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    e113_c_tf32::c_attn_fwd_tf32_small_stats_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), stats_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    const int total_bh = static_cast<int>(count_w32 * 8);
    e113_c_tf32::c_attn_fwd_tf32_w32_warp_stats_kernel<<<static_cast<unsigned>((total_bh + 3) / 4), dim3(32, 4), 0, stream>>>(
        qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        out.mutable_data_ptr<float>(), stats_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt32), total_bh);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {out, stats};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_attn_b1_stats(
    const at::Tensor& grad_out,
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& stats,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    bool need_db_qkv) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "grad_out must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto dqkv = at::empty_like(qkv);
  auto db_qkv = need_db_qkv ? at::zeros({768}, qkv.options()) : at::Tensor();
  if (n_nodes == 0) return {dqkv, at::zeros({n_edges}, qkv.options()), db_qkv};
  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, qkv.options()) : at::zeros({n_edges}, qkv.options());
  auto d_bias8 = (n_edges > 0) ? at::empty({n_edges, 8}, qkv.options()) : at::zeros({0, 8}, qkv.options());

  float* db_p = need_db_qkv ? db_qkv.mutable_data_ptr<float>() : nullptr;
  const auto* stats_p = reinterpret_cast<const float2*>(stats.const_data_ptr<float>());
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    auto rdot_buf = at::empty({n_gt128 * 8 * max_len}, qkv.options());
    const unsigned q_blocks = static_cast<unsigned>((max_len + 63) / 64);
    const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    e113_c_tf32::c_attn_b1_tf32_stream_pass1_stats_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        dqkv.mutable_data_ptr<float>(), rdot_buf.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    e113_c_tf32::c_attn_b1_tf32_stream_pass2_stats_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 64, 0, stream>>>(
        grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        rdot_buf.const_data_ptr<float>(), row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    e113_c_tf32::c_attn_b1_tf32_keyowner_stats_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
        grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    e113_c_tf32::c_attn_b1_tf32_keyowner_stats_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
        grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    e113_c_tf32::c_attn_b1_tf32_keyowner_stats_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
        grad_out.const_data_ptr<float>(), qkv.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        dqkv.mutable_data_ptr<float>(), d_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (n_edges > 0) {
    sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
        d_bias8.const_data_ptr<float>(), d_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dqkv, d_bias, db_qkv};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_attn_b2_stats(
    const at::Tensor& qkv,
    const at::Tensor& grad_out,
    const at::Tensor& log_cutoff,
    const at::Tensor& stats,
    const at::Tensor& u_qkv,
    const c10::optional<at::Tensor>& u_log_cutoff_opt,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    bool need_db_qkv) {
  TORCH_CHECK(u_qkv.is_cuda() && u_qkv.is_contiguous() && u_qkv.scalar_type() == at::kFloat,
              "u_qkv must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto grad_qkv = at::empty_like(qkv);
  auto grad_g = at::empty_like(grad_out);
  auto db_qkv = need_db_qkv ? at::zeros({768}, qkv.options()) : at::Tensor();
  if (n_nodes == 0) return {grad_qkv, at::zeros({n_edges}, qkv.options()), grad_g, db_qkv};
  auto grad_bias = (n_edges > 0) ? at::empty({n_edges}, qkv.options()) : at::zeros({n_edges}, qkv.options());
  auto grad_bias8 = (n_edges > 0) ? at::empty({n_edges, 8}, qkv.options()) : at::zeros({0, 8}, qkv.options());

  const bool has_ub = u_log_cutoff_opt.has_value() && u_log_cutoff_opt->defined();
  const float* ub_p = has_ub ? u_log_cutoff_opt->const_data_ptr<float>() : nullptr;
  float* db_p = need_db_qkv ? db_qkv.mutable_data_ptr<float>() : nullptr;
  const auto* stats_p = reinterpret_cast<const float2*>(stats.const_data_ptr<float>());
  const auto stream = at::cuda::getCurrentCUDAStream(dev);

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    auto dots_buf = at::empty({n_gt128 * 8 * max_len * 3}, qkv.options());
    const unsigned q_blocks = static_cast<unsigned>((max_len + 63) / 64);
    const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    e113_c_tf32::c_attn_b2_tf32_stream_stage1_stats_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        dots_buf.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    e113_c_tf32::c_attn_b2_tf32_stream_stage2_stats_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 64, 0, stream>>>(
        qkv.const_data_ptr<float>(), u_qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(),
        log_cutoff.const_data_ptr<float>(), ub_p, has_ub, stats_p, dots_buf.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    e113_c_tf32::ensure_b2_tf32_stats_dyn_smem(dev);
    e113_c_tf32::c_attn_b2_tf32_keyowner_stats_dyn_kernel<4><<<
        static_cast<unsigned>(count_w128 * 8), 256,
        sizeof(e113_c_tf32::CB2KeyOwnerStatsSmem<4>), stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    e113_c_tf32::c_attn_b2_tf32_keyowner_stats_static_kernel<2><<<
        static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    e113_c_tf32::c_attn_b2_tf32_keyowner_stats_static_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
        qkv.const_data_ptr<float>(), grad_out.const_data_ptr<float>(), log_cutoff.const_data_ptr<float>(), stats_p,
        u_qkv.const_data_ptr<float>(), ub_p, has_ub,
        row_ptr.const_data_ptr<int32_t>(), csr_edges.const_data_ptr<int32_t>(), center_order.const_data_ptr<int32_t>(),
        grad_qkv.mutable_data_ptr<float>(), grad_g.mutable_data_ptr<float>(),
        grad_bias8.mutable_data_ptr<float>(), db_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (n_edges > 0) {
    sum_heads8_kernel<<<static_cast<unsigned>((n_edges + 255) / 256), 256, 0, stream>>>(
        grad_bias8.const_data_ptr<float>(), grad_bias.mutable_data_ptr<float>(), static_cast<int>(n_edges));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_qkv, grad_bias, grad_g, db_qkv};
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

// =============================================================================
// Single-Pass Delayed-Scale FP16 C-Stage Linear & Split/Residual Nodes (F+B1+B2)
// =============================================================================
const void* const kCGeoInitAnchor = reinterpret_cast<const void*>(0xE113C6E0ULL);
constexpr uint32_t kRoleCLin_WInit = 0u;
constexpr uint32_t kRoleCLin_F_X   = 1u;
constexpr uint32_t kRoleCLin_F_Raw = 2u;
constexpr uint32_t kRoleCLin_B1_Dy = 10u;
constexpr uint32_t kRoleCLin_B2_Ux = 20u;
constexpr uint32_t kRoleCLin_Fin_Dy = 40u;

inline const void* c_linear_anchor_for_weight(const at::Tensor& w) {
  if (w.size(0) == 3840 && w.size(1) == 256) {
    return kCGeoInitAnchor;
  }
  return w.const_data_ptr<float>();
}

inline e113_lt::ScaledFp16Ref get_c_linear_fp16_weight(const at::Tensor& w, bool allow_repack_stacked = true) {
  if (w.size(0) == 3840 && w.size(1) == 256) {
    static std::mutex mtx;
    static at::Tensor cached_w_fp16[16];
    const int dev = w.get_device();
    const int64_t N = 3840;
    const int64_t K = 256;
    auto slot = e113_lt::get_delayed_slot(dev, kCGeoInitAnchor, kRoleCLin_WInit);
    at::Tensor w_fp16;
    bool repack = allow_repack_stacked;
    {
      std::lock_guard<std::mutex> lk(mtx);
      if (!cached_w_fp16[dev].defined()) {
        const c10::cuda::CUDAGuard guard(dev);
        cached_w_fp16[dev] = at::empty({N, K}, w.options().dtype(at::kHalf));
        repack = true;
      }
      w_fp16 = cached_w_fp16[dev];
    }
    if (repack) {
      const c10::cuda::CUDAGuard guard(dev);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      auto w_c = w.contiguous();
      const int vec_cols = 64;
      e113_lt::ensure_delayed_slot_init_fp32(
          dev, slot, w_c.const_data_ptr<float>(), static_cast<int>(N), vec_cols, vec_cols, stream);
      const int64_t total4 = N * vec_cols;
      const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total4 + 511) / 512)));
      e113_lt::pack_weight_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(w_c.const_data_ptr<float>()),
          reinterpret_cast<uint2*>(w_fp16.data_ptr()),
          slot.d_slot, static_cast<int>(N), vec_cols, vec_cols);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return e113_lt::ScaledFp16Ref{w_fp16.const_data_ptr(), N, K, K, slot.d_inv_s()};
  }
  return e113_lt::get_cached_fp16_weight(w);
}

inline bool c_can_use_scaled_fp16(const at::Tensor& x, const at::Tensor& w) {
  return ((w.size(0) & 7) == 0) && ((w.size(1) & 7) == 0) &&
         w.stride(1) == 1 && ((w.stride(0) & 7) == 0) && (x.size(0) >= 64);
}

__global__ __launch_bounds__(256) void c_init_join_rows_w256_slot_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    int n_a,
    int total_rows,
    uint32_t* __restrict__ g_max_bits,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  float local_max = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < total_rows; r += static_cast<int>(gridDim.x) * 4) {
    const float4 v = (r < n_a)
        ? a4[static_cast<int64_t>(r) * 64 + tx]
        : b4[static_cast<int64_t>(r - n_a) * 64 + tx];
    local_max = fmaxf(local_max, e113_lt::f4_amax_val(v));
  }
  for (int d = 16; d > 0; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_bits, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_bits;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot->scale = sc; slot->inv_scale = inv_sc; slot->next_amax_bits = bits; slot->initialized = 1u;
        *g_max_bits = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

__global__ __launch_bounds__(256) void c_join_rows_colsum_pack_delayed_fp16_w256_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    uint2* __restrict__ out_fp16x4,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot,
    const float* __restrict__ partner_inv_s0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1,
    int n_a,
    int total_rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < total_rows) ? (bid * rows_per_cta) : total_rows;
  const int r_end = (r_begin + rows_per_cta < total_rows) ? (r_begin + rows_per_cta) : total_rows;
  const float sc = slot->scale;
  const float inv_s = slot->inv_scale;

  if (bid == 0 && tid == 0) {
    if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) *out_alpha0 = inv_s * (*partner_inv_s0);
    if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) *out_alpha1 = inv_s * (*partner_inv_s1);
  }

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float local_max = 0.0f;
  for (int r = r_begin + ty; r < r_end; r += 4) {
    const float4 v = (r < n_a)
        ? a4[static_cast<int64_t>(r) * 64 + tx]
        : b4[static_cast<int64_t>(r - n_a) * 64 + tx];
    local_max = fmaxf(local_max, e113_lt::f4_amax_val(v));
    out_fp16x4[static_cast<int64_t>(r) * 64 + tx] = e113_lt::pack_f4_to_fp16x4_scaled(v, sc);
    if (dbias4 != nullptr) acc = f4_add(acc, v);
  }

  if (dbias4 != nullptr) {
    __shared__ float4 smem[4][64];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(bid) * 64 + tx] =
          f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
      __threadfence();
    }
  }

  e113_lt::reduce_cta_amax_256(tid, local_max, &slot->next_amax_bits);
  if (dbias4 != nullptr) {
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dbias4, retire_cnt);
  }
}

std::tuple<e113_lt::ScaledFp16Buf, at::Tensor> c_join_rows_colsum_pack_delayed_fp16_w256(
    const at::Tensor& a,
    const at::Tensor& b,
    bool need_db,
    const void* anchor_ptr,
    uint32_t role_id,
    const float* partner_inv_s0 = nullptr,
    const float** out_d_alpha0 = nullptr,
    const float* partner_inv_s1 = nullptr,
    const float** out_d_alpha1 = nullptr) {
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_a = a.size(0);
  const int64_t total = n_a + b.size(0);
  auto out_fp16 = at::empty({total, 256}, a.options().dtype(at::kHalf));
  at::Tensor db = need_db ? at::zeros({256}, a.options()) : at::Tensor();
  auto slot = e113_lt::get_delayed_slot(dev, anchor_ptr, role_id);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  if (total == 0) {
    e113_lt::ensure_delayed_slot_init_fp32(dev, slot, nullptr, 0, 64, 64, stream);
    return {e113_lt::ScaledFp16Buf{out_fp16, slot.inv_s_view}, db};
  }
  auto& arena = e113_lt::get_dev_arena(dev);
  if (!slot.is_warm()) {
    const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total + 15) / 16)));
    c_init_join_rows_w256_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
        static_cast<int>(n_a), static_cast<int>(total),
        arena.alloc_amax_slot(), arena.alloc_retire_slot(), slot.d_slot);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    *slot.host_init_ptr = true;
  }
  float* alpha0_p = nullptr;
  if (partner_inv_s0 != nullptr && out_d_alpha0 != nullptr) {
    alpha0_p = arena.alloc_scalar();
    *out_d_alpha0 = alpha0_p;
  }
  float* alpha1_p = nullptr;
  if (partner_inv_s1 != nullptr && out_d_alpha1 != nullptr) {
    alpha1_p = arena.alloc_scalar();
    *out_d_alpha1 = alpha1_p;
  }
  const int max_blocks = need_db ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
  const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((total + 15) / 16)));
  c_join_rows_colsum_pack_delayed_fp16_w256_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
      reinterpret_cast<uint2*>(out_fp16.data_ptr()),
      need_db ? arena.partials_ptr() : nullptr,
      need_db ? reinterpret_cast<float4*>(db.mutable_data_ptr<float>()) : nullptr,
      need_db ? arena.alloc_retire_slot() : nullptr,
      slot.d_slot, partner_inv_s0, alpha0_p, partner_inv_s1, alpha1_p,
      static_cast<int>(n_a), static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {e113_lt::ScaledFp16Buf{out_fp16, slot.inv_s_view}, db};
}

__global__ __launch_bounds__(256) void c_bias_split_edge_residual_fp16raw_w256_kernel(
    const uint2* __restrict__ raw_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_raw,
    const float4* __restrict__ bias4,
    const float4* __restrict__ edges4,
    float4* __restrict__ nd4,
    float4* __restrict__ edges_next4,
    int n_nodes,
    int total_rows) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_raw = slot_raw->inv_scale;
  const float4 b = bias4[tx];
  float max_raw = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < total_rows; r += static_cast<int>(gridDim.x) * 4) {
    const float4 raw = e113_lt::unpack_fp16x4_to_f4_scaled(raw_fp16x4[static_cast<int64_t>(r) * 64 + tx], inv_raw);
    max_raw = fmaxf(max_raw, e113_lt::f4_amax_val(raw));
    const float4 v = f4_add(raw, b);
    if (r < n_nodes) {
      nd4[static_cast<int64_t>(r) * 64 + tx] = v;
    } else {
      const int64_t e_off = static_cast<int64_t>(r - n_nodes) * 64 + tx;
      edges_next4[e_off] = f4_add(edges4[e_off], v);
    }
  }
  e113_lt::reduce_cta_amax_256(tid, max_raw, &slot_raw->next_amax_bits);
}

struct CFfnDualStreamState {
  std::mutex mtx;
  std::atomic<bool> initialized{false};
  at::cuda::CUDAStream node_stream = at::cuda::getDefaultCUDAStream();
  cudaEvent_t fork_ev = nullptr;
  cudaEvent_t join_ev = nullptr;
  cudaEvent_t ev_a = nullptr;
  cudaEvent_t ev_b = nullptr;
  cudaEvent_t ev_c = nullptr;

  void ensure_init(int dev, bool high_prio = true) {
    if (initialized.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mtx);
    if (initialized.load(std::memory_order_relaxed)) return;
    const c10::cuda::CUDAGuard guard(dev);
    node_stream = at::cuda::getStreamFromPool(/*isHighPriority=*/high_prio, dev);
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_a, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_b, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_c, cudaEventDisableTiming));
    initialized.store(true, std::memory_order_release);
  }
};

inline CFfnDualStreamState& get_c_dual_stream_state(int dev) {
  static CFfnDualStreamState states[16];
  TORCH_CHECK(dev >= 0 && dev < 16, "Invalid CUDA device index");
  states[dev].ensure_init(dev, true);
  return states[dev];
}

inline CFfnDualStreamState& get_c_dw_stream_state(int dev) {
  static CFfnDualStreamState dw_states[16];
  TORCH_CHECK(dev >= 0 && dev < 16, "Invalid CUDA device index");
  dw_states[dev].ensure_init(dev, /*high_prio=*/false);
  return dw_states[dev];
}

class CLinearB1Node : public torch::autograd::Function<CLinearB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,
      const at::Tensor& w,
      int64_t mk2) {
    ctx->set_materialize_grads(false);
    const bool fp32_node = (mk2 == 4);
    if (mk2 == 2) {
      const int dev = dy_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, /*allow_repack_stacked=*/false);
      const float* d_alpha = nullptr;
      auto [dy_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          dy_c, false, anchor, kRoleCLin_B1_Dy, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto dx = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, c10::nullopt, d_alpha);
      ctx->save_for_backward({dy_fp16.data, dy_fp16.inv_s, w});
      ctx->saved_data["mk2"] = mk2;
      return dx;
    }
    auto dx = e113_lt::lt_linear_bwd_dx(dy_c, w, c10::nullopt, fp32_node);
    ctx->save_for_backward({dy_c, at::Tensor(), w});
    ctx->saved_data["mk2"] = mk2;
    return dx;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    if (!u_x.defined()) return variable_list(3);
    e113_fused_tf32::record_current_stream_safe(u_x);
    const auto s = ctx->get_saved_variables();
    e113_fused_tf32::record_current_stream_safe(s[0]);
    e113_fused_tf32::record_current_stream_safe(s[2]);
    const int64_t mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = (mk2 == 4);
    auto ux_c = prep_aligned16(u_x);
    if (mk2 == 2) {
      const auto& dy_fp16_d = s[0];
      const auto& dy_inv_s = s[1];
      const auto& w = s[2];
      const int dev = ux_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, /*allow_repack_stacked=*/false);
      e113_lt::ScaledFp16Ref dy_ref{
          dy_fp16_d.const_data_ptr(), dy_fp16_d.size(0), dy_fp16_d.size(1), dy_fp16_d.stride(0), dy_inv_s.const_data_ptr<float>()};
      const float* d_alpha_fwd = nullptr;
      const float* d_alpha_dw = nullptr;
      auto [ux_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          ux_c, false, anchor, kRoleCLin_B2_Ux, w_ref.d_inv_s, &d_alpha_fwd, dy_ref.d_inv_s, &d_alpha_dw);
      (void)unused_db;
      at::Tensor d_dy = ctx->needs_input_grad(0)
          ? e113_lt::lt_fp16_gemm_fwd_fp32(dev, ux_fp16.ref(), w_ref, c10::nullopt, c10::nullopt, d_alpha_fwd)
          : at::Tensor();
      at::Tensor d_w = ctx->needs_input_grad(1)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_ref, ux_fp16.ref(), d_alpha_dw)
          : at::Tensor();
      return {d_dy, d_w, at::Tensor()};
    }
    if (mk2 == 1 && !fp32_node && ctx->needs_input_grad(0) && ctx->needs_input_grad(1)) {
      const int dev = ux_c.get_device();
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      auto& ds = get_c_dw_stream_state(dev);
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      at::Tensor d_w;
      {
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
        e113_fused_tf32::record_stream_safe(s[0], ds.node_stream);
        e113_fused_tf32::record_stream_safe(ux_c, ds.node_stream);
        d_w = std::get<0>(e113_lt::lt_linear_bwd_dw_db(s[0], ux_c, true, false, c_col_sum_fp32, false));
      }
      at::Tensor d_dy = e113_lt::lt_linear_fwd(ux_c, s[2], c10::nullopt, c10::nullopt, false);
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_current_stream_safe(d_w);
      return {d_dy, d_w, at::Tensor()};
    }
    at::Tensor d_dy = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_fwd(ux_c, s[2], c10::nullopt, c10::nullopt, fp32_node)
        : at::Tensor();
    at::Tensor d_w = ctx->needs_input_grad(1)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(s[0], ux_c, true, false, c_col_sum_fp32, fp32_node))
        : at::Tensor();
    return {d_dy, d_w, at::Tensor()};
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
    auto x_c = prep_aligned16(x);
    const bool has_b = b_opt.has_value() && b_opt->defined();
    const int raw_mk2 = active_c_mk2_mode();
    const int mk2 = (raw_mk2 == 2 && !c_can_use_scaled_fp16(x_c, w)) ? 1 : raw_mk2;
    if (mk2 == 2) {
      const int dev = x_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, /*allow_repack_stacked=*/true);
      const float* d_alpha = nullptr;
      auto [x_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          x_c, false, anchor, kRoleCLin_F_X, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto y = e113_lt::lt_fp16_gemm_fwd_fp32(
          dev, x_fp16.ref(), w_ref, has_b ? c10::optional<at::Tensor>(*b_opt) : c10::nullopt, c10::nullopt, d_alpha);
      ctx->save_for_backward({x_fp16.data, x_fp16.inv_s, w});
      ctx->saved_data["has_b"] = has_b;
      ctx->saved_data["mk2"] = mk2;
      return y;
    }
    auto y = e113_lt::lt_linear_fwd(
        x_c, w, has_b ? c10::optional<at::Tensor>(*b_opt) : c10::nullopt);
    ctx->save_for_backward({x_c, at::Tensor(), w});
    ctx->saved_data["has_b"] = has_b;
    ctx->saved_data["mk2"] = mk2;
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(3);
    e113_fused_tf32::record_current_stream_safe(dy);
    const auto s = ctx->get_saved_variables();
    const auto& x_s = s[0];
    const auto& x_inv_s = s[1];
    const auto& w = s[2];
    e113_fused_tf32::record_current_stream_safe(x_s);
    e113_fused_tf32::record_current_stream_safe(w);
    auto dy_c = prep_aligned16(dy);
    const bool has_b = ctx->saved_data["has_b"].toBool();
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && has_b && ctx->needs_input_grad(2);

    if (mk2 == 2) {
      if (!at::GradMode::is_enabled()) {
        const int dev = dy_c.get_device();
        const void* anchor = c_linear_anchor_for_weight(w);
        auto w_ref = get_c_linear_fp16_weight(w, /*allow_repack_stacked=*/false);
        e113_lt::ScaledFp16Ref x_ref{
            x_s.const_data_ptr(), x_s.size(0), x_s.size(1), x_s.stride(0), x_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dx = nullptr;
        const float* d_alpha_dw = nullptr;
        auto [dy_fp16, db] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b, anchor, kRoleCLin_Fin_Dy, w_ref.d_inv_s, &d_alpha_dx, x_ref.d_inv_s, &d_alpha_dw);
        at::Tensor dx = need_x
            ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, c10::nullopt, d_alpha_dx)
            : at::Tensor();
        at::Tensor dw = need_w
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw)
            : at::Tensor();
        return {dx, dw, db};
      }
      at::Tensor dx = need_x ? CLinearB1Node::apply(dy_c, w, 2) : at::Tensor();
      at::Tensor dw, db;
      if (need_w || need_b) {
        const int dev = dy_c.get_device();
        const void* anchor = c_linear_anchor_for_weight(w);
        e113_lt::ScaledFp16Ref x_ref{
            x_s.const_data_ptr(), x_s.size(0), x_s.size(1), x_s.stride(0), x_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dw = nullptr;
        auto [dy_fp16, db_t] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b, anchor, kRoleCLin_Fin_Dy, x_ref.d_inv_s, &d_alpha_dw);
        db = db_t;
        if (need_w) dw = e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw);
      }
      return {dx, dw, db};
    }

    if (!at::GradMode::is_enabled()) {
      if (mk2 == 1 && need_x && (need_w || need_b)) {
        const int dev = dy_c.get_device();
        auto main_stream = at::cuda::getCurrentCUDAStream(dev);
        auto& ds = get_c_dw_stream_state(dev);
        C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
        at::Tensor dw, db;
        {
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
          e113_fused_tf32::record_stream_safe(dy_c, ds.node_stream);
          e113_fused_tf32::record_stream_safe(x_s, ds.node_stream);
          std::tie(dw, db) = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32);
        }
        at::Tensor dx = e113_lt::lt_linear_bwd_dx(dy_c, w);
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        e113_fused_tf32::record_current_stream_safe(dw);
        e113_fused_tf32::record_current_stream_safe(db);
        return {dx, dw, db};
      }
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32);
      return {
          need_x ? e113_lt::lt_linear_bwd_dx(dy_c, w) : at::Tensor(),
          dw,
          db};
    }

    at::Tensor dx = need_x ? CLinearB1Node::apply(dy_c, w, mk2) : at::Tensor();
    if (mk2 >= 1) {
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32);
      return {dx, dw, db};
    }
    at::Tensor dw = need_w ? at::mm(dy_c.t(), x_s) : at::Tensor();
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
      const at::Tensor& d_skip_c,
      int64_t mk2) {
    ctx->set_materialize_grads(false);
    const bool fp32_node = (mk2 == 4);
    if (mk2 == 2) {
      const int dev = dy_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, false);
      const float* d_alpha = nullptr;
      auto [dy_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          dy_c, false, anchor, kRoleCLin_B1_Dy, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto dx = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, prep_aligned16(d_skip_c), d_alpha);
      ctx->save_for_backward({dy_fp16.data, dy_fp16.inv_s, w});
      ctx->saved_data["mk2"] = mk2;
      return dx;
    }
    auto dx = e113_lt::lt_linear_bwd_dx(dy_c, w, d_skip_c, fp32_node);
    ctx->save_for_backward({dy_c, at::Tensor(), w});
    ctx->saved_data["mk2"] = mk2;
    return dx;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    if (!u_x.defined()) return variable_list(4);
    e113_fused_tf32::record_current_stream_safe(u_x);
    const auto s = ctx->get_saved_variables();
    e113_fused_tf32::record_current_stream_safe(s[0]);
    e113_fused_tf32::record_current_stream_safe(s[2]);
    const int64_t mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = (mk2 == 4);
    auto ux_c = prep_aligned16(u_x);
    if (mk2 == 2) {
      const auto& dy_fp16_d = s[0];
      const auto& dy_inv_s = s[1];
      const auto& w = s[2];
      const int dev = ux_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, false);
      e113_lt::ScaledFp16Ref dy_ref{
          dy_fp16_d.const_data_ptr(), dy_fp16_d.size(0), dy_fp16_d.size(1), dy_fp16_d.stride(0), dy_inv_s.const_data_ptr<float>()};
      const float* d_alpha_fwd = nullptr;
      const float* d_alpha_dw = nullptr;
      auto [ux_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          ux_c, false, anchor, kRoleCLin_B2_Ux, w_ref.d_inv_s, &d_alpha_fwd, dy_ref.d_inv_s, &d_alpha_dw);
      (void)unused_db;
      at::Tensor d_dy = ctx->needs_input_grad(0)
          ? e113_lt::lt_fp16_gemm_fwd_fp32(dev, ux_fp16.ref(), w_ref, c10::nullopt, c10::nullopt, d_alpha_fwd)
          : at::Tensor();
      at::Tensor d_w = ctx->needs_input_grad(1)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_ref, ux_fp16.ref(), d_alpha_dw)
          : at::Tensor();
      at::Tensor d_ds = ctx->needs_input_grad(2) ? ux_c : at::Tensor();
      return {d_dy, d_w, d_ds, at::Tensor()};
    }
    at::Tensor d_dy = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_fwd(ux_c, s[2], c10::nullopt, c10::nullopt, fp32_node)
        : at::Tensor();
    at::Tensor d_w = ctx->needs_input_grad(1)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(s[0], ux_c, true, false, c_col_sum_fp32, fp32_node))
        : at::Tensor();
    at::Tensor d_ds = ctx->needs_input_grad(2) ? ux_c : at::Tensor();
    return {d_dy, d_w, d_ds, at::Tensor()};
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
    auto x_c = prep_aligned16(x);
    const int raw_mk2 = active_c_mk2_mode();
    const bool fp32_node = false;
    const int mk2 = (raw_mk2 == 2 && !c_can_use_scaled_fp16(x_c, w)) ? 1 : raw_mk2;
    if (mk2 == 2) {
      const int dev = x_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, true);
      const float* d_alpha = nullptr;
      auto [x_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          x_c, false, anchor, kRoleCLin_F_X, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto y = e113_lt::lt_fp16_gemm_fwd_fp32(dev, x_fp16.ref(), w_ref, b, c10::nullopt, d_alpha);
      auto x_skip = x.view_as(x);
      ctx->save_for_backward({x_fp16.data, x_fp16.inv_s, w});
      ctx->saved_data["mk2"] = mk2;
      return {y, x_skip};
    }
    auto y = e113_lt::lt_linear_fwd(x_c, w, b, c10::nullopt, fp32_node);
    auto x_skip = x.view_as(x);
    ctx->save_for_backward({x_c, at::Tensor(), w});
    ctx->saved_data["mk2"] = mk2;
    return {y, x_skip};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    const auto& d_skip = grads[1];
    if (!dy.defined() && !d_skip.defined()) return variable_list(3);
    e113_fused_tf32::record_current_stream_safe(dy);
    e113_fused_tf32::record_current_stream_safe(d_skip);
    const auto s = ctx->get_saved_variables();
    const auto& x_s = s[0];
    const auto& x_inv_s = s[1];
    const auto& w = s[2];
    e113_fused_tf32::record_current_stream_safe(x_s);
    e113_fused_tf32::record_current_stream_safe(w);
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = (mk2 == 4);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && ctx->needs_input_grad(2);

    if (!dy.defined()) {
      return {need_x ? d_skip : at::Tensor(), at::Tensor(), at::Tensor()};
    }

    auto dy_c = prep_aligned16(dy);
    if (mk2 == 2) {
      if (!at::GradMode::is_enabled()) {
        const int dev = dy_c.get_device();
        const void* anchor = c_linear_anchor_for_weight(w);
        auto w_ref = get_c_linear_fp16_weight(w, false);
        e113_lt::ScaledFp16Ref x_ref{
            x_s.const_data_ptr(), x_s.size(0), x_s.size(1), x_s.stride(0), x_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dx = nullptr;
        const float* d_alpha_dw = nullptr;
        auto [dy_fp16, db] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b, anchor, kRoleCLin_Fin_Dy, w_ref.d_inv_s, &d_alpha_dx, x_ref.d_inv_s, &d_alpha_dw);
        at::Tensor dx;
        if (need_x) {
          c10::optional<at::Tensor> sk_opt = d_skip.defined()
              ? c10::optional<at::Tensor>(prep_aligned16(d_skip))
              : c10::nullopt;
          dx = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, sk_opt, d_alpha_dx);
        }
        at::Tensor dw = need_w
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw)
            : at::Tensor();
        return {dx, dw, db};
      }
      at::Tensor dx;
      if (need_x) {
        dx = d_skip.defined()
            ? CLinearSkipB1Node::apply(dy_c, w, prep_aligned16(d_skip), 2)
            : CLinearB1Node::apply(dy_c, w, 2);
      }
      at::Tensor dw, db;
      if (need_w || need_b) {
        const int dev = dy_c.get_device();
        const void* anchor = c_linear_anchor_for_weight(w);
        e113_lt::ScaledFp16Ref x_ref{
            x_s.const_data_ptr(), x_s.size(0), x_s.size(1), x_s.stride(0), x_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dw = nullptr;
        auto [dy_fp16, db_t] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b, anchor, kRoleCLin_Fin_Dy, x_ref.d_inv_s, &d_alpha_dw);
        db = db_t;
        if (need_w) dw = e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw);
      }
      return {dx, dw, db};
    }

    if (!at::GradMode::is_enabled()) {
      at::Tensor dx;
      if (need_x) {
        dx = d_skip.defined()
            ? e113_lt::lt_linear_bwd_dx(dy_c, w, d_skip.contiguous(), fp32_node)
            : e113_lt::lt_linear_bwd_dx(dy_c, w, c10::nullopt, fp32_node);
      }
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32, fp32_node);
      return {dx, dw, db};
    }

    at::Tensor dx;
    if (need_x) {
      dx = d_skip.defined()
          ? CLinearSkipB1Node::apply(dy_c, w, d_skip.contiguous(), mk2)
          : CLinearB1Node::apply(dy_c, w, mk2);
    }
    if (mk2 >= 1) {
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32, fp32_node);
      return {dx, dw, db};
    }
    at::Tensor dw = need_w ? at::mm(dy_c.t(), x_s) : at::Tensor();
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
      const at::Tensor& w,
      int64_t mk2) {
    ctx->set_materialize_grads(false);
    auto d_skip = dy_c.view_as(dy_c);
    const bool fp32_node = (mk2 == 4);
    if (mk2 == 2) {
      const int dev = dy_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, false);
      const float* d_alpha = nullptr;
      auto [dy_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          dy_c, false, anchor, kRoleCLin_B1_Dy, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto dx = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, c10::nullopt, d_alpha);
      ctx->save_for_backward({dy_fp16.data, dy_fp16.inv_s, w});
      ctx->saved_data["mk2"] = mk2;
      return {dx, d_skip};
    }
    auto dx = e113_lt::lt_linear_bwd_dx(dy_c, w, c10::nullopt, fp32_node);
    ctx->save_for_backward({dy_c, at::Tensor(), w});
    ctx->saved_data["mk2"] = mk2;
    return {dx, d_skip};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    const auto& u_skip = grads[1];
    if (!u_x.defined() && !u_skip.defined()) {
      return variable_list(3);
    }
    e113_fused_tf32::record_current_stream_safe(u_x);
    e113_fused_tf32::record_current_stream_safe(u_skip);
    const auto s = ctx->get_saved_variables();
    const auto& dy_s = s[0];
    const auto& dy_inv_s = s[1];
    const auto& w = s[2];
    e113_fused_tf32::record_current_stream_safe(dy_s);
    e113_fused_tf32::record_current_stream_safe(w);
    const int64_t mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = (mk2 == 4);
    at::Tensor ux_c = u_x.defined() ? prep_aligned16(u_x) : at::Tensor();
    if (mk2 == 2) {
      if (!ux_c.defined()) {
        return {ctx->needs_input_grad(0) ? u_skip : at::Tensor(), at::Tensor(), at::Tensor()};
      }
      const int dev = ux_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, false);
      e113_lt::ScaledFp16Ref dy_ref{
          dy_s.const_data_ptr(), dy_s.size(0), dy_s.size(1), dy_s.stride(0), dy_inv_s.const_data_ptr<float>()};
      const float* d_alpha_fwd = nullptr;
      const float* d_alpha_dw = nullptr;
      auto [ux_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          ux_c, false, anchor, kRoleCLin_B2_Ux, w_ref.d_inv_s, &d_alpha_fwd, dy_ref.d_inv_s, &d_alpha_dw);
      (void)unused_db;
      at::Tensor d_dy;
      if (ctx->needs_input_grad(0)) {
        c10::optional<at::Tensor> us_opt = u_skip.defined()
            ? c10::optional<at::Tensor>(prep_aligned16(u_skip))
            : c10::nullopt;
        d_dy = e113_lt::lt_fp16_gemm_fwd_fp32(dev, ux_fp16.ref(), w_ref, c10::nullopt, us_opt, d_alpha_fwd);
      }
      at::Tensor d_w = ctx->needs_input_grad(1)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_ref, ux_fp16.ref(), d_alpha_dw)
          : at::Tensor();
      return {d_dy, d_w, at::Tensor()};
    }
    at::Tensor d_dy;
    if (ctx->needs_input_grad(0)) {
      if (ux_c.defined() && u_skip.defined()) {
        d_dy = e113_lt::lt_linear_fwd(ux_c, w, c10::nullopt, u_skip.contiguous(), fp32_node);
      } else if (ux_c.defined()) {
        d_dy = e113_lt::lt_linear_fwd(ux_c, w, c10::nullopt, c10::nullopt, fp32_node);
      } else {
        d_dy = u_skip;
      }
    }
    at::Tensor d_w = (ctx->needs_input_grad(1) && ux_c.defined())
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_s, ux_c, true, false, c_col_sum_fp32, fp32_node))
        : at::Tensor();
    return {d_dy, d_w, at::Tensor()};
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
    auto x_c = prep_aligned16(x);
    auto skip_c = prep_aligned16(skip);
    const int raw_mk2 = active_c_mk2_mode();
    const bool fp32_node = false;
    const int mk2 = (raw_mk2 == 2 && !c_can_use_scaled_fp16(x_c, w)) ? 1 : raw_mk2;
    if (mk2 == 2) {
      const int dev = x_c.get_device();
      const void* anchor = c_linear_anchor_for_weight(w);
      auto w_ref = get_c_linear_fp16_weight(w, true);
      const float* d_alpha = nullptr;
      auto [x_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          x_c, false, anchor, kRoleCLin_F_X, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto y = e113_lt::lt_fp16_gemm_fwd_fp32(dev, x_fp16.ref(), w_ref, b, skip_c, d_alpha);
      ctx->save_for_backward({x_fp16.data, x_fp16.inv_s, w});
      ctx->saved_data["mk2"] = mk2;
      return y;
    }
    at::Tensor y;
    if (fp32_node || e113_lt::tf32_enabled()) {
      y = e113_lt::lt_linear_fwd(x_c, w, b, skip_c, fp32_node);
    } else {
      auto raw = at::mm(x_c, w.t());
      y = c_bias_residual_inplace(raw, b, skip_c);
    }
    ctx->save_for_backward({x_c, at::Tensor(), w});
    ctx->saved_data["mk2"] = mk2;
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(4);
    e113_fused_tf32::record_current_stream_safe(dy);
    const auto s = ctx->get_saved_variables();
    const auto& x_s = s[0];
    const auto& x_inv_s = s[1];
    const auto& w = s[2];
    e113_fused_tf32::record_current_stream_safe(x_s);
    e113_fused_tf32::record_current_stream_safe(w);
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = (mk2 == 4);
    auto dy_c = prep_aligned16(dy);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && ctx->needs_input_grad(2);
    const bool need_s = ctx->needs_input_grad(3);

    if (mk2 == 2) {
      if (!at::GradMode::is_enabled()) {
        const int dev = dy_c.get_device();
        const void* anchor = c_linear_anchor_for_weight(w);
        auto w_ref = get_c_linear_fp16_weight(w, false);
        e113_lt::ScaledFp16Ref x_ref{
            x_s.const_data_ptr(), x_s.size(0), x_s.size(1), x_s.stride(0), x_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dx = nullptr;
        const float* d_alpha_dw = nullptr;
        auto [dy_fp16, db] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b, anchor, kRoleCLin_Fin_Dy, w_ref.d_inv_s, &d_alpha_dx, x_ref.d_inv_s, &d_alpha_dw);
        at::Tensor dx = need_x
            ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, c10::nullopt, d_alpha_dx)
            : at::Tensor();
        at::Tensor dw = need_w
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw)
            : at::Tensor();
        return {dx, dw, db, need_s ? dy_c : at::Tensor()};
      }
      at::Tensor dx, ds;
      if (need_x || need_s) {
        auto outs = CLinearBiasResidualB1Node::apply(dy_c, w, 2);
        if (need_x) dx = outs[0];
        if (need_s) ds = outs[1];
      }
      at::Tensor dw, db;
      if (need_w || need_b) {
        const int dev = dy_c.get_device();
        const void* anchor = c_linear_anchor_for_weight(w);
        e113_lt::ScaledFp16Ref x_ref{
            x_s.const_data_ptr(), x_s.size(0), x_s.size(1), x_s.stride(0), x_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dw = nullptr;
        auto [dy_fp16, db_t] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b, anchor, kRoleCLin_Fin_Dy, x_ref.d_inv_s, &d_alpha_dw);
        db = db_t;
        if (need_w) dw = e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw);
      }
      return {dx, dw, db, ds};
    }

    if (!at::GradMode::is_enabled()) {
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32, fp32_node);
      return {
          need_x ? e113_lt::lt_linear_bwd_dx(dy_c, w, c10::nullopt, fp32_node) : at::Tensor(),
          dw,
          db,
          need_s ? dy_c : at::Tensor()};
    }

    at::Tensor dx, ds;
    if (need_x || need_s) {
      auto outs = CLinearBiasResidualB1Node::apply(dy_c, w, mk2);
      if (need_x) dx = outs[0];
      if (need_s) ds = outs[1];
    }
    if (mk2 >= 1) {
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(dy_c, x_s, need_w, need_b, c_col_sum_fp32, fp32_node);
      return {dx, dw, db, ds};
    }
    at::Tensor dw = need_w ? at::mm(dy_c.t(), x_s) : at::Tensor();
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

// =============================================================================
// Single-Linear Factorized 12-GEMM Pure-TF32 Conservative PointwiseFFN (Tier 1)
//   - F (2 GEMMs): ffn_win_rms_swiglu_fwd + cutlass_wout_bias_skip (0 X_norm!)
//   - B1 (2 GEMMs): ffn_wout_dx_swiglu_bwd + lt_linear_bwd_dx(w_in)
//   - B2 (4 GEMMs): lt_linear_bwd_dw(w_in) + ffn_win_b2_swiglu2 +
//                   lt_linear_fwd(w_out, +u_skip) + lt_linear_bwd_dw(w_out)
//   - FinalBwd (4 GEMMs): lt_linear_bwd_dw(w_out) +
//                         ffn_wout_dx_swiglu_bwd(+d2_proj, +FP64 db_in) +
//                         lt_linear_bwd_dw(w_in, xnorm_ephem) + lt_linear_bwd_dx(w_in)
// =============================================================================
struct CFfnTier1Slot {
  at::Tensor proj;    // gate_g [M, H] (saves 50% VRAM vs [M, 2*H]!)
  at::Tensor gated;   // [M, H] (shared with CFfnWoutResFwdNode, 0 extra VRAM!)
  at::Tensor u_normed;
  at::Tensor w_in_b2;
  at::Tensor d2_proj;
  at::Tensor db_in_final;
  at::Tensor dw_in_b2;
  at::Tensor dw_out_b2;
  bool need_b_in_final = false;
  bool wout_final_done = false;
  bool win_final_done = false;
  bool late_d2_returned = false;
};

inline at::Tensor make_c_ffn_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CFfnTier1Slot>(std::make_shared<CFfnTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CFfnTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CFfnTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CFfnTier1Slot& get_c_ffn_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CFfnTier1Slot>*>(handle.data_ptr());
}

class CFfnWinB1Node : public torch::autograd::Function<CFfnWinB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& d_proj_b1,
      const at::Tensor& w_in,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    auto d_normed_b1 = e113_lt::lt_linear_bwd_dx(d_proj_b1, w_in);
    ctx->save_for_backward({d_proj_b1, w_in});
    ctx->saved_data["slot"] = slot_handle;
    return d_normed_b1;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_normed = grads[0];
    if (!u_normed.defined()) return variable_list(3);
    e113_fused_tf32::record_current_stream_safe(u_normed);
    const auto s = ctx->get_saved_variables();
    const auto& d_proj_b1 = s[0];
    const auto& w_in = s[1];
    e113_fused_tf32::record_current_stream_safe(d_proj_b1);
    e113_fused_tf32::record_current_stream_safe(w_in);

    auto ux_c = prep_aligned16(u_normed);
    auto& slot = get_c_ffn_tier1_slot(ctx->saved_data["slot"].toTensor());
    at::Tensor dw_in_b2_ret;
    if (ctx->needs_input_grad(1)) {
      at::Tensor dw_in_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_proj_b1, ux_c, true, false, c_col_sum_fp32));
      if (!slot.win_final_done) {
        slot.dw_in_b2 = dw_in_b2;
      } else {
        dw_in_b2_ret = dw_in_b2;
      }
    }
    at::Tensor d_dproj_token;
    if (ctx->needs_input_grad(0)) {
      slot.u_normed = ux_c.detach();
      slot.w_in_b2 = w_in.detach();
      d_dproj_token = d_proj_b1.detach().view_as(d_proj_b1);
    }
    return {d_dproj_token, dw_in_b2_ret, at::Tensor()};
  }
};

class CFfnWoutGateB1Node : public torch::autograd::Function<CFfnWoutGateB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_b1,
      const at::Tensor& w_out,
      const at::Tensor& proj_token,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    (void)proj_token;
    auto& slot = get_c_ffn_tier1_slot(slot_handle);
    e113_fused_tf32::record_current_stream_safe(slot.proj);
    e113_fused_tf32::record_current_stream_safe(slot.gated);
    auto [d_proj_b1, d_gated_b1, unused_db] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
        dy_b1, w_out, slot.proj, slot.gated, c10::nullopt,
        /*write_dgated=*/true, /*need_dbias=*/false, /*standard_swiglu=*/false);
    (void)unused_db;
    auto d_skip = dy_b1.view_as(dy_b1);
    ctx->save_for_backward({dy_b1, w_out, d_gated_b1});
    ctx->saved_data["slot"] = slot_handle;
    return {d_proj_b1, d_skip};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_dproj_token = grads[0];
    const auto& u_skip = grads[1];
    if (!u_dproj_token.defined() && !u_skip.defined()) {
      return variable_list(4);
    }
    e113_fused_tf32::record_current_stream_safe(u_skip);
    const auto s = ctx->get_saved_variables();
    const auto& dy_b1 = s[0];
    const auto& w_out = s[1];
    const auto& d_gated_b1 = s[2];
    e113_fused_tf32::record_current_stream_safe(dy_b1);
    e113_fused_tf32::record_current_stream_safe(w_out);
    e113_fused_tf32::record_current_stream_safe(d_gated_b1);

    auto& slot = get_c_ffn_tier1_slot(ctx->saved_data["slot"].toTensor());
    if (!u_dproj_token.defined() || !slot.u_normed.defined()) {
      return {ctx->needs_input_grad(0) ? u_skip : at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    at::Tensor u_normed = slot.u_normed;
    at::Tensor w_in = slot.w_in_b2;
    slot.u_normed = at::Tensor();
    slot.w_in_b2 = at::Tensor();
    e113_fused_tf32::record_current_stream_safe(u_normed);
    e113_fused_tf32::record_current_stream_safe(w_in);
    e113_fused_tf32::record_current_stream_safe(slot.proj);
    e113_fused_tf32::record_current_stream_safe(slot.gated);

    auto [d2_proj, u_dgated] = e113_fused_tf32::ffn_win_b2_swiglu2(
        u_normed, w_in, slot.proj, slot.gated, d_gated_b1);

    at::Tensor u_dy;
    if (ctx->needs_input_grad(0)) {
      c10::optional<at::Tensor> us_opt = u_skip.defined()
          ? c10::optional<at::Tensor>(prep_aligned16(u_skip))
          : c10::nullopt;
      u_dy = e113_lt::lt_linear_fwd(u_dgated, w_out, c10::nullopt, us_opt);
    }
    at::Tensor dw_out_b2_ret;
    if (ctx->needs_input_grad(1)) {
      at::Tensor dw_out_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dgated, true, false, c_col_sum_fp32));
      if (!slot.wout_final_done) {
        slot.dw_out_b2 = dw_out_b2;
      } else {
        dw_out_b2_ret = dw_out_b2;
      }
    }

    at::Tensor d2_proj_ret;
    if (ctx->needs_input_grad(2)) {
      if (!slot.wout_final_done) {
        slot.d2_proj = d2_proj.detach();
      } else {
        slot.late_d2_returned = true;
        d2_proj_ret = d2_proj;
      }
    }
    return {u_dy, dw_out_b2_ret, d2_proj_ret, at::Tensor()};
  }
};

class CFfnWinGateFwdNode : public torch::autograd::Function<CFfnWinGateFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& normed_token,
      const at::Tensor& x_raw,
      const at::Tensor& inv_rms,
      const at::Tensor& gamma_raw,
      const at::Tensor& w_in,
      const at::Tensor& b_in,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    (void)normed_token;
    auto& slot = get_c_ffn_tier1_slot(slot_handle);
    auto [proj, gated] = e113_fused_tf32::ffn_win_rms_swiglu_fwd(
        x_raw, inv_rms, gamma_raw, w_in, b_in, /*standard_swiglu=*/false);
    slot.proj = proj.detach();
    slot.gated = gated.detach();
    slot.need_b_in_final = ctx->needs_input_grad(5);
    auto proj_token = inv_rms.unsqueeze(1).expand({x_raw.size(0), w_in.size(0)});
    ctx->save_for_backward({x_raw, inv_rms, gamma_raw, w_in});
    ctx->saved_data["slot"] = slot_handle;
    return {gated, proj_token};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_proj_in = grads[1];
    if (!d_proj_in.defined()) return variable_list(7);
    e113_fused_tf32::record_current_stream_safe(d_proj_in);

    const auto s = ctx->get_saved_variables();
    const auto& x_raw = s[0];
    const auto& inv_rms = s[1];
    const auto& gamma_raw = s[2];
    const auto& w_in = s[3];
    e113_fused_tf32::record_current_stream_safe(x_raw);
    e113_fused_tf32::record_current_stream_safe(inv_rms);
    e113_fused_tf32::record_current_stream_safe(gamma_raw);
    e113_fused_tf32::record_current_stream_safe(w_in);

    auto slot_handle = ctx->saved_data["slot"].toTensor();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (in_b1) {
      at::Tensor d_normed_b1 = ctx->needs_input_grad(0)
          ? CFfnWinB1Node::apply(prep_aligned16(d_proj_in), w_in, slot_handle)
          : at::Tensor();
      return {d_normed_b1, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    auto& slot = get_c_ffn_tier1_slot(slot_handle);
    slot.win_final_done = true;
    auto dp_total = prep_aligned16(d_proj_in);
    at::Tensor db_in = slot.db_in_final;
    slot.db_in_final = at::Tensor();
    slot.proj = at::Tensor();
    slot.gated = at::Tensor();
    if (ctx->needs_input_grad(5) && (slot.late_d2_returned || !db_in.defined())) {
      db_in = c_col_sum_fp32(dp_total);
    }

    at::Tensor dw_in;
    if (ctx->needs_input_grad(4)) {
      if (slot.dw_in_b2.defined()) e113_fused_tf32::record_current_stream_safe(slot.dw_in_b2);
      dw_in = e113_lt::lt_rms_bwd_dw(dp_total, x_raw, inv_rms, gamma_raw, slot.dw_in_b2);
      slot.dw_in_b2 = at::Tensor();
    }
    at::Tensor d_normed = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_bwd_dx(dp_total, w_in)
        : at::Tensor();
    return {
        d_normed,
        at::Tensor(), at::Tensor(), at::Tensor(),
        dw_in,
        ctx->needs_input_grad(5) ? db_in : at::Tensor(),
        at::Tensor()};
  }
};

class CFfnWoutResFwdNode : public torch::autograd::Function<CFfnWoutResFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& gated,
      const at::Tensor& proj_token,
      const at::Tensor& w_out,
      const at::Tensor& b_out,
      const at::Tensor& x_link,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    auto y = e113_lt::lt_linear_fwd(gated, w_out, b_out, x_link);
    ctx->save_for_backward({gated, proj_token, w_out});
    ctx->saved_data["slot"] = slot_handle;
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(6);
    e113_fused_tf32::record_current_stream_safe(dy);
    const auto s = ctx->get_saved_variables();
    const auto& gated = s[0];
    const auto& proj_token = s[1];
    const auto& w_out = s[2];
    e113_fused_tf32::record_current_stream_safe(gated);
    e113_fused_tf32::record_current_stream_safe(w_out);

    auto dy_c = prep_aligned16(dy);
    auto slot_handle = ctx->saved_data["slot"].toTensor();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_proj = ctx->needs_input_grad(1);
    const bool need_wout = !in_b1 && ctx->needs_input_grad(2);
    const bool need_bout = !in_b1 && ctx->needs_input_grad(3);
    const bool need_skip = ctx->needs_input_grad(4);

    if (in_b1) {
      auto outs = CFfnWoutGateB1Node::apply(dy_c, w_out, proj_token, slot_handle);
      return {
          at::Tensor(),
          need_proj ? outs[0] : at::Tensor(),
          at::Tensor(),
          at::Tensor(),
          need_skip ? outs[1] : at::Tensor(),
          at::Tensor()};
    }

    auto& slot = get_c_ffn_tier1_slot(slot_handle);
    at::Tensor dw_out, db_out;
    if (need_wout) {
      if (slot.dw_out_b2.defined()) e113_fused_tf32::record_current_stream_safe(slot.dw_out_b2);
      dw_out = e113_lt::lt_linear_bwd_dw_accum(dy_c, gated, slot.dw_out_b2);
      slot.dw_out_b2 = at::Tensor();
    }
    if (need_bout) {
      db_out = c_col_sum_fp32(dy_c);
    }
    e113_fused_tf32::record_current_stream_safe(slot.proj);
    e113_fused_tf32::record_current_stream_safe(slot.gated);
    c10::optional<at::Tensor> d2_opt = c10::nullopt;
    if (slot.d2_proj.defined()) {
      e113_fused_tf32::record_current_stream_safe(slot.d2_proj);
      d2_opt = slot.d2_proj;
      slot.d2_proj = at::Tensor();
    }
    slot.wout_final_done = true;

    at::Tensor d_proj_total;
    if (need_proj || slot.need_b_in_final) {
      auto [dp, unused_dg, db_in] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
          dy_c, w_out, slot.proj, slot.gated, d2_opt,
          /*write_dgated=*/false, slot.need_b_in_final, /*standard_swiglu=*/false);
      (void)unused_dg;
      d_proj_total = dp;
      slot.db_in_final = db_in;
    }
    return {
        at::Tensor(),
        need_proj ? d_proj_total : at::Tensor(),
        dw_out,
        db_out,
        need_skip ? dy_c : at::Tensor(),
        at::Tensor()};
  }
};

at::Tensor c_ffn_fused_tier1_autograd(
    const at::Tensor& normed_token,
    const at::Tensor& x_raw,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma_raw,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& x_link) {
  auto slot_handle = make_c_ffn_tier1_slot_handle();
  auto win_outs = CFfnWinGateFwdNode::apply(normed_token, x_raw, inv_rms, gamma_raw, w_in, b_in, slot_handle);
  return CFfnWoutResFwdNode::apply(win_outs[0], win_outs[1], w_out, b_out, x_link, slot_handle);
}

// =============================================================================
// Stage 2 Tier-1 Pure-TF32 Zero-x_norm RMSJoin + Fused QKV Projections
// =============================================================================
class CRMSInvJoinFwdNode : public torch::autograd::Function<CRMSInvJoinFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes_256,
      const at::Tensor& edges,
      const at::Tensor& weight,
      double eps) {
    ctx->set_materialize_grads(false);
    auto inv_rms = e113_fused_tf32::rms_inv_join_w256_fwd(nodes_256, edges, eps);
    const int64_t total_rows = nodes_256.size(0) + edges.size(0);
    auto normed_token = inv_rms.unsqueeze(1).expand({total_rows, 256});
    auto edges_skip = edges.view_as(edges);
    auto nodes_b1 = nodes_256.view_as(nodes_256);
    auto edges_b1 = edges.view_as(edges);
    ctx->save_for_backward({nodes_b1, edges_b1, weight, inv_rms});
    return {normed_token, edges_skip, nodes_b1, edges_b1, inv_rms};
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

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_inv_join_autograd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    double eps) {
  auto outs = CRMSInvJoinFwdNode::apply(nodes_256, edges, weight, eps);
  return {outs[0], outs[4].detach(), outs[1]};
}

class CQkvRmsJoinB1Node : public torch::autograd::Function<CQkvRmsJoinB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dqkv_b1,
      const at::Tensor& w_qkv) {
    ctx->set_materialize_grads(false);
    auto d_xnorm = e113_lt::lt_linear_bwd_dx(dqkv_b1, w_qkv);
    ctx->save_for_backward({dqkv_b1, w_qkv});
    return d_xnorm;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_xnorm = grads[0];
    if (!u_xnorm.defined()) return variable_list(2);
    e113_fused_tf32::record_current_stream_safe(u_xnorm);
    const auto s = ctx->get_saved_variables();
    const auto& dqkv_b1 = s[0];
    const auto& w_qkv = s[1];
    e113_fused_tf32::record_current_stream_safe(dqkv_b1);
    e113_fused_tf32::record_current_stream_safe(w_qkv);
    auto ux_c = prep_aligned16(u_xnorm);
    at::Tensor u_qkv = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_fwd(ux_c, w_qkv)
        : at::Tensor();
    at::Tensor dw_b2 = ctx->needs_input_grad(1)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dqkv_b1, ux_c, true, false, c_col_sum_fp32))
        : at::Tensor();
    return {u_qkv, dw_b2};
  }
};

class CQkvRmsJoinTier1FwdNode : public torch::autograd::Function<CQkvRmsJoinTier1FwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& normed_token,
      const at::Tensor& nodes_raw,
      const at::Tensor& edges_raw,
      const at::Tensor& inv_rms,
      const at::Tensor& gamma_raw,
      const at::Tensor& w_qkv,
      const c10::optional<at::Tensor>& b_qkv_opt) {
    ctx->set_materialize_grads(false);
    (void)normed_token;
    auto qkv = e113_fused_tf32::attn_qkv_rms_join_fwd(
        nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv, b_qkv_opt);
    ctx->save_for_backward({nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv});
    ctx->saved_data["has_bias"] = (b_qkv_opt.has_value() && b_qkv_opt->defined());
    return qkv;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dqkv_in = grads[0];
    if (!dqkv_in.defined()) return variable_list(7);
    e113_fused_tf32::record_current_stream_safe(dqkv_in);
    const auto s = ctx->get_saved_variables();
    const auto& nodes_raw = s[0];
    const auto& edges_raw = s[1];
    const auto& inv_rms = s[2];
    const auto& gamma_raw = s[3];
    const auto& w_qkv = s[4];
    e113_fused_tf32::record_current_stream_safe(nodes_raw);
    e113_fused_tf32::record_current_stream_safe(edges_raw);
    e113_fused_tf32::record_current_stream_safe(inv_rms);
    e113_fused_tf32::record_current_stream_safe(gamma_raw);
    e113_fused_tf32::record_current_stream_safe(w_qkv);

    auto dqkv_c = prep_aligned16(dqkv_in);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (in_b1) {
      at::Tensor dx_b1 = ctx->needs_input_grad(0)
          ? CQkvRmsJoinB1Node::apply(dqkv_c, w_qkv)
          : at::Tensor();
      return {dx_b1, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = ctx->needs_input_grad(5);
    const bool need_b = ctx->saved_data["has_bias"].toBool() && ctx->needs_input_grad(6);
    at::Tensor dw, db;
    if (need_w) {
      dw = e113_lt::lt_rms_join_bwd_dw(dqkv_c, nodes_raw, edges_raw, inv_rms, gamma_raw);
      if (need_b) db = c_col_sum_fp32(dqkv_c);
    } else if (need_b) {
      db = c_col_sum_fp32(dqkv_c);
    }
    at::Tensor dx = need_x ? e113_lt::lt_linear_bwd_dx(dqkv_c, w_qkv) : at::Tensor();
    return {dx, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), dw, db};
  }
};

at::Tensor c_qkv_rms_join_tier1_autograd(
    const at::Tensor& normed_token,
    const at::Tensor& nodes_raw,
    const at::Tensor& edges_raw,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma_raw,
    const at::Tensor& w_qkv,
    const c10::optional<at::Tensor>& b_qkv_opt) {
  return CQkvRmsJoinTier1FwdNode::apply(
      normed_token, nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv, b_qkv_opt);
}

class CQkv1QRmsJoinB1Node : public torch::autograd::Function<CQkv1QRmsJoinB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dq_b1,
      const at::Tensor& dkv_b1,
      const at::Tensor& w_qkv,
      int64_t n_nodes) {
    ctx->set_materialize_grads(false);
    auto d_xnorm = e113_lt::lt_linear_bwd_dx(dkv_b1, w_qkv.narrow(0, 256, 512));
    if (n_nodes > 0) {
      d_xnorm.narrow(0, 0, n_nodes).addmm_(dq_b1, w_qkv.narrow(0, 0, 256));
    }
    ctx->save_for_backward({dq_b1, dkv_b1, w_qkv});
    ctx->saved_data["n_nodes"] = n_nodes;
    return d_xnorm;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_xnorm = grads[0];
    if (!u_xnorm.defined()) return variable_list(4);
    e113_fused_tf32::record_current_stream_safe(u_xnorm);
    const auto s = ctx->get_saved_variables();
    const auto& dq_b1 = s[0];
    const auto& dkv_b1 = s[1];
    const auto& w_qkv = s[2];
    e113_fused_tf32::record_current_stream_safe(dq_b1);
    e113_fused_tf32::record_current_stream_safe(dkv_b1);
    e113_fused_tf32::record_current_stream_safe(w_qkv);
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();

    auto ux_c = prep_aligned16(u_xnorm);
    auto ux_nodes = ux_c.narrow(0, 0, n_nodes);
    at::Tensor u_q = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_fwd(ux_nodes, w_qkv.narrow(0, 0, 256))
        : at::Tensor();
    at::Tensor u_kv = ctx->needs_input_grad(1)
        ? e113_lt::lt_linear_fwd(ux_c, w_qkv.narrow(0, 256, 512))
        : at::Tensor();
    at::Tensor dw_b2;
    if (ctx->needs_input_grad(2)) {
      dw_b2 = at::empty_like(w_qkv);
      auto dw_q = dw_b2.narrow(0, 0, 256);
      auto dw_kv = dw_b2.narrow(0, 256, 512);
      bool ok_q = e113_lt::lt_linear_bwd_dw_db_out_impl(dq_b1, ux_nodes, dw_q, nullptr);
      bool ok_kv = e113_lt::lt_linear_bwd_dw_db_out_impl(dkv_b1, ux_c, dw_kv, nullptr);
      if (!ok_q || !ok_kv) {
        dw_b2 = at::cat({at::mm(dq_b1.t(), ux_nodes), at::mm(dkv_b1.t(), ux_c)}, 0);
      }
    }
    return {u_q, u_kv, dw_b2, at::Tensor()};
  }
};

class CQkv1QRmsJoinTier1FwdNode : public torch::autograd::Function<CQkv1QRmsJoinTier1FwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& normed_token,
      const at::Tensor& nodes_raw,
      const at::Tensor& edges_raw,
      const at::Tensor& inv_rms,
      const at::Tensor& gamma_raw,
      const at::Tensor& w_qkv,
      const c10::optional<at::Tensor>& b_qkv_opt) {
    ctx->set_materialize_grads(false);
    (void)normed_token;
    const int64_t n_nodes = nodes_raw.size(0);
    const bool has_b = b_qkv_opt.has_value() && b_qkv_opt->defined();
    c10::optional<at::Tensor> bq_opt = has_b ? c10::optional<at::Tensor>(b_qkv_opt->narrow(0, 0, 256)) : c10::nullopt;
    c10::optional<at::Tensor> bkv_opt = has_b ? c10::optional<at::Tensor>(b_qkv_opt->narrow(0, 256, 512)) : c10::nullopt;
    auto q_nodes = e113_fused_tf32::attn_qkv_rms_join_fwd(
        nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv.narrow(0, 0, 256), bq_opt, n_nodes);
    auto kv_all = e113_fused_tf32::attn_qkv_rms_join_fwd(
        nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv.narrow(0, 256, 512), bkv_opt);
    ctx->save_for_backward({nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv});
    ctx->saved_data["has_bias"] = has_b;
    return {q_nodes, kv_all};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dq_in = grads[0];
    const auto& dkv_in = grads[1];
    if (!dq_in.defined() && !dkv_in.defined()) return variable_list(7);
    const auto s = ctx->get_saved_variables();
    const auto& nodes_raw = s[0];
    const auto& edges_raw = s[1];
    const auto& inv_rms = s[2];
    const auto& gamma_raw = s[3];
    const auto& w_qkv = s[4];
    e113_fused_tf32::record_current_stream_safe(nodes_raw);
    e113_fused_tf32::record_current_stream_safe(edges_raw);
    e113_fused_tf32::record_current_stream_safe(inv_rms);
    e113_fused_tf32::record_current_stream_safe(gamma_raw);
    e113_fused_tf32::record_current_stream_safe(w_qkv);

    const int64_t n_nodes = nodes_raw.size(0);
    const int64_t total_rows = n_nodes + edges_raw.size(0);
    auto dq_c = dq_in.defined() ? prep_aligned16(dq_in) : at::zeros({n_nodes, 256}, w_qkv.options());
    auto dkv_c = dkv_in.defined() ? prep_aligned16(dkv_in) : at::zeros({total_rows, 512}, w_qkv.options());

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (in_b1) {
      at::Tensor dx_b1 = ctx->needs_input_grad(0)
          ? CQkv1QRmsJoinB1Node::apply(dq_c, dkv_c, w_qkv, n_nodes)
          : at::Tensor();
      return {dx_b1, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w = ctx->needs_input_grad(5);
    const bool need_b = ctx->saved_data["has_bias"].toBool() && ctx->needs_input_grad(6);
    at::Tensor dw, db;
    if (need_w) {
      auto dw_q = e113_lt::lt_rms_join_bwd_dw(dq_c, nodes_raw, edges_raw, inv_rms, gamma_raw, n_nodes);
      auto dw_kv = e113_lt::lt_rms_join_bwd_dw(dkv_c, nodes_raw, edges_raw, inv_rms, gamma_raw);
      dw = at::cat({dw_q, dw_kv}, 0);
    }
    if (need_b) {
      db = at::cat({c_col_sum_fp32(dq_c), c_col_sum_fp32(dkv_c)}, 0);
    }
    at::Tensor dx;
    if (need_x) {
      dx = e113_lt::lt_linear_bwd_dx(dkv_c, w_qkv.narrow(0, 256, 512));
      if (n_nodes > 0) {
        dx.narrow(0, 0, n_nodes).addmm_(dq_c, w_qkv.narrow(0, 0, 256));
      }
    }
    return {dx, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), dw, db};
  }
};

std::tuple<at::Tensor, at::Tensor> c_qkv_1q_rms_join_tier1_autograd(
    const at::Tensor& normed_token,
    const at::Tensor& nodes_raw,
    const at::Tensor& edges_raw,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma_raw,
    const at::Tensor& w_qkv,
    const c10::optional<at::Tensor>& b_qkv_opt) {
  auto outs = CQkv1QRmsJoinTier1FwdNode::apply(
      normed_token, nodes_raw, edges_raw, inv_rms, gamma_raw, w_qkv, b_qkv_opt);
  return {outs[0], outs[1]};
}

// =============================================================================
// Stage 3 Tier-1 Pure-TF32 12-GEMM Single-Linear Factorized ReverseMLP
// =============================================================================
struct CRevTier1Slot {
  at::Tensor w2_fwd;
  at::Tensor b2_fwd;
  at::Tensor res_fwd;
  at::Tensor y_fwd;
  at::Tensor pre;
  at::Tensor u_x;
  at::Tensor w1_b2;
  at::Tensor d2_pre;
  at::Tensor db1_final;
  at::Tensor dw1_b2;
  at::Tensor dw2_b2;
  bool need_b1_final = false;
  bool lin2_final_done = false;
  bool lin1_final_done = false;
  bool late_d2_returned = false;
};

inline at::Tensor make_c_rev_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CRevTier1Slot>(std::make_shared<CRevTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CRevTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CRevTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CRevTier1Slot& get_c_rev_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CRevTier1Slot>*>(handle.data_ptr());
}

class CRevLin1B1Node : public torch::autograd::Function<CRevLin1B1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& d_pre_b1,
      const at::Tensor& w1,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    auto dx_b1 = e113_lt::lt_linear_bwd_dx(d_pre_b1, w1);
    ctx->save_for_backward({d_pre_b1, w1});
    ctx->saved_data["slot"] = slot_handle;
    return dx_b1;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    if (!u_x.defined()) return variable_list(3);
    e113_fused_tf32::record_current_stream_safe(u_x);
    const auto s = ctx->get_saved_variables();
    const auto& d_pre_b1 = s[0];
    const auto& w1 = s[1];
    e113_fused_tf32::record_current_stream_safe(d_pre_b1);
    e113_fused_tf32::record_current_stream_safe(w1);

    auto ux_c = prep_aligned16(u_x);
    auto& slot = get_c_rev_tier1_slot(ctx->saved_data["slot"].toTensor());
    at::Tensor dw1_b2_ret;
    if (ctx->needs_input_grad(1)) {
      at::Tensor dw1_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_pre_b1, ux_c, true, false, c_col_sum_fp32));
      if (!slot.lin1_final_done) {
        slot.dw1_b2 = dw1_b2;
      } else {
        dw1_b2_ret = dw1_b2;
      }
    }
    at::Tensor d_dpre_token;
    if (ctx->needs_input_grad(0)) {
      slot.u_x = ux_c.detach();
      slot.w1_b2 = w1.detach();
      d_dpre_token = d_pre_b1.detach().view_as(d_pre_b1);
    }
    return {d_dpre_token, dw1_b2_ret, at::Tensor()};
  }
};

class CRevLin2SiluB1Node : public torch::autograd::Function<CRevLin2SiluB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_b1,
      const at::Tensor& w2,
      const at::Tensor& pre_token,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    (void)pre_token;
    auto& slot = get_c_rev_tier1_slot(slot_handle);
    e113_fused_tf32::record_current_stream_safe(slot.pre);
    auto [d_pre_b1, d_hid_b1, unused_db] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
        dy_b1, w2, slot.pre, c10::nullopt, c10::nullopt, 0,
        /*write_dhidden=*/true, /*need_dbias=*/false);
    (void)unused_db;
    auto d_skip = dy_b1.view_as(dy_b1);
    ctx->save_for_backward({dy_b1, w2, d_hid_b1});
    ctx->saved_data["slot"] = slot_handle;
    return {d_pre_b1, d_skip};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_dpre_token = grads[0];
    const auto& u_skip = grads[1];
    if (!u_dpre_token.defined() && !u_skip.defined()) {
      return variable_list(4);
    }
    e113_fused_tf32::record_current_stream_safe(u_skip);
    const auto s = ctx->get_saved_variables();
    const auto& dy_b1 = s[0];
    const auto& w2 = s[1];
    const auto& d_hid_b1 = s[2];
    e113_fused_tf32::record_current_stream_safe(dy_b1);
    e113_fused_tf32::record_current_stream_safe(w2);
    e113_fused_tf32::record_current_stream_safe(d_hid_b1);

    auto& slot = get_c_rev_tier1_slot(ctx->saved_data["slot"].toTensor());
    if (!u_dpre_token.defined() || !slot.u_x.defined()) {
      return {ctx->needs_input_grad(0) ? u_skip : at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }
    at::Tensor u_x = slot.u_x;
    at::Tensor w1 = slot.w1_b2;
    slot.u_x = at::Tensor();
    slot.w1_b2 = at::Tensor();
    e113_fused_tf32::record_current_stream_safe(u_x);
    e113_fused_tf32::record_current_stream_safe(w1);
    e113_fused_tf32::record_current_stream_safe(slot.pre);

    auto [d2_pre, u_dhid] = e113_fused_tf32::silu_linear_b2_dispatch(
        u_x, w1, c10::nullopt, slot.pre, d_hid_b1);

    at::Tensor u_dy;
    if (ctx->needs_input_grad(0)) {
      c10::optional<at::Tensor> us_opt = u_skip.defined()
          ? c10::optional<at::Tensor>(prep_aligned16(u_skip))
          : c10::nullopt;
      u_dy = e113_lt::lt_linear_fwd(u_dhid, w2, c10::nullopt, us_opt);
    }
    at::Tensor dw2_b2_ret;
    if (ctx->needs_input_grad(1)) {
      at::Tensor dw2_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dhid, true, false, c_col_sum_fp32));
      if (!slot.lin2_final_done) {
        slot.dw2_b2 = dw2_b2;
      } else {
        dw2_b2_ret = dw2_b2;
      }
    }

    at::Tensor d2_pre_ret;
    if (ctx->needs_input_grad(2)) {
      if (!slot.lin2_final_done) {
        slot.d2_pre = d2_pre.detach();
      } else {
        slot.late_d2_returned = true;
        d2_pre_ret = d2_pre;
      }
    }
    return {u_dy, dw2_b2_ret, d2_pre_ret, at::Tensor()};
  }
};

class CRevLin1SiluFwdNode : public torch::autograd::Function<CRevLin1SiluFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x_c,
      const at::Tensor& w1,
      const at::Tensor& b1,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    auto& slot = get_c_rev_tier1_slot(slot_handle);
    auto [pre, hid_ephem] = e113_fused_tf32::rev_lin1_bias_silu_fwd(
        x_c, w1, b1, /*ephemeral_hidden=*/true);
    c10::optional<at::Tensor> res_opt = slot.res_fwd.defined()
        ? c10::optional<at::Tensor>(slot.res_fwd)
        : c10::nullopt;
    auto y = e113_lt::lt_linear_fwd(hid_ephem, slot.w2_fwd, slot.b2_fwd, res_opt);
    slot.w2_fwd = at::Tensor();
    slot.b2_fwd = at::Tensor();
    slot.res_fwd = at::Tensor();
    slot.y_fwd = y;
    slot.pre = pre.detach();
    slot.need_b1_final = ctx->needs_input_grad(2);
    auto pre_token = pre.view_as(pre);
    ctx->save_for_backward({x_c, w1});
    ctx->saved_data["slot"] = slot_handle;
    return pre_token;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_pre_in = grads[0];
    if (!d_pre_in.defined()) return variable_list(4);
    e113_fused_tf32::record_current_stream_safe(d_pre_in);
    const auto s = ctx->get_saved_variables();
    const auto& x_c = s[0];
    const auto& w1 = s[1];
    e113_fused_tf32::record_current_stream_safe(x_c);
    e113_fused_tf32::record_current_stream_safe(w1);

    auto slot_handle = ctx->saved_data["slot"].toTensor();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (in_b1) {
      at::Tensor dx_b1 = ctx->needs_input_grad(0)
          ? CRevLin1B1Node::apply(prep_aligned16(d_pre_in), w1, slot_handle)
          : at::Tensor();
      return {dx_b1, at::Tensor(), at::Tensor(), at::Tensor()};
    }

    auto& slot = get_c_rev_tier1_slot(slot_handle);
    slot.lin1_final_done = true;
    auto dp_total = prep_aligned16(d_pre_in);
    at::Tensor db1 = slot.db1_final;
    slot.db1_final = at::Tensor();
    slot.pre = at::Tensor();
    if (ctx->needs_input_grad(2) && (slot.late_d2_returned || !db1.defined())) {
      db1 = c_col_sum_fp32(dp_total);
    }
    at::Tensor dw1;
    if (ctx->needs_input_grad(1)) {
      if (slot.dw1_b2.defined()) e113_fused_tf32::record_current_stream_safe(slot.dw1_b2);
      dw1 = e113_lt::lt_linear_bwd_dw_accum(dp_total, x_c, slot.dw1_b2);
      slot.dw1_b2 = at::Tensor();
    }
    at::Tensor dx = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_bwd_dx(dp_total, w1)
        : at::Tensor();
    return {dx, dw1, ctx->needs_input_grad(2) ? db1 : at::Tensor(), at::Tensor()};
  }
};

class CRevLin2ResFwdNode : public torch::autograd::Function<CRevLin2ResFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& pre_token,
      const at::Tensor& w2,
      const at::Tensor& b2,
      const at::Tensor& residual_c,
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    (void)b2;
    (void)residual_c;
    auto& slot = get_c_rev_tier1_slot(slot_handle);
    at::Tensor y = slot.y_fwd;
    slot.y_fwd = at::Tensor();
    ctx->save_for_backward({pre_token, w2});
    ctx->saved_data["slot"] = slot_handle;
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(5);
    e113_fused_tf32::record_current_stream_safe(dy);
    const auto s = ctx->get_saved_variables();
    const auto& pre_token = s[0];
    const auto& w2 = s[1];
    e113_fused_tf32::record_current_stream_safe(w2);

    auto dy_c = prep_aligned16(dy);
    auto slot_handle = ctx->saved_data["slot"].toTensor();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_pre = ctx->needs_input_grad(0);
    const bool need_w2 = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b2 = !in_b1 && ctx->needs_input_grad(2);
    const bool need_skip = ctx->needs_input_grad(3);

    if (in_b1) {
      auto outs = CRevLin2SiluB1Node::apply(dy_c, w2, pre_token, slot_handle);
      return {
          need_pre ? outs[0] : at::Tensor(),
          at::Tensor(),
          at::Tensor(),
          need_skip ? outs[1] : at::Tensor(),
          at::Tensor()};
    }

    auto& slot = get_c_rev_tier1_slot(slot_handle);
    e113_fused_tf32::record_current_stream_safe(slot.pre);
    at::Tensor dw2;
    if (need_w2) {
      if (slot.dw2_b2.defined()) e113_fused_tf32::record_current_stream_safe(slot.dw2_b2);
      dw2 = e113_lt::lt_silu_bwd_dw(dy_c, slot.pre, slot.dw2_b2);
      slot.dw2_b2 = at::Tensor();
    }
    at::Tensor db2 = need_b2 ? c_col_sum_fp32(dy_c) : at::Tensor();
    c10::optional<at::Tensor> d2_opt = c10::nullopt;
    if (slot.d2_pre.defined()) {
      e113_fused_tf32::record_current_stream_safe(slot.d2_pre);
      d2_opt = slot.d2_pre;
      slot.d2_pre = at::Tensor();
    }
    slot.lin2_final_done = true;

    at::Tensor d_pre_total;
    if (need_pre || slot.need_b1_final) {
      auto [dp, unused_dh, db1] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
          dy_c, w2, slot.pre, d2_opt, c10::nullopt, 0,
          /*write_dhidden=*/false, slot.need_b1_final);
      (void)unused_dh;
      d_pre_total = dp;
      slot.db1_final = db1;
    }
    return {
        need_pre ? d_pre_total : at::Tensor(),
        dw2,
        db2,
        need_skip ? dy_c : at::Tensor(),
        at::Tensor()};
  }
};

at::Tensor c_reverse_mlp_residual_tier1_autograd(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    const at::Tensor& residual) {
  auto x_c = prep_aligned16(x);
  auto res_c = prep_aligned16(residual);
  auto slot_handle = make_c_rev_tier1_slot_handle();
  auto& slot = get_c_rev_tier1_slot(slot_handle);
  slot.w2_fwd = w2.detach();
  slot.b2_fwd = b2.detach();
  slot.res_fwd = res_c.detach();
  auto pre_token = CRevLin1SiluFwdNode::apply(x_c, w1, b1, slot_handle);
  return CRevLin2ResFwdNode::apply(pre_token, w2, b2, res_c, slot_handle);
}

// =============================================================================
// Stage 1 Tier-1 Pure-TF32 12-GEMM Zero-c_pack15 Grouped Geometry (15 Blocks)
// =============================================================================
struct CGeoGroupTier1Slot {
  int64_t rows = 0;
  at::Tensor p_init_all;
  at::Tensor dp_init_b1;
  at::Tensor dp_init_final;
  uint32_t b1_mask = 0;
  uint32_t final_mask = 0;

  void ensure_dp_b1(const at::TensorOptions& opts) {
    if (!dp_init_b1.defined()) {
      dp_init_b1 = at::empty({rows, 3840}, opts);
    }
  }

  void ensure_dp_final(const at::TensorOptions& opts) {
    if (!dp_init_final.defined()) {
      dp_init_final = at::empty({rows, 3840}, opts);
    }
  }
};

struct CGeoBlockTier1Slot {
  std::shared_ptr<CGeoGroupTier1Slot> group;
  int64_t block_idx = 0;
  at::Tensor w_sec_fwd;
  at::Tensor b_sec_fwd;
  at::Tensor out_fwd;
  at::Tensor pre;
  at::Tensor u_msg;
  at::Tensor w_msg_b2;
  at::Tensor d2_pre;
  at::Tensor dw_msg_b2;
  at::Tensor dw_sec_b2;
  at::Tensor dw_sec_fin;
  at::Tensor db_sec_fin;
  bool want_pslice_grad = false;
  bool b1_ran = false;
  bool b2_done = false;
  bool wmsg_b2_used_ds = false;
  bool sec_fin_pending_ds = false;
  bool sec_final_done = false;
  bool wmsg_final_done = false;
  bool b2_used_ds = false;
};

inline at::Tensor make_c_geo_group_tier1_slot_handle(const at::Tensor& p_init_detached) {
  auto sp = std::make_shared<CGeoGroupTier1Slot>();
  sp->rows = p_init_detached.size(0);
  sp->p_init_all = p_init_detached;
  auto* raw = new std::shared_ptr<CGeoGroupTier1Slot>(std::move(sp));
  return at::from_blob(
      raw,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CGeoGroupTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CGeoGroupTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline std::shared_ptr<CGeoGroupTier1Slot>& get_c_geo_group_tier1_slot_ptr(const at::Tensor& handle) {
  return *static_cast<std::shared_ptr<CGeoGroupTier1Slot>*>(handle.data_ptr());
}

inline at::Tensor make_c_geo_block_tier1_slot_handle(const at::Tensor& group_handle, int64_t block_idx) {
  auto sp = std::make_shared<CGeoBlockTier1Slot>();
  sp->group = get_c_geo_group_tier1_slot_ptr(group_handle);
  sp->block_idx = block_idx;
  auto* raw = new std::shared_ptr<CGeoBlockTier1Slot>(std::move(sp));
  return at::from_blob(
      raw,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CGeoBlockTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CGeoBlockTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CGeoBlockTier1Slot& get_c_geo_block_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CGeoBlockTier1Slot>*>(handle.data_ptr());
}

class CSplit15Tier1B1Node : public torch::autograd::Function<CSplit15Tier1B1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      at::TensorList dps,
      const at::Tensor& group_handle) {
    ctx->set_materialize_grads(false);
    auto& grp = *get_c_geo_group_tier1_slot_ptr(group_handle);
    if (grp.b1_mask == 0x7FFFu && grp.dp_init_b1.defined()) {
      at::Tensor out = grp.dp_init_b1;
      grp.dp_init_b1 = at::Tensor();
      grp.b1_mask = 0;
      e113_fused_tf32::record_current_stream_safe(out);
      return out;
    }
    grp.dp_init_b1 = at::Tensor();
    grp.b1_mask = 0;
    return c_pack15_w256(dps);
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_p_init_all = grads[0];
    variable_list out(16);
    if (!u_p_init_all.defined()) return out;
    e113_fused_tf32::record_current_stream_safe(u_p_init_all);
    for (int k = 0; k < 15; ++k) {
      if (ctx->needs_input_grad(k)) {
        out[k] = u_p_init_all.narrow(1, 256 * k, 256);
      }
    }
    return out;
  }
};

class CSplit15Tier1FwdNode : public torch::autograd::Function<CSplit15Tier1FwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& p_init_all,
      const at::Tensor& group_handle) {
    ctx->set_materialize_grads(false);
    ctx->saved_data["rows"] = p_init_all.size(0);
    ctx->saved_data["device"] = p_init_all.device();
    ctx->saved_data["group"] = group_handle;
    variable_list outs(16);
    for (int k = 0; k < 15; ++k) {
      outs[k] = p_init_all.narrow(1, 256 * k, 256);
    }
    outs[15] = group_handle;
    ctx->mark_non_differentiable({outs[15]});
    return outs;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!ctx->needs_input_grad(0)) return {at::Tensor(), at::Tensor()};
    bool any_defined = false;
    for (int k = 0; k < 15; ++k) {
      if (grads[k].defined()) {
        any_defined = true;
        break;
      }
    }
    if (!any_defined) return {at::Tensor(), at::Tensor()};

    auto group_handle = ctx->saved_data["group"].toTensor();
    auto& grp = *get_c_geo_group_tier1_slot_ptr(group_handle);
    if (!at::GradMode::is_enabled()) {
      if (grp.final_mask == 0x7FFFu && grp.dp_init_final.defined()) {
        at::Tensor out = grp.dp_init_final;
        grp.dp_init_final = at::Tensor();
        grp.final_mask = 0;
        e113_fused_tf32::record_current_stream_safe(out);
        return {out, at::Tensor()};
      }
      grp.dp_init_final = at::Tensor();
      grp.final_mask = 0;
      const int64_t rows = ctx->saved_data["rows"].toInt();
      const auto dev = ctx->saved_data["device"].toDevice();
      const auto opts = at::TensorOptions().dtype(at::kFloat).device(dev);
      std::vector<at::Tensor> dps_c(15);
      for (int k = 0; k < 15; ++k) {
        dps_c[k] = grads[k].defined() ? prep_aligned16(grads[k]) : at::zeros({rows, 256}, opts);
      }
      return {c_pack15_w256(dps_c), at::Tensor()};
    }

    const int64_t rows = ctx->saved_data["rows"].toInt();
    const auto dev = ctx->saved_data["device"].toDevice();
    const auto opts = at::TensorOptions().dtype(at::kFloat).device(dev);
    std::vector<at::Tensor> dps_c(15);
    for (int k = 0; k < 15; ++k) {
      dps_c[k] = grads[k].defined() ? grads[k] : at::zeros({rows, 256}, opts);
      if (grp.b1_mask != 0x7FFFu && grads[k].defined()) {
        dps_c[k] = prep_aligned16(dps_c[k]);
      }
    }
    return {CSplit15Tier1B1Node::apply(at::TensorList(dps_c), group_handle), at::Tensor()};
  }
};

std::vector<at::Tensor> c_split15_tier1_autograd(const at::Tensor& p_init_all) {
  auto group_handle = make_c_geo_group_tier1_slot_handle(p_init_all.detach());
  return CSplit15Tier1FwdNode::apply(p_init_all, group_handle);
}

class CGeoWmsgB1Node : public torch::autograd::Function<CGeoWmsgB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dp_b1,
      const at::Tensor& w_msg,
      const at::Tensor& block_handle) {
    ctx->set_materialize_grads(false);
    auto d_msg_b1 = e113_lt::lt_linear_bwd_dx(dp_b1, w_msg);
    ctx->save_for_backward({dp_b1, w_msg});
    ctx->saved_data["block"] = block_handle;
    return d_msg_b1;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_msg = grads[0];
    if (!u_msg.defined()) return variable_list(3);
    e113_fused_tf32::record_current_stream_safe(u_msg);
    const auto s = ctx->get_saved_variables();
    const auto& dp_b1 = s[0];
    const auto& w_msg = s[1];
    e113_fused_tf32::record_current_stream_safe(dp_b1);
    e113_fused_tf32::record_current_stream_safe(w_msg);

    auto um_c = prep_aligned16(u_msg);
    auto& blk = get_c_geo_block_tier1_slot(ctx->saved_data["block"].toTensor());
    at::Tensor dw_msg_b2_ret;
    if (ctx->needs_input_grad(1)) {
      const int dev = dp_b1.get_device();
      if (!blk.wmsg_final_done && ctx->needs_input_grad(0)) {
        auto main_stream = at::cuda::getCurrentCUDAStream(dev);
        auto& ds = get_c_dw_stream_state(dev);
        C10_CUDA_CHECK(cudaEventRecord(ds.ev_b, main_stream.stream()));
        {
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_b, 0));
          e113_fused_tf32::record_stream_safe(dp_b1, ds.node_stream);
          e113_fused_tf32::record_stream_safe(um_c, ds.node_stream);
          blk.dw_msg_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_b1, um_c, true, false, c_col_sum_fp32));
        }
        blk.wmsg_b2_used_ds = true;
      } else {
        at::Tensor dw_msg_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_b1, um_c, true, false, c_col_sum_fp32));
        if (!blk.wmsg_final_done) {
          blk.dw_msg_b2 = dw_msg_b2;
        } else {
          dw_msg_b2_ret = dw_msg_b2;
        }
      }
    }
    at::Tensor u_dp_token;
    if (ctx->needs_input_grad(0)) {
      blk.u_msg = um_c.detach();
      blk.w_msg_b2 = w_msg.detach();
      u_dp_token = dp_b1.detach().view_as(dp_b1);
    }
    return {u_dp_token, dw_msg_b2_ret, at::Tensor()};
  }
};

class CGeoSecSiluB1Node : public torch::autograd::Function<CGeoSecSiluB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_b1,
      const at::Tensor& w_sec,
      const at::Tensor& pre_token,
      const at::Tensor& pslice_token,
      const at::Tensor& block_handle) {
    ctx->set_materialize_grads(false);
    (void)pre_token;
    (void)pslice_token;
    auto& blk = get_c_geo_block_tier1_slot(block_handle);
    auto& grp = *blk.group;
    grp.ensure_dp_b1(dy_b1.options());
    e113_fused_tf32::record_current_stream_safe(blk.pre);
    e113_fused_tf32::record_current_stream_safe(grp.dp_init_b1);

    auto [dp_b1, d_hid_b1, unused_db] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
        dy_b1, w_sec, blk.pre, c10::nullopt, grp.dp_init_b1, blk.block_idx,
        /*write_dhidden=*/true, /*need_dbias=*/false);
    (void)unused_db;
    grp.b1_mask |= (1u << static_cast<uint32_t>(blk.block_idx));

    auto dp_pslice = dp_b1.view_as(dp_b1);
    ctx->save_for_backward({dy_b1, w_sec, d_hid_b1});
    ctx->saved_data["block"] = block_handle;
    return {dp_b1, dp_pslice};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_dp_token = grads[0];
    const auto& u_p_slice = grads[1];
    auto& blk = get_c_geo_block_tier1_slot(ctx->saved_data["block"].toTensor());
    blk.b2_done = true;
    if (!u_dp_token.defined() && !u_p_slice.defined()) {
      return variable_list(5);
    }
    e113_fused_tf32::record_current_stream_safe(u_p_slice);
    const auto s = ctx->get_saved_variables();
    const auto& dy_b1 = s[0];
    const auto& w_sec = s[1];
    const auto& d_hid_b1 = s[2];
    e113_fused_tf32::record_current_stream_safe(dy_b1);
    e113_fused_tf32::record_current_stream_safe(w_sec);
    e113_fused_tf32::record_current_stream_safe(d_hid_b1);

    auto& grp = *blk.group;
    e113_fused_tf32::record_current_stream_safe(blk.pre);

    at::Tensor d2_pre, u_dhid;
    if (u_dp_token.defined() && blk.u_msg.defined()) {
      at::Tensor u_msg = blk.u_msg;
      at::Tensor w_msg = blk.w_msg_b2;
      blk.u_msg = at::Tensor();
      blk.w_msg_b2 = at::Tensor();
      e113_fused_tf32::record_current_stream_safe(u_msg);
      e113_fused_tf32::record_current_stream_safe(w_msg);
      c10::optional<at::Tensor> ups_opt = u_p_slice.defined()
          ? c10::optional<at::Tensor>(u_p_slice)
          : c10::nullopt;
      std::tie(d2_pre, u_dhid) = e113_fused_tf32::silu_linear_b2_dispatch(
          u_msg, w_msg, ups_opt, blk.pre, d_hid_b1);
    } else if (u_p_slice.defined()) {
      std::tie(d2_pre, u_dhid) = c_silu_second_local(
          blk.pre, d_hid_b1, prep_aligned16(u_p_slice), true, true);
    } else {
      return variable_list(5);
    }

    const bool need_dy = ctx->needs_input_grad(0);
    const bool need_wsec = ctx->needs_input_grad(1);
    at::Tensor dw_sec_b2;
    bool used_ds = false;
    const int dev = dy_b1.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);
    if (need_wsec && need_dy) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      e113_fused_tf32::record_stream_safe(dy_b1, ds.node_stream);
      e113_fused_tf32::record_stream_safe(u_dhid, ds.node_stream);
      dw_sec_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dhid, true, false, c_col_sum_fp32));
      used_ds = true;
    }
    at::Tensor u_dy = need_dy
        ? e113_lt::lt_linear_fwd(u_dhid, w_sec)
        : at::Tensor();
    if (need_wsec && !used_ds) {
      dw_sec_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dhid, true, false, c_col_sum_fp32));
    }

    const bool need_pre_d2 = ctx->needs_input_grad(2);
    const bool need_pslice_d2 = ctx->needs_input_grad(3);
    at::Tensor d2_pre_ret, d2_pslice_ret;
    if (need_pre_d2 || need_pslice_d2) {
      if (!blk.sec_final_done) {
        blk.d2_pre = d2_pre.detach();
      } else {
        const uint32_t bit = (1u << static_cast<uint32_t>(blk.block_idx));
        if ((grp.final_mask & bit) != 0u && grp.dp_init_final.defined()) {
          e113_fused_tf32::record_current_stream_safe(grp.dp_init_final);
          grp.dp_init_final.narrow(1, 256 * blk.block_idx, 256).add_(d2_pre);
        } else {
          if (need_pre_d2) d2_pre_ret = d2_pre;
          if (need_pslice_d2) d2_pslice_ret = d2_pre;
        }
      }
    }
    at::Tensor dw_sec_b2_ret;
    if (!blk.sec_final_done) {
      if (need_wsec) {
        blk.dw_sec_b2 = dw_sec_b2;
        blk.b2_used_ds = used_ds;
      }
    } else {
      if (used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        if (dw_sec_b2.defined()) e113_fused_tf32::record_current_stream_safe(dw_sec_b2);
      }
      if (need_wsec) {
        dw_sec_b2_ret = dw_sec_b2;
      }
    }
    return {u_dy, dw_sec_b2_ret, d2_pre_ret, d2_pslice_ret, at::Tensor()};
  }
};

class CGeoWmsgSiluFwdNode : public torch::autograd::Function<CGeoWmsgSiluFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& p_slice,
      const at::Tensor& messages_c,
      const at::Tensor& w_msg,
      const at::Tensor& w_sec,
      const at::Tensor& b_sec,
      const at::Tensor& block_handle) {
    ctx->set_materialize_grads(false);
    (void)w_sec;
    (void)b_sec;
    auto& blk = get_c_geo_block_tier1_slot(block_handle);
    blk.want_pslice_grad = p_slice.requires_grad();
    auto& grp = *blk.group;
    auto [preact, hid_ephem] = e113_fused_tf32::geo_wmsg_add_silu_fwd(
        messages_c, w_msg, grp.p_init_all, blk.block_idx, /*ephemeral_hidden=*/true);
    auto out = e113_lt::lt_linear_fwd(hid_ephem, blk.w_sec_fwd, blk.b_sec_fwd);
    blk.w_sec_fwd = at::Tensor();
    blk.b_sec_fwd = at::Tensor();
    blk.out_fwd = out;
    if (blk.block_idx == 14) {
      grp.p_init_all = at::Tensor();
    }
    blk.pre = preact.detach();
    auto pre_token = preact.view_as(preact);
    auto pslice_token = preact.view_as(preact);
    ctx->save_for_backward({messages_c, w_msg});
    ctx->saved_data["block"] = block_handle;
    return {pre_token, pslice_token};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dp_wmsg_in = grads[0];
    const auto& dp_pslice_in = grads[1];
    auto block_handle = ctx->saved_data["block"].toTensor();
    auto& blk = get_c_geo_block_tier1_slot(block_handle);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (!dp_wmsg_in.defined() && !dp_pslice_in.defined()) {
      if (!in_b1) {
        blk.wmsg_final_done = true;
        blk.pre = at::Tensor();
        at::Tensor dw_msg_ret = blk.dw_msg_b2; blk.dw_msg_b2 = at::Tensor();
        at::Tensor dw_sec_ret = blk.dw_sec_fin; blk.dw_sec_fin = at::Tensor();
        at::Tensor db_sec_ret = blk.db_sec_fin; blk.db_sec_fin = at::Tensor();
        if (blk.sec_fin_pending_ds || blk.wmsg_b2_used_ds) {
          const auto s0 = ctx->get_saved_variables()[0];
          const int dev0 = s0.get_device();
          auto main_s = at::cuda::getCurrentCUDAStream(dev0);
          auto& ds0 = get_c_dw_stream_state(dev0);
          C10_CUDA_CHECK(cudaEventRecord(ds0.join_ev, ds0.node_stream.stream()));
          C10_CUDA_CHECK(cudaStreamWaitEvent(main_s.stream(), ds0.join_ev, 0));
          e113_fused_tf32::record_stream_safe(dw_msg_ret, main_s);
          e113_fused_tf32::record_stream_safe(dw_sec_ret, main_s);
          e113_fused_tf32::record_stream_safe(db_sec_ret, main_s);
          blk.sec_fin_pending_ds = false;
          blk.wmsg_b2_used_ds = false;
        }
        return {
            at::Tensor(),
            at::Tensor(),
            ctx->needs_input_grad(2) ? dw_msg_ret : at::Tensor(),
            ctx->needs_input_grad(3) ? dw_sec_ret : at::Tensor(),
            ctx->needs_input_grad(4) ? db_sec_ret : at::Tensor(),
            at::Tensor()};
      }
      return variable_list(6);
    }
    e113_fused_tf32::record_current_stream_safe(dp_wmsg_in);
    e113_fused_tf32::record_current_stream_safe(dp_pslice_in);
    const auto s = ctx->get_saved_variables();
    const auto& messages_c = s[0];
    const auto& w_msg = s[1];
    e113_fused_tf32::record_current_stream_safe(messages_c);
    e113_fused_tf32::record_current_stream_safe(w_msg);

    auto prep_strided_or_contig = [](const at::Tensor& t) -> at::Tensor {
      if (t.dim() == 2 && t.stride(1) == 1 && (t.stride(0) & 3) == 0 && aligned16(t)) {
        return t;
      }
      return prep_aligned16(t);
    };

    if (in_b1) {
      at::Tensor d_msg_b1 = (ctx->needs_input_grad(1) && dp_wmsg_in.defined())
          ? CGeoWmsgB1Node::apply(prep_strided_or_contig(dp_wmsg_in), w_msg, block_handle)
          : at::Tensor();
      at::Tensor d_pslice = (ctx->needs_input_grad(0) && blk.want_pslice_grad) ? dp_pslice_in : at::Tensor();
      return {d_pslice, d_msg_b1, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    blk.wmsg_final_done = true;
    blk.pre = at::Tensor();
    at::Tensor dp_src = dp_wmsg_in.defined() ? dp_wmsg_in : dp_pslice_in;
    auto dp_total = prep_strided_or_contig(dp_src);
    const bool need_msg = ctx->needs_input_grad(1);
    const bool need_wmsg = ctx->needs_input_grad(2);

    at::Tensor dw_sec_ret = blk.dw_sec_fin;
    blk.dw_sec_fin = at::Tensor();
    at::Tensor db_sec_ret = blk.db_sec_fin;
    blk.db_sec_fin = at::Tensor();
    bool need_join_ds = blk.sec_fin_pending_ds || blk.wmsg_b2_used_ds;
    blk.sec_fin_pending_ds = false;
    blk.wmsg_b2_used_ds = false;

    const int dev = dp_total.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);

    at::Tensor dw_msg, d_msg;
    if (need_wmsg && (need_msg || need_join_ds)) {
      at::Tensor dw_msg_b2_ref = blk.dw_msg_b2;
      blk.dw_msg_b2 = at::Tensor();
      C10_CUDA_CHECK(cudaEventRecord(ds.ev_a, main_stream.stream()));
      {
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_a, 0));
        e113_fused_tf32::record_stream_safe(dp_total, ds.node_stream);
        e113_fused_tf32::record_stream_safe(messages_c, ds.node_stream);
        e113_fused_tf32::record_stream_safe(dw_msg_b2_ref, ds.node_stream);
        dw_msg = e113_lt::lt_linear_bwd_dw_accum(dp_total, messages_c, dw_msg_b2_ref);
      }
      need_join_ds = true;
      if (need_msg) {
        d_msg = e113_lt::lt_linear_bwd_dx(dp_total, w_msg);
      }
    } else {
      if (need_join_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        e113_fused_tf32::record_current_stream_safe(dw_sec_ret);
        e113_fused_tf32::record_current_stream_safe(db_sec_ret);
        need_join_ds = false;
      }
      if (need_wmsg) {
        if (blk.dw_msg_b2.defined()) e113_fused_tf32::record_current_stream_safe(blk.dw_msg_b2);
        dw_msg = e113_lt::lt_linear_bwd_dw_accum(dp_total, messages_c, blk.dw_msg_b2);
        blk.dw_msg_b2 = at::Tensor();
      }
      if (need_msg) {
        d_msg = e113_lt::lt_linear_bwd_dx(dp_total, w_msg);
      }
    }
    if (need_join_ds) {
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_current_stream_safe(dw_msg);
      e113_fused_tf32::record_current_stream_safe(dw_sec_ret);
      e113_fused_tf32::record_current_stream_safe(db_sec_ret);
    }
    return {
        (ctx->needs_input_grad(0) && blk.want_pslice_grad) ? dp_total : at::Tensor(),
        d_msg,
        dw_msg,
        ctx->needs_input_grad(3) ? dw_sec_ret : at::Tensor(),
        ctx->needs_input_grad(4) ? db_sec_ret : at::Tensor(),
        at::Tensor()};
  }
};

class CGeoSecFwdNode : public torch::autograd::Function<CGeoSecFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& pre_token,
      const at::Tensor& pslice_token,
      const at::Tensor& w_sec,
      const at::Tensor& b_sec,
      const at::Tensor& block_handle) {
    ctx->set_materialize_grads(false);
    (void)b_sec;
    auto& blk = get_c_geo_block_tier1_slot(block_handle);
    at::Tensor out = blk.out_fwd;
    blk.out_fwd = at::Tensor();
    ctx->save_for_backward({pre_token, pslice_token, w_sec});
    ctx->saved_data["block"] = block_handle;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    auto block_handle = ctx->saved_data["block"].toTensor();
    auto& blk = get_c_geo_block_tier1_slot(block_handle);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (!dy.defined()) {
      if (!in_b1) {
        blk.sec_final_done = true;
        at::Tensor dw_sec_b2_ref = blk.dw_sec_b2;
        blk.dw_sec_b2 = at::Tensor();
        at::Tensor d2_ref = blk.d2_pre;
        blk.d2_pre = at::Tensor();
        if (blk.b2_used_ds) {
          const auto w0 = ctx->get_saved_variables()[2];
          const int dev0 = w0.get_device();
          auto main_s = at::cuda::getCurrentCUDAStream(dev0);
          auto& ds0 = get_c_dw_stream_state(dev0);
          C10_CUDA_CHECK(cudaEventRecord(ds0.join_ev, ds0.node_stream.stream()));
          C10_CUDA_CHECK(cudaStreamWaitEvent(main_s.stream(), ds0.join_ev, 0));
          e113_fused_tf32::record_stream_safe(dw_sec_b2_ref, main_s);
          blk.b2_used_ds = false;
        }
        return {
            (ctx->needs_input_grad(0) && d2_ref.defined()) ? d2_ref : at::Tensor(),
            (ctx->needs_input_grad(1) && d2_ref.defined()) ? d2_ref : at::Tensor(),
            ctx->needs_input_grad(2) ? dw_sec_b2_ref : at::Tensor(),
            at::Tensor(),
            at::Tensor()};
      }
      return variable_list(5);
    }
    e113_fused_tf32::record_current_stream_safe(dy);
    const auto s = ctx->get_saved_variables();
    const auto& pre_token = s[0];
    const auto& pslice_token = s[1];
    const auto& w_sec = s[2];
    e113_fused_tf32::record_current_stream_safe(w_sec);

    auto dy_c = prep_aligned16(dy);
    const bool need_pre = ctx->needs_input_grad(0);
    const bool need_pslice = ctx->needs_input_grad(1);
    const bool need_w = !in_b1 && ctx->needs_input_grad(2);
    const bool need_b = !in_b1 && ctx->needs_input_grad(3);

    if (in_b1) {
      blk.b1_ran = true;
      auto outs = CGeoSecSiluB1Node::apply(dy_c, w_sec, pre_token, pslice_token, block_handle);
      return {
          need_pre ? outs[0] : at::Tensor(),
          need_pslice ? outs[1] : at::Tensor(),
          at::Tensor(),
          at::Tensor(),
          at::Tensor()};
    }

    auto& grp = *blk.group;
    at::Tensor pre_ref = blk.pre;
    e113_fused_tf32::record_current_stream_safe(pre_ref);
    at::Tensor dw_sec_b2_ref = blk.dw_sec_b2;
    blk.dw_sec_b2 = at::Tensor();
    const bool b2_used_ds = blk.b2_used_ds;
    blk.b2_used_ds = false;

    c10::optional<at::Tensor> d2_opt = c10::nullopt;
    if (blk.d2_pre.defined()) {
      e113_fused_tf32::record_current_stream_safe(blk.d2_pre);
      d2_opt = blk.d2_pre;
      blk.d2_pre = at::Tensor();
    }
    blk.sec_final_done = true;

    const int dev = dy_c.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);
    const bool scatter_pslice = need_pslice && blk.want_pslice_grad;
    const bool ready_for_wmsg = need_pre && (blk.b2_done || !blk.b1_ran);

    bool used_ds = false;
    at::Tensor dw_sec, db_sec, dp_total;
    if (need_pre || need_pslice) {
      c10::optional<at::Tensor> scat_opt = c10::nullopt;
      if (scatter_pslice) {
        grp.ensure_dp_final(dy_c.options());
        e113_fused_tf32::record_current_stream_safe(grp.dp_init_final);
        scat_opt = grp.dp_init_final;
      }
      auto [dp, hid_ephem, unused_db] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
          dy_c, w_sec, pre_ref, d2_opt, scat_opt, blk.block_idx,
          /*write_dhidden=*/false, /*need_dbias=*/false,
          /*write_hidden_act=*/need_w);
      (void)unused_db;
      dp_total = dp;
      if (scatter_pslice) {
        grp.final_mask |= (1u << static_cast<uint32_t>(blk.block_idx));
      }
      if (ready_for_wmsg) {
        if (need_b || need_w) {
          C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
          e113_fused_tf32::record_stream_safe(dy_c, ds.node_stream);
          if (need_b) {
            blk.db_sec_fin = c_col_sum_fp32(dy_c);
          }
          if (need_w) {
            e113_fused_tf32::record_stream_safe(hid_ephem, ds.node_stream);
            e113_fused_tf32::record_stream_safe(dw_sec_b2_ref, ds.node_stream);
            blk.dw_sec_fin = e113_lt::lt_linear_bwd_dw_accum(dy_c, hid_ephem, dw_sec_b2_ref);
          }
          blk.sec_fin_pending_ds = true;
        } else if (b2_used_ds) {
          blk.sec_fin_pending_ds = true;
        }
        return {
            need_pre ? dp_total : at::Tensor(),
            need_pslice ? dp_total : at::Tensor(),
            at::Tensor(),
            at::Tensor(),
            at::Tensor()};
      }
      if (b2_used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        if (dw_sec_b2_ref.defined()) e113_fused_tf32::record_current_stream_safe(dw_sec_b2_ref);
      }
      if (need_b) db_sec = c_col_sum_fp32(dy_c);
      if (need_w) dw_sec = e113_lt::lt_linear_bwd_dw_accum(dy_c, hid_ephem, dw_sec_b2_ref);
    } else {
      if (b2_used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        if (dw_sec_b2_ref.defined()) e113_fused_tf32::record_current_stream_safe(dw_sec_b2_ref);
      }
      if (need_w) dw_sec = e113_lt::lt_silu_bwd_dw(dy_c, pre_ref, dw_sec_b2_ref);
      if (need_b) db_sec = c_col_sum_fp32(dy_c);
    }
    if (used_ds) {
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_current_stream_safe(db_sec);
    }
    return {
        need_pre ? dp_total : at::Tensor(),
        need_pslice ? dp_total : at::Tensor(),
        dw_sec,
        db_sec,
        at::Tensor()};
  }
};

at::Tensor c_geo_block_tier1_autograd(
    const at::Tensor& p_slice,
    const at::Tensor& messages,
    const at::Tensor& w_msg,
    const at::Tensor& w_sec,
    const at::Tensor& b_sec,
    const at::Tensor& group_handle,
    int64_t block_idx) {
  auto msg_c = prep_aligned16(messages);
  auto block_handle = make_c_geo_block_tier1_slot_handle(group_handle, block_idx);
  auto& blk = get_c_geo_block_tier1_slot(block_handle);
  blk.w_sec_fwd = w_sec.detach();
  blk.b_sec_fwd = b_sec.detach();
  auto w1_outs = CGeoWmsgSiluFwdNode::apply(p_slice, msg_c, w_msg, w_sec, b_sec, block_handle);
  return CGeoSecFwdNode::apply(w1_outs[0], w1_outs[1], w_sec, b_sec, block_handle);
}

class CLinearSplitEdgeResidualB1Node : public torch::autograd::Function<CLinearSplitEdgeResidualB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& d_nd_c,
      const at::Tensor& d_e_c,
      const at::Tensor& w_out,
      int64_t mk2) {
    ctx->set_materialize_grads(false);
    auto d_edges = d_e_c.view_as(d_e_c);
    if (mk2 == 2) {
      const int dev = w_out.get_device();
      const void* anchor = w_out.const_data_ptr<float>();
      auto w_ref = e113_lt::get_cached_fp16_weight(w_out);
      const float* d_alpha = nullptr;
      auto [d_out_fp16, unused_db] = c_join_rows_colsum_pack_delayed_fp16_w256(
          d_nd_c, d_e_c, /*need_db=*/false, anchor, kRoleCLin_B1_Dy, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto d_context = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, d_out_fp16.ref(), w_ref, c10::nullopt, d_alpha);
      ctx->save_for_backward({d_out_fp16.data, d_out_fp16.inv_s, w_out});
      ctx->saved_data["mk2"] = mk2;
      ctx->saved_data["n_nodes"] = d_nd_c.size(0);
      ctx->saved_data["n_edges"] = d_e_c.size(0);
      return {d_context, d_edges};
    }
    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      auto [d_context, unused_dout, unused_db] = e113_fused_tf32::attn_out_join_dx_bwd(
          d_nd_c, d_e_c, w_out, /*write_dout_ephem=*/false, /*need_db_out=*/false, /*persist_dout=*/false);
      (void)unused_dout;
      (void)unused_db;
      ctx->save_for_backward({d_nd_c, d_e_c, w_out});
      ctx->saved_data["mk2"] = mk2;
      ctx->saved_data["n_nodes"] = d_nd_c.size(0);
      ctx->saved_data["n_edges"] = d_e_c.size(0);
      return {d_context, d_edges};
    }
    auto d_out = c_join_rows_w256(d_nd_c, d_e_c);
    auto d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
    ctx->save_for_backward({d_out, at::Tensor(), w_out});
    ctx->saved_data["mk2"] = mk2;
    ctx->saved_data["n_nodes"] = d_nd_c.size(0);
    ctx->saved_data["n_edges"] = d_e_c.size(0);
    return {d_context, d_edges};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_context = grads[0];
    const auto& u_edges = grads[1];
    if (!u_context.defined() && !u_edges.defined()) {
      return variable_list(4);
    }
    const auto s = ctx->get_saved_variables();
    const auto& d_out_s = s[0];
    const auto& d_out_inv_s = s[1];
    const auto& w_out = s[2];
    const int64_t mk2 = ctx->saved_data["mk2"].toInt();
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const bool n0 = ctx->needs_input_grad(0);
    const bool n1 = ctx->needs_input_grad(1);
    const bool n2 = ctx->needs_input_grad(2);

    if (u_context.defined()) {
      auto uc_c = prep_aligned16(u_context);
      if (mk2 == 2) {
        const int dev = uc_c.get_device();
        const void* anchor = w_out.const_data_ptr<float>();
        auto w_ref = e113_lt::get_cached_fp16_weight(w_out);
        e113_lt::ScaledFp16Ref dout_ref{
            d_out_s.const_data_ptr(), d_out_s.size(0), d_out_s.size(1), d_out_s.stride(0), d_out_inv_s.const_data_ptr<float>()};
        const float* d_alpha_fwd = nullptr;
        const float* d_alpha_dw = nullptr;
        auto [uc_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
            uc_c, false, anchor, kRoleCLin_B2_Ux, w_ref.d_inv_s, &d_alpha_fwd, dout_ref.d_inv_s, &d_alpha_dw);
        (void)unused_db;
        at::Tensor d_d_nd, d_d_e;
        if (n0 || n1) {
          auto g_dout = e113_lt::lt_fp16_gemm_fwd_fp32(dev, uc_fp16.ref(), w_ref, c10::nullopt, c10::nullopt, d_alpha_fwd);
          if (u_edges.defined() && n1) {
            g_dout.narrow(0, n_nodes, n_edges).add_(u_edges);
          }
          if (n0) d_d_nd = g_dout.narrow(0, 0, n_nodes);
          if (n1) d_d_e = g_dout.narrow(0, n_nodes, n_edges);
        }
        at::Tensor d_w = n2
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dout_ref, uc_fp16.ref(), d_alpha_dw)
            : at::Tensor();
        return {d_d_nd, d_d_e, d_w, at::Tensor()};
      }
      at::Tensor d_d_nd, d_d_e;
      if (n0 || n1) {
        if (mk2 == 1 && e113_lt::tf32_enabled()) {
          c10::optional<at::Tensor> ue_opt = (u_edges.defined() && n1)
              ? c10::optional<at::Tensor>(prep_aligned16(u_edges))
              : c10::nullopt;
          std::tie(d_d_nd, d_d_e) = e113_fused_tf32::attn_out_split_edge_res_fwd_opt(
              uc_c, w_out, c10::nullopt, ue_opt, n_nodes, n0, n1);
        } else {
          auto g_dout = e113_lt::lt_linear_fwd(uc_c, w_out);
          if (u_edges.defined() && n1) {
            g_dout.narrow(0, n_nodes, n_edges).add_(u_edges);
          }
          if (n0) d_d_nd = g_dout.narrow(0, 0, n_nodes);
          if (n1) d_d_e = g_dout.narrow(0, n_nodes, n_edges);
        }
      }
      at::Tensor d_w;
      if (n2) {
        if (mk2 == 1 && e113_lt::tf32_enabled()) {
          auto dout_ephem = e113_fused_tf32::join_rows_w256_ephemeral(d_out_s, d_out_inv_s);
          d_w = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dout_ephem, uc_c, true, false, c_col_sum_fp32));
        } else {
          d_w = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out_s, uc_c, true, false, c_col_sum_fp32));
        }
      }
      return {d_d_nd, d_d_e, d_w, at::Tensor()};
    }
    return {at::Tensor(), n1 ? u_edges : at::Tensor(), at::Tensor(), at::Tensor()};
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
    auto context_c = prep_aligned16(context);
    auto edges_c = prep_aligned16(edges);
    const int raw_mk2 = active_c_mk2_mode();
    const int mk2 = (raw_mk2 == 2 && !c_can_use_scaled_fp16(context_c, w_out)) ? 1 : raw_mk2;
    if (mk2 == 2) {
      const int dev = context_c.get_device();
      const void* anchor = w_out.const_data_ptr<float>();
      auto w_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto slot_raw = e113_lt::get_delayed_slot(dev, anchor, kRoleCLin_F_Raw);
      const float* d_alpha = nullptr;
      auto [ctx_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          context_c, false, anchor, kRoleCLin_F_X,
          w_ref.d_inv_s, &d_alpha, nullptr, nullptr, slot_raw.scale_if_warm());
      (void)unused_db;
      context_c = at::Tensor();
      auto raw_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, ctx_fp16.ref(), w_ref, anchor, kRoleCLin_F_Raw, d_alpha);

      const int64_t n_edges = edges_c.size(0);
      const int64_t total = n_nodes + n_edges;
      auto nd = at::empty({n_nodes, 256}, edges_c.options());
      auto edges_next = at::empty_like(edges_c);
      if (total > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total + 15) / 16)));
        c_bias_split_edge_residual_fp16raw_w256_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(raw_fp16.data.const_data_ptr()),
            slot_raw.d_slot,
            reinterpret_cast<const float4*>(b_out.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
            reinterpret_cast<float4*>(nd.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(edges_next.mutable_data_ptr<float>()),
            static_cast<int>(n_nodes),
            static_cast<int>(total));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      ctx->save_for_backward({ctx_fp16.data, ctx_fp16.inv_s, w_out});
      ctx->saved_data["mk2"] = mk2;
      ctx->saved_data["n_nodes"] = n_nodes;
      ctx->saved_data["n_edges"] = n_edges;
      return {nd, edges_next};
    }
    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      auto [nd, edges_next] = e113_fused_tf32::attn_out_split_edge_res_fwd(
          context_c, w_out, b_out, edges_c, n_nodes);
      ctx->save_for_backward({context_c, at::Tensor(), w_out});
      ctx->saved_data["mk2"] = mk2;
      ctx->saved_data["n_nodes"] = n_nodes;
      ctx->saved_data["n_edges"] = edges_c.size(0);
      return {nd, edges_next};
    }
    auto raw_out = e113_lt::lt_linear_fwd(context_c, w_out);
    auto [nd, edges_next] = c_bias_split_edge_residual_w256(raw_out, b_out, edges_c, n_nodes);
    ctx->save_for_backward({context_c, at::Tensor(), w_out});
    ctx->saved_data["mk2"] = mk2;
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
    const auto& context_s = s[0];
    const auto& context_inv_s = s[1];
    const auto& w_out = s[2];
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();

    auto d_nd_c = d_nd.defined() ? prep_aligned16(d_nd) : at::zeros({n_nodes, 256}, w_out.options());
    auto d_e_c = d_edges_next.defined() ? prep_aligned16(d_edges_next) : at::zeros({n_edges, 256}, w_out.options());

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_c = ctx->needs_input_grad(0);
    const bool need_w = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b = !in_b1 && ctx->needs_input_grad(2);
    const bool need_e = ctx->needs_input_grad(3);

    if (mk2 == 2) {
      if (!at::GradMode::is_enabled()) {
        const int dev = w_out.get_device();
        const void* anchor = w_out.const_data_ptr<float>();
        auto w_ref = e113_lt::get_cached_fp16_weight(w_out);
        e113_lt::ScaledFp16Ref ctx_ref{
            context_s.const_data_ptr(), context_s.size(0), context_s.size(1), context_s.stride(0), context_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dx = nullptr;
        const float* d_alpha_dw = nullptr;
        auto [dout_fp16, db] = c_join_rows_colsum_pack_delayed_fp16_w256(
            d_nd_c, d_e_c, need_b, anchor, kRoleCLin_Fin_Dy, w_ref.d_inv_s, &d_alpha_dx, ctx_ref.d_inv_s, &d_alpha_dw);
        at::Tensor dc = need_c
            ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dout_fp16.ref(), w_ref, c10::nullopt, d_alpha_dx)
            : at::Tensor();
        at::Tensor dw = need_w
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dout_fp16.ref(), ctx_ref, d_alpha_dw)
            : at::Tensor();
        return {dc, dw, db, need_e ? d_e_c : at::Tensor(), at::Tensor()};
      }
      at::Tensor d_context, de, dw, db;
      if (need_c || need_e) {
        auto outs = CLinearSplitEdgeResidualB1Node::apply(d_nd_c, d_e_c, w_out, 2);
        if (need_c) d_context = outs[0];
        if (need_e) de = outs[1];
      }
      if (need_w || need_b) {
        const int dev = w_out.get_device();
        const void* anchor = w_out.const_data_ptr<float>();
        e113_lt::ScaledFp16Ref ctx_ref{
            context_s.const_data_ptr(), context_s.size(0), context_s.size(1), context_s.stride(0), context_inv_s.const_data_ptr<float>()};
        const float* d_alpha_dw = nullptr;
        auto [dout_fp16, db_t] = c_join_rows_colsum_pack_delayed_fp16_w256(
            d_nd_c, d_e_c, need_b, anchor, kRoleCLin_Fin_Dy, ctx_ref.d_inv_s, &d_alpha_dw);
        db = db_t;
        if (need_w) dw = e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dout_fp16.ref(), ctx_ref, d_alpha_dw);
      }
      return {d_context, dw, db, de, at::Tensor()};
    }

    if (!at::GradMode::is_enabled()) {
      if (mk2 == 1 && e113_lt::tf32_enabled() && need_c) {
        auto [dc, d_out_ephem, db] = e113_fused_tf32::attn_out_join_dx_bwd(
            d_nd_c, d_e_c, w_out, /*write_dout_ephem=*/need_w, /*need_db_out=*/need_b, /*persist_dout=*/false);
        at::Tensor dw = need_w
            ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out_ephem, context_s, true, false, c_col_sum_fp32))
            : at::Tensor();
        return {dc, dw, db, need_e ? d_e_c : at::Tensor(), at::Tensor()};
      }
      if (mk2 >= 1) {
        auto [d_out, db] = c_join_rows_colsum_fp32_w256(d_nd_c, d_e_c, need_b);
        at::Tensor dw = need_w
            ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, context_s, true, false, c_col_sum_fp32))
            : at::Tensor();
        return {
            need_c ? e113_lt::lt_linear_bwd_dx(d_out, w_out) : at::Tensor(),
            dw,
            db,
            need_e ? d_e_c : at::Tensor(),
            at::Tensor()};
      }
      auto d_out = c_join_rows_w256(d_nd_c, d_e_c);
      auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(d_out, context_s, need_w, need_b, c_col_sum_fp32);
      return {
          need_c ? e113_lt::lt_linear_bwd_dx(d_out, w_out) : at::Tensor(),
          dw,
          db,
          need_e ? d_e_c : at::Tensor(),
          at::Tensor()};
    }

    at::Tensor d_context, de, dw, db;
    if (need_c || need_e) {
      auto outs = CLinearSplitEdgeResidualB1Node::apply(d_nd_c, d_e_c, w_out, mk2);
      if (need_c) d_context = outs[0];
      if (need_e) de = outs[1];
    }
    if (need_w || need_b) {
      if (mk2 >= 1) {
        auto [d_out, db_t] = c_join_rows_colsum_fp32_w256(d_nd_c, d_e_c, need_b);
        db = db_t;
        if (need_w) {
          dw = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, context_s, true, false, c_col_sum_fp32));
        }
      } else {
        auto d_out = at::cat({d_nd_c, d_e_c}, 0);
        if (need_w) dw = at::mm(d_out.t(), context_s);
        if (need_b) db = d_out.sum(0);
      }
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
      const at::Tensor& P_or_stats,   // 3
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
      int64_t quad_total,             // 14
      bool use_stats) {               // 15
    ctx->set_materialize_grads(false);
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["quad_total"] = quad_total;
    ctx->saved_data["use_stats"] = use_stats;
    if (use_stats) {
      auto [dqkv, d_lc, unused_db] = c_attn_b1_stats(
          grad_c, qkv, log_cutoff, P_or_stats, row_ptr, csr_edges, center_order,
          n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
      (void)unused_db;
      ctx->save_for_backward({qkv, grad_c, log_cutoff, P_or_stats, at::Tensor(), row_ptr, csr_edges, center_order, quad_ptr});
      return {dqkv, d_lc};
    }
    auto [dqkv, d_lc, dP, dL] = c_attn_b1(
        grad_c, qkv, P_or_stats, row_ptr, csr_edges, center_order, quad_ptr,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, true);
    ctx->save_for_backward({qkv, grad_c, P_or_stats, dP, dL, row_ptr, csr_edges, center_order, quad_ptr});
    return {dqkv, d_lc};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_qkv = grads[0];
    const auto& u_lc = grads[1];
    if (!u_qkv.defined() && !u_lc.defined()) {
      return variable_list(16);
    }
    const auto s = ctx->get_saved_variables();
    auto u_qkv_c = u_qkv.defined() ? u_qkv.contiguous() : at::zeros_like(s[0]);
    c10::optional<at::Tensor> u_lc_opt = u_lc.defined()
        ? c10::optional<at::Tensor>(u_lc.contiguous())
        : c10::nullopt;
    const bool use_stats = ctx->saved_data["use_stats"].toBool();
    at::Tensor grad_qkv, grad_lc, grad_g;
    if (use_stats) {
      at::Tensor unused_db;
      std::tie(grad_qkv, grad_lc, grad_g, unused_db) = c_attn_b2_stats(
          s[0], s[1], s[2], s[3], u_qkv_c, u_lc_opt,
          s[5], s[6], s[7],
          ctx->saved_data["n_nodes"].toInt(),
          ctx->saved_data["n_edges"].toInt(),
          ctx->saved_data["n_gt128"].toInt(),
          ctx->saved_data["n_gt64"].toInt(),
          ctx->saved_data["n_gt32"].toInt(),
          ctx->saved_data["max_len"].toInt(),
          false);
    } else {
      std::tie(grad_qkv, grad_lc, grad_g) = c_attn_b2(
          s[0], s[1], s[2], s[3], s[4], u_qkv_c, u_lc_opt,
          s[5], s[6], s[7], s[8],
          ctx->saved_data["n_nodes"].toInt(),
          ctx->saved_data["n_edges"].toInt(),
          ctx->saved_data["n_gt128"].toInt(),
          ctx->saved_data["n_gt64"].toInt(),
          ctx->saved_data["n_gt32"].toInt(),
          ctx->saved_data["max_len"].toInt(),
          ctx->saved_data["quad_total"].toInt());
    }
    variable_list out(16);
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
    const bool use_stats = (active_c_mk2_mode() >= 1);
    at::Tensor context, P_or_stats;
    if (use_stats) {
      std::tie(context, P_or_stats) = c_attn_fwd_stats(
          qkv, log_cutoff, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);
    } else {
      std::tie(context, P_or_stats) = c_attn_fwd(
          qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64, quad_total);
    }
    ctx->save_for_backward({qkv, log_cutoff, P_or_stats, row_ptr, csr_edges, center_order, quad_ptr});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["quad_total"] = quad_total;
    ctx->saved_data["use_stats"] = use_stats;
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
    const bool use_stats = ctx->saved_data["use_stats"].toBool();

    variable_list out(14);
    if (!at::GradMode::is_enabled()) {
      if (use_stats) {
        auto [dqkv, d_lc, unused_db] = c_attn_b1_stats(
            grad_c, s[0], s[1], s[2], s[3], s[4], s[5],
            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
        (void)unused_db;
        if (ctx->needs_input_grad(0)) out[0] = dqkv;
        if (ctx->needs_input_grad(1)) out[1] = d_lc;
        return out;
      }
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
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, use_stats);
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

// =============================================================================
// Unified Single-Node Pure-TF32 Tier-1 PointwiseFFN & Full-Attention QKV+RMSJoin
// =============================================================================
std::tuple<at::Tensor, at::Tensor> c_mk2_rms_b1(
    const at::Tensor& dn, const at::Tensor& x, const at::Tensor& w,
    const at::Tensor& inv_rms, const c10::optional<at::Tensor>& skip_opt, bool need_dw);
std::tuple<at::Tensor, at::Tensor, at::Tensor> c_mk2_rms_b1_final_w1024(
    const at::Tensor& dn, const at::Tensor& x, const at::Tensor& w,
    const at::Tensor& inv_rms, const c10::optional<at::Tensor>& dy_skip_opt,
    bool need_dx, bool need_dw, bool need_db,
    const c10::optional<at::Tensor>& gx_b2_opt,
    const c10::optional<at::Tensor>& gw_norm_b2_opt);
std::tuple<at::Tensor, at::Tensor, at::Tensor> c_mk2_rms_b2(
    const at::Tensor& u, const at::Tensor& dn, const at::Tensor& x,
    const at::Tensor& w, const at::Tensor& inv_rms, bool need_udn, bool need_ux, bool need_dw);

struct CFfnFullTier1Slot {
  at::Tensor proj;
  at::Tensor gated;
  at::Tensor d2_proj;
  at::Tensor gx_b2;
  at::Tensor gw_norm_b2;
  at::Tensor dw_in_b2;
  at::Tensor dw_out_b2;
  bool final_done = false;
  bool b2_used_dw_ds = false;
};

inline at::Tensor make_c_ffn_full_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CFfnFullTier1Slot>(std::make_shared<CFfnFullTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CFfnFullTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CFfnFullTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CFfnFullTier1Slot& get_c_ffn_full_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CFfnFullTier1Slot>*>(handle.data_ptr());
}

class CFfnFullTier1B1Node : public torch::autograd::Function<CFfnFullTier1B1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dy_b1,       // 0
      const at::Tensor& x_c,         // 1
      const at::Tensor& inv_rms,     // 2 (detached)
      const at::Tensor& norm_weight, // 3
      const at::Tensor& w_in,        // 4
      const at::Tensor& b_in,        // 5
      const at::Tensor& w_out,       // 6
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    (void)b_in;
    auto& slot = get_c_ffn_full_tier1_slot(slot_handle);
    e113_fused_tf32::record_current_stream_safe(slot.proj);
    e113_fused_tf32::record_current_stream_safe(slot.gated);
    auto [d_proj_b1, d_gated_b1, unused_db] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
        dy_b1, w_out, slot.proj, slot.gated, c10::nullopt,
        /*write_dgated=*/true, /*need_dbias=*/false, /*standard_swiglu=*/false);
    (void)unused_db;
    auto d_normed_b1 = e113_lt::lt_linear_bwd_dx(d_proj_b1, w_in);
    auto [dx_b1, unused_dw] = c_mk2_rms_b1(d_normed_b1, x_c, norm_weight, inv_rms, dy_b1, false);
    (void)unused_dw;
    at::Tensor proj_s = slot.proj;   slot.proj = at::Tensor();
    at::Tensor gated_s = slot.gated; slot.gated = at::Tensor();
    ctx->save_for_backward({dy_b1, x_c, inv_rms, norm_weight, w_in, w_out, proj_s, gated_s, d_proj_b1, d_gated_b1, d_normed_b1});
    ctx->saved_data["slot"] = slot_handle;
    return dx_b1;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    if (!u_x.defined()) return variable_list(8);
    e113_fused_tf32::record_current_stream_safe(u_x);
    const auto s = ctx->get_saved_variables();
    const auto& dy_b1       = s[0];
    const auto& x_c         = s[1];
    const auto& inv_rms     = s[2];
    const auto& norm_weight = s[3];
    const auto& w_in        = s[4];
    const auto& w_out       = s[5];
    const auto& proj        = s[6];
    const auto& gated       = s[7];
    const auto& d_proj_b1   = s[8];
    const auto& d_gated_b1  = s[9];
    const auto& d_normed_b1 = s[10];
    for (int i = 0; i < 11; ++i) e113_fused_tf32::record_current_stream_safe(s[i]);

    auto& slot = get_c_ffn_full_tier1_slot(ctx->saved_data["slot"].toTensor());

    const bool need_dy   = ctx->needs_input_grad(0);
    const bool need_x    = ctx->needs_input_grad(1);
    const bool need_nw   = ctx->needs_input_grad(3);
    const bool need_win  = ctx->needs_input_grad(4);
    const bool need_bin  = ctx->needs_input_grad(5);
    const bool need_wout = ctx->needs_input_grad(6);

    auto ux_c = prep_aligned16(u_x);
    auto [u_normed, gx_b2, gw_norm_b2] = c_mk2_rms_b2(
        ux_c, d_normed_b1, x_c, norm_weight, inv_rms,
        /*need_udn=*/true, need_x, need_nw);

    at::Tensor dw_in_b2 = need_win
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_proj_b1, u_normed, true, false, c_col_sum_fp32))
        : at::Tensor();

    auto [d2_proj, u_dgated] = e113_fused_tf32::ffn_win_b2_swiglu2(
        u_normed, w_in, proj, gated, d_gated_b1);
    u_normed = at::Tensor();

    at::Tensor u_dy = need_dy
        ? e113_lt::lt_linear_fwd(u_dgated, w_out, c10::nullopt, ux_c)
        : at::Tensor();
    at::Tensor dw_out_b2 = need_wout
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dgated, true, false, c_col_sum_fp32))
        : at::Tensor();
    u_dgated = at::Tensor();

    variable_list out(8);
    out[0] = u_dy;
    if (!slot.final_done) {
      slot.d2_proj = d2_proj.detach();
      if (need_x)    slot.gx_b2 = gx_b2.detach();
      if (need_nw)   slot.gw_norm_b2 = gw_norm_b2.detach();
      if (need_win)  slot.dw_in_b2 = dw_in_b2.detach();
      if (need_wout) slot.dw_out_b2 = dw_out_b2.detach();
      slot.proj = at::Tensor();
      slot.gated = at::Tensor();
    } else {
      slot.proj = at::Tensor();
      slot.gated = at::Tensor();
      if (need_bin)  out[5] = c_col_sum_fp32(d2_proj);
      if (need_win)  out[4] = e113_lt::lt_rms_bwd_dw(d2_proj, x_c, inv_rms, norm_weight, dw_in_b2);
      if (need_wout) out[6] = dw_out_b2;
      if (need_x || need_nw) {
        if (x_c.size(1) == 256) {
          auto [dx_tot, dwn_tot, unused_dbo] = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
              d2_proj, w_in, x_c, inv_rms, norm_weight, at::Tensor(),
              need_x, need_nw, false,
              need_x ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
              need_nw ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
          (void)unused_dbo;
          if (need_x)  out[1] = dx_tot;
          if (need_nw) out[3] = dwn_tot;
        } else {
          auto dn_d2 = e113_lt::lt_linear_bwd_dx(d2_proj, w_in);
          auto [dx_d2, dwn_d2, unused_dbo] = c_mk2_rms_b1_final_w1024(
              dn_d2, x_c, norm_weight, inv_rms, c10::nullopt,
              need_x, need_nw, false,
              need_x ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
              need_nw ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
          (void)unused_dbo;
          if (need_x)  out[1] = dx_d2;
          if (need_nw) out[3] = dwn_d2;
        }
      }
    }
    return out;
  }
};

class CFfnFullTier1FwdNode : public torch::autograd::Function<CFfnFullTier1FwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,           // 0
      const at::Tensor& norm_weight, // 1
      const at::Tensor& w_in,        // 2
      const at::Tensor& b_in,        // 3
      const at::Tensor& w_out,       // 4
      const at::Tensor& b_out,       // 5
      double eps) {                  // 6
    ctx->set_materialize_grads(false);
    auto x_c = prep_aligned16(x);
    auto inv_rms = e113_fused_tf32::rms_inv_only_fwd(x_c, eps);
    auto [proj, gated] = e113_fused_tf32::ffn_win_rms_swiglu_fwd(
        x_c, inv_rms, norm_weight, w_in, b_in, /*standard_swiglu=*/false);
    auto y = e113_lt::lt_linear_fwd(gated, w_out, b_out, x_c);
    auto slot_handle = make_c_ffn_full_tier1_slot_handle();
    auto& slot = get_c_ffn_full_tier1_slot(slot_handle);
    slot.proj = proj.detach();
    slot.gated = gated.detach();
    ctx->save_for_backward({x_c, inv_rms.detach(), norm_weight, w_in, b_in, w_out, proj.detach(), gated.detach()});
    ctx->saved_data["slot"] = slot_handle;
    return y;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    auto slot_handle = ctx->saved_data["slot"].toTensor();
    auto& slot = get_c_ffn_full_tier1_slot(slot_handle);
    if (!dy.defined()) {
      slot.final_done = true;
      return variable_list(7);
    }
    e113_fused_tf32::record_current_stream_safe(dy);
    const auto s = ctx->get_saved_variables();
    const auto& x_c         = s[0];
    const auto& inv_rms     = s[1];
    const auto& norm_weight = s[2];
    const auto& w_in        = s[3];
    const auto& b_in        = s[4];
    const auto& w_out       = s[5];
    const auto& proj        = s[6];
    const auto& gated       = s[7];
    for (int i = 0; i < 8; ++i) e113_fused_tf32::record_current_stream_safe(s[i]);

    auto dy_c = prep_aligned16(dy);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x    = ctx->needs_input_grad(0);
    const bool need_nw   = !in_b1 && ctx->needs_input_grad(1);
    const bool need_win  = !in_b1 && ctx->needs_input_grad(2);
    const bool need_bin  = !in_b1 && ctx->needs_input_grad(3);
    const bool need_wout = !in_b1 && ctx->needs_input_grad(4);
    const bool need_bout = !in_b1 && ctx->needs_input_grad(5);

    if (in_b1) {
      at::Tensor dx_b1 = need_x
          ? CFfnFullTier1B1Node::apply(dy_c, x_c, inv_rms, norm_weight, w_in, b_in, w_out, slot_handle)
          : at::Tensor();
      return {dx_b1, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    slot.final_done = true;
    slot.proj = at::Tensor();
    slot.gated = at::Tensor();
    for (const auto& t : {slot.dw_out_b2, slot.dw_in_b2}) {
      e113_fused_tf32::record_current_stream_safe(t);
    }
    at::Tensor dw_out_b2 = slot.dw_out_b2; slot.dw_out_b2 = at::Tensor();
    at::Tensor dw_in_b2  = slot.dw_in_b2;  slot.dw_in_b2  = at::Tensor();

    at::Tensor dw_out;
    if (need_wout) {
      dw_out = e113_lt::lt_linear_bwd_dw_accum(dy_c, gated, dw_out_b2);
    }

    c10::optional<at::Tensor> d2_opt = c10::nullopt;
    if (slot.d2_proj.defined()) {
      e113_fused_tf32::record_current_stream_safe(slot.d2_proj);
      d2_opt = slot.d2_proj;
      slot.d2_proj = at::Tensor();
    }

    auto [d_proj_total, unused_dg, db_in] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
        dy_c, w_out, proj, gated, d2_opt,
        /*write_dgated=*/false, need_bin, /*standard_swiglu=*/false);
    (void)unused_dg;

    at::Tensor dw_in;
    if (need_win) {
      dw_in = e113_lt::lt_rms_bwd_dw(d_proj_total, x_c, inv_rms, norm_weight, dw_in_b2);
    }

    if (slot.gx_b2.defined()) e113_fused_tf32::record_current_stream_safe(slot.gx_b2);
    if (slot.gw_norm_b2.defined()) e113_fused_tf32::record_current_stream_safe(slot.gw_norm_b2);
    at::Tensor gx_b2 = slot.gx_b2;
    at::Tensor gw_norm_b2 = slot.gw_norm_b2;
    slot.gx_b2 = at::Tensor();
    slot.gw_norm_b2 = at::Tensor();

    at::Tensor dx, dw_norm, db_out;
    if (x_c.size(1) == 256 && (need_x || need_nw || need_bout)) {
      std::tie(dx, dw_norm, db_out) = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
          d_proj_total, w_in, x_c, inv_rms, norm_weight, dy_c,
          need_x, need_nw, need_bout,
          gx_b2.defined() ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
          gw_norm_b2.defined() ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
    } else if (need_x || need_nw) {
      auto d_normed = e113_lt::lt_linear_bwd_dx(d_proj_total, w_in);
      std::tie(dx, dw_norm, db_out) = c_mk2_rms_b1_final_w1024(
          d_normed, x_c, norm_weight, inv_rms, dy_c,
          need_x, need_nw, need_bout,
          gx_b2.defined() ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
          gw_norm_b2.defined() ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
    } else if (need_bout) {
      db_out = c_col_sum_fp32(dy_c);
    }
    return {
        need_x ? dx : at::Tensor(),
        need_nw ? dw_norm : at::Tensor(),
        dw_in,
        need_bin ? db_in : at::Tensor(),
        dw_out,
        need_bout ? db_out : at::Tensor(),
        at::Tensor()};
  }
};

at::Tensor c_ffn_tier1_full_autograd(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    double eps) {
  return CFfnFullTier1FwdNode::apply(x, norm_weight, w_in, b_in, w_out, b_out, eps);
}

struct CAttnQkvTier1Slot {
  at::Tensor b2_nodes;
  at::Tensor b2_edges;
  at::Tensor dw_norm_b2;
  at::Tensor dw_qkv_b2;
  at::Tensor d2_qkv;
  bool qkv_final_done = false;
};

inline at::Tensor make_c_attn_qkv_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CAttnQkvTier1Slot>(std::make_shared<CAttnQkvTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CAttnQkvTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CAttnQkvTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CAttnQkvTier1Slot& get_c_attn_qkv_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CAttnQkvTier1Slot>*>(handle.data_ptr());
}

class CQkvRmsJoinFullTier1B1Node : public torch::autograd::Function<CQkvRmsJoinFullTier1B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dqkv_c,       // 0
      const at::Tensor& de_skip_c,    // 1
      const at::Tensor& nodes_256,    // 2
      const at::Tensor& edges,        // 3
      const at::Tensor& inv_rms,      // 4 (detached)
      const at::Tensor& norm_weight,  // 5
      const at::Tensor& w_qkv,        // 6
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    const int64_t total_rows = nodes_256.size(0) + edges.size(0);
    at::Tensor d_xnorm_b1 = dqkv_c.defined()
        ? e113_lt::lt_linear_bwd_dx(dqkv_c, w_qkv)
        : at::zeros({total_rows, 256}, nodes_256.options());
    const bool has_es = de_skip_c.defined();
    auto [dn_b1, de_b1, unused_dw] = c_rms_split_b1_impl(
        d_xnorm_b1, nodes_256, edges, norm_weight, inv_rms, false,
        at::Tensor(), false, de_skip_c, has_es, at::Tensor(), false);
    (void)unused_dw;
    ctx->save_for_backward({dqkv_c, d_xnorm_b1, nodes_256, edges, inv_rms, norm_weight, w_qkv});
    ctx->saved_data["slot"] = slot_handle;
    return {dn_b1, de_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dir_nodes = grads[0];
    const auto& dir_edges = grads[1];
    if (!dir_nodes.defined() && !dir_edges.defined()) return variable_list(8);
    e113_fused_tf32::record_current_stream_safe(dir_nodes);
    e113_fused_tf32::record_current_stream_safe(dir_edges);

    const auto s = ctx->get_saved_variables();
    const auto& dqkv_c      = s[0];
    const auto& d_xnorm_b1  = s[1];
    const auto& nodes_256   = s[2];
    const auto& edges       = s[3];
    const auto& inv_rms     = s[4];
    const auto& norm_weight = s[5];
    const auto& w_qkv       = s[6];
    for (int i = 0; i < 7; ++i) e113_fused_tf32::record_current_stream_safe(s[i]);

    auto& slot = get_c_attn_qkv_tier1_slot(ctx->saved_data["slot"].toTensor());
    auto dn_c = dir_nodes.defined() ? prep_aligned16(dir_nodes) : at::zeros_like(nodes_256);
    auto de_c = dir_edges.defined() ? prep_aligned16(dir_edges) : at::zeros_like(edges);

    const bool need_uqkv  = ctx->needs_input_grad(0);
    const bool need_es    = ctx->needs_input_grad(1);
    const bool need_nodes = ctx->needs_input_grad(2);
    const bool need_edges = ctx->needs_input_grad(3);
    const bool need_nw    = ctx->needs_input_grad(5);
    const bool need_wqkv  = ctx->needs_input_grad(6) && dqkv_c.defined();

    auto [u_xnorm, b2_nodes, b2_edges, dw_norm_b2] = c_rms_split_b2(
        dn_c, de_c, d_xnorm_b1, nodes_256, edges, norm_weight, inv_rms,
        (need_uqkv || need_wqkv), (need_nodes || need_edges), need_nw);

    at::Tensor u_qkv = need_uqkv ? e113_lt::lt_linear_fwd(u_xnorm, w_qkv) : at::Tensor();
    at::Tensor dw_qkv_b2 = need_wqkv
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dqkv_c, u_xnorm, true, false, c_col_sum_fp32))
        : at::Tensor();

    variable_list out(8);
    out[0] = u_qkv;
    if (need_es && dir_edges.defined()) out[1] = de_c;
    if (!slot.qkv_final_done) {
      if (need_nodes) slot.b2_nodes = b2_nodes.detach();
      if (need_edges) slot.b2_edges = b2_edges.detach();
      if (need_nw)    slot.dw_norm_b2 = dw_norm_b2.detach();
      if (need_wqkv)  slot.dw_qkv_b2 = dw_qkv_b2.detach();
    } else {
      if (need_nodes) out[2] = b2_nodes;
      if (need_edges) out[3] = b2_edges;
      if (need_nw)    out[5] = dw_norm_b2;
      if (need_wqkv)  out[6] = dw_qkv_b2;
    }
    return out;
  }
};

class CQkvRmsJoinFullTier1FwdNode : public torch::autograd::Function<CQkvRmsJoinFullTier1FwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes_256,                   // 0
      const at::Tensor& edges,                       // 1
      const at::Tensor& norm_weight,                 // 2
      const at::Tensor& w_qkv,                       // 3
      const c10::optional<at::Tensor>& b_qkv_opt,    // 4
      double eps,                                    // 5
      const at::Tensor& slot_handle) {               // 6
    ctx->set_materialize_grads(false);
    auto inv_rms = e113_fused_tf32::rms_inv_join_w256_fwd(nodes_256, edges, eps);
    auto qkv = e113_fused_tf32::attn_qkv_rms_join_fwd(
        nodes_256, edges, inv_rms, norm_weight, w_qkv, b_qkv_opt);
    auto edges_link = edges.view_as(edges);
    ctx->save_for_backward({nodes_256, edges, inv_rms.detach(), norm_weight, w_qkv});
    ctx->saved_data["has_bias"] = (b_qkv_opt.has_value() && b_qkv_opt->defined());
    ctx->saved_data["slot"] = slot_handle;
    return {qkv, edges_link};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    at::Tensor dqkv_in = std::move(grads[0]);
    const auto& d_edges_skip = grads[1];
    auto slot_handle = ctx->saved_data["slot"].toTensor();
    auto& slot = get_c_attn_qkv_tier1_slot(slot_handle);
    if (!dqkv_in.defined() && !d_edges_skip.defined() &&
        !slot.d2_qkv.defined() && !slot.b2_nodes.defined() && !slot.b2_edges.defined()) {
      slot.qkv_final_done = true;
      return variable_list(7);
    }
    e113_fused_tf32::record_current_stream_safe(dqkv_in);
    e113_fused_tf32::record_current_stream_safe(d_edges_skip);

    const auto s = ctx->get_saved_variables();
    const auto& nodes_256   = s[0];
    const auto& edges       = s[1];
    const auto& inv_rms     = s[2];
    const auto& norm_weight = s[3];
    const auto& w_qkv       = s[4];
    for (int i = 0; i < 5; ++i) e113_fused_tf32::record_current_stream_safe(s[i]);

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_nodes = ctx->needs_input_grad(0);
    const bool need_edges = ctx->needs_input_grad(1);
    const bool need_nw    = !in_b1 && ctx->needs_input_grad(2);
    const bool need_wqkv  = !in_b1 && ctx->needs_input_grad(3);
    const bool need_bqkv  = !in_b1 && ctx->saved_data["has_bias"].toBool() && ctx->needs_input_grad(4);

    if (in_b1) {
      at::Tensor dqkv_c = dqkv_in.defined() ? prep_aligned16(dqkv_in) : at::Tensor();
      at::Tensor des_c = d_edges_skip.defined() ? prep_aligned16(d_edges_skip) : at::Tensor();
      at::Tensor dn_b1, de_b1;
      if (need_nodes || need_edges) {
        auto outs = CQkvRmsJoinFullTier1B1Node::apply(
            dqkv_c, des_c, nodes_256, edges, inv_rms, norm_weight, w_qkv, slot_handle);
        if (need_nodes) dn_b1 = outs[0];
        if (need_edges) de_b1 = outs[1];
      }
      return {dn_b1, de_b1, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    slot.qkv_final_done = true;
    at::Tensor d2_qkv = slot.d2_qkv;
    at::Tensor b2_nodes = slot.b2_nodes;
    at::Tensor b2_edges = slot.b2_edges;
    at::Tensor dw_norm_b2 = slot.dw_norm_b2;
    at::Tensor dw_qkv_b2 = slot.dw_qkv_b2;
    slot.d2_qkv = at::Tensor();
    slot.b2_nodes = at::Tensor();
    slot.b2_edges = at::Tensor();
    slot.dw_norm_b2 = at::Tensor();
    slot.dw_qkv_b2 = at::Tensor();

    e113_fused_tf32::record_current_stream_safe(d2_qkv);
    e113_fused_tf32::record_current_stream_safe(b2_nodes);
    e113_fused_tf32::record_current_stream_safe(b2_edges);
    e113_fused_tf32::record_current_stream_safe(dw_norm_b2);
    e113_fused_tf32::record_current_stream_safe(dw_qkv_b2);

    at::Tensor dqkv_total;
    at::Tensor db_qkv;
    if (dqkv_in.defined() && d2_qkv.defined()) {
      if (dqkv_in.is_contiguous() && aligned16(dqkv_in) && dqkv_in.use_count() == 1) {
        dqkv_total = std::move(dqkv_in);
      } else {
        dqkv_total = dqkv_in.contiguous().clone();
      }
      db_qkv = e113_fused_tf32::add_inplace_colsum_fp64_singlepass(dqkv_total, d2_qkv, need_bqkv);
      d2_qkv = at::Tensor();
    } else if (dqkv_in.defined()) {
      dqkv_total = prep_aligned16(dqkv_in);
      if (need_bqkv) db_qkv = c_col_sum_fp32(dqkv_total);
    } else if (d2_qkv.defined()) {
      dqkv_total = prep_aligned16(d2_qkv);
      if (need_bqkv) db_qkv = c_col_sum_fp32(dqkv_total);
    }

    if (!dqkv_total.defined()) {
      at::Tensor de;
      if (need_edges) {
        if (d_edges_skip.defined() && b2_edges.defined()) de = d_edges_skip + b2_edges;
        else if (d_edges_skip.defined()) de = d_edges_skip;
        else de = b2_edges;
      }
      return {
          need_nodes ? b2_nodes : at::Tensor(),
          de,
          need_nw ? dw_norm_b2 : at::Tensor(),
          need_wqkv ? dw_qkv_b2 : at::Tensor(),
          at::Tensor(), at::Tensor(), at::Tensor()};
    }

    at::Tensor dw_qkv;
    if (need_wqkv) {
      auto xn_ephem = e113_fused_tf32::rms_join_materialize_ephemeral(nodes_256, edges, inv_rms, norm_weight);
      dw_qkv = e113_lt::lt_linear_bwd_dw_accum(dqkv_total, xn_ephem, dw_qkv_b2);
      dw_qkv_b2 = at::Tensor();
    }

    at::Tensor dn, de, dw_norm;
    if (need_nodes || need_edges || need_nw) {
      at::Tensor des_c = d_edges_skip.defined() ? prep_aligned16(d_edges_skip) : at::Tensor();
      std::tie(dn, de, dw_norm) = e113_fused_tf32::attn_qkv_dx_rms_split_w256_bwd(
          dqkv_total, w_qkv, c10::nullopt, c10::nullopt,
          nodes_256, edges, inv_rms, norm_weight, des_c,
          need_edges, need_nw, need_nodes,
          b2_nodes.defined() ? c10::optional<at::Tensor>(prep_aligned16(b2_nodes)) : c10::nullopt,
          b2_edges.defined() ? c10::optional<at::Tensor>(prep_aligned16(b2_edges)) : c10::nullopt,
          dw_norm_b2.defined() ? c10::optional<at::Tensor>(dw_norm_b2) : c10::nullopt);
    }
    return {dn, de, dw_norm, dw_qkv, db_qkv, at::Tensor(), at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_qkv_rms_join_full_tier1_autograd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& norm_weight,
    const at::Tensor& w_qkv,
    const c10::optional<at::Tensor>& b_qkv_opt,
    double eps) {
  auto slot_handle = make_c_attn_qkv_tier1_slot_handle();
  auto outs = CQkvRmsJoinFullTier1FwdNode::apply(
      nodes_256, edges, norm_weight, w_qkv, b_qkv_opt, eps, slot_handle);
  return {outs[0], outs[1], slot_handle};
}

class CUnpaddedAttnTier1B1Node : public torch::autograd::Function<CUnpaddedAttnTier1B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& grad_c,       // 0
      const at::Tensor& qkv,          // 1
      const at::Tensor& log_cutoff,   // 2
      const at::Tensor& stats,        // 3
      const at::Tensor& row_ptr,      // 4
      const at::Tensor& csr_edges,    // 5
      const at::Tensor& center_order, // 6
      int64_t n_nodes,                // 7
      int64_t n_edges,                // 8
      int64_t n_gt128,                // 9
      int64_t n_gt64,                 // 10
      int64_t n_gt32,                 // 11
      int64_t max_len,                // 12
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    auto [dqkv, d_lc, unused_db] = c_attn_b1_stats(
        grad_c, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
    (void)unused_db;
    ctx->save_for_backward({qkv, grad_c, log_cutoff, stats, row_ptr, csr_edges, center_order});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["slot"] = slot_handle;
    return {dqkv, d_lc};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_qkv = grads[0];
    const auto& u_lc = grads[1];
    if (!u_qkv.defined() && !u_lc.defined()) return variable_list(14);
    const auto s = ctx->get_saved_variables();
    auto u_qkv_c = u_qkv.defined() ? u_qkv.contiguous() : at::zeros_like(s[0]);
    c10::optional<at::Tensor> u_lc_opt = u_lc.defined()
        ? c10::optional<at::Tensor>(u_lc.contiguous())
        : c10::nullopt;
    auto [grad_qkv, grad_lc, grad_g, unused_db] = c_attn_b2_stats(
        s[0], s[1], s[2], s[3], u_qkv_c, u_lc_opt,
        s[4], s[5], s[6],
        ctx->saved_data["n_nodes"].toInt(),
        ctx->saved_data["n_edges"].toInt(),
        ctx->saved_data["n_gt128"].toInt(),
        ctx->saved_data["n_gt64"].toInt(),
        ctx->saved_data["n_gt32"].toInt(),
        ctx->saved_data["max_len"].toInt(),
        false);
    (void)unused_db;

    auto& slot = get_c_attn_qkv_tier1_slot(ctx->saved_data["slot"].toTensor());
    variable_list out(14);
    if (ctx->needs_input_grad(0)) out[0] = grad_g;
    if (ctx->needs_input_grad(1)) {
      if (!slot.qkv_final_done) {
        slot.d2_qkv = grad_qkv.detach();
      } else {
        out[1] = grad_qkv;
      }
    }
    if (ctx->needs_input_grad(2)) out[2] = grad_lc;
    return out;
  }
};

class CUnpaddedAttnTier1FwdNode : public torch::autograd::Function<CUnpaddedAttnTier1FwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& qkv,          // 0
      const at::Tensor& log_cutoff,   // 1
      const at::Tensor& row_ptr,      // 2
      const at::Tensor& csr_edges,    // 3
      const at::Tensor& center_order, // 4
      int64_t n_nodes,                // 5
      int64_t n_edges,                // 6
      int64_t n_gt128,                // 7
      int64_t n_gt64,                 // 8
      int64_t n_gt32,                 // 9
      int64_t max_len,                // 10
      int64_t max_len_gt64,           // 11
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    auto [context, stats] = c_attn_fwd_stats(
        qkv, log_cutoff, row_ptr, csr_edges, center_order,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);
    ctx->save_for_backward({qkv, log_cutoff, stats, row_ptr, csr_edges, center_order});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["slot"] = slot_handle;
    return context;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& grad_out = grads[0];
    if (!grad_out.defined()) return variable_list(13);
    const auto s = ctx->get_saved_variables();
    auto grad_c = grad_out.contiguous();
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64 = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32 = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();
    auto slot_handle = ctx->saved_data["slot"].toTensor();

    variable_list out(13);
    if (!at::GradMode::is_enabled()) {
      auto [dqkv, d_lc, unused_db] = c_attn_b1_stats(
          grad_c, s[0], s[1], s[2], s[3], s[4], s[5],
          n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
      (void)unused_db;
      if (ctx->needs_input_grad(0)) out[0] = dqkv;
      if (ctx->needs_input_grad(1)) out[1] = d_lc;
      return out;
    }
    auto outs = CUnpaddedAttnTier1B1Node::apply(
        grad_c, s[0], s[1], s[2], s[3], s[4], s[5],
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, slot_handle);
    if (ctx->needs_input_grad(0)) out[0] = outs[0];
    if (ctx->needs_input_grad(1)) out[1] = outs[1];
    return out;
  }
};

at::Tensor c_attn_full_tier1_autograd(
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t max_len_gt64,
    const at::Tensor& slot_handle) {
  return CUnpaddedAttnTier1FwdNode::apply(
      qkv, log_cutoff, row_ptr, csr_edges, center_order,
      n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64, slot_handle);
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

// =============================================================================
// 7. Megakernel #2 Full-Block C++ Operators for C Stage (F + B1 + B2):
//    - CReverseMLPMK2 (Tier 1 TF32 / Tier 2 Single-Pass Delayed-Scale FP16)
//    - CReverseFusionFullMK2 (Fuses ReversePrepare + LayerNorm(512) + ReverseMLP,
//      0 [E, 512] packed HBM buffers, 100% 2-byte Scaled-FP16 GEMMs across F+B1+B2)
//    - CFFNBranchMK2 (Tier 1 / Tier 2 Single-Pass Delayed-Scale FP16 / Strategy 3 FlashFFN)
// =============================================================================
constexpr uint32_t kRoleMLP_F_X         = 1u;
constexpr uint32_t kRoleMLP_F_PreNoBias = 2u;
constexpr uint32_t kRoleMLP_F_Hid       = 3u;
constexpr uint32_t kRoleMLP_B1_Dy       = 10u;
constexpr uint32_t kRoleMLP_B1_Dh       = 11u;
constexpr uint32_t kRoleMLP_B1_Dp       = 12u;
constexpr uint32_t kRoleMLP_B2_Ux       = 20u;
constexpr uint32_t kRoleMLP_B2_Udp      = 21u;
constexpr uint32_t kRoleMLP_B2_Udh      = 22u;
constexpr uint32_t kRoleMLP_B2_Up       = 23u;
constexpr uint32_t kRoleMLP_Fin_Dy      = 40u;
constexpr uint32_t kRoleMLP_Fin_Dh      = 41u;
constexpr uint32_t kRoleMLP_Fin_Dp      = 42u;

constexpr uint32_t kRoleRevFull_F_PreNoBias = 51u;
constexpr uint32_t kRoleRevFull_F_Hid       = 52u;
constexpr uint32_t kRoleRevFull_B1_Dy       = 60u;
constexpr uint32_t kRoleRevFull_B1_Dh       = 61u;
constexpr uint32_t kRoleRevFull_B1_Dp       = 62u;
constexpr uint32_t kRoleRevFull_B2_Udnorm   = 70u;
constexpr uint32_t kRoleRevFull_B2_Udp      = 71u;
constexpr uint32_t kRoleRevFull_B2_Udh      = 72u;
constexpr uint32_t kRoleRevFull_B2_Up       = 73u;
constexpr uint32_t kRoleRevFull_Fin_Dy      = 80u;
constexpr uint32_t kRoleRevFull_Fin_Dh      = 81u;
constexpr uint32_t kRoleRevFull_Fin_Dp      = 82u;

constexpr uint32_t kRoleFFN_F_ProjNoBias = 1u;
constexpr uint32_t kRoleFFN_F_Gated      = 2u;
constexpr uint32_t kRoleFFN_B1_Dy        = 10u;
constexpr uint32_t kRoleFFN_B1_Dg        = 11u;
constexpr uint32_t kRoleFFN_B1_Dp        = 12u;
constexpr uint32_t kRoleFFN_B2_Udn       = 20u;
constexpr uint32_t kRoleFFN_B2_Udp       = 21u;
constexpr uint32_t kRoleFFN_B2_Udg       = 22u;
constexpr uint32_t kRoleFFN_B2_Up        = 23u;
constexpr uint32_t kRoleFFN_Fin_Dy       = 40u;
constexpr uint32_t kRoleFFN_Fin_Dg       = 41u;
constexpr uint32_t kRoleFFN_Fin_Dp       = 42u;

__device__ __forceinline__ float c_mk2_silu_f(float x) {
  return __fmul_rn(x, c_exact_sigmoid(x));
}

__device__ __forceinline__ void c_mk2_gate_b2_scalar(
    float v, float g, float dy, float d_val, float d_gate,
    float& out_pv, float& out_pg, float& out_up) {
  const float s = c_exact_sigmoid(g);
  const float comp = __fsub_rn(1.0f, s);
  const float d_prod = __fmul_rn(__fmul_rn(d_gate, comp), s);
  const float two_s = __fmul_rn(2.0f, s);
  const float d_sig = __fadd_rn(
      __fmul_rn(d_val, dy),
      __fmul_rn(__fmul_rn(d_gate, __fmul_rn(dy, v)), __fsub_rn(1.0f, two_s)));
  out_pv = __fmul_rn(d_prod, dy);
  out_pg = __fmul_rn(__fmul_rn(d_sig, comp), s);
  out_up = __fadd_rn(__fmul_rn(d_prod, v), __fmul_rn(d_val, s));
}

__device__ __forceinline__ void c_finalize_init_slot_256(
    int tid,
    float local_max,
    uint32_t* __restrict__ g_max_bits,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot) {
  for (int d = 16; d > 0; d >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  }
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_bits, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_bits;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot->scale = sc;
        slot->inv_scale = inv_sc;
        slot->next_amax_bits = bits;
        slot->initialized = 1u;
        *g_max_bits = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

__device__ __forceinline__ void c_finalize_init_two_slots_256(
    int tid,
    float local_max0,
    uint32_t* __restrict__ g_max0,
    e113_lt::DeviceDelayedSlot* __restrict__ slot0,
    float local_max1,
    uint32_t* __restrict__ g_max1,
    e113_lt::DeviceDelayedSlot* __restrict__ slot1,
    uint32_t* __restrict__ retire_cnt) {
  for (int d = 16; d > 0; d >>= 1) {
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, d));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, d));
  }
  __shared__ float sMax0[8], sMax1[8];
  if ((tid & 31) == 0) {
    sMax0[tid >> 5] = local_max0;
    sMax1[tid >> 5] = local_max1;
  }
  __syncthreads();
  if (tid < 8) {
    float m0 = sMax0[tid], m1 = sMax1[tid];
    for (int d = 4; d > 0; d >>= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffu, m0, d));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffu, m1, d));
    }
    if (tid == 0) {
      if (g_max0 != nullptr && m0 > 0.0f && isfinite(m0)) atomicMax(g_max0, __float_as_uint(m0));
      if (g_max1 != nullptr && m1 > 0.0f && isfinite(m1)) atomicMax(g_max1, __float_as_uint(m1));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        if (slot0 != nullptr && g_max0 != nullptr) {
          const uint32_t b0 = *g_max0;
          float sc0 = 1.0f, inv0 = 1.0f;
          e113_lt::compute_pow2_fp16_scale(__uint_as_float(b0), sc0, inv0);
          slot0->scale = sc0; slot0->inv_scale = inv0; slot0->next_amax_bits = b0; slot0->initialized = 1u;
          *g_max0 = 0u;
        }
        if (slot1 != nullptr && g_max1 != nullptr) {
          const uint32_t b1 = *g_max1;
          float sc1 = 1.0f, inv1 = 1.0f;
          e113_lt::compute_pow2_fp16_scale(__uint_as_float(b1), sc1, inv1);
          slot1->scale = sc1; slot1->inv_scale = inv1; slot1->next_amax_bits = b1; slot1->initialized = 1u;
          *g_max1 = 0u;
        }
        *retire_cnt = 0u;
      }
    }
  }
}

__global__ __launch_bounds__(256) void c_mk2_silu_fwd_vec4_kernel(
    const float4* __restrict__ pre4,
    float4* __restrict__ hid4,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const float4 x = pre4[idx];
  hid4[idx] = make_float4(c_mk2_silu_f(x.x), c_mk2_silu_f(x.y), c_mk2_silu_f(x.z), c_mk2_silu_f(x.w));
}

// -----------------------------------------------------------------------------
// Single-Pass Delayed-Scale FP16 SiLU Kernels (W = 512, vec_cols = 128)
// -----------------------------------------------------------------------------
template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_rev_silu_fwd_delayed_fp16_kernel(
    const uint2* __restrict__ pre_nobias16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pre,
    const float4* __restrict__ b1_4,
    uint2* __restrict__ hid_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_hid,
    const float* __restrict__ w2_inv_s,
    float* __restrict__ out_alpha_w2,
    uint32_t* __restrict__ g_max_bits,
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * 128;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const float inv_pre = slot_pre->inv_scale;
  const float sc_hid = kInitOnly ? 1.0f : slot_hid->scale;

  if constexpr (!kInitOnly) {
    if (blockIdx.x == 0 && tid == 0 && out_alpha_w2 != nullptr) {
      *out_alpha_w2 = slot_hid->inv_scale * (*w2_inv_s);
    }
  }

  float max_pre = 0.0f;
  float max_hid = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int c4 = static_cast<int>(i & 127);
    const float4 pn = e113_lt::unpack_fp16x4_to_f4_scaled(pre_nobias16x4[i], inv_pre);
    const float4 x = f4_add(pn, b1_4[c4]);
    const float4 h = make_float4(c_mk2_silu_f(x.x), c_mk2_silu_f(x.y), c_mk2_silu_f(x.z), c_mk2_silu_f(x.w));
    max_hid = fmaxf(max_hid, e113_lt::f4_amax_val(h));
    if constexpr (!kInitOnly) {
      max_pre = fmaxf(max_pre, e113_lt::f4_amax_val(pn));
      hid_fp16x4[i] = e113_lt::pack_f4_to_fp16x4_scaled(h, sc_hid);
    }
  }

  if constexpr (kInitOnly) {
    c_finalize_init_slot_256(tid, max_hid, g_max_bits, retire_cnt, slot_hid);
  } else {
    e113_lt::reduce_cta_amax_256(tid, max_pre, &slot_pre->next_amax_bits);
    e113_lt::reduce_cta_amax_256(tid, max_hid, &slot_hid->next_amax_bits);
  }
}

template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_rev_silu_b1_colsum_delayed_fp16_kernel(
    const uint2* __restrict__ dh_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dh,
    const uint2* __restrict__ pre_nobias16x4,
    const float* __restrict__ pre_inv_s_ptr,
    const float4* __restrict__ b1_4,
    uint2* __restrict__ dp_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp,
    float4* __restrict__ partials4,
    float4* __restrict__ db1_4,
    uint32_t* __restrict__ retire_cnt,
    uint32_t* __restrict__ g_max_bits,
    const float* __restrict__ partner_inv_s0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const float inv_dh = slot_dh->inv_scale;
  const float inv_pre = *pre_inv_s_ptr;
  const float sc_dp = kInitOnly ? 1.0f : slot_dp->scale;

  if constexpr (!kInitOnly) {
    if (bid == 0 && tid == 0) {
      const float inv_dp = slot_dp->inv_scale;
      if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) *out_alpha0 = inv_dp * (*partner_inv_s0);
      if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) *out_alpha1 = inv_dp * (*partner_inv_s1);
    }
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;
  const float4 bv = b1_4[tx];

  float max_dh = 0.0f;
  float max_dp = 0.0f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 2) {
    const int64_t off = static_cast<int64_t>(r) * 128 + tx;
    const float4 dh = e113_lt::unpack_fp16x4_to_f4_scaled(dh_fp16x4[off], inv_dh);
    const float4 x = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pre_nobias16x4[off], inv_pre), bv);
    const float4 dp = make_float4(
        c_silu_b1_scalar(x.x, dh.x), c_silu_b1_scalar(x.y, dh.y),
        c_silu_b1_scalar(x.z, dh.z), c_silu_b1_scalar(x.w, dh.w));
    max_dp = fmaxf(max_dp, e113_lt::f4_amax_val(dp));
    if constexpr (!kInitOnly) {
      max_dh = fmaxf(max_dh, e113_lt::f4_amax_val(dh));
      dp_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(dp, sc_dp);
      if (db1_4 != nullptr) acc = f4_add(acc, dp);
    }
  }

  if constexpr (kInitOnly) {
    c_finalize_init_slot_256(tid, max_dp, g_max_bits, retire_cnt, slot_dp);
  } else {
    if (db1_4 != nullptr) {
      __shared__ float4 smem[2][128];
      smem[ty][tx] = acc;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem[0][tx], smem[1][tx]);
        __threadfence();
      }
    }
    e113_lt::reduce_cta_amax_256(tid, max_dh, &slot_dh->next_amax_bits);
    e113_lt::reduce_cta_amax_256(tid, max_dp, &slot_dp->next_amax_bits);
    if (db1_4 != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 128, partials4, db1_4, retire_cnt);
    }
  }
}

template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_rev_silu_b2_colsum_delayed_fp16_kernel(
    const uint2* __restrict__ udp_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_udp,
    const uint2* __restrict__ dh_fp16x4,
    const float* __restrict__ dh_inv_s_ptr,
    const uint2* __restrict__ pre_nobias16x4,
    const float* __restrict__ pre_inv_s_ptr,
    const float4* __restrict__ b1_4,
    uint2* __restrict__ udh_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_udh,
    uint2* __restrict__ up_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_up,
    float4* __restrict__ partials4,
    float4* __restrict__ db1_4,
    uint32_t* __restrict__ retire_cnt,
    uint32_t* __restrict__ g_max_udh,
    uint32_t* __restrict__ g_max_up,
    const float* __restrict__ w2_inv_s,
    float* __restrict__ out_alpha_udy,
    const float* __restrict__ dy_inv_s,
    float* __restrict__ out_alpha_dw2,
    const float* __restrict__ w1_inv_s,
    float* __restrict__ out_alpha_unorm,
    const float* __restrict__ x_inv_s,
    float* __restrict__ out_alpha_dw1_b,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const float inv_udp = slot_udp->inv_scale;
  const float inv_dh = *dh_inv_s_ptr;
  const float inv_pre = *pre_inv_s_ptr;
  const float sc_udh = (!kInitOnly && slot_udh != nullptr) ? slot_udh->scale : 1.0f;
  const float sc_up = (!kInitOnly && slot_up != nullptr) ? slot_up->scale : 1.0f;

  if constexpr (!kInitOnly) {
    if (bid == 0 && tid == 0) {
      if (slot_udh != nullptr) {
        const float inv_udh = slot_udh->inv_scale;
        if (out_alpha_udy != nullptr && w2_inv_s != nullptr) *out_alpha_udy = inv_udh * (*w2_inv_s);
        if (out_alpha_dw2 != nullptr && dy_inv_s != nullptr) *out_alpha_dw2 = (*dy_inv_s) * inv_udh;
      }
      if (slot_up != nullptr) {
        const float inv_up = slot_up->inv_scale;
        if (out_alpha_unorm != nullptr && w1_inv_s != nullptr) *out_alpha_unorm = inv_up * (*w1_inv_s);
        if (out_alpha_dw1_b != nullptr && x_inv_s != nullptr) *out_alpha_dw1_b = inv_up * (*x_inv_s);
      }
    }
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;
  const float4 bv = b1_4[tx];

  float max_udp = 0.0f;
  float max_udh = 0.0f;
  float max_up = 0.0f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 2) {
    const int64_t off = static_cast<int64_t>(r) * 128 + tx;
    const float4 v = e113_lt::unpack_fp16x4_to_f4_scaled(udp_fp16x4[off], inv_udp);
    const float4 g = e113_lt::unpack_fp16x4_to_f4_scaled(dh_fp16x4[off], inv_dh);
    const float4 x = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pre_nobias16x4[off], inv_pre), bv);
    float4 up, udh;
    c_silu_b2_scalar<true, true>(x.x, g.x, v.x, up.x, udh.x);
    c_silu_b2_scalar<true, true>(x.y, g.y, v.y, up.y, udh.y);
    c_silu_b2_scalar<true, true>(x.z, g.z, v.z, up.z, udh.z);
    c_silu_b2_scalar<true, true>(x.w, g.w, v.w, up.w, udh.w);
    max_udh = fmaxf(max_udh, e113_lt::f4_amax_val(udh));
    max_up = fmaxf(max_up, e113_lt::f4_amax_val(up));
    if constexpr (!kInitOnly) {
      max_udp = fmaxf(max_udp, e113_lt::f4_amax_val(v));
      if (udh_fp16x4 != nullptr) udh_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(udh, sc_udh);
      if (up_fp16x4 != nullptr) up_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(up, sc_up);
      if (db1_4 != nullptr) acc = f4_add(acc, up);
    }
  }

  if constexpr (kInitOnly) {
    c_finalize_init_two_slots_256(tid, max_udh, g_max_udh, slot_udh, max_up, g_max_up, slot_up, retire_cnt);
  } else {
    if (db1_4 != nullptr) {
      __shared__ float4 smem[2][128];
      smem[ty][tx] = acc;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem[0][tx], smem[1][tx]);
        __threadfence();
      }
    }
    e113_lt::reduce_cta_amax_256(tid, max_udp, &slot_udp->next_amax_bits);
    if (udh_fp16x4 != nullptr && slot_udh != nullptr) {
      e113_lt::reduce_cta_amax_256(tid, max_udh, &slot_udh->next_amax_bits);
    }
    if (up_fp16x4 != nullptr && slot_up != nullptr) {
      e113_lt::reduce_cta_amax_256(tid, max_up, &slot_up->next_amax_bits);
    }
    if (db1_4 != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 128, partials4, db1_4, retire_cnt);
    }
  }
}

// -----------------------------------------------------------------------------
// CReverseMLPMK2 (Tier 1 TF32 & Tier 2 Single-Pass Delayed-Scale FP16)
// -----------------------------------------------------------------------------
class CReverseMLPMK2B1Node : public torch::autograd::Function<CReverseMLPMK2B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,       // 0
      const at::Tensor& x_s,        // 1 (FP32 in Tier 1; 2-byte x_fp16 in Tier 2)
      const at::Tensor& w1,         // 2
      const at::Tensor& b1,         // 3
      const at::Tensor& w2,         // 4
      const at::Tensor& pre_saved,  // 5 (detached)
      const at::Tensor& pre_inv_s,  // 6 (detached)
      const at::Tensor& x_inv_s,    // 7 (detached)
      int64_t mk2) {                // 8
    ctx->set_materialize_grads(false);
    const int dev = dy_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto d_res = dy_c.view_as(dy_c);

    if (mk2 == 2) {
      const int64_t rows = dy_c.size(0);
      const void* anchor = w1.const_data_ptr<float>();
      auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
      auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
      auto slot_dh = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_B1_Dh);
      auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_B1_Dp);

      const float* d_alpha_dh = nullptr;
      auto [dy_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          dy_c, false, anchor, kRoleMLP_B1_Dy, w2_ref.d_inv_s, &d_alpha_dh, nullptr, nullptr, slot_dh.scale_if_warm());
      (void)unused_db;
      auto dh_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
          dev, dy_fp16.ref(), w2_ref, anchor, kRoleMLP_B1_Dh, d_alpha_dh);

      auto dp_fp16 = at::empty({rows, 512}, dy_c.options().dtype(at::kHalf));
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_dx = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      if (rows > 0) {
        if (!slot_dp.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_silu_b1_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
              reinterpret_cast<const uint2*>(pre_saved.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              nullptr, slot_dp.d_slot, nullptr, nullptr, arena.alloc_retire_slot(), arena.alloc_amax_slot(),
              nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_dp.host_init_ptr = true;
        }
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_b1_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
            reinterpret_cast<const uint2*>(pre_saved.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(dp_fp16.data_ptr()), slot_dp.d_slot,
            nullptr, nullptr, nullptr, nullptr,
            w1_ref.d_inv_s, d_alpha_dx, nullptr, nullptr, static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(dev, slot_dp, nullptr, 0, 128, 128, stream);
      }

      e113_lt::ScaledFp16Ref dp_ref{dp_fp16.const_data_ptr(), rows, 512, 512, slot_dp.d_inv_s()};
      auto dx = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w1_ref, c10::nullopt, d_alpha_dx);
      ctx->save_for_backward({
          dy_fp16.data, dy_fp16.inv_s, x_s, x_inv_s, w1, b1, w2,
          pre_saved, pre_inv_s, dh_fp16.data, dh_fp16.inv_s, dp_fp16, slot_dp.inv_s_view});
      ctx->saved_data["mk2"] = 2;
      return {dx, d_res};
    }

    auto dh = e113_lt::lt_linear_bwd_dx(dy_c, w2);
    auto dp = c_silu_first_local(pre_saved, dh);
    auto dx = e113_lt::lt_linear_bwd_dx(dp, w1);
    ctx->save_for_backward({
        dy_c, at::Tensor(), x_s, at::Tensor(), w1, b1, w2,
        pre_saved, at::Tensor(), dh, at::Tensor(), dp, at::Tensor()});
    ctx->saved_data["mk2"] = mk2;
    return {dx, d_res};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_x = grads[0];
    const auto& u_res = grads[1];
    if (!u_x.defined() && !u_res.defined()) return variable_list(9);
    if (!u_x.defined()) {
      return {ctx->needs_input_grad(0) ? u_res : at::Tensor(),
              at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(),
              at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    const auto s = ctx->get_saved_variables();
    const int64_t mk2 = ctx->saved_data["mk2"].toInt();
    const int dev = u_x.get_device();
    const c10::cuda::CUDAGuard guard(dev);

    const bool need_dy = ctx->needs_input_grad(0);
    const bool need_x = ctx->needs_input_grad(1);
    const bool need_w1 = ctx->needs_input_grad(2);
    const bool need_b1 = ctx->needs_input_grad(3);
    const bool need_w2 = ctx->needs_input_grad(4);

    auto ux_c = prep_aligned16(u_x);
    c10::optional<at::Tensor> ures_opt = u_res.defined()
        ? c10::optional<at::Tensor>(prep_aligned16(u_res))
        : c10::nullopt;

    if (mk2 == 2) {
      const auto& dy_fp16_d = s[0];
      const auto& dy_inv_s = s[1];
      const auto& x_fp16_d = s[2];
      const auto& x_inv_s = s[3];
      const auto& w1 = s[4];
      const auto& b1 = s[5];
      const auto& w2 = s[6];
      const auto& pre_fp16_d = s[7];
      const auto& pre_inv_s = s[8];
      const auto& dh_fp16_d = s[9];
      const auto& dh_inv_s = s[10];
      const auto& dp_fp16_d = s[11];
      const auto& dp_inv_s = s[12];

      const int64_t rows = ux_c.size(0);
      const void* anchor = w1.const_data_ptr<float>();
      auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
      auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
      auto slot_udp = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_B2_Udp);
      auto slot_udh = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_B2_Udh);
      auto slot_up = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_B2_Up);

      e113_lt::ScaledFp16Ref dy_ref{dy_fp16_d.const_data_ptr(), rows, 256, 256, dy_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref x_ref{x_fp16_d.const_data_ptr(), rows, 512, 512, x_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref dp_ref{dp_fp16_d.const_data_ptr(), rows, 512, 512, dp_inv_s.const_data_ptr<float>()};

      const float* d_alpha_udp = nullptr;
      const float* d_alpha_dw1_a = nullptr;
      auto [ux_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          ux_c, false, anchor, kRoleMLP_B2_Ux,
          w1_ref.d_inv_s, &d_alpha_udp, dp_ref.d_inv_s, &d_alpha_dw1_a, slot_udp.scale_if_warm());
      (void)unused_db;
      auto udp_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, ux_fp16.ref(), w1_ref, anchor, kRoleMLP_B2_Udp, d_alpha_udp);
      at::Tensor dw1 = need_w1
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, ux_fp16.ref(), d_alpha_dw1_a)
          : at::Tensor();
      ux_fp16 = e113_lt::ScaledFp16Buf{};

      const bool want_udh = need_dy || need_w2;
      const bool want_up = need_x || need_w1;
      auto udh_fp16 = want_udh ? at::empty({rows, 512}, ux_c.options().dtype(at::kHalf)) : at::Tensor();
      auto up_fp16 = want_up ? at::empty({rows, 512}, ux_c.options().dtype(at::kHalf)) : at::Tensor();
      at::Tensor db1 = need_b1 ? at::zeros({512}, ux_c.options()) : at::Tensor();

      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_udy = arena.alloc_scalar();
      float* d_alpha_dw2 = arena.alloc_scalar();
      float* d_alpha_dx_b2 = arena.alloc_scalar();
      float* d_alpha_dw1_b = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

      if (rows > 0) {
        if ((!slot_udh.is_warm() && want_udh) || (!slot_up.is_warm() && want_up)) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_silu_b2_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(udp_fp16.data.const_data_ptr()), slot_udp.d_slot,
              reinterpret_cast<const uint2*>(dh_fp16_d.const_data_ptr()), dh_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              nullptr, (!slot_udh.is_warm() && want_udh) ? slot_udh.d_slot : nullptr,
              nullptr, (!slot_up.is_warm() && want_up) ? slot_up.d_slot : nullptr,
              nullptr, nullptr, arena.alloc_retire_slot(),
              (!slot_udh.is_warm() && want_udh) ? arena.alloc_amax_slot() : nullptr,
              (!slot_up.is_warm() && want_up) ? arena.alloc_amax_slot() : nullptr,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          if (want_udh) *slot_udh.host_init_ptr = true;
          if (want_up) *slot_up.host_init_ptr = true;
        }
        const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_b2_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(udp_fp16.data.const_data_ptr()), slot_udp.d_slot,
            reinterpret_cast<const uint2*>(dh_fp16_d.const_data_ptr()), dh_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            want_udh ? reinterpret_cast<uint2*>(udh_fp16.data_ptr()) : nullptr, slot_udh.d_slot,
            want_up ? reinterpret_cast<uint2*>(up_fp16.data_ptr()) : nullptr, slot_up.d_slot,
            need_b1 ? arena.partials_ptr() : nullptr,
            need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
            need_b1 ? arena.alloc_retire_slot() : nullptr,
            nullptr, nullptr,
            w2_ref.d_inv_s, d_alpha_udy, dy_ref.d_inv_s, d_alpha_dw2,
            w1_ref.d_inv_s, d_alpha_dx_b2, x_ref.d_inv_s, d_alpha_dw1_b,
            static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      udp_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref udh_ref{
          want_udh ? udh_fp16.const_data_ptr() : nullptr, rows, 512, 512, slot_udh.d_inv_s()};
      e113_lt::ScaledFp16Ref up_ref{
          want_up ? up_fp16.const_data_ptr() : nullptr, rows, 512, 512, slot_up.d_inv_s()};

      at::Tensor u_dy = need_dy
          ? e113_lt::lt_fp16_gemm_fwd_fp32(dev, udh_ref, w2_ref, c10::nullopt, ures_opt, d_alpha_udy)
          : at::Tensor();
      at::Tensor dw2 = need_w2
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_ref, udh_ref, d_alpha_dw2)
          : at::Tensor();
      udh_fp16 = at::Tensor();

      if (need_w1) {
        TORCH_CHECK(
            e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, up_ref, x_ref, dw1, /*accumulate=*/true, d_alpha_dw1_b),
            "lt_fp16_gemm_bwd_dw_fp32_out_impl accumulate failed");
      }
      at::Tensor d_x_b2 = need_x
          ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, up_ref, w1_ref, c10::nullopt, d_alpha_dx_b2)
          : at::Tensor();
      return {u_dy, d_x_b2, dw1, db1, dw2, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    const auto& dy_s = s[0];
    const auto& x = s[2];
    const auto& w1 = s[4];
    const auto& w2 = s[6];
    const auto& pre_s = s[7];
    const auto& dh_s = s[9];
    const auto& dp_s = s[11];

    auto u_dp = e113_lt::lt_linear_fwd(ux_c, w1);
    at::Tensor dw1 = need_w1
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_s, ux_c, true, false, c_col_sum_fp32))
        : at::Tensor();
    auto [u_p, u_dh] = c_silu_second_local(pre_s, dh_s, u_dp, (need_x || need_w1 || need_b1), (need_dy || need_w2));
    u_dp = at::Tensor();

    at::Tensor u_dy = need_dy ? e113_lt::lt_linear_fwd(u_dh, w2, c10::nullopt, ures_opt) : at::Tensor();
    at::Tensor dw2 = need_w2
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_s, u_dh, true, false, c_col_sum_fp32))
        : at::Tensor();
    u_dh = at::Tensor();

    at::Tensor db1 = need_b1 ? c_col_sum_fp32(u_p) : at::Tensor();
    if (need_w1) {
      auto x_c = x.contiguous();
      if (!e113_lt::lt_linear_bwd_dw_db_out_impl(u_p, x_c, dw1, nullptr, /*accumulate=*/true)) {
        dw1.addmm_(u_p.t(), x_c);
      }
    }
    at::Tensor d_x_b2 = need_x ? e113_lt::lt_linear_bwd_dx(u_p, w1) : at::Tensor();
    return {u_dy, d_x_b2, dw1, db1, dw2, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CReverseMLPMK2FwdNode : public torch::autograd::Function<CReverseMLPMK2FwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,         // 0
      const at::Tensor& w1,        // 1
      const at::Tensor& b1,        // 2
      const at::Tensor& w2,        // 3
      const at::Tensor& b2,        // 4
      const at::Tensor& residual) {// 5
    ctx->set_materialize_grads(false);
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto x_c = prep_aligned16(x);
    auto res_c = prep_aligned16(residual);
    const int mk2 = active_c_mk2_mode();

    if (mk2 == 2) {
      const int64_t rows = x_c.size(0);
      const void* anchor = w1.const_data_ptr<float>();
      auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
      auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
      auto slot_pre = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_F_PreNoBias);
      auto slot_hid = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_F_Hid);

      const float* d_alpha_w1 = nullptr;
      auto [x_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          x_c, false, anchor, kRoleMLP_F_X, w1_ref.d_inv_s, &d_alpha_w1, nullptr, nullptr, slot_pre.scale_if_warm());
      (void)unused_db;
      auto pre_nobias_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, x_fp16.ref(), w1_ref, anchor, kRoleMLP_F_PreNoBias, d_alpha_w1);

      auto hid_fp16 = at::empty({rows, 512}, x_c.options().dtype(at::kHalf));
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_w2 = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      if (rows > 0) {
        if (!slot_hid.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_silu_fwd_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(pre_nobias_fp16.data.const_data_ptr()), slot_pre.d_slot,
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              nullptr, slot_hid.d_slot, nullptr, nullptr,
              arena.alloc_amax_slot(), arena.alloc_retire_slot(), static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_hid.host_init_ptr = true;
        }
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_fwd_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(pre_nobias_fp16.data.const_data_ptr()), slot_pre.d_slot,
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(hid_fp16.data_ptr()), slot_hid.d_slot,
            w2_ref.d_inv_s, d_alpha_w2, nullptr, nullptr, static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(dev, slot_hid, nullptr, 0, 128, 128, stream);
      }

      e113_lt::ScaledFp16Ref hid_ref{hid_fp16.const_data_ptr(), rows, 512, 512, slot_hid.d_inv_s()};
      auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, hid_ref, w2_ref, b2, res_c, d_alpha_w2);
      ctx->save_for_backward({
          x_fp16.data, x_fp16.inv_s, w1, b1, w2,
          pre_nobias_fp16.data, pre_nobias_fp16.inv_s, hid_fp16, slot_hid.inv_s_view});
      ctx->saved_data["mk2"] = 2;
      return out;
    }

    auto pre = e113_lt::lt_linear_fwd(x_c, w1, b1);
    auto hidden = at::empty_like(pre);
    const int64_t total4 = pre.numel() / 4;
    if (total4 > 0) {
      const auto stream = at::cuda::getCurrentCUDAStream(dev);
      c_mk2_silu_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
          reinterpret_cast<float4*>(hidden.mutable_data_ptr<float>()),
          total4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto out = e113_lt::lt_linear_fwd(hidden, w2, b2, res_c);
    auto empty_aux = x_c.new_empty({0});
    ctx->save_for_backward({
        x_c, empty_aux, w1, b1, w2, pre, empty_aux, empty_aux, empty_aux});
    ctx->saved_data["mk2"] = (mk2 >= 1) ? mk2 : 1;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(6);
    const auto s = ctx->get_saved_variables();
    const auto& x_s = s[0];
    const auto& x_inv_s = s[1];
    const auto& w1 = s[2];
    const auto& b1 = s[3];
    const auto& w2 = s[4];
    const auto& pre_s = s[5];
    const auto& pre_inv_s = s[6];
    const auto& hid_s = s[7];
    const auto& hid_inv_s = s[8];
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const int dev = dy.get_device();
    const c10::cuda::CUDAGuard guard(dev);

    auto dy_c = prep_aligned16(dy);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_w1 = !in_b1 && ctx->needs_input_grad(1);
    const bool need_b1 = !in_b1 && ctx->needs_input_grad(2);
    const bool need_w2 = !in_b1 && ctx->needs_input_grad(3);
    const bool need_b2 = !in_b1 && ctx->needs_input_grad(4);
    const bool need_res = ctx->needs_input_grad(5);

    if (!at::GradMode::is_enabled()) {
      if (mk2 == 2) {
        const int64_t rows = dy_c.size(0);
        const void* anchor = w1.const_data_ptr<float>();
        auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
        auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
        auto slot_dh = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_Fin_Dh);
        auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleMLP_Fin_Dp);
        e113_lt::ScaledFp16Ref x_ref{x_s.const_data_ptr(), rows, 512, 512, x_inv_s.const_data_ptr<float>()};
        e113_lt::ScaledFp16Ref hid_ref{hid_s.const_data_ptr(), rows, 512, 512, hid_inv_s.const_data_ptr<float>()};

        const float* d_alpha_dh = nullptr;
        const float* d_alpha_dw2 = nullptr;
        auto [dy_fp16, db2] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_b2, anchor, kRoleMLP_Fin_Dy,
            w2_ref.d_inv_s, &d_alpha_dh, hid_ref.d_inv_s, &d_alpha_dw2, slot_dh.scale_if_warm());
        auto dh_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
            dev, dy_fp16.ref(), w2_ref, anchor, kRoleMLP_Fin_Dh, d_alpha_dh);
        at::Tensor dw2 = need_w2
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), hid_ref, d_alpha_dw2)
            : at::Tensor();
        dy_fp16 = e113_lt::ScaledFp16Buf{};

        auto dp_fp16 = at::empty({rows, 512}, dy_c.options().dtype(at::kHalf));
        at::Tensor db1 = need_b1 ? at::zeros({512}, dy_c.options()) : at::Tensor();
        auto& arena = e113_lt::get_dev_arena(dev);
        float* d_alpha_dx = arena.alloc_scalar();
        float* d_alpha_dw1 = arena.alloc_scalar();
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
        if (rows > 0) {
          if (!slot_dp.is_warm()) {
            const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
            c_rev_silu_b1_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
                reinterpret_cast<const uint2*>(pre_s.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
                reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
                nullptr, slot_dp.d_slot, nullptr, nullptr, arena.alloc_retire_slot(), arena.alloc_amax_slot(),
                nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            *slot_dp.host_init_ptr = true;
          }
          const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
          const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_silu_b1_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
              reinterpret_cast<const uint2*>(pre_s.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              reinterpret_cast<uint2*>(dp_fp16.data_ptr()), slot_dp.d_slot,
              need_b1 ? arena.partials_ptr() : nullptr,
              need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
              need_b1 ? arena.alloc_retire_slot() : nullptr,
              nullptr, w1_ref.d_inv_s, d_alpha_dx, x_ref.d_inv_s, d_alpha_dw1, static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        dh_fp16 = e113_lt::ScaledFp16Buf{};

        e113_lt::ScaledFp16Ref dp_ref{dp_fp16.const_data_ptr(), rows, 512, 512, slot_dp.d_inv_s()};
        at::Tensor dw1 = need_w1 ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, x_ref, d_alpha_dw1) : at::Tensor();
        at::Tensor dx = need_x ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w1_ref, c10::nullopt, d_alpha_dx) : at::Tensor();
        return {dx, dw1, db1, dw2, db2, need_res ? dy_c : at::Tensor()};
      }

      auto dh = e113_lt::lt_linear_bwd_dx(dy_c, w2);
      auto dp = c_silu_first_local(pre_s, dh);
      dh = at::Tensor();
      at::Tensor hidden_recomp;
      if (need_w2) {
        hidden_recomp = at::empty_like(pre_s);
        const int64_t total4 = pre_s.numel() / 4;
        if (total4 > 0) {
          const auto stream = at::cuda::getCurrentCUDAStream(dev);
          c_mk2_silu_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(pre_s.const_data_ptr<float>()),
              reinterpret_cast<float4*>(hidden_recomp.mutable_data_ptr<float>()),
              total4);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
      }
      auto [dw2, db2] = e113_lt::lt_linear_bwd_dw_db(dy_c, hidden_recomp, need_w2, need_b2, c_col_sum_fp32);
      hidden_recomp = at::Tensor();
      auto [dw1, db1] = e113_lt::lt_linear_bwd_dw_db(dp, x_s.contiguous(), need_w1, need_b1, c_col_sum_fp32);
      auto dx = need_x ? e113_lt::lt_linear_bwd_dx(dp, w1) : at::Tensor();
      return {dx, dw1, db1, dw2, db2, need_res ? dy_c : at::Tensor()};
    }

    auto outs = CReverseMLPMK2B1Node::apply(dy_c, x_s, w1, b1, w2, pre_s, pre_inv_s, x_inv_s, mk2);
    return {
        need_x ? outs[0] : at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        need_res ? outs[1] : at::Tensor()};
  }
};

at::Tensor c_reverse_mlp_residual_mk2_autograd(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    const at::Tensor& residual) {
  return CReverseMLPMK2FwdNode::apply(x, w1, b1, w2, b2, residual);
}

// -----------------------------------------------------------------------------
// CReverseFusionFullMK2 (Fuses ReversePrepare + LayerNorm(512) + ReverseMLP,
// 0 [E, 512] packed HBM buffers, 100% 2-byte Scaled-FP16 GEMMs across F+B1+B2)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float4 c_gather_rev_pair_f4(
    const float4* __restrict__ src4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    int r,
    int tx) {  // tx in 0..127
  if (tx < 64) {
    return (cutoff[r] > 0.0f)
        ? src4[static_cast<int64_t>(r) * 64 + tx]
        : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const bool is_v = valid[r];
  const int64_t opp = is_v ? reverse[r] : 0;
  return (is_v && cutoff[opp] > 0.0f)
      ? src4[opp * 64 + (tx - 64)]
      : make_float4(0.f, 0.f, 0.f, 0.f);
}

__global__ __launch_bounds__(256) void c_rev_prep_ln_fwd_fp16_kernel(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float4* __restrict__ ln_b4,
    const float* __restrict__ ln_scales,  // [0]=scale, [1]=inv_scale
    const float* __restrict__ w1_inv_s,
    const float* __restrict__ next_pre_scale,
    float* __restrict__ out_alpha_w1,
    float4* __restrict__ residual4,
    uint2* __restrict__ normed_fp16x4,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows,
    float eps) {
  const int tid = threadIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const float sc = ln_scales[0];

  if (blockIdx.x == 0 && tid == 0 && out_alpha_w1 != nullptr) {
    const float ps = (next_pre_scale != nullptr) ? (*next_pre_scale) : 1.0f;
    *out_alpha_w1 = ps * ln_scales[1] * (*w1_inv_s);
  }

  const float4 gw = ln_w4[tx];
  const float4 gb = ln_b4[tx];
  __shared__ float sSum[2][4];
  __shared__ float sVar[2][4];

  for (int base_r = blockIdx.x * 2; base_r < rows; base_r += gridDim.x * 2) {
    const int r = base_r + ty;
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    float s = 0.0f;
    if (r < rows) {
      xv = c_gather_rev_pair_f4(edges4, cutoff, reverse, valid, r, tx);
      if (tx < 64) {
        const int64_t roff = static_cast<int64_t>(r) * 64 + tx;
        residual4[roff] = f4_add(baseline4[roff], xv);
      }
      s = f4_sum(xv);
    }
    s = warp_reduce_sum(s);
    if ((tx & 31) == 0) sSum[ty][tx >> 5] = s;
    __syncthreads();

    float mu = 0.0f;
    float v = 0.0f;
    float4 d = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < rows) {
      mu = __fmul_rn(__fadd_rn(__fadd_rn(sSum[ty][0], sSum[ty][1]), __fadd_rn(sSum[ty][2], sSum[ty][3])), 1.0f / 512.0f);
      d = make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu));
      v = __fmaf_rn(d.x, d.x, __fmaf_rn(d.y, d.y, __fmaf_rn(d.z, d.z, __fmul_rn(d.w, d.w))));
    }
    v = warp_reduce_sum(v);
    if ((tx & 31) == 0) sVar[ty][tx >> 5] = v;
    __syncthreads();

    if (r < rows) {
      const float var = __fmul_rn(__fadd_rn(__fadd_rn(sVar[ty][0], sVar[ty][1]), __fadd_rn(sVar[ty][2], sVar[ty][3])), 1.0f / 512.0f);
      const float rstd = __fdiv_rn(1.0f, sqrtf(__fadd_rn(var, eps)));
      if (tx == 0) {
        mean_out[r] = mu;
        rstd_out[r] = rstd;
      }
      const float4 y = f4_add(f4_mul(f4_scale(d, rstd), gw), gb);
      normed_fp16x4[static_cast<int64_t>(r) * 128 + tx] = e113_lt::pack_f4_to_fp16x4_scaled(y, sc);
    }
    __syncthreads();
  }
}

template <bool kAccumDx>
__global__ __launch_bounds__(256) void c_rev_ln_b1_partials_kernel(
    const float4* __restrict__ dnorm4,
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float4* __restrict__ dpacked4,
    float4* __restrict__ partials_wb4,  // [num_ctas, 256]: [0..127]=dw, [128..255]=db
    float4* __restrict__ d_ln_w4,
    float4* __restrict__ d_ln_b4,
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const float4 gw = ln_w4[tx];
  const bool want_wb = (partials_wb4 != nullptr || d_ln_w4 != nullptr || d_ln_b4 != nullptr);

  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_db = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float sM1[2][4];
  __shared__ float sM2[2][4];

  const int row_step = static_cast<int>(gridDim.x) * 2;
  for (int base_r = bid * 2; base_r < rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xhat = make_float4(0.f, 0.f, 0.f, 0.f);
    float rstd = 0.0f;
    float m1 = 0.0f, m2 = 0.0f;
    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      dy = dnorm4[off];
      const float4 xv = c_gather_rev_pair_f4(edges4, cutoff, reverse, valid, r, tx);
      const float mu = mean_in[r];
      rstd = rstd_in[r];
      xhat = f4_scale(make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu)), rstd);
      if (want_wb) {
        acc_db = f4_add(acc_db, dy);
        acc_dw = f4_add(acc_dw, f4_mul(dy, xhat));
      }
      g = f4_mul(dy, gw);
      m1 = f4_sum(g);
      m2 = f4_sum(f4_mul(g, xhat));
    }
    m1 = warp_reduce_sum(m1);
    m2 = warp_reduce_sum(m2);
    if ((tx & 31) == 0) {
      sM1[ty][tx >> 5] = m1;
      sM2[ty][tx >> 5] = m2;
    }
    __syncthreads();

    if (r < rows && dpacked4 != nullptr) {
      const float rm1 = __fmul_rn(__fadd_rn(__fadd_rn(sM1[ty][0], sM1[ty][1]), __fadd_rn(sM1[ty][2], sM1[ty][3])), 1.0f / 512.0f);
      const float rm2 = __fmul_rn(__fadd_rn(__fadd_rn(sM2[ty][0], sM2[ty][1]), __fadd_rn(sM2[ty][2], sM2[ty][3])), 1.0f / 512.0f);
      const float4 g_bar = make_float4(
          __fsub_rn(__fsub_rn(g.x, rm1), __fmul_rn(rm2, xhat.x)),
          __fsub_rn(__fsub_rn(g.y, rm1), __fmul_rn(rm2, xhat.y)),
          __fsub_rn(__fsub_rn(g.z, rm1), __fmul_rn(rm2, xhat.z)),
          __fsub_rn(__fsub_rn(g.w, rm1), __fmul_rn(rm2, xhat.w)));
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      const float4 dx = f4_scale(g_bar, rstd);
      dpacked4[off] = kAccumDx ? f4_add(dpacked4[off], dx) : dx;
    }
    __syncthreads();
  }

  if (want_wb) {
    __shared__ float4 smem_w[2][128];
    __shared__ float4 smem_b[2][128];
    smem_w[ty][tx] = acc_dw;
    smem_b[ty][tx] = acc_db;
    __syncthreads();
    if (partials_wb4 != nullptr) {
      if (ty == 0) {
        partials_wb4[static_cast<int64_t>(bid) * 256 + tx] = f4_add(smem_w[0][tx], smem_w[1][tx]);
        partials_wb4[static_cast<int64_t>(bid) * 256 + 128 + tx] = f4_add(smem_b[0][tx], smem_b[1][tx]);
        if (retire_cnt != nullptr) __threadfence();
      }
      if (retire_cnt != nullptr) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
          s_is_last = (atomicAdd(retire_cnt, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last != 0) {
          float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int b = 0; b < static_cast<int>(gridDim.x); ++b) {
            sum = f4_add(sum, partials_wb4[static_cast<int64_t>(b) * 256 + tid]);
          }
          if (tid < 128) {
            if (d_ln_w4 != nullptr) {
              d_ln_w4[tid] = kAccumDx ? f4_add(d_ln_w4[tid], sum) : sum;
            }
          } else {
            if (d_ln_b4 != nullptr) {
              d_ln_b4[tid - 128] = sum;
            }
          }
          if (tid == 0) *retire_cnt = 0u;
        }
      }
    } else if (ty == 0 && bid * 2 < rows) {
      if (d_ln_w4 != nullptr) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(d_ln_w4), tx, f4_add(smem_w[0][tx], smem_w[1][tx]));
      }
      if (d_ln_b4 != nullptr) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(d_ln_b4), tx, f4_add(smem_b[0][tx], smem_b[1][tx]));
      }
    }
  }
}

template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_rev_ln_b2_pack_udnorm_kernel(
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_baseline4,  // optional
    const float4* __restrict__ dnorm4,
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float4* __restrict__ u_res_total4,       // optional [rows, 256]
    uint2* __restrict__ udnorm_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_udnorm,
    float4* __restrict__ u_x_ln4,            // optional [rows, 512]
    float4* __restrict__ partials_dw4,       // optional [num_ctas, 128]
    float4* __restrict__ d_ln_w_b2_4,        // optional [128]
    uint32_t* __restrict__ retire_cnt,
    uint32_t* __restrict__ g_max_bits,
    const float* __restrict__ w1_inv_s,
    const float* __restrict__ next_udp_scale,
    float* __restrict__ out_alpha_udp,
    const float* __restrict__ dp_inv_s,
    float* __restrict__ out_alpha_dw1_a,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const float4 gw = ln_w4[tx];
  const float sc_ud = kInitOnly ? 1.0f : slot_udnorm->scale;

  if constexpr (!kInitOnly) {
    if (bid == 0 && tid == 0) {
      const float inv_ud = slot_udnorm->inv_scale;
      if (out_alpha_udp != nullptr && w1_inv_s != nullptr) {
        const float us = (next_udp_scale != nullptr) ? (*next_udp_scale) : 1.0f;
        *out_alpha_udp = us * inv_ud * (*w1_inv_s);
      }
      if (out_alpha_dw1_a != nullptr && dp_inv_s != nullptr) {
        *out_alpha_dw1_a = (*dp_inv_s) * inv_ud;
      }
    }
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;

  float max_ud = 0.0f;
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float sU1[2][4], sU2[2][4], sM1[2][4], sM2[2][4], sUG[2][4];

  for (int base_r = r_begin; base_r < r_end; base_r += 2) {
    const int r = base_r + ty;
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xhat = make_float4(0.f, 0.f, 0.f, 0.f);
    float rstd = 0.0f;
    float u1 = 0.f, u2 = 0.f, m1 = 0.f, m2 = 0.f, mug = 0.f;

    if (r < r_end) {
      u = c_gather_rev_pair_f4(u_edges4, cutoff, reverse, valid, r, tx);
      if constexpr (!kInitOnly) {
        if (u_res_total4 != nullptr && tx < 64) {
          const int64_t roff = static_cast<int64_t>(r) * 64 + tx;
          u_res_total4[roff] = (u_baseline4 != nullptr) ? f4_add(u_baseline4[roff], u) : u;
        }
      }
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      dy = dnorm4[off];
      const float4 xv = c_gather_rev_pair_f4(edges4, cutoff, reverse, valid, r, tx);
      const float mu = mean_in[r];
      rstd = rstd_in[r];
      xhat = f4_scale(make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu)), rstd);
      g = f4_mul(dy, gw);
      u1 = f4_sum(u);
      u2 = f4_sum(f4_mul(u, xhat));
      m1 = f4_sum(g);
      m2 = f4_sum(f4_mul(g, xhat));
      mug = f4_sum(f4_mul(u, g));
    }
    u1 = warp_reduce_sum(u1);
    u2 = warp_reduce_sum(u2);
    m1 = warp_reduce_sum(m1);
    m2 = warp_reduce_sum(m2);
    mug = warp_reduce_sum(mug);
    if ((tx & 31) == 0) {
      const int wid = tx >> 5;
      sU1[ty][wid] = u1; sU2[ty][wid] = u2;
      sM1[ty][wid] = m1; sM2[ty][wid] = m2;
      sUG[ty][wid] = mug;
    }
    __syncthreads();

    if (r < r_end) {
      const float ru1 = __fmul_rn(__fadd_rn(__fadd_rn(sU1[ty][0], sU1[ty][1]), __fadd_rn(sU1[ty][2], sU1[ty][3])), 1.0f / 512.0f);
      const float ru2 = __fmul_rn(__fadd_rn(__fadd_rn(sU2[ty][0], sU2[ty][1]), __fadd_rn(sU2[ty][2], sU2[ty][3])), 1.0f / 512.0f);
      const float rm1 = __fmul_rn(__fadd_rn(__fadd_rn(sM1[ty][0], sM1[ty][1]), __fadd_rn(sM1[ty][2], sM1[ty][3])), 1.0f / 512.0f);
      const float rm2 = __fmul_rn(__fadd_rn(__fadd_rn(sM2[ty][0], sM2[ty][1]), __fadd_rn(sM2[ty][2], sM2[ty][3])), 1.0f / 512.0f);
      const float rmug = __fmul_rn(__fadd_rn(__fadd_rn(sUG[ty][0], sUG[ty][1]), __fadd_rn(sUG[ty][2], sUG[ty][3])), 1.0f / 512.0f);

      const float4 u_bar = make_float4(
          __fsub_rn(__fsub_rn(u.x, ru1), __fmul_rn(ru2, xhat.x)),
          __fsub_rn(__fsub_rn(u.y, ru1), __fmul_rn(ru2, xhat.y)),
          __fsub_rn(__fsub_rn(u.z, ru1), __fmul_rn(ru2, xhat.z)),
          __fsub_rn(__fsub_rn(u.w, ru1), __fmul_rn(ru2, xhat.w)));
      const float4 u_tilde = f4_scale(u_bar, rstd);
      const float4 udn = f4_mul(u_tilde, gw);
      max_ud = fmaxf(max_ud, e113_lt::f4_amax_val(udn));

      if constexpr (!kInitOnly) {
        const int64_t off = static_cast<int64_t>(r) * 128 + tx;
        udnorm_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(udn, sc_ud);
        if (d_ln_w_b2_4 != nullptr) {
          acc_dw = f4_add(acc_dw, f4_mul(u_tilde, dy));
        }
        if (u_x_ln4 != nullptr) {
          const float4 g_bar = make_float4(
              __fsub_rn(__fsub_rn(g.x, rm1), __fmul_rn(rm2, xhat.x)),
              __fsub_rn(__fsub_rn(g.y, rm1), __fmul_rn(rm2, xhat.y)),
              __fsub_rn(__fsub_rn(g.z, rm1), __fmul_rn(rm2, xhat.z)),
              __fsub_rn(__fsub_rn(g.w, rm1), __fmul_rn(rm2, xhat.w)));
          const float s_term = __fsub_rn(__fsub_rn(rmug, __fmul_rn(ru1, rm1)), __fmul_rn(ru2, rm2));
          const float neg_rstd2 = -__fmul_rn(rstd, rstd);
          u_x_ln4[off] = f4_scale(
              f4_add(f4_add(f4_scale(u_bar, rm2), f4_scale(g_bar, ru2)), f4_scale(xhat, s_term)),
              neg_rstd2);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kInitOnly) {
    c_finalize_init_slot_256(tid, max_ud, g_max_bits, retire_cnt, slot_udnorm);
  } else {
    if (d_ln_w_b2_4 != nullptr) {
      __shared__ float4 smem_dw[2][128];
      smem_dw[ty][tx] = acc_dw;
      __syncthreads();
      if (ty == 0) {
        partials_dw4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem_dw[0][tx], smem_dw[1][tx]);
        __threadfence();
      }
    }
    e113_lt::reduce_cta_amax_256(tid, max_ud, &slot_udnorm->next_amax_bits);
    if (d_ln_w_b2_4 != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 128, partials_dw4, d_ln_w_b2_4, retire_cnt);
    }
  }
}

__global__ __launch_bounds__(128, 8) void c_rev_prep_ln_fwd_fp32_kernel(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float4* __restrict__ ln_b4,
    float4* __restrict__ residual4,
    float4* __restrict__ normed4,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows,
    float eps) {
  const int tid = threadIdx.x;  // 0..127
  const int half = tid >> 6;    // 0 or 1
  const int col = tid & 63;     // 0..63
  const int wid = tid >> 5;     // 0..3
  const float4 w_self = ln_w4[tid];
  const float4 b_self = ln_b4[tid];
  const float4 w_swap = ln_w4[tid ^ 64];
  const float4 b_swap = ln_b4[tid ^ 64];
  __shared__ float sSum[4];
  __shared__ float sVar[4];

  for (int owner = static_cast<int>(blockIdx.x); owner < rows; owner += static_cast<int>(gridDim.x)) {
    const bool raw_exists = valid[owner];
    const int raw_mate = raw_exists ? static_cast<int>(reverse[owner]) : owner;
    const bool exists = raw_exists && (raw_mate >= 0) && (raw_mate < rows);
    const int mate = exists ? raw_mate : owner;
    const bool sym_pair = exists && (mate != owner) && valid[mate] && (static_cast<int>(reverse[mate]) == owner);
    if (sym_pair && mate < owner) continue;
    const bool distinct = sym_pair;
    const int row = (half == 0) ? owner : mate;
    const bool read = (half == 0 || exists) && (cutoff[row] > 0.0f);
    const float4 xv = read
        ? edges4[static_cast<int64_t>(row) * 64 + col]
        : make_float4(0.f, 0.f, 0.f, 0.f);

    if (half == 0 || distinct) {
      const int64_t roff = static_cast<int64_t>(row) * 64 + col;
      residual4[roff] = f4_add(baseline4[roff], xv);
    }

    const float s = warp_reduce_sum(f4_sum(xv));
    if ((tid & 31) == 0) sSum[wid] = s;
    __syncthreads();

    const float mu = __fmul_rn(
        __fadd_rn(__fadd_rn(sSum[0], sSum[1]), __fadd_rn(sSum[2], sSum[3])),
        1.0f / 512.0f);
    const float4 d = make_float4(
        __fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu));
    const float v = warp_reduce_sum(
        __fmaf_rn(d.x, d.x, __fmaf_rn(d.y, d.y, __fmaf_rn(d.z, d.z, __fmul_rn(d.w, d.w)))));
    if ((tid & 31) == 0) sVar[wid] = v;
    __syncthreads();

    const float var = __fmul_rn(
        __fadd_rn(__fadd_rn(sVar[0], sVar[1]), __fadd_rn(sVar[2], sVar[3])),
        1.0f / 512.0f);
    const float rstd = __fdiv_rn(1.0f, sqrtf(__fadd_rn(var, eps)));
    const float4 xhat = f4_scale(d, rstd);

    normed4[static_cast<int64_t>(owner) * 128 + tid] = f4_add(f4_mul(xhat, w_self), b_self);
    if (tid == 0) {
      mean_out[owner] = mu;
      rstd_out[owner] = rstd;
    }
    if (distinct) {
      normed4[static_cast<int64_t>(mate) * 128 + (tid ^ 64)] = f4_add(f4_mul(xhat, w_swap), b_swap);
      if (tid == 64) {
        mean_out[mate] = mu;
        rstd_out[mate] = rstd;
      }
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void c_rev_silu_b1_colsum_fp32_kernel(
    const float4* __restrict__ dh4,
    const float4* __restrict__ pre4,
    float4* __restrict__ hid_out4,  // optional [rows, 512]
    float4* __restrict__ dp4,
    float4* __restrict__ partials4,
    float4* __restrict__ db1_4,
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 2) {
    const int64_t off = static_cast<int64_t>(r) * 128 + tx;
    const float4 dh = dh4[off];
    const float4 x = pre4[off];
    if (hid_out4 != nullptr) {
      hid_out4[off] = make_float4(c_mk2_silu_f(x.x), c_mk2_silu_f(x.y), c_mk2_silu_f(x.z), c_mk2_silu_f(x.w));
    }
    const float4 dp = make_float4(
        c_silu_b1_scalar(x.x, dh.x), c_silu_b1_scalar(x.y, dh.y),
        c_silu_b1_scalar(x.z, dh.z), c_silu_b1_scalar(x.w, dh.w));
    dp4[off] = dp;
    if (db1_4 != nullptr) acc = f4_add(acc, dp);
  }
  if (db1_4 != nullptr) {
    __shared__ float4 smem[2][128];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem[0][tx], smem[1][tx]);
      __threadfence();
    }
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 128, partials4, db1_4, retire_cnt);
  }
}

__global__ __launch_bounds__(256) void c_rev_silu_b2_colsum_fp32_kernel(
    const float4* __restrict__ udp4,
    const float4* __restrict__ dh4,
    const float4* __restrict__ pre4,
    float4* __restrict__ udh4,  // optional [rows, 512]
    float4* __restrict__ up4,   // optional [rows, 512]
    float4* __restrict__ partials4,
    float4* __restrict__ db1_4,
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 2) {
    const int64_t off = static_cast<int64_t>(r) * 128 + tx;
    const float4 v = udp4[off];
    const float4 g = dh4[off];
    const float4 x = pre4[off];
    float4 up, udh;
    c_silu_b2_scalar<true, true>(x.x, g.x, v.x, up.x, udh.x);
    c_silu_b2_scalar<true, true>(x.y, g.y, v.y, up.y, udh.y);
    c_silu_b2_scalar<true, true>(x.z, g.z, v.z, up.z, udh.z);
    c_silu_b2_scalar<true, true>(x.w, g.w, v.w, up.w, udh.w);
    if (udh4 != nullptr) udh4[off] = udh;
    if (up4 != nullptr) up4[off] = up;
    if (db1_4 != nullptr) acc = f4_add(acc, up);
  }
  if (db1_4 != nullptr) {
    __shared__ float4 smem[2][128];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem[0][tx], smem[1][tx]);
      __threadfence();
    }
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 128, partials4, db1_4, retire_cnt);
  }
}

__global__ __launch_bounds__(256) void c_rev_ln_b2_fp32_kernel(
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_baseline4,  // optional
    const float4* __restrict__ dnorm4,
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float4* __restrict__ u_res_total4,       // optional [rows, 256]
    float4* __restrict__ udnorm4,            // [rows, 512]
    float4* __restrict__ u_x_ln4,            // optional [rows, 512]
    float4* __restrict__ partials_dw4,       // optional [num_ctas, 128]
    float4* __restrict__ d_ln_w_b2_4,        // optional [128]
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 127;
  const int ty = tid >> 7;
  const float4 gw = ln_w4[tx];
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float sU1[2][4], sU2[2][4], sM1[2][4], sM2[2][4], sUG[2][4];

  const int row_step = static_cast<int>(gridDim.x) * 2;
  for (int base_r = bid * 2; base_r < rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xhat = make_float4(0.f, 0.f, 0.f, 0.f);
    float rstd = 0.0f;
    float u1 = 0.f, u2 = 0.f, m1 = 0.f, m2 = 0.f, mug = 0.f;

    if (r < rows) {
      u = c_gather_rev_pair_f4(u_edges4, cutoff, reverse, valid, r, tx);
      if (u_res_total4 != nullptr && tx < 64) {
        const int64_t roff = static_cast<int64_t>(r) * 64 + tx;
        u_res_total4[roff] = (u_baseline4 != nullptr) ? f4_add(u_baseline4[roff], u) : u;
      }
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      dy = dnorm4[off];
      const float4 xv = c_gather_rev_pair_f4(edges4, cutoff, reverse, valid, r, tx);
      const float mu = mean_in[r];
      rstd = rstd_in[r];
      xhat = f4_scale(make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu)), rstd);
      g = f4_mul(dy, gw);
      u1 = f4_sum(u);
      u2 = f4_sum(f4_mul(u, xhat));
      m1 = f4_sum(g);
      m2 = f4_sum(f4_mul(g, xhat));
      mug = f4_sum(f4_mul(u, g));
    }
    u1 = warp_reduce_sum(u1);
    u2 = warp_reduce_sum(u2);
    m1 = warp_reduce_sum(m1);
    m2 = warp_reduce_sum(m2);
    mug = warp_reduce_sum(mug);
    if ((tx & 31) == 0) {
      const int wid = tx >> 5;
      sU1[ty][wid] = u1; sU2[ty][wid] = u2;
      sM1[ty][wid] = m1; sM2[ty][wid] = m2;
      sUG[ty][wid] = mug;
    }
    __syncthreads();

    if (r < rows) {
      const float ru1 = __fmul_rn(__fadd_rn(__fadd_rn(sU1[ty][0], sU1[ty][1]), __fadd_rn(sU1[ty][2], sU1[ty][3])), 1.0f / 512.0f);
      const float ru2 = __fmul_rn(__fadd_rn(__fadd_rn(sU2[ty][0], sU2[ty][1]), __fadd_rn(sU2[ty][2], sU2[ty][3])), 1.0f / 512.0f);
      const float rm1 = __fmul_rn(__fadd_rn(__fadd_rn(sM1[ty][0], sM1[ty][1]), __fadd_rn(sM1[ty][2], sM1[ty][3])), 1.0f / 512.0f);
      const float rm2 = __fmul_rn(__fadd_rn(__fadd_rn(sM2[ty][0], sM2[ty][1]), __fadd_rn(sM2[ty][2], sM2[ty][3])), 1.0f / 512.0f);
      const float rmug = __fmul_rn(__fadd_rn(__fadd_rn(sUG[ty][0], sUG[ty][1]), __fadd_rn(sUG[ty][2], sUG[ty][3])), 1.0f / 512.0f);

      const float4 u_bar = make_float4(
          __fsub_rn(__fsub_rn(u.x, ru1), __fmul_rn(ru2, xhat.x)),
          __fsub_rn(__fsub_rn(u.y, ru1), __fmul_rn(ru2, xhat.y)),
          __fsub_rn(__fsub_rn(u.z, ru1), __fmul_rn(ru2, xhat.z)),
          __fsub_rn(__fsub_rn(u.w, ru1), __fmul_rn(ru2, xhat.w)));
      const float4 u_tilde = f4_scale(u_bar, rstd);
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      udnorm4[off] = f4_mul(u_tilde, gw);
      if (d_ln_w_b2_4 != nullptr) {
        acc_dw = f4_add(acc_dw, f4_mul(u_tilde, dy));
      }
      if (u_x_ln4 != nullptr) {
        const float4 g_bar = make_float4(
            __fsub_rn(__fsub_rn(g.x, rm1), __fmul_rn(rm2, xhat.x)),
            __fsub_rn(__fsub_rn(g.y, rm1), __fmul_rn(rm2, xhat.y)),
            __fsub_rn(__fsub_rn(g.z, rm1), __fmul_rn(rm2, xhat.z)),
            __fsub_rn(__fsub_rn(g.w, rm1), __fmul_rn(rm2, xhat.w)));
        const float s_term = __fsub_rn(__fsub_rn(rmug, __fmul_rn(ru1, rm1)), __fmul_rn(ru2, rm2));
        const float neg_rstd2 = -__fmul_rn(rstd, rstd);
        u_x_ln4[off] = f4_scale(
            f4_add(f4_add(f4_scale(u_bar, rm2), f4_scale(g_bar, ru2)), f4_scale(xhat, s_term)),
            neg_rstd2);
      }
    }
    __syncthreads();
  }

  if (d_ln_w_b2_4 != nullptr || partials_dw4 != nullptr) {
    __shared__ float4 smem_dw[2][128];
    smem_dw[ty][tx] = acc_dw;
    __syncthreads();
    if (partials_dw4 != nullptr) {
      if (ty == 0) {
        partials_dw4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem_dw[0][tx], smem_dw[1][tx]);
        if (retire_cnt != nullptr) __threadfence();
      }
      if (retire_cnt != nullptr) {
        e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 128, partials_dw4, d_ln_w_b2_4, retire_cnt);
      }
    } else if (ty == 0 && bid * 2 < rows) {
      e113_lt::f4_atomic_add(reinterpret_cast<float*>(d_ln_w_b2_4), tx, f4_add(smem_dw[0][tx], smem_dw[1][tx]));
    }
  }
}

struct CRevPrepTier1Slot {
  at::Tensor u_x_ln;
  at::Tensor d_ln_w_b2;
  bool final_done = false;
};

inline at::Tensor make_c_rev_prep_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CRevPrepTier1Slot>(std::make_shared<CRevPrepTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CRevPrepTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CRevPrepTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CRevPrepTier1Slot& get_c_rev_prep_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CRevPrepTier1Slot>*>(handle.data_ptr());
}

class CReversePrepLNB1Node : public torch::autograd::Function<CReversePrepLNB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dnorm_c,    // 0: [rows, 512]
      const at::Tensor& dres_c,     // 1: [rows, 256]
      const at::Tensor& edges_c,    // 2: [rows, 256]
      const at::Tensor& cutoff,     // 3: [rows]
      const at::Tensor& reverse,    // 4: [rows] int64
      const at::Tensor& valid,      // 5: [rows] bool
      const at::Tensor& ln_w,       // 6: [512]
      const at::Tensor& mean,       // 7: [rows]
      const at::Tensor& rstd,       // 8: [rows]
      const at::Tensor& slot_handle) {
    ctx->set_materialize_grads(false);
    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    auto dpacked = at::empty({rows, 512}, edges_c.options());
    if (rows > 0) {
      const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      c_rev_ln_b1_partials_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(dnorm_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
          reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()),
          nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto d_edges = c_reverse_transpose_w256(dpacked, dres_c, cutoff, reverse, valid);
    dpacked = at::Tensor();
    auto d_baseline = dres_c.view_as(dres_c);
    ctx->save_for_backward({dnorm_c, edges_c, cutoff, reverse, valid, ln_w, mean, rstd});
    ctx->saved_data["slot"] = slot_handle;
    return {d_edges, d_baseline};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_edges = grads[0];
    const auto& u_baseline = grads[1];
    if (!u_edges.defined() && !u_baseline.defined()) return variable_list(10);
    const bool need_dnorm = ctx->needs_input_grad(0);
    const bool need_dres  = ctx->needs_input_grad(1);
    const bool need_edges = ctx->needs_input_grad(2);
    const bool need_ln_w  = ctx->needs_input_grad(6);

    if (!u_edges.defined()) {
      variable_list out(10);
      if (need_dres) out[1] = u_baseline;
      return out;
    }

    const auto s = ctx->get_saved_variables();
    const auto& dnorm_c = s[0];
    const auto& edges_c = s[1];
    const auto& cutoff  = s[2];
    const auto& reverse = s[3];
    const auto& valid   = s[4];
    const auto& ln_w    = s[5];
    const auto& mean    = s[6];
    const auto& rstd    = s[7];
    auto& slot = get_c_rev_prep_tier1_slot(ctx->saved_data["slot"].toTensor());

    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    auto u_edges_c = prep_aligned16(u_edges);
    at::Tensor u_base_c = (need_dres && u_baseline.defined()) ? prep_aligned16(u_baseline) : at::Tensor();
    at::Tensor grad_dres = need_dres ? at::empty({rows, 256}, edges_c.options()) : at::Tensor();
    auto grad_dnorm = at::empty({rows, 512}, edges_c.options());
    at::Tensor u_x_ln = need_edges ? at::empty({rows, 512}, edges_c.options()) : at::Tensor();
    at::Tensor d_ln_w = need_ln_w ? at::empty({512}, edges_c.options()) : at::Tensor();

    if (rows > 0) {
      const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      float4* partials4 = need_ln_w
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream).partials.data_ptr<float>())
          : nullptr;
      c_rev_ln_b2_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(u_edges_c.const_data_ptr<float>()),
          u_base_c.defined() ? reinterpret_cast<const float4*>(u_base_c.const_data_ptr<float>()) : nullptr,
          reinterpret_cast<const float4*>(dnorm_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
          need_dres ? reinterpret_cast<float4*>(grad_dres.mutable_data_ptr<float>()) : nullptr,
          reinterpret_cast<float4*>(grad_dnorm.mutable_data_ptr<float>()),
          need_edges ? reinterpret_cast<float4*>(u_x_ln.mutable_data_ptr<float>()) : nullptr,
          partials4,
          need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
          nullptr,
          static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_ln_w) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            partials4, blocks, 128, 0, 128,
            reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()), false, stream);
      }
    } else if (need_ln_w) {
      d_ln_w.zero_();
    }

    variable_list out(10);
    if (need_dnorm) out[0] = grad_dnorm;
    if (need_dres)  out[1] = grad_dres;
    if (!slot.final_done) {
      if (need_edges) slot.u_x_ln = u_x_ln.detach();
      if (need_ln_w)  slot.d_ln_w_b2 = d_ln_w.detach();
    } else {
      if (need_edges) out[2] = c_reverse_transpose_w256(u_x_ln, c10::nullopt, cutoff, reverse, valid);
      if (need_ln_w)  out[6] = d_ln_w;
    }
    return out;
  }
};

class CReversePrepLNFwdNode : public torch::autograd::Function<CReversePrepLNFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& edges,     // 0: [rows, 256]
      const at::Tensor& baseline,  // 1: [rows, 256]
      const at::Tensor& cutoff,    // 2: [rows]
      const at::Tensor& reverse,   // 3: [rows] int64
      const at::Tensor& valid,     // 4: [rows] bool
      const at::Tensor& ln_w,      // 5: [512]
      const at::Tensor& ln_b,      // 6: [512]
      double eps) {                // 7
    ctx->set_materialize_grads(false);
    const int dev = edges.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    auto edges_c = prep_aligned16(edges);
    auto base_c = prep_aligned16(baseline);
    auto normed = at::empty({rows, 512}, edges.options());
    auto residual = at::empty({rows, 256}, edges.options());
    auto mean = at::empty({rows}, edges.options());
    auto rstd = at::empty({rows}, edges.options());

    if (rows > 0) {
      const int blocks = std::min<int>(880, std::max<int>(1, static_cast<int>(rows)));
      c_rev_prep_ln_fwd_fp32_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(base_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(ln_b.const_data_ptr<float>()),
          reinterpret_cast<float4*>(residual.mutable_data_ptr<float>()),
          reinterpret_cast<float4*>(normed.mutable_data_ptr<float>()),
          mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          static_cast<int>(rows), static_cast<float>(eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    ctx->save_for_backward({edges_c, cutoff, reverse, valid, ln_w, mean, rstd});
    ctx->saved_data["slot"] = make_c_rev_prep_tier1_slot_handle();
    return {normed, residual};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_normed = grads[0];
    const auto& d_residual = grads[1];
    auto slot_handle = ctx->saved_data["slot"].toTensor();
    auto& slot = get_c_rev_prep_tier1_slot(slot_handle);
    if (!d_normed.defined() && !d_residual.defined() && !slot.u_x_ln.defined() && !slot.d_ln_w_b2.defined()) {
      slot.final_done = true;
      return variable_list(8);
    }

    const auto s = ctx->get_saved_variables();
    const auto& edges_c = s[0];
    const auto& cutoff  = s[1];
    const auto& reverse = s[2];
    const auto& valid   = s[3];
    const auto& ln_w    = s[4];
    const auto& mean    = s[5];
    const auto& rstd    = s[6];

    const bool need_edges = ctx->needs_input_grad(0);
    const bool need_base  = ctx->needs_input_grad(1);
    const bool need_ln_w  = ctx->needs_input_grad(5);
    const bool need_ln_b  = ctx->needs_input_grad(6);

    const bool in_b1 = g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed) && at::GradMode::is_enabled();
    if (in_b1) {
      const int64_t rows = edges_c.size(0);
      auto dnorm_c = d_normed.defined() ? prep_aligned16(d_normed) : at::zeros({rows, 512}, edges_c.options());
      auto dres_c = d_residual.defined() ? prep_aligned16(d_residual) : at::zeros({rows, 256}, edges_c.options());
      auto outs = CReversePrepLNB1Node::apply(
          dnorm_c, dres_c, edges_c, cutoff, reverse, valid, ln_w, mean.detach(), rstd.detach(), slot_handle);
      variable_list res(8);
      if (need_edges) res[0] = outs[0];
      if (need_base)  res[1] = d_residual.defined() ? outs[1] : at::Tensor();
      return res;
    }

    slot.final_done = true;
    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    const bool has_w_b2 = need_ln_w && slot.d_ln_w_b2.defined();
    if (has_w_b2) e113_fused_tf32::record_current_stream_safe(slot.d_ln_w_b2);
    at::Tensor d_ln_w = need_ln_w ? (has_w_b2 ? slot.d_ln_w_b2 : at::empty({512}, edges_c.options())) : at::Tensor();
    slot.d_ln_w_b2 = at::Tensor();
    at::Tensor d_ln_b = need_ln_b ? at::empty({512}, edges_c.options()) : at::Tensor();

    const bool has_ux_b2 = need_edges && slot.u_x_ln.defined();
    if (has_ux_b2) e113_fused_tf32::record_current_stream_safe(slot.u_x_ln);
    at::Tensor dpacked = has_ux_b2 ? slot.u_x_ln : at::Tensor();
    slot.u_x_ln = at::Tensor();

    if (d_normed.defined() && (need_edges || need_ln_w || need_ln_b)) {
      auto dnorm_c = prep_aligned16(d_normed);
      if (need_edges && !has_ux_b2) dpacked = at::empty({rows, 512}, edges_c.options());
      if (rows > 0) {
        const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
        const bool want_wb = (need_ln_w || need_ln_b);
        float4* partials4 = want_wb
            ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream).partials.data_ptr<float>())
            : nullptr;
        if (has_ux_b2) {
          c_rev_ln_b1_partials_kernel<true><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dnorm_c.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
              cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
              reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
              mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
              need_edges ? reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()) : nullptr,
              partials4,
              need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
              need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
              nullptr,
              static_cast<int>(rows));
        } else {
          c_rev_ln_b1_partials_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dnorm_c.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
              cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
              reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
              mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
              need_edges ? reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()) : nullptr,
              partials4,
              need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
              need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
              nullptr,
              static_cast<int>(rows));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (need_ln_w) {
          e113_fused_tf32::launch_reduce_partials_fp64(
              partials4, blocks, 256, 0, 128,
              reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()), has_w_b2, stream);
        }
        if (need_ln_b) {
          e113_fused_tf32::launch_reduce_partials_fp64(
              partials4, blocks, 256, 128, 128,
              reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()), false, stream);
        }
      } else {
        if (need_ln_w && !has_w_b2) d_ln_w.zero_();
        if (need_ln_b) d_ln_b.zero_();
      }
    } else {
      if (need_ln_w && !has_w_b2) d_ln_w.zero_();
      if (need_ln_b) d_ln_b.zero_();
    }

    at::Tensor d_edges;
    if (need_edges && (dpacked.defined() || d_residual.defined())) {
      d_edges = c_reverse_transpose_w256(
          dpacked.defined() ? c10::optional<at::Tensor>(dpacked) : c10::nullopt,
          d_residual.defined() ? c10::optional<at::Tensor>(d_residual) : c10::nullopt,
          cutoff, reverse, valid);
    }

    variable_list res(8);
    if (need_edges) res[0] = d_edges;
    if (need_base && d_residual.defined()) res[1] = d_residual;
    if (need_ln_w)  res[5] = d_ln_w;
    if (need_ln_b)  res[6] = d_ln_b;
    return res;
  }
};

std::tuple<at::Tensor, at::Tensor> c_reverse_prep_ln_mk2_autograd(
    const at::Tensor& edges,
    const at::Tensor& baseline,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    const at::Tensor& ln_w,
    const at::Tensor& ln_b,
    double eps) {
  auto outs = CReversePrepLNFwdNode::apply(edges, baseline, cutoff, reverse, valid, ln_w, ln_b, eps);
  return {outs[0], outs[1]};
}

class CReverseFusionFullB1Node : public torch::autograd::Function<CReverseFusionFullB1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,           // 0
      const at::Tensor& edges_c,        // 1
      const at::Tensor& cutoff,         // 2
      const at::Tensor& reverse,        // 3
      const at::Tensor& valid,          // 4
      const at::Tensor& ln_w,           // 5
      const at::Tensor& ln_b,           // 6
      const at::Tensor& w1,             // 7
      const at::Tensor& b1,             // 8
      const at::Tensor& w2,             // 9
      const at::Tensor& mean,           // 10 (detached)
      const at::Tensor& rstd,           // 11 (detached)
      const at::Tensor& normed_s,       // 12 (detached: FP32 in Tier 1, FP16 in Tier 2)
      const at::Tensor& normed_inv_s,   // 13 (detached)
      const at::Tensor& pre_s,          // 14 (detached: FP32 in Tier 1, FP16 in Tier 2)
      const at::Tensor& pre_inv_s,      // 15 (detached)
      int64_t mk2) {                    // 16
    ctx->set_materialize_grads(false);
    const int dev = dy_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = dy_c.size(0);
    auto d_baseline = dy_c.view_as(dy_c);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    if (mk2 != 2) {
      auto edges_aligned = prep_aligned16(edges_c);
      auto dh = e113_lt::lt_linear_bwd_dx(dy_c, w2);
      auto dp = c_silu_first_local(pre_s, dh);
      auto dnorm = e113_lt::lt_linear_bwd_dx(dp, w1);
      auto dpacked = at::empty({rows, 512}, dy_c.options());
      if (rows > 0) {
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_ln_b1_partials_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(edges_aligned.const_data_ptr<float>()),
            cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
            reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
            mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
            reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()),
            nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      auto d_edges = c_reverse_transpose_w256(dpacked, dy_c, cutoff, reverse, valid);
      dpacked = at::Tensor();
      auto empty_aux = dy_c.new_empty({0});
      ctx->save_for_backward({
          dy_c, empty_aux, edges_aligned, cutoff, reverse, valid,
          ln_w, ln_b, w1, b1, w2, mean, rstd,
          normed_s, empty_aux, pre_s, empty_aux,
          dh, empty_aux, dp, empty_aux, dnorm});
      ctx->saved_data["mk2"] = 1;
      return {d_edges, d_baseline};
    }

    const auto& normed_fp16_d = normed_s;
    const auto& pre_fp16_d = pre_s;
    const void* anchor = w1.const_data_ptr<float>();
    auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
    auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
    auto slot_dh = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_B1_Dh);
    auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_B1_Dp);

    const float* d_alpha_dh = nullptr;
    auto [dy_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
        dy_c, false, anchor, kRoleRevFull_B1_Dy, w2_ref.d_inv_s, &d_alpha_dh, nullptr, nullptr, slot_dh.scale_if_warm());
    (void)unused_db;
    auto dh_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
        dev, dy_fp16.ref(), w2_ref, anchor, kRoleRevFull_B1_Dh, d_alpha_dh);

    auto dp_fp16 = at::empty({rows, 512}, dy_c.options().dtype(at::kHalf));
    auto& arena = e113_lt::get_dev_arena(dev);
    float* d_alpha_dnorm = arena.alloc_scalar();
    if (rows > 0) {
      if (!slot_dp.is_warm()) {
        const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_b1_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
            reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            nullptr, slot_dp.d_slot, nullptr, nullptr, arena.alloc_retire_slot(), arena.alloc_amax_slot(),
            nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        *slot_dp.host_init_ptr = true;
      }
      const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
      c_rev_silu_b1_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
          reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
          reinterpret_cast<uint2*>(dp_fp16.data_ptr()), slot_dp.d_slot,
          nullptr, nullptr, nullptr, nullptr,
          w1_ref.d_inv_s, d_alpha_dnorm, nullptr, nullptr, static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      e113_lt::ensure_delayed_slot_init_fp32(dev, slot_dp, nullptr, 0, 128, 128, stream);
    }

    e113_lt::ScaledFp16Ref dp_ref{dp_fp16.const_data_ptr(), rows, 512, 512, slot_dp.d_inv_s()};
    auto dnorm = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w1_ref, c10::nullopt, d_alpha_dnorm);

    auto dpacked = at::empty({rows, 512}, dy_c.options());
    if (rows > 0) {
      const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
      c_rev_ln_b1_partials_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
          reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()),
          nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto d_edges = c_reverse_transpose_w256(dpacked, dy_c, cutoff, reverse, valid);
    dpacked = at::Tensor();

    ctx->save_for_backward({
        dy_fp16.data, dy_fp16.inv_s, edges_c, cutoff, reverse, valid,
        ln_w, ln_b, w1, b1, w2, mean, rstd,
        normed_fp16_d, normed_inv_s, pre_fp16_d, pre_inv_s,
        dh_fp16.data, dh_fp16.inv_s, dp_fp16, slot_dp.inv_s_view, dnorm});
    ctx->saved_data["mk2"] = 2;
    return {d_edges, d_baseline};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_edges = grads[0];
    const auto& u_baseline = grads[1];
    if (!u_edges.defined() && !u_baseline.defined()) return variable_list(17);
    if (!u_edges.defined()) {
      variable_list out(17);
      if (ctx->needs_input_grad(0)) out[0] = u_baseline;
      return out;
    }

    const auto s = ctx->get_saved_variables();
    const int64_t mk2 = (ctx->saved_data.find("mk2") != ctx->saved_data.end())
        ? ctx->saved_data["mk2"].toInt()
        : 2;
    const auto& dy_fp16_d = s[0];
    const auto& dy_inv_s = s[1];
    const auto& edges_c = s[2];
    const auto& cutoff = s[3];
    const auto& reverse = s[4];
    const auto& valid = s[5];
    const auto& ln_w = s[6];
    const auto& w1 = s[8];
    const auto& b1 = s[9];
    const auto& w2 = s[10];
    const auto& mean = s[11];
    const auto& rstd = s[12];
    const auto& normed_fp16_d = s[13];
    const auto& normed_inv_s = s[14];
    const auto& pre_fp16_d = s[15];
    const auto& pre_inv_s = s[16];
    const auto& dh_fp16_d = s[17];
    const auto& dh_inv_s = s[18];
    const auto& dp_fp16_d = s[19];
    const auto& dp_inv_s = s[20];
    const auto& dnorm = s[21];

    const int dev = u_edges.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);

    const bool need_dy = ctx->needs_input_grad(0);
    const bool need_edges = ctx->needs_input_grad(1);
    const bool need_ln_w = ctx->needs_input_grad(5);
    const bool need_ln_b = ctx->needs_input_grad(6);
    const bool need_w1 = ctx->needs_input_grad(7);
    const bool need_b1 = ctx->needs_input_grad(8);
    const bool need_w2 = ctx->needs_input_grad(9);

    auto u_edges_c = prep_aligned16(u_edges);
    at::Tensor u_base_c = (need_dy && u_baseline.defined()) ? prep_aligned16(u_baseline) : at::Tensor();

    if (mk2 != 2) {
      auto& arena = e113_lt::get_dev_arena(dev);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      at::Tensor u_res_total = need_dy ? at::empty({rows, 256}, edges_c.options()) : at::Tensor();
      auto udnorm = at::empty({rows, 512}, edges_c.options());
      at::Tensor u_x_ln = need_edges ? at::empty({rows, 512}, edges_c.options()) : at::Tensor();
      at::Tensor d_ln_w = need_ln_w
          ? (rows > 0 ? at::empty({512}, edges_c.options()) : at::zeros({512}, edges_c.options()))
          : at::Tensor();

      if (rows > 0) {
        const int max_blocks = need_ln_w ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_ln_b2_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(u_edges_c.const_data_ptr<float>()),
            u_base_c.defined() ? reinterpret_cast<const float4*>(u_base_c.const_data_ptr<float>()) : nullptr,
            reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
            cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
            reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
            mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
            need_dy ? reinterpret_cast<float4*>(u_res_total.mutable_data_ptr<float>()) : nullptr,
            reinterpret_cast<float4*>(udnorm.mutable_data_ptr<float>()),
            need_edges ? reinterpret_cast<float4*>(u_x_ln.mutable_data_ptr<float>()) : nullptr,
            need_ln_w ? arena.partials_ptr() : nullptr,
            need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
            need_ln_w ? arena.alloc_retire_slot() : nullptr,
            static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }

      auto u_dp = e113_lt::lt_linear_fwd(udnorm, w1);
      at::Tensor dw1 = need_w1
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_fp16_d, udnorm, true, false, c_col_sum_fp32))
          : at::Tensor();
      udnorm = at::Tensor();

      const bool want_udh = need_dy || need_w2;
      const bool want_up = need_edges || need_ln_w || need_ln_b || need_w1;
      auto u_dh = want_udh ? at::empty({rows, 512}, edges_c.options()) : at::Tensor();
      auto u_p = want_up ? at::empty({rows, 512}, edges_c.options()) : at::Tensor();
      at::Tensor db1 = need_b1
          ? (rows > 0 ? at::empty({512}, edges_c.options()) : at::zeros({512}, edges_c.options()))
          : at::Tensor();
      if (rows > 0) {
        const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_b2_colsum_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(u_dp.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(dh_fp16_d.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(pre_fp16_d.const_data_ptr<float>()),
            want_udh ? reinterpret_cast<float4*>(u_dh.mutable_data_ptr<float>()) : nullptr,
            want_up ? reinterpret_cast<float4*>(u_p.mutable_data_ptr<float>()) : nullptr,
            need_b1 ? arena.partials_ptr() : nullptr,
            need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
            need_b1 ? arena.alloc_retire_slot() : nullptr,
            static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      u_dp = at::Tensor();

      at::Tensor u_dy = need_dy
          ? e113_lt::lt_linear_fwd(u_dh, w2, c10::nullopt, u_res_total)
          : at::Tensor();
      u_res_total = at::Tensor();
      at::Tensor dw2 = need_w2
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_fp16_d, u_dh, true, false, c_col_sum_fp32))
          : at::Tensor();
      u_dh = at::Tensor();

      if (need_w1) {
        if (!e113_lt::lt_linear_bwd_dw_db_out_impl(u_p, normed_fp16_d, dw1, nullptr, /*accumulate=*/true)) {
          dw1.add_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(u_p, normed_fp16_d, true, false, c_col_sum_fp32)));
        }
      }

      at::Tensor d_edges_b2;
      at::Tensor d_ln_b = need_ln_b
          ? (rows > 0 ? at::empty({512}, edges_c.options()) : at::zeros({512}, edges_c.options()))
          : at::Tensor();
      if (need_edges || need_ln_w || need_ln_b) {
        auto u_norm = e113_lt::lt_linear_bwd_dx(u_p, w1);
        u_p = at::Tensor();
        if (rows > 0) {
          const bool want_wb = need_ln_w || need_ln_b;
          const int max_blocks = want_wb ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
          const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_ln_b1_partials_kernel<true><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(u_norm.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
              cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
              reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
              mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
              need_edges ? reinterpret_cast<float4*>(u_x_ln.mutable_data_ptr<float>()) : nullptr,
              want_wb ? arena.partials_ptr() : nullptr,
              need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
              need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
              want_wb ? arena.alloc_retire_slot() : nullptr,
              static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (need_edges) {
          d_edges_b2 = c_reverse_transpose_w256(u_x_ln, c10::nullopt, cutoff, reverse, valid);
        }
      }

      return {
          u_dy, d_edges_b2, at::Tensor(), at::Tensor(), at::Tensor(),
          d_ln_w, d_ln_b, dw1, db1, dw2,
          at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    at::Tensor u_res_total = need_dy ? at::empty({rows, 256}, edges_c.options()) : at::Tensor();
    auto udnorm_fp16 = at::empty({rows, 512}, edges_c.options().dtype(at::kHalf));
    at::Tensor u_x_ln = need_edges ? at::empty({rows, 512}, edges_c.options()) : at::Tensor();
    at::Tensor d_ln_w = need_ln_w ? at::zeros({512}, edges_c.options()) : at::Tensor();

    const void* anchor = w1.const_data_ptr<float>();
    auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
    auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
    auto slot_udnorm = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_B2_Udnorm);
    auto slot_udp = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_B2_Udp);
    auto slot_udh = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_B2_Udh);
    auto slot_up = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_B2_Up);

    e113_lt::ScaledFp16Ref dy_ref{dy_fp16_d.const_data_ptr(), rows, 256, 256, dy_inv_s.const_data_ptr<float>()};
    e113_lt::ScaledFp16Ref normed_ref{normed_fp16_d.const_data_ptr(), rows, 512, 512, normed_inv_s.const_data_ptr<float>()};
    e113_lt::ScaledFp16Ref dp_ref{dp_fp16_d.const_data_ptr(), rows, 512, 512, dp_inv_s.const_data_ptr<float>()};

    auto& arena = e113_lt::get_dev_arena(dev);
    float* d_alpha_udp = arena.alloc_scalar();
    float* d_alpha_dw1_a = arena.alloc_scalar();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    if (rows > 0) {
      if (!slot_udnorm.is_warm()) {
        const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_ln_b2_pack_udnorm_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(u_edges_c.const_data_ptr<float>()), nullptr,
            reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
            cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
            reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
            mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
            nullptr, nullptr, slot_udnorm.d_slot, nullptr, nullptr, nullptr,
            arena.alloc_retire_slot(), arena.alloc_amax_slot(),
            nullptr, nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        *slot_udnorm.host_init_ptr = true;
      }
      const int max_blocks = need_ln_w ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
      const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
      c_rev_ln_b2_pack_udnorm_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(u_edges_c.const_data_ptr<float>()),
          u_base_c.defined() ? reinterpret_cast<const float4*>(u_base_c.const_data_ptr<float>()) : nullptr,
          reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
          need_dy ? reinterpret_cast<float4*>(u_res_total.mutable_data_ptr<float>()) : nullptr,
          reinterpret_cast<uint2*>(udnorm_fp16.data_ptr()), slot_udnorm.d_slot,
          need_edges ? reinterpret_cast<float4*>(u_x_ln.mutable_data_ptr<float>()) : nullptr,
          need_ln_w ? arena.partials_ptr() : nullptr,
          need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
          need_ln_w ? arena.alloc_retire_slot() : nullptr,
          nullptr,
          w1_ref.d_inv_s, slot_udp.scale_if_warm(), d_alpha_udp,
          dp_ref.d_inv_s, d_alpha_dw1_a,
          static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      e113_lt::ensure_delayed_slot_init_fp32(dev, slot_udnorm, nullptr, 0, 128, 128, stream);
    }

    e113_lt::ScaledFp16Ref udnorm_ref{udnorm_fp16.const_data_ptr(), rows, 512, 512, slot_udnorm.d_inv_s()};
    auto udp_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
        dev, udnorm_ref, w1_ref, anchor, kRoleRevFull_B2_Udp, d_alpha_udp);
    at::Tensor dw1 = need_w1
        ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, udnorm_ref, d_alpha_dw1_a)
        : at::Tensor();
    udnorm_fp16 = at::Tensor();

    const bool want_udh = need_dy || need_w2;
    const bool want_up = need_edges || need_ln_w || need_ln_b || need_w1;
    auto udh_fp16 = want_udh ? at::empty({rows, 512}, edges_c.options().dtype(at::kHalf)) : at::Tensor();
    auto up_fp16 = want_up ? at::empty({rows, 512}, edges_c.options().dtype(at::kHalf)) : at::Tensor();
    at::Tensor db1 = need_b1 ? at::zeros({512}, edges_c.options()) : at::Tensor();

    float* d_alpha_udy = arena.alloc_scalar();
    float* d_alpha_dw2 = arena.alloc_scalar();
    float* d_alpha_unorm = arena.alloc_scalar();
    float* d_alpha_dw1_b = arena.alloc_scalar();

    if (rows > 0) {
      if ((!slot_udh.is_warm() && want_udh) || (!slot_up.is_warm() && want_up)) {
        const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_b2_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(udp_fp16.data.const_data_ptr()), slot_udp.d_slot,
            reinterpret_cast<const uint2*>(dh_fp16_d.const_data_ptr()), dh_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            nullptr, (!slot_udh.is_warm() && want_udh) ? slot_udh.d_slot : nullptr,
            nullptr, (!slot_up.is_warm() && want_up) ? slot_up.d_slot : nullptr,
            nullptr, nullptr, arena.alloc_retire_slot(),
            (!slot_udh.is_warm() && want_udh) ? arena.alloc_amax_slot() : nullptr,
            (!slot_up.is_warm() && want_up) ? arena.alloc_amax_slot() : nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (want_udh) *slot_udh.host_init_ptr = true;
        if (want_up) *slot_up.host_init_ptr = true;
      }
      const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
      const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
      c_rev_silu_b2_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const uint2*>(udp_fp16.data.const_data_ptr()), slot_udp.d_slot,
          reinterpret_cast<const uint2*>(dh_fp16_d.const_data_ptr()), dh_inv_s.const_data_ptr<float>(),
          reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
          want_udh ? reinterpret_cast<uint2*>(udh_fp16.data_ptr()) : nullptr, slot_udh.d_slot,
          want_up ? reinterpret_cast<uint2*>(up_fp16.data_ptr()) : nullptr, slot_up.d_slot,
          need_b1 ? arena.partials_ptr() : nullptr,
          need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
          need_b1 ? arena.alloc_retire_slot() : nullptr,
          nullptr, nullptr,
          w2_ref.d_inv_s, d_alpha_udy, dy_ref.d_inv_s, d_alpha_dw2,
          w1_ref.d_inv_s, d_alpha_unorm, normed_ref.d_inv_s, d_alpha_dw1_b,
          static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    udp_fp16 = e113_lt::ScaledFp16Buf{};

    e113_lt::ScaledFp16Ref udh_ref{
        want_udh ? udh_fp16.const_data_ptr() : nullptr, rows, 512, 512, slot_udh.d_inv_s()};
    e113_lt::ScaledFp16Ref up_ref{
        want_up ? up_fp16.const_data_ptr() : nullptr, rows, 512, 512, slot_up.d_inv_s()};

    at::Tensor u_dy = need_dy
        ? e113_lt::lt_fp16_gemm_fwd_fp32(dev, udh_ref, w2_ref, c10::nullopt, u_res_total, d_alpha_udy)
        : at::Tensor();
    u_res_total = at::Tensor();
    at::Tensor dw2 = need_w2
        ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_ref, udh_ref, d_alpha_dw2)
        : at::Tensor();
    udh_fp16 = at::Tensor();

    if (need_w1) {
      TORCH_CHECK(
          e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, up_ref, normed_ref, dw1, /*accumulate=*/true, d_alpha_dw1_b),
          "lt_fp16_gemm_bwd_dw_fp32_out_impl accumulate failed");
    }

    at::Tensor d_edges_b2;
    at::Tensor d_ln_b = need_ln_b ? at::zeros({512}, edges_c.options()) : at::Tensor();
    if (need_edges || need_ln_w || need_ln_b) {
      auto u_norm = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, up_ref, w1_ref, c10::nullopt, d_alpha_unorm);
      up_fp16 = at::Tensor();
      if (rows > 0) {
        const bool want_wb = need_ln_w || need_ln_b;
        const int max_blocks = want_wb ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_ln_b1_partials_kernel<true><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(u_norm.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
            cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
            reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
            mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
            need_edges ? reinterpret_cast<float4*>(u_x_ln.mutable_data_ptr<float>()) : nullptr,
            want_wb ? arena.partials_ptr() : nullptr,
            need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
            need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
            want_wb ? arena.alloc_retire_slot() : nullptr,
            static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      if (need_edges) {
        d_edges_b2 = c_reverse_transpose_w256(u_x_ln, c10::nullopt, cutoff, reverse, valid);
      }
    }

    return {
        u_dy, d_edges_b2, at::Tensor(), at::Tensor(), at::Tensor(),
        d_ln_w, d_ln_b, dw1, db1, dw2,
        at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CReverseFusionFullFwdNode : public torch::autograd::Function<CReverseFusionFullFwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& edges,     // 0: [E, 256]
      const at::Tensor& baseline,  // 1: [E, 256]
      const at::Tensor& cutoff,    // 2: [E]
      const at::Tensor& reverse,   // 3: [E]
      const at::Tensor& valid,     // 4: [E]
      const at::Tensor& ln_w,      // 5: [512]
      const at::Tensor& ln_b,      // 6: [512]
      const at::Tensor& w1,        // 7: [512, 512]
      const at::Tensor& b1,        // 8: [512]
      const at::Tensor& w2,        // 9: [256, 512]
      const at::Tensor& b2,        // 10: [256]
      double eps) {                // 11
    ctx->set_materialize_grads(false);
    const int dev = edges.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto edges_c = prep_aligned16(edges);
    auto base_c = prep_aligned16(baseline);
    const int64_t rows = edges_c.size(0);
    const int mk2 = active_c_mk2_mode();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    if (mk2 != 2) {
      auto residual = at::empty_like(edges_c);
      auto normed = at::empty({rows, 512}, edges_c.options());
      auto mean = at::empty({rows}, edges_c.options());
      auto rstd = at::empty({rows}, edges_c.options());
      if (rows > 0) {
        const int blocks = std::min<int>(880, std::max<int>(1, static_cast<int>(rows)));
        c_rev_prep_ln_fwd_fp32_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
            reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(base_c.const_data_ptr<float>()),
            cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
            reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(ln_b.const_data_ptr<float>()),
            reinterpret_cast<float4*>(residual.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(normed.mutable_data_ptr<float>()),
            mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
            static_cast<int>(rows), static_cast<float>(eps));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      auto pre = e113_lt::lt_linear_fwd(normed, w1, b1);
      auto hid = at::empty_like(pre);
      const int64_t total4 = rows * 128;
      if (total4 > 0) {
        c_mk2_silu_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
            reinterpret_cast<float4*>(hid.mutable_data_ptr<float>()),
            total4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      auto out = e113_lt::lt_linear_fwd(hid, w2, b2, residual);
      hid = at::Tensor();
      auto empty_aux = edges_c.new_empty({0});
      ctx->save_for_backward({
          edges, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2,
          mean, rstd, normed, empty_aux,
          pre, empty_aux, empty_aux, empty_aux});
      ctx->saved_data["mk2"] = 1;
      return out;
    }

    const void* anchor = w1.const_data_ptr<float>();
    auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
    auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
    auto ln_scales = e113_lt::get_cached_norm_fp16_scales(ln_w, ln_b);
    auto ln_inv_s_view = ln_scales.narrow(0, 1, 1);
    auto slot_pre = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_F_PreNoBias);
    auto slot_hid = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_F_Hid);

    auto residual = at::empty_like(edges_c);
    auto normed_fp16 = at::empty({rows, 512}, edges_c.options().dtype(at::kHalf));
    auto mean = at::empty({rows}, edges_c.options());
    auto rstd = at::empty({rows}, edges_c.options());

    auto& arena = e113_lt::get_dev_arena(dev);
    float* d_alpha_w1 = arena.alloc_scalar();
    float* d_alpha_w2 = arena.alloc_scalar();

    if (rows > 0) {
      const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 1) / 2)));
      c_rev_prep_ln_fwd_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(base_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(ln_b.const_data_ptr<float>()),
          ln_scales.const_data_ptr<float>(),
          w1_ref.d_inv_s, slot_pre.scale_if_warm(), d_alpha_w1,
          reinterpret_cast<float4*>(residual.mutable_data_ptr<float>()),
          reinterpret_cast<uint2*>(normed_fp16.data_ptr()),
          mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          static_cast<int>(rows), static_cast<float>(eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    e113_lt::ScaledFp16Ref normed_ref{normed_fp16.const_data_ptr(), rows, 512, 512, ln_inv_s_view.const_data_ptr<float>()};
    auto pre_nobias_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
        dev, normed_ref, w1_ref, anchor, kRoleRevFull_F_PreNoBias, d_alpha_w1);

    auto hid_fp16 = at::empty({rows, 512}, edges_c.options().dtype(at::kHalf));
    if (rows > 0) {
      if (!slot_hid.is_warm()) {
        const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_fwd_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(pre_nobias_fp16.data.const_data_ptr()), slot_pre.d_slot,
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            nullptr, slot_hid.d_slot, nullptr, nullptr,
            arena.alloc_amax_slot(), arena.alloc_retire_slot(), static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        *slot_hid.host_init_ptr = true;
      }
      const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
      c_rev_silu_fwd_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const uint2*>(pre_nobias_fp16.data.const_data_ptr()), slot_pre.d_slot,
          reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
          reinterpret_cast<uint2*>(hid_fp16.data_ptr()), slot_hid.d_slot,
          w2_ref.d_inv_s, d_alpha_w2, nullptr, nullptr, static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      e113_lt::ensure_delayed_slot_init_fp32(dev, slot_hid, nullptr, 0, 128, 128, stream);
    }

    e113_lt::ScaledFp16Ref hid_ref{hid_fp16.const_data_ptr(), rows, 512, 512, slot_hid.d_inv_s()};
    auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, hid_ref, w2_ref, b2, residual, d_alpha_w2);
    ctx->save_for_backward({
        edges_c, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2,
        mean, rstd, normed_fp16, ln_inv_s_view,
        pre_nobias_fp16.data, pre_nobias_fp16.inv_s, hid_fp16, slot_hid.inv_s_view});
    ctx->saved_data["mk2"] = 2;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(12);
    const auto s = ctx->get_saved_variables();
    const int64_t mk2 = (ctx->saved_data.find("mk2") != ctx->saved_data.end())
        ? ctx->saved_data["mk2"].toInt()
        : 2;
    const auto& edges_c = s[0];
    const auto& cutoff = s[1];
    const auto& reverse = s[2];
    const auto& valid = s[3];
    const auto& ln_w = s[4];
    const auto& ln_b = s[5];
    const auto& w1 = s[6];
    const auto& b1 = s[7];
    const auto& w2 = s[8];
    const auto& mean = s[9];
    const auto& rstd = s[10];
    const auto& normed_fp16_d = s[11];
    const auto& normed_inv_s = s[12];
    const auto& pre_fp16_d = s[13];
    const auto& pre_inv_s = s[14];
    const auto& hid_fp16_d = s[15];
    const auto& hid_inv_s = s[16];

    const int dev = dy.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto dy_c = prep_aligned16(dy);

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_edges = ctx->needs_input_grad(0);
    const bool need_base = ctx->needs_input_grad(1);
    const bool need_ln_w = !in_b1 && ctx->needs_input_grad(5);
    const bool need_ln_b = !in_b1 && ctx->needs_input_grad(6);
    const bool need_w1 = !in_b1 && ctx->needs_input_grad(7);
    const bool need_b1 = !in_b1 && ctx->needs_input_grad(8);
    const bool need_w2 = !in_b1 && ctx->needs_input_grad(9);
    const bool need_b2 = !in_b1 && ctx->needs_input_grad(10);

    if (!at::GradMode::is_enabled()) {
      const int64_t rows = dy_c.size(0);
      if (mk2 != 2) {
        auto edges_aligned = prep_aligned16(edges_c);
        auto& arena = e113_lt::get_dev_arena(dev);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
        auto dh = e113_lt::lt_linear_bwd_dx(dy_c, w2);
        at::Tensor db2 = need_b2 ? c_col_sum_fp32(dy_c) : at::Tensor();
        auto dp = at::empty_like(pre_fp16_d);
        auto hid_recomp = need_w2 ? at::empty_like(pre_fp16_d) : at::Tensor();
        at::Tensor db1 = need_b1
            ? (rows > 0 ? at::empty({512}, dy_c.options()) : at::zeros({512}, dy_c.options()))
            : at::Tensor();
        if (rows > 0) {
          const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
          const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_silu_b1_colsum_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dh.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(pre_fp16_d.const_data_ptr<float>()),
              need_w2 ? reinterpret_cast<float4*>(hid_recomp.mutable_data_ptr<float>()) : nullptr,
              reinterpret_cast<float4*>(dp.mutable_data_ptr<float>()),
              need_b1 ? arena.partials_ptr() : nullptr,
              need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
              need_b1 ? arena.alloc_retire_slot() : nullptr,
              static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        dh = at::Tensor();
        at::Tensor dw2 = need_w2
            ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, hid_recomp, true, false, c_col_sum_fp32))
            : at::Tensor();
        hid_recomp = at::Tensor();
        at::Tensor dw1 = need_w1
            ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp, normed_fp16_d, true, false, c_col_sum_fp32))
            : at::Tensor();

        at::Tensor d_edges;
        at::Tensor d_ln_w = need_ln_w
            ? (rows > 0 ? at::empty({512}, dy_c.options()) : at::zeros({512}, dy_c.options()))
            : at::Tensor();
        at::Tensor d_ln_b = need_ln_b
            ? (rows > 0 ? at::empty({512}, dy_c.options()) : at::zeros({512}, dy_c.options()))
            : at::Tensor();
        if (need_edges || need_ln_w || need_ln_b) {
          auto dnorm = e113_lt::lt_linear_bwd_dx(dp, w1);
          dp = at::Tensor();
          auto dpacked = need_edges ? at::empty({rows, 512}, dy_c.options()) : at::Tensor();
          if (rows > 0) {
            const bool want_wb = need_ln_w || need_ln_b;
            const int max_blocks = want_wb ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
            const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
            c_rev_ln_b1_partials_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_aligned.const_data_ptr<float>()),
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                need_edges ? reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()) : nullptr,
                want_wb ? arena.partials_ptr() : nullptr,
                need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
                need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
                want_wb ? arena.alloc_retire_slot() : nullptr,
                static_cast<int>(rows));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          }
          if (need_edges) {
            d_edges = c_reverse_transpose_w256(dpacked, dy_c, cutoff, reverse, valid);
          }
        }
        return {
            d_edges, need_base ? dy_c : at::Tensor(),
            at::Tensor(), at::Tensor(), at::Tensor(),
            d_ln_w, d_ln_b, dw1, db1, dw2, db2, at::Tensor()};
      }

      const void* anchor = w1.const_data_ptr<float>();
      auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
      auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
      auto slot_dh = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_Fin_Dh);
      auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleRevFull_Fin_Dp);

      e113_lt::ScaledFp16Ref normed_ref{normed_fp16_d.const_data_ptr(), rows, 512, 512, normed_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref hid_ref{hid_fp16_d.const_data_ptr(), rows, 512, 512, hid_inv_s.const_data_ptr<float>()};

      const float* d_alpha_dh = nullptr;
      const float* d_alpha_dw2 = nullptr;
      auto [dy_fp16, db2] = e113_lt::pack_fp32_to_scaled_fp16(
          dy_c, need_b2, anchor, kRoleRevFull_Fin_Dy,
          w2_ref.d_inv_s, &d_alpha_dh, hid_ref.d_inv_s, &d_alpha_dw2, slot_dh.scale_if_warm());
      auto dh_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
          dev, dy_fp16.ref(), w2_ref, anchor, kRoleRevFull_Fin_Dh, d_alpha_dh);
      at::Tensor dw2 = need_w2
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), hid_ref, d_alpha_dw2)
          : at::Tensor();
      dy_fp16 = e113_lt::ScaledFp16Buf{};

      auto dp_fp16 = at::empty({rows, 512}, dy_c.options().dtype(at::kHalf));
      at::Tensor db1 = need_b1 ? at::zeros({512}, dy_c.options()) : at::Tensor();
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_dnorm = arena.alloc_scalar();
      float* d_alpha_dw1 = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

      if (rows > 0) {
        if (!slot_dp.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_silu_b1_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
              reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              nullptr, slot_dp.d_slot, nullptr, nullptr, arena.alloc_retire_slot(), arena.alloc_amax_slot(),
              nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_dp.host_init_ptr = true;
        }
        const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
        c_rev_silu_b1_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(dh_fp16.data.const_data_ptr()), slot_dh.d_slot,
            reinterpret_cast<const uint2*>(pre_fp16_d.const_data_ptr()), pre_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(dp_fp16.data_ptr()), slot_dp.d_slot,
            need_b1 ? arena.partials_ptr() : nullptr,
            need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
            need_b1 ? arena.alloc_retire_slot() : nullptr,
            nullptr, w1_ref.d_inv_s, d_alpha_dnorm, normed_ref.d_inv_s, d_alpha_dw1, static_cast<int>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      dh_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref dp_ref{dp_fp16.const_data_ptr(), rows, 512, 512, slot_dp.d_inv_s()};
      at::Tensor dw1 = need_w1
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, normed_ref, d_alpha_dw1)
          : at::Tensor();

      at::Tensor d_edges;
      at::Tensor d_ln_w = need_ln_w ? at::zeros({512}, dy_c.options()) : at::Tensor();
      at::Tensor d_ln_b = need_ln_b ? at::zeros({512}, dy_c.options()) : at::Tensor();
      if (need_edges || need_ln_w || need_ln_b) {
        auto dnorm = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w1_ref, c10::nullopt, d_alpha_dnorm);
        dp_fp16 = at::Tensor();
        auto dpacked = need_edges ? at::empty({rows, 512}, dy_c.options()) : at::Tensor();
        if (rows > 0) {
          const bool want_wb = need_ln_w || need_ln_b;
          const int max_blocks = want_wb ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
          const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 7) / 8)));
          c_rev_ln_b1_partials_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
              cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
              reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
              mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
              need_edges ? reinterpret_cast<float4*>(dpacked.mutable_data_ptr<float>()) : nullptr,
              want_wb ? arena.partials_ptr() : nullptr,
              need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr,
              need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
              want_wb ? arena.alloc_retire_slot() : nullptr,
              static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (need_edges) {
          d_edges = c_reverse_transpose_w256(dpacked, dy_c, cutoff, reverse, valid);
        }
      }

      return {
          d_edges, need_base ? dy_c : at::Tensor(),
          at::Tensor(), at::Tensor(), at::Tensor(),
          d_ln_w, d_ln_b, dw1, db1, dw2, db2, at::Tensor()};
    }

    auto outs = CReverseFusionFullB1Node::apply(
        dy_c, edges_c, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2,
        mean, rstd, normed_fp16_d, normed_inv_s, pre_fp16_d, pre_inv_s, mk2);
    return {
        need_edges ? outs[0] : at::Tensor(),
        need_base ? outs[1] : at::Tensor(),
        at::Tensor(), at::Tensor(), at::Tensor(),
        at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

at::Tensor c_reverse_fusion_full_mk2_autograd(
    const at::Tensor& edges,
    const at::Tensor& baseline,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    const at::Tensor& ln_w,
    const at::Tensor& ln_b,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    double eps) {
  return CReverseFusionFullFwdNode::apply(
      edges, baseline, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2, b2, eps);
}

// -----------------------------------------------------------------------------
// CFFNBranchMK2 Kernels & F + B1 + B2 Nodes (Widths W = 256 or 1024)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128) void c_mk2_rms_fwd_w256_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    float4* __restrict__ out4,
    uint2* __restrict__ out_fp16x4,
    const float* __restrict__ norm_scales,
    const float* __restrict__ w_in_inv_s,
    const float* __restrict__ next_pn_scale,
    float* __restrict__ out_alpha_win,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  const int tx = threadIdx.x;  // 0..31
  const int ty = threadIdx.y;  // 0..3
  if (blockIdx.x == 0 && tx == 0 && ty == 0 && out_alpha_win != nullptr) {
    const float ns = (next_pn_scale != nullptr) ? (*next_pn_scale) : 1.0f;
    *out_alpha_win = ns * norm_scales[1] * (*w_in_inv_s);
  }
  const int r = blockIdx.x * 4 + ty;
  if (r >= rows) return;
  const int64_t base = static_cast<int64_t>(r) * 64;
  const float4 a = x4[base + tx];
  const float4 b = x4[base + 32 + tx];
  float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
  sq = __fmaf_rn(b.x, b.x, __fmaf_rn(b.y, b.y, __fmaf_rn(b.z, b.z, __fmaf_rn(b.w, b.w, sq))));
  sq = warp_reduce_sum(sq);
  const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 256.0f), eps)));
  if (tx == 0) inv_rms[r] = inv;
  if (out4 != nullptr) {
    out4[base + tx]      = f4_mul(f4_scale(a, inv), w4[tx]);
    out4[base + 32 + tx] = f4_mul(f4_scale(b, inv), w4[32 + tx]);
  } else if (out_fp16x4 != nullptr) {
    const float sc = norm_scales[0];
    out_fp16x4[base + tx]      = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(a, inv), w4[tx]), sc);
    out_fp16x4[base + 32 + tx] = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(b, inv), w4[32 + tx]), sc);
  }
}

__global__ __launch_bounds__(256) void c_mk2_rms_fwd_w1024_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    float4* __restrict__ out4,
    uint2* __restrict__ out_fp16x4,
    const float* __restrict__ norm_scales,
    const float* __restrict__ w_in_inv_s,
    const float* __restrict__ next_pn_scale,
    float* __restrict__ out_alpha_win,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  __shared__ float sWarp[8];
  const int tx = threadIdx.x;  // 0..255
  if (blockIdx.x == 0 && tx == 0 && out_alpha_win != nullptr) {
    const float ns = (next_pn_scale != nullptr) ? (*next_pn_scale) : 1.0f;
    *out_alpha_win = ns * norm_scales[1] * (*w_in_inv_s);
  }
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int64_t off = static_cast<int64_t>(r) * 256 + tx;
  const float4 a = x4[off];
  float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
  sq = warp_reduce_sum(sq);
  if ((tx & 31) == 0) sWarp[tx >> 5] = sq;
  __syncthreads();
  if (tx < 32) {
    float v = (tx < 8) ? sWarp[tx] : 0.0f;
    #pragma unroll
    for (int d = 4; d >= 1; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, d));
    if (tx == 0) {
      const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(v, 1.0f / 1024.0f), eps)));
      sWarp[0] = inv;
      inv_rms[r] = inv;
    }
  }
  __syncthreads();
  if (out4 != nullptr) {
    out4[off] = f4_mul(f4_scale(a, sWarp[0]), w4[tx]);
  } else if (out_fp16x4 != nullptr) {
    out_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(a, sWarp[0]), w4[tx]), norm_scales[0]);
  }
}

__global__ __launch_bounds__(256) void c_mk2_rms_recomp_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ inv_rms,
    float4* __restrict__ out4,
    int vec_cols,
    int vec_shift,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const int r = static_cast<int>(idx >> vec_shift);
  const int c4 = static_cast<int>(idx & (vec_cols - 1));
  out4[idx] = f4_mul(f4_scale(x4[idx], inv_rms[r]), w4[c4]);
}

std::tuple<at::Tensor, at::Tensor> c_mk2_rms_fwd(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps,
    int out_mode) {  // 0 = inv_only, 1 = fp32
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto inv = at::empty({rows}, x.options());
  at::Tensor out;
  if (out_mode == 1) out = at::empty_like(x);
  if (rows == 0) return {out, inv};
  float4* o4 = (out_mode == 1) ? reinterpret_cast<float4*>(out.mutable_data_ptr<float>()) : nullptr;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  if (cols == 256) {
    c_mk2_rms_fwd_w256_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(32, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        o4, nullptr, nullptr, nullptr, nullptr, nullptr,
        inv.mutable_data_ptr<float>(), static_cast<int>(rows), static_cast<float>(eps));
  } else {
    TORCH_CHECK(cols == 1024, "c_mk2_rms_fwd supports cols 256 or 1024");
    c_mk2_rms_fwd_w1024_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        o4, nullptr, nullptr, nullptr, nullptr, nullptr,
        inv.mutable_data_ptr<float>(), static_cast<int>(rows), static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, inv};
}

std::tuple<e113_lt::ScaledFp16Buf, at::Tensor> c_mk2_rms_fwd_scaled_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps,
    const float* w_in_inv_s,
    const float** out_d_alpha_win,
    const float* next_pn_scale) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto out_fp16 = at::empty({rows, cols}, x.options().dtype(at::kHalf));
  auto inv = at::empty({rows}, x.options());
  auto norm_scales = e113_lt::get_cached_norm_fp16_scales(w);
  auto inv_s_view = norm_scales.narrow(0, 1, 1);
  if (rows == 0) return {e113_lt::ScaledFp16Buf{out_fp16, inv_s_view}, inv};
  auto& arena = e113_lt::get_dev_arena(dev);
  float* alpha_p = arena.alloc_scalar();
  *out_d_alpha_win = alpha_p;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  if (cols == 256) {
    c_mk2_rms_fwd_w256_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(32, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        nullptr, reinterpret_cast<uint2*>(out_fp16.data_ptr()),
        norm_scales.const_data_ptr<float>(), w_in_inv_s, next_pn_scale, alpha_p,
        inv.mutable_data_ptr<float>(), static_cast<int>(rows), static_cast<float>(eps));
  } else {
    TORCH_CHECK(cols == 1024, "c_mk2_rms_fwd_scaled_fp16 supports cols 256 or 1024");
    c_mk2_rms_fwd_w1024_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        nullptr, reinterpret_cast<uint2*>(out_fp16.data_ptr()),
        norm_scales.const_data_ptr<float>(), w_in_inv_s, next_pn_scale, alpha_p,
        inv.mutable_data_ptr<float>(), static_cast<int>(rows), static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {e113_lt::ScaledFp16Buf{out_fp16, inv_s_view}, inv};
}

void c_mk2_rms_recomp_out(
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& w,
    at::Tensor& out) {
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0) return;
  const int vec_cols = static_cast<int>(cols >> 2);
  const int vec_shift = (vec_cols == 64) ? 6 : 8;
  const int64_t total4 = rows * vec_cols;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  c_mk2_rms_recomp_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
      inv_rms.const_data_ptr<float>(),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      vec_cols, vec_shift, total4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int Width>
__global__ __launch_bounds__(256) void c_mk2_rms_b1_partials_kernel(
    const float4* __restrict__ dn4,
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ skip4,
    int rows,
    float4* __restrict__ dx4,
    float4* __restrict__ partials_dw4,
    uint32_t* __restrict__ retire_dw = nullptr,
    float4* __restrict__ dw4 = nullptr,
    float4* __restrict__ partials_db4 = nullptr,
    uint32_t* __restrict__ retire_db = nullptr,
    float4* __restrict__ db4 = nullptr,
    const float4* __restrict__ skip2_4 = nullptr) {
  constexpr int kVecCols = Width / 4;
  constexpr int kRowsPerBlock = 256 / kVecCols;
  constexpr int kWarpsPerRow = kVecCols / 32;
  constexpr float kInvW = 1.0f / static_cast<float>(Width);

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kVecCols + tx;
  const float4 g4 = w4[tx];
  float4 acc_dg = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_db = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float sDots[kRowsPerBlock][kWarpsPerRow];

  const int row_step = gridDim.x * kRowsPerBlock;
  for (int base_r = blockIdx.x * kRowsPerBlock; base_r < rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float dot = 0.0f;
    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * kVecCols + tx;
      dy = dn4[off];
      xv = x4[off];
      inv = inv_rms[r];
      const float4 ux = f4_mul(dy, xv);
      if (partials_dw4 != nullptr) {
        acc_dg = f4_add(acc_dg, f4_scale(ux, inv));
      }
      dot = f4_sum(f4_mul(ux, g4));
    }
    dot = warp_reduce_sum(dot);
    if ((tx & 31) == 0) sDots[ty][tx >> 5] = dot;
    __syncthreads();
    if (r < rows) {
      float row_dot = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) row_dot = __fadd_rn(row_dot, sDots[ty][w]);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, kInvW)), __fmul_rn(inv, inv));
      const int64_t off = static_cast<int64_t>(r) * kVecCols + tx;
      float4 out = f4_sub(f4_scale(f4_mul(dy, g4), inv), f4_scale(xv, c2));
      if (skip4 != nullptr) {
        const float4 sk = skip4[off];
        out = f4_add(out, sk);
        if (partials_db4 != nullptr) acc_db = f4_add(acc_db, sk);
      }
      if (skip2_4 != nullptr) {
        out = f4_add(out, skip2_4[off]);
      }
      if (dx4 != nullptr) {
        dx4[off] = out;
      }
    }
    __syncthreads();
  }

  if (partials_dw4 != nullptr) {
    if constexpr (kRowsPerBlock == 1) {
      partials_dw4[static_cast<int64_t>(blockIdx.x) * kVecCols + tx] = acc_dg;
      if (retire_dw != nullptr) __threadfence();
    } else {
      __shared__ float4 smem_dg[kRowsPerBlock][kVecCols];
      smem_dg[ty][tx] = acc_dg;
      __syncthreads();
      if (ty == 0) {
        partials_dw4[static_cast<int64_t>(blockIdx.x) * kVecCols + tx] =
            f4_add(f4_add(smem_dg[0][tx], smem_dg[1][tx]), f4_add(smem_dg[2][tx], smem_dg[3][tx]));
        if (retire_dw != nullptr) __threadfence();
      }
    }
    if (retire_dw != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, kVecCols, partials_dw4, dw4, retire_dw);
    }
  }

  if (partials_db4 != nullptr) {
    if constexpr (kRowsPerBlock == 1) {
      partials_db4[static_cast<int64_t>(blockIdx.x) * kVecCols + tx] = acc_db;
      if (retire_db != nullptr) __threadfence();
    } else {
      __shared__ float4 smem_db[kRowsPerBlock][kVecCols];
      smem_db[ty][tx] = acc_db;
      __syncthreads();
      if (ty == 0) {
        partials_db4[static_cast<int64_t>(blockIdx.x) * kVecCols + tx] =
            f4_add(f4_add(smem_db[0][tx], smem_db[1][tx]), f4_add(smem_db[2][tx], smem_db[3][tx]));
        if (retire_db != nullptr) __threadfence();
      }
    }
    if (retire_db != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, kVecCols, partials_db4, db4, retire_db);
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_mk2_rms_b1_with_db(
    const at::Tensor& dn,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& skip_opt,
    bool need_dw,
    bool need_db) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto dx = at::empty_like(x);
  if (rows == 0) {
    return {dx,
            need_dw ? at::zeros_like(w) : at::Tensor(),
            need_db ? at::zeros_like(w) : at::Tensor()};
  }
  const bool has_skip = skip_opt.has_value() && skip_opt->defined();
  TORCH_CHECK(!need_db || has_skip, "c_mk2_rms_b1_with_db requires skip_opt when need_db is true");
  const float4* sk_p = has_skip
      ? reinterpret_cast<const float4*>(skip_opt->const_data_ptr<float>())
      : nullptr;
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const bool singlepass = ((need_dw || need_db) && active_c_mk2_mode() >= 2);
  auto dw = need_dw ? at::empty_like(w) : at::Tensor();
  auto db = need_db ? at::empty_like(w) : at::Tensor();

  if (cols == 256) {
    const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 15) / 16)), max_ctas);
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      c_mk2_rms_b1_partials_kernel<256><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), sk_p, static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          need_dw ? arena.partials_ptr() : nullptr,
          need_dw ? arena.alloc_retire_slot() : nullptr,
          need_dw ? reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()) : nullptr,
          need_db ? (arena.partials_ptr() + 256 * 256) : nullptr,
          need_db ? arena.alloc_retire_slot() : nullptr,
          need_db ? reinterpret_cast<float4*>(db.mutable_data_ptr<float>()) : nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* partials4 = need_dw
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
          : nullptr;
      c_mk2_rms_b1_partials_kernel<256><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), sk_p, static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          partials4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_dw) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            partials4, num_ctas, 64, 0, 64,
            reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), false, stream.stream());
      }
      if (need_db) db = c_col_sum_fp32(*skip_opt);
    }
  } else {
    TORCH_CHECK(cols == 1024, "c_mk2_rms_b1 supports cols 256 or 1024");
    const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 3) / 4)), max_ctas);
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      c_mk2_rms_b1_partials_kernel<1024><<<static_cast<unsigned>(num_ctas), dim3(256, 1), 0, stream>>>(
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), sk_p, static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          need_dw ? arena.partials_ptr() : nullptr,
          need_dw ? arena.alloc_retire_slot() : nullptr,
          need_dw ? reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()) : nullptr,
          need_db ? (arena.partials_ptr() + 256 * 256) : nullptr,
          need_db ? arena.alloc_retire_slot() : nullptr,
          need_db ? reinterpret_cast<float4*>(db.mutable_data_ptr<float>()) : nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* partials4 = need_dw
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
          : nullptr;
      c_mk2_rms_b1_partials_kernel<1024><<<static_cast<unsigned>(num_ctas), dim3(256, 1), 0, stream>>>(
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), sk_p, static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          partials4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_dw) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            partials4, num_ctas, 256, 0, 256,
            reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), false, stream.stream());
      }
      if (need_db) db = c_col_sum_fp32(*skip_opt);
    }
  }
  return {dx, dw, db};
}

std::tuple<at::Tensor, at::Tensor> c_mk2_rms_b1(
    const at::Tensor& dn,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& skip_opt,
    bool need_dw) {
  auto [dx, dw, unused_db] = c_mk2_rms_b1_with_db(dn, x, w, inv_rms, skip_opt, need_dw, false);
  (void)unused_db;
  return {dx, dw};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_mk2_rms_b1_final_w1024(
    const at::Tensor& dn,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& dy_skip_opt,
    bool need_dx,
    bool need_dw,
    bool need_db,
    const c10::optional<at::Tensor>& gx_b2_opt,
    const c10::optional<at::Tensor>& gw_norm_b2_opt) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const bool has_dy = dy_skip_opt.has_value() && dy_skip_opt->defined();
  const bool has_gx = need_dx && gx_b2_opt.has_value() && gx_b2_opt->defined();
  const bool has_gwn = need_dw && gw_norm_b2_opt.has_value() && gw_norm_b2_opt->defined();
  at::Tensor dx = need_dx ? (has_gx ? *gx_b2_opt : at::empty_like(x)) : at::Tensor();
  at::Tensor dw = need_dw ? (has_gwn ? *gw_norm_b2_opt : at::empty_like(w)) : at::Tensor();
  at::Tensor db = (need_db && has_dy)
      ? (rows > 0 ? at::empty_like(w) : at::zeros_like(w))
      : (need_db ? at::zeros_like(w) : at::Tensor());
  if (rows == 0) {
    if (need_dw && !has_gwn) dw.zero_();
    return {dx, dw, db};
  }
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int num_ctas = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 3) / 4)));
  float4* partials_base = (need_dw || (need_db && has_dy))
      ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
      : nullptr;
  float4* partials_dw4 = need_dw ? partials_base : nullptr;
  float4* partials_db4 = (need_db && has_dy) ? (partials_base + (need_dw ? num_ctas * 256 : 0)) : nullptr;
  const float4* sk_p = has_dy ? reinterpret_cast<const float4*>(dy_skip_opt->const_data_ptr<float>()) : nullptr;
  const float4* gx_p = has_gx ? reinterpret_cast<const float4*>(gx_b2_opt->const_data_ptr<float>()) : nullptr;
  float4* dx_p = need_dx ? reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()) : nullptr;

  c_mk2_rms_b1_partials_kernel<1024><<<static_cast<unsigned>(num_ctas), dim3(256, 1), 0, stream>>>(
      reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
      inv_rms.const_data_ptr<float>(), sk_p, static_cast<int>(rows),
      dx_p, partials_dw4, nullptr, nullptr, partials_db4, nullptr, nullptr, gx_p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (need_dw) {
    e113_fused_tf32::launch_reduce_partials_fp64(
        partials_dw4, num_ctas, 256, 0, 256,
        reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), has_gwn, stream.stream());
  }
  if (need_db && has_dy) {
    e113_fused_tf32::launch_reduce_partials_fp64(
        partials_db4, num_ctas, 256, 0, 256,
        reinterpret_cast<float4*>(db.mutable_data_ptr<float>()), false, stream.stream());
  }
  return {dx, dw, db};
}

template <int Width>
__global__ __launch_bounds__(256) void c_mk2_rms_b2_partials_kernel(
    const float4* __restrict__ u4,
    const float4* __restrict__ dn4,
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ inv_rms,
    int rows,
    float4* __restrict__ u_dn4,
    float4* __restrict__ u_x4,
    float4* __restrict__ partials_dw4,
    uint32_t* __restrict__ retire_dw = nullptr,
    float4* __restrict__ dw4 = nullptr) {
  constexpr int kVecCols = Width / 4;
  constexpr int kRowsPerBlock = 256 / kVecCols;
  constexpr int kWarpsPerRow = kVecCols / 32;
  constexpr float kInvW = 1.0f / static_cast<float>(Width);

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kVecCols + tx;
  const float4 g4 = w4[tx];
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float sUX[kRowsPerBlock][kWarpsPerRow];
  __shared__ float sUDNW[kRowsPerBlock][kWarpsPerRow];
  __shared__ float sXDNW[kRowsPerBlock][kWarpsPerRow];

  const int row_step = gridDim.x * kRowsPerBlock;
  for (int base_r = blockIdx.x * kRowsPerBlock; base_r < rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dn = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dnw = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float d_ux = 0.0f, d_udnw = 0.0f, d_xdnw = 0.0f;

    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * kVecCols + tx;
      u = u4[off];
      dn = dn4[off];
      xv = x4[off];
      inv = inv_rms[r];
      dnw = f4_mul(dn, g4);
      d_ux = f4_sum(f4_mul(u, xv));
      d_udnw = f4_sum(f4_mul(u, dnw));
      d_xdnw = f4_sum(f4_mul(xv, dnw));
    }
    d_ux = warp_reduce_sum(d_ux);
    d_udnw = warp_reduce_sum(d_udnw);
    d_xdnw = warp_reduce_sum(d_xdnw);
    if ((tx & 31) == 0) {
      const int wid = tx >> 5;
      sUX[ty][wid] = d_ux;
      sUDNW[ty][wid] = d_udnw;
      sXDNW[ty][wid] = d_xdnw;
    }
    __syncthreads();

    if (r < rows) {
      float a_ux = 0.0f, a_udnw = 0.0f, a_xdnw = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) {
        a_ux = __fadd_rn(a_ux, sUX[ty][w]);
        a_udnw = __fadd_rn(a_udnw, sUDNW[ty][w]);
        a_xdnw = __fadd_rn(a_xdnw, sXDNW[ty][w]);
      }
      const float inv2 = __fmul_rn(inv, inv);
      const float s1 = __fmul_rn(__fmul_rn(inv2, inv), kInvW);
      const float cross_bar = -__fmul_rn(s1, a_ux);
      const float4 scaled_bar = f4_add(f4_scale(u, inv), f4_scale(xv, cross_bar));
      const int64_t off = static_cast<int64_t>(r) * kVecCols + tx;

      if (u_dn4 != nullptr) {
        u_dn4[off] = f4_mul(scaled_bar, g4);
      }
      if (partials_dw4 != nullptr) {
        acc_dw = f4_add(acc_dw, f4_mul(scaled_bar, dn));
      }
      if (u_x4 != nullptr) {
        const float c_u = __fmul_rn(s1, a_xdnw);
        const float c_x = __fmul_rn(
            s1,
            __fmaf_rn(__fmul_rn(3.0f, __fmul_rn(inv2, kInvW)), __fmul_rn(a_ux, a_xdnw), -a_udnw));
        u_x4[off] = f4_add(f4_sub(f4_scale(dnw, cross_bar), f4_scale(u, c_u)), f4_scale(xv, c_x));
      }
    }
    __syncthreads();
  }

  if (partials_dw4 != nullptr) {
    if constexpr (kRowsPerBlock == 1) {
      partials_dw4[static_cast<int64_t>(blockIdx.x) * kVecCols + tx] = acc_dw;
      if (retire_dw != nullptr) __threadfence();
    } else {
      __shared__ float4 smem_dw[kRowsPerBlock][kVecCols];
      smem_dw[ty][tx] = acc_dw;
      __syncthreads();
      if (ty == 0) {
        partials_dw4[static_cast<int64_t>(blockIdx.x) * kVecCols + tx] =
            f4_add(f4_add(smem_dw[0][tx], smem_dw[1][tx]), f4_add(smem_dw[2][tx], smem_dw[3][tx]));
        if (retire_dw != nullptr) __threadfence();
      }
    }
    if (retire_dw != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, kVecCols, partials_dw4, dw4, retire_dw);
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_mk2_rms_b2(
    const at::Tensor& u,
    const at::Tensor& dn,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    bool need_udn,
    bool need_ux,
    bool need_dw) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto u_dn = need_udn ? at::empty_like(dn) : at::Tensor();
  auto u_x = need_ux ? at::empty_like(x) : at::Tensor();
  if (rows == 0 || (!need_udn && !need_ux && !need_dw)) {
    return {u_dn, u_x, need_dw ? at::zeros_like(w) : at::Tensor()};
  }

  const bool singlepass = (need_dw && active_c_mk2_mode() >= 2);
  auto dw = need_dw ? at::empty_like(w) : at::Tensor();
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  float4* udn_p = need_udn ? reinterpret_cast<float4*>(u_dn.mutable_data_ptr<float>()) : nullptr;
  float4* ux_p = need_ux ? reinterpret_cast<float4*>(u_x.mutable_data_ptr<float>()) : nullptr;

  if (cols == 256) {
    const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 15) / 16)), max_ctas);
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      c_mk2_rms_b2_partials_kernel<256><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(u.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), static_cast<int>(rows),
          udn_p, ux_p,
          arena.partials_ptr(),
          arena.alloc_retire_slot(),
          reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* partials4 = need_dw
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
          : nullptr;
      c_mk2_rms_b2_partials_kernel<256><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(u.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), static_cast<int>(rows),
          udn_p, ux_p, partials4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_dw) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            partials4, num_ctas, 64, 0, 64,
            reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), false, stream.stream());
      }
    }
  } else {
    TORCH_CHECK(cols == 1024, "c_mk2_rms_b2 supports cols 256 or 1024");
    const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 3) / 4)), max_ctas);
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      c_mk2_rms_b2_partials_kernel<1024><<<static_cast<unsigned>(num_ctas), dim3(256, 1), 0, stream>>>(
          reinterpret_cast<const float4*>(u.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), static_cast<int>(rows),
          udn_p, ux_p,
          arena.partials_ptr(),
          arena.alloc_retire_slot(),
          reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* partials4 = need_dw
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
          : nullptr;
      c_mk2_rms_b2_partials_kernel<1024><<<static_cast<unsigned>(num_ctas), dim3(256, 1), 0, stream>>>(
          reinterpret_cast<const float4*>(u.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(dn.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(), static_cast<int>(rows),
          udn_p, ux_p, partials4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_dw) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            partials4, num_ctas, 256, 0, 256,
            reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), false, stream.stream());
      }
    }
  }
  return {u_dn, u_x, dw};
}

__global__ __launch_bounds__(256) void c_mk2_gate_fwd_fp32_vec4_kernel(
    const float4* __restrict__ proj4,
    float4* __restrict__ out4,
    int64_t total4,
    int shift,
    int64_t h_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const int64_t r = idx >> shift;
  const int64_t c4 = idx & (h_vec4 - 1);
  const int64_t base4 = r * (2 * h_vec4) + c4;
  const float4 v = proj4[base4];
  const float4 g = proj4[base4 + h_vec4];
  out4[idx] = make_float4(
      __fmul_rn(v.x, c_exact_sigmoid(g.x)), __fmul_rn(v.y, c_exact_sigmoid(g.y)),
      __fmul_rn(v.z, c_exact_sigmoid(g.z)), __fmul_rn(v.w, c_exact_sigmoid(g.w)));
}

__global__ __launch_bounds__(256) void c_mk2_gate_b1_fp32_recomp_vec4_kernel(
    const float4* __restrict__ dg4,
    const float4* __restrict__ proj4,
    float4* __restrict__ gated4,
    float4* __restrict__ dp4,
    int64_t total4,
    int shift,
    int64_t h_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const int64_t r = idx >> shift;
  const int64_t c4 = idx & (h_vec4 - 1);
  const int64_t base4 = r * (2 * h_vec4) + c4;
  const float4 v = proj4[base4];
  const float4 g = proj4[base4 + h_vec4];
  const float4 dy = dg4[idx];
  const float sx = c_exact_sigmoid(g.x);
  const float sy = c_exact_sigmoid(g.y);
  const float sz = c_exact_sigmoid(g.z);
  const float sw = c_exact_sigmoid(g.w);
  if (gated4 != nullptr) {
    gated4[idx] = make_float4(
        __fmul_rn(v.x, sx), __fmul_rn(v.y, sy), __fmul_rn(v.z, sz), __fmul_rn(v.w, sw));
  }
  dp4[base4] = make_float4(
      __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
  dp4[base4 + h_vec4] = make_float4(
      __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
      __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
      __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
      __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
}

__global__ __launch_bounds__(256) void c_mk2_gate_b2_fp32_vec4_kernel(
    const float4* __restrict__ udp4,
    const float4* __restrict__ dg4,
    const float4* __restrict__ proj4,
    float4* __restrict__ udg4,
    float4* __restrict__ up4,
    int64_t total4,
    int shift,
    int64_t h_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const int64_t r = idx >> shift;
  const int64_t c4 = idx & (h_vec4 - 1);
  const int64_t base4 = r * (2 * h_vec4) + c4;
  const float4 v = proj4[base4];
  const float4 g = proj4[base4 + h_vec4];
  const float4 dy = dg4[idx];
  const float4 dv = udp4[base4];
  const float4 dgate = udp4[base4 + h_vec4];
  float4 opv, opg, oup;
  c_mk2_gate_b2_scalar(v.x, g.x, dy.x, dv.x, dgate.x, opv.x, opg.x, oup.x);
  c_mk2_gate_b2_scalar(v.y, g.y, dy.y, dv.y, dgate.y, opv.y, opg.y, oup.y);
  c_mk2_gate_b2_scalar(v.z, g.z, dy.z, dv.z, dgate.z, opv.z, opg.z, oup.z);
  c_mk2_gate_b2_scalar(v.w, g.w, dy.w, dv.w, dgate.w, opv.w, opg.w, oup.w);
  if (udg4 != nullptr) udg4[idx] = oup;
  if (up4 != nullptr) {
    up4[base4] = opv;
    up4[base4 + h_vec4] = opg;
  }
}

__global__ __launch_bounds__(256) void c_mk2_gate_b1_colsum_fp32_kernel(
    const float4* __restrict__ dg4,
    const float4* __restrict__ proj4,
    float4* __restrict__ gated4,
    float4* __restrict__ dp4,
    float4* __restrict__ partials4,
    float4* __restrict__ db_in4,
    uint32_t* __restrict__ retire_cnt,
    int rows,
    int h_vec4) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  __shared__ float4 smem_v[4][64];
  __shared__ float4 smem_g[4][64];
  for (int c_base = 0; c_base < h_vec4; c_base += 64) {
    const int c4 = c_base + tx;
    float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = r_begin + ty; r < r_end; r += 4) {
      const int64_t g_off = static_cast<int64_t>(r) * h_vec4 + c4;
      const int64_t p_off = static_cast<int64_t>(r) * (2 * h_vec4) + c4;
      const float4 dy = dg4[g_off];
      const float4 v = proj4[p_off];
      const float4 g = proj4[p_off + h_vec4];
      const float sx = c_exact_sigmoid(g.x);
      const float sy = c_exact_sigmoid(g.y);
      const float sz = c_exact_sigmoid(g.z);
      const float sw = c_exact_sigmoid(g.w);
      if (gated4 != nullptr) {
        gated4[g_off] = make_float4(
            __fmul_rn(v.x, sx), __fmul_rn(v.y, sy), __fmul_rn(v.z, sz), __fmul_rn(v.w, sw));
      }
      const float4 dv = make_float4(
          __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
      const float4 dgate = make_float4(
          __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
      dp4[p_off] = dv;
      dp4[p_off + h_vec4] = dgate;
      if (db_in4 != nullptr) {
        acc_v = f4_add(acc_v, dv);
        acc_g = f4_add(acc_g, dgate);
      }
    }
    if (db_in4 != nullptr) {
      smem_v[ty][tx] = acc_v;
      smem_g[ty][tx] = acc_g;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + c4] =
            f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
        partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + h_vec4 + c4] =
            f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
      }
      __syncthreads();
    }
  }
  if (db_in4 != nullptr) {
    __threadfence();
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 2 * h_vec4, partials4, db_in4, retire_cnt);
  }
}

__global__ __launch_bounds__(256) void c_mk2_gate_b2_colsum_fp32_kernel(
    const float4* __restrict__ udp4,
    const float4* __restrict__ dg4,
    const float4* __restrict__ proj4,
    float4* __restrict__ udg4,
    float4* __restrict__ up4,
    float4* __restrict__ partials4,
    float4* __restrict__ db_in4,
    uint32_t* __restrict__ retire_cnt,
    int rows,
    int h_vec4) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  __shared__ float4 smem_v[4][64];
  __shared__ float4 smem_g[4][64];
  for (int c_base = 0; c_base < h_vec4; c_base += 64) {
    const int c4 = c_base + tx;
    float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = r_begin + ty; r < r_end; r += 4) {
      const int64_t g_off = static_cast<int64_t>(r) * h_vec4 + c4;
      const int64_t p_off = static_cast<int64_t>(r) * (2 * h_vec4) + c4;
      const float4 dv_in = udp4[p_off];
      const float4 dg_in = udp4[p_off + h_vec4];
      const float4 dy = dg4[g_off];
      const float4 v = proj4[p_off];
      const float4 g = proj4[p_off + h_vec4];
      float4 opv, opg, oup;
      c_mk2_gate_b2_scalar(v.x, g.x, dy.x, dv_in.x, dg_in.x, opv.x, opg.x, oup.x);
      c_mk2_gate_b2_scalar(v.y, g.y, dy.y, dv_in.y, dg_in.y, opv.y, opg.y, oup.y);
      c_mk2_gate_b2_scalar(v.z, g.z, dy.z, dv_in.z, dg_in.z, opv.z, opg.z, oup.z);
      c_mk2_gate_b2_scalar(v.w, g.w, dy.w, dv_in.w, dg_in.w, opv.w, opg.w, oup.w);
      if (udg4 != nullptr) udg4[g_off] = oup;
      if (up4 != nullptr) {
        up4[p_off] = opv;
        up4[p_off + h_vec4] = opg;
      }
      if (db_in4 != nullptr) {
        acc_v = f4_add(acc_v, opv);
        acc_g = f4_add(acc_g, opg);
      }
    }
    if (db_in4 != nullptr) {
      smem_v[ty][tx] = acc_v;
      smem_g[ty][tx] = acc_g;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + c4] =
            f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
        partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + h_vec4 + c4] =
            f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
      }
      __syncthreads();
    }
  }
  if (db_in4 != nullptr) {
    __threadfence();
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 2 * h_vec4, partials4, db_in4, retire_cnt);
  }
}

// Single-Pass Delayed-Scale FP16 SwiGLU Gate Kernels (h_vec4 = 128 or 512)
template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_mk2_gate_fwd_delayed_fp16_kernel(
    const uint2* __restrict__ proj_nobias16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pn,
    const float4* __restrict__ b_in4,
    uint2* __restrict__ gated_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_gated,
    const float* __restrict__ w_out_inv_s,
    float* __restrict__ out_alpha_wout,
    uint32_t* __restrict__ g_max_bits,
    uint32_t* __restrict__ retire_cnt,
    int rows,
    int h_vec4) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * h_vec4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int h_mask = h_vec4 - 1;
  const int shift = (h_vec4 == 128) ? 7 : 9;
  const float inv_pn = slot_pn->inv_scale;
  const float sc_g = kInitOnly ? 1.0f : slot_gated->scale;

  if constexpr (!kInitOnly) {
    if (blockIdx.x == 0 && tid == 0 && out_alpha_wout != nullptr) {
      *out_alpha_wout = slot_gated->inv_scale * (*w_out_inv_s);
    }
  }

  float max_pn = 0.0f;
  float max_g = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int64_t r = i >> shift;
    const int c4 = static_cast<int>(i & h_mask);
    const int64_t base4 = r * (2 * h_vec4) + c4;
    const float4 pv = e113_lt::unpack_fp16x4_to_f4_scaled(proj_nobias16x4[base4], inv_pn);
    const float4 pg = e113_lt::unpack_fp16x4_to_f4_scaled(proj_nobias16x4[base4 + h_vec4], inv_pn);
    const float4 v = f4_add(pv, b_in4[c4]);
    const float4 g = f4_add(pg, b_in4[h_vec4 + c4]);
    const float4 out = make_float4(
        __fmul_rn(v.x, c_exact_sigmoid(g.x)), __fmul_rn(v.y, c_exact_sigmoid(g.y)),
        __fmul_rn(v.z, c_exact_sigmoid(g.z)), __fmul_rn(v.w, c_exact_sigmoid(g.w)));
    max_g = fmaxf(max_g, e113_lt::f4_amax_val(out));
    if constexpr (!kInitOnly) {
      max_pn = fmaxf(max_pn, fmaxf(e113_lt::f4_amax_val(pv), e113_lt::f4_amax_val(pg)));
      gated_fp16x4[i] = e113_lt::pack_f4_to_fp16x4_scaled(out, sc_g);
    }
  }

  if constexpr (kInitOnly) {
    c_finalize_init_slot_256(tid, max_g, g_max_bits, retire_cnt, slot_gated);
  } else {
    e113_lt::reduce_cta_amax_256(tid, max_pn, &slot_pn->next_amax_bits);
    e113_lt::reduce_cta_amax_256(tid, max_g, &slot_gated->next_amax_bits);
  }
}

template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_mk2_gate_b1_colsum_delayed_fp16_kernel(
    const uint2* __restrict__ dg_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dg,
    const uint2* __restrict__ proj_nobias16x4,
    const float* __restrict__ pn_inv_s_ptr,
    const float4* __restrict__ b_in4,
    uint2* __restrict__ dp_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp,
    float4* __restrict__ partials4,
    float4* __restrict__ db_in4,
    uint32_t* __restrict__ retire_cnt,
    uint32_t* __restrict__ g_max_bits,
    const float* __restrict__ partner_inv_s0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1,
    int rows,
    int h_vec4) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_dg = slot_dg->inv_scale;
  const float inv_pn = *pn_inv_s_ptr;
  const float sc_dp = kInitOnly ? 1.0f : slot_dp->scale;

  if constexpr (!kInitOnly) {
    if (bid == 0 && tid == 0) {
      const float inv_dp = slot_dp->inv_scale;
      if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) *out_alpha0 = inv_dp * (*partner_inv_s0);
      if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) *out_alpha1 = inv_dp * (*partner_inv_s1);
    }
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;

  float max_dg = 0.0f;
  float max_dp = 0.0f;
  __shared__ float4 smem_v[4][64];
  __shared__ float4 smem_g[4][64];

  for (int c_base = 0; c_base < h_vec4; c_base += 64) {
    const int c4 = c_base + tx;
    const float4 bv = b_in4[c4];
    const float4 bg = b_in4[h_vec4 + c4];
    float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int r = r_begin + ty; r < r_end; r += 4) {
      const int64_t g_off = static_cast<int64_t>(r) * h_vec4 + c4;
      const int64_t p_off = static_cast<int64_t>(r) * (2 * h_vec4) + c4;
      const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dg_fp16x4[g_off], inv_dg);
      const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(proj_nobias16x4[p_off], inv_pn), bv);
      const float4 g = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(proj_nobias16x4[p_off + h_vec4], inv_pn), bg);
      const float sx = c_exact_sigmoid(g.x);
      const float sy = c_exact_sigmoid(g.y);
      const float sz = c_exact_sigmoid(g.z);
      const float sw = c_exact_sigmoid(g.w);
      const float4 dv = make_float4(
          __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
      const float4 dgate = make_float4(
          __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
      max_dp = fmaxf(max_dp, fmaxf(e113_lt::f4_amax_val(dv), e113_lt::f4_amax_val(dgate)));
      if constexpr (!kInitOnly) {
        max_dg = fmaxf(max_dg, e113_lt::f4_amax_val(dy));
        dp_fp16x4[p_off] = e113_lt::pack_f4_to_fp16x4_scaled(dv, sc_dp);
        dp_fp16x4[p_off + h_vec4] = e113_lt::pack_f4_to_fp16x4_scaled(dgate, sc_dp);
        if (db_in4 != nullptr) {
          acc_v = f4_add(acc_v, dv);
          acc_g = f4_add(acc_g, dgate);
        }
      }
    }

    if constexpr (!kInitOnly) {
      if (db_in4 != nullptr) {
        smem_v[ty][tx] = acc_v;
        smem_g[ty][tx] = acc_g;
        __syncthreads();
        if (ty == 0) {
          partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + c4] =
              f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
          partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + h_vec4 + c4] =
              f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
          __threadfence();
        }
        __syncthreads();
      }
    }
  }

  if constexpr (kInitOnly) {
    c_finalize_init_slot_256(tid, max_dp, g_max_bits, retire_cnt, slot_dp);
  } else {
    e113_lt::reduce_cta_amax_256(tid, max_dg, &slot_dg->next_amax_bits);
    e113_lt::reduce_cta_amax_256(tid, max_dp, &slot_dp->next_amax_bits);
    if (db_in4 != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 2 * h_vec4, partials4, db_in4, retire_cnt);
    }
  }
}

template <bool kInitOnly>
__global__ __launch_bounds__(256) void c_mk2_gate_b2_colsum_delayed_fp16_kernel(
    const uint2* __restrict__ udp_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_udp,
    const uint2* __restrict__ dg_fp16x4,
    const float* __restrict__ dg_inv_s_ptr,
    const uint2* __restrict__ proj_nobias16x4,
    const float* __restrict__ pn_inv_s_ptr,
    const float4* __restrict__ b_in4,
    uint2* __restrict__ udg_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_udg,
    uint2* __restrict__ up_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_up,
    float4* __restrict__ partials4,
    float4* __restrict__ db_in4,
    uint32_t* __restrict__ retire_cnt,
    uint32_t* __restrict__ g_max_udg,
    uint32_t* __restrict__ g_max_up,
    const float* __restrict__ w_out_inv_s,
    float* __restrict__ out_alpha_udy,
    const float* __restrict__ dy_inv_s,
    float* __restrict__ out_alpha_dwout,
    const float* __restrict__ w_in_inv_s,
    float* __restrict__ out_alpha_un,
    const float* __restrict__ normed_inv_s,
    float* __restrict__ out_alpha_dwin_b,
    int rows,
    int h_vec4) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_udp = slot_udp->inv_scale;
  const float inv_dg = *dg_inv_s_ptr;
  const float inv_pn = *pn_inv_s_ptr;
  const float sc_udg = (!kInitOnly && slot_udg != nullptr) ? slot_udg->scale : 1.0f;
  const float sc_up = (!kInitOnly && slot_up != nullptr) ? slot_up->scale : 1.0f;

  if constexpr (!kInitOnly) {
    if (bid == 0 && tid == 0) {
      if (slot_udg != nullptr) {
        const float inv_udg = slot_udg->inv_scale;
        if (out_alpha_udy != nullptr && w_out_inv_s != nullptr) *out_alpha_udy = inv_udg * (*w_out_inv_s);
        if (out_alpha_dwout != nullptr && dy_inv_s != nullptr) *out_alpha_dwout = (*dy_inv_s) * inv_udg;
      }
      if (slot_up != nullptr) {
        const float inv_up = slot_up->inv_scale;
        if (out_alpha_un != nullptr && w_in_inv_s != nullptr) *out_alpha_un = inv_up * (*w_in_inv_s);
        if (out_alpha_dwin_b != nullptr && normed_inv_s != nullptr) *out_alpha_dwin_b = inv_up * (*normed_inv_s);
      }
    }
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;

  float max_udp = 0.0f;
  float max_udg = 0.0f;
  float max_up = 0.0f;
  __shared__ float4 smem_v[4][64];
  __shared__ float4 smem_g[4][64];

  for (int c_base = 0; c_base < h_vec4; c_base += 64) {
    const int c4 = c_base + tx;
    const float4 bv = b_in4[c4];
    const float4 bg = b_in4[h_vec4 + c4];
    float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int r = r_begin + ty; r < r_end; r += 4) {
      const int64_t g_off = static_cast<int64_t>(r) * h_vec4 + c4;
      const int64_t p_off = static_cast<int64_t>(r) * (2 * h_vec4) + c4;
      const float4 dv_in = e113_lt::unpack_fp16x4_to_f4_scaled(udp_fp16x4[p_off], inv_udp);
      const float4 dg_in = e113_lt::unpack_fp16x4_to_f4_scaled(udp_fp16x4[p_off + h_vec4], inv_udp);
      const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dg_fp16x4[g_off], inv_dg);
      const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(proj_nobias16x4[p_off], inv_pn), bv);
      const float4 g = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(proj_nobias16x4[p_off + h_vec4], inv_pn), bg);

      float4 opv, opg, oup;
      c_mk2_gate_b2_scalar(v.x, g.x, dy.x, dv_in.x, dg_in.x, opv.x, opg.x, oup.x);
      c_mk2_gate_b2_scalar(v.y, g.y, dy.y, dv_in.y, dg_in.y, opv.y, opg.y, oup.y);
      c_mk2_gate_b2_scalar(v.z, g.z, dy.z, dv_in.z, dg_in.z, opv.z, opg.z, oup.z);
      c_mk2_gate_b2_scalar(v.w, g.w, dy.w, dv_in.w, dg_in.w, opv.w, opg.w, oup.w);

      max_udg = fmaxf(max_udg, e113_lt::f4_amax_val(oup));
      max_up = fmaxf(max_up, fmaxf(e113_lt::f4_amax_val(opv), e113_lt::f4_amax_val(opg)));
      if constexpr (!kInitOnly) {
        max_udp = fmaxf(max_udp, fmaxf(e113_lt::f4_amax_val(dv_in), e113_lt::f4_amax_val(dg_in)));
        if (udg_fp16x4 != nullptr) udg_fp16x4[g_off] = e113_lt::pack_f4_to_fp16x4_scaled(oup, sc_udg);
        if (up_fp16x4 != nullptr) {
          up_fp16x4[p_off] = e113_lt::pack_f4_to_fp16x4_scaled(opv, sc_up);
          up_fp16x4[p_off + h_vec4] = e113_lt::pack_f4_to_fp16x4_scaled(opg, sc_up);
        }
        if (db_in4 != nullptr) {
          acc_v = f4_add(acc_v, opv);
          acc_g = f4_add(acc_g, opg);
        }
      }
    }

    if constexpr (!kInitOnly) {
      if (db_in4 != nullptr) {
        smem_v[ty][tx] = acc_v;
        smem_g[ty][tx] = acc_g;
        __syncthreads();
        if (ty == 0) {
          partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + c4] =
              f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
          partials4[static_cast<int64_t>(bid) * (2 * h_vec4) + h_vec4 + c4] =
              f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
          __threadfence();
        }
        __syncthreads();
      }
    }
  }

  if constexpr (kInitOnly) {
    c_finalize_init_two_slots_256(tid, max_udg, g_max_udg, slot_udg, max_up, g_max_up, slot_up, retire_cnt);
  } else {
    e113_lt::reduce_cta_amax_256(tid, max_udp, &slot_udp->next_amax_bits);
    if (udg_fp16x4 != nullptr && slot_udg != nullptr) {
      e113_lt::reduce_cta_amax_256(tid, max_udg, &slot_udg->next_amax_bits);
    }
    if (up_fp16x4 != nullptr && slot_up != nullptr) {
      e113_lt::reduce_cta_amax_256(tid, max_up, &slot_up->next_amax_bits);
    }
    if (db_in4 != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 2 * h_vec4, partials4, db_in4, retire_cnt);
    }
  }
}

class CFFNBranchMK2B1Node : public torch::autograd::Function<CFFNBranchMK2B1Node> {
 public:
  static constexpr int64_t kFlashTile = 8192;

  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,           // 0: [rows, W]
      const at::Tensor& x,              // 1: [rows, W]
      const at::Tensor& w_norm,         // 2: [W]
      const at::Tensor& w_in,           // 3: [2*H, W]
      const at::Tensor& b_in,           // 4: [2*H]
      const at::Tensor& w_out,          // 5: [W, H]
      const at::Tensor& inv_rms,        // 6: [rows] (detached)
      const at::Tensor& proj_saved,     // 7: [rows, 2*H] (detached)
      const at::Tensor& proj_inv_s,     // 8: (detached)
      const at::Tensor& normed_saved,   // 9: (detached)
      const at::Tensor& normed_inv_s,   // 10: (detached)
      int64_t mk2_arg) {                // 11
    ctx->set_materialize_grads(false);
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;
    const bool fp32_node = (mk2_arg >= 10);
    const int64_t mk2 = fp32_node ? (mk2_arg - 10) : mk2_arg;
    const auto stream = at::cuda::getCurrentCUDAStream(dev);

    if (mk2 == 2) {
      const void* anchor = w_in.const_data_ptr<float>();
      auto w_in_ref = e113_lt::get_cached_fp16_weight(w_in);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto slot_dg = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_B1_Dg);
      auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_B1_Dp);

      const float* d_alpha_dg = nullptr;
      auto [dy_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          dy_c, false, anchor, kRoleFFN_B1_Dy, w_out_ref.d_inv_s, &d_alpha_dg, nullptr, nullptr, slot_dg.scale_if_warm());
      (void)unused_db;
      auto dg_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
          dev, dy_fp16.ref(), w_out_ref, anchor, kRoleFFN_B1_Dg, d_alpha_dg);

      auto dp_fp16 = at::empty({rows, 2 * hidden}, x.options().dtype(at::kHalf));
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_dn = arena.alloc_scalar();
      cudaStream_t raw_stream = stream.stream();
      if (rows > 0) {
        if (!slot_dp.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
          c_mk2_gate_b1_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, raw_stream>>>(
              reinterpret_cast<const uint2*>(dg_fp16.data.const_data_ptr()), slot_dg.d_slot,
              reinterpret_cast<const uint2*>(proj_saved.const_data_ptr()), proj_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
              nullptr, slot_dp.d_slot, nullptr, nullptr, arena.alloc_retire_slot(), arena.alloc_amax_slot(),
              nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(h_vec4));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_dp.host_init_ptr = true;
        }
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
        c_mk2_gate_b1_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, raw_stream>>>(
            reinterpret_cast<const uint2*>(dg_fp16.data.const_data_ptr()), slot_dg.d_slot,
            reinterpret_cast<const uint2*>(proj_saved.const_data_ptr()), proj_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(dp_fp16.data_ptr()), slot_dp.d_slot,
            nullptr, nullptr, nullptr, nullptr,
            w_in_ref.d_inv_s, d_alpha_dn, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(h_vec4));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(
            dev, slot_dp, nullptr, 0, static_cast<int>(2 * h_vec4), static_cast<int>(2 * h_vec4), raw_stream);
      }

      e113_lt::ScaledFp16Ref dp_ref{dp_fp16.const_data_ptr(), rows, 2 * hidden, 2 * hidden, slot_dp.d_inv_s()};
      auto dn = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w_in_ref, c10::nullopt, d_alpha_dn);
      auto [dx, dw_unused] = c_mk2_rms_b1(dn, x, w_norm, inv_rms, dy_c, false);
      (void)dw_unused;
      ctx->save_for_backward({
          dy_fp16.data, dy_fp16.inv_s, x, w_norm, w_in, b_in, w_out, inv_rms,
          proj_saved, proj_inv_s, normed_saved, normed_inv_s,
          dg_fp16.data, dg_fp16.inv_s, dp_fp16, slot_dp.inv_s_view, dn});
      ctx->saved_data["mk2"] = 2;
      return dx;
    }

    if (mk2 == 3) {
      auto dn = at::empty_like(x);
      if (rows > 0) {
        const int64_t tile_cap = std::min<int64_t>(kFlashTile, rows);
        auto normed_buf = at::empty({tile_cap, cols}, x.options());
        auto proj_buf = at::empty({tile_cap, 2 * hidden}, x.options());
        auto dp_buf = at::empty({tile_cap, 2 * hidden}, x.options());
        for (int64_t r0 = 0, tr = 0; r0 < rows; r0 += tr) {
          const int64_t rem = rows - r0;
          tr = (rem > kFlashTile && (rem - kFlashTile) < 1024)
              ? (rem / 2)
              : std::min<int64_t>(kFlashTile, rem);
          auto x_tile = x.narrow(0, r0, tr);
          auto inv_tile = inv_rms.narrow(0, r0, tr);
          auto dy_tile = dy_c.narrow(0, r0, tr);
          auto normed_tile = normed_buf.narrow(0, 0, tr);
          auto proj_tile = proj_buf.narrow(0, 0, tr);
          auto dp_tile = dp_buf.narrow(0, 0, tr);

          c_mk2_rms_recomp_out(x_tile, inv_tile, w_norm, normed_tile);
          if (!e113_lt::lt_linear_fwd_out_impl(normed_tile, w_in, b_in, c10::nullopt, proj_tile, fp32_node)) {
            proj_tile.copy_(e113_lt::lt_linear_fwd(normed_tile, w_in, b_in, c10::nullopt, fp32_node));
          }
          auto dg_tile = e113_lt::lt_linear_bwd_dx(dy_tile, w_out, c10::nullopt, fp32_node);
          const int64_t t4 = tr * h_vec4;
          c_mk2_gate_b1_fp32_recomp_vec4_kernel<<<static_cast<unsigned>((t4 + 255) / 256), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dg_tile.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(proj_tile.const_data_ptr<float>()),
              nullptr, reinterpret_cast<float4*>(dp_tile.mutable_data_ptr<float>()),
              t4, shift, h_vec4);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          dn.narrow(0, r0, tr).copy_(e113_lt::lt_linear_bwd_dx(dp_tile, w_in, c10::nullopt, fp32_node));
        }
      }
      auto [dx, dw_unused] = c_mk2_rms_b1(dn, x, w_norm, inv_rms, dy_c, false);
      (void)dw_unused;
      ctx->save_for_backward({
          dy_c, at::Tensor(), x, w_norm, w_in, b_in, w_out, inv_rms,
          at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(),
          at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), dn});
      ctx->saved_data["mk2"] = 3;
      ctx->saved_data["fp32_node"] = fp32_node;
      return dx;
    }

    auto x_aligned = prep_aligned16(x);
    auto dg = e113_lt::lt_linear_bwd_dx(dy_c, w_out, c10::nullopt, fp32_node);
    auto dp = at::empty_like(proj_saved);
    const int64_t total4 = rows * h_vec4;
    if (total4 > 0) {
      c_mk2_gate_b1_fp32_recomp_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(dg.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(proj_saved.const_data_ptr<float>()),
          nullptr, reinterpret_cast<float4*>(dp.mutable_data_ptr<float>()),
          total4, shift, h_vec4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto dn = e113_lt::lt_linear_bwd_dx(dp, w_in, c10::nullopt, fp32_node);
    auto [dx, dw_unused] = c_mk2_rms_b1(dn, x_aligned, w_norm, inv_rms, dy_c, false);
    (void)dw_unused;
    ctx->save_for_backward({
        dy_c, at::Tensor(), x_aligned, w_norm, w_in, b_in, w_out, inv_rms,
        proj_saved, at::Tensor(), normed_saved, at::Tensor(),
        dg, at::Tensor(), dp, at::Tensor(), dn});
    ctx->saved_data["mk2"] = 1;
    ctx->saved_data["fp32_node"] = fp32_node;
    return dx;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_in = grads[0];
    if (!u_in.defined()) return variable_list(12);
    const auto s = ctx->get_saved_variables();
    const auto& dy_s = s[0];
    const auto& dy_inv_s = s[1];
    const auto& x = s[2];
    const auto& w_norm = s[3];
    const auto& w_in = s[4];
    const auto& b_in = s[5];
    const auto& w_out = s[6];
    const auto& inv_rms = s[7];
    const auto& proj_s = s[8];
    const auto& proj_inv_s = s[9];
    const auto& normed_s = s[10];
    const auto& normed_inv_s = s[11];
    const auto& dg_s = s[12];
    const auto& dg_inv_s = s[13];
    const auto& dp_s = s[14];
    const auto& dp_inv_s = s[15];
    const auto& dn = s[16];
    const int64_t mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = ctx->saved_data.find("fp32_node") != ctx->saved_data.end() &&
                           ctx->saved_data["fp32_node"].toBool();
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);

    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;

    const bool need_dy = ctx->needs_input_grad(0);
    const bool need_x = ctx->needs_input_grad(1);
    const bool need_wn = ctx->needs_input_grad(2);
    const bool need_win = ctx->needs_input_grad(3);
    const bool need_bin = ctx->needs_input_grad(4);
    const bool need_wout = ctx->needs_input_grad(5);

    auto u = prep_aligned16(u_in);
    auto [u_dn, u_x_b2, dw_norm_b2] = c_mk2_rms_b2(u, dn, x, w_norm, inv_rms, true, need_x, need_wn);
    const auto stream = at::cuda::getCurrentCUDAStream(dev);

    if (mk2 == 2) {
      const void* anchor = w_in.const_data_ptr<float>();
      auto w_in_ref = e113_lt::get_cached_fp16_weight(w_in);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto slot_udp = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_B2_Udp);
      auto slot_udg = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_B2_Udg);
      auto slot_up = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_B2_Up);

      e113_lt::ScaledFp16Ref dy_ref{dy_s.const_data_ptr(), rows, cols, cols, dy_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref normed_ref{normed_s.const_data_ptr(), rows, cols, cols, normed_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref dp_ref{dp_s.const_data_ptr(), rows, 2 * hidden, 2 * hidden, dp_inv_s.const_data_ptr<float>()};

      const float* d_alpha_udp = nullptr;
      const float* d_alpha_dwin_a = nullptr;
      auto [udn_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          u_dn, false, anchor, kRoleFFN_B2_Udn,
          w_in_ref.d_inv_s, &d_alpha_udp, dp_ref.d_inv_s, &d_alpha_dwin_a, slot_udp.scale_if_warm());
      (void)unused_db;
      u_dn = at::Tensor();

      auto udp_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, udn_fp16.ref(), w_in_ref, anchor, kRoleFFN_B2_Udp, d_alpha_udp);
      at::Tensor dw_in = need_win
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, udn_fp16.ref(), d_alpha_dwin_a)
          : at::Tensor();
      udn_fp16 = e113_lt::ScaledFp16Buf{};

      const bool want_udg = need_dy || need_wout;
      const bool want_up = need_x || need_wn || need_win;
      auto udg_fp16 = want_udg ? at::empty({rows, hidden}, x.options().dtype(at::kHalf)) : at::Tensor();
      auto up_fp16 = want_up ? at::empty({rows, 2 * hidden}, x.options().dtype(at::kHalf)) : at::Tensor();
      at::Tensor db_in = need_bin ? at::zeros({2 * hidden}, x.options()) : at::Tensor();

      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_udy = arena.alloc_scalar();
      float* d_alpha_dwout = arena.alloc_scalar();
      float* d_alpha_un = arena.alloc_scalar();
      float* d_alpha_dwin_b = arena.alloc_scalar();
      cudaStream_t raw_stream = stream.stream();

      if (rows > 0) {
        if ((!slot_udg.is_warm() && want_udg) || (!slot_up.is_warm() && want_up)) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
          c_mk2_gate_b2_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, raw_stream>>>(
              reinterpret_cast<const uint2*>(udp_fp16.data.const_data_ptr()), slot_udp.d_slot,
              reinterpret_cast<const uint2*>(dg_s.const_data_ptr()), dg_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const uint2*>(proj_s.const_data_ptr()), proj_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
              nullptr, (!slot_udg.is_warm() && want_udg) ? slot_udg.d_slot : nullptr,
              nullptr, (!slot_up.is_warm() && want_up) ? slot_up.d_slot : nullptr,
              nullptr, nullptr, arena.alloc_retire_slot(),
              (!slot_udg.is_warm() && want_udg) ? arena.alloc_amax_slot() : nullptr,
              (!slot_up.is_warm() && want_up) ? arena.alloc_amax_slot() : nullptr,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              static_cast<int>(rows), static_cast<int>(h_vec4));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          if (want_udg) *slot_udg.host_init_ptr = true;
          if (want_up) *slot_up.host_init_ptr = true;
        }
        const int max_blocks = need_bin ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
        c_mk2_gate_b2_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, raw_stream>>>(
            reinterpret_cast<const uint2*>(udp_fp16.data.const_data_ptr()), slot_udp.d_slot,
            reinterpret_cast<const uint2*>(dg_s.const_data_ptr()), dg_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const uint2*>(proj_s.const_data_ptr()), proj_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
            want_udg ? reinterpret_cast<uint2*>(udg_fp16.data_ptr()) : nullptr, slot_udg.d_slot,
            want_up ? reinterpret_cast<uint2*>(up_fp16.data_ptr()) : nullptr, slot_up.d_slot,
            need_bin ? arena.partials_ptr() : nullptr,
            need_bin ? reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()) : nullptr,
            need_bin ? arena.alloc_retire_slot() : nullptr,
            nullptr, nullptr,
            w_out_ref.d_inv_s, d_alpha_udy, dy_ref.d_inv_s, d_alpha_dwout,
            w_in_ref.d_inv_s, d_alpha_un, normed_ref.d_inv_s, d_alpha_dwin_b,
            static_cast<int>(rows), static_cast<int>(h_vec4));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      udp_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref udg_ref{
          want_udg ? udg_fp16.const_data_ptr() : nullptr, rows, hidden, hidden, slot_udg.d_inv_s()};
      e113_lt::ScaledFp16Ref up_ref{
          want_up ? up_fp16.const_data_ptr() : nullptr, rows, 2 * hidden, 2 * hidden, slot_up.d_inv_s()};

      at::Tensor u_dy = need_dy
          ? e113_lt::lt_fp16_gemm_fwd_fp32(dev, udg_ref, w_out_ref, c10::nullopt, u, d_alpha_udy)
          : at::Tensor();
      at::Tensor dw_out = need_wout
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_ref, udg_ref, d_alpha_dwout)
          : at::Tensor();
      udg_fp16 = at::Tensor();

      if (need_win) {
        TORCH_CHECK(
            e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, up_ref, normed_ref, dw_in, /*accumulate=*/true, d_alpha_dwin_b),
            "lt_fp16_gemm_bwd_dw_fp32_out_impl accumulate failed");
      }
      auto u_n = (need_x || need_wn)
          ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, up_ref, w_in_ref, c10::nullopt, d_alpha_un)
          : at::Tensor();
      up_fp16 = at::Tensor();

      at::Tensor u_x_total, dw_norm_total;
      if (need_x || need_wn) {
        auto [ux_1, dwn_1] = c_mk2_rms_b1(
            u_n, x, w_norm, inv_rms, need_x ? c10::optional<at::Tensor>(u_x_b2) : c10::nullopt, need_wn);
        if (need_x) u_x_total = ux_1;
        if (need_wn) dw_norm_total = dw_norm_b2 + dwn_1;
      }
      return {
          u_dy, u_x_total, dw_norm_total, dw_in, db_in, dw_out,
          at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    if (mk2 == 3) {
      const bool multi_tile = (rows > kFlashTile);
      at::Tensor u_dy = need_dy ? at::empty_like(u) : at::Tensor();
      auto u_n = (need_x || need_wn) ? at::empty_like(x) : at::Tensor();
      at::Tensor dw_in = (!multi_tile && need_win) ? at::zeros_like(w_in) : at::Tensor();
      at::Tensor dw_out = (!multi_tile && need_wout) ? at::zeros_like(w_out) : at::Tensor();
      at::Tensor db_in = (!multi_tile && need_bin) ? at::zeros({2 * hidden}, x.options()) : at::Tensor();

      if (rows > 0) {
        const int64_t tile_cap = std::min<int64_t>(kFlashTile, rows);
        auto normed_buf = at::empty({tile_cap, cols}, x.options());
        auto proj_buf = at::empty({tile_cap, 2 * hidden}, x.options());
        auto dp_buf = need_win ? at::empty({tile_cap, 2 * hidden}, x.options()) : at::Tensor();
        auto udg_buf = (need_dy || need_wout) ? at::empty({tile_cap, hidden}, x.options()) : at::Tensor();
        auto up_buf = at::empty({tile_cap, 2 * hidden}, x.options());
        auto dw_in_acc = (multi_tile && need_win) ? at::zeros_like(w_in, w_in.options().dtype(at::kDouble)) : at::Tensor();
        auto dw_in_tile = (multi_tile && need_win) ? at::empty_like(w_in) : at::Tensor();
        auto dw_out_acc = (multi_tile && need_wout) ? at::zeros_like(w_out, w_out.options().dtype(at::kDouble)) : at::Tensor();
        auto dw_out_tile = (multi_tile && need_wout) ? at::empty_like(w_out) : at::Tensor();
        auto db_in_acc = (multi_tile && need_bin) ? at::zeros({2 * hidden}, x.options().dtype(at::kDouble)) : at::Tensor();

        for (int64_t r0 = 0, tr = 0; r0 < rows; r0 += tr) {
          const int64_t rem = rows - r0;
          tr = (rem > kFlashTile && (rem - kFlashTile) < 1024)
              ? (rem / 2)
              : std::min<int64_t>(kFlashTile, rem);
          auto x_tile = x.narrow(0, r0, tr);
          auto inv_tile = inv_rms.narrow(0, r0, tr);
          auto dy_tile = dy_s.narrow(0, r0, tr);
          auto u_tile = u.narrow(0, r0, tr);
          auto udn_tile = u_dn.narrow(0, r0, tr);
          auto normed_tile = normed_buf.narrow(0, 0, tr);
          auto proj_tile = proj_buf.narrow(0, 0, tr);
          auto udg_tile = (need_dy || need_wout) ? udg_buf.narrow(0, 0, tr) : at::Tensor();
          auto up_tile = up_buf.narrow(0, 0, tr);

          c_mk2_rms_recomp_out(x_tile, inv_tile, w_norm, normed_tile);
          if (!e113_lt::lt_linear_fwd_out_impl(normed_tile, w_in, b_in, c10::nullopt, proj_tile, fp32_node)) {
            proj_tile.copy_(e113_lt::lt_linear_fwd(normed_tile, w_in, b_in, c10::nullopt, fp32_node));
          }
          auto dg_tile = e113_lt::lt_linear_bwd_dx(dy_tile, w_out, c10::nullopt, fp32_node);
          const int64_t t4 = tr * h_vec4;
          if (need_win) {
            auto dp_tile = dp_buf.narrow(0, 0, tr);
            c_mk2_gate_b1_fp32_recomp_vec4_kernel<<<static_cast<unsigned>((t4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(dg_tile.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(proj_tile.const_data_ptr<float>()),
                nullptr, reinterpret_cast<float4*>(dp_tile.mutable_data_ptr<float>()),
                t4, shift, h_vec4);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            at::Tensor& dst = multi_tile ? dw_in_tile : dw_in;
            if (!e113_lt::lt_linear_bwd_dw_db_out_impl(dp_tile, udn_tile, dst, nullptr, /*accumulate=*/false, fp32_node)) {
              dst.copy_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_tile, udn_tile, true, false, c_col_sum_fp32, fp32_node)));
            }
            if (multi_tile) dw_in_acc.add_(dw_in_tile);
          }

          auto udp_tile = e113_lt::lt_linear_fwd(udn_tile, w_in, c10::nullopt, c10::nullopt, fp32_node);
          c_mk2_gate_b2_fp32_vec4_kernel<<<static_cast<unsigned>((t4 + 255) / 256), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(udp_tile.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(dg_tile.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(proj_tile.const_data_ptr<float>()),
              (need_dy || need_wout) ? reinterpret_cast<float4*>(udg_tile.mutable_data_ptr<float>()) : nullptr,
              reinterpret_cast<float4*>(up_tile.mutable_data_ptr<float>()),
              t4, shift, h_vec4);
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          if (need_dy) {
            auto udy_tile = u_dy.narrow(0, r0, tr);
            if (!e113_lt::lt_linear_fwd_out_impl(udg_tile, w_out, c10::nullopt, u_tile, udy_tile, fp32_node)) {
              udy_tile.copy_(e113_lt::lt_linear_fwd(udg_tile, w_out, c10::nullopt, u_tile, fp32_node));
            }
          }
          if (need_wout) {
            at::Tensor& dst = multi_tile ? dw_out_tile : dw_out;
            if (!e113_lt::lt_linear_bwd_dw_db_out_impl(dy_tile, udg_tile, dst, nullptr, /*accumulate=*/false, fp32_node)) {
              dst.copy_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_tile, udg_tile, true, false, c_col_sum_fp32, fp32_node)));
            }
            if (multi_tile) dw_out_acc.add_(dw_out_tile);
          }
          if (need_bin) {
            auto db_t = c_col_sum_fp32(up_tile);
            if (multi_tile) db_in_acc.add_(db_t);
            else db_in.copy_(db_t);
          }
          if (need_win) {
            if (multi_tile) {
              if (!e113_lt::lt_linear_bwd_dw_db_out_impl(up_tile, normed_tile, dw_in_tile, nullptr, /*accumulate=*/false, fp32_node)) {
                dw_in_tile.copy_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(up_tile, normed_tile, true, false, c_col_sum_fp32, fp32_node)));
              }
              dw_in_acc.add_(dw_in_tile);
            } else {
              if (!e113_lt::lt_linear_bwd_dw_db_out_impl(up_tile, normed_tile, dw_in, nullptr, /*accumulate=*/true, fp32_node)) {
                dw_in.add_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(up_tile, normed_tile, true, false, c_col_sum_fp32, fp32_node)));
              }
            }
          }
          if (need_x || need_wn) {
            u_n.narrow(0, r0, tr).copy_(e113_lt::lt_linear_bwd_dx(up_tile, w_in, c10::nullopt, fp32_node));
          }
        }
        if (multi_tile) {
          if (need_win) dw_in = dw_in_acc.to(at::kFloat);
          if (need_wout) dw_out = dw_out_acc.to(at::kFloat);
          if (need_bin) db_in = db_in_acc.to(at::kFloat);
        }
      } else {
        if (need_win) dw_in = at::zeros_like(w_in);
        if (need_wout) dw_out = at::zeros_like(w_out);
        if (need_bin) db_in = at::zeros({2 * hidden}, x.options());
      }
      u_dn = at::Tensor();
      at::Tensor u_x_total, dw_norm_total;
      if (need_x || need_wn) {
        auto [ux_1, dwn_1] = c_mk2_rms_b1(
            u_n, x, w_norm, inv_rms, need_x ? c10::optional<at::Tensor>(u_x_b2) : c10::nullopt, need_wn);
        if (need_x) u_x_total = ux_1;
        if (need_wn) dw_norm_total = dw_norm_b2 + dwn_1;
      }
      return {
          u_dy, u_x_total, dw_norm_total, dw_in, db_in, dw_out,
          at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }

    // Tier 1 B2
    auto u_dp = e113_lt::lt_linear_fwd(u_dn, w_in, c10::nullopt, c10::nullopt, fp32_node);
    at::Tensor dw_in = need_win
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_s, u_dn, true, false, c_col_sum_fp32, fp32_node))
        : at::Tensor();
    u_dn = at::Tensor();

    const bool want_udg = need_dy || need_wout;
    const bool want_up = need_x || need_wn || need_win;
    auto u_dg = want_udg ? at::empty_like(dg_s) : at::Tensor();
    auto u_p = want_up ? at::empty_like(proj_s) : at::Tensor();
    at::Tensor db_in = need_bin
        ? (rows > 0 ? at::empty({2 * hidden}, x.options()) : at::zeros({2 * hidden}, x.options()))
        : at::Tensor();
    if (rows > 0) {
      if (need_bin) {
        auto& arena = e113_lt::get_dev_arena(dev);
        const int blocks = std::min<int>(
            static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
            std::max<int>(1, static_cast<int>((rows + 15) / 16)));
        c_mk2_gate_b2_colsum_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(u_dp.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(dg_s.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(proj_s.const_data_ptr<float>()),
            want_udg ? reinterpret_cast<float4*>(u_dg.mutable_data_ptr<float>()) : nullptr,
            want_up ? reinterpret_cast<float4*>(u_p.mutable_data_ptr<float>()) : nullptr,
            arena.partials_ptr(),
            reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()),
            arena.alloc_retire_slot(),
            static_cast<int>(rows), static_cast<int>(h_vec4));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else if (want_udg || want_up) {
        const int64_t total4 = rows * h_vec4;
        c_mk2_gate_b2_fp32_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(u_dp.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(dg_s.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(proj_s.const_data_ptr<float>()),
            want_udg ? reinterpret_cast<float4*>(u_dg.mutable_data_ptr<float>()) : nullptr,
            want_up ? reinterpret_cast<float4*>(u_p.mutable_data_ptr<float>()) : nullptr,
            total4, shift, h_vec4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    }
    u_dp = at::Tensor();

    at::Tensor u_dy = need_dy ? e113_lt::lt_linear_fwd(u_dg, w_out, c10::nullopt, u, fp32_node) : at::Tensor();
    at::Tensor dw_out = need_wout
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_s, u_dg, true, false, c_col_sum_fp32, fp32_node))
        : at::Tensor();
    u_dg = at::Tensor();

    if (need_win) {
      at::Tensor normed_for_dw = normed_s.defined() && normed_s.numel() > 0 ? normed_s : at::Tensor();
      if (!normed_for_dw.defined()) {
        normed_for_dw = at::empty_like(x);
        c_mk2_rms_recomp_out(x, inv_rms, w_norm, normed_for_dw);
      }
      if (!e113_lt::lt_linear_bwd_dw_db_out_impl(u_p, normed_for_dw, dw_in, nullptr, /*accumulate=*/true, fp32_node)) {
        dw_in.add_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(u_p, normed_for_dw, true, false, c_col_sum_fp32, fp32_node)));
      }
    }
    auto u_n = (need_x || need_wn) ? e113_lt::lt_linear_bwd_dx(u_p, w_in, c10::nullopt, fp32_node) : at::Tensor();
    u_p = at::Tensor();

    at::Tensor u_x_total, dw_norm_total;
    if (need_x || need_wn) {
      auto [ux_1, dwn_1] = c_mk2_rms_b1(
          u_n, x, w_norm, inv_rms, need_x ? c10::optional<at::Tensor>(u_x_b2) : c10::nullopt, need_wn);
      if (need_x) u_x_total = ux_1;
      if (need_wn) dw_norm_total = dw_norm_b2 + dwn_1;
    }
    return {
        u_dy, u_x_total, dw_norm_total, dw_in, db_in, dw_out,
        at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CFFNBranchMK2FwdNode : public torch::autograd::Function<CFFNBranchMK2FwdNode> {
 public:
  static constexpr int64_t kFlashTile = 8192;

  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x_in,    // 0: [rows, W]
      const at::Tensor& w_norm,  // 1: [W]
      const at::Tensor& w_in,    // 2: [2*H, W]
      const at::Tensor& b_in,    // 3: [2*H]
      const at::Tensor& w_out,   // 4: [W, H]
      const at::Tensor& b_out,   // 5: [W]
      double eps) {              // 6
    ctx->set_materialize_grads(false);
    const int dev = x_in.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto x = prep_aligned16(x_in);
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;
    const int mk2 = active_c_mk2_mode();
    const bool fp32_node = false;
    const auto stream = at::cuda::getCurrentCUDAStream(dev);

    if (mk2 == 2) {
      const void* anchor = w_in.const_data_ptr<float>();
      auto w_in_ref = e113_lt::get_cached_fp16_weight(w_in);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto slot_pn = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_F_ProjNoBias);
      auto slot_gated = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_F_Gated);

      const float* d_alpha_win = nullptr;
      auto [normed_fp16, inv_rms] = c_mk2_rms_fwd_scaled_fp16(
          x, w_norm, eps, w_in_ref.d_inv_s, &d_alpha_win, slot_pn.scale_if_warm());
      auto proj_nobias_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, normed_fp16.ref(), w_in_ref, anchor, kRoleFFN_F_ProjNoBias, d_alpha_win);

      auto gated_fp16 = at::empty({rows, hidden}, x.options().dtype(at::kHalf));
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_wout = arena.alloc_scalar();
      cudaStream_t raw_stream = stream.stream();
      if (rows > 0) {
        const int64_t total4 = rows * h_vec4;
        if (!slot_gated.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
          c_mk2_gate_fwd_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, raw_stream>>>(
              reinterpret_cast<const uint2*>(proj_nobias_fp16.data.const_data_ptr()), slot_pn.d_slot,
              reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
              nullptr, slot_gated.d_slot, nullptr, nullptr,
              arena.alloc_amax_slot(), arena.alloc_retire_slot(),
              static_cast<int>(rows), static_cast<int>(h_vec4));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_gated.host_init_ptr = true;
        }
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
        c_mk2_gate_fwd_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, raw_stream>>>(
            reinterpret_cast<const uint2*>(proj_nobias_fp16.data.const_data_ptr()), slot_pn.d_slot,
            reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(gated_fp16.data_ptr()), slot_gated.d_slot,
            w_out_ref.d_inv_s, d_alpha_wout, nullptr, nullptr,
            static_cast<int>(rows), static_cast<int>(h_vec4));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(
            dev, slot_gated, nullptr, 0, static_cast<int>(h_vec4), static_cast<int>(h_vec4), raw_stream);
      }

      e113_lt::ScaledFp16Ref gated_ref{gated_fp16.const_data_ptr(), rows, hidden, hidden, slot_gated.d_inv_s()};
      auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, gated_ref, w_out_ref, b_out, x, d_alpha_wout);
      ctx->save_for_backward({
          x, w_norm, w_in, b_in, w_out, inv_rms,
          proj_nobias_fp16.data, proj_nobias_fp16.inv_s,
          normed_fp16.data, normed_fp16.inv_s,
          gated_fp16, slot_gated.inv_s_view});
      ctx->saved_data["mk2"] = 2;
      return out;
    }

    if (mk2 == 3) {
      auto [unused_out, inv_rms] = c_mk2_rms_fwd(x, w_norm, eps, /*out_mode=*/0);
      (void)unused_out;
      auto out = at::empty_like(x);
      if (rows > 0) {
        const int64_t tile_cap = std::min<int64_t>(kFlashTile, rows);
        auto normed_buf = at::empty({tile_cap, cols}, x.options());
        auto proj_buf = at::empty({tile_cap, 2 * hidden}, x.options());
        auto gated_buf = at::empty({tile_cap, hidden}, x.options());
        for (int64_t r0 = 0, tr = 0; r0 < rows; r0 += tr) {
          const int64_t rem = rows - r0;
          tr = (rem > kFlashTile && (rem - kFlashTile) < 1024)
              ? (rem / 2)
              : std::min<int64_t>(kFlashTile, rem);
          auto x_tile = x.narrow(0, r0, tr);
          auto inv_tile = inv_rms.narrow(0, r0, tr);
          auto normed_tile = normed_buf.narrow(0, 0, tr);
          auto proj_tile = proj_buf.narrow(0, 0, tr);
          auto gated_tile = gated_buf.narrow(0, 0, tr);
          auto out_tile = out.narrow(0, r0, tr);

          c_mk2_rms_recomp_out(x_tile, inv_tile, w_norm, normed_tile);
          if (!e113_lt::lt_linear_fwd_out_impl(normed_tile, w_in, b_in, c10::nullopt, proj_tile, fp32_node)) {
            proj_tile.copy_(e113_lt::lt_linear_fwd(normed_tile, w_in, b_in, c10::nullopt, fp32_node));
          }
          const int64_t t4 = tr * h_vec4;
          c_mk2_gate_fwd_fp32_vec4_kernel<<<static_cast<unsigned>((t4 + 255) / 256), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(proj_tile.const_data_ptr<float>()),
              reinterpret_cast<float4*>(gated_tile.mutable_data_ptr<float>()),
              t4, shift, h_vec4);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          if (!e113_lt::lt_linear_fwd_out_impl(gated_tile, w_out, b_out, x_tile, out_tile, fp32_node)) {
            out_tile.copy_(e113_lt::lt_linear_fwd(gated_tile, w_out, b_out, x_tile, fp32_node));
          }
        }
      }
      auto empty_aux = x.new_empty({0});
      ctx->save_for_backward({
          x, w_norm, w_in, b_in, w_out, inv_rms,
          empty_aux, empty_aux, empty_aux, empty_aux, empty_aux, empty_aux});
      ctx->saved_data["mk2"] = 3;
      ctx->saved_data["fp32_node"] = fp32_node;
      return out;
    }

    auto [normed, inv_rms] = c_mk2_rms_fwd(x, w_norm, eps, /*out_mode=*/1);
    auto proj = e113_lt::lt_linear_fwd(normed, w_in, b_in, c10::nullopt, fp32_node);
    auto gated = at::empty({rows, hidden}, x.options());
    const int64_t total4 = rows * h_vec4;
    if (total4 > 0) {
      c_mk2_gate_fwd_fp32_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
          reinterpret_cast<float4*>(gated.mutable_data_ptr<float>()),
          total4, shift, h_vec4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto out = e113_lt::lt_linear_fwd(gated, w_out, b_out, x, fp32_node);
    gated = at::Tensor();
    auto empty_aux = x.new_empty({0});
    ctx->save_for_backward({
        x_in, w_norm, w_in, b_in, w_out, inv_rms,
        proj, empty_aux, normed, empty_aux, empty_aux, empty_aux});
    ctx->saved_data["mk2"] = 1;
    ctx->saved_data["fp32_node"] = fp32_node;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(7);
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& w_norm = s[1];
    const auto& w_in = s[2];
    const auto& b_in = s[3];
    const auto& w_out = s[4];
    const auto& inv_rms = s[5];
    const auto& proj_s = s[6];
    const auto& proj_inv_s = s[7];
    const auto& normed_s = s[8];
    const auto& normed_inv_s = s[9];
    const auto& gated_s = s[10];
    const auto& gated_inv_s = s[11];
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const bool fp32_node = ctx->saved_data.find("fp32_node") != ctx->saved_data.end() &&
                           ctx->saved_data["fp32_node"].toBool();
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);

    auto dy_c = prep_aligned16(dy);
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_x = ctx->needs_input_grad(0);
    const bool need_wn = !in_b1 && ctx->needs_input_grad(1);
    const bool need_win = !in_b1 && ctx->needs_input_grad(2);
    const bool need_bin = !in_b1 && ctx->needs_input_grad(3);
    const bool need_wout = !in_b1 && ctx->needs_input_grad(4);
    const bool need_bout = !in_b1 && ctx->needs_input_grad(5);

    if (!at::GradMode::is_enabled()) {
      const int64_t rows = x.size(0);
      const int64_t cols = x.size(1);
      const int64_t hidden = w_out.size(1);
      const int64_t h_vec4 = hidden / 4;
      const int shift = (h_vec4 == 128) ? 7 : 9;
      const auto stream = at::cuda::getCurrentCUDAStream(dev);

      if (mk2 == 2) {
        const void* anchor = w_in.const_data_ptr<float>();
        auto w_in_ref = e113_lt::get_cached_fp16_weight(w_in);
        auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
        auto slot_dg = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_Fin_Dg);
        auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleFFN_Fin_Dp);

        e113_lt::ScaledFp16Ref normed_ref{normed_s.const_data_ptr(), rows, cols, cols, normed_inv_s.const_data_ptr<float>()};
        e113_lt::ScaledFp16Ref gated_ref{gated_s.const_data_ptr(), rows, hidden, hidden, gated_inv_s.const_data_ptr<float>()};

        const float* d_alpha_dg = nullptr;
        const float* d_alpha_dwout = nullptr;
        auto [dy_fp16, db_out] = e113_lt::pack_fp32_to_scaled_fp16(
            dy_c, need_bout, anchor, kRoleFFN_Fin_Dy,
            w_out_ref.d_inv_s, &d_alpha_dg, gated_ref.d_inv_s, &d_alpha_dwout, slot_dg.scale_if_warm());
        auto dg_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
            dev, dy_fp16.ref(), w_out_ref, anchor, kRoleFFN_Fin_Dg, d_alpha_dg);
        at::Tensor dw_out = need_wout
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), gated_ref, d_alpha_dwout)
            : at::Tensor();
        dy_fp16 = e113_lt::ScaledFp16Buf{};

        auto dp_fp16 = at::empty({rows, 2 * hidden}, x.options().dtype(at::kHalf));
        at::Tensor db_in = need_bin ? at::zeros({2 * hidden}, x.options()) : at::Tensor();
        auto& arena = e113_lt::get_dev_arena(dev);
        float* d_alpha_dn = arena.alloc_scalar();
        float* d_alpha_dwin = arena.alloc_scalar();
        cudaStream_t raw_stream = stream.stream();

        if (rows > 0) {
          if (!slot_dp.is_warm()) {
            const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
            c_mk2_gate_b1_colsum_delayed_fp16_kernel<true><<<static_cast<unsigned>(iblocks), 256, 0, raw_stream>>>(
                reinterpret_cast<const uint2*>(dg_fp16.data.const_data_ptr()), slot_dg.d_slot,
                reinterpret_cast<const uint2*>(proj_s.const_data_ptr()), proj_inv_s.const_data_ptr<float>(),
                reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
                nullptr, slot_dp.d_slot, nullptr, nullptr, arena.alloc_retire_slot(), arena.alloc_amax_slot(),
                nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(h_vec4));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            *slot_dp.host_init_ptr = true;
          }
          const int max_blocks = need_bin ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
          const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
          c_mk2_gate_b1_colsum_delayed_fp16_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, raw_stream>>>(
              reinterpret_cast<const uint2*>(dg_fp16.data.const_data_ptr()), slot_dg.d_slot,
              reinterpret_cast<const uint2*>(proj_s.const_data_ptr()), proj_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
              reinterpret_cast<uint2*>(dp_fp16.data_ptr()), slot_dp.d_slot,
              need_bin ? arena.partials_ptr() : nullptr,
              need_bin ? reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()) : nullptr,
              need_bin ? arena.alloc_retire_slot() : nullptr,
              nullptr, w_in_ref.d_inv_s, d_alpha_dn, normed_ref.d_inv_s, d_alpha_dwin,
              static_cast<int>(rows), static_cast<int>(h_vec4));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        dg_fp16 = e113_lt::ScaledFp16Buf{};

        e113_lt::ScaledFp16Ref dp_ref{dp_fp16.const_data_ptr(), rows, 2 * hidden, 2 * hidden, slot_dp.d_inv_s()};
        at::Tensor dw_in = need_win
            ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, normed_ref, d_alpha_dwin)
            : at::Tensor();
        at::Tensor dx, dw_norm;
        if (need_x || need_wn) {
          auto dn = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w_in_ref, c10::nullopt, d_alpha_dn);
          dp_fp16 = at::Tensor();
          auto [dx_t, dwn_t] = c_mk2_rms_b1(dn, x, w_norm, inv_rms, dy_c, need_wn);
          if (need_x) dx = dx_t;
          if (need_wn) dw_norm = dwn_t;
        }
        return {dx, dw_norm, dw_in, db_in, dw_out, db_out, at::Tensor()};
      }

      if (mk2 == 3) {
        const bool multi_tile = (rows > kFlashTile);
        auto dn = at::empty_like(x);
        at::Tensor dw_out = (!multi_tile && need_wout) ? at::zeros_like(w_out) : at::Tensor();
        at::Tensor dw_in = (!multi_tile && need_win) ? at::zeros_like(w_in) : at::Tensor();
        at::Tensor db_out = need_bout ? c_col_sum_fp32(dy_c) : at::Tensor();
        at::Tensor db_in = (!multi_tile && need_bin) ? at::zeros({2 * hidden}, x.options()) : at::Tensor();
        if (rows > 0) {
          const int64_t tile_cap = std::min<int64_t>(kFlashTile, rows);
          auto normed_buf = at::empty({tile_cap, cols}, x.options());
          auto proj_buf = at::empty({tile_cap, 2 * hidden}, x.options());
          auto gated_buf = need_wout ? at::empty({tile_cap, hidden}, x.options()) : at::Tensor();
          auto dp_buf = at::empty({tile_cap, 2 * hidden}, x.options());
          auto dw_out_acc = (multi_tile && need_wout) ? at::zeros_like(w_out, w_out.options().dtype(at::kDouble)) : at::Tensor();
          auto dw_out_tile = (multi_tile && need_wout) ? at::empty_like(w_out) : at::Tensor();
          auto dw_in_acc = (multi_tile && need_win) ? at::zeros_like(w_in, w_in.options().dtype(at::kDouble)) : at::Tensor();
          auto dw_in_tile = (multi_tile && need_win) ? at::empty_like(w_in) : at::Tensor();
          auto db_in_acc = (multi_tile && need_bin) ? at::zeros({2 * hidden}, x.options().dtype(at::kDouble)) : at::Tensor();
          for (int64_t r0 = 0, tr = 0; r0 < rows; r0 += tr) {
            const int64_t rem = rows - r0;
            tr = (rem > kFlashTile && (rem - kFlashTile) < 1024)
                ? (rem / 2)
                : std::min<int64_t>(kFlashTile, rem);
            auto x_tile = x.narrow(0, r0, tr);
            auto inv_tile = inv_rms.narrow(0, r0, tr);
            auto dy_tile = dy_c.narrow(0, r0, tr);
            auto normed_tile = normed_buf.narrow(0, 0, tr);
            auto proj_tile = proj_buf.narrow(0, 0, tr);
            auto gated_tile = need_wout ? gated_buf.narrow(0, 0, tr) : at::Tensor();
            auto dp_tile = dp_buf.narrow(0, 0, tr);

            c_mk2_rms_recomp_out(x_tile, inv_tile, w_norm, normed_tile);
            if (!e113_lt::lt_linear_fwd_out_impl(normed_tile, w_in, b_in, c10::nullopt, proj_tile, fp32_node)) {
              proj_tile.copy_(e113_lt::lt_linear_fwd(normed_tile, w_in, b_in, c10::nullopt, fp32_node));
            }
            auto dg_tile = e113_lt::lt_linear_bwd_dx(dy_tile, w_out, c10::nullopt, fp32_node);
            const int64_t t4 = tr * h_vec4;
            c_mk2_gate_b1_fp32_recomp_vec4_kernel<<<static_cast<unsigned>((t4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(dg_tile.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(proj_tile.const_data_ptr<float>()),
                need_wout ? reinterpret_cast<float4*>(gated_tile.mutable_data_ptr<float>()) : nullptr,
                reinterpret_cast<float4*>(dp_tile.mutable_data_ptr<float>()),
                t4, shift, h_vec4);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            if (need_wout) {
              at::Tensor& dst = multi_tile ? dw_out_tile : dw_out;
              if (!e113_lt::lt_linear_bwd_dw_db_out_impl(dy_tile, gated_tile, dst, nullptr, /*accumulate=*/false, fp32_node)) {
                dst.copy_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_tile, gated_tile, true, false, c_col_sum_fp32, fp32_node)));
              }
              if (multi_tile) dw_out_acc.add_(dw_out_tile);
            }
            if (need_bin) {
              auto db_t = c_col_sum_fp32(dp_tile);
              if (multi_tile) db_in_acc.add_(db_t);
              else db_in.copy_(db_t);
            }
            if (need_win) {
              at::Tensor& dst = multi_tile ? dw_in_tile : dw_in;
              if (!e113_lt::lt_linear_bwd_dw_db_out_impl(dp_tile, normed_tile, dst, nullptr, /*accumulate=*/false, fp32_node)) {
                dst.copy_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp_tile, normed_tile, true, false, c_col_sum_fp32, fp32_node)));
              }
              if (multi_tile) dw_in_acc.add_(dw_in_tile);
            }
            dn.narrow(0, r0, tr).copy_(e113_lt::lt_linear_bwd_dx(dp_tile, w_in, c10::nullopt, fp32_node));
          }
          if (multi_tile) {
            if (need_wout) dw_out = dw_out_acc.to(at::kFloat);
            if (need_win) dw_in = dw_in_acc.to(at::kFloat);
            if (need_bin) db_in = db_in_acc.to(at::kFloat);
          }
        } else {
          if (need_wout) dw_out = at::zeros_like(w_out);
          if (need_win) dw_in = at::zeros_like(w_in);
          if (need_bin) db_in = at::zeros({2 * hidden}, x.options());
        }
        auto [dx, dw_norm] = c_mk2_rms_b1(dn, x, w_norm, inv_rms, dy_c, need_wn);
        return {need_x ? dx : at::Tensor(), need_wn ? dw_norm : at::Tensor(),
                dw_in, db_in, dw_out, db_out, at::Tensor()};
      }

      auto x_aligned = prep_aligned16(x);
      auto dg = e113_lt::lt_linear_bwd_dx(dy_c, w_out, c10::nullopt, fp32_node);
      auto gated_recomp = need_wout ? at::empty({rows, hidden}, x_aligned.options()) : at::Tensor();
      auto dp = at::empty_like(proj_s);
      at::Tensor db_in = need_bin
          ? (rows > 0 ? at::empty({2 * hidden}, x_aligned.options()) : at::zeros({2 * hidden}, x_aligned.options()))
          : at::Tensor();
      if (rows > 0) {
        if (need_bin) {
          auto& arena = e113_lt::get_dev_arena(dev);
          const int blocks = std::min<int>(
              static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
              std::max<int>(1, static_cast<int>((rows + 15) / 16)));
          c_mk2_gate_b1_colsum_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dg.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(proj_s.const_data_ptr<float>()),
              need_wout ? reinterpret_cast<float4*>(gated_recomp.mutable_data_ptr<float>()) : nullptr,
              reinterpret_cast<float4*>(dp.mutable_data_ptr<float>()),
              arena.partials_ptr(),
              reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()),
              arena.alloc_retire_slot(),
              static_cast<int>(rows), static_cast<int>(h_vec4));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
          const int64_t total4 = rows * h_vec4;
          c_mk2_gate_b1_fp32_recomp_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
              reinterpret_cast<const float4*>(dg.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(proj_s.const_data_ptr<float>()),
              need_wout ? reinterpret_cast<float4*>(gated_recomp.mutable_data_ptr<float>()) : nullptr,
              reinterpret_cast<float4*>(dp.mutable_data_ptr<float>()),
              total4, shift, h_vec4);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
      }
      dg = at::Tensor();
      at::Tensor dw_out = need_wout
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, gated_recomp, true, false, c_col_sum_fp32, fp32_node))
          : at::Tensor();
      gated_recomp = at::Tensor();
      at::Tensor dw_in;
      if (need_win) {
        at::Tensor normed_for_dw = normed_s.defined() && normed_s.numel() > 0 ? normed_s : at::Tensor();
        if (!normed_for_dw.defined()) {
          normed_for_dw = at::empty_like(x_aligned);
          c_mk2_rms_recomp_out(x_aligned, inv_rms, w_norm, normed_for_dw);
        }
        dw_in = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp, normed_for_dw, true, false, c_col_sum_fp32, fp32_node));
      }
      auto dn = e113_lt::lt_linear_bwd_dx(dp, w_in, c10::nullopt, fp32_node);
      dp = at::Tensor();
      auto [dx, dw_norm, db_out] = c_mk2_rms_b1_with_db(dn, x_aligned, w_norm, inv_rms, dy_c, need_wn, need_bout);
      return {need_x ? dx : at::Tensor(), need_wn ? dw_norm : at::Tensor(),
              dw_in, db_in, dw_out, db_out, at::Tensor()};
    }

    auto dx = need_x
        ? CFFNBranchMK2B1Node::apply(
              dy_c, x, w_norm, w_in, b_in, w_out, inv_rms,
              proj_s, proj_inv_s, normed_s, normed_inv_s,
              fp32_node ? (mk2 + 10) : mk2)
        : at::Tensor();
    return {dx, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

at::Tensor c_ffn_branch_mk2_autograd(
    const at::Tensor& x,
    const at::Tensor& w_norm,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    double eps) {
  return CFFNBranchMK2FwdNode::apply(x, w_norm, w_in, b_in, w_out, b_out, eps);
}

// -----------------------------------------------------------------------------
// Pure-TF32 Full-Block C GeometryBlock (F + B1 + B2 + FinalBwd, 1 Node/Block)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void c_silu_b1_recomp_vec4_kernel(
    const float4* __restrict__ pre4,
    const float4* __restrict__ dh4,
    float4* __restrict__ hid_out4,
    float4* __restrict__ dp4,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const float4 x = pre4[idx];
  const float4 dh = dh4[idx];
  if (hid_out4 != nullptr) {
    hid_out4[idx] = make_float4(c_mk2_silu_f(x.x), c_mk2_silu_f(x.y), c_mk2_silu_f(x.z), c_mk2_silu_f(x.w));
  }
  dp4[idx] = make_float4(
      c_silu_b1_scalar(x.x, dh.x), c_silu_b1_scalar(x.y, dh.y),
      c_silu_b1_scalar(x.z, dh.z), c_silu_b1_scalar(x.w, dh.w));
}

class CGeometryBlockFullMK2B1Node : public torch::autograd::Function<CGeometryBlockFullMK2B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_c,      // 0
      const at::Tensor& p_slice,   // 1
      const at::Tensor& messages,  // 2
      const at::Tensor& w_msg,     // 3
      const at::Tensor& w_sec,     // 4
      const at::Tensor& preact) {  // 5 (detached)
    (void)p_slice;
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(dy_c.device());
    auto msg_c = prep_aligned16(messages);
    auto dh = e113_lt::lt_linear_bwd_dx(dy_c, w_sec);
    auto dp = c_silu_first_local(preact, dh);
    auto d_messages = e113_lt::lt_linear_bwd_dx(dp, w_msg);
    auto d_pslice = dp.view_as(dp);
    ctx->save_for_backward({dy_c, msg_c, w_msg, w_sec, preact, dh, dp});
    return {d_pslice, d_messages};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_pslice = grads[0];
    const auto& u_messages = grads[1];
    const bool has_ups = u_pslice.defined();
    const bool has_um = u_messages.defined();
    if (!has_ups && !has_um) return variable_list(6);

    const auto s = ctx->get_saved_variables();
    const auto& dy_c = s[0];
    const auto& msg_c = s[1];
    const auto& w_msg = s[2];
    const auto& w_sec = s[3];
    const auto& preact = s[4];
    const auto& dh = s[5];
    const auto& dp = s[6];
    const c10::cuda::CUDAGuard guard(dy_c.device());

    const bool need_dy = ctx->needs_input_grad(0);
    const bool need_ps = ctx->needs_input_grad(1);
    const bool need_msg = ctx->needs_input_grad(2);
    const bool need_wmsg = ctx->needs_input_grad(3);
    const bool need_wsec = ctx->needs_input_grad(4);

    at::Tensor ups_c = has_ups ? prep_aligned16(u_pslice) : at::Tensor();
    at::Tensor um_c = has_um ? prep_aligned16(u_messages) : at::Tensor();

    at::Tensor u_dp;
    if (has_um && has_ups) {
      u_dp = e113_lt::lt_linear_fwd(um_c, w_msg, c10::nullopt, ups_c);
    } else if (has_um) {
      u_dp = e113_lt::lt_linear_fwd(um_c, w_msg);
    } else {
      u_dp = ups_c;
    }
    at::Tensor dw_msg = (need_wmsg && has_um)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp, um_c, true, false, c_col_sum_fp32))
        : at::Tensor();

    const bool want_up = need_ps || need_msg || need_wmsg;
    const bool want_udh = need_dy || need_wsec;
    auto [u_p, u_dh] = c_silu_second_local(preact, dh, u_dp, want_up, want_udh);
    u_dp = at::Tensor();

    at::Tensor u_dy = need_dy ? e113_lt::lt_linear_fwd(u_dh, w_sec) : at::Tensor();
    at::Tensor dw_sec = need_wsec
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, u_dh, true, false, c_col_sum_fp32))
        : at::Tensor();
    u_dh = at::Tensor();

    if (need_wmsg) {
      if (dw_msg.defined()) {
        if (!e113_lt::lt_linear_bwd_dw_db_out_impl(u_p, msg_c, dw_msg, nullptr, /*accumulate=*/true)) {
          dw_msg.add_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(u_p, msg_c, true, false, c_col_sum_fp32)));
        }
      } else {
        dw_msg = std::get<0>(e113_lt::lt_linear_bwd_dw_db(u_p, msg_c, true, false, c_col_sum_fp32));
      }
    }
    at::Tensor d_msg_b2 = need_msg ? e113_lt::lt_linear_bwd_dx(u_p, w_msg) : at::Tensor();
    at::Tensor d_ps_b2 = need_ps ? u_p : at::Tensor();
    return {u_dy, d_ps_b2, d_msg_b2, dw_msg, dw_sec, at::Tensor()};
  }
};

class CGeometryBlockFullMK2FwdNode : public torch::autograd::Function<CGeometryBlockFullMK2FwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& p_slice,          // 0
      const at::Tensor& messages,         // 1
      const at::Tensor& p_init_detached,  // 2
      const at::Tensor& w_msg,            // 3
      const at::Tensor& w_sec,            // 4
      const at::Tensor& b_sec,            // 5
      int64_t block_idx) {                // 6
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(messages.device());
    auto msg_c = prep_aligned16(messages);
    auto p_msg = e113_lt::lt_linear_fwd(msg_c, w_msg);
    auto [hidden, preact] = c_add_slice_silu_fwd(p_init_detached, block_idx, p_msg);
    p_msg = at::Tensor();
    auto out = e113_lt::lt_linear_fwd(hidden, w_sec, b_sec);
    hidden = at::Tensor();
    ctx->save_for_backward({p_slice, messages, w_msg, w_sec, preact});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    if (!dy.defined()) return variable_list(7);
    const auto s = ctx->get_saved_variables();
    const auto& p_slice = s[0];
    const auto& messages = s[1];
    const auto& w_msg = s[2];
    const auto& w_sec = s[3];
    const auto& preact = s[4];
    const int dev = messages.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto dy_c = prep_aligned16(dy);

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_ps = ctx->needs_input_grad(0);
    const bool need_msg = ctx->needs_input_grad(1);
    const bool need_wmsg = !in_b1 && ctx->needs_input_grad(3);
    const bool need_wsec = !in_b1 && ctx->needs_input_grad(4);
    const bool need_bsec = !in_b1 && ctx->needs_input_grad(5);

    if (!at::GradMode::is_enabled()) {
      auto msg_c = prep_aligned16(messages);
      auto dh = e113_lt::lt_linear_bwd_dx(dy_c, w_sec);
      auto hid_recomp = need_wsec ? at::empty_like(preact) : at::Tensor();
      auto dp = at::empty_like(preact);
      const int64_t total4 = preact.numel() / 4;
      if (total4 > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream(dev);
        c_silu_b1_recomp_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(preact.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(dh.const_data_ptr<float>()),
            need_wsec ? reinterpret_cast<float4*>(hid_recomp.mutable_data_ptr<float>()) : nullptr,
            reinterpret_cast<float4*>(dp.mutable_data_ptr<float>()),
            total4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      dh = at::Tensor();
      auto [dw_sec, db_sec] = e113_lt::lt_linear_bwd_dw_db(dy_c, hid_recomp, need_wsec, need_bsec, c_col_sum_fp32);
      hid_recomp = at::Tensor();
      at::Tensor dw_msg = need_wmsg
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp, msg_c, true, false, c_col_sum_fp32))
          : at::Tensor();
      at::Tensor d_messages = need_msg ? e113_lt::lt_linear_bwd_dx(dp, w_msg) : at::Tensor();
      return {
          need_ps ? dp : at::Tensor(),
          d_messages,
          at::Tensor(),
          dw_msg,
          dw_sec,
          db_sec,
          at::Tensor()};
    }

    auto outs = CGeometryBlockFullMK2B1Node::apply(dy_c, p_slice, messages, w_msg, w_sec, preact);
    return {
        need_ps ? outs[0] : at::Tensor(),
        need_msg ? outs[1] : at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        at::Tensor()};
  }
};

at::Tensor c_geo_block_full_mk2_autograd(
    const at::Tensor& p_slice,
    const at::Tensor& messages,
    const at::Tensor& p_init_detached,
    const at::Tensor& w_msg,
    const at::Tensor& w_sec,
    const at::Tensor& b_sec,
    int64_t block_idx) {
  return CGeometryBlockFullMK2FwdNode::apply(
      p_slice, messages, p_init_detached, w_msg, w_sec, b_sec, block_idx);
}

// -----------------------------------------------------------------------------
// Pure-TF32 Full-Layer C LocalAttention (F + B1 + B2 + FinalBwd, 1 Node/Layer)
// -----------------------------------------------------------------------------
class CLocalAttentionFullMK2B1Node : public torch::autograd::Function<CLocalAttentionFullMK2B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& d_nn_c,       // 0
      const at::Tensor& d_en_c,       // 1
      const at::Tensor& nodes,        // 2
      const at::Tensor& edges,        // 3
      const at::Tensor& log_cutoff,   // 4
      const at::Tensor& w_con,        // 5
      const at::Tensor& b_con,        // 6
      const at::Tensor& w_rms,        // 7
      const at::Tensor& w_qkv,        // 8
      const at::Tensor& b_qkv,        // 9
      const at::Tensor& w_out,        // 10
      const at::Tensor& w_exp,        // 11
      const at::Tensor& nodes_256,    // 12 (detached)
      const at::Tensor& inv_rms,      // 13 (detached)
      const at::Tensor& x_norm,       // 14 (detached)
      const at::Tensor& qkv,          // 15 (detached)
      const at::Tensor& stats,        // 16 (detached)
      const at::Tensor& row_ptr,      // 17
      const at::Tensor& csr_edges,    // 18
      const at::Tensor& center_order, // 19
      int64_t n_nodes,                // 20
      int64_t n_edges,                // 21
      int64_t n_gt128,                // 22
      int64_t n_gt64,                 // 23
      int64_t n_gt32,                 // 24
      int64_t max_len,                // 25
      bool has_dnn,                   // 26
      bool has_den) {                 // 27
    (void)b_con;
    (void)b_qkv;
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(nodes.device());
    auto nodes_c = prep_aligned16(nodes);
    auto edges_c = prep_aligned16(edges);

    auto d_nd = has_dnn ? e113_lt::lt_linear_bwd_dx(d_nn_c, w_exp) : at::zeros({n_nodes, 256}, w_exp.options());
    auto d_out = c_join_rows_w256(d_nd, d_en_c);
    d_nd = at::Tensor();
    auto d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
    auto [dqkv, d_lc, unused_dbqkv] = c_attn_b1_stats(
        d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
    (void)unused_dbqkv;
    auto dx_norm = e113_lt::lt_linear_bwd_dx(dqkv, w_qkv);
    auto [d_nodes256, d_edges, unused_dwrms] = c_rms_split_b1_impl(
        dx_norm, nodes_256, edges_c, w_rms, inv_rms, false,
        at::Tensor(), false, d_en_c, has_den, at::Tensor(), false);
    (void)unused_dwrms;
    auto d_nodes = e113_lt::lt_linear_bwd_dx(
        d_nodes256, w_con, has_dnn ? c10::optional<at::Tensor>(d_nn_c) : c10::nullopt);

    ctx->save_for_backward({
        d_nn_c, d_out, d_context, dqkv, dx_norm, d_nodes256,
        nodes_c, edges_c, log_cutoff, w_con, w_rms, w_qkv, w_out, w_exp,
        nodes_256, inv_rms, x_norm, qkv, stats, row_ptr, csr_edges, center_order});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["has_dnn"] = has_dnn;
    ctx->saved_data["has_den"] = has_den;
    return {d_nodes, d_edges, d_lc};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_nodes = grads[0];
    const auto& u_edges = grads[1];
    const auto& u_lc = grads[2];
    if (!u_nodes.defined() && !u_edges.defined() && !u_lc.defined()) {
      return variable_list(28);
    }

    const auto s = ctx->get_saved_variables();
    const auto& d_nn_c = s[0];
    const auto& d_out = s[1];
    const auto& d_context = s[2];
    const auto& dqkv = s[3];
    const auto& dx_norm = s[4];
    const auto& d_nodes256 = s[5];
    const auto& nodes_c = s[6];
    const auto& edges_c = s[7];
    const auto& log_cutoff = s[8];
    const auto& w_con = s[9];
    const auto& w_rms = s[10];
    const auto& w_qkv = s[11];
    const auto& w_out = s[12];
    const auto& w_exp = s[13];
    const auto& nodes_256 = s[14];
    const auto& inv_rms = s[15];
    const auto& x_norm = s[16];
    const auto& qkv = s[17];
    const auto& stats = s[18];
    const auto& row_ptr = s[19];
    const auto& csr_edges = s[20];
    const auto& center_order = s[21];

    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64 = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32 = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();
    const bool has_dnn = ctx->saved_data["has_dnn"].toBool();
    const bool has_den = ctx->saved_data["has_den"].toBool();

    const c10::cuda::CUDAGuard guard(nodes_c.device());
    const bool need_dnn = has_dnn && ctx->needs_input_grad(0);
    const bool need_den = has_den && ctx->needs_input_grad(1);
    const bool need_nodes = ctx->needs_input_grad(2);
    const bool need_edges = ctx->needs_input_grad(3);
    const bool need_lc = ctx->needs_input_grad(4);
    const bool need_wcon = ctx->needs_input_grad(5);
    const bool need_bcon = ctx->needs_input_grad(6);
    const bool need_wrms = ctx->needs_input_grad(7);
    const bool need_wqkv = ctx->needs_input_grad(8);
    const bool need_bqkv = ctx->needs_input_grad(9);
    const bool need_wout = ctx->needs_input_grad(10);
    const bool need_wexp = ctx->needs_input_grad(11);

    const bool has_un = u_nodes.defined();
    const bool has_ue = u_edges.defined();
    auto u_nodes_c = has_un ? prep_aligned16(u_nodes) : at::Tensor();
    auto u_edges_c = has_ue ? prep_aligned16(u_edges) : at::zeros({n_edges, 256}, edges_c.options());
    c10::optional<at::Tensor> u_lc_opt = u_lc.defined()
        ? c10::optional<at::Tensor>(u_lc.contiguous())
        : c10::nullopt;

    auto u_dnodes256 = has_un
        ? e113_lt::lt_linear_fwd(u_nodes_c, w_con)
        : at::zeros({n_nodes, 256}, nodes_c.options());
    at::Tensor dw_con = (need_wcon && has_un)
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_nodes256, u_nodes_c, true, false, c_col_sum_fp32))
        : at::Tensor();

    const bool want_rms_x = need_nodes || need_edges || need_wcon || need_bcon;
    auto [u_dxnorm, grad_nodes256_b2, grad_edges_b2, dw_rms_b2] = c_rms_split_b2(
        u_dnodes256, u_edges_c, dx_norm, nodes_256, edges_c, w_rms, inv_rms,
        /*needs_u=*/true, /*needs_x=*/want_rms_x, /*needs_w=*/need_wrms);
    u_dnodes256 = at::Tensor();

    auto u_dqkv = e113_lt::lt_linear_fwd(u_dxnorm, w_qkv);
    at::Tensor dw_qkv = need_wqkv
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dqkv, u_dxnorm, true, false, c_col_sum_fp32))
        : at::Tensor();
    u_dxnorm = at::Tensor();

    auto [grad_qkv, grad_lc, u_dcontext, unused_dbq] = c_attn_b2_stats(
        qkv, d_context, log_cutoff, stats, u_dqkv, u_lc_opt,
        row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
    (void)unused_dbq;
    at::Tensor db_qkv = need_bqkv ? c_col_sum_fp32(grad_qkv) : at::Tensor();
    u_dqkv = at::Tensor();

    at::Tensor dw_out = need_wout
        ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, u_dcontext, true, false, c_col_sum_fp32))
        : at::Tensor();
    at::Tensor u_dnn, u_den, dw_exp;
    if (need_dnn || need_den || (has_dnn && need_wexp)) {
      auto u_dout = e113_lt::lt_linear_fwd(u_dcontext, w_out);
      u_dcontext = at::Tensor();
      if (need_den) {
        auto u_den_view = u_dout.narrow(0, n_nodes, n_edges);
        if (has_ue) u_den_view.add_(u_edges_c);
        u_den = u_den_view;
      }
      if (has_dnn && (need_dnn || need_wexp)) {
        auto u_dnd = u_dout.narrow(0, 0, n_nodes);
        if (need_dnn) {
          u_dnn = e113_lt::lt_linear_fwd(
              u_dnd, w_exp, c10::nullopt,
              has_un ? c10::optional<at::Tensor>(u_nodes_c) : c10::nullopt);
        }
        if (need_wexp) {
          dw_exp = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_nn_c, u_dnd, true, false, c_col_sum_fp32));
        }
      }
    } else {
      u_dcontext = at::Tensor();
    }

    if (need_wqkv) {
      if (!e113_lt::lt_linear_bwd_dw_db_out_impl(grad_qkv, x_norm, dw_qkv, nullptr, /*accumulate=*/true)) {
        dw_qkv.add_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(grad_qkv, x_norm, true, false, c_col_sum_fp32)));
      }
    }

    at::Tensor grad_nodes_total, grad_edges_total, dw_rms_total, db_con;
    if (want_rms_x || need_wrms) {
      auto grad_xnorm = e113_lt::lt_linear_bwd_dx(grad_qkv, w_qkv);
      grad_qkv = at::Tensor();
      auto [gn256, ge_tot, dw_rms_1] = c_rms_split_b1_impl(
          grad_xnorm, nodes_256, edges_c, w_rms, inv_rms, need_wrms,
          grad_nodes256_b2, want_rms_x, grad_edges_b2, want_rms_x, at::Tensor(), false);
      grad_xnorm = at::Tensor();
      grad_nodes256_b2 = at::Tensor();
      grad_edges_b2 = at::Tensor();
      if (need_edges) grad_edges_total = ge_tot;
      if (need_wrms) dw_rms_total = dw_rms_b2 + dw_rms_1;
      if (need_bcon) db_con = c_col_sum_fp32(gn256);
      if (need_wcon) {
        if (dw_con.defined()) {
          if (!e113_lt::lt_linear_bwd_dw_db_out_impl(gn256, nodes_c, dw_con, nullptr, /*accumulate=*/true)) {
            dw_con.add_(std::get<0>(e113_lt::lt_linear_bwd_dw_db(gn256, nodes_c, true, false, c_col_sum_fp32)));
          }
        } else {
          dw_con = std::get<0>(e113_lt::lt_linear_bwd_dw_db(gn256, nodes_c, true, false, c_col_sum_fp32));
        }
      }
      if (need_nodes) {
        grad_nodes_total = e113_lt::lt_linear_bwd_dx(gn256, w_con);
      }
    }

    variable_list out(28);
    out[0] = u_dnn;
    out[1] = u_den;
    out[2] = grad_nodes_total;
    out[3] = grad_edges_total;
    if (need_lc) out[4] = grad_lc;
    out[5] = dw_con;
    out[6] = db_con;
    out[7] = dw_rms_total;
    out[8] = dw_qkv;
    out[9] = db_qkv;
    out[10] = dw_out;
    out[11] = dw_exp;
    return out;
  }
};

class CLocalAttentionFullMK2FwdNode : public torch::autograd::Function<CLocalAttentionFullMK2FwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes,        // 0: [N, 1024]
      const at::Tensor& edges,        // 1: [E, 256]
      const at::Tensor& log_cutoff,   // 2: [E]
      const at::Tensor& w_con,        // 3: [256, 1024]
      const at::Tensor& b_con,        // 4: [256]
      const at::Tensor& w_rms,        // 5: [256]
      const at::Tensor& w_qkv,        // 6: [768, 256]
      const at::Tensor& b_qkv,        // 7: [768]
      const at::Tensor& w_out,        // 8: [256, 256]
      const at::Tensor& b_out,        // 9: [256]
      const at::Tensor& w_exp,        // 10: [1024, 256]
      const at::Tensor& b_exp,        // 11: [1024]
      const at::Tensor& row_ptr,      // 12
      const at::Tensor& csr_edges,    // 13
      const at::Tensor& center_order, // 14
      int64_t n_nodes,                // 15
      int64_t n_edges,                // 16
      int64_t n_gt128,                // 17
      int64_t n_gt64,                 // 18
      int64_t n_gt32,                 // 19
      int64_t max_len,                // 20
      int64_t max_len_gt64,           // 21
      double eps) {                   // 22
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(nodes.device());
    auto nodes_c = prep_aligned16(nodes);
    auto edges_c = prep_aligned16(edges);

    auto nodes_256 = e113_lt::lt_linear_fwd(nodes_c, w_con, b_con);
    auto [x_norm, inv_rms] = c_rms_join_fwd(nodes_256, edges_c, w_rms, eps);
    auto qkv = e113_lt::lt_linear_fwd(x_norm, w_qkv, b_qkv);
    auto [context, stats] = c_attn_fwd_stats(
        qkv, log_cutoff, row_ptr, csr_edges, center_order,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);
    auto raw_out = e113_lt::lt_linear_fwd(context, w_out);
    auto [nd, edges_next] = c_bias_split_edge_residual_w256(raw_out, b_out, edges_c, n_nodes);
    raw_out = at::Tensor();
    auto nodes_next = e113_lt::lt_linear_fwd(nd, w_exp, b_exp, nodes_c);

    ctx->save_for_backward({
        nodes, edges, log_cutoff, w_con, b_con, w_rms, w_qkv, b_qkv, w_out, w_exp,
        nodes_256, inv_rms, x_norm, qkv, stats, context, nd,
        row_ptr, csr_edges, center_order});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    return {nodes_next, edges_next};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_nn = grads[0];
    const auto& d_en = grads[1];
    if (!d_nn.defined() && !d_en.defined()) {
      return variable_list(23);
    }

    const auto s = ctx->get_saved_variables();
    const auto& nodes = s[0];
    const auto& edges = s[1];
    const auto& log_cutoff = s[2];
    const auto& w_con = s[3];
    const auto& b_con = s[4];
    const auto& w_rms = s[5];
    const auto& w_qkv = s[6];
    const auto& b_qkv = s[7];
    const auto& w_out = s[8];
    const auto& w_exp = s[9];
    const auto& nodes_256 = s[10];
    const auto& inv_rms = s[11];
    const auto& x_norm = s[12];
    const auto& qkv = s[13];
    const auto& stats = s[14];
    const auto& context = s[15];
    const auto& nd = s[16];
    const auto& row_ptr = s[17];
    const auto& csr_edges = s[18];
    const auto& center_order = s[19];

    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64 = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32 = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();

    const c10::cuda::CUDAGuard guard(nodes.device());
    const bool has_dnn = d_nn.defined();
    const bool has_den = d_en.defined();
    auto d_nn_c = has_dnn ? prep_aligned16(d_nn) : at::zeros({n_nodes, 1024}, w_exp.options());
    auto d_en_c = has_den ? prep_aligned16(d_en) : at::zeros({n_edges, 256}, w_out.options());

    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    const bool need_nodes = ctx->needs_input_grad(0);
    const bool need_edges = ctx->needs_input_grad(1);
    const bool need_lc = ctx->needs_input_grad(2);
    const bool need_wcon = !in_b1 && ctx->needs_input_grad(3);
    const bool need_bcon = !in_b1 && ctx->needs_input_grad(4);
    const bool need_wrms = !in_b1 && ctx->needs_input_grad(5);
    const bool need_wqkv = !in_b1 && ctx->needs_input_grad(6);
    const bool need_bqkv = !in_b1 && ctx->needs_input_grad(7);
    const bool need_wout = !in_b1 && ctx->needs_input_grad(8);
    const bool need_bout = !in_b1 && ctx->needs_input_grad(9);
    const bool need_wexp = !in_b1 && ctx->needs_input_grad(10);
    const bool need_bexp = !in_b1 && ctx->needs_input_grad(11);

    if (!at::GradMode::is_enabled()) {
      auto nodes_c = prep_aligned16(nodes);
      auto edges_c = prep_aligned16(edges);
      auto [dw_exp, db_exp] = has_dnn
          ? e113_lt::lt_linear_bwd_dw_db(d_nn_c, nd, need_wexp, need_bexp, c_col_sum_fp32)
          : std::make_tuple(
                need_wexp ? at::zeros_like(w_exp) : at::Tensor(),
                need_bexp ? at::zeros({1024}, w_exp.options()) : at::Tensor());
      auto d_nd = has_dnn
          ? e113_lt::lt_linear_bwd_dx(d_nn_c, w_exp)
          : at::zeros({n_nodes, 256}, w_exp.options());
      auto [d_out, db_out] = c_join_rows_colsum_fp32_w256(d_nd, d_en_c, need_bout);
      d_nd = at::Tensor();
      at::Tensor dw_out = need_wout
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, context, true, false, c_col_sum_fp32))
          : at::Tensor();
      auto d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
      d_out = at::Tensor();

      auto [dqkv, d_lc, unused_dbq] = c_attn_b1_stats(
          d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
          n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
      (void)unused_dbq;
      at::Tensor db_qkv = need_bqkv ? c_col_sum_fp32(dqkv) : at::Tensor();
      d_context = at::Tensor();
      at::Tensor dw_qkv = need_wqkv
          ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dqkv, x_norm, true, false, c_col_sum_fp32))
          : at::Tensor();
      auto dx_norm = e113_lt::lt_linear_bwd_dx(dqkv, w_qkv);
      dqkv = at::Tensor();

      auto [d_nodes256, d_edges, dw_rms] = c_rms_split_b1_impl(
          dx_norm, nodes_256, edges_c, w_rms, inv_rms, need_wrms,
          at::Tensor(), false, d_en_c, has_den, at::Tensor(), false);
      dx_norm = at::Tensor();

      auto [dw_con, db_con] = e113_lt::lt_linear_bwd_dw_db(
          d_nodes256, nodes_c, need_wcon, need_bcon, c_col_sum_fp32);
      at::Tensor d_nodes = need_nodes
          ? e113_lt::lt_linear_bwd_dx(
                d_nodes256, w_con, has_dnn ? c10::optional<at::Tensor>(d_nn_c) : c10::nullopt)
          : at::Tensor();

      variable_list out(23);
      out[0] = d_nodes;
      if (need_edges) out[1] = d_edges;
      if (need_lc) out[2] = d_lc;
      out[3] = dw_con;
      out[4] = db_con;
      out[5] = dw_rms;
      out[6] = dw_qkv;
      out[7] = db_qkv;
      out[8] = dw_out;
      out[9] = db_out;
      out[10] = dw_exp;
      out[11] = db_exp;
      return out;
    }

    auto outs = CLocalAttentionFullMK2B1Node::apply(
        d_nn_c, d_en_c, nodes, edges, log_cutoff,
        w_con, b_con, w_rms, w_qkv, b_qkv, w_out, w_exp,
        nodes_256, inv_rms, x_norm, qkv, stats,
        row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len,
        has_dnn, has_den);
    variable_list out(23);
    if (need_nodes) out[0] = outs[0];
    if (need_edges) out[1] = outs[1];
    if (need_lc) out[2] = outs[2];
    return out;
  }
};

std::tuple<at::Tensor, at::Tensor> c_local_attention_full_mk2_autograd(
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const at::Tensor& log_cutoff,
    const at::Tensor& w_con,
    const at::Tensor& b_con,
    const at::Tensor& w_rms,
    const at::Tensor& w_qkv,
    const at::Tensor& b_qkv,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& w_exp,
    const at::Tensor& b_exp,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t max_len_gt64,
    double eps) {
    auto outs = CLocalAttentionFullMK2FwdNode::apply(
        nodes, edges, log_cutoff, w_con, b_con, w_rms, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64, eps);
    return {outs[0], outs[1]};
}

// =============================================================================
// v5 Pure-TF32 Unified Single-Node & Dual-Stream C-Stage Tier-1 Autograd Nodes
//   1. CPointwiseFFNDualStreamTier1 (NodeFFN || EdgeFFN across F, B1, B2, Final)
//   2. CReverseFusionTier1          (1 Node/Block, 0 saved residual, 0 silu_mat)
//   3. CLocalAttentionTier1         (1 Node/Layer, beta=1 dW merge, 0 x_norm)
// =============================================================================
struct CFfnTier1FwdOut {
  at::Tensor y;
  at::Tensor inv_rms;
  at::Tensor proj;
  at::Tensor gated;
};

struct CFfnTier1B1Out {
  at::Tensor dx_b1;
  at::Tensor d_proj_b1;
  at::Tensor d_gated_b1;
  at::Tensor d_normed_b1;
};

struct CFfnTier1B2Out {
  at::Tensor u_dy;
  at::Tensor late_dx;
  at::Tensor late_dwn;
  at::Tensor late_dwin;
  at::Tensor late_dbin;
  at::Tensor late_dwout;
};

struct CFfnTier1FinalOut {
  at::Tensor dx;
  at::Tensor dw_norm;
  at::Tensor dw_in;
  at::Tensor db_in;
  at::Tensor dw_out;
  at::Tensor db_out;
  bool used_dw_ds = false;
};

inline CFfnTier1FwdOut c_ffn_tier1_branch_fwd_impl(
    const at::Tensor& x_c,
    const at::Tensor& norm_weight,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    double eps,
    CFfnFullTier1Slot& slot) {
  auto inv_rms = e113_fused_tf32::rms_inv_only_fwd(x_c, eps);
  auto [proj, gated] = e113_fused_tf32::ffn_win_rms_swiglu_fwd(
      x_c, inv_rms, norm_weight, w_in, b_in, /*standard_swiglu=*/false);
  auto y = e113_lt::lt_linear_fwd(gated, w_out, b_out, x_c);
  slot.proj = proj.detach();
  slot.gated = gated.detach();
  return {y, inv_rms.detach(), slot.proj, slot.gated};
}

inline CFfnTier1B1Out c_ffn_tier1_branch_b1_impl(
    const at::Tensor& dy_b1,
    const at::Tensor& x_c,
    const at::Tensor& inv_rms,
    const at::Tensor& norm_weight,
    const at::Tensor& w_in,
    const at::Tensor& w_out,
    CFfnFullTier1Slot& slot) {
  e113_fused_tf32::record_current_stream_safe(slot.proj);
  e113_fused_tf32::record_current_stream_safe(slot.gated);
  auto [d_proj_b1, d_gated_b1, unused_db] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
      dy_b1, w_out, slot.proj, slot.gated, c10::nullopt,
      /*write_dgated=*/true, /*need_dbias=*/false, /*standard_swiglu=*/false);
  (void)unused_db;
  at::Tensor dx_b1, d_normed_b1;
  if (x_c.size(1) == 256) {
    d_normed_b1 = at::empty({x_c.size(0), 256}, x_c.options());
    auto [dx_t, unused_dwn, unused_dbo] = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
        d_proj_b1, w_in, x_c, inv_rms, norm_weight, dy_b1,
        /*need_dx=*/true, /*need_dw_norm=*/false, /*need_db_out=*/false,
        c10::nullopt, c10::nullopt, &d_normed_b1);
    (void)unused_dwn;
    (void)unused_dbo;
    dx_b1 = dx_t;
  } else {
    d_normed_b1 = e113_lt::lt_linear_bwd_dx(d_proj_b1, w_in);
    auto [dx_t, unused_dw] = c_mk2_rms_b1(d_normed_b1, x_c, norm_weight, inv_rms, dy_b1, false);
    (void)unused_dw;
    dx_b1 = dx_t;
  }
  return {dx_b1, d_proj_b1, d_gated_b1, d_normed_b1};
}

inline CFfnTier1B2Out c_ffn_tier1_branch_b2_impl(
    const at::Tensor& ux_c,
    const at::Tensor& dy_b1,
    const at::Tensor& x_c,
    const at::Tensor& inv_rms,
    const at::Tensor& norm_weight,
    const at::Tensor& w_in,
    const at::Tensor& w_out,
    const at::Tensor& proj,
    const at::Tensor& gated,
    const at::Tensor& d_proj_b1,
    const at::Tensor& d_gated_b1,
    const at::Tensor& d_normed_b1,
    bool need_dy,
    bool need_x,
    bool need_nw,
    bool need_win,
    bool need_bin,
    bool need_wout,
    CFfnFullTier1Slot& slot,
    CFfnDualStreamState* edge_async_ds = nullptr) {
  e113_fused_tf32::record_current_stream_safe(proj);
  e113_fused_tf32::record_current_stream_safe(gated);
  auto [u_normed, gx_b2, gw_norm_b2] = c_mk2_rms_b2(
      ux_c, d_normed_b1, x_c, norm_weight, inv_rms,
      /*need_udn=*/true, need_x, need_nw);

  const int dev = ux_c.get_device();
  auto main_stream = at::cuda::getCurrentCUDAStream(dev);
  const bool use_b2_dw_ds = (edge_async_ds != nullptr) && !slot.final_done && (ux_c.size(0) > 0);
  bool b2_dw_launched = false;

  at::Tensor dw_in_b2;
  if (use_b2_dw_ds && need_win) {
    C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->fork_ev, main_stream.stream()));
    c10::cuda::CUDAStreamGuard g(edge_async_ds->node_stream);
    C10_CUDA_CHECK(cudaStreamWaitEvent(edge_async_ds->node_stream.stream(), edge_async_ds->fork_ev, 0));
    e113_fused_tf32::record_stream_safe(d_proj_b1, edge_async_ds->node_stream);
    e113_fused_tf32::record_stream_safe(u_normed, edge_async_ds->node_stream);
    dw_in_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_proj_b1, u_normed, true, false, c_col_sum_fp32));
    b2_dw_launched = true;
  } else if (need_win) {
    dw_in_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_proj_b1, u_normed, true, false, c_col_sum_fp32));
  }

  auto [d2_proj, u_dgated] = e113_fused_tf32::ffn_win_b2_swiglu2(
      u_normed, w_in, proj, gated, d_gated_b1);
  u_normed = at::Tensor();

  at::Tensor dw_out_b2;
  const bool async_dw_out = use_b2_dw_ds && need_wout && need_dy && (u_dgated.size(0) > 0);
  if (async_dw_out) {
    C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->ev_a, main_stream.stream()));
    c10::cuda::CUDAStreamGuard g(edge_async_ds->node_stream);
    C10_CUDA_CHECK(cudaStreamWaitEvent(edge_async_ds->node_stream.stream(), edge_async_ds->ev_a, 0));
    e113_fused_tf32::record_stream_safe(dy_b1, edge_async_ds->node_stream);
    e113_fused_tf32::record_stream_safe(u_dgated, edge_async_ds->node_stream);
    dw_out_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dgated, true, false, c_col_sum_fp32));
    b2_dw_launched = true;
  }
  at::Tensor u_dy = need_dy
      ? e113_lt::lt_linear_fwd(u_dgated, w_out, c10::nullopt, ux_c)
      : at::Tensor();
  if (!async_dw_out && need_wout) {
    if (b2_dw_launched) {
      C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->ev_a, main_stream.stream()));
      c10::cuda::CUDAStreamGuard g(edge_async_ds->node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(edge_async_ds->node_stream.stream(), edge_async_ds->ev_a, 0));
      e113_fused_tf32::record_stream_safe(dy_b1, edge_async_ds->node_stream);
      e113_fused_tf32::record_stream_safe(u_dgated, edge_async_ds->node_stream);
      dw_out_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dgated, true, false, c_col_sum_fp32));
    } else {
      dw_out_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dgated, true, false, c_col_sum_fp32));
    }
  }
  u_dgated = at::Tensor();

  CFfnTier1B2Out res;
  res.u_dy = u_dy;
  if (!slot.final_done) {
    slot.d2_proj = d2_proj.detach();
    if (need_x)    slot.gx_b2 = gx_b2.detach();
    if (need_nw)   slot.gw_norm_b2 = gw_norm_b2.detach();
    if (need_win)  slot.dw_in_b2 = dw_in_b2.detach();
    if (need_wout) slot.dw_out_b2 = dw_out_b2.detach();
    slot.b2_used_dw_ds = b2_dw_launched;
    slot.proj = at::Tensor();
    slot.gated = at::Tensor();
  } else {
    slot.proj = at::Tensor();
    slot.gated = at::Tensor();
    if (need_bin)  res.late_dbin = c_col_sum_fp32(d2_proj);
    if (need_win)  res.late_dwin = e113_lt::lt_rms_bwd_dw(d2_proj, x_c, inv_rms, norm_weight, dw_in_b2);
    if (need_wout) res.late_dwout = dw_out_b2;
    if (need_x || need_nw) {
      if (x_c.size(1) == 256) {
        auto [dx_tot, dwn_tot, unused_dbo] = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
            d2_proj, w_in, x_c, inv_rms, norm_weight, at::Tensor(),
            need_x, need_nw, false,
            need_x ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
            need_nw ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
        (void)unused_dbo;
        if (need_x)  res.late_dx = dx_tot;
        if (need_nw) res.late_dwn = dwn_tot;
      } else {
        auto dn_d2 = e113_lt::lt_linear_bwd_dx(d2_proj, w_in);
        auto [dx_d2, dwn_d2, unused_dbo] = c_mk2_rms_b1_final_w1024(
            dn_d2, x_c, norm_weight, inv_rms, c10::nullopt,
            need_x, need_nw, false,
            need_x ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
            need_nw ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
        (void)unused_dbo;
        if (need_x)  res.late_dx = dx_d2;
        if (need_nw) res.late_dwn = dwn_d2;
      }
    }
  }
  return res;
}

inline CFfnTier1FinalOut c_ffn_tier1_branch_final_impl(
    const at::Tensor& dy_c,
    bool has_dy,
    const at::Tensor& x_c,
    const at::Tensor& inv_rms,
    const at::Tensor& norm_weight,
    const at::Tensor& w_in,
    const at::Tensor& w_out,
    const at::Tensor& proj,
    const at::Tensor& gated,
    bool need_x,
    bool need_nw,
    bool need_win,
    bool need_bin,
    bool need_wout,
    bool need_bout,
    CFfnFullTier1Slot& slot,
    CFfnDualStreamState* edge_async_ds = nullptr) {
  slot.final_done = true;
  const bool had_b2_dw_ds = slot.b2_used_dw_ds;
  slot.b2_used_dw_ds = false;
  CFfnTier1FinalOut out;
  if (!has_dy && !slot.d2_proj.defined() && !slot.gx_b2.defined() &&
      !slot.gw_norm_b2.defined() && !slot.dw_in_b2.defined() && !slot.dw_out_b2.defined()) {
    return out;
  }

  const int dev = x_c.get_device();
  auto cur_stream = at::cuda::getCurrentCUDAStream(dev);
  if (had_b2_dw_ds && edge_async_ds == nullptr) {
    auto& dw_fallback = get_c_dw_stream_state(dev);
    C10_CUDA_CHECK(cudaEventRecord(dw_fallback.join_ev, dw_fallback.node_stream.stream()));
    C10_CUDA_CHECK(cudaStreamWaitEvent(cur_stream.stream(), dw_fallback.join_ev, 0));
  } else if (had_b2_dw_ds) {
    out.used_dw_ds = true;
  }

  for (const auto& t : {slot.d2_proj, slot.gx_b2, slot.gw_norm_b2}) {
    e113_fused_tf32::record_current_stream_safe(t);
  }
  if (edge_async_ds == nullptr) {
    for (const auto& t : {slot.dw_out_b2, slot.dw_in_b2}) {
      e113_fused_tf32::record_current_stream_safe(t);
    }
  }

  at::Tensor dw_out_b2  = slot.dw_out_b2;  slot.dw_out_b2  = at::Tensor();
  at::Tensor dw_in_b2   = slot.dw_in_b2;   slot.dw_in_b2   = at::Tensor();
  at::Tensor d2_proj    = slot.d2_proj;    slot.d2_proj    = at::Tensor();
  at::Tensor gx_b2      = slot.gx_b2;      slot.gx_b2      = at::Tensor();
  at::Tensor gw_norm_b2 = slot.gw_norm_b2; slot.gw_norm_b2 = at::Tensor();
  slot.proj = at::Tensor();
  slot.gated = at::Tensor();

  at::Tensor d_proj_total;
  if (has_dy) {
    if (need_wout) {
      if (edge_async_ds != nullptr && dy_c.size(0) > 0) {
        C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->fork_ev, cur_stream.stream()));
        at::cuda::CUDAStreamGuard g(edge_async_ds->node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(edge_async_ds->node_stream.stream(), edge_async_ds->fork_ev, 0));
        for (const auto& t : {dy_c, gated, dw_out_b2}) {
          e113_fused_tf32::record_stream_safe(t, edge_async_ds->node_stream);
        }
        out.dw_out = e113_lt::lt_linear_bwd_dw_accum(dy_c, gated, dw_out_b2);
        out.used_dw_ds = true;
      } else {
        if (out.used_dw_ds) {
          C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->join_ev, edge_async_ds->node_stream.stream()));
          C10_CUDA_CHECK(cudaStreamWaitEvent(cur_stream.stream(), edge_async_ds->join_ev, 0));
          e113_fused_tf32::record_current_stream_safe(dw_out_b2);
          e113_fused_tf32::record_current_stream_safe(dw_in_b2);
          out.used_dw_ds = false;
        }
        out.dw_out = e113_lt::lt_linear_bwd_dw_accum(dy_c, gated, dw_out_b2);
      }
    }
    c10::optional<at::Tensor> d2_opt = d2_proj.defined() ? c10::optional<at::Tensor>(d2_proj) : c10::nullopt;
    auto [dp, unused_dg, db_in] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
        dy_c, w_out, proj, gated, d2_opt,
        /*write_dgated=*/false, need_bin, /*standard_swiglu=*/false);
    (void)unused_dg;
    d_proj_total = dp;
    if (need_bin) out.db_in = db_in;
  } else {
    if (need_wout) out.dw_out = dw_out_b2.defined() ? dw_out_b2 : at::zeros_like(w_out);
    if (need_bout) out.db_out = at::zeros({w_out.size(0)}, x_c.options());
    if (d2_proj.defined()) {
      d_proj_total = d2_proj;
      if (need_bin) out.db_in = c_col_sum_fp32(d_proj_total);
    } else {
      if (need_bin) out.db_in = at::zeros({w_in.size(0)}, x_c.options());
      if (need_win) out.dw_in = dw_in_b2.defined() ? dw_in_b2 : at::zeros_like(w_in);
      if (need_x)   out.dx = gx_b2.defined() ? gx_b2 : at::zeros_like(x_c);
      if (need_nw)  out.dw_norm = gw_norm_b2.defined() ? gw_norm_b2 : at::zeros_like(norm_weight);
      if (out.used_dw_ds && edge_async_ds != nullptr) {
        C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->join_ev, edge_async_ds->node_stream.stream()));
      }
      return out;
    }
  }

  const bool run_w256_bwd = (x_c.size(1) == 256 && (need_x || need_nw || (has_dy && need_bout)));
  const bool use_dw_stream = (edge_async_ds != nullptr) && need_win && (run_w256_bwd || out.used_dw_ds) && x_c.size(0) > 0;
  if (use_dw_stream) {
    C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->ev_a, cur_stream.stream()));
    {
      at::cuda::CUDAStreamGuard g(edge_async_ds->node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(edge_async_ds->node_stream.stream(), edge_async_ds->ev_a, 0));
      for (const auto& t : {d_proj_total, x_c, inv_rms, norm_weight, dw_in_b2}) {
        e113_fused_tf32::record_stream_safe(t, edge_async_ds->node_stream);
      }
      at::Tensor xn = e113_fused_tf32::rms_materialize_ephemeral(x_c, inv_rms, norm_weight);
      out.dw_in = e113_lt::lt_linear_bwd_dw_accum(d_proj_total, xn, dw_in_b2);
      out.used_dw_ds = true;
    }
    if (out.used_dw_ds) {
      C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->join_ev, edge_async_ds->node_stream.stream()));
    }
    if (run_w256_bwd) {
      auto [dx, dw_norm, db_out] = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
          d_proj_total, w_in, x_c, inv_rms, norm_weight, has_dy ? dy_c : at::Tensor(),
          need_x, need_nw, has_dy && need_bout,
          gx_b2.defined() ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
          gw_norm_b2.defined() ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
      if (need_x) out.dx = dx;
      if (need_nw) out.dw_norm = dw_norm;
      if (has_dy && need_bout) out.db_out = db_out;
    }
    return out;
  }

  if (need_win) {
    if (out.used_dw_ds && edge_async_ds != nullptr) {
      C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->join_ev, edge_async_ds->node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(cur_stream.stream(), edge_async_ds->join_ev, 0));
      e113_fused_tf32::record_current_stream_safe(dw_in_b2);
      e113_fused_tf32::record_current_stream_safe(out.dw_out);
      out.used_dw_ds = false;
    }
    out.dw_in = e113_lt::lt_rms_bwd_dw(d_proj_total, x_c, inv_rms, norm_weight, dw_in_b2);
  } else if (out.used_dw_ds && edge_async_ds != nullptr) {
    C10_CUDA_CHECK(cudaEventRecord(edge_async_ds->join_ev, edge_async_ds->node_stream.stream()));
  }

  if (run_w256_bwd) {
    auto [dx, dw_norm, db_out] = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
        d_proj_total, w_in, x_c, inv_rms, norm_weight, has_dy ? dy_c : at::Tensor(),
        need_x, need_nw, has_dy && need_bout,
        gx_b2.defined() ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
        gw_norm_b2.defined() ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
    if (need_x) out.dx = dx;
    if (need_nw) out.dw_norm = dw_norm;
    if (has_dy && need_bout) out.db_out = db_out;
  } else if (need_x || need_nw) {
    auto d_normed = e113_lt::lt_linear_bwd_dx(d_proj_total, w_in);
    auto [dx, dw_norm, db_out] = c_mk2_rms_b1_final_w1024(
        d_normed, x_c, norm_weight, inv_rms,
        has_dy ? c10::optional<at::Tensor>(dy_c) : c10::nullopt,
        need_x, need_nw, has_dy && need_bout,
        gx_b2.defined() ? c10::optional<at::Tensor>(gx_b2) : c10::nullopt,
        gw_norm_b2.defined() ? c10::optional<at::Tensor>(gw_norm_b2) : c10::nullopt);
    if (need_x) out.dx = dx;
    if (need_nw) out.dw_norm = dw_norm;
    if (has_dy && need_bout) out.db_out = db_out;
  } else if (has_dy && need_bout) {
    out.db_out = c_col_sum_fp32(dy_c);
  }
  return out;
}

class CPointwiseFFNDualStreamTier1B1Node : public torch::autograd::Function<CPointwiseFFNDualStreamTier1B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dn_b1,        // 0
      const at::Tensor& de_b1,        // 1
      const at::Tensor& nodes_c,      // 2
      const at::Tensor& n_inv_rms,    // 3
      const at::Tensor& nw_norm,      // 4
      const at::Tensor& nw_in,        // 5
      const at::Tensor& nb_in,        // 6
      const at::Tensor& nw_out,       // 7
      const at::Tensor& edges_c,      // 8
      const at::Tensor& e_inv_rms,    // 9
      const at::Tensor& ew_norm,      // 10
      const at::Tensor& ew_in,        // 11
      const at::Tensor& eb_in,        // 12
      const at::Tensor& ew_out,       // 13
      const at::Tensor& n_slot_h,     // 14
      const at::Tensor& e_slot_h,     // 15
      bool has_dn,                    // 16
      bool has_de) {                  // 17
    (void)nb_in;
    (void)eb_in;
    ctx->set_materialize_grads(false);
    const int dev = nodes_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto& n_slot = get_c_ffn_full_tier1_slot(n_slot_h);
    auto& e_slot = get_c_ffn_full_tier1_slot(e_slot_h);

    CFfnTier1B1Out nb1, eb1;
    if (has_dn && has_de) {
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      auto& ds = get_c_dual_stream_state(dev);
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      for (const auto& t : {dn_b1, nodes_c, n_inv_rms, nw_norm, nw_in, nw_out, n_slot.proj, n_slot.gated}) {
        e113_fused_tf32::record_stream_safe(t, ds.node_stream);
      }
      {
        c10::cuda::CUDAStreamGuard node_guard(ds.node_stream);
        nb1 = c_ffn_tier1_branch_b1_impl(dn_b1, nodes_c, n_inv_rms, nw_norm, nw_in, nw_out, n_slot);
      }
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      eb1 = c_ffn_tier1_branch_b1_impl(de_b1, edges_c, e_inv_rms, ew_norm, ew_in, ew_out, e_slot);
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      for (const auto& t : {nb1.dx_b1, nb1.d_proj_b1, nb1.d_gated_b1, nb1.d_normed_b1}) {
        e113_fused_tf32::record_stream_safe(t, main_stream);
      }
    } else {
      if (has_dn) nb1 = c_ffn_tier1_branch_b1_impl(dn_b1, nodes_c, n_inv_rms, nw_norm, nw_in, nw_out, n_slot);
      if (has_de) eb1 = c_ffn_tier1_branch_b1_impl(de_b1, edges_c, e_inv_rms, ew_norm, ew_in, ew_out, e_slot);
    }

    at::Tensor n_proj = n_slot.proj;   n_slot.proj = at::Tensor();
    at::Tensor n_gated = n_slot.gated; n_slot.gated = at::Tensor();
    at::Tensor e_proj = e_slot.proj;   e_slot.proj = at::Tensor();
    at::Tensor e_gated = e_slot.gated; e_slot.gated = at::Tensor();
    ctx->save_for_backward({
        dn_b1, nodes_c, n_inv_rms, nw_norm, nw_in, nw_out, n_proj, n_gated, nb1.d_proj_b1, nb1.d_gated_b1, nb1.d_normed_b1,
        de_b1, edges_c, e_inv_rms, ew_norm, ew_in, ew_out, e_proj, e_gated, eb1.d_proj_b1, eb1.d_gated_b1, eb1.d_normed_b1});
    ctx->saved_data["n_slot"] = n_slot_h;
    ctx->saved_data["e_slot"] = e_slot_h;
    ctx->saved_data["has_dn"] = has_dn;
    ctx->saved_data["has_de"] = has_de;
    return {nb1.dx_b1, eb1.dx_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_n = grads[0];
    const auto& u_e = grads[1];
    const bool has_dn = ctx->saved_data["has_dn"].toBool();
    const bool has_de = ctx->saved_data["has_de"].toBool();
    const bool run_n = has_dn && u_n.defined();
    const bool run_e = has_de && u_e.defined();
    if (!run_n && !run_e) return variable_list(18);

    const auto s = ctx->get_saved_variables();
    const int dev = s[1].get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto& n_slot = get_c_ffn_full_tier1_slot(ctx->saved_data["n_slot"].toTensor());
    auto& e_slot = get_c_ffn_full_tier1_slot(ctx->saved_data["e_slot"].toTensor());

    at::Tensor un_c = run_n ? prep_aligned16(u_n) : at::Tensor();
    at::Tensor ue_c = run_e ? prep_aligned16(u_e) : at::Tensor();

    CFfnTier1B2Out nb2, eb2;
    auto& dw_ds = get_c_dw_stream_state(dev);
    if (run_n && run_e) {
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      auto& ds = get_c_dual_stream_state(dev);
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      e113_fused_tf32::record_stream_safe(un_c, ds.node_stream);
      for (int i = 0; i < 11; ++i) e113_fused_tf32::record_stream_safe(s[i], ds.node_stream);
      {
        c10::cuda::CUDAStreamGuard node_guard(ds.node_stream);
        nb2 = c_ffn_tier1_branch_b2_impl(
            un_c, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10],
            ctx->needs_input_grad(0), ctx->needs_input_grad(2), ctx->needs_input_grad(4),
            ctx->needs_input_grad(5), ctx->needs_input_grad(6), ctx->needs_input_grad(7),
            n_slot);
      }
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      eb2 = c_ffn_tier1_branch_b2_impl(
          ue_c, s[11], s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19], s[20], s[21],
          ctx->needs_input_grad(1), ctx->needs_input_grad(8), ctx->needs_input_grad(10),
          ctx->needs_input_grad(11), ctx->needs_input_grad(12), ctx->needs_input_grad(13),
          e_slot, &dw_ds);
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      for (const auto& t : {nb2.u_dy, nb2.late_dx, nb2.late_dwn, nb2.late_dwin, nb2.late_dbin, nb2.late_dwout,
                            n_slot.d2_proj, n_slot.gx_b2, n_slot.gw_norm_b2, n_slot.dw_in_b2, n_slot.dw_out_b2}) {
        e113_fused_tf32::record_stream_safe(t, main_stream);
      }
    } else {
      if (run_n) {
        nb2 = c_ffn_tier1_branch_b2_impl(
            un_c, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10],
            ctx->needs_input_grad(0), ctx->needs_input_grad(2), ctx->needs_input_grad(4),
            ctx->needs_input_grad(5), ctx->needs_input_grad(6), ctx->needs_input_grad(7), n_slot);
      }
      if (run_e) {
        eb2 = c_ffn_tier1_branch_b2_impl(
            ue_c, s[11], s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19], s[20], s[21],
            ctx->needs_input_grad(1), ctx->needs_input_grad(8), ctx->needs_input_grad(10),
            ctx->needs_input_grad(11), ctx->needs_input_grad(12), ctx->needs_input_grad(13), e_slot, &dw_ds);
      }
    }

    variable_list out(18);
    out[0] = nb2.u_dy;
    out[1] = eb2.u_dy;
    out[2] = nb2.late_dx;
    out[4] = nb2.late_dwn;
    out[5] = nb2.late_dwin;
    out[6] = nb2.late_dbin;
    out[7] = nb2.late_dwout;
    out[8] = eb2.late_dx;
    out[10] = eb2.late_dwn;
    out[11] = eb2.late_dwin;
    out[12] = eb2.late_dbin;
    out[13] = eb2.late_dwout;
    return out;
  }
};

class CPointwiseFFNDualStreamTier1FwdNode : public torch::autograd::Function<CPointwiseFFNDualStreamTier1FwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes,    // 0
      const at::Tensor& edges,    // 1
      const at::Tensor& nw_norm,  // 2
      const at::Tensor& nw_in,    // 3
      const at::Tensor& nb_in,    // 4
      const at::Tensor& nw_out,   // 5
      const at::Tensor& nb_out,   // 6
      const at::Tensor& ew_norm,  // 7
      const at::Tensor& ew_in,    // 8
      const at::Tensor& eb_in,    // 9
      const at::Tensor& ew_out,   // 10
      const at::Tensor& eb_out,   // 11
      double node_eps,            // 12
      double edge_eps) {          // 13
    ctx->set_materialize_grads(false);
    const int dev = nodes.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto nodes_c = prep_aligned16(nodes);
    auto edges_c = prep_aligned16(edges);
    auto n_slot_h = make_c_ffn_full_tier1_slot_handle();
    auto e_slot_h = make_c_ffn_full_tier1_slot_handle();
    auto& n_slot = get_c_ffn_full_tier1_slot(n_slot_h);
    auto& e_slot = get_c_ffn_full_tier1_slot(e_slot_h);

    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dual_stream_state(dev);
    C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
    C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
    for (const auto& t : {nodes_c, nw_norm, nw_in, nb_in, nw_out, nb_out}) {
      e113_fused_tf32::record_stream_safe(t, ds.node_stream);
    }
    CFfnTier1FwdOut nfwd;
    {
      c10::cuda::CUDAStreamGuard node_guard(ds.node_stream);
      nfwd = c_ffn_tier1_branch_fwd_impl(nodes_c, nw_norm, nw_in, nb_in, nw_out, nb_out, node_eps, n_slot);
    }
    C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));

    CFfnTier1FwdOut efwd = c_ffn_tier1_branch_fwd_impl(edges_c, ew_norm, ew_in, eb_in, ew_out, eb_out, edge_eps, e_slot);

    C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
    for (const auto& t : {nfwd.y, nfwd.inv_rms, nfwd.proj, nfwd.gated}) {
      e113_fused_tf32::record_stream_safe(t, main_stream);
    }

    ctx->save_for_backward({
        nodes_c, nfwd.inv_rms, nw_norm, nw_in, nb_in, nw_out, nfwd.proj, nfwd.gated,
        edges_c, efwd.inv_rms, ew_norm, ew_in, eb_in, ew_out, efwd.proj, efwd.gated});
    ctx->saved_data["n_slot"] = n_slot_h;
    ctx->saved_data["e_slot"] = e_slot_h;
    return {nfwd.y, efwd.y};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dn = grads[0];
    const auto& de = grads[1];
    auto n_slot_h = ctx->saved_data["n_slot"].toTensor();
    auto e_slot_h = ctx->saved_data["e_slot"].toTensor();
    auto& n_slot = get_c_ffn_full_tier1_slot(n_slot_h);
    auto& e_slot = get_c_ffn_full_tier1_slot(e_slot_h);

    const bool has_dn = dn.defined();
    const bool has_de = de.defined();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (!has_dn && !has_de &&
        (in_b1 || (!n_slot.d2_proj.defined() && !e_slot.d2_proj.defined() &&
                   !n_slot.dw_out_b2.defined() && !e_slot.dw_out_b2.defined() &&
                   !n_slot.dw_in_b2.defined() && !e_slot.dw_in_b2.defined()))) {
      if (!in_b1) {
        n_slot.final_done = true;
        e_slot.final_done = true;
      }
      return variable_list(14);
    }

    const auto s = ctx->get_saved_variables();
    const int dev = s[0].get_device();
    const c10::cuda::CUDAGuard guard(dev);
    at::Tensor dn_c = has_dn ? prep_aligned16(dn) : at::Tensor();
    at::Tensor de_c = has_de ? prep_aligned16(de) : at::Tensor();

    if (in_b1) {
      const bool need_n = has_dn && ctx->needs_input_grad(0);
      const bool need_e = has_de && ctx->needs_input_grad(1);
      if (!need_n && !need_e) return variable_list(14);
      auto outs = CPointwiseFFNDualStreamTier1B1Node::apply(
          dn_c, de_c,
          s[0], s[1], s[2], s[3], s[4], s[5],
          s[8], s[9], s[10], s[11], s[12], s[13],
          n_slot_h, e_slot_h, need_n, need_e);
      variable_list res(14);
      if (need_n) res[0] = outs[0];
      if (need_e) res[1] = outs[1];
      return res;
    }

    const bool active_n = has_dn || n_slot.d2_proj.defined() || n_slot.dw_out_b2.defined() || n_slot.dw_in_b2.defined();
    const bool active_e = has_de || e_slot.d2_proj.defined() || e_slot.dw_out_b2.defined() || e_slot.dw_in_b2.defined();
    CFfnTier1FinalOut nf, ef;
    if (active_n && active_e) {
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      auto& ds = get_c_dual_stream_state(dev);
      auto& dw_ds = get_c_dw_stream_state(dev);
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      e113_fused_tf32::record_stream_safe(dn_c, ds.node_stream);
      for (int i = 0; i < 8; ++i) e113_fused_tf32::record_stream_safe(s[i], ds.node_stream);
      for (const auto& t : {n_slot.d2_proj, n_slot.gx_b2, n_slot.gw_norm_b2, n_slot.dw_in_b2, n_slot.dw_out_b2}) {
        e113_fused_tf32::record_stream_safe(t, ds.node_stream);
      }
      {
        c10::cuda::CUDAStreamGuard node_guard(ds.node_stream);
        nf = c_ffn_tier1_branch_final_impl(
            dn_c, has_dn, s[0], s[1], s[2], s[3], s[5], s[6], s[7],
            ctx->needs_input_grad(0), ctx->needs_input_grad(2), ctx->needs_input_grad(3),
            ctx->needs_input_grad(4), ctx->needs_input_grad(5), ctx->needs_input_grad(6), n_slot);
      }
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      ef = c_ffn_tier1_branch_final_impl(
          de_c, has_de, s[8], s[9], s[10], s[11], s[13], s[14], s[15],
          ctx->needs_input_grad(1), ctx->needs_input_grad(7), ctx->needs_input_grad(8),
          ctx->needs_input_grad(9), ctx->needs_input_grad(10),
          ctx->needs_input_grad(11), e_slot, &dw_ds);
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      if (ef.used_dw_ds) {
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), dw_ds.join_ev, 0));
      }
      for (const auto& t : {nf.dx, nf.dw_norm, nf.dw_in, nf.db_in, nf.dw_out, nf.db_out, ef.dw_in, ef.dw_out}) {
        e113_fused_tf32::record_stream_safe(t, main_stream);
      }
    } else {
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      if (active_n && (n_slot.dw_out_b2.defined() || n_slot.dw_in_b2.defined())) {
        auto& ds = get_c_dual_stream_state(dev);
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      }
      n_slot.final_done = true;
      e_slot.final_done = true;
      if (active_n) {
        nf = c_ffn_tier1_branch_final_impl(
            dn_c, has_dn, s[0], s[1], s[2], s[3], s[5], s[6], s[7],
            ctx->needs_input_grad(0), ctx->needs_input_grad(2), ctx->needs_input_grad(3),
            ctx->needs_input_grad(4), ctx->needs_input_grad(5), ctx->needs_input_grad(6), n_slot);
      }
      if (active_e) {
        auto& dw_ds = get_c_dw_stream_state(dev);
        ef = c_ffn_tier1_branch_final_impl(
            de_c, has_de, s[8], s[9], s[10], s[11], s[13], s[14], s[15],
            ctx->needs_input_grad(1), ctx->needs_input_grad(7), ctx->needs_input_grad(8),
            ctx->needs_input_grad(9), ctx->needs_input_grad(10), ctx->needs_input_grad(11), e_slot, &dw_ds);
        if (ef.used_dw_ds) {
          C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), dw_ds.join_ev, 0));
          e113_fused_tf32::record_stream_safe(ef.dw_in, main_stream);
          e113_fused_tf32::record_stream_safe(ef.dw_out, main_stream);
        }
      }
    }

    return {
        nf.dx, ef.dx,
        nf.dw_norm, nf.dw_in, nf.db_in, nf.dw_out, nf.db_out,
        ef.dw_norm, ef.dw_in, ef.db_in, ef.dw_out, ef.db_out,
        at::Tensor(), at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> c_pointwise_ffn_dual_stream_tier1_autograd(
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const at::Tensor& nw_norm,
    const at::Tensor& nw_in,
    const at::Tensor& nb_in,
    const at::Tensor& nw_out,
    const at::Tensor& nb_out,
    const at::Tensor& ew_norm,
    const at::Tensor& ew_in,
    const at::Tensor& eb_in,
    const at::Tensor& ew_out,
    const at::Tensor& eb_out,
    double node_eps,
    double edge_eps) {
  auto outs = CPointwiseFFNDualStreamTier1FwdNode::apply(
      nodes, edges, nw_norm, nw_in, nb_in, nw_out, nb_out,
      ew_norm, ew_in, eb_in, ew_out, eb_out, node_eps, edge_eps);
  return {outs[0], outs[1]};
}

// -----------------------------------------------------------------------------
// 2. Unified Single-Node Pure-TF32 CReverseFusionTier1 (1 Node/Block!)
//    Paired (owner, mate) SMEM-swap B1/B2/FinalBwd -> 0 dpacked [E,512],
//    0 u_x_ln [E,512], 0 c_reverse_transpose_w256, 0 reduce_partials launches!
// -----------------------------------------------------------------------------
struct CRevFullTier1Slot {
  at::Tensor pre;
  at::Tensor b2_edges;
  at::Tensor d_ln_w_b2;
  at::Tensor dw1_b2;
  at::Tensor dw2_b2;
  at::Tensor d2_pre;
  bool final_done = false;
  bool b2_used_ds = false;
};

__device__ __forceinline__ float4 c_rev_ln_row_dx_128(
    float4 xv,
    float4 dy,
    float4 gw,
    float mu,
    float rstd,
    float sRed[2][4],
    bool want_wb,
    float4& acc_dw,
    float4& acc_db) {
  const float4 xhat = f4_scale(
      make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu)),
      rstd);
  if (want_wb) {
    acc_db = f4_add(acc_db, dy);
    acc_dw = f4_add(acc_dw, f4_mul(dy, xhat));
  }
  const float4 g = f4_mul(dy, gw);
  const float m1 = warp_reduce_sum(f4_sum(g));
  const float m2 = warp_reduce_sum(f4_sum(f4_mul(g, xhat)));
  if ((threadIdx.x & 31) == 0) {
    const int wid = threadIdx.x >> 5;
    sRed[0][wid] = m1;
    sRed[1][wid] = m2;
  }
  __syncthreads();
  const float rm1 = __fmul_rn(
      __fadd_rn(__fadd_rn(sRed[0][0], sRed[0][1]), __fadd_rn(sRed[0][2], sRed[0][3])),
      1.0f / 512.0f);
  const float rm2 = __fmul_rn(
      __fadd_rn(__fadd_rn(sRed[1][0], sRed[1][1]), __fadd_rn(sRed[1][2], sRed[1][3])),
      1.0f / 512.0f);
  const float4 g_bar = make_float4(
      __fsub_rn(__fsub_rn(g.x, rm1), __fmul_rn(rm2, xhat.x)),
      __fsub_rn(__fsub_rn(g.y, rm1), __fmul_rn(rm2, xhat.y)),
      __fsub_rn(__fsub_rn(g.z, rm1), __fmul_rn(rm2, xhat.z)),
      __fsub_rn(__fsub_rn(g.w, rm1), __fmul_rn(rm2, xhat.w)));
  return f4_scale(g_bar, rstd);
}

template <bool kAccumEdges>
__device__ __forceinline__ void c_rev_write_edge_vjp(
    float4* __restrict__ d_edges4,
    const float4* __restrict__ dy_res4,
    int row,
    int col,
    float4 dg,
    float4 refg,
    bool active) {
  if (d_edges4 == nullptr) return;
  const int64_t off = static_cast<int64_t>(row) * 64 + col;
  float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
  if (active) {
    if (refg.x == 0.0f) refg.x = 0.0f;
    if (refg.y == 0.0f) refg.y = 0.0f;
    if (refg.z == 0.0f) refg.z = 0.0f;
    if (refg.w == 0.0f) refg.w = 0.0f;
    eg = (dy_res4 != nullptr) ? f4_add(f4_add(dy_res4[off], dg), refg) : f4_add(dg, refg);
    if constexpr (kAccumEdges) {
      eg = f4_add(d_edges4[off], eg);
    }
  }
  d_edges4[off] = eg;
}

template <bool kWantWb, bool kAccumEdges, bool kAccumW>
__global__ __launch_bounds__(128, 8) void c_rev_ln_b1_paired_kernel(
    const float4* __restrict__ dnorm4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ dy_res4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float4* __restrict__ d_edges4,
    float4* __restrict__ partials_wb4,  // [num_ctas, 256]: [0..127]=dw, [128..255]=db
    float4* __restrict__ d_ln_w4,
    float4* __restrict__ d_ln_b4,
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  (void)d_ln_w4;
  (void)d_ln_b4;
  (void)retire_cnt;
  const int tid = threadIdx.x;  // 0..127
  const int half = tid >> 6;    // 0 or 1
  const int col = tid & 63;     // 0..63
  const float4 gw = ln_w4[tid];
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_db = make_float4(0.f, 0.f, 0.f, 0.f);

  __shared__ float4 smem_vec[2][64];
  __shared__ float sRed_o[2][4];
  __shared__ float sRed_m[2][4];

  for (int owner = static_cast<int>(blockIdx.x); owner < rows; owner += static_cast<int>(gridDim.x)) {
    const bool raw_exists = valid[owner];
    const int raw_mate = raw_exists ? static_cast<int>(reverse[owner]) : owner;
    const bool exists = raw_exists && (raw_mate >= 0) && (raw_mate < rows);
    const int mate = exists ? raw_mate : owner;
    const bool sym_pair = exists && (mate != owner) && valid[mate] && (static_cast<int>(reverse[mate]) == owner);
    if (sym_pair && mate < owner) continue;
    const bool distinct = sym_pair;
    const bool active_owner = (cutoff[owner] > 0.0f);
    const bool active_mate = exists && (cutoff[mate] > 0.0f);

    const int load_row = (half == 0) ? owner : mate;
    const bool do_load = (half == 0) ? active_owner : active_mate;
    smem_vec[half][col] = do_load
        ? edges4[static_cast<int64_t>(load_row) * 64 + col]
        : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();

    const float4 x_owner = smem_vec[half][col];
    const float4 dy_owner = dnorm4[static_cast<int64_t>(owner) * 128 + tid];
    const float4 dx_owner = c_rev_ln_row_dx_128(
        x_owner, dy_owner, gw, mean_in[owner], rstd_in[owner], sRed_o, kWantWb, acc_dw, acc_db);

    if (distinct) {
      const float4 x_mate = smem_vec[1 ^ half][col];
      const float4 dy_mate = dnorm4[static_cast<int64_t>(mate) * 128 + tid];
      const float4 dx_mate = c_rev_ln_row_dx_128(
          x_mate, dy_mate, gw, mean_in[mate], rstd_in[mate], sRed_m, kWantWb, acc_dw, acc_db);

      if (d_edges4 != nullptr) {
        if (half == 0) {
          smem_vec[1][col] = dx_mate;
        } else {
          smem_vec[0][col] = dx_mate;
        }
        __syncthreads();
        const int out_row = (half == 0) ? owner : mate;
        const bool out_active = (half == 0) ? active_owner : active_mate;
        const float4 out_dg = (half == 0) ? dx_owner : smem_vec[1][col];
        const float4 out_refg = (half == 0) ? smem_vec[0][col] : dx_owner;
        c_rev_write_edge_vjp<kAccumEdges>(d_edges4, dy_res4, out_row, col, out_dg, out_refg, out_active);
      }
    } else if (d_edges4 != nullptr) {
      if (half == 1) {
        smem_vec[0][col] = exists ? dx_owner : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncthreads();
      if (half == 0) {
        c_rev_write_edge_vjp<kAccumEdges>(d_edges4, dy_res4, owner, col, dx_owner, smem_vec[0][col], active_owner);
      }
    }
    __syncthreads();
  }

  if constexpr (kWantWb) {
    const int bid = static_cast<int>(blockIdx.x);
    partials_wb4[static_cast<int64_t>(bid) * 256 + tid] = acc_dw;
    partials_wb4[static_cast<int64_t>(bid) * 256 + 128 + tid] = acc_db;
  }
}

__device__ __forceinline__ float4 c_rev_ln_b2_row_128(
    float4 u,
    float4 xv,
    float4 dy,
    float4 gw,
    float mu,
    float rstd,
    const float4* __restrict__ u_baseline4,
    float4* __restrict__ u_res_total4,
    float4* __restrict__ udnorm4,
    int row,
    int tid,
    int half,
    int col,
    float sRed[5][4],
    bool want_dw,
    bool want_ux,
    float4& acc_dw) {
  if (u_res_total4 != nullptr && half == 0) {
    const int64_t roff = static_cast<int64_t>(row) * 64 + col;
    u_res_total4[roff] = (u_baseline4 != nullptr) ? f4_add(u_baseline4[roff], u) : u;
  }
  const float4 xhat = f4_scale(
      make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu)),
      rstd);
  const float4 g = f4_mul(dy, gw);
  const float u1 = warp_reduce_sum(f4_sum(u));
  const float u2 = warp_reduce_sum(f4_sum(f4_mul(u, xhat)));
  const float m1 = warp_reduce_sum(f4_sum(g));
  const float m2 = warp_reduce_sum(f4_sum(f4_mul(g, xhat)));
  const float mug = warp_reduce_sum(f4_sum(f4_mul(u, g)));
  if ((tid & 31) == 0) {
    const int wid = tid >> 5;
    sRed[0][wid] = u1; sRed[1][wid] = u2;
    sRed[2][wid] = m1; sRed[3][wid] = m2;
    sRed[4][wid] = mug;
  }
  __syncthreads();
  const float ru1  = __fmul_rn(__fadd_rn(__fadd_rn(sRed[0][0], sRed[0][1]), __fadd_rn(sRed[0][2], sRed[0][3])), 1.0f / 512.0f);
  const float ru2  = __fmul_rn(__fadd_rn(__fadd_rn(sRed[1][0], sRed[1][1]), __fadd_rn(sRed[1][2], sRed[1][3])), 1.0f / 512.0f);
  const float rm1  = __fmul_rn(__fadd_rn(__fadd_rn(sRed[2][0], sRed[2][1]), __fadd_rn(sRed[2][2], sRed[2][3])), 1.0f / 512.0f);
  const float rm2  = __fmul_rn(__fadd_rn(__fadd_rn(sRed[3][0], sRed[3][1]), __fadd_rn(sRed[3][2], sRed[3][3])), 1.0f / 512.0f);
  const float rmug = __fmul_rn(__fadd_rn(__fadd_rn(sRed[4][0], sRed[4][1]), __fadd_rn(sRed[4][2], sRed[4][3])), 1.0f / 512.0f);

  const float4 u_bar = make_float4(
      __fsub_rn(__fsub_rn(u.x, ru1), __fmul_rn(ru2, xhat.x)),
      __fsub_rn(__fsub_rn(u.y, ru1), __fmul_rn(ru2, xhat.y)),
      __fsub_rn(__fsub_rn(u.z, ru1), __fmul_rn(ru2, xhat.z)),
      __fsub_rn(__fsub_rn(u.w, ru1), __fmul_rn(ru2, xhat.w)));
  const float4 u_tilde = f4_scale(u_bar, rstd);
  udnorm4[static_cast<int64_t>(row) * 128 + tid] = f4_mul(u_tilde, gw);
  if (want_dw) {
    acc_dw = f4_add(acc_dw, f4_mul(u_tilde, dy));
  }
  if (!want_ux) return make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 g_bar = make_float4(
      __fsub_rn(__fsub_rn(g.x, rm1), __fmul_rn(rm2, xhat.x)),
      __fsub_rn(__fsub_rn(g.y, rm1), __fmul_rn(rm2, xhat.y)),
      __fsub_rn(__fsub_rn(g.z, rm1), __fmul_rn(rm2, xhat.z)),
      __fsub_rn(__fsub_rn(g.w, rm1), __fmul_rn(rm2, xhat.w)));
  const float s_term = __fsub_rn(__fsub_rn(rmug, __fmul_rn(ru1, rm1)), __fmul_rn(ru2, rm2));
  const float neg_rstd2 = -__fmul_rn(rstd, rstd);
  return f4_scale(
      f4_add(f4_add(f4_scale(u_bar, rm2), f4_scale(g_bar, ru2)), f4_scale(xhat, s_term)),
      neg_rstd2);
}

__global__ __launch_bounds__(128, 6) void c_rev_ln_b2_paired_kernel(
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_baseline4,
    const float4* __restrict__ dnorm4,
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ ln_w4,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float4* __restrict__ u_res_total4,
    float4* __restrict__ udnorm4,
    float4* __restrict__ b2_edges4,     // optional [rows, 256] (64 float4/row)
    float4* __restrict__ partials_dw4,  // optional [num_ctas, 128]
    float4* __restrict__ d_ln_w_b2_4,   // optional [128]
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  (void)retire_cnt;
  const int tid = threadIdx.x;
  const int half = tid >> 6;
  const int col = tid & 63;
  const float4 gw = ln_w4[tid];
  const bool want_dw = (d_ln_w_b2_4 != nullptr);
  const bool want_ux = (b2_edges4 != nullptr);
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);

  __shared__ float4 smem_u[2][64];
  __shared__ float4 smem_x[2][64];
  __shared__ float sRed_o[5][4];
  __shared__ float sRed_m[5][4];

  for (int owner = static_cast<int>(blockIdx.x); owner < rows; owner += static_cast<int>(gridDim.x)) {
    const bool raw_exists = valid[owner];
    const int raw_mate = raw_exists ? static_cast<int>(reverse[owner]) : owner;
    const bool exists = raw_exists && (raw_mate >= 0) && (raw_mate < rows);
    const int mate = exists ? raw_mate : owner;
    const bool sym_pair = exists && (mate != owner) && valid[mate] && (static_cast<int>(reverse[mate]) == owner);
    if (sym_pair && mate < owner) continue;
    const bool distinct = sym_pair;
    const bool active_owner = (cutoff[owner] > 0.0f);
    const bool active_mate = exists && (cutoff[mate] > 0.0f);

    const int load_row = (half == 0) ? owner : mate;
    const bool do_load = (half == 0) ? active_owner : active_mate;
    smem_u[half][col] = do_load
        ? u_edges4[static_cast<int64_t>(load_row) * 64 + col]
        : make_float4(0.f, 0.f, 0.f, 0.f);
    smem_x[half][col] = do_load
        ? edges4[static_cast<int64_t>(load_row) * 64 + col]
        : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();

    const float4 u_owner = smem_u[half][col];
    const float4 x_owner = smem_x[half][col];
    const float4 dy_owner = dnorm4[static_cast<int64_t>(owner) * 128 + tid];
    const float4 ux_owner = c_rev_ln_b2_row_128(
        u_owner, x_owner, dy_owner, gw, mean_in[owner], rstd_in[owner],
        u_baseline4, u_res_total4, udnorm4, owner, tid, half, col, sRed_o, want_dw, want_ux, acc_dw);

    if (distinct) {
      const float4 u_mate = smem_u[1 ^ half][col];
      const float4 x_mate = smem_x[1 ^ half][col];
      const float4 dy_mate = dnorm4[static_cast<int64_t>(mate) * 128 + tid];
      const float4 ux_mate = c_rev_ln_b2_row_128(
          u_mate, x_mate, dy_mate, gw, mean_in[mate], rstd_in[mate],
          u_baseline4, u_res_total4, udnorm4, mate, tid, half, col, sRed_m, want_dw, want_ux, acc_dw);

      if (want_ux) {
        if (half == 0) {
          smem_x[1][col] = ux_mate;
        } else {
          smem_x[0][col] = ux_mate;
        }
        __syncthreads();
        const int out_row = (half == 0) ? owner : mate;
        const bool out_active = (half == 0) ? active_owner : active_mate;
        const float4 out_dg = (half == 0) ? ux_owner : smem_x[1][col];
        const float4 out_refg = (half == 0) ? smem_x[0][col] : ux_owner;
        c_rev_write_edge_vjp<false>(b2_edges4, nullptr, out_row, col, out_dg, out_refg, out_active);
      }
    } else if (want_ux) {
      if (half == 1) {
        smem_x[0][col] = exists ? ux_owner : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncthreads();
      if (half == 0) {
        c_rev_write_edge_vjp<false>(b2_edges4, nullptr, owner, col, ux_owner, smem_x[0][col], active_owner);
      }
    }
    __syncthreads();
  }

  if (want_dw) {
    const int bid = static_cast<int>(blockIdx.x);
    partials_dw4[static_cast<int64_t>(bid) * 128 + tid] = acc_dw;
  }
}

inline at::Tensor make_c_rev_full_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CRevFullTier1Slot>(std::make_shared<CRevFullTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CRevFullTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CRevFullTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CRevFullTier1Slot& get_c_rev_full_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CRevFullTier1Slot>*>(handle.data_ptr());
}

class CReverseFusionTier1B1Node : public torch::autograd::Function<CReverseFusionTier1B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& dy_b1,       // 0
      const at::Tensor& edges_c,     // 1
      const at::Tensor& cutoff,      // 2
      const at::Tensor& reverse,     // 3
      const at::Tensor& valid,       // 4
      const at::Tensor& ln_w,        // 5
      const at::Tensor& ln_b,        // 6
      const at::Tensor& w1,          // 7
      const at::Tensor& b1,          // 8
      const at::Tensor& w2,          // 9
      const at::Tensor& mean,        // 10 (detached)
      const at::Tensor& rstd,        // 11 (detached)
      const at::Tensor& normed,      // 12 (detached)
      const at::Tensor& slot_h) {    // 13
    (void)ln_b;
    (void)b1;
    ctx->set_materialize_grads(false);
    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    auto& slot = get_c_rev_full_tier1_slot(slot_h);
    e113_fused_tf32::record_current_stream_safe(slot.pre);

    at::Tensor pre_b1 = slot.pre;
    slot.pre = at::Tensor();
    auto [d_pre_b1, d_hid_b1, unused_db] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
        dy_b1, w2, pre_b1, c10::nullopt, c10::nullopt, 0,
        /*write_dhidden=*/true, /*need_dbias=*/false);
    (void)unused_db;
    auto dnorm_b1 = e113_lt::lt_linear_bwd_dx(d_pre_b1, w1);
    auto d_edges_b1 = at::empty({rows, 256}, edges_c.options());
    if (rows > 0) {
      const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 3) / 4)));
      c_rev_ln_b1_paired_kernel<false, false, false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
          reinterpret_cast<const float4*>(dnorm_b1.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(dy_b1.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
          reinterpret_cast<float4*>(d_edges_b1.mutable_data_ptr<float>()),
          nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto d_base_b1 = dy_b1.view_as(dy_b1);
    ctx->save_for_backward({
        dy_b1, edges_c, cutoff, reverse, valid, ln_w, w1, w2,
        mean, rstd, normed, pre_b1, d_pre_b1, d_hid_b1, dnorm_b1});
    ctx->saved_data["slot"] = slot_h;
    return {d_edges_b1, d_base_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_edges = grads[0];
    const auto& u_baseline = grads[1];
    if (!u_edges.defined() && !u_baseline.defined()) return variable_list(14);
    const bool need_dy = ctx->needs_input_grad(0);
    if (!u_edges.defined()) {
      variable_list out(14);
      if (need_dy) out[0] = u_baseline;
      return out;
    }

    const auto s = ctx->get_saved_variables();
    const auto& dy_b1    = s[0];
    const auto& edges_c  = s[1];
    const auto& cutoff   = s[2];
    const auto& reverse  = s[3];
    const auto& valid    = s[4];
    const auto& ln_w     = s[5];
    const auto& w1       = s[6];
    const auto& w2       = s[7];
    const auto& mean     = s[8];
    const auto& rstd     = s[9];
    const auto& normed   = s[10];
    const auto& pre_b1   = s[11];
    const auto& d_pre_b1 = s[12];
    const auto& d_hid_b1 = s[13];
    const auto& dnorm_b1 = s[14];
    auto& slot = get_c_rev_full_tier1_slot(ctx->saved_data["slot"].toTensor());
    e113_fused_tf32::record_current_stream_safe(pre_b1);

    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    const bool need_edges = ctx->needs_input_grad(1);
    const bool need_ln_w  = ctx->needs_input_grad(5);
    const bool need_ln_b  = ctx->needs_input_grad(6);
    const bool need_w1    = ctx->needs_input_grad(7);
    const bool need_b1    = ctx->needs_input_grad(8);
    const bool need_w2    = ctx->needs_input_grad(9);

    auto u_edges_c = prep_aligned16(u_edges);
    at::Tensor u_base_c = (need_dy && u_baseline.defined()) ? prep_aligned16(u_baseline) : at::Tensor();
    at::Tensor u_res_total = need_dy ? at::empty({rows, 256}, edges_c.options()) : at::Tensor();
    auto udnorm = at::empty({rows, 512}, edges_c.options());
    at::Tensor b2_edges = need_edges ? at::empty({rows, 256}, edges_c.options()) : at::Tensor();
    at::Tensor d_ln_w_b2 = need_ln_w ? at::empty({512}, edges_c.options()) : at::Tensor();

    if (rows > 0) {
      const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 3) / 4)));
      auto& scratch = e113_fused_tf32::get_stream_scratch(dev, stream);
      float4* partials4 = need_ln_w
          ? reinterpret_cast<float4*>(scratch.partials.data_ptr<float>())
          : nullptr;
      c_rev_ln_b2_paired_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
          reinterpret_cast<const float4*>(u_edges_c.const_data_ptr<float>()),
          u_base_c.defined() ? reinterpret_cast<const float4*>(u_base_c.const_data_ptr<float>()) : nullptr,
          reinterpret_cast<const float4*>(dnorm_b1.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
          need_dy ? reinterpret_cast<float4*>(u_res_total.mutable_data_ptr<float>()) : nullptr,
          reinterpret_cast<float4*>(udnorm.mutable_data_ptr<float>()),
          need_edges ? reinterpret_cast<float4*>(b2_edges.mutable_data_ptr<float>()) : nullptr,
          partials4,
          need_ln_w ? reinterpret_cast<float4*>(d_ln_w_b2.mutable_data_ptr<float>()) : nullptr,
          nullptr,
          static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_ln_w) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            partials4, blocks, 128, 0, 128,
            reinterpret_cast<float4*>(d_ln_w_b2.mutable_data_ptr<float>()), false, stream);
      }
    } else if (need_ln_w) {
      d_ln_w_b2.zero_();
    }

    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);
    bool used_ds = false;
    at::Tensor dw1_b2, dw2_b2;
    if (need_w1) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      e113_fused_tf32::record_stream_safe(d_pre_b1, ds.node_stream);
      e113_fused_tf32::record_stream_safe(udnorm, ds.node_stream);
      dw1_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_pre_b1, udnorm, true, false, c_col_sum_fp32));
      used_ds = true;
    }
    auto [d2_pre, u_dhid] = e113_fused_tf32::silu_linear_b2_dispatch(
        udnorm, w1, c10::nullopt, pre_b1, d_hid_b1);
    udnorm = at::Tensor();

    if (need_w2) {
      C10_CUDA_CHECK(cudaEventRecord(ds.ev_a, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_a, 0));
      e113_fused_tf32::record_stream_safe(dy_b1, ds.node_stream);
      e113_fused_tf32::record_stream_safe(u_dhid, ds.node_stream);
      dw2_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_b1, u_dhid, true, false, c_col_sum_fp32));
      used_ds = true;
    }
    at::Tensor u_dy = need_dy
        ? e113_lt::lt_linear_fwd(u_dhid, w2, c10::nullopt, u_res_total)
        : at::Tensor();
    u_res_total = at::Tensor();
    u_dhid = at::Tensor();
    variable_list out(14);
    out[0] = u_dy;
    if (!slot.final_done) {
      if (need_edges) slot.b2_edges = b2_edges.detach();
      if (need_ln_w)  slot.d_ln_w_b2 = d_ln_w_b2.detach();
      if (need_w1)    slot.dw1_b2 = dw1_b2.detach();
      if (need_w2)    slot.dw2_b2 = dw2_b2.detach();
      slot.d2_pre = d2_pre.detach();
      slot.b2_used_ds = used_ds;
    } else {
      if (used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        e113_fused_tf32::record_stream_safe(dw1_b2, main_stream);
        e113_fused_tf32::record_stream_safe(dw2_b2, main_stream);
      }
      slot.pre = at::Tensor();
      if (need_w2) out[9] = dw2_b2;
      if (need_b1) out[8] = c_col_sum_fp32(d2_pre);
      if (need_w1) out[7] = e113_lt::lt_linear_bwd_dw_accum(d2_pre, normed, dw1_b2);
      if (need_edges || need_ln_w || need_ln_b) {
        auto dnorm_d2 = e113_lt::lt_linear_bwd_dx(d2_pre, w1);
        at::Tensor d_ln_b = need_ln_b ? at::empty({512}, edges_c.options()) : at::Tensor();
        if (rows > 0) {
          const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 3) / 4)));
          const bool want_wb = need_ln_w || need_ln_b;
          auto& scratch = e113_fused_tf32::get_stream_scratch(dev, stream);
          float4* partials4 = want_wb
              ? reinterpret_cast<float4*>(scratch.partials.data_ptr<float>())
              : nullptr;
          if (want_wb) {
            c_rev_ln_b1_paired_kernel<true, true, true><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm_d2.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
                nullptr,
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                need_edges ? reinterpret_cast<float4*>(b2_edges.mutable_data_ptr<float>()) : nullptr,
                partials4,
                need_ln_w ? reinterpret_cast<float4*>(d_ln_w_b2.mutable_data_ptr<float>()) : nullptr,
                need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr,
                nullptr,
                static_cast<int>(rows));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            if (need_ln_w) {
              e113_fused_tf32::launch_reduce_partials_fp64(
                  partials4, blocks, 256, 0, 128,
                  reinterpret_cast<float4*>(d_ln_w_b2.mutable_data_ptr<float>()), true, stream);
            }
            if (need_ln_b) {
              e113_fused_tf32::launch_reduce_partials_fp64(
                  partials4, blocks, 256, 128, 128,
                  reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()), false, stream);
            }
          } else {
            c_rev_ln_b1_paired_kernel<false, true, false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm_d2.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
                nullptr,
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                need_edges ? reinterpret_cast<float4*>(b2_edges.mutable_data_ptr<float>()) : nullptr,
                nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          }
        } else if (need_ln_b) {
          d_ln_b.zero_();
        }
        if (need_edges) out[1] = b2_edges;
        if (need_ln_w)  out[5] = d_ln_w_b2;
        if (need_ln_b)  out[6] = d_ln_b;
      }
    }
    return out;
  }
};

class CReverseFusionTier1FwdNode : public torch::autograd::Function<CReverseFusionTier1FwdNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& edges,     // 0
      const at::Tensor& baseline,  // 1
      const at::Tensor& cutoff,    // 2
      const at::Tensor& reverse,   // 3
      const at::Tensor& valid,     // 4
      const at::Tensor& ln_w,      // 5
      const at::Tensor& ln_b,      // 6
      const at::Tensor& w1,        // 7
      const at::Tensor& b1,        // 8
      const at::Tensor& w2,        // 9
      const at::Tensor& b2,        // 10
      double eps) {                // 11
    ctx->set_materialize_grads(false);
    const int dev = edges.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto edges_c = prep_aligned16(edges);
    auto base_c = prep_aligned16(baseline);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    auto residual = at::empty({rows, 256}, edges_c.options());
    auto normed = at::empty({rows, 512}, edges_c.options());
    auto mean = at::empty({rows}, edges_c.options());
    auto rstd = at::empty({rows}, edges_c.options());
    if (rows > 0) {
      const int blocks = std::min<int>(880, std::max<int>(1, static_cast<int>(rows)));
      c_rev_prep_ln_fwd_fp32_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(base_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(ln_b.const_data_ptr<float>()),
          reinterpret_cast<float4*>(residual.mutable_data_ptr<float>()),
          reinterpret_cast<float4*>(normed.mutable_data_ptr<float>()),
          mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          static_cast<int>(rows), static_cast<float>(eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto [pre, hid_ephem] = e113_fused_tf32::rev_lin1_bias_silu_fwd(
        normed, w1, b1, /*ephemeral_hidden=*/true);
    auto out = e113_lt::lt_linear_fwd(hid_ephem, w2, b2, residual);
    residual = at::Tensor();  // Freed immediately -> saves ~366 MB across 15 blocks!

    auto slot_h = make_c_rev_full_tier1_slot_handle();
    auto pre_det = pre.detach();
    get_c_rev_full_tier1_slot(slot_h).pre = pre_det;
    ctx->save_for_backward({
        edges_c, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2,
        mean.detach(), rstd.detach(), normed.detach(), pre_det});
    ctx->saved_data["slot"] = slot_h;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dy = grads[0];
    auto slot_h = ctx->saved_data["slot"].toTensor();
    auto& slot = get_c_rev_full_tier1_slot(slot_h);
    const bool has_dy = dy.defined();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (!has_dy && (in_b1 || (!slot.d2_pre.defined() && !slot.b2_edges.defined() && !slot.dw2_b2.defined()))) {
      if (!in_b1) {
        slot.final_done = true;
        slot.pre = at::Tensor();
      }
      return variable_list(12);
    }

    const auto s = ctx->get_saved_variables();
    const auto& edges_c = s[0];
    const auto& cutoff  = s[1];
    const auto& reverse = s[2];
    const auto& valid   = s[3];
    const auto& ln_w    = s[4];
    const auto& ln_b    = s[5];
    const auto& w1      = s[6];
    const auto& b1      = s[7];
    const auto& w2      = s[8];
    const auto& mean    = s[9];
    const auto& rstd    = s[10];
    const auto& normed  = s[11];
    const auto& pre     = s[12];

    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    at::Tensor dy_c = has_dy ? prep_aligned16(dy) : at::Tensor();

    const bool need_edges = ctx->needs_input_grad(0);
    const bool need_base  = ctx->needs_input_grad(1);
    const bool need_ln_w  = !in_b1 && ctx->needs_input_grad(5);
    const bool need_ln_b  = !in_b1 && ctx->needs_input_grad(6);
    const bool need_w1    = !in_b1 && ctx->needs_input_grad(7);
    const bool need_b1    = !in_b1 && ctx->needs_input_grad(8);
    const bool need_w2    = !in_b1 && ctx->needs_input_grad(9);
    const bool need_b2    = !in_b1 && ctx->needs_input_grad(10);

    if (in_b1) {
      auto outs = CReverseFusionTier1B1Node::apply(
          dy_c, edges_c, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2, mean, rstd, normed, slot_h);
      variable_list res(12);
      if (need_edges) res[0] = outs[0];
      if (need_base)  res[1] = outs[1];
      return res;
    }

    slot.final_done = true;
    slot.pre = at::Tensor();
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    e113_fused_tf32::record_current_stream_safe(pre);
    const bool slot_b2_used_ds = slot.b2_used_ds;
    slot.b2_used_ds = false;
    for (const auto& t : {slot.b2_edges, slot.d_ln_w_b2, slot.d2_pre}) {
      e113_fused_tf32::record_current_stream_safe(t);
    }
    at::Tensor b2_edges = slot.b2_edges;   slot.b2_edges = at::Tensor();
    at::Tensor d_ln_w_b2 = slot.d_ln_w_b2; slot.d_ln_w_b2 = at::Tensor();
    at::Tensor dw1_b2 = slot.dw1_b2;       slot.dw1_b2 = at::Tensor();
    at::Tensor dw2_b2 = slot.dw2_b2;       slot.dw2_b2 = at::Tensor();
    at::Tensor d2_pre = slot.d2_pre;       slot.d2_pre = at::Tensor();

    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);
    bool used_ds = slot_b2_used_ds;
    at::Tensor dw2, db2, dp_total, db1, dw1;
    if (has_dy) {
      c10::optional<at::Tensor> d2_opt = d2_pre.defined() ? c10::optional<at::Tensor>(d2_pre) : c10::nullopt;
      const bool run_dx1 = need_edges || need_ln_w || need_ln_b || need_w1 || need_b1;
      const bool plan_rev_ds = need_w2 || need_b2 || (need_w1 && run_dx1);
      at::Tensor hid_ephem;
      if (run_dx1) {
        auto [dp, hid_t, db1_t] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
            dy_c, w2, pre, d2_opt, c10::nullopt, 0,
            /*write_dhidden=*/false, need_b1,
            /*write_hidden_act=*/need_w2);
        dp_total = dp;
        hid_ephem = hid_t;
        db1 = db1_t;
      }
      if (need_w2 || need_b2 || (need_w1 && dp_total.defined())) {
        C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
        e113_fused_tf32::record_stream_safe(dy_c, ds.node_stream);
        if (need_w2) {
          e113_fused_tf32::record_stream_safe(dw2_b2, ds.node_stream);
          if (run_dx1) {
            e113_fused_tf32::record_stream_safe(hid_ephem, ds.node_stream);
            dw2 = e113_lt::lt_linear_bwd_dw_accum(dy_c, hid_ephem, dw2_b2);
          } else {
            e113_fused_tf32::record_stream_safe(pre, ds.node_stream);
            dw2 = e113_lt::lt_silu_bwd_dw(dy_c, pre, dw2_b2);
          }
        }
        if (need_b2) db2 = c_col_sum_fp32(dy_c);
        if (need_w1 && dp_total.defined()) {
          e113_fused_tf32::record_stream_safe(dp_total, ds.node_stream);
          e113_fused_tf32::record_stream_safe(normed, ds.node_stream);
          e113_fused_tf32::record_stream_safe(dw1_b2, ds.node_stream);
          dw1 = e113_lt::lt_linear_bwd_dw_accum(dp_total, normed, dw1_b2);
        }
        used_ds = true;
      }
      if (need_w1 && !dp_total.defined()) {
        dw1 = dw1_b2.defined() ? dw1_b2 : at::zeros_like(w1);
      }
    } else {
      if (need_w2) dw2 = dw2_b2.defined() ? dw2_b2 : at::zeros_like(w2);
      if (need_b2) db2 = at::zeros({256}, edges_c.options());
      if (d2_pre.defined()) {
        dp_total = d2_pre;
        if (need_b1) db1 = c_col_sum_fp32(dp_total);
      } else if (need_b1) {
        db1 = at::zeros({512}, edges_c.options());
      }
      if (need_w1) {
        if (dp_total.defined()) {
          C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
          e113_fused_tf32::record_stream_safe(dp_total, ds.node_stream);
          e113_fused_tf32::record_stream_safe(normed, ds.node_stream);
          e113_fused_tf32::record_stream_safe(dw1_b2, ds.node_stream);
          dw1 = e113_lt::lt_linear_bwd_dw_accum(dp_total, normed, dw1_b2);
          used_ds = true;
        } else {
          dw1 = dw1_b2.defined() ? dw1_b2 : at::zeros_like(w1);
        }
      }
    }

    const bool has_w_b2 = need_ln_w && d_ln_w_b2.defined();
    at::Tensor d_ln_w = need_ln_w ? (has_w_b2 ? d_ln_w_b2 : at::empty({512}, edges_c.options())) : at::Tensor();
    at::Tensor d_ln_b = need_ln_b ? at::empty({512}, edges_c.options()) : at::Tensor();
    const bool has_b2_edges = need_edges && b2_edges.defined();
    at::Tensor d_edges;

    if (dp_total.defined() && (need_edges || need_ln_w || need_ln_b)) {
      auto dnorm_total = e113_lt::lt_linear_bwd_dx(dp_total, w1);
      dp_total = at::Tensor();
      if (need_edges) {
        d_edges = has_b2_edges ? b2_edges : at::empty({rows, 256}, edges_c.options());
      }
      if (rows > 0) {
        const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 3) / 4)));
        const bool want_wb = need_ln_w || need_ln_b;
        auto& scratch = e113_fused_tf32::get_stream_scratch(dev, stream);
        float4* partials4 = want_wb
            ? reinterpret_cast<float4*>(scratch.partials.data_ptr<float>())
            : nullptr;
        const float4* dy_res_p = has_dy ? reinterpret_cast<const float4*>(dy_c.const_data_ptr<float>()) : nullptr;
        float4* de_p = need_edges ? reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()) : nullptr;
        float4* dw_p = need_ln_w ? reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()) : nullptr;
        float4* db_p = need_ln_b ? reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()) : nullptr;
        if (!want_wb) {
          if (has_b2_edges) {
            c_rev_ln_b1_paired_kernel<false, true, false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm_total.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()), dy_res_p,
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                de_p, nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
          } else {
            c_rev_ln_b1_paired_kernel<false, false, false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm_total.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()), dy_res_p,
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                de_p, nullptr, nullptr, nullptr, nullptr, static_cast<int>(rows));
          }
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
          if (has_b2_edges) {
            c_rev_ln_b1_paired_kernel<true, true, false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm_total.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()), dy_res_p,
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                de_p, partials4, dw_p, db_p, nullptr, static_cast<int>(rows));
          } else {
            c_rev_ln_b1_paired_kernel<true, false, false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
                reinterpret_cast<const float4*>(dnorm_total.const_data_ptr<float>()),
                reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()), dy_res_p,
                cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
                reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
                mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
                de_p, partials4, dw_p, db_p, nullptr, static_cast<int>(rows));
          }
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          if (need_ln_w) {
            e113_fused_tf32::launch_reduce_partials_fp64(
                partials4, blocks, 256, 0, 128, dw_p, has_w_b2, stream);
          }
          if (need_ln_b) {
            e113_fused_tf32::launch_reduce_partials_fp64(
                partials4, blocks, 256, 128, 128, db_p, false, stream);
          }
        }
      } else {
        if (need_ln_w && !has_w_b2) d_ln_w.zero_();
        if (need_ln_b) d_ln_b.zero_();
      }
    } else {
      if (need_ln_w && !has_w_b2) d_ln_w.zero_();
      if (need_ln_b) d_ln_b.zero_();
      if (need_edges) {
        if (has_dy) {
          d_edges = c_reverse_transpose_w256(c10::nullopt, dy_c, cutoff, reverse, valid);
          if (has_b2_edges) d_edges.add_(b2_edges);
        } else if (has_b2_edges) {
          d_edges = b2_edges;
        }
      }
    }
    if (used_ds) {
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_stream_safe(dw2, main_stream);
      e113_fused_tf32::record_stream_safe(db2, main_stream);
      e113_fused_tf32::record_stream_safe(dw1, main_stream);
    }

    return {
        d_edges,
        (need_base && has_dy) ? dy_c : at::Tensor(),
        at::Tensor(), at::Tensor(), at::Tensor(),
        d_ln_w, d_ln_b, dw1, db1, dw2, db2, at::Tensor()};
  }
};

at::Tensor c_reverse_fusion_tier1_autograd(
    const at::Tensor& edges,
    const at::Tensor& baseline,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    const at::Tensor& ln_w,
    const at::Tensor& ln_b,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    double eps) {
  return CReverseFusionTier1FwdNode::apply(
      edges, baseline, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2, b2, eps);
}

// -----------------------------------------------------------------------------
// 3. Unified Single-Node Pure-TF32 CLocalAttentionTier1 (1 Node/Layer!)
// -----------------------------------------------------------------------------
struct CLocalAttentionTier1Slot {
  at::Tensor dw_con_b2;
  at::Tensor dw_rms_b2;
  at::Tensor dw_qkv_b2;
  at::Tensor dw_out_b2;
  at::Tensor dw_exp_b2;
  at::Tensor b2_nodes256;
  at::Tensor b2_edges;
  at::Tensor d2_qkv;
  bool final_done = false;
  bool b2_used_ds = false;
};

inline at::Tensor make_c_local_attn_tier1_slot_handle() {
  auto* sp = new std::shared_ptr<CLocalAttentionTier1Slot>(std::make_shared<CLocalAttentionTier1Slot>());
  return at::from_blob(
      sp,
      {static_cast<int64_t>(sizeof(std::shared_ptr<CLocalAttentionTier1Slot>))},
      [](void* p) { delete static_cast<std::shared_ptr<CLocalAttentionTier1Slot>*>(p); },
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
}

inline CLocalAttentionTier1Slot& get_c_local_attn_tier1_slot(const at::Tensor& handle) {
  return **static_cast<std::shared_ptr<CLocalAttentionTier1Slot>*>(handle.data_ptr());
}

class CLocalAttentionTier1B1Node : public torch::autograd::Function<CLocalAttentionTier1B1Node> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& d_nn_c,       // 0
      const at::Tensor& d_en_c,       // 1
      const at::Tensor& nodes_c,      // 2
      const at::Tensor& edges_c,      // 3
      const at::Tensor& log_cutoff,   // 4
      const at::Tensor& w_con,        // 5
      const at::Tensor& b_con,        // 6
      const at::Tensor& w_rms,        // 7
      const at::Tensor& w_qkv,        // 8
      const at::Tensor& b_qkv,        // 9
      const at::Tensor& w_out,        // 10
      const at::Tensor& w_exp,        // 11
      const at::Tensor& nodes_256,    // 12 (detached)
      const at::Tensor& inv_rms,      // 13 (detached)
      const at::Tensor& qkv,          // 14 (detached)
      const at::Tensor& stats,        // 15 (detached)
      const at::Tensor& row_ptr,      // 16
      const at::Tensor& csr_edges,    // 17
      const at::Tensor& center_order, // 18
      int64_t n_nodes,                // 19
      int64_t n_edges,                // 20
      int64_t n_gt128,                // 21
      int64_t n_gt64,                 // 22
      int64_t n_gt32,                 // 23
      int64_t max_len,                // 24
      bool has_dnn,                   // 25
      bool has_den,                   // 26
      const at::Tensor& slot_h) {     // 27
    (void)b_con;
    (void)b_qkv;
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(nodes_c.device());

    auto d_nd = has_dnn
        ? e113_lt::lt_linear_bwd_dx(d_nn_c, w_exp)
        : at::zeros({n_nodes, 256}, w_exp.options());
    auto [d_context, d_out_b1, unused_dbo] = e113_fused_tf32::attn_out_join_dx_bwd(
        d_nd, d_en_c, w_out,
        /*write_dout_ephem=*/false, /*need_db_out=*/false, /*persist_dout=*/true);
    (void)unused_dbo;
    d_nd = at::Tensor();

    auto [dqkv_b1, d_lc_b1, unused_dbq] = c_attn_b1_stats(
        d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
    (void)unused_dbq;

    auto dx_norm_b1 = at::empty({nodes_256.size(0) + n_edges, 256}, edges_c.options());
    auto [d_nodes256_b1, d_edges_b1, unused_dwrms] = e113_fused_tf32::attn_qkv_dx_rms_split_w256_bwd(
        dqkv_b1, w_qkv, c10::nullopt, c10::nullopt,
        nodes_256, edges_c, inv_rms, w_rms, has_den ? d_en_c : at::Tensor(),
        /*need_edges=*/true, /*need_dw_norm=*/false, /*need_nodes=*/true,
        c10::nullopt, c10::nullopt, c10::nullopt, &dx_norm_b1);
    (void)unused_dwrms;

    auto d_nodes_b1 = e113_lt::lt_linear_bwd_dx(
        d_nodes256_b1, w_con, has_dnn ? c10::optional<at::Tensor>(d_nn_c) : c10::nullopt);

    ctx->save_for_backward({
        d_nn_c, d_out_b1, d_context, dqkv_b1, dx_norm_b1, d_nodes256_b1,
        nodes_c, edges_c, log_cutoff, w_con, w_rms, w_qkv, w_out, w_exp,
        nodes_256, inv_rms, qkv, stats, row_ptr, csr_edges, center_order});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["has_dnn"] = has_dnn;
    ctx->saved_data["has_den"] = has_den;
    ctx->saved_data["slot"] = slot_h;
    return {d_nodes_b1, d_edges_b1, d_lc_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& u_nodes = grads[0];
    const auto& u_edges = grads[1];
    const auto& u_lc    = grads[2];
    if (!u_nodes.defined() && !u_edges.defined() && !u_lc.defined()) {
      return variable_list(28);
    }

    const auto s = ctx->get_saved_variables();
    const auto& d_nn_c        = s[0];
    const auto& d_out_b1      = s[1];
    const auto& d_context     = s[2];
    const auto& dqkv_b1       = s[3];
    const auto& dx_norm_b1    = s[4];
    const auto& d_nodes256_b1 = s[5];
    const auto& nodes_c       = s[6];
    const auto& edges_c       = s[7];
    const auto& log_cutoff    = s[8];
    const auto& w_con         = s[9];
    const auto& w_rms         = s[10];
    const auto& w_qkv         = s[11];
    const auto& w_out         = s[12];
    const auto& w_exp         = s[13];
    const auto& nodes_256     = s[14];
    const auto& inv_rms       = s[15];
    const auto& qkv           = s[16];
    const auto& stats         = s[17];
    const auto& row_ptr       = s[18];
    const auto& csr_edges     = s[19];
    const auto& center_order  = s[20];

    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64  = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32  = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();
    const bool has_dnn    = ctx->saved_data["has_dnn"].toBool();
    const bool has_den    = ctx->saved_data["has_den"].toBool();
    auto& slot = get_c_local_attn_tier1_slot(ctx->saved_data["slot"].toTensor());

    const c10::cuda::CUDAGuard guard(nodes_c.device());
    const bool need_dnn   = has_dnn && ctx->needs_input_grad(0);
    const bool need_den   = has_den && ctx->needs_input_grad(1);
    const bool need_nodes = ctx->needs_input_grad(2);
    const bool need_edges = ctx->needs_input_grad(3);
    const bool need_lc    = ctx->needs_input_grad(4);
    const bool need_wcon  = ctx->needs_input_grad(5);
    const bool need_bcon  = ctx->needs_input_grad(6);
    const bool need_wrms  = ctx->needs_input_grad(7);
    const bool need_wqkv  = ctx->needs_input_grad(8);
    const bool need_bqkv  = ctx->needs_input_grad(9);
    const bool need_wout  = ctx->needs_input_grad(10);
    const bool need_wexp  = ctx->needs_input_grad(11);

    const bool has_un = u_nodes.defined();
    const bool has_ue = u_edges.defined();
    auto u_nodes_c = has_un ? prep_aligned16(u_nodes) : at::Tensor();
    auto u_edges_c = has_ue ? prep_aligned16(u_edges) : at::zeros({n_edges, 256}, edges_c.options());
    c10::optional<at::Tensor> u_lc_opt = u_lc.defined()
        ? c10::optional<at::Tensor>(u_lc.contiguous())
        : c10::nullopt;

    const int dev = nodes_c.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);
    bool used_ds = false;

    auto u_dnodes256 = has_un
        ? e113_lt::lt_linear_fwd(u_nodes_c, w_con)
        : at::zeros({n_nodes, 256}, nodes_c.options());
    at::Tensor dw_con_b2;
    if (need_wcon && has_un) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      e113_fused_tf32::record_stream_safe(d_nodes256_b1, ds.node_stream);
      e113_fused_tf32::record_stream_safe(u_nodes_c, ds.node_stream);
      dw_con_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_nodes256_b1, u_nodes_c, true, false, c_col_sum_fp32));
      used_ds = true;
    }

    const bool want_rms_x = need_nodes || need_edges || need_wcon || need_bcon;
    auto [u_dxnorm, b2_nodes256, b2_edges, dw_rms_b2] = c_rms_split_b2(
        u_dnodes256, u_edges_c, dx_norm_b1, nodes_256, edges_c, w_rms, inv_rms,
        /*needs_u=*/true, /*needs_x=*/want_rms_x, /*needs_w=*/need_wrms);
    u_dnodes256 = at::Tensor();

    at::Tensor dw_qkv_b2;
    if (need_wqkv) {
      C10_CUDA_CHECK(cudaEventRecord(ds.ev_a, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_a, 0));
      e113_fused_tf32::record_stream_safe(dqkv_b1, ds.node_stream);
      e113_fused_tf32::record_stream_safe(u_dxnorm, ds.node_stream);
      dw_qkv_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dqkv_b1, u_dxnorm, true, false, c_col_sum_fp32));
      used_ds = true;
    }
    auto u_dqkv = e113_lt::lt_linear_fwd(u_dxnorm, w_qkv);
    u_dxnorm = at::Tensor();

    auto [d2_qkv, grad_lc_b2, u_dcontext, unused_dbq] = c_attn_b2_stats(
        qkv, d_context, log_cutoff, stats, u_dqkv, u_lc_opt,
        row_ptr, csr_edges, center_order,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len,
        false);
    (void)unused_dbq;
    at::Tensor db_qkv_b2 = (slot.final_done && need_bqkv) ? c_col_sum_fp32(d2_qkv) : at::Tensor();
    u_dqkv = at::Tensor();

    at::Tensor dw_out_b2;
    if (need_wout) {
      C10_CUDA_CHECK(cudaEventRecord(ds.ev_b, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_b, 0));
      e113_fused_tf32::record_stream_safe(d_out_b1, ds.node_stream);
      e113_fused_tf32::record_stream_safe(u_dcontext, ds.node_stream);
      dw_out_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out_b1, u_dcontext, true, false, c_col_sum_fp32));
      used_ds = true;
    }

    at::Tensor u_dnn, u_den, dw_exp_b2;
    const bool want_und = has_dnn && (need_dnn || need_wexp);
    if (want_und || need_den) {
      auto [u_dnd, u_den_out] = e113_fused_tf32::attn_out_split_edge_res_fwd_opt(
          u_dcontext, w_out, c10::nullopt,
          (need_den && has_ue) ? c10::optional<at::Tensor>(u_edges_c) : c10::nullopt,
          n_nodes, want_und, need_den);
      u_dcontext = at::Tensor();
      if (need_den) u_den = u_den_out;
      if (want_und) {
        if (need_wexp) {
          C10_CUDA_CHECK(cudaEventRecord(ds.ev_c, main_stream.stream()));
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_c, 0));
          e113_fused_tf32::record_stream_safe(d_nn_c, ds.node_stream);
          e113_fused_tf32::record_stream_safe(u_dnd, ds.node_stream);
          dw_exp_b2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_nn_c, u_dnd, true, false, c_col_sum_fp32));
          used_ds = true;
        }
        if (need_dnn) {
          u_dnn = e113_lt::lt_linear_fwd(
              u_dnd, w_exp, c10::nullopt,
              has_un ? c10::optional<at::Tensor>(u_nodes_c) : c10::nullopt);
        }
      }
    } else {
      u_dcontext = at::Tensor();
    }
    variable_list out(28);
    out[0] = u_dnn;
    out[1] = u_den;
    if (need_lc) out[4] = grad_lc_b2;

    if (!slot.final_done) {
      if (need_wcon && dw_con_b2.defined()) slot.dw_con_b2 = dw_con_b2.detach();
      if (need_wrms && dw_rms_b2.defined()) slot.dw_rms_b2 = dw_rms_b2.detach();
      if (need_wqkv && dw_qkv_b2.defined()) slot.dw_qkv_b2 = dw_qkv_b2.detach();
      if (need_wout && dw_out_b2.defined()) slot.dw_out_b2 = dw_out_b2.detach();
      if (need_wexp && dw_exp_b2.defined()) slot.dw_exp_b2 = dw_exp_b2.detach();
      if (want_rms_x && b2_nodes256.defined()) slot.b2_nodes256 = b2_nodes256.detach();
      if (want_rms_x && b2_edges.defined())    slot.b2_edges = b2_edges.detach();
      slot.d2_qkv = d2_qkv.detach();
      slot.b2_used_ds = used_ds;
    } else {
      if (used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        e113_fused_tf32::record_stream_safe(dw_con_b2, main_stream);
        e113_fused_tf32::record_stream_safe(dw_qkv_b2, main_stream);
        e113_fused_tf32::record_stream_safe(dw_out_b2, main_stream);
        e113_fused_tf32::record_stream_safe(dw_exp_b2, main_stream);
      }
      at::Tensor dw_qkv_tot;
      if (need_wqkv) {
        dw_qkv_tot = e113_lt::lt_rms_join_bwd_dw(
            d2_qkv, nodes_256, edges_c, inv_rms, w_rms, -1, dw_qkv_b2);
      }
      at::Tensor grad_nodes_tot, grad_edges_tot, dw_rms_tot, db_con_b2;
      if (want_rms_x || need_wrms) {
        auto [gn256, ge_tot, dw_rms_tot_t] = e113_fused_tf32::attn_qkv_dx_rms_split_w256_bwd(
            d2_qkv, w_qkv, c10::nullopt, c10::nullopt,
            nodes_256, edges_c, inv_rms, w_rms, at::Tensor(),
            need_edges, need_wrms, (need_nodes || need_wcon || need_bcon),
            want_rms_x ? c10::optional<at::Tensor>(b2_nodes256) : c10::nullopt,
            want_rms_x ? c10::optional<at::Tensor>(b2_edges) : c10::nullopt,
            need_wrms ? c10::optional<at::Tensor>(dw_rms_b2) : c10::nullopt);
        if (need_edges) grad_edges_tot = ge_tot;
        if (need_wrms)  dw_rms_tot = dw_rms_tot_t;
        if (need_bcon)  db_con_b2 = c_col_sum_fp32(gn256);
        if (need_wcon)  dw_con_b2 = e113_lt::lt_linear_bwd_dw_accum(gn256, nodes_c, dw_con_b2);
        if (need_nodes) grad_nodes_tot = e113_lt::lt_linear_bwd_dx(gn256, w_con);
      }
      out[2]  = grad_nodes_tot;
      out[3]  = grad_edges_tot;
      out[5]  = dw_con_b2;
      out[6]  = db_con_b2;
      out[7]  = dw_rms_tot;
      out[8]  = dw_qkv_tot;
      out[9]  = db_qkv_b2;
      out[10] = dw_out_b2;
      out[11] = dw_exp_b2;
    }
    return out;
  }
};

class CLocalAttentionTier1FwdNode : public torch::autograd::Function<CLocalAttentionTier1FwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes,        // 0
      const at::Tensor& edges,        // 1
      const at::Tensor& log_cutoff,   // 2
      const at::Tensor& w_con,        // 3
      const at::Tensor& b_con,        // 4
      const at::Tensor& w_rms,        // 5
      const at::Tensor& w_qkv,        // 6
      const at::Tensor& b_qkv,        // 7
      const at::Tensor& w_out,        // 8
      const at::Tensor& b_out,        // 9
      const at::Tensor& w_exp,        // 10
      const at::Tensor& b_exp,        // 11
      const at::Tensor& row_ptr,      // 12
      const at::Tensor& csr_edges,    // 13
      const at::Tensor& center_order, // 14
      int64_t n_nodes,                // 15
      int64_t n_edges,                // 16
      int64_t n_gt128,                // 17
      int64_t n_gt64,                 // 18
      int64_t n_gt32,                 // 19
      int64_t max_len,                // 20
      int64_t max_len_gt64,           // 21
      double eps) {                   // 22
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(nodes.device());
    auto nodes_c = prep_aligned16(nodes);
    auto edges_c = prep_aligned16(edges);

    auto nodes_256 = e113_lt::lt_linear_fwd(nodes_c, w_con, b_con);
    auto inv_rms = e113_fused_tf32::rms_inv_join_w256_fwd(nodes_256, edges_c, eps);
    c10::optional<at::Tensor> b_qkv_opt = b_qkv.defined() ? c10::optional<at::Tensor>(b_qkv) : c10::nullopt;
    auto qkv = e113_fused_tf32::attn_qkv_rms_join_fwd(
        nodes_256, edges_c, inv_rms, w_rms, w_qkv, b_qkv_opt);
    auto [context, stats] = c_attn_fwd_stats(
        qkv, log_cutoff, row_ptr, csr_edges, center_order,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);
    auto [nd, edges_next] = e113_fused_tf32::attn_out_split_edge_res_fwd(
        context, w_out, b_out, edges_c, n_nodes);
    auto nodes_next = e113_lt::lt_linear_fwd(nd, w_exp, b_exp, nodes_c);

    auto slot_h = make_c_local_attn_tier1_slot_handle();
    ctx->save_for_backward({
        nodes_c, edges_c, log_cutoff, w_con, b_con, w_rms, w_qkv, b_qkv, w_out, w_exp,
        nodes_256.detach(), inv_rms.detach(), qkv.detach(), stats.detach(),
        context.detach(), nd.detach(), row_ptr, csr_edges, center_order});
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_edges"] = n_edges;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"]  = n_gt64;
    ctx->saved_data["n_gt32"]  = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    ctx->saved_data["slot"]    = slot_h;
    return {nodes_next, edges_next};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_nn = grads[0];
    const auto& d_en = grads[1];
    auto slot_h = ctx->saved_data["slot"].toTensor();
    auto& slot = get_c_local_attn_tier1_slot(slot_h);
    const bool has_dnn = d_nn.defined();
    const bool has_den = d_en.defined();
    const bool in_b1 = at::GradMode::is_enabled() &&
                       g_c_unpadded_in_force_grad_b1.load(std::memory_order_relaxed);
    if (!has_dnn && !has_den &&
        (in_b1 || (!slot.d2_qkv.defined() && !slot.b2_nodes256.defined() &&
                   !slot.b2_edges.defined() && !slot.dw_exp_b2.defined() &&
                   !slot.dw_out_b2.defined() && !slot.dw_con_b2.defined()))) {
      if (!in_b1) slot.final_done = true;
      return variable_list(23);
    }

    const auto s = ctx->get_saved_variables();
    const auto& nodes_c      = s[0];
    const auto& edges_c      = s[1];
    const auto& log_cutoff   = s[2];
    const auto& w_con        = s[3];
    const auto& b_con        = s[4];
    const auto& w_rms        = s[5];
    const auto& w_qkv        = s[6];
    const auto& b_qkv        = s[7];
    const auto& w_out        = s[8];
    const auto& w_exp        = s[9];
    const auto& nodes_256    = s[10];
    const auto& inv_rms      = s[11];
    const auto& qkv          = s[12];
    const auto& stats        = s[13];
    const auto& context      = s[14];
    const auto& nd           = s[15];
    const auto& row_ptr      = s[16];
    const auto& csr_edges    = s[17];
    const auto& center_order = s[18];

    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_edges = ctx->saved_data["n_edges"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64  = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32  = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();

    const c10::cuda::CUDAGuard guard(nodes_c.device());
    const bool need_nodes = ctx->needs_input_grad(0);
    const bool need_edges = ctx->needs_input_grad(1);
    const bool need_lc    = ctx->needs_input_grad(2);
    const bool need_wcon  = !in_b1 && ctx->needs_input_grad(3);
    const bool need_bcon  = !in_b1 && ctx->needs_input_grad(4);
    const bool need_wrms  = !in_b1 && ctx->needs_input_grad(5);
    const bool need_wqkv  = !in_b1 && ctx->needs_input_grad(6);
    const bool need_bqkv  = !in_b1 && b_qkv.defined() && ctx->needs_input_grad(7);
    const bool need_wout  = !in_b1 && ctx->needs_input_grad(8);
    const bool need_bout  = !in_b1 && ctx->needs_input_grad(9);
    const bool need_wexp  = !in_b1 && ctx->needs_input_grad(10);
    const bool need_bexp  = !in_b1 && ctx->needs_input_grad(11);

    if (in_b1) {
      auto d_nn_c = has_dnn ? prep_aligned16(d_nn) : at::zeros({n_nodes, 1024}, w_exp.options());
      auto d_en_c = has_den ? prep_aligned16(d_en) : at::zeros({n_edges, 256}, w_out.options());
      auto outs = CLocalAttentionTier1B1Node::apply(
          d_nn_c, d_en_c, nodes_c, edges_c, log_cutoff,
          w_con, b_con, w_rms, w_qkv, b_qkv, w_out, w_exp,
          nodes_256, inv_rms, qkv, stats,
          row_ptr, csr_edges, center_order,
          n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len,
          has_dnn, has_den, slot_h);
      variable_list res(23);
      if (need_nodes) res[0] = outs[0];
      if (need_edges) res[1] = outs[1];
      if (need_lc)    res[2] = outs[2];
      return res;
    }

    slot.final_done = true;
    const bool slot_b2_used_ds = slot.b2_used_ds;
    slot.b2_used_ds = false;
    for (const auto& t : {slot.dw_rms_b2, slot.b2_nodes256, slot.b2_edges, slot.d2_qkv}) {
      e113_fused_tf32::record_current_stream_safe(t);
    }
    at::Tensor dw_con_b2   = slot.dw_con_b2;   slot.dw_con_b2   = at::Tensor();
    at::Tensor dw_rms_b2   = slot.dw_rms_b2;   slot.dw_rms_b2   = at::Tensor();
    at::Tensor dw_qkv_b2   = slot.dw_qkv_b2;   slot.dw_qkv_b2   = at::Tensor();
    at::Tensor dw_out_b2   = slot.dw_out_b2;   slot.dw_out_b2   = at::Tensor();
    at::Tensor dw_exp_b2   = slot.dw_exp_b2;   slot.dw_exp_b2   = at::Tensor();
    at::Tensor b2_nodes256 = slot.b2_nodes256; slot.b2_nodes256 = at::Tensor();
    at::Tensor b2_edges    = slot.b2_edges;    slot.b2_edges    = at::Tensor();
    at::Tensor d2_qkv      = slot.d2_qkv;      slot.d2_qkv      = at::Tensor();

    at::Tensor d_nn_c = has_dnn ? prep_aligned16(d_nn) : at::Tensor();
    at::Tensor d_en_c = has_den ? prep_aligned16(d_en) : at::Tensor();

    const int dev = nodes_c.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_c_dw_stream_state(dev);
    bool used_ds = slot_b2_used_ds;

    at::Tensor dw_exp, db_exp, dw_out, db_out, dqkv_total, d_lc_fin, db_qkv;
    if (has_dnn || has_den) {
      if (has_dnn) {
        if (need_bexp || need_wexp) {
          C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
          e113_fused_tf32::record_stream_safe(d_nn_c, ds.node_stream);
          if (need_bexp) db_exp = c_col_sum_fp32(d_nn_c);
          if (need_wexp) {
            e113_fused_tf32::record_stream_safe(nd, ds.node_stream);
            e113_fused_tf32::record_stream_safe(dw_exp_b2, ds.node_stream);
            dw_exp = e113_lt::lt_linear_bwd_dw_accum(d_nn_c, nd, dw_exp_b2);
          }
          used_ds = true;
        }
      } else {
        if (need_bexp) db_exp = at::zeros({1024}, w_exp.options());
        if (need_wexp) dw_exp = dw_exp_b2.defined() ? dw_exp_b2 : at::zeros_like(w_exp);
      }
      auto d_nd = has_dnn
          ? e113_lt::lt_linear_bwd_dx(d_nn_c, w_exp)
          : at::zeros({n_nodes, 256}, w_exp.options());
      auto d_en_join = has_den ? d_en_c : at::zeros({n_edges, 256}, w_out.options());
      auto [d_context, d_out_ephem, db_out_t] = e113_fused_tf32::attn_out_join_dx_bwd(
          d_nd, d_en_join, w_out, /*write_dout_ephem=*/need_wout, /*need_db_out=*/need_bout, /*persist_dout=*/true);
      d_nd = at::Tensor();
      if (need_bout) db_out = db_out_t;
      if (need_wout) {
        C10_CUDA_CHECK(cudaEventRecord(ds.ev_a, main_stream.stream()));
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_a, 0));
        e113_fused_tf32::record_stream_safe(d_out_ephem, ds.node_stream);
        e113_fused_tf32::record_stream_safe(context, ds.node_stream);
        e113_fused_tf32::record_stream_safe(dw_out_b2, ds.node_stream);
        dw_out = e113_lt::lt_linear_bwd_dw_accum(d_out_ephem, context, dw_out_b2);
        used_ds = true;
      }
      d_out_ephem = at::Tensor();

      auto [dqkv_fin, d_lc_t, unused_dbq] = c_attn_b1_stats(
          d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
          n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, false);
      (void)unused_dbq;
      d_context = at::Tensor();
      d_lc_fin = d_lc_t;

      if (d2_qkv.defined()) {
        db_qkv = e113_fused_tf32::add_inplace_colsum_fp64_singlepass(dqkv_fin, d2_qkv, need_bqkv);
        d2_qkv = at::Tensor();
      } else if (need_bqkv) {
        db_qkv = c_col_sum_fp32(dqkv_fin);
      }
      dqkv_total = dqkv_fin;
    } else {
      if (need_bexp) db_exp = at::zeros({1024}, w_exp.options());
      if (need_wexp) dw_exp = dw_exp_b2.defined() ? dw_exp_b2 : at::zeros_like(w_exp);
      if (need_bout) db_out = at::zeros({256}, w_out.options());
      if (need_wout) dw_out = dw_out_b2.defined() ? dw_out_b2 : at::zeros_like(w_out);
      if (d2_qkv.defined()) {
        dqkv_total = d2_qkv;
        if (need_bqkv) db_qkv = c_col_sum_fp32(dqkv_total);
      } else if (need_bqkv) {
        db_qkv = at::zeros({w_qkv.size(0)}, w_qkv.options());
      }
    }

    at::Tensor dw_qkv, d_nodes_tot, d_edges_tot, dw_rms_tot, dw_con, db_con;
    if (dqkv_total.defined()) {
      if (need_wqkv) {
        C10_CUDA_CHECK(cudaEventRecord(ds.ev_b, main_stream.stream()));
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_b, 0));
        e113_fused_tf32::record_stream_safe(dqkv_total, ds.node_stream);
        e113_fused_tf32::record_stream_safe(nodes_256, ds.node_stream);
        e113_fused_tf32::record_stream_safe(edges_c, ds.node_stream);
        e113_fused_tf32::record_stream_safe(inv_rms, ds.node_stream);
        e113_fused_tf32::record_stream_safe(w_rms, ds.node_stream);
        e113_fused_tf32::record_stream_safe(dw_qkv_b2, ds.node_stream);
        dw_qkv = e113_lt::lt_rms_join_bwd_dw(
            dqkv_total, nodes_256, edges_c, inv_rms, w_rms, -1, dw_qkv_b2);
        used_ds = true;
      }
      const bool want_dn256 = need_nodes || need_wcon || need_bcon;
      if (want_dn256 || need_edges || need_wrms) {
        auto [dn256_tot, de_tot, dwr_tot] = e113_fused_tf32::attn_qkv_dx_rms_split_w256_bwd(
            dqkv_total, w_qkv, c10::nullopt, c10::nullopt,
            nodes_256, edges_c, inv_rms, w_rms, has_den ? d_en_c : at::Tensor(),
            need_edges, need_wrms, want_dn256,
            b2_nodes256.defined() ? c10::optional<at::Tensor>(b2_nodes256) : c10::nullopt,
            b2_edges.defined() ? c10::optional<at::Tensor>(b2_edges) : c10::nullopt,
            dw_rms_b2.defined() ? c10::optional<at::Tensor>(dw_rms_b2) : c10::nullopt);
        dqkv_total = at::Tensor();
        if (need_edges) d_edges_tot = de_tot;
        if (need_wrms)  dw_rms_tot  = dwr_tot;
        if (need_wcon || need_bcon) {
          C10_CUDA_CHECK(cudaEventRecord(ds.ev_c, main_stream.stream()));
          at::cuda::CUDAStreamGuard g(ds.node_stream);
          C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_c, 0));
          e113_fused_tf32::record_stream_safe(dn256_tot, ds.node_stream);
          if (need_bcon) {
            db_con = c_col_sum_fp32(dn256_tot);
          }
          if (need_wcon) {
            e113_fused_tf32::record_stream_safe(nodes_c, ds.node_stream);
            e113_fused_tf32::record_stream_safe(dw_con_b2, ds.node_stream);
            dw_con = e113_lt::lt_linear_bwd_dw_accum(dn256_tot, nodes_c, dw_con_b2);
          }
          used_ds = true;
        }
        if (need_nodes) {
          d_nodes_tot = e113_lt::lt_linear_bwd_dx(
              dn256_tot, w_con, has_dnn ? c10::optional<at::Tensor>(d_nn_c) : c10::nullopt);
        }
      } else if (need_wcon) {
        dw_con = dw_con_b2.defined() ? dw_con_b2 : at::zeros_like(w_con);
      }
    } else {
      if (used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      }
      if (need_wqkv) dw_qkv = dw_qkv_b2.defined() ? dw_qkv_b2 : at::zeros_like(w_qkv);
      if (need_wrms) dw_rms_tot = dw_rms_b2.defined() ? dw_rms_b2 : at::zeros_like(w_rms);
      if (need_edges) d_edges_tot = b2_edges;
      if (b2_nodes256.defined()) {
        if (need_bcon)  db_con = c_col_sum_fp32(b2_nodes256);
        if (need_wcon)  dw_con = e113_lt::lt_linear_bwd_dw_accum(b2_nodes256, nodes_c, dw_con_b2);
        if (need_nodes) d_nodes_tot = e113_lt::lt_linear_bwd_dx(b2_nodes256, w_con);
      } else {
        if (need_bcon) db_con = at::zeros({256}, w_con.options());
        if (need_wcon) dw_con = dw_con_b2.defined() ? dw_con_b2 : at::zeros_like(w_con);
      }
    }
    if (used_ds) {
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_stream_safe(db_exp, main_stream);
      e113_fused_tf32::record_stream_safe(dw_exp, main_stream);
      e113_fused_tf32::record_stream_safe(dw_out, main_stream);
      e113_fused_tf32::record_stream_safe(dw_qkv, main_stream);
      e113_fused_tf32::record_stream_safe(db_con, main_stream);
      e113_fused_tf32::record_stream_safe(dw_con, main_stream);
    }

    variable_list out(23);
    out[0]  = d_nodes_tot;
    out[1]  = d_edges_tot;
    if (need_lc) out[2] = d_lc_fin;
    out[3]  = dw_con;
    out[4]  = db_con;
    out[5]  = dw_rms_tot;
    out[6]  = dw_qkv;
    out[7]  = db_qkv;
    out[8]  = dw_out;
    out[9]  = db_out;
    out[10] = dw_exp;
    out[11] = db_exp;
    return out;
  }
};

std::tuple<at::Tensor, at::Tensor> c_local_attention_tier1_autograd(
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const at::Tensor& log_cutoff,
    const at::Tensor& w_con,
    const at::Tensor& b_con,
    const at::Tensor& w_rms,
    const at::Tensor& w_qkv,
    const c10::optional<at::Tensor>& b_qkv_opt,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& w_exp,
    const at::Tensor& b_exp,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t max_len_gt64,
    double eps) {
  at::Tensor b_qkv = (b_qkv_opt.has_value() && b_qkv_opt->defined()) ? *b_qkv_opt : at::Tensor();
  auto outs = CLocalAttentionTier1FwdNode::apply(
      nodes, edges, log_cutoff, w_con, b_con, w_rms, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
      row_ptr, csr_edges, center_order,
      n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64, eps);
  return {outs[0], outs[1]};
}

}  // namespace

TORCH_LIBRARY(e113_unpadded_c, m) {
  m.def("set_megakernel2_mode(int mode) -> ()");
  m.def("get_megakernel2_mode() -> int");
  m.def("bump_weight_cache_epoch() -> ()");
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
  m.def("c_reverse_prep_ln_mk2_autograd(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor ln_w, Tensor ln_b, float eps) -> (Tensor, Tensor)");
  m.def("c_reverse_mlp_residual_mk2_autograd(Tensor x, Tensor w1, Tensor b1, Tensor w2, Tensor b2, Tensor residual) -> Tensor");
  m.def("c_reverse_fusion_full_mk2_autograd(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor ln_w, Tensor ln_b, Tensor w1, Tensor b1, Tensor w2, Tensor b2, float eps) -> Tensor");
  m.def("c_ffn_branch_mk2_autograd(Tensor x, Tensor w_norm, Tensor w_in, Tensor b_in, Tensor w_out, Tensor b_out, float eps) -> Tensor");
  m.def("c_ffn_fused_tier1_autograd(Tensor normed_token, Tensor x_raw, Tensor inv_rms, Tensor gamma_raw, Tensor w_in, Tensor b_in, Tensor w_out, Tensor b_out, Tensor x_link) -> Tensor");
  m.def("c_ffn_tier1_full_autograd(Tensor x, Tensor norm_weight, Tensor w_in, Tensor b_in, Tensor w_out, Tensor b_out, float eps) -> Tensor");
  m.def("c_rms_inv_join_autograd(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("c_qkv_rms_join_tier1_autograd(Tensor normed_token, Tensor nodes_raw, Tensor edges_raw, Tensor inv_rms, Tensor gamma_raw, Tensor w_qkv, Tensor? b_qkv) -> Tensor");
  m.def("c_qkv_rms_join_full_tier1_autograd(Tensor nodes_256, Tensor edges, Tensor norm_weight, Tensor w_qkv, Tensor? b_qkv, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("c_attn_full_tier1_autograd(Tensor qkv, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int max_len_gt64, Tensor slot_handle) -> Tensor");
  m.def("c_qkv_1q_rms_join_tier1_autograd(Tensor normed_token, Tensor nodes_raw, Tensor edges_raw, Tensor inv_rms, Tensor gamma_raw, Tensor w_qkv, Tensor? b_qkv) -> (Tensor, Tensor)");
  m.def("c_reverse_mlp_residual_tier1_autograd(Tensor x, Tensor w1, Tensor b1, Tensor w2, Tensor b2, Tensor residual) -> Tensor");
  m.def("c_split15_tier1_autograd(Tensor p_init_all) -> Tensor[]");
  m.def("c_geo_block_tier1_autograd(Tensor p_slice, Tensor messages, Tensor w_msg, Tensor w_sec, Tensor b_sec, Tensor group_handle, int block_idx) -> Tensor");
  m.def("c_geo_block_full_mk2_autograd(Tensor p_slice, Tensor messages, Tensor p_init_detached, Tensor w_msg, Tensor w_sec, Tensor b_sec, int block_idx) -> Tensor");
  m.def("c_local_attention_full_mk2_autograd(Tensor nodes, Tensor edges, Tensor log_cutoff, Tensor w_con, Tensor b_con, Tensor w_rms, Tensor w_qkv, Tensor b_qkv, Tensor w_out, Tensor b_out, Tensor w_exp, Tensor b_exp, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int max_len_gt64, float eps) -> (Tensor, Tensor)");
  m.def("c_pointwise_ffn_dual_stream_tier1_autograd(Tensor nodes, Tensor edges, Tensor nw_norm, Tensor nw_in, Tensor nb_in, Tensor nw_out, Tensor nb_out, Tensor ew_norm, Tensor ew_in, Tensor eb_in, Tensor ew_out, Tensor eb_out, float node_eps, float edge_eps) -> (Tensor, Tensor)");
  m.def("c_reverse_fusion_tier1_autograd(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor ln_w, Tensor ln_b, Tensor w1, Tensor b1, Tensor w2, Tensor b2, float eps) -> Tensor");
  m.def("c_local_attention_tier1_autograd(Tensor nodes, Tensor edges, Tensor log_cutoff, Tensor w_con, Tensor b_con, Tensor w_rms, Tensor w_qkv, Tensor? b_qkv, Tensor w_out, Tensor b_out, Tensor w_exp, Tensor b_exp, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int max_len_gt64, float eps) -> (Tensor, Tensor)");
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
  m.impl("set_megakernel2_mode", TORCH_FN(set_megakernel2_mode));
  m.impl("get_megakernel2_mode", TORCH_FN(get_megakernel2_mode));
  m.impl("bump_weight_cache_epoch", TORCH_FN(bump_weight_cache_epoch));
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
  m.impl("c_reverse_prep_ln_mk2_autograd", TORCH_FN(c_reverse_prep_ln_mk2_autograd));
  m.impl("c_reverse_mlp_residual_mk2_autograd", TORCH_FN(c_reverse_mlp_residual_mk2_autograd));
  m.impl("c_reverse_fusion_full_mk2_autograd", TORCH_FN(c_reverse_fusion_full_mk2_autograd));
  m.impl("c_ffn_branch_mk2_autograd", TORCH_FN(c_ffn_branch_mk2_autograd));
  m.impl("c_ffn_fused_tier1_autograd", TORCH_FN(c_ffn_fused_tier1_autograd));
  m.impl("c_ffn_tier1_full_autograd", TORCH_FN(c_ffn_tier1_full_autograd));
  m.impl("c_rms_inv_join_autograd", TORCH_FN(c_rms_inv_join_autograd));
  m.impl("c_qkv_rms_join_tier1_autograd", TORCH_FN(c_qkv_rms_join_tier1_autograd));
  m.impl("c_qkv_rms_join_full_tier1_autograd", TORCH_FN(c_qkv_rms_join_full_tier1_autograd));
  m.impl("c_attn_full_tier1_autograd", TORCH_FN(c_attn_full_tier1_autograd));
  m.impl("c_qkv_1q_rms_join_tier1_autograd", TORCH_FN(c_qkv_1q_rms_join_tier1_autograd));
  m.impl("c_reverse_mlp_residual_tier1_autograd", TORCH_FN(c_reverse_mlp_residual_tier1_autograd));
  m.impl("c_split15_tier1_autograd", TORCH_FN(c_split15_tier1_autograd));
  m.impl("c_geo_block_tier1_autograd", TORCH_FN(c_geo_block_tier1_autograd));
  m.impl("c_geo_block_full_mk2_autograd", TORCH_FN(c_geo_block_full_mk2_autograd));
  m.impl("c_local_attention_full_mk2_autograd", TORCH_FN(c_local_attention_full_mk2_autograd));
  m.impl("c_pointwise_ffn_dual_stream_tier1_autograd", TORCH_FN(c_pointwise_ffn_dual_stream_tier1_autograd));
  m.impl("c_reverse_fusion_tier1_autograd", TORCH_FN(c_reverse_fusion_tier1_autograd));
  m.impl("c_local_attention_tier1_autograd", TORCH_FN(c_local_attention_tier1_autograd));
  m.impl("set_in_force_grad_b1", TORCH_FN(set_in_force_grad_b1));
}
