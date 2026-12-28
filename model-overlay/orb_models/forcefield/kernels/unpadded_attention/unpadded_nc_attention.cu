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
#include <tuple>
#include <vector>

#include "unpadded_nc_attn_tf32.cuh"

namespace {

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

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
  return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y),
                     __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_scale(float4 a, float s) {
  return make_float4(__fmul_rn(a.x, s), __fmul_rn(a.y, s),
                     __fmul_rn(a.z, s), __fmul_rn(a.w, s));
}

bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<std::uintptr_t>(t.const_data_ptr()) % 16 == 0;
}

// Megakernel #2 mode:
//   0 = none (b5c00fb baseline)
//   1 = tier1 (FP32 storage + Means 1 on-chip pointwise recomputation & fused reductions)
//   2 = tier2_bf16 (Tier 1 + Means 3 2-byte BF16 linear feature stream on SM120 BF16 Tensor Cores)
//   3 = flashffn (Tier 1 + Means 2 tiled on-chip proj [rows, 2*H] matrix recomputation)
std::atomic<int> g_nc_mk2_mode{0};

void set_megakernel2_mode(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 3, "Invalid NC megakernel2 mode: ", mode);
  g_nc_mk2_mode.store(static_cast<int>(mode), std::memory_order_relaxed);
}

int64_t get_megakernel2_mode() {
  return static_cast<int64_t>(g_nc_mk2_mode.load(std::memory_order_relaxed));
}

void bump_weight_cache_epoch() {
  if (g_nc_mk2_mode.load(std::memory_order_relaxed) == 2) {
    e113_lt::bump_fp16_weight_cache_epoch();
  }
}

inline int active_nc_mk2_mode() {
  return e113_lt::tf32_enabled() ? g_nc_mk2_mode.load(std::memory_order_relaxed) : 0;
}

// =============================================================================
// 1. Fused Unpadded RMSNorm(256) Join Forward & Split+Residual Backward
// =============================================================================
__global__ __launch_bounds__(128) void rms_join_w256_fwd_kernel(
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

  const float4* src_row = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * 64)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
  const float4 x0 = src_row[lane];
  const float4 x1 = src_row[lane + 32];

  float sq = 0.0f;
  sq = __fmaf_rn(x0.x, x0.x, sq);
  sq = __fmaf_rn(x0.y, x0.y, sq);
  sq = __fmaf_rn(x0.z, x0.z, sq);
  sq = __fmaf_rn(x0.w, x0.w, sq);
  sq = __fmaf_rn(x1.x, x1.x, sq);
  sq = __fmaf_rn(x1.y, x1.y, sq);
  sq = __fmaf_rn(x1.z, x1.z, sq);
  sq = __fmaf_rn(x1.w, x1.w, sq);
  sq = warp_reduce_sum(sq);

  const float mean_sq = __fadd_rn(__fmul_rn(sq, 1.0f / 256.0f), eps);
  const float inv = __fdiv_rn(1.0f, sqrtf(mean_sq));
  if (lane == 0) {
    inv_rms[row] = inv;
  }

  float4* dst_row = out4 + static_cast<int64_t>(row) * 64;
  dst_row[lane] = f4_mul(f4_scale(x0, inv), w0);
  dst_row[lane + 32] = f4_mul(f4_scale(x1, inv), w1);
}

template <bool HasEdgeSkip>
__global__ __launch_bounds__(256) void rms_split_w256_bwd_partials_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edge_skip4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ partials4,
    uint32_t* __restrict__ retire_cnt = nullptr,
    float4* __restrict__ dw_out4 = nullptr) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
  const float4 g4 = weight4[tx];
  float4 acc_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float inv = 0.0f;
    float dot = 0.0f;

    if (r < total_rows) {
      dy4 = grad4[static_cast<int64_t>(r) * 64 + tx];
      x4 = (r < n_nodes)
          ? nodes4[static_cast<int64_t>(r) * 64 + tx]
          : edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      inv = inv_rms[r];

      const float ux = __fmul_rn(dy4.x, x4.x);
      const float uy = __fmul_rn(dy4.y, x4.y);
      const float uz = __fmul_rn(dy4.z, x4.z);
      const float uw = __fmul_rn(dy4.w, x4.w);

      acc_dg.x = __fadd_rn(acc_dg.x, __fmul_rn(ux, inv));
      acc_dg.y = __fadd_rn(acc_dg.y, __fmul_rn(uy, inv));
      acc_dg.z = __fadd_rn(acc_dg.z, __fmul_rn(uz, inv));
      acc_dg.w = __fadd_rn(acc_dg.w, __fmul_rn(uw, inv));

      dot = __fadd_rn(__fadd_rn(__fmul_rn(ux, g4.x), __fmul_rn(uy, g4.y)),
                      __fadd_rn(__fmul_rn(uz, g4.z), __fmul_rn(uw, g4.w)));
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot = __fadd_rn(dot, __shfl_down_sync(kFullMask, dot, delta));
    }
    if ((tx & 31) == 0) {
      warp_dots[ty][tx >> 5] = dot;
    }
    __syncthreads();

    if (r < total_rows) {
      const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
      const float inv_sq = __fmul_rn(inv, inv);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), inv_sq);
      float4 out4;
      out4.x = __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(x4.x, c2));
      out4.y = __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(x4.y, c2));
      out4.z = __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(x4.z, c2));
      out4.w = __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(x4.w, c2));
      if (r < n_nodes) {
        d_nodes4[static_cast<int64_t>(r) * 64 + tx] = out4;
      } else {
        const int64_t e_off = static_cast<int64_t>(r - n_nodes) * 64 + tx;
        if constexpr (HasEdgeSkip) {
          d_edges4[e_off] = f4_add(out4, edge_skip4[e_off]);
        } else {
          d_edges4[e_off] = out4;
        }
      }
    }
    __syncthreads();
  }

  __shared__ float4 smem_dg[4][64];
  smem_dg[ty][tx] = acc_dg;
  __syncthreads();
  if (ty == 0) {
    float4 s01 = f4_add(smem_dg[0][tx], smem_dg[1][tx]);
    float4 s23 = f4_add(smem_dg[2][tx], smem_dg[3][tx]);
    const float4 s_all = f4_add(s01, s23);
    if (partials4 != nullptr) {
      partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = s_all;
      if (retire_cnt != nullptr) __threadfence();
    } else if (dw_out4 != nullptr) {
      e113_lt::f4_atomic_add(reinterpret_cast<float*>(dw_out4), tx, s_all);
    }
  }
  if (partials4 != nullptr && retire_cnt != nullptr) {
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dw_out4, retire_cnt);
  }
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
  if (wy == 0 && vcol < vec_cols) {
    out4[vcol] = acc;
  }
}

__global__ __launch_bounds__(256) void join_rows_w256_kernel(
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

__global__ __launch_bounds__(256) void bias_split_edge_residual_w256_kernel(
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

__global__ __launch_bounds__(256) void bias_residual_inplace_kernel(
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

// =============================================================================
// 2. Unpadded Varlen NC Attention Forward (W32 / W64 register-tiled + >64 stream)
// =============================================================================
template <int kTiles>
__global__ void __launch_bounds__(128, (kTiles == 1 ? 6 : (kTiles == 2 ? 3 : 2))) nc_attn_fwd_small_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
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
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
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
        if (lane == 0) {
          stats[static_cast<int64_t>(sTok[q_idx]) * 8 + h] = make_float2(rmax, rsum);
        }

        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
          const int j = tile * 32 + lane;
          sWarpP[w4 + r][j] = (j < L) ? __fdiv_rn(exps[tile], rsum) : 0.0f;
        }
      } else {
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
          sWarpP[w4 + r][tile * 32 + lane] = 0.0f;
        }
      }
    }
    __syncthreads();

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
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

__global__ void __launch_bounds__(128, 6) nc_attn_fwd_streaming_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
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

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L)
        ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1]))
        : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = w4 + r;
    const int t_q = sQTok[row];
    sQ[row][lane] = (t_q >= 0)
        ? qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]
        : 0.0f;
  }
  __syncthreads();

  float rmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) {
          sKTok[tid] = c;
          sBias[tid] = 0.0f;
        } else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sBias[tid] = log_cutoff[e];
        }
      } else {
        sKTok[tid] = -1;
        sBias[tid] = 0.0f;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0)
          ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]
          : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    if (j < L) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s0 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s0);
        s1 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s1);
        s2 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s2);
        s3 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s3);
      }
      const float bj = sBias[lane];
      const float l0 = __fadd_rn(__fdiv_rn(s0, kDivisor), bj);
      const float l1 = __fadd_rn(__fdiv_rn(s1, kDivisor), bj);
      const float l2 = __fadd_rn(__fdiv_rn(s2, kDivisor), bj);
      const float l3 = __fadd_rn(__fdiv_rn(s3, kDivisor), bj);
      if (l0 > rmax[0]) rmax[0] = l0;
      if (l1 > rmax[1]) rmax[1] = l1;
      if (l2 > rmax[2]) rmax[2] = l2;
      if (l3 > rmax[3]) rmax[3] = l3;
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    rmax[r] = warp_reduce_max(rmax[r]);
  }

  float rsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) {
          sKTok[tid] = c;
          sBias[tid] = 0.0f;
        } else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sBias[tid] = log_cutoff[e];
        }
      } else {
        sKTok[tid] = -1;
        sBias[tid] = 0.0f;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0)
          ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]
          : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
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
          const float logit = __fadd_rn(__fdiv_rn(s[r], kDivisor), bj);
          rsum[r] = __fadd_rn(rsum[r], expf(__fsub_rn(logit, rmax[r])));
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    rsum[r] = warp_reduce_sum(rsum[r]);
    if (i_base + r < L && lane == 0) {
      stats[static_cast<int64_t>(sQTok[w4 + r]) * 8 + h] = make_float2(rmax[r], rsum[r]);
    }
  }

  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) {
          sKTok[tid] = c;
          sBias[tid] = 0.0f;
        } else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sBias[tid] = log_cutoff[e];
        }
      } else {
        sKTok[tid] = -1;
        sBias[tid] = 0.0f;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0)
          ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]
          : 0.0f;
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
          const float logit = __fadd_rn(__fdiv_rn(s[r], kDivisor), bj);
          p_lane[r] = __fdiv_rn(expf(__fsub_rn(logit, rmax[r])), rsum[r]);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane] = (t_v >= 0)
          ? qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane]
          : 0.0f;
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
// 3. Unpadded Varlen NC Attention B1:
//    - Single-CTA Fused W32 (1..32, 0 global P/dS)
//    - Single-CTA Fused W64 (33..64, 0 global P/dS)
//    - Streaming General (>64, arbitrary L, 0 global P/dS)
// =============================================================================
__global__ void __launch_bounds__(128, 3) nc_attn_b1_w32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sK[32][36];
  alignas(16) __shared__ float sV[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sP[32][36];
  alignas(16) __shared__ float sDS[32][36];
  __shared__ int sTok[32];
  __shared__ float sBias[32];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sBias[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sBias[tid] = log_cutoff[e];
    }
  } else if (tid < 32) {
    sTok[tid] = -1;
    sBias[tid] = 0.0f;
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
      sQ[rr][lane] = 0.0f;
      sK[rr][lane] = 0.0f;
      sV[rr][lane] = 0.0f;
      sG[rr][lane] = 0.0f;
    }
  }
  __syncthreads();

  const bool j_ok = (lane < L);
  const float bj = sBias[lane];
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_idx = warp * 8 + r;
    if (q_idx < L) {
      float s = 0.0f, dp = 0.0f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sK[lane][d]);
        const float4 vj4 = *reinterpret_cast<const float4*>(&sV[lane][d]);
        s  = dot4_fma(*reinterpret_cast<const float4*>(&sQ[q_idx][d]), kj4, s);
        dp = dot4_fma(*reinterpret_cast<const float4*>(&sG[q_idx][d]), vj4, dp);
      }
      const float2 st = stats[static_cast<int64_t>(sTok[q_idx]) * 8 + h];
      const float logit = __fadd_rn(__fdiv_rn(s, kDivisor), bj);
      const float pv = j_ok ? __fdiv_rn(expf(__fsub_rn(logit, st.x)), st.y) : 0.0f;
      const float rdot = warp_reduce_sum(j_ok ? __fmul_rn(pv, dp) : 0.0f);
      const float ds = j_ok ? __fdiv_rn(__fmul_rn(pv, __fsub_rn(dp, rdot)), kDivisor) : 0.0f;
      sP[q_idx][lane] = pv;
      sDS[q_idx][lane] = ds;
    } else {
      sP[q_idx][lane] = 0.0f;
      sDS[q_idx][lane] = 0.0f;
    }
  }
  __syncthreads();

  // Compute dQ for all L rows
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

  // Compute dK and dV via V4 4-key x 2-dim register outer product over exact ii < L
  const int sub_j = tid >> 4;          // 0..7 -> 4 keys
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30 -> 2 dims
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

__global__ void __launch_bounds__(256, 2) nc_attn_b1_w64_fused_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    int n_nodes,
    int start_ord) {
  // 256 threads (8 warps, 2 queries/warp, 16 accumulators/thread), 31.0 KB smem -> 2 CTAs/SM (16 warps/SM), 0 spills!
  alignas(16) __shared__ float sK[64][36];
  alignas(16) __shared__ float sV[64][36];
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sP[16][64];
  alignas(16) __shared__ float sDS[16][64];
  __shared__ int sTok[64];
  __shared__ float sBias[64];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;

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
      sBias[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sBias[tid] = log_cutoff[e];
    }
  } else if (tid < 64) {
    sTok[tid] = -1;
    sBias[tid] = 0.0f;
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

    float s_t0[2] = {0.f, 0.f};
    #pragma unroll 1
    for (int d = 0; d < 32; d += 4) {
      const float4 kj4 = *reinterpret_cast<const float4*>(&sK[lane][d]);
      s_t0[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 0][d]), kj4, s_t0[0]);
      s_t0[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 1][d]), kj4, s_t0[1]);
    }
    s_t0[0] = __fadd_rn(__fdiv_rn(s_t0[0], kDivisor), sBias[lane]);
    s_t0[1] = __fadd_rn(__fdiv_rn(s_t0[1], kDivisor), sBias[lane]);

    float s_t1[2] = {-INFINITY, -INFINITY};
    if (j1_ok) {
      float a0 = 0.f, a1 = 0.f;
      #pragma unroll 1
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sK[32 + lane][d]);
        a0 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 0][d]), kj4, a0);
        a1 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w2 + 1][d]), kj4, a1);
      }
      const float bj1_loc = sBias[32 + lane];
      s_t1[0] = __fadd_rn(__fdiv_rn(a0, kDivisor), bj1_loc);
      s_t1[1] = __fadd_rn(__fdiv_rn(a1, kDivisor), bj1_loc);
    }

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      float pv0 = 0.f, pv1 = 0.f;
      if (q_idx < L) {
        const float2 st = stats[static_cast<int64_t>(sTok[q_idx]) * 8 + h];
        pv0 = __fdiv_rn(expf(__fsub_rn(s_t0[r], st.x)), st.y);
        pv1 = j1_ok ? __fdiv_rn(expf(__fsub_rn(s_t1[r], st.x)), st.y) : 0.0f;
      }
      sP[w2 + r][lane] = pv0;
      sP[w2 + r][32 + lane] = pv1;
    }

    float dp_t0[2] = {0.f, 0.f};
    #pragma unroll 1
    for (int d = 0; d < 32; d += 4) {
      const float4 vj4 = *reinterpret_cast<const float4*>(&sV[lane][d]);
      dp_t0[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 0][d]), vj4, dp_t0[0]);
      dp_t0[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 1][d]), vj4, dp_t0[1]);
    }

    float dp_t1[2] = {0.f, 0.f};
    if (j1_ok) {
      #pragma unroll 1
      for (int d = 0; d < 32; d += 4) {
        const float4 vj4 = *reinterpret_cast<const float4*>(&sV[32 + lane][d]);
        dp_t1[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 0][d]), vj4, dp_t1[0]);
        dp_t1[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w2 + 1][d]), vj4, dp_t1[1]);
      }
    }

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      const int q_idx = i_base + r;
      float ds0 = 0.f, ds1 = 0.f;
      if (q_idx < L) {
        const float pv0 = sP[w2 + r][lane];
        const float pv1 = sP[w2 + r][32 + lane];
        float lsum = __fmul_rn(pv0, dp_t0[r]);
        if (j1_ok) lsum = __fmaf_rn(pv1, dp_t1[r], lsum);
        const float rdot = warp_reduce_sum(lsum);
        ds0 = __fdiv_rn(__fmul_rn(pv0, __fsub_rn(dp_t0[r], rdot)), kDivisor);
        if (j1_ok) ds1 = __fdiv_rn(__fmul_rn(pv1, __fsub_rn(dp_t1[r], rdot)), kDivisor);
      }
      sDS[w2 + r][lane] = ds0;
      sDS[w2 + r][32 + lane] = ds1;
    }
    __syncthreads();

    float dq0 = 0.f, dq1 = 0.f;
    #pragma unroll 1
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
    #pragma unroll 1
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

__global__ void __launch_bounds__(256, 2) nc_attn_b1_w128_fused_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    int n_nodes,
    int start_ord) {
  // 256 threads (8 warps, 1 query/warp, 8 keys x 2 dims/thread), 48,384 B static smem -> 2 CTAs/SM, 0 spills!
  alignas(16) __shared__ float sK[128][36];
  alignas(16) __shared__ float sV[128][36];
  alignas(16) __shared__ float sQ[8][36];
  alignas(16) __shared__ float sG[8][36];
  alignas(16) __shared__ float sP[8][128];
  alignas(16) __shared__ float sDS[8][128];
  __shared__ int sTok[128];
  __shared__ float sBias[128];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;           // 0..31
  const int key_off = (tid >> 4) * 8;  // 0, 8, ..., 120
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30

  if (tid < L) {
    if (tid == 0) {
      sTok[0] = c;
      sBias[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      sTok[tid] = n_nodes + e;
      sBias[tid] = log_cutoff[e];
    }
  } else if (tid < 128) {
    sTok[tid] = -1;
    sBias[tid] = 0.0f;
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
      const float2 st = stats[static_cast<int64_t>(sTok[q_idx]) * 8 + h];
      #pragma unroll 1
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        float pv = 0.0f, dp = 0.0f;
        if (j < L) {
          float s = 0.0f;
          #pragma unroll 1
          for (int d = 0; d < 32; d += 4) {
            const float4 kj4 = *reinterpret_cast<const float4*>(&sK[j][d]);
            const float4 vj4 = *reinterpret_cast<const float4*>(&sV[j][d]);
            s  = dot4_fma(*reinterpret_cast<const float4*>(&sQ[warp][d]), kj4, s);
            dp = dot4_fma(*reinterpret_cast<const float4*>(&sG[warp][d]), vj4, dp);
          }
          const float logit = __fadd_rn(__fdiv_rn(s, kDivisor), sBias[j]);
          pv = __fdiv_rn(expf(__fsub_rn(logit, st.x)), st.y);
        }
        sP[warp][j] = pv;
        sDS[warp][j] = dp;
      }
      float lsum = 0.0f;
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        if (j < L) lsum = __fmaf_rn(sP[warp][j], sDS[warp][j], lsum);
      }
      const float rdot = warp_reduce_sum(lsum);
      #pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        const int j = tile * 32 + lane;
        sDS[warp][j] = (j < L)
            ? __fdiv_rn(__fmul_rn(sP[warp][j], __fsub_rn(sDS[warp][j], rdot)), kDivisor)
            : 0.0f;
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

__global__ void __launch_bounds__(128, 6) nc_attn_b1_stream_pass1_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    float* __restrict__ rdot_buf,
    int n_nodes,
    int start_ord,
    int stride_len) {
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sK[32][36];
  alignas(16) __shared__ float sV[32][36];
  alignas(16) __shared__ float sWarpDS[16][36];
  __shared__ int sQTok[16];
  __shared__ int sKTok[32];
  __shared__ float sBias[32];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int local_ord = bh >> 3;
  const int ord_idx = start_ord + local_ord;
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

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L)
        ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1]))
        : -1;
  }
  __syncthreads();

  float2 st[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = w4 + r;
    const int t_q = sQTok[row];
    if (t_q >= 0) {
      sQ[row][lane] = qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
      sG[row][lane] = grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
      st[r] = stats[static_cast<int64_t>(t_q) * 8 + h];
    } else {
      sQ[row][lane] = 0.0f;
      sG[row][lane] = 0.0f;
      st[r] = make_float2(0.0f, 1.0f);
    }
  }
  __syncthreads();

  float ldot[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) {
          sKTok[tid] = c;
          sBias[tid] = 0.0f;
        } else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sBias[tid] = log_cutoff[e];
        }
      } else {
        sKTok[tid] = -1;
        sBias[tid] = 0.0f;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sK[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
      sV[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    if (j < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      float p[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sK[lane][d]);
        const float4 vj4 = *reinterpret_cast<const float4*>(&sV[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
        p[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, p[0]);
        p[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, p[1]);
        p[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, p[2]);
        p[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, p[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const float logit = __fadd_rn(__fdiv_rn(s[r], kDivisor), bj);
          const float pv = __fdiv_rn(expf(__fsub_rn(logit, st[r].x)), st[r].y);
          ldot[r] = __fmaf_rn(pv, p[r], ldot[r]);
        }
      }
    }
    __syncthreads();
  }

  float rdot[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    rdot[r] = warp_reduce_sum(ldot[r]);
    if (i_base + r < L && lane == 0) {
      rdot_buf[(static_cast<int64_t>(local_ord) * stride_len + i_base + r) * 8 + h] = rdot[r];
    }
  }

  float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) {
          sKTok[tid] = c;
          sBias[tid] = 0.0f;
        } else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sBias[tid] = log_cutoff[e];
        }
      } else {
        sKTok[tid] = -1;
        sBias[tid] = 0.0f;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sK[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
      sV[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    float ds_lane[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      float p[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sK[lane][d]);
        const float4 vj4 = *reinterpret_cast<const float4*>(&sV[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
        p[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, p[0]);
        p[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, p[1]);
        p[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, p[2]);
        p[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, p[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const float logit = __fadd_rn(__fdiv_rn(s[r], kDivisor), bj);
          const float pv = __fdiv_rn(expf(__fsub_rn(logit, st[r].x)), st[r].y);
          ds_lane[r] = __fdiv_rn(__fmul_rn(pv, __fsub_rn(p[r], rdot[r])), kDivisor);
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
          sK[col + 0][lane], sK[col + 1][lane], sK[col + 2][lane], sK[col + 3][lane]);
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

__global__ void __launch_bounds__(128, 5) nc_attn_b1_stream_pass2_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ rdot_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    int n_nodes,
    int start_ord,
    int stride_len) {
  alignas(16) __shared__ float sK[32][36];
  alignas(16) __shared__ float sV[32][36];
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTileP[16][36];
  alignas(16) __shared__ float sTileDS[16][36];
  __shared__ int sKTok[32];
  __shared__ float sBias[32];
  __shared__ int sQTok[16];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int local_ord = bh >> 3;
  const int ord_idx = start_ord + local_ord;
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) {
        sKTok[tid] = c;
        sBias[tid] = 0.0f;
      } else {
        const int e = csr_edges[row_start + k_idx - 1];
        sKTok[tid] = n_nodes + e;
        sBias[tid] = log_cutoff[e];
      }
    } else {
      sKTok[tid] = -1;
      sBias[tid] = 0.0f;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < 32; rr += 4) {
    const int t_k = sKTok[rr];
    sK[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    sV[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane] : 0.0f;
  }
  __syncthreads();

  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);

  const int j_col = j_base + lane;
  const bool j_ok = (j_col < L);
  const float bj = sBias[lane];

  for (int i_base = 0; i_base < L; i_base += 16) {
    if (tid < 16) {
      const int q_idx = i_base + tid;
      sQTok[tid] = (q_idx < L)
          ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1]))
          : -1;
    }
    __syncthreads();

    float2 st[4];
    float rdot[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = w4 + r;
      const int t_q = sQTok[row];
      if (t_q >= 0) {
        sQ[row][lane] = qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sG[row][lane] = grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
        st[r] = stats[static_cast<int64_t>(t_q) * 8 + h];
        rdot[r] = rdot_buf[(static_cast<int64_t>(local_ord) * stride_len + i_base + row) * 8 + h];
      } else {
        sQ[row][lane] = 0.0f;
        sG[row][lane] = 0.0f;
        st[r] = make_float2(0.0f, 1.0f);
        rdot[r] = 0.0f;
      }
    }
    __syncthreads();

    float pv_r[4] = {0.f, 0.f, 0.f, 0.f};
    float ds_r[4] = {0.f, 0.f, 0.f, 0.f};
    if (j_ok) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      float p[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sK[lane][d]);
        const float4 vj4 = *reinterpret_cast<const float4*>(&sV[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
        p[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, p[0]);
        p[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, p[1]);
        p[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, p[2]);
        p[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, p[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + w4 + r < L) {
          const float logit = __fadd_rn(__fdiv_rn(s[r], kDivisor), bj);
          const float pv = __fdiv_rn(expf(__fsub_rn(logit, st[r].x)), st[r].y);
          pv_r[r] = pv;
          ds_r[r] = __fdiv_rn(__fmul_rn(pv, __fsub_rn(p[r], rdot[r])), kDivisor);
        }
      }
    }
    sTileP[w4 + 0][lane] = pv_r[0];
    sTileP[w4 + 1][lane] = pv_r[1];
    sTileP[w4 + 2][lane] = pv_r[2];
    sTileP[w4 + 3][lane] = pv_r[3];
    sTileDS[w4 + 0][lane] = ds_r[0];
    sTileDS[w4 + 1][lane] = ds_r[1];
    sTileDS[w4 + 2][lane] = ds_r[2];
    sTileDS[w4 + 3][lane] = ds_r[3];
    __syncthreads();

    const int q_cnt = (i_base + 16 <= L) ? 16 : (L - i_base);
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

  const float2 dks[4] = {dk0, dk1, dk2, dk3};
  const float2 dvs[4] = {dv0, dv1, dv2, dv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = sub_j * 4 + r;
    if (j_base + j < L) {
      const int64_t base = static_cast<int64_t>(sKTok[j]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&dqkv[base + 256]) = dks[r];
      *reinterpret_cast<float2*>(&dqkv[base + 512]) = dvs[r];
    }
  }
}

// =============================================================================
// 4. Terminal Layer-15 1-Query Center Attention (F + B1, arbitrary L)
// =============================================================================
__global__ void __launch_bounds__(128) nc_attn_1q_fwd_kernel(
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out_nodes,
    float2* __restrict__ stats_1q,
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
    if (j > 0) {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      bj = log_cutoff[e];
    }
    const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float dot = warp_reduce_sum(__fmul_rn(q_d, k_d));
    const float sc = __fadd_rn(__fdiv_rn(dot, kDivisor), bj);
    if (j < 128 && lane == 0) {
      sScore[wy][j] = sc;
    }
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

  if (lane == 0) {
    stats_1q[static_cast<int64_t>(c) * 8 + h] = make_float2(rmax, rsum);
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
    const float v_d = kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
    o_d = __fmaf_rn(pv, v_d, o_d);
  }

  out_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = o_d;
}

__global__ void __launch_bounds__(128) nc_attn_1q_b1_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats_1q,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dq_nodes,
    float* __restrict__ dkv_all,
    int n_nodes) {
  __shared__ float sPV[4][128];
  __shared__ float sDP[4][128];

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
  const float do_d = grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane];
  const float2 st = stats_1q[static_cast<int64_t>(c) * 8 + h];

  float rdot = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float bj = 0.0f;
    if (j > 0) {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      bj = log_cutoff[e];
    }
    const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    const float v_d = kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
    const float sc = __fadd_rn(__fdiv_rn(warp_reduce_sum(__fmul_rn(q_d, k_d)), kDivisor), bj);
    const float pv = __fdiv_rn(expf(__fsub_rn(sc, st.x)), st.y);
    const float dp = warp_reduce_sum(__fmul_rn(do_d, v_d));
    if (j < 128 && lane == 0) {
      sPV[wy][j] = pv;
      sDP[wy][j] = dp;
    }
    rdot = __fmaf_rn(pv, dp, rdot);
  }

  float dq_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float bj = 0.0f;
    if (j > 0) {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      bj = log_cutoff[e];
    }
    const float k_d = kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane];
    float pv, dp;
    if (j < 128) {
      pv = __shfl_sync(kFullMask, (lane == 0) ? sPV[wy][j] : 0.0f, 0);
      dp = __shfl_sync(kFullMask, (lane == 0) ? sDP[wy][j] : 0.0f, 0);
    } else {
      const float v_d = kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane];
      const float sc = __fadd_rn(__fdiv_rn(warp_reduce_sum(__fmul_rn(q_d, k_d)), kDivisor), bj);
      pv = __fdiv_rn(expf(__fsub_rn(sc, st.x)), st.y);
      dp = warp_reduce_sum(__fmul_rn(do_d, v_d));
    }
    const float ds = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dp, rdot)), kDivisor);
    dq_d = __fmaf_rn(ds, k_d, dq_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane] = __fmul_rn(ds, q_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane] = __fmul_rn(pv, do_d);
  }

  dq_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = dq_d;
}

// =============================================================================
// Host Entrypoints
// =============================================================================
std::tuple<at::Tensor, at::Tensor> rms_join_fwd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    double eps) {
  TORCH_CHECK(nodes_256.is_cuda() && edges.is_cuda() && weight.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(nodes_256.is_contiguous() && edges.is_contiguous() && weight.is_contiguous(), "Contiguous tensors required");
  TORCH_CHECK(nodes_256.scalar_type() == at::kFloat && edges.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
              "FP32 tensors required");
  TORCH_CHECK(nodes_256.dim() == 2 && nodes_256.size(1) == 256 && edges.dim() == 2 && edges.size(1) == 256 &&
              weight.dim() == 1 && weight.size(0) == 256, "Expected width-256 inputs");
  TORCH_CHECK(aligned16(nodes_256) && aligned16(edges) && aligned16(weight), "16-byte alignment required");

  const c10::cuda::CUDAGuard guard(nodes_256.device());
  const int64_t n = nodes_256.size(0);
  const int64_t e = edges.size(0);
  const int64_t total = n + e;
  auto out = at::empty({total, 256}, nodes_256.options());
  auto inv = at::empty({total}, nodes_256.options());
  if (total == 0) return {out, inv};

  const auto stream = at::cuda::getCurrentCUDAStream(nodes_256.get_device());
  const unsigned blocks = static_cast<unsigned>((total + 3) / 4);
  rms_join_w256_fwd_kernel<<<blocks, dim3(32, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      inv.mutable_data_ptr<float>(),
      static_cast<int>(n),
      static_cast<int>(total),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, inv};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_split_bwd(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& grad_edges_skip_opt) {
  TORCH_CHECK(grad_x_norm.is_cuda() && grad_x_norm.is_contiguous() && grad_x_norm.scalar_type() == at::kFloat,
              "grad_x_norm must be contiguous CUDA FP32");
  const c10::cuda::CUDAGuard guard(nodes_256.device());
  const int64_t n = nodes_256.size(0);
  const int64_t e = edges.size(0);
  const int64_t total = n + e;
  TORCH_CHECK(grad_x_norm.size(0) == total && grad_x_norm.size(1) == 256, "grad_x_norm shape mismatch");
  const bool has_skip = grad_edges_skip_opt.has_value() && grad_edges_skip_opt->defined();
  if (has_skip) {
    TORCH_CHECK(grad_edges_skip_opt->is_cuda() && grad_edges_skip_opt->is_contiguous() &&
                grad_edges_skip_opt->sizes() == edges.sizes() && aligned16(*grad_edges_skip_opt),
                "grad_edges_skip must match edges");
  }

  auto d_nodes = at::empty_like(nodes_256);
  auto d_edges = at::empty_like(edges);
  if (total == 0) return {d_nodes, d_edges, at::zeros_like(weight)};

  const int dev = nodes_256.get_device();
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int mk2 = active_nc_mk2_mode();
  if (mk2 >= 2) {
    auto d_weight = at::empty_like(weight);
    auto& arena = e113_lt::get_dev_arena(dev);
    float4* stream_partials = arena.get_stream_partials_ptr(dev, stream.stream());
    const int num_ctas = std::min<int>(
        std::max<int>(1, static_cast<int>((total + 15) / 16)),
        static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas));
    if (has_skip) {
      rms_split_w256_bwd_partials_kernel<true><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(grad_edges_skip_opt->const_data_ptr<float>()),
          static_cast<int>(n),
          static_cast<int>(total),
          reinterpret_cast<float4*>(d_nodes.mutable_data_ptr<float>()),
          reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()),
          stream_partials,
          arena.alloc_retire_slot(),
          reinterpret_cast<float4*>(d_weight.mutable_data_ptr<float>()));
    } else {
      rms_split_w256_bwd_partials_kernel<false><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          nullptr,
          static_cast<int>(n),
          static_cast<int>(total),
          reinterpret_cast<float4*>(d_nodes.mutable_data_ptr<float>()),
          reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()),
          stream_partials,
          arena.alloc_retire_slot(),
          reinterpret_cast<float4*>(d_weight.mutable_data_ptr<float>()));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_nodes, d_edges, d_weight};
  }

  auto d_weight = at::zeros_like(weight);
  const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((total + 15) / 16)), 560);
  auto partials = at::empty({num_ctas, 256}, nodes_256.options());

  if (has_skip) {
    rms_split_w256_bwd_partials_kernel<true><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        reinterpret_cast<const float4*>(grad_edges_skip_opt->const_data_ptr<float>()),
        static_cast<int>(n),
        static_cast<int>(total),
        reinterpret_cast<float4*>(d_nodes.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()));
  } else {
    rms_split_w256_bwd_partials_kernel<false><<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(grad_x_norm.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        nullptr,
        static_cast<int>(n),
        static_cast<int>(total),
        reinterpret_cast<float4*>(d_nodes.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  reduce_float4_partials_kernel<<<2, dim3(32, 8), 0, stream>>>(
      reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
      num_ctas,
      64,
      reinterpret_cast<float4*>(d_weight.mutable_data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d_nodes, d_edges, d_weight};
}

at::Tensor join_rows_w256(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous(), "Contiguous CUDA tensors required");
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat && a.size(1) == 256 && b.size(1) == 256,
              "Width-256 FP32 tensors required");
  TORCH_CHECK(aligned16(a) && aligned16(b), "16-byte alignment required");
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t na = a.size(0);
  const int64_t total = na + b.size(0);
  auto out = at::empty({total, 256}, a.options());
  if (total == 0) return out;
  const auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
  join_rows_w256_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(64, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      static_cast<int>(na),
      static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<at::Tensor, at::Tensor> bias_split_edge_residual_w256(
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
              "bias_split_edge_residual_w256 shape mismatch");
  auto nd = at::empty({n_nodes, 256}, raw_out.options());
  auto edges_next = at::empty_like(edges);
  if (total == 0) return {nd, edges_next};
  const auto stream = at::cuda::getCurrentCUDAStream(raw_out.get_device());
  bias_split_edge_residual_w256_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(64, 4), 0, stream>>>(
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

at::Tensor bias_residual_inplace(at::Tensor gemm, const at::Tensor& bias, const at::Tensor& skip) {
  TORCH_CHECK(gemm.is_cuda() && bias.is_cuda() && skip.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(gemm.is_contiguous() && bias.is_contiguous() && skip.is_contiguous(), "Contiguous tensors required");
  TORCH_CHECK(gemm.sizes() == skip.sizes() && gemm.dim() == 2 && gemm.size(1) == bias.numel() && gemm.size(1) % 4 == 0,
              "bias_residual_inplace shape mismatch");
  TORCH_CHECK(aligned16(gemm) && aligned16(bias) && aligned16(skip), "16-byte alignment required");
  const c10::cuda::CUDAGuard guard(gemm.device());
  const int64_t rows = gemm.size(0);
  const int vec_cols = static_cast<int>(gemm.size(1) / 4);
  if (rows == 0) return gemm;
  const auto stream = at::cuda::getCurrentCUDAStream(gemm.get_device());
  const int64_t total_vec = rows * vec_cols;
  const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
  const unsigned blocks = static_cast<unsigned>((total_vec + 255) / 256);
  bias_residual_inplace_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<float4*>(gemm.mutable_data_ptr<float>()),
      reinterpret_cast<const float4*>(bias.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(skip.const_data_ptr<float>()),
      vec_cols,
      vec_mask,
      total_vec);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return gemm;
}

__global__ __launch_bounds__(256) void nc_col_sum_singlepass_w1024_kernel(
    const float4* __restrict__ src4,
    int rows,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
    uint32_t* __restrict__ retire_cnt) {
  const int tid = threadIdx.x;  // 0..255
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin; r < r_end; ++r) {
    acc = f4_add(acc, src4[static_cast<int64_t>(r) * 256 + tid]);
  }
  partials4[static_cast<int64_t>(bid) * 256 + tid] = acc;
  __threadfence();
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 256, partials4, dbias4, retire_cnt);
}

__global__ __launch_bounds__(256) void nc_col_sum_singlepass_general_kernel(
    const float4* __restrict__ src4,
    int rows,
    int vec_cols,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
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
    const int c4 = c_base + tx;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c4 < vec_cols) {
      for (int r = r_begin + ty; r < r_end; r += 4) {
        acc = f4_add(acc, src4[static_cast<int64_t>(r) * vec_cols + c4]);
      }
    }
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && c4 < vec_cols) {
      partials4[static_cast<int64_t>(bid) * vec_cols + c4] =
          f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    }
    __syncthreads();
  }
  __threadfence();
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, vec_cols, partials4, dbias4, retire_cnt);
}

__global__ __launch_bounds__(256) void nc_col_sum_2d_atomic_kernel(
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

at::Tensor col_sum_fp32(const at::Tensor& grad_out) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "col_sum_fp32 requires contiguous CUDA float32 tensor");
  const int64_t cols = grad_out.size(-1);
  TORCH_CHECK(cols >= 4 && cols % 4 == 0, "col_sum_fp32 requires cols divisible by 4");
  const int64_t rows = grad_out.numel() / cols;
  const int dev = grad_out.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  if (rows == 0) return at::zeros({cols}, grad_out.options());
  if (!aligned16(grad_out)) return grad_out.reshape({rows, cols}).sum(0);
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int vec_cols = static_cast<int>(cols / 4);
  const int mk2 = active_nc_mk2_mode();

  if (mk2 == 1) {
    return e113_fused_tf32::col_sum_fp64_singlepass(grad_out.reshape({rows, cols}));
  }

  if (mk2 >= 2 && cols <= static_cast<int64_t>(e113_lt::DevFp16Arena::kMaxColSumCols)) {
    auto out = at::empty({cols}, grad_out.options());
    auto& arena = e113_lt::get_dev_arena(dev);
    if (vec_cols == 256) {
      const int num_ctas = std::min<int>(
          static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
          std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      nc_col_sum_singlepass_w1024_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
          static_cast<int>(rows),
          arena.partials_ptr(),
          reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
          arena.alloc_retire_slot());
    } else {
      const int num_ctas = std::min<int>(
          static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
          std::max<int>(1, static_cast<int>((rows + 31) / 32)));
      nc_col_sum_singlepass_general_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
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
    col_sum_contiguous_partials_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(grad_out.const_data_ptr<float>()),
        static_cast<int>(rows), vec_cols, rows_per_split,
        reinterpret_cast<float4*>(out.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  auto partials = at::empty({num_splits, cols}, grad_out.options());
  col_sum_contiguous_partials_kernel<<<grid, block, 0, stream>>>(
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

std::tuple<at::Tensor, at::Tensor> attn_fwd(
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
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == at::kFloat, "qkv must be contiguous CUDA FP32");
  TORCH_CHECK(log_cutoff.is_cuda() && log_cutoff.is_contiguous() && log_cutoff.scalar_type() == at::kFloat,
              "log_cutoff must be contiguous CUDA FP32");
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.is_contiguous() && row_ptr.scalar_type() == at::kInt &&
              csr_edges.is_cuda() && csr_edges.is_contiguous() && csr_edges.scalar_type() == at::kInt &&
              center_order.is_cuda() && center_order.is_contiguous() && center_order.scalar_type() == at::kInt,
              "CSR tables must be contiguous CUDA int32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t total_tokens = qkv.size(0);
  TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == 768 && total_tokens == n_nodes + log_cutoff.size(0),
              "qkv shape mismatch");

  auto out = at::empty({total_tokens, 256}, qkv.options());
  auto stats = at::empty({total_tokens, 8, 2}, qkv.options());
  if (n_nodes == 0) return {out, stats};

  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const float* qkv_p = qkv.const_data_ptr<float>();
  const float* lc_p = log_cutoff.const_data_ptr<float>();
  const int32_t* rp_p = row_ptr.const_data_ptr<int32_t>();
  const int32_t* ce_p = csr_edges.const_data_ptr<int32_t>();
  const int32_t* co_p = center_order.const_data_ptr<int32_t>();
  float* out_p = out.mutable_data_ptr<float>();
  float2* st_p = reinterpret_cast<float2*>(stats.mutable_data_ptr<float>());

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (e113_lt::tf32_enabled()) {
    if (n_gt128 > 0) {
      const unsigned q_blocks = static_cast<unsigned>((max_len_gt64 + 63) / 64);
      e113_nc_tf32::nc_attn_fwd_tf32_stream_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
          qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w128 > 0) {
      e113_nc_tf32::nc_attn_fwd_tf32_small_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 128, 0, stream>>>(
          qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), static_cast<int>(n_gt128));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w64 > 0) {
      e113_nc_tf32::nc_attn_fwd_tf32_small_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
          qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), static_cast<int>(n_gt64));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w32 > 0) {
      const unsigned total_bh = static_cast<unsigned>(count_w32 * 8);
      e113_nc_tf32::nc_attn_fwd_tf32_w32_warp_kernel<<<(total_bh + 3) / 4, dim3(32, 4), 0, stream>>>(
          qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), static_cast<int>(n_gt32), static_cast<int>(total_bh));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {out, stats};
  }

  if (n_gt128 > 0) {
    const unsigned q_blocks = static_cast<unsigned>((max_len_gt64 + 15) / 16);
    nc_attn_fwd_streaming_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    nc_attn_fwd_small_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 128, 0, stream>>>(
        qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    nc_attn_fwd_small_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
        qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    nc_attn_fwd_small_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 128, 0, stream>>>(
        qkv_p, lc_p, rp_p, ce_p, co_p, out_p, st_p, static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {out, stats};
}

at::Tensor attn_b1(
    const at::Tensor& grad_out,
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& stats,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "grad_out must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto dqkv = at::empty_like(qkv);
  if (n_nodes == 0) return dqkv;

  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const float* go_p = grad_out.const_data_ptr<float>();
  const float* qkv_p = qkv.const_data_ptr<float>();
  const float* lc_p = log_cutoff.const_data_ptr<float>();
  const float2* st_p = reinterpret_cast<const float2*>(stats.const_data_ptr<float>());
  const int32_t* rp_p = row_ptr.const_data_ptr<int32_t>();
  const int32_t* ce_p = csr_edges.const_data_ptr<int32_t>();
  const int32_t* co_p = center_order.const_data_ptr<int32_t>();
  float* dqkv_p = dqkv.mutable_data_ptr<float>();

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (e113_lt::tf32_enabled()) {
    if (n_gt128 > 0) {
      auto rdot_gt128 = at::empty({n_gt128 * max_len * 8}, qkv.options());
      const unsigned q_blocks = static_cast<unsigned>((max_len + 63) / 64);
      const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
      e113_nc_tf32::nc_attn_b1_tf32_stream_pass1_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
          go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
          rdot_gt128.mutable_data_ptr<float>(), static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      e113_nc_tf32::nc_attn_b1_tf32_stream_pass2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 64, 0, stream>>>(
          go_p, qkv_p, lc_p, st_p, rdot_gt128.const_data_ptr<float>(), rp_p, ce_p, co_p, dqkv_p,
          static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w128 > 0) {
      e113_nc_tf32::nc_attn_b1_tf32_keyowner_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
          go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
          static_cast<int>(n_nodes), static_cast<int>(n_gt128));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w64 > 0) {
      e113_nc_tf32::nc_attn_b1_tf32_keyowner_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
          go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
          static_cast<int>(n_nodes), static_cast<int>(n_gt64));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (count_w32 > 0) {
      e113_nc_tf32::nc_attn_b1_tf32_keyowner_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
          go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
          static_cast<int>(n_nodes), static_cast<int>(n_gt32));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return dqkv;
  }

  if (n_gt128 > 0) {
    auto rdot_gt128 = at::empty({n_gt128 * max_len * 8}, qkv.options());
    const unsigned q_blocks = static_cast<unsigned>((max_len + 15) / 16);
    const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    nc_attn_b1_stream_pass1_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        rdot_gt128.mutable_data_ptr<float>(), static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    nc_attn_b1_stream_pass2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rdot_gt128.const_data_ptr<float>(), rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), 0, static_cast<int>(max_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    nc_attn_b1_w128_fused_kernel<<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    nc_attn_b1_w64_fused_kernel<<<static_cast<unsigned>(count_w64 * 8), 256, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt64));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    nc_attn_b1_w32_kernel<<<static_cast<unsigned>(count_w32 * 8), 128, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return dqkv;
}

std::tuple<at::Tensor, at::Tensor> attn_b1_with_dbqkv(
    const at::Tensor& grad_out,
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& stats,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    bool need_db_qkv) {
  if (!e113_lt::tf32_enabled()) {
    auto dqkv = attn_b1(
        grad_out, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len);
    return {dqkv, need_db_qkv ? col_sum_fp32(dqkv) : at::Tensor()};
  }
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "grad_out must be contiguous CUDA FP32");
  const auto dev = qkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto dqkv = at::empty_like(qkv);
  at::Tensor db_qkv = need_db_qkv ? at::zeros({768}, qkv.options()) : at::Tensor();
  if (n_nodes == 0) return {dqkv, db_qkv};

  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const float* go_p = grad_out.const_data_ptr<float>();
  const float* qkv_p = qkv.const_data_ptr<float>();
  const float* lc_p = log_cutoff.const_data_ptr<float>();
  const float2* st_p = reinterpret_cast<const float2*>(stats.const_data_ptr<float>());
  const int32_t* rp_p = row_ptr.const_data_ptr<int32_t>();
  const int32_t* ce_p = csr_edges.const_data_ptr<int32_t>();
  const int32_t* co_p = center_order.const_data_ptr<int32_t>();
  float* dqkv_p = dqkv.mutable_data_ptr<float>();
  float* db_p = need_db_qkv ? db_qkv.mutable_data_ptr<float>() : nullptr;

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    auto rdot_gt128 = at::empty({n_gt128 * max_len * 8}, qkv.options());
    const unsigned q_blocks = static_cast<unsigned>((max_len + 63) / 64);
    const unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    e113_nc_tf32::nc_attn_b1_tf32_stream_pass1_kernel<<<dim3(q_blocks, static_cast<unsigned>(n_gt128 * 8)), 128, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        rdot_gt128.mutable_data_ptr<float>(), static_cast<int>(n_nodes), 0, static_cast<int>(max_len), db_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    e113_nc_tf32::nc_attn_b1_tf32_stream_pass2_kernel<<<dim3(k_blocks, static_cast<unsigned>(n_gt128 * 8)), 64, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rdot_gt128.const_data_ptr<float>(), rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), 0, static_cast<int>(max_len), db_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w128 > 0) {
    e113_nc_tf32::nc_attn_b1_tf32_keyowner_kernel<4><<<static_cast<unsigned>(count_w128 * 8), 256, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt128), db_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w64 > 0) {
    e113_nc_tf32::nc_attn_b1_tf32_keyowner_kernel<2><<<static_cast<unsigned>(count_w64 * 8), 128, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt64), db_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (count_w32 > 0) {
    e113_nc_tf32::nc_attn_b1_tf32_keyowner_kernel<1><<<static_cast<unsigned>(count_w32 * 8), 64, 0, stream>>>(
        go_p, qkv_p, lc_p, st_p, rp_p, ce_p, co_p, dqkv_p,
        static_cast<int>(n_nodes), static_cast<int>(n_gt32), db_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dqkv, db_qkv};
}

std::tuple<at::Tensor, at::Tensor> attn_1q_fwd(
    const at::Tensor& q_nodes,
    const at::Tensor& kv_all,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order) {
  TORCH_CHECK(q_nodes.is_cuda() && q_nodes.is_contiguous() && q_nodes.scalar_type() == at::kFloat &&
              kv_all.is_cuda() && kv_all.is_contiguous() && kv_all.scalar_type() == at::kFloat,
              "q_nodes and kv_all must be contiguous CUDA FP32");
  const c10::cuda::CUDAGuard guard(q_nodes.device());
  const int64_t n_nodes = q_nodes.size(0);
  TORCH_CHECK(q_nodes.size(1) == 256 && kv_all.size(1) == 512 && kv_all.size(0) == n_nodes + log_cutoff.size(0),
              "attn_1q_fwd shape mismatch");
  auto out_nodes = at::empty({n_nodes, 256}, q_nodes.options());
  auto stats_1q = at::empty({n_nodes, 8, 2}, q_nodes.options());
  if (n_nodes == 0) return {out_nodes, stats_1q};

  const auto stream = at::cuda::getCurrentCUDAStream(q_nodes.get_device());
  const unsigned blocks = static_cast<unsigned>((n_nodes * 8 + 3) / 4);
  if (e113_lt::tf32_enabled()) {
    e113_nc_tf32::nc_attn_1q_fwd_tf32_kernel<<<blocks, dim3(32, 4), 0, stream>>>(
        q_nodes.const_data_ptr<float>(),
        kv_all.const_data_ptr<float>(),
        log_cutoff.const_data_ptr<float>(),
        row_ptr.const_data_ptr<int32_t>(),
        csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        out_nodes.mutable_data_ptr<float>(),
        reinterpret_cast<float2*>(stats_1q.mutable_data_ptr<float>()),
        static_cast<int>(n_nodes));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_nodes, stats_1q};
  }
  nc_attn_1q_fwd_kernel<<<blocks, dim3(32, 4), 0, stream>>>(
      q_nodes.const_data_ptr<float>(),
      kv_all.const_data_ptr<float>(),
      log_cutoff.const_data_ptr<float>(),
      row_ptr.const_data_ptr<int32_t>(),
      csr_edges.const_data_ptr<int32_t>(),
      center_order.const_data_ptr<int32_t>(),
      out_nodes.mutable_data_ptr<float>(),
      reinterpret_cast<float2*>(stats_1q.mutable_data_ptr<float>()),
      static_cast<int>(n_nodes));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_nodes, stats_1q};
}

std::tuple<at::Tensor, at::Tensor> attn_1q_b1(
    const at::Tensor& grad_out,
    const at::Tensor& q_nodes,
    const at::Tensor& kv_all,
    const at::Tensor& log_cutoff,
    const at::Tensor& stats_1q,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "grad_out must be contiguous CUDA FP32");
  const c10::cuda::CUDAGuard guard(q_nodes.device());
  const int64_t n_nodes = q_nodes.size(0);
  auto dq_nodes = at::empty_like(q_nodes);
  auto dkv_all = at::empty_like(kv_all);
  if (n_nodes == 0) return {dq_nodes, dkv_all};

  const auto stream = at::cuda::getCurrentCUDAStream(q_nodes.get_device());
  const unsigned blocks = static_cast<unsigned>((n_nodes * 8 + 3) / 4);
  if (e113_lt::tf32_enabled()) {
    e113_nc_tf32::nc_attn_1q_b1_tf32_kernel<<<blocks, dim3(32, 4), 0, stream>>>(
        grad_out.const_data_ptr<float>(),
        q_nodes.const_data_ptr<float>(),
        kv_all.const_data_ptr<float>(),
        log_cutoff.const_data_ptr<float>(),
        reinterpret_cast<const float2*>(stats_1q.const_data_ptr<float>()),
        row_ptr.const_data_ptr<int32_t>(),
        csr_edges.const_data_ptr<int32_t>(),
        center_order.const_data_ptr<int32_t>(),
        dq_nodes.mutable_data_ptr<float>(),
        dkv_all.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq_nodes, dkv_all};
  }
  nc_attn_1q_b1_kernel<<<blocks, dim3(32, 4), 0, stream>>>(
      grad_out.const_data_ptr<float>(),
      q_nodes.const_data_ptr<float>(),
      kv_all.const_data_ptr<float>(),
      log_cutoff.const_data_ptr<float>(),
      reinterpret_cast<const float2*>(stats_1q.const_data_ptr<float>()),
      row_ptr.const_data_ptr<int32_t>(),
      csr_edges.const_data_ptr<int32_t>(),
      center_order.const_data_ptr<int32_t>(),
      dq_nodes.mutable_data_ptr<float>(),
      dkv_all.mutable_data_ptr<float>(),
      static_cast<int>(n_nodes));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq_nodes, dkv_all};
}

// =============================================================================
// 4. Pure C++ Autograd Nodes (Zero Python GIL / PyNode overhead in backward)
// =============================================================================
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;


// =============================================================================
// Megakernel #2 High-Speed Kernels for NC LocalAttention:
//   - Tier 2 (mk2 == 2): Lossless Power-of-2 Scaled 10-Bit FP16 Tensor-Core GEMMs
//                        + SM120 TF32 CSR Attention + Fused Cooperative Boundaries
//   - Tier 1 (mk2 == 1): Fast 4-Byte TF32 + Fused Boundary Reductions
// =============================================================================
__device__ __forceinline__ float nc_f4_amax(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__global__ __launch_bounds__(128) void rms_join_w256_fwd_scaled_fp16_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ d_norm_scales,  // [0] = scale, [1] = inv_scale
    const float* __restrict__ partner_inv_s,
    float* __restrict__ out_alpha,
    uint2* __restrict__ out_fp16x4,
    float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float eps) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  const int lane = threadIdx.x;  // 0..31
  if (blockIdx.x == 0 && threadIdx.y == 0 && lane == 0 && out_alpha != nullptr && partner_inv_s != nullptr) {
    *out_alpha = d_norm_scales[1] * (*partner_inv_s);
  }
  if (row >= total_rows) return;
  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];
  const float4* src_row = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * 64)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
  const float4 x0 = src_row[lane];
  const float4 x1 = src_row[lane + 32];

  float sq = __fmaf_rn(x0.x, x0.x, __fmaf_rn(x0.y, x0.y, __fmaf_rn(x0.z, x0.z, __fmul_rn(x0.w, x0.w))));
  sq = __fmaf_rn(x1.x, x1.x, __fmaf_rn(x1.y, x1.y, __fmaf_rn(x1.z, x1.z, __fmaf_rn(x1.w, x1.w, sq))));
  sq = warp_reduce_sum(sq);
  const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 256.0f), eps)));
  if (lane == 0) inv_rms[row] = inv;

  const float sc = d_norm_scales[0];
  uint2* dst_row = out_fp16x4 + static_cast<int64_t>(row) * 64;
  dst_row[lane]      = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(x0, inv), w0), sc);
  dst_row[lane + 32] = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(x1, inv), w1), sc);
}

std::tuple<e113_lt::ScaledFp16Buf, at::Tensor> rms_join_fwd_scaled_fp16(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    double eps,
    const float* partner_inv_s = nullptr,
    const float** out_d_alpha = nullptr) {
  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t total = n_nodes + edges.size(0);
  auto norm_scales = e113_lt::get_cached_norm_fp16_scales(weight);
  auto out_fp16 = at::empty({total, 256}, nodes_256.options().dtype(at::kHalf));
  auto inv = at::empty({total}, nodes_256.options());
  auto inv_s_view = norm_scales.narrow(0, 1, 1);
  float* alpha_p = nullptr;
  if (partner_inv_s != nullptr && out_d_alpha != nullptr) {
    alpha_p = e113_lt::get_dev_arena(dev).alloc_scalar();
    *out_d_alpha = alpha_p;
  }
  if (total > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream(dev);
    rms_join_w256_fwd_scaled_fp16_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(32, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        norm_scales.const_data_ptr<float>(),
        partner_inv_s,
        alpha_p,
        reinterpret_cast<uint2*>(out_fp16.data_ptr()),
        inv.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes),
        static_cast<int>(total),
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {e113_lt::ScaledFp16Buf{out_fp16, inv_s_view}, inv};
}

constexpr uint32_t kRoleAttnNodes = 1u;
constexpr uint32_t kRoleAttnCtx = 2u;
constexpr uint32_t kRoleAttnRawOut = 3u;
constexpr uint32_t kRoleAttnNd = 4u;
constexpr uint32_t kRoleAttnDn = 10u;
constexpr uint32_t kRoleAttnDOut = 11u;
constexpr uint32_t kRoleAttnDqkv = 12u;
constexpr uint32_t kRoleAttnDn256 = 13u;
constexpr uint32_t kRoleAttn1QDkv = 14u;
constexpr uint32_t kRoleAttn1QDq = 15u;

__global__ __launch_bounds__(256) void init_bias_split_nd_slot_kernel(
    const uint2* __restrict__ raw_out_fp16x4,
    const float* __restrict__ d_inv_s_raw,
    const float4* __restrict__ bias4,
    int n_nodes,
    uint32_t* __restrict__ g_max_nd,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_nd) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_raw = *d_inv_s_raw;
  const float4 b = bias4[tx];
  float local_max = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < n_nodes; r += static_cast<int>(gridDim.x) * 4) {
    const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(raw_out_fp16x4[static_cast<int64_t>(r) * 64 + tx], inv_raw), b);
    local_max = fmaxf(local_max, nc_f4_amax(v));
  }
  for (int d = 16; d > 0; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_nd, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_nd;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot_nd->scale = sc; slot_nd->inv_scale = inv_sc; slot_nd->next_amax_bits = bits; slot_nd->initialized = 1u;
        *g_max_nd = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

__global__ __launch_bounds__(256) void bias_split_edge_residual_pack_nd_delayed_fp16_kernel(
    const uint2* __restrict__ raw_out_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_raw,
    const float4* __restrict__ bias4,
    const float4* __restrict__ edges4,
    uint2* __restrict__ nd_fp16x4,
    float4* __restrict__ edges_next4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_nd,
    const float* __restrict__ w_exp_inv_s,
    float* __restrict__ out_alpha_wexp,
    int n_nodes,
    int total_rows) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_raw = slot_raw->inv_scale;
  const float sc_nd = slot_nd->scale;
  const float4 b = bias4[tx];

  if (blockIdx.x == 0 && tid == 0 && out_alpha_wexp != nullptr && w_exp_inv_s != nullptr) {
    *out_alpha_wexp = slot_nd->inv_scale * (*w_exp_inv_s);
  }

  float max_raw = 0.0f;
  float max_nd = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < total_rows; r += static_cast<int>(gridDim.x) * 4) {
    const float4 raw = e113_lt::unpack_fp16x4_to_f4_scaled(raw_out_fp16x4[static_cast<int64_t>(r) * 64 + tx], inv_raw);
    max_raw = fmaxf(max_raw, nc_f4_amax(raw));
    const float4 v = f4_add(raw, b);
    if (r < n_nodes) {
      max_nd = fmaxf(max_nd, nc_f4_amax(v));
      nd_fp16x4[static_cast<int64_t>(r) * 64 + tx] = e113_lt::pack_f4_to_fp16x4_scaled(v, sc_nd);
    } else {
      const int64_t e_off = static_cast<int64_t>(r - n_nodes) * 64 + tx;
      edges_next4[e_off] = f4_add(edges4[e_off], v);
    }
  }
  e113_lt::reduce_cta_amax_256(tid, max_raw, &slot_raw->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_nd, &slot_nd->next_amax_bits);
}

std::tuple<e113_lt::ScaledFp16Buf, at::Tensor> bias_split_edge_residual_pack_nd_delayed_fp16(
    const e113_lt::ScaledFp16Buf& raw_out_fp16,
    e113_lt::DelayedSlotHandle slot_raw,
    const at::Tensor& b_out,
    const at::Tensor& edges,
    int64_t n_nodes,
    const void* anchor_ptr,
    const float* w_exp_inv_s = nullptr,
    const float** out_d_alpha_wexp = nullptr) {
  const int dev = edges.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_edges = edges.size(0);
  const int64_t total = n_nodes + n_edges;
  auto nd_fp16 = at::empty({n_nodes, 256}, edges.options().dtype(at::kHalf));
  auto edges_next = at::empty_like(edges);
  auto slot_nd = e113_lt::get_delayed_slot(dev, anchor_ptr, kRoleAttnNd);
  auto& arena = e113_lt::get_dev_arena(dev);
  float* alpha_p = nullptr;
  if (w_exp_inv_s != nullptr && out_d_alpha_wexp != nullptr) {
    alpha_p = arena.alloc_scalar();
    *out_d_alpha_wexp = alpha_p;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  if (total > 0) {
    if (!slot_nd.is_warm()) {
      if (n_nodes > 0) {
        const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((n_nodes + 15) / 16)));
        init_bias_split_nd_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(raw_out_fp16.data.const_data_ptr()),
            slot_raw.d_inv_s(),
            reinterpret_cast<const float4*>(b_out.const_data_ptr<float>()),
            static_cast<int>(n_nodes),
            arena.alloc_amax_slot(),
            arena.alloc_retire_slot(),
            slot_nd.d_slot);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        *slot_nd.host_init_ptr = true;
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(dev, slot_nd, nullptr, 0, 64, 64, stream);
      }
    }
    const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total + 15) / 16)));
    bias_split_edge_residual_pack_nd_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(raw_out_fp16.data.const_data_ptr()),
        slot_raw.d_slot,
        reinterpret_cast<const float4*>(b_out.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
        reinterpret_cast<uint2*>(nd_fp16.data_ptr()),
        reinterpret_cast<float4*>(edges_next.mutable_data_ptr<float>()),
        slot_nd.d_slot,
        w_exp_inv_s,
        alpha_p,
        static_cast<int>(n_nodes),
        static_cast<int>(total));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    e113_lt::ensure_delayed_slot_init_fp32(dev, slot_nd, nullptr, 0, 64, 64, stream);
  }
  return {e113_lt::ScaledFp16Buf{nd_fp16, slot_nd.inv_s_view}, edges_next};
}

__global__ __launch_bounds__(256) void init_join_rows_w256_slot_kernel(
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
    local_max = fmaxf(local_max, nc_f4_amax(v));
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

__global__ __launch_bounds__(256) void join_rows_colsum_pack_delayed_fp16_w256_kernel(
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
    local_max = fmaxf(local_max, nc_f4_amax(v));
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

std::tuple<e113_lt::ScaledFp16Buf, at::Tensor> join_rows_colsum_pack_delayed_fp16_w256(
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
    init_join_rows_w256_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
        static_cast<int>(n_a),
        static_cast<int>(total),
        arena.alloc_amax_slot(),
        arena.alloc_retire_slot(),
        slot.d_slot);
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
  join_rows_colsum_pack_delayed_fp16_w256_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
      reinterpret_cast<uint2*>(out_fp16.data_ptr()),
      need_db ? arena.partials_ptr() : nullptr,
      need_db ? reinterpret_cast<float4*>(db.mutable_data_ptr<float>()) : nullptr,
      need_db ? arena.alloc_retire_slot() : nullptr,
      slot.d_slot,
      partner_inv_s0,
      alpha0_p,
      partner_inv_s1,
      alpha1_p,
      static_cast<int>(n_a),
      static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {e113_lt::ScaledFp16Buf{out_fp16, slot.inv_s_view}, db};
}

__global__ __launch_bounds__(256) void join_rows_col_sum_w256_partials_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    float4* __restrict__ out4,
    float4* __restrict__ partials4,
    int n_a,
    int total_rows,
    int rows_per_split,
    uint32_t* __restrict__ retire_cnt = nullptr,
    float4* __restrict__ dbias4 = nullptr) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
  const int split = blockIdx.x;
  const int row_begin = min(total_rows, split * rows_per_split);
  const int row_end = min(total_rows, row_begin + rows_per_split);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const bool want_colsum = (partials4 != nullptr || dbias4 != nullptr);
  for (int r = row_begin + ty; r < row_end; r += 4) {
    const float4 v = (r < n_a)
        ? a4[static_cast<int64_t>(r) * 64 + tx]
        : b4[static_cast<int64_t>(r - n_a) * 64 + tx];
    out4[static_cast<int64_t>(r) * 64 + tx] = v;
    if (want_colsum) acc = f4_add(acc, v);
  }
  if (want_colsum) {
    __shared__ float4 smem[4][64];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      const float4 s = f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
      if (partials4 != nullptr) {
        partials4[static_cast<int64_t>(split) * 64 + tx] = s;
        if (retire_cnt != nullptr) __threadfence();
      } else if (dbias4 != nullptr && row_begin < row_end) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(dbias4), tx, s);
      }
    }
    if (partials4 != nullptr && retire_cnt != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dbias4, retire_cnt);
    }
  }
}

std::tuple<at::Tensor, at::Tensor> join_rows_col_sum_w256(
    const at::Tensor& a,
    const at::Tensor& b,
    bool need_db) {
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_a = a.size(0);
  const int64_t total = n_a + b.size(0);
  auto out = at::empty({total, 256}, a.options());
  if (total == 0) {
    return {out, need_db ? at::zeros({256}, a.options()) : at::Tensor()};
  }

  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  float4* out4_ptr = reinterpret_cast<float4*>(out.mutable_data_ptr<float>());
  const int mk2 = active_nc_mk2_mode();

  if (need_db && mk2 >= 2) {
    auto db = at::empty({256}, a.options());
    auto& arena = e113_lt::get_dev_arena(dev);
    float4* stream_partials = arena.get_stream_partials_ptr(dev, stream.stream());
    const int num_ctas = std::min<int>(
        static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
        std::max<int>(1, static_cast<int>((total + 31) / 32)));
    const int rows_per_split = static_cast<int>((total + num_ctas - 1) / num_ctas);
    join_rows_col_sum_w256_partials_kernel<<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
        out4_ptr,
        stream_partials,
        static_cast<int>(n_a),
        static_cast<int>(total),
        rows_per_split,
        arena.alloc_retire_slot(),
        reinterpret_cast<float4*>(db.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, db};
  }

  at::Tensor db = need_db ? at::zeros({256}, a.options()) : at::Tensor();
  const int target_splits = std::min<int>(160, std::max<int>(1, static_cast<int>((total + 511) / 512)));
  const int rows_per_split = static_cast<int>((total + target_splits - 1) / target_splits);
  const int num_splits = static_cast<int>((total + rows_per_split - 1) / rows_per_split);

  if (!need_db) {
    join_rows_col_sum_w256_partials_kernel<<<static_cast<unsigned>(num_splits), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
        out4_ptr, nullptr, static_cast<int>(n_a), static_cast<int>(total), rows_per_split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (num_splits == 1) {
    join_rows_col_sum_w256_partials_kernel<<<1, dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
        out4_ptr, reinterpret_cast<float4*>(db.mutable_data_ptr<float>()),
        static_cast<int>(n_a), static_cast<int>(total), rows_per_split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    auto partials = at::empty({num_splits, 256}, a.options());
    join_rows_col_sum_w256_partials_kernel<<<static_cast<unsigned>(num_splits), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(a.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(b.const_data_ptr<float>()),
        out4_ptr, reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()),
        static_cast<int>(n_a), static_cast<int>(total), rows_per_split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_float4_partials_kernel<<<2, dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_splits, 64, reinterpret_cast<float4*>(db.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {out, db};
}

struct NCFfnDualStreamState {
  bool initialized = false;
  at::cuda::CUDAStream node_stream = at::cuda::getDefaultCUDAStream();
  cudaEvent_t fork_ev = nullptr;
  cudaEvent_t join_ev = nullptr;
  cudaEvent_t ev_a = nullptr;
  cudaEvent_t ev_b = nullptr;
  cudaEvent_t ev_c = nullptr;
  std::mutex mtx;

  void ensure_init(int dev, bool high_prio = true) {
    if (initialized) return;
    std::lock_guard<std::mutex> lk(mtx);
    if (initialized) return;
    const c10::cuda::CUDAGuard guard(dev);
    node_stream = at::cuda::getStreamFromPool(/*isHighPriority=*/high_prio, dev);
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_a, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_b, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_c, cudaEventDisableTiming));
    initialized = true;
  }
};

inline NCFfnDualStreamState& get_nc_dual_stream_state(int dev) {
  static NCFfnDualStreamState states[16];
  TORCH_CHECK(dev >= 0 && dev < 16, "Invalid device index");
  states[dev].ensure_init(dev, true);
  return states[dev];
}

inline NCFfnDualStreamState& get_nc_dw_stream_state(int dev) {
  return get_nc_dual_stream_state(dev);
}

class NCLocalAttentionFullNode : public torch::autograd::Function<NCLocalAttentionFullNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& nodes,        // 0
      const at::Tensor& edges,        // 1
      const at::Tensor& w_con,        // 2
      const at::Tensor& b_con,        // 3
      const at::Tensor& w_norm,       // 4
      const at::Tensor& w_qkv,        // 5
      const at::Tensor& b_qkv,        // 6
      const at::Tensor& w_out,        // 7
      const at::Tensor& b_out,        // 8
      const at::Tensor& w_exp,        // 9
      const at::Tensor& b_exp,        // 10
      const at::Tensor& log_cutoff,   // 11
      const at::Tensor& row_ptr,      // 12
      const at::Tensor& csr_edges,    // 13
      const at::Tensor& center_order, // 14
      double eps,                     // 15
      int64_t n_gt128,                // 16
      int64_t n_gt64,                 // 17
      int64_t n_gt32,                 // 18
      int64_t max_len,                // 19
      int64_t max_len_gt64) {         // 20
    ctx->set_materialize_grads(false);
    const int dev = nodes.get_device();
    const int64_t n_nodes = nodes.size(0);
    const int mk2 = active_nc_mk2_mode();

    if (mk2 == 2) {
      const void* anchor = w_con.const_data_ptr<float>();
      auto w_con_ref = e113_lt::get_cached_fp16_weight(w_con);
      auto w_qkv_ref = e113_lt::get_cached_fp16_weight(w_qkv);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto w_exp_ref = e113_lt::get_cached_fp16_weight(w_exp);
      auto slot_raw = e113_lt::get_delayed_slot(dev, anchor, kRoleAttnRawOut);

      const float* d_alpha_con = nullptr;
      auto [nodes_fp16, unused_db0] = e113_lt::pack_fp32_to_scaled_fp16(
          nodes, /*need_dbias=*/false, anchor, kRoleAttnNodes, w_con_ref.d_inv_s, &d_alpha_con);
      (void)unused_db0;
      auto nodes_256 = e113_lt::lt_fp16_gemm_fwd_fp32(dev, nodes_fp16.ref(), w_con_ref, b_con, c10::nullopt, d_alpha_con);

      const float* d_alpha_qkv = nullptr;
      auto [x_norm_fp16, inv_rms] = rms_join_fwd_scaled_fp16(
          nodes_256, edges, w_norm, eps, w_qkv_ref.d_inv_s, &d_alpha_qkv);
      auto qkv = e113_lt::lt_fp16_gemm_fwd_fp32(dev, x_norm_fp16.ref(), w_qkv_ref, b_qkv, c10::nullopt, d_alpha_qkv);

      auto [context, stats] = attn_fwd(
          qkv, log_cutoff, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);

      const float* d_alpha_out = nullptr;
      auto [ctx_fp16, unused_db1] = e113_lt::pack_fp32_to_scaled_fp16(
          context, /*need_dbias=*/false, anchor, kRoleAttnCtx,
          w_out_ref.d_inv_s, &d_alpha_out, nullptr, nullptr, slot_raw.scale_if_warm());
      (void)unused_db1;
      context = at::Tensor();
      auto raw_out_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, ctx_fp16.ref(), w_out_ref, anchor, kRoleAttnRawOut, d_alpha_out);

      const float* d_alpha_exp = nullptr;
      auto [nd_fp16, edges_next] = bias_split_edge_residual_pack_nd_delayed_fp16(
          raw_out_fp16, slot_raw, b_out, edges, n_nodes, anchor, w_exp_ref.d_inv_s, &d_alpha_exp);
      raw_out_fp16 = e113_lt::ScaledFp16Buf{};
      auto nodes_next = e113_lt::lt_fp16_gemm_fwd_fp32(dev, nd_fp16.ref(), w_exp_ref, b_exp, nodes, d_alpha_exp);

      ctx->save_for_backward({
          nodes_fp16.data, nodes_fp16.inv_s,
          edges, nodes_256,
          x_norm_fp16.data, x_norm_fp16.inv_s, inv_rms,
          qkv, stats,
          ctx_fp16.data, ctx_fp16.inv_s,
          nd_fp16.data, nd_fp16.inv_s,
          w_con, w_norm, w_qkv, w_out, w_exp,
          log_cutoff, row_ptr, csr_edges, center_order});
      ctx->saved_data["mk2"] = 2;
      ctx->saved_data["n_nodes"] = n_nodes;
      ctx->saved_data["n_gt128"] = n_gt128;
      ctx->saved_data["n_gt64"] = n_gt64;
      ctx->saved_data["n_gt32"] = n_gt32;
      ctx->saved_data["max_len"] = max_len;
      return {nodes_next, edges_next};
    }

    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      auto nodes_256 = e113_lt::lt_linear_fwd(nodes, w_con, b_con);
      auto inv_rms = e113_fused_tf32::rms_inv_join_w256_fwd(nodes_256, edges, eps);
      auto qkv = e113_fused_tf32::attn_qkv_rms_join_fwd(
          nodes_256, edges, inv_rms, w_norm, w_qkv, b_qkv);
      auto [context, stats] = attn_fwd(
          qkv, log_cutoff, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);
      auto [nd, edges_next] = e113_fused_tf32::attn_out_split_edge_res_fwd(
          context, w_out, b_out, edges, n_nodes);
      auto nodes_next = e113_lt::lt_linear_fwd(nd, w_exp, b_exp, nodes);

      ctx->save_for_backward({
          nodes, edges, nodes_256, at::Tensor(), inv_rms, qkv, stats, context, nd,
          w_con, w_norm, w_qkv, w_out, w_exp, log_cutoff, row_ptr, csr_edges, center_order});
      ctx->saved_data["mk2"] = 1;
      ctx->saved_data["n_nodes"] = n_nodes;
      ctx->saved_data["n_gt128"] = n_gt128;
      ctx->saved_data["n_gt64"] = n_gt64;
      ctx->saved_data["n_gt32"] = n_gt32;
      ctx->saved_data["max_len"] = max_len;
      return {nodes_next, edges_next};
    }

    auto nodes_256 = e113_lt::lt_linear_fwd(nodes, w_con, b_con);
    auto [x_norm, inv_rms] = rms_join_fwd(nodes_256, edges, w_norm, eps);
    auto qkv = e113_lt::lt_linear_fwd(x_norm, w_qkv, b_qkv);
    auto [context, stats] = attn_fwd(
        qkv, log_cutoff, row_ptr, csr_edges, center_order,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64);
    auto raw_out = e113_lt::lt_linear_fwd(context, w_out);
    auto [nd, edges_next] = bias_split_edge_residual_w256(raw_out, b_out, edges, n_nodes);
    raw_out = at::Tensor();
    at::Tensor nodes_next;
    if (e113_lt::tf32_enabled()) {
      nodes_next = e113_lt::lt_linear_fwd(nd, w_exp, b_exp, nodes);
    } else {
      auto raw_exp = at::mm(nd, w_exp.t());
      nodes_next = bias_residual_inplace(raw_exp, b_exp, nodes);
    }

    ctx->save_for_backward({
        nodes, edges, nodes_256, x_norm, inv_rms, qkv, stats, context, nd,
        w_con, w_norm, w_qkv, w_out, w_exp, log_cutoff, row_ptr, csr_edges, center_order});
    ctx->saved_data["mk2"] = mk2;
    ctx->saved_data["n_nodes"] = n_nodes;
    ctx->saved_data["n_gt128"] = n_gt128;
    ctx->saved_data["n_gt64"] = n_gt64;
    ctx->saved_data["n_gt32"] = n_gt32;
    ctx->saved_data["max_len"] = max_len;
    return {nodes_next, edges_next};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_nodes_in = grads[0];
    const auto& d_edges_in = grads[1];
    if (!d_nodes_in.defined() && !d_edges_in.defined()) {
      return variable_list(21);
    }
    const auto s = ctx->get_saved_variables();
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64 = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32 = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();

    if (mk2 == 2) {
      const auto& nodes_fp16_d = s[0];
      const auto& nodes_inv_s = s[1];
      const auto& edges = s[2];
      const auto& nodes_256 = s[3];
      const auto& x_norm_fp16_d = s[4];
      const auto& x_norm_inv_s = s[5];
      const auto& inv_rms = s[6];
      const auto& qkv = s[7];
      const auto& stats = s[8];
      const auto& ctx_fp16_d = s[9];
      const auto& ctx_inv_s = s[10];
      const auto& nd_fp16_d = s[11];
      const auto& nd_inv_s = s[12];
      const auto& w_con = s[13];
      const auto& w_norm = s[14];
      const auto& w_qkv = s[15];
      const auto& w_out = s[16];
      const auto& w_exp = s[17];
      const auto& log_cutoff = s[18];
      const auto& row_ptr = s[19];
      const auto& csr_edges = s[20];
      const auto& center_order = s[21];

      const int dev = edges.get_device();
      const void* anchor = w_con.const_data_ptr<float>();
      auto dn = d_nodes_in.defined() ? d_nodes_in.contiguous() : at::zeros({n_nodes, 1024}, edges.options());
      auto de = d_edges_in.defined() ? d_edges_in.contiguous() : at::zeros_like(edges);

      auto w_exp_ref = e113_lt::get_cached_fp16_weight(w_exp);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto w_qkv_ref = e113_lt::get_cached_fp16_weight(w_qkv);
      auto w_con_ref = e113_lt::get_cached_fp16_weight(w_con);

      e113_lt::ScaledFp16Ref nd_ref{nd_fp16_d.const_data_ptr(), n_nodes, 256, 256, nd_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_exp = nullptr;
      const float* d_alpha_dw_exp = nullptr;
      auto [dn_fp16, db_exp] = e113_lt::pack_fp32_to_scaled_fp16(
          dn, ctx->needs_input_grad(10), anchor, kRoleAttnDn,
          w_exp_ref.d_inv_s, &d_alpha_dx_exp, nd_ref.d_inv_s, &d_alpha_dw_exp);
      auto d_nd = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dn_fp16.ref(), w_exp_ref, c10::nullopt, d_alpha_dx_exp);
      auto dw_exp = ctx->needs_input_grad(9)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dn_fp16.ref(), nd_ref, d_alpha_dw_exp)
          : at::Tensor();
      dn_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref ctx_ref{
          ctx_fp16_d.const_data_ptr(), ctx_fp16_d.size(0), 256, 256, ctx_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_out = nullptr;
      const float* d_alpha_dw_out = nullptr;
      auto [d_out_fp16, db_out] = join_rows_colsum_pack_delayed_fp16_w256(
          d_nd, de, ctx->needs_input_grad(8), anchor, kRoleAttnDOut,
          w_out_ref.d_inv_s, &d_alpha_dx_out, ctx_ref.d_inv_s, &d_alpha_dw_out);
      d_nd = at::Tensor();
      auto d_context = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, d_out_fp16.ref(), w_out_ref, c10::nullopt, d_alpha_dx_out);
      auto dw_out = ctx->needs_input_grad(7)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, d_out_fp16.ref(), ctx_ref, d_alpha_dw_out)
          : at::Tensor();
      d_out_fp16 = e113_lt::ScaledFp16Buf{};

      auto dqkv = attn_b1(
          d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len);
      d_context = at::Tensor();

      e113_lt::ScaledFp16Ref xn_ref{
          x_norm_fp16_d.const_data_ptr(), x_norm_fp16_d.size(0), 256, 256, x_norm_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_qkv = nullptr;
      const float* d_alpha_dw_qkv = nullptr;
      auto [dqkv_fp16, db_qkv] = e113_lt::pack_fp32_to_scaled_fp16(
          dqkv, ctx->needs_input_grad(6), anchor, kRoleAttnDqkv,
          w_qkv_ref.d_inv_s, &d_alpha_dx_qkv, xn_ref.d_inv_s, &d_alpha_dw_qkv);
      dqkv = at::Tensor();
      auto d_x_norm = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dqkv_fp16.ref(), w_qkv_ref, c10::nullopt, d_alpha_dx_qkv);
      auto dw_qkv = ctx->needs_input_grad(5)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dqkv_fp16.ref(), xn_ref, d_alpha_dw_qkv)
          : at::Tensor();
      dqkv_fp16 = e113_lt::ScaledFp16Buf{};

      auto [d_nodes_256, d_edges_total, dw_norm] = rms_split_bwd(
          d_x_norm, nodes_256, edges, w_norm, inv_rms, de);
      d_x_norm = at::Tensor();

      e113_lt::ScaledFp16Ref nodes_ref{
          nodes_fp16_d.const_data_ptr(), n_nodes, 1024, 1024, nodes_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_con = nullptr;
      const float* d_alpha_dw_con = nullptr;
      auto [dn256_fp16, db_con] = e113_lt::pack_fp32_to_scaled_fp16(
          d_nodes_256, ctx->needs_input_grad(3), anchor, kRoleAttnDn256,
          w_con_ref.d_inv_s, &d_alpha_dx_con, nodes_ref.d_inv_s, &d_alpha_dw_con);
      d_nodes_256 = at::Tensor();
      auto d_nodes_total = ctx->needs_input_grad(0)
          ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dn256_fp16.ref(), w_con_ref, dn, d_alpha_dx_con)
          : at::Tensor();
      auto dw_con = ctx->needs_input_grad(2)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dn256_fp16.ref(), nodes_ref, d_alpha_dw_con)
          : at::Tensor();

      variable_list out(21);
      out[0] = d_nodes_total;
      if (ctx->needs_input_grad(1)) out[1] = d_edges_total;
      out[2] = dw_con;
      out[3] = db_con;
      if (ctx->needs_input_grad(4)) out[4] = dw_norm;
      out[5] = dw_qkv;
      out[6] = db_qkv;
      out[7] = dw_out;
      out[8] = db_out;
      out[9] = dw_exp;
      out[10] = db_exp;
      return out;
    }

    const auto& nodes = s[0];
    const auto& edges = s[1];
    const auto& nodes_256 = s[2];
    const auto& x_norm = s[3];
    const auto& inv_rms = s[4];
    const auto& qkv = s[5];
    const auto& stats = s[6];
    const auto& context = s[7];
    const auto& nd = s[8];
    const auto& w_con = s[9];
    const auto& w_norm = s[10];
    const auto& w_qkv = s[11];
    const auto& w_out = s[12];
    const auto& w_exp = s[13];
    const auto& log_cutoff = s[14];
    const auto& row_ptr = s[15];
    const auto& csr_edges = s[16];
    const auto& center_order = s[17];

    auto dn = d_nodes_in.defined() ? d_nodes_in.contiguous() : at::zeros({n_nodes, 1024}, edges.options());
    auto de = d_edges_in.defined() ? d_edges_in.contiguous() : at::zeros_like(edges);

    const int dev_nc = edges.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev_nc);
    auto& ds = get_nc_dw_stream_state(dev_nc);
    const bool use_ds_mk2 = (mk2 == 1 && !x_norm.defined() && e113_lt::tf32_enabled());
    bool used_ds = false;

    at::Tensor dw_exp, db_exp;
    if (use_ds_mk2 && (ctx->needs_input_grad(9) || ctx->needs_input_grad(10))) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      e113_fused_tf32::record_stream_safe(dn, ds.node_stream);
      e113_fused_tf32::record_stream_safe(nd, ds.node_stream);
      std::tie(dw_exp, db_exp) = e113_lt::lt_linear_bwd_dw_db(
          dn, nd, ctx->needs_input_grad(9), ctx->needs_input_grad(10), col_sum_fp32);
      used_ds = true;
    }
    auto d_nd = e113_lt::lt_linear_bwd_dx(dn, w_exp);
    if (!use_ds_mk2) {
      std::tie(dw_exp, db_exp) = e113_lt::lt_linear_bwd_dw_db(
          dn, nd, ctx->needs_input_grad(9), ctx->needs_input_grad(10), col_sum_fp32);
    }

    at::Tensor d_out, dw_out, db_out, d_context, pre_xn_ephem;
    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      const bool need_wout = ctx->needs_input_grad(7);
      const bool need_bout = ctx->needs_input_grad(8);
      std::tie(d_context, d_out, db_out) = e113_fused_tf32::attn_out_join_dx_bwd(
          d_nd, de, w_out, /*write_dout_ephem=*/need_wout, /*need_db_out=*/need_bout, /*persist_dout=*/use_ds_mk2);
      d_nd = at::Tensor();
      const bool pre_mat_nc_qkv = use_ds_mk2 && ctx->needs_input_grad(5) && (nodes_256.size(0) + edges.size(0)) > 0;
      if (use_ds_mk2 && (need_wout || pre_mat_nc_qkv)) {
        C10_CUDA_CHECK(cudaEventRecord(ds.ev_a, main_stream.stream()));
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_a, 0));
        if (need_wout) {
          e113_fused_tf32::record_stream_safe(d_out, ds.node_stream);
          e113_fused_tf32::record_stream_safe(context, ds.node_stream);
          dw_out = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, context, true, false, col_sum_fp32));
        }
        if (pre_mat_nc_qkv) {
          e113_fused_tf32::record_stream_safe(nodes_256, ds.node_stream);
          e113_fused_tf32::record_stream_safe(edges, ds.node_stream);
          e113_fused_tf32::record_stream_safe(inv_rms, ds.node_stream);
          e113_fused_tf32::record_stream_safe(w_norm, ds.node_stream);
          pre_xn_ephem = e113_fused_tf32::rms_join_materialize_ephemeral(nodes_256, edges, inv_rms, w_norm, /*persist_alloc=*/true);
        }
        used_ds = true;
      } else if (need_wout) {
        dw_out = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_out, context, true, false, col_sum_fp32));
      }
      d_out = at::Tensor();
    } else if (mk2 >= 1) {
      std::tie(d_out, db_out) = join_rows_col_sum_w256(d_nd, de, ctx->needs_input_grad(8));
      auto [dw_o, db_unused] = e113_lt::lt_linear_bwd_dw_db(
          d_out, context, ctx->needs_input_grad(7), false, col_sum_fp32);
      (void)db_unused;
      dw_out = dw_o;
      d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
    } else {
      d_out = join_rows_w256(d_nd, de);
      std::tie(dw_out, db_out) = e113_lt::lt_linear_bwd_dw_db(
          d_out, context, ctx->needs_input_grad(7), ctx->needs_input_grad(8), col_sum_fp32);
      d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
    }

    at::Tensor dqkv, d_x_norm, dw_qkv, db_qkv;
    at::Tensor d_nodes_256, d_edges_total, dw_norm;
    if (mk2 >= 2) {
      std::tie(dqkv, db_qkv) = attn_b1_with_dbqkv(
          d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len, ctx->needs_input_grad(6));
      d_x_norm = e113_lt::lt_linear_bwd_dx(dqkv, w_qkv);
      auto [dw_q, db_q_unused] = e113_lt::lt_linear_bwd_dw_db(
          dqkv, x_norm, ctx->needs_input_grad(5), false, col_sum_fp32);
      (void)db_q_unused;
      dw_qkv = dw_q;
    } else if (mk2 == 1 && !x_norm.defined()) {
      dqkv = attn_b1(
          d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len);
      d_context = at::Tensor();
      const bool need_wqkv = ctx->needs_input_grad(5);
      const bool need_bqkv = ctx->needs_input_grad(6);
      if (use_ds_mk2 && need_wqkv) {
        C10_CUDA_CHECK(cudaEventRecord(ds.ev_b, main_stream.stream()));
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_b, 0));
        e113_fused_tf32::record_stream_safe(dqkv, ds.node_stream);
        at::Tensor xn_ephem;
        if (pre_xn_ephem.defined()) {
          xn_ephem = pre_xn_ephem;
          pre_xn_ephem = at::Tensor();
        } else {
          for (const auto& t : {nodes_256, edges, inv_rms, w_norm}) {
            e113_fused_tf32::record_stream_safe(t, ds.node_stream);
          }
          xn_ephem = e113_fused_tf32::rms_join_materialize_ephemeral(nodes_256, edges, inv_rms, w_norm);
        }
        std::tie(dw_qkv, db_qkv) = e113_lt::lt_linear_bwd_dw_db(dqkv, xn_ephem, true, need_bqkv, col_sum_fp32);
        used_ds = true;
      } else {
        if (need_wqkv) {
          auto xn_ephem = e113_fused_tf32::rms_join_materialize_ephemeral(nodes_256, edges, inv_rms, w_norm);
          dw_qkv = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dqkv, xn_ephem, true, false, col_sum_fp32));
        }
        if (need_bqkv) {
          db_qkv = col_sum_fp32(dqkv);
        }
      }
      if ((nodes_256.numel() == 0 || aligned16(nodes_256)) &&
          (edges.numel() == 0 || aligned16(edges)) &&
          aligned16(w_norm) &&
          (!de.defined() || de.numel() == 0 || aligned16(de))) {
        std::tie(d_nodes_256, d_edges_total, dw_norm) =
            e113_fused_tf32::attn_qkv_dx_rms_split_w256_bwd(
                dqkv, w_qkv, c10::nullopt, c10::nullopt,
                nodes_256, edges, inv_rms, w_norm, de,
                ctx->needs_input_grad(1), ctx->needs_input_grad(4));
      } else {
        d_x_norm = e113_lt::lt_linear_bwd_dx(dqkv, w_qkv);
      }
      dqkv = at::Tensor();
    } else {
      dqkv = attn_b1(
          d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
          n_nodes, n_gt128, n_gt64, n_gt32, max_len);
      d_x_norm = e113_lt::lt_linear_bwd_dx(dqkv, w_qkv);
      std::tie(dw_qkv, db_qkv) = e113_lt::lt_linear_bwd_dw_db(
          dqkv, x_norm, ctx->needs_input_grad(5), ctx->needs_input_grad(6), col_sum_fp32);
    }

    if (d_x_norm.defined()) {
      std::tie(d_nodes_256, d_edges_total, dw_norm) = rms_split_bwd(
          d_x_norm, nodes_256, edges, w_norm, inv_rms, de);
      d_x_norm = at::Tensor();
    }
    at::Tensor dw_con, db_con;
    if (use_ds_mk2 && (ctx->needs_input_grad(2) || ctx->needs_input_grad(3))) {
      C10_CUDA_CHECK(cudaEventRecord(ds.ev_c, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.ev_c, 0));
      e113_fused_tf32::record_stream_safe(d_nodes_256, ds.node_stream);
      e113_fused_tf32::record_stream_safe(nodes, ds.node_stream);
      std::tie(dw_con, db_con) = e113_lt::lt_linear_bwd_dw_db(
          d_nodes_256, nodes, ctx->needs_input_grad(2), ctx->needs_input_grad(3), col_sum_fp32);
      used_ds = true;
    }
    auto d_nodes_total = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_bwd_dx(d_nodes_256, w_con, dn)
        : at::Tensor();
    if (!use_ds_mk2) {
      std::tie(dw_con, db_con) = e113_lt::lt_linear_bwd_dw_db(
          d_nodes_256, nodes, ctx->needs_input_grad(2), ctx->needs_input_grad(3), col_sum_fp32);
    }
    if (used_ds) {
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_stream_safe(dw_exp, main_stream);
      e113_fused_tf32::record_stream_safe(db_exp, main_stream);
      e113_fused_tf32::record_stream_safe(dw_out, main_stream);
      e113_fused_tf32::record_stream_safe(dw_qkv, main_stream);
      e113_fused_tf32::record_stream_safe(db_qkv, main_stream);
      e113_fused_tf32::record_stream_safe(dw_con, main_stream);
      e113_fused_tf32::record_stream_safe(db_con, main_stream);
    }

    variable_list out(21);
    out[0] = d_nodes_total;
    if (ctx->needs_input_grad(1)) out[1] = d_edges_total;
    out[2] = dw_con;
    out[3] = db_con;
    if (ctx->needs_input_grad(4)) out[4] = dw_norm;
    out[5] = dw_qkv;
    out[6] = db_qkv;
    out[7] = dw_out;
    out[8] = db_out;
    out[9] = dw_exp;
    out[10] = db_exp;
    return out;
  }
};

class NCLocalAttention1QNode : public torch::autograd::Function<NCLocalAttention1QNode> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& nodes,        // 0
      const at::Tensor& edges,        // 1
      const at::Tensor& w_con,        // 2
      const at::Tensor& b_con,        // 3
      const at::Tensor& w_norm,       // 4
      const at::Tensor& w_qkv,        // 5
      const at::Tensor& b_qkv,        // 6
      const at::Tensor& w_out,        // 7
      const at::Tensor& b_out,        // 8
      const at::Tensor& w_exp,        // 9
      const at::Tensor& b_exp,        // 10
      const at::Tensor& log_cutoff,   // 11
      const at::Tensor& row_ptr,      // 12
      const at::Tensor& csr_edges,    // 13
      const at::Tensor& center_order, // 14
      double eps) {                   // 15
    ctx->set_materialize_grads(false);
    const int dev = nodes.get_device();
    const int64_t n_nodes = nodes.size(0);
    const int mk2 = active_nc_mk2_mode();

    if (mk2 == 2) {
      const void* anchor = w_con.const_data_ptr<float>();
      auto w_con_ref = e113_lt::get_cached_fp16_weight(w_con);
      auto w_q_ref = e113_lt::get_cached_fp16_weight(w_qkv.narrow(0, 0, 256));
      auto w_kv_ref = e113_lt::get_cached_fp16_weight(w_qkv.narrow(0, 256, 512));
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto w_exp_ref = e113_lt::get_cached_fp16_weight(w_exp);

      const float* d_alpha_con = nullptr;
      auto [nodes_fp16, unused_db0] = e113_lt::pack_fp32_to_scaled_fp16(
          nodes, /*need_dbias=*/false, anchor, kRoleAttnNodes, w_con_ref.d_inv_s, &d_alpha_con);
      (void)unused_db0;
      auto nodes_256 = e113_lt::lt_fp16_gemm_fwd_fp32(dev, nodes_fp16.ref(), w_con_ref, b_con, c10::nullopt, d_alpha_con);

      const float* d_alpha_kv = nullptr;
      auto [x_norm_fp16, inv_rms] = rms_join_fwd_scaled_fp16(
          nodes_256, edges, w_norm, eps, w_kv_ref.d_inv_s, &d_alpha_kv);
      auto q_nodes = e113_lt::lt_fp16_gemm_fwd_fp32(
          dev, x_norm_fp16.narrow_rows(0, n_nodes), w_q_ref, b_qkv.narrow(0, 0, 256));
      auto kv_all = e113_lt::lt_fp16_gemm_fwd_fp32(
          dev, x_norm_fp16.ref(), w_kv_ref, b_qkv.narrow(0, 256, 512), c10::nullopt, d_alpha_kv);

      auto [context_nodes, stats_1q] = attn_1q_fwd(
          q_nodes, kv_all, log_cutoff, row_ptr, csr_edges, center_order);

      const float* d_alpha_out = nullptr;
      auto [ctx_fp16, unused_db1] = e113_lt::pack_fp32_to_scaled_fp16(
          context_nodes, /*need_dbias=*/false, anchor, kRoleAttnCtx, w_out_ref.d_inv_s, &d_alpha_out);
      (void)unused_db1;
      context_nodes = at::Tensor();
      auto nd = e113_lt::lt_fp16_gemm_fwd_fp32(dev, ctx_fp16.ref(), w_out_ref, b_out, c10::nullopt, d_alpha_out);

      const float* d_alpha_exp = nullptr;
      auto [nd_fp16, unused_db2] = e113_lt::pack_fp32_to_scaled_fp16(
          nd, /*need_dbias=*/false, anchor, kRoleAttnNd, w_exp_ref.d_inv_s, &d_alpha_exp);
      (void)unused_db2;
      nd = at::Tensor();
      auto nodes_next = e113_lt::lt_fp16_gemm_fwd_fp32(dev, nd_fp16.ref(), w_exp_ref, b_exp, nodes, d_alpha_exp);

      ctx->save_for_backward({
          nodes_fp16.data, nodes_fp16.inv_s,
          edges, nodes_256,
          x_norm_fp16.data, x_norm_fp16.inv_s, inv_rms,
          q_nodes, kv_all, stats_1q,
          ctx_fp16.data, ctx_fp16.inv_s,
          nd_fp16.data, nd_fp16.inv_s,
          w_con, w_norm, w_qkv, w_out, w_exp,
          log_cutoff, row_ptr, csr_edges, center_order});
      ctx->saved_data["mk2"] = 2;
      ctx->saved_data["n_nodes"] = n_nodes;
      return nodes_next;
    }

    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      auto nodes_256 = e113_lt::lt_linear_fwd(nodes, w_con, b_con);
      auto inv_rms = e113_fused_tf32::rms_inv_join_w256_fwd(nodes_256, edges, eps);
      auto q_nodes = e113_fused_tf32::attn_qkv_rms_join_fwd(
          nodes_256, edges, inv_rms, w_norm, w_qkv.narrow(0, 0, 256), b_qkv.narrow(0, 0, 256), n_nodes);
      auto kv_all = e113_fused_tf32::attn_qkv_rms_join_fwd(
          nodes_256, edges, inv_rms, w_norm, w_qkv.narrow(0, 256, 512), b_qkv.narrow(0, 256, 512));
      auto [context_nodes, stats_1q] = attn_1q_fwd(
          q_nodes, kv_all, log_cutoff, row_ptr, csr_edges, center_order);
      auto nd = e113_lt::lt_linear_fwd(context_nodes, w_out, b_out);
      auto nodes_next = e113_lt::lt_linear_fwd(nd, w_exp, b_exp, nodes);

      ctx->save_for_backward({
          nodes, edges, nodes_256, at::Tensor(), inv_rms, q_nodes, kv_all, stats_1q,
          context_nodes, nd, w_con, w_norm, w_qkv, w_out, w_exp,
          log_cutoff, row_ptr, csr_edges, center_order});
      ctx->saved_data["mk2"] = 1;
      ctx->saved_data["n_nodes"] = n_nodes;
      return nodes_next;
    }

    auto nodes_256 = e113_lt::lt_linear_fwd(nodes, w_con, b_con);
    auto [x_norm, inv_rms] = rms_join_fwd(nodes_256, edges, w_norm, eps);
    auto q_nodes = e113_lt::lt_linear_fwd(
        x_norm.narrow(0, 0, n_nodes), w_qkv.narrow(0, 0, 256), b_qkv.narrow(0, 0, 256));
    auto kv_all = e113_lt::lt_linear_fwd(
        x_norm, w_qkv.narrow(0, 256, 512), b_qkv.narrow(0, 256, 512));
    auto [context_nodes, stats_1q] = attn_1q_fwd(
        q_nodes, kv_all, log_cutoff, row_ptr, csr_edges, center_order);
    auto nd = e113_lt::lt_linear_fwd(context_nodes, w_out, b_out);
    at::Tensor nodes_next;
    if (e113_lt::tf32_enabled()) {
      nodes_next = e113_lt::lt_linear_fwd(nd, w_exp, b_exp, nodes);
    } else {
      auto raw_exp = at::mm(nd, w_exp.t());
      nodes_next = bias_residual_inplace(raw_exp, b_exp, nodes);
    }

    ctx->save_for_backward({
        nodes, edges, nodes_256, x_norm, inv_rms, q_nodes, kv_all, stats_1q,
        context_nodes, nd, w_con, w_norm, w_qkv, w_out, w_exp,
        log_cutoff, row_ptr, csr_edges, center_order});
    ctx->saved_data["mk2"] = mk2;
    ctx->saved_data["n_nodes"] = n_nodes;
    return nodes_next;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_nodes_in = grads[0];
    if (!d_nodes_in.defined()) {
      return variable_list(16);
    }
    const auto s = ctx->get_saved_variables();
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    auto dn = d_nodes_in.contiguous();

    if (mk2 == 2) {
      const auto& nodes_fp16_d = s[0];
      const auto& nodes_inv_s = s[1];
      const auto& edges = s[2];
      const auto& nodes_256 = s[3];
      const auto& x_norm_fp16_d = s[4];
      const auto& x_norm_inv_s = s[5];
      const auto& inv_rms = s[6];
      const auto& q_nodes = s[7];
      const auto& kv_all = s[8];
      const auto& stats_1q = s[9];
      const auto& ctx_fp16_d = s[10];
      const auto& ctx_inv_s = s[11];
      const auto& nd_fp16_d = s[12];
      const auto& nd_inv_s = s[13];
      const auto& w_con = s[14];
      const auto& w_norm = s[15];
      const auto& w_qkv = s[16];
      const auto& w_out = s[17];
      const auto& w_exp = s[18];
      const auto& log_cutoff = s[19];
      const auto& row_ptr = s[20];
      const auto& csr_edges = s[21];
      const auto& center_order = s[22];

      const int dev = edges.get_device();
      const void* anchor = w_con.const_data_ptr<float>();
      auto w_exp_ref = e113_lt::get_cached_fp16_weight(w_exp);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto w_q_ref = e113_lt::get_cached_fp16_weight(w_qkv.narrow(0, 0, 256));
      auto w_kv_ref = e113_lt::get_cached_fp16_weight(w_qkv.narrow(0, 256, 512));
      auto w_con_ref = e113_lt::get_cached_fp16_weight(w_con);

      e113_lt::ScaledFp16Ref nd_ref{nd_fp16_d.const_data_ptr(), n_nodes, 256, 256, nd_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_exp = nullptr;
      const float* d_alpha_dw_exp = nullptr;
      auto [dn_fp16, db_exp] = e113_lt::pack_fp32_to_scaled_fp16(
          dn, ctx->needs_input_grad(10), anchor, kRoleAttnDn,
          w_exp_ref.d_inv_s, &d_alpha_dx_exp, nd_ref.d_inv_s, &d_alpha_dw_exp);
      auto d_nd = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dn_fp16.ref(), w_exp_ref, c10::nullopt, d_alpha_dx_exp);
      auto dw_exp = ctx->needs_input_grad(9)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dn_fp16.ref(), nd_ref, d_alpha_dw_exp)
          : at::Tensor();
      dn_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref ctx_ref{ctx_fp16_d.const_data_ptr(), n_nodes, 256, 256, ctx_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_out = nullptr;
      const float* d_alpha_dw_out = nullptr;
      auto [dnd_fp16, db_out] = e113_lt::pack_fp32_to_scaled_fp16(
          d_nd, ctx->needs_input_grad(8), anchor, kRoleAttnDOut,
          w_out_ref.d_inv_s, &d_alpha_dx_out, ctx_ref.d_inv_s, &d_alpha_dw_out);
      d_nd = at::Tensor();
      auto d_context = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dnd_fp16.ref(), w_out_ref, c10::nullopt, d_alpha_dx_out);
      auto dw_out = ctx->needs_input_grad(7)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dnd_fp16.ref(), ctx_ref, d_alpha_dw_out)
          : at::Tensor();
      dnd_fp16 = e113_lt::ScaledFp16Buf{};

      auto [dq_nodes, dkv_all] = attn_1q_b1(
          d_context, q_nodes, kv_all, log_cutoff, stats_1q, row_ptr, csr_edges, center_order);
      d_context = at::Tensor();

      const bool need_wqkv = ctx->needs_input_grad(5);
      const bool need_bqkv = ctx->needs_input_grad(6);
      e113_lt::ScaledFp16Buf xn_buf{x_norm_fp16_d, x_norm_inv_s};
      auto xn_all_ref = xn_buf.ref();
      auto xn_nodes_ref = xn_buf.narrow_rows(0, n_nodes);

      const float* d_alpha_dx_kv = nullptr;
      const float* d_alpha_dw_kv = nullptr;
      auto [dkv_fp16, db_kv] = e113_lt::pack_fp32_to_scaled_fp16(
          dkv_all, need_bqkv, anchor, kRoleAttn1QDkv,
          w_kv_ref.d_inv_s, &d_alpha_dx_kv, xn_all_ref.d_inv_s, &d_alpha_dw_kv);
      dkv_all = at::Tensor();
      auto d_x_norm = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dkv_fp16.ref(), w_kv_ref, c10::nullopt, d_alpha_dx_kv);

      const float* d_alpha_dx_q = nullptr;
      const float* d_alpha_dw_q = nullptr;
      auto [dq_fp16, db_q] = e113_lt::pack_fp32_to_scaled_fp16(
          dq_nodes, need_bqkv, anchor, kRoleAttn1QDq,
          w_q_ref.d_inv_s, &d_alpha_dx_q, xn_nodes_ref.d_inv_s, &d_alpha_dw_q);
      dq_nodes = at::Tensor();
      auto dxn_nodes = d_x_norm.narrow(0, 0, n_nodes);
      TORCH_CHECK(
          e113_lt::lt_fp16_gemm_bwd_dx_fp32_out_impl(dev, dq_fp16.ref(), w_q_ref, dxn_nodes, dxn_nodes, d_alpha_dx_q),
          "1Q dq dX accumulate failed");

      at::Tensor dw_qkv;
      if (need_wqkv) {
        dw_qkv = at::empty_like(w_qkv);
        auto dw_q_view = dw_qkv.narrow(0, 0, 256);
        auto dw_kv_view = dw_qkv.narrow(0, 256, 512);
        TORCH_CHECK(
            e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, dq_fp16.ref(), xn_nodes_ref, dw_q_view, false, d_alpha_dw_q),
            "1Q dw_q failed");
        TORCH_CHECK(
            e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, dkv_fp16.ref(), xn_all_ref, dw_kv_view, false, d_alpha_dw_kv),
            "1Q dw_kv failed");
      }
      dq_fp16 = e113_lt::ScaledFp16Buf{};
      dkv_fp16 = e113_lt::ScaledFp16Buf{};
      at::Tensor db_qkv = need_bqkv ? at::cat({db_q, db_kv}, 0) : at::Tensor();

      auto [d_nodes_256, d_edges_total, dw_norm] = rms_split_bwd(
          d_x_norm, nodes_256, edges, w_norm, inv_rms, c10::nullopt);
      d_x_norm = at::Tensor();

      e113_lt::ScaledFp16Ref nodes_ref{
          nodes_fp16_d.const_data_ptr(), n_nodes, 1024, 1024, nodes_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx_con = nullptr;
      const float* d_alpha_dw_con = nullptr;
      auto [dn256_fp16, db_con] = e113_lt::pack_fp32_to_scaled_fp16(
          d_nodes_256, ctx->needs_input_grad(3), anchor, kRoleAttnDn256,
          w_con_ref.d_inv_s, &d_alpha_dx_con, nodes_ref.d_inv_s, &d_alpha_dw_con);
      d_nodes_256 = at::Tensor();
      auto d_nodes_total = ctx->needs_input_grad(0)
          ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dn256_fp16.ref(), w_con_ref, dn, d_alpha_dx_con)
          : at::Tensor();
      auto dw_con = ctx->needs_input_grad(2)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dn256_fp16.ref(), nodes_ref, d_alpha_dw_con)
          : at::Tensor();

      variable_list out(16);
      out[0] = d_nodes_total;
      if (ctx->needs_input_grad(1)) out[1] = d_edges_total;
      out[2] = dw_con;
      out[3] = db_con;
      if (ctx->needs_input_grad(4)) out[4] = dw_norm;
      out[5] = dw_qkv;
      out[6] = db_qkv;
      out[7] = dw_out;
      out[8] = db_out;
      out[9] = dw_exp;
      out[10] = db_exp;
      return out;
    }

    const auto& nodes = s[0];
    const auto& edges = s[1];
    const auto& nodes_256 = s[2];
    const auto& x_norm = s[3];
    const auto& inv_rms = s[4];
    const auto& q_nodes = s[5];
    const auto& kv_all = s[6];
    const auto& stats_1q = s[7];
    const auto& context_nodes = s[8];
    const auto& nd = s[9];
    const auto& w_con = s[10];
    const auto& w_norm = s[11];
    const auto& w_qkv = s[12];
    const auto& w_out = s[13];
    const auto& w_exp = s[14];
    const auto& log_cutoff = s[15];
    const auto& row_ptr = s[16];
    const auto& csr_edges = s[17];
    const auto& center_order = s[18];

    auto d_nd = e113_lt::lt_linear_bwd_dx(dn, w_exp);
    auto [dw_exp, db_exp] = e113_lt::lt_linear_bwd_dw_db(
        dn, nd, ctx->needs_input_grad(9), ctx->needs_input_grad(10), col_sum_fp32);

    auto d_context = e113_lt::lt_linear_bwd_dx(d_nd, w_out);
    auto [dw_out, db_out] = e113_lt::lt_linear_bwd_dw_db(
        d_nd, context_nodes, ctx->needs_input_grad(7), ctx->needs_input_grad(8), col_sum_fp32);

    auto [dq_nodes, dkv_all] = attn_1q_b1(
        d_context, q_nodes, kv_all, log_cutoff, stats_1q, row_ptr, csr_edges, center_order);
    auto w_q = w_qkv.narrow(0, 0, 256);
    auto w_kv = w_qkv.narrow(0, 256, 512);

    at::Tensor dw_qkv;
    at::Tensor db_qkv;
    const bool need_wqkv = ctx->needs_input_grad(5);
    const bool need_bqkv = ctx->needs_input_grad(6);
    if (mk2 == 1 && !x_norm.defined() && e113_lt::tf32_enabled() &&
        aligned16(dq_nodes) && aligned16(dkv_all) &&
        (nodes_256.numel() == 0 || aligned16(nodes_256)) &&
        (edges.numel() == 0 || aligned16(edges)) && aligned16(w_norm)) {
      if (need_wqkv) {
        auto dw_q = e113_lt::lt_rms_join_bwd_dw(dq_nodes, nodes_256, edges, inv_rms, w_norm, n_nodes);
        auto dw_kv = e113_lt::lt_rms_join_bwd_dw(dkv_all, nodes_256, edges, inv_rms, w_norm);
        dw_qkv = at::cat({dw_q, dw_kv}, 0);
      }
      if (need_bqkv) {
        db_qkv = at::cat({col_sum_fp32(dq_nodes), col_sum_fp32(dkv_all)}, 0);
      }
    } else {
      at::Tensor xn_1q = (need_wqkv && !x_norm.defined())
          ? e113_fused_tf32::rms_join_materialize_ephemeral(nodes_256, edges, inv_rms, w_norm)
          : x_norm;
      if (e113_lt::tf32_enabled() && need_wqkv) {
        dw_qkv = at::empty_like(w_qkv);
        auto dw_q_view = dw_qkv.narrow(0, 0, 256);
        auto dw_kv_view = dw_qkv.narrow(0, 256, 512);
        bool ok_q = e113_lt::lt_linear_bwd_dw_db_out_impl(dq_nodes, xn_1q.narrow(0, 0, n_nodes), dw_q_view, nullptr);
        bool ok_kv = e113_lt::lt_linear_bwd_dw_db_out_impl(dkv_all, xn_1q, dw_kv_view, nullptr);
        if (!ok_q || !ok_kv) {
          dw_qkv = at::cat({at::mm(dq_nodes.t(), xn_1q.narrow(0, 0, n_nodes)), at::mm(dkv_all.t(), xn_1q)}, 0);
        }
        if (need_bqkv) {
          db_qkv = at::cat({col_sum_fp32(dq_nodes), col_sum_fp32(dkv_all)}, 0);
        }
      } else {
        if (need_wqkv) {
          dw_qkv = at::cat({at::mm(dq_nodes.t(), xn_1q.narrow(0, 0, n_nodes)), at::mm(dkv_all.t(), xn_1q)}, 0);
        }
        if (need_bqkv) {
          db_qkv = at::cat({col_sum_fp32(dq_nodes), col_sum_fp32(dkv_all)}, 0);
        }
      }
    }

    at::Tensor d_nodes_256, d_edges_total, dw_norm;
    if (mk2 == 1 && !x_norm.defined() && e113_lt::tf32_enabled() &&
        (nodes_256.numel() == 0 || aligned16(nodes_256)) &&
        (edges.numel() == 0 || aligned16(edges)) &&
        aligned16(w_norm)) {
      std::tie(d_nodes_256, d_edges_total, dw_norm) =
          e113_fused_tf32::attn_qkv_dx_rms_split_w256_bwd(
              dkv_all, w_kv, dq_nodes, w_q,
              nodes_256, edges, inv_rms, w_norm, at::Tensor(),
              ctx->needs_input_grad(1), ctx->needs_input_grad(4));
    } else {
      auto d_x_norm = e113_lt::lt_linear_bwd_dx(dkv_all, w_kv);
      d_x_norm.narrow(0, 0, n_nodes).addmm_(dq_nodes, w_q);
      std::tie(d_nodes_256, d_edges_total, dw_norm) = rms_split_bwd(
          d_x_norm, nodes_256, edges, w_norm, inv_rms, c10::nullopt);
    }
    auto d_nodes_total = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_bwd_dx(d_nodes_256, w_con, dn)
        : at::Tensor();
    auto [dw_con, db_con] = e113_lt::lt_linear_bwd_dw_db(
        d_nodes_256, nodes, ctx->needs_input_grad(2), ctx->needs_input_grad(3), col_sum_fp32);

    variable_list out(16);
    out[0] = d_nodes_total;
    if (ctx->needs_input_grad(1)) out[1] = d_edges_total;
    out[2] = dw_con;
    out[3] = db_con;
    if (ctx->needs_input_grad(4)) out[4] = dw_norm;
    out[5] = dw_qkv;
    out[6] = db_qkv;
    out[7] = dw_out;
    out[8] = db_out;
    out[9] = dw_exp;
    out[10] = db_exp;
    return out;
  }
};

std::tuple<at::Tensor, at::Tensor> nc_local_attention_full_autograd(
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const at::Tensor& w_con,
    const at::Tensor& b_con,
    const at::Tensor& w_norm,
    const at::Tensor& w_qkv,
    const at::Tensor& b_qkv,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& w_exp,
    const at::Tensor& b_exp,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    double eps,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t max_len_gt64) {
  auto outs = NCLocalAttentionFullNode::apply(
      nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
      log_cutoff, row_ptr, csr_edges, center_order,
      eps, n_gt128, n_gt64, n_gt32, max_len, max_len_gt64);
  return {outs[0], outs[1]};
}

at::Tensor nc_local_attention_1q_autograd(
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const at::Tensor& w_con,
    const at::Tensor& b_con,
    const at::Tensor& w_norm,
    const at::Tensor& w_qkv,
    const at::Tensor& b_qkv,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& w_exp,
    const at::Tensor& b_exp,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    double eps) {
  return NCLocalAttention1QNode::apply(
      nodes, edges, w_con, b_con, w_norm, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
      log_cutoff, row_ptr, csr_edges, center_order, eps);
}

// =============================================================================
// 5. Pure C++ TF32 Fused FFN (Edge + Node), ReverseFusion MLP, and Bias-Linear
// =============================================================================
__device__ __forceinline__ float nc_sig(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float nc_silu_f(float x) {
  return __fmul_rn(x, nc_sig(x));
}

__device__ __forceinline__ float nc_silu_b(float dy, float x) {
  const float s = nc_sig(x);
  return __fmul_rn(__fmul_rn(dy, s), __fmaf_rn(x, __fsub_rn(1.0f, s), 1.0f));
}

__global__ __launch_bounds__(256) void nc_silu_fwd_vec4_kernel(
    const float4* __restrict__ x4,
    float4* __restrict__ out4,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const float4 v = x4[idx];
  out4[idx] = make_float4(nc_silu_f(v.x), nc_silu_f(v.y), nc_silu_f(v.z), nc_silu_f(v.w));
}

__global__ __launch_bounds__(256) void nc_silu_bwd_vec4_kernel(
    const float4* __restrict__ dy4,
    const float4* __restrict__ x4,
    float4* __restrict__ dx4,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const float4 dy = dy4[idx];
  const float4 x = x4[idx];
  dx4[idx] = make_float4(nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y), nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
}

__global__ __launch_bounds__(256) void nc_historical_gate_fwd_vec4_kernel(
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
      __fmul_rn(v.x, nc_sig(g.x)),
      __fmul_rn(v.y, nc_sig(g.y)),
      __fmul_rn(v.z, nc_sig(g.z)),
      __fmul_rn(v.w, nc_sig(g.w)));
}

__global__ __launch_bounds__(256) void nc_historical_gate_bwd_vec4_kernel(
    const float4* __restrict__ dy4,
    const float4* __restrict__ proj4,
    float4* __restrict__ dproj4,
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
  const float4 dy = dy4[idx];
  const float sx = nc_sig(g.x);
  const float sy = nc_sig(g.y);
  const float sz = nc_sig(g.z);
  const float sw = nc_sig(g.w);
  dproj4[base4] = make_float4(
      __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
  dproj4[base4 + h_vec4] = make_float4(
      __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
      __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
      __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
      __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
}

__global__ __launch_bounds__(256) void nc_silu_bwd_w256_partials_kernel(
    const float4* __restrict__ dy4,
    const float4* __restrict__ x4,
    float4* __restrict__ dx4,
    float4* __restrict__ partials4,
    int rows,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int split = blockIdx.x;
  const int row_begin = split * rows_per_split;
  const int row_end = min(rows, row_begin + rows_per_split);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = row_begin + ty; r < row_end; r += 4) {
    const int64_t off = static_cast<int64_t>(r) * 64 + tx;
    const float4 dy = dy4[off];
    const float4 x = x4[off];
    const float4 dp = make_float4(
        nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y),
        nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
    dx4[off] = dp;
    acc = f4_add(acc, dp);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(split) * 64 + tx] =
        f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
  }
}

__global__ __launch_bounds__(256) void nc_historical_gate_bwd_partials_kernel(
    const float4* __restrict__ dy4,
    const float4* __restrict__ proj4,
    float4* __restrict__ dproj4,
    float4* __restrict__ partials4,
    int rows,
    int h_vec4,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int c4 = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = split * rows_per_split;
  const int row_end = min(rows, row_begin + rows_per_split);

  float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < h_vec4) {
    for (int r = row_begin + ty; r < row_end; r += 4) {
      const int64_t base4 = static_cast<int64_t>(r) * (2 * h_vec4) + c4;
      const float4 v = proj4[base4];
      const float4 g = proj4[base4 + h_vec4];
      const float4 dy = dy4[static_cast<int64_t>(r) * h_vec4 + c4];
      const float sx = nc_sig(g.x);
      const float sy = nc_sig(g.y);
      const float sz = nc_sig(g.z);
      const float sw = nc_sig(g.w);
      const float4 dv = make_float4(
          __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy),
          __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
      const float4 dg = make_float4(
          __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
      dproj4[base4] = dv;
      dproj4[base4 + h_vec4] = dg;
      acc_v = f4_add(acc_v, dv);
      acc_g = f4_add(acc_g, dg);
    }
  }
  __shared__ float4 smem_v[4][64];
  __shared__ float4 smem_g[4][64];
  smem_v[ty][tx] = acc_v;
  smem_g[ty][tx] = acc_g;
  __syncthreads();
  if (ty == 0 && c4 < h_vec4) {
    const int64_t p_base = static_cast<int64_t>(split) * (2 * h_vec4);
    partials4[p_base + c4] =
        f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
    partials4[p_base + h_vec4 + c4] =
        f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
  }
}

__global__ __launch_bounds__(128) void nc_rms_fwd_w256_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    float4* __restrict__ out4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  const int tx = threadIdx.x;  // 0..31
  const int ty = threadIdx.y;  // 0..3
  const int r = blockIdx.x * 4 + ty;
  if (r >= rows) return;
  const int64_t base = static_cast<int64_t>(r) * 64;
  const float4 a = x4[base + tx];
  const float4 b = x4[base + 32 + tx];
  float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
  sq = __fmaf_rn(b.x, b.x, __fmaf_rn(b.y, b.y, __fmaf_rn(b.z, b.z, __fmaf_rn(b.w, b.w, sq))));
  sq = warp_reduce_sum(sq);
  const float inv = rsqrtf(__fmaf_rn(sq, 1.0f / 256.0f, eps));
  if (tx == 0) inv_rms[r] = inv;
  out4[base + tx]      = f4_mul(f4_scale(a, inv), w4[tx]);
  out4[base + 32 + tx] = f4_mul(f4_scale(b, inv), w4[32 + tx]);
}

__global__ __launch_bounds__(256) void nc_rms_fwd_w1024_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    float4* __restrict__ out4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  __shared__ float sWarp[8];
  const int tx = threadIdx.x;  // 0..255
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
    for (int d = 4; d >= 1; d >>= 1) {
      v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, d));
    }
    if (tx == 0) {
      const float inv = rsqrtf(__fmaf_rn(v, 1.0f / 1024.0f, eps));
      sWarp[0] = inv;
      inv_rms[r] = inv;
    }
  }
  __syncthreads();
  out4[off] = f4_mul(f4_scale(a, sWarp[0]), w4[tx]);
}

__global__ __launch_bounds__(256) void nc_rms_bwd_res_w256_partials_kernel(
    const float4* __restrict__ grad_norm4,
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ skip_dy4,
    int rows,
    float4* __restrict__ dx4,
    float4* __restrict__ partials4,
    uint32_t* __restrict__ retire_dw = nullptr,
    float4* __restrict__ dw4 = nullptr,
    float4* __restrict__ partials_db4 = nullptr,
    uint32_t* __restrict__ retire_db = nullptr,
    float4* __restrict__ db4 = nullptr) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
  const float4 g4 = w4[tx];
  float4 acc_dg = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_db = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

  const bool want_dw = (partials4 != nullptr || dw4 != nullptr);
  const bool want_db = (partials_db4 != nullptr || db4 != nullptr);
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xv4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float dot = 0.0f;
    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * 64 + tx;
      dy4 = grad_norm4[off];
      xv4 = x4[off];
      inv = inv_rms[r];
      const float ux = __fmul_rn(dy4.x, xv4.x);
      const float uy = __fmul_rn(dy4.y, xv4.y);
      const float uz = __fmul_rn(dy4.z, xv4.z);
      const float uw = __fmul_rn(dy4.w, xv4.w);
      if (want_dw) {
        acc_dg.x = __fadd_rn(acc_dg.x, __fmul_rn(ux, inv));
        acc_dg.y = __fadd_rn(acc_dg.y, __fmul_rn(uy, inv));
        acc_dg.z = __fadd_rn(acc_dg.z, __fmul_rn(uz, inv));
        acc_dg.w = __fadd_rn(acc_dg.w, __fmul_rn(uw, inv));
      }
      dot = __fadd_rn(__fadd_rn(__fmul_rn(ux, g4.x), __fmul_rn(uy, g4.y)),
                      __fadd_rn(__fmul_rn(uz, g4.z), __fmul_rn(uw, g4.w)));
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot = __fadd_rn(dot, __shfl_down_sync(kFullMask, dot, delta));
    }
    if ((tx & 31) == 0) warp_dots[ty][tx >> 5] = dot;
    __syncthreads();
    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * 64 + tx;
      const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), __fmul_rn(inv, inv));
      const float4 sk = skip_dy4[off];
      if (want_db) acc_db = f4_add(acc_db, sk);
      dx4[off] = make_float4(
          __fadd_rn(sk.x, __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(xv4.x, c2))),
          __fadd_rn(sk.y, __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(xv4.y, c2))),
          __fadd_rn(sk.z, __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(xv4.z, c2))),
          __fadd_rn(sk.w, __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(xv4.w, c2))));
    }
    __syncthreads();
  }
  if (want_dw) {
    __shared__ float4 smem_dg[4][64];
    smem_dg[ty][tx] = acc_dg;
    __syncthreads();
    if (ty == 0) {
      const float4 s_dg = f4_add(f4_add(smem_dg[0][tx], smem_dg[1][tx]), f4_add(smem_dg[2][tx], smem_dg[3][tx]));
      if (partials4 != nullptr) {
        partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = s_dg;
        if (retire_dw != nullptr) __threadfence();
      } else if (dw4 != nullptr) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(dw4), tx, s_dg);
      }
    }
    if (partials4 != nullptr && retire_dw != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dw4, retire_dw);
    }
  }
  if (want_db) {
    __shared__ float4 smem_db[4][64];
    smem_db[ty][tx] = acc_db;
    __syncthreads();
    if (ty == 0) {
      const float4 s_db = f4_add(f4_add(smem_db[0][tx], smem_db[1][tx]), f4_add(smem_db[2][tx], smem_db[3][tx]));
      if (partials_db4 != nullptr) {
        partials_db4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = s_db;
        if (retire_db != nullptr) __threadfence();
      } else if (db4 != nullptr) {
        e113_lt::f4_atomic_add(reinterpret_cast<float*>(db4), tx, s_db);
      }
    }
    if (partials_db4 != nullptr && retire_db != nullptr) {
      e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials_db4, db4, retire_db);
    }
  }
}

__global__ __launch_bounds__(256) void nc_rms_bwd_res_w1024_partials_kernel(
    const float4* __restrict__ grad_norm4,
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ skip_dy4,
    int rows,
    float4* __restrict__ dx4,
    float4* __restrict__ partials4,
    uint32_t* __restrict__ retire_dw = nullptr,
    float4* __restrict__ dw4 = nullptr,
    float4* __restrict__ partials_db4 = nullptr,
    uint32_t* __restrict__ retire_db = nullptr,
    float4* __restrict__ db4 = nullptr) {
  const int tx = threadIdx.x;  // 0..255
  const float4 g4 = w4[tx];
  float4 acc_dg = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_db = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float warp_dots[8];
  const bool want_dw = (partials4 != nullptr || dw4 != nullptr);
  const bool want_db = (partials_db4 != nullptr || db4 != nullptr);

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const int64_t off = static_cast<int64_t>(r) * 256 + tx;
    const float4 dy4 = grad_norm4[off];
    const float4 xv4 = x4[off];
    const float inv = inv_rms[r];
    const float ux = __fmul_rn(dy4.x, xv4.x);
    const float uy = __fmul_rn(dy4.y, xv4.y);
    const float uz = __fmul_rn(dy4.z, xv4.z);
    const float uw = __fmul_rn(dy4.w, xv4.w);
    if (want_dw) {
      acc_dg.x = __fadd_rn(acc_dg.x, __fmul_rn(ux, inv));
      acc_dg.y = __fadd_rn(acc_dg.y, __fmul_rn(uy, inv));
      acc_dg.z = __fadd_rn(acc_dg.z, __fmul_rn(uz, inv));
      acc_dg.w = __fadd_rn(acc_dg.w, __fmul_rn(uw, inv));
    }
    float dot = __fadd_rn(__fadd_rn(__fmul_rn(ux, g4.x), __fmul_rn(uy, g4.y)),
                          __fadd_rn(__fmul_rn(uz, g4.z), __fmul_rn(uw, g4.w)));
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot = __fadd_rn(dot, __shfl_down_sync(kFullMask, dot, delta));
    }
    if ((tx & 31) == 0) warp_dots[tx >> 5] = dot;
    __syncthreads();
    if (tx < 32) {
      float v = (tx < 8) ? warp_dots[tx] : 0.0f;
      #pragma unroll
      for (int d = 4; d >= 1; d >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, d));
      }
      if (tx == 0) warp_dots[0] = v;
    }
    __syncthreads();
    const float total_dot = warp_dots[0];
    const float c2 = __fmul_rn(__fmul_rn(total_dot, __fmul_rn(inv, 1.0f / 1024.0f)), __fmul_rn(inv, inv));
    const float4 sk = skip_dy4[off];
    if (want_db) acc_db = f4_add(acc_db, sk);
    dx4[off] = make_float4(
        __fadd_rn(sk.x, __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(xv4.x, c2))),
        __fadd_rn(sk.y, __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(xv4.y, c2))),
        __fadd_rn(sk.z, __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(xv4.z, c2))),
        __fadd_rn(sk.w, __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(xv4.w, c2))));
    __syncthreads();
  }
  if (partials4 != nullptr) {
    partials4[static_cast<int64_t>(blockIdx.x) * 256 + tx] = acc_dg;
    if (retire_dw != nullptr) {
      __threadfence();
      e113_lt::finish_colsum_partials_if_last_cta(tx, gridDim.x, 256, partials4, dw4, retire_dw);
    }
  } else if (dw4 != nullptr && static_cast<int>(blockIdx.x) < rows) {
    e113_lt::f4_atomic_add(reinterpret_cast<float*>(dw4), tx, acc_dg);
  }
  if (partials_db4 != nullptr) {
    partials_db4[static_cast<int64_t>(blockIdx.x) * 256 + tx] = acc_db;
    if (retire_db != nullptr) {
      __threadfence();
      e113_lt::finish_colsum_partials_if_last_cta(tx, gridDim.x, 256, partials_db4, db4, retire_db);
    }
  } else if (db4 != nullptr && static_cast<int>(blockIdx.x) < rows) {
    e113_lt::f4_atomic_add(reinterpret_cast<float*>(db4), tx, acc_db);
  }
}

std::tuple<at::Tensor, at::Tensor> nc_rms_fwd_fast(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto out = at::empty_like(x);
  auto inv = at::empty({rows}, x.options());
  if (rows == 0) return {out, inv};
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  if (cols == 256) {
    nc_rms_fwd_w256_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(32, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
        inv.mutable_data_ptr<float>(),
        static_cast<int>(rows),
        static_cast<float>(eps));
  } else {
    TORCH_CHECK(cols == 1024, "nc_rms_fwd_fast supports cols 256 or 1024");
    nc_rms_fwd_w1024_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
        inv.mutable_data_ptr<float>(),
        static_cast<int>(rows),
        static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, inv};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> nc_rms_bwd_res_with_db(
    const at::Tensor& d_normed,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    const at::Tensor& skip_dy,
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
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int mk2 = active_nc_mk2_mode();
  const bool atomic_mode = false;
  const bool singlepass = (mk2 >= 2 && (need_dw || need_db));
  auto dw = need_dw ? at::empty_like(w) : at::Tensor();
  auto db = need_db ? (atomic_mode ? at::zeros_like(w) : at::empty_like(w)) : at::Tensor();

  if (cols == 256) {
    const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + (atomic_mode ? 31 : 15)) / (atomic_mode ? 32 : 16))), max_ctas);
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      float4* stream_partials = arena.get_stream_partials_ptr(dev, stream.stream());
      nc_rms_bwd_res_w256_partials_kernel<<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(d_normed.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(skip_dy.const_data_ptr<float>()),
          static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          need_dw ? stream_partials : nullptr,
          need_dw ? arena.alloc_retire_slot() : nullptr,
          need_dw ? reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()) : nullptr,
          need_db ? (stream_partials + 256 * 256) : nullptr,
          need_db ? arena.alloc_retire_slot() : nullptr,
          need_db ? reinterpret_cast<float4*>(db.mutable_data_ptr<float>()) : nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* scratch_p4 = (need_dw || need_db)
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
          : nullptr;
      float4* dw_p4 = need_dw ? scratch_p4 : nullptr;
      float4* db_p4 = need_db ? (scratch_p4 + (need_dw ? num_ctas * 64 : 0)) : nullptr;
      nc_rms_bwd_res_w256_partials_kernel<<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(d_normed.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(skip_dy.const_data_ptr<float>()),
          static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          dw_p4, nullptr, nullptr,
          db_p4, nullptr, nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_dw) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            dw_p4, num_ctas, 64, 0, 64,
            reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), false, stream.stream());
      }
      if (need_db) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            db_p4, num_ctas, 64, 0, 64,
            reinterpret_cast<float4*>(db.mutable_data_ptr<float>()), false, stream.stream());
      }
    }
  } else {
    TORCH_CHECK(cols == 1024, "nc_rms_bwd_res_fast supports cols 256 or 1024");
    const int max_ctas = singlepass ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 440;
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + (atomic_mode ? 15 : 3)) / (atomic_mode ? 16 : 4))), max_ctas);
    if (singlepass) {
      auto& arena = e113_lt::get_dev_arena(dev);
      float4* stream_partials = arena.get_stream_partials_ptr(dev, stream.stream());
      nc_rms_bwd_res_w1024_partials_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(d_normed.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(skip_dy.const_data_ptr<float>()),
          static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          need_dw ? stream_partials : nullptr,
          need_dw ? arena.alloc_retire_slot() : nullptr,
          need_dw ? reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()) : nullptr,
          need_db ? (stream_partials + 256 * 256) : nullptr,
          need_db ? arena.alloc_retire_slot() : nullptr,
          need_db ? reinterpret_cast<float4*>(db.mutable_data_ptr<float>()) : nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      float4* scratch_p4 = (need_dw || need_db)
          ? reinterpret_cast<float4*>(e113_fused_tf32::get_stream_scratch(dev, stream.stream()).partials.data_ptr<float>())
          : nullptr;
      float4* dw_p4 = need_dw ? scratch_p4 : nullptr;
      float4* db_p4 = need_db ? (scratch_p4 + (need_dw ? num_ctas * 256 : 0)) : nullptr;
      nc_rms_bwd_res_w1024_partials_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(d_normed.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          inv_rms.const_data_ptr<float>(),
          reinterpret_cast<const float4*>(skip_dy.const_data_ptr<float>()),
          static_cast<int>(rows),
          reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
          dw_p4, nullptr, nullptr,
          db_p4, nullptr, nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (need_dw) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            dw_p4, num_ctas, 256, 0, 256,
            reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()), false, stream.stream());
      }
      if (need_db) {
        e113_fused_tf32::launch_reduce_partials_fp64(
            db_p4, num_ctas, 256, 0, 256,
            reinterpret_cast<float4*>(db.mutable_data_ptr<float>()), false, stream.stream());
      }
    }
  }
  return {dx, dw, db};
}

std::tuple<at::Tensor, at::Tensor> nc_rms_bwd_res_fast(
    const at::Tensor& d_normed,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    const at::Tensor& skip_dy) {
  auto [dx, dw, unused_db] = nc_rms_bwd_res_with_db(d_normed, x, w, inv_rms, skip_dy, true, false);
  (void)unused_db;
  return {dx, dw};
}

__global__ __launch_bounds__(256) void nc_gate_bwd_2d_atomic_kernel(
    const float4* __restrict__ dg4,
    const float4* __restrict__ proj4,
    float4* __restrict__ dp4,
    float* __restrict__ db_in_ptr,
    int rows,
    int h_vec4,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int c4 = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int r_begin = min(rows, split * rows_per_split);
  const int r_end = min(rows, r_begin + rows_per_split);

  float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < h_vec4) {
    for (int r = r_begin + ty; r < r_end; r += 4) {
      const int64_t g_off = static_cast<int64_t>(r) * h_vec4 + c4;
      const int64_t p_off = static_cast<int64_t>(r) * (2 * h_vec4) + c4;
      const float4 dy = dg4[g_off];
      const float4 v = proj4[p_off];
      const float4 g = proj4[p_off + h_vec4];
      const float sx = nc_sig(g.x);
      const float sy = nc_sig(g.y);
      const float sz = nc_sig(g.z);
      const float sw = nc_sig(g.w);
      const float4 dv = make_float4(
          __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
      const float4 dgate = make_float4(
          __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
      dp4[p_off] = dv;
      dp4[p_off + h_vec4] = dgate;
      acc_v = f4_add(acc_v, dv);
      acc_g = f4_add(acc_g, dgate);
    }
  }
  __shared__ float4 smem_v[4][64];
  __shared__ float4 smem_g[4][64];
  smem_v[ty][tx] = acc_v;
  smem_g[ty][tx] = acc_g;
  __syncthreads();
  if (ty == 0 && c4 < h_vec4 && r_begin < r_end) {
    const float4 sv = f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
    const float4 sg = f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
    e113_lt::f4_atomic_add(db_in_ptr, c4, sv);
    e113_lt::f4_atomic_add(db_in_ptr, h_vec4 + c4, sg);
  }
}

__global__ __launch_bounds__(256) void nc_gate_bwd_colsum_fp32_kernel(
    const float4* __restrict__ dg4,
    const float4* __restrict__ proj4,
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
      const float sx = nc_sig(g.x);
      const float sy = nc_sig(g.y);
      const float sz = nc_sig(g.z);
      const float sw = nc_sig(g.w);
      const float4 dv = make_float4(
          __fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
      const float4 dgate = make_float4(
          __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
      dp4[p_off] = dv;
      dp4[p_off + h_vec4] = dgate;
      acc_v = f4_add(acc_v, dv);
      acc_g = f4_add(acc_g, dgate);
    }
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
  __threadfence();
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 2 * h_vec4, partials4, db_in4, retire_cnt);
}


// =============================================================================
// Megakernel #2 FFN & ReverseMLP Single-Pass Delayed-Scale + Direct-FP16-GEMM Kernels
// =============================================================================
constexpr uint32_t kRoleLinX = 1u;
constexpr uint32_t kRoleLinDy = 10u;

constexpr uint32_t kRoleRevX = 1u;
constexpr uint32_t kRoleRevPreNobias = 2u;
constexpr uint32_t kRoleRevHid = 3u;
constexpr uint32_t kRoleRevDy = 10u;
constexpr uint32_t kRoleRevDHid = 11u;
constexpr uint32_t kRoleRevDPre = 12u;

constexpr uint32_t kRoleFFNProjNobias = 2u;
constexpr uint32_t kRoleFFNGated = 3u;
constexpr uint32_t kRoleFFNDy = 10u;
constexpr uint32_t kRoleFFNDGated = 11u;
constexpr uint32_t kRoleFFNDProj = 12u;

__global__ __launch_bounds__(128) void nc_rms_fwd_w256_scaled_fp16_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ d_norm_scales,  // [0] = scale, [1] = inv_scale
    const float* __restrict__ partner_inv_s,
    const float* __restrict__ next_out_scale,
    float* __restrict__ out_alpha,
    uint2* __restrict__ out_fp16x4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  const int tx = threadIdx.x;  // 0..31
  const int ty = threadIdx.y;  // 0..3
  if (blockIdx.x == 0 && ty == 0 && tx == 0 && out_alpha != nullptr && partner_inv_s != nullptr) {
    const float os = (next_out_scale != nullptr) ? (*next_out_scale) : 1.0f;
    *out_alpha = os * d_norm_scales[1] * (*partner_inv_s);
  }
  const int r = blockIdx.x * 4 + ty;
  if (r >= rows) return;
  const int64_t base = static_cast<int64_t>(r) * 64;
  const float4 a = x4[base + tx];
  const float4 b = x4[base + 32 + tx];
  float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
  sq = __fmaf_rn(b.x, b.x, __fmaf_rn(b.y, b.y, __fmaf_rn(b.z, b.z, __fmaf_rn(b.w, b.w, sq))));
  sq = warp_reduce_sum(sq);
  const float inv = rsqrtf(__fmaf_rn(sq, 1.0f / 256.0f, eps));
  if (tx == 0) inv_rms[r] = inv;
  const float sc = d_norm_scales[0];
  out_fp16x4[base + tx]      = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(a, inv), w4[tx]), sc);
  out_fp16x4[base + 32 + tx] = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(b, inv), w4[32 + tx]), sc);
}

__global__ __launch_bounds__(256) void nc_rms_fwd_w1024_scaled_fp16_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float* __restrict__ d_norm_scales,
    const float* __restrict__ partner_inv_s,
    const float* __restrict__ next_out_scale,
    float* __restrict__ out_alpha,
    uint2* __restrict__ out_fp16x4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  __shared__ float sWarp[8];
  const int tx = threadIdx.x;  // 0..255
  if (blockIdx.x == 0 && tx == 0 && out_alpha != nullptr && partner_inv_s != nullptr) {
    const float os = (next_out_scale != nullptr) ? (*next_out_scale) : 1.0f;
    *out_alpha = os * d_norm_scales[1] * (*partner_inv_s);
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
      const float inv = rsqrtf(__fmaf_rn(v, 1.0f / 1024.0f, eps));
      sWarp[0] = inv;
      inv_rms[r] = inv;
    }
  }
  __syncthreads();
  out_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(f4_mul(f4_scale(a, sWarp[0]), w4[tx]), d_norm_scales[0]);
}

std::tuple<e113_lt::ScaledFp16Buf, at::Tensor> nc_rms_fwd_scaled_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps,
    const float* partner_inv_s = nullptr,
    const float** out_d_alpha = nullptr,
    const float* next_out_scale = nullptr) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto norm_scales = e113_lt::get_cached_norm_fp16_scales(w);
  auto out_fp16 = at::empty(x.sizes(), x.options().dtype(at::kHalf));
  auto inv = at::empty({rows}, x.options());
  auto inv_s_view = norm_scales.narrow(0, 1, 1);
  float* alpha_p = nullptr;
  if (partner_inv_s != nullptr && out_d_alpha != nullptr) {
    alpha_p = e113_lt::get_dev_arena(dev).alloc_scalar();
    *out_d_alpha = alpha_p;
  }
  if (rows > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream(dev);
    if (cols == 256) {
      nc_rms_fwd_w256_scaled_fp16_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(32, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          norm_scales.const_data_ptr<float>(),
          partner_inv_s, next_out_scale, alpha_p,
          reinterpret_cast<uint2*>(out_fp16.data_ptr()),
          inv.mutable_data_ptr<float>(),
          static_cast<int>(rows), static_cast<float>(eps));
    } else {
      TORCH_CHECK(cols == 1024, "nc_rms_fwd_scaled_fp16 supports cols 256 or 1024");
      nc_rms_fwd_w1024_scaled_fp16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
          norm_scales.const_data_ptr<float>(),
          partner_inv_s, next_out_scale, alpha_p,
          reinterpret_cast<uint2*>(out_fp16.data_ptr()),
          inv.mutable_data_ptr<float>(),
          static_cast<int>(rows), static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {e113_lt::ScaledFp16Buf{out_fp16, inv_s_view}, inv};
}

// Step-1 cold-start initializer for FFN gated slot (runs ONCE!)
__global__ __launch_bounds__(256) void init_nc_gate_fwd_slot_kernel(
    const uint2* __restrict__ pn_fp16x4,
    const float* __restrict__ d_inv_s_pn,
    const float4* __restrict__ b_in4,
    int rows,
    int h_vec4,
    uint32_t* __restrict__ g_max_gated,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_gated) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * h_vec4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int mask = h_vec4 - 1;
  const int shift = (h_vec4 == 128) ? 7 : 9;
  const float inv_pn = *d_inv_s_pn;

  float max_g = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int64_t r = i >> shift;
    const int c4 = static_cast<int>(i & mask);
    const int64_t base4 = r * (2 * h_vec4) + c4;
    const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4], inv_pn), b_in4[c4]);
    const float4 g = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4 + h_vec4], inv_pn), b_in4[h_vec4 + c4]);
    const float4 gt = make_float4(
        __fmul_rn(v.x, nc_sig(g.x)), __fmul_rn(v.y, nc_sig(g.y)),
        __fmul_rn(v.z, nc_sig(g.z)), __fmul_rn(v.w, nc_sig(g.w)));
    max_g = fmaxf(max_g, nc_f4_amax(gt));
  }
  for (int d = 16; d > 0; d >>= 1) max_g = fmaxf(max_g, __shfl_xor_sync(0xffffffffu, max_g, d));
  __shared__ float sG[8];
  if ((tid & 31) == 0) sG[tid >> 5] = max_g;
  __syncthreads();
  if (tid < 8) {
    float mg = sG[tid];
    for (int d = 4; d > 0; d >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xffu, mg, d));
    if (tid == 0) {
      if (mg > 0.0f && isfinite(mg)) atomicMax(g_max_gated, __float_as_uint(mg));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_gated;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot_gated->scale = sc; slot_gated->inv_scale = inv_sc; slot_gated->next_amax_bits = bits; slot_gated->initialized = 1u;
        *g_max_gated = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

// Single-Pass Non-Cooperative FFN Gate Forward:
// Reads 2-byte proj_nobias_fp16 [M, 2H] ONCE + b_in [2H], writes ONLY 2-byte gated_fp16 [M, H] ONCE!
// (3.7x less HBM traffic than 2-pass FP32 gate_fwd!)
__global__ __launch_bounds__(256) void nc_gate_bias_fwd_delayed_fp16_kernel(
    const uint2* __restrict__ pn_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pn,
    const float4* __restrict__ b_in4,
    uint2* __restrict__ gated_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_gated,
    const float* __restrict__ w_out_inv_s,
    float* __restrict__ out_alpha_wout,
    int rows,
    int h_vec4) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * h_vec4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int mask = h_vec4 - 1;
  const int shift = (h_vec4 == 128) ? 7 : 9;
  const float inv_pn = slot_pn->inv_scale;
  const float sc_g = slot_gated->scale;

  if (blockIdx.x == 0 && tid == 0 && out_alpha_wout != nullptr && w_out_inv_s != nullptr) {
    *out_alpha_wout = slot_gated->inv_scale * (*w_out_inv_s);
  }

  float max_pn = 0.0f;
  float max_g = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int64_t r = i >> shift;
    const int c4 = static_cast<int>(i & mask);
    const int64_t base4 = r * (2 * h_vec4) + c4;
    const float4 pnv = e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4], inv_pn);
    const float4 png = e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4 + h_vec4], inv_pn);
    max_pn = fmaxf(max_pn, fmaxf(nc_f4_amax(pnv), nc_f4_amax(png)));
    const float4 v = f4_add(pnv, b_in4[c4]);
    const float4 g = f4_add(png, b_in4[h_vec4 + c4]);
    const float4 gt = make_float4(
        __fmul_rn(v.x, nc_sig(g.x)), __fmul_rn(v.y, nc_sig(g.y)),
        __fmul_rn(v.z, nc_sig(g.z)), __fmul_rn(v.w, nc_sig(g.w)));
    max_g = fmaxf(max_g, nc_f4_amax(gt));
    gated_fp16x4[i] = e113_lt::pack_f4_to_fp16x4_scaled(gt, sc_g);
  }
  e113_lt::reduce_cta_amax_256(tid, max_pn, &slot_pn->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_g, &slot_gated->next_amax_bits);
}

// Step-1 cold-start initializer for FFN d_proj slot (runs ONCE!)
__global__ __launch_bounds__(256) void init_nc_gate_bwd_slot_kernel(
    const uint2* __restrict__ dg_fp16x4,
    const float* __restrict__ d_inv_s_dg,
    const uint2* __restrict__ pn_fp16x4,
    const float* __restrict__ d_inv_s_pn,
    const float4* __restrict__ b_in4,
    int rows,
    int h_vec4,
    uint32_t* __restrict__ g_max_dp,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dproj) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * h_vec4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int mask = h_vec4 - 1;
  const int shift = (h_vec4 == 128) ? 7 : 9;
  const float inv_dg = *d_inv_s_dg;
  const float inv_pn = *d_inv_s_pn;

  float local_max = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int64_t r = i >> shift;
    const int c4 = static_cast<int>(i & mask);
    const int64_t base4 = r * (2 * h_vec4) + c4;
    const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4], inv_pn), b_in4[c4]);
    const float4 g = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4 + h_vec4], inv_pn), b_in4[h_vec4 + c4]);
    const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dg_fp16x4[i], inv_dg);
    const float sx = nc_sig(g.x), sy = nc_sig(g.y), sz = nc_sig(g.z), sw = nc_sig(g.w);
    const float4 dv = make_float4(__fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
    const float4 dg = make_float4(
        __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
        __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
        __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
        __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
    local_max = fmaxf(local_max, fmaxf(nc_f4_amax(dv), nc_f4_amax(dg)));
  }
  for (int d = 16; d > 0; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_dp, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_dp;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot_dproj->scale = sc; slot_dproj->inv_scale = inv_sc; slot_dproj->next_amax_bits = bits; slot_dproj->initialized = 1u;
        *g_max_dp = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

// Single-Pass Non-Cooperative FFN Gate Backward:
// Reads 2-byte d_gated_fp16 [M, H] + 2-byte proj_nobias_fp16 [M, 2H] + b_in [2H] ONCE,
// writes 2-byte d_proj_fp16 [M, 2H] + FP32 db_in [2H] ONCE!
__global__ __launch_bounds__(256) void nc_gate_bwd_colsum_delayed_fp16_kernel(
    const uint2* __restrict__ dg_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dg,
    const uint2* __restrict__ pn_fp16x4,
    const float* __restrict__ d_inv_s_pn,
    const float4* __restrict__ b_in4,
    uint2* __restrict__ dproj_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp,
    float4* __restrict__ partials4,
    float4* __restrict__ db_in4,
    uint32_t* __restrict__ retire_cnt,
    const float* __restrict__ partner_inv_s0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1,
    int rows,
    int h_vec4) {  // 128 (EdgeFFN) or 512 (NodeFFN)
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;
  const float inv_dg = slot_dg->inv_scale;
  const float inv_pn = *d_inv_s_pn;
  const float sc_dp = slot_dp->scale;
  const float inv_dp = slot_dp->inv_scale;
  const int out_vec_cols = 2 * h_vec4;

  if (bid == 0 && tid == 0) {
    if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) *out_alpha0 = inv_dp * (*partner_inv_s0);
    if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) *out_alpha1 = inv_dp * (*partner_inv_s1);
  }

  float max_dg = 0.0f;
  float max_dp = 0.0f;

  if (h_vec4 == 128) {
    const int c4 = tid & 127;
    const int ty = tid >> 7;
    const float4 bv = b_in4[c4];
    const float4 bg = b_in4[128 + c4];
    float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = r_begin + ty; r < r_end; r += 2) {
      const int64_t base4 = static_cast<int64_t>(r) * 256 + c4;
      const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4], inv_pn), bv);
      const float4 g = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4 + 128], inv_pn), bg);
      const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dg_fp16x4[static_cast<int64_t>(r) * 128 + c4], inv_dg);
      max_dg = fmaxf(max_dg, nc_f4_amax(dy));
      const float sx = nc_sig(g.x), sy = nc_sig(g.y), sz = nc_sig(g.z), sw = nc_sig(g.w);
      const float4 dv = make_float4(__fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
      const float4 dg = make_float4(
          __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
          __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
      max_dp = fmaxf(max_dp, fmaxf(nc_f4_amax(dv), nc_f4_amax(dg)));
      dproj_fp16x4[base4]       = e113_lt::pack_f4_to_fp16x4_scaled(dv, sc_dp);
      dproj_fp16x4[base4 + 128] = e113_lt::pack_f4_to_fp16x4_scaled(dg, sc_dp);
      if (db_in4 != nullptr) {
        acc_v = f4_add(acc_v, dv);
        acc_g = f4_add(acc_g, dg);
      }
    }
    if (db_in4 != nullptr) {
      __shared__ float4 smem_v[2][128];
      __shared__ float4 smem_g[2][128];
      smem_v[ty][c4] = acc_v;
      smem_g[ty][c4] = acc_g;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * 256 + c4]       = f4_add(smem_v[0][c4], smem_v[1][c4]);
        partials4[static_cast<int64_t>(bid) * 256 + 128 + c4] = f4_add(smem_g[0][c4], smem_g[1][c4]);
        __threadfence();
      }
    }
  } else {
    // Coalesced 64x4 warp tiling for NodeFFN (h_vec4 == 512)
    const int tx = tid & 63;
    const int ty = tid >> 6;
    __shared__ float4 smem_v[4][64];
    __shared__ float4 smem_g[4][64];
    for (int c_base = 0; c_base < h_vec4; c_base += 64) {
      const int c4 = c_base + tx;
      const float4 bv = b_in4[c4];
      const float4 bg = b_in4[h_vec4 + c4];
      float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r = r_begin + ty; r < r_end; r += 4) {
        const int64_t base4 = static_cast<int64_t>(r) * out_vec_cols + c4;
        const float4 v = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4], inv_pn), bv);
        const float4 g = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[base4 + h_vec4], inv_pn), bg);
        const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dg_fp16x4[static_cast<int64_t>(r) * h_vec4 + c4], inv_dg);
        max_dg = fmaxf(max_dg, nc_f4_amax(dy));
        const float sx = nc_sig(g.x), sy = nc_sig(g.y), sz = nc_sig(g.z), sw = nc_sig(g.w);
        const float4 dv = make_float4(__fmul_rn(dy.x, sx), __fmul_rn(dy.y, sy), __fmul_rn(dy.z, sz), __fmul_rn(dy.w, sw));
        const float4 dg = make_float4(
            __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx),
            __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy),
            __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz),
            __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw));
        max_dp = fmaxf(max_dp, fmaxf(nc_f4_amax(dv), nc_f4_amax(dg)));
        dproj_fp16x4[base4]          = e113_lt::pack_f4_to_fp16x4_scaled(dv, sc_dp);
        dproj_fp16x4[base4 + h_vec4] = e113_lt::pack_f4_to_fp16x4_scaled(dg, sc_dp);
        if (db_in4 != nullptr) {
          acc_v = f4_add(acc_v, dv);
          acc_g = f4_add(acc_g, dg);
        }
      }
      if (db_in4 != nullptr) {
        smem_v[ty][tx] = acc_v;
        smem_g[ty][tx] = acc_g;
        __syncthreads();
        if (ty == 0) {
          partials4[static_cast<int64_t>(bid) * out_vec_cols + c4] =
              f4_add(f4_add(smem_v[0][tx], smem_v[1][tx]), f4_add(smem_v[2][tx], smem_v[3][tx]));
          partials4[static_cast<int64_t>(bid) * out_vec_cols + h_vec4 + c4] =
              f4_add(f4_add(smem_g[0][tx], smem_g[1][tx]), f4_add(smem_g[2][tx], smem_g[3][tx]));
          __threadfence();
        }
        __syncthreads();
      }
    }
  }

  e113_lt::reduce_cta_amax_256(tid, max_dg, &slot_dg->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_dp, &slot_dp->next_amax_bits);
  if (db_in4 != nullptr) {
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, out_vec_cols, partials4, db_in4, retire_cnt);
  }
}

// Step-1 cold-start initializer for ReverseMLP SiLU hidden slot
__global__ __launch_bounds__(256) void init_nc_silu_fwd_slot_kernel(
    const uint2* __restrict__ pn_fp16x4,
    const float* __restrict__ d_inv_s_pn,
    const float4* __restrict__ b1_4,
    int rows,
    int vec_cols,
    uint32_t* __restrict__ g_max_hid,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_hid) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
  const float inv_pn = *d_inv_s_pn;

  float max_h = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int c4 = (vec_mask >= 0) ? static_cast<int>(i & vec_mask) : static_cast<int>(i % vec_cols);
    const float4 p = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[i], inv_pn), b1_4[c4]);
    const float4 h = make_float4(nc_silu_f(p.x), nc_silu_f(p.y), nc_silu_f(p.z), nc_silu_f(p.w));
    max_h = fmaxf(max_h, nc_f4_amax(h));
  }
  for (int d = 16; d > 0; d >>= 1) max_h = fmaxf(max_h, __shfl_xor_sync(0xffffffffu, max_h, d));
  __shared__ float sH[8];
  if ((tid & 31) == 0) sH[tid >> 5] = max_h;
  __syncthreads();
  if (tid < 8) {
    float mh = sH[tid];
    for (int d = 4; d > 0; d >>= 1) mh = fmaxf(mh, __shfl_xor_sync(0xffu, mh, d));
    if (tid == 0) {
      if (mh > 0.0f && isfinite(mh)) atomicMax(g_max_hid, __float_as_uint(mh));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_hid;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot_hid->scale = sc; slot_hid->inv_scale = inv_sc; slot_hid->next_amax_bits = bits; slot_hid->initialized = 1u;
        *g_max_hid = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

// Single-Pass Non-Cooperative ReverseMLP SiLU Forward:
// Reads 2-byte pre_nobias_fp16 [E, 512] ONCE + b1 [512], writes ONLY 2-byte hid_fp16 [E, 512] ONCE!
__global__ __launch_bounds__(256) void nc_silu_bias_fwd_delayed_fp16_kernel(
    const uint2* __restrict__ pn_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pn,
    const float4* __restrict__ b1_4,
    uint2* __restrict__ hid_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_hid,
    const float* __restrict__ w2_inv_s,
    float* __restrict__ out_alpha_w2,
    int rows,
    int vec_cols) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
  const float inv_pn = slot_pn->inv_scale;
  const float sc_h = slot_hid->scale;

  if (blockIdx.x == 0 && tid == 0 && out_alpha_w2 != nullptr && w2_inv_s != nullptr) {
    *out_alpha_w2 = slot_hid->inv_scale * (*w2_inv_s);
  }

  float max_pn = 0.0f;
  float max_h = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int c4 = (vec_mask >= 0) ? static_cast<int>(i & vec_mask) : static_cast<int>(i % vec_cols);
    const float4 pn = e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[i], inv_pn);
    max_pn = fmaxf(max_pn, nc_f4_amax(pn));
    const float4 p = f4_add(pn, b1_4[c4]);
    const float4 h = make_float4(nc_silu_f(p.x), nc_silu_f(p.y), nc_silu_f(p.z), nc_silu_f(p.w));
    max_h = fmaxf(max_h, nc_f4_amax(h));
    hid_fp16x4[i] = e113_lt::pack_f4_to_fp16x4_scaled(h, sc_h);
  }
  e113_lt::reduce_cta_amax_256(tid, max_pn, &slot_pn->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_h, &slot_hid->next_amax_bits);
}

// Step-1 cold-start initializer for ReverseMLP SiLU d_pre slot
__global__ __launch_bounds__(256) void init_nc_silu_bwd_slot_kernel(
    const uint2* __restrict__ dh_fp16x4,
    const float* __restrict__ d_inv_s_dh,
    const uint2* __restrict__ pn_fp16x4,
    const float* __restrict__ d_inv_s_pn,
    const float4* __restrict__ b1_4,
    int rows,
    int vec_cols,
    uint32_t* __restrict__ g_max_dp,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
  const float inv_dh = *d_inv_s_dh;
  const float inv_pn = *d_inv_s_pn;

  float local_max = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
    const int c4 = (vec_mask >= 0) ? static_cast<int>(i & vec_mask) : static_cast<int>(i % vec_cols);
    const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dh_fp16x4[i], inv_dh);
    const float4 x = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[i], inv_pn), b1_4[c4]);
    const float4 dp = make_float4(nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y), nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
    local_max = fmaxf(local_max, nc_f4_amax(dp));
  }
  for (int d = 16; d > 0; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_dp, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_dp;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot_dp->scale = sc; slot_dp->inv_scale = inv_sc; slot_dp->next_amax_bits = bits; slot_dp->initialized = 1u;
        *g_max_dp = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

// Single-Pass Non-Cooperative ReverseMLP SiLU Backward:
// Reads 2-byte d_hidden_fp16 + 2-byte pre_nobias_fp16 + b1 ONCE, writes 2-byte d_pre_fp16 + FP32 db1 ONCE!
__global__ __launch_bounds__(256) void nc_silu_bwd_colsum_delayed_fp16_kernel(
    const uint2* __restrict__ dh_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dh,
    const uint2* __restrict__ pn_fp16x4,
    const float* __restrict__ d_inv_s_pn,
    const float4* __restrict__ b1_4,
    uint2* __restrict__ dpre_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp,
    float4* __restrict__ partials4,
    float4* __restrict__ db1_4,
    uint32_t* __restrict__ retire_cnt,
    const float* __restrict__ partner_inv_s0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1,
    int rows,
    int vec_cols) {  // vec_cols == 128 (cols == 512) or 64 (cols == 256)
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;
  const float inv_dh = slot_dh->inv_scale;
  const float inv_pn = *d_inv_s_pn;
  const float sc_dp = slot_dp->scale;
  const float inv_dp = slot_dp->inv_scale;

  if (bid == 0 && tid == 0) {
    if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) *out_alpha0 = inv_dp * (*partner_inv_s0);
    if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) *out_alpha1 = inv_dp * (*partner_inv_s1);
  }

  float max_dh = 0.0f;
  float max_dp = 0.0f;

  if (vec_cols == 128) {
    const int tx = tid & 127;
    const int ty = tid >> 7;
    const float4 b = b1_4[tx];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = r_begin + ty; r < r_end; r += 2) {
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dh_fp16x4[off], inv_dh);
      max_dh = fmaxf(max_dh, nc_f4_amax(dy));
      const float4 x = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[off], inv_pn), b);
      const float4 dp = make_float4(nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y), nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
      max_dp = fmaxf(max_dp, nc_f4_amax(dp));
      dpre_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(dp, sc_dp);
      if (db1_4 != nullptr) acc = f4_add(acc, dp);
    }
    if (db1_4 != nullptr) {
      __shared__ float4 smem128[2][128];
      smem128[ty][tx] = acc;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * 128 + tx] = f4_add(smem128[0][tx], smem128[1][tx]);
        __threadfence();
      }
    }
  } else {
    for (int c4 = tid; c4 < vec_cols; c4 += 256) {
      const float4 b = b1_4[c4];
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r = r_begin; r < r_end; ++r) {
        const int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
        const float4 dy = e113_lt::unpack_fp16x4_to_f4_scaled(dh_fp16x4[off], inv_dh);
        max_dh = fmaxf(max_dh, nc_f4_amax(dy));
        const float4 x = f4_add(e113_lt::unpack_fp16x4_to_f4_scaled(pn_fp16x4[off], inv_pn), b);
        const float4 dp = make_float4(nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y), nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
        max_dp = fmaxf(max_dp, nc_f4_amax(dp));
        dpre_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(dp, sc_dp);
        if (db1_4 != nullptr) acc = f4_add(acc, dp);
      }
      if (db1_4 != nullptr) {
        partials4[static_cast<int64_t>(bid) * vec_cols + c4] = acc;
        __threadfence();
      }
    }
  }

  e113_lt::reduce_cta_amax_256(tid, max_dh, &slot_dh->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_dp, &slot_dp->next_amax_bits);
  if (db1_4 != nullptr) {
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, vec_cols, partials4, db1_4, retire_cnt);
  }
}

__global__ __launch_bounds__(256) void nc_silu_bwd_anyw_atomic_kernel(
    const float4* __restrict__ dy4,
    const float4* __restrict__ pre4,
    float4* __restrict__ dpre4,
    float* __restrict__ db1_ptr,
    int rows,
    int vec_cols,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int c4 = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = min(rows, split * rows_per_split);
  const int row_end = min(rows, row_begin + rows_per_split);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < vec_cols) {
    for (int r = row_begin + ty; r < row_end; r += 4) {
      const int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
      const float4 dy = dy4[off];
      const float4 x = pre4[off];
      const float4 dp = make_float4(
          nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y), nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
      dpre4[off] = dp;
      acc = f4_add(acc, dp);
    }
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && c4 < vec_cols && row_begin < row_end) {
    const float4 s = f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    e113_lt::f4_atomic_add(db1_ptr, c4, s);
  }
}

__global__ __launch_bounds__(256) void nc_silu_bwd_anyw_partials_kernel(
    const float4* __restrict__ dy4,
    const float4* __restrict__ pre4,
    float4* __restrict__ dpre4,
    float4* __restrict__ partials4,
    int rows,
    int vec_cols,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int c4 = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = split * rows_per_split;
  const int row_end = min(rows, row_begin + rows_per_split);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < vec_cols) {
    for (int r = row_begin + ty; r < row_end; r += 4) {
      const int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
      const float4 dy = dy4[off];
      const float4 x = pre4[off];
      const float4 dp = make_float4(
          nc_silu_b(dy.x, x.x), nc_silu_b(dy.y, x.y), nc_silu_b(dy.z, x.z), nc_silu_b(dy.w, x.w));
      dpre4[off] = dp;
      if (partials4 != nullptr) acc = f4_add(acc, dp);
    }
  }
  if (partials4 != nullptr) {
    __shared__ float4 smem[4][64];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && c4 < vec_cols) {
      partials4[static_cast<int64_t>(split) * vec_cols + c4] =
          f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
    }
  }
}

class NCLinearTF32Node : public torch::autograd::Function<NCLinearTF32Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& w,
      const at::Tensor& b) {
    ctx->set_materialize_grads(false);
    const int raw_mk2 = active_nc_mk2_mode();
    const bool can_fp16 = ((w.size(0) & 7) == 0) && ((w.size(1) & 7) == 0) && (x.size(0) >= 64);
    if (raw_mk2 == 2 && can_fp16) {
      const int dev = x.get_device();
      const void* anchor = w.const_data_ptr<float>();
      auto w_ref = e113_lt::get_cached_fp16_weight(w);
      const float* d_alpha = nullptr;
      auto [x_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          x.contiguous(), false, anchor, kRoleLinX, w_ref.d_inv_s, &d_alpha);
      (void)unused_db;
      auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, x_fp16.ref(), w_ref, b, c10::nullopt, d_alpha);
      ctx->save_for_backward({x_fp16.data, x_fp16.inv_s, w});
      ctx->saved_data["mk2"] = 2;
      return out;
    }
    auto out = e113_lt::lt_linear_fwd(x, w, b);
    ctx->save_for_backward({x, at::Tensor(), w});
    ctx->saved_data["mk2"] = 0;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(3);
    const auto s = ctx->get_saved_variables();
    const int mk2 = ctx->saved_data["mk2"].toInt();
    auto dy = grads[0].contiguous();
    if (mk2 == 2) {
      const auto& x_fp16_d = s[0];
      const auto& x_inv_s = s[1];
      const auto& w = s[2];
      const int dev = dy.get_device();
      const void* anchor = w.const_data_ptr<float>();
      auto w_ref = e113_lt::get_cached_fp16_weight(w);
      e113_lt::ScaledFp16Ref x_ref{
          x_fp16_d.const_data_ptr(), x_fp16_d.size(0), x_fp16_d.size(1), x_fp16_d.stride(0), x_inv_s.const_data_ptr<float>()};
      const float* d_alpha_dx = nullptr;
      const float* d_alpha_dw = nullptr;
      auto [dy_fp16, db] = e113_lt::pack_fp32_to_scaled_fp16(
          dy, ctx->needs_input_grad(2), anchor, kRoleLinDy,
          w_ref.d_inv_s, &d_alpha_dx, x_ref.d_inv_s, &d_alpha_dw);
      auto dx = ctx->needs_input_grad(0)
          ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dy_fp16.ref(), w_ref, c10::nullopt, d_alpha_dx)
          : at::Tensor();
      auto dw = ctx->needs_input_grad(1)
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), x_ref, d_alpha_dw)
          : at::Tensor();
      return {dx, dw, db};
    }

    const auto& x = s[0];
    const auto& w = s[2];
    auto dx = ctx->needs_input_grad(0) ? e113_lt::lt_linear_bwd_dx(dy, w) : at::Tensor();
    auto [dw, db] = e113_lt::lt_linear_bwd_dw_db(
        dy, x, ctx->needs_input_grad(1), ctx->needs_input_grad(2), col_sum_fp32);
    return {dx, dw, db};
  }
};

class NCReverseMLPTF32Node : public torch::autograd::Function<NCReverseMLPTF32Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& w1,
      const at::Tensor& b1,
      const at::Tensor& w2,
      const at::Tensor& b2,
      const c10::optional<at::Tensor>& residual_opt) {
    ctx->set_materialize_grads(false);
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int mk2 = active_nc_mk2_mode();
    const bool has_res = residual_opt.has_value() && residual_opt->defined();
    c10::optional<at::Tensor> res_c = has_res ? c10::optional<at::Tensor>(residual_opt->contiguous()) : c10::nullopt;

    if (mk2 == 2) {
      const int64_t rows = x.size(0);
      const int64_t cols = w1.size(0);
      const void* anchor = w1.const_data_ptr<float>();
      auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
      auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
      auto slot_pn = e113_lt::get_delayed_slot(dev, anchor, kRoleRevPreNobias);
      auto slot_hid = e113_lt::get_delayed_slot(dev, anchor, kRoleRevHid);

      const float* d_alpha_w1 = nullptr;
      auto [x_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
          x.contiguous(), false, anchor, kRoleRevX,
          w1_ref.d_inv_s, &d_alpha_w1, nullptr, nullptr, slot_pn.scale_if_warm());
      (void)unused_db;
      auto pre_nobias_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, x_fp16.ref(), w1_ref, anchor, kRoleRevPreNobias, d_alpha_w1);

      auto hid_fp16 = at::empty({rows, cols}, x.options().dtype(at::kHalf));
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_w2 = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      const int vec_cols = static_cast<int>(cols >> 2);
      if (rows > 0) {
        const int64_t total4 = rows * vec_cols;
        if (!slot_hid.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
          init_nc_silu_fwd_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(pre_nobias_fp16.data.const_data_ptr()),
              slot_pn.d_inv_s(),
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              static_cast<int>(rows), vec_cols,
              arena.alloc_amax_slot(), arena.alloc_retire_slot(), slot_hid.d_slot);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_hid.host_init_ptr = true;
        }
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
        nc_silu_bias_fwd_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(pre_nobias_fp16.data.const_data_ptr()),
            slot_pn.d_slot,
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(hid_fp16.data_ptr()),
            slot_hid.d_slot,
            w2_ref.d_inv_s,
            d_alpha_w2,
            static_cast<int>(rows),
            vec_cols);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(dev, slot_hid, nullptr, 0, vec_cols, vec_cols, stream);
      }

      e113_lt::ScaledFp16Ref hid_ref{hid_fp16.const_data_ptr(), rows, cols, cols, slot_hid.d_inv_s()};
      auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, hid_ref, w2_ref, b2, res_c, d_alpha_w2);
      ctx->save_for_backward({
          x_fp16.data, x_fp16.inv_s,
          pre_nobias_fp16.data, pre_nobias_fp16.inv_s,
          hid_fp16, slot_hid.inv_s_view,
          b1, w1, w2});
      ctx->saved_data["mk2"] = 2;
      ctx->saved_data["has_res"] = has_res;
      return out;
    }

    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      auto x_c = x.contiguous();
      auto [pre, hidden] = e113_fused_tf32::rev_lin1_bias_silu_fwd(
          x_c, w1, b1, /*ephemeral_hidden=*/false);
      auto out = e113_lt::lt_linear_fwd(hidden, w2, b2, res_c);
      ctx->save_for_backward({x_c, pre, hidden, w1, w2});
      ctx->saved_data["mk2"] = 1;
      ctx->saved_data["has_res"] = has_res;
      return out;
    }

    auto pre = e113_lt::lt_linear_fwd(x, w1, b1);
    auto hidden = at::empty_like(pre);
    const int64_t total4 = pre.numel() / 4;
    if (total4 > 0) {
      const auto stream = at::cuda::getCurrentCUDAStream(dev);
      nc_silu_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
          reinterpret_cast<float4*>(hidden.mutable_data_ptr<float>()),
          total4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto out = e113_lt::lt_linear_fwd(hidden, w2, b2, res_c);
    ctx->save_for_backward({x, pre, hidden, w1, w2});
    ctx->saved_data["mk2"] = mk2;
    ctx->saved_data["has_res"] = has_res;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(6);
    const auto s = ctx->get_saved_variables();
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const bool has_res = ctx->saved_data["has_res"].toBool();
    auto dy = grads[0].contiguous();
    const bool need_dx = ctx->needs_input_grad(0);
    const bool need_w1 = ctx->needs_input_grad(1);
    const bool need_b1 = ctx->needs_input_grad(2);
    const bool need_w2 = ctx->needs_input_grad(3);
    const bool need_b2 = ctx->needs_input_grad(4);
    const bool need_res = has_res && ctx->needs_input_grad(5);

    if (mk2 == 2) {
      const auto& x_fp16_d = s[0];
      const auto& x_inv_s = s[1];
      const auto& pn_fp16_d = s[2];
      const auto& pn_inv_s = s[3];
      const auto& hid_fp16 = s[4];
      const auto& hid_inv_s = s[5];
      const auto& b1 = s[6];
      const auto& w1 = s[7];
      const auto& w2 = s[8];
      const int dev = dy.get_device();
      const c10::cuda::CUDAGuard guard(dev);
      const int64_t rows = pn_fp16_d.size(0);
      const int64_t cols = pn_fp16_d.size(1);
      const void* anchor = w1.const_data_ptr<float>();

      auto w1_ref = e113_lt::get_cached_fp16_weight(w1);
      auto w2_ref = e113_lt::get_cached_fp16_weight(w2);
      auto slot_dh = e113_lt::get_delayed_slot(dev, anchor, kRoleRevDHid);
      auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleRevDPre);

      e113_lt::ScaledFp16Ref hid_ref{hid_fp16.const_data_ptr(), rows, cols, cols, hid_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref x_ref{
          x_fp16_d.const_data_ptr(), x_fp16_d.size(0), x_fp16_d.size(1), x_fp16_d.stride(0), x_inv_s.const_data_ptr<float>()};

      const float* d_alpha_dx2 = nullptr;
      const float* d_alpha_dw2 = nullptr;
      auto [dy_fp16, db2] = e113_lt::pack_fp32_to_scaled_fp16(
          dy, need_b2, anchor, kRoleRevDy,
          w2_ref.d_inv_s, &d_alpha_dx2, hid_ref.d_inv_s, &d_alpha_dw2, slot_dh.scale_if_warm());
      auto d_hidden_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
          dev, dy_fp16.ref(), w2_ref, anchor, kRoleRevDHid, d_alpha_dx2);
      auto dw2 = need_w2
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), hid_ref, d_alpha_dw2)
          : at::Tensor();
      dy_fp16 = e113_lt::ScaledFp16Buf{};

      auto d_pre_fp16 = at::empty({rows, cols}, dy.options().dtype(at::kHalf));
      at::Tensor db1 = need_b1 ? at::zeros({cols}, dy.options()) : at::Tensor();
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_dx1 = arena.alloc_scalar();
      float* d_alpha_dw1 = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      const int vec_cols = static_cast<int>(cols >> 2);

      if (rows > 0) {
        const int64_t total4 = rows * vec_cols;
        if (!slot_dp.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
          init_nc_silu_bwd_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(d_hidden_fp16.data.const_data_ptr()),
              slot_dh.d_inv_s(),
              reinterpret_cast<const uint2*>(pn_fp16_d.const_data_ptr()),
              pn_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
              static_cast<int>(rows), vec_cols,
              arena.alloc_amax_slot(), arena.alloc_retire_slot(), slot_dp.d_slot);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_dp.host_init_ptr = true;
        }
        const int max_blocks = need_b1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
        nc_silu_bwd_colsum_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(d_hidden_fp16.data.const_data_ptr()),
            slot_dh.d_slot,
            reinterpret_cast<const uint2*>(pn_fp16_d.const_data_ptr()),
            pn_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b1.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(d_pre_fp16.data_ptr()),
            slot_dp.d_slot,
            need_b1 ? arena.partials_ptr() : nullptr,
            need_b1 ? reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()) : nullptr,
            need_b1 ? arena.alloc_retire_slot() : nullptr,
            w1_ref.d_inv_s, d_alpha_dx1,
            x_ref.d_inv_s, d_alpha_dw1,
            static_cast<int>(rows), vec_cols);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(dev, slot_dp, nullptr, 0, vec_cols, vec_cols, stream);
      }
      d_hidden_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref dp_ref{d_pre_fp16.const_data_ptr(), rows, cols, cols, slot_dp.d_inv_s()};
      auto dw1 = need_w1 ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, x_ref, d_alpha_dw1) : at::Tensor();
      auto dx = need_dx ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w1_ref, c10::nullopt, d_alpha_dx1) : at::Tensor();
      return {dx, dw1, db1, dw2, db2, need_res ? dy : at::Tensor()};
    }

    const auto& x = s[0];
    const auto& pre = s[1];
    const auto& hidden = s[2];
    const auto& w1 = s[3];
    const auto& w2 = s[4];
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t rows = pre.size(0);
    const int64_t cols = pre.size(1);

    if (mk2 == 1 && e113_lt::tf32_enabled()) {
      const int dev = x.get_device();
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      auto& ds = get_nc_dw_stream_state(dev);
      bool used_ds = false;
      const bool has_saved_hid = hidden.defined() && hidden.numel() > 0;
      auto [d_pre, hid_ephem, db1] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
          dy, w2, pre, c10::nullopt, c10::nullopt, 0,
          /*write_dhidden=*/false, need_b1,
          /*write_hidden_act=*/(need_w2 && !has_saved_hid));
      at::Tensor dw2, db2, dw1;
      if (need_w2 || need_b2 || need_w1) {
        C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
        if (need_w2 || need_b2) {
          e113_fused_tf32::record_stream_safe(dy, ds.node_stream);
        }
        if (need_w2) {
          at::Tensor hid_for_dw2 = has_saved_hid ? hidden : hid_ephem;
          e113_fused_tf32::record_stream_safe(hid_for_dw2, ds.node_stream);
          dw2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy, hid_for_dw2, true, false, col_sum_fp32));
        }
        if (need_b2) db2 = col_sum_fp32(dy);
        if (need_w1) {
          e113_fused_tf32::record_stream_safe(d_pre, ds.node_stream);
          e113_fused_tf32::record_stream_safe(x, ds.node_stream);
          dw1 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_pre, x, true, false, col_sum_fp32));
        }
        used_ds = true;
      }
      auto dx = need_dx ? e113_lt::lt_linear_bwd_dx(d_pre, w1) : at::Tensor();
      if (used_ds) {
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
        e113_fused_tf32::record_stream_safe(dw2, main_stream);
        e113_fused_tf32::record_stream_safe(db2, main_stream);
        e113_fused_tf32::record_stream_safe(dw1, main_stream);
      }
      return {dx, dw1, db1, dw2, db2, need_res ? dy : at::Tensor()};
    }

    auto [dw2, db2] = e113_lt::lt_linear_bwd_dw_db(dy, hidden, need_w2, need_b2, col_sum_fp32);
    auto d_hidden = e113_lt::lt_linear_bwd_dx(dy, w2);
    auto d_pre = at::empty_like(pre);
    at::Tensor db1;
    bool fused_db1 = false;
    if (rows > 0 && ((mk2 >= 1 && (cols % 256 == 0)) || cols == 256) &&
        need_b1 && aligned16(d_hidden) && aligned16(pre) && aligned16(d_pre)) {
      const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
      const int vec_cols = static_cast<int>(cols >> 2);
      const int x_blocks = vec_cols / 64;
      const int max_splits = std::max<int>(1, 220 / x_blocks);
      const int target_splits = std::min<int>(max_splits, std::max<int>(1, static_cast<int>((rows + 511) / 512)));
      const int rows_per_split = static_cast<int>((rows + target_splits - 1) / target_splits);
      const int num_splits = static_cast<int>((rows + rows_per_split - 1) / rows_per_split);
      db1 = at::empty({cols}, pre.options());
      const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(num_splits));
      if (num_splits == 1) {
        nc_silu_bwd_anyw_partials_kernel<<<grid, dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const float4*>(d_hidden.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_pre.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()),
            static_cast<int>(rows), vec_cols, rows_per_split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        auto partials = at::empty({num_splits, cols}, pre.options());
        nc_silu_bwd_anyw_partials_kernel<<<grid, dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const float4*>(d_hidden.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_pre.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()),
            static_cast<int>(rows), vec_cols, rows_per_split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        reduce_float4_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
            reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
            num_splits, vec_cols, reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      fused_db1 = true;
    } else {
      const int64_t total4 = pre.numel() / 4;
      if (total4 > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
        nc_silu_bwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(d_hidden.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_pre.mutable_data_ptr<float>()),
            total4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    }
    auto [dw1, db1_fb] = e113_lt::lt_linear_bwd_dw_db(
        d_pre, x, need_w1, need_b1 && !fused_db1, col_sum_fp32);
    if (!fused_db1) db1 = db1_fb;
    auto dx = need_dx ? e113_lt::lt_linear_bwd_dx(d_pre, w1) : at::Tensor();
    return {dx, dw1, db1, dw2, db2, need_res ? dy : at::Tensor()};
  }
};

struct NCFFNBranchMK2FwdOut {
  at::Tensor out;
  at::Tensor inv_rms;
  at::Tensor proj;
  at::Tensor gated;
};

struct NCFFNBranchMK2BwdOut {
  at::Tensor dx;
  at::Tensor dw_norm;
  at::Tensor dw_in;
  at::Tensor db_in;
  at::Tensor dw_out;
  at::Tensor db_out;
};

inline NCFFNBranchMK2FwdOut nc_ffn_branch_mk2_fwd_impl(
    const at::Tensor& x,
    const at::Tensor& w_norm,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    double eps) {
  auto inv_rms = e113_fused_tf32::rms_inv_only_fwd(x, eps);
  auto [proj, gated] = e113_fused_tf32::ffn_win_rms_swiglu_fwd(
      x, inv_rms, w_norm, w_in, b_in, /*standard_swiglu=*/false);
  auto out = e113_lt::lt_linear_fwd(gated, w_out, b_out, x);
  return {out, inv_rms, proj, gated};
}

inline NCFFNBranchMK2BwdOut nc_ffn_branch_mk2_bwd_impl(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& proj,
    const at::Tensor& gated,
    const at::Tensor& w_norm,
    const at::Tensor& w_in,
    const at::Tensor& w_out,
    bool need_dx,
    bool need_w_norm,
    bool need_w_in,
    bool need_b_in,
    bool need_w_out,
    bool need_b_out,
    NCFfnDualStreamState* async_dw_ds = nullptr) {
  const bool fuse_db_out_rms = aligned16(dy) && aligned16(x) && aligned16(w_norm);
  auto [dw_out, db_out_gemm] = e113_lt::lt_linear_bwd_dw_db(
      dy, gated, need_w_out, need_b_out && !fuse_db_out_rms, col_sum_fp32);
  auto [d_proj, unused_dg, db_in] = e113_fused_tf32::ffn_wout_dx_swiglu_bwd(
      dy, w_out, proj, gated, c10::nullopt, /*write_dgated=*/false, need_b_in, /*standard_swiglu=*/false);
  (void)unused_dg;

  const bool can_w256_bwd = (need_dx || need_w_norm || (need_b_out && fuse_db_out_rms)) &&
      x.size(1) == 256 && (x.numel() == 0 || aligned16(x)) &&
      (dy.numel() == 0 || aligned16(dy)) && aligned16(w_norm);
  const bool use_async_dw = (async_dw_ds != nullptr) && need_w_in && can_w256_bwd && (x.size(0) > 0);

  at::Tensor dw_in;
  if (use_async_dw) {
    const int dev = x.get_device();
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    C10_CUDA_CHECK(cudaEventRecord(async_dw_ds->ev_a, main_stream.stream()));
    c10::cuda::CUDAStreamGuard g(async_dw_ds->node_stream);
    C10_CUDA_CHECK(cudaStreamWaitEvent(async_dw_ds->node_stream.stream(), async_dw_ds->ev_a, 0));
    for (const auto& t : {d_proj, x, inv_rms, w_norm}) {
      e113_fused_tf32::record_stream_safe(t, async_dw_ds->node_stream);
    }
    at::Tensor xnorm_ephem = e113_fused_tf32::rms_materialize_ephemeral(x, inv_rms, w_norm);
    dw_in = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_proj, xnorm_ephem, true, false, col_sum_fp32));
    C10_CUDA_CHECK(cudaEventRecord(async_dw_ds->join_ev, async_dw_ds->node_stream.stream()));
  } else if (need_w_in) {
    auto xnorm_ephem = e113_fused_tf32::rms_materialize_ephemeral(x, inv_rms, w_norm);
    dw_in = std::get<0>(e113_lt::lt_linear_bwd_dw_db(d_proj, xnorm_ephem, true, false, col_sum_fp32));
  }
  at::Tensor dx, dw_norm, db_out_rms;
  if (need_dx || need_w_norm || (need_b_out && fuse_db_out_rms)) {
    if (can_w256_bwd) {
      std::tie(dx, dw_norm, db_out_rms) = e113_fused_tf32::ffn_win_dx_rms_res_w256_bwd(
          d_proj, w_in, x, inv_rms, w_norm, dy,
          need_dx, need_w_norm, need_b_out && fuse_db_out_rms);
      d_proj = at::Tensor();
    } else {
      auto d_normed = e113_lt::lt_linear_bwd_dx(d_proj, w_in);
      d_proj = at::Tensor();
      std::tie(dx, dw_norm, db_out_rms) = nc_rms_bwd_res_with_db(
          d_normed, x, w_norm, inv_rms, dy, need_w_norm, need_b_out && fuse_db_out_rms);
    }
  }
  at::Tensor db_out = fuse_db_out_rms ? db_out_rms : db_out_gemm;
  return {need_dx ? dx : at::Tensor(), dw_norm, dw_in, db_in, dw_out, db_out};
}

class NCFFNBranchTF32Node : public torch::autograd::Function<NCFFNBranchTF32Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,       // 0: [rows, W] (W = 256 or 1024)
      const at::Tensor& w_norm,  // 1: [W]
      const at::Tensor& w_in,    // 2: [2*H, W] (H = 512 or 2048)
      const at::Tensor& b_in,    // 3: [2*H]
      const at::Tensor& w_out,   // 4: [W, H]
      const at::Tensor& b_out,   // 5: [W]
      double eps) {              // 6
    ctx->set_materialize_grads(false);
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = x.size(0);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;
    const int mk2 = active_nc_mk2_mode();

    if (mk2 == 2) {
      const void* anchor = w_in.const_data_ptr<float>();
      auto w_in_ref = e113_lt::get_cached_fp16_weight(w_in);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto slot_pn = e113_lt::get_delayed_slot(dev, anchor, kRoleFFNProjNobias);
      auto slot_gated = e113_lt::get_delayed_slot(dev, anchor, kRoleFFNGated);

      const float* d_alpha_win = nullptr;
      auto [normed_fp16, inv_rms] = nc_rms_fwd_scaled_fp16(
          x, w_norm, eps, w_in_ref.d_inv_s, &d_alpha_win, slot_pn.scale_if_warm());
      auto proj_nobias_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
          dev, normed_fp16.ref(), w_in_ref, anchor, kRoleFFNProjNobias, d_alpha_win);

      auto gated_fp16 = at::empty({rows, hidden}, x.options().dtype(at::kHalf));
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_wout = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      if (rows > 0) {
        const int64_t total4 = rows * h_vec4;
        if (!slot_gated.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
          init_nc_gate_fwd_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(proj_nobias_fp16.data.const_data_ptr()),
              slot_pn.d_inv_s(),
              reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
              static_cast<int>(rows), static_cast<int>(h_vec4),
              arena.alloc_amax_slot(), arena.alloc_retire_slot(), slot_gated.d_slot);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_gated.host_init_ptr = true;
        }
        const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
        nc_gate_bias_fwd_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(proj_nobias_fp16.data.const_data_ptr()),
            slot_pn.d_slot,
            reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(gated_fp16.data_ptr()),
            slot_gated.d_slot,
            w_out_ref.d_inv_s,
            d_alpha_wout,
            static_cast<int>(rows),
            static_cast<int>(h_vec4));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(
            dev, slot_gated, nullptr, 0, static_cast<int>(h_vec4), static_cast<int>(h_vec4), stream);
      }

      e113_lt::ScaledFp16Ref gated_ref{
          gated_fp16.const_data_ptr(), rows, hidden, hidden, slot_gated.d_inv_s()};
      auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, gated_ref, w_out_ref, b_out, x, d_alpha_wout);
      ctx->save_for_backward({
          x, normed_fp16.data, normed_fp16.inv_s, inv_rms,
          proj_nobias_fp16.data, proj_nobias_fp16.inv_s,
          gated_fp16, slot_gated.inv_s_view,
          b_in, w_norm, w_in, w_out});
      ctx->saved_data["mk2"] = 2;
      return out;
    }

    if (mk2 == 1) {
      auto fwd = nc_ffn_branch_mk2_fwd_impl(x, w_norm, w_in, b_in, w_out, b_out, eps);
      ctx->save_for_backward({x, fwd.inv_rms, fwd.proj, fwd.gated, w_norm, w_in, w_out});
      ctx->saved_data["mk2"] = 1;
      return fwd.out;
    }

    auto [normed, inv_rms] = nc_rms_fwd_fast(x, w_norm, eps);
    auto proj = e113_lt::lt_linear_fwd(normed, w_in, b_in);
    auto gated = at::empty({rows, hidden}, x.options());
    const int64_t total4 = rows * h_vec4;
    if (total4 > 0) {
      const auto stream = at::cuda::getCurrentCUDAStream(dev);
      nc_historical_gate_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
          reinterpret_cast<float4*>(gated.mutable_data_ptr<float>()),
          total4, shift, h_vec4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto out = e113_lt::lt_linear_fwd(gated, w_out, b_out, x);
    ctx->save_for_backward({x, normed, inv_rms, proj, gated, w_norm, w_in, w_out});
    ctx->saved_data["mk2"] = mk2;
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(7);
    const auto s = ctx->get_saved_variables();
    const int mk2 = ctx->saved_data["mk2"].toInt();
    const bool need_w_in = ctx->needs_input_grad(2);
    const bool need_b_in = ctx->needs_input_grad(3);
    const bool need_w_out = ctx->needs_input_grad(4);
    const bool need_b_out = ctx->needs_input_grad(5);
    auto dy = grads[0].contiguous();

    if (mk2 == 2) {
      const auto& x = s[0];
      const auto& normed_fp16_d = s[1];
      const auto& normed_inv_s = s[2];
      const auto& inv_rms = s[3];
      const auto& pn_fp16_d = s[4];
      const auto& pn_inv_s = s[5];
      const auto& gated_fp16 = s[6];
      const auto& gated_inv_s = s[7];
      const auto& b_in = s[8];
      const auto& w_norm = s[9];
      const auto& w_in = s[10];
      const auto& w_out = s[11];

      const int dev = x.get_device();
      const c10::cuda::CUDAGuard guard(dev);
      const int64_t rows = x.size(0);
      const int64_t cols = x.size(1);
      const int64_t hidden = w_out.size(1);
      const int64_t h_vec4 = hidden / 4;
      const void* anchor = w_in.const_data_ptr<float>();

      auto w_in_ref = e113_lt::get_cached_fp16_weight(w_in);
      auto w_out_ref = e113_lt::get_cached_fp16_weight(w_out);
      auto slot_dg = e113_lt::get_delayed_slot(dev, anchor, kRoleFFNDGated);
      auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleFFNDProj);

      e113_lt::ScaledFp16Ref gated_ref{
          gated_fp16.const_data_ptr(), rows, hidden, hidden, gated_inv_s.const_data_ptr<float>()};
      e113_lt::ScaledFp16Ref normed_ref{
          normed_fp16_d.const_data_ptr(), rows, cols, cols, normed_inv_s.const_data_ptr<float>()};

      const float* d_alpha_dx_out = nullptr;
      const float* d_alpha_dw_out = nullptr;
      auto [dy_fp16, db_out] = e113_lt::pack_fp32_to_scaled_fp16(
          dy, need_b_out, anchor, kRoleFFNDy,
          w_out_ref.d_inv_s, &d_alpha_dx_out, gated_ref.d_inv_s, &d_alpha_dw_out, slot_dg.scale_if_warm());
      auto d_gated_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
          dev, dy_fp16.ref(), w_out_ref, anchor, kRoleFFNDGated, d_alpha_dx_out);
      auto dw_out = need_w_out
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), gated_ref, d_alpha_dw_out)
          : at::Tensor();
      dy_fp16 = e113_lt::ScaledFp16Buf{};

      auto d_proj_fp16 = at::empty({rows, 2 * hidden}, x.options().dtype(at::kHalf));
      at::Tensor db_in = need_b_in ? at::zeros({2 * hidden}, x.options()) : at::Tensor();
      auto& arena = e113_lt::get_dev_arena(dev);
      float* d_alpha_dx_in = arena.alloc_scalar();
      float* d_alpha_dw_in = arena.alloc_scalar();
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

      if (rows > 0) {
        const int64_t total4 = rows * h_vec4;
        if (!slot_dp.is_warm()) {
          const int iblocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
          init_nc_gate_bwd_slot_kernel<<<static_cast<unsigned>(iblocks), 256, 0, stream>>>(
              reinterpret_cast<const uint2*>(d_gated_fp16.data.const_data_ptr()),
              slot_dg.d_inv_s(),
              reinterpret_cast<const uint2*>(pn_fp16_d.const_data_ptr()),
              pn_inv_s.const_data_ptr<float>(),
              reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
              static_cast<int>(rows), static_cast<int>(h_vec4),
              arena.alloc_amax_slot(), arena.alloc_retire_slot(), slot_dp.d_slot);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          *slot_dp.host_init_ptr = true;
        }
        const int max_blocks = need_b_in ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
        const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
        nc_gate_bwd_colsum_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(d_gated_fp16.data.const_data_ptr()),
            slot_dg.d_slot,
            reinterpret_cast<const uint2*>(pn_fp16_d.const_data_ptr()),
            pn_inv_s.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(b_in.const_data_ptr<float>()),
            reinterpret_cast<uint2*>(d_proj_fp16.data_ptr()),
            slot_dp.d_slot,
            need_b_in ? arena.partials_ptr() : nullptr,
            need_b_in ? reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()) : nullptr,
            need_b_in ? arena.alloc_retire_slot() : nullptr,
            w_in_ref.d_inv_s, d_alpha_dx_in,
            normed_ref.d_inv_s, d_alpha_dw_in,
            static_cast<int>(rows), static_cast<int>(h_vec4));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        e113_lt::ensure_delayed_slot_init_fp32(
            dev, slot_dp, nullptr, 0, static_cast<int>(2 * h_vec4), static_cast<int>(2 * h_vec4), stream);
      }
      d_gated_fp16 = e113_lt::ScaledFp16Buf{};

      e113_lt::ScaledFp16Ref dp_ref{
          d_proj_fp16.const_data_ptr(), rows, 2 * hidden, 2 * hidden, slot_dp.d_inv_s()};
      auto dw_in = need_w_in
          ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dp_ref, normed_ref, d_alpha_dw_in)
          : at::Tensor();
      auto d_normed = e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w_in_ref, c10::nullopt, d_alpha_dx_in);
      d_proj_fp16 = at::Tensor();
      auto [dx, dw_norm] = nc_rms_bwd_res_fast(d_normed, x, w_norm, inv_rms, dy);

      variable_list out(7);
      if (ctx->needs_input_grad(0)) out[0] = dx;
      if (ctx->needs_input_grad(1)) out[1] = dw_norm;
      out[2] = dw_in;
      out[3] = db_in;
      out[4] = dw_out;
      out[5] = db_out;
      return out;
    }

    if (mk2 == 1) {
      const auto& x = s[0];
      const auto& inv_rms = s[1];
      const auto& proj = s[2];
      const auto& gated = s[3];
      const auto& w_norm = s[4];
      const auto& w_in = s[5];
      const auto& w_out = s[6];
      const c10::cuda::CUDAGuard guard(x.device());
      auto bwd = nc_ffn_branch_mk2_bwd_impl(
          dy, x, inv_rms, proj, gated, w_norm, w_in, w_out,
          ctx->needs_input_grad(0), ctx->needs_input_grad(1),
          need_w_in, need_b_in, need_w_out, need_b_out);
      return {bwd.dx, bwd.dw_norm, bwd.dw_in, bwd.db_in, bwd.dw_out, bwd.db_out, at::Tensor()};
    }

    const auto& x = s[0];
    const auto& normed = s[1];
    const auto& inv_rms = s[2];
    const auto& proj = s[3];
    const auto& gated = s[4];
    const auto& w_norm = s[5];
    const auto& w_in = s[6];
    const auto& w_out = s[7];
    const int dev = x.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = x.size(0);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;
    const bool fuse_db_out_rms = (mk2 >= 1 && aligned16(dy) && aligned16(x) && aligned16(w_norm));

    auto [dw_out, db_out_gemm] = e113_lt::lt_linear_bwd_dw_db(
        dy, gated, need_w_out, need_b_out && !fuse_db_out_rms, col_sum_fp32);
    auto d_gated = e113_lt::lt_linear_bwd_dx(dy, w_out);

    auto d_proj = at::empty_like(proj);
    at::Tensor db_in;
    bool fused_db_in = false;
    if (mk2 == 1 && rows > 0 && need_b_in && (h_vec4 % 64 == 0) &&
        aligned16(d_gated) && aligned16(proj) && aligned16(d_proj)) {
      const auto stream = at::cuda::getCurrentCUDAStream(dev);
      const int x_blocks = static_cast<int>(h_vec4 / 64);
      const int target_splits = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 63) / 64)));
      const int rows_per_split = static_cast<int>((rows + target_splits - 1) / target_splits);
      const int num_splits = static_cast<int>((rows + rows_per_split - 1) / rows_per_split);
      db_in = at::zeros({2 * hidden}, proj.options());
      nc_gate_bwd_2d_atomic_kernel<<<dim3(static_cast<unsigned>(x_blocks), static_cast<unsigned>(num_splits)), dim3(64, 4), 0, stream>>>(
          reinterpret_cast<const float4*>(d_gated.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
          reinterpret_cast<float4*>(d_proj.mutable_data_ptr<float>()),
          db_in.mutable_data_ptr<float>(),
          static_cast<int>(rows),
          static_cast<int>(h_vec4),
          rows_per_split);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      fused_db_in = true;
    } else if (mk2 >= 2 && rows > 0 && need_b_in && (h_vec4 % 64 == 0) &&
        (2 * hidden <= static_cast<int64_t>(e113_lt::DevFp16Arena::kMaxColSumCols)) &&
        aligned16(d_gated) && aligned16(proj) && aligned16(d_proj)) {
      const auto stream = at::cuda::getCurrentCUDAStream(dev);
      auto& arena = e113_lt::get_dev_arena(dev);
      db_in = at::empty({2 * hidden}, proj.options());
      const int num_ctas = std::min<int>(
          static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
          std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      nc_gate_bwd_colsum_fp32_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(d_gated.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
          reinterpret_cast<float4*>(d_proj.mutable_data_ptr<float>()),
          arena.partials_ptr(),
          reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()),
          arena.alloc_retire_slot(),
          static_cast<int>(rows),
          static_cast<int>(h_vec4));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      fused_db_in = true;
    } else if (rows > 0 && need_b_in && (h_vec4 % 64 == 0) &&
               aligned16(d_gated) && aligned16(proj) && aligned16(d_proj)) {
      const auto stream = at::cuda::getCurrentCUDAStream(dev);
      const int x_blocks = static_cast<int>(h_vec4 / 64);
      const int max_splits = std::max<int>(1, 220 / x_blocks);
      const int target_splits = std::min<int>(max_splits, std::max<int>(1, static_cast<int>((rows + 255) / 256)));
      const int rows_per_split = static_cast<int>((rows + target_splits - 1) / target_splits);
      const int num_splits = static_cast<int>((rows + rows_per_split - 1) / rows_per_split);
      const int out_cols = static_cast<int>(2 * hidden);
      const int out_vec_cols = static_cast<int>(2 * h_vec4);
      db_in = at::empty({out_cols}, proj.options());
      const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(num_splits));
      if (num_splits == 1) {
        nc_historical_gate_bwd_partials_kernel<<<grid, dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const float4*>(d_gated.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_proj.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()),
            static_cast<int>(rows), static_cast<int>(h_vec4), rows_per_split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        auto partials = at::empty({num_splits, out_cols}, proj.options());
        nc_historical_gate_bwd_partials_kernel<<<grid, dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const float4*>(d_gated.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_proj.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()),
            static_cast<int>(rows), static_cast<int>(h_vec4), rows_per_split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        reduce_float4_partials_kernel<<<static_cast<unsigned>((out_vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
            reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
            num_splits, out_vec_cols, reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      fused_db_in = true;
    } else {
      const int64_t total4 = rows * h_vec4;
      if (total4 > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream(dev);
        nc_historical_gate_bwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(d_gated.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_proj.mutable_data_ptr<float>()),
            total4, shift, h_vec4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    }
    d_gated = at::Tensor();

    auto [dw_in, db_in_fb] = e113_lt::lt_linear_bwd_dw_db(
        d_proj, normed, need_w_in, need_b_in && !fused_db_in, col_sum_fp32);
    if (!fused_db_in) db_in = db_in_fb;
    auto d_normed = e113_lt::lt_linear_bwd_dx(d_proj, w_in);
    d_proj = at::Tensor();
    auto [dx, dw_norm, db_out_rms] = nc_rms_bwd_res_with_db(
        d_normed, x, w_norm, inv_rms, dy, ctx->needs_input_grad(1), need_b_out && fuse_db_out_rms);
    at::Tensor db_out = fuse_db_out_rms ? db_out_rms : db_out_gemm;

    variable_list out(7);
    if (ctx->needs_input_grad(0)) out[0] = dx;
    if (ctx->needs_input_grad(1)) out[1] = dw_norm;
    out[2] = dw_in;
    out[3] = db_in;
    out[4] = dw_out;
    out[5] = db_out;
    return out;
  }
};

at::Tensor nc_linear_tf32_autograd(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  return NCLinearTF32Node::apply(x, w, b);
}

at::Tensor nc_reverse_mlp_tf32_autograd(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2) {
  return NCReverseMLPTF32Node::apply(x, w1, b1, w2, b2, c10::nullopt);
}

at::Tensor nc_reverse_mlp_residual_tf32_autograd(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    const at::Tensor& residual) {
  return NCReverseMLPTF32Node::apply(x, w1, b1, w2, b2, residual);
}

at::Tensor nc_ffn_branch_tf32_autograd(
    const at::Tensor& x,
    const at::Tensor& w_norm,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    double eps) {
  return NCFFNBranchTF32Node::apply(x, w_norm, w_in, b_in, w_out, b_out, eps);
}

class NCPointwiseFFNDualStreamNode : public torch::autograd::Function<NCPointwiseFFNDualStreamNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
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
    ctx->set_materialize_grads(false);
    const int dev = nodes.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_nc_dual_stream_state(dev);

    C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
    C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
    for (const auto& t : {nodes, nw_norm, nw_in, nb_in, nw_out, nb_out}) {
      e113_fused_tf32::record_stream_safe(t, ds.node_stream);
    }

    NCFFNBranchMK2FwdOut nfwd;
    {
      c10::cuda::CUDAStreamGuard node_guard(ds.node_stream);
      nfwd = nc_ffn_branch_mk2_fwd_impl(nodes, nw_norm, nw_in, nb_in, nw_out, nb_out, node_eps);
    }
    C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));

    NCFFNBranchMK2FwdOut efwd = nc_ffn_branch_mk2_fwd_impl(edges, ew_norm, ew_in, eb_in, ew_out, eb_out, edge_eps);

    C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
    for (const auto& t : {nfwd.out, nfwd.inv_rms, nfwd.proj, nfwd.gated}) {
      e113_fused_tf32::record_stream_safe(t, main_stream);
    }

    ctx->save_for_backward({
        nodes, nfwd.inv_rms, nfwd.proj, nfwd.gated, nw_norm, nw_in, nw_out,
        edges, efwd.inv_rms, efwd.proj, efwd.gated, ew_norm, ew_in, ew_out});
    return {nfwd.out, efwd.out};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const bool has_dn = grads[0].defined();
    const bool has_de = grads[1].defined();
    if (!has_dn && !has_de) {
      return variable_list(14);
    }
    const auto s = ctx->get_saved_variables();
    const auto& nodes = s[0];
    const auto& n_inv_rms = s[1];
    const auto& n_proj = s[2];
    const auto& n_gated = s[3];
    const auto& nw_norm = s[4];
    const auto& nw_in = s[5];
    const auto& nw_out = s[6];
    const auto& edges = s[7];
    const auto& e_inv_rms = s[8];
    const auto& e_proj = s[9];
    const auto& e_gated = s[10];
    const auto& ew_norm = s[11];
    const auto& ew_in = s[12];
    const auto& ew_out = s[13];

    const int dev = nodes.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    at::Tensor dn_c = has_dn ? grads[0].contiguous() : at::Tensor();
    at::Tensor de_c = has_de ? grads[1].contiguous() : at::Tensor();

    NCFFNBranchMK2BwdOut nbwd;
    NCFFNBranchMK2BwdOut ebwd;

    if (has_dn && has_de) {
      auto main_stream = at::cuda::getCurrentCUDAStream(dev);
      auto& ds = get_nc_dual_stream_state(dev);
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      for (const auto& t : {dn_c, nodes, n_inv_rms, n_proj, n_gated, nw_norm, nw_in, nw_out}) {
        e113_fused_tf32::record_stream_safe(t, ds.node_stream);
      }
      {
        c10::cuda::CUDAStreamGuard node_guard(ds.node_stream);
        nbwd = nc_ffn_branch_mk2_bwd_impl(
            dn_c, nodes, n_inv_rms, n_proj, n_gated, nw_norm, nw_in, nw_out,
            ctx->needs_input_grad(0), ctx->needs_input_grad(2),
            ctx->needs_input_grad(3), ctx->needs_input_grad(4),
            ctx->needs_input_grad(5), ctx->needs_input_grad(6));
      }
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));

      ebwd = nc_ffn_branch_mk2_bwd_impl(
          de_c, edges, e_inv_rms, e_proj, e_gated, ew_norm, ew_in, ew_out,
          ctx->needs_input_grad(1), ctx->needs_input_grad(7),
          ctx->needs_input_grad(8), ctx->needs_input_grad(9),
          ctx->needs_input_grad(10), ctx->needs_input_grad(11));

      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      for (const auto& t : {nbwd.dx, nbwd.dw_norm, nbwd.dw_in, nbwd.db_in, nbwd.dw_out, nbwd.db_out}) {
        e113_fused_tf32::record_stream_safe(t, main_stream);
      }
    } else {
      if (has_dn) {
        nbwd = nc_ffn_branch_mk2_bwd_impl(
            dn_c, nodes, n_inv_rms, n_proj, n_gated, nw_norm, nw_in, nw_out,
            ctx->needs_input_grad(0), ctx->needs_input_grad(2),
            ctx->needs_input_grad(3), ctx->needs_input_grad(4),
            ctx->needs_input_grad(5), ctx->needs_input_grad(6));
      }
      if (has_de) {
        ebwd = nc_ffn_branch_mk2_bwd_impl(
            de_c, edges, e_inv_rms, e_proj, e_gated, ew_norm, ew_in, ew_out,
            ctx->needs_input_grad(1), ctx->needs_input_grad(7),
            ctx->needs_input_grad(8), ctx->needs_input_grad(9),
            ctx->needs_input_grad(10), ctx->needs_input_grad(11));
      }
    }

    return {
        nbwd.dx, ebwd.dx,
        nbwd.dw_norm, nbwd.dw_in, nbwd.db_in, nbwd.dw_out, nbwd.db_out,
        ebwd.dw_norm, ebwd.dw_in, ebwd.db_in, ebwd.dw_out, ebwd.db_out,
        at::Tensor(), at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> nc_pointwise_ffn_dual_stream_autograd(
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
  auto outs = NCPointwiseFFNDualStreamNode::apply(
      nodes, edges,
      nw_norm, nw_in, nb_in, nw_out, nb_out,
      ew_norm, ew_in, eb_in, ew_out, eb_out,
      node_eps, edge_eps);
  return {outs[0], outs[1]};
}

// =============================================================================
// Pure-TF32 Full-Layer NC ReverseFusion (0 [E, 512] packed HBM buffers)
// =============================================================================
__device__ __forceinline__ float nc_f4_sum(float4 v) {
  return __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w));
}

__device__ __forceinline__ float4 nc_gather_rev_pair_f4(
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

__global__ __launch_bounds__(128, 8) void nc_rev_prep_ln_fwd_fp32_kernel(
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

    const float s = warp_reduce_sum(nc_f4_sum(xv));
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

__global__ __launch_bounds__(256) void nc_rev_silu_bwd_colsum_fp32_kernel(
    const float4* __restrict__ dh4,
    const float4* __restrict__ pre4,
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
    const float4 dp = make_float4(
        nc_silu_b(dh.x, x.x), nc_silu_b(dh.y, x.y),
        nc_silu_b(dh.z, x.z), nc_silu_b(dh.w, x.w));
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

__global__ __launch_bounds__(256) void nc_rev_ln_bwd_partials_kernel(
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
  const bool want_wb = (partials_wb4 != nullptr);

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
      const float4 xv = nc_gather_rev_pair_f4(edges4, cutoff, reverse, valid, r, tx);
      const float mu = mean_in[r];
      rstd = rstd_in[r];
      xhat = f4_scale(make_float4(__fsub_rn(xv.x, mu), __fsub_rn(xv.y, mu), __fsub_rn(xv.z, mu), __fsub_rn(xv.w, mu)), rstd);
      if (want_wb) {
        acc_db = f4_add(acc_db, dy);
        acc_dw = f4_add(acc_dw, f4_mul(dy, xhat));
      }
      g = f4_mul(dy, gw);
      m1 = nc_f4_sum(g);
      m2 = nc_f4_sum(f4_mul(g, xhat));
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
      dpacked4[static_cast<int64_t>(r) * 128 + tx] = f4_scale(g_bar, rstd);
    }
    __syncthreads();
  }

  if (want_wb) {
    __shared__ float4 smem_w[2][128];
    __shared__ float4 smem_b[2][128];
    smem_w[ty][tx] = acc_dw;
    smem_b[ty][tx] = acc_db;
    __syncthreads();
    if (ty == 0) {
      partials_wb4[static_cast<int64_t>(bid) * 256 + tx] = f4_add(smem_w[0][tx], smem_w[1][tx]);
      partials_wb4[static_cast<int64_t>(bid) * 256 + 128 + tx] = f4_add(smem_b[0][tx], smem_b[1][tx]);
      __threadfence();
    }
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
        if (d_ln_w4 != nullptr) d_ln_w4[tid] = sum;
      } else {
        if (d_ln_b4 != nullptr) d_ln_b4[tid - 128] = sum;
      }
      if (tid == 0) *retire_cnt = 0u;
    }
  }
}

__global__ __launch_bounds__(256) void nc_reverse_transpose_colsum_w256_kernel(
    const float4* __restrict__ packed_grad4,
    const float4* __restrict__ residual_grad4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    float4* __restrict__ edge_grad4,
    float4* __restrict__ partials_db2_4,
    float4* __restrict__ db2_4,
    uint32_t* __restrict__ retire_cnt,
    int rows) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc_db2 = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int row = r_begin + ty; row < r_end; row += 4) {
    const float4 rg = residual_grad4[static_cast<int64_t>(row) * 64 + tx];
    if (db2_4 != nullptr) acc_db2 = f4_add(acc_db2, rg);
    if (edge_grad4 != nullptr) {
      float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
      if (cutoff[row] > 0.0f) {
        const float4 dg = packed_grad4[static_cast<int64_t>(row) * 128 + tx];
        float4 refg = valid[row]
            ? packed_grad4[reverse[row] * 128 + 64 + tx]
            : make_float4(0.f, 0.f, 0.f, 0.f);
        if (refg.x == 0.0f) refg.x = 0.0f;
        if (refg.y == 0.0f) refg.y = 0.0f;
        if (refg.z == 0.0f) refg.z = 0.0f;
        if (refg.w == 0.0f) refg.w = 0.0f;
        eg = f4_add(f4_add(rg, dg), refg);
      }
      edge_grad4[static_cast<int64_t>(row) * 64 + tx] = eg;
    }
  }
  if (db2_4 != nullptr) {
    __shared__ float4 smem[4][64];
    smem[ty][tx] = acc_db2;
    __syncthreads();
    if (ty == 0) {
      partials_db2_4[static_cast<int64_t>(bid) * 64 + tx] =
          f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
      __threadfence();
    }
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials_db2_4, db2_4, retire_cnt);
  }
}

inline at::Tensor nc_prep_aligned16(const at::Tensor& t) {
  if (!t.defined()) return t;
  auto c = t.contiguous();
  if ((reinterpret_cast<std::uintptr_t>(c.const_data_ptr()) & 15u) == 0u) return c;
  return c.clone(at::MemoryFormat::Contiguous);
}

__device__ __forceinline__ float4 nc_rev_ln_row_dx_128(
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
  const float m1 = warp_reduce_sum(nc_f4_sum(g));
  const float m2 = warp_reduce_sum(nc_f4_sum(f4_mul(g, xhat)));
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

__device__ __forceinline__ void nc_rev_write_edge_vjp(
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
  }
  d_edges4[off] = eg;
}

template <bool kWantWb>
__global__ __launch_bounds__(128, 8) void nc_rev_ln_b1_paired_kernel(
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
    int rows) {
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
    const float4 dx_owner = nc_rev_ln_row_dx_128(
        x_owner, dy_owner, gw, mean_in[owner], rstd_in[owner], sRed_o, kWantWb, acc_dw, acc_db);

    if (distinct) {
      const float4 x_mate = smem_vec[1 ^ half][col];
      const float4 dy_mate = dnorm4[static_cast<int64_t>(mate) * 128 + tid];
      const float4 dx_mate = nc_rev_ln_row_dx_128(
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
        nc_rev_write_edge_vjp(d_edges4, dy_res4, out_row, col, out_dg, out_refg, out_active);
      }
    } else if (d_edges4 != nullptr) {
      if (half == 1) {
        smem_vec[0][col] = exists ? dx_owner : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncthreads();
      if (half == 0) {
        nc_rev_write_edge_vjp(d_edges4, dy_res4, owner, col, dx_owner, smem_vec[0][col], active_owner);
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

class NCReverseFusionFullTF32Node : public torch::autograd::Function<NCReverseFusionFullTF32Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& edges,     // 0: [E, 256]
      const at::Tensor& baseline,  // 1: [E, 256]
      const at::Tensor& cutoff,    // 2: [E]
      const at::Tensor& reverse,   // 3: [E] int64
      const at::Tensor& valid,     // 4: [E] bool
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
    auto edges_c = nc_prep_aligned16(edges);
    auto base_c = nc_prep_aligned16(baseline);
    const int64_t rows = edges_c.size(0);
    const auto stream = at::cuda::getCurrentCUDAStream(dev);

    auto residual = at::empty({rows, 256}, edges_c.options());
    auto normed = at::empty({rows, 512}, edges_c.options());
    auto mean = at::empty({rows}, edges_c.options());
    auto rstd = at::empty({rows}, edges_c.options());
    if (rows > 0) {
      const int blocks = std::min<int>(880, std::max<int>(1, static_cast<int>(rows)));
      nc_rev_prep_ln_fwd_fp32_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
          reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(base_c.const_data_ptr<float>()),
          cutoff.const_data_ptr<float>(),
          reverse.const_data_ptr<int64_t>(),
          valid.const_data_ptr<bool>(),
          reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
          reinterpret_cast<const float4*>(ln_b.const_data_ptr<float>()),
          reinterpret_cast<float4*>(residual.mutable_data_ptr<float>()),
          reinterpret_cast<float4*>(normed.mutable_data_ptr<float>()),
          mean.mutable_data_ptr<float>(),
          rstd.mutable_data_ptr<float>(),
          static_cast<int>(rows),
          static_cast<float>(eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto [pre, hid_ephem] = e113_fused_tf32::rev_lin1_bias_silu_fwd(
        normed, w1, b1, /*ephemeral_hidden=*/true);
    auto out = e113_lt::lt_linear_fwd(hid_ephem, w2, b2, residual);
    residual = at::Tensor();

    ctx->save_for_backward({
        edges_c, cutoff, reverse, valid, ln_w, w1, w2,
        mean.detach(), rstd.detach(), normed.detach(), pre.detach()});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(12);
    const auto s = ctx->get_saved_variables();
    const auto& edges_c = s[0];
    const auto& cutoff  = s[1];
    const auto& reverse = s[2];
    const auto& valid   = s[3];
    const auto& ln_w    = s[4];
    const auto& w1      = s[5];
    const auto& w2      = s[6];
    const auto& mean    = s[7];
    const auto& rstd    = s[8];
    const auto& normed  = s[9];
    const auto& pre     = s[10];

    const int dev = edges_c.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const int64_t rows = edges_c.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    auto dy_c = nc_prep_aligned16(grads[0]);

    const bool need_edges = ctx->needs_input_grad(0);
    const bool need_base  = ctx->needs_input_grad(1);
    const bool need_ln_w  = ctx->needs_input_grad(5);
    const bool need_ln_b  = ctx->needs_input_grad(6);
    const bool need_w1    = ctx->needs_input_grad(7);
    const bool need_b1    = ctx->needs_input_grad(8);
    const bool need_w2    = ctx->needs_input_grad(9);
    const bool need_b2    = ctx->needs_input_grad(10);

    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_nc_dw_stream_state(dev);
    bool used_ds = false;
    const bool run_dx1 = need_edges || need_ln_w || need_ln_b || need_w1 || need_b1;
    const bool plan_rev_ds = run_dx1 && (need_edges || need_ln_w || need_ln_b) && (need_w2 || need_b2 || need_w1);
    at::Tensor dp, hid_ephem, db1;
    if (run_dx1) {
      auto [dp_t, hid_t, db1_t] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
          dy_c, w2, pre, c10::nullopt, c10::nullopt, 0,
          /*write_dhidden=*/false, need_b1,
          /*write_hidden_act=*/need_w2);
      dp = dp_t;
      hid_ephem = hid_t;
      db1 = db1_t;
    }

    at::Tensor dw2, db2, dw1;
    const bool run_ln_bwd = dp.defined() && (need_edges || need_ln_w || need_ln_b);
    if (run_ln_bwd && (need_w2 || need_b2 || (need_w1 && dp.defined()))) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      at::cuda::CUDAStreamGuard g(ds.node_stream);
      C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
      if (need_w2 || need_b2) e113_fused_tf32::record_stream_safe(dy_c, ds.node_stream);
      if (need_w2) {
        e113_fused_tf32::record_stream_safe(hid_ephem, ds.node_stream);
        dw2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, hid_ephem, true, false, col_sum_fp32));
      }
      if (need_b2) db2 = col_sum_fp32(dy_c);
      if (need_w1 && dp.defined()) {
        e113_fused_tf32::record_stream_safe(dp, ds.node_stream);
        e113_fused_tf32::record_stream_safe(normed, ds.node_stream);
        dw1 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp, normed, true, false, col_sum_fp32));
      }
      used_ds = true;
    } else {
      if (need_w2) {
        dw2 = run_dx1
            ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, hid_ephem, true, false, col_sum_fp32))
            : e113_lt::lt_silu_bwd_dw(dy_c, pre);
      }
      if (need_b2) db2 = col_sum_fp32(dy_c);
      if (need_w1) {
        dw1 = dp.defined()
            ? std::get<0>(e113_lt::lt_linear_bwd_dw_db(dp, normed, true, false, col_sum_fp32))
            : at::zeros_like(w1);
      }
    }
    if (need_w1 && !dp.defined() && !dw1.defined()) {
      dw1 = at::zeros_like(w1);
    }

    at::Tensor d_edges = need_edges ? at::empty({rows, 256}, edges_c.options()) : at::Tensor();
    at::Tensor d_ln_w  = need_ln_w ? at::empty({512}, edges_c.options()) : at::Tensor();
    at::Tensor d_ln_b  = need_ln_b ? at::empty({512}, edges_c.options()) : at::Tensor();

    if (dp.defined() && (need_edges || need_ln_w || need_ln_b)) {
      auto dnorm = e113_lt::lt_linear_bwd_dx(dp, w1);
      dp = at::Tensor();
      if (rows > 0) {
        const int blocks = std::min<int>(440, std::max<int>(1, static_cast<int>((rows + 3) / 4)));
        const bool want_wb = need_ln_w || need_ln_b;
        auto& scratch = e113_fused_tf32::get_stream_scratch(dev, stream);
        float4* partials4 = want_wb
            ? reinterpret_cast<float4*>(scratch.partials.data_ptr<float>())
            : nullptr;
        float4* de_p = need_edges ? reinterpret_cast<float4*>(d_edges.mutable_data_ptr<float>()) : nullptr;
        const float4* dy_p = reinterpret_cast<const float4*>(dy_c.const_data_ptr<float>());
        if (want_wb) {
          nc_rev_ln_b1_paired_kernel<true><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
              reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
              dy_p,
              cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
              reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
              mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
              de_p, partials4, static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          if (need_ln_w) {
            e113_fused_tf32::launch_reduce_partials_fp64(
                partials4, blocks, 256, 0, 128,
                reinterpret_cast<float4*>(d_ln_w.mutable_data_ptr<float>()), false, stream);
          }
          if (need_ln_b) {
            e113_fused_tf32::launch_reduce_partials_fp64(
                partials4, blocks, 256, 128, 128,
                reinterpret_cast<float4*>(d_ln_b.mutable_data_ptr<float>()), false, stream);
          }
        } else {
          nc_rev_ln_b1_paired_kernel<false><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
              reinterpret_cast<const float4*>(dnorm.const_data_ptr<float>()),
              reinterpret_cast<const float4*>(edges_c.const_data_ptr<float>()),
              dy_p,
              cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
              reinterpret_cast<const float4*>(ln_w.const_data_ptr<float>()),
              mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
              de_p, nullptr, static_cast<int>(rows));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
      } else {
        if (need_ln_w) d_ln_w.zero_();
        if (need_ln_b) d_ln_b.zero_();
      }
    } else {
      if (need_ln_w) d_ln_w.zero_();
      if (need_ln_b) d_ln_b.zero_();
      if (need_edges && rows > 0) d_edges.copy_(dy_c);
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
        need_base ? dy_c : at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        at::Tensor(),
        d_ln_w,
        d_ln_b,
        dw1,
        db1,
        dw2,
        db2,
        at::Tensor()};
  }
};

at::Tensor nc_reverse_fusion_full_tf32_autograd(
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
  return NCReverseFusionFullTF32Node::apply(
      edges, baseline, cutoff, reverse, valid, ln_w, ln_b, w1, b1, w2, b2, eps);
}

// =============================================================================
// Fused Sync-Free valid_labels.loss Tail + 28-Slot Metric Reduction (NC & C)
// =============================================================================
constexpr float kPetSE = static_cast<float>(0.7373145837052804);
constexpr float kPetSF = static_cast<float>(2.819273232281288);
constexpr float kPetSS = static_cast<float>(0.054621378929797154);
constexpr float kInvSE = 1.0f / kPetSE;
constexpr float kInvSF = 1.0f / kPetSF;
constexpr float kInvSS = 1.0f / kPetSS;
constexpr float kDeltaCE  = static_cast<float>(0.0038058995603994098);
constexpr float kDeltaCF  = static_cast<float>(0.010149065494398425);
constexpr float kDeltaCS  = static_cast<float>(0.0076117991207988196);
constexpr float kDeltaAuxF = static_cast<float>(0.02 / 2.819273232281288);
constexpr float kDeltaAuxS = 0.005f;
constexpr float kDeltaNCE = 0.015f;

__device__ __forceinline__ float pet_huber_val(float err, float delta) {
  const float a = fabsf(err);
  return (a < delta) ? (0.5f * err * err) : (delta * (a - 0.5f * delta));
}

__device__ __forceinline__ float pet_huber_grad(float err, float delta) {
  const float a = fabsf(err);
  return (a < delta) ? err : ((err >= 0.0f) ? delta : -delta);
}

__device__ __forceinline__ float pet_cos3(float px, float py, float pz, float tx, float ty, float tz) {
  const float dot = __fmaf_rn(px, tx, __fmaf_rn(py, ty, __fmul_rn(pz, tz)));
  const float np = fmaxf(sqrtf(__fmaf_rn(px, px, __fmaf_rn(py, py, __fmul_rn(pz, pz)))), 1.0e-8f);
  const float nt = fmaxf(sqrtf(__fmaf_rn(tx, tx, __fmaf_rn(ty, ty, __fmul_rn(tz, tz)))), 1.0e-8f);
  return dot / (np * nt);
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, mask);
  }
  return val;
}

__device__ __forceinline__ int64_t warp_reduce_sum_i64(int64_t val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, mask);
  }
  return val;
}

template <bool kConservative, bool kAllValid>
__global__ __launch_bounds__(128) void fast_valid_labels_struct_fwd_kernel(
    const float* __restrict__ ep,
    const float* __restrict__ sp_raw,
    const float* __restrict__ direct_s_raw,
    const float* __restrict__ et,
    const float* __restrict__ st_raw,
    const int64_t* __restrict__ n_node,
    const float* __restrict__ vol,
    const float* __restrict__ rot_grad,
    int B,
    int sp_cols,
    int ds_cols,
    int st_cols,
    double* __restrict__ d_acc,
    unsigned long long* __restrict__ i_cnt) {
  constexpr int kVoigt9[9] = {0, 5, 4, 5, 1, 3, 4, 3, 2};
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Structure accumulators (12 doubles):
  //  0: d_acc[0]  huber_energy
  //  1: d_acc[2]  huber_stress
  //  2: d_acc[4]  huber_aux_stress
  //  3: d_acc[5]  ef_mae
  //  4: d_acc[6]  ef_mse
  //  5: d_acc[9]  serr_mae
  //  6: d_acc[10] serr_mse
  //  7: d_acc[13] dse_mae
  //  8: d_acc[14] dse_mse
  //  9: d_acc[15] phys_serr_mae
  // 10: d_acc[16] phys_serr_mse
  // 11: d_acc[25] rot_grad_norm
  double loc[12];
  #pragma unroll
  for (int i = 0; i < 12; ++i) loc[i] = 0.0;
  int64_t cnt_e = 0;
  int64_t cnt_s = 0;

  for (int b = blockIdx.x * 128 + tid; b < B; b += gridDim.x * 128) {
    const float nb = static_cast<float>(n_node[b]);
    const float inv_nb = 1.0f / nb;

    // 1. Energy
    const float ep_v = ep[b];
    const float et_v = et[b];
    float ef_v;
    if constexpr (kAllValid) {
      ef_v = (ep_v - et_v) * inv_nb;
    } else {
      const bool me = !isnan(et_v);
      ef_v = (me ? (ep_v - et_v) : (ep_v * 0.0f)) * inv_nb;
      cnt_e += me ? 1 : 0;
    }
    const float delta_e = kConservative ? kDeltaCE : kDeltaNCE;
    loc[0] += static_cast<double>(pet_huber_val(ef_v * kInvSE, delta_e));
    loc[3] += static_cast<double>(fabsf(ef_v));
    loc[4] += static_cast<double>(ef_v * ef_v);

    // 2. Stress (9 full components)
    const float vn = kConservative ? (vol[b] * inv_nb) : 1.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int ds_idx = (ds_cols == 6) ? kVoigt9[k] : k;
      const int st_idx = (st_cols == 6) ? kVoigt9[k] : k;
      const float ds_v = direct_s_raw[static_cast<int64_t>(b) * ds_cols + ds_idx];
      const float st_v = st_raw[static_cast<int64_t>(b) * st_cols + st_idx];
      const float sp_v = kConservative
          ? sp_raw[static_cast<int64_t>(b) * sp_cols + ((sp_cols == 6) ? kVoigt9[k] : k)]
          : ds_v;

      float phys_s, dse_v;
      if constexpr (kAllValid) {
        phys_s = sp_v - st_v;
        dse_v = kConservative ? (ds_v - st_v) : phys_s;
      } else {
        const bool ms = !isnan(st_v);
        phys_s = ms ? (sp_v - st_v) : (sp_v * 0.0f);
        dse_v = kConservative ? (ms ? (ds_v - st_v) : (ds_v * 0.0f)) : phys_s;
        cnt_s += ms ? 1 : 0;
      }
      const float serr_v = kConservative ? (phys_s * vn) : phys_s;
      if constexpr (kConservative) {
        loc[1] += static_cast<double>(pet_huber_val(serr_v * kInvSE, kDeltaCS));
        loc[2] += static_cast<double>(pet_huber_val(dse_v * kInvSS, kDeltaAuxS));
      } else {
        loc[1] += static_cast<double>(pet_huber_val(serr_v * kInvSS, kDeltaAuxS));
      }
      loc[5]  += static_cast<double>(fabsf(serr_v));
      loc[6]  += static_cast<double>(serr_v * serr_v);
      loc[7]  += static_cast<double>(fabsf(dse_v));
      loc[8]  += static_cast<double>(dse_v * dse_v);
      loc[9]  += static_cast<double>(fabsf(phys_s));
      loc[10] += static_cast<double>(phys_s * phys_s);
    }

    // 3. Rotational grad norm (C only)
    if constexpr (kConservative) {
      const float* rg = rot_grad + static_cast<int64_t>(b) * 9;
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 9; ++k) sq = __fmaf_rn(rg[k], rg[k], sq);
      loc[11] += static_cast<double>(sqrtf(sq) * inv_nb);
    }
  }

  __shared__ double sWarp[4][12];
  #pragma unroll
  for (int i = 0; i < 12; ++i) {
    double v = warp_reduce_sum_f64(loc[i]);
    if (lane == 0) sWarp[warp][i] = v;
  }
  __shared__ int64_t sCnt[4][2];
  if constexpr (!kAllValid) {
    cnt_e = warp_reduce_sum_i64(cnt_e);
    cnt_s = warp_reduce_sum_i64(cnt_s);
    if (lane == 0) {
      sCnt[warp][0] = cnt_e;
      sCnt[warp][1] = cnt_s;
    }
  }
  __syncthreads();

  if (tid < 12) {
    constexpr int kMap[12] = {0, 2, 4, 5, 6, 9, 10, 13, 14, 15, 16, 25};
    const double sum = (sWarp[0][tid] + sWarp[1][tid]) + (sWarp[2][tid] + sWarp[3][tid]);
    if (sum != 0.0 || !isfinite(sum)) {
      atomicAdd(&d_acc[kMap[tid]], sum);
    }
  }
  if constexpr (!kAllValid) {
    if (tid == 16) {
      const int64_t ce = (sCnt[0][0] + sCnt[1][0]) + (sCnt[2][0] + sCnt[3][0]);
      const int64_t cs = (sCnt[0][1] + sCnt[1][1]) + (sCnt[2][1] + sCnt[3][1]);
      if (ce > 0) atomicAdd(&i_cnt[0], static_cast<unsigned long long>(ce));
      if (cs > 0) atomicAdd(&i_cnt[2], static_cast<unsigned long long>(cs));
    }
  }
}

template <bool kConservative, bool kAllValid>
__global__ __launch_bounds__(256) void fast_valid_labels_atom_fwd_kernel(
    const float* __restrict__ fp,
    const float* __restrict__ direct_f,
    const float* __restrict__ ft,
    int N,
    double* __restrict__ d_acc,
    unsigned long long* __restrict__ i_cnt) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Atom accumulators (14 doubles):
  //  0: d_acc[1]  huber_forces
  //  1: d_acc[3]  huber_aux_forces
  //  2: d_acc[7]  ferr_mae
  //  3: d_acc[8]  ferr_mse
  //  4: d_acc[11] dfe_mae
  //  5: d_acc[12] dfe_mse
  //  6: d_acc[17] ncf_mae_x
  //  7: d_acc[18] ncf_mae_y
  //  8: d_acc[19] ncf_mae_z
  //  9: d_acc[20] ncf_cos
  // 10: d_acc[21] f_mae_x
  // 11: d_acc[22] f_mae_y
  // 12: d_acc[23] f_mae_z
  // 13: d_acc[24] f_cos
  double loc[14];
  #pragma unroll
  for (int i = 0; i < 14; ++i) loc[i] = 0.0;
  int64_t cnt_f = 0, cnt_fx = 0, cnt_fy = 0, cnt_fz = 0, cnt_frow = 0;

  for (int i = blockIdx.x * 256 + tid; i < N; i += gridDim.x * 256) {
    const int64_t base = static_cast<int64_t>(i) * 3;
    const float dfx = direct_f[base + 0], dfy = direct_f[base + 1], dfz = direct_f[base + 2];
    const float ftx = ft[base + 0],       fty = ft[base + 1],       ftz = ft[base + 2];
    const float fpx = kConservative ? fp[base + 0] : dfx;
    const float fpy = kConservative ? fp[base + 1] : dfy;
    const float fpz = kConservative ? fp[base + 2] : dfz;

    float ex_f, ey_f, ez_f, ex_d, ey_d, ez_d;
    float stx = ftx, sty = fty, stz = ftz;
    bool row_ok = true;
    if constexpr (kAllValid) {
      ex_d = dfx - ftx; ey_d = dfy - fty; ez_d = dfz - ftz;
      ex_f = kConservative ? (fpx - ftx) : ex_d;
      ey_f = kConservative ? (fpy - fty) : ey_d;
      ez_f = kConservative ? (fpz - ftz) : ez_d;
    } else {
      const bool mx = !isnan(ftx), my = !isnan(fty), mz = !isnan(ftz);
      row_ok = mx && my && mz;
      stx = mx ? ftx : 0.0f; sty = my ? fty : 0.0f; stz = mz ? ftz : 0.0f;
      ex_d = mx ? (dfx - stx) : (dfx * 0.0f);
      ey_d = my ? (dfy - sty) : (dfy * 0.0f);
      ez_d = mz ? (dfz - stz) : (dfz * 0.0f);
      ex_f = kConservative ? (mx ? (fpx - stx) : (fpx * 0.0f)) : ex_d;
      ey_f = kConservative ? (my ? (fpy - sty) : (fpy * 0.0f)) : ey_d;
      ez_f = kConservative ? (mz ? (fpz - stz) : (fpz * 0.0f)) : ez_d;
      cnt_fx += mx ? 1 : 0;
      cnt_fy += my ? 1 : 0;
      cnt_fz += mz ? 1 : 0;
      cnt_f += (mx ? 1 : 0) + (my ? 1 : 0) + (mz ? 1 : 0);
      cnt_frow += row_ok ? 1 : 0;
    }

    if constexpr (kConservative) {
      loc[0] += static_cast<double>(pet_huber_val(ex_f * kInvSE, kDeltaCF) +
                                    pet_huber_val(ey_f * kInvSE, kDeltaCF) +
                                    pet_huber_val(ez_f * kInvSE, kDeltaCF));
      loc[1] += static_cast<double>(pet_huber_val(ex_d * kInvSF, kDeltaAuxF) +
                                    pet_huber_val(ey_d * kInvSF, kDeltaAuxF) +
                                    pet_huber_val(ez_d * kInvSF, kDeltaAuxF));
    } else {
      loc[0] += static_cast<double>(pet_huber_val(ex_f * kInvSF, kDeltaAuxF) +
                                    pet_huber_val(ey_f * kInvSF, kDeltaAuxF) +
                                    pet_huber_val(ez_f * kInvSF, kDeltaAuxF));
    }

    const float ax_d = fabsf(ex_d), ay_d = fabsf(ey_d), az_d = fabsf(ez_d);
    const float ax_f = kConservative ? fabsf(ex_f) : ax_d;
    const float ay_f = kConservative ? fabsf(ey_f) : ay_d;
    const float az_f = kConservative ? fabsf(ez_f) : az_d;

    loc[2] += static_cast<double>(ax_f + ay_f + az_f);
    loc[3] += static_cast<double>(ex_f * ex_f + ey_f * ey_f + ez_f * ez_f);
    loc[4] += static_cast<double>(ax_d + ay_d + az_d);
    loc[5] += static_cast<double>(ex_d * ex_d + ey_d * ey_d + ez_d * ez_d);
    loc[6] += static_cast<double>(ax_d);
    loc[7] += static_cast<double>(ay_d);
    loc[8] += static_cast<double>(az_d);

    float cos_d = pet_cos3(dfx, dfy, dfz, stx, sty, stz);
    if constexpr (!kAllValid) cos_d = row_ok ? cos_d : (cos_d * 0.0f);
    loc[9] += static_cast<double>(cos_d);

    if constexpr (kConservative) {
      loc[10] += static_cast<double>(ax_f);
      loc[11] += static_cast<double>(ay_f);
      loc[12] += static_cast<double>(az_f);
      float cos_f = pet_cos3(fpx, fpy, fpz, stx, sty, stz);
      if constexpr (!kAllValid) cos_f = row_ok ? cos_f : (cos_f * 0.0f);
      loc[13] += static_cast<double>(cos_f);
    }
  }

  __shared__ double sWarp[8][14];
  #pragma unroll
  for (int k = 0; k < 14; ++k) {
    double v = warp_reduce_sum_f64(loc[k]);
    if (lane == 0) sWarp[warp][k] = v;
  }
  __shared__ int64_t sCnt[8][5];
  if constexpr (!kAllValid) {
    cnt_f    = warp_reduce_sum_i64(cnt_f);
    cnt_fx   = warp_reduce_sum_i64(cnt_fx);
    cnt_fy   = warp_reduce_sum_i64(cnt_fy);
    cnt_fz   = warp_reduce_sum_i64(cnt_fz);
    cnt_frow = warp_reduce_sum_i64(cnt_frow);
    if (lane == 0) {
      sCnt[warp][0] = cnt_f;
      sCnt[warp][1] = cnt_fx;
      sCnt[warp][2] = cnt_fy;
      sCnt[warp][3] = cnt_fz;
      sCnt[warp][4] = cnt_frow;
    }
  }
  __syncthreads();

  if (tid < 14) {
    constexpr int kMap[14] = {1, 3, 7, 8, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24};
    double sum = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += sWarp[w][tid];
    if (sum != 0.0 || !isfinite(sum)) {
      atomicAdd(&d_acc[kMap[tid]], sum);
    }
  }
  if constexpr (!kAllValid) {
    if (tid >= 16 && tid < 21) {
      const int c_idx = tid - 16;
      constexpr int kCntMap[5] = {1, 3, 4, 5, 6};
      int64_t s = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) s += sCnt[w][c_idx];
      if (s > 0) atomicAdd(&i_cnt[kCntMap[c_idx]], static_cast<unsigned long long>(s));
    }
  }
}

__global__ __launch_bounds__(32) void fast_valid_labels_finalize_kernel(
    const double* __restrict__ d_acc,
    const int64_t* __restrict__ i_cnt,
    const int64_t* __restrict__ g_cnt_e,
    const int64_t* __restrict__ g_cnt_f,
    const int64_t* __restrict__ g_cnt_s,
    int64_t B,
    int64_t N,
    int64_t world,
    bool conservative,
    bool all_valid,
    float* __restrict__ out_total,
    float* __restrict__ logs_f32) {
  if (threadIdx.x != 0) return;

  const double de_glob = static_cast<double>(*g_cnt_e > 1 ? *g_cnt_e : 1);
  const double df_glob = static_cast<double>(*g_cnt_f > 1 ? *g_cnt_f : 1);
  const double ds_glob = static_cast<double>(*g_cnt_s > 1 ? *g_cnt_s : 1);
  const double w_world = static_cast<double>(world);

  const double w_e  = conservative ? 1.0 : 0.05;
  const double w_f  = 1.0;
  const double w_s  = conservative ? 0.15 : 0.10;
  const double w_af = 0.01;
  const double w_as = 0.001;

  double total = 0.0;
  total += w_e * d_acc[0] * w_world / de_glob;
  total += w_f * d_acc[1] * w_world / df_glob;
  total += w_s * d_acc[2] * w_world / ds_glob;
  if (conservative) {
    total += w_af * d_acc[3] * w_world / df_glob;
    total += w_as * d_acc[4] * w_world / ds_glob;
  }
  out_total[0] = static_cast<float>(total);

  const int64_t ce_loc    = all_valid ? B     : i_cnt[0];
  const int64_t cf_loc    = all_valid ? 3 * N : i_cnt[1];
  const int64_t cs_loc    = all_valid ? 9 * B : i_cnt[2];
  const int64_t cfx_loc   = all_valid ? N     : i_cnt[3];
  const int64_t cfy_loc   = all_valid ? N     : i_cnt[4];
  const int64_t cfz_loc   = all_valid ? N     : i_cnt[5];
  const int64_t cfrow_loc = all_valid ? N     : i_cnt[6];

  const double de_loc    = static_cast<double>(ce_loc > 1 ? ce_loc : 1);
  const double df_loc    = static_cast<double>(cf_loc > 1 ? cf_loc : 1);
  const double ds_loc    = static_cast<double>(cs_loc > 1 ? cs_loc : 1);
  const double dfx_loc   = static_cast<double>(cfx_loc > 1 ? cfx_loc : 1);
  const double dfy_loc   = static_cast<double>(cfy_loc > 1 ? cfy_loc : 1);
  const double dfz_loc   = static_cast<double>(cfz_loc > 1 ? cfz_loc : 1);
  const double dfrow_loc = static_cast<double>(cfrow_loc > 1 ? cfrow_loc : 1);
  const double db_loc    = static_cast<double>(B > 1 ? B : 1);

  logs_f32[0] = static_cast<float>(w_e * (d_acc[0] / de_loc));
  logs_f32[1] = static_cast<float>(w_f * (d_acc[1] / df_loc));
  logs_f32[2] = static_cast<float>(w_s * (d_acc[2] / ds_loc));
  logs_f32[3] = conservative ? static_cast<float>(w_af * (d_acc[3] / df_loc)) : 0.0f;
  logs_f32[4] = conservative ? static_cast<float>(w_as * (d_acc[4] / ds_loc)) : 0.0f;

  logs_f32[5]  = static_cast<float>(d_acc[5]  / de_loc);
  logs_f32[6]  = static_cast<float>(d_acc[6]  / de_loc);
  logs_f32[7]  = static_cast<float>(d_acc[7]  / df_loc);
  logs_f32[8]  = static_cast<float>(d_acc[8]  / df_loc);
  logs_f32[9]  = static_cast<float>(d_acc[9]  / ds_loc);
  logs_f32[10] = static_cast<float>(d_acc[10] / ds_loc);
  logs_f32[11] = static_cast<float>(d_acc[11] / df_loc);
  logs_f32[12] = static_cast<float>(d_acc[12] / df_loc);
  logs_f32[13] = static_cast<float>(d_acc[13] / ds_loc);
  logs_f32[14] = static_cast<float>(d_acc[14] / ds_loc);
  logs_f32[15] = static_cast<float>(d_acc[15] / ds_loc);
  logs_f32[16] = static_cast<float>(d_acc[16] / ds_loc);

  logs_f32[17] = static_cast<float>(d_acc[17] / dfx_loc);
  logs_f32[18] = static_cast<float>(d_acc[18] / dfy_loc);
  logs_f32[19] = static_cast<float>(d_acc[19] / dfz_loc);
  logs_f32[20] = static_cast<float>(d_acc[20] / dfrow_loc);

  logs_f32[21] = conservative ? static_cast<float>(d_acc[21] / dfx_loc) : 0.0f;
  logs_f32[22] = conservative ? static_cast<float>(d_acc[22] / dfy_loc) : 0.0f;
  logs_f32[23] = conservative ? static_cast<float>(d_acc[23] / dfz_loc) : 0.0f;
  logs_f32[24] = conservative ? static_cast<float>(d_acc[24] / dfrow_loc) : 0.0f;
  logs_f32[25] = conservative ? static_cast<float>(d_acc[25] / db_loc) : 0.0f;
  logs_f32[26] = logs_f32[5];
  logs_f32[27] = logs_f32[0] + logs_f32[1] + logs_f32[2] +
      (conservative ? (logs_f32[3] + logs_f32[4]) : 0.0f);
}

template <bool kConservative, bool kAllValid>
__global__ __launch_bounds__(128) void fast_valid_labels_struct_bwd_kernel(
    const float* __restrict__ d_total_ptr,
    const float* __restrict__ ep,
    const float* __restrict__ sp_raw,
    const float* __restrict__ direct_s_raw,
    const float* __restrict__ et,
    const float* __restrict__ st_raw,
    const int64_t* __restrict__ n_node,
    const float* __restrict__ vol,
    const int64_t* __restrict__ g_cnt_e,
    const int64_t* __restrict__ g_cnt_s,
    int64_t world,
    int B,
    int sp_cols,
    int ds_cols,
    int st_cols,
    float* __restrict__ d_ep,
    float* __restrict__ d_sp_raw,
    float* __restrict__ d_direct_s_raw) {
  constexpr int kVoigt9[9] = {0, 5, 4, 5, 1, 3, 4, 3, 2};
  const int b = blockIdx.x * 128 + threadIdx.x;
  if (b >= B) return;

  const float g_tot = *d_total_ptr;
  const float de_glob = static_cast<float>(*g_cnt_e > 1 ? *g_cnt_e : 1);
  const float ds_glob = static_cast<float>(*g_cnt_s > 1 ? *g_cnt_s : 1);
  const float fw = static_cast<float>(world);
  const float nb = static_cast<float>(n_node[b]);
  const float inv_nb = 1.0f / nb;

  if (d_ep != nullptr) {
    const float ep_v = ep[b];
    const float et_v = et[b];
    const bool me = kAllValid || !isnan(et_v);
    if (me) {
      const float ef_v = (ep_v - et_v) * inv_nb;
      const float w_e = kConservative ? 1.0f : 0.05f;
      const float delta_e = kConservative ? kDeltaCE : kDeltaNCE;
      const float sc_e = g_tot * (w_e * fw / de_glob) * inv_nb * kInvSE;
      d_ep[b] = sc_e * pet_huber_grad(ef_v * kInvSE, delta_e);
    } else {
      d_ep[b] = 0.0f;
    }
  }

  if (kConservative && d_sp_raw != nullptr) {
    float acc_sp[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) acc_sp[j] = 0.0f;
    const float vn = vol[b] * inv_nb;
    const float sc_s = g_tot * (0.15f * fw / ds_glob) * (vn * kInvSE);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int sp_idx = (sp_cols == 6) ? kVoigt9[k] : k;
      const int st_idx = (st_cols == 6) ? kVoigt9[k] : k;
      const float st_v = st_raw[static_cast<int64_t>(b) * st_cols + st_idx];
      if (kAllValid || !isnan(st_v)) {
        const float sp_v = sp_raw[static_cast<int64_t>(b) * sp_cols + sp_idx];
        const float err = ((sp_v - st_v) * vn) * kInvSE;
        acc_sp[sp_idx] += sc_s * pet_huber_grad(err, kDeltaCS);
      }
    }
    for (int j = 0; j < sp_cols; ++j) {
      d_sp_raw[static_cast<int64_t>(b) * sp_cols + j] = acc_sp[j];
    }
  }

  if (d_direct_s_raw != nullptr) {
    float acc_ds[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) acc_ds[j] = 0.0f;
    const float w_ds = kConservative ? 0.001f : 0.10f;
    const float sc_ds = g_tot * (w_ds * fw / ds_glob) * kInvSS;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int ds_idx = (ds_cols == 6) ? kVoigt9[k] : k;
      const int st_idx = (st_cols == 6) ? kVoigt9[k] : k;
      const float st_v = st_raw[static_cast<int64_t>(b) * st_cols + st_idx];
      if (kAllValid || !isnan(st_v)) {
        const float ds_v = direct_s_raw[static_cast<int64_t>(b) * ds_cols + ds_idx];
        const float err = (ds_v - st_v) * kInvSS;
        acc_ds[ds_idx] += sc_ds * pet_huber_grad(err, kDeltaAuxS);
      }
    }
    for (int j = 0; j < ds_cols; ++j) {
      d_direct_s_raw[static_cast<int64_t>(b) * ds_cols + j] = acc_ds[j];
    }
  }
}

template <bool kConservative, bool kAllValid>
__global__ __launch_bounds__(256) void fast_valid_labels_atom_bwd_kernel(
    const float* __restrict__ d_total_ptr,
    const float* __restrict__ fp,
    const float* __restrict__ direct_f,
    const float* __restrict__ ft,
    const int64_t* __restrict__ g_cnt_f,
    int64_t world,
    int64_t total_f3,
    float* __restrict__ d_fp,
    float* __restrict__ d_direct_f) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_f3) return;

  const float g_tot = *d_total_ptr;
  const float df_glob = static_cast<float>(*g_cnt_f > 1 ? *g_cnt_f : 1);
  const float fw = static_cast<float>(world);
  const float ft_v = ft[idx];
  const bool valid = kAllValid || !isnan(ft_v);

  if (kConservative && d_fp != nullptr) {
    if (valid) {
      const float err = (fp[idx] - ft_v) * kInvSE;
      const float sc = g_tot * (1.0f * fw / df_glob) * kInvSE;
      d_fp[idx] = sc * pet_huber_grad(err, kDeltaCF);
    } else {
      d_fp[idx] = 0.0f;
    }
  }
  if (d_direct_f != nullptr) {
    if (valid) {
      const float w_df = kConservative ? 0.01f : 1.0f;
      const float err = (direct_f[idx] - ft_v) * kInvSF;
      const float sc = g_tot * (w_df * fw / df_glob) * kInvSF;
      d_direct_f[idx] = sc * pet_huber_grad(err, kDeltaAuxF);
    } else {
      d_direct_f[idx] = 0.0f;
    }
  }
}

class FastValidLabelsTailNode : public torch::autograd::Function<FastValidLabelsTailNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& ep,            // 0: [B]
      const at::Tensor& fp,            // 1: [N, 3] (or empty in NC)
      const at::Tensor& sp_raw,        // 2: [B, 6|9] (or empty in NC)
      const at::Tensor& direct_f,      // 3: [N, 3]
      const at::Tensor& direct_s_raw,  // 4: [B, 6|9]
      const at::Tensor& et,            // 5: [B]
      const at::Tensor& ft,            // 6: [N, 3]
      const at::Tensor& st_raw,        // 7: [B, 6|9]
      const at::Tensor& n_node,        // 8: [B] int64
      const at::Tensor& vol,           // 9: [B] (or empty in NC)
      const at::Tensor& rot_grad,      // 10: [B, 9] (or empty in NC)
      const at::Tensor& cnt_e,         // 11: [1] int64
      const at::Tensor& cnt_f,         // 12: [1] int64
      const at::Tensor& cnt_s,         // 13: [1] int64
      int64_t world,                   // 14
      bool conservative,               // 15
      bool all_valid) {                // 16
    ctx->set_materialize_grads(false);
    const int dev = ep.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const auto stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t B = ep.size(0);
    const int64_t N = direct_f.size(0);
    const int sp_cols = conservative ? static_cast<int>(sp_raw.size(1)) : 0;
    const int ds_cols = static_cast<int>(direct_s_raw.size(1));
    const int st_cols = static_cast<int>(st_raw.size(1));

    auto d_acc = at::zeros({26}, ep.options().dtype(at::kDouble));
    auto counts_i64 = at::zeros({7}, n_node.options());
    auto total = at::empty({}, ep.options());
    auto logs_f32 = at::empty({28}, ep.options());

    const unsigned s_blocks = static_cast<unsigned>(std::min<int64_t>(64, std::max<int64_t>(1, (B + 127) / 128)));
    const unsigned a_blocks = static_cast<unsigned>(std::min<int64_t>(256, std::max<int64_t>(1, (N + 255) / 256)));
    auto* d_acc_p = d_acc.mutable_data_ptr<double>();
    auto* i_cnt_p = reinterpret_cast<unsigned long long*>(counts_i64.mutable_data_ptr<int64_t>());

    #define LAUNCH_FWD(CONS, ALLV) \
      fast_valid_labels_struct_fwd_kernel<CONS, ALLV><<<s_blocks, 128, 0, stream>>>( \
          ep.const_data_ptr<float>(), \
          CONS ? sp_raw.const_data_ptr<float>() : nullptr, \
          direct_s_raw.const_data_ptr<float>(), \
          et.const_data_ptr<float>(), \
          st_raw.const_data_ptr<float>(), \
          n_node.const_data_ptr<int64_t>(), \
          CONS ? vol.const_data_ptr<float>() : nullptr, \
          CONS ? rot_grad.const_data_ptr<float>() : nullptr, \
          static_cast<int>(B), sp_cols, ds_cols, st_cols, d_acc_p, i_cnt_p); \
      fast_valid_labels_atom_fwd_kernel<CONS, ALLV><<<a_blocks, 256, 0, stream>>>( \
          CONS ? fp.const_data_ptr<float>() : nullptr, \
          direct_f.const_data_ptr<float>(), \
          ft.const_data_ptr<float>(), \
          static_cast<int>(N), d_acc_p, i_cnt_p);

    if (conservative) {
      if (all_valid) { LAUNCH_FWD(true, true); } else { LAUNCH_FWD(true, false); }
    } else {
      if (all_valid) { LAUNCH_FWD(false, true); } else { LAUNCH_FWD(false, false); }
    }
    #undef LAUNCH_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    fast_valid_labels_finalize_kernel<<<1, 32, 0, stream>>>(
        d_acc.const_data_ptr<double>(),
        counts_i64.const_data_ptr<int64_t>(),
        cnt_e.const_data_ptr<int64_t>(),
        cnt_f.const_data_ptr<int64_t>(),
        cnt_s.const_data_ptr<int64_t>(),
        B, N, world, conservative, all_valid,
        total.mutable_data_ptr<float>(),
        logs_f32.mutable_data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    ctx->mark_non_differentiable({logs_f32, counts_i64});
    ctx->save_for_backward({ep, fp, sp_raw, direct_f, direct_s_raw, et, ft, st_raw, n_node, vol, cnt_e, cnt_f, cnt_s});
    ctx->saved_data["world"] = world;
    ctx->saved_data["conservative"] = conservative;
    ctx->saved_data["all_valid"] = all_valid;
    return {total, logs_f32, counts_i64};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(17);
    const auto s = ctx->get_saved_variables();
    const auto& ep = s[0];
    const auto& fp = s[1];
    const auto& sp_raw = s[2];
    const auto& direct_f = s[3];
    const auto& direct_s_raw = s[4];
    const auto& et = s[5];
    const auto& ft = s[6];
    const auto& st_raw = s[7];
    const auto& n_node = s[8];
    const auto& vol = s[9];
    const auto& cnt_e = s[10];
    const auto& cnt_f = s[11];
    const auto& cnt_s = s[12];
    const int64_t world = ctx->saved_data["world"].toInt();
    const bool conservative = ctx->saved_data["conservative"].toBool();
    const bool all_valid = ctx->saved_data["all_valid"].toBool();

    const int dev = ep.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    const auto stream = at::cuda::getCurrentCUDAStream(dev);
    auto d_tot = grads[0].contiguous();

    const bool need_ep = ctx->needs_input_grad(0);
    const bool need_fp = conservative && ctx->needs_input_grad(1);
    const bool need_sp = conservative && ctx->needs_input_grad(2);
    const bool need_df = ctx->needs_input_grad(3);
    const bool need_ds = ctx->needs_input_grad(4);

    auto d_ep = need_ep ? at::empty_like(ep) : at::Tensor();
    auto d_fp = need_fp ? at::empty_like(fp) : at::Tensor();
    auto d_sp = need_sp ? at::empty_like(sp_raw) : at::Tensor();
    auto d_df = need_df ? at::empty_like(direct_f) : at::Tensor();
    auto d_ds = need_ds ? at::empty_like(direct_s_raw) : at::Tensor();

    const int64_t B = ep.size(0);
    const int64_t total_f3 = direct_f.numel();
    const int sp_cols = conservative ? static_cast<int>(sp_raw.size(1)) : 0;
    const int ds_cols = static_cast<int>(direct_s_raw.size(1));
    const int st_cols = static_cast<int>(st_raw.size(1));

    #define LAUNCH_BWD(CONS, ALLV) \
      if (need_ep || need_sp || need_ds) { \
        fast_valid_labels_struct_bwd_kernel<CONS, ALLV><<<static_cast<unsigned>((B + 127) / 128), 128, 0, stream>>>( \
            d_tot.const_data_ptr<float>(), \
            ep.const_data_ptr<float>(), \
            CONS ? sp_raw.const_data_ptr<float>() : nullptr, \
            direct_s_raw.const_data_ptr<float>(), \
            et.const_data_ptr<float>(), \
            st_raw.const_data_ptr<float>(), \
            n_node.const_data_ptr<int64_t>(), \
            CONS ? vol.const_data_ptr<float>() : nullptr, \
            cnt_e.const_data_ptr<int64_t>(), \
            cnt_s.const_data_ptr<int64_t>(), \
            world, static_cast<int>(B), sp_cols, ds_cols, st_cols, \
            need_ep ? d_ep.mutable_data_ptr<float>() : nullptr, \
            need_sp ? d_sp.mutable_data_ptr<float>() : nullptr, \
            need_ds ? d_ds.mutable_data_ptr<float>() : nullptr); \
      } \
      if (need_fp || need_df) { \
        fast_valid_labels_atom_bwd_kernel<CONS, ALLV><<<static_cast<unsigned>((total_f3 + 255) / 256), 256, 0, stream>>>( \
            d_tot.const_data_ptr<float>(), \
            CONS ? fp.const_data_ptr<float>() : nullptr, \
            direct_f.const_data_ptr<float>(), \
            ft.const_data_ptr<float>(), \
            cnt_f.const_data_ptr<int64_t>(), \
            world, total_f3, \
            need_fp ? d_fp.mutable_data_ptr<float>() : nullptr, \
            need_df ? d_df.mutable_data_ptr<float>() : nullptr); \
      }

    if (conservative) {
      if (all_valid) { LAUNCH_BWD(true, true); } else { LAUNCH_BWD(true, false); }
    } else {
      if (all_valid) { LAUNCH_BWD(false, true); } else { LAUNCH_BWD(false, false); }
    }
    #undef LAUNCH_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    variable_list out(17);
    out[0] = d_ep;
    out[1] = d_fp;
    out[2] = d_sp;
    out[3] = d_df;
    out[4] = d_ds;
    return out;
  }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> fast_valid_labels_tail_autograd(
    const at::Tensor& ep,
    const at::Tensor& fp,
    const at::Tensor& sp_raw,
    const at::Tensor& direct_f,
    const at::Tensor& direct_s_raw,
    const at::Tensor& et,
    const at::Tensor& ft,
    const at::Tensor& st_raw,
    const at::Tensor& n_node,
    const at::Tensor& vol,
    const at::Tensor& rot_grad,
    const at::Tensor& cnt_e,
    const at::Tensor& cnt_f,
    const at::Tensor& cnt_s,
    int64_t world,
    bool conservative,
    bool all_valid) {
  auto outs = FastValidLabelsTailNode::apply(
      ep, fp, sp_raw, direct_f, direct_s_raw, et, ft, st_raw, n_node, vol, rot_grad,
      cnt_e, cnt_f, cnt_s, world, conservative, all_valid);
  return {outs[0], outs[1], outs[2]};
}

}  // namespace

TORCH_LIBRARY(e113_unpadded_nc, m) {
  m.def("set_megakernel2_mode(int mode) -> ()");
  m.def("get_megakernel2_mode() -> int");
  m.def("bump_weight_cache_epoch() -> ()");
  m.def("rms_join_fwd(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("rms_split_bwd(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? grad_edges_skip) -> (Tensor, Tensor, Tensor)");
  m.def("join_rows_w256(Tensor a, Tensor b) -> Tensor");
  m.def("bias_split_edge_residual_w256(Tensor raw_out, Tensor bias, Tensor edges, int n_nodes) -> (Tensor, Tensor)");
  m.def("bias_residual_inplace(Tensor(a!) gemm, Tensor bias, Tensor skip) -> Tensor(a!)");
  m.def("col_sum_fp32(Tensor grad_out) -> Tensor");
  m.def("attn_fwd(Tensor qkv, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_gt128, int n_gt64, int n_gt32, int max_len_gt64) -> (Tensor, Tensor)");
  m.def("attn_b1(Tensor grad_out, Tensor qkv, Tensor log_cutoff, Tensor stats, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_gt128, int n_gt64, int n_gt32, int max_len) -> Tensor");
  m.def("attn_1q_fwd(Tensor q_nodes, Tensor kv_all, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order) -> (Tensor, Tensor)");
  m.def("attn_1q_b1(Tensor grad_out, Tensor q_nodes, Tensor kv_all, Tensor log_cutoff, Tensor stats_1q, Tensor row_ptr, Tensor csr_edges, Tensor center_order) -> (Tensor, Tensor)");
  m.def("nc_local_attention_full_autograd(Tensor nodes, Tensor edges, Tensor w_con, Tensor b_con, Tensor w_norm, Tensor w_qkv, Tensor b_qkv, Tensor w_out, Tensor b_out, Tensor w_exp, Tensor b_exp, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, float eps, int n_gt128, int n_gt64, int n_gt32, int max_len, int max_len_gt64) -> (Tensor, Tensor)");
  m.def("nc_local_attention_1q_autograd(Tensor nodes, Tensor edges, Tensor w_con, Tensor b_con, Tensor w_norm, Tensor w_qkv, Tensor b_qkv, Tensor w_out, Tensor b_out, Tensor w_exp, Tensor b_exp, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, float eps) -> Tensor");
  m.def("nc_linear_tf32_autograd(Tensor x, Tensor w, Tensor b) -> Tensor");
  m.def("nc_reverse_mlp_tf32_autograd(Tensor x, Tensor w1, Tensor b1, Tensor w2, Tensor b2) -> Tensor");
  m.def("nc_reverse_mlp_residual_tf32_autograd(Tensor x, Tensor w1, Tensor b1, Tensor w2, Tensor b2, Tensor residual) -> Tensor");
  m.def("nc_ffn_branch_tf32_autograd(Tensor x, Tensor w_norm, Tensor w_in, Tensor b_in, Tensor w_out, Tensor b_out, float eps) -> Tensor");
  m.def("nc_pointwise_ffn_dual_stream_autograd(Tensor nodes, Tensor edges, Tensor nw_norm, Tensor nw_in, Tensor nb_in, Tensor nw_out, Tensor nb_out, Tensor ew_norm, Tensor ew_in, Tensor eb_in, Tensor ew_out, Tensor eb_out, float node_eps, float edge_eps) -> (Tensor, Tensor)");
  m.def("nc_reverse_fusion_full_tf32_autograd(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor ln_w, Tensor ln_b, Tensor w1, Tensor b1, Tensor w2, Tensor b2, float eps) -> Tensor");
  m.def("fast_valid_labels_tail_autograd(Tensor ep, Tensor fp, Tensor sp_raw, Tensor direct_f, Tensor direct_s_raw, Tensor et, Tensor ft, Tensor st_raw, Tensor n_node, Tensor vol, Tensor rot_grad, Tensor cnt_e, Tensor cnt_f, Tensor cnt_s, int world, bool conservative, bool all_valid) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_unpadded_nc, CUDA, m) {
  m.impl("rms_join_fwd", TORCH_FN(rms_join_fwd));
  m.impl("rms_split_bwd", TORCH_FN(rms_split_bwd));
  m.impl("join_rows_w256", TORCH_FN(join_rows_w256));
  m.impl("bias_split_edge_residual_w256", TORCH_FN(bias_split_edge_residual_w256));
  m.impl("bias_residual_inplace", TORCH_FN(bias_residual_inplace));
  m.impl("col_sum_fp32", TORCH_FN(col_sum_fp32));
  m.impl("attn_fwd", TORCH_FN(attn_fwd));
  m.impl("attn_b1", TORCH_FN(attn_b1));
  m.impl("attn_1q_fwd", TORCH_FN(attn_1q_fwd));
  m.impl("attn_1q_b1", TORCH_FN(attn_1q_b1));
}

TORCH_LIBRARY_IMPL(e113_unpadded_nc, CompositeImplicitAutograd, m) {
  m.impl("set_megakernel2_mode", TORCH_FN(set_megakernel2_mode));
  m.impl("get_megakernel2_mode", TORCH_FN(get_megakernel2_mode));
  m.impl("bump_weight_cache_epoch", TORCH_FN(bump_weight_cache_epoch));
  m.impl("nc_local_attention_full_autograd", TORCH_FN(nc_local_attention_full_autograd));
  m.impl("nc_local_attention_1q_autograd", TORCH_FN(nc_local_attention_1q_autograd));
  m.impl("nc_linear_tf32_autograd", TORCH_FN(nc_linear_tf32_autograd));
  m.impl("nc_reverse_mlp_tf32_autograd", TORCH_FN(nc_reverse_mlp_tf32_autograd));
  m.impl("nc_reverse_mlp_residual_tf32_autograd", TORCH_FN(nc_reverse_mlp_residual_tf32_autograd));
  m.impl("nc_ffn_branch_tf32_autograd", TORCH_FN(nc_ffn_branch_tf32_autograd));
  m.impl("nc_pointwise_ffn_dual_stream_autograd", TORCH_FN(nc_pointwise_ffn_dual_stream_autograd));
  m.impl("nc_reverse_fusion_full_tf32_autograd", TORCH_FN(nc_reverse_fusion_full_tf32_autograd));
  m.impl("fast_valid_labels_tail_autograd", TORCH_FN(fast_valid_labels_tail_autograd));
}
