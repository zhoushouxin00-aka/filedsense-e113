#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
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
  return reinterpret_cast<std::uintptr_t>(t.const_data_ptr<float>()) % 16 == 0;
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
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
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
    partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] = f4_add(s01, s23);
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
  auto d_weight = at::zeros_like(weight);
  if (total == 0) return {d_nodes, d_edges, d_weight};

  const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((total + 15) / 16)), 560);
  auto partials = at::empty({num_ctas, 256}, nodes_256.options());
  const auto stream = at::cuda::getCurrentCUDAStream(nodes_256.get_device());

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

at::Tensor col_sum_fp32(const at::Tensor& grad_out) {
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat,
              "col_sum_fp32 requires contiguous CUDA float32 tensor");
  const int64_t cols = grad_out.size(-1);
  TORCH_CHECK(cols >= 4 && cols % 4 == 0, "col_sum_fp32 requires cols divisible by 4");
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
    const int64_t n_nodes = nodes.size(0);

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

    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();
    const int64_t n_gt128 = ctx->saved_data["n_gt128"].toInt();
    const int64_t n_gt64 = ctx->saved_data["n_gt64"].toInt();
    const int64_t n_gt32 = ctx->saved_data["n_gt32"].toInt();
    const int64_t max_len = ctx->saved_data["max_len"].toInt();

    auto dn = d_nodes_in.defined() ? d_nodes_in.contiguous() : at::zeros_like(nodes);
    auto de = d_edges_in.defined() ? d_edges_in.contiguous() : at::zeros_like(edges);

    auto d_nd = e113_lt::lt_linear_bwd_dx(dn, w_exp);
    auto [dw_exp, db_exp] = e113_lt::lt_linear_bwd_dw_db(
        dn, nd, ctx->needs_input_grad(9), ctx->needs_input_grad(10), col_sum_fp32);

    auto d_out = join_rows_w256(d_nd, de);
    auto d_context = e113_lt::lt_linear_bwd_dx(d_out, w_out);
    auto [dw_out, db_out] = e113_lt::lt_linear_bwd_dw_db(
        d_out, context, ctx->needs_input_grad(7), ctx->needs_input_grad(8), col_sum_fp32);

    auto dqkv = attn_b1(
        d_context, qkv, log_cutoff, stats, row_ptr, csr_edges, center_order,
        n_nodes, n_gt128, n_gt64, n_gt32, max_len);
    auto d_x_norm = e113_lt::lt_linear_bwd_dx(dqkv, w_qkv);
    auto [dw_qkv, db_qkv] = e113_lt::lt_linear_bwd_dw_db(
        dqkv, x_norm, ctx->needs_input_grad(5), ctx->needs_input_grad(6), col_sum_fp32);

    auto [d_nodes_256, d_edges_total, dw_norm] = rms_split_bwd(
        d_x_norm, nodes_256, edges, w_norm, inv_rms, de);
    auto d_nodes_total = ctx->needs_input_grad(0)
        ? e113_lt::lt_linear_bwd_dx(d_nodes_256, w_con, dn)
        : at::Tensor();
    auto [dw_con, db_con] = e113_lt::lt_linear_bwd_dw_db(
        d_nodes_256, nodes, ctx->needs_input_grad(2), ctx->needs_input_grad(3), col_sum_fp32);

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
    const int64_t n_nodes = nodes.size(0);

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
    ctx->saved_data["n_nodes"] = n_nodes;
    return nodes_next;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& d_nodes_in = grads[0];
    if (!d_nodes_in.defined()) {
      return variable_list(16);
    }
    const auto s = ctx->get_saved_variables();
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
    const int64_t n_nodes = ctx->saved_data["n_nodes"].toInt();

    auto dn = d_nodes_in.contiguous();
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
    auto d_x_norm = e113_lt::lt_linear_bwd_dx(dkv_all, w_kv);
    d_x_norm.narrow(0, 0, n_nodes).addmm_(dq_nodes, w_q);

    at::Tensor dw_qkv;
    at::Tensor db_qkv;
    const bool need_wqkv = ctx->needs_input_grad(5);
    const bool need_bqkv = ctx->needs_input_grad(6);
    if (e113_lt::tf32_enabled() && need_wqkv) {
      dw_qkv = at::empty_like(w_qkv);
      auto dw_q_view = dw_qkv.narrow(0, 0, 256);
      auto dw_kv_view = dw_qkv.narrow(0, 256, 512);
      bool ok_q = e113_lt::lt_linear_bwd_dw_db_out_impl(dq_nodes, x_norm.narrow(0, 0, n_nodes), dw_q_view, nullptr);
      bool ok_kv = e113_lt::lt_linear_bwd_dw_db_out_impl(dkv_all, x_norm, dw_kv_view, nullptr);
      if (!ok_q || !ok_kv) {
        dw_qkv = at::cat({at::mm(dq_nodes.t(), x_norm.narrow(0, 0, n_nodes)), at::mm(dkv_all.t(), x_norm)}, 0);
      }
      if (need_bqkv) {
        db_qkv = at::cat({col_sum_fp32(dq_nodes), col_sum_fp32(dkv_all)}, 0);
      }
    } else {
      if (need_wqkv) {
        auto dw_q = at::mm(dq_nodes.t(), x_norm.narrow(0, 0, n_nodes));
        auto dw_kv = at::mm(dkv_all.t(), x_norm);
        dw_qkv = at::cat({dw_q, dw_kv}, 0);
      }
      if (need_bqkv) {
        db_qkv = at::cat({col_sum_fp32(dq_nodes), col_sum_fp32(dkv_all)}, 0);
      }
    }

    auto [d_nodes_256, d_edges_total, dw_norm] = rms_split_bwd(
        d_x_norm, nodes_256, edges, w_norm, inv_rms, c10::nullopt);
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
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const float4 g4 = w4[tx];
  float4 acc_dg = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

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
    if ((tx & 31) == 0) warp_dots[ty][tx >> 5] = dot;
    __syncthreads();
    if (r < rows) {
      const int64_t off = static_cast<int64_t>(r) * 64 + tx;
      const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), __fmul_rn(inv, inv));
      const float4 sk = skip_dy4[off];
      dx4[off] = make_float4(
          __fadd_rn(sk.x, __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(xv4.x, c2))),
          __fadd_rn(sk.y, __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(xv4.y, c2))),
          __fadd_rn(sk.z, __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(xv4.z, c2))),
          __fadd_rn(sk.w, __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(xv4.w, c2))));
    }
    __syncthreads();
  }
  __shared__ float4 smem_dg[4][64];
  smem_dg[ty][tx] = acc_dg;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] =
        f4_add(f4_add(smem_dg[0][tx], smem_dg[1][tx]), f4_add(smem_dg[2][tx], smem_dg[3][tx]));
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
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;  // 0..255
  const float4 g4 = w4[tx];
  float4 acc_dg = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float warp_dots[8];

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const int64_t off = static_cast<int64_t>(r) * 256 + tx;
    const float4 dy4 = grad_norm4[off];
    const float4 xv4 = x4[off];
    const float inv = inv_rms[r];
    const float ux = __fmul_rn(dy4.x, xv4.x);
    const float uy = __fmul_rn(dy4.y, xv4.y);
    const float uz = __fmul_rn(dy4.z, xv4.z);
    const float uw = __fmul_rn(dy4.w, xv4.w);
    acc_dg.x = __fadd_rn(acc_dg.x, __fmul_rn(ux, inv));
    acc_dg.y = __fadd_rn(acc_dg.y, __fmul_rn(uy, inv));
    acc_dg.z = __fadd_rn(acc_dg.z, __fmul_rn(uz, inv));
    acc_dg.w = __fadd_rn(acc_dg.w, __fmul_rn(uw, inv));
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
    dx4[off] = make_float4(
        __fadd_rn(sk.x, __fsub_rn(__fmul_rn(dy4.x, __fmul_rn(g4.x, inv)), __fmul_rn(xv4.x, c2))),
        __fadd_rn(sk.y, __fsub_rn(__fmul_rn(dy4.y, __fmul_rn(g4.y, inv)), __fmul_rn(xv4.y, c2))),
        __fadd_rn(sk.z, __fsub_rn(__fmul_rn(dy4.z, __fmul_rn(g4.z, inv)), __fmul_rn(xv4.z, c2))),
        __fadd_rn(sk.w, __fsub_rn(__fmul_rn(dy4.w, __fmul_rn(g4.w, inv)), __fmul_rn(xv4.w, c2))));
    __syncthreads();
  }
  partials4[static_cast<int64_t>(blockIdx.x) * 256 + tx] = acc_dg;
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

std::tuple<at::Tensor, at::Tensor> nc_rms_bwd_res_fast(
    const at::Tensor& d_normed,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& inv_rms,
    const at::Tensor& skip_dy) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto dx = at::empty_like(x);
  auto dw = at::zeros_like(w);
  if (rows == 0) return {dx, dw};
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  if (cols == 256) {
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 15) / 16)), 560);
    auto partials = at::empty({num_ctas, 256}, x.options());
    nc_rms_bwd_res_w256_partials_kernel<<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(d_normed.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        reinterpret_cast<const float4*>(skip_dy.const_data_ptr<float>()),
        static_cast<int>(rows),
        reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_float4_partials_kernel<<<2, dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_ctas, 64, reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    TORCH_CHECK(cols == 1024, "nc_rms_bwd_res_fast supports cols 256 or 1024");
    const int num_ctas = std::min<int>(std::max<int>(1, static_cast<int>((rows + 3) / 4)), 440);
    auto partials = at::empty({num_ctas, 1024}, x.options());
    nc_rms_bwd_res_w1024_partials_kernel<<<static_cast<unsigned>(num_ctas), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(d_normed.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(w.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        reinterpret_cast<const float4*>(skip_dy.const_data_ptr<float>()),
        static_cast<int>(rows),
        reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_float4_partials_kernel<<<8, dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
        num_ctas, 256, reinterpret_cast<float4*>(dw.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dx, dw};
}

class NCLinearTF32Node : public torch::autograd::Function<NCLinearTF32Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& w,
      const at::Tensor& b) {
    ctx->set_materialize_grads(false);
    auto out = e113_lt::lt_linear_fwd(x, w, b);
    ctx->save_for_backward({x, w});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(3);
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& w = s[1];
    auto dy = grads[0].contiguous();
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
      const at::Tensor& b2) {
    ctx->set_materialize_grads(false);
    const c10::cuda::CUDAGuard guard(x.device());
    auto pre = e113_lt::lt_linear_fwd(x, w1, b1);
    auto hidden = at::empty_like(pre);
    const int64_t total4 = pre.numel() / 4;
    if (total4 > 0) {
      const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
      nc_silu_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
          reinterpret_cast<float4*>(hidden.mutable_data_ptr<float>()),
          total4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto out = e113_lt::lt_linear_fwd(hidden, w2, b2);
    ctx->save_for_backward({x, pre, hidden, w1, w2});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(5);
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& pre = s[1];
    const auto& hidden = s[2];
    const auto& w1 = s[3];
    const auto& w2 = s[4];
    const c10::cuda::CUDAGuard guard(x.device());

    auto dy = grads[0].contiguous();
    auto [dw2, db2] = e113_lt::lt_linear_bwd_dw_db(
        dy, hidden, ctx->needs_input_grad(3), ctx->needs_input_grad(4), col_sum_fp32);
    auto d_hidden = e113_lt::lt_linear_bwd_dx(dy, w2);
    auto d_pre = at::empty_like(pre);
    const int64_t rows = pre.size(0);
    const int64_t cols = pre.size(1);
    const bool need_w1 = ctx->needs_input_grad(1);
    const bool need_b1 = ctx->needs_input_grad(2);
    at::Tensor db1;
    bool fused_db1 = false;
    if (rows > 0 && cols == 256 && need_b1 && aligned16(d_hidden) && aligned16(pre) && aligned16(d_pre)) {
      const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
      const int target_splits = std::min<int>(140, std::max<int>(1, static_cast<int>((rows + 511) / 512)));
      const int rows_per_split = static_cast<int>((rows + target_splits - 1) / target_splits);
      const int num_splits = static_cast<int>((rows + rows_per_split - 1) / rows_per_split);
      db1 = at::empty({256}, pre.options());
      if (num_splits == 1) {
        nc_silu_bwd_w256_partials_kernel<<<1, dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const float4*>(d_hidden.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_pre.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()),
            static_cast<int>(rows), rows_per_split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        auto partials = at::empty({num_splits, 256}, pre.options());
        nc_silu_bwd_w256_partials_kernel<<<static_cast<unsigned>(num_splits), dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const float4*>(d_hidden.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_pre.mutable_data_ptr<float>()),
            reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()),
            static_cast<int>(rows), rows_per_split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        reduce_float4_partials_kernel<<<2, dim3(32, 8), 0, stream>>>(
            reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
            num_splits, 64, reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()));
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
    auto dx = ctx->needs_input_grad(0) ? e113_lt::lt_linear_bwd_dx(d_pre, w1) : at::Tensor();
    return {dx, dw1, db1, dw2, db2};
  }
};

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
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t rows = x.size(0);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;

    auto [normed, inv_rms] = nc_rms_fwd_fast(x, w_norm, eps);
    auto proj = e113_lt::lt_linear_fwd(normed, w_in, b_in);
    auto gated = at::empty({rows, hidden}, x.options());
    const int64_t total4 = rows * h_vec4;
    if (total4 > 0) {
      const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
      nc_historical_gate_fwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
          reinterpret_cast<float4*>(gated.mutable_data_ptr<float>()),
          total4, shift, h_vec4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto out = e113_lt::lt_linear_fwd(gated, w_out, b_out, x);
    ctx->save_for_backward({x, normed, inv_rms, proj, gated, w_norm, w_in, w_out});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    if (!grads[0].defined()) return variable_list(7);
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& normed = s[1];
    const auto& inv_rms = s[2];
    const auto& proj = s[3];
    const auto& gated = s[4];
    const auto& w_norm = s[5];
    const auto& w_in = s[6];
    const auto& w_out = s[7];
    const c10::cuda::CUDAGuard guard(x.device());

    const int64_t rows = x.size(0);
    const int64_t hidden = w_out.size(1);
    const int64_t h_vec4 = hidden / 4;
    const int shift = (h_vec4 == 128) ? 7 : 9;

    auto dy = grads[0].contiguous();
    auto [dw_out, db_out] = e113_lt::lt_linear_bwd_dw_db(
        dy, gated, ctx->needs_input_grad(4), ctx->needs_input_grad(5), col_sum_fp32);
    auto d_gated = e113_lt::lt_linear_bwd_dx(dy, w_out);

    auto d_proj = at::empty_like(proj);
    const bool need_w_in = ctx->needs_input_grad(2);
    const bool need_b_in = ctx->needs_input_grad(3);
    at::Tensor db_in;
    bool fused_db_in = false;
    if (rows > 0 && need_b_in && (h_vec4 % 64 == 0) &&
        aligned16(d_gated) && aligned16(proj) && aligned16(d_proj)) {
      const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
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
        const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
        nc_historical_gate_bwd_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(d_gated.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(proj.const_data_ptr<float>()),
            reinterpret_cast<float4*>(d_proj.mutable_data_ptr<float>()),
            total4, shift, h_vec4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    }

    auto [dw_in, db_in_fb] = e113_lt::lt_linear_bwd_dw_db(
        d_proj, normed, need_w_in, need_b_in && !fused_db_in, col_sum_fp32);
    if (!fused_db_in) db_in = db_in_fb;
    auto d_normed = e113_lt::lt_linear_bwd_dx(d_proj, w_in);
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
  return NCReverseMLPTF32Node::apply(x, w1, b1, w2, b2);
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

}  // namespace

TORCH_LIBRARY(e113_unpadded_nc, m) {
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
  m.def("nc_ffn_branch_tf32_autograd(Tensor x, Tensor w_norm, Tensor w_in, Tensor b_in, Tensor w_out, Tensor b_out, float eps) -> Tensor");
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
  m.impl("nc_local_attention_full_autograd", TORCH_FN(nc_local_attention_full_autograd));
  m.impl("nc_local_attention_1q_autograd", TORCH_FN(nc_local_attention_1q_autograd));
  m.impl("nc_linear_tf32_autograd", TORCH_FN(nc_linear_tf32_autograd));
  m.impl("nc_reverse_mlp_tf32_autograd", TORCH_FN(nc_reverse_mlp_tf32_autograd));
  m.impl("nc_ffn_branch_tf32_autograd", TORCH_FN(nc_ffn_branch_tf32_autograd));
}
