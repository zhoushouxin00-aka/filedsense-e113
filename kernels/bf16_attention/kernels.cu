// Pure CUDA C++17 device kernels for BF16-resident NC LocalAttention (sm_120).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
// Numeric contract (BF16-resident activations, FP32 accumulation & residual stream):
//   * BF16 global DRAM storage for GEMM inputs & saved attention tensors (x_norm, qkv, context, d_context, dqkv, d_out, d_x_norm)
//   * FP32 GEMM accumulation, FP32 RMSNorm, FP32 attention QK^T/softmax/PV/VJP, FP32 bias/norm reductions, FP32 residual stream.

using int32_t = int;
using int64_t = long long;
using uint16_t = unsigned short;
using uint32_t = unsigned int;

#define INFINITY (__int_as_float(0x7f800000))

constexpr float kDivisor = 5.656854248046875f;  // float(sqrt(32.0))
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  uint16_t out;
  asm("{ cvt.rn.bf16.f32 %0, %1; }\n" : "=h"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  // cvt.rn.bf16x2.f32 d, a, b packs a into high 16 bits, b into low 16 bits.
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
  return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}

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

// =============================================================================
// 1. Fused Unpadded RMSNorm(256) Join Fwd (FP32 -> BF16) & Split Bwd (BF16 -> FP32)
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void rms_join_w256_f32_to_bf16(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    uint2* __restrict__ out_bf16_4,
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

  const float4 y0 = f4_mul(f4_scale(x0, inv), w0);
  const float4 y1 = f4_mul(f4_scale(x1, inv), w1);
  uint2* dst_row = out_bf16_4 + static_cast<int64_t>(row) * 64;
  dst_row[lane] = make_uint2(pack_bf16x2(y0.x, y0.y), pack_bf16x2(y0.z, y0.w));
  dst_row[lane + 32] = make_uint2(pack_bf16x2(y1.x, y1.y), pack_bf16x2(y1.z, y1.w));
}

template <bool HasEdgeSkip>
__device__ __forceinline__ void rms_split_w256_bwd_bf16in_impl(
    const uint2* __restrict__ grad_bf16_4,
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
      const uint2 packed = grad_bf16_4[static_cast<int64_t>(r) * 64 + tx];
      dy4 = make_float4(
          bf16_lo_to_f32(packed.x), bf16_hi_to_f32(packed.x),
          bf16_lo_to_f32(packed.y), bf16_hi_to_f32(packed.y));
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

extern "C" __global__ __launch_bounds__(256) void rms_split_w256_bwd_bf16in_skip(
    const uint2* __restrict__ grad_bf16_4,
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
  rms_split_w256_bwd_bf16in_impl<true>(
      grad_bf16_4, nodes4, edges4, weight4, inv_rms, edge_skip4,
      n_nodes, total_rows, d_nodes4, d_edges4, partials4);
}

extern "C" __global__ __launch_bounds__(256) void rms_split_w256_bwd_bf16in_noskip(
    const uint2* __restrict__ grad_bf16_4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ partials4) {
  rms_split_w256_bwd_bf16in_impl<false>(
      grad_bf16_4, nodes4, edges4, weight4, inv_rms, nullptr,
      n_nodes, total_rows, d_nodes4, d_edges4, partials4);
}

extern "C" __global__ __launch_bounds__(256) void reduce_float4_partials(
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

// =============================================================================
// 2. Fused Join + Cast + ColSum (w256), Cast + ColSum (w768), BF16 ColSum (w768), Cast (vec4)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void join_rows_cast_colsum_w256_partials(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    uint2* __restrict__ out_bf16_4,
    float4* __restrict__ partials4,
    int n_a,
    int total_rows,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int split = blockIdx.x;
  const int row_begin = split * rows_per_split;
  const int row_end = (row_begin + rows_per_split < total_rows) ? (row_begin + rows_per_split) : total_rows;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int r = row_begin + ty; r < row_end; r += 4) {
    const float4 v = (r < n_a)
        ? a4[static_cast<int64_t>(r) * 64 + tx]
        : b4[static_cast<int64_t>(r - n_a) * 64 + tx];
    out_bf16_4[static_cast<int64_t>(r) * 64 + tx] =
        make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    acc = f4_add(acc, v);
  }

  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(split) * 64 + tx] =
        f4_add(f4_add(smem[0][tx], smem[1][tx]), f4_add(smem[2][tx], smem[3][tx]));
  }
}

extern "C" __global__ __launch_bounds__(256) void cast_f32_to_bf16_colsum_partials(
    const float4* __restrict__ src4,
    uint2* __restrict__ dst_bf16_4,
    float4* __restrict__ partials4,
    int rows,
    int vec_cols,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int vcol = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = split * rows_per_split;
  const int row_end = (row_begin + rows_per_split < rows) ? (row_begin + rows_per_split) : rows;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (vcol < vec_cols) {
    for (int r = row_begin + ty; r < row_end; r += 4) {
      const int64_t idx = static_cast<int64_t>(r) * vec_cols + vcol;
      const float4 v = src4[idx];
      dst_bf16_4[idx] = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      acc = f4_add(acc, v);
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

extern "C" __global__ __launch_bounds__(256) void col_sum_bf16_to_fp32_partials(
    const uint2* __restrict__ src_bf16_4,
    float4* __restrict__ partials4,
    int rows,
    int vec_cols,
    int rows_per_split) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int vcol = blockIdx.x * 64 + tx;
  const int split = blockIdx.y;
  const int row_begin = split * rows_per_split;
  const int row_end = (row_begin + rows_per_split < rows) ? (row_begin + rows_per_split) : rows;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (vcol < vec_cols) {
    for (int r = row_begin + ty; r < row_end; r += 4) {
      const uint2 p = src_bf16_4[static_cast<int64_t>(r) * vec_cols + vcol];
      const float4 v = make_float4(
          bf16_lo_to_f32(p.x), bf16_hi_to_f32(p.x),
          bf16_lo_to_f32(p.y), bf16_hi_to_f32(p.y));
      acc = f4_add(acc, v);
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

extern "C" __global__ __launch_bounds__(256) void cast_f32_to_bf16_vec4(
    const float4* __restrict__ src4,
    uint2* __restrict__ dst_bf16_4,
    int64_t total_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_vec4) return;
  const float4 v = src4[idx];
  dst_bf16_4[idx] = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}


// 2. Unpadded Varlen NC Attention Forward (W32 / W64 register-tiled + >64 stream)
// =============================================================================
template <int kTiles>
__device__ __forceinline__ void nc_attn_fwd_small_bf16io_impl(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ out,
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
      sK[rr][lane] = bf16_to_f32(qkv[t * 768 + 256 + h * 32 + lane]);
      sV[rr][lane] = bf16_to_f32(qkv[t * 768 + 512 + h * 32 + lane]);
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
          ? bf16_to_f32(qkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane])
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

    if (i_base + 0 < L) out[(static_cast<int64_t>(sTok[i_base + 0]) * 8 + h) * 32 + lane] = f32_to_bf16(o0);
    if (i_base + 1 < L) out[(static_cast<int64_t>(sTok[i_base + 1]) * 8 + h) * 32 + lane] = f32_to_bf16(o1);
    if (i_base + 2 < L) out[(static_cast<int64_t>(sTok[i_base + 2]) * 8 + h) * 32 + lane] = f32_to_bf16(o2);
    if (i_base + 3 < L) out[(static_cast<int64_t>(sTok[i_base + 3]) * 8 + h) * 32 + lane] = f32_to_bf16(o3);
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) nc_attn_fwd_streaming_bf16io(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ out,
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
        ? bf16_to_f32(qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane])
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
          ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane])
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
          ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane])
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
          ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane])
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
          ? bf16_to_f32(qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane])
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

  if (i_base + 0 < L) out[(static_cast<int64_t>(sQTok[w4 + 0]) * 8 + h) * 32 + lane] = f32_to_bf16(o0);
  if (i_base + 1 < L) out[(static_cast<int64_t>(sQTok[w4 + 1]) * 8 + h) * 32 + lane] = f32_to_bf16(o1);
  if (i_base + 2 < L) out[(static_cast<int64_t>(sQTok[w4 + 2]) * 8 + h) * 32 + lane] = f32_to_bf16(o2);
  if (i_base + 3 < L) out[(static_cast<int64_t>(sQTok[w4 + 3]) * 8 + h) * 32 + lane] = f32_to_bf16(o3);
}

// =============================================================================
// 3. Unpadded Varlen NC Attention B1:
//    - Single-CTA Fused W32 (1..32, 0 global P/dS)
//    - Single-CTA Fused W64 (33..64, 0 global P/dS)
//    - Streaming General (>64, arbitrary L, 0 global P/dS)
// =============================================================================
extern "C" __global__ void __launch_bounds__(128, 3) nc_attn_b1_w32_bf16io(
    const uint16_t* __restrict__ grad_out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ dqkv,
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
      sQ[rr][lane] = bf16_to_f32(qkv[t * 768 + h * 32 + lane]);
      sK[rr][lane] = bf16_to_f32(qkv[t * 768 + 256 + h * 32 + lane]);
      sV[rr][lane] = bf16_to_f32(qkv[t * 768 + 512 + h * 32 + lane]);
      sG[rr][lane] = bf16_to_f32(grad_out[(t * 8 + h) * 32 + lane]);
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
      dqkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane] = f32_to_bf16(dq);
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
      *reinterpret_cast<uint32_t*>(&dqkv[base + 256]) = pack_bf16x2(dks[r].x, dks[r].y);
      *reinterpret_cast<uint32_t*>(&dqkv[base + 512]) = pack_bf16x2(dvs[r].x, dvs[r].y);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) nc_attn_b1_w64_fused_bf16io(
    const uint16_t* __restrict__ grad_out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ dqkv,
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
      sK[rr][lane] = bf16_to_f32(qkv[t * 768 + 256 + h * 32 + lane]);
      sV[rr][lane] = bf16_to_f32(qkv[t * 768 + 512 + h * 32 + lane]);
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
        sQ[w2 + r][lane] = bf16_to_f32(qkv[t * 768 + h * 32 + lane]);
        sG[w2 + r][lane] = bf16_to_f32(grad_out[(t * 8 + h) * 32 + lane]);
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
    if (i_base + 0 < L) dqkv[static_cast<int64_t>(sTok[i_base + 0]) * 768 + h * 32 + lane] = f32_to_bf16(dq0);
    if (i_base + 1 < L) dqkv[static_cast<int64_t>(sTok[i_base + 1]) * 768 + h * 32 + lane] = f32_to_bf16(dq1);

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
      *reinterpret_cast<uint32_t*>(&dqkv[base + 256]) = pack_bf16x2(dks[r].x, dks[r].y);
      *reinterpret_cast<uint32_t*>(&dqkv[base + 512]) = pack_bf16x2(dvs[r].x, dvs[r].y);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) nc_attn_b1_w128_fused_bf16io(
    const uint16_t* __restrict__ grad_out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ dqkv,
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
      sK[rr][lane] = bf16_to_f32(qkv[t * 768 + 256 + h * 32 + lane]);
      sV[rr][lane] = bf16_to_f32(qkv[t * 768 + 512 + h * 32 + lane]);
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
      sQ[warp][lane] = bf16_to_f32(qkv[t * 768 + h * 32 + lane]);
      sG[warp][lane] = bf16_to_f32(grad_out[(t * 8 + h) * 32 + lane]);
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
      dqkv[static_cast<int64_t>(sTok[q_idx]) * 768 + h * 32 + lane] = f32_to_bf16(dq);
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
      *reinterpret_cast<uint32_t*>(&dqkv[base + 256]) = pack_bf16x2(dks[r].x, dks[r].y);
      *reinterpret_cast<uint32_t*>(&dqkv[base + 512]) = pack_bf16x2(dvs[r].x, dvs[r].y);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) nc_attn_b1_stream_pass1_bf16io(
    const uint16_t* __restrict__ grad_out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ dqkv,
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
      sQ[row][lane] = bf16_to_f32(qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
      sG[row][lane] = bf16_to_f32(grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane]);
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
      sK[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
      sV[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane]) : 0.0f;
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
      sK[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
      sV[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane]) : 0.0f;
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

  if (i_base + 0 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 0]) * 768 + h * 32 + lane] = f32_to_bf16(dq0);
  if (i_base + 1 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 1]) * 768 + h * 32 + lane] = f32_to_bf16(dq1);
  if (i_base + 2 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 2]) * 768 + h * 32 + lane] = f32_to_bf16(dq2);
  if (i_base + 3 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 3]) * 768 + h * 32 + lane] = f32_to_bf16(dq3);
}

extern "C" __global__ void __launch_bounds__(128, 5) nc_attn_b1_stream_pass2_bf16io(
    const uint16_t* __restrict__ grad_out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ rdot_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ dqkv,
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
    sK[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
    sV[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane]) : 0.0f;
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
        sQ[row][lane] = bf16_to_f32(qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
        sG[row][lane] = bf16_to_f32(grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane]);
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
      *reinterpret_cast<uint32_t*>(&dqkv[base + 256]) = pack_bf16x2(dks[r].x, dks[r].y);
      *reinterpret_cast<uint32_t*>(&dqkv[base + 512]) = pack_bf16x2(dvs[r].x, dvs[r].y);
    }
  }
}

// =============================================================================

extern "C" __global__ void __launch_bounds__(128, 6) nc_attn_fwd_small_bf16io_w32(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord) {
  nc_attn_fwd_small_bf16io_impl<1>(
      qkv, log_cutoff, row_ptr, csr_edges, center_order, out, stats, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 3) nc_attn_fwd_small_bf16io_w64(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord) {
  nc_attn_fwd_small_bf16io_impl<2>(
      qkv, log_cutoff, row_ptr, csr_edges, center_order, out, stats, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 2) nc_attn_fwd_small_bf16io_w128(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    uint16_t* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord) {
  nc_attn_fwd_small_bf16io_impl<4>(
      qkv, log_cutoff, row_ptr, csr_edges, center_order, out, stats, n_nodes, start_ord);
}
