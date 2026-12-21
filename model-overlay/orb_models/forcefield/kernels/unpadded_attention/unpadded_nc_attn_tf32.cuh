#pragma once

#include "cublaslt_tf32.cuh"
#include "sm120_mma_tf32.cuh"

namespace e113_nc_tf32 {

constexpr float kAttnDivisor = 5.656854248046875f;  // float(sqrt(32.0))

__device__ __forceinline__ float tf32_round_f32(float v) {
  return __uint_as_float(e113_mma::to_tf32_bits(v));
}

__device__ __forceinline__ float warp_sum32(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val = __fadd_rn(val, __shfl_xor_sync(e113_mma::kFullWarpMask, val, mask));
  }
  return val;
}

// Convert C-fragment [p0, p1, p2, p3] (16x8 output of mma.sync) directly in registers to A-fragment [a0, a1, a2, a3] (16x8 input of mma.sync)!
__device__ __forceinline__ void c_frag_to_a_frag_tf32(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    int group, int t,
    uint32_t out_a[4]) {
  const int src_lo = (group << 2) | (t >> 1);
  const int src_hi = src_lo + 2;
  const uint32_t p0_lo = __shfl_sync(e113_mma::kFullWarpMask, p0, src_lo);
  const uint32_t p1_lo = __shfl_sync(e113_mma::kFullWarpMask, p1, src_lo);
  const uint32_t p0_hi = __shfl_sync(e113_mma::kFullWarpMask, p0, src_hi);
  const uint32_t p1_hi = __shfl_sync(e113_mma::kFullWarpMask, p1, src_hi);

  const uint32_t p2_lo = __shfl_sync(e113_mma::kFullWarpMask, p2, src_lo);
  const uint32_t p3_lo = __shfl_sync(e113_mma::kFullWarpMask, p3, src_lo);
  const uint32_t p2_hi = __shfl_sync(e113_mma::kFullWarpMask, p2, src_hi);
  const uint32_t p3_hi = __shfl_sync(e113_mma::kFullWarpMask, p3, src_hi);

  const bool odd = (t & 1) != 0;
  out_a[0] = odd ? p1_lo : p0_lo;
  out_a[1] = odd ? p3_lo : p2_lo;
  out_a[2] = odd ? p1_hi : p0_hi;
  out_a[3] = odd ? p3_hi : p2_hi;
}

// =============================================================================
// 1. SM120 TF32 Tensor-Core Unpadded CSR NC Attention Forward
//    - W32: 1 warp = 1 (center, head), 4 warps/CTA (128t), ZERO __syncthreads(), stride-33 conflict-free!
//    - W64 / W128: Unified <kTiles> (2 -> W64, 4 -> W128), stride-33 conflict-free, register-shuffle Rs GEMM-II!
// =============================================================================
__global__ void __launch_bounds__(128, 5) nc_attn_fwd_tf32_w32_warp_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord,
    int total_bh) {
  __shared__ uint32_t sBuf[4][32][33];
  __shared__ int sTok[4][32];
  __shared__ float sBias[4][32];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int bh = blockIdx.x * 4 + wy;
  if (bh >= total_bh) return;

  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int group = lane >> 2;
  const int t = lane & 3;

  if (lane < L) {
    if (lane == 0) {
      sTok[wy][0] = c;
      sBias[wy][0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + lane - 1];
      sTok[wy][lane] = n_nodes + e;
      sBias[wy][lane] = log_cutoff[e];
    }
  } else {
    sTok[wy][lane] = -1;
    sBias[wy][lane] = -INFINITY;
  }
  __syncwarp(e113_mma::kFullWarpMask);

  // 1) Load Q[0..L-1] into sBuf[wy], extract fragQ0 (and fragQ1 if L > 16)
  for (int r = 0; r < L; ++r) {
    sBuf[wy][r][lane] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[wy][r]) * 768 + h * 32 + lane]);
  }
  __syncwarp(e113_mma::kFullWarpMask);
  uint32_t fragQ0[4][4];
  uint32_t fragQ1[4][4];
  e113_mma::load_frag_a_16x32(sBuf[wy], 0, group, t, fragQ0);
  if (L > 16) {
    e113_mma::load_frag_a_16x32(sBuf[wy], 16, group, t, fragQ1);
  }
  __syncwarp(e113_mma::kFullWarpMask);

  // 2) Load K[0..31] into sBuf[wy] and compute S0 = Q0 @ K^T (and S1 = Q1 @ K^T if L > 16)
  for (int j = 0; j < L; ++j) {
    sBuf[wy][j][lane] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[wy][j]) * 768 + 256 + h * 32 + lane]);
  }
  for (int j = L; j < 32; ++j) {
    sBuf[wy][j][lane] = 0u;
  }
  __syncwarp(e113_mma::kFullWarpMask);

  float s0[4][4] = {};
  float s1[4][4] = {};
  e113_mma::warp_mma_16x32_k32_acc(fragQ0, sBuf[wy], 0, group, t, s0);
  if (L > 16) {
    e113_mma::warp_mma_16x32_k32_acc(fragQ1, sBuf[wy], 0, group, t, s1);
  }
  __syncwarp(e113_mma::kFullWarpMask);

  // 3) Load V[0..31] transposed into sBuf[wy][lane][j] (stride 33 = ZERO bank conflicts!) while registers hold S0, S1!
  for (int j = 0; j < L; ++j) {
    sBuf[wy][lane][j] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[wy][j]) * 768 + 512 + h * 32 + lane]);
  }
  for (int j = L; j < 32; ++j) {
    sBuf[wy][lane][j] = 0u;
  }
  __syncwarp(e113_mma::kFullWarpMask);

  // Softmax + Rs GEMM-II for tile 0 (rows 0..15)
  {
    const int t_q0 = (group < L) ? sTok[wy][group] : -1;
    const int t_q1 = (group + 8 < L) ? sTok[wy][group + 8] : -1;
    float m0 = -INFINITY, m1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      const int col1 = col0 + 1;
      s0[nt][0] = (col0 < L) ? __fadd_rn(__fdiv_rn(s0[nt][0], kAttnDivisor), sBias[wy][col0]) : -INFINITY;
      s0[nt][1] = (col1 < L) ? __fadd_rn(__fdiv_rn(s0[nt][1], kAttnDivisor), sBias[wy][col1]) : -INFINITY;
      s0[nt][2] = (col0 < L) ? __fadd_rn(__fdiv_rn(s0[nt][2], kAttnDivisor), sBias[wy][col0]) : -INFINITY;
      s0[nt][3] = (col1 < L) ? __fadd_rn(__fdiv_rn(s0[nt][3], kAttnDivisor), sBias[wy][col1]) : -INFINITY;
      m0 = (s0[nt][0] > m0) ? s0[nt][0] : m0;
      m0 = (s0[nt][1] > m0) ? s0[nt][1] : m0;
      m1 = (s0[nt][2] > m1) ? s0[nt][2] : m1;
      m1 = (s0[nt][3] > m1) ? s0[nt][3] : m1;
    }
    const float m0_red = e113_mma::quad_reduce_max(m0);
    const float m1_red = e113_mma::quad_reduce_max(m1);
    m0 = (t_q0 >= 0) ? m0_red : 0.0f;
    m1 = (t_q1 >= 0) ? m1_red : 0.0f;
    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      const int col1 = col0 + 1;
      s0[nt][0] = (t_q0 >= 0 && col0 < L) ? expf(__fsub_rn(s0[nt][0], m0)) : 0.0f;
      s0[nt][1] = (t_q0 >= 0 && col1 < L) ? expf(__fsub_rn(s0[nt][1], m0)) : 0.0f;
      s0[nt][2] = (t_q1 >= 0 && col0 < L) ? expf(__fsub_rn(s0[nt][2], m1)) : 0.0f;
      s0[nt][3] = (t_q1 >= 0 && col1 < L) ? expf(__fsub_rn(s0[nt][3], m1)) : 0.0f;
      l0 = __fadd_rn(l0, __fadd_rn(s0[nt][0], s0[nt][1]));
      l1 = __fadd_rn(l1, __fadd_rn(s0[nt][2], s0[nt][3]));
    }
    l0 = e113_mma::quad_reduce_sum(l0);
    l1 = e113_mma::quad_reduce_sum(l1);
    if (t == 0) {
      if (t_q0 >= 0) stats[static_cast<int64_t>(t_q0) * 8 + h] = make_float2(m0, l0);
      if (t_q1 >= 0) stats[static_cast<int64_t>(t_q1) * 8 + h] = make_float2(m1, l1);
    }
    uint32_t fragP0[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      c_frag_to_a_frag_tf32(
          (t_q0 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s0[nt][0], l0)) : 0u,
          (t_q0 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s0[nt][1], l0)) : 0u,
          (t_q1 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s0[nt][2], l1)) : 0u,
          (t_q1 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s0[nt][3], l1)) : 0u,
          group, t, fragP0[nt]);
    }
    float o0[4][4] = {};
    e113_mma::warp_mma_16x32_k32_acc(fragP0, sBuf[wy], 0, group, t, o0);

    float o1[4][4] = {};
    if (L > 16) {
      const int t_q2 = (16 + group < L) ? sTok[wy][16 + group] : -1;
      const int t_q3 = (24 + group < L) ? sTok[wy][24 + group] : -1;
      float m2 = -INFINITY, m3 = -INFINITY;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + t * 2;
        const int col1 = col0 + 1;
        s1[nt][0] = (col0 < L) ? __fadd_rn(__fdiv_rn(s1[nt][0], kAttnDivisor), sBias[wy][col0]) : -INFINITY;
        s1[nt][1] = (col1 < L) ? __fadd_rn(__fdiv_rn(s1[nt][1], kAttnDivisor), sBias[wy][col1]) : -INFINITY;
        s1[nt][2] = (col0 < L) ? __fadd_rn(__fdiv_rn(s1[nt][2], kAttnDivisor), sBias[wy][col0]) : -INFINITY;
        s1[nt][3] = (col1 < L) ? __fadd_rn(__fdiv_rn(s1[nt][3], kAttnDivisor), sBias[wy][col1]) : -INFINITY;
        m2 = (s1[nt][0] > m2) ? s1[nt][0] : m2;
        m2 = (s1[nt][1] > m2) ? s1[nt][1] : m2;
        m3 = (s1[nt][2] > m3) ? s1[nt][2] : m3;
        m3 = (s1[nt][3] > m3) ? s1[nt][3] : m3;
      }
      const float m2_red = e113_mma::quad_reduce_max(m2);
      const float m3_red = e113_mma::quad_reduce_max(m3);
      m2 = (t_q2 >= 0) ? m2_red : 0.0f;
      m3 = (t_q3 >= 0) ? m3_red : 0.0f;
      float l2 = 0.0f, l3 = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + t * 2;
        const int col1 = col0 + 1;
        s1[nt][0] = (t_q2 >= 0 && col0 < L) ? expf(__fsub_rn(s1[nt][0], m2)) : 0.0f;
        s1[nt][1] = (t_q2 >= 0 && col1 < L) ? expf(__fsub_rn(s1[nt][1], m2)) : 0.0f;
        s1[nt][2] = (t_q3 >= 0 && col0 < L) ? expf(__fsub_rn(s1[nt][2], m3)) : 0.0f;
        s1[nt][3] = (t_q3 >= 0 && col1 < L) ? expf(__fsub_rn(s1[nt][3], m3)) : 0.0f;
        l2 = __fadd_rn(l2, __fadd_rn(s1[nt][0], s1[nt][1]));
        l3 = __fadd_rn(l3, __fadd_rn(s1[nt][2], s1[nt][3]));
      }
      l2 = e113_mma::quad_reduce_sum(l2);
      l3 = e113_mma::quad_reduce_sum(l3);
      if (t == 0) {
        if (t_q2 >= 0) stats[static_cast<int64_t>(t_q2) * 8 + h] = make_float2(m2, l2);
        if (t_q3 >= 0) stats[static_cast<int64_t>(t_q3) * 8 + h] = make_float2(m3, l3);
      }
      uint32_t fragP1[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = nt * 8 + t * 2;
        c_frag_to_a_frag_tf32(
            (t_q2 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s1[nt][0], l2)) : 0u,
            (t_q2 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s1[nt][1], l2)) : 0u,
            (t_q3 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s1[nt][2], l3)) : 0u,
            (t_q3 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s1[nt][3], l3)) : 0u,
            group, t, fragP1[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragP1, sBuf[wy], 0, group, t, o1);
    }
    __syncwarp(e113_mma::kFullWarpMask);
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sBuf[wy]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0]     = o0[nt][0];
      sOut[group][d0 + 1]     = o0[nt][1];
      sOut[group + 8][d0 + 0] = o0[nt][2];
      sOut[group + 8][d0 + 1] = o0[nt][3];
      if (L > 16) {
        sOut[16 + group][d0 + 0] = o1[nt][0];
        sOut[16 + group][d0 + 1] = o1[nt][1];
        sOut[24 + group][d0 + 0] = o1[nt][2];
        sOut[24 + group][d0 + 1] = o1[nt][3];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < L; ++r) {
      out[(static_cast<int64_t>(sTok[wy][r]) * 8 + h) * 32 + lane] = sOut[r][lane];
    }
  }
}

template <int kTiles>
__global__ void __launch_bounds__(
    (kTiles == 1 ? 64 : 128),
    (kTiles == 1 ? 8 : (kTiles == 2 ? 5 : 2)))
nc_attn_fwd_tf32_small_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord) {
  constexpr int kWarps = (kTiles == 1) ? 2 : 4;
  constexpr int kMaxW = kTiles * 32;
  constexpr bool kSingleQPass = (kTiles <= 2);
  __shared__ uint32_t sK[kMaxW][33];
  __shared__ uint32_t sV_T[kTiles][32][33];
  __shared__ uint32_t sStage[kSingleQPass ? 1 : kWarps][kSingleQPass ? 1 : 16][kSingleQPass ? 1 : 33];
  __shared__ int sTok[kMaxW];
  __shared__ float sBias[kMaxW];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int L_pad32 = (L + 31) & ~31;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;

  for (int idx = tid; idx < L_pad32; idx += kWarps * 32) {
    if (idx < L) {
      if (idx == 0) { sTok[0] = c; sBias[0] = 0.0f; }
      else { const int e = csr_edges[row_start + idx - 1]; sTok[idx] = n_nodes + e; sBias[idx] = log_cutoff[e]; }
    } else {
      sTok[idx] = -1;
      sBias[idx] = -INFINITY;
    }
  }
  __syncthreads();

  uint32_t fragQ_pre[4][4] = {};
  if constexpr (kSingleQPass) {
    const int qb = warp * 16;
    if (qb < L) {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int qi = qb + r;
        sK[qi][lane] = (qi < L)
            ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[qi]) * 768 + h * 32 + lane])
            : 0u;
      }
      __syncwarp(e113_mma::kFullWarpMask);
      e113_mma::load_frag_a_16x32(sK, qb, group, t, fragQ_pre);
    }
    __syncthreads();
  }

  for (int j = warp; j < L_pad32; j += kWarps) {
    const int kt = j >> 5;
    const int jl = j & 31;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sTok[j]) * 768 + h * 32 + lane;
      sK[j][lane] = e113_mma::to_tf32_bits(qkv[base + 256]);
      sV_T[kt][lane][jl] = e113_mma::to_tf32_bits(qkv[base + 512]);
    } else {
      sK[j][lane] = 0u;
      sV_T[kt][lane][jl] = 0u;
    }
  }
  __syncthreads();

  if constexpr (kSingleQPass) {
    const int q_base = warp * 16;
    float o_acc[4][4] = {};
    if (q_base < L) {
      const int r0 = q_base + group;
      const int r1 = q_base + group + 8;
      const int t_q0 = (r0 < L) ? sTok[r0] : -1;
      const int t_q1 = (r1 < L) ? sTok[r1] : -1;

      float s_acc[kTiles][4][4] = {};
      float m0 = -INFINITY, m1 = -INFINITY;
      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          e113_mma::warp_mma_16x32_k32_acc(fragQ_pre, sK, kt * 32, group, t, s_acc[kt]);
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const int col1 = col0 + 1;
            s_acc[kt][nt][0] = (col0 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][0], kAttnDivisor), sBias[col0]) : -INFINITY;
            s_acc[kt][nt][1] = (col1 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][1], kAttnDivisor), sBias[col1]) : -INFINITY;
            s_acc[kt][nt][2] = (col0 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][2], kAttnDivisor), sBias[col0]) : -INFINITY;
            s_acc[kt][nt][3] = (col1 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][3], kAttnDivisor), sBias[col1]) : -INFINITY;
            m0 = (s_acc[kt][nt][0] > m0) ? s_acc[kt][nt][0] : m0;
            m0 = (s_acc[kt][nt][1] > m0) ? s_acc[kt][nt][1] : m0;
            m1 = (s_acc[kt][nt][2] > m1) ? s_acc[kt][nt][2] : m1;
            m1 = (s_acc[kt][nt][3] > m1) ? s_acc[kt][nt][3] : m1;
          }
        }
      }
      const float m0_red = e113_mma::quad_reduce_max(m0);
      const float m1_red = e113_mma::quad_reduce_max(m1);
      m0 = (t_q0 >= 0) ? m0_red : 0.0f;
      m1 = (t_q1 >= 0) ? m1_red : 0.0f;

      float l0 = 0.0f, l1 = 0.0f;
      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const int col1 = col0 + 1;
            s_acc[kt][nt][0] = (t_q0 >= 0 && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][0], m0)) : 0.0f;
            s_acc[kt][nt][1] = (t_q0 >= 0 && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][1], m0)) : 0.0f;
            s_acc[kt][nt][2] = (t_q1 >= 0 && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][2], m1)) : 0.0f;
            s_acc[kt][nt][3] = (t_q1 >= 0 && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][3], m1)) : 0.0f;
            l0 = __fadd_rn(l0, __fadd_rn(s_acc[kt][nt][0], s_acc[kt][nt][1]));
            l1 = __fadd_rn(l1, __fadd_rn(s_acc[kt][nt][2], s_acc[kt][nt][3]));
          }
        }
      }
      l0 = e113_mma::quad_reduce_sum(l0);
      l1 = e113_mma::quad_reduce_sum(l1);
      if (t == 0) {
        if (t_q0 >= 0) stats[static_cast<int64_t>(t_q0) * 8 + h] = make_float2(m0, l0);
        if (t_q1 >= 0) stats[static_cast<int64_t>(t_q1) * 8 + h] = make_float2(m1, l1);
      }

      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          uint32_t fragP[4][4];
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const uint32_t p0 = (t_q0 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][0], l0)) : 0u;
            const uint32_t p1 = (t_q0 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][1], l0)) : 0u;
            const uint32_t p2 = (t_q1 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][2], l1)) : 0u;
            const uint32_t p3 = (t_q1 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][3], l1)) : 0u;
            c_frag_to_a_frag_tf32(p0, p1, p2, p3, group, t, fragP[nt]);
          }
          e113_mma::warp_mma_16x32_k32_acc(fragP, sV_T[kt], 0, group, t, o_acc);
        }
      }
    }
    __syncthreads();
    if (q_base < L) {
      float (*sOut)[33] = reinterpret_cast<float (*)[33]>(&sK[q_base]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d0 = nt * 8 + t * 2;
        sOut[group][d0 + 0]     = o_acc[nt][0];
        sOut[group][d0 + 1]     = o_acc[nt][1];
        sOut[group + 8][d0 + 0] = o_acc[nt][2];
        sOut[group + 8][d0 + 1] = o_acc[nt][3];
      }
      __syncwarp(e113_mma::kFullWarpMask);
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int qi = q_base + r;
        if (qi < L) {
          out[(static_cast<int64_t>(sTok[qi]) * 8 + h) * 32 + lane] = sOut[r][lane];
        }
      }
    }
    return;
  }

  for (int q_base = warp * 16; q_base < L; q_base += kWarps * 16) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int qi = q_base + r;
      sStage[warp][r][lane] = (qi < L)
          ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[qi]) * 768 + h * 32 + lane])
          : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);

    uint32_t fragQ[4][4];
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragQ);

    const int r0 = q_base + group;
    const int r1 = q_base + group + 8;
    const int t_q0 = (r0 < L) ? sTok[r0] : -1;
    const int t_q1 = (r1 < L) ? sTok[r1] : -1;

    float s_acc[kTiles][4][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY;

    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, kt * 32, group, t, s_acc[kt]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const int col1 = col0 + 1;
          s_acc[kt][nt][0] = (col0 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][0], kAttnDivisor), sBias[col0]) : -INFINITY;
          s_acc[kt][nt][1] = (col1 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][1], kAttnDivisor), sBias[col1]) : -INFINITY;
          s_acc[kt][nt][2] = (col0 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][2], kAttnDivisor), sBias[col0]) : -INFINITY;
          s_acc[kt][nt][3] = (col1 < L) ? __fadd_rn(__fdiv_rn(s_acc[kt][nt][3], kAttnDivisor), sBias[col1]) : -INFINITY;
          m0 = (s_acc[kt][nt][0] > m0) ? s_acc[kt][nt][0] : m0;
          m0 = (s_acc[kt][nt][1] > m0) ? s_acc[kt][nt][1] : m0;
          m1 = (s_acc[kt][nt][2] > m1) ? s_acc[kt][nt][2] : m1;
          m1 = (s_acc[kt][nt][3] > m1) ? s_acc[kt][nt][3] : m1;
        }
      }
    }
    const float m0_red = e113_mma::quad_reduce_max(m0);
    const float m1_red = e113_mma::quad_reduce_max(m1);
    m0 = (t_q0 >= 0) ? m0_red : 0.0f;
    m1 = (t_q1 >= 0) ? m1_red : 0.0f;

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const int col1 = col0 + 1;
          s_acc[kt][nt][0] = (t_q0 >= 0 && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][0], m0)) : 0.0f;
          s_acc[kt][nt][1] = (t_q0 >= 0 && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][1], m0)) : 0.0f;
          s_acc[kt][nt][2] = (t_q1 >= 0 && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][2], m1)) : 0.0f;
          s_acc[kt][nt][3] = (t_q1 >= 0 && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][3], m1)) : 0.0f;
          l0 = __fadd_rn(l0, __fadd_rn(s_acc[kt][nt][0], s_acc[kt][nt][1]));
          l1 = __fadd_rn(l1, __fadd_rn(s_acc[kt][nt][2], s_acc[kt][nt][3]));
        }
      }
    }
    l0 = e113_mma::quad_reduce_sum(l0);
    l1 = e113_mma::quad_reduce_sum(l1);

    if (t == 0) {
      if (t_q0 >= 0) stats[static_cast<int64_t>(t_q0) * 8 + h] = make_float2(m0, l0);
      if (t_q1 >= 0) stats[static_cast<int64_t>(t_q1) * 8 + h] = make_float2(m1, l1);
    }

    float o_acc[4][4] = {};
    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        uint32_t fragP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const uint32_t p0 = (t_q0 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][0], l0)) : 0u;
          const uint32_t p1 = (t_q0 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][1], l0)) : 0u;
          const uint32_t p2 = (t_q1 >= 0 && col0 + 0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][2], l1)) : 0u;
          const uint32_t p3 = (t_q1 >= 0 && col0 + 1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(s_acc[kt][nt][3], l1)) : 0u;
          c_frag_to_a_frag_tf32(p0, p1, p2, p3, group, t, fragP[nt]);
        }
        e113_mma::warp_mma_16x32_k32_acc(fragP, sV_T[kt], 0, group, t, o_acc);
      }
    }

    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0]     = o_acc[nt][0];
      sOut[group][d0 + 1]     = o_acc[nt][1];
      sOut[group + 8][d0 + 0] = o_acc[nt][2];
      sOut[group + 8][d0 + 1] = o_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int qi = q_base + r;
      if (qi < L) {
        out[(static_cast<int64_t>(sTok[qi]) * 8 + h) * 32 + lane] = sOut[r][lane];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
  }
}

// Streaming Forward for L > 128 only (rare tail centers)
__global__ void __launch_bounds__(128, 4) nc_attn_fwd_tf32_stream_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ uint32_t sK[32][36];
  alignas(16) __shared__ uint32_t sV_T[32][36];
  alignas(16) __shared__ uint32_t sStage[4][16][36];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];
  __shared__ float sBias[32];

  const int q_cta_base = blockIdx.x * 64;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_cta_base >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;

  if (tid < 64) {
    const int qi = q_cta_base + tid;
    sQTok[tid] = (qi < L) ? ((qi == 0) ? c : (n_nodes + csr_edges[row_start + qi - 1])) : -1;
  }
  __syncthreads();

  const int q_local_base = warp * 16;
  const int q_base = q_cta_base + q_local_base;
  const int t_q0 = (q_base + group < L) ? sQTok[q_local_base + group] : -1;
  const int t_q1 = (q_base + group + 8 < L) ? sQTok[q_local_base + group + 8] : -1;

  uint32_t fragQ[4][4] = {};
  if (q_base < L) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tok = (q_base + r < L) ? sQTok[q_local_base + r] : -1;
      sStage[warp][r][lane] = (tok >= 0)
          ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane])
          : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragQ);
  }

  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int t_k = sTok[j];
      sK[j][lane] = (t_k >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0u;
    }
    __syncthreads();

    if (q_base < L) {
      float s_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      float tm0 = -INFINITY, tm1 = -INFINITY;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        s_acc[nt][0] = (col0 < L) ? __fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]) : -INFINITY;
        s_acc[nt][1] = (col1 < L) ? __fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]) : -INFINITY;
        s_acc[nt][2] = (col0 < L) ? __fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]) : -INFINITY;
        s_acc[nt][3] = (col1 < L) ? __fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]) : -INFINITY;
        tm0 = (s_acc[nt][0] > tm0) ? s_acc[nt][0] : tm0;
        tm0 = (s_acc[nt][1] > tm0) ? s_acc[nt][1] : tm0;
        tm1 = (s_acc[nt][2] > tm1) ? s_acc[nt][2] : tm1;
        tm1 = (s_acc[nt][3] > tm1) ? s_acc[nt][3] : tm1;
      }
      tm0 = e113_mma::quad_reduce_max(tm0);
      tm1 = e113_mma::quad_reduce_max(tm1);
      const float new_m0 = (t_q0 >= 0) ? ((tm0 > m0) ? tm0 : m0) : 0.0f;
      const float new_m1 = (t_q1 >= 0) ? ((tm1 > m1) ? tm1 : m1) : 0.0f;
      float ts0 = 0.0f, ts1 = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (t_q0 >= 0 && col0 < L) ts0 = __fadd_rn(ts0, expf(__fsub_rn(s_acc[nt][0], new_m0)));
        if (t_q0 >= 0 && col1 < L) ts0 = __fadd_rn(ts0, expf(__fsub_rn(s_acc[nt][1], new_m0)));
        if (t_q1 >= 0 && col0 < L) ts1 = __fadd_rn(ts1, expf(__fsub_rn(s_acc[nt][2], new_m1)));
        if (t_q1 >= 0 && col1 < L) ts1 = __fadd_rn(ts1, expf(__fsub_rn(s_acc[nt][3], new_m1)));
      }
      ts0 = e113_mma::quad_reduce_sum(ts0);
      ts1 = e113_mma::quad_reduce_sum(ts1);
      l0 = (m0 == -INFINITY) ? ts0 : __fmaf_rn(l0, expf(__fsub_rn(m0, new_m0)), ts0);
      l1 = (m1 == -INFINITY) ? ts1 : __fmaf_rn(l1, expf(__fsub_rn(m1, new_m1)), ts1);
      m0 = new_m0;
      m1 = new_m1;
    }
    __syncthreads();
  }

  if (t == 0) {
    if (t_q0 >= 0) stats[static_cast<int64_t>(t_q0) * 8 + h] = make_float2(m0, l0);
    if (t_q1 >= 0) stats[static_cast<int64_t>(t_q1) * 8 + h] = make_float2(m1, l1);
  }

  float o_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int t_k = sTok[j];
      if (t_k >= 0) {
        const int64_t base = static_cast<int64_t>(t_k) * 768 + h * 32 + lane;
        sK[j][lane] = e113_mma::to_tf32_bits(qkv[base + 256]);
        sV_T[lane][j] = e113_mma::to_tf32_bits(qkv[base + 512]);
      } else {
        sK[j][lane] = 0u;
        sV_T[lane][j] = 0u;
      }
    }
    __syncthreads();

    if (q_base < L) {
      float s_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      uint32_t fragP[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        const uint32_t p0 = (t_q0 >= 0 && col0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), m0)), l0)) : 0u;
        const uint32_t p1 = (t_q0 >= 0 && col1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), m0)), l0)) : 0u;
        const uint32_t p2 = (t_q1 >= 0 && col0 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), m1)), l1)) : 0u;
        const uint32_t p3 = (t_q1 >= 0 && col1 < L) ? e113_mma::to_tf32_bits(__fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), m1)), l1)) : 0u;
        c_frag_to_a_frag_tf32(p0, p1, p2, p3, group, t, fragP[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragP, sV_T, 0, group, t, o_acc);
    }
    __syncthreads();
  }

  if (q_base < L) {
    float (*sOut)[36] = reinterpret_cast<float (*)[36]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0]     = o_acc[nt][0];
      sOut[group][d0 + 1]     = o_acc[nt][1];
      sOut[group + 8][d0 + 0] = o_acc[nt][2];
      sOut[group + 8][d0 + 1] = o_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        out[(static_cast<int64_t>(sQTok[q_local_base + r]) * 8 + h) * 32 + lane] = sOut[r][lane];
      }
    }
  }
}

// =============================================================================
// 2. SM120 TF32 Tensor-Core Unpadded CSR NC Attention B1:
//    KEY-OWNER Unified Template <kTiles> (kTiles = 1 -> W32 64t, 2 -> W64 128t, 4 -> W128 256t)
//    - Warp w (0 .. 2*kTiles - 1) owns 16 keys [16*w .. 16*w + 15] in registers (fragK + fragV)!
//    - sV in shared memory = 0 BYTES!
//    - Static smem: W32 = 13 KB (7 CTAs/SM), W64 = 20 KB (5 CTAs/SM = 20 warps/SM), W128 = 34 KB (3 CTAs/SM = 24 warps/SM)!
//    - 0 bytes stack frame, 0 spills, ~84 registers/thread, ALL warps active on EVERY q_base += 16 tile!
// =============================================================================
template <int kTiles>
__global__ void __launch_bounds__(
    64 * kTiles,
    (kTiles == 1 ? 8 : (kTiles == 2 ? 4 : 2)))
nc_attn_b1_tf32_keyowner_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    int n_nodes,
    int start_ord,
    float* __restrict__ db_qkv_out = nullptr) {
  constexpr int kWarps = 2 * kTiles;
  constexpr int kMaxW = 32 * kTiles;
  constexpr bool kPreloadQG = false;
  constexpr int kQCols = 17;

  struct B1SharedUnion {
    union {
      uint32_t sM[16][kMaxW + 1];
      float sOut[(kTiles == 4) ? 2 : 1][16][33];
    };
  };
  __shared__ uint32_t sKT[kTiles][32][33];
  __shared__ B1SharedUnion sm_io;
  auto& sM = sm_io.sM;
  auto& sOut = sm_io.sOut;
  __shared__ uint32_t sQ_T[32][kQCols];
  __shared__ uint32_t sG_T[32][kQCols];
  __shared__ float sPartRdot[kWarps][16];
  __shared__ float2 sQStats[kPreloadQG ? kMaxW : 16];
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
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_base = warp * 16;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) { sTok[0] = c; sBias[0] = 0.0f; }
      else { const int e = csr_edges[row_start + tid - 1]; sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
    } else {
      sTok[tid] = -1;
      sBias[tid] = -INFINITY;
    }
  }
  __syncthreads();

  // Stage V into fragV[2][4][2] via sKT (conflict-free stride 33!), then burst-load K (and for W32/W64, Q, dO, stats!)
  const int my_kt = warp >> 1;
  const int my_half = (warp & 1) * 16;
  uint32_t fragV[2][4][2] = {};
  if (key_base < L) {
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      sKT[my_kt][lane][my_half + r] = (kj < L)
          ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[kj]) * 768 + 512 + h * 32 + lane])
          : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int jl = my_half + nt * 8 + group;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = ks * 8;
        fragV[nt][ks][0] = sKT[my_kt][d0 + t][jl];
        fragV[nt][ks][1] = sKT[my_kt][d0 + 4 + t][jl];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
  }

  // Pipelined burst load of K (plus Q, dO, stats for W32/W64) so ALL HBM latency is overlapped before compute!
  for (int r = 0; r < 16; ++r) {
    const int kj = key_base + r;
    if (kj < L) {
      const int tok = sTok[kj];
      const int64_t qkv_base = static_cast<int64_t>(tok) * 768 + h * 32 + lane;
      sKT[my_kt][lane][my_half + r] = e113_mma::to_tf32_bits(qkv[qkv_base + 256]);
      if constexpr (kPreloadQG) {
        sQ_T[lane][kj] = e113_mma::to_tf32_bits(qkv[qkv_base]);
        sG_T[lane][kj] = e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]);
        if (lane == 0) sQStats[kj] = stats[static_cast<int64_t>(tok) * 8 + h];
      }
    } else {
      sKT[my_kt][lane][my_half + r] = 0u;
      if constexpr (kPreloadQG) {
        sQ_T[lane][kj] = 0u;
        sG_T[lane][kj] = 0u;
        if (lane == 0) sQStats[kj] = make_float2(0.f, 1.f);
      }
    }
  }
  __syncthreads();

  float dk_acc[4][4] = {};
  float dv_acc[4][4] = {};
  float dq_sum = 0.0f;

  for (int q_base = 0; q_base < L; q_base += 16) {
    if constexpr (!kPreloadQG) {
      for (int r = warp; r < 16; r += kWarps) {
        const int qi = q_base + r;
        if (qi < L) {
          const int tok = sTok[qi];
          sQ_T[lane][r] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]);
          sG_T[lane][r] = e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]);
          if (lane == 0) sQStats[r] = stats[static_cast<int64_t>(tok) * 8 + h];
        } else {
          sQ_T[lane][r] = 0u;
          sG_T[lane][r] = 0u;
          if (lane == 0) sQStats[r] = make_float2(0.f, 1.f);
        }
      }
      __syncthreads();
    }

    const int q_off = kPreloadQG ? q_base : 0;
    uint32_t fragQ[4][4];
    uint32_t fragDO[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragQ[ks][0]  = sQ_T[d0 + t][q_off + group];
      fragQ[ks][1]  = sQ_T[d0 + t][q_off + group + 8];
      fragQ[ks][2]  = sQ_T[d0 + 4 + t][q_off + group];
      fragQ[ks][3]  = sQ_T[d0 + 4 + t][q_off + group + 8];

      fragDO[ks][0] = sG_T[d0 + t][q_off + group];
      fragDO[ks][1] = sG_T[d0 + t][q_off + group + 8];
      fragDO[ks][2] = sG_T[d0 + 4 + t][q_off + group];
      fragDO[ks][3] = sG_T[d0 + 4 + t][q_off + group + 8];
    }

    float p_w[2][4] = {};
    float dp_w[2][4] = {};
    float rdot0 = 0.0f, rdot1 = 0.0f;
    const bool r0_ok = (q_base + group < L);
    const bool r1_ok = (q_base + group + 8 < L);
    const float2 st0 = sQStats[q_off + group];
    const float2 st1 = sQStats[q_off + group + 8];

    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int jl = my_half + nt * 8 + group;
        float s_tile[4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int d0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(
              s_tile[0], s_tile[1], s_tile[2], s_tile[3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3],
              sKT[my_kt][d0 + t][jl], sKT[my_kt][d0 + 4 + t][jl]);
          e113_mma::mma_m16n8k8_tf32(
              dp_w[nt][0], dp_w[nt][1], dp_w[nt][2], dp_w[nt][3],
              fragDO[ks][0], fragDO[ks][1], fragDO[ks][2], fragDO[ks][3],
              fragV[nt][ks][0], fragV[nt][ks][1]);
        }
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        p_w[nt][0] = (r0_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[0], kAttnDivisor), sBias[col0]), st0.x)), st0.y) : 0.0f;
        p_w[nt][1] = (r0_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[1], kAttnDivisor), sBias[col1]), st0.x)), st0.y) : 0.0f;
        p_w[nt][2] = (r1_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[2], kAttnDivisor), sBias[col0]), st1.x)), st1.y) : 0.0f;
        p_w[nt][3] = (r1_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[3], kAttnDivisor), sBias[col1]), st1.x)), st1.y) : 0.0f;

        sM[group][col0 + 0]     = e113_mma::to_tf32_bits(p_w[nt][0]);
        sM[group][col0 + 1]     = e113_mma::to_tf32_bits(p_w[nt][1]);
        sM[group + 8][col0 + 0] = e113_mma::to_tf32_bits(p_w[nt][2]);
        sM[group + 8][col0 + 1] = e113_mma::to_tf32_bits(p_w[nt][3]);

        rdot0 = __fmaf_rn(p_w[nt][0], dp_w[nt][0], __fmaf_rn(p_w[nt][1], dp_w[nt][1], rdot0));
        rdot1 = __fmaf_rn(p_w[nt][2], dp_w[nt][2], __fmaf_rn(p_w[nt][3], dp_w[nt][3], rdot1));
      }
      __syncwarp(e113_mma::kFullWarpMask);

      uint32_t fragPT[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragPT[ks][0] = sM[i0 + t][key_base + group];
        fragPT[ks][1] = sM[i0 + t][key_base + group + 8];
        fragPT[ks][2] = sM[i0 + 4 + t][key_base + group];
        fragPT[ks][3] = sM[i0 + 4 + t][key_base + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = q_off + ks * 8;
          e113_mma::mma_m16n8k8_tf32(
              dv_acc[nt][0], dv_acc[nt][1], dv_acc[nt][2], dv_acc[nt][3],
              fragPT[ks][0], fragPT[ks][1], fragPT[ks][2], fragPT[ks][3],
              sG_T[d_col][i0 + t], sG_T[d_col][i0 + 4 + t]);
        }
      }
    }
    rdot0 = e113_mma::quad_reduce_sum(rdot0);
    rdot1 = e113_mma::quad_reduce_sum(rdot1);
    if (t == 0) {
      sPartRdot[warp][group]     = rdot0;
      sPartRdot[warp][group + 8] = rdot1;
    }
    __syncthreads();

    float tot_rdot0 = 0.0f, tot_rdot1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tot_rdot0 = __fadd_rn(tot_rdot0, sPartRdot[w][group]);
      tot_rdot1 = __fadd_rn(tot_rdot1, sPartRdot[w][group + 8]);
    }

    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        const float ds0 = (r0_ok && col0 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][0], __fsub_rn(dp_w[nt][0], tot_rdot0)), kAttnDivisor) : 0.0f;
        const float ds1 = (r0_ok && col1 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][1], __fsub_rn(dp_w[nt][1], tot_rdot0)), kAttnDivisor) : 0.0f;
        const float ds2 = (r1_ok && col0 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][2], __fsub_rn(dp_w[nt][2], tot_rdot1)), kAttnDivisor) : 0.0f;
        const float ds3 = (r1_ok && col1 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][3], __fsub_rn(dp_w[nt][3], tot_rdot1)), kAttnDivisor) : 0.0f;
        sM[group][col0 + 0]     = e113_mma::to_tf32_bits(ds0);
        sM[group][col0 + 1]     = e113_mma::to_tf32_bits(ds1);
        sM[group + 8][col0 + 0] = e113_mma::to_tf32_bits(ds2);
        sM[group + 8][col0 + 1] = e113_mma::to_tf32_bits(ds3);
      }
      __syncwarp(e113_mma::kFullWarpMask);

      uint32_t fragDST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragDST[ks][0] = sM[i0 + t][key_base + group];
        fragDST[ks][1] = sM[i0 + t][key_base + group + 8];
        fragDST[ks][2] = sM[i0 + 4 + t][key_base + group];
        fragDST[ks][3] = sM[i0 + 4 + t][key_base + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = q_off + ks * 8;
          e113_mma::mma_m16n8k8_tf32(
              dk_acc[nt][0], dk_acc[nt][1], dk_acc[nt][2], dk_acc[nt][3],
              fragDST[ks][0], fragDST[ks][1], fragDST[ks][2], fragDST[ks][3],
              sQ_T[d_col][i0 + t], sQ_T[d_col][i0 + 4 + t]);
        }
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        sM[group][col0 + 0] = 0u;
        sM[group][col0 + 1] = 0u;
        sM[group + 8][col0 + 0] = 0u;
        sM[group + 8][col0 + 1] = 0u;
      }
    }
    __syncthreads();

    // Cooperative dQ[16, 32] = sM[16, 32*kTiles] @ sKT[kTiles][32][33] across all warps!
    if constexpr (kTiles == 1) {
      uint32_t fragDS[4][4];
      e113_mma::load_frag_a_16x32(sM, 0, group, t, fragDS);
      __syncthreads();
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = warp * 2 + sub;
        const int d_col = nt * 8 + group;
        float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(
              dq0, dq1, dq2, dq3,
              fragDS[ks][0], fragDS[ks][1], fragDS[ks][2], fragDS[ks][3],
              sKT[0][d_col][k0 + t], sKT[0][d_col][k0 + 4 + t]);
        }
        const int d_out = nt * 8 + t * 2;
        sOut[0][group][d_out + 0]     = dq0;
        sOut[0][group][d_out + 1]     = dq1;
        sOut[0][group + 8][d_out + 0] = dq2;
        sOut[0][group + 8][d_out + 1] = dq3;
      }
    } else if constexpr (kTiles == 2) {
      const int nt = warp;
      const int d_col = nt * 8 + group;
      float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(
                dq0, dq1, dq2, dq3,
                sM[group][k0 + t], sM[group + 8][k0 + t], sM[group][k0 + 4 + t], sM[group + 8][k0 + 4 + t],
                sKT[kt][d_col][kl + t], sKT[kt][d_col][kl + 4 + t]);
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sOut[0][group][d_out + 0]     = dq0;
      sOut[0][group][d_out + 1]     = dq1;
      sOut[0][group + 8][d_out + 0] = dq2;
      sOut[0][group + 8][d_out + 1] = dq3;
    } else {
      const int half_k = warp >> 2;
      const int nt = warp & 3;
      const int d_col = nt * 8 + group;
      float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
      #pragma unroll
      for (int sub_kt = 0; sub_kt < 2; ++sub_kt) {
        const int kt = half_k * 2 + sub_kt;
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(
                dq0, dq1, dq2, dq3,
                sM[group][k0 + t], sM[group + 8][k0 + t], sM[group][k0 + 4 + t], sM[group + 8][k0 + 4 + t],
                sKT[kt][d_col][kl + t], sKT[kt][d_col][kl + 4 + t]);
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sOut[half_k][group][d_out + 0]     = dq0;
      sOut[half_k][group][d_out + 1]     = dq1;
      sOut[half_k][group + 8][d_out + 0] = dq2;
      sOut[half_k][group + 8][d_out + 1] = dq3;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        float v = sOut[0][r][lane];
        if constexpr (kTiles == 4) {
          if (L > 64) v = __fadd_rn(v, sOut[1][r][lane]);
        }
        dqkv[static_cast<int64_t>(sTok[qi]) * 768 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) dq_sum = __fadd_rn(dq_sum, v);
      }
    }
    if (q_base + 16 < L) {
      __syncthreads();
    }
  }
  __syncthreads();

  float (*sKVOut)[33] = reinterpret_cast<float (*)[33]>(sKT);
  float dk_sum = 0.0f;
  float dv_sum = 0.0f;
  if (key_base < L) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sKVOut[key_base + group][d0 + 0]     = dk_acc[nt][0];
      sKVOut[key_base + group][d0 + 1]     = dk_acc[nt][1];
      sKVOut[key_base + group + 8][d0 + 0] = dk_acc[nt][2];
      sKVOut[key_base + group + 8][d0 + 1] = dk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      if (kj < L) {
        const float vk = sKVOut[kj][lane];
        dqkv[static_cast<int64_t>(sTok[kj]) * 768 + 256 + h * 32 + lane] = vk;
        if (db_qkv_out != nullptr) dk_sum = __fadd_rn(dk_sum, vk);
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sKVOut[key_base + group][d0 + 0]     = dv_acc[nt][0];
      sKVOut[key_base + group][d0 + 1]     = dv_acc[nt][1];
      sKVOut[key_base + group + 8][d0 + 0] = dv_acc[nt][2];
      sKVOut[key_base + group + 8][d0 + 1] = dv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      if (kj < L) {
        const float vv = sKVOut[kj][lane];
        dqkv[static_cast<int64_t>(sTok[kj]) * 768 + 512 + h * 32 + lane] = vv;
        if (db_qkv_out != nullptr) dv_sum = __fadd_rn(dv_sum, vv);
      }
    }
  }
  if (db_qkv_out != nullptr) {
    __syncthreads();
    sKVOut[warp][lane] = dq_sum;
    sKVOut[kWarps + warp][lane] = dk_sum;
    sKVOut[2 * kWarps + warp][lane] = dv_sum;
    __syncthreads();
    for (int part = warp; part < 3; part += kWarps) {
      float acc = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        acc = __fadd_rn(acc, sKVOut[part * kWarps + w][lane]);
      }
      atomicAdd(&db_qkv_out[part * 256 + h * 32 + lane], acc);
    }
  }
}

// Streaming B1 Pass 1 & Pass 2 for L > 128 only (rare tail centers)
__global__ void __launch_bounds__(128, 4) nc_attn_b1_tf32_stream_pass1_kernel(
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
    int max_len,
    float* __restrict__ db_qkv_out = nullptr) {
  alignas(16) __shared__ uint32_t sK[32][36];
  alignas(16) __shared__ uint32_t sV_or_KT[32][36];
  alignas(16) __shared__ uint32_t sStage[4][16][36];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];
  __shared__ float sBias[32];

  const int q_cta_base = blockIdx.x * 64;
  const int bh = blockIdx.y;
  const int local_ord = bh >> 3;
  const int ord_idx = start_ord + local_ord;
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_cta_base >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;

  if (tid < 64) {
    const int qi = q_cta_base + tid;
    sQTok[tid] = (qi < L) ? ((qi == 0) ? c : (n_nodes + csr_edges[row_start + qi - 1])) : -1;
  }
  __syncthreads();

  const int q_local_base = warp * 16;
  const int q_base = q_cta_base + q_local_base;
  const int r0 = q_base + group;
  const int r1 = q_base + group + 8;
  const int t_q0 = (r0 < L) ? sQTok[q_local_base + group] : -1;
  const int t_q1 = (r1 < L) ? sQTok[q_local_base + group + 8] : -1;

  uint32_t fragQ[4][4] = {};
  uint32_t fragDO[4][4] = {};
  if (q_base < L) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tok = (q_base + r < L) ? sQTok[q_local_base + r] : -1;
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragQ);
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tok = (q_base + r < L) ? sQTok[q_local_base + r] : -1;
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragDO);
  }
  const float2 st0 = (t_q0 >= 0) ? stats[static_cast<int64_t>(t_q0) * 8 + h] : make_float2(0.f, 1.f);
  const float2 st1 = (t_q1 >= 0) ? stats[static_cast<int64_t>(t_q1) * 8 + h] : make_float2(0.f, 1.f);

  float rdot0 = 0.0f, rdot1 = 0.0f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int t_k = sTok[j];
      if (t_k >= 0) {
        const int64_t base = static_cast<int64_t>(t_k) * 768 + h * 32 + lane;
        sK[j][lane] = e113_mma::to_tf32_bits(qkv[base + 256]);
        sV_or_KT[j][lane] = e113_mma::to_tf32_bits(qkv[base + 512]);
      } else {
        sK[j][lane] = 0u;
        sV_or_KT[j][lane] = 0u;
      }
    }
    __syncthreads();

    if (q_base < L) {
      float s_acc[4][4] = {};
      float dp_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragDO, sV_or_KT, 0, group, t, dp_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        if (t_q0 >= 0 && col0 < L) {
          const float p0 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), st0.x)), st0.y);
          rdot0 = __fmaf_rn(p0, dp_acc[nt][0], rdot0);
        }
        if (t_q0 >= 0 && col1 < L) {
          const float p1 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), st0.x)), st0.y);
          rdot0 = __fmaf_rn(p1, dp_acc[nt][1], rdot0);
        }
        if (t_q1 >= 0 && col0 < L) {
          const float p2 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), st1.x)), st1.y);
          rdot1 = __fmaf_rn(p2, dp_acc[nt][2], rdot1);
        }
        if (t_q1 >= 0 && col1 < L) {
          const float p3 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), st1.x)), st1.y);
          rdot1 = __fmaf_rn(p3, dp_acc[nt][3], rdot1);
        }
      }
    }
    __syncthreads();
  }
  rdot0 = e113_mma::quad_reduce_sum(rdot0);
  rdot1 = e113_mma::quad_reduce_sum(rdot1);

  const int64_t rdot_base = (static_cast<int64_t>(local_ord) * 8 + h) * max_len;
  if (t == 0) {
    if (r0 < L) rdot_buf[rdot_base + r0] = rdot0;
    if (r1 < L) rdot_buf[rdot_base + r1] = rdot1;
  }

  float dq_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int t_k = sTok[j];
      if (t_k >= 0) {
        const int64_t base = static_cast<int64_t>(t_k) * 768 + h * 32 + lane;
        sK[j][lane] = e113_mma::to_tf32_bits(qkv[base + 256]);
        sV_or_KT[j][lane] = e113_mma::to_tf32_bits(qkv[base + 512]);
      } else {
        sK[j][lane] = 0u;
        sV_or_KT[j][lane] = 0u;
      }
    }
    __syncthreads();

    uint32_t fragDS[4][4];
    if (q_base < L) {
      float s_acc[4][4] = {};
      float dp_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragDO, sV_or_KT, 0, group, t, dp_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
        if (t_q0 >= 0 && col0 < L) {
          const float p0 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), st0.x)), st0.y);
          ds0 = __fdiv_rn(__fmul_rn(p0, __fsub_rn(dp_acc[nt][0], rdot0)), kAttnDivisor);
        }
        if (t_q0 >= 0 && col1 < L) {
          const float p1 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), st0.x)), st0.y);
          ds1 = __fdiv_rn(__fmul_rn(p1, __fsub_rn(dp_acc[nt][1], rdot0)), kAttnDivisor);
        }
        if (t_q1 >= 0 && col0 < L) {
          const float p2 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), st1.x)), st1.y);
          ds2 = __fdiv_rn(__fmul_rn(p2, __fsub_rn(dp_acc[nt][2], rdot1)), kAttnDivisor);
        }
        if (t_q1 >= 0 && col1 < L) {
          const float p3 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), st1.x)), st1.y);
          ds3 = __fdiv_rn(__fmul_rn(p3, __fsub_rn(dp_acc[nt][3], rdot1)), kAttnDivisor);
        }
        c_frag_to_a_frag_tf32(
            e113_mma::to_tf32_bits(ds0), e113_mma::to_tf32_bits(ds1),
            e113_mma::to_tf32_bits(ds2), e113_mma::to_tf32_bits(ds3),
            group, t, fragDS[nt]);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      sV_or_KT[lane][j] = sK[j][lane];
    }
    __syncthreads();
    if (q_base < L) {
      e113_mma::warp_mma_16x32_k32_acc(fragDS, sV_or_KT, 0, group, t, dq_acc);
    }
    __syncthreads();
  }

  float dq_sum = 0.0f;
  if (q_base < L) {
    float (*sOut)[36] = reinterpret_cast<float (*)[36]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0]     = dq_acc[nt][0];
      sOut[group][d0 + 1]     = dq_acc[nt][1];
      sOut[group + 8][d0 + 0] = dq_acc[nt][2];
      sOut[group + 8][d0 + 1] = dq_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        const float vq = sOut[r][lane];
        dqkv[static_cast<int64_t>(sQTok[q_local_base + r]) * 768 + h * 32 + lane] = vq;
        if (db_qkv_out != nullptr) dq_sum = __fadd_rn(dq_sum, vq);
      }
    }
  }
  if (db_qkv_out != nullptr) {
    float (*sRed)[36] = reinterpret_cast<float (*)[36]>(sK);
    sRed[warp][lane] = dq_sum;
    __syncthreads();
    if (warp == 0) {
      const float acc = __fadd_rn(__fadd_rn(sRed[0][lane], sRed[1][lane]),
                                  __fadd_rn(sRed[2][lane], sRed[3][lane]));
      atomicAdd(&db_qkv_out[h * 32 + lane], acc);
    }
  }
}

__global__ void __launch_bounds__(64, 6) nc_attn_b1_tf32_stream_pass2_kernel(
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
    int max_len,
    float* __restrict__ db_qkv_out = nullptr) {
  alignas(16) __shared__ uint32_t sStage[2][16][36];
  alignas(16) __shared__ uint32_t sM[16][36];
  alignas(16) __shared__ uint32_t sQ_T[32][20];
  alignas(16) __shared__ uint32_t sG_T[32][20];
  __shared__ int sKTok[32];
  __shared__ int sQTok[16];
  __shared__ float2 sQStats[16];
  __shared__ float sQRDot[16];
  __shared__ float sBias[32];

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
  const int warp = tid >> 5;  // 0..1 (Warp 0 owns keys 0..15, Warp 1 owns keys 16..31!)
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_local = warp * 16;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
    } else { sKTok[tid] = -1; sBias[tid] = -INFINITY; }
  }
  __syncthreads();

  uint32_t fragK[2][4][2] = {};
  uint32_t fragV[2][4][2] = {};
  if (j_base + key_local < L) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tk = (j_base + key_local + r < L) ? sKTok[key_local + r] : -1;
      sStage[warp][r][lane] = (tk >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tk) * 768 + 256 + h * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        fragK[nt][ks][0] = sStage[warp][nt * 8 + group][ks * 8 + t];
        fragK[nt][ks][1] = sStage[warp][nt * 8 + group][ks * 8 + 4 + t];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tk = (j_base + key_local + r < L) ? sKTok[key_local + r] : -1;
      sStage[warp][r][lane] = (tk >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tk) * 768 + 512 + h * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        fragV[nt][ks][0] = sStage[warp][nt * 8 + group][ks * 8 + t];
        fragV[nt][ks][1] = sStage[warp][nt * 8 + group][ks * 8 + 4 + t];
      }
    }
  }
  __syncthreads();

  const int64_t rdot_base = (static_cast<int64_t>(local_ord) * 8 + h) * max_len;
  float dk_acc[4][4] = {};
  float dv_acc[4][4] = {};
  float dq_sum = 0.0f;

  for (int q_base = 0; q_base < L; q_base += 16) {
    if (tid < 16) {
      const int qi = q_base + tid;
      const int tok = (qi < L) ? ((qi == 0) ? c : (n_nodes + csr_edges[row_start + qi - 1])) : -1;
      sQTok[tid] = tok;
      sQStats[tid] = (tok >= 0) ? stats[static_cast<int64_t>(tok) * 8 + h] : make_float2(0.f, 1.f);
      sQRDot[tid] = (qi < L) ? rdot_buf[rdot_base + qi] : 0.0f;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += 2) {
      const int tok = sQTok[r];
      sQ_T[lane][r] = (tok >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
      sG_T[lane][r] = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncthreads();

    if (j_base + key_local < L) {
      uint32_t fragQ[4][4], fragDO[4][4];
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = ks * 8;
        fragQ[ks][0]  = sQ_T[d0 + t][group];     fragQ[ks][1]  = sQ_T[d0 + t][group + 8];
        fragQ[ks][2]  = sQ_T[d0 + 4 + t][group]; fragQ[ks][3]  = sQ_T[d0 + 4 + t][group + 8];
        fragDO[ks][0] = sG_T[d0 + t][group];     fragDO[ks][1] = sG_T[d0 + t][group + 8];
        fragDO[ks][2] = sG_T[d0 + 4 + t][group]; fragDO[ks][3] = sG_T[d0 + 4 + t][group + 8];
      }
      const bool r0_ok = (q_base + group < L);
      const bool r1_ok = (q_base + group + 8 < L);
      const float2 st0 = sQStats[group];
      const float2 st1 = sQStats[group + 8];
      const float rd0 = sQRDot[group];
      const float rd1 = sQRDot[group + 8];

      float p_w[2][4], dp_w[2][4] = {};
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float s_tile[4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          e113_mma::mma_m16n8k8_tf32(s_tile[0], s_tile[1], s_tile[2], s_tile[3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3], fragK[nt][ks][0], fragK[nt][ks][1]);
          e113_mma::mma_m16n8k8_tf32(dp_w[nt][0], dp_w[nt][1], dp_w[nt][2], dp_w[nt][3],
              fragDO[ks][0], fragDO[ks][1], fragDO[ks][2], fragDO[ks][3], fragV[nt][ks][0], fragV[nt][ks][1]);
        }
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        p_w[nt][0] = (r0_ok && j_base + kl0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[0], kAttnDivisor), sBias[kl0]), st0.x)), st0.y) : 0.0f;
        p_w[nt][1] = (r0_ok && j_base + kl1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[1], kAttnDivisor), sBias[kl1]), st0.x)), st0.y) : 0.0f;
        p_w[nt][2] = (r1_ok && j_base + kl0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[2], kAttnDivisor), sBias[kl0]), st1.x)), st1.y) : 0.0f;
        p_w[nt][3] = (r1_ok && j_base + kl1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[3], kAttnDivisor), sBias[kl1]), st1.x)), st1.y) : 0.0f;
        sM[group][kl0 + 0]     = e113_mma::to_tf32_bits(p_w[nt][0]);
        sM[group][kl0 + 1]     = e113_mma::to_tf32_bits(p_w[nt][1]);
        sM[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(p_w[nt][2]);
        sM[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(p_w[nt][3]);
      }
      __syncwarp(e113_mma::kFullWarpMask);
      uint32_t fragPT[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragPT[ks][0] = sM[i0 + t][key_local + group];     fragPT[ks][1] = sM[i0 + t][key_local + group + 8];
        fragPT[ks][2] = sM[i0 + 4 + t][key_local + group]; fragPT[ks][3] = sM[i0 + 4 + t][key_local + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(dv_acc[nt][0], dv_acc[nt][1], dv_acc[nt][2], dv_acc[nt][3],
              fragPT[ks][0], fragPT[ks][1], fragPT[ks][2], fragPT[ks][3], sG_T[d_col][i0 + t], sG_T[d_col][i0 + 4 + t]);
        }
      }
      __syncwarp(e113_mma::kFullWarpMask);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        sM[group][kl0 + 0]     = e113_mma::to_tf32_bits((r0_ok && j_base + kl0 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][0], __fsub_rn(dp_w[nt][0], rd0)), kAttnDivisor) : 0.0f);
        sM[group][kl0 + 1]     = e113_mma::to_tf32_bits((r0_ok && j_base + kl1 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][1], __fsub_rn(dp_w[nt][1], rd0)), kAttnDivisor) : 0.0f);
        sM[group + 8][kl0 + 0] = e113_mma::to_tf32_bits((r1_ok && j_base + kl0 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][2], __fsub_rn(dp_w[nt][2], rd1)), kAttnDivisor) : 0.0f);
        sM[group + 8][kl0 + 1] = e113_mma::to_tf32_bits((r1_ok && j_base + kl1 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][3], __fsub_rn(dp_w[nt][3], rd1)), kAttnDivisor) : 0.0f);
      }
      __syncwarp(e113_mma::kFullWarpMask);
      uint32_t fragDST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragDST[ks][0] = sM[i0 + t][key_local + group];     fragDST[ks][1] = sM[i0 + t][key_local + group + 8];
        fragDST[ks][2] = sM[i0 + 4 + t][key_local + group]; fragDST[ks][3] = sM[i0 + 4 + t][key_local + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(dk_acc[nt][0], dk_acc[nt][1], dk_acc[nt][2], dk_acc[nt][3],
              fragDST[ks][0], fragDST[ks][1], fragDST[ks][2], fragDST[ks][3], sQ_T[d_col][i0 + t], sQ_T[d_col][i0 + 4 + t]);
        }
      }
    }
    __syncthreads();
  }

  float dk_sum = 0.0f;
  float dv_sum = 0.0f;
  if (j_base + key_local < L) {
    float (*sOut)[36] = reinterpret_cast<float (*)[36]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = dk_acc[nt][0]; sOut[group][d0 + 1] = dk_acc[nt][1];
      sOut[group + 8][d0 + 0] = dk_acc[nt][2]; sOut[group + 8][d0 + 1] = dk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        const float vk = sOut[r][lane];
        dqkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 256 + h * 32 + lane] = vk;
        if (db_qkv_out != nullptr) dk_sum = __fadd_rn(dk_sum, vk);
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = dv_acc[nt][0]; sOut[group][d0 + 1] = dv_acc[nt][1];
      sOut[group + 8][d0 + 0] = dv_acc[nt][2]; sOut[group + 8][d0 + 1] = dv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        const float vv = sOut[r][lane];
        dqkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 512 + h * 32 + lane] = vv;
        if (db_qkv_out != nullptr) dv_sum = __fadd_rn(dv_sum, vv);
      }
    }
  }
  if (db_qkv_out != nullptr) {
    float (*sRed)[36] = reinterpret_cast<float (*)[36]>(sM);
    sRed[warp][lane] = dk_sum;
    sRed[2 + warp][lane] = dv_sum;
    __syncthreads();
    const float acc = __fadd_rn(sRed[warp * 2 + 0][lane], sRed[warp * 2 + 1][lane]);
    atomicAdd(&db_qkv_out[(warp + 1) * 256 + h * 32 + lane], acc);
  }
}

// =============================================================================
// 3. Terminal 1Q NC Attention (TF32 operand-matched + shared-memory cached scores)
// =============================================================================
__global__ void __launch_bounds__(128) nc_attn_1q_fwd_tf32_kernel(
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out_nodes,
    float2* __restrict__ stats_1q,
    int n_nodes) {
  __shared__ float sScore[4][256];

  const int bh = blockIdx.x * 4 + threadIdx.y;
  if (bh >= n_nodes * 8) return;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const float q_d = tf32_round_f32(q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);

  float rmax = -INFINITY;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float bj = 0.0f;
    if (j > 0) { const int e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; bj = log_cutoff[e]; }
    const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    const float sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), bj);
    if (j < 256 && lane == 0) sScore[wy][j] = sc;
    if (sc > rmax) rmax = sc;
  }
  __syncwarp(e113_mma::kFullWarpMask);

  float rsum = 0.0f;
  for (int j = 0; j < L; ++j) {
    float sc;
    if (j < 256) {
      sc = sScore[wy][j];
    } else {
      const int e = csr_edges[row_start + j - 1];
      const int t_j = n_nodes + e;
      const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
      sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), log_cutoff[e]);
    }
    rsum = __fadd_rn(rsum, expf(__fsub_rn(sc, rmax)));
  }
  if (lane == 0) stats_1q[static_cast<int64_t>(c) * 8 + h] = make_float2(rmax, rsum);

  float o_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float sc;
    if (j == 0) {
      sc = sScore[wy][0];
    } else {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      if (j < 256) {
        sc = sScore[wy][j];
      } else {
        const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
        sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), log_cutoff[e]);
      }
    }
    const float pv = tf32_round_f32(__fdiv_rn(expf(__fsub_rn(sc, rmax)), rsum));
    const float v_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
    o_d = __fmaf_rn(pv, v_d, o_d);
  }
  out_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = o_d;
}

__global__ void __launch_bounds__(128) nc_attn_1q_b1_tf32_kernel(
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
  __shared__ float sP[4][256];
  __shared__ float sDP[4][256];

  const int bh = blockIdx.x * 4 + threadIdx.y;
  if (bh >= n_nodes * 8) return;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const float q_d = tf32_round_f32(q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);
  const float do_d = tf32_round_f32(grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);
  const float2 st = stats_1q[static_cast<int64_t>(c) * 8 + h];

  float rdot = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float bj = 0.0f;
    if (j > 0) { const int e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; bj = log_cutoff[e]; }
    const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    const float v_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
    const float sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), bj);
    const float pv = __fdiv_rn(expf(__fsub_rn(sc, st.x)), st.y);
    const float dp = warp_sum32(__fmul_rn(do_d, v_d));
    if (j < 256 && lane == 0) {
      sP[wy][j] = pv;
      sDP[wy][j] = dp;
    }
    rdot = __fmaf_rn(pv, dp, rdot);
  }
  __syncwarp(e113_mma::kFullWarpMask);

  float dq_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float bj = 0.0f;
    if (j > 0) { const int e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; bj = log_cutoff[e]; }
    const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    float pv, dp;
    if (j < 256) {
      pv = sP[wy][j];
      dp = sDP[wy][j];
    } else {
      const float v_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
      const float sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), bj);
      pv = __fdiv_rn(expf(__fsub_rn(sc, st.x)), st.y);
      dp = warp_sum32(__fmul_rn(do_d, v_d));
    }
    const float ds = tf32_round_f32(__fdiv_rn(__fmul_rn(pv, __fsub_rn(dp, rdot)), kAttnDivisor));
    const float p_tf32 = tf32_round_f32(pv);
    dq_d = __fmaf_rn(ds, k_d, dq_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane] = __fmul_rn(ds, q_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane] = __fmul_rn(p_tf32, do_d);
  }
  dq_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = dq_d;
}

}  // namespace e113_nc_tf32
