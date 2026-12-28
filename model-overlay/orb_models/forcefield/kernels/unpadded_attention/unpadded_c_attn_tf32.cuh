#pragma once

#include "cublaslt_tf32.cuh"
#include "sm120_mma_tf32.cuh"

namespace e113_c_tf32 {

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

// Reduce across the 8 groups (lanes t, t+4, t+8, ..., t+28 sharing the same t = lane & 3)
__device__ __forceinline__ float group8_reduce_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(e113_mma::kFullWarpMask, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(e113_mma::kFullWarpMask, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(e113_mma::kFullWarpMask, v, 16));
  return v;
}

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
// 1. SM120 TF32 Tensor-Core Unpadded CSR C Attention Forward (Saves P[L, L])
// =============================================================================
__global__ void __launch_bounds__(128, 5) c_attn_fwd_tf32_w32_warp_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P_out,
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
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;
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

  for (int j = 0; j < L; ++j) {
    sBuf[wy][lane][j] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[wy][j]) * 768 + 512 + h * 32 + lane]);
  }
  for (int j = L; j < 32; ++j) {
    sBuf[wy][lane][j] = 0u;
  }
  __syncwarp(e113_mma::kFullWarpMask);

  const bool r0_ok = (group < L);
  const bool r1_ok = (group + 8 < L);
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
  m0 = r0_ok ? m0_red : 0.0f;
  m1 = r1_ok ? m1_red : 0.0f;
  float l0 = 0.0f, l1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = nt * 8 + t * 2;
    const int col1 = col0 + 1;
    s0[nt][0] = (r0_ok && col0 < L) ? expf(__fsub_rn(s0[nt][0], m0)) : 0.0f;
    s0[nt][1] = (r0_ok && col1 < L) ? expf(__fsub_rn(s0[nt][1], m0)) : 0.0f;
    s0[nt][2] = (r1_ok && col0 < L) ? expf(__fsub_rn(s0[nt][2], m1)) : 0.0f;
    s0[nt][3] = (r1_ok && col1 < L) ? expf(__fsub_rn(s0[nt][3], m1)) : 0.0f;
    l0 = __fadd_rn(l0, __fadd_rn(s0[nt][0], s0[nt][1]));
    l1 = __fadd_rn(l1, __fadd_rn(s0[nt][2], s0[nt][3]));
  }
  l0 = e113_mma::quad_reduce_sum(l0);
  l1 = e113_mma::quad_reduce_sum(l1);

  uint32_t fragP0[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = nt * 8 + t * 2;
    const int col1 = col0 + 1;
    const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(s0[nt][0], l0) : 0.0f;
    const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(s0[nt][1], l0) : 0.0f;
    const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(s0[nt][2], l1) : 0.0f;
    const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(s0[nt][3], l1) : 0.0f;
    if (r0_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(group) * L + col0] = p0;
    if (r0_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(group) * L + col1] = p1;
    if (r1_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(group + 8) * L + col0] = p2;
    if (r1_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(group + 8) * L + col1] = p3;
    c_frag_to_a_frag_tf32(
        e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
        e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
        group, t, fragP0[nt]);
  }
  float o0[4][4] = {};
  e113_mma::warp_mma_16x32_k32_acc(fragP0, sBuf[wy], 0, group, t, o0);

  float o1[4][4] = {};
  if (L > 16) {
    const bool r2_ok = (16 + group < L);
    const bool r3_ok = (24 + group < L);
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
    m2 = r2_ok ? m2_red : 0.0f;
    m3 = r3_ok ? m3_red : 0.0f;
    float l2 = 0.0f, l3 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      const int col1 = col0 + 1;
      s1[nt][0] = (r2_ok && col0 < L) ? expf(__fsub_rn(s1[nt][0], m2)) : 0.0f;
      s1[nt][1] = (r2_ok && col1 < L) ? expf(__fsub_rn(s1[nt][1], m2)) : 0.0f;
      s1[nt][2] = (r3_ok && col0 < L) ? expf(__fsub_rn(s1[nt][2], m3)) : 0.0f;
      s1[nt][3] = (r3_ok && col1 < L) ? expf(__fsub_rn(s1[nt][3], m3)) : 0.0f;
      l2 = __fadd_rn(l2, __fadd_rn(s1[nt][0], s1[nt][1]));
      l3 = __fadd_rn(l3, __fadd_rn(s1[nt][2], s1[nt][3]));
    }
    l2 = e113_mma::quad_reduce_sum(l2);
    l3 = e113_mma::quad_reduce_sum(l3);

    uint32_t fragP1[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      const int col1 = col0 + 1;
      const float p0 = (r2_ok && col0 < L) ? __fdiv_rn(s1[nt][0], l2) : 0.0f;
      const float p1 = (r2_ok && col1 < L) ? __fdiv_rn(s1[nt][1], l2) : 0.0f;
      const float p2 = (r3_ok && col0 < L) ? __fdiv_rn(s1[nt][2], l3) : 0.0f;
      const float p3 = (r3_ok && col1 < L) ? __fdiv_rn(s1[nt][3], l3) : 0.0f;
      if (r2_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(16 + group) * L + col0] = p0;
      if (r2_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(16 + group) * L + col1] = p1;
      if (r3_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(24 + group) * L + col0] = p2;
      if (r3_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(24 + group) * L + col1] = p3;
      c_frag_to_a_frag_tf32(
          e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
          e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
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

template <int kTiles>
__global__ void __launch_bounds__(128, (kTiles == 2 ? 5 : 2))
c_attn_fwd_tf32_small_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P_out,
    int n_nodes,
    int start_ord) {
  constexpr int kWarps = 4;
  constexpr int kMaxW = kTiles * 32;
  constexpr bool kSingleQPass = (kTiles == 2);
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
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;

  for (int idx = tid; idx < L_pad32; idx += 128) {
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

  for (int j = warp; j < L_pad32; j += 4) {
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
      const bool r0_ok = (r0 < L);
      const bool r1_ok = (r1 < L);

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
      m0 = r0_ok ? m0_red : 0.0f;
      m1 = r1_ok ? m1_red : 0.0f;

      float l0 = 0.0f, l1 = 0.0f;
      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const int col1 = col0 + 1;
            s_acc[kt][nt][0] = (r0_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][0], m0)) : 0.0f;
            s_acc[kt][nt][1] = (r0_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][1], m0)) : 0.0f;
            s_acc[kt][nt][2] = (r1_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][2], m1)) : 0.0f;
            s_acc[kt][nt][3] = (r1_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][3], m1)) : 0.0f;
            l0 = __fadd_rn(l0, __fadd_rn(s_acc[kt][nt][0], s_acc[kt][nt][1]));
            l1 = __fadd_rn(l1, __fadd_rn(s_acc[kt][nt][2], s_acc[kt][nt][3]));
          }
        }
      }
      l0 = e113_mma::quad_reduce_sum(l0);
      l1 = e113_mma::quad_reduce_sum(l1);

      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          uint32_t fragP[4][4];
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const int col1 = col0 + 1;
            const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][0], l0) : 0.0f;
            const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][1], l0) : 0.0f;
            const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][2], l1) : 0.0f;
            const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][3], l1) : 0.0f;
            if (r0_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = p0;
            if (r0_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = p1;
            if (r1_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = p2;
            if (r1_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = p3;
            c_frag_to_a_frag_tf32(
                e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
                e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
                group, t, fragP[nt]);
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

  for (int q_base = warp * 16; q_base < L; q_base += 64) {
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
    const bool r0_ok = (r0 < L);
    const bool r1_ok = (r1 < L);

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
    m0 = r0_ok ? m0_red : 0.0f;
    m1 = r1_ok ? m1_red : 0.0f;

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const int col1 = col0 + 1;
          s_acc[kt][nt][0] = (r0_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][0], m0)) : 0.0f;
          s_acc[kt][nt][1] = (r0_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][1], m0)) : 0.0f;
          s_acc[kt][nt][2] = (r1_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][2], m1)) : 0.0f;
          s_acc[kt][nt][3] = (r1_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][3], m1)) : 0.0f;
          l0 = __fadd_rn(l0, __fadd_rn(s_acc[kt][nt][0], s_acc[kt][nt][1]));
          l1 = __fadd_rn(l1, __fadd_rn(s_acc[kt][nt][2], s_acc[kt][nt][3]));
        }
      }
    }
    l0 = e113_mma::quad_reduce_sum(l0);
    l1 = e113_mma::quad_reduce_sum(l1);

    float o_acc[4][4] = {};
    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        uint32_t fragP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const int col1 = col0 + 1;
          const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][0], l0) : 0.0f;
          const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][1], l0) : 0.0f;
          const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][2], l1) : 0.0f;
          const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][3], l1) : 0.0f;
          if (r0_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = p0;
          if (r0_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = p1;
          if (r1_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = p2;
          if (r1_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = p3;
          c_frag_to_a_frag_tf32(
              e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
              e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
              group, t, fragP[nt]);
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

__global__ void __launch_bounds__(128, 4) c_attn_fwd_tf32_stream_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P_out,
    int n_nodes) {
  __shared__ uint32_t sK[32][33];
  __shared__ uint32_t sV_T[32][33];
  __shared__ uint32_t sStage[4][16][33];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];
  __shared__ float sBias[32];

  const int q_cta_base = blockIdx.x * 64;
  const int bh = blockIdx.y;
  const int ord_idx = bh >> 3;
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_cta_base >= L) return;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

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
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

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
      const float new_m0 = r0_ok ? ((tm0 > m0) ? tm0 : m0) : 0.0f;
      const float new_m1 = r1_ok ? ((tm1 > m1) ? tm1 : m1) : 0.0f;
      float ts0 = 0.0f, ts1 = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (r0_ok && col0 < L) ts0 = __fadd_rn(ts0, expf(__fsub_rn(s_acc[nt][0], new_m0)));
        if (r0_ok && col1 < L) ts0 = __fadd_rn(ts0, expf(__fsub_rn(s_acc[nt][1], new_m0)));
        if (r1_ok && col0 < L) ts1 = __fadd_rn(ts1, expf(__fsub_rn(s_acc[nt][2], new_m1)));
        if (r1_ok && col1 < L) ts1 = __fadd_rn(ts1, expf(__fsub_rn(s_acc[nt][3], new_m1)));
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
        const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), m0)), l0) : 0.0f;
        const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), m0)), l0) : 0.0f;
        const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), m1)), l1) : 0.0f;
        const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), m1)), l1) : 0.0f;
        if (r0_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = p0;
        if (r0_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = p1;
        if (r1_ok && col0 < L) P_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = p2;
        if (r1_ok && col1 < L) P_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = p3;
        c_frag_to_a_frag_tf32(
            e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
            e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
            group, t, fragP[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragP, sV_T, 0, group, t, o_acc);
    }
    __syncthreads();
  }

  if (q_base < L) {
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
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
// 2. SM120 TF32 Tensor-Core Unpadded CSR C Attention B1 (0 expf, 4 mma GEMMs!)
// =============================================================================
template <int kTiles, bool kSaveB2>
__global__ void __launch_bounds__(
    64 * kTiles,
    (kTiles == 1 ? 6 : (kTiles == 2 ? 4 : 2)))
c_attn_b1_tf32_keyowner_kernel(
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
  constexpr int kWarps = 2 * kTiles;
  constexpr int kMaxW = 32 * kTiles;

  __shared__ uint32_t sKT[kTiles][32][33];
  __shared__ uint32_t sM[16][kMaxW + 1];
  __shared__ uint32_t sQ_T[32][17];
  __shared__ uint32_t sG_T[32][17];
  __shared__ float sOut[(kTiles == 4) ? 2 : 1][16][33];
  __shared__ float sPartRdot[kWarps][16];
  __shared__ int sTok[kMaxW];
  __shared__ int sEdge[kMaxW];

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
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_base = warp * 16;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) { sTok[0] = c; sEdge[0] = -1; }
      else { const int e = csr_edges[row_start + tid - 1]; sTok[tid] = n_nodes + e; sEdge[tid] = e; }
    } else {
      sTok[tid] = -1;
      sEdge[tid] = -1;
    }
  }
  __syncthreads();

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

  for (int r = 0; r < 16; ++r) {
    const int kj = key_base + r;
    sKT[my_kt][lane][my_half + r] = (kj < L)
        ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[kj]) * 768 + 256 + h * 32 + lane])
        : 0u;
  }
  __syncthreads();

  float dk_acc[4][4] = {};
  float dv_acc[4][4] = {};
  float bias_acc[2][2] = {};

  for (int q_base = 0; q_base < L; q_base += 16) {
    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        const int tok = sTok[qi];
        sQ_T[lane][r] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]);
        sG_T[lane][r] = e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]);
      } else {
        sQ_T[lane][r] = 0u;
        sG_T[lane][r] = 0u;
      }
    }
    __syncthreads();

    uint32_t fragDO[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragDO[ks][0] = sG_T[d0 + t][group];
      fragDO[ks][1] = sG_T[d0 + t][group + 8];
      fragDO[ks][2] = sG_T[d0 + 4 + t][group];
      fragDO[ks][3] = sG_T[d0 + 4 + t][group + 8];
    }

    const int r0 = q_base + group;
    const int r1 = q_base + group + 8;
    const bool r0_ok = (r0 < L);
    const bool r1_ok = (r1 < L);
    float p_w[2][4] = {};
    float dp_w[2][4] = {};
    float rdot0 = 0.0f, rdot1 = 0.0f;

    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          e113_mma::mma_m16n8k8_tf32(
              dp_w[nt][0], dp_w[nt][1], dp_w[nt][2], dp_w[nt][3],
              fragDO[ks][0], fragDO[ks][1], fragDO[ks][2], fragDO[ks][3],
              fragV[nt][ks][0], fragV[nt][ks][1]);
        }
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        p_w[nt][0] = (r0_ok && col0 < L) ? P[p_head_base + static_cast<int64_t>(r0) * L + col0] : 0.0f;
        p_w[nt][1] = (r0_ok && col1 < L) ? P[p_head_base + static_cast<int64_t>(r0) * L + col1] : 0.0f;
        p_w[nt][2] = (r1_ok && col0 < L) ? P[p_head_base + static_cast<int64_t>(r1) * L + col0] : 0.0f;
        p_w[nt][3] = (r1_ok && col1 < L) ? P[p_head_base + static_cast<int64_t>(r1) * L + col1] : 0.0f;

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
          const int i0 = ks * 8;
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
        const float dl0 = (r0_ok && col0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(dp_w[nt][0], tot_rdot0)) : 0.0f;
        const float dl1 = (r0_ok && col1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(dp_w[nt][1], tot_rdot0)) : 0.0f;
        const float dl2 = (r1_ok && col0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(dp_w[nt][2], tot_rdot1)) : 0.0f;
        const float dl3 = (r1_ok && col1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(dp_w[nt][3], tot_rdot1)) : 0.0f;

        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(dl0, dl2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(dl1, dl3));

        if constexpr (kSaveB2) {
          if (r0_ok && col0 < L) { dP_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = dp_w[nt][0]; dL_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = dl0; }
          if (r0_ok && col1 < L) { dP_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = dp_w[nt][1]; dL_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = dl1; }
          if (r1_ok && col0 < L) { dP_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = dp_w[nt][2]; dL_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = dl2; }
          if (r1_ok && col1 < L) { dP_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = dp_w[nt][3]; dL_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = dl3; }
        }

        sM[group][col0 + 0]     = e113_mma::to_tf32_bits(__fdiv_rn(dl0, kAttnDivisor));
        sM[group][col0 + 1]     = e113_mma::to_tf32_bits(__fdiv_rn(dl1, kAttnDivisor));
        sM[group + 8][col0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(dl2, kAttnDivisor));
        sM[group + 8][col0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(dl3, kAttnDivisor));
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
          const int i0 = ks * 8;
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
      }
    }
    if (q_base + 16 < L) {
      __syncthreads();
    }
  }
  __syncthreads();

  if (key_base < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (col0 >= 1 && col0 < L) d_bias8[static_cast<int64_t>(sEdge[col0]) * 8 + h] = b0;
        if (col1 >= 1 && col1 < L) d_bias8[static_cast<int64_t>(sEdge[col1]) * 8 + h] = b1;
      }
    }

    float (*sKVOut)[33] = reinterpret_cast<float (*)[33]>(sKT);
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
        dqkv[static_cast<int64_t>(sTok[kj]) * 768 + 256 + h * 32 + lane] = sKVOut[kj][lane];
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
        dqkv[static_cast<int64_t>(sTok[kj]) * 768 + 512 + h * 32 + lane] = sKVOut[kj][lane];
      }
    }
  }
}

// Streaming B1 Pass 1 & Pass 2 for L > 128
template <bool kSaveB2>
__global__ void __launch_bounds__(128, 4) c_attn_b1_tf32_stream_pass1_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord) {
  __shared__ uint32_t sK_or_V[32][33];
  __shared__ uint32_t sKT[32][33];
  __shared__ uint32_t sStage[4][16][33];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];

  const int q_cta_base = blockIdx.x * 64;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_cta_base >= L) return;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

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
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  uint32_t fragDO[4][4] = {};
  if (q_base < L) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tok = (q_base + r < L) ? sQTok[q_local_base + r] : -1;
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragDO);
  }

  float rdot0 = 0.0f, rdot1 = 0.0f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int t_k = sTok[j];
      sK_or_V[j][lane] = (t_k >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane]) : 0u;
    }
    __syncthreads();
    if (q_base < L) {
      float dp_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragDO, sK_or_V, 0, group, t, dp_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (r0_ok && col0 < L) {
          rdot0 = __fmaf_rn(P[p_head_base + static_cast<int64_t>(r0) * L + col0], dp_acc[nt][0], rdot0);
          if constexpr (kSaveB2) dP_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = dp_acc[nt][0];
          else dL_out[p_head_base + static_cast<int64_t>(r0) * L + col0] = dp_acc[nt][0];
        }
        if (r0_ok && col1 < L) {
          rdot0 = __fmaf_rn(P[p_head_base + static_cast<int64_t>(r0) * L + col1], dp_acc[nt][1], rdot0);
          if constexpr (kSaveB2) dP_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = dp_acc[nt][1];
          else dL_out[p_head_base + static_cast<int64_t>(r0) * L + col1] = dp_acc[nt][1];
        }
        if (r1_ok && col0 < L) {
          rdot1 = __fmaf_rn(P[p_head_base + static_cast<int64_t>(r1) * L + col0], dp_acc[nt][2], rdot1);
          if constexpr (kSaveB2) dP_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = dp_acc[nt][2];
          else dL_out[p_head_base + static_cast<int64_t>(r1) * L + col0] = dp_acc[nt][2];
        }
        if (r1_ok && col1 < L) {
          rdot1 = __fmaf_rn(P[p_head_base + static_cast<int64_t>(r1) * L + col1], dp_acc[nt][3], rdot1);
          if constexpr (kSaveB2) dP_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = dp_acc[nt][3];
          else dL_out[p_head_base + static_cast<int64_t>(r1) * L + col1] = dp_acc[nt][3];
        }
      }
    }
    __syncthreads();
  }
  rdot0 = e113_mma::quad_reduce_sum(rdot0);
  rdot1 = e113_mma::quad_reduce_sum(rdot1);

  float dq_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int t_k = sTok[j];
      sKT[lane][j] = (t_k >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0u;
    }
    __syncthreads();
    if (q_base < L) {
      const float* dp_src = kSaveB2 ? dP_out : dL_out;
      uint32_t fragDS[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        float ds0 = 0.f, ds1 = 0.f, ds2 = 0.f, ds3 = 0.f;
        if (r0_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col0;
          const float dl = __fmul_rn(P[idx], __fsub_rn(dp_src[idx], rdot0));
          dL_out[idx] = dl;
          ds0 = __fdiv_rn(dl, kAttnDivisor);
        }
        if (r0_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col1;
          const float dl = __fmul_rn(P[idx], __fsub_rn(dp_src[idx], rdot0));
          dL_out[idx] = dl;
          ds1 = __fdiv_rn(dl, kAttnDivisor);
        }
        if (r1_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col0;
          const float dl = __fmul_rn(P[idx], __fsub_rn(dp_src[idx], rdot1));
          dL_out[idx] = dl;
          ds2 = __fdiv_rn(dl, kAttnDivisor);
        }
        if (r1_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col1;
          const float dl = __fmul_rn(P[idx], __fsub_rn(dp_src[idx], rdot1));
          dL_out[idx] = dl;
          ds3 = __fdiv_rn(dl, kAttnDivisor);
        }
        c_frag_to_a_frag_tf32(
            e113_mma::to_tf32_bits(ds0), e113_mma::to_tf32_bits(ds1),
            e113_mma::to_tf32_bits(ds2), e113_mma::to_tf32_bits(ds3),
            group, t, fragDS[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragDS, sKT, 0, group, t, dq_acc);
    }
    __syncthreads();
  }

  if (q_base < L) {
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = dq_acc[nt][0]; sOut[group][d0 + 1] = dq_acc[nt][1];
      sOut[group + 8][d0 + 0] = dq_acc[nt][2]; sOut[group + 8][d0 + 1] = dq_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        dqkv[static_cast<int64_t>(sQTok[q_local_base + r]) * 768 + h * 32 + lane] = sOut[r][lane];
      }
    }
  }
}

__global__ void __launch_bounds__(64, 6) c_attn_b1_tf32_stream_pass2_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const float* __restrict__ dL,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  __shared__ uint32_t sM[16][33];
  __shared__ uint32_t sQ_T[32][17];
  __shared__ uint32_t sG_T[32][17];
  __shared__ float sOut[2][16][33];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[16];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..1
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_local = warp * 16;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float dk_acc[4][4] = {};
  float dv_acc[4][4] = {};
  float bias_acc[2][2] = {};

  for (int q_base = 0; q_base < L; q_base += 16) {
    if (tid < 16) {
      const int qi = q_base + tid;
      sQTok[tid] = (qi < L) ? ((qi == 0) ? c : (n_nodes + csr_edges[row_start + qi - 1])) : -1;
    }
    __syncthreads();
    for (int r = warp; r < 16; r += 2) {
      const int tok = sQTok[r];
      sQ_T[lane][r] = (tok >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
      sG_T[lane][r] = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncthreads();

    if (j_base + key_local < L) {
      const int r0 = q_base + group;
      const int r1 = q_base + group + 8;
      const bool r0_ok = (r0 < L);
      const bool r1_ok = (r1 < L);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        const float p0 = (r0_ok && j_base + kl0 < L) ? P[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl0] : 0.0f;
        const float p1 = (r0_ok && j_base + kl1 < L) ? P[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl1] : 0.0f;
        const float p2 = (r1_ok && j_base + kl0 < L) ? P[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl0] : 0.0f;
        const float p3 = (r1_ok && j_base + kl1 < L) ? P[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl1] : 0.0f;
        sM[group][kl0 + 0]     = e113_mma::to_tf32_bits(p0);
        sM[group][kl0 + 1]     = e113_mma::to_tf32_bits(p1);
        sM[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(p2);
        sM[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(p3);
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
        const float dl0 = (r0_ok && j_base + kl0 < L) ? dL[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl0] : 0.0f;
        const float dl1 = (r0_ok && j_base + kl1 < L) ? dL[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl1] : 0.0f;
        const float dl2 = (r1_ok && j_base + kl0 < L) ? dL[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl0] : 0.0f;
        const float dl3 = (r1_ok && j_base + kl1 < L) ? dL[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl1] : 0.0f;
        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(dl0, dl2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(dl1, dl3));
        sM[group][kl0 + 0]     = e113_mma::to_tf32_bits(__fdiv_rn(dl0, kAttnDivisor));
        sM[group][kl0 + 1]     = e113_mma::to_tf32_bits(__fdiv_rn(dl1, kAttnDivisor));
        sM[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(dl2, kAttnDivisor));
        sM[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(dl3, kAttnDivisor));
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

  if (j_base + key_local < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        if (j_base + kl0 >= 1 && j_base + kl0 < L) d_bias8[static_cast<int64_t>(sKEdge[kl0]) * 8 + h] = b0;
        if (j_base + kl1 >= 1 && j_base + kl1 < L) d_bias8[static_cast<int64_t>(sKEdge[kl1]) * 8 + h] = b1;
      }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[warp][group][d0 + 0] = dk_acc[nt][0]; sOut[warp][group][d0 + 1] = dk_acc[nt][1];
      sOut[warp][group + 8][d0 + 0] = dk_acc[nt][2]; sOut[warp][group + 8][d0 + 1] = dk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        dqkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 256 + h * 32 + lane] = sOut[warp][r][lane];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[warp][group][d0 + 0] = dv_acc[nt][0]; sOut[warp][group][d0 + 1] = dv_acc[nt][1];
      sOut[warp][group + 8][d0 + 0] = dv_acc[nt][2]; sOut[warp][group + 8][d0 + 1] = dv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        dqkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 512 + h * 32 + lane] = sOut[warp][r][lane];
      }
    }
  }
}

// =============================================================================
// 3. SM120 TF32 Tensor-Core Unpadded CSR C Attention B2 (0 expf, 10 mma GEMMs!)
// =============================================================================
template <int kTiles>
struct CB2KeyOwnerSmem {
  static constexpr int kWarps = 2 * kTiles;
  static constexpr int kMaxW = 32 * kTiles;
  uint32_t sKT[kTiles][32][33];
  uint32_t sUKT[kTiles][32][33];
  uint32_t sVT[kTiles][32][33];
  uint32_t sUVT[kTiles][32][33];
  union {
    struct {
      uint32_t sM1[16][kMaxW + 1];
      uint32_t sM2[16][kMaxW + 1];
    };
    float sOut[(kTiles == 4) ? 2 : 1][16][33];
  };
  uint32_t sQ_T[32][17];
  uint32_t sG_T[32][17];  // holds G_T through gv_acc, then unpacked UQ_T for gk_acc
  float sPart2[kWarps][2][16];
  int sTok[kMaxW];
  int sEdge[kMaxW];
  float sUB[kMaxW];
};

template <int kTiles>
__device__ __forceinline__ void c_attn_b2_tf32_keyowner_body(
    CB2KeyOwnerSmem<kTiles>& sm,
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
  constexpr int kWarps = 2 * kTiles;
  constexpr int kMaxW = 32 * kTiles;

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
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_base = warp * 16;
  const int my_kt = warp >> 1;
  const int my_half = (warp & 1) * 16;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) {
        sm.sTok[0] = c;
        sm.sEdge[0] = -1;
        sm.sUB[0] = 0.0f;
      } else {
        const int e = csr_edges[row_start + tid - 1];
        sm.sTok[tid] = n_nodes + e;
        sm.sEdge[tid] = e;
        sm.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
      }
    } else {
      sm.sTok[tid] = -1;
      sm.sEdge[tid] = -1;
      sm.sUB[tid] = 0.0f;
    }
  }
  __syncthreads();

  for (int r = 0; r < 16; ++r) {
    const int kj = key_base + r;
    if (kj < L) {
      const int64_t base = static_cast<int64_t>(sm.sTok[kj]) * 768 + h * 32 + lane;
      sm.sKT[my_kt][lane][my_half + r]  = e113_mma::to_tf32_bits(qkv[base + 256]);
      sm.sVT[my_kt][lane][my_half + r]  = e113_mma::to_tf32_bits(qkv[base + 512]);
      sm.sUKT[my_kt][lane][my_half + r] = e113_mma::to_tf32_bits(u_qkv[base + 256]);
      sm.sUVT[my_kt][lane][my_half + r] = e113_mma::to_tf32_bits(u_qkv[base + 512]);
    } else {
      sm.sKT[my_kt][lane][my_half + r]  = 0u;
      sm.sVT[my_kt][lane][my_half + r]  = 0u;
      sm.sUKT[my_kt][lane][my_half + r] = 0u;
      sm.sUVT[my_kt][lane][my_half + r] = 0u;
    }
  }
  __syncthreads();

  float gk_acc[4][4] = {};
  float gv_acc[4][4] = {};
  float bias_acc[2][2] = {};

  for (int q_base = 0; q_base < L; q_base += 16) {
    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        const int tok = sm.sTok[qi];
        sm.sQ_T[lane][r] = e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]);
        sm.sG_T[lane][r] = e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]);
      } else {
        sm.sQ_T[lane][r] = 0u;
        sm.sG_T[lane][r] = 0u;
      }
    }
    __syncthreads();

    uint32_t fragQ[4][4], fragUQ[4][4], fragG[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragUQ[ks][0] = sm.sQ_T[d0 + t][group];     fragUQ[ks][1] = sm.sQ_T[d0 + t][group + 8];
      fragUQ[ks][2] = sm.sQ_T[d0 + 4 + t][group]; fragUQ[ks][3] = sm.sQ_T[d0 + 4 + t][group + 8];
      fragG[ks][0]  = sm.sG_T[d0 + t][group];     fragG[ks][1]  = sm.sG_T[d0 + t][group + 8];
      fragG[ks][2]  = sm.sG_T[d0 + 4 + t][group]; fragG[ks][3]  = sm.sG_T[d0 + 4 + t][group + 8];
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      sm.sQ_T[lane][r] = (qi < L)
          ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sm.sTok[qi]) * 768 + h * 32 + lane])
          : 0u;
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragQ[ks][0] = sm.sQ_T[d0 + t][group];     fragQ[ks][1] = sm.sQ_T[d0 + t][group + 8];
      fragQ[ks][2] = sm.sQ_T[d0 + 4 + t][group]; fragQ[ks][3] = sm.sQ_T[d0 + 4 + t][group + 8];
    }

    const int r0 = q_base + group;
    const int r1 = q_base + group + 8;
    const bool r0_ok = (r0 < L);
    const bool r1_ok = (r1 < L);
    float a_w[2][4] = {};
    float guv_w[2][4] = {};
    float p_w[2][4] = {};
    float dp_w[2][4] = {};
    float pa0 = 0.f, pa1 = 0.f, pdp0 = 0.f, pdp1 = 0.f;

    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int jl = my_half + nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int d0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(
              a_w[nt][0], a_w[nt][1], a_w[nt][2], a_w[nt][3],
              fragUQ[ks][0], fragUQ[ks][1], fragUQ[ks][2], fragUQ[ks][3],
              sm.sKT[my_kt][d0 + t][jl], sm.sKT[my_kt][d0 + 4 + t][jl]);
          e113_mma::mma_m16n8k8_tf32(
              a_w[nt][0], a_w[nt][1], a_w[nt][2], a_w[nt][3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3],
              sm.sUKT[my_kt][d0 + t][jl], sm.sUKT[my_kt][d0 + 4 + t][jl]);
          e113_mma::mma_m16n8k8_tf32(
              guv_w[nt][0], guv_w[nt][1], guv_w[nt][2], guv_w[nt][3],
              fragG[ks][0], fragG[ks][1], fragG[ks][2], fragG[ks][3],
              sm.sUVT[my_kt][d0 + t][jl], sm.sUVT[my_kt][d0 + 4 + t][jl]);
        }
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        a_w[nt][0] = (r0_ok && col0 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][0], kAttnDivisor), sm.sUB[col0]) : 0.0f;
        a_w[nt][1] = (r0_ok && col1 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][1], kAttnDivisor), sm.sUB[col1]) : 0.0f;
        a_w[nt][2] = (r1_ok && col0 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][2], kAttnDivisor), sm.sUB[col0]) : 0.0f;
        a_w[nt][3] = (r1_ok && col1 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][3], kAttnDivisor), sm.sUB[col1]) : 0.0f;

        p_w[nt][0]  = (r0_ok && col0 < L) ? P[p_head_base + static_cast<int64_t>(r0) * L + col0]  : 0.0f;
        p_w[nt][1]  = (r0_ok && col1 < L) ? P[p_head_base + static_cast<int64_t>(r0) * L + col1]  : 0.0f;
        p_w[nt][2]  = (r1_ok && col0 < L) ? P[p_head_base + static_cast<int64_t>(r1) * L + col0]  : 0.0f;
        p_w[nt][3]  = (r1_ok && col1 < L) ? P[p_head_base + static_cast<int64_t>(r1) * L + col1]  : 0.0f;

        dp_w[nt][0] = (r0_ok && col0 < L) ? dP[p_head_base + static_cast<int64_t>(r0) * L + col0] : 0.0f;
        dp_w[nt][1] = (r0_ok && col1 < L) ? dP[p_head_base + static_cast<int64_t>(r0) * L + col1] : 0.0f;
        dp_w[nt][2] = (r1_ok && col0 < L) ? dP[p_head_base + static_cast<int64_t>(r1) * L + col0] : 0.0f;
        dp_w[nt][3] = (r1_ok && col1 < L) ? dP[p_head_base + static_cast<int64_t>(r1) * L + col1] : 0.0f;

        pa0  = __fmaf_rn(p_w[nt][0], a_w[nt][0],  __fmaf_rn(p_w[nt][1], a_w[nt][1],  pa0));
        pa1  = __fmaf_rn(p_w[nt][2], a_w[nt][2],  __fmaf_rn(p_w[nt][3], a_w[nt][3],  pa1));
        pdp0 = __fmaf_rn(p_w[nt][0], dp_w[nt][0], __fmaf_rn(p_w[nt][1], dp_w[nt][1], pdp0));
        pdp1 = __fmaf_rn(p_w[nt][2], dp_w[nt][2], __fmaf_rn(p_w[nt][3], dp_w[nt][3], pdp1));
      }
    }
    pa0  = e113_mma::quad_reduce_sum(pa0);
    pa1  = e113_mma::quad_reduce_sum(pa1);
    pdp0 = e113_mma::quad_reduce_sum(pdp0);
    pdp1 = e113_mma::quad_reduce_sum(pdp1);
    if (t == 0) {
      sm.sPart2[warp][0][group]     = pa0;
      sm.sPart2[warp][0][group + 8] = pa1;
      sm.sPart2[warp][1][group]     = pdp0;
      sm.sPart2[warp][1][group + 8] = pdp1;
    }
    __syncthreads();

    float tot_pa0 = 0.f, tot_pa1 = 0.f, tot_pdp0 = 0.f, tot_pdp1 = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tot_pa0  = __fadd_rn(tot_pa0,  sm.sPart2[w][0][group]);
      tot_pa1  = __fadd_rn(tot_pa1,  sm.sPart2[w][0][group + 8]);
      tot_pdp0 = __fadd_rn(tot_pdp0, sm.sPart2[w][1][group]);
      tot_pdp1 = __fadd_rn(tot_pdp1, sm.sPart2[w][1][group + 8]);
    }

    float rv_w[2][4] = {};
    float pr0 = 0.f, pr1 = 0.f;
    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        const float ja0 = (r0_ok && col0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(a_w[nt][0], tot_pa0)) : 0.0f;
        const float ja1 = (r0_ok && col1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(a_w[nt][1], tot_pa0)) : 0.0f;
        const float ja2 = (r1_ok && col0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(a_w[nt][2], tot_pa1)) : 0.0f;
        const float ja3 = (r1_ok && col1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(a_w[nt][3], tot_pa1)) : 0.0f;

        rv_w[nt][0] = (r0_ok && col0 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][0], a_w[nt][0]), __fmul_rn(tot_pdp0, a_w[nt][0])), __fmul_rn(dp_w[nt][0], tot_pa0)), guv_w[nt][0]) : 0.0f;
        rv_w[nt][1] = (r0_ok && col1 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][1], a_w[nt][1]), __fmul_rn(tot_pdp0, a_w[nt][1])), __fmul_rn(dp_w[nt][1], tot_pa0)), guv_w[nt][1]) : 0.0f;
        rv_w[nt][2] = (r1_ok && col0 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][2], a_w[nt][2]), __fmul_rn(tot_pdp1, a_w[nt][2])), __fmul_rn(dp_w[nt][2], tot_pa1)), guv_w[nt][2]) : 0.0f;
        rv_w[nt][3] = (r1_ok && col1 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][3], a_w[nt][3]), __fmul_rn(tot_pdp1, a_w[nt][3])), __fmul_rn(dp_w[nt][3], tot_pa1)), guv_w[nt][3]) : 0.0f;

        pr0 = __fmaf_rn(p_w[nt][0], rv_w[nt][0], __fmaf_rn(p_w[nt][1], rv_w[nt][1], pr0));
        pr1 = __fmaf_rn(p_w[nt][2], rv_w[nt][2], __fmaf_rn(p_w[nt][3], rv_w[nt][3], pr1));

        sm.sM1[group][col0 + 0]     = e113_mma::to_tf32_bits(ja0);
        sm.sM1[group][col0 + 1]     = e113_mma::to_tf32_bits(ja1);
        sm.sM1[group + 8][col0 + 0] = e113_mma::to_tf32_bits(ja2);
        sm.sM1[group + 8][col0 + 1] = e113_mma::to_tf32_bits(ja3);

        sm.sM2[group][col0 + 0]     = e113_mma::to_tf32_bits(p_w[nt][0]);
        sm.sM2[group][col0 + 1]     = e113_mma::to_tf32_bits(p_w[nt][1]);
        sm.sM2[group + 8][col0 + 0] = e113_mma::to_tf32_bits(p_w[nt][2]);
        sm.sM2[group + 8][col0 + 1] = e113_mma::to_tf32_bits(p_w[nt][3]);
      }
      __syncwarp(e113_mma::kFullWarpMask);

      // Accumulate grad_V = tf32(JA_w)^T @ tf32(G)
      uint32_t fragJAT[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragJAT[ks][0] = sm.sM1[i0 + t][key_base + group];     fragJAT[ks][1] = sm.sM1[i0 + t][key_base + group + 8];
        fragJAT[ks][2] = sm.sM1[i0 + 4 + t][key_base + group]; fragJAT[ks][3] = sm.sM1[i0 + 4 + t][key_base + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gv_acc[nt][0], gv_acc[nt][1], gv_acc[nt][2], gv_acc[nt][3],
              fragJAT[ks][0], fragJAT[ks][1], fragJAT[ks][2], fragJAT[ks][3],
              sm.sG_T[d_col][i0 + t], sm.sG_T[d_col][i0 + 4 + t]);
        }
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        sm.sM1[group][col0 + 0] = 0u; sm.sM1[group][col0 + 1] = 0u;
        sm.sM1[group + 8][col0 + 0] = 0u; sm.sM1[group + 8][col0 + 1] = 0u;
        sm.sM2[group][col0 + 0] = 0u; sm.sM2[group][col0 + 1] = 0u;
        sm.sM2[group + 8][col0 + 0] = 0u; sm.sM2[group + 8][col0 + 1] = 0u;
      }
    }
    pr0 = e113_mma::quad_reduce_sum(pr0);
    pr1 = e113_mma::quad_reduce_sum(pr1);
    __syncthreads();
    if (t == 0) {
      sm.sPart2[warp][0][group]     = pr0;
      sm.sPart2[warp][0][group + 8] = pr1;
    }
    if (warp == 0) {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = ks * 8;
        sm.sG_T[d0 + t][group]         = fragUQ[ks][0];
        sm.sG_T[d0 + t][group + 8]     = fragUQ[ks][1];
        sm.sG_T[d0 + 4 + t][group]     = fragUQ[ks][2];
        sm.sG_T[d0 + 4 + t][group + 8] = fragUQ[ks][3];
      }
    }
    __syncthreads();

    float tot_pr0 = 0.f, tot_pr1 = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tot_pr0 = __fadd_rn(tot_pr0, sm.sPart2[w][0][group]);
      tot_pr1 = __fadd_rn(tot_pr1, sm.sPart2[w][0][group + 8]);
    }

    // Cooperative grad_G = tf32(JA) @ tf32(V) + tf32(P) @ tf32(UV)
    if constexpr (kTiles == 1) {
      float gg[2][4] = {};
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = warp * 2 + sub;
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gg[sub][0], gg[sub][1], gg[sub][2], gg[sub][3],
              sm.sM1[group][k0 + t], sm.sM1[group + 8][k0 + t], sm.sM1[group][k0 + 4 + t], sm.sM1[group + 8][k0 + 4 + t],
              sm.sVT[0][d_col][k0 + t], sm.sVT[0][d_col][k0 + 4 + t]);
          e113_mma::mma_m16n8k8_tf32(gg[sub][0], gg[sub][1], gg[sub][2], gg[sub][3],
              sm.sM2[group][k0 + t], sm.sM2[group + 8][k0 + t], sm.sM2[group][k0 + 4 + t], sm.sM2[group + 8][k0 + 4 + t],
              sm.sUVT[0][d_col][k0 + t], sm.sUVT[0][d_col][k0 + 4 + t]);
        }
      }
      __syncthreads();
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int d_out = (warp * 2 + sub) * 8 + t * 2;
        sm.sOut[0][group][d_out + 0] = gg[sub][0]; sm.sOut[0][group][d_out + 1] = gg[sub][1];
        sm.sOut[0][group + 8][d_out + 0] = gg[sub][2]; sm.sOut[0][group + 8][d_out + 1] = gg[sub][3];
      }
    } else if constexpr (kTiles == 2) {
      const int nt = warp;
      const int d_col = nt * 8 + group;
      float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.sM1[group][k0 + t], sm.sM1[group + 8][k0 + t], sm.sM1[group][k0 + 4 + t], sm.sM1[group + 8][k0 + 4 + t],
                sm.sVT[kt][d_col][kl + t], sm.sVT[kt][d_col][kl + 4 + t]);
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.sM2[group][k0 + t], sm.sM2[group + 8][k0 + t], sm.sM2[group][k0 + 4 + t], sm.sM2[group + 8][k0 + 4 + t],
                sm.sUVT[kt][d_col][kl + t], sm.sUVT[kt][d_col][kl + 4 + t]);
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[0][group][d_out + 0] = gg0; sm.sOut[0][group][d_out + 1] = gg1;
      sm.sOut[0][group + 8][d_out + 0] = gg2; sm.sOut[0][group + 8][d_out + 1] = gg3;
    } else {
      const int half_k = warp >> 2;
      const int nt = warp & 3;
      const int d_col = nt * 8 + group;
      float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
      #pragma unroll
      for (int sub_kt = 0; sub_kt < 2; ++sub_kt) {
        const int kt = half_k * 2 + sub_kt;
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.sM1[group][k0 + t], sm.sM1[group + 8][k0 + t], sm.sM1[group][k0 + 4 + t], sm.sM1[group + 8][k0 + 4 + t],
                sm.sVT[kt][d_col][kl + t], sm.sVT[kt][d_col][kl + 4 + t]);
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.sM2[group][k0 + t], sm.sM2[group + 8][k0 + t], sm.sM2[group][k0 + 4 + t], sm.sM2[group + 8][k0 + 4 + t],
                sm.sUVT[kt][d_col][kl + t], sm.sUVT[kt][d_col][kl + 4 + t]);
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[half_k][group][d_out + 0] = gg0; sm.sOut[half_k][group][d_out + 1] = gg1;
      sm.sOut[half_k][group + 8][d_out + 0] = gg2; sm.sOut[half_k][group + 8][d_out + 1] = gg3;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        float v = sm.sOut[0][r][lane];
        if constexpr (kTiles == 4) {
          if (L > 64) v = __fadd_rn(v, sm.sOut[1][r][lane]);
        }
        grad_grad_out[(static_cast<int64_t>(sm.sTok[qi]) * 8 + h) * 32 + lane] = v;
      }
    }
    __syncthreads();

    // Form ZS_w -> sM1, dS_w -> sM2, accumulate grad_K = ZS_w^T @ Q + dS_w^T @ UQ!
    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        const float zv0 = (r0_ok && col0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(rv_w[nt][0], tot_pr0)) : 0.0f;
        const float zv1 = (r0_ok && col1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(rv_w[nt][1], tot_pr0)) : 0.0f;
        const float zv2 = (r1_ok && col0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(rv_w[nt][2], tot_pr1)) : 0.0f;
        const float zv3 = (r1_ok && col1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(rv_w[nt][3], tot_pr1)) : 0.0f;

        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(zv0, zv2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(zv1, zv3));

        const float ds0 = (r0_ok && col0 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r0) * L + col0], kAttnDivisor) : 0.0f;
        const float ds1 = (r0_ok && col1 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r0) * L + col1], kAttnDivisor) : 0.0f;
        const float ds2 = (r1_ok && col0 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r1) * L + col0], kAttnDivisor) : 0.0f;
        const float ds3 = (r1_ok && col1 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r1) * L + col1], kAttnDivisor) : 0.0f;

        sm.sM1[group][col0 + 0]     = e113_mma::to_tf32_bits(__fdiv_rn(zv0, kAttnDivisor));
        sm.sM1[group][col0 + 1]     = e113_mma::to_tf32_bits(__fdiv_rn(zv1, kAttnDivisor));
        sm.sM1[group + 8][col0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(zv2, kAttnDivisor));
        sm.sM1[group + 8][col0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(zv3, kAttnDivisor));

        sm.sM2[group][col0 + 0]     = e113_mma::to_tf32_bits(ds0);
        sm.sM2[group][col0 + 1]     = e113_mma::to_tf32_bits(ds1);
        sm.sM2[group + 8][col0 + 0] = e113_mma::to_tf32_bits(ds2);
        sm.sM2[group + 8][col0 + 1] = e113_mma::to_tf32_bits(ds3);
      }
      __syncwarp(e113_mma::kFullWarpMask);

      uint32_t fragZST[2][4], fragDST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragZST[ks][0] = sm.sM1[i0 + t][key_base + group];     fragZST[ks][1] = sm.sM1[i0 + t][key_base + group + 8];
        fragZST[ks][2] = sm.sM1[i0 + 4 + t][key_base + group]; fragZST[ks][3] = sm.sM1[i0 + 4 + t][key_base + group + 8];
        fragDST[ks][0] = sm.sM2[i0 + t][key_base + group];     fragDST[ks][1] = sm.sM2[i0 + t][key_base + group + 8];
        fragDST[ks][2] = sm.sM2[i0 + 4 + t][key_base + group]; fragDST[ks][3] = sm.sM2[i0 + 4 + t][key_base + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragZST[ks][0], fragZST[ks][1], fragZST[ks][2], fragZST[ks][3],
              sm.sQ_T[d_col][i0 + t], sm.sQ_T[d_col][i0 + 4 + t]);
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragDST[ks][0], fragDST[ks][1], fragDST[ks][2], fragDST[ks][3],
              sm.sG_T[d_col][i0 + t], sm.sG_T[d_col][i0 + 4 + t]);
        }
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        sm.sM1[group][col0 + 0] = 0u; sm.sM1[group][col0 + 1] = 0u;
        sm.sM1[group + 8][col0 + 0] = 0u; sm.sM1[group + 8][col0 + 1] = 0u;
        sm.sM2[group][col0 + 0] = 0u; sm.sM2[group][col0 + 1] = 0u;
        sm.sM2[group + 8][col0 + 0] = 0u; sm.sM2[group + 8][col0 + 1] = 0u;
      }
    }
    __syncthreads();

    // Cooperative grad_Q = tf32(ZS) @ tf32(K) + tf32(dS) @ tf32(UK)
    if constexpr (kTiles == 1) {
      float gq[2][4] = {};
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = warp * 2 + sub;
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gq[sub][0], gq[sub][1], gq[sub][2], gq[sub][3],
              sm.sM1[group][k0 + t], sm.sM1[group + 8][k0 + t], sm.sM1[group][k0 + 4 + t], sm.sM1[group + 8][k0 + 4 + t],
              sm.sKT[0][d_col][k0 + t], sm.sKT[0][d_col][k0 + 4 + t]);
          e113_mma::mma_m16n8k8_tf32(gq[sub][0], gq[sub][1], gq[sub][2], gq[sub][3],
              sm.sM2[group][k0 + t], sm.sM2[group + 8][k0 + t], sm.sM2[group][k0 + 4 + t], sm.sM2[group + 8][k0 + 4 + t],
              sm.sUKT[0][d_col][k0 + t], sm.sUKT[0][d_col][k0 + 4 + t]);
        }
      }
      __syncthreads();
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int d_out = (warp * 2 + sub) * 8 + t * 2;
        sm.sOut[0][group][d_out + 0] = gq[sub][0]; sm.sOut[0][group][d_out + 1] = gq[sub][1];
        sm.sOut[0][group + 8][d_out + 0] = gq[sub][2]; sm.sOut[0][group + 8][d_out + 1] = gq[sub][3];
      }
    } else if constexpr (kTiles == 2) {
      const int nt = warp;
      const int d_col = nt * 8 + group;
      float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.sM1[group][k0 + t], sm.sM1[group + 8][k0 + t], sm.sM1[group][k0 + 4 + t], sm.sM1[group + 8][k0 + 4 + t],
                sm.sKT[kt][d_col][kl + t], sm.sKT[kt][d_col][kl + 4 + t]);
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.sM2[group][k0 + t], sm.sM2[group + 8][k0 + t], sm.sM2[group][k0 + 4 + t], sm.sM2[group + 8][k0 + 4 + t],
                sm.sUKT[kt][d_col][kl + t], sm.sUKT[kt][d_col][kl + 4 + t]);
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[0][group][d_out + 0] = gq0; sm.sOut[0][group][d_out + 1] = gq1;
      sm.sOut[0][group + 8][d_out + 0] = gq2; sm.sOut[0][group + 8][d_out + 1] = gq3;
    } else {
      const int half_k = warp >> 2;
      const int nt = warp & 3;
      const int d_col = nt * 8 + group;
      float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
      #pragma unroll
      for (int sub_kt = 0; sub_kt < 2; ++sub_kt) {
        const int kt = half_k * 2 + sub_kt;
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.sM1[group][k0 + t], sm.sM1[group + 8][k0 + t], sm.sM1[group][k0 + 4 + t], sm.sM1[group + 8][k0 + 4 + t],
                sm.sKT[kt][d_col][kl + t], sm.sKT[kt][d_col][kl + 4 + t]);
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.sM2[group][k0 + t], sm.sM2[group + 8][k0 + t], sm.sM2[group][k0 + 4 + t], sm.sM2[group + 8][k0 + 4 + t],
                sm.sUKT[kt][d_col][kl + t], sm.sUKT[kt][d_col][kl + 4 + t]);
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[half_k][group][d_out + 0] = gq0; sm.sOut[half_k][group][d_out + 1] = gq1;
      sm.sOut[half_k][group + 8][d_out + 0] = gq2; sm.sOut[half_k][group + 8][d_out + 1] = gq3;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        float v = sm.sOut[0][r][lane];
        if constexpr (kTiles == 4) {
          if (L > 64) v = __fadd_rn(v, sm.sOut[1][r][lane]);
        }
        grad_qkv[static_cast<int64_t>(sm.sTok[qi]) * 768 + h * 32 + lane] = v;
      }
    }
    if (q_base + 16 < L) {
      __syncthreads();
    }
  }
  __syncthreads();

  if (key_base < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (col0 >= 1 && col0 < L) grad_bias8[static_cast<int64_t>(sm.sEdge[col0]) * 8 + h] = b0;
        if (col1 >= 1 && col1 < L) grad_bias8[static_cast<int64_t>(sm.sEdge[col1]) * 8 + h] = b1;
      }
    }

    float (*sKVOut)[33] = reinterpret_cast<float (*)[33]>(sm.sKT);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sKVOut[key_base + group][d0 + 0] = gk_acc[nt][0]; sKVOut[key_base + group][d0 + 1] = gk_acc[nt][1];
      sKVOut[key_base + group + 8][d0 + 0] = gk_acc[nt][2]; sKVOut[key_base + group + 8][d0 + 1] = gk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      if (kj < L) {
        grad_qkv[static_cast<int64_t>(sm.sTok[kj]) * 768 + 256 + h * 32 + lane] = sKVOut[kj][lane];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sKVOut[key_base + group][d0 + 0] = gv_acc[nt][0]; sKVOut[key_base + group][d0 + 1] = gv_acc[nt][1];
      sKVOut[key_base + group + 8][d0 + 0] = gv_acc[nt][2]; sKVOut[key_base + group + 8][d0 + 1] = gv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      if (kj < L) {
        grad_qkv[static_cast<int64_t>(sm.sTok[kj]) * 768 + 512 + h * 32 + lane] = sKVOut[kj][lane];
      }
    }
  }
}

template <int kTiles>
__global__ void __launch_bounds__(64 * kTiles, (kTiles == 1 ? 3 : 2))
c_attn_b2_tf32_keyowner_static_kernel(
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
  __shared__ CB2KeyOwnerSmem<kTiles> sm;
  c_attn_b2_tf32_keyowner_body<kTiles>(
      sm, qkv, grad_out, P, dP, dL, u_qkv, u_log_cutoff, has_u_bias,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv, grad_grad_out, grad_bias8, n_nodes, start_ord);
}

template <int kTiles>
__global__ void __launch_bounds__(64 * kTiles, (kTiles == 1 ? 3 : 1))
c_attn_b2_tf32_keyowner_dyn_kernel(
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
  extern __shared__ char dyn_bytes[];
  auto& sm = *reinterpret_cast<CB2KeyOwnerSmem<kTiles>*>(dyn_bytes);
  c_attn_b2_tf32_keyowner_body<kTiles>(
      sm, qkv, grad_out, P, dP, dL, u_qkv, u_log_cutoff, has_u_bias,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv, grad_grad_out, grad_bias8, n_nodes, start_ord);
}

inline void ensure_b2_tf32_dyn_smem(int dev) {
  static bool configured[16] = {};
  if (dev >= 0 && dev < 16 && !configured[dev]) {
    cudaFuncSetAttribute(
        c_attn_b2_tf32_keyowner_dyn_kernel<4>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(CB2KeyOwnerSmem<4>)));
    configured[dev] = true;
  }
}

// Streaming B2 Stage 1 & Stage 2 for L > 128
__global__ void __launch_bounds__(128, 3) c_attn_b2_tf32_stream_stage1_kernel(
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
  __shared__ uint32_t sA[32][33];
  __shared__ uint32_t sB[32][33];
  __shared__ uint32_t sStage[4][16][33];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];
  __shared__ float sUB[32];

  const int q_cta_base = blockIdx.x * 64;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_cta_base >= L) return;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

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
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  uint32_t fragQ[4][4] = {}, fragUQ[4][4] = {}, fragG[4][4] = {};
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
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragUQ);
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tok = (q_base + r < L) ? sQTok[q_local_base + r] : -1;
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragG);
  }

  // Pass A: compute A -> JA_buf, GUV -> Zv_buf, and dot_pa, dot_pdp
  float dot_pa0 = 0.f, dot_pa1 = 0.f, dot_pdp0 = 0.f, dot_pdp1 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sUB[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sTok[tid] = n_nodes + e; sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f; }
      } else { sTok[tid] = -1; sUB[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      sA[j][lane] = (tk >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tk) * 768 + 256 + h * 32 + lane]) : 0u;
      sB[j][lane] = (tk >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tk) * 768 + 256 + h * 32 + lane]) : 0u;
    }
    __syncthreads();
    float a_acc[4][4] = {};
    if (q_base < L) {
      e113_mma::warp_mma_16x32_k32_acc(fragUQ, sA, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sB, 0, group, t, a_acc);
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      sA[j][lane] = (tk >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tk) * 768 + 512 + h * 32 + lane]) : 0u;
    }
    __syncthreads();
    if (q_base < L) {
      float guv_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragG, sA, 0, group, t, guv_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        if (r0_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col0;
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][0], kAttnDivisor), sUB[jl + 0]);
          const float pv = P[idx], dpv = dP[idx];
          JA_buf[idx] = av; Zv_buf[idx] = guv_acc[nt][0];
          dot_pa0 = __fmaf_rn(pv, av, dot_pa0); dot_pdp0 = __fmaf_rn(pv, dpv, dot_pdp0);
        }
        if (r0_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col1;
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][1], kAttnDivisor), sUB[jl + 1]);
          const float pv = P[idx], dpv = dP[idx];
          JA_buf[idx] = av; Zv_buf[idx] = guv_acc[nt][1];
          dot_pa0 = __fmaf_rn(pv, av, dot_pa0); dot_pdp0 = __fmaf_rn(pv, dpv, dot_pdp0);
        }
        if (r1_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col0;
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][2], kAttnDivisor), sUB[jl + 0]);
          const float pv = P[idx], dpv = dP[idx];
          JA_buf[idx] = av; Zv_buf[idx] = guv_acc[nt][2];
          dot_pa1 = __fmaf_rn(pv, av, dot_pa1); dot_pdp1 = __fmaf_rn(pv, dpv, dot_pdp1);
        }
        if (r1_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col1;
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][3], kAttnDivisor), sUB[jl + 1]);
          const float pv = P[idx], dpv = dP[idx];
          JA_buf[idx] = av; Zv_buf[idx] = guv_acc[nt][3];
          dot_pa1 = __fmaf_rn(pv, av, dot_pa1); dot_pdp1 = __fmaf_rn(pv, dpv, dot_pdp1);
        }
      }
    }
    __syncthreads();
  }
  dot_pa0  = e113_mma::quad_reduce_sum(dot_pa0);
  dot_pa1  = e113_mma::quad_reduce_sum(dot_pa1);
  dot_pdp0 = e113_mma::quad_reduce_sum(dot_pdp0);
  dot_pdp1 = e113_mma::quad_reduce_sum(dot_pdp1);

  // Pass B: form JA -> JA_buf, R -> Zv_buf, accumulate grad_G = JA @ V + P @ UV, and dot_pr
  float dot_pr0 = 0.f, dot_pr1 = 0.f;
  float gg_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      sA[lane][j] = (tk >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tk) * 768 + 512 + h * 32 + lane]) : 0u;
      sB[lane][j] = (tk >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tk) * 768 + 512 + h * 32 + lane]) : 0u;
    }
    __syncthreads();
    if (q_base < L) {
      uint32_t fragJA[4][4], fragP[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        float ja0 = 0.f, ja1 = 0.f, ja2 = 0.f, ja3 = 0.f;
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        if (r0_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col0;
          p0 = P[idx]; const float dpv = dP[idx], av = JA_buf[idx], guv = Zv_buf[idx];
          ja0 = __fmul_rn(p0, __fsub_rn(av, dot_pa0));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp0, av)), __fmul_rn(dpv, dot_pa0)), guv);
          JA_buf[idx] = ja0; Zv_buf[idx] = rv; dot_pr0 = __fmaf_rn(p0, rv, dot_pr0);
        }
        if (r0_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col1;
          p1 = P[idx]; const float dpv = dP[idx], av = JA_buf[idx], guv = Zv_buf[idx];
          ja1 = __fmul_rn(p1, __fsub_rn(av, dot_pa0));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp0, av)), __fmul_rn(dpv, dot_pa0)), guv);
          JA_buf[idx] = ja1; Zv_buf[idx] = rv; dot_pr0 = __fmaf_rn(p1, rv, dot_pr0);
        }
        if (r1_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col0;
          p2 = P[idx]; const float dpv = dP[idx], av = JA_buf[idx], guv = Zv_buf[idx];
          ja2 = __fmul_rn(p2, __fsub_rn(av, dot_pa1));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp1, av)), __fmul_rn(dpv, dot_pa1)), guv);
          JA_buf[idx] = ja2; Zv_buf[idx] = rv; dot_pr1 = __fmaf_rn(p2, rv, dot_pr1);
        }
        if (r1_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col1;
          p3 = P[idx]; const float dpv = dP[idx], av = JA_buf[idx], guv = Zv_buf[idx];
          ja3 = __fmul_rn(p3, __fsub_rn(av, dot_pa1));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp1, av)), __fmul_rn(dpv, dot_pa1)), guv);
          JA_buf[idx] = ja3; Zv_buf[idx] = rv; dot_pr1 = __fmaf_rn(p3, rv, dot_pr1);
        }
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(ja0), e113_mma::to_tf32_bits(ja1), e113_mma::to_tf32_bits(ja2), e113_mma::to_tf32_bits(ja3), group, t, fragJA[nt]);
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1), e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3), group, t, fragP[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragJA, sA, 0, group, t, gg_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragP, sB, 0, group, t, gg_acc);
    }
    __syncthreads();
  }
  dot_pr0 = e113_mma::quad_reduce_sum(dot_pr0);
  dot_pr1 = e113_mma::quad_reduce_sum(dot_pr1);

  // Pass C: form Zv -> Zv_buf and accumulate grad_Q = ZS @ K + dS @ UK
  float gq_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      sA[lane][j] = (tk >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tk) * 768 + 256 + h * 32 + lane]) : 0u;
      sB[lane][j] = (tk >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tk) * 768 + 256 + h * 32 + lane]) : 0u;
    }
    __syncthreads();
    if (q_base < L) {
      uint32_t fragZS[4][4], fragDS[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        float zs0 = 0.f, zs1 = 0.f, zs2 = 0.f, zs3 = 0.f;
        float ds0 = 0.f, ds1 = 0.f, ds2 = 0.f, ds3 = 0.f;
        if (r0_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col0;
          const float zv = __fmul_rn(P[idx], __fsub_rn(Zv_buf[idx], dot_pr0));
          Zv_buf[idx] = zv; zs0 = __fdiv_rn(zv, kAttnDivisor); ds0 = __fdiv_rn(dL[idx], kAttnDivisor);
        }
        if (r0_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r0) * L + col1;
          const float zv = __fmul_rn(P[idx], __fsub_rn(Zv_buf[idx], dot_pr0));
          Zv_buf[idx] = zv; zs1 = __fdiv_rn(zv, kAttnDivisor); ds1 = __fdiv_rn(dL[idx], kAttnDivisor);
        }
        if (r1_ok && col0 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col0;
          const float zv = __fmul_rn(P[idx], __fsub_rn(Zv_buf[idx], dot_pr1));
          Zv_buf[idx] = zv; zs2 = __fdiv_rn(zv, kAttnDivisor); ds2 = __fdiv_rn(dL[idx], kAttnDivisor);
        }
        if (r1_ok && col1 < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(r1) * L + col1;
          const float zv = __fmul_rn(P[idx], __fsub_rn(Zv_buf[idx], dot_pr1));
          Zv_buf[idx] = zv; zs3 = __fdiv_rn(zv, kAttnDivisor); ds3 = __fdiv_rn(dL[idx], kAttnDivisor);
        }
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(zs0), e113_mma::to_tf32_bits(zs1), e113_mma::to_tf32_bits(zs2), e113_mma::to_tf32_bits(zs3), group, t, fragZS[nt]);
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(ds0), e113_mma::to_tf32_bits(ds1), e113_mma::to_tf32_bits(ds2), e113_mma::to_tf32_bits(ds3), group, t, fragDS[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragZS, sA, 0, group, t, gq_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragDS, sB, 0, group, t, gq_acc);
    }
    __syncthreads();
  }

  if (q_base < L) {
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = gg_acc[nt][0]; sOut[group][d0 + 1] = gg_acc[nt][1];
      sOut[group + 8][d0 + 0] = gg_acc[nt][2]; sOut[group + 8][d0 + 1] = gg_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        grad_grad_out[(static_cast<int64_t>(sQTok[q_local_base + r]) * 8 + h) * 32 + lane] = sOut[r][lane];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = gq_acc[nt][0]; sOut[group][d0 + 1] = gq_acc[nt][1];
      sOut[group + 8][d0 + 0] = gq_acc[nt][2]; sOut[group + 8][d0 + 1] = gq_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        grad_qkv[static_cast<int64_t>(sQTok[q_local_base + r]) * 768 + h * 32 + lane] = sOut[r][lane];
      }
    }
  }
}

__global__ void __launch_bounds__(64, 5) c_attn_b2_tf32_stream_stage2_kernel(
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
  __shared__ uint32_t sM1[16][33];
  __shared__ uint32_t sM2[16][33];
  __shared__ uint32_t sQ_T[32][17];
  __shared__ uint32_t sUQ_T[32][17];
  __shared__ uint32_t sG_T[32][17];
  __shared__ float sOut[2][16][33];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[16];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..1
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_local = warp * 16;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float gk_acc[4][4] = {};
  float gv_acc[4][4] = {};
  float bias_acc[2][2] = {};

  for (int q_base = 0; q_base < L; q_base += 16) {
    if (tid < 16) {
      const int qi = q_base + tid;
      sQTok[tid] = (qi < L) ? ((qi == 0) ? c : (n_nodes + csr_edges[row_start + qi - 1])) : -1;
    }
    __syncthreads();
    for (int r = warp; r < 16; r += 2) {
      const int tok = sQTok[r];
      sQ_T[lane][r]  = (tok >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
      sUQ_T[lane][r] = (tok >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
      sG_T[lane][r]  = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncthreads();

    if (j_base + key_local < L) {
      const int r0 = q_base + group;
      const int r1 = q_base + group + 8;
      const bool r0_ok = (r0 < L);
      const bool r1_ok = (r1 < L);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        const float ja0 = (r0_ok && j_base + kl0 < L) ? JA_buf[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl0] : 0.0f;
        const float ja1 = (r0_ok && j_base + kl1 < L) ? JA_buf[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl1] : 0.0f;
        const float ja2 = (r1_ok && j_base + kl0 < L) ? JA_buf[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl0] : 0.0f;
        const float ja3 = (r1_ok && j_base + kl1 < L) ? JA_buf[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl1] : 0.0f;
        sM1[group][kl0 + 0] = e113_mma::to_tf32_bits(ja0); sM1[group][kl0 + 1] = e113_mma::to_tf32_bits(ja1);
        sM1[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(ja2); sM1[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(ja3);

        const float zv0 = (r0_ok && j_base + kl0 < L) ? Zv_buf[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl0] : 0.0f;
        const float zv1 = (r0_ok && j_base + kl1 < L) ? Zv_buf[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl1] : 0.0f;
        const float zv2 = (r1_ok && j_base + kl0 < L) ? Zv_buf[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl0] : 0.0f;
        const float zv3 = (r1_ok && j_base + kl1 < L) ? Zv_buf[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl1] : 0.0f;
        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(zv0, zv2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(zv1, zv3));
        sM2[group][kl0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(zv0, kAttnDivisor));
        sM2[group][kl0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(zv1, kAttnDivisor));
        sM2[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(zv2, kAttnDivisor));
        sM2[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(zv3, kAttnDivisor));
      }
      __syncwarp(e113_mma::kFullWarpMask);
      uint32_t fragJAT[2][4], fragZST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragJAT[ks][0] = sM1[i0 + t][key_local + group];     fragJAT[ks][1] = sM1[i0 + t][key_local + group + 8];
        fragJAT[ks][2] = sM1[i0 + 4 + t][key_local + group]; fragJAT[ks][3] = sM1[i0 + 4 + t][key_local + group + 8];
        fragZST[ks][0] = sM2[i0 + t][key_local + group];     fragZST[ks][1] = sM2[i0 + t][key_local + group + 8];
        fragZST[ks][2] = sM2[i0 + 4 + t][key_local + group]; fragZST[ks][3] = sM2[i0 + 4 + t][key_local + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gv_acc[nt][0], gv_acc[nt][1], gv_acc[nt][2], gv_acc[nt][3],
              fragJAT[ks][0], fragJAT[ks][1], fragJAT[ks][2], fragJAT[ks][3], sG_T[d_col][i0 + t], sG_T[d_col][i0 + 4 + t]);
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragZST[ks][0], fragZST[ks][1], fragZST[ks][2], fragZST[ks][3], sQ_T[d_col][i0 + t], sQ_T[d_col][i0 + 4 + t]);
        }
      }
      __syncwarp(e113_mma::kFullWarpMask);

      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        const float ds0 = (r0_ok && j_base + kl0 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl0], kAttnDivisor) : 0.0f;
        const float ds1 = (r0_ok && j_base + kl1 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r0) * L + j_base + kl1], kAttnDivisor) : 0.0f;
        const float ds2 = (r1_ok && j_base + kl0 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl0], kAttnDivisor) : 0.0f;
        const float ds3 = (r1_ok && j_base + kl1 < L) ? __fdiv_rn(dL[p_head_base + static_cast<int64_t>(r1) * L + j_base + kl1], kAttnDivisor) : 0.0f;
        sM1[group][kl0 + 0] = e113_mma::to_tf32_bits(ds0); sM1[group][kl0 + 1] = e113_mma::to_tf32_bits(ds1);
        sM1[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(ds2); sM1[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(ds3);
      }
      __syncwarp(e113_mma::kFullWarpMask);
      uint32_t fragDST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragDST[ks][0] = sM1[i0 + t][key_local + group];     fragDST[ks][1] = sM1[i0 + t][key_local + group + 8];
        fragDST[ks][2] = sM1[i0 + 4 + t][key_local + group]; fragDST[ks][3] = sM1[i0 + 4 + t][key_local + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragDST[ks][0], fragDST[ks][1], fragDST[ks][2], fragDST[ks][3], sUQ_T[d_col][i0 + t], sUQ_T[d_col][i0 + 4 + t]);
        }
      }
    }
    __syncthreads();
  }

  if (j_base + key_local < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        if (j_base + kl0 >= 1 && j_base + kl0 < L) grad_bias8[static_cast<int64_t>(sKEdge[kl0]) * 8 + h] = b0;
        if (j_base + kl1 >= 1 && j_base + kl1 < L) grad_bias8[static_cast<int64_t>(sKEdge[kl1]) * 8 + h] = b1;
      }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[warp][group][d0 + 0] = gk_acc[nt][0]; sOut[warp][group][d0 + 1] = gk_acc[nt][1];
      sOut[warp][group + 8][d0 + 0] = gk_acc[nt][2]; sOut[warp][group + 8][d0 + 1] = gk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        grad_qkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 256 + h * 32 + lane] = sOut[warp][r][lane];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[warp][group][d0 + 0] = gv_acc[nt][0]; sOut[warp][group][d0 + 1] = gv_acc[nt][1];
      sOut[warp][group + 8][d0 + 0] = gv_acc[nt][2]; sOut[warp][group + 8][d0 + 1] = gv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        grad_qkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 512 + h * 32 + lane] = sOut[warp][r][lane];
      }
    }
  }
}

// =============================================================================
// 4. Terminal 1Q C Attention F + B1 + B2 (Exact TF32 Operand Rounding)
// =============================================================================
__global__ void __launch_bounds__(128) c_attn_1q_fwd_tf32_kernel(
    const float* __restrict__ q_nodes,
    const float* __restrict__ kv_all,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out_nodes,
    float* __restrict__ P_1q,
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
    if (j < 256) sc = sScore[wy][j];
    else {
      const int e = csr_edges[row_start + j - 1];
      const int t_j = n_nodes + e;
      const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
      sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), log_cutoff[e]);
    }
    rsum = __fadd_rn(rsum, expf(__fsub_rn(sc, rmax)));
  }

  float o_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float sc;
    if (j == 0) sc = sScore[wy][0];
    else {
      const int e = csr_edges[row_start + j - 1];
      t_j = n_nodes + e;
      if (j < 256) sc = sScore[wy][j];
      else {
        const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
        sc = __fadd_rn(__fdiv_rn(warp_sum32(__fmul_rn(q_d, k_d)), kAttnDivisor), log_cutoff[e]);
      }
    }
    const float pv = __fdiv_rn(expf(__fsub_rn(sc, rmax)), rsum);
    if (lane == 0) P_1q[static_cast<int64_t>(t_j) * 8 + h] = pv;
    const float v_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
    o_d = __fmaf_rn(tf32_round_f32(pv), v_d, o_d);
  }
  out_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = o_d;
}

template <bool kSaveB2>
__global__ void __launch_bounds__(128) c_attn_1q_b1_tf32_kernel(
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
  const float q_d = tf32_round_f32(q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);
  const float do_d = tf32_round_f32(grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);

  float rdot = 0.0f;
  for (int j = 0; j < L; ++j) {
    const int t_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv = P_1q[th];
    const float v_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
    const float dp = warp_sum32(__fmul_rn(do_d, v_d));
    if (lane == 0) {
      if constexpr (kSaveB2) dP_1q[th] = dp;
      else dL_1q[th] = dp;
    }
    rdot = __fmaf_rn(pv, dp, rdot);
  }
  __syncwarp(e113_mma::kFullWarpMask);

  float dq_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int e = -1;
    int t_j = c;
    if (j > 0) { e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; }
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv = P_1q[th];
    const float dp = kSaveB2 ? dP_1q[th] : dL_1q[th];
    const float dl = __fmul_rn(pv, __fsub_rn(dp, rdot));
    const float ds = tf32_round_f32(__fdiv_rn(dl, kAttnDivisor));
    if (lane == 0) {
      if constexpr (kSaveB2) dL_1q[th] = dl;
      if (e >= 0) d_bias8[static_cast<int64_t>(e) * 8 + h] = dl;
    }
    const float k_d = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    dq_d = __fmaf_rn(ds, k_d, dq_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane] = __fmul_rn(ds, q_d);
    dkv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane] = __fmul_rn(tf32_round_f32(pv), do_d);
  }
  dq_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = dq_d;
}

__global__ void __launch_bounds__(128) c_attn_1q_b2_tf32_kernel(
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

  const float q_d  = tf32_round_f32(q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);
  const float uq_d = tf32_round_f32(uq_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);
  const float g_d  = tf32_round_f32(grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane]);

  float dot_pa = 0.0f, dot_pdp = 0.0f;
  for (int j = 0; j < L; ++j) {
    int t_j = c;
    float ub = 0.0f;
    if (j > 0) { const int e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; ub = has_u_bias ? u_log_cutoff[e] : 0.0f; }
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float k_d  = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    const float uk_d = tf32_round_f32(ukv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    const float uv_d = tf32_round_f32(ukv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
    const float a_raw = warp_sum32(__fmaf_rn(uq_d, k_d, __fmul_rn(q_d, uk_d)));
    const float av = __fadd_rn(__fdiv_rn(a_raw, kAttnDivisor), ub);
    const float guv = warp_sum32(__fmul_rn(g_d, uv_d));
    const float pv = P_1q[th];
    const float dpv = dP_1q[th];
    if (lane == 0) { tmp_A[th] = av; tmp_R[th] = guv; }
    dot_pa  = __fmaf_rn(pv, av, dot_pa);
    dot_pdp = __fmaf_rn(pv, dpv, dot_pdp);
  }
  __syncwarp(e113_mma::kFullWarpMask);

  float dot_pr = 0.0f;
  for (int j = 0; j < L; ++j) {
    const int t_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv = P_1q[th], dpv = dP_1q[th], av = tmp_A[th], guv = tmp_R[th];
    const float ja = __fmul_rn(pv, __fsub_rn(av, dot_pa));
    const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp, av)), __fmul_rn(dpv, dot_pa)), guv);
    if (lane == 0) { tmp_A[th] = ja; tmp_R[th] = rv; }
    dot_pr = __fmaf_rn(pv, rv, dot_pr);
  }
  __syncwarp(e113_mma::kFullWarpMask);

  float gg_d = 0.0f, gq_d = 0.0f;
  for (int j = 0; j < L; ++j) {
    int e = -1;
    int t_j = c;
    if (j > 0) { e = csr_edges[row_start + j - 1]; t_j = n_nodes + e; }
    const int64_t th = static_cast<int64_t>(t_j) * 8 + h;
    const float pv = P_1q[th], ja = tmp_A[th], rv = tmp_R[th];
    const float zv = __fmul_rn(pv, __fsub_rn(rv, dot_pr));
    if (lane == 0 && e >= 0) grad_bias8[static_cast<int64_t>(e) * 8 + h] = zv;

    const float ja_tf = tf32_round_f32(ja);
    const float p_tf  = tf32_round_f32(pv);
    const float zs_tf = tf32_round_f32(__fdiv_rn(zv, kAttnDivisor));
    const float ds_tf = tf32_round_f32(__fdiv_rn(dL_1q[th], kAttnDivisor));

    const float k_d  = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    const float v_d  = tf32_round_f32(kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);
    const float uk_d = tf32_round_f32(ukv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane]);
    const float uv_d = tf32_round_f32(ukv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane]);

    gg_d = __fmaf_rn(ja_tf, v_d, __fmaf_rn(p_tf, uv_d, gg_d));
    gq_d = __fmaf_rn(zs_tf, k_d, __fmaf_rn(ds_tf, uk_d, gq_d));

    grad_kv_all[static_cast<int64_t>(t_j) * 512 + h * 32 + lane] = __fmaf_rn(zs_tf, q_d, __fmul_rn(ds_tf, uq_d));
    grad_kv_all[static_cast<int64_t>(t_j) * 512 + 256 + h * 32 + lane] = __fmul_rn(ja_tf, g_d);
  }
  grad_grad_out[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = gg_d;
  grad_q_nodes[(static_cast<int64_t>(c) * 8 + h) * 32 + lane] = gq_d;
}

// =============================================================================
// 5. Megakernel #2 Pure-TF32 Zero-Quadratic-HBM CSR C Attention (F + B1 + B2)
//    Saves ONLY stats [N+E, 8, 2] (float2(m, l)); 0 P/dP/dL/JA/Zv global buffers!
//    Optionally fuses db_qkv [768] accumulation directly in registers + L2 atomic!
// =============================================================================
__global__ void __launch_bounds__(128, 5) c_attn_fwd_tf32_w32_warp_stats_kernel(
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

  for (int j = 0; j < L; ++j) {
    sBuf[wy][lane][j] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[wy][j]) * 768 + 512 + h * 32 + lane]);
  }
  for (int j = L; j < 32; ++j) {
    sBuf[wy][lane][j] = 0u;
  }
  __syncwarp(e113_mma::kFullWarpMask);

  const bool r0_ok = (group < L);
  const bool r1_ok = (group + 8 < L);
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
  m0 = r0_ok ? m0_red : 0.0f;
  m1 = r1_ok ? m1_red : 0.0f;
  float l0 = 0.0f, l1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = nt * 8 + t * 2;
    const int col1 = col0 + 1;
    s0[nt][0] = (r0_ok && col0 < L) ? expf(__fsub_rn(s0[nt][0], m0)) : 0.0f;
    s0[nt][1] = (r0_ok && col1 < L) ? expf(__fsub_rn(s0[nt][1], m0)) : 0.0f;
    s0[nt][2] = (r1_ok && col0 < L) ? expf(__fsub_rn(s0[nt][2], m1)) : 0.0f;
    s0[nt][3] = (r1_ok && col1 < L) ? expf(__fsub_rn(s0[nt][3], m1)) : 0.0f;
    l0 = __fadd_rn(l0, __fadd_rn(s0[nt][0], s0[nt][1]));
    l1 = __fadd_rn(l1, __fadd_rn(s0[nt][2], s0[nt][3]));
  }
  l0 = e113_mma::quad_reduce_sum(l0);
  l1 = e113_mma::quad_reduce_sum(l1);
  if (t == 0) {
    if (r0_ok) stats[static_cast<int64_t>(sTok[wy][group]) * 8 + h] = make_float2(m0, l0);
    if (r1_ok) stats[static_cast<int64_t>(sTok[wy][group + 8]) * 8 + h] = make_float2(m1, l1);
  }

  uint32_t fragP0[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = nt * 8 + t * 2;
    const int col1 = col0 + 1;
    const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(s0[nt][0], l0) : 0.0f;
    const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(s0[nt][1], l0) : 0.0f;
    const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(s0[nt][2], l1) : 0.0f;
    const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(s0[nt][3], l1) : 0.0f;
    c_frag_to_a_frag_tf32(
        e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
        e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
        group, t, fragP0[nt]);
  }
  float o0[4][4] = {};
  e113_mma::warp_mma_16x32_k32_acc(fragP0, sBuf[wy], 0, group, t, o0);

  float o1[4][4] = {};
  if (L > 16) {
    const bool r2_ok = (16 + group < L);
    const bool r3_ok = (24 + group < L);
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
    m2 = r2_ok ? m2_red : 0.0f;
    m3 = r3_ok ? m3_red : 0.0f;
    float l2 = 0.0f, l3 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      const int col1 = col0 + 1;
      s1[nt][0] = (r2_ok && col0 < L) ? expf(__fsub_rn(s1[nt][0], m2)) : 0.0f;
      s1[nt][1] = (r2_ok && col1 < L) ? expf(__fsub_rn(s1[nt][1], m2)) : 0.0f;
      s1[nt][2] = (r3_ok && col0 < L) ? expf(__fsub_rn(s1[nt][2], m3)) : 0.0f;
      s1[nt][3] = (r3_ok && col1 < L) ? expf(__fsub_rn(s1[nt][3], m3)) : 0.0f;
      l2 = __fadd_rn(l2, __fadd_rn(s1[nt][0], s1[nt][1]));
      l3 = __fadd_rn(l3, __fadd_rn(s1[nt][2], s1[nt][3]));
    }
    l2 = e113_mma::quad_reduce_sum(l2);
    l3 = e113_mma::quad_reduce_sum(l3);
    if (t == 0) {
      if (r2_ok) stats[static_cast<int64_t>(sTok[wy][16 + group]) * 8 + h] = make_float2(m2, l2);
      if (r3_ok) stats[static_cast<int64_t>(sTok[wy][24 + group]) * 8 + h] = make_float2(m3, l3);
    }

    uint32_t fragP1[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = nt * 8 + t * 2;
      const int col1 = col0 + 1;
      const float p0 = (r2_ok && col0 < L) ? __fdiv_rn(s1[nt][0], l2) : 0.0f;
      const float p1 = (r2_ok && col1 < L) ? __fdiv_rn(s1[nt][1], l2) : 0.0f;
      const float p2 = (r3_ok && col0 < L) ? __fdiv_rn(s1[nt][2], l3) : 0.0f;
      const float p3 = (r3_ok && col1 < L) ? __fdiv_rn(s1[nt][3], l3) : 0.0f;
      c_frag_to_a_frag_tf32(
          e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
          e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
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

template <int kTiles>
__global__ void __launch_bounds__(128, (kTiles == 2 ? 5 : 2))
c_attn_fwd_tf32_small_stats_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes,
    int start_ord) {
  constexpr int kWarps = 4;
  constexpr int kMaxW = kTiles * 32;
  constexpr bool kSingleQPass = (kTiles == 2);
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

  for (int idx = tid; idx < L_pad32; idx += 128) {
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

  for (int j = warp; j < L_pad32; j += 4) {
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
      const bool r0_ok = (r0 < L);
      const bool r1_ok = (r1 < L);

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
      m0 = r0_ok ? m0_red : 0.0f;
      m1 = r1_ok ? m1_red : 0.0f;

      float l0 = 0.0f, l1 = 0.0f;
      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const int col1 = col0 + 1;
            s_acc[kt][nt][0] = (r0_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][0], m0)) : 0.0f;
            s_acc[kt][nt][1] = (r0_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][1], m0)) : 0.0f;
            s_acc[kt][nt][2] = (r1_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][2], m1)) : 0.0f;
            s_acc[kt][nt][3] = (r1_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][3], m1)) : 0.0f;
            l0 = __fadd_rn(l0, __fadd_rn(s_acc[kt][nt][0], s_acc[kt][nt][1]));
            l1 = __fadd_rn(l1, __fadd_rn(s_acc[kt][nt][2], s_acc[kt][nt][3]));
          }
        }
      }
      l0 = e113_mma::quad_reduce_sum(l0);
      l1 = e113_mma::quad_reduce_sum(l1);
      if (t == 0) {
        if (r0_ok) stats[static_cast<int64_t>(sTok[r0]) * 8 + h] = make_float2(m0, l0);
        if (r1_ok) stats[static_cast<int64_t>(sTok[r1]) * 8 + h] = make_float2(m1, l1);
      }

      #pragma unroll
      for (int kt = 0; kt < kTiles; ++kt) {
        if (kt * 32 < L) {
          uint32_t fragP[4][4];
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kt * 32 + nt * 8 + t * 2;
            const int col1 = col0 + 1;
            const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][0], l0) : 0.0f;
            const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][1], l0) : 0.0f;
            const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][2], l1) : 0.0f;
            const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][3], l1) : 0.0f;
            c_frag_to_a_frag_tf32(
                e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
                e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
                group, t, fragP[nt]);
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

  for (int q_base = warp * 16; q_base < L; q_base += 64) {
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
    const bool r0_ok = (r0 < L);
    const bool r1_ok = (r1 < L);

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
    m0 = r0_ok ? m0_red : 0.0f;
    m1 = r1_ok ? m1_red : 0.0f;

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const int col1 = col0 + 1;
          s_acc[kt][nt][0] = (r0_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][0], m0)) : 0.0f;
          s_acc[kt][nt][1] = (r0_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][1], m0)) : 0.0f;
          s_acc[kt][nt][2] = (r1_ok && col0 < L) ? expf(__fsub_rn(s_acc[kt][nt][2], m1)) : 0.0f;
          s_acc[kt][nt][3] = (r1_ok && col1 < L) ? expf(__fsub_rn(s_acc[kt][nt][3], m1)) : 0.0f;
          l0 = __fadd_rn(l0, __fadd_rn(s_acc[kt][nt][0], s_acc[kt][nt][1]));
          l1 = __fadd_rn(l1, __fadd_rn(s_acc[kt][nt][2], s_acc[kt][nt][3]));
        }
      }
    }
    l0 = e113_mma::quad_reduce_sum(l0);
    l1 = e113_mma::quad_reduce_sum(l1);
    if (t == 0) {
      if (r0_ok) stats[static_cast<int64_t>(sTok[r0]) * 8 + h] = make_float2(m0, l0);
      if (r1_ok) stats[static_cast<int64_t>(sTok[r1]) * 8 + h] = make_float2(m1, l1);
    }

    float o_acc[4][4] = {};
    #pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      if (kt * 32 < L) {
        uint32_t fragP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = kt * 32 + nt * 8 + t * 2;
          const int col1 = col0 + 1;
          const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][0], l0) : 0.0f;
          const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][1], l0) : 0.0f;
          const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(s_acc[kt][nt][2], l1) : 0.0f;
          const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(s_acc[kt][nt][3], l1) : 0.0f;
          c_frag_to_a_frag_tf32(
              e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
              e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
              group, t, fragP[nt]);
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

__global__ void __launch_bounds__(128, 4) c_attn_fwd_tf32_stream_stats_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ out,
    float2* __restrict__ stats,
    int n_nodes) {
  __shared__ uint32_t sK[32][33];
  __shared__ uint32_t sV_T[32][33];
  __shared__ uint32_t sStage[4][16][33];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];
  __shared__ float sBias[32];

  const int q_cta_base = blockIdx.x * 64;
  const int bh = blockIdx.y;
  const int ord_idx = bh >> 3;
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
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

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
      const float new_m0 = r0_ok ? ((tm0 > m0) ? tm0 : m0) : 0.0f;
      const float new_m1 = r1_ok ? ((tm1 > m1) ? tm1 : m1) : 0.0f;
      float ts0 = 0.0f, ts1 = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = tile_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (r0_ok && col0 < L) ts0 = __fadd_rn(ts0, expf(__fsub_rn(s_acc[nt][0], new_m0)));
        if (r0_ok && col1 < L) ts0 = __fadd_rn(ts0, expf(__fsub_rn(s_acc[nt][1], new_m0)));
        if (r1_ok && col0 < L) ts1 = __fadd_rn(ts1, expf(__fsub_rn(s_acc[nt][2], new_m1)));
        if (r1_ok && col1 < L) ts1 = __fadd_rn(ts1, expf(__fsub_rn(s_acc[nt][3], new_m1)));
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
  if (q_base < L && t == 0) {
    if (r0_ok) stats[static_cast<int64_t>(sQTok[q_local_base + group]) * 8 + h] = make_float2(m0, l0);
    if (r1_ok) stats[static_cast<int64_t>(sQTok[q_local_base + group + 8]) * 8 + h] = make_float2(m1, l1);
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
        const float p0 = (r0_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), m0)), l0) : 0.0f;
        const float p1 = (r0_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), m0)), l0) : 0.0f;
        const float p2 = (r1_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), m1)), l1) : 0.0f;
        const float p3 = (r1_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), m1)), l1) : 0.0f;
        c_frag_to_a_frag_tf32(
            e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1),
            e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3),
            group, t, fragP[nt]);
      }
      e113_mma::warp_mma_16x32_k32_acc(fragP, sV_T, 0, group, t, o_acc);
    }
    __syncthreads();
  }

  if (q_base < L) {
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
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

template <int kTiles>
__global__ void __launch_bounds__(
    64 * kTiles,
    (kTiles == 1 ? 8 : (kTiles == 2 ? 4 : 2)))
c_attn_b1_tf32_keyowner_stats_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord) {
  constexpr int kWarps = 2 * kTiles;
  constexpr int kMaxW = 32 * kTiles;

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
  __shared__ uint32_t sQ_T[32][17];
  __shared__ uint32_t sG_T[32][17];
  __shared__ float sPartRdot[kWarps][16];
  __shared__ int sTok[kMaxW];
  __shared__ int sEdge[kMaxW];
  __shared__ float sBias[kMaxW];
  __shared__ float2 sQStats[16];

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
      if (tid == 0) { sTok[0] = c; sEdge[0] = -1; sBias[0] = 0.0f; }
      else { const int e = csr_edges[row_start + tid - 1]; sTok[tid] = n_nodes + e; sEdge[tid] = e; sBias[tid] = log_cutoff[e]; }
    } else {
      sTok[tid] = -1;
      sEdge[tid] = -1;
      sBias[tid] = -INFINITY;
    }
  }
  __syncthreads();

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

  for (int r = 0; r < 16; ++r) {
    const int kj = key_base + r;
    sKT[my_kt][lane][my_half + r] = (kj < L)
        ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sTok[kj]) * 768 + 256 + h * 32 + lane])
        : 0u;
  }
  __syncthreads();

  float dk_acc[4][4] = {};
  float dv_acc[4][4] = {};
  float bias_acc[2][2] = {};
  float sum_dq = 0.0f;

  for (int q_base = 0; q_base < L; q_base += 16) {
    if (tid < 16) {
      const int qi = q_base + tid;
      sQStats[tid] = (qi < L) ? stats[static_cast<int64_t>(sTok[qi]) * 8 + h] : make_float2(0.f, 1.f);
    }
    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        const int tok = sTok[qi];
        sQ_T[lane][r] = e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]);
        sG_T[lane][r] = e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]);
      } else {
        sQ_T[lane][r] = 0u;
        sG_T[lane][r] = 0u;
      }
    }
    __syncthreads();

    uint32_t fragQ[4][4];
    uint32_t fragDO[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragQ[ks][0]  = sQ_T[d0 + t][group];
      fragQ[ks][1]  = sQ_T[d0 + t][group + 8];
      fragQ[ks][2]  = sQ_T[d0 + 4 + t][group];
      fragQ[ks][3]  = sQ_T[d0 + 4 + t][group + 8];
      fragDO[ks][0] = sG_T[d0 + t][group];
      fragDO[ks][1] = sG_T[d0 + t][group + 8];
      fragDO[ks][2] = sG_T[d0 + 4 + t][group];
      fragDO[ks][3] = sG_T[d0 + 4 + t][group + 8];
    }

    const int r0 = q_base + group;
    const int r1 = q_base + group + 8;
    const bool r0_ok = (r0 < L);
    const bool r1_ok = (r1 < L);
    const float2 st0 = sQStats[group];
    const float2 st1 = sQStats[group + 8];
    float p_w[2][4] = {};
    float dp_w[2][4] = {};
    float rdot0 = 0.0f, rdot1 = 0.0f;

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
          const int i0 = ks * 8;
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
        const float dl0 = (r0_ok && col0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(dp_w[nt][0], tot_rdot0)) : 0.0f;
        const float dl1 = (r0_ok && col1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(dp_w[nt][1], tot_rdot0)) : 0.0f;
        const float dl2 = (r1_ok && col0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(dp_w[nt][2], tot_rdot1)) : 0.0f;
        const float dl3 = (r1_ok && col1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(dp_w[nt][3], tot_rdot1)) : 0.0f;

        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(dl0, dl2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(dl1, dl3));

        sM[group][col0 + 0]     = e113_mma::to_tf32_bits(__fdiv_rn(dl0, kAttnDivisor));
        sM[group][col0 + 1]     = e113_mma::to_tf32_bits(__fdiv_rn(dl1, kAttnDivisor));
        sM[group + 8][col0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(dl2, kAttnDivisor));
        sM[group + 8][col0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(dl3, kAttnDivisor));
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
          const int i0 = ks * 8;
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
        if (db_qkv_out != nullptr) sum_dq = __fadd_rn(sum_dq, v);
      }
    }
    if (q_base + 16 < L) {
      __syncthreads();
    }
  }
  __syncthreads();

  float sum_dk = 0.0f;
  float sum_dv = 0.0f;
  if (key_base < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (col0 >= 1 && col0 < L) d_bias8[static_cast<int64_t>(sEdge[col0]) * 8 + h] = b0;
        if (col1 >= 1 && col1 < L) d_bias8[static_cast<int64_t>(sEdge[col1]) * 8 + h] = b1;
      }
    }

    float (*sKVOut)[33] = reinterpret_cast<float (*)[33]>(sKT);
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
        const float v = sKVOut[kj][lane];
        dqkv[static_cast<int64_t>(sTok[kj]) * 768 + 256 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_dk = __fadd_rn(sum_dk, v);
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
        const float v = sKVOut[kj][lane];
        dqkv[static_cast<int64_t>(sTok[kj]) * 768 + 512 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_dv = __fadd_rn(sum_dv, v);
      }
    }
  }
  if (db_qkv_out != nullptr) {
    __syncthreads();
    sOut[0][warp][lane] = sum_dq;
    sOut[0][kWarps + warp][lane] = sum_dk;
    __syncthreads();
    if (warp == 0) {
      float tq = 0.0f, tk = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        tq = __fadd_rn(tq, sOut[0][w][lane]);
        tk = __fadd_rn(tk, sOut[0][kWarps + w][lane]);
      }
      atomicAdd(&db_qkv_out[h * 32 + lane], tq);
      atomicAdd(&db_qkv_out[256 + h * 32 + lane], tk);
    }
    __syncthreads();
    sOut[0][warp][lane] = sum_dv;
    __syncthreads();
    if (warp == 0) {
      float tv = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        tv = __fadd_rn(tv, sOut[0][w][lane]);
      }
      atomicAdd(&db_qkv_out[512 + h * 32 + lane], tv);
    }
  }
}

__global__ void __launch_bounds__(128, 4) c_attn_b1_tf32_stream_pass1_stats_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    float* __restrict__ rdot_buf,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord,
    int max_len) {
  __shared__ uint32_t sK[32][33];
  __shared__ uint32_t sV_or_KT[32][33];
  __shared__ uint32_t sStage[4][16][33];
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

  if (q_base < L) {
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0]     = dq_acc[nt][0];
      sOut[group][d0 + 1]     = dq_acc[nt][1];
      sOut[group + 8][d0 + 0] = dq_acc[nt][2];
      sOut[group + 8][d0 + 1] = dq_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    float sum_dq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        const float v = sOut[r][lane];
        dqkv[static_cast<int64_t>(sQTok[q_local_base + r]) * 768 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_dq = __fadd_rn(sum_dq, v);
      }
    }
    if (db_qkv_out != nullptr) {
      atomicAdd(&db_qkv_out[h * 32 + lane], sum_dq);
    }
  }
}

__global__ void __launch_bounds__(64, 6) c_attn_b1_tf32_stream_pass2_stats_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ rdot_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord,
    int max_len) {
  __shared__ uint32_t sStage[2][16][33];
  __shared__ uint32_t sM[16][33];
  __shared__ uint32_t sQ_T[32][17];
  __shared__ uint32_t sG_T[32][17];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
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
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_local = warp * 16;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; sBias[tid] = 0.0f; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; sBias[tid] = log_cutoff[e]; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; sBias[tid] = -INFINITY; }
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
  float bias_acc[2][2] = {};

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
        const float dl0 = (r0_ok && j_base + kl0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(dp_w[nt][0], rd0)) : 0.0f;
        const float dl1 = (r0_ok && j_base + kl1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(dp_w[nt][1], rd0)) : 0.0f;
        const float dl2 = (r1_ok && j_base + kl0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(dp_w[nt][2], rd1)) : 0.0f;
        const float dl3 = (r1_ok && j_base + kl1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(dp_w[nt][3], rd1)) : 0.0f;
        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(dl0, dl2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(dl1, dl3));
        sM[group][kl0 + 0]     = e113_mma::to_tf32_bits(__fdiv_rn(dl0, kAttnDivisor));
        sM[group][kl0 + 1]     = e113_mma::to_tf32_bits(__fdiv_rn(dl1, kAttnDivisor));
        sM[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(dl2, kAttnDivisor));
        sM[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(dl3, kAttnDivisor));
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

  if (j_base + key_local < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        if (j_base + kl0 >= 1 && j_base + kl0 < L) d_bias8[static_cast<int64_t>(sKEdge[kl0]) * 8 + h] = b0;
        if (j_base + kl1 >= 1 && j_base + kl1 < L) d_bias8[static_cast<int64_t>(sKEdge[kl1]) * 8 + h] = b1;
      }
    }
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = dk_acc[nt][0]; sOut[group][d0 + 1] = dk_acc[nt][1];
      sOut[group + 8][d0 + 0] = dk_acc[nt][2]; sOut[group + 8][d0 + 1] = dk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    float sum_dk = 0.0f;
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        const float v = sOut[r][lane];
        dqkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 256 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_dk = __fadd_rn(sum_dk, v);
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
    float sum_dv = 0.0f;
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        const float v = sOut[r][lane];
        dqkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 512 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_dv = __fadd_rn(sum_dv, v);
      }
    }
    if (db_qkv_out != nullptr) {
      atomicAdd(&db_qkv_out[256 + h * 32 + lane], sum_dk);
      atomicAdd(&db_qkv_out[512 + h * 32 + lane], sum_dv);
    }
  }
}

template <int kTiles>
struct CB2KeyOwnerStatsSmem {
  static constexpr int kWarps = 2 * kTiles;
  static constexpr int kMaxW = 32 * kTiles;
  // Lossless 19-bit TF32 packing:
  //   sKUV3 packs K(19b) | UK(19b)<<19 | V(19b)<<38 | UV_lo3(3b)<<57 (60 bits <= 64 bits)
  //   sUV_hi stores UV_hi16 (16 bits). Zero bit loss vs 4x uint32_t, saving 12.5 KB on W64!
  uint64_t sKUV3[kTiles][32][33];
  uint16_t sUV_hi[kTiles][32][34];
  union {
    struct {
      uint32_t sM12_hi[16][kMaxW + 1];
      uint8_t sM12_lo[16][kMaxW + 4];
    };
    float sOut[(kTiles == 4) ? 2 : 1][16][33];
  };
  uint32_t sQ_T[32][17];
  uint32_t sG_T[32][17];
  float sPart2[kWarps][2][16];
  int sTok[kMaxW];
  int sEdge[kMaxW];
  float sBias[kMaxW];
  float sUB[kMaxW];
  float2 sQStats[16];

  __device__ __forceinline__ void set_kuv(int kt, int d, int j, uint32_t k, uint32_t uk, uint32_t v, uint32_t uv) {
    const uint64_t p3 = static_cast<uint64_t>(k >> 13) |
                        (static_cast<uint64_t>(uk >> 13) << 19) |
                        (static_cast<uint64_t>(v >> 13) << 38) |
                        (static_cast<uint64_t>((uv >> 13) & 7u) << 57);
    sKUV3[kt][d][j] = p3;
    sUV_hi[kt][d][j] = static_cast<uint16_t>(uv >> 16);
  }
  __device__ __forceinline__ uint32_t get_k(int kt, int d, int j) const {
    return static_cast<uint32_t>(sKUV3[kt][d][j] & 0x7FFFFULL) << 13;
  }
  __device__ __forceinline__ uint32_t get_uk(int kt, int d, int j) const {
    return static_cast<uint32_t>((sKUV3[kt][d][j] >> 19) & 0x7FFFFULL) << 13;
  }
  __device__ __forceinline__ uint32_t get_v(int kt, int d, int j) const {
    return static_cast<uint32_t>((sKUV3[kt][d][j] >> 38) & 0x7FFFFULL) << 13;
  }
  __device__ __forceinline__ uint32_t get_uv(int kt, int d, int j) const {
    const uint64_t p3 = sKUV3[kt][d][j];
    return (static_cast<uint32_t>(sUV_hi[kt][d][j]) << 16) |
           (static_cast<uint32_t>((p3 >> 57) & 7ULL) << 13);
  }
  __device__ __forceinline__ void set_m12(int r, int c, uint32_t m1, uint32_t m2) {
    sM12_hi[r][c] = (m1 & 0xFFFF0000u) | (m2 >> 16);
    sM12_lo[r][c] = static_cast<uint8_t>(((m1 >> 13) & 7u) | (((m2 >> 13) & 7u) << 3));
  }
  __device__ __forceinline__ uint32_t get_m1(int r, int c) const {
    return (sM12_hi[r][c] & 0xFFFF0000u) | (static_cast<uint32_t>(sM12_lo[r][c] & 7u) << 13);
  }
  __device__ __forceinline__ uint32_t get_m2(int r, int c) const {
    return (sM12_hi[r][c] << 16) | (static_cast<uint32_t>((sM12_lo[r][c] >> 3) & 7u) << 13);
  }
};

template <int kTiles>
__device__ __forceinline__ void c_attn_b2_tf32_keyowner_stats_body(
    CB2KeyOwnerStatsSmem<kTiles>& sm,
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord) {
  constexpr int kWarps = 2 * kTiles;
  constexpr int kMaxW = 32 * kTiles;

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
  const int my_kt = warp >> 1;
  const int my_half = (warp & 1) * 16;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) {
        sm.sTok[0] = c;
        sm.sEdge[0] = -1;
        sm.sBias[0] = 0.0f;
        sm.sUB[0] = 0.0f;
      } else {
        const int e = csr_edges[row_start + tid - 1];
        sm.sTok[tid] = n_nodes + e;
        sm.sEdge[tid] = e;
        sm.sBias[tid] = log_cutoff[e];
        sm.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
      }
    } else {
      sm.sTok[tid] = -1;
      sm.sEdge[tid] = -1;
      sm.sBias[tid] = -INFINITY;
      sm.sUB[tid] = 0.0f;
    }
  }
  __syncthreads();

  for (int r = 0; r < 16; ++r) {
    const int kj = key_base + r;
    if (kj < L) {
      const int64_t base = static_cast<int64_t>(sm.sTok[kj]) * 768 + h * 32 + lane;
      sm.set_kuv(
          my_kt, lane, my_half + r,
          e113_mma::to_tf32_bits(qkv[base + 256]),
          e113_mma::to_tf32_bits(u_qkv[base + 256]),
          e113_mma::to_tf32_bits(qkv[base + 512]),
          e113_mma::to_tf32_bits(u_qkv[base + 512]));
    } else {
      sm.set_kuv(my_kt, lane, my_half + r, 0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  float gk_acc[4][4] = {};
  float gv_acc[4][4] = {};
  float bias_acc[2][2] = {};
  float sum_gq = 0.0f;

  for (int q_base = 0; q_base < L; q_base += 16) {
    if (tid < 16) {
      const int qi = q_base + tid;
      sm.sQStats[tid] = (qi < L) ? stats[static_cast<int64_t>(sm.sTok[qi]) * 8 + h] : make_float2(0.f, 1.f);
    }
    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        const int tok = sm.sTok[qi];
        sm.sQ_T[lane][r] = e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]);
        sm.sG_T[lane][r] = e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]);
      } else {
        sm.sQ_T[lane][r] = 0u;
        sm.sG_T[lane][r] = 0u;
      }
    }
    __syncthreads();

    uint32_t fragQ[4][4], fragUQ[4][4], fragG[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragUQ[ks][0] = sm.sQ_T[d0 + t][group];     fragUQ[ks][1] = sm.sQ_T[d0 + t][group + 8];
      fragUQ[ks][2] = sm.sQ_T[d0 + 4 + t][group]; fragUQ[ks][3] = sm.sQ_T[d0 + 4 + t][group + 8];
      fragG[ks][0]  = sm.sG_T[d0 + t][group];     fragG[ks][1]  = sm.sG_T[d0 + t][group + 8];
      fragG[ks][2]  = sm.sG_T[d0 + 4 + t][group]; fragG[ks][3]  = sm.sG_T[d0 + 4 + t][group + 8];
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      sm.sQ_T[lane][r] = (qi < L)
          ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(sm.sTok[qi]) * 768 + h * 32 + lane])
          : 0u;
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = ks * 8;
      fragQ[ks][0] = sm.sQ_T[d0 + t][group];     fragQ[ks][1] = sm.sQ_T[d0 + t][group + 8];
      fragQ[ks][2] = sm.sQ_T[d0 + 4 + t][group]; fragQ[ks][3] = sm.sQ_T[d0 + 4 + t][group + 8];
    }

    const int r0 = q_base + group;
    const int r1 = q_base + group + 8;
    const bool r0_ok = (r0 < L);
    const bool r1_ok = (r1 < L);
    const float2 st0 = sm.sQStats[group];
    const float2 st1 = sm.sQStats[group + 8];
    float a_w[2][4] = {};
    float guv_w[2][4] = {};
    float p_w[2][4] = {};
    float dp_w[2][4] = {};
    float pa0 = 0.f, pa1 = 0.f, pdp0 = 0.f, pdp1 = 0.f;

    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int jl = my_half + nt * 8 + group;
        float s_tile[4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int d0 = ks * 8;
          const uint32_t k_lo  = sm.get_k(my_kt, d0 + t, jl);
          const uint32_t k_hi  = sm.get_k(my_kt, d0 + 4 + t, jl);
          const uint32_t uk_lo = sm.get_uk(my_kt, d0 + t, jl);
          const uint32_t uk_hi = sm.get_uk(my_kt, d0 + 4 + t, jl);
          const uint32_t v_lo  = sm.get_v(my_kt, d0 + t, jl);
          const uint32_t v_hi  = sm.get_v(my_kt, d0 + 4 + t, jl);
          const uint32_t uv_lo = sm.get_uv(my_kt, d0 + t, jl);
          const uint32_t uv_hi = sm.get_uv(my_kt, d0 + 4 + t, jl);
          e113_mma::mma_m16n8k8_tf32(
              s_tile[0], s_tile[1], s_tile[2], s_tile[3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3],
              k_lo, k_hi);
          e113_mma::mma_m16n8k8_tf32(
              dp_w[nt][0], dp_w[nt][1], dp_w[nt][2], dp_w[nt][3],
              fragG[ks][0], fragG[ks][1], fragG[ks][2], fragG[ks][3],
              v_lo, v_hi);
          e113_mma::mma_m16n8k8_tf32(
              a_w[nt][0], a_w[nt][1], a_w[nt][2], a_w[nt][3],
              fragUQ[ks][0], fragUQ[ks][1], fragUQ[ks][2], fragUQ[ks][3],
              k_lo, k_hi);
          e113_mma::mma_m16n8k8_tf32(
              a_w[nt][0], a_w[nt][1], a_w[nt][2], a_w[nt][3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3],
              uk_lo, uk_hi);
          e113_mma::mma_m16n8k8_tf32(
              guv_w[nt][0], guv_w[nt][1], guv_w[nt][2], guv_w[nt][3],
              fragG[ks][0], fragG[ks][1], fragG[ks][2], fragG[ks][3],
              uv_lo, uv_hi);
        }
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        a_w[nt][0] = (r0_ok && col0 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][0], kAttnDivisor), sm.sUB[col0]) : 0.0f;
        a_w[nt][1] = (r0_ok && col1 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][1], kAttnDivisor), sm.sUB[col1]) : 0.0f;
        a_w[nt][2] = (r1_ok && col0 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][2], kAttnDivisor), sm.sUB[col0]) : 0.0f;
        a_w[nt][3] = (r1_ok && col1 < L) ? __fadd_rn(__fdiv_rn(a_w[nt][3], kAttnDivisor), sm.sUB[col1]) : 0.0f;

        p_w[nt][0] = (r0_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[0], kAttnDivisor), sm.sBias[col0]), st0.x)), st0.y) : 0.0f;
        p_w[nt][1] = (r0_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[1], kAttnDivisor), sm.sBias[col1]), st0.x)), st0.y) : 0.0f;
        p_w[nt][2] = (r1_ok && col0 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[2], kAttnDivisor), sm.sBias[col0]), st1.x)), st1.y) : 0.0f;
        p_w[nt][3] = (r1_ok && col1 < L) ? __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_tile[3], kAttnDivisor), sm.sBias[col1]), st1.x)), st1.y) : 0.0f;

        if (!(r0_ok && col0 < L)) dp_w[nt][0] = 0.0f;
        if (!(r0_ok && col1 < L)) dp_w[nt][1] = 0.0f;
        if (!(r1_ok && col0 < L)) dp_w[nt][2] = 0.0f;
        if (!(r1_ok && col1 < L)) dp_w[nt][3] = 0.0f;

        pa0  = __fmaf_rn(p_w[nt][0], a_w[nt][0],  __fmaf_rn(p_w[nt][1], a_w[nt][1],  pa0));
        pa1  = __fmaf_rn(p_w[nt][2], a_w[nt][2],  __fmaf_rn(p_w[nt][3], a_w[nt][3],  pa1));
        pdp0 = __fmaf_rn(p_w[nt][0], dp_w[nt][0], __fmaf_rn(p_w[nt][1], dp_w[nt][1], pdp0));
        pdp1 = __fmaf_rn(p_w[nt][2], dp_w[nt][2], __fmaf_rn(p_w[nt][3], dp_w[nt][3], pdp1));
      }
    }
    pa0  = e113_mma::quad_reduce_sum(pa0);
    pa1  = e113_mma::quad_reduce_sum(pa1);
    pdp0 = e113_mma::quad_reduce_sum(pdp0);
    pdp1 = e113_mma::quad_reduce_sum(pdp1);
    if (t == 0) {
      sm.sPart2[warp][0][group]     = pa0;
      sm.sPart2[warp][0][group + 8] = pa1;
      sm.sPart2[warp][1][group]     = pdp0;
      sm.sPart2[warp][1][group + 8] = pdp1;
    }
    __syncthreads();

    float tot_pa0 = 0.f, tot_pa1 = 0.f, tot_pdp0 = 0.f, tot_pdp1 = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tot_pa0  = __fadd_rn(tot_pa0,  sm.sPart2[w][0][group]);
      tot_pa1  = __fadd_rn(tot_pa1,  sm.sPart2[w][0][group + 8]);
      tot_pdp0 = __fadd_rn(tot_pdp0, sm.sPart2[w][1][group]);
      tot_pdp1 = __fadd_rn(tot_pdp1, sm.sPart2[w][1][group + 8]);
    }

    float rv_w[2][4] = {};
    float pr0 = 0.f, pr1 = 0.f;
    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        const float ja0 = (r0_ok && col0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(a_w[nt][0], tot_pa0)) : 0.0f;
        const float ja1 = (r0_ok && col1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(a_w[nt][1], tot_pa0)) : 0.0f;
        const float ja2 = (r1_ok && col0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(a_w[nt][2], tot_pa1)) : 0.0f;
        const float ja3 = (r1_ok && col1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(a_w[nt][3], tot_pa1)) : 0.0f;

        rv_w[nt][0] = (r0_ok && col0 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][0], a_w[nt][0]), __fmul_rn(tot_pdp0, a_w[nt][0])), __fmul_rn(dp_w[nt][0], tot_pa0)), guv_w[nt][0]) : 0.0f;
        rv_w[nt][1] = (r0_ok && col1 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][1], a_w[nt][1]), __fmul_rn(tot_pdp0, a_w[nt][1])), __fmul_rn(dp_w[nt][1], tot_pa0)), guv_w[nt][1]) : 0.0f;
        rv_w[nt][2] = (r1_ok && col0 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][2], a_w[nt][2]), __fmul_rn(tot_pdp1, a_w[nt][2])), __fmul_rn(dp_w[nt][2], tot_pa1)), guv_w[nt][2]) : 0.0f;
        rv_w[nt][3] = (r1_ok && col1 < L) ? __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_w[nt][3], a_w[nt][3]), __fmul_rn(tot_pdp1, a_w[nt][3])), __fmul_rn(dp_w[nt][3], tot_pa1)), guv_w[nt][3]) : 0.0f;

        pr0 = __fmaf_rn(p_w[nt][0], rv_w[nt][0], __fmaf_rn(p_w[nt][1], rv_w[nt][1], pr0));
        pr1 = __fmaf_rn(p_w[nt][2], rv_w[nt][2], __fmaf_rn(p_w[nt][3], rv_w[nt][3], pr1));

        sm.set_m12(group,     col0 + 0, e113_mma::to_tf32_bits(ja0), e113_mma::to_tf32_bits(p_w[nt][0]));
        sm.set_m12(group,     col0 + 1, e113_mma::to_tf32_bits(ja1), e113_mma::to_tf32_bits(p_w[nt][1]));
        sm.set_m12(group + 8, col0 + 0, e113_mma::to_tf32_bits(ja2), e113_mma::to_tf32_bits(p_w[nt][2]));
        sm.set_m12(group + 8, col0 + 1, e113_mma::to_tf32_bits(ja3), e113_mma::to_tf32_bits(p_w[nt][3]));
      }
      __syncwarp(e113_mma::kFullWarpMask);

      uint32_t fragJAT[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragJAT[ks][0] = sm.get_m1(i0 + t, key_base + group);     fragJAT[ks][1] = sm.get_m1(i0 + t, key_base + group + 8);
        fragJAT[ks][2] = sm.get_m1(i0 + 4 + t, key_base + group); fragJAT[ks][3] = sm.get_m1(i0 + 4 + t, key_base + group + 8);
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gv_acc[nt][0], gv_acc[nt][1], gv_acc[nt][2], gv_acc[nt][3],
              fragJAT[ks][0], fragJAT[ks][1], fragJAT[ks][2], fragJAT[ks][3],
              sm.sG_T[d_col][i0 + t], sm.sG_T[d_col][i0 + 4 + t]);
        }
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        sm.set_m12(group,     col0 + 0, 0u, 0u);
        sm.set_m12(group,     col0 + 1, 0u, 0u);
        sm.set_m12(group + 8, col0 + 0, 0u, 0u);
        sm.set_m12(group + 8, col0 + 1, 0u, 0u);
      }
    }
    pr0 = e113_mma::quad_reduce_sum(pr0);
    pr1 = e113_mma::quad_reduce_sum(pr1);
    __syncthreads();
    if (t == 0) {
      sm.sPart2[warp][0][group]     = pr0;
      sm.sPart2[warp][0][group + 8] = pr1;
    }
    if (warp == 0) {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = ks * 8;
        sm.sG_T[d0 + t][group]         = fragUQ[ks][0];
        sm.sG_T[d0 + t][group + 8]     = fragUQ[ks][1];
        sm.sG_T[d0 + 4 + t][group]     = fragUQ[ks][2];
        sm.sG_T[d0 + 4 + t][group + 8] = fragUQ[ks][3];
      }
    }
    __syncthreads();

    float tot_pr0 = 0.f, tot_pr1 = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tot_pr0 = __fadd_rn(tot_pr0, sm.sPart2[w][0][group]);
      tot_pr1 = __fadd_rn(tot_pr1, sm.sPart2[w][0][group + 8]);
    }

    if constexpr (kTiles == 1) {
      float gg[2][4] = {};
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = warp * 2 + sub;
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gg[sub][0], gg[sub][1], gg[sub][2], gg[sub][3],
              sm.get_m1(group, k0 + t), sm.get_m1(group + 8, k0 + t), sm.get_m1(group, k0 + 4 + t), sm.get_m1(group + 8, k0 + 4 + t),
              sm.get_v(0, d_col, k0 + t), sm.get_v(0, d_col, k0 + 4 + t));
          e113_mma::mma_m16n8k8_tf32(gg[sub][0], gg[sub][1], gg[sub][2], gg[sub][3],
              sm.get_m2(group, k0 + t), sm.get_m2(group + 8, k0 + t), sm.get_m2(group, k0 + 4 + t), sm.get_m2(group + 8, k0 + 4 + t),
              sm.get_uv(0, d_col, k0 + t), sm.get_uv(0, d_col, k0 + 4 + t));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int d_out = (warp * 2 + sub) * 8 + t * 2;
        sm.sOut[0][group][d_out + 0] = gg[sub][0]; sm.sOut[0][group][d_out + 1] = gg[sub][1];
        sm.sOut[0][group + 8][d_out + 0] = gg[sub][2]; sm.sOut[0][group + 8][d_out + 1] = gg[sub][3];
      }
    } else if constexpr (kTiles == 2) {
      const int nt = warp;
      const int d_col = nt * 8 + group;
      float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.get_m1(group, k0 + t), sm.get_m1(group + 8, k0 + t), sm.get_m1(group, k0 + 4 + t), sm.get_m1(group + 8, k0 + 4 + t),
                sm.get_v(kt, d_col, kl + t), sm.get_v(kt, d_col, kl + 4 + t));
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.get_m2(group, k0 + t), sm.get_m2(group + 8, k0 + t), sm.get_m2(group, k0 + 4 + t), sm.get_m2(group + 8, k0 + 4 + t),
                sm.get_uv(kt, d_col, kl + t), sm.get_uv(kt, d_col, kl + 4 + t));
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[0][group][d_out + 0] = gg0; sm.sOut[0][group][d_out + 1] = gg1;
      sm.sOut[0][group + 8][d_out + 0] = gg2; sm.sOut[0][group + 8][d_out + 1] = gg3;
    } else {
      const int half_k = warp >> 2;
      const int nt = warp & 3;
      const int d_col = nt * 8 + group;
      float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
      #pragma unroll
      for (int sub_kt = 0; sub_kt < 2; ++sub_kt) {
        const int kt = half_k * 2 + sub_kt;
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.get_m1(group, k0 + t), sm.get_m1(group + 8, k0 + t), sm.get_m1(group, k0 + 4 + t), sm.get_m1(group + 8, k0 + 4 + t),
                sm.get_v(kt, d_col, kl + t), sm.get_v(kt, d_col, kl + 4 + t));
            e113_mma::mma_m16n8k8_tf32(gg0, gg1, gg2, gg3,
                sm.get_m2(group, k0 + t), sm.get_m2(group + 8, k0 + t), sm.get_m2(group, k0 + 4 + t), sm.get_m2(group + 8, k0 + 4 + t),
                sm.get_uv(kt, d_col, kl + t), sm.get_uv(kt, d_col, kl + 4 + t));
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[half_k][group][d_out + 0] = gg0; sm.sOut[half_k][group][d_out + 1] = gg1;
      sm.sOut[half_k][group + 8][d_out + 0] = gg2; sm.sOut[half_k][group + 8][d_out + 1] = gg3;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        float v = sm.sOut[0][r][lane];
        if constexpr (kTiles == 4) {
          if (L > 64) v = __fadd_rn(v, sm.sOut[1][r][lane]);
        }
        grad_grad_out[(static_cast<int64_t>(sm.sTok[qi]) * 8 + h) * 32 + lane] = v;
      }
    }
    __syncthreads();

    if (key_base < L) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        const float zv0 = (r0_ok && col0 < L) ? __fmul_rn(p_w[nt][0], __fsub_rn(rv_w[nt][0], tot_pr0)) : 0.0f;
        const float zv1 = (r0_ok && col1 < L) ? __fmul_rn(p_w[nt][1], __fsub_rn(rv_w[nt][1], tot_pr0)) : 0.0f;
        const float zv2 = (r1_ok && col0 < L) ? __fmul_rn(p_w[nt][2], __fsub_rn(rv_w[nt][2], tot_pr1)) : 0.0f;
        const float zv3 = (r1_ok && col1 < L) ? __fmul_rn(p_w[nt][3], __fsub_rn(rv_w[nt][3], tot_pr1)) : 0.0f;

        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(zv0, zv2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(zv1, zv3));

        const float ds0 = (r0_ok && col0 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][0], __fsub_rn(dp_w[nt][0], tot_pdp0)), kAttnDivisor) : 0.0f;
        const float ds1 = (r0_ok && col1 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][1], __fsub_rn(dp_w[nt][1], tot_pdp0)), kAttnDivisor) : 0.0f;
        const float ds2 = (r1_ok && col0 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][2], __fsub_rn(dp_w[nt][2], tot_pdp1)), kAttnDivisor) : 0.0f;
        const float ds3 = (r1_ok && col1 < L) ? __fdiv_rn(__fmul_rn(p_w[nt][3], __fsub_rn(dp_w[nt][3], tot_pdp1)), kAttnDivisor) : 0.0f;

        sm.set_m12(group,     col0 + 0, e113_mma::to_tf32_bits(__fdiv_rn(zv0, kAttnDivisor)), e113_mma::to_tf32_bits(ds0));
        sm.set_m12(group,     col0 + 1, e113_mma::to_tf32_bits(__fdiv_rn(zv1, kAttnDivisor)), e113_mma::to_tf32_bits(ds1));
        sm.set_m12(group + 8, col0 + 0, e113_mma::to_tf32_bits(__fdiv_rn(zv2, kAttnDivisor)), e113_mma::to_tf32_bits(ds2));
        sm.set_m12(group + 8, col0 + 1, e113_mma::to_tf32_bits(__fdiv_rn(zv3, kAttnDivisor)), e113_mma::to_tf32_bits(ds3));
      }
      __syncwarp(e113_mma::kFullWarpMask);

      uint32_t fragZST[2][4], fragDST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragZST[ks][0] = sm.get_m1(i0 + t, key_base + group);     fragZST[ks][1] = sm.get_m1(i0 + t, key_base + group + 8);
        fragZST[ks][2] = sm.get_m1(i0 + 4 + t, key_base + group); fragZST[ks][3] = sm.get_m1(i0 + 4 + t, key_base + group + 8);
        fragDST[ks][0] = sm.get_m2(i0 + t, key_base + group);     fragDST[ks][1] = sm.get_m2(i0 + t, key_base + group + 8);
        fragDST[ks][2] = sm.get_m2(i0 + 4 + t, key_base + group); fragDST[ks][3] = sm.get_m2(i0 + 4 + t, key_base + group + 8);
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragZST[ks][0], fragZST[ks][1], fragZST[ks][2], fragZST[ks][3],
              sm.sQ_T[d_col][i0 + t], sm.sQ_T[d_col][i0 + 4 + t]);
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragDST[ks][0], fragDST[ks][1], fragDST[ks][2], fragDST[ks][3],
              sm.sG_T[d_col][i0 + t], sm.sG_T[d_col][i0 + 4 + t]);
        }
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = key_base + nt * 8 + t * 2;
        sm.set_m12(group,     col0 + 0, 0u, 0u);
        sm.set_m12(group,     col0 + 1, 0u, 0u);
        sm.set_m12(group + 8, col0 + 0, 0u, 0u);
        sm.set_m12(group + 8, col0 + 1, 0u, 0u);
      }
    }
    __syncthreads();

    if constexpr (kTiles == 1) {
      float gq[2][4] = {};
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = warp * 2 + sub;
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gq[sub][0], gq[sub][1], gq[sub][2], gq[sub][3],
              sm.get_m1(group, k0 + t), sm.get_m1(group + 8, k0 + t), sm.get_m1(group, k0 + 4 + t), sm.get_m1(group + 8, k0 + 4 + t),
              sm.get_k(0, d_col, k0 + t), sm.get_k(0, d_col, k0 + 4 + t));
          e113_mma::mma_m16n8k8_tf32(gq[sub][0], gq[sub][1], gq[sub][2], gq[sub][3],
              sm.get_m2(group, k0 + t), sm.get_m2(group + 8, k0 + t), sm.get_m2(group, k0 + 4 + t), sm.get_m2(group + 8, k0 + 4 + t),
              sm.get_uk(0, d_col, k0 + t), sm.get_uk(0, d_col, k0 + 4 + t));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int d_out = (warp * 2 + sub) * 8 + t * 2;
        sm.sOut[0][group][d_out + 0] = gq[sub][0]; sm.sOut[0][group][d_out + 1] = gq[sub][1];
        sm.sOut[0][group + 8][d_out + 0] = gq[sub][2]; sm.sOut[0][group + 8][d_out + 1] = gq[sub][3];
      }
    } else if constexpr (kTiles == 2) {
      const int nt = warp;
      const int d_col = nt * 8 + group;
      float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.get_m1(group, k0 + t), sm.get_m1(group + 8, k0 + t), sm.get_m1(group, k0 + 4 + t), sm.get_m1(group + 8, k0 + 4 + t),
                sm.get_k(kt, d_col, kl + t), sm.get_k(kt, d_col, kl + 4 + t));
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.get_m2(group, k0 + t), sm.get_m2(group + 8, k0 + t), sm.get_m2(group, k0 + 4 + t), sm.get_m2(group + 8, k0 + 4 + t),
                sm.get_uk(kt, d_col, kl + t), sm.get_uk(kt, d_col, kl + 4 + t));
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[0][group][d_out + 0] = gq0; sm.sOut[0][group][d_out + 1] = gq1;
      sm.sOut[0][group + 8][d_out + 0] = gq2; sm.sOut[0][group + 8][d_out + 1] = gq3;
    } else {
      const int half_k = warp >> 2;
      const int nt = warp & 3;
      const int d_col = nt * 8 + group;
      float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
      #pragma unroll
      for (int sub_kt = 0; sub_kt < 2; ++sub_kt) {
        const int kt = half_k * 2 + sub_kt;
        if (kt * 32 < L) {
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kt * 32 + ks * 8;
            const int kl = ks * 8;
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.get_m1(group, k0 + t), sm.get_m1(group + 8, k0 + t), sm.get_m1(group, k0 + 4 + t), sm.get_m1(group + 8, k0 + 4 + t),
                sm.get_k(kt, d_col, kl + t), sm.get_k(kt, d_col, kl + 4 + t));
            e113_mma::mma_m16n8k8_tf32(gq0, gq1, gq2, gq3,
                sm.get_m2(group, k0 + t), sm.get_m2(group + 8, k0 + t), sm.get_m2(group, k0 + 4 + t), sm.get_m2(group + 8, k0 + 4 + t),
                sm.get_uk(kt, d_col, kl + t), sm.get_uk(kt, d_col, kl + 4 + t));
          }
        }
      }
      __syncthreads();
      const int d_out = nt * 8 + t * 2;
      sm.sOut[half_k][group][d_out + 0] = gq0; sm.sOut[half_k][group][d_out + 1] = gq1;
      sm.sOut[half_k][group + 8][d_out + 0] = gq2; sm.sOut[half_k][group + 8][d_out + 1] = gq3;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += kWarps) {
      const int qi = q_base + r;
      if (qi < L) {
        float v = sm.sOut[0][r][lane];
        if constexpr (kTiles == 4) {
          if (L > 64) v = __fadd_rn(v, sm.sOut[1][r][lane]);
        }
        grad_qkv[static_cast<int64_t>(sm.sTok[qi]) * 768 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_gq = __fadd_rn(sum_gq, v);
      }
    }
    if (q_base + 16 < L) {
      __syncthreads();
    }
  }
  __syncthreads();

  float sum_gk = 0.0f;
  float sum_gv = 0.0f;
  if (key_base < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int col0 = key_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (col0 >= 1 && col0 < L) grad_bias8[static_cast<int64_t>(sm.sEdge[col0]) * 8 + h] = b0;
        if (col1 >= 1 && col1 < L) grad_bias8[static_cast<int64_t>(sm.sEdge[col1]) * 8 + h] = b1;
      }
    }

    float (*sKVOut)[33] = reinterpret_cast<float (*)[33]>(sm.sKUV3);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sKVOut[key_base + group][d0 + 0] = gk_acc[nt][0]; sKVOut[key_base + group][d0 + 1] = gk_acc[nt][1];
      sKVOut[key_base + group + 8][d0 + 0] = gk_acc[nt][2]; sKVOut[key_base + group + 8][d0 + 1] = gk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      if (kj < L) {
        const float v = sKVOut[kj][lane];
        grad_qkv[static_cast<int64_t>(sm.sTok[kj]) * 768 + 256 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_gk = __fadd_rn(sum_gk, v);
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sKVOut[key_base + group][d0 + 0] = gv_acc[nt][0]; sKVOut[key_base + group][d0 + 1] = gv_acc[nt][1];
      sKVOut[key_base + group + 8][d0 + 0] = gv_acc[nt][2]; sKVOut[key_base + group + 8][d0 + 1] = gv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    for (int r = 0; r < 16; ++r) {
      const int kj = key_base + r;
      if (kj < L) {
        const float v = sKVOut[kj][lane];
        grad_qkv[static_cast<int64_t>(sm.sTok[kj]) * 768 + 512 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_gv = __fadd_rn(sum_gv, v);
      }
    }
  }
  if (db_qkv_out != nullptr) {
    __syncthreads();
    sm.sOut[0][warp][lane] = sum_gq;
    sm.sOut[0][kWarps + warp][lane] = sum_gk;
    __syncthreads();
    if (warp == 0) {
      float tq = 0.0f, tk = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        tq = __fadd_rn(tq, sm.sOut[0][w][lane]);
        tk = __fadd_rn(tk, sm.sOut[0][kWarps + w][lane]);
      }
      atomicAdd(&db_qkv_out[h * 32 + lane], tq);
      atomicAdd(&db_qkv_out[256 + h * 32 + lane], tk);
    }
    __syncthreads();
    sm.sOut[0][warp][lane] = sum_gv;
    __syncthreads();
    if (warp == 0) {
      float tv = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        tv = __fadd_rn(tv, sm.sOut[0][w][lane]);
      }
      atomicAdd(&db_qkv_out[512 + h * 32 + lane], tv);
    }
  }
}

template <int kTiles>
__global__ void __launch_bounds__(64 * kTiles, (kTiles == 1 ? 5 : 3))
c_attn_b2_tf32_keyowner_stats_static_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord) {
  __shared__ CB2KeyOwnerStatsSmem<kTiles> sm;
  c_attn_b2_tf32_keyowner_stats_body<kTiles>(
      sm, qkv, grad_out, log_cutoff, stats, u_qkv, u_log_cutoff, has_u_bias,
      row_ptr, csr_edges, center_order, grad_qkv, grad_grad_out, grad_bias8, db_qkv_out, n_nodes, start_ord);
}

template <int kTiles>
__global__ void __launch_bounds__(64 * kTiles, (kTiles == 1 ? 3 : (kTiles == 2 ? 2 : 1)))
c_attn_b2_tf32_keyowner_stats_dyn_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_bias8,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord) {
  extern __shared__ char dyn_bytes[];
  auto& sm = *reinterpret_cast<CB2KeyOwnerStatsSmem<kTiles>*>(dyn_bytes);
  c_attn_b2_tf32_keyowner_stats_body<kTiles>(
      sm, qkv, grad_out, log_cutoff, stats, u_qkv, u_log_cutoff, has_u_bias,
      row_ptr, csr_edges, center_order, grad_qkv, grad_grad_out, grad_bias8, db_qkv_out, n_nodes, start_ord);
}

inline void ensure_b2_tf32_stats_dyn_smem(int dev) {
  static bool configured[16] = {};
  if (dev >= 0 && dev < 16 && !configured[dev]) {
    cudaFuncSetAttribute(
        c_attn_b2_tf32_keyowner_stats_dyn_kernel<2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(CB2KeyOwnerStatsSmem<2>)));
    cudaFuncSetAttribute(
        c_attn_b2_tf32_keyowner_stats_dyn_kernel<4>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(CB2KeyOwnerStatsSmem<4>)));
    configured[dev] = true;
  }
}

__global__ void __launch_bounds__(128, 3) c_attn_b2_tf32_stream_stage1_stats_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ log_cutoff,
    const float2* __restrict__ stats,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ dots_buf,  // [n_gt128 * 8 * max_len * 3]
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord,
    int max_len) {
  __shared__ uint32_t sK[32][33];
  __shared__ uint32_t sUK[32][33];
  __shared__ uint32_t sV[32][33];
  __shared__ uint32_t sUV[32][33];
  __shared__ uint32_t sStage[4][16][33];
  __shared__ int sQTok[64];
  __shared__ int sTok[32];
  __shared__ float sBias[32];
  __shared__ float sUB[32];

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
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);
  const int t_q0 = r0_ok ? sQTok[q_local_base + group] : -1;
  const int t_q1 = r1_ok ? sQTok[q_local_base + group + 8] : -1;
  const float2 st0 = (t_q0 >= 0) ? stats[static_cast<int64_t>(t_q0) * 8 + h] : make_float2(0.f, 1.f);
  const float2 st1 = (t_q1 >= 0) ? stats[static_cast<int64_t>(t_q1) * 8 + h] : make_float2(0.f, 1.f);

  uint32_t fragQ[4][4] = {}, fragUQ[4][4] = {}, fragG[4][4] = {};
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
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragUQ);
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int tok = (q_base + r < L) ? sQTok[q_local_base + r] : -1;
      sStage[warp][r][lane] = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncwarp(e113_mma::kFullWarpMask);
    e113_mma::load_frag_a_16x32(sStage[warp], 0, group, t, fragG);
  }

  // Pass A: compute dot_pa, dot_pdp
  float dot_pa0 = 0.f, dot_pa1 = 0.f, dot_pdp0 = 0.f, dot_pdp1 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; sUB[tid] = 0.0f; }
        else {
          const int e = csr_edges[row_start + k_idx - 1];
          sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
        }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; sUB[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      if (tk >= 0) {
        const int64_t b0 = static_cast<int64_t>(tk) * 768 + h * 32 + lane;
        sK[j][lane]  = e113_mma::to_tf32_bits(qkv[b0 + 256]);
        sUK[j][lane] = e113_mma::to_tf32_bits(u_qkv[b0 + 256]);
        sV[j][lane]  = e113_mma::to_tf32_bits(qkv[b0 + 512]);
      } else {
        sK[j][lane] = 0u; sUK[j][lane] = 0u; sV[j][lane] = 0u;
      }
    }
    __syncthreads();
    if (q_base < L) {
      float s_acc[4][4] = {}, a_acc[4][4] = {}, dp_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragUQ, sK, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sUK, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragG, sV, 0, group, t, dp_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        if (r0_ok && col0 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][0], kAttnDivisor), sUB[jl + 0]);
          dot_pa0 = __fmaf_rn(pv, av, dot_pa0); dot_pdp0 = __fmaf_rn(pv, dp_acc[nt][0], dot_pdp0);
        }
        if (r0_ok && col1 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][1], kAttnDivisor), sUB[jl + 1]);
          dot_pa0 = __fmaf_rn(pv, av, dot_pa0); dot_pdp0 = __fmaf_rn(pv, dp_acc[nt][1], dot_pdp0);
        }
        if (r1_ok && col0 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][2], kAttnDivisor), sUB[jl + 0]);
          dot_pa1 = __fmaf_rn(pv, av, dot_pa1); dot_pdp1 = __fmaf_rn(pv, dp_acc[nt][2], dot_pdp1);
        }
        if (r1_ok && col1 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][3], kAttnDivisor), sUB[jl + 1]);
          dot_pa1 = __fmaf_rn(pv, av, dot_pa1); dot_pdp1 = __fmaf_rn(pv, dp_acc[nt][3], dot_pdp1);
        }
      }
    }
    __syncthreads();
  }
  dot_pa0  = e113_mma::quad_reduce_sum(dot_pa0);
  dot_pa1  = e113_mma::quad_reduce_sum(dot_pa1);
  dot_pdp0 = e113_mma::quad_reduce_sum(dot_pdp0);
  dot_pdp1 = e113_mma::quad_reduce_sum(dot_pdp1);

  // Pass B: accumulate grad_G = JA @ V + P @ UV and dot_pr
  float dot_pr0 = 0.f, dot_pr1 = 0.f;
  float gg_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; sUB[tid] = 0.0f; }
        else {
          const int e = csr_edges[row_start + k_idx - 1];
          sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
        }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; sUB[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      if (tk >= 0) {
        const int64_t b0 = static_cast<int64_t>(tk) * 768 + h * 32 + lane;
        sK[j][lane]  = e113_mma::to_tf32_bits(qkv[b0 + 256]);
        sUK[j][lane] = e113_mma::to_tf32_bits(u_qkv[b0 + 256]);
        sV[j][lane]  = e113_mma::to_tf32_bits(qkv[b0 + 512]);
        sUV[j][lane] = e113_mma::to_tf32_bits(u_qkv[b0 + 512]);
      } else {
        sK[j][lane] = 0u; sUK[j][lane] = 0u; sV[j][lane] = 0u; sUV[j][lane] = 0u;
      }
    }
    __syncthreads();
    uint32_t fragJA[4][4], fragP[4][4];
    if (q_base < L) {
      float s_acc[4][4] = {}, a_acc[4][4] = {}, dp_acc[4][4] = {}, guv_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragUQ, sK, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sUK, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragG, sV, 0, group, t, dp_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragG, sUV, 0, group, t, guv_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        float ja0 = 0.f, ja1 = 0.f, ja2 = 0.f, ja3 = 0.f;
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        if (r0_ok && col0 < L) {
          p0 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][0], kAttnDivisor), sUB[jl + 0]), dpv = dp_acc[nt][0];
          ja0 = __fmul_rn(p0, __fsub_rn(av, dot_pa0));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp0, av)), __fmul_rn(dpv, dot_pa0)), guv_acc[nt][0]);
          dot_pr0 = __fmaf_rn(p0, rv, dot_pr0);
        }
        if (r0_ok && col1 < L) {
          p1 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][1], kAttnDivisor), sUB[jl + 1]), dpv = dp_acc[nt][1];
          ja1 = __fmul_rn(p1, __fsub_rn(av, dot_pa0));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp0, av)), __fmul_rn(dpv, dot_pa0)), guv_acc[nt][1]);
          dot_pr0 = __fmaf_rn(p1, rv, dot_pr0);
        }
        if (r1_ok && col0 < L) {
          p2 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][2], kAttnDivisor), sUB[jl + 0]), dpv = dp_acc[nt][2];
          ja2 = __fmul_rn(p2, __fsub_rn(av, dot_pa1));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp1, av)), __fmul_rn(dpv, dot_pa1)), guv_acc[nt][2]);
          dot_pr1 = __fmaf_rn(p2, rv, dot_pr1);
        }
        if (r1_ok && col1 < L) {
          p3 = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][3], kAttnDivisor), sUB[jl + 1]), dpv = dp_acc[nt][3];
          ja3 = __fmul_rn(p3, __fsub_rn(av, dot_pa1));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp1, av)), __fmul_rn(dpv, dot_pa1)), guv_acc[nt][3]);
          dot_pr1 = __fmaf_rn(p3, rv, dot_pr1);
        }
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(ja0), e113_mma::to_tf32_bits(ja1), e113_mma::to_tf32_bits(ja2), e113_mma::to_tf32_bits(ja3), group, t, fragJA[nt]);
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(p0), e113_mma::to_tf32_bits(p1), e113_mma::to_tf32_bits(p2), e113_mma::to_tf32_bits(p3), group, t, fragP[nt]);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      sK[lane][j]  = sV[j][lane];
      sUK[lane][j] = sUV[j][lane];
    }
    __syncthreads();
    if (q_base < L) {
      e113_mma::warp_mma_16x32_k32_acc(fragJA, sK, 0, group, t, gg_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragP, sUK, 0, group, t, gg_acc);
    }
    __syncthreads();
  }
  dot_pr0 = e113_mma::quad_reduce_sum(dot_pr0);
  dot_pr1 = e113_mma::quad_reduce_sum(dot_pr1);

  const int64_t dots_base = (static_cast<int64_t>(local_ord) * 8 + h) * max_len * 3;
  if (t == 0) {
    if (r0_ok) { dots_buf[dots_base + r0 * 3 + 0] = dot_pa0; dots_buf[dots_base + r0 * 3 + 1] = dot_pdp0; dots_buf[dots_base + r0 * 3 + 2] = dot_pr0; }
    if (r1_ok) { dots_buf[dots_base + r1 * 3 + 0] = dot_pa1; dots_buf[dots_base + r1 * 3 + 1] = dot_pdp1; dots_buf[dots_base + r1 * 3 + 2] = dot_pr1; }
  }

  // Pass C: accumulate grad_Q = ZS @ K + dS @ UK
  float gq_acc[4][4] = {};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sTok[tid] = c; sBias[tid] = 0.0f; sUB[tid] = 0.0f; }
        else {
          const int e = csr_edges[row_start + k_idx - 1];
          sTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
        }
      } else { sTok[tid] = -1; sBias[tid] = -INFINITY; sUB[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      const int tk = sTok[j];
      if (tk >= 0) {
        const int64_t b0 = static_cast<int64_t>(tk) * 768 + h * 32 + lane;
        sK[j][lane]  = e113_mma::to_tf32_bits(qkv[b0 + 256]);
        sUK[j][lane] = e113_mma::to_tf32_bits(u_qkv[b0 + 256]);
        sV[j][lane]  = e113_mma::to_tf32_bits(qkv[b0 + 512]);
        sUV[j][lane] = e113_mma::to_tf32_bits(u_qkv[b0 + 512]);
      } else {
        sK[j][lane] = 0u; sUK[j][lane] = 0u; sV[j][lane] = 0u; sUV[j][lane] = 0u;
      }
    }
    __syncthreads();
    uint32_t fragZS[4][4], fragDS[4][4];
    if (q_base < L) {
      float s_acc[4][4] = {}, a_acc[4][4] = {}, dp_acc[4][4] = {}, guv_acc[4][4] = {};
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sK, 0, group, t, s_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragUQ, sK, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragQ, sUK, 0, group, t, a_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragG, sV, 0, group, t, dp_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragG, sUV, 0, group, t, guv_acc);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int jl = nt * 8 + t * 2;
        const int col0 = tile_base + jl;
        const int col1 = col0 + 1;
        float zs0 = 0.f, zs1 = 0.f, zs2 = 0.f, zs3 = 0.f;
        float ds0 = 0.f, ds1 = 0.f, ds2 = 0.f, ds3 = 0.f;
        if (r0_ok && col0 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][0], kAttnDivisor), sBias[jl + 0]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][0], kAttnDivisor), sUB[jl + 0]), dpv = dp_acc[nt][0];
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp0, av)), __fmul_rn(dpv, dot_pa0)), guv_acc[nt][0]);
          zs0 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(rv, dot_pr0)), kAttnDivisor);
          ds0 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dpv, dot_pdp0)), kAttnDivisor);
        }
        if (r0_ok && col1 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][1], kAttnDivisor), sBias[jl + 1]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][1], kAttnDivisor), sUB[jl + 1]), dpv = dp_acc[nt][1];
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp0, av)), __fmul_rn(dpv, dot_pa0)), guv_acc[nt][1]);
          zs1 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(rv, dot_pr0)), kAttnDivisor);
          ds1 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dpv, dot_pdp0)), kAttnDivisor);
        }
        if (r1_ok && col0 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][2], kAttnDivisor), sBias[jl + 0]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][2], kAttnDivisor), sUB[jl + 0]), dpv = dp_acc[nt][2];
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp1, av)), __fmul_rn(dpv, dot_pa1)), guv_acc[nt][2]);
          zs2 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(rv, dot_pr1)), kAttnDivisor);
          ds2 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dpv, dot_pdp1)), kAttnDivisor);
        }
        if (r1_ok && col1 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_acc[nt][3], kAttnDivisor), sBias[jl + 1]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_acc[nt][3], kAttnDivisor), sUB[jl + 1]), dpv = dp_acc[nt][3];
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp1, av)), __fmul_rn(dpv, dot_pa1)), guv_acc[nt][3]);
          zs3 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(rv, dot_pr1)), kAttnDivisor);
          ds3 = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dpv, dot_pdp1)), kAttnDivisor);
        }
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(zs0), e113_mma::to_tf32_bits(zs1), e113_mma::to_tf32_bits(zs2), e113_mma::to_tf32_bits(zs3), group, t, fragZS[nt]);
        c_frag_to_a_frag_tf32(e113_mma::to_tf32_bits(ds0), e113_mma::to_tf32_bits(ds1), e113_mma::to_tf32_bits(ds2), e113_mma::to_tf32_bits(ds3), group, t, fragDS[nt]);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = warp; j < 32; j += 4) {
      sV[lane][j]  = sK[j][lane];
      sUV[lane][j] = sUK[j][lane];
    }
    __syncthreads();
    if (q_base < L) {
      e113_mma::warp_mma_16x32_k32_acc(fragZS, sV, 0, group, t, gq_acc);
      e113_mma::warp_mma_16x32_k32_acc(fragDS, sUV, 0, group, t, gq_acc);
    }
    __syncthreads();
  }

  if (q_base < L) {
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = gg_acc[nt][0]; sOut[group][d0 + 1] = gg_acc[nt][1];
      sOut[group + 8][d0 + 0] = gg_acc[nt][2]; sOut[group + 8][d0 + 1] = gg_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        grad_grad_out[(static_cast<int64_t>(sQTok[q_local_base + r]) * 8 + h) * 32 + lane] = sOut[r][lane];
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = gq_acc[nt][0]; sOut[group][d0 + 1] = gq_acc[nt][1];
      sOut[group + 8][d0 + 0] = gq_acc[nt][2]; sOut[group + 8][d0 + 1] = gq_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    float sum_gq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (q_base + r < L) {
        const float v = sOut[r][lane];
        grad_qkv[static_cast<int64_t>(sQTok[q_local_base + r]) * 768 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_gq = __fadd_rn(sum_gq, v);
      }
    }
    if (db_qkv_out != nullptr) {
      atomicAdd(&db_qkv_out[h * 32 + lane], sum_gq);
    }
  }
}

__global__ void __launch_bounds__(64, 5) c_attn_b2_tf32_stream_stage2_stats_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ u_qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ log_cutoff,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const float2* __restrict__ stats,
    const float* __restrict__ dots_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_bias8,
    float* __restrict__ db_qkv_out,
    int n_nodes,
    int start_ord,
    int max_len) {
  __shared__ uint32_t sStage[2][16][33];
  __shared__ uint32_t sM1[16][33];
  __shared__ uint32_t sM2[16][33];
  __shared__ uint32_t sQ_T[32][17];
  __shared__ uint32_t sUQ_T[32][17];
  __shared__ uint32_t sG_T[32][17];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[16];
  __shared__ float sBias[32];
  __shared__ float sUB[32];
  __shared__ float2 sQStats[16];
  __shared__ float sQDots[16][3];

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
  const int group = lane >> 2;
  const int t = lane & 3;
  const int key_local = warp * 16;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; sBias[tid] = 0.0f; sUB[tid] = 0.0f; }
      else {
        const int e = csr_edges[row_start + k_idx - 1];
        sKTok[tid] = n_nodes + e; sKEdge[tid] = e; sBias[tid] = log_cutoff[e]; sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
      }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; sBias[tid] = -INFINITY; sUB[tid] = 0.0f; }
  }
  __syncthreads();

  uint32_t fragK[2][4][2] = {}, fragV[2][4][2] = {}, fragUK[2][4][2] = {}, fragUV[2][4][2] = {};
  if (j_base + key_local < L) {
    auto load_kv_frag = [&](int offset_col, uint32_t dst[2][4][2], const float* src) {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int tk = (j_base + key_local + r < L) ? sKTok[key_local + r] : -1;
        sStage[warp][r][lane] = (tk >= 0) ? e113_mma::to_tf32_bits(src[static_cast<int64_t>(tk) * 768 + offset_col + h * 32 + lane]) : 0u;
      }
      __syncwarp(e113_mma::kFullWarpMask);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          dst[nt][ks][0] = sStage[warp][nt * 8 + group][ks * 8 + t];
          dst[nt][ks][1] = sStage[warp][nt * 8 + group][ks * 8 + 4 + t];
        }
      }
      __syncwarp(e113_mma::kFullWarpMask);
    };
    load_kv_frag(256, fragK, qkv);
    load_kv_frag(512, fragV, qkv);
    load_kv_frag(256, fragUK, u_qkv);
    load_kv_frag(512, fragUV, u_qkv);
  }
  __syncthreads();

  const int64_t dots_base = (static_cast<int64_t>(local_ord) * 8 + h) * max_len * 3;
  float gk_acc[4][4] = {};
  float gv_acc[4][4] = {};
  float bias_acc[2][2] = {};

  for (int q_base = 0; q_base < L; q_base += 16) {
    if (tid < 16) {
      const int qi = q_base + tid;
      const int tok = (qi < L) ? ((qi == 0) ? c : (n_nodes + csr_edges[row_start + qi - 1])) : -1;
      sQTok[tid] = tok;
      sQStats[tid] = (tok >= 0) ? stats[static_cast<int64_t>(tok) * 8 + h] : make_float2(0.f, 1.f);
      if (qi < L) {
        sQDots[tid][0] = dots_buf[dots_base + qi * 3 + 0];
        sQDots[tid][1] = dots_buf[dots_base + qi * 3 + 1];
        sQDots[tid][2] = dots_buf[dots_base + qi * 3 + 2];
      } else {
        sQDots[tid][0] = 0.f; sQDots[tid][1] = 0.f; sQDots[tid][2] = 0.f;
      }
    }
    __syncthreads();
    for (int r = warp; r < 16; r += 2) {
      const int tok = sQTok[r];
      sQ_T[lane][r]  = (tok >= 0) ? e113_mma::to_tf32_bits(qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
      sUQ_T[lane][r] = (tok >= 0) ? e113_mma::to_tf32_bits(u_qkv[static_cast<int64_t>(tok) * 768 + h * 32 + lane]) : 0u;
      sG_T[lane][r]  = (tok >= 0) ? e113_mma::to_tf32_bits(grad_out[(static_cast<int64_t>(tok) * 8 + h) * 32 + lane]) : 0u;
    }
    __syncthreads();

    if (j_base + key_local < L) {
      uint32_t fragQ[4][4], fragUQ[4][4], fragG[4][4];
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = ks * 8;
        fragQ[ks][0]  = sQ_T[d0 + t][group];  fragQ[ks][1]  = sQ_T[d0 + t][group + 8];
        fragQ[ks][2]  = sQ_T[d0 + 4 + t][group]; fragQ[ks][3] = sQ_T[d0 + 4 + t][group + 8];
        fragUQ[ks][0] = sUQ_T[d0 + t][group]; fragUQ[ks][1] = sUQ_T[d0 + t][group + 8];
        fragUQ[ks][2] = sUQ_T[d0 + 4 + t][group]; fragUQ[ks][3] = sUQ_T[d0 + 4 + t][group + 8];
        fragG[ks][0]  = sG_T[d0 + t][group];  fragG[ks][1]  = sG_T[d0 + t][group + 8];
        fragG[ks][2]  = sG_T[d0 + 4 + t][group]; fragG[ks][3] = sG_T[d0 + 4 + t][group + 8];
      }
      const bool r0_ok = (q_base + group < L);
      const bool r1_ok = (q_base + group + 8 < L);
      const float2 st0 = sQStats[group], st1 = sQStats[group + 8];
      const float pa0 = sQDots[group][0], pdp0 = sQDots[group][1], pr0 = sQDots[group][2];
      const float pa1 = sQDots[group + 8][0], pdp1 = sQDots[group + 8][1], pr1 = sQDots[group + 8][2];

      float ds_w[2][4] = {};
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float s_t[4] = {}, dp_t[4] = {}, a_t[4] = {}, guv_t[4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          e113_mma::mma_m16n8k8_tf32(s_t[0], s_t[1], s_t[2], s_t[3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3], fragK[nt][ks][0], fragK[nt][ks][1]);
          e113_mma::mma_m16n8k8_tf32(dp_t[0], dp_t[1], dp_t[2], dp_t[3],
              fragG[ks][0], fragG[ks][1], fragG[ks][2], fragG[ks][3], fragV[nt][ks][0], fragV[nt][ks][1]);
          e113_mma::mma_m16n8k8_tf32(a_t[0], a_t[1], a_t[2], a_t[3],
              fragUQ[ks][0], fragUQ[ks][1], fragUQ[ks][2], fragUQ[ks][3], fragK[nt][ks][0], fragK[nt][ks][1]);
          e113_mma::mma_m16n8k8_tf32(a_t[0], a_t[1], a_t[2], a_t[3],
              fragQ[ks][0], fragQ[ks][1], fragQ[ks][2], fragQ[ks][3], fragUK[nt][ks][0], fragUK[nt][ks][1]);
          e113_mma::mma_m16n8k8_tf32(guv_t[0], guv_t[1], guv_t[2], guv_t[3],
              fragG[ks][0], fragG[ks][1], fragG[ks][2], fragG[ks][3], fragUV[nt][ks][0], fragUV[nt][ks][1]);
        }
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        float ja0 = 0.f, ja1 = 0.f, ja2 = 0.f, ja3 = 0.f;
        float zv0 = 0.f, zv1 = 0.f, zv2 = 0.f, zv3 = 0.f;
        if (r0_ok && j_base + kl0 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_t[0], kAttnDivisor), sBias[kl0]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_t[0], kAttnDivisor), sUB[kl0]);
          ja0 = __fmul_rn(pv, __fsub_rn(av, pa0));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_t[0], av), __fmul_rn(pdp0, av)), __fmul_rn(dp_t[0], pa0)), guv_t[0]);
          zv0 = __fmul_rn(pv, __fsub_rn(rv, pr0));
          ds_w[nt][0] = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dp_t[0], pdp0)), kAttnDivisor);
        }
        if (r0_ok && j_base + kl1 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_t[1], kAttnDivisor), sBias[kl1]), st0.x)), st0.y);
          const float av = __fadd_rn(__fdiv_rn(a_t[1], kAttnDivisor), sUB[kl1]);
          ja1 = __fmul_rn(pv, __fsub_rn(av, pa0));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_t[1], av), __fmul_rn(pdp0, av)), __fmul_rn(dp_t[1], pa0)), guv_t[1]);
          zv1 = __fmul_rn(pv, __fsub_rn(rv, pr0));
          ds_w[nt][1] = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dp_t[1], pdp0)), kAttnDivisor);
        }
        if (r1_ok && j_base + kl0 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_t[2], kAttnDivisor), sBias[kl0]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_t[2], kAttnDivisor), sUB[kl0]);
          ja2 = __fmul_rn(pv, __fsub_rn(av, pa1));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_t[2], av), __fmul_rn(pdp1, av)), __fmul_rn(dp_t[2], pa1)), guv_t[2]);
          zv2 = __fmul_rn(pv, __fsub_rn(rv, pr1));
          ds_w[nt][2] = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dp_t[2], pdp1)), kAttnDivisor);
        }
        if (r1_ok && j_base + kl1 < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fadd_rn(__fdiv_rn(s_t[3], kAttnDivisor), sBias[kl1]), st1.x)), st1.y);
          const float av = __fadd_rn(__fdiv_rn(a_t[3], kAttnDivisor), sUB[kl1]);
          ja3 = __fmul_rn(pv, __fsub_rn(av, pa1));
          const float rv = __fadd_rn(__fsub_rn(__fsub_rn(__fmul_rn(dp_t[3], av), __fmul_rn(pdp1, av)), __fmul_rn(dp_t[3], pa1)), guv_t[3]);
          zv3 = __fmul_rn(pv, __fsub_rn(rv, pr1));
          ds_w[nt][3] = __fdiv_rn(__fmul_rn(pv, __fsub_rn(dp_t[3], pdp1)), kAttnDivisor);
        }
        sM1[group][kl0 + 0] = e113_mma::to_tf32_bits(ja0); sM1[group][kl0 + 1] = e113_mma::to_tf32_bits(ja1);
        sM1[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(ja2); sM1[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(ja3);

        bias_acc[nt][0] = __fadd_rn(bias_acc[nt][0], __fadd_rn(zv0, zv2));
        bias_acc[nt][1] = __fadd_rn(bias_acc[nt][1], __fadd_rn(zv1, zv3));
        sM2[group][kl0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(zv0, kAttnDivisor));
        sM2[group][kl0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(zv1, kAttnDivisor));
        sM2[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(__fdiv_rn(zv2, kAttnDivisor));
        sM2[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(__fdiv_rn(zv3, kAttnDivisor));
      }
      __syncwarp(e113_mma::kFullWarpMask);
      uint32_t fragJAT[2][4], fragZST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragJAT[ks][0] = sM1[i0 + t][key_local + group];     fragJAT[ks][1] = sM1[i0 + t][key_local + group + 8];
        fragJAT[ks][2] = sM1[i0 + 4 + t][key_local + group]; fragJAT[ks][3] = sM1[i0 + 4 + t][key_local + group + 8];
        fragZST[ks][0] = sM2[i0 + t][key_local + group];     fragZST[ks][1] = sM2[i0 + t][key_local + group + 8];
        fragZST[ks][2] = sM2[i0 + 4 + t][key_local + group]; fragZST[ks][3] = sM2[i0 + 4 + t][key_local + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gv_acc[nt][0], gv_acc[nt][1], gv_acc[nt][2], gv_acc[nt][3],
              fragJAT[ks][0], fragJAT[ks][1], fragJAT[ks][2], fragJAT[ks][3], sG_T[d_col][i0 + t], sG_T[d_col][i0 + 4 + t]);
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragZST[ks][0], fragZST[ks][1], fragZST[ks][2], fragZST[ks][3], sQ_T[d_col][i0 + t], sQ_T[d_col][i0 + 4 + t]);
        }
      }
      __syncwarp(e113_mma::kFullWarpMask);

      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        sM1[group][kl0 + 0] = e113_mma::to_tf32_bits(ds_w[nt][0]); sM1[group][kl0 + 1] = e113_mma::to_tf32_bits(ds_w[nt][1]);
        sM1[group + 8][kl0 + 0] = e113_mma::to_tf32_bits(ds_w[nt][2]); sM1[group + 8][kl0 + 1] = e113_mma::to_tf32_bits(ds_w[nt][3]);
      }
      __syncwarp(e113_mma::kFullWarpMask);
      uint32_t fragDST[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int i0 = ks * 8;
        fragDST[ks][0] = sM1[i0 + t][key_local + group];     fragDST[ks][1] = sM1[i0 + t][key_local + group + 8];
        fragDST[ks][2] = sM1[i0 + 4 + t][key_local + group]; fragDST[ks][3] = sM1[i0 + 4 + t][key_local + group + 8];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = nt * 8 + group;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int i0 = ks * 8;
          e113_mma::mma_m16n8k8_tf32(gk_acc[nt][0], gk_acc[nt][1], gk_acc[nt][2], gk_acc[nt][3],
              fragDST[ks][0], fragDST[ks][1], fragDST[ks][2], fragDST[ks][3], sUQ_T[d_col][i0 + t], sUQ_T[d_col][i0 + 4 + t]);
        }
      }
    }
    __syncthreads();
  }

  if (j_base + key_local < L) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float b0 = group8_reduce_sum(bias_acc[nt][0]);
      const float b1 = group8_reduce_sum(bias_acc[nt][1]);
      if (group == 0) {
        const int kl0 = key_local + nt * 8 + t * 2;
        const int kl1 = kl0 + 1;
        if (j_base + kl0 >= 1 && j_base + kl0 < L) grad_bias8[static_cast<int64_t>(sKEdge[kl0]) * 8 + h] = b0;
        if (j_base + kl1 >= 1 && j_base + kl1 < L) grad_bias8[static_cast<int64_t>(sKEdge[kl1]) * 8 + h] = b1;
      }
    }
    float (*sOut)[33] = reinterpret_cast<float (*)[33]>(sStage[warp]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = gk_acc[nt][0]; sOut[group][d0 + 1] = gk_acc[nt][1];
      sOut[group + 8][d0 + 0] = gk_acc[nt][2]; sOut[group + 8][d0 + 1] = gk_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    float sum_gk = 0.0f;
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        const float v = sOut[r][lane];
        grad_qkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 256 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_gk = __fadd_rn(sum_gk, v);
      }
    }
    __syncwarp(e113_mma::kFullWarpMask);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d0 = nt * 8 + t * 2;
      sOut[group][d0 + 0] = gv_acc[nt][0]; sOut[group][d0 + 1] = gv_acc[nt][1];
      sOut[group + 8][d0 + 0] = gv_acc[nt][2]; sOut[group + 8][d0 + 1] = gv_acc[nt][3];
    }
    __syncwarp(e113_mma::kFullWarpMask);
    float sum_gv = 0.0f;
    for (int r = 0; r < 16; ++r) {
      if (j_base + key_local + r < L) {
        const float v = sOut[r][lane];
        grad_qkv[static_cast<int64_t>(sKTok[key_local + r]) * 768 + 512 + h * 32 + lane] = v;
        if (db_qkv_out != nullptr) sum_gv = __fadd_rn(sum_gv, v);
      }
    }
    if (db_qkv_out != nullptr) {
      atomicAdd(&db_qkv_out[256 + h * 32 + lane], sum_gk);
      atomicAdd(&db_qkv_out[512 + h * 32 + lane], sum_gv);
    }
  }
}

}  // namespace e113_c_tf32
