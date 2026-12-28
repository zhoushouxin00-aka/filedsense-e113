#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace e113_mma {

constexpr unsigned kFullWarpMask = 0xffffffffu;

__device__ __forceinline__ uint32_t to_tf32_bits(float v) {
  uint32_t bits;
  asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(v));
  return bits;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Reduce max across the 4 threads (lane & 3 == 0..3) holding one query row in m16n8k8
__device__ __forceinline__ float quad_reduce_max(float v) {
  float o1 = __shfl_xor_sync(kFullWarpMask, v, 1);
  v = (v > o1) ? v : o1;
  float o2 = __shfl_xor_sync(kFullWarpMask, v, 2);
  v = (v > o2) ? v : o2;
  return v;
}

// Reduce sum across the 4 threads (lane & 3 == 0..3) holding one query row in m16n8k8
__device__ __forceinline__ float quad_reduce_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(kFullWarpMask, v, 1));
  v = __fadd_rn(v, __shfl_xor_sync(kFullWarpMask, v, 2));
  return v;
}

// Load A[16, 32] (stored as uint32_t tf32 bits with stride kStride) into warp registers fragA[4][4]
template <int kStride>
__device__ __forceinline__ void load_frag_a_16x32(
    const uint32_t sA[][kStride],
    int row_offset,
    int group,
    int tid_in_grp,
    uint32_t fragA[4][4]) {
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks * 8;
    fragA[ks][0] = sA[row_offset + group][k0 + tid_in_grp];
    fragA[ks][1] = sA[row_offset + group + 8][k0 + tid_in_grp];
    fragA[ks][2] = sA[row_offset + group][k0 + 4 + tid_in_grp];
    fragA[ks][3] = sA[row_offset + group + 8][k0 + 4 + tid_in_grp];
  }
}

// Accumulate C[16, 32] += A[16, 32] @ B_row[32, 32]^T
// B_row is stored as uint32_t tf32 bits [N_rows (>= b_row_offset + 32)][kStride]
template <int kStride>
__device__ __forceinline__ void warp_mma_16x32_k32_acc(
    const uint32_t fragA[4][4],
    const uint32_t sB_row[][kStride],
    int b_row_offset,
    int group,
    int tid_in_grp,
    float acc[4][4]) {
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col_n = b_row_offset + nt * 8 + group;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k0 = ks * 8;
      const uint32_t b0 = sB_row[col_n][k0 + tid_in_grp];
      const uint32_t b1 = sB_row[col_n][k0 + 4 + tid_in_grp];
      mma_m16n8k8_tf32(
          acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
          fragA[ks][0], fragA[ks][1], fragA[ks][2], fragA[ks][3],
          b0, b1);
    }
  }
}

// Accumulate D[32, 32] += M[16, 32]^T @ X[16, 32], where:
// - sM is [16][36] (rows = 16 queries, cols = 32 keys), accessed at sM[m_row_offset + 0..15][m_col_offset + 0..31]
// - sX_T is [32][20] or [32][36] transposed: sX_T[d][i] = tf32(X[i, d]) for d in 0..31, i in 0..15!
template <int kStrideXT>
__device__ __forceinline__ void warp_mma_32x32_k16_tn_acc(
    const uint32_t sM[][36],
    int m_row_offset,
    int m_col_offset,
    const uint32_t sX_T[][kStrideXT],
    int x_col_offset,
    int group,
    int tid_in_grp,
    float acc[2][4][4]) {
  #pragma unroll
  for (int kh = 0; kh < 2; ++kh) {
    const int key_base = m_col_offset + kh * 16;
    uint32_t fragA[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int i0 = m_row_offset + ks * 8;
      fragA[ks][0] = sM[i0 + tid_in_grp][key_base + group];
      fragA[ks][1] = sM[i0 + tid_in_grp][key_base + group + 8];
      fragA[ks][2] = sM[i0 + 4 + tid_in_grp][key_base + group];
      fragA[ks][3] = sM[i0 + 4 + tid_in_grp][key_base + group + 8];
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int d_col = nt * 8 + group;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int x0 = x_col_offset + ks * 8;
        const uint32_t b0 = sX_T[d_col][x0 + tid_in_grp];
        const uint32_t b1 = sX_T[d_col][x0 + 4 + tid_in_grp];
        mma_m16n8k8_tf32(
            acc[kh][nt][0], acc[kh][nt][1], acc[kh][nt][2], acc[kh][nt][3],
            fragA[ks][0], fragA[ks][1], fragA[ks][2], fragA[ks][3],
            b0, b1);
      }
    }
  }
}

}  // namespace e113_mma
