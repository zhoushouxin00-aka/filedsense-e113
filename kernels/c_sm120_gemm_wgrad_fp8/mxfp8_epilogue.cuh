#pragma once
// Shared SM120a OCP MXFP8 (e4m3 + ue8m0 block-32 along K) Epilogue Helpers.
//
// Canonical Pre-Quantized MXFP8 Layout for a logical [K, D] matrix (K_pad64 = (K + 63) & ~63):
//   - fp8 : uint8_t[K_pad64 / 64][D][64]  (row-major: out_row = k64 * D + d, 64 contiguous K bytes)
//   - sf  : uint8_t[K_pad64 / 32][D]      (row-major: sf[(k64 * 2 + k_half) * D + d] = ue8m0 scale)
//   - Tail rows K <= k < K_pad64 MUST be zero-filled so wgrad_pure_mxfp8 needs zero K-bounds checks.
//
// Every helper here is __device__ __forceinline__, 0 spills, 0 local memory, sm_120a PTX native.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sm120_mxfp8 {

__device__ __forceinline__ uint32_t max_u16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t bf16x4_to_e4m3x4(uint32_t bf_lo, uint32_t bf_hi, float inv_scale) {
  float f0 = __uint_as_float(bf_lo << 16) * inv_scale;
  float f1 = __uint_as_float(bf_lo & 0xffff0000u) * inv_scale;
  float f2 = __uint_as_float(bf_hi << 16) * inv_scale;
  float f3 = __uint_as_float(bf_hi & 0xffff0000u) * inv_scale;
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3), "f"(f2));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float f0, float f1, float f2, float f3, float inv_scale) {
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1 * inv_scale), "f"(f0 * inv_scale));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3 * inv_scale), "f"(f2 * inv_scale));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

// Compute OCP MXFP8 ue8m0 scale byte from BF16 absolute max (uint32_t in [0, 0x7fff])
__device__ __forceinline__ uint32_t bf16_amax_to_ue8m0(uint32_t amax_bf16) {
  uint32_t e = (amax_bf16 + 0x1fu) >> 7;
  return (e > 9u) ? min(e - 8u, 253u) : 1u;
}

// Compute OCP MXFP8 ue8m0 scale byte from FP32 absolute max
__device__ __forceinline__ uint32_t f32_amax_to_ue8m0(float amax_f32) {
  uint32_t bits = __float_as_uint(amax_f32) & 0x7fffffffu;
  uint32_t e = (bits + 0x001fffffu) >> 23;
  return (e > 9u) ? min(e - 8u, 253u) : 1u;
}

// Bank-conflict-free 64x64 uint16_t (BF16) staging offset:
// smem[r][c ^ ((r & 7) << 3)] (8192 bytes total)
__device__ __forceinline__ int swizzle64_bf16_col(int r, int c) {
  return c ^ ((r & 7) << 3);
}

// Quantize a 64(rows along K) x 64(cols along D) BF16 SMEM tile staged with swizzle64_bf16_col
// and emit directly to canonical MXFP8 global layout:
//   dst_fp8 : [K_pad64/64, D, 64]
//   dst_sf  : [K_pad64/32, D]
// Requires tid in [0, 127] (128 threads: k_half = tid >> 6, col = tid & 63).
// Caller MUST __syncthreads() before calling (after populating smem_bf16).
__device__ __forceinline__ void quant_store_64x64_bf16_smem(
    const uint16_t* __restrict__ smem_bf16,
    int tid128,
    int k64,
    int d0,
    int D,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf) {
  const int k_half = tid128 >> 6;      // 0 or 1
  const int col = tid128 & 63;         // 0..63
  const int kr0 = k_half * 32;
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int r0 = kr0 + i * 2 + 0;
    const int r1 = kr0 + i * 2 + 1;
    uint32_t lo = smem_bf16[r0 * 64 + (col ^ ((r0 & 7) << 3))];
    uint32_t hi = smem_bf16[r1 * 64 + (col ^ ((r1 & 7) << 3))];
    uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = max_u16x2(amax2, p & ABS_MASK);
  }
  uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
  uint32_t u = bf16_amax_to_ue8m0(amax);
  float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = bf16x4_to_e4m3x4(raw[0],  raw[1],  inv_s);
  q0.y = bf16x4_to_e4m3x4(raw[2],  raw[3],  inv_s);
  q0.z = bf16x4_to_e4m3x4(raw[4],  raw[5],  inv_s);
  q0.w = bf16x4_to_e4m3x4(raw[6],  raw[7],  inv_s);
  q1.x = bf16x4_to_e4m3x4(raw[8],  raw[9],  inv_s);
  q1.y = bf16x4_to_e4m3x4(raw[10], raw[11], inv_s);
  q1.z = bf16x4_to_e4m3x4(raw[12], raw[13], inv_s);
  q1.w = bf16x4_to_e4m3x4(raw[14], raw[15], inv_s);

  const int gd = d0 + col;
  if (gd < D) {
    const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(gd);
    uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
    *reinterpret_cast<uint4*>(out_p + 0)  = q0;
    *reinterpret_cast<uint4*>(out_p + 16) = q1;
    dst_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(gd)] =
        static_cast<uint8_t>(u);
  }
}

// Same as above, but for 256 threads operating on a 64(K) x 128(D) tile (2 x 64x64 blocks side by side):
// smem_bf16 layout: block 0 (cols 0..63) at offset 0 (4096 uint16s), block 1 (cols 64..127) at offset 4096.
__device__ __forceinline__ void quant_store_64x128_bf16_smem(
    const uint16_t* __restrict__ smem_bf16,
    int tid256,
    int k64,
    int d0,
    int D,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf) {
  const int blk = tid256 >> 7;        // 0 or 1
  const int tid128 = tid256 & 127;
  quant_store_64x64_bf16_smem(
      smem_bf16 + blk * 4096, tid128, k64, d0 + blk * 64, D, dst_fp8, dst_sf);
}

// Same as above, for 256 threads operating on a 128(K) x 64(D) tile (2 x 64x64 blocks stacked in K):
// smem_bf16 layout: k-block 0 (rows 0..63) at offset 0, k-block 1 (rows 64..127) at offset 4096.
__device__ __forceinline__ void quant_store_128x64_bf16_smem(
    const uint16_t* __restrict__ smem_bf16,
    int tid256,
    int k64_base,
    int K_pad64,
    int d0,
    int D,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf) {
  const int kblk = tid256 >> 7;       // 0 or 1
  const int tid128 = tid256 & 127;
  const int k64 = k64_base + kblk;
  if (k64 * 64 < K_pad64) {
    quant_store_64x64_bf16_smem(
        smem_bf16 + kblk * 4096, tid128, k64, d0, D, dst_fp8, dst_sf);
  }
}

}  // namespace sm120_mxfp8
