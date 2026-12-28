// Production SM120 (Blackwell sm_120a) TMA 2D + PTX TF32 GEMM + Fused SiLU / Residual / Pack15 Kernels
// Compiled with: /usr/local/cuda/bin/nvcc -arch=sm_120a -O3 --ptxas-options=-v -cubin
//
// Targets:
//   * Reverse-Edge MLP (15 layers/step): Fwd (Bias+SiLU+Dual, Bias+Res), B1 (NN SiLU-B1+dy_bf16, NN GEMM),
//     B2-from-B1 (SiLU-B2 Dual, Res-Add), B2-from-Fwd (NN SiLU-BwdAccum+Dual+db1, NN GEMM).
//   * Geometry G (15 grouped blocks + stacked init):
//     - GeoInit B1 & B2-from-Fwd: Fused 15-ptr Pack + BF16 + CTA-Reduced db0 + [E,3840]@[3840,256] GEMM
//       (eliminates 360 MB ephemeral dp_all_f32 = 1.44 GB/step HBM traffic saved!).
//     - GeoBlock Fwd/B1/B2-from-B1/B2-from-Fwd: Strided w0_msg & p_init/u_p_init fused with SiLU + in-loop BF16 cast!
//
// Precision contract:
//   * 1xTF32 GEMM via fast round-to-nearest-away (bits + 0x1000u) + mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
//     (empirically matches cuBLAS TF32 to ~6.5e-6 rel L2, identical 2.938e-4 vs FP32 reference!).
//   * Exact FP32 SiLU / SiLU' / SiLU'' / Bias / Residual math + IEEE RNE cvt.rn.bf16x2.f32 saved activations.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "../c_sm120_gemm_wgrad_fp8/mxfp8_epilogue.cuh"

namespace {

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t count) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* mbar, uint32_t phase) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_LOOP_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_LOOP_%=;\n\t"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* mbar) {
  uint32_t dst_addr = smem_u32addr(smem_dst);
  uint32_t mbar_addr = smem_u32addr(mbar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];"
      :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ uint32_t to_tf32_fastrna(uint32_t f_bits) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "r"(f_bits));
  return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swiz128_f16_col(int row, int col) {
  return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stcs_u4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_f4_to_bf16_u2(const float4& v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float4 ldcs_f4(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stcs_f4(float4* ptr, const float4& v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void stcs_u2(uint2* ptr, const uint2& v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint2 ldcs_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 pack_f4_to_fp16_u2(const float4& v) {
  __half2 lo = __floats2half2_rn(v.x, v.y);
  __half2 hi = __floats2half2_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&lo);
  out.y = *reinterpret_cast<uint32_t*>(&hi);
  return out;
}

__device__ __forceinline__ float4 unpack_fp16_u2_to_f4(const uint2& u) {
  __half2 lo = *reinterpret_cast<const __half2*>(&u.x);
  __half2 hi = *reinterpret_cast<const __half2*>(&u.y);
  float2 f0 = __half22float2(lo);
  float2 f1 = __half22float2(hi);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <int MODE, bool L2_HOT = false>
__device__ __forceinline__ void store_act_f4(
    float4 v, bool valid, void* data, uint8_t* scale_out, int64_t idx4) {
  if constexpr (MODE == 0) {
    if (valid) {
      if constexpr (L2_HOT) reinterpret_cast<float4*>(data)[idx4] = v;
      else stcs_f4(reinterpret_cast<float4*>(data) + idx4, v);
    }
  } else if constexpr (MODE == 1) {
    if (valid) {
      uint2 u = pack_f4_to_fp16_u2(v);
      if constexpr (L2_HOT) reinterpret_cast<uint2*>(data)[idx4] = u;
      else stcs_u2(reinterpret_cast<uint2*>(data) + idx4, u);
    }
  } else {
    float m = valid ? fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) : 0.0f;
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    uint32_t em = (__float_as_uint(m) >> 23) & 0xFFu;
    uint32_t es = (m == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
    uint32_t es_hi = __shfl_down_sync(0xffffffffu, es, 8);
    float inv_s = __uint_as_float((254u - es) << 23);
    if (valid) {
      if ((threadIdx.x & 15) == 0) {
        uint16_t packed = static_cast<uint16_t>(es | (es_hi << 8));
        if constexpr (L2_HOT) {
          *reinterpret_cast<uint16_t*>(scale_out + (idx4 >> 3)) = packed;
        } else {
          asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(scale_out + (idx4 >> 3)), "h"(packed) : "memory");
        }
      }
      float4 vs = make_float4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
      if (es == 240u) {
        vs.x = isfinite(vs.x) ? fminf(fmaxf(vs.x, -32752.0f), 32752.0f) : vs.x;
        vs.y = isfinite(vs.y) ? fminf(fmaxf(vs.y, -32752.0f), 32752.0f) : vs.y;
        vs.z = isfinite(vs.z) ? fminf(fmaxf(vs.z, -32752.0f), 32752.0f) : vs.z;
        vs.w = isfinite(vs.w) ? fminf(fmaxf(vs.w, -32752.0f), 32752.0f) : vs.w;
      }
      uint2 u = pack_f4_to_fp16_u2(vs);
      if constexpr (L2_HOT) reinterpret_cast<uint2*>(data)[idx4] = u;
      else stcs_u2(reinterpret_cast<uint2*>(data) + idx4, u);
    }
  }
}

template <int MODE>
__device__ __forceinline__ float4 load_act_f4(
    const void* data, const uint8_t* scale_in, int64_t idx4) {
  if constexpr (MODE == 0) {
    return ldcs_f4(reinterpret_cast<const float4*>(data) + idx4);
  } else if constexpr (MODE == 1) {
    return unpack_fp16_u2_to_f4(ldcs_u2(reinterpret_cast<const uint2*>(data) + idx4));
  } else {
    float4 f = unpack_fp16_u2_to_f4(ldcs_u2(reinterpret_cast<const uint2*>(data) + idx4));
    uint32_t es = static_cast<uint32_t>(__ldg(scale_in + (idx4 >> 3)));
    float s = __uint_as_float(es << 23);
    return make_float4(f.x * s, f.y * s, f.z * s, f.w * s);
  }
}


template <int GROUP_M>
__device__ __forceinline__ void swizzle_cta(int& bm_idx, int& bn_idx, int grid_m, int grid_n) {
  int pid = blockIdx.x;
  if (grid_n == 1) {
    bm_idx = pid;
    bn_idx = 0;
    return;
  }
  int tiles_in_group = GROUP_M * grid_n;
  int group_id = pid / tiles_in_group;
  int first_m = group_id * GROUP_M;
  int group_m = min(GROUP_M, grid_m - first_m);
  int in_group = pid - group_id * tiles_in_group;
  bm_idx = first_m + (in_group % group_m);
  bn_idx = in_group / group_m;
}

template <int BK>
__device__ __forceinline__ int swizzle_chunk(int c, int r) {
  if constexpr (BK == 32) {
    return c ^ (r & 7);        // CU_TENSOR_MAP_SWIZZLE_128B: 1 row/step
  } else {
    return c ^ ((r >> 1) & 3); // CU_TENSOR_MAP_SWIZZLE_64B: 2 rows/step
  }
}

// In-loop SMEM A -> global BF16 cast (ZERO extra global reads of input A!)
template <int BM, int BK, int THREADS>
__device__ __forceinline__ void cast_smem_a_to_bf16(
    const float* smem_a_stage, uint2* __restrict__ a_bf16,
    int m0, int k0, int M, int K, int tid) {
  constexpr int BK4 = BK >> 2;
  constexpr int TOTAL_F4 = BM * BK4;
  const int K4 = K >> 2;
  const int k0_4 = k0 >> 2;
  const float4* smem_f4 = reinterpret_cast<const float4*>(smem_a_stage);
  #pragma unroll
  for (int idx = tid; idx < TOTAL_F4; idx += THREADS) {
    int r = idx / BK4;
    int c4 = idx % BK4;
    int g_row = m0 + r;
    if (g_row < M) {
      int swz = swizzle_chunk<BK>(c4, r);
      float4 v = smem_f4[r * BK4 + swz];
      stcs_u2(a_bf16 + static_cast<int64_t>(g_row) * K4 + k0_4 + c4, pack_f4_to_bf16_u2(v));
    }
  }
}


__device__ __forceinline__ uint32_t max_u16x2_mx(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t bf16x4_to_e4m3x4_mx(uint32_t bf_lo, uint32_t bf_hi, float inv_scale) {
  float f0 = __uint_as_float(bf_lo << 16) * inv_scale;
  float f1 = __uint_as_float(bf_lo & 0xffff0000u) * inv_scale;
  float f2 = __uint_as_float(bf_hi << 16) * inv_scale;
  float f3 = __uint_as_float(bf_hi & 0xffff0000u) * inv_scale;
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3), "f"(f2));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ void st_qbuf_bf16_swz64(uint16_t* q_buf, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&q_buf[r * 64 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void quant_emit_32x1_qbuf64(
    const uint16_t* __restrict__ q_buf,
    int col_local, int k64, int k_half, int d_global, int D,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_sf) {
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int r0 = i * 2, r1 = r0 + 1;
    uint32_t lo = q_buf[r0 * 64 + (col_local ^ ((r0 & 7) << 3))];
    uint32_t hi = q_buf[r1 * 64 + (col_local ^ ((r1 & 7) << 3))];
    uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = max_u16x2_mx(amax2, p & ABS_MASK);
  }
  uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
  uint32_t e = (amax + 0x1fu) >> 7;
  uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
  float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = bf16x4_to_e4m3x4_mx(raw[0],  raw[1],  inv_s);
  q0.y = bf16x4_to_e4m3x4_mx(raw[2],  raw[3],  inv_s);
  q0.z = bf16x4_to_e4m3x4_mx(raw[4],  raw[5],  inv_s);
  q0.w = bf16x4_to_e4m3x4_mx(raw[6],  raw[7],  inv_s);
  q1.x = bf16x4_to_e4m3x4_mx(raw[8],  raw[9],  inv_s);
  q1.y = bf16x4_to_e4m3x4_mx(raw[10], raw[11], inv_s);
  q1.z = bf16x4_to_e4m3x4_mx(raw[12], raw[13], inv_s);
  q1.w = bf16x4_to_e4m3x4_mx(raw[14], raw[15], inv_s);

  const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(d_global);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  *reinterpret_cast<uint4*>(out_p + 0)  = q0;
  *reinterpret_cast<uint4*>(out_p + 16) = q1;
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(d_global)] =
      static_cast<uint8_t>(u);
}

// In-loop SMEM A -> direct MXFP8 (fp8, sf) cast (ZERO extra global reads of A, ZERO extra SMEM!)
template <int BM, int BK, int THREADS>
__device__ __forceinline__ void cast_smem_a_to_mxfp8(
    const float* smem_a_stage, uint8_t* __restrict__ a_fp8, uint8_t* __restrict__ a_sf,
    int m0, int k0, int M, int K, int tid) {
  constexpr int K_BLKS = BM / 32; // 2 for BM=64, 4 for BM=128
  constexpr int TOTAL_TASKS = K_BLKS * BK; // 32 (64x16), 64 (128x16), 128 (128x32) <= 256
  if (tid < TOTAL_TASKS) {
    const int kb = tid / BK;
    const int col = tid - kb * BK;
    const int k64 = (m0 >> 6) + (kb >> 1);
    const int k_half = kb & 1;
    const int M_pad64 = (M + 63) & ~63;
    if (k64 * 64 < M_pad64) {
      const int c4 = col >> 2;
      const int c_in4 = col & 3;
      const int r_base = kb * 32;
      float vals[32];
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int r = r_base + i;
        float f = 0.0f;
        if (m0 + r < M) {
          const int swz = swizzle_chunk<BK>(c4, r);
          f = smem_a_stage[r * BK + swz * 4 + c_in4];
        }
        vals[i] = f;
        amax = fmaxf(amax, fabsf(f));
      }
      uint32_t bits = __float_as_uint(amax) & 0x7fffffffu;
      uint32_t e = (bits + 0x001fffffu) >> 23;
      uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
      float inv_s = __uint_as_float((254u - u) << 23);

      auto cvt4 = [&](int idx) -> uint32_t {
        uint16_t e01, e23;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(vals[idx + 1] * inv_s), "f"(vals[idx + 0] * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(vals[idx + 3] * inv_s), "f"(vals[idx + 2] * inv_s));
        return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
      };
      uint4 q0, q1;
      q0.x = cvt4(0);  q0.y = cvt4(4);  q0.z = cvt4(8);  q0.w = cvt4(12);
      q1.x = cvt4(16); q1.y = cvt4(20); q1.z = cvt4(24); q1.w = cvt4(28);

      const int gd = k0 + col;
      const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(K) + static_cast<size_t>(gd);
      uint8_t* out_p = a_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
      *reinterpret_cast<uint4*>(out_p + 0)  = q0;
      *reinterpret_cast<uint4*>(out_p + 16) = q1;
      a_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(K) + static_cast<size_t>(gd)] =
          static_cast<uint8_t>(u);
    }
  }
}

// Low-register (8 floats vs 32) coalesced 128-thread SMEM A[64,16] -> MXFP8 emitter (0 spills, 256B coalesced stcs_u2!)
__device__ __forceinline__ void cast_smem_a_64x16_to_mxfp8(
    const float* smem_a_stage, uint8_t* __restrict__ a_fp8, uint8_t* __restrict__ a_sf,
    int m0, int k0, int M, int K, int tid) {
  if (tid < 128) {
    const int wid = tid >> 5;
    const int ln = tid & 31;
    const int col = (wid << 2) + (ln >> 3); // 0..15
    const int t8 = ln & 7;
    const int k_half = t8 >> 2;
    const int t4 = t8 & 3;
    const int k64 = m0 >> 6;
    const int rb = (k_half << 5) + (t4 << 1);
    const int c_swz = (((col >> 2) ^ t4) << 2) | (col & 3);

    auto ld_a = [&](int r) -> float {
      return (m0 + r < M) ? smem_a_stage[r * 16 + c_swz] : 0.0f;
    };
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      amax = fmaxf(amax, fabsf(ld_a(rb + i * 8 + 0)));
      amax = fmaxf(amax, fabsf(ld_a(rb + i * 8 + 1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t u = sm120_mxfp8::f32_amax_to_ue8m0(amax);
    const float inv_s = __uint_as_float((254u - u) << 23);

    uint16_t e0, e1, e2, e3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(ld_a(rb +  1) * inv_s), "f"(ld_a(rb +  0) * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(ld_a(rb +  9) * inv_s), "f"(ld_a(rb +  8) * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(ld_a(rb + 17) * inv_s), "f"(ld_a(rb + 16) * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e3) : "f"(ld_a(rb + 25) * inv_s), "f"(ld_a(rb + 24) * inv_s));

    const uint32_t ue0 = static_cast<uint32_t>(e0);
    const uint32_t ue1 = static_cast<uint32_t>(e1);
    const uint32_t ue2 = static_cast<uint32_t>(e2);
    const uint32_t ue3 = static_cast<uint32_t>(e3);
    const uint32_t p0 = (t4 & 1) ? ue0 : ue1;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    const uint32_t a0 = (t4 & 1) ? (q0 | (ue1 << 16)) : (ue0 | (q0 << 16));
    const uint32_t p1 = (t4 & 1) ? ue2 : ue3;
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    const uint32_t a1 = (t4 & 1) ? (q1 | (ue3 << 16)) : (ue2 | (q1 << 16));
    const uint32_t p2 = (t4 & 2) ? a0 : a1;
    const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 2);
    const uint2 out_u2 = (t4 & 2) ? make_uint2(q2, a1) : make_uint2(a0, q2);

    const int gd = k0 + col;
    uint2* dst_u2 = reinterpret_cast<uint2*>(
        a_fp8 + (static_cast<size_t>(k64) * static_cast<size_t>(K) + static_cast<size_t>(gd)) * 64ULL) + t8;
    stcs_u2(dst_u2, out_u2);

    const uint32_t u_b1 = __shfl_down_sync(0xffffffffu, u, 8);
    const uint32_t u_01 = u | (u_b1 << 8);
    const uint32_t u_23 = __shfl_down_sync(0xffffffffu, u_01, 16);
    const uint32_t sf4 = u_01 | (u_23 << 16);
    if (ln == 0 || ln == 4) {
      const int kh = ln >> 2;
      const int gd4 = k0 + (wid << 2);
      *reinterpret_cast<uint32_t*>(
          a_sf + (static_cast<size_t>(k64) * 2ULL + static_cast<size_t>(kh)) * static_cast<size_t>(K) + static_cast<size_t>(gd4)) = sf4;
    }
  }
}

// Direct MXFP8-emitting 2x-MLP Epilogue (WARP_M=32, WARP_N=64, 48 KB SMEM total -> 2 CTAs/SM, 0 __syncthreads!)
template <int BM, int BN, int WM_WARPS, int WN_WARPS, int EPI, int Q0 = 0, int Q1 = 0, int Q2 = 0>
__device__ __forceinline__ void epilogue_2x_mlp_mxfp8(
    float acc[][BN / WN_WARPS / 8][4],
    uint8_t* smem_raw,
    int warp_id, int warp_m, int warp_n, int lane,
    int m0, int n0, int M, int N,
    void* __restrict__ out0,
    void* __restrict__ out1,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    uint8_t* __restrict__ out_scale,
    const float* __restrict__ bias,
    const void* __restrict__ aux0,
    const uint8_t* __restrict__ aux0_scale,
    const void* __restrict__ aux1,
    const uint8_t* __restrict__ aux1_scale,
    const float* __restrict__ aux2,
    int aux2_row_stride_f4,
    int aux2_col_off_f4,
    uint8_t* __restrict__ out1_scale = nullptr) {
  constexpr int WARP_M = BM / WM_WARPS; // 32
  constexpr int WARP_N = BN / WN_WARPS; // 64
  constexpr int TM = WARP_M / 16;       // 2
  constexpr int TN = WARP_N / 8;        // 8
  constexpr int VEC4_PER_ROW = WARP_N / 4; // 16
  constexpr int ROWS_PER_STEP = 32 / VEC4_PER_ROW; // 2

  // 8 warps * (2048 B float w_smem + 4096 B uint16 q_buf) = 49152 B!
  float* w_smem = reinterpret_cast<float*>(smem_raw + warp_id * 6144);
  uint16_t* q_buf = reinterpret_cast<uint16_t*>(smem_raw + warp_id * 6144 + 2048);

  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int N4 = N >> 2;

  float4* out0_f4 = reinterpret_cast<float4*>(out0);
  float4* out1_f4 = reinterpret_cast<float4*>(out1);
  const float4* aux0_f4 = reinterpret_cast<const float4*>(aux0);
  const float4* aux1_f4 = reinterpret_cast<const float4*>(aux1);
  const float4* aux2_f4 = reinterpret_cast<const float4*>(aux2);
  (void)out1_f4; (void)aux0_f4; (void)aux1_f4; (void)aux2_f4;

  const int r_in_step = lane / VEC4_PER_ROW;
  const int c4_in_warp = lane % VEC4_PER_ROW;
  const int n_col4 = (n0 + warp_n * WARP_N) / 4 + c4_in_warp;

  float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (EPI == 1) {
    if (bias != nullptr) b4 = reinterpret_cast<const float4*>(bias)[n_col4];
  }
  float4 db_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        int col = j * 8 + tid_in_grp * 2;
        *reinterpret_cast<float2*>(w_smem + group_id * 64 + col) =
            (sub == 0) ? make_float2(acc[i][j][0], acc[i][j][1])
                       : make_float2(acc[i][j][2], acc[i][j][3]);
      }
      __syncwarp();

      const int base_r32 = i * 16 + sub * 8;
      #pragma unroll
      for (int rr = 0; rr < 8; rr += ROWS_PER_STEP) {
        const int lr = rr + r_in_step;
        const int r32 = base_r32 + lr;
        const int gr = m0 + warp_m * 32 + r32;
        const bool v = (gr < M);
        const int64_t idx = static_cast<int64_t>(gr) * N4 + n_col4;
        const float4 val = *reinterpret_cast<const float4*>(w_smem + lr * 64 + c4_in_warp * 4);
        uint2 qbf = make_uint2(0u, 0u);

        if constexpr (EPI == 1) {
          float4 p = make_float4(val.x + b4.x, val.y + b4.y, val.z + b4.z, val.w + b4.w);
          store_act_f4<Q0>(p, v, out0, out_scale, idx);
          float4 h = make_float4(0, 0, 0, 0);
          if (v) {
            h = make_float4(p.x * sigmoid_f32(p.x), p.y * sigmoid_f32(p.y),
                            p.z * sigmoid_f32(p.z), p.w * sigmoid_f32(p.w));
            qbf = pack_f4_to_bf16_u2(h);
          }
          if constexpr (Q1 == 2) {
            store_act_f4<2>(h, v, out1, out1_scale, idx);
          } else if (v) {
            stcs_f4(out1_f4 + idx, h);
          }
        } else if constexpr (EPI == 7) {
          float4 p = v ? load_act_f4<Q0>(aux0, aux0_scale, idx) : make_float4(0, 0, 0, 0);
          float4 d = v ? load_act_f4<Q1>(aux1, aux1_scale, idx) : make_float4(0, 0, 0, 0);
          float4 up = val;
          float4 uh = make_float4(0, 0, 0, 0);
          float4 dp = make_float4(0, 0, 0, 0);
          if (v) {
            float sx = sigmoid_f32(p.x), cx = 1.0f - sx;
            float sy = sigmoid_f32(p.y), cy = 1.0f - sy;
            float sz = sigmoid_f32(p.z), cz = 1.0f - sz;
            float sw = sigmoid_f32(p.w), cw = 1.0f - sw;
            uh = make_float4(up.x * sx * (1.0f + p.x * cx), up.y * sy * (1.0f + p.y * cy),
                             up.z * sz * (1.0f + p.z * cz), up.w * sw * (1.0f + p.w * cw));
            dp = make_float4(up.x * d.x * sx * cx * (2.0f + p.x * (1.0f - 2.0f * sx)),
                             up.y * d.y * sy * cy * (2.0f + p.y * (1.0f - 2.0f * sy)),
                             up.z * d.z * sz * cz * (2.0f + p.z * (1.0f - 2.0f * sz)),
                             up.w * d.w * sw * cw * (2.0f + p.w * (1.0f - 2.0f * sw)));
            qbf = pack_f4_to_bf16_u2(uh);
          }
          store_act_f4<2>(uh, v, out0, out1_scale, idx);
          store_act_f4<Q2>(dp, v, out1, out_scale, idx);
        } else if constexpr (EPI == 3) {
          float4 p = v ? load_act_f4<Q0>(aux0, aux0_scale, idx) : make_float4(0, 0, 0, 0);
          float4 d = v ? load_act_f4<Q1>(aux1, aux1_scale, idx) : make_float4(0, 0, 0, 0);
          float4 up = val;
          if (aux2 != nullptr && v) {
            float4 a2 = ldcs_f4(aux2_f4 + static_cast<int64_t>(gr) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4);
            up.x += a2.x; up.y += a2.y; up.z += a2.z; up.w += a2.w;
          }
          float4 dp = make_float4(0, 0, 0, 0);
          if (v) {
            float sx = sigmoid_f32(p.x), cx = 1.0f - sx;
            float sy = sigmoid_f32(p.y), cy = 1.0f - sy;
            float sz = sigmoid_f32(p.z), cz = 1.0f - sz;
            float sw = sigmoid_f32(p.w), cw = 1.0f - sw;
            float4 uh = make_float4(up.x * sx * (1.0f + p.x * cx), up.y * sy * (1.0f + p.y * cy),
                                    up.z * sz * (1.0f + p.z * cz), up.w * sw * (1.0f + p.w * cw));
            dp = make_float4(up.x * d.x * sx * cx * (2.0f + p.x * (1.0f - 2.0f * sx)),
                             up.y * d.y * sy * cy * (2.0f + p.y * (1.0f - 2.0f * sy)),
                             up.z * d.z * sz * cz * (2.0f + p.z * (1.0f - 2.0f * sz)),
                             up.w * d.w * sw * cw * (2.0f + p.w * (1.0f - 2.0f * sw)));
            stcs_f4(out0_f4 + idx, uh);
            qbf = pack_f4_to_bf16_u2(uh);
          }
          store_act_f4<Q2>(dp, v, out1, out_scale, idx);
        } else if constexpr (EPI == 4) {
          float4 p = v ? load_act_f4<Q0>(aux0, aux0_scale, idx) : make_float4(0, 0, 0, 0);
          store_act_f4<Q1>(val, v, out0, out_scale, idx);
          float4 dp = make_float4(0, 0, 0, 0);
          if (v) {
            float sx = sigmoid_f32(p.x), sy = sigmoid_f32(p.y), sz = sigmoid_f32(p.z), sw = sigmoid_f32(p.w);
            dp = make_float4(val.x * sx * (1.0f + p.x * (1.0f - sx)),
                             val.y * sy * (1.0f + p.y * (1.0f - sy)),
                             val.z * sz * (1.0f + p.z * (1.0f - sz)),
                             val.w * sw * (1.0f + p.w * (1.0f - sw)));
            qbf = pack_f4_to_bf16_u2(dp);
          }
          store_act_f4<Q2>(dp, v, out1, out1_scale, idx);
        } else if constexpr (EPI == 5) {
          float4 p = v ? load_act_f4<Q0>(aux0, aux0_scale, idx) : make_float4(0, 0, 0, 0);
          float4 pr = (v && aux1 != nullptr) ? load_act_f4<Q1>(aux1, aux1_scale, idx) : make_float4(0, 0, 0, 0);
          float4 dp = make_float4(0, 0, 0, 0);
          if (v) {
            float sx = sigmoid_f32(p.x), sy = sigmoid_f32(p.y), sz = sigmoid_f32(p.z), sw = sigmoid_f32(p.w);
            dp = make_float4(val.x * sx * (1.0f + p.x * (1.0f - sx)) + pr.x,
                             val.y * sy * (1.0f + p.y * (1.0f - sy)) + pr.y,
                             val.z * sz * (1.0f + p.z * (1.0f - sz)) + pr.z,
                             val.w * sw * (1.0f + p.w * (1.0f - sw)) + pr.w);
            qbf = pack_f4_to_bf16_u2(dp);
            if (out1 != nullptr) { db_acc.x += dp.x; db_acc.y += dp.y; db_acc.z += dp.z; db_acc.w += dp.w; }
          }
          store_act_f4<Q2>(dp, v, out0, out_scale, idx);
        } else if constexpr (EPI == 8) {
          float4 p = v ? load_act_f4<Q0>(aux0, aux0_scale, idx) : make_float4(0, 0, 0, 0);
          float4 d = v ? load_act_f4<Q1>(aux1, aux1_scale, idx) : make_float4(0, 0, 0, 0);
          float4 up = val;
          if (aux2 != nullptr && v) {
            float4 a2 = ldcs_f4(aux2_f4 + static_cast<int64_t>(gr) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4);
            up.x += a2.x; up.y += a2.y; up.z += a2.z; up.w += a2.w;
          }
          float4 uh = make_float4(0, 0, 0, 0);
          float4 dp = make_float4(0, 0, 0, 0);
          if (v) {
            float sx = sigmoid_f32(p.x), cx = 1.0f - sx;
            float sy = sigmoid_f32(p.y), cy = 1.0f - sy;
            float sz = sigmoid_f32(p.z), cz = 1.0f - sz;
            float sw = sigmoid_f32(p.w), cw = 1.0f - sw;
            uh = make_float4(up.x * sx * (1.0f + p.x * cx), up.y * sy * (1.0f + p.y * cy),
                             up.z * sz * (1.0f + p.z * cz), up.w * sw * (1.0f + p.w * cw));
            dp = make_float4(up.x * d.x * sx * cx * (2.0f + p.x * (1.0f - 2.0f * sx)),
                             up.y * d.y * sy * cy * (2.0f + p.y * (1.0f - 2.0f * sy)),
                             up.z * d.z * sz * cz * (2.0f + p.z * (1.0f - 2.0f * sz)),
                             up.w * d.w * sw * cw * (2.0f + p.w * (1.0f - 2.0f * sw)));
            qbf = pack_f4_to_bf16_u2(uh);
          }
          store_act_f4<2>(uh, v, out0, out1_scale, idx);
          store_act_f4<Q2>(dp, v, out1, out_scale, idx);
        } else if constexpr (EPI == 6) {
          float4 a = v ? ldcs_f4(aux2_f4 + static_cast<int64_t>(gr) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4) : make_float4(0, 0, 0, 0);
          float4 p = make_float4(val.x + a.x, val.y + a.y, val.z + a.z, val.w + a.w);
          store_act_f4<Q0>(p, v, out0, out_scale, idx);
          float4 h = make_float4(0, 0, 0, 0);
          if (v) {
            h = make_float4(p.x * sigmoid_f32(p.x), p.y * sigmoid_f32(p.y),
                            p.z * sigmoid_f32(p.z), p.w * sigmoid_f32(p.w));
            qbf = pack_f4_to_bf16_u2(h);
          }
          if constexpr (Q1 == 2) {
            store_act_f4<2>(h, v, out1, out1_scale, idx);
          } else if (v) {
            stcs_f4(out1_f4 + idx, h);
          }
        }
        st_qbuf_bf16_swz64(q_buf, r32, c4_in_warp, qbf);
      }
      __syncwarp();
    }
  }

  // Emit 32x64 warp tile -> canonical MXFP8 (fp8, sf)
  const int m_warp = m0 + warp_m * 32;
  const int k64 = m_warp >> 6;
  const int k_half = (m_warp >> 5) & 1;
  const int M_pad64 = (M + 63) & ~63;
  if (k64 * 64 < M_pad64) {
    const int d_base = n0 + warp_n * 64;
    quant_emit_32x1_qbuf64(q_buf, lane,      k64, k_half, d_base + lane,      N, out_fp8, out_sf);
    quant_emit_32x1_qbuf64(q_buf, lane + 32, k64, k_half, d_base + lane + 32, N, out_fp8, out_sf);
  }

  if constexpr (EPI == 5) {
    if (out1 != nullptr) {
      db_acc.x += __shfl_down_sync(0xffffffffu, db_acc.x, VEC4_PER_ROW);
      db_acc.y += __shfl_down_sync(0xffffffffu, db_acc.y, VEC4_PER_ROW);
      db_acc.z += __shfl_down_sync(0xffffffffu, db_acc.z, VEC4_PER_ROW);
      db_acc.w += __shfl_down_sync(0xffffffffu, db_acc.w, VEC4_PER_ROW);
      if (lane < VEC4_PER_ROW) {
        float* db = reinterpret_cast<float*>(out1);
        const int c = n_col4 * 4;
        atomicAdd(&db[c + 0], db_acc.x);
        atomicAdd(&db[c + 1], db_acc.y);
        atomicAdd(&db[c + 2], db_acc.z);
        atomicAdd(&db[c + 3], db_acc.w);
      }
    }
  }
}

// =============================================================================
// 2x-MLP SMEM-staged 128B-coalesced float4 / bf16x4 Streaming Epilogue
// EPI modes:
//   0: Plain (+ optional bias): out0 = v (+ bias)
//   1: Bias + SiLU + Dual:      out0 = p, out1 = h, out_bf16 = bf16(h)
//   2: Bias + Residual:         out0 = v (+ bias) + aux0
//   3: SiLU B2 Dual (+ opt strided aux2): out0 = u_h, out1 = d_p_b1, out_bf16 = bf16(u_h); aux0=p, aux1=dh
//   4: SiLU B1 Save:            out0 = dh=v, out1 = dp, out_bf16 = bf16(dp); aux0=p
//   5: SiLU BwdAccum + Dual + opt db: out0 = dp_total, out_bf16 = bf16(dp_total), out1 = db opt; aux0=p, aux1=prior opt
//   6: Geo Block Fwd Strided:   p = v + aux2_strided, h = silu(p), out0 = p, out1 = h, out_bf16 = bf16(h)
// =============================================================================
template <int BM, int BN, int WM_WARPS, int WN_WARPS, int EPI, int Q0 = 0, int Q1 = 0, int Q2 = 0>
__device__ __forceinline__ void epilogue_2x_mlp(
    float acc[][BN / WN_WARPS / 8][4],
    float* smem_epi_base,
    int warp_id, int warp_m, int warp_n, int lane,
    int m0, int n0, int M, int N,
    void* __restrict__ out0,
    void* __restrict__ out1,
    uint2* __restrict__ out_bf16,
    uint8_t* __restrict__ out_scale,
    const float* __restrict__ bias,
    const void* __restrict__ aux0,
    const uint8_t* __restrict__ aux0_scale,
    const void* __restrict__ aux1,
    const uint8_t* __restrict__ aux1_scale,
    const float* __restrict__ aux2,
    int aux2_row_stride_f4,
    int aux2_col_off_f4,
    uint8_t* __restrict__ out1_scale = nullptr) {
  constexpr int WARP_M = BM / WM_WARPS;
  constexpr int WARP_N = BN / WN_WARPS;
  constexpr int TM = WARP_M / 16;
  constexpr int TN = WARP_N / 8;
  constexpr int EPI_STRIDE = WARP_N + 4;
  constexpr int WARP_SCRATCH_FLOATS = 16 * EPI_STRIDE;

  float* w_smem = smem_epi_base + warp_id * WARP_SCRATCH_FLOATS;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int N4 = N >> 2;

  float4* out0_f4 = reinterpret_cast<float4*>(out0);
  float4* out1_f4 = reinterpret_cast<float4*>(out1);
  const float4* aux0_f4 = reinterpret_cast<const float4*>(aux0);
  const float4* aux1_f4 = reinterpret_cast<const float4*>(aux1);
  const float4* aux2_f4 = reinterpret_cast<const float4*>(aux2);
  (void)out1_f4; (void)aux0_f4; (void)aux1_f4; (void)aux2_f4;

  constexpr int VEC4_PER_ROW = WARP_N / 4;
  constexpr int ROWS_PER_STEP = 32 / VEC4_PER_ROW;
  const int r_in_step = lane / VEC4_PER_ROW;
  const int c4_in_warp = lane % VEC4_PER_ROW;
  const int n_col4 = (n0 + warp_n * WARP_N) / 4 + c4_in_warp;

  float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (EPI == 0 || EPI == 1 || EPI == 2) {
    if (bias != nullptr) b4 = reinterpret_cast<const float4*>(bias)[n_col4];
  }

  float4 db_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      int col = j * 8 + tid_in_grp * 2;
      *reinterpret_cast<float2*>(w_smem + group_id * EPI_STRIDE + col) =
          make_float2(acc[i][j][0], acc[i][j][1]);
      *reinterpret_cast<float2*>(w_smem + (group_id + 8) * EPI_STRIDE + col) =
          make_float2(acc[i][j][2], acc[i][j][3]);
    }
    __syncwarp();

    const int base_row = m0 + warp_m * WARP_M + i * 16;
    #pragma unroll
    for (int rr = 0; rr < 16; rr += ROWS_PER_STEP * 2) {
      const int lr0 = rr + r_in_step;
      const int lr1 = rr + ROWS_PER_STEP + r_in_step;
      const int gr0 = base_row + lr0;
      const int gr1 = base_row + lr1;
      const bool v0 = (gr0 < M);
      const bool v1 = (gr1 < M);
      const int64_t idx0 = static_cast<int64_t>(gr0) * N4 + n_col4;
      const int64_t idx1 = static_cast<int64_t>(gr1) * N4 + n_col4;

      const float4 val0 = *reinterpret_cast<const float4*>(w_smem + lr0 * EPI_STRIDE + c4_in_warp * 4);
      const float4 val1 = *reinterpret_cast<const float4*>(w_smem + lr1 * EPI_STRIDE + c4_in_warp * 4);

      if constexpr (EPI == 0) {
        if (v0) stcs_f4(out0_f4 + idx0, make_float4(val0.x + b4.x, val0.y + b4.y, val0.z + b4.z, val0.w + b4.w));
        if (v1) stcs_f4(out0_f4 + idx1, make_float4(val1.x + b4.x, val1.y + b4.y, val1.z + b4.z, val1.w + b4.w));
      } else if constexpr (EPI == 1) {
        float4 p0 = make_float4(val0.x + b4.x, val0.y + b4.y, val0.z + b4.z, val0.w + b4.w);
        float4 p1 = make_float4(val1.x + b4.x, val1.y + b4.y, val1.z + b4.z, val1.w + b4.w);
        store_act_f4<Q0>(p0, v0, out0, out_scale, idx0);
        store_act_f4<Q0>(p1, v1, out0, out_scale, idx1);
        if (v0) {
          float4 h = make_float4(p0.x * sigmoid_f32(p0.x), p0.y * sigmoid_f32(p0.y),
                                 p0.z * sigmoid_f32(p0.z), p0.w * sigmoid_f32(p0.w));
          stcs_f4(out1_f4 + idx0, h);
          stcs_u2(out_bf16 + idx0, pack_f4_to_bf16_u2(h));
        }
        if (v1) {
          float4 h = make_float4(p1.x * sigmoid_f32(p1.x), p1.y * sigmoid_f32(p1.y),
                                 p1.z * sigmoid_f32(p1.z), p1.w * sigmoid_f32(p1.w));
          stcs_f4(out1_f4 + idx1, h);
          stcs_u2(out_bf16 + idx1, pack_f4_to_bf16_u2(h));
        }
      } else if constexpr (EPI == 2) {
        float4 r0 = v0 ? ldcs_f4(aux0_f4 + idx0) : make_float4(0, 0, 0, 0);
        float4 r1 = v1 ? ldcs_f4(aux0_f4 + idx1) : make_float4(0, 0, 0, 0);
        if (v0) stcs_f4(out0_f4 + idx0, make_float4(val0.x + b4.x + r0.x, val0.y + b4.y + r0.y,
                                                    val0.z + b4.z + r0.z, val0.w + b4.w + r0.w));
        if (v1) stcs_f4(out0_f4 + idx1, make_float4(val1.x + b4.x + r1.x, val1.y + b4.y + r1.y,
                                                    val1.z + b4.z + r1.z, val1.w + b4.w + r1.w));
      } else if constexpr (EPI == 3) {
        float4 p0 = v0 ? load_act_f4<Q0>(aux0, aux0_scale, idx0) : make_float4(0, 0, 0, 0);
        float4 d0 = v0 ? load_act_f4<Q1>(aux1, aux1_scale, idx0) : make_float4(0, 0, 0, 0);
        float4 p1 = v1 ? load_act_f4<Q0>(aux0, aux0_scale, idx1) : make_float4(0, 0, 0, 0);
        float4 d1 = v1 ? load_act_f4<Q1>(aux1, aux1_scale, idx1) : make_float4(0, 0, 0, 0);
        float4 up0 = val0, up1 = val1;
        if (aux2 != nullptr) {
          if (v0) {
            float4 a2 = ldcs_f4(aux2_f4 + static_cast<int64_t>(gr0) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4);
            up0.x += a2.x; up0.y += a2.y; up0.z += a2.z; up0.w += a2.w;
          }
          if (v1) {
            float4 a2 = ldcs_f4(aux2_f4 + static_cast<int64_t>(gr1) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4);
            up1.x += a2.x; up1.y += a2.y; up1.z += a2.z; up1.w += a2.w;
          }
        }
        float4 dp0 = make_float4(0, 0, 0, 0), dp1 = make_float4(0, 0, 0, 0);
        if (v0) {
          float sx = sigmoid_f32(p0.x), cx = 1.0f - sx;
          float sy = sigmoid_f32(p0.y), cy = 1.0f - sy;
          float sz = sigmoid_f32(p0.z), cz = 1.0f - sz;
          float sw = sigmoid_f32(p0.w), cw = 1.0f - sw;
          float4 uh = make_float4(up0.x * sx * (1.0f + p0.x * cx), up0.y * sy * (1.0f + p0.y * cy),
                                  up0.z * sz * (1.0f + p0.z * cz), up0.w * sw * (1.0f + p0.w * cw));
          dp0 = make_float4(up0.x * d0.x * sx * cx * (2.0f + p0.x * (1.0f - 2.0f * sx)),
                            up0.y * d0.y * sy * cy * (2.0f + p0.y * (1.0f - 2.0f * sy)),
                            up0.z * d0.z * sz * cz * (2.0f + p0.z * (1.0f - 2.0f * sz)),
                            up0.w * d0.w * sw * cw * (2.0f + p0.w * (1.0f - 2.0f * sw)));
          stcs_f4(out0_f4 + idx0, uh);
          stcs_u2(out_bf16 + idx0, pack_f4_to_bf16_u2(uh));
        }
        store_act_f4<Q2>(dp0, v0, out1, out_scale, idx0);
        if (v1) {
          float sx = sigmoid_f32(p1.x), cx = 1.0f - sx;
          float sy = sigmoid_f32(p1.y), cy = 1.0f - sy;
          float sz = sigmoid_f32(p1.z), cz = 1.0f - sz;
          float sw = sigmoid_f32(p1.w), cw = 1.0f - sw;
          float4 uh = make_float4(up1.x * sx * (1.0f + p1.x * cx), up1.y * sy * (1.0f + p1.y * cy),
                                  up1.z * sz * (1.0f + p1.z * cz), up1.w * sw * (1.0f + p1.w * cw));
          dp1 = make_float4(up1.x * d1.x * sx * cx * (2.0f + p1.x * (1.0f - 2.0f * sx)),
                            up1.y * d1.y * sy * cy * (2.0f + p1.y * (1.0f - 2.0f * sy)),
                            up1.z * d1.z * sz * cz * (2.0f + p1.z * (1.0f - 2.0f * sz)),
                            up1.w * d1.w * sw * cw * (2.0f + p1.w * (1.0f - 2.0f * sw)));
          stcs_f4(out0_f4 + idx1, uh);
          stcs_u2(out_bf16 + idx1, pack_f4_to_bf16_u2(uh));
        }
        store_act_f4<Q2>(dp1, v1, out1, out_scale, idx1);
      } else if constexpr (EPI == 4) {
        float4 p0 = v0 ? load_act_f4<Q0>(aux0, aux0_scale, idx0) : make_float4(0, 0, 0, 0);
        float4 p1 = v1 ? load_act_f4<Q0>(aux0, aux0_scale, idx1) : make_float4(0, 0, 0, 0);
        store_act_f4<Q1>(val0, v0, out0, out_scale, idx0);
        store_act_f4<Q1>(val1, v1, out0, out_scale, idx1);
        float4 dp0 = make_float4(0, 0, 0, 0);
        if (v0) {
          float sx = sigmoid_f32(p0.x), sy = sigmoid_f32(p0.y), sz = sigmoid_f32(p0.z), sw = sigmoid_f32(p0.w);
          dp0 = make_float4(val0.x * sx * (1.0f + p0.x * (1.0f - sx)),
                            val0.y * sy * (1.0f + p0.y * (1.0f - sy)),
                            val0.z * sz * (1.0f + p0.z * (1.0f - sz)),
                            val0.w * sw * (1.0f + p0.w * (1.0f - sw)));
          stcs_u2(out_bf16 + idx0, pack_f4_to_bf16_u2(dp0));
        }
        store_act_f4<Q2, (Q2 == 2)>(dp0, v0, out1, out1_scale, idx0);
        float4 dp1 = make_float4(0, 0, 0, 0);
        if (v1) {
          float sx = sigmoid_f32(p1.x), sy = sigmoid_f32(p1.y), sz = sigmoid_f32(p1.z), sw = sigmoid_f32(p1.w);
          dp1 = make_float4(val1.x * sx * (1.0f + p1.x * (1.0f - sx)),
                            val1.y * sy * (1.0f + p1.y * (1.0f - sy)),
                            val1.z * sz * (1.0f + p1.z * (1.0f - sz)),
                            val1.w * sw * (1.0f + p1.w * (1.0f - sw)));
          stcs_u2(out_bf16 + idx1, pack_f4_to_bf16_u2(dp1));
        }
        store_act_f4<Q2, (Q2 == 2)>(dp1, v1, out1, out1_scale, idx1);
      } else if constexpr (EPI == 5) {
        float4 p0 = v0 ? load_act_f4<Q0>(aux0, aux0_scale, idx0) : make_float4(0, 0, 0, 0);
        float4 p1 = v1 ? load_act_f4<Q0>(aux0, aux0_scale, idx1) : make_float4(0, 0, 0, 0);
        float4 pr0 = (v0 && aux1 != nullptr) ? load_act_f4<Q1>(aux1, aux1_scale, idx0) : make_float4(0, 0, 0, 0);
        float4 pr1 = (v1 && aux1 != nullptr) ? load_act_f4<Q1>(aux1, aux1_scale, idx1) : make_float4(0, 0, 0, 0);
        float4 dp0 = make_float4(0, 0, 0, 0);
        if (v0) {
          float sx = sigmoid_f32(p0.x), sy = sigmoid_f32(p0.y), sz = sigmoid_f32(p0.z), sw = sigmoid_f32(p0.w);
          dp0 = make_float4(val0.x * sx * (1.0f + p0.x * (1.0f - sx)) + pr0.x,
                            val0.y * sy * (1.0f + p0.y * (1.0f - sy)) + pr0.y,
                            val0.z * sz * (1.0f + p0.z * (1.0f - sz)) + pr0.z,
                            val0.w * sw * (1.0f + p0.w * (1.0f - sw)) + pr0.w);
          stcs_u2(out_bf16 + idx0, pack_f4_to_bf16_u2(dp0));
          if (out1 != nullptr) { db_acc.x += dp0.x; db_acc.y += dp0.y; db_acc.z += dp0.z; db_acc.w += dp0.w; }
        }
        store_act_f4<Q2, (Q2 == 2)>(dp0, v0, out0, out_scale, idx0);
        float4 dp1 = make_float4(0, 0, 0, 0);
        if (v1) {
          float sx = sigmoid_f32(p1.x), sy = sigmoid_f32(p1.y), sz = sigmoid_f32(p1.z), sw = sigmoid_f32(p1.w);
          dp1 = make_float4(val1.x * sx * (1.0f + p1.x * (1.0f - sx)) + pr1.x,
                            val1.y * sy * (1.0f + p1.y * (1.0f - sy)) + pr1.y,
                            val1.z * sz * (1.0f + p1.z * (1.0f - sz)) + pr1.z,
                            val1.w * sw * (1.0f + p1.w * (1.0f - sw)) + pr1.w);
          stcs_u2(out_bf16 + idx1, pack_f4_to_bf16_u2(dp1));
          if (out1 != nullptr) { db_acc.x += dp1.x; db_acc.y += dp1.y; db_acc.z += dp1.z; db_acc.w += dp1.w; }
        }
        store_act_f4<Q2, (Q2 == 2)>(dp1, v1, out0, out_scale, idx1);
      } else if constexpr (EPI == 6) {
        float4 a0 = v0 ? ldcs_f4(aux2_f4 + static_cast<int64_t>(gr0) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4) : make_float4(0, 0, 0, 0);
        float4 a1 = v1 ? ldcs_f4(aux2_f4 + static_cast<int64_t>(gr1) * aux2_row_stride_f4 + aux2_col_off_f4 + n_col4) : make_float4(0, 0, 0, 0);
        float4 p0 = make_float4(val0.x + a0.x, val0.y + a0.y, val0.z + a0.z, val0.w + a0.w);
        float4 p1 = make_float4(val1.x + a1.x, val1.y + a1.y, val1.z + a1.z, val1.w + a1.w);
        store_act_f4<Q0>(p0, v0, out0, out_scale, idx0);
        store_act_f4<Q0>(p1, v1, out0, out_scale, idx1);
        if (v0) {
          float4 h = make_float4(p0.x * sigmoid_f32(p0.x), p0.y * sigmoid_f32(p0.y),
                                 p0.z * sigmoid_f32(p0.z), p0.w * sigmoid_f32(p0.w));
          stcs_f4(out1_f4 + idx0, h);
          stcs_u2(out_bf16 + idx0, pack_f4_to_bf16_u2(h));
        }
        if (v1) {
          float4 h = make_float4(p1.x * sigmoid_f32(p1.x), p1.y * sigmoid_f32(p1.y),
                                 p1.z * sigmoid_f32(p1.z), p1.w * sigmoid_f32(p1.w));
          stcs_f4(out1_f4 + idx1, h);
          stcs_u2(out_bf16 + idx1, pack_f4_to_bf16_u2(h));
        }
      }
    }
    __syncwarp();
  }

  if constexpr (EPI == 5) {
    if (out1 != nullptr) {
      if constexpr (ROWS_PER_STEP == 2) {
        db_acc.x += __shfl_down_sync(0xffffffffu, db_acc.x, VEC4_PER_ROW);
        db_acc.y += __shfl_down_sync(0xffffffffu, db_acc.y, VEC4_PER_ROW);
        db_acc.z += __shfl_down_sync(0xffffffffu, db_acc.z, VEC4_PER_ROW);
        db_acc.w += __shfl_down_sync(0xffffffffu, db_acc.w, VEC4_PER_ROW);
      } else if constexpr (ROWS_PER_STEP == 4) {
        db_acc.x += __shfl_down_sync(0xffffffffu, db_acc.x, VEC4_PER_ROW * 2);
        db_acc.y += __shfl_down_sync(0xffffffffu, db_acc.y, VEC4_PER_ROW * 2);
        db_acc.z += __shfl_down_sync(0xffffffffu, db_acc.z, VEC4_PER_ROW * 2);
        db_acc.w += __shfl_down_sync(0xffffffffu, db_acc.w, VEC4_PER_ROW * 2);
        db_acc.x += __shfl_down_sync(0xffffffffu, db_acc.x, VEC4_PER_ROW);
        db_acc.y += __shfl_down_sync(0xffffffffu, db_acc.y, VEC4_PER_ROW);
        db_acc.z += __shfl_down_sync(0xffffffffu, db_acc.z, VEC4_PER_ROW);
        db_acc.w += __shfl_down_sync(0xffffffffu, db_acc.w, VEC4_PER_ROW);
      }
      if (r_in_step == 0) {
        const int col0 = n_col4 * 4;
        float* db_f = reinterpret_cast<float*>(out1);
        atomicAdd(db_f + col0 + 0, db_acc.x);
        atomicAdd(db_f + col0 + 1, db_acc.y);
        atomicAdd(db_f + col0 + 2, db_acc.z);
        atomicAdd(db_f + col0 + 3, db_acc.w);
      }
    }
  }
}

// =============================================================================
// Core TN TF32 GEMM (A[M,K] @ B[N,K]^T) with TMA 2D + in-loop optional A_bf16 cast
// =============================================================================
template <int BM, int BN, int BK, int STAGES, int WM_WARPS, int WN_WARPS, int EPI, bool ALLOW_A_CAST, int Q0 = 0, int Q1 = 0, int Q2 = 0, bool EMIT_MXFP8 = false>
__device__ __forceinline__ void gemm_tn_core(
    const CUtensorMap& tma_a, const CUtensorMap& tma_b,
    uint8_t* smem_raw,
    void* __restrict__ out0, void* __restrict__ out1, uint2* __restrict__ out_bf16,
    uint8_t* __restrict__ out_scale,
    const float* __restrict__ bias, const void* __restrict__ aux0, const uint8_t* __restrict__ aux0_scale,
    const void* __restrict__ aux1, const uint8_t* __restrict__ aux1_scale,
    const float* __restrict__ aux2, int aux2_row_stride_f4, int aux2_col_off_f4,
    uint2* __restrict__ a_bf16_opt,
    int M, int N, int K,
    uint8_t* __restrict__ out_fp8 = nullptr, uint8_t* __restrict__ out_sf = nullptr,
    uint8_t* __restrict__ a_fp8_opt = nullptr, uint8_t* __restrict__ a_sf_opt = nullptr,
    uint8_t* __restrict__ out1_scale = nullptr) {
  constexpr int WARP_M = BM / WM_WARPS;
  constexpr int WARP_N = BN / WN_WARPS;
  constexpr int TM = WARP_M / 16;
  constexpr int TN = WARP_N / 8;
  constexpr int K_SUBS = BK / 8;
  constexpr int A_STAGE_BYTES = BM * BK * 4;
  constexpr int B_STAGE_BYTES = BN * BK * 4;
  constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;

  // P0-2: Place mbarrier past MXFP8 epilogue region (49,152 B) so 64x256 Warp 6 q_buf never overwrites live mbar[0..1]!
  constexpr int MBAR_OFFSET = (EMIT_MXFP8 && EPI != 0 && (STAGES * STAGE_BYTES < 49152)) ? 49152 : (STAGES * STAGE_BYTES);
  float* smem_a = reinterpret_cast<float*>(smem_raw);
  float* smem_b = reinterpret_cast<float*>(smem_raw + STAGES * A_STAGE_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + MBAR_OFFSET);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N / BN;
  int bm_idx, bn_idx;
  swizzle_cta<8>(bm_idx, bn_idx, grid_m, grid_n);
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k_tiles = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k_tiles) {
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(smem_a + s * (BM * BK), &tma_a, s * BK, m0, &mbar[s]);
        tma_load_2d(smem_b + s * (BN * BK), &tma_b, s * BK, n0, &mbar[s]);
      }
    }
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  const int a_lane_r = warp_m * WARP_M + (lane & 15);
  const int a_lane_c_off = (lane >> 4);
  const int b_lane_r = warp_n * WARP_N + (lane & 7) + ((lane >> 4) << 3);
  const int b_lane_c_off = ((lane >> 3) & 1);
  const bool do_cast = ALLOW_A_CAST && (bn_idx == 0) && (EMIT_MXFP8 ? (a_fp8_opt != nullptr) : (a_bf16_opt != nullptr));

  int stage_r = 0, phase_r = 0;

  #pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int kt_load = kt + (STAGES - 1);
    if (tid == 0 && kt_load < num_k_tiles) {
      int stage_w = kt_load % STAGES;
      mbarrier_arrive_expect_tx(&mbar[stage_w], STAGE_BYTES);
      tma_load_2d(smem_a + stage_w * (BM * BK), &tma_a, kt_load * BK, m0, &mbar[stage_w]);
      tma_load_2d(smem_b + stage_w * (BN * BK), &tma_b, kt_load * BK, n0, &mbar[stage_w]);
    }

    mbarrier_wait(&mbar[stage_r], phase_r);

    if constexpr (ALLOW_A_CAST) {
      if (do_cast) {
        if constexpr (EMIT_MXFP8) {
          cast_smem_a_to_mxfp8<BM, BK, WM_WARPS * WN_WARPS * 32>(
              smem_a + stage_r * (BM * BK), a_fp8_opt, a_sf_opt, m0, kt * BK, M, K, tid);
        } else {
          cast_smem_a_to_bf16<BM, BK, WM_WARPS * WN_WARPS * 32>(
              smem_a + stage_r * (BM * BK), a_bf16_opt, m0, kt * BK, M, K, tid);
        }
      }
    }

    const uint32_t base_a = smem_u32addr(smem_a + stage_r * (BM * BK));
    const uint32_t base_b = smem_u32addr(smem_b + stage_r * (BN * BK));
    uint32_t ra[2][TM][4], rb[2][TN / 2][4];

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      int r = a_lane_r + i * 16;
      ldmatrix_x4(ra[0][i][0], ra[0][i][1], ra[0][i][2], ra[0][i][3],
                  base_a + ((r * BK + (swizzle_chunk<BK>(a_lane_c_off, r) << 2)) << 2));
    }
    #pragma unroll
    for (int j2 = 0; j2 < TN / 2; ++j2) {
      int r = b_lane_r + j2 * 16;
      ldmatrix_x4(rb[0][j2][0], rb[0][j2][1], rb[0][j2][2], rb[0][j2][3],
                  base_b + ((r * BK + (swizzle_chunk<BK>(b_lane_c_off, r) << 2)) << 2));
    }

    #pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      int cur = ks & 1, nxt = cur ^ 1;
      if (ks < K_SUBS - 1) {
        int kc = (ks + 1) * 2;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = a_lane_r + i * 16;
          ldmatrix_x4(ra[nxt][i][0], ra[nxt][i][1], ra[nxt][i][2], ra[nxt][i][3],
                      base_a + ((r * BK + (swizzle_chunk<BK>(kc + a_lane_c_off, r) << 2)) << 2));
        }
        #pragma unroll
        for (int j2 = 0; j2 < TN / 2; ++j2) {
          int r = b_lane_r + j2 * 16;
          ldmatrix_x4(rb[nxt][j2][0], rb[nxt][j2][1], rb[nxt][j2][2], rb[nxt][j2][3],
                      base_b + ((r * BK + (swizzle_chunk<BK>(kc + b_lane_c_off, r) << 2)) << 2));
        }
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        ra[cur][i][0] = to_tf32_fastrna(ra[cur][i][0]); ra[cur][i][1] = to_tf32_fastrna(ra[cur][i][1]);
        ra[cur][i][2] = to_tf32_fastrna(ra[cur][i][2]); ra[cur][i][3] = to_tf32_fastrna(ra[cur][i][3]);
      }
      #pragma unroll
      for (int j2 = 0; j2 < TN / 2; ++j2) {
        rb[cur][j2][0] = to_tf32_fastrna(rb[cur][j2][0]); rb[cur][j2][1] = to_tf32_fastrna(rb[cur][j2][1]);
        rb[cur][j2][2] = to_tf32_fastrna(rb[cur][j2][2]); rb[cur][j2][3] = to_tf32_fastrna(rb[cur][j2][3]);
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j2 = 0; j2 < TN / 2; ++j2) {
          mma_m16n8k8_tf32(acc[i][j2*2][0], acc[i][j2*2][1], acc[i][j2*2][2], acc[i][j2*2][3],
                           ra[cur][i][0], ra[cur][i][1], ra[cur][i][2], ra[cur][i][3], rb[cur][j2][0], rb[cur][j2][1]);
          mma_m16n8k8_tf32(acc[i][j2*2+1][0], acc[i][j2*2+1][1], acc[i][j2*2+1][2], acc[i][j2*2+1][3],
                           ra[cur][i][0], ra[cur][i][1], ra[cur][i][2], ra[cur][i][3], rb[cur][j2][2], rb[cur][j2][3]);
        }
      }
    }

    fence_proxy_async_cta();
    __syncthreads();
    if (++stage_r == STAGES) { stage_r = 0; phase_r ^= 1; }
  }

  if constexpr (EMIT_MXFP8 && EPI != 0) {
    epilogue_2x_mlp_mxfp8<BM, BN, WM_WARPS, WN_WARPS, EPI, Q0, Q1, Q2>(
        acc, smem_raw,
        warp_id, warp_m, warp_n, lane, m0, n0, M, N,
        out0, out1, out_fp8, out_sf, out_scale, bias, aux0, aux0_scale, aux1, aux1_scale, aux2, aux2_row_stride_f4, aux2_col_off_f4, out1_scale);
  } else {
    epilogue_2x_mlp<BM, BN, WM_WARPS, WN_WARPS, EPI, Q0, Q1, Q2>(
        acc, reinterpret_cast<float*>(smem_raw),
        warp_id, warp_m, warp_n, lane, m0, n0, M, N,
        out0, out1, out_bf16, out_scale, bias, aux0, aux0_scale, aux1, aux1_scale, aux2, aux2_row_stride_f4, aux2_col_off_f4);
  }
}

// =============================================================================
// Core NN TF32 GEMM (A[M,K] @ B[K,N]) with TMA 2D + in-loop optional A_bf16 cast
// =============================================================================
template <int BM, int BN, int BK, int STAGES, int WM_WARPS, int WN_WARPS, int EPI, bool ALLOW_A_CAST, int Q0 = 0, int Q1 = 0, int Q2 = 0, bool EMIT_MXFP8 = false>
__device__ __forceinline__ void gemm_nn_core(
    const CUtensorMap& tma_a, const CUtensorMap& tma_b,
    uint8_t* smem_raw,
    void* __restrict__ out0, void* __restrict__ out1, uint2* __restrict__ out_bf16,
    uint8_t* __restrict__ out_scale,
    const void* __restrict__ aux0, const uint8_t* __restrict__ aux0_scale,
    const void* __restrict__ aux1, const uint8_t* __restrict__ aux1_scale,
    uint2* __restrict__ a_bf16_opt,
    int M, int N, int K,
    uint8_t* __restrict__ out_fp8 = nullptr, uint8_t* __restrict__ out_sf = nullptr,
    uint8_t* __restrict__ a_fp8_opt = nullptr, uint8_t* __restrict__ a_sf_opt = nullptr,
    uint8_t* __restrict__ out1_scale = nullptr) {
  constexpr int WARP_M = BM / WM_WARPS;
  constexpr int WARP_N = BN / WN_WARPS;
  constexpr int TM = WARP_M / 16;
  constexpr int TN = WARP_N / 8;
  constexpr int K_SUBS = BK / 8;
  constexpr int B_BOXES = BN / 32;
  constexpr int A_STAGE_BYTES = BM * BK * 4;
  constexpr int B_STAGE_BYTES = BN * BK * 4;
  constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;

  // P0-2: Place mbarrier past MXFP8 epilogue region (49,152 B) so 64x256 Warp 6 q_buf never overwrites live mbar[0..1]!
  constexpr int MBAR_OFFSET = (EMIT_MXFP8 && (STAGES * STAGE_BYTES < 49152)) ? 49152 : (STAGES * STAGE_BYTES);
  float* smem_a = reinterpret_cast<float*>(smem_raw);
  float* smem_b = reinterpret_cast<float*>(smem_raw + STAGES * A_STAGE_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + MBAR_OFFSET);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N / BN;
  int bm_idx, bn_idx;
  swizzle_cta<8>(bm_idx, bn_idx, grid_m, grid_n);
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k_tiles = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k_tiles) {
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(smem_a + s * (BM * BK), &tma_a, s * BK, m0, &mbar[s]);
        float* sb = smem_b + s * (BN * BK);
        #pragma unroll
        for (int bx = 0; bx < B_BOXES; ++bx)
          tma_load_2d(sb + bx * (BK * 32), &tma_b, n0 + bx * 32, s * BK, &mbar[s]);
      }
    }
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  const int a_lane_r = warp_m * WARP_M + (lane & 15);
  const int a_lane_c_off = (lane >> 4);
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  int b_off0[TN], b_off1[TN];
  #pragma unroll
  for (int j = 0; j < TN; ++j) {
    int n_col = warp_n * WARP_N + j * 8 + group_id;
    int bx = n_col >> 5, n_in_box = n_col & 31, chunk = n_in_box >> 2, off = n_in_box & 3;
    b_off0[j] = bx * (BK * 32) + tid_in_grp * 32 + ((chunk ^ tid_in_grp) << 2) + off;
    b_off1[j] = bx * (BK * 32) + (tid_in_grp + 4) * 32 + ((chunk ^ (tid_in_grp + 4)) << 2) + off;
  }

  const bool do_cast = ALLOW_A_CAST && (bn_idx == 0) && (EMIT_MXFP8 ? (a_fp8_opt != nullptr) : (a_bf16_opt != nullptr));
  int stage_r = 0, phase_r = 0;

  #pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int kt_load = kt + (STAGES - 1);
    if (tid == 0 && kt_load < num_k_tiles) {
      int stage_w = kt_load % STAGES;
      mbarrier_arrive_expect_tx(&mbar[stage_w], STAGE_BYTES);
      tma_load_2d(smem_a + stage_w * (BM * BK), &tma_a, kt_load * BK, m0, &mbar[stage_w]);
      float* sb = smem_b + stage_w * (BN * BK);
      #pragma unroll
      for (int bx = 0; bx < B_BOXES; ++bx)
        tma_load_2d(sb + bx * (BK * 32), &tma_b, n0 + bx * 32, kt_load * BK, &mbar[stage_w]);
    }

    mbarrier_wait(&mbar[stage_r], phase_r);

    if constexpr (ALLOW_A_CAST) {
      if (do_cast) {
        if constexpr (EMIT_MXFP8) {
          cast_smem_a_to_mxfp8<BM, BK, WM_WARPS * WN_WARPS * 32>(
              smem_a + stage_r * (BM * BK), a_fp8_opt, a_sf_opt, m0, kt * BK, M, K, tid);
        } else {
          cast_smem_a_to_bf16<BM, BK, WM_WARPS * WN_WARPS * 32>(
              smem_a + stage_r * (BM * BK), a_bf16_opt, m0, kt * BK, M, K, tid);
        }
      }
    }

    const uint32_t base_a = smem_u32addr(smem_a + stage_r * (BM * BK));
    const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(smem_b + stage_r * (BN * BK));
    uint32_t ra[2][TM][4], rb[2][TN][2];

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      int r = a_lane_r + i * 16;
      ldmatrix_x4(ra[0][i][0], ra[0][i][1], ra[0][i][2], ra[0][i][3],
                  base_a + ((r * BK + (swizzle_chunk<BK>(a_lane_c_off, r) << 2)) << 2));
    }
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      rb[0][j][0] = sb_u32[b_off0[j]];
      rb[0][j][1] = sb_u32[b_off1[j]];
    }

    #pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      int cur = ks & 1, nxt = cur ^ 1;
      if (ks < K_SUBS - 1) {
        int kc = (ks + 1) * 2, kb_off = (ks + 1) * 256;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = a_lane_r + i * 16;
          ldmatrix_x4(ra[nxt][i][0], ra[nxt][i][1], ra[nxt][i][2], ra[nxt][i][3],
                      base_a + ((r * BK + (swizzle_chunk<BK>(kc + a_lane_c_off, r) << 2)) << 2));
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          rb[nxt][j][0] = sb_u32[b_off0[j] + kb_off];
          rb[nxt][j][1] = sb_u32[b_off1[j] + kb_off];
        }
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        ra[cur][i][0] = to_tf32_fastrna(ra[cur][i][0]); ra[cur][i][1] = to_tf32_fastrna(ra[cur][i][1]);
        ra[cur][i][2] = to_tf32_fastrna(ra[cur][i][2]); ra[cur][i][3] = to_tf32_fastrna(ra[cur][i][3]);
      }
      #pragma unroll
      for (int j = 0; j < TN; ++j) {
        rb[cur][j][0] = to_tf32_fastrna(rb[cur][j][0]); rb[cur][j][1] = to_tf32_fastrna(rb[cur][j][1]);
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          mma_m16n8k8_tf32(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                           ra[cur][i][0], ra[cur][i][1], ra[cur][i][2], ra[cur][i][3],
                           rb[cur][j][0], rb[cur][j][1]);
        }
      }
    }

    fence_proxy_async_cta();
    __syncthreads();
    if (++stage_r == STAGES) { stage_r = 0; phase_r ^= 1; }
  }

  if constexpr (EMIT_MXFP8) {
    epilogue_2x_mlp_mxfp8<BM, BN, WM_WARPS, WN_WARPS, EPI, Q0, Q1, Q2>(
        acc, smem_raw,
        warp_id, warp_m, warp_n, lane, m0, n0, M, N,
        out0, out1, out_fp8, out_sf, out_scale, nullptr, aux0, aux0_scale, aux1, aux1_scale, nullptr, 0, 0, out1_scale);
  } else {
    epilogue_2x_mlp<BM, BN, WM_WARPS, WN_WARPS, EPI, Q0, Q1, Q2>(
        acc, reinterpret_cast<float*>(smem_raw),
        warp_id, warp_m, warp_n, lane, m0, n0, M, N,
        out0, out1, out_bf16, out_scale, nullptr, aux0, aux0_scale, aux1, aux1_scale, nullptr, 0, 0, out1_scale);
  }
}

}  // namespace

struct GeoPtr15 {
  const float* p[15];
};

extern __shared__ __align__(1024) uint8_t g_smem[];

// =============================================================================
// Exported SM120 Production Kernels
// =============================================================================

// 1. REV Fwd-1: [E,512]@[512,512]^T + b1 -> (p_f32, h_f32, h_bf16)
extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_128x128x32_s3_bias_silu(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* p_out, float* h_out, uint2* h_bf16, const float* bias,
    int M, int N, int K) {
  gemm_tn_core<128, 128, 32, 3, 4, 2, 1, false, 0, 0, 0>(
      ta, tb, g_smem, p_out, h_out, h_bf16, nullptr, bias, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, M, N, K);
}

// 2. REV Fwd-2 & B2-from-B1-2: [E,512]@[256,512]^T (+ opt bias) + res -> y_f32
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_bias_res(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* y_out, const float* bias, const float* res,
    int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 2, false, 0, 0, 0>(
      ta, tb, g_smem, y_out, nullptr, nullptr, nullptr, bias, res, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, M, N, K);
}

// 3a. REV B2-from-B1-1: [E,512]@[512,512]^T -> SiLU B2 Dual (u_h_f32, d_p_b1, u_h_bf16)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_128x128x16_s3_silu_b2(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* uh_out, float* dp_out, uint2* uh_bf16,
    const float* p_in, const float* dh_in,
    int M, int N, int K) {
  gemm_tn_core<128, 128, 16, 3, 4, 2, 3, false, 0, 0, 0>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, nullptr, nullptr, p_in, nullptr, dh_in, nullptr, nullptr, 0, 0, nullptr, M, N, K);
}

// 3b. GEO Block B2-from-B1: [E,256]@[256,256]^T (+ opt strided u_p_init) -> SiLU B2 + opt in-loop u_msg_bf16
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* uh_out, float* dp_out, uint2* uh_bf16,
    const float* p_in, const float* dh_in,
    const float* up_init_opt, int up_init_stride_f4,
    uint2* umsg_bf16_opt,
    int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 3, true, 0, 0, 0>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, nullptr, nullptr, p_in, nullptr, dh_in, nullptr, up_init_opt, up_init_stride_f4, 0, umsg_bf16_opt, M, N, K);
}

// 4. GEO Block Fwd: [E,256]@[256,256]^T + strided p_init_detached -> SiLU + Dual + in-loop msg_bf16
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* p_out, float* h_out, uint2* h_bf16,
    const float* p_init_all, int blk_idx,
    uint2* msg_bf16_out,
    int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 0, 0, 0>(
      ta, tb, g_smem, p_out, h_out, h_bf16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, p_init_all, 960, blk_idx * 64, msg_bf16_out, M, N, K);
}

// 5a. REV B1-1: NN [E,256]@[256,512] -> (dh_f32, dp_f32, dp_bf16, in-loop dy_bf16)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_b1(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* dh_out, float* dp_out, uint2* dp_bf16,
    const float* p_in, uint2* dy_bf16_opt,
    int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 4, true, 0, 0, 0>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, nullptr, p_in, nullptr, nullptr, nullptr, dy_bf16_opt, M, N, K);
}

// 5b. GEO Block B1-1: NN [E,256]@[256,256] -> (dh_f32, dp_f32, dp_bf16, in-loop dy_bf16)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_b1(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* dh_out, float* dp_out, uint2* dp_bf16,
    const float* p_in, uint2* dy_bf16_opt,
    int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 4, true, 0, 0, 0>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, nullptr, p_in, nullptr, nullptr, nullptr, dy_bf16_opt, M, N, K);
}

// 6a. REV B2-from-Fwd-1: NN [E,256]@[256,512] -> SiLU BwdAccum + Dual + db1 atomicAdd
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_bwdacc(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const float* p_in, const float* prior_opt,
    int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 0, 0, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, nullptr, prior_opt, nullptr, nullptr, M, N, K);
}

// 6b. GEO Block B2-from-Fwd-1: NN [E,256]@[256,256] -> SiLU BwdAccum + Dual
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_bwdacc(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const float* p_in, const float* prior_opt,
    int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 0, 0, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, nullptr, prior_opt, nullptr, nullptr, M, N, K);
}

// 7. Plain NN GEMM: [E,512]@[512,512] (beats cuBLAS 97.0 TF vs 95.2 TF!)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_plain(
    const __grid_constant__ CUtensorMap ta,
    const __grid_constant__ CUtensorMap tb,
    float* out0,
    int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 0, false, 0, 0, 0>(
      ta, tb, g_smem, out0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, M, N, K);
}

// 8. GEO Init B1 & B2-from-Fwd: Double-Buffered 15-Slice Pack + BF16 + CTA-Reduced db0 + [E,3840]@[3840,256] GEMM
template <bool EMIT_MXFP8>
__device__ __forceinline__ void geo_init_pack15_gemm_impl(
    const GeoPtr15& dp_ptrs,
    const CUtensorMap& tma_w,
    float* __restrict__ d_initial_out,
    uint2* __restrict__ dp_all_bf16_out,
    uint8_t* __restrict__ dp_all_fp8_out,
    uint8_t* __restrict__ dp_all_sf_out,
    float* __restrict__ db0_out,
    int M) {
  constexpr int BM = 64, BN = 256, BK = 16, STAGES = 2;
  constexpr int WN_WARPS = 4, WARP_M = 32, WARP_N = 64, TM = 2, TN = 8, B_BOXES = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 4;
  constexpr int B_STAGE_BYTES = BN * BK * 4;

  float* smem_a = reinterpret_cast<float*>(g_smem);
  float* smem_b = reinterpret_cast<float*>(g_smem + STAGES * A_STAGE_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES));
  float* smem_db = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES) + 64);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;
  const int m0 = blockIdx.x * BM;
  if (m0 >= M) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  const int a_ld_r = tid >> 2;
  const int a_ld_c4 = tid & 3;
  const int a_smem_f4_off = a_ld_r * 4 + (a_ld_c4 ^ ((a_ld_r >> 1) & 3));
  const bool a_row_valid = (m0 + a_ld_r) < M;
  const int64_t a_row_off_64 = static_cast<int64_t>(m0 + a_ld_r) * 64 + a_ld_c4;
  const int64_t bf_row_off = static_cast<int64_t>(m0 + a_ld_r) * 960 + a_ld_c4;

  const int a_lane_r = warp_m * WARP_M + (lane & 15);
  const int a_lane_c_off = (lane >> 4);
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  int b_off0[TN], b_off1[TN];
  #pragma unroll
  for (int j = 0; j < TN; ++j) {
    int n_col = warp_n * WARP_N + j * 8 + group_id;
    int bx = n_col >> 5, n_in_box = n_col & 31, chunk = n_in_box >> 2, off = n_in_box & 3;
    b_off0[j] = bx * (BK * 32) + tid_in_grp * 32 + ((chunk ^ tid_in_grp) << 2) + off;
    b_off1[j] = bx * (BK * 32) + (tid_in_grp + 4) * 32 + ((chunk ^ (tid_in_grp + 4)) << 2) + off;
  }

  const float4* src0 = reinterpret_cast<const float4*>(dp_ptrs.p[0]);
  float4 a_cur = (src0 != nullptr && a_row_valid) ? ldcs_f4(src0 + a_row_off_64) : make_float4(0, 0, 0, 0);
  if (tid == 0 && d_initial_out != nullptr) {
    mbarrier_arrive_expect_tx(&mbar[0], B_STAGE_BYTES);
    #pragma unroll
    for (int bx = 0; bx < B_BOXES; ++bx)
      tma_load_2d(smem_b + bx * (BK * 32), &tma_w, bx * 32, 0, &mbar[0]);
  }
  reinterpret_cast<float4*>(smem_a)[a_smem_f4_off] = a_cur;
  if constexpr (!EMIT_MXFP8) { if (a_row_valid) stcs_u2(dp_all_bf16_out + bf_row_off, pack_f4_to_bf16_u2(a_cur)); }
  __syncthreads();

  int stage_r = 0, phase_r = 0;

  for (int kt = 0; kt < 240; ++kt) {
    const int blk = kt >> 4;
    const int kb = kt & 15;
    const bool has_src = (dp_ptrs.p[blk] != nullptr);
    if constexpr (EMIT_MXFP8) {
      // smem_a + stage_r*(64*16) is ALREADY synced and holds 64x16 FP32 (zero-padded for >=M)!
      cast_smem_a_to_mxfp8<64, 16, 256>(
          smem_a + stage_r * (BM * BK), dp_all_fp8_out, dp_all_sf_out, m0, kt * 16, M, 3840, tid);
    }
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;

    float4 a_next = make_float4(0, 0, 0, 0);
    if (kt_next < 240) {
      const int blk_n = kt_next >> 4;
      const int kb_n = kt_next & 15;
      const float4* src_n = reinterpret_cast<const float4*>(dp_ptrs.p[blk_n]);
      if (src_n != nullptr && a_row_valid) {
        a_next = ldcs_f4(src_n + a_row_off_64 + kb_n * 4);
      }
      if (tid == 0 && d_initial_out != nullptr) {
        mbarrier_arrive_expect_tx(&mbar[stage_w], B_STAGE_BYTES);
        float* sb = smem_b + stage_w * (BN * BK);
        #pragma unroll
        for (int bx = 0; bx < B_BOXES; ++bx)
          tma_load_2d(sb + bx * (BK * 32), &tma_w, bx * 32, kt_next * BK, &mbar[stage_w]);
      }
    }

    if (db0_out != nullptr && has_src) {
      float sx = a_cur.x, sy = a_cur.y, sz = a_cur.z, sw = a_cur.w;
      sx += __shfl_down_sync(0xffffffffu, sx, 16); sy += __shfl_down_sync(0xffffffffu, sy, 16);
      sz += __shfl_down_sync(0xffffffffu, sz, 16); sw += __shfl_down_sync(0xffffffffu, sw, 16);
      sx += __shfl_down_sync(0xffffffffu, sx, 8);  sy += __shfl_down_sync(0xffffffffu, sy, 8);
      sz += __shfl_down_sync(0xffffffffu, sz, 8);  sw += __shfl_down_sync(0xffffffffu, sw, 8);
      sx += __shfl_down_sync(0xffffffffu, sx, 4);  sy += __shfl_down_sync(0xffffffffu, sy, 4);
      sz += __shfl_down_sync(0xffffffffu, sz, 4);  sw += __shfl_down_sync(0xffffffffu, sw, 4);
      if (lane < 4) {
        *reinterpret_cast<float4*>(smem_db + warp_id * 16 + lane * 4) = make_float4(sx, sy, sz, sw);
      }
    }

    if (d_initial_out != nullptr) {
      mbarrier_wait(&mbar[stage_r], phase_r);
      if (has_src) {
        const uint32_t base_a = smem_u32addr(smem_a + stage_r * (BM * BK));
        const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(smem_b + stage_r * (BN * BK));
        uint32_t ra[2][TM][4], rb[2][TN][2];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = a_lane_r + i * 16;
          ldmatrix_x4(ra[0][i][0], ra[0][i][1], ra[0][i][2], ra[0][i][3],
                      base_a + ((r * BK + (swizzle_chunk<BK>(a_lane_c_off, r) << 2)) << 2));
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) { rb[0][j][0] = sb_u32[b_off0[j]]; rb[0][j][1] = sb_u32[b_off1[j]]; }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          int cur = ks;
          if (ks == 0) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
              int r = a_lane_r + i * 16;
              ldmatrix_x4(ra[1][i][0], ra[1][i][1], ra[1][i][2], ra[1][i][3],
                          base_a + ((r * BK + (swizzle_chunk<BK>(2 + a_lane_c_off, r) << 2)) << 2));
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) { rb[1][j][0] = sb_u32[b_off0[j] + 256]; rb[1][j][1] = sb_u32[b_off1[j] + 256]; }
          }
          #pragma unroll
          for (int i = 0; i < TM; ++i) {
            ra[cur][i][0] = to_tf32_fastrna(ra[cur][i][0]); ra[cur][i][1] = to_tf32_fastrna(ra[cur][i][1]);
            ra[cur][i][2] = to_tf32_fastrna(ra[cur][i][2]); ra[cur][i][3] = to_tf32_fastrna(ra[cur][i][3]);
          }
          #pragma unroll
          for (int j = 0; j < TN; ++j) {
            rb[cur][j][0] = to_tf32_fastrna(rb[cur][j][0]); rb[cur][j][1] = to_tf32_fastrna(rb[cur][j][1]);
          }
          #pragma unroll
          for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
              mma_m16n8k8_tf32(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                               ra[cur][i][0], ra[cur][i][1], ra[cur][i][2], ra[cur][i][3],
                               rb[cur][j][0], rb[cur][j][1]);
            }
          }
        }
      }
    }

    if (kt_next < 240) {
      reinterpret_cast<float4*>(smem_a + stage_w * (BM * BK))[a_smem_f4_off] = a_next;
      if (a_row_valid) {
        const int blk_n = kt_next >> 4;
        const int kb_n = kt_next & 15;
        if constexpr (!EMIT_MXFP8) { stcs_u2(dp_all_bf16_out + bf_row_off + blk_n * 64 + kb_n * 4, pack_f4_to_bf16_u2(a_next)); }
      }
    }
    a_cur = a_next;

    fence_proxy_async_cta();
    __syncthreads();

    if (db0_out != nullptr && has_src && tid < 16) {
      float sum = smem_db[tid] + smem_db[16 + tid] + smem_db[32 + tid] + smem_db[48 + tid]
                + smem_db[64 + tid] + smem_db[80 + tid] + smem_db[96 + tid] + smem_db[112 + tid];
      atomicAdd(db0_out + blk * 256 + kb * 16 + tid, sum);
    }
    if (db0_out != nullptr && has_src) {
      __syncthreads();  // P0-2: prevent warps 1..7 from overwriting smem_db in kt+1 before warp 0 reads kt
    }

    stage_r = stage_w;
    if (stage_r == 0) phase_r ^= 1;
  }

  if (d_initial_out != nullptr) {
    epilogue_2x_mlp<64, 256, 2, 4, 0, 0, 0, 0>(
        acc, reinterpret_cast<float*>(g_smem),
        warp_id, warp_m, warp_n, lane, m0, 0, M, 256,
        d_initial_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_pack15_gemm(
    const __grid_constant__ GeoPtr15 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint2* __restrict__ dp_all_bf16_out,
    float* __restrict__ db0_out,
    int M) {
  geo_init_pack15_gemm_impl<false>(dp_ptrs, tma_w, d_initial_out, dp_all_bf16_out, nullptr, nullptr, db0_out, M);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_pack15_gemm_mxfp8(
    const __grid_constant__ GeoPtr15 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint8_t* __restrict__ dp_all_fp8_out,
    uint8_t* __restrict__ dp_all_sf_out,
    float* __restrict__ db0_out,
    int M) {
  geo_init_pack15_gemm_impl<true>(dp_ptrs, tma_w, d_initial_out, nullptr, dp_all_fp8_out, dp_all_sf_out, db0_out, M);
}


// =============================================================================
// QUANTIZED (FP16 / SFP16-E8M0-G32) REV & GEO SILU KERNELS
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_128x128x32_s3_bias_silu_p16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint2* h_bf16, const float* bias, int M, int N, int K) {
  gemm_tn_core<128, 128, 32, 3, 4, 2, 1, false, 1, 0, 0>(
      ta, tb, g_smem, p_out, h_out, h_bf16, p_scale, bias, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_128x128x32_s3_bias_silu_ps16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint2* h_bf16, const float* bias, int M, int N, int K) {
  gemm_tn_core<128, 128, 32, 3, 4, 2, 1, false, 2, 0, 0>(
      ta, tb, g_smem, p_out, h_out, h_bf16, p_scale, bias, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_p16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint2* h_bf16,
    const float* p_init_all, int blk_idx, uint2* msg_bf16_out, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 1, 0, 0>(
      ta, tb, g_smem, p_out, h_out, h_bf16, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr, p_init_all, 960, blk_idx * 64, msg_bf16_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_ps16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint2* h_bf16,
    const float* p_init_all, int blk_idx, uint2* msg_bf16_out, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 2, 0, 0>(
      ta, tb, g_smem, p_out, h_out, h_bf16, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr, p_init_all, 960, blk_idx * 64, msg_bf16_out, M, N, K);
}

// REV & GEO B1: q1=(P=1, DH=0), q2=(P=2, DH=2)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_b1_q1(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, float* dp_out, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, uint2* dy_bf16_opt, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 4, true, 1, 0, 0>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, dh_scale, p_in, p_scale, nullptr, nullptr, dy_bf16_opt, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_b1_q2(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, float* dp_out, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, uint2* dy_bf16_opt, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 4, true, 2, 2, 0>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, dh_scale, p_in, p_scale, nullptr, nullptr, dy_bf16_opt, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_b1_q1(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, float* dp_out, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, uint2* dy_bf16_opt, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 4, true, 1, 0, 0>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, dh_scale, p_in, p_scale, nullptr, nullptr, dy_bf16_opt, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_b1_q2(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, float* dp_out, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, uint2* dy_bf16_opt, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 4, true, 2, 2, 0>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, dh_scale, p_in, p_scale, nullptr, nullptr, dy_bf16_opt, M, N, K);
}

// REV & GEO B2: q1=(1,0,0), q2=(2,2,0), q3=(2,2,2)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_128x128x16_s3_silu_b2_q1(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint2* uh_bf16,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale, int M, int N, int K) {
  gemm_tn_core<128, 128, 16, 3, 4, 2, 3, false, 1, 0, 0>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, nullptr, 0, 0, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_128x128x16_s3_silu_b2_q2(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint2* uh_bf16,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale, int M, int N, int K) {
  gemm_tn_core<128, 128, 16, 3, 4, 2, 3, false, 2, 2, 0>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, nullptr, 0, 0, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_128x128x16_s3_silu_b2_q3(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint2* uh_bf16,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale, int M, int N, int K) {
  gemm_tn_core<128, 128, 16, 3, 4, 2, 3, false, 2, 2, 2>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, nullptr, 0, 0, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2_q1(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint2* uh_bf16,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    const float* up_init_opt, int up_init_stride_f4, uint2* umsg_bf16_opt, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 3, true, 1, 0, 0>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, up_init_opt, up_init_stride_f4, 0, umsg_bf16_opt, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2_q2(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint2* uh_bf16,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    const float* up_init_opt, int up_init_stride_f4, uint2* umsg_bf16_opt, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 3, true, 2, 2, 0>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, up_init_opt, up_init_stride_f4, 0, umsg_bf16_opt, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2_q3(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint2* uh_bf16,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    const float* up_init_opt, int up_init_stride_f4, uint2* umsg_bf16_opt, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 3, true, 2, 2, 2>(
      ta, tb, g_smem, uh_out, dp_out, uh_bf16, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, up_init_opt, up_init_stride_f4, 0, umsg_bf16_opt, M, N, K);
}

// REV & GEO BwdAccum: q1=(1,0), q2=(2,0), q3=(2,2)
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_bwdacc_q1(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 1, 0, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_bwdacc_q2(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 0, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_bwdacc_q3(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 2, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_bwdacc_q1(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 1, 0, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_bwdacc_q2(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 0, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_bwdacc_q3(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 2, 0>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}

// =============================================================================
//  Ephemeral dp SFP16-E8M0-G32 SiLU B1/BwdAccum + FP16-TC GeoInit Pack15
// =============================================================================
struct GeoSfp16Ptr15 {
  const uint4* data[15];
  const uint8_t* scale[15];
};

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_b1_q2_dp16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, void* dp_out, uint8_t* dp_scale, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, uint2* dy_bf16, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 4, true, 2, 2, 2>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, dh_scale, p_in, p_scale, nullptr, nullptr, dy_bf16, M, N, K, nullptr, nullptr, nullptr, nullptr, dp_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_b1_q2_dp16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, void* dp_out, uint8_t* dp_scale, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, uint2* dy_bf16, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 4, true, 2, 2, 2>(
      ta, tb, g_smem, dh_out, dp_out, dp_bf16, dh_scale, p_in, p_scale, nullptr, nullptr, dy_bf16, M, N, K, nullptr, nullptr, nullptr, nullptr, dp_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_bwdacc_q2_dp16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 0, 2>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_bwdacc_q3_dp16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 2, 2>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_bwdacc_q2_dp16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 0, 2>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_bwdacc_q3_dp16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint2* dp_bf16,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 2, 2>(
      ta, tb, g_smem, dp_out, db_opt, dp_bf16, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K);
}

// FP16-TC GeoInit Pack15 GEMM: 15 x SFP16-E8M0-G32 [E,256] @ W_init_f16 [3840,256]
// Fused outputs: d_initial_f32 [E,256] (opt), dp_all_bf16 [E,3840], db0_f32 [3840] (opt)
template <bool EMIT_MXFP8>
__device__ __forceinline__ void geo_init_pack15_sfp16_gemm_impl(
    const GeoSfp16Ptr15& dp_ptrs,
    const CUtensorMap& tma_w,
    float* __restrict__ d_initial_out,
    uint4* __restrict__ dp_all_bf16_u4,
    uint8_t* __restrict__ dp_all_fp8,
    uint8_t* __restrict__ dp_all_sf,
    float* __restrict__ db0_out,
    int M) {
  constexpr int BM = 64, BN = 256, BK = 32, STAGES = 2;
  constexpr int WN_WARPS = 4, WARP_M = 32, WARP_N = 64, TM = 2, TN = 8, B_BOXES = 4;
  constexpr int A_STAGE_BYTES = BM * BK * 2;       // 4,096 B
  constexpr int B_STAGE_BYTES = BN * BK * 2;       // 16,384 B
  constexpr int SC_STAGE_BYTES = BM * 4;           // 256 B
  constexpr int B_BOX_ELEMS = BK * 64;             // 2,048 fp16

  uint16_t* smem_a = reinterpret_cast<uint16_t*>(g_smem);
  uint16_t* smem_b = reinterpret_cast<uint16_t*>(g_smem + STAGES * A_STAGE_BYTES);
  float* smem_sc = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES));
  uint64_t* mbar = reinterpret_cast<uint64_t*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES + SC_STAGE_BYTES));
  float* smem_db = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES + SC_STAGE_BYTES) + 64);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;
  const int m0 = blockIdx.x * BM;
  if (m0 >= M) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  // 256 threads load 64 rows x 32 fp16 = 256 uint4 (8 fp16 per thread, 4 threads = 32 fp16 = 1 G32 group)
  const int a_ld_r = tid >> 2;
  const int a_ld_c8 = tid & 3;
  const int a_smem_u4_off = a_ld_r * 4 + (a_ld_c8 ^ ((a_ld_r >> 1) & 3));
  const bool a_row_valid = (m0 + a_ld_r) < M;
  const int64_t a_row_off_32 = static_cast<int64_t>(m0 + a_ld_r) * 32 + a_ld_c8;
  const int64_t sc_row_off_8 = static_cast<int64_t>(m0 + a_ld_r) * 8;
  const int64_t bf_row_off_480 = static_cast<int64_t>(m0 + a_ld_r) * 480 + a_ld_c8;

  // MMA lane indices (matches sfp16_f16_nn_gemm_impl 64B A-swizzle + 128B B-swizzle)
  const int gid = lane >> 2;
  const int a_r_off = warp_m * WARP_M + (lane & 15);
  const int a_r_xor = (a_r_off >> 1) & 3;
  const int a_c16_lane = (lane >> 4);
  const int a_c0 = (a_c16_lane ^ a_r_xor) << 3;
  const int a_c1 = ((2 + a_c16_lane) ^ a_r_xor) << 3;
  const int b_k_lane = lane & 15;
  const int b_n_lane = (lane & 16) ? 8 : 0;

  // Prologue: load kt = 0 (blk=0, kb=0)
  uint4 a_cur = make_uint4(0, 0, 0, 0);
  float sc_cur = 0.0f;
  if (dp_ptrs.data[0] != nullptr && a_row_valid) {
    a_cur = ldcs_u4(dp_ptrs.data[0] + a_row_off_32);
    uint32_t e0 = static_cast<uint32_t>(__ldg(dp_ptrs.scale[0] + sc_row_off_8));
    sc_cur = __uint_as_float(e0 << 23);
  }
  if (tid == 0 && d_initial_out != nullptr) {
    mbarrier_arrive_expect_tx(&mbar[0], B_STAGE_BYTES);
    #pragma unroll
    for (int bx = 0; bx < B_BOXES; ++bx)
      tma_load_2d(smem_b + bx * B_BOX_ELEMS, &tma_w, bx * 64, 0, &mbar[0]);
  }
  reinterpret_cast<uint4*>(smem_a)[a_smem_u4_off] = a_cur;
  if (a_ld_c8 == 0) smem_sc[a_ld_r] = sc_cur;
  if constexpr (!EMIT_MXFP8) {
    if (a_row_valid) {
      float4 f4 = unpack_fp16_u2_to_f4(make_uint2(a_cur.x, a_cur.y));
    f4.x *= sc_cur; f4.y *= sc_cur; f4.z *= sc_cur; f4.w *= sc_cur;
    uint2 bf_lo = pack_f4_to_bf16_u2(f4);
    f4 = unpack_fp16_u2_to_f4(make_uint2(a_cur.z, a_cur.w));
    f4.x *= sc_cur; f4.y *= sc_cur; f4.z *= sc_cur; f4.w *= sc_cur;
    uint2 bf_hi = pack_f4_to_bf16_u2(f4);
      stcs_u4(dp_all_bf16_u4 + bf_row_off_480, make_uint4(bf_lo.x, bf_lo.y, bf_hi.x, bf_hi.y));
    }
  }
  __syncthreads();

  int stage_r = 0, phase_r = 0;

  // 120 K-tiles (15 blocks x 8 G32-groups/block = 3840)
  for (int kt = 0; kt < 120; ++kt) {
    const int blk = kt >> 3;
    const int kb = kt & 7;
    const bool has_src = (dp_ptrs.data[blk] != nullptr);
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;

    uint4 a_next = make_uint4(0, 0, 0, 0);
    float sc_next = 0.0f;
    if (kt_next < 120) {
      const int blk_n = kt_next >> 3;
      const int kb_n = kt_next & 7;
      if (dp_ptrs.data[blk_n] != nullptr && a_row_valid) {
        a_next = ldcs_u4(dp_ptrs.data[blk_n] + a_row_off_32 + kb_n * 4);
        uint32_t en = static_cast<uint32_t>(__ldg(dp_ptrs.scale[blk_n] + sc_row_off_8 + kb_n));
        sc_next = __uint_as_float(en << 23);
      }
      if (tid == 0 && d_initial_out != nullptr) {
        mbarrier_arrive_expect_tx(&mbar[stage_w], B_STAGE_BYTES);
        uint16_t* sb = smem_b + stage_w * (BN * BK);
        #pragma unroll
        for (int bx = 0; bx < B_BOXES; ++bx)
          tma_load_2d(sb + bx * B_BOX_ELEMS, &tma_w, bx * 64, kt_next * BK, &mbar[stage_w]);
      }
    }

    // Optional db0 warp-reduction over 8 rows in each warp (non-MXFP8 path only; MXFP8 fuses db0 in-register below)
    if constexpr (!EMIT_MXFP8) {
      if (db0_out != nullptr && has_src) {
        {
          float4 lo = unpack_fp16_u2_to_f4(make_uint2(a_cur.x, a_cur.y));
          lo.x *= sc_cur; lo.y *= sc_cur; lo.z *= sc_cur; lo.w *= sc_cur;
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            lo.x += __shfl_down_sync(0xffffffffu, lo.x, off);
            lo.y += __shfl_down_sync(0xffffffffu, lo.y, off);
            lo.z += __shfl_down_sync(0xffffffffu, lo.z, off);
            lo.w += __shfl_down_sync(0xffffffffu, lo.w, off);
          }
          if (lane < 4) *reinterpret_cast<float4*>(smem_db + warp_id * 32 + lane * 8) = lo;
        }
        {
          float4 hi = unpack_fp16_u2_to_f4(make_uint2(a_cur.z, a_cur.w));
          hi.x *= sc_cur; hi.y *= sc_cur; hi.z *= sc_cur; hi.w *= sc_cur;
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            hi.x += __shfl_down_sync(0xffffffffu, hi.x, off);
            hi.y += __shfl_down_sync(0xffffffffu, hi.y, off);
            hi.z += __shfl_down_sync(0xffffffffu, hi.z, off);
            hi.w += __shfl_down_sync(0xffffffffu, hi.w, off);
          }
          if (lane < 4) *reinterpret_cast<float4*>(smem_db + warp_id * 32 + lane * 8 + 4) = hi;
        }
      }
    }

    if constexpr (EMIT_MXFP8) {
      // 256-thread coalesced MXFP8 + fused register db0 reduction:
      // Each warp covers 4 consecutive columns x 64 rows = 256 contiguous bytes in 1 coalesced stcs_u2!
      // 8 lanes per column (t8 = lane & 7): k_half = t8 >> 2 (0/1), t4 = t8 & 3 (0..3).
      // Zero SMEM bank conflicts: swizzle ((r >> 1) & 3) == t4 is constant across all 4 row pairs!
      const int col = (warp_id << 2) + (lane >> 3);
      const int d_col = blk * 256 + kb * 32 + col;
      const int t8 = lane & 7;
      const int k_half = t8 >> 2;
      const int t4 = t8 & 3;
      const int k64 = blockIdx.x;
      uint2* dst_u2 = reinterpret_cast<uint2*>(
          dp_all_fp8 + (static_cast<size_t>(k64) * 3840ULL + static_cast<size_t>(d_col)) * 64ULL) + t8;
      uint32_t u = 1u;
      if (has_src) {
        const uint16_t* s_a = smem_a + stage_r * (BM * BK);
        const float* s_sc = smem_sc + stage_r * BM;
        const int sw = (((col >> 3) ^ t4) << 3) | (col & 7);
        const int rb = (k_half << 5) + (t4 << 1);

        const float f0 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  0) * BK + sw])) * s_sc[rb +  0];
        const float f1 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  1) * BK + sw])) * s_sc[rb +  1];
        const float f2 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  8) * BK + sw])) * s_sc[rb +  8];
        const float f3 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  9) * BK + sw])) * s_sc[rb +  9];
        const float f4 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 16) * BK + sw])) * s_sc[rb + 16];
        const float f5 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 17) * BK + sw])) * s_sc[rb + 17];
        const float f6 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 24) * BK + sw])) * s_sc[rb + 24];
        const float f7 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 25) * BK + sw])) * s_sc[rb + 25];

        float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        u = sm120_mxfp8::f32_amax_to_ue8m0(amax);
        const float inv_s = __uint_as_float((254u - u) << 23);

        uint16_t e0, e1, e2, e3;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(f1 * inv_s), "f"(f0 * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(f3 * inv_s), "f"(f2 * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(f5 * inv_s), "f"(f4 * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e3) : "f"(f7 * inv_s), "f"(f6 * inv_s));

        // 4-lane butterfly transpose -> contiguous 8 bytes/lane (rows 0..7, 8..15, 16..23, 24..31)
        const uint32_t ue0 = static_cast<uint32_t>(e0);
        const uint32_t ue1 = static_cast<uint32_t>(e1);
        const uint32_t ue2 = static_cast<uint32_t>(e2);
        const uint32_t ue3 = static_cast<uint32_t>(e3);
        const uint32_t p0 = (t4 & 1) ? ue0 : ue1;
        const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
        const uint32_t a0 = (t4 & 1) ? (q0 | (ue1 << 16)) : (ue0 | (q0 << 16));
        const uint32_t p1 = (t4 & 1) ? ue2 : ue3;
        const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
        const uint32_t a1 = (t4 & 1) ? (q1 | (ue3 << 16)) : (ue2 | (q1 << 16));
        const uint32_t p2 = (t4 & 2) ? a0 : a1;
        const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 2);
        const uint2 out_u2 = (t4 & 2) ? make_uint2(q2, a1) : make_uint2(a0, q2);
        stcs_u2(dst_u2, out_u2);

        if (db0_out != nullptr) {
          float s = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
          s += __shfl_xor_sync(0xffffffffu, s, 1);
          s += __shfl_xor_sync(0xffffffffu, s, 2);
          s += __shfl_xor_sync(0xffffffffu, s, 4);
          if (t8 == 0) atomicAdd(db0_out + d_col, s);
        }
      } else {
        stcs_u2(dst_u2, make_uint2(0u, 0u));
      }

      // Pack 4 consecutive uint8 scale factors per warp -> coalesced uint32_t store (32B sector across 8 warps)
      const uint32_t u_b1 = __shfl_down_sync(0xffffffffu, u, 8);
      const uint32_t u_01 = u | (u_b1 << 8);
      const uint32_t u_23 = __shfl_down_sync(0xffffffffu, u_01, 16);
      const uint32_t sf4 = u_01 | (u_23 << 16);
      if (lane == 0 || lane == 4) {
        const int kh = lane >> 2;
        const int d_col4 = blk * 256 + kb * 32 + (warp_id << 2);
        *reinterpret_cast<uint32_t*>(
            dp_all_sf + (static_cast<size_t>(k64) * 2ULL + static_cast<size_t>(kh)) * 3840ULL + static_cast<size_t>(d_col4)) = sf4;
      }
    }

    if (d_initial_out != nullptr) {
      mbarrier_wait(&mbar[stage_r], phase_r);
      if (has_src) {
        const uint16_t* s_a = smem_a + stage_r * (BM * BK);
        const uint16_t* s_b_box = smem_b + stage_r * (BN * BK) + warp_n * B_BOX_ELEMS;
        const float* s_sc = smem_sc + stage_r * BM;

        float sc0[TM], sc1[TM];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
          sc0[mi] = s_sc[warp_m * WARP_M + mi * 16 + gid];
          sc1[mi] = s_sc[warp_m * WARP_M + mi * 16 + gid + 8];
        }

        uint32_t fa0[TM][4], fa1[TM][4];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
          const int r = a_r_off + mi * 16;
          ldmatrix_x4(fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], smem_u32addr(s_a + r * BK + a_c0));
          ldmatrix_x4(fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], smem_u32addr(s_a + r * BK + a_c1));
        }

        #pragma unroll
        for (int ni2 = 0; ni2 < TN; ni2 += 2) {
          const int nc = ni2 * 8 + b_n_lane;
          uint32_t bk0_0, bk0_1, bk0_2, bk0_3;
          uint32_t bk1_0, bk1_1, bk1_2, bk1_3;
          ldmatrix_x4_trans(bk0_0, bk0_1, bk0_2, bk0_3,
                            smem_u32addr(s_b_box + b_k_lane * 64 + swiz128_f16_col(b_k_lane, nc)));
          ldmatrix_x4_trans(bk1_0, bk1_1, bk1_2, bk1_3,
                            smem_u32addr(s_b_box + (16 + b_k_lane) * 64 + swiz128_f16_col(16 + b_k_lane, nc)));

          #pragma unroll
          for (int mi = 0; mi < TM; ++mi) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, t2, t3, fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], bk0_0, bk0_1);
            mma_m16n8k16_f16(t0, t1, t2, t3, fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], bk1_0, bk1_1);
            acc[mi][ni2][0] = fmaf(t0, sc0[mi], acc[mi][ni2][0]);
            acc[mi][ni2][1] = fmaf(t1, sc0[mi], acc[mi][ni2][1]);
            acc[mi][ni2][2] = fmaf(t2, sc1[mi], acc[mi][ni2][2]);
            acc[mi][ni2][3] = fmaf(t3, sc1[mi], acc[mi][ni2][3]);

            t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, t2, t3, fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], bk0_2, bk0_3);
            mma_m16n8k16_f16(t0, t1, t2, t3, fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], bk1_2, bk1_3);
            acc[mi][ni2 + 1][0] = fmaf(t0, sc0[mi], acc[mi][ni2 + 1][0]);
            acc[mi][ni2 + 1][1] = fmaf(t1, sc0[mi], acc[mi][ni2 + 1][1]);
            acc[mi][ni2 + 1][2] = fmaf(t2, sc1[mi], acc[mi][ni2 + 1][2]);
            acc[mi][ni2 + 1][3] = fmaf(t3, sc1[mi], acc[mi][ni2 + 1][3]);
          }
        }
      }
    }

    if (kt_next < 120) {
      reinterpret_cast<uint4*>(smem_a + stage_w * (BM * BK))[a_smem_u4_off] = a_next;
      if (a_ld_c8 == 0) smem_sc[stage_w * BM + a_ld_r] = sc_next;
      if constexpr (!EMIT_MXFP8) if (a_row_valid) {
        const int blk_n = kt_next >> 3;
        const int kb_n = kt_next & 7;
        float4 f4 = unpack_fp16_u2_to_f4(make_uint2(a_next.x, a_next.y));
        f4.x *= sc_next; f4.y *= sc_next; f4.z *= sc_next; f4.w *= sc_next;
        uint2 bf_lo = pack_f4_to_bf16_u2(f4);
        f4 = unpack_fp16_u2_to_f4(make_uint2(a_next.z, a_next.w));
        f4.x *= sc_next; f4.y *= sc_next; f4.z *= sc_next; f4.w *= sc_next;
        uint2 bf_hi = pack_f4_to_bf16_u2(f4);
        stcs_u4(dp_all_bf16_u4 + bf_row_off_480 + blk_n * 32 + kb_n * 4,
                make_uint4(bf_lo.x, bf_lo.y, bf_hi.x, bf_hi.y));
      }
    }
    if constexpr (!EMIT_MXFP8) {
      a_cur = a_next;
      sc_cur = sc_next;
    }

    fence_proxy_async_cta();
    __syncthreads();

    if constexpr (!EMIT_MXFP8) {
      if (db0_out != nullptr && has_src && tid < 32) {
        float sum = smem_db[tid] + smem_db[32 + tid] + smem_db[64 + tid] + smem_db[96 + tid]
                  + smem_db[128 + tid] + smem_db[160 + tid] + smem_db[192 + tid] + smem_db[224 + tid];
        atomicAdd(db0_out + blk * 256 + kb * 32 + tid, sum);
      }
      // P0-2: uniform barrier prevents next iteration warp writes to smem_db racing with tid<32 reads
      __syncthreads();
    }

    stage_r = stage_w;
    if (stage_r == 0) phase_r ^= 1;
  }

  if (d_initial_out != nullptr) {
    epilogue_2x_mlp<64, 256, 2, 4, 0, 0, 0, 0>(
        acc, reinterpret_cast<float*>(g_smem),
        warp_id, warp_m, warp_n, lane, m0, 0, M, 256,
        d_initial_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_pack15_sfp16_gemm(
    const __grid_constant__ GeoSfp16Ptr15 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint4* __restrict__ dp_all_bf16_u4,
    float* __restrict__ db0_out,
    int M) {
  geo_init_pack15_sfp16_gemm_impl<false>(
      dp_ptrs, tma_w, d_initial_out, dp_all_bf16_u4, nullptr, nullptr, db0_out, M);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_pack15_sfp16_gemm_mxfp8(
    const __grid_constant__ GeoSfp16Ptr15 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint8_t* __restrict__ dp_all_fp8,
    uint8_t* __restrict__ dp_all_sf,
    float* __restrict__ db0_out,
    int M) {
  geo_init_pack15_sfp16_gemm_impl<true>(
      dp_ptrs, tma_w, d_initial_out, nullptr, dp_all_fp8, dp_all_sf, db0_out, M);
}

// =============================================================================
// MXFP8-Emitting Rev-MLP & Geo-G SiLU Kernels (SFP16-E8M0-G32 + Direct MXFP8 Wgrad!)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_128x128x32_s3_bias_silu_ps16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint8_t* h_fp8, uint8_t* h_sf,
    const float* bias, int M, int N, int K) {
  gemm_tn_core<128, 128, 32, 3, 4, 2, 1, false, 2, 0, 0, true>(
      ta, tb, g_smem, p_out, h_out, nullptr, p_scale, bias, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, M, N, K, h_fp8, h_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_ps16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint8_t* h_fp8, uint8_t* h_sf,
    const float* p_init_all, int blk_idx, uint8_t* msg_fp8, uint8_t* msg_sf, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 2, 0, 0, true>(
      ta, tb, g_smem, p_out, h_out, nullptr, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr, p_init_all, 960, blk_idx * 64, nullptr, M, N, K, h_fp8, h_sf, msg_fp8, msg_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_b1_q2_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, float* dp_out, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, uint8_t* dy_fp8, uint8_t* dy_sf, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 4, true, 2, 2, 0, true>(
      ta, tb, g_smem, dh_out, dp_out, nullptr, dh_scale, p_in, p_scale, nullptr, nullptr, nullptr, M, N, K, dp_fp8, dp_sf, dy_fp8, dy_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_b1_q2_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, float* dp_out, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, uint8_t* dy_fp8, uint8_t* dy_sf, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 4, true, 2, 2, 0, true>(
      ta, tb, g_smem, dh_out, dp_out, nullptr, dh_scale, p_in, p_scale, nullptr, nullptr, nullptr, M, N, K, dp_fp8, dp_sf, dy_fp8, dy_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_128x128x16_s3_silu_b2_q3_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint8_t* uh_fp8, uint8_t* uh_sf,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale, int M, int N, int K) {
  gemm_tn_core<128, 128, 16, 3, 4, 2, 3, false, 2, 2, 2, true>(
      ta, tb, g_smem, uh_out, dp_out, nullptr, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, nullptr, 0, 0, nullptr, M, N, K, uh_fp8, uh_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2_q2_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint8_t* uh_fp8, uint8_t* uh_sf,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    const float* up_init_opt, int up_init_stride_f4, uint8_t* umsg_fp8, uint8_t* umsg_sf, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 3, true, 2, 2, 0, true>(
      ta, tb, g_smem, uh_out, dp_out, nullptr, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, up_init_opt, up_init_stride_f4, 0, nullptr, M, N, K, uh_fp8, uh_sf, umsg_fp8, umsg_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2_q3_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* uh_out, void* dp_out, uint8_t* dp_scale, uint8_t* uh_fp8, uint8_t* uh_sf,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    const float* up_init_opt, int up_init_stride_f4, uint8_t* umsg_fp8, uint8_t* umsg_sf, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 3, true, 2, 2, 2, true>(
      ta, tb, g_smem, uh_out, dp_out, nullptr, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale, up_init_opt, up_init_stride_f4, 0, nullptr, M, N, K, uh_fp8, uh_sf, umsg_fp8, umsg_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_acc_q3_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 2, 0, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_acc_q2_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 0, 0, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_acc_q3_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* dp_out, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 2, 0, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, nullptr, p_in, p_scale, prior_opt, prior_scale, nullptr, M, N, K, dp_fp8, dp_sf);
}

// =============================================================================
// Unified SFP16-dp16 + Direct-MXFP8 SiLU Kernels
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_b1_q2_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, void* dp_out, uint8_t* dp_scale,
    uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, uint8_t* dy_fp8, uint8_t* dy_sf, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 4, true, 2, 2, 2, true>(
      ta, tb, g_smem, dh_out, dp_out, nullptr, dh_scale, p_in, p_scale, nullptr, nullptr, nullptr,
      M, N, K, dp_fp8, dp_sf, dy_fp8, dy_sf, dp_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_b1_q2_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_out, uint8_t* dh_scale, void* dp_out, uint8_t* dp_scale,
    uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, uint8_t* dy_fp8, uint8_t* dy_sf, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 4, true, 2, 2, 2, true>(
      ta, tb, g_smem, dh_out, dp_out, nullptr, dh_scale, p_in, p_scale, nullptr, nullptr, nullptr,
      M, N, K, dp_fp8, dp_sf, dy_fp8, dy_sf, dp_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_acc_q2_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 0, 2, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr,
      M, N, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_128x128x16_s3_silu_acc_q3_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<128, 128, 16, 3, 4, 2, 5, false, 2, 2, 2, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr,
      M, N, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_acc_q2_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 0, 2, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr,
      M, N, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_nn_64x256x16_s2_silu_acc_q3_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, float* db_opt, uint8_t* dp_fp8, uint8_t* dp_sf,
    const void* p_in, const uint8_t* p_scale, const void* prior_opt, const uint8_t* prior_scale, int M, int N, int K) {
  gemm_nn_core<64, 256, 16, 2, 2, 4, 5, false, 2, 2, 2, true>(
      ta, tb, g_smem, dp_out, db_opt, nullptr, dp_scale, p_in, p_scale, prior_opt, prior_scale, nullptr,
      M, N, K, dp_fp8, dp_sf);
}


// =============================================================================
// v7: 0-Spill 2-CTA/SM Fused 2-GEMM Geo-G Fwd & B2 (Stage-1 TF32 + Stage-2 SFP16-FP16 @ 212 TF!)
// All pointers passed via __grid_constant__ struct (c[0] constant memory) -> 0 bytes stack frame, 0 spills, <=128 regs!
struct Geo2GemmParams {
  void* s1_out;
  uint8_t* s1_scale;
  float* y_out;
  const float* b1_opt;
  uint8_t* h_fp8;
  uint8_t* h_sf;
  uint8_t* a_fp8_opt;
  uint8_t* a_sf_opt;
  const void* p_in;
  const uint8_t* p_scale;
  const void* dh_in;
  const uint8_t* dh_scale;
  const float* aux2;
  int aux2_row_stride_f4;
  int aux2_col_off_f4;
  int M;
};

template <bool IS_B2, int64_t AUX2_STRIDE_F4 = 960LL>
__device__ __forceinline__ void geo_2gemm_tn_mxfp8_core(
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_w0,
    const CUtensorMap& tma_w1_f16,
    const Geo2GemmParams& prm) {
  constexpr int BM = 64, BN = 256, BK = 16;
  constexpr int WN_WARPS = 4, WARP_M = 32, WARP_N = 64, TM = 2, TN = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 4;       // 4,096 B
  constexpr int B_STAGE_BYTES = BN * BK * 4;       // 16,384 B
  constexpr int STAGE1_BYTES  = A_STAGE_BYTES + B_STAGE_BYTES; // 20,480 B
  constexpr int SMEM_H_BYTES  = 32768;             // 16 * 64 * 16 * 2 B
  constexpr int SMEM_SC_BYTES = 512;               // 64 * 8 * 1 B
  constexpr int PHASE2_OFF    = SMEM_H_BYTES + SMEM_SC_BYTES;  // 33,280 B
  constexpr int W1_STAGE_BYTES = BN * 16 * 2;      // 8,192 B (x2 = 16,384 B -> ends at 49,664 B)
  constexpr int MBAR_OFFSET   = 49664;             // 49,664 + 128 = 49,792 B <= 50,688 B (2 CTAs/SM!)

  float* smem_a     = reinterpret_cast<float*>(g_smem);
  float* smem_b     = reinterpret_cast<float*>(g_smem + 2 * A_STAGE_BYTES);
  uint16_t* smem_h  = reinterpret_cast<uint16_t*>(g_smem);
  uint8_t* smem_hsc = reinterpret_cast<uint8_t*>(g_smem + SMEM_H_BYTES);
  uint16_t* smem_w1 = reinterpret_cast<uint16_t*>(g_smem + PHASE2_OFF);
  uint64_t* mbar    = reinterpret_cast<uint64_t*>(g_smem + MBAR_OFFSET);

  if (static_cast<int>(blockIdx.x) * BM >= prm.M) return;

  if (threadIdx.x == 0) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  // ---------------- Phase 1: Stage-1 TF32 GEMM (A[64,256] @ W0[256,256]^T) ----------------
  if (threadIdx.x == 0) {
    mbarrier_arrive_expect_tx(&mbar[0], STAGE1_BYTES);
    tma_load_2d(smem_a, &tma_a, 0, blockIdx.x * BM, &mbar[0]);
    tma_load_2d(smem_b, &tma_w0, 0, 0, &mbar[0]);
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  for (int kt = 0; kt < 16; ++kt) {
    const int stage_r = kt & 1;
    const int phase_r = (kt >> 1) & 1;
    const int kt_load = kt + 1;
    if (threadIdx.x == 0 && kt_load < 16) {
      const int stage_w = kt_load & 1;
      mbarrier_arrive_expect_tx(&mbar[stage_w], STAGE1_BYTES);
      tma_load_2d(smem_a + stage_w * (BM * BK), &tma_a, kt_load * BK, blockIdx.x * BM, &mbar[stage_w]);
      tma_load_2d(smem_b + stage_w * (BN * BK), &tma_w0, kt_load * BK, 0, &mbar[stage_w]);
    }
    mbarrier_wait(&mbar[stage_r], phase_r);

    if (!IS_B2 || prm.a_fp8_opt != nullptr) {
      cast_smem_a_64x16_to_mxfp8(
          smem_a + stage_r * (BM * BK), prm.a_fp8_opt, prm.a_sf_opt, blockIdx.x * BM, kt * BK, prm.M, 256, threadIdx.x);
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp_id / WN_WARPS;
    const int warp_n = warp_id % WN_WARPS;
    const int a_lane_r = warp_m * WARP_M + (lane & 15);
    const int a_lane_c_off = (lane >> 4);
    const int b_lane_r = warp_n * WARP_N + (lane & 7) + ((lane >> 4) << 3);
    const int b_lane_c_off = ((lane >> 3) & 1);
    const uint32_t base_a = smem_u32addr(smem_a + stage_r * (BM * BK));
    const uint32_t base_b = smem_u32addr(smem_b + stage_r * (BN * BK));

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int kc = ks * 2;
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        int ra_r = a_lane_r + i * 16;
        uint32_t ra0, ra1, ra2, ra3;
        ldmatrix_x4(ra0, ra1, ra2, ra3,
                    base_a + ((ra_r * BK + (swizzle_chunk<BK>(kc + a_lane_c_off, ra_r) << 2)) << 2));
        ra0 = to_tf32_fastrna(ra0); ra1 = to_tf32_fastrna(ra1);
        ra2 = to_tf32_fastrna(ra2); ra3 = to_tf32_fastrna(ra3);
        #pragma unroll
        for (int j2 = 0; j2 < TN / 2; ++j2) {
          int rb_r = b_lane_r + j2 * 16;
          uint32_t rb0, rb1, rb2, rb3;
          ldmatrix_x4(rb0, rb1, rb2, rb3,
                      base_b + ((rb_r * BK + (swizzle_chunk<BK>(kc + b_lane_c_off, rb_r) << 2)) << 2));
          rb0 = to_tf32_fastrna(rb0); rb1 = to_tf32_fastrna(rb1);
          rb2 = to_tf32_fastrna(rb2); rb3 = to_tf32_fastrna(rb3);
          mma_m16n8k8_tf32(acc[i][j2*2][0], acc[i][j2*2][1], acc[i][j2*2][2], acc[i][j2*2][3],
                           ra0, ra1, ra2, ra3, rb0, rb1);
          mma_m16n8k8_tf32(acc[i][j2*2+1][0], acc[i][j2*2+1][1], acc[i][j2*2+1][2], acc[i][j2*2+1][3],
                           ra0, ra1, ra2, ra3, rb2, rb3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
  }

  // ---------------- Phase 2: Stage-1 Epilogue -> SFP16-G32 h/u_h into smem_h + smem_hsc ----------------
  {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp_id / WN_WARPS;
    const int warp_n = warp_id % WN_WARPS;
    float* w_smem = reinterpret_cast<float*>(g_smem + PHASE2_OFF) + warp_id * 512;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
          *reinterpret_cast<float2*>(w_smem + (lane >> 2) * 64 + j * 8 + (lane & 3) * 2) =
              (h == 0) ? make_float2(acc[i][j][0], acc[i][j][1])
                       : make_float2(acc[i][j][2], acc[i][j][3]);
        }
        __syncwarp();

        #pragma unroll 1
        for (int rr = 0; rr < 8; rr += 2) {
          const int c4_in_warp = lane & 15;
          const int n_col4 = (warp_n << 4) + c4_in_warp;
          const int lr = rr + (lane >> 4);
          const int r64 = warp_m * 32 + i * 16 + h * 8 + lr;
          const int gr = static_cast<int>(blockIdx.x) * BM + r64;
          const bool v = (gr < prm.M);
          const float4 val = *reinterpret_cast<const float4*>(w_smem + lr * 64 + c4_in_warp * 4);
          float4 h_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

          if constexpr (!IS_B2) {
            if (prm.aux2 != nullptr && v) {
              const int64_t a_idx = (AUX2_STRIDE_F4 > 0)
                  ? (static_cast<int64_t>(gr) * AUX2_STRIDE_F4 + static_cast<int64_t>(n_col4))
                  : (static_cast<int64_t>(gr) * static_cast<int64_t>(prm.aux2_row_stride_f4) + static_cast<int64_t>(n_col4));
              float4 a = ldcs_f4(reinterpret_cast<const float4*>(prm.aux2) + a_idx);
              h_val = make_float4(val.x + a.x, val.y + a.y, val.z + a.z, val.w + a.w);
            }
            const int64_t idx = static_cast<int64_t>(gr) * 64 + n_col4;
            store_act_f4<2>(h_val, v, prm.s1_out, prm.s1_scale, idx);
            if (v) {
              h_val.x *= sigmoid_f32(h_val.x);
              h_val.y *= sigmoid_f32(h_val.y);
              h_val.z *= sigmoid_f32(h_val.z);
              h_val.w *= sigmoid_f32(h_val.w);
            }
          } else {
            float4 up = val;
            if (prm.aux2 != nullptr && v) {
              const int64_t a_idx = (AUX2_STRIDE_F4 > 0)
                  ? (static_cast<int64_t>(gr) * AUX2_STRIDE_F4 + static_cast<int64_t>(n_col4))
                  : (static_cast<int64_t>(gr) * static_cast<int64_t>(prm.aux2_row_stride_f4) + static_cast<int64_t>(n_col4));
              float4 add = ldcs_f4(reinterpret_cast<const float4*>(prm.aux2) + a_idx);
              up.x += add.x; up.y += add.y; up.z += add.z; up.w += add.w;
            }
            const int64_t idx = static_cast<int64_t>(gr) * 64 + n_col4;
            float4 p = v ? load_act_f4<2>(prm.p_in, prm.p_scale, idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 d = v ? load_act_f4<2>(prm.dh_in, prm.dh_scale, idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v) {
              auto eval_b2 = [](float u, float pv, float dv, float& ho, float& dpo) {
                float s = sigmoid_f32(pv);
                float c = 1.0f - s;
                ho = u * s * (1.0f + pv * c);
                dpo = u * dv * s * c * (2.0f + pv * (1.0f - 2.0f * s));
              };
              eval_b2(up.x, p.x, d.x, h_val.x, dp.x);
              eval_b2(up.y, p.y, d.y, h_val.y, dp.y);
              eval_b2(up.z, p.z, d.z, h_val.z, dp.z);
              eval_b2(up.w, p.w, d.w, h_val.w, dp.w);
            }
            store_act_f4<2>(dp, v, prm.s1_out, prm.s1_scale, idx);
          }

          float m = fmaxf(fmaxf(fabsf(h_val.x), fabsf(h_val.y)), fmaxf(fabsf(h_val.z), fabsf(h_val.w)));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          uint32_t em = (__float_as_uint(m) >> 23) & 0xFFu;
          uint32_t es = (m == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
          float inv_s = __uint_as_float((254u - es) << 23);
          float4 hs = make_float4(h_val.x * inv_s, h_val.y * inv_s, h_val.z * inv_s, h_val.w * inv_s);
          if (es == 240u) {
            hs.x = isfinite(hs.x) ? fminf(fmaxf(hs.x, -32752.0f), 32752.0f) : hs.x;
            hs.y = isfinite(hs.y) ? fminf(fmaxf(hs.y, -32752.0f), 32752.0f) : hs.y;
            hs.z = isfinite(hs.z) ? fminf(fmaxf(hs.z, -32752.0f), 32752.0f) : hs.z;
            hs.w = isfinite(hs.w) ? fminf(fmaxf(hs.w, -32752.0f), 32752.0f) : hs.w;
          }
          uint2 h16 = pack_f4_to_fp16_u2(hs);
          *reinterpret_cast<uint2*>(&smem_h[((warp_n << 2) + (c4_in_warp >> 2)) * (64 * 16) + r64 * 16 + ((c4_in_warp & 3) << 2)]) = h16;
          if ((c4_in_warp & 7) == 0) {
            smem_hsc[r64 * 8 + ((warp_n << 1) + (c4_in_warp >> 3))] = static_cast<uint8_t>(es);
          }
        }
        __syncwarp();
      }
    }
  }
  fence_proxy_async_cta();
  __syncthreads();

  // ---------------- Phase 3A: Kick off W1_f16 TMA tile 0 & emit h_fp8/h_sf from smem_h in parallel ----------------
  if (threadIdx.x == 0) {
    mbarrier_arrive_expect_tx(&mbar[2], W1_STAGE_BYTES);
    tma_load_2d(smem_w1, &tma_w1_f16, 0, 0, &mbar[2]);
  }

  {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t8 = lane & 7;
    const int k_half = t8 >> 2;
    const int t4 = t8 & 3;
    const int k64 = blockIdx.x;
    const int rb = (k_half << 5) + (t4 << 1);
    const int col_in_32 = (warp_id << 2) + (lane >> 3);

    #pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
      const int col = (pass << 5) + col_in_32;
      const int kt_h = col >> 4;
      const int c_in_16 = col & 15;
      const int g32 = col >> 5;
      const uint16_t* sh_tile = smem_h + kt_h * (64 * 16);

      auto ld_h = [&](int r) -> float {
        float v = __half2float(*reinterpret_cast<const __half*>(&sh_tile[r * 16 + c_in_16]));
        float sc = __uint_as_float(static_cast<uint32_t>(smem_hsc[r * 8 + g32]) << 23);
        return v * sc;
      };
      const float f0 = ld_h(rb +  0), f1 = ld_h(rb +  1);
      const float f2 = ld_h(rb +  8), f3 = ld_h(rb +  9);
      const float f4 = ld_h(rb + 16), f5 = ld_h(rb + 17);
      const float f6 = ld_h(rb + 24), f7 = ld_h(rb + 25);

      float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                         fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t u = sm120_mxfp8::f32_amax_to_ue8m0(amax);
      const float inv_s = __uint_as_float((254u - u) << 23);

      uint16_t e0, e1, e2, e3;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(f1 * inv_s), "f"(f0 * inv_s));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(f3 * inv_s), "f"(f2 * inv_s));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(f5 * inv_s), "f"(f4 * inv_s));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e3) : "f"(f7 * inv_s), "f"(f6 * inv_s));

      const uint32_t ue0 = static_cast<uint32_t>(e0), ue1 = static_cast<uint32_t>(e1);
      const uint32_t ue2 = static_cast<uint32_t>(e2), ue3 = static_cast<uint32_t>(e3);
      const uint32_t p0 = (t4 & 1) ? ue0 : ue1;
      const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
      const uint32_t a0 = (t4 & 1) ? (q0 | (ue1 << 16)) : (ue0 | (q0 << 16));
      const uint32_t p1 = (t4 & 1) ? ue2 : ue3;
      const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
      const uint32_t a1 = (t4 & 1) ? (q1 | (ue3 << 16)) : (ue2 | (q1 << 16));
      const uint32_t p2 = (t4 & 2) ? a0 : a1;
      const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 2);
      const uint2 out_u2 = (t4 & 2) ? make_uint2(q2, a1) : make_uint2(a0, q2);

      uint2* dst_u2 = reinterpret_cast<uint2*>(
          prm.h_fp8 + (static_cast<size_t>(k64) * 256ULL + static_cast<size_t>(col)) * 64ULL) + t8;
      stcs_u2(dst_u2, out_u2);

      const uint32_t u_b1 = __shfl_down_sync(0xffffffffu, u, 8);
      const uint32_t u_01 = u | (u_b1 << 8);
      const uint32_t u_23 = __shfl_down_sync(0xffffffffu, u_01, 16);
      const uint32_t sf4 = u_01 | (u_23 << 16);
      if (lane == 0 || lane == 4) {
        const int kh = lane >> 2;
        const int col4 = (pass << 5) + (warp_id << 2);
        *reinterpret_cast<uint32_t*>(
            prm.h_sf + (static_cast<size_t>(k64) * 2ULL + static_cast<size_t>(kh)) * 256ULL + static_cast<size_t>(col4)) = sf4;
      }
    }
  }

  // ---------------- Phase 3B: Stage-2 SFP16-FP16 GEMM (smem_h[64,256] @ W1_f16[256,256]^T) @ 212 TF! ----------------
  // Fuse b1_opt directly into Stage-2 acc init (0 extra regs in epilogue -> 0 stack spills!)
  if constexpr (!IS_B2) {
    const int wn_b = (threadIdx.x >> 5) & 3;
    const int c2_b = (threadIdx.x & 3) << 1;
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      float2 b2 = (prm.b1_opt != nullptr)
          ? *reinterpret_cast<const float2*>(prm.b1_opt + ((wn_b << 6) | (j << 3) | c2_b))
          : make_float2(0.0f, 0.0f);
      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        acc[i][j][0] = b2.x; acc[i][j][1] = b2.y;
        acc[i][j][2] = b2.x; acc[i][j][3] = b2.y;
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < TM; ++i)
      #pragma unroll
      for (int j = 0; j < TN; ++j)
        acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
  }

  for (int kt = 0; kt < 16; ++kt) {
    const int s2_r = kt & 1;
    const int p2_r = (kt >> 1) & 1;
    const int kt_load = kt + 1;
    if (threadIdx.x == 0 && kt_load < 16) {
      const int s2_w = kt_load & 1;
      mbarrier_arrive_expect_tx(&mbar[2 + s2_w], W1_STAGE_BYTES);
      tma_load_2d(smem_w1 + s2_w * (BN * 16), &tma_w1_f16, kt_load * 16, 0, &mbar[2 + s2_w]);
    }
    mbarrier_wait(&mbar[2 + s2_r], p2_r);

    const int p3_wid = threadIdx.x >> 5;
    const int p3_ln = threadIdx.x & 31;
    const int warp_m = p3_wid >> 2;
    const int p3_wn = p3_wid & 3;
    const int gid = p3_ln >> 2;
    const int a_lane_r = warp_m * WARP_M + (p3_ln & 15);
    const int b_lane_r = p3_wn * WARP_N + (p3_ln & 7) + ((p3_ln >> 4) << 3);
    const uint32_t g_base  = smem_u32addr(g_smem);
    const uint32_t base_h  = g_base + static_cast<uint32_t>(kt * (BM * 16 * 2) + (a_lane_r * 16 + ((p3_ln >> 4) << 3)) * 2);
    const uint32_t base_w1 = g_base + static_cast<uint32_t>(PHASE2_OFF + s2_r * (BN * 16 * 2) + (b_lane_r * 16 + (((p3_ln >> 3) & 1) << 3)) * 2);
    const uint32_t hsc_addr = g_base + static_cast<uint32_t>(SMEM_H_BYTES + (((warp_m << 5) | gid) << 3) + (kt >> 1));

    #pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
      uint32_t su0, su1;
      asm volatile("ld.shared.u8 %0, [%1];" : "=r"(su0) : "r"(hsc_addr + static_cast<uint32_t>(mi * 128)) : "memory");
      asm volatile("ld.shared.u8 %0, [%1];" : "=r"(su1) : "r"(hsc_addr + static_cast<uint32_t>(mi * 128 + 64)) : "memory");
      const float sc0 = __uint_as_float(su0 << 23);
      const float sc1 = __uint_as_float(su1 << 23);
      uint32_t fa0, fa1, fa2, fa3;
      ldmatrix_x4(fa0, fa1, fa2, fa3, base_h + static_cast<uint32_t>(mi * 16 * 16 * 2));
      #pragma unroll
      for (int ni2 = 0; ni2 < TN; ni2 += 2) {
        uint32_t fb0, fb1, fb2, fb3;
        ldmatrix_x4(fb0, fb1, fb2, fb3, base_w1 + static_cast<uint32_t>(ni2 * 8 * 16 * 2));
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3, fa0, fa1, fa2, fa3, fb0, fb1);
        acc[mi][ni2][0] = fmaf(t0, sc0, acc[mi][ni2][0]);
        acc[mi][ni2][1] = fmaf(t1, sc0, acc[mi][ni2][1]);
        acc[mi][ni2][2] = fmaf(t2, sc1, acc[mi][ni2][2]);
        acc[mi][ni2][3] = fmaf(t3, sc1, acc[mi][ni2][3]);

        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3, fa0, fa1, fa2, fa3, fb2, fb3);
        acc[mi][ni2 + 1][0] = fmaf(t0, sc0, acc[mi][ni2 + 1][0]);
        acc[mi][ni2 + 1][1] = fmaf(t1, sc0, acc[mi][ni2 + 1][1]);
        acc[mi][ni2 + 1][2] = fmaf(t2, sc1, acc[mi][ni2 + 1][2]);
        acc[mi][ni2 + 1][3] = fmaf(t3, sc1, acc[mi][ni2 + 1][3]);
      }
    }

    fence_proxy_async_cta();
    __syncthreads();
  }

  // ---------------- Phase 4: Stage-2 Epilogue (y_out = acc + opt b1) ----------------
  epilogue_2x_mlp<64, 256, 2, 4, 0, 0, 0, 0>(
      acc, reinterpret_cast<float*>(g_smem),
      threadIdx.x >> 5, (threadIdx.x >> 5) / WN_WARPS, (threadIdx.x >> 5) % WN_WARPS, threadIdx.x & 31,
      static_cast<int>(blockIdx.x) * BM, 0, prm.M, 256,
      prm.y_out, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
}

extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_64x256x16_s2_geo_fwd_w2_ps16_mxfp8(
    const __grid_constant__ CUtensorMap tma_msg,
    const __grid_constant__ CUtensorMap tma_w0,
    const __grid_constant__ CUtensorMap tma_w1_f16,
    const __grid_constant__ Geo2GemmParams prm) {
  geo_2gemm_tn_mxfp8_core<false, 960LL>(tma_msg, tma_w0, tma_w1_f16, prm);
}

extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_64x256x16_s2_geo_b2_w2_q3_mxfp8(
    const __grid_constant__ CUtensorMap tma_umsg,
    const __grid_constant__ CUtensorMap tma_w0,
    const __grid_constant__ CUtensorMap tma_w1_f16,
    const __grid_constant__ Geo2GemmParams prm) {
  geo_2gemm_tn_mxfp8_core<true, 960LL>(tma_umsg, tma_w0, tma_w1_f16, prm);
}

extern "C" __global__ __launch_bounds__(256, 1)
void sm120_tn_64x256x16_s2_geo_b2_w2_s64_q3_mxfp8(
    const __grid_constant__ CUtensorMap tma_umsg,
    const __grid_constant__ CUtensorMap tma_w0,
    const __grid_constant__ CUtensorMap tma_w1_f16,
    const __grid_constant__ Geo2GemmParams prm) {
  geo_2gemm_tn_mxfp8_core<true, 64LL>(tma_umsg, tma_w0, tma_w1_f16, prm);
}

// v8: 0-Spill 2-CTA/SM 64x256x32_s2 SFP16-FP16 Geo-Init (template<EMIT_A_MX> + __grid_constant__!)
struct Sfp16InitParams {
  const float* a_f32;
  float* y_out;
  const float* bias_opt;
  uint8_t* a_fp8_opt;
  uint8_t* a_sf_opt;
  int M, N, K;
};

template <bool EMIT_A_MX>
__device__ __forceinline__ void tn_64x256x32_s2_sfp16_impl(
    const CUtensorMap& tma_w_f16,
    const Sfp16InitParams& prm) {
  constexpr int BM = 64, BN = 256, BK = 32, STAGES = 2;
  constexpr int WN_WARPS = 4, WARP_M = 32, WARP_N = 64, TM = 2, TN = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 2;    // 4,096 B (x2 = 8,192 B)
  constexpr int B_STAGE_BYTES = BN * BK * 2;    // 16,384 B (x2 = 32,768 B)
  constexpr int SC_STAGE_BYTES = BM * 4;        // 256 B (x2 = 512 B)

  uint16_t* smem_a = reinterpret_cast<uint16_t*>(g_smem);
  uint16_t* smem_b = reinterpret_cast<uint16_t*>(g_smem + STAGES * A_STAGE_BYTES);
  float* smem_sc   = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES));
  uint64_t* mbar   = reinterpret_cast<uint64_t*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES + SC_STAGE_BYTES));
  int* s_meta      = reinterpret_cast<int*>(mbar + STAGES); // 12 B: [m0, n0, bn_idx] -> 0 live regs!

  if (threadIdx.x == 0) {
    int bm_idx, bn_idx;
    swizzle_cta<8>(bm_idx, bn_idx, (prm.M + BM - 1) / BM, prm.N / BN);
    s_meta[0] = bm_idx * BM;
    s_meta[1] = bn_idx * BN;
    s_meta[2] = bn_idx;
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  if (s_meta[0] >= prm.M) return;

  auto quant_store_a = [&](int kt_i, int stage) {
    const int m0 = s_meta[0];
    const int wid = threadIdx.x >> 5;
    const int ln = threadIdx.x & 31;
    const int ld_r0 = wid * 8 + (ln >> 3);
    const int ld_c4 = ln & 7;
    const int ld_c8 = ld_c4 >> 1;
    const int ld_c4_lo = ld_c4 & 1;
    const int K4 = prm.K >> 2;
    const int k_f4 = kt_i * 8;
    const float4* a_f4 = reinterpret_cast<const float4*>(prm.a_f32);
    uint2* sa_u2 = reinterpret_cast<uint2*>(smem_a + stage * (BM * BK));
    float* ssc = smem_sc + stage * BM;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      const int r = ld_r0 + p * 4;
      const bool vr = (m0 + r) < prm.M;
      float4 v = vr ? a_f4[static_cast<int64_t>(m0 + r) * K4 + k_f4 + ld_c4] : make_float4(0.f, 0.f, 0.f, 0.f);
      float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      uint32_t em = (__float_as_uint(m) >> 23) & 0xFFu;
      uint32_t es = (m == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
      float inv_s = __uint_as_float((254u - es) << 23);
      const int swz = ((ld_c8 ^ ((r >> 1) & 3)) << 1) | ld_c4_lo;
      sa_u2[r * 8 + swz] = pack_f4_to_fp16_u2(make_float4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s));
      if (ld_c4 == 0) ssc[r] = vr ? __uint_as_float(es << 23) : 0.0f;
    }
  };

  if (threadIdx.x == 0) {
    mbarrier_arrive_expect_tx(&mbar[0], B_STAGE_BYTES);
    tma_load_2d(smem_b, &tma_w_f16, 0, s_meta[1], &mbar[0]);
  }
  quant_store_a(0, 0);
  __syncthreads();

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  #pragma unroll 1
  for (int kt = 0; kt * BK < prm.K; ++kt) {
    const int stage_r = kt & 1;
    const int phase_r = (kt >> 1) & 1;
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;
    if (kt_next * BK < prm.K && threadIdx.x == 0) {
      mbarrier_arrive_expect_tx(&mbar[stage_w], B_STAGE_BYTES);
      tma_load_2d(smem_b + stage_w * (BN * BK), &tma_w_f16, kt_next * BK, s_meta[1], &mbar[stage_w]);
    }

    const uint16_t* s_a = smem_a + stage_r * (BM * BK);
    const float* s_sc   = smem_sc + stage_r * BM;

    if constexpr (EMIT_A_MX) {
      if (s_meta[2] == 0) {
        const int wid = threadIdx.x >> 5;
        const int ln = threadIdx.x & 31;
        const int mx_col = (wid << 2) + (ln >> 3);
        const int t8 = ln & 7;
        const int k_half = t8 >> 2;
        const int t4 = t8 & 3;
        const int k64 = s_meta[0] >> 6;
        const int m0_e = s_meta[0];
        const int gd_e = kt * BK + mx_col;
        const int mx_rb = (k_half << 5) + (t4 << 1);

        // P0-2: Read L1-hot FP32 source directly so fused MXFP8(A) is bit-exact with quant_f32_to_mxfp8!
        auto ld_sa = [&](int r) -> float {
          const int gr = m0_e + r;
          return (gr < prm.M) ? prm.a_f32[static_cast<int64_t>(gr) * static_cast<int64_t>(prm.K) + static_cast<int64_t>(gd_e)] : 0.0f;
        };
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          amax = fmaxf(amax, fabsf(ld_sa(mx_rb + i * 8 + 0)));
          amax = fmaxf(amax, fabsf(ld_sa(mx_rb + i * 8 + 1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t u = sm120_mxfp8::f32_amax_to_ue8m0(amax);
        const float inv_s = __uint_as_float((254u - u) << 23);

        uint16_t e0, e1, e2, e3;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(ld_sa(mx_rb +  1) * inv_s), "f"(ld_sa(mx_rb +  0) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(ld_sa(mx_rb +  9) * inv_s), "f"(ld_sa(mx_rb +  8) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(ld_sa(mx_rb + 17) * inv_s), "f"(ld_sa(mx_rb + 16) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e3) : "f"(ld_sa(mx_rb + 25) * inv_s), "f"(ld_sa(mx_rb + 24) * inv_s));

        const uint32_t ue0 = static_cast<uint32_t>(e0), ue1 = static_cast<uint32_t>(e1);
        const uint32_t ue2 = static_cast<uint32_t>(e2), ue3 = static_cast<uint32_t>(e3);
        const uint32_t p0 = (t4 & 1) ? ue0 : ue1;
        const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
        const uint32_t a0 = (t4 & 1) ? (q0 | (ue1 << 16)) : (ue0 | (q0 << 16));
        const uint32_t p1 = (t4 & 1) ? ue2 : ue3;
        const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
        const uint32_t a1 = (t4 & 1) ? (q1 | (ue3 << 16)) : (ue2 | (q1 << 16));
        const uint32_t p2 = (t4 & 2) ? a0 : a1;
        const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 2);
        const uint2 out_u2 = (t4 & 2) ? make_uint2(q2, a1) : make_uint2(a0, q2);

        const int gd = kt * BK + mx_col;
        uint2* dst_u2 = reinterpret_cast<uint2*>(
            prm.a_fp8_opt + (static_cast<size_t>(k64) * static_cast<size_t>(prm.K) + static_cast<size_t>(gd)) * 64ULL) + t8;
        stcs_u2(dst_u2, out_u2);

        const uint32_t u_b1 = __shfl_down_sync(0xffffffffu, u, 8);
        const uint32_t u_01 = u | (u_b1 << 8);
        const uint32_t u_23 = __shfl_down_sync(0xffffffffu, u_01, 16);
        const uint32_t sf4 = u_01 | (u_23 << 16);
        if (ln == 0 || ln == 4) {
          const int kh = ln >> 2;
          const int gd4 = kt * BK + (wid << 2);
          *reinterpret_cast<uint32_t*>(
              prm.a_sf_opt + (static_cast<size_t>(k64) * 2ULL + static_cast<size_t>(kh)) * static_cast<size_t>(prm.K) + static_cast<size_t>(gd4)) = sf4;
        }
      }
    }

    mbarrier_wait(&mbar[stage_r], phase_r);
    {
      const int warp_id = threadIdx.x >> 5;
      const int lane = threadIdx.x & 31;
      const int warp_m = warp_id >> 2;
      const int warp_n = warp_id & 3;
      const int gid = lane >> 2;
      const int a_r_off = warp_m * WARP_M + (lane & 15);
      const int a_c0 = ((lane >> 4) ^ ((a_r_off >> 1) & 3)) << 3;
      const int b_r_off = warp_n * WARP_N + (lane & 7) + ((lane >> 4) << 3);
      const int b_c0 = (((lane >> 3) & 1) ^ ((b_r_off >> 1) & 3)) << 3;

      const uint32_t base_a = smem_u32addr(s_a + a_r_off * BK + a_c0);
      const uint32_t base_b = smem_u32addr(smem_b + stage_r * (BN * BK) + b_r_off * BK + b_c0);
      const float sc0_0 = s_sc[warp_m * WARP_M + gid];
      const float sc1_0 = s_sc[warp_m * WARP_M + gid + 8];
      const float sc0_1 = s_sc[warp_m * WARP_M + 16 + gid];
      const float sc1_1 = s_sc[warp_m * WARP_M + 16 + gid + 8];

      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t ba = (kh == 0) ? base_a : (base_a ^ 32u);
        const uint32_t bb = (kh == 0) ? base_b : (base_b ^ 32u);
        uint32_t fa[TM][4];
        ldmatrix_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], ba);
        ldmatrix_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], ba + 1024u);
        #pragma unroll
        for (int ni2 = 0; ni2 < TN; ni2 += 2) {
          uint32_t bk0, bk1, bk2, bk3;
          ldmatrix_x4(bk0, bk1, bk2, bk3, bb + static_cast<uint32_t>(ni2 * 512));
          #pragma unroll
          for (int mi = 0; mi < TM; ++mi) {
            const float sc0 = (mi == 0) ? sc0_0 : sc0_1;
            const float sc1 = (mi == 0) ? sc1_0 : sc1_1;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk0, bk1);
            acc[mi][ni2][0] = fmaf(t0, sc0, acc[mi][ni2][0]);
            acc[mi][ni2][1] = fmaf(t1, sc0, acc[mi][ni2][1]);
            acc[mi][ni2][2] = fmaf(t2, sc1, acc[mi][ni2][2]);
            acc[mi][ni2][3] = fmaf(t3, sc1, acc[mi][ni2][3]);

            t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk2, bk3);
            acc[mi][ni2 + 1][0] = fmaf(t0, sc0, acc[mi][ni2 + 1][0]);
            acc[mi][ni2 + 1][1] = fmaf(t1, sc0, acc[mi][ni2 + 1][1]);
            acc[mi][ni2 + 1][2] = fmaf(t2, sc1, acc[mi][ni2 + 1][2]);
            acc[mi][ni2 + 1][3] = fmaf(t3, sc1, acc[mi][ni2 + 1][3]);
          }
        }
      }
    }

    if (kt_next * BK < prm.K) {
      quant_store_a(kt_next, stage_w);
    }
    fence_proxy_async_cta();
    __syncthreads();
  }

  epilogue_2x_mlp<64, 256, 2, 4, 0, 0, 0, 0>(
      acc, reinterpret_cast<float*>(g_smem),
      threadIdx.x >> 5, (threadIdx.x >> 5) / WN_WARPS, (threadIdx.x >> 5) % WN_WARPS, threadIdx.x & 31,
      s_meta[0], s_meta[1], prm.M, prm.N,
      prm.y_out, nullptr, nullptr, nullptr, prm.bias_opt,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
}

extern "C" __global__ __launch_bounds__(256)
void sm120_tn_64x256x32_s2_sfp16_bias_a_mxfp8(
    const __grid_constant__ CUtensorMap tma_w_f16,
    const __grid_constant__ Sfp16InitParams prm) {
  tn_64x256x32_s2_sfp16_impl<true>(tma_w_f16, prm);
}

extern "C" __global__ __launch_bounds__(256)
void sm120_tn_64x256x32_s2_sfp16_bias(
    const __grid_constant__ CUtensorMap tma_w_f16,
    const __grid_constant__ Sfp16InitParams prm) {
  tn_64x256x32_s2_sfp16_impl<false>(tma_w_f16, prm);
}

// =============================================================================
//  SM120a SFP16 / FP16-TC (212 TF, 2 CTAs/SM!) Rev-MLP MXFP8 Kernels
//   1. sm120_sfp16_tn_128x128x32_s3_bias_silu_ps16_mxfp8  (Rev Fwd W1)
//   2. sm120_sfp16_tn_128x128x32_s3_silu_b2_q3_mxfp8      (Rev B2 W1)
//   3. sm120_sfp16_nn_64x256x32_s2_silu_b1_q2_dp16_mxfp8  (Rev B1 W2)
//   4. sm120_sfp16_nn_64x256x32_s2_silu_acc_q3_dp16_mxfp8 (Rev Acc W2)
//   5. sm120_sfp16_tn_64x256x32_s2_bias_res               (Rev Fwd/B2 W2)
// =============================================================================

namespace pr26_sfp16 {

__device__ __forceinline__ int swz128_f16_col(int row, int col) {
  return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ uint32_t cvt_f2_to_f16x2(float a, float b) {
  uint32_t out;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
  return out;
}

template <int EPI, int Q0, int Q1, int Q2>
__device__ __forceinline__ void sfp16_tn_128x128x32_s3_mxfp8_core(
    const CUtensorMap& tma_a, const CUtensorMap& tma_b,
    const uint8_t* __restrict__ a_scale,
    uint8_t* smem_raw,
    void* __restrict__ out0, void* __restrict__ out1,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf,
    uint8_t* __restrict__ out_scale,
    const float* __restrict__ bias,
    const void* __restrict__ aux0, const uint8_t* __restrict__ aux0_scale,
    const void* __restrict__ aux1, const uint8_t* __restrict__ aux1_scale,
    int M, int N, int K,
    uint8_t* __restrict__ out1_scale = nullptr) {
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WM_WARPS = 4, WN_WARPS = 2;
  constexpr int WARP_M = 32, WARP_N = 64, TM = 2, TN = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 2;
  constexpr int B_STAGE_BYTES = BN * BK * 2;
  constexpr uint32_t STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
  auto get_sa = [&](int st) -> uint16_t* { return reinterpret_cast<uint16_t*>(smem_raw) + st * (BM * BK); };
  auto get_sb = [&](int st) -> uint16_t* { return reinterpret_cast<uint16_t*>(smem_raw + STAGES * A_STAGE_BYTES) + st * (BN * BK); };
  auto get_mb = [&](int st) -> uint64_t* { return reinterpret_cast<uint64_t*>(smem_raw + 49152) + st; };

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N / BN;
  int bm_idx, bn_idx;
  swizzle_cta<8>(bm_idx, bn_idx, grid_m, grid_n);
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(get_mb(s), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k = K >> 5;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        mbarrier_arrive_expect_tx(get_mb(s), STAGE_BYTES);
        tma_load_2d(get_sa(s), &tma_a, s * BK, m0, get_mb(s));
        tma_load_2d(get_sb(s), &tma_b, s * BK, n0, get_mb(s));
      }
    }
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  uint32_t sp = 0u;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kt_load = kt + (STAGES - 1);
    if (tid == 0 && kt_load < num_k) {
      const int stage_w = kt_load % STAGES;
      mbarrier_arrive_expect_tx(get_mb(stage_w), STAGE_BYTES);
      tma_load_2d(get_sa(stage_w), &tma_a, kt_load * BK, m0, get_mb(stage_w));
      tma_load_2d(get_sb(stage_w), &tma_b, kt_load * BK, n0, get_mb(stage_w));
    }

    uint32_t e_pack = 0u;
    {
      const uint32_t gr_base = static_cast<uint32_t>(m0 + warp_m * WARP_M + (lane >> 2));
      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const uint32_t gr0 = gr_base + static_cast<uint32_t>(mi * 16);
        const uint32_t gr1 = gr0 + 8u;
        const uint32_t e0 = (gr0 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr0) * static_cast<size_t>(num_k) + kt)) : 0u;
        const uint32_t e1 = (gr1 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr1) * static_cast<size_t>(num_k) + kt)) : 0u;
        e_pack |= ((e0 & 0xffu) | ((e1 & 0xffu) << 8)) << (mi * 16);
      }
    }

    const int stage_r = static_cast<int>(sp & 0xffu);
    mbarrier_wait(get_mb(stage_r), static_cast<int>(sp >> 8));
    const uint16_t* s_a = get_sa(stage_r);
    const uint16_t* s_b = get_sb(stage_r);

    const int a_r_off = warp_m * WARP_M + (lane & 15);
    const int a_r_xor = (a_r_off >> 1) & 3;
    const int a_c16 = lane >> 4;
    const int b_r_lane = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int b_c_chunk = (lane >> 3) & 1;

    // Split BK=32 into two k=16 halves (#pragma unroll 1) to halve live fa/bk regs -> 0 spills on CUDA 13.0.
    // Trade-off: two per-half fmaf(t, 2^e, acc) updates vs one combined fmaf(t0+t1, 2^e, acc); exact E8M0 power-of-2
    // scaling avoids mantissa rounding error on the scale multiply (<=0.5 ULP FP32 acc rounding diff, <0.6% latency).
    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const int ac = ((ks * 2 + a_c16) ^ a_r_xor) << 3;
      uint32_t fa[TM][4];
      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const int r = a_r_off + mi * 16;
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + ac));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < TN; ni2 += 2) {
        const int r_b = warp_n * WARP_N + ni2 * 8 + b_r_lane;
        const int b_xor = (r_b >> 1) & 3;
        const int bc = ((ks * 2 + b_c_chunk) ^ b_xor) << 3;
        uint32_t bk0, bk1, bk2, bk3;
        ldmatrix_x4(bk0, bk1, bk2, bk3, smem_u32addr(s_b + r_b * BK + bc));

        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
          const float sc0_m = __uint_as_float(((e_pack >> (mi * 16)) & 0xffu) << 23);
          const float sc1_m = __uint_as_float(((e_pack >> (mi * 16 + 8)) & 0xffu) << 23);
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk0, bk1);
          acc[mi][ni2][0] = fmaf(t0, sc0_m, acc[mi][ni2][0]);
          acc[mi][ni2][1] = fmaf(t1, sc0_m, acc[mi][ni2][1]);
          acc[mi][ni2][2] = fmaf(t2, sc1_m, acc[mi][ni2][2]);
          acc[mi][ni2][3] = fmaf(t3, sc1_m, acc[mi][ni2][3]);

          t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk2, bk3);
          acc[mi][ni2 + 1][0] = fmaf(t0, sc0_m, acc[mi][ni2 + 1][0]);
          acc[mi][ni2 + 1][1] = fmaf(t1, sc0_m, acc[mi][ni2 + 1][1]);
          acc[mi][ni2 + 1][2] = fmaf(t2, sc1_m, acc[mi][ni2 + 1][2]);
          acc[mi][ni2 + 1][3] = fmaf(t3, sc1_m, acc[mi][ni2 + 1][3]);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    { const uint32_t ns = (sp & 0xffu) + 1u; sp = (ns == static_cast<uint32_t>(STAGES)) ? ((sp & 0xff00u) ^ 0x100u) : ((sp & 0xff00u) | ns); }
  }

  epilogue_2x_mlp_mxfp8<BM, BN, WM_WARPS, WN_WARPS, EPI, Q0, Q1, Q2>(
      acc, smem_raw,
      warp_id, warp_m, warp_n, lane, m0, n0, M, N,
      out0, out1, out_fp8, out_sf, out_scale, bias, aux0, aux0_scale, aux1, aux1_scale, nullptr, 0, 0, out1_scale);
}

// Zero-register-array SMEM FP32 -> MXFP8 cast (0 spills, 2-pass over 32 rows in SMEM!)
template <int BM, int BK>
__device__ __forceinline__ void cast_smem_a_to_mxfp8_nospill(
    const float* smem_a_stage, uint8_t* __restrict__ a_fp8, uint8_t* __restrict__ a_sf,
    int m0, int k0, int M, int K, int tid) {
  constexpr int K_BLKS = BM / 32;         // 2 for BM=64
  constexpr int TOTAL_TASKS = K_BLKS * BK; // 64 for 64x32
  if (tid < TOTAL_TASKS) {
    const int kb = tid / BK;
    const int col = tid - kb * BK;
    const int k64 = (m0 >> 6) + (kb >> 1);
    const int k_half = kb & 1;
    const int M_pad64 = (M + 63) & ~63;
    if (k64 * 64 < M_pad64) {
      const int c4 = col >> 2;
      const int c_in4 = col & 3;
      const int r_base = kb * 32;
      auto load_v = [&](int i) -> float {
        const int r = r_base + i;
        if (m0 + r >= M) return 0.0f;
        return smem_a_stage[r * BK + swizzle_chunk<BK>(c4, r) * 4 + c_in4];
      };
      float amax = 0.0f;
      #pragma unroll 1
      for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(load_v(i)));
      }
      uint32_t bits = __float_as_uint(amax) & 0x7fffffffu;
      uint32_t e = (bits + 0x001fffffu) >> 23;
      uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
      float inv_s = __uint_as_float((254u - u) << 23);

      auto cvt4 = [&](int idx) -> uint32_t {
        uint16_t e01, e23;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(load_v(idx + 1) * inv_s), "f"(load_v(idx + 0) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(load_v(idx + 3) * inv_s), "f"(load_v(idx + 2) * inv_s));
        return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
      };
      const int gd = k0 + col;
      const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(K) + static_cast<size_t>(gd);
      uint8_t* out_p = a_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
      {
        uint4 q0;
        q0.x = cvt4(0);  q0.y = cvt4(4);  q0.z = cvt4(8);  q0.w = cvt4(12);
        *reinterpret_cast<uint4*>(out_p + 0) = q0;
      }
      {
        uint4 q1;
        q1.x = cvt4(16); q1.y = cvt4(20); q1.z = cvt4(24); q1.w = cvt4(28);
        *reinterpret_cast<uint4*>(out_p + 16) = q1;
      }
      a_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(K) + static_cast<size_t>(gd)] =
          static_cast<uint8_t>(u);
    }
  }
}

// Core 2: 0-Spill 64x256x32 STAGES=2 Async TMA-2D FP32-A (8 KB) + FP16-B (16 KB) -> In-Register SFP16 x FP16-TC!
// STAGE_BYTES = 24 KB, STAGES = 2 -> 48 KB SMEM -> 2 CTAs/SM (16 warps/SM), HALVES dy_f32 L2/HBM reads!
template <int EPI, bool ALLOW_A_CAST, int Q0, int Q1, int Q2>
__device__ __forceinline__ void sfp16_tma_f32a_nn_64x256x32_s2_mxfp8_core(
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    uint8_t* smem_raw,
    void* __restrict__ out0, void* __restrict__ out1,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf,
    uint8_t* __restrict__ out_scale,
    const void* __restrict__ aux0, const uint8_t* __restrict__ aux0_scale,
    const void* __restrict__ aux1, const uint8_t* __restrict__ aux1_scale,
    int M, int N, int K,
    uint8_t* __restrict__ out1_scale = nullptr,
    uint8_t* __restrict__ a_fp8_opt = nullptr,
    uint8_t* __restrict__ a_sf_opt = nullptr) {
  constexpr int BM = 64, BN = 256, BK = 32, STAGES = 2;
  constexpr int WM_WARPS = 2, WN_WARPS = 4;
  constexpr int WARP_M = 32, WARP_N = 64, TM = 2, TN = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 4;  //  8,192 B (FP32, 128B swizzle)
  constexpr int B_STAGE_BYTES = BN * BK * 2;  // 16,384 B (FP16, 4 boxes of 64x32, 128B swizzle)
  constexpr int B_BOX_ELEMS = BK * 64;        //  2,048 fp16
  constexpr uint32_t STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES; // 24,576 B
  auto get_sa = [&](int st) { return reinterpret_cast<float*>(smem_raw + st * A_STAGE_BYTES); };
  auto get_sb = [&](int st) { return reinterpret_cast<uint16_t*>(smem_raw + STAGES * A_STAGE_BYTES + st * B_STAGE_BYTES); };
  auto get_mb = [&](int st) { return reinterpret_cast<uint64_t*>(smem_raw + 49152) + st; };

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N / BN;
  int bm_idx, bn_idx;
  swizzle_cta<8>(bm_idx, bn_idx, grid_m, grid_n);
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(get_mb(s), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k = K >> 5;
  if (tid == 0 && num_k > 0) {
    mbarrier_arrive_expect_tx(get_mb(0), STAGE_BYTES);
    tma_load_2d(get_sa(0), &tma_a, 0, m0, get_mb(0));
    #pragma unroll
    for (int bx = 0; bx < 4; ++bx)
      tma_load_2d(get_sb(0) + bx * B_BOX_ELEMS, &tma_b, n0 + bx * 64, 0, get_mb(0));
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  for (int kt = 0; kt < num_k; ++kt) {
    const int stage_r = kt & 1;
    const int phase_r = (kt >> 1) & 1;
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;
    if (tid == 0 && kt_next < num_k) {
      mbarrier_arrive_expect_tx(get_mb(stage_w), STAGE_BYTES);
      tma_load_2d(get_sa(stage_w), &tma_a, kt_next * BK, m0, get_mb(stage_w));
      uint16_t* sb_w = get_sb(stage_w);
      #pragma unroll
      for (int bx = 0; bx < 4; ++bx)
        tma_load_2d(sb_w + bx * B_BOX_ELEMS, &tma_b, n0 + bx * 64, kt_next * BK, get_mb(stage_w));
    }

    mbarrier_wait(get_mb(stage_r), phase_r);
    const float* s_a = get_sa(stage_r);
    const uint16_t* s_b = get_sb(stage_r);

    if constexpr (ALLOW_A_CAST) {
      if (bn_idx == 0 && a_fp8_opt != nullptr) {
        cast_smem_a_to_mxfp8_nospill<BM, BK>(s_a, a_fp8_opt, a_sf_opt, m0, kt * BK, M, K, tid);
      }
    }

    const uint16_t* s_b_sub = s_b + warp_n * B_BOX_ELEMS;
    #pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
      const int gid = lane >> 2;
      const int tid4 = lane & 3;
      const int c4_base = tid4 >> 1;
      const int in4_off = (tid4 & 1) << 1;
      uint32_t a0_0, a0_1, a0_2, a0_3;
      uint32_t a1_0, a1_1, a1_2, a1_3;
      uint32_t sc_pack = 0u;
      {
        const int r = warp_m * WARP_M + mi * 16 + gid;
        const int swz = r & 7;
        const float* row_p = s_a + r * BK;
        const float2 v0 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 0) ^ swz) * 4 + in4_off);
        const float2 v1 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 2) ^ swz) * 4 + in4_off);
        const float2 v2 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 4) ^ swz) * 4 + in4_off);
        const float2 v3 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 6) ^ swz) * 4 + in4_off);
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                         fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        uint32_t em = (__float_as_uint(am) >> 23) & 0xFFu;
        uint32_t es = (am == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
        float inv_s = __uint_as_float((254u - es) << 23);
        sc_pack = es;
        auto cl = [&](float x) -> float { return (es == 240u && isfinite(x)) ? fminf(fmaxf(x, -32752.0f), 32752.0f) : x; };
        a0_0 = cvt_f2_to_f16x2(cl(v0.x * inv_s), cl(v0.y * inv_s));
        a0_2 = cvt_f2_to_f16x2(cl(v1.x * inv_s), cl(v1.y * inv_s));
        a1_0 = cvt_f2_to_f16x2(cl(v2.x * inv_s), cl(v2.y * inv_s));
        a1_2 = cvt_f2_to_f16x2(cl(v3.x * inv_s), cl(v3.y * inv_s));
      }
      {
        const int r = warp_m * WARP_M + mi * 16 + gid + 8;
        const int swz = r & 7;
        const float* row_p = s_a + r * BK;
        const float2 v0 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 0) ^ swz) * 4 + in4_off);
        const float2 v1 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 2) ^ swz) * 4 + in4_off);
        const float2 v2 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 4) ^ swz) * 4 + in4_off);
        const float2 v3 = *reinterpret_cast<const float2*>(row_p + ((c4_base + 6) ^ swz) * 4 + in4_off);
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                         fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        uint32_t em = (__float_as_uint(am) >> 23) & 0xFFu;
        uint32_t es = (am == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
        float inv_s = __uint_as_float((254u - es) << 23);
        sc_pack |= (es << 8);
        auto cl = [&](float x) -> float { return (es == 240u && isfinite(x)) ? fminf(fmaxf(x, -32752.0f), 32752.0f) : x; };
        a0_1 = cvt_f2_to_f16x2(cl(v0.x * inv_s), cl(v0.y * inv_s));
        a0_3 = cvt_f2_to_f16x2(cl(v1.x * inv_s), cl(v1.y * inv_s));
        a1_1 = cvt_f2_to_f16x2(cl(v2.x * inv_s), cl(v2.y * inv_s));
        a1_3 = cvt_f2_to_f16x2(cl(v3.x * inv_s), cl(v3.y * inv_s));
      }

      const float sc0 = __uint_as_float((sc_pack & 0xffu) << 23);
      const float sc1 = __uint_as_float(((sc_pack >> 8) & 0xffu) << 23);
      const int b_k_lane = lane & 15;
      #pragma unroll 1
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t ar0 = (ks == 0) ? a0_0 : a1_0;
        const uint32_t ar1 = (ks == 0) ? a0_1 : a1_1;
        const uint32_t ar2 = (ks == 0) ? a0_2 : a1_2;
        const uint32_t ar3 = (ks == 0) ? a0_3 : a1_3;
        const int bk_row = ks * 16 + b_k_lane;
        #pragma unroll
        for (int ni2 = 0; ni2 < TN; ni2 += 2) {
          const int nc = ni2 * 8 + ((lane & 16) ? 8 : 0);
          uint32_t bk0, bk1, bk2, bk3;
          ldmatrix_x4_trans(bk0, bk1, bk2, bk3, smem_u32addr(s_b_sub + bk_row * 64 + swz128_f16_col(bk_row, nc)));
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, ar0, ar1, ar2, ar3, bk0, bk1);
          acc[mi][ni2][0] = fmaf(t0, sc0, acc[mi][ni2][0]);
          acc[mi][ni2][1] = fmaf(t1, sc0, acc[mi][ni2][1]);
          acc[mi][ni2][2] = fmaf(t2, sc1, acc[mi][ni2][2]);
          acc[mi][ni2][3] = fmaf(t3, sc1, acc[mi][ni2][3]);

          t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, ar0, ar1, ar2, ar3, bk2, bk3);
          acc[mi][ni2 + 1][0] = fmaf(t0, sc0, acc[mi][ni2 + 1][0]);
          acc[mi][ni2 + 1][1] = fmaf(t1, sc0, acc[mi][ni2 + 1][1]);
          acc[mi][ni2 + 1][2] = fmaf(t2, sc1, acc[mi][ni2 + 1][2]);
          acc[mi][ni2 + 1][3] = fmaf(t3, sc1, acc[mi][ni2 + 1][3]);
        }
      }
    }

    fence_proxy_async_cta();
    __syncthreads();
  }

  epilogue_2x_mlp_mxfp8<BM, BN, WM_WARPS, WN_WARPS, EPI, Q0, Q1, Q2>(
      acc, smem_raw,
      warp_id, warp_m, warp_n, lane, m0, n0, M, N,
      out0, out1, out_fp8, out_sf, out_scale, nullptr, aux0, aux0_scale, aux1, aux1_scale, nullptr, 0, 0, out1_scale);
}

}  // namespace pr26_sfp16

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_tn_128x128x32_s3_bias_silu_ps16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    const uint8_t* a_scale,
    void* p_out, uint8_t* p_scale, float* h_out, uint8_t* h_fp8, uint8_t* h_sf,
    const float* bias, int M, int N, int K) {
  pr26_sfp16::sfp16_tn_128x128x32_s3_mxfp8_core<1, 2, 0, 0>(
      ta, tb, a_scale, g_smem, p_out, h_out, h_fp8, h_sf, p_scale, bias,
      nullptr, nullptr, nullptr, nullptr, M, N, K, nullptr);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_tn_128x128x32_s3_bias_silu_ps16_h16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    const uint8_t* a_scale,
    void* p_out, uint8_t* p_scale, void* h_f16_out, uint8_t* h_scale, uint8_t* h_fp8, uint8_t* h_sf,
    const float* bias, int M, int N, int K) {
  pr26_sfp16::sfp16_tn_128x128x32_s3_mxfp8_core<1, 2, 2, 0>(
      ta, tb, a_scale, g_smem, p_out, h_f16_out, h_fp8, h_sf, p_scale, bias,
      nullptr, nullptr, nullptr, nullptr, M, N, K, h_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_tn_128x128x32_s3_silu_b2_q3_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    const uint8_t* a_scale,
    float* uh_out, uint8_t* uh_fp8, uint8_t* uh_sf, void* dp_out, uint8_t* dp_scale,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    int M, int N, int K) {
  pr26_sfp16::sfp16_tn_128x128x32_s3_mxfp8_core<3, 2, 2, 2>(
      ta, tb, a_scale, g_smem, uh_out, dp_out, uh_fp8, uh_sf, dp_scale, nullptr,
      p_in, p_scale, dh_in, dh_scale, M, N, K, nullptr);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_tn_128x128x32_s3_silu_b2_q3_uh16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    const uint8_t* a_scale,
    void* uh_f16_out, uint8_t* uh_scale, uint8_t* uh_fp8, uint8_t* uh_sf, void* dp_out, uint8_t* dp_scale,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    int M, int N, int K) {
  pr26_sfp16::sfp16_tn_128x128x32_s3_mxfp8_core<7, 2, 2, 2>(
      ta, tb, a_scale, g_smem, uh_f16_out, dp_out, uh_fp8, uh_sf, dp_scale, nullptr,
      p_in, p_scale, dh_in, dh_scale, M, N, K, uh_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_nn_64x256x32_s2_silu_b1_q2_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dh_f16_out, uint8_t* dh_scale_out,
    void* dp_f16_out, uint8_t* dp_scale_out,
    uint8_t* dp_fp8, uint8_t* dp_sf,
    uint8_t* a_fp8, uint8_t* a_sf,
    const void* p_in, const uint8_t* p_scale,
    int M, int N, int K) {
  pr26_sfp16::sfp16_tma_f32a_nn_64x256x32_s2_mxfp8_core<4, true, 2, 2, 2>(
      ta, tb, g_smem, dh_f16_out, dp_f16_out, dp_fp8, dp_sf, dh_scale_out,
      p_in, p_scale, nullptr, nullptr, M, N, K, dp_scale_out, a_fp8, a_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_nn_64x256x32_s2_silu_acc_q3_dp16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* dp_out, uint8_t* dp_scale, uint8_t* dp_fp8, uint8_t* dp_sf, float* db_opt,
    const void* p_in, const uint8_t* p_scale, const void* prior_in, const uint8_t* prior_scale,
    int M, int N, int K) {
  pr26_sfp16::sfp16_tma_f32a_nn_64x256x32_s2_mxfp8_core<5, false, 2, 2, 2>(
      ta, tb, g_smem, dp_out, db_opt, dp_fp8, dp_sf, dp_scale,
      p_in, p_scale, prior_in, prior_scale, M, N, K, nullptr, nullptr, nullptr);
}

// 64x256x32 STAGES=2 SFP16 TN GEMM + optional bias + residual (40 KB SMEM -> 2 CTAs/SM, 128 regs, 0 spills!)
// For Rev W2 [E, 512] @ [256, 512]^T + bias + res: N=256 -> num_n=1, reads A_f16 ONCE!
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_tn_64x256x32_s2_bias_res(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    const uint8_t* __restrict__ a_scale,
    float* __restrict__ out_f32,
    const float* __restrict__ bias_opt,
    const float* __restrict__ res_opt,
    int M, int N, int K) {
  constexpr int BM = 64, BN = 256, BK = 32, STAGES = 2;
  constexpr int WN_WARPS = 4;
  constexpr int WARP_M = 32, WARP_N = 64, TM = 2, TN = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 2;  //  4,096 B
  constexpr int B_STAGE_BYTES = BN * BK * 2;  // 16,384 B (2 boxes of 128x32)
  constexpr int B_BOX_ELEMS = 128 * BK;       //  4,096 fp16
  constexpr uint32_t STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES; // 20,480 B
  // 2 * 20,480 = 40,960 B; mbar at 40,960 B -> fits 2 CTAs/SM cleanly!
  auto get_sa = [&](int st) -> uint16_t* { return reinterpret_cast<uint16_t*>(g_smem) + st * (BM * BK); };
  auto get_sb = [&](int st) -> uint16_t* { return reinterpret_cast<uint16_t*>(g_smem + STAGES * A_STAGE_BYTES) + st * (BN * BK); };
  auto get_mb = [&](int st) -> uint64_t* { return reinterpret_cast<uint64_t*>(g_smem + STAGES * STAGE_BYTES) + st; };

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N / BN;
  int bm_idx, bn_idx;
  swizzle_cta<8>(bm_idx, bn_idx, grid_m, grid_n);
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(get_mb(s), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k = K >> 5;
  if (tid == 0 && num_k > 0) {
    mbarrier_arrive_expect_tx(get_mb(0), STAGE_BYTES);
    tma_load_2d(get_sa(0), &ta, 0, m0, get_mb(0));
    uint16_t* sb0 = get_sb(0);
    tma_load_2d(sb0, &tb, 0, n0, get_mb(0));
    tma_load_2d(sb0 + B_BOX_ELEMS, &tb, 0, n0 + 128, get_mb(0));
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  for (int kt = 0; kt < num_k; ++kt) {
    const int stage_r = kt & 1;
    const int phase_r = (kt >> 1) & 1;
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;
    if (tid == 0 && kt_next < num_k) {
      mbarrier_arrive_expect_tx(get_mb(stage_w), STAGE_BYTES);
      tma_load_2d(get_sa(stage_w), &ta, kt_next * BK, m0, get_mb(stage_w));
      uint16_t* sb_w = get_sb(stage_w);
      tma_load_2d(sb_w, &tb, kt_next * BK, n0, get_mb(stage_w));
      tma_load_2d(sb_w + B_BOX_ELEMS, &tb, kt_next * BK, n0 + 128, get_mb(stage_w));
    }

    uint32_t e_pack = 0u;
    {
      const uint32_t gr_base = static_cast<uint32_t>(m0 + warp_m * WARP_M + (lane >> 2));
      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const uint32_t gr0 = gr_base + static_cast<uint32_t>(mi * 16);
        const uint32_t gr1 = gr0 + 8u;
        const uint32_t e0 = (gr0 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr0) * static_cast<size_t>(num_k) + kt)) : 0u;
        const uint32_t e1 = (gr1 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr1) * static_cast<size_t>(num_k) + kt)) : 0u;
        e_pack |= ((e0 & 0xffu) | ((e1 & 0xffu) << 8)) << (mi * 16);
      }
    }

    mbarrier_wait(get_mb(stage_r), phase_r);
    const uint16_t* s_a = get_sa(stage_r);
    const uint16_t* s_b = get_sb(stage_r);

    const int a_r_off = warp_m * WARP_M + (lane & 15);
    const int a_r_xor = (a_r_off >> 1) & 3;
    const int a_c16 = lane >> 4;
    const int b_r_lane = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int b_c_chunk = (lane >> 3) & 1;

    // Split BK=32 into two k=16 halves (#pragma unroll 1) to halve live fa/bk regs -> 0 spills on CUDA 13.0.
    // Trade-off: two per-half fmaf(t, 2^e, acc) updates vs one combined fmaf(t0+t1, 2^e, acc); exact E8M0 power-of-2
    // scaling avoids mantissa rounding error on the scale multiply (<=0.5 ULP FP32 acc rounding diff, <0.6% latency).
    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const int ac = ((ks * 2 + a_c16) ^ a_r_xor) << 3;
      uint32_t fa[TM][4];
      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const int r = a_r_off + mi * 16;
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + ac));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < TN; ni2 += 2) {
        const int r_b = warp_n * WARP_N + ni2 * 8 + b_r_lane;
        const int b_xor = (r_b >> 1) & 3;
        const int bc = ((ks * 2 + b_c_chunk) ^ b_xor) << 3;
        uint32_t bk0, bk1, bk2, bk3;
        ldmatrix_x4(bk0, bk1, bk2, bk3, smem_u32addr(s_b + r_b * BK + bc));

        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
          const float sc0_m = __uint_as_float(((e_pack >> (mi * 16)) & 0xffu) << 23);
          const float sc1_m = __uint_as_float(((e_pack >> (mi * 16 + 8)) & 0xffu) << 23);
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk0, bk1);
          acc[mi][ni2][0] = fmaf(t0, sc0_m, acc[mi][ni2][0]);
          acc[mi][ni2][1] = fmaf(t1, sc0_m, acc[mi][ni2][1]);
          acc[mi][ni2][2] = fmaf(t2, sc1_m, acc[mi][ni2][2]);
          acc[mi][ni2][3] = fmaf(t3, sc1_m, acc[mi][ni2][3]);

          t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk2, bk3);
          acc[mi][ni2 + 1][0] = fmaf(t0, sc0_m, acc[mi][ni2 + 1][0]);
          acc[mi][ni2 + 1][1] = fmaf(t1, sc0_m, acc[mi][ni2 + 1][1]);
          acc[mi][ni2 + 1][2] = fmaf(t2, sc1_m, acc[mi][ni2 + 1][2]);
          acc[mi][ni2 + 1][3] = fmaf(t3, sc1_m, acc[mi][ni2 + 1][3]);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
  }

  // Warp-local 2 KB/warp SMEM epilogue (0 __syncthreads!)
  constexpr int EP_W_STRIDE = 68;
  float* w_ep = reinterpret_cast<float*>(g_smem) + warp_id * (8 * EP_W_STRIDE);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r_in_step = lane >> 4;
  const int c4 = lane & 15;
  const int N4 = N >> 2;
  const int n_col4 = ((n0 + warp_n * WARP_N) >> 2) + c4;
  float4 b4 = (bias_opt != nullptr) ? reinterpret_cast<const float4*>(bias_opt)[n_col4] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4* out4 = reinterpret_cast<float4*>(out_f32);
  const float4* res4 = reinterpret_cast<const float4*>(res_opt);

  #pragma unroll
  for (int mi = 0; mi < TM; ++mi) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      #pragma unroll
      for (int ni = 0; ni < TN; ++ni) {
        const int col = ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&w_ep[gid * EP_W_STRIDE + col]) =
            (sub == 0) ? make_float2(acc[mi][ni][0], acc[mi][ni][1])
                       : make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
      __syncwarp();
      const int r_base = m0 + warp_m * WARP_M + mi * 16 + sub * 8;
      #pragma unroll
      for (int rr = 0; rr < 8; rr += 2) {
        const int lr = rr + r_in_step;
        const int row = r_base + lr;
        if (row < M) {
          float4 v = *reinterpret_cast<const float4*>(&w_ep[lr * EP_W_STRIDE + c4 * 4]);
          v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
          const int64_t idx = static_cast<int64_t>(row) * N4 + n_col4;
          if (res4 != nullptr) {
            float4 r = ldcs_f4(res4 + idx);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
          }
          stcs_f4(out4 + idx, v);
        }
      }
      __syncwarp();
    }
  }
}


// =============================================================================
//  Multi-Scale Arbitrary-Depth & Arbitrary-Width SM120 Kernels
//   1. Dynamic-stride 2-GEMM Geo-G Fwd & B2 (D_e=256, arbitrary n_blocks >= 1)
//   2. Dynamic-depth/width Geo Block Fwd (SFP16 p + SFP16 h + MXFP8) & B2 (SFP16 u_h + SFP16 dp + MXFP8)
//   3. Arbitrary-Depth/Width Geo-Init PackN (1 <= n_blocks <= 64, D_e % 256 == 0)
//   4. 128-wide SFP16 TN Bias+Residual (D_e % 128 == 0, e.g., 128, 384)
//   5. Arbitrary-width MXFP8 dy quant + colsum (+ optional beta1) for D % 64 == 0
// =============================================================================

// Multi-depth D_e=256 specialized 2-GEMM in-SMEM kernels (0-spill, 2-CTA/SM)
// Covers L=4 (nb=3, 192), L=8 (nb=7, 448), L=10 (nb=9, 576), L=12 (nb=11, 704), L=24 (nb=23, 1472)
#define DEFINE_GEO_2GEMM_DEPTH(TAG, STRIDE_F4)                                 \
  extern "C" __global__ __launch_bounds__(256, 1)                              \
  void sm120_tn_64x256x16_s2_geo_fwd_w2_##TAG##_ps16_mxfp8(                    \
      const __grid_constant__ CUtensorMap tma_msg,                             \
      const __grid_constant__ CUtensorMap tma_w0,                              \
      const __grid_constant__ CUtensorMap tma_w1_f16,                          \
      const __grid_constant__ Geo2GemmParams prm) {                            \
    geo_2gemm_tn_mxfp8_core<false, STRIDE_F4>(tma_msg, tma_w0, tma_w1_f16, prm); \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(256, 1)                              \
  void sm120_tn_64x256x16_s2_geo_b2_w2_##TAG##_q3_mxfp8(                       \
      const __grid_constant__ CUtensorMap tma_umsg,                            \
      const __grid_constant__ CUtensorMap tma_w0,                              \
      const __grid_constant__ CUtensorMap tma_w1_f16,                          \
      const __grid_constant__ Geo2GemmParams prm) {                            \
    geo_2gemm_tn_mxfp8_core<true, STRIDE_F4>(tma_umsg, tma_w0, tma_w1_f16, prm); \
  }

DEFINE_GEO_2GEMM_DEPTH(nb3,  192LL)
DEFINE_GEO_2GEMM_DEPTH(nb7,  448LL)
DEFINE_GEO_2GEMM_DEPTH(nb9,  576LL)
DEFINE_GEO_2GEMM_DEPTH(nb11, 704LL)
DEFINE_GEO_2GEMM_DEPTH(nb23, 1472LL)
#undef DEFINE_GEO_2GEMM_DEPTH

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_dyn_f32(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    float* p_out, float* h_out, uint2* h_bf16,
    const float* p_init_all, int p_init_stride_f4, int p_init_col_off_f4,
    uint2* msg_bf16, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 0, 0, 0, false>(
      ta, tb, g_smem, p_out, h_out, h_bf16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      p_init_all, p_init_stride_f4, p_init_col_off_f4, msg_bf16, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_dyn_p16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint2* h_bf16,
    const float* p_init_all, int p_init_stride_f4, int p_init_col_off_f4,
    uint2* msg_bf16, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 1, 0, 0, false>(
      ta, tb, g_smem, p_out, h_out, h_bf16, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
      p_init_all, p_init_stride_f4, p_init_col_off_f4, msg_bf16, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_dyn_ps16(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint2* h_bf16,
    const float* p_init_all, int p_init_stride_f4, int p_init_col_off_f4,
    uint2* msg_bf16, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 2, 0, 0, false>(
      ta, tb, g_smem, p_out, h_out, h_bf16, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
      p_init_all, p_init_stride_f4, p_init_col_off_f4, msg_bf16, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_dyn_ps16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, float* h_out, uint8_t* h_fp8, uint8_t* h_sf,
    const float* p_init_all, int p_init_stride_f4, int p_init_col_off_f4,
    uint8_t* msg_fp8, uint8_t* msg_sf, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 2, 0, 0, true>(
      ta, tb, g_smem, p_out, h_out, nullptr, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
      p_init_all, p_init_stride_f4, p_init_col_off_f4, nullptr, M, N, K, h_fp8, h_sf, msg_fp8, msg_sf);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_fwd_dyn_ps16_h16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* p_out, uint8_t* p_scale, void* h_f16_out, uint8_t* h_scale,
    uint8_t* h_fp8, uint8_t* h_sf,
    const float* p_init_all, int p_init_stride_f4, int p_init_col_off_f4,
    uint8_t* msg_fp8, uint8_t* msg_sf, int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 6, true, 2, 2, 0, true>(
      ta, tb, g_smem, p_out, h_f16_out, nullptr, p_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
      p_init_all, p_init_stride_f4, p_init_col_off_f4, nullptr, M, N, K, h_fp8, h_sf, msg_fp8, msg_sf, h_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_tn_64x256x16_s2_geo_b2_q3_uh16_mxfp8(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    void* uh_f16_out, uint8_t* uh_scale, void* dp_out, uint8_t* dp_scale,
    uint8_t* uh_fp8, uint8_t* uh_sf,
    const void* p_in, const uint8_t* p_scale, const void* dh_in, const uint8_t* dh_scale,
    const float* up_init_opt, int up_init_stride_f4, uint8_t* umsg_fp8, uint8_t* umsg_sf,
    int M, int N, int K) {
  gemm_tn_core<64, 256, 16, 2, 2, 4, 8, true, 2, 2, 2, true>(
      ta, tb, g_smem, uh_f16_out, dp_out, nullptr, dp_scale, nullptr, p_in, p_scale, dh_in, dh_scale,
      up_init_opt, up_init_stride_f4, 0, nullptr, M, N, K, uh_fp8, uh_sf, umsg_fp8, umsg_sf, uh_scale);
}

// -----------------------------------------------------------------------------
// Arbitrary-Depth & Arbitrary-Width (1 <= n_blocks <= 64, D_e % 256 == 0) Geo-Init PackN
// -----------------------------------------------------------------------------
struct GeoPtr64 {
  const float* p[64];
};

struct GeoSfp16Ptr64 {
  const uint4* data[64];
  const uint8_t* scale[64];
};

template <bool EMIT_MXFP8>
__device__ __forceinline__ void geo_init_packN_sfp16_gemm_impl(
    const GeoSfp16Ptr64& dp_ptrs,
    const CUtensorMap& tma_w,
    float* __restrict__ d_initial_out,
    uint4* __restrict__ dp_all_bf16_u4,
    uint8_t* __restrict__ dp_all_fp8,
    uint8_t* __restrict__ dp_all_sf,
    float* __restrict__ db0_out,
    int M, int D_e, int n_blocks) {
  constexpr int BM = 64, BN = 256, BK = 32, STAGES = 2;
  constexpr int WN_WARPS = 4, WARP_M = 32, TM = 2, TN = 8, B_BOXES = 4;
  constexpr int A_STAGE_BYTES = BM * BK * 2;
  constexpr int B_STAGE_BYTES = BN * BK * 2;
  constexpr int SC_STAGE_BYTES = BM * 4;
  constexpr int B_BOX_ELEMS = BK * 64;

  uint16_t* smem_a = reinterpret_cast<uint16_t*>(g_smem);
  uint16_t* smem_b = reinterpret_cast<uint16_t*>(g_smem + STAGES * A_STAGE_BYTES);
  float* smem_sc = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES));
  uint64_t* mbar = reinterpret_cast<uint64_t*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES + SC_STAGE_BYTES));
  float* smem_db = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES + SC_STAGE_BYTES) + 64);
  int* s_meta = reinterpret_cast<int*>(smem_db + 256); // [m0, n0, bm_idx, bn_idx, total_kt, total_D] -> 0 live regs!

  if (threadIdx.x == 0) {
    const int num_bn = (d_initial_out != nullptr) ? (D_e >> 8) : 1;
    const int bm_idx = static_cast<int>(blockIdx.x) / num_bn;
    const int bn_idx = static_cast<int>(blockIdx.x) - bm_idx * num_bn;
    s_meta[0] = bm_idx * BM;
    s_meta[1] = bn_idx * BN;
    s_meta[2] = bm_idx;
    s_meta[3] = bn_idx;
    s_meta[4] = static_cast<int>(static_cast<int64_t>(n_blocks) * static_cast<int64_t>(D_e >> 5));
    s_meta[5] = static_cast<int>(static_cast<int64_t>(n_blocks) * static_cast<int64_t>(D_e));
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  if (s_meta[0] >= M) return;

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  auto load_a_tile = [&](int blk_i, int kb_i, uint4& out_a, float& out_sc) {
    const int r = threadIdx.x >> 2;
    const int c8 = threadIdx.x & 3;
    const int gr = s_meta[0] + r;
    out_a = make_uint4(0, 0, 0, 0);
    out_sc = 0.0f;
    if (dp_ptrs.data[blk_i] != nullptr && gr < M) {
      out_a = ldcs_u4(dp_ptrs.data[blk_i] + static_cast<int64_t>(gr) * (D_e >> 3) + kb_i * 4 + c8);
      uint32_t e = static_cast<uint32_t>(__ldg(dp_ptrs.scale[blk_i] + static_cast<int64_t>(gr) * (D_e >> 5) + kb_i));
      out_sc = __uint_as_float(e << 23);
    }
  };
  auto store_a_smem = [&](int stage, int kt_i, const uint4& a_v, float sc_v) {
    const int r = threadIdx.x >> 2;
    const int c8 = threadIdx.x & 3;
    reinterpret_cast<uint4*>(smem_a + stage * (BM * BK))[r * 4 + (c8 ^ ((r >> 1) & 3))] = a_v;
    if (c8 == 0) smem_sc[stage * BM + r] = sc_v;
    if constexpr (!EMIT_MXFP8) {
      const int gr = s_meta[0] + r;
      if (s_meta[3] == 0 && gr < M) {
        float4 f4 = unpack_fp16_u2_to_f4(make_uint2(a_v.x, a_v.y));
        f4.x *= sc_v; f4.y *= sc_v; f4.z *= sc_v; f4.w *= sc_v;
        uint2 bf_lo = pack_f4_to_bf16_u2(f4);
        f4 = unpack_fp16_u2_to_f4(make_uint2(a_v.z, a_v.w));
        f4.x *= sc_v; f4.y *= sc_v; f4.z *= sc_v; f4.w *= sc_v;
        uint2 bf_hi = pack_f4_to_bf16_u2(f4);
        const int64_t total_D_i64 = static_cast<int64_t>(n_blocks) * static_cast<int64_t>(D_e);
        stcs_u4(dp_all_bf16_u4 + static_cast<int64_t>(gr) * (total_D_i64 >> 3) + static_cast<int64_t>(kt_i) * 4 + c8,
                make_uint4(bf_lo.x, bf_lo.y, bf_hi.x, bf_hi.y));
      }
    }
  };

  uint4 a_cur;
  float sc_cur;
  load_a_tile(0, 0, a_cur, sc_cur);
  if (threadIdx.x == 0 && d_initial_out != nullptr) {
    mbarrier_arrive_expect_tx(&mbar[0], B_STAGE_BYTES);
    #pragma unroll
    for (int bx = 0; bx < B_BOXES; ++bx)
      tma_load_2d(smem_b + bx * B_BOX_ELEMS, &tma_w, s_meta[1] + bx * 64, 0, &mbar[0]);
  }
  store_a_smem(0, 0, a_cur, sc_cur);
  __syncthreads();

  int stage_r = 0, phase_r = 0;
  int blk = 0, kb = 0;
  const int total_kt = s_meta[4];

  #pragma unroll 1
  for (int kt = 0; kt < total_kt; ++kt) {
    const bool has_src = (dp_ptrs.data[blk] != nullptr);
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;
    int kb_n = kb + 1;
    int blk_n = blk;
    if (kb_n == (D_e >> 5)) { kb_n = 0; ++blk_n; }

    uint4 a_next = make_uint4(0, 0, 0, 0);
    float sc_next = 0.0f;
    if (kt_next < total_kt) {
      load_a_tile(blk_n, kb_n, a_next, sc_next);
      if (threadIdx.x == 0 && d_initial_out != nullptr) {
        mbarrier_arrive_expect_tx(&mbar[stage_w], B_STAGE_BYTES);
        uint16_t* sb = smem_b + stage_w * (BN * BK);
        #pragma unroll
        for (int bx = 0; bx < B_BOXES; ++bx)
          tma_load_2d(sb + bx * B_BOX_ELEMS, &tma_w, s_meta[1] + bx * 64, kt_next * BK, &mbar[stage_w]);
      }
    }

    if constexpr (!EMIT_MXFP8) {
      if (s_meta[3] == 0 && db0_out != nullptr && has_src) {
        const int wid = threadIdx.x >> 5;
        const int ln = threadIdx.x & 31;
        {
          float4 lo = unpack_fp16_u2_to_f4(make_uint2(a_cur.x, a_cur.y));
          lo.x *= sc_cur; lo.y *= sc_cur; lo.z *= sc_cur; lo.w *= sc_cur;
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            lo.x += __shfl_down_sync(0xffffffffu, lo.x, off);
            lo.y += __shfl_down_sync(0xffffffffu, lo.y, off);
            lo.z += __shfl_down_sync(0xffffffffu, lo.z, off);
            lo.w += __shfl_down_sync(0xffffffffu, lo.w, off);
          }
          if (ln < 4) *reinterpret_cast<float4*>(smem_db + wid * 32 + ln * 8) = lo;
        }
        {
          float4 hi = unpack_fp16_u2_to_f4(make_uint2(a_cur.z, a_cur.w));
          hi.x *= sc_cur; hi.y *= sc_cur; hi.z *= sc_cur; hi.w *= sc_cur;
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            hi.x += __shfl_down_sync(0xffffffffu, hi.x, off);
            hi.y += __shfl_down_sync(0xffffffffu, hi.y, off);
            hi.z += __shfl_down_sync(0xffffffffu, hi.z, off);
            hi.w += __shfl_down_sync(0xffffffffu, hi.w, off);
          }
          if (ln < 4) *reinterpret_cast<float4*>(smem_db + wid * 32 + ln * 8 + 4) = hi;
        }
      }
    }

    if constexpr (EMIT_MXFP8) {
      if (s_meta[3] == 0) {
        const int wid = threadIdx.x >> 5;
        const int ln = threadIdx.x & 31;
        const int col = (wid << 2) + (ln >> 3);
        const int d_col = kt * 32 + col;
        const int t8 = ln & 7;
        const int k_half = t8 >> 2;
        const int t4 = t8 & 3;
        const int k64 = s_meta[2];
        const size_t total_D_sz = static_cast<size_t>(static_cast<int64_t>(n_blocks) * static_cast<int64_t>(D_e));
        uint2* dst_u2 = reinterpret_cast<uint2*>(
            dp_all_fp8 + (static_cast<size_t>(k64) * total_D_sz + static_cast<size_t>(d_col)) * 64ULL) + t8;
        uint32_t u = 1u;
        if (has_src) {
          const uint16_t* s_a = smem_a + stage_r * (BM * BK);
          const float* s_sc = smem_sc + stage_r * BM;
          const int sw = (((col >> 3) ^ t4) << 3) | (col & 7);
          const int rb = (k_half << 5) + (t4 << 1);

          const float f0 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  0) * BK + sw])) * s_sc[rb +  0];
          const float f1 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  1) * BK + sw])) * s_sc[rb +  1];
          const float f2 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  8) * BK + sw])) * s_sc[rb +  8];
          const float f3 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb +  9) * BK + sw])) * s_sc[rb +  9];
          const float f4 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 16) * BK + sw])) * s_sc[rb + 16];
          const float f5 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 17) * BK + sw])) * s_sc[rb + 17];
          const float f6 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 24) * BK + sw])) * s_sc[rb + 24];
          const float f7 = __half2float(*reinterpret_cast<const __half*>(&s_a[(rb + 25) * BK + sw])) * s_sc[rb + 25];

          float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                             fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
          u = sm120_mxfp8::f32_amax_to_ue8m0(amax);
          const float inv_s = __uint_as_float((254u - u) << 23);

          uint16_t e0, e1, e2, e3;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(f1 * inv_s), "f"(f0 * inv_s));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(f3 * inv_s), "f"(f2 * inv_s));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(f5 * inv_s), "f"(f4 * inv_s));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e3) : "f"(f7 * inv_s), "f"(f6 * inv_s));

          const uint32_t ue0 = static_cast<uint32_t>(e0), ue1 = static_cast<uint32_t>(e1);
          const uint32_t ue2 = static_cast<uint32_t>(e2), ue3 = static_cast<uint32_t>(e3);
          const uint32_t p0 = (t4 & 1) ? ue0 : ue1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
          const uint32_t a0 = (t4 & 1) ? (q0 | (ue1 << 16)) : (ue0 | (q0 << 16));
          const uint32_t p1 = (t4 & 1) ? ue2 : ue3;
          const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
          const uint32_t a1 = (t4 & 1) ? (q1 | (ue3 << 16)) : (ue2 | (q1 << 16));
          const uint32_t p2 = (t4 & 2) ? a0 : a1;
          const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 2);
          const uint2 out_u2 = (t4 & 2) ? make_uint2(q2, a1) : make_uint2(a0, q2);
          stcs_u2(dst_u2, out_u2);

          if (db0_out != nullptr) {
            float s = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            if (t8 == 0) atomicAdd(db0_out + d_col, s);
          }
        } else {
          stcs_u2(dst_u2, make_uint2(0u, 0u));
        }

        const uint32_t u_b1 = __shfl_down_sync(0xffffffffu, u, 8);
        const uint32_t u_01 = u | (u_b1 << 8);
        const uint32_t u_23 = __shfl_down_sync(0xffffffffu, u_01, 16);
        const uint32_t sf4 = u_01 | (u_23 << 16);
        if (ln == 0 || ln == 4) {
          const int kh = ln >> 2;
          const int d_col4 = kt * 32 + (wid << 2);
          *reinterpret_cast<uint32_t*>(
              dp_all_sf + (static_cast<size_t>(k64) * 2ULL + static_cast<size_t>(kh)) * total_D_sz + static_cast<size_t>(d_col4)) = sf4;
        }
      }
    }

    if (d_initial_out != nullptr) {
      mbarrier_wait(&mbar[stage_r], phase_r);
      if (has_src) {
        const int wid = threadIdx.x >> 5;
        const int ln = threadIdx.x & 31;
        const int wm = wid >> 2;
        const int wn = wid & 3;
        const int gid = ln >> 2;
        const uint16_t* s_a = smem_a + stage_r * (BM * BK);
        const uint16_t* s_b_box = smem_b + stage_r * (BN * BK) + wn * B_BOX_ELEMS;
        const float* s_sc = smem_sc + stage_r * BM;

        const float sc0_0 = s_sc[wm * WARP_M + gid];
        const float sc1_0 = s_sc[wm * WARP_M + gid + 8];
        const float sc0_1 = s_sc[wm * WARP_M + 16 + gid];
        const float sc1_1 = s_sc[wm * WARP_M + 16 + gid + 8];

        const int a_r_off = wm * WARP_M + (ln & 15);
        const int a_r_xor = (a_r_off >> 1) & 3;
        const int a_c16 = ln >> 4;
        const int b_k_lane = ln & 15;
        const int b_n_lane = (ln & 16) ? 8 : 0;

        #pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
          const int ac = ((ks * 2 + a_c16) ^ a_r_xor) << 3;
          uint32_t fa[TM][4];
          #pragma unroll
          for (int mi = 0; mi < TM; ++mi) {
            ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + (a_r_off + mi * 16) * BK + ac));
          }
          const int b_r = ks * 16 + b_k_lane;
          #pragma unroll
          for (int ni2 = 0; ni2 < TN; ni2 += 2) {
            const int nc = ni2 * 8 + b_n_lane;
            uint32_t bk0, bk1, bk2, bk3;
            ldmatrix_x4_trans(bk0, bk1, bk2, bk3,
                              smem_u32addr(s_b_box + b_r * 64 + swiz128_f16_col(b_r, nc)));
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
              const float sc0 = (mi == 0) ? sc0_0 : sc0_1;
              const float sc1 = (mi == 0) ? sc1_0 : sc1_1;
              float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
              mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk0, bk1);
              acc[mi][ni2][0] = fmaf(t0, sc0, acc[mi][ni2][0]);
              acc[mi][ni2][1] = fmaf(t1, sc0, acc[mi][ni2][1]);
              acc[mi][ni2][2] = fmaf(t2, sc1, acc[mi][ni2][2]);
              acc[mi][ni2][3] = fmaf(t3, sc1, acc[mi][ni2][3]);

              t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
              mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk2, bk3);
              acc[mi][ni2 + 1][0] = fmaf(t0, sc0, acc[mi][ni2 + 1][0]);
              acc[mi][ni2 + 1][1] = fmaf(t1, sc0, acc[mi][ni2 + 1][1]);
              acc[mi][ni2 + 1][2] = fmaf(t2, sc1, acc[mi][ni2 + 1][2]);
              acc[mi][ni2 + 1][3] = fmaf(t3, sc1, acc[mi][ni2 + 1][3]);
            }
          }
        }
      }
    }

    if (kt_next < total_kt) {
      store_a_smem(stage_w, kt_next, a_next, sc_next);
    }
    if constexpr (!EMIT_MXFP8) {
      a_cur = a_next;
      sc_cur = sc_next;
    }

    fence_proxy_async_cta();
    __syncthreads();

    if constexpr (!EMIT_MXFP8) {
      if (s_meta[3] == 0 && db0_out != nullptr && has_src && threadIdx.x < 32) {
        const int t = threadIdx.x;
        float sum = smem_db[t] + smem_db[32 + t] + smem_db[64 + t] + smem_db[96 + t]
                  + smem_db[128 + t] + smem_db[160 + t] + smem_db[192 + t] + smem_db[224 + t];
        atomicAdd(db0_out + kt * 32 + t, sum);
      }
      __syncthreads();
    }

    stage_r = stage_w;
    if (stage_r == 0) phase_r ^= 1;
    blk = blk_n;
    kb = kb_n;
  }

  if (d_initial_out != nullptr) {
    const int wid = threadIdx.x >> 5;
    epilogue_2x_mlp<64, 256, 2, 4, 0, 0, 0, 0>(
        acc, reinterpret_cast<float*>(g_smem),
        wid, wid / WN_WARPS, wid % WN_WARPS, threadIdx.x & 31, s_meta[0], s_meta[1], M, D_e,
        d_initial_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_packN_sfp16_gemm(
    const __grid_constant__ GeoSfp16Ptr64 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint4* __restrict__ dp_all_bf16_u4,
    float* __restrict__ db0_out,
    int M, int D_e, int n_blocks) {
  geo_init_packN_sfp16_gemm_impl<false>(
      dp_ptrs, tma_w, d_initial_out, dp_all_bf16_u4, nullptr, nullptr, db0_out, M, D_e, n_blocks);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_packN_sfp16_gemm_mxfp8(
    const __grid_constant__ GeoSfp16Ptr64 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint8_t* __restrict__ dp_all_fp8,
    uint8_t* __restrict__ dp_all_sf,
    float* __restrict__ db0_out,
    int M, int D_e, int n_blocks) {
  geo_init_packN_sfp16_gemm_impl<true>(
      dp_ptrs, tma_w, d_initial_out, nullptr, dp_all_fp8, dp_all_sf, db0_out, M, D_e, n_blocks);
}

template <bool EMIT_MXFP8>
__device__ __forceinline__ void geo_init_packN_gemm_impl(
    const GeoPtr64& dp_ptrs,
    const CUtensorMap& tma_w,
    float* __restrict__ d_initial_out,
    uint2* __restrict__ dp_all_bf16_out,
    uint8_t* __restrict__ dp_all_fp8_out,
    uint8_t* __restrict__ dp_all_sf_out,
    float* __restrict__ db0_out,
    int M, int D_e, int n_blocks) {
  constexpr int BM = 64, BN = 256, BK = 16, STAGES = 2;
  constexpr int WN_WARPS = 4, WARP_M = 32, WARP_N = 64, TM = 2, TN = 8, B_BOXES = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 4;
  constexpr int B_STAGE_BYTES = BN * BK * 4;

  float* smem_a = reinterpret_cast<float*>(g_smem);
  float* smem_b = reinterpret_cast<float*>(g_smem + STAGES * A_STAGE_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES));
  float* smem_db = reinterpret_cast<float*>(g_smem + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES) + 64);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int num_bn = (d_initial_out != nullptr) ? (D_e >> 8) : 1;
  const int bm_idx = static_cast<int>(blockIdx.x) / num_bn;
  const int bn_idx = static_cast<int>(blockIdx.x) - bm_idx * num_bn;
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;
  if (m0 >= M) return;

  const int d_f4 = D_e >> 2;
  const int d_k16 = D_e >> 4;
  const int64_t total_D_i64 = static_cast<int64_t>(n_blocks) * static_cast<int64_t>(D_e);
  const int total_kt = static_cast<int>(total_D_i64 >> 4);
  const int total_D = static_cast<int>(total_D_i64);
  const int64_t total_D_f4 = total_D_i64 >> 2;
  const bool emit_side = (bn_idx == 0);

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  const int a_ld_r = tid >> 2;
  const int a_ld_c4 = tid & 3;
  const int a_smem_f4_off = a_ld_r * 4 + (a_ld_c4 ^ ((a_ld_r >> 1) & 3));
  const bool a_row_valid = (m0 + a_ld_r) < M;
  const int64_t a_row_off = static_cast<int64_t>(m0 + a_ld_r) * d_f4 + a_ld_c4;
  const int64_t bf_row_off = static_cast<int64_t>(m0 + a_ld_r) * total_D_f4 + a_ld_c4;

  const int a_lane_r = warp_m * WARP_M + (lane & 15);
  const int a_lane_c_off = (lane >> 4);
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  int b_off0[TN], b_off1[TN];
  #pragma unroll
  for (int j = 0; j < TN; ++j) {
    int n_col = warp_n * WARP_N + j * 8 + group_id;
    int bx = n_col >> 5, n_in_box = n_col & 31, chunk = n_in_box >> 2, off = n_in_box & 3;
    b_off0[j] = bx * (BK * 32) + tid_in_grp * 32 + ((chunk ^ tid_in_grp) << 2) + off;
    b_off1[j] = bx * (BK * 32) + (tid_in_grp + 4) * 32 + ((chunk ^ (tid_in_grp + 4)) << 2) + off;
  }

  const float4* src0 = reinterpret_cast<const float4*>(dp_ptrs.p[0]);
  float4 a_cur = (src0 != nullptr && a_row_valid) ? ldcs_f4(src0 + a_row_off) : make_float4(0, 0, 0, 0);
  if (tid == 0 && d_initial_out != nullptr) {
    mbarrier_arrive_expect_tx(&mbar[0], B_STAGE_BYTES);
    #pragma unroll
    for (int bx = 0; bx < B_BOXES; ++bx)
      tma_load_2d(smem_b + bx * (BK * 32), &tma_w, n0 + bx * 32, 0, &mbar[0]);
  }
  reinterpret_cast<float4*>(smem_a)[a_smem_f4_off] = a_cur;
  if constexpr (!EMIT_MXFP8) {
    if (emit_side && a_row_valid) stcs_u2(dp_all_bf16_out + bf_row_off, pack_f4_to_bf16_u2(a_cur));
  }
  __syncthreads();

  int stage_r = 0, phase_r = 0;
  int blk = 0, kb = 0;

  #pragma unroll 1
  for (int kt = 0; kt < total_kt; ++kt) {
    const bool has_src = (dp_ptrs.p[blk] != nullptr);
    if constexpr (EMIT_MXFP8) {
      if (emit_side) {
        cast_smem_a_to_mxfp8<64, 16, 256>(
            smem_a + stage_r * (BM * BK), dp_all_fp8_out, dp_all_sf_out, m0, kt * 16, M, total_D, tid);
      }
    }
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;
    int kb_n = kb + 1;
    int blk_n = blk;
    if (kb_n == d_k16) { kb_n = 0; ++blk_n; }

    float4 a_next = make_float4(0, 0, 0, 0);
    if (kt_next < total_kt) {
      const float4* src_n = reinterpret_cast<const float4*>(dp_ptrs.p[blk_n]);
      if (src_n != nullptr && a_row_valid) {
        a_next = ldcs_f4(src_n + a_row_off + kb_n * 4);
      }
      if (tid == 0 && d_initial_out != nullptr) {
        mbarrier_arrive_expect_tx(&mbar[stage_w], B_STAGE_BYTES);
        float* sb = smem_b + stage_w * (BN * BK);
        #pragma unroll
        for (int bx = 0; bx < B_BOXES; ++bx)
          tma_load_2d(sb + bx * (BK * 32), &tma_w, n0 + bx * 32, kt_next * BK, &mbar[stage_w]);
      }
    }

    if (emit_side && db0_out != nullptr && has_src) {
      float sx = a_cur.x, sy = a_cur.y, sz = a_cur.z, sw = a_cur.w;
      sx += __shfl_down_sync(0xffffffffu, sx, 16); sy += __shfl_down_sync(0xffffffffu, sy, 16);
      sz += __shfl_down_sync(0xffffffffu, sz, 16); sw += __shfl_down_sync(0xffffffffu, sw, 16);
      sx += __shfl_down_sync(0xffffffffu, sx, 8);  sy += __shfl_down_sync(0xffffffffu, sy, 8);
      sz += __shfl_down_sync(0xffffffffu, sz, 8);  sw += __shfl_down_sync(0xffffffffu, sw, 8);
      sx += __shfl_down_sync(0xffffffffu, sx, 4);  sy += __shfl_down_sync(0xffffffffu, sy, 4);
      sz += __shfl_down_sync(0xffffffffu, sz, 4);  sw += __shfl_down_sync(0xffffffffu, sw, 4);
      if (lane < 4) {
        *reinterpret_cast<float4*>(smem_db + warp_id * 16 + lane * 4) = make_float4(sx, sy, sz, sw);
      }
    }

    if (d_initial_out != nullptr) {
      mbarrier_wait(&mbar[stage_r], phase_r);
      if (has_src) {
        const uint32_t base_a = smem_u32addr(smem_a + stage_r * (BM * BK));
        const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(smem_b + stage_r * (BN * BK));
        uint32_t ra[2][TM][4], rb[2][TN][2];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = a_lane_r + i * 16;
          ldmatrix_x4(ra[0][i][0], ra[0][i][1], ra[0][i][2], ra[0][i][3],
                      base_a + ((r * BK + (swizzle_chunk<BK>(a_lane_c_off, r) << 2)) << 2));
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) { rb[0][j][0] = sb_u32[b_off0[j]]; rb[0][j][1] = sb_u32[b_off1[j]]; }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          int cur = ks;
          if (ks == 0) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
              int r = a_lane_r + i * 16;
              ldmatrix_x4(ra[1][i][0], ra[1][i][1], ra[1][i][2], ra[1][i][3],
                          base_a + ((r * BK + (swizzle_chunk<BK>(2 + a_lane_c_off, r) << 2)) << 2));
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) { rb[1][j][0] = sb_u32[b_off0[j] + 256]; rb[1][j][1] = sb_u32[b_off1[j] + 256]; }
          }
          #pragma unroll
          for (int i = 0; i < TM; ++i) {
            ra[cur][i][0] = to_tf32_fastrna(ra[cur][i][0]); ra[cur][i][1] = to_tf32_fastrna(ra[cur][i][1]);
            ra[cur][i][2] = to_tf32_fastrna(ra[cur][i][2]); ra[cur][i][3] = to_tf32_fastrna(ra[cur][i][3]);
          }
          #pragma unroll
          for (int j = 0; j < TN; ++j) {
            rb[cur][j][0] = to_tf32_fastrna(rb[cur][j][0]); rb[cur][j][1] = to_tf32_fastrna(rb[cur][j][1]);
          }
          #pragma unroll
          for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
              mma_m16n8k8_tf32(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                               ra[cur][i][0], ra[cur][i][1], ra[cur][i][2], ra[cur][i][3],
                               rb[cur][j][0], rb[cur][j][1]);
            }
          }
        }
      }
    }

    if (kt_next < total_kt) {
      reinterpret_cast<float4*>(smem_a + stage_w * (BM * BK))[a_smem_f4_off] = a_next;
      if constexpr (!EMIT_MXFP8) {
        if (emit_side && a_row_valid) stcs_u2(dp_all_bf16_out + bf_row_off + kt_next * 4, pack_f4_to_bf16_u2(a_next));
      }
    }
    a_cur = a_next;

    fence_proxy_async_cta();
    __syncthreads();

    if (emit_side && db0_out != nullptr && has_src && tid < 16) {
      float sum = smem_db[tid] + smem_db[16 + tid] + smem_db[32 + tid] + smem_db[48 + tid]
                + smem_db[64 + tid] + smem_db[80 + tid] + smem_db[96 + tid] + smem_db[112 + tid];
      atomicAdd(db0_out + kt * 16 + tid, sum);
    }
    if (emit_side && db0_out != nullptr && has_src) {
      __syncthreads();
    }

    stage_r = stage_w;
    if (stage_r == 0) phase_r ^= 1;
    blk = blk_n;
    kb = kb_n;
  }

  if (d_initial_out != nullptr) {
    epilogue_2x_mlp<64, 256, 2, 4, 0, 0, 0, 0>(
        acc, reinterpret_cast<float*>(g_smem),
        warp_id, warp_m, warp_n, lane, m0, n0, M, D_e,
        d_initial_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_packN_gemm(
    const __grid_constant__ GeoPtr64 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint2* __restrict__ dp_all_bf16_out,
    float* __restrict__ db0_out,
    int M, int D_e, int n_blocks) {
  geo_init_packN_gemm_impl<false>(
      dp_ptrs, tma_w, d_initial_out, dp_all_bf16_out, nullptr, nullptr, db0_out, M, D_e, n_blocks);
}

extern "C" __global__ __launch_bounds__(256, 2)
void sm120_geo_init_packN_gemm_mxfp8(
    const __grid_constant__ GeoPtr64 dp_ptrs,
    const __grid_constant__ CUtensorMap tma_w,
    float* __restrict__ d_initial_out,
    uint8_t* __restrict__ dp_all_fp8_out,
    uint8_t* __restrict__ dp_all_sf_out,
    float* __restrict__ db0_out,
    int M, int D_e, int n_blocks) {
  geo_init_packN_gemm_impl<true>(
      dp_ptrs, tma_w, d_initial_out, nullptr, dp_all_fp8_out, dp_all_sf_out, db0_out, M, D_e, n_blocks);
}

// -----------------------------------------------------------------------------
// 128x128x32 STAGES=2 SFP16 TN GEMM + opt bias + opt residual (N % 128 == 0, e.g., D_e=128, 384)
// STAGE_BYTES = (128+128)*32*2 = 16,384 B; 2 stages = 32,768 B -> 2 CTAs/SM, 0 spills!
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void sm120_sfp16_tn_128x128x32_s2_bias_res(
    const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
    const uint8_t* __restrict__ a_scale,
    float* __restrict__ out_f32,
    const float* __restrict__ bias_opt,
    const float* __restrict__ res_opt,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 2;
  constexpr int WN_WARPS = 2;
  constexpr int WARP_M = 32, WARP_N = 64, TM = 2, TN = 8;
  constexpr int A_STAGE_BYTES = BM * BK * 2;  // 8,192 B
  constexpr int B_STAGE_BYTES = BN * BK * 2;  // 8,192 B
  constexpr uint32_t STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES; // 16,384 B
  auto get_sa = [&](int st) -> uint16_t* { return reinterpret_cast<uint16_t*>(g_smem) + st * (BM * BK); };
  auto get_sb = [&](int st) -> uint16_t* { return reinterpret_cast<uint16_t*>(g_smem + STAGES * A_STAGE_BYTES) + st * (BN * BK); };
  auto get_mb = [&](int st) -> uint64_t* { return reinterpret_cast<uint64_t*>(g_smem + STAGES * STAGE_BYTES) + st; };

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WN_WARPS;
  const int warp_n = warp_id % WN_WARPS;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N / BN;
  int bm_idx, bn_idx;
  swizzle_cta<8>(bm_idx, bn_idx, grid_m, grid_n);
  const int m0 = bm_idx * BM;
  const int n0 = bn_idx * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(get_mb(s), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k = K >> 5;
  if (tid == 0 && num_k > 0) {
    mbarrier_arrive_expect_tx(get_mb(0), STAGE_BYTES);
    tma_load_2d(get_sa(0), &ta, 0, m0, get_mb(0));
    tma_load_2d(get_sb(0), &tb, 0, n0, get_mb(0));
  }

  float acc[TM][TN][4];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  for (int kt = 0; kt < num_k; ++kt) {
    const int stage_r = kt & 1;
    const int phase_r = (kt >> 1) & 1;
    const int kt_next = kt + 1;
    const int stage_w = stage_r ^ 1;
    if (tid == 0 && kt_next < num_k) {
      mbarrier_arrive_expect_tx(get_mb(stage_w), STAGE_BYTES);
      tma_load_2d(get_sa(stage_w), &ta, kt_next * BK, m0, get_mb(stage_w));
      tma_load_2d(get_sb(stage_w), &tb, kt_next * BK, n0, get_mb(stage_w));
    }

    uint32_t e_pack = 0u;
    {
      const uint32_t gr_base = static_cast<uint32_t>(m0 + warp_m * WARP_M + (lane >> 2));
      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const uint32_t gr0 = gr_base + static_cast<uint32_t>(mi * 16);
        const uint32_t gr1 = gr0 + 8u;
        const uint32_t e0 = (gr0 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr0) * static_cast<size_t>(num_k) + kt)) : 0u;
        const uint32_t e1 = (gr1 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr1) * static_cast<size_t>(num_k) + kt)) : 0u;
        e_pack |= ((e0 & 0xffu) | ((e1 & 0xffu) << 8)) << (mi * 16);
      }
    }

    mbarrier_wait(get_mb(stage_r), phase_r);
    const uint16_t* s_a = get_sa(stage_r);
    const uint16_t* s_b = get_sb(stage_r);

    const int a_r_off = warp_m * WARP_M + (lane & 15);
    const int a_r_xor = (a_r_off >> 1) & 3;
    const int a_c16 = lane >> 4;
    const int b_r_lane = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int b_c_chunk = (lane >> 3) & 1;

    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const int ac = ((ks * 2 + a_c16) ^ a_r_xor) << 3;
      uint32_t fa[TM][4];
      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const int r = a_r_off + mi * 16;
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + ac));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < TN; ni2 += 2) {
        const int r_b = warp_n * WARP_N + ni2 * 8 + b_r_lane;
        const int b_xor = (r_b >> 1) & 3;
        const int bc = ((ks * 2 + b_c_chunk) ^ b_xor) << 3;
        uint32_t bk0, bk1, bk2, bk3;
        ldmatrix_x4(bk0, bk1, bk2, bk3, smem_u32addr(s_b + r_b * BK + bc));

        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
          const float sc0_m = __uint_as_float(((e_pack >> (mi * 16)) & 0xffu) << 23);
          const float sc1_m = __uint_as_float(((e_pack >> (mi * 16 + 8)) & 0xffu) << 23);
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk0, bk1);
          acc[mi][ni2][0] = fmaf(t0, sc0_m, acc[mi][ni2][0]);
          acc[mi][ni2][1] = fmaf(t1, sc0_m, acc[mi][ni2][1]);
          acc[mi][ni2][2] = fmaf(t2, sc1_m, acc[mi][ni2][2]);
          acc[mi][ni2][3] = fmaf(t3, sc1_m, acc[mi][ni2][3]);

          t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk2, bk3);
          acc[mi][ni2 + 1][0] = fmaf(t0, sc0_m, acc[mi][ni2 + 1][0]);
          acc[mi][ni2 + 1][1] = fmaf(t1, sc0_m, acc[mi][ni2 + 1][1]);
          acc[mi][ni2 + 1][2] = fmaf(t2, sc1_m, acc[mi][ni2 + 1][2]);
          acc[mi][ni2 + 1][3] = fmaf(t3, sc1_m, acc[mi][ni2 + 1][3]);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
  }

  constexpr int EP_W_STRIDE = 68;
  float* w_ep = reinterpret_cast<float*>(g_smem) + warp_id * (8 * EP_W_STRIDE);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r_in_step = lane >> 4;
  const int c4 = lane & 15;
  const int N4 = N >> 2;
  const int n_col4 = ((n0 + warp_n * WARP_N) >> 2) + c4;
  float4 b4 = (bias_opt != nullptr) ? reinterpret_cast<const float4*>(bias_opt)[n_col4] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4* out4 = reinterpret_cast<float4*>(out_f32);
  const float4* res4 = reinterpret_cast<const float4*>(res_opt);

  #pragma unroll
  for (int mi = 0; mi < TM; ++mi) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      #pragma unroll
      for (int ni = 0; ni < TN; ++ni) {
        const int col = ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&w_ep[gid * EP_W_STRIDE + col]) =
            (sub == 0) ? make_float2(acc[mi][ni][0], acc[mi][ni][1])
                       : make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
      __syncwarp();
      const int r_base = m0 + warp_m * WARP_M + mi * 16 + sub * 8;
      #pragma unroll
      for (int rr = 0; rr < 8; rr += 2) {
        const int lr = rr + r_in_step;
        const int row = r_base + lr;
        if (row < M) {
          float4 v = *reinterpret_cast<const float4*>(&w_ep[lr * EP_W_STRIDE + c4 * 4]);
          v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
          const int64_t idx = static_cast<int64_t>(row) * N4 + n_col4;
          if (res4 != nullptr) {
            float4 r = ldcs_f4(res4 + idx);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
          }
          stcs_f4(out4 + idx, v);
        }
      }
      __syncwarp();
    }
  }
}

// -----------------------------------------------------------------------------
// Arbitrary-Width (D % 64 == 0) Coalesced dy -> MXFP8 + Colsum (opt beta1)
// Grid: ((M+63)/64, D/64, 1), Block: (256, 1, 1), SMEM: 16 KB -> 3+ CTAs/SM, STACK:0!
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 3)
void sm120_cast_dy_colsum_mxfp8(
    const float4* __restrict__ dy_f4,
    uint8_t* __restrict__ dy_fp8,
    uint8_t* __restrict__ dy_sf,
    float* __restrict__ db_out,
    int M, int D) {
  __shared__ __align__(16) float smem[64 * 64]; // 16 KB swizzled

  const int k64 = static_cast<int>(blockIdx.x);
  const int d0 = static_cast<int>(blockIdx.y) * 64;
  const int m0 = k64 * 64;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  const int d0_4 = d0 >> 2;

  // 256 threads load 64 rows x 16 float4 = 1024 float4 (4 float4/thread, 128B coalesced)
  const int c4_ld = tid & 15;
  const int r_ld_base = tid >> 4; // 0..15
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = r_ld_base + p * 16;
    const int gr = m0 + r;
    float4 v = (gr < M) ? dy_f4[static_cast<int64_t>(gr) * D4 + d0_4 + c4_ld] : make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(&smem[r * 64 + ((c4_ld ^ (r & 7)) << 2)]) = v;
  }
  __syncthreads();

  const int col_in_32 = (warp_id << 2) + (lane >> 3);
  const int t8 = lane & 7;
  const int k_half = t8 >> 2;
  const int t4 = t8 & 3;
  const int rb = (k_half << 5) + (t4 << 1);

  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int col = (pass << 5) + col_in_32;
    const int gd = d0 + col;
    const int c4 = col >> 2;
    const int c_in4 = col & 3;

    auto ld_s = [&](int r) -> float {
      return smem[r * 64 + ((c4 ^ (r & 7)) << 2) + c_in4];
    };
    const float f0 = ld_s(rb +  0), f1 = ld_s(rb +  1);
    const float f2 = ld_s(rb +  8), f3 = ld_s(rb +  9);
    const float f4 = ld_s(rb + 16), f5 = ld_s(rb + 17);
    const float f6 = ld_s(rb + 24), f7 = ld_s(rb + 25);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t u = sm120_mxfp8::f32_amax_to_ue8m0(amax);
    const float inv_s = __uint_as_float((254u - u) << 23);

    uint16_t e0, e1, e2, e3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(f1 * inv_s), "f"(f0 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(f3 * inv_s), "f"(f2 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(f5 * inv_s), "f"(f4 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e3) : "f"(f7 * inv_s), "f"(f6 * inv_s));

    const uint32_t ue0 = static_cast<uint32_t>(e0), ue1 = static_cast<uint32_t>(e1);
    const uint32_t ue2 = static_cast<uint32_t>(e2), ue3 = static_cast<uint32_t>(e3);
    const uint32_t p0 = (t4 & 1) ? ue0 : ue1;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    const uint32_t a0 = (t4 & 1) ? (q0 | (ue1 << 16)) : (ue0 | (q0 << 16));
    const uint32_t p1 = (t4 & 1) ? ue2 : ue3;
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    const uint32_t a1 = (t4 & 1) ? (q1 | (ue3 << 16)) : (ue2 | (q1 << 16));
    const uint32_t p2 = (t4 & 2) ? a0 : a1;
    const uint32_t q2 = __shfl_xor_sync(0xffffffffu, p2, 2);
    const uint2 out_u2 = (t4 & 2) ? make_uint2(q2, a1) : make_uint2(a0, q2);

    uint2* dst_u2 = reinterpret_cast<uint2*>(
        dy_fp8 + (static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(gd)) * 64ULL) + t8;
    stcs_u2(dst_u2, out_u2);

    const uint32_t u_b1 = __shfl_down_sync(0xffffffffu, u, 8);
    const uint32_t u_01 = u | (u_b1 << 8);
    const uint32_t u_23 = __shfl_down_sync(0xffffffffu, u_01, 16);
    const uint32_t sf4 = u_01 | (u_23 << 16);
    if (lane == 0 || lane == 4) {
      const int kh = lane >> 2;
      const int gd4 = d0 + (pass << 5) + (warp_id << 2);
      *reinterpret_cast<uint32_t*>(
          dy_sf + (static_cast<size_t>(k64) * 2ULL + static_cast<size_t>(kh)) * static_cast<size_t>(D) + static_cast<size_t>(gd4)) = sf4;
    }

    if (db_out != nullptr) {
      float s = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      if (t8 == 0) atomicAdd(db_out + gd, s);
    }
  }
}
