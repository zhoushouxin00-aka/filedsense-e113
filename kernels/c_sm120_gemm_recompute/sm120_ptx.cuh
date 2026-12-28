#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count));
}

__device__ __forceinline__ void mbarrier_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
      :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_try_wait_parity(uint64_t* mbar, uint32_t parity) {
  uint32_t addr = smem_u32addr(mbar);
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "L_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra L_WAIT_%=;\n\t"
      "}\n"
      :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void bar_sync_consumer_128() {
  asm volatile("barrier.cta.sync 1, 128;\n" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const CUtensorMap* tmap,
    uint64_t* mbar,
    int32_t coord_x,
    int32_t coord_y) {
  uint32_t dst_addr = smem_u32addr(smem_dst);
  uint32_t mbar_addr = smem_u32addr(mbar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];\n"
      :: "r"(dst_addr), "l"(tmap), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}

__device__ __forceinline__ uint32_t cvt_rna_tf32(uint32_t f32_bits) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(out) : "r"(f32_bits));
  return out;
}

__device__ __forceinline__ uint32_t pack_f2_to_bf16_u32(float a, float b) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ void ldmatrix_x4_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swiz128_f32_col(int row, int col) {
  return col ^ ((row & 7) << 2);
}

__device__ __forceinline__ int swiz64_f32_col(int row, int col) {
  return col ^ (((row >> 1) & 3) << 2);
}

__device__ __forceinline__ int swiz128_bf16_col(int row, int col) {
  return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ int swiz64_bf16_col(int row, int col) {
  return col ^ (((row >> 1) & 3) << 3);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  float e, s;
  const float t = __fmul_rn(-x, 1.4426950408889634f);
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"(t));
  const float d = __fadd_rn(1.0f, e);
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(s) : "f"(d));
  return s;
}

__device__ __forceinline__ uint2 pack_f4_to_bf16_u2(float4 v) {
  __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&lo);
  out.y = *reinterpret_cast<uint32_t*>(&hi);
  return out;
}

__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
  float4 v;
  asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float2 ld_cs_f2(const float2* ptr) {
  float2 v;
  asm("ld.global.cs.v2.f32 {%0, %1}, [%2];\n"
      : "=f"(v.x), "=f"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_nc_f4(const float4* ptr) {
  float4 v;
  asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float2 ld_nc_f2(const float2* ptr) {
  float2 v;
  asm("ld.global.nc.v2.f32 {%0, %1}, [%2];\n"
      : "=f"(v.x), "=f"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_f4(float4* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void st_cs_u2(uint2* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ void swizzle_tile_id(
    int tile_id, int num_m, int num_n, int group_m_sz, int& bm, int& bn) {
  const int group_size = group_m_sz * num_n;
  const int group_id = tile_id / group_size;
  const int first_m = group_id * group_m_sz;
  const int group_m = min(num_m - first_m, group_m_sz);
  const int in_group = tile_id - group_id * group_size;
  bm = first_m + (in_group % group_m);
  bn = in_group / group_m;
}

__device__ __forceinline__ void gate_b2_scalar(
    float v, float g, float dh, float uv, float ug,
    float& uh, float& dpv, float& dpg) {
  const float s = sigmoid_f32(g);
  const float c = 1.0f - s;
  const float sc = s * c;
  uh = s * (uv + ug * v * c);
  dpv = ug * sc * dh;
  dpg = sc * (uv * dh + ug * dh * v * (c - s));
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 pack_f4_to_fp16_u2(float4 v) {
  __half2 lo = __floats2half2_rn(v.x, v.y);
  __half2 hi = __floats2half2_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&lo);
  out.y = *reinterpret_cast<uint32_t*>(&hi);
  return out;
}

__device__ __forceinline__ float4 unpack_fp16_u2_to_f4(uint2 u) {
  __half2 lo = *reinterpret_cast<const __half2*>(&u.x);
  __half2 hi = *reinterpret_cast<const __half2*>(&u.y);
  float2 f0 = __half22float2(lo);
  float2 f1 = __half22float2(hi);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Row-major [M, D/32] E8M0 Power-of-2 Scaled FP16 store.
// Every 16 consecutive threads (threadIdx.x & 15) = 64 consecutive elems (2 groups of 32) on the same row.
// MUST be called convergently across the warp; `valid` masks OOB rows.
template <int MODE, bool L2_HOT = false>
__device__ __forceinline__ void store_act_f4(
    float4 v, bool valid, void* data, uint8_t* scale_out, int64_t idx4) {
  if constexpr (MODE == 0) {
    if (valid) {
      if constexpr (L2_HOT) {
        reinterpret_cast<float4*>(data)[idx4] = v;
      } else {
        st_cs_f4(reinterpret_cast<float4*>(data) + idx4, v);
      }
    }
  } else if constexpr (MODE == 1) {
    if (valid) {
      uint2 u = pack_f4_to_fp16_u2(v);
      if constexpr (L2_HOT) {
        reinterpret_cast<uint2*>(data)[idx4] = u;
      } else {
        st_cs_u2(reinterpret_cast<uint2*>(data) + idx4, u);
      }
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
          asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(scale_out + (idx4 >> 3)), "h"(packed) : "memory");
        }
      }
      float4 vs = make_float4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
      uint2 u = pack_f4_to_fp16_u2(vs);
      if constexpr (L2_HOT) {
        reinterpret_cast<uint2*>(data)[idx4] = u;
      } else {
        st_cs_u2(reinterpret_cast<uint2*>(data) + idx4, u);
      }
    }
  }
}

template <int MODE>
__device__ __forceinline__ float4 load_act_f4(
    const void* data, const uint8_t* scale_in, int64_t idx4) {
  if constexpr (MODE == 0) {
    return ld_cs_f4(reinterpret_cast<const float4*>(data) + idx4);
  } else if constexpr (MODE == 1) {
    return unpack_fp16_u2_to_f4(ld_cs_u2(reinterpret_cast<const uint2*>(data) + idx4));
  } else {
    float4 f = unpack_fp16_u2_to_f4(ld_cs_u2(reinterpret_cast<const uint2*>(data) + idx4));
    uint32_t es = static_cast<uint32_t>(__ldg(scale_in + (idx4 >> 3)));
    float s = __uint_as_float(es << 23);
    return make_float4(f.x * s, f.y * s, f.z * s, f.w * s);
  }
}
