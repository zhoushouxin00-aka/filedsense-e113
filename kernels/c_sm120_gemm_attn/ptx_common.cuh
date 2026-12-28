#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sm120 {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
  uint32_t addr = smem_addr(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
  uint32_t addr = smem_addr(mbar);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}

// Ordered arrive with register dependency on final MMA output: prevents ptxas from hoisting
// SYNCS.ARRIVE above HMMA (which would release SMEM while LDSM is still in flight!).
__device__ __forceinline__ void mbarrier_arrive_dep(uint64_t* mbar, float dep) {
  uint32_t addr = smem_addr(mbar);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr), "f"(dep) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = smem_addr(mbar);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
  uint32_t addr = smem_addr(mbar);
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_LOOP_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_LOOP_%=;\n"
      "}\n"
      :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const CUtensorMap* tmap,
    uint64_t* mbar,
    int32_t crd0,
    int32_t crd1) {
  uint32_t dst_addr = smem_addr(smem_dst);
  uint32_t mbar_addr = smem_addr(mbar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];"
      :: "r"(dst_addr), "l"(tmap), "r"(mbar_addr), "r"(crd0), "r"(crd1)
      : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1) : "memory");
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1) : "memory");
}

// Fast exact RNA TF32 rounding for finite floats (1 IADD3, 0 predicates)
__device__ __forceinline__ uint32_t f32_bits_to_tf32(uint32_t bits) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "r"(bits));
  return out;
}

__device__ __forceinline__ uint32_t swizzle_128b_f32(uint32_t row, uint32_t col) {
  return (row << 5) | (col ^ ((row & 7u) << 2));
}

__device__ __forceinline__ uint32_t swizzle_64b_f32(uint32_t row, uint32_t col) {
  return (row << 4) | (col ^ (((row >> 1) & 3u) << 2));
}

__device__ __forceinline__ uint32_t swizzle_128b_bf16(uint32_t row, uint32_t col) {
  return (row << 6) | (col ^ ((row & 7u) << 3));
}

__device__ __forceinline__ uint32_t f32_amax_to_ue8m0(float amax_f32) {
  uint32_t bits = __float_as_uint(amax_f32) & 0x7fffffffu;
  uint32_t e = (bits + 0x001fffffu) >> 23;
  return (e > 9u) ? min(e - 8u, 253u) : 1u;
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float f0, float f1, float f2, float f3, float inv_scale) {
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1 * inv_scale), "f"(f0 * inv_scale));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3 * inv_scale), "f"(f2 * inv_scale));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
  uint32_t out;
  memcpy(&out, &v, sizeof(out));
  return out;
}

__device__ __forceinline__ void decode_tile(
    int linear_id, int grid_m, int grid_n, int group_m, int& bm, int& bn) {
  if (group_m > 1 && grid_n > 1) {
    int tiles_per_grp = group_m * grid_n;
    int grp_id = linear_id / tiles_per_grp;
    int first_m = grp_id * group_m;
    int gm = min(grid_m - first_m, group_m);
    int in_grp = linear_id - grp_id * tiles_per_grp;
    bm = first_m + (in_grp % gm);
    bn = in_grp / gm;
  } else {
    bm = linear_id % grid_m;
    bn = linear_id / grid_m;
  }
}


// Hardware-ordered mbarrier arrive: creates a true register data dependency on 4 diagonal
// HMMA accumulators via opaque lop3.b32 (LUT 0x00 -> always 0, even for NaN/Inf!), so ptxas
// CANNOT hoist SYNCS.ARRIVE above HMMA/LDSM. Zero CTA-wide bar.sync overhead!
__device__ __forceinline__ void mbarrier_arrive_ordered(
    uint64_t* mbar, float d0, float d1, float d2, float d3) {
  uint32_t addr = smem_addr(mbar);
  uint32_t z1, z2;
  asm volatile("lop3.b32 %0, %1, %2, %3, 0x00;"
               : "=r"(z1)
               : "r"(__float_as_uint(d0)), "r"(__float_as_uint(d1)), "r"(__float_as_uint(d2)));
  asm volatile("lop3.b32 %0, %1, %2, 0, 0x00;"
               : "=r"(z2)
               : "r"(z1), "r"(__float_as_uint(d3)));
  uint32_t addr_dep = addr + z2;
  // P0-6: order generic-proxy SMEM reads/stores before TMA async-proxy refill on recycled stage!
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr_dep) : "memory");
}

}  // namespace sm120
