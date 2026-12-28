#pragma once
#include <cuda.h>
#include <stdint.h>

namespace sm120_attn {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr float kDivisor = 5.656854248046875f;        // sqrt(32.0)
constexpr float kInvDivisor = 0.1767766952966369f;    // 1.0 / sqrt(32.0)
constexpr float kLog2E = 1.4426950408889634f;         // log2(e)
constexpr float kScaleLog2E = 0.255034863948822f;     // exact IEEE-754 float: log2(e) / sqrt(32.0)

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
      : "=r"(addr)
      : "l"(ptr));
  return addr;
}

// SM120 mbarrier & 1D TMA bulk async primitives
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
  uint32_t addr = smem_addr(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               "fence.proxy.async.shared::cta;\n"
               :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = smem_addr(mbar);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
  uint32_t addr = smem_addr(mbar);
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "MBAR_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MBAR_WAIT_%=;\n"
      "}\n"
      :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

// 1D TMA Bulk Load: Global -> Shared (16B aligned dst, src, bytes)
__device__ __forceinline__ void tma_bulk_load_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
  uint32_t dst_addr = smem_addr(smem_dst);
  uint32_t mbar_addr = smem_addr(mbar);
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr) : "memory");
}

// 1D TMA Bulk Store: Shared -> Global (16B aligned dst, src, bytes)
__device__ __forceinline__ void tma_bulk_store_1d(
    void* gmem_dst, const void* smem_src, uint32_t bytes) {
  uint32_t src_addr = smem_addr(smem_src);
  asm volatile(
      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
      :: "l"(gmem_dst), "r"(src_addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void tma_store_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tma_store_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}

// Bank-conflict-free 32-bit swizzle for [N, 32] (and [N, 64] / [N, 128]) matrices
__device__ __forceinline__ uint32_t swiz_col(uint32_t row, uint32_t col) {
  return col ^ ((row & 3u) << 3) ^ (row & 4u);
}

__device__ __forceinline__ uint32_t swiz32(uint32_t row, uint32_t col) {
  return (row << 5) | swiz_col(row, col);
}

__device__ __forceinline__ uint32_t swiz64(uint32_t row, uint32_t col) {
  return (row << 6) | swiz_col(row, col);
}

__device__ __forceinline__ uint32_t swiz128(uint32_t row, uint32_t col) {
  return (row << 7) | swiz_col(row, col);
}

// cp.async.cg 16B global -> shared (L2-cached, bypasses L1)
__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
  uint32_t addr = smem_addr(smem_dst);
  int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

// Native SM80+/SM120a hardware RNA TF32 rounding with full NaN canonicalization (P0-1)
__device__ __forceinline__ uint32_t f32_to_tf32_fast(float x) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
  // PTX cvt.rna.tf32.f32 drops bits [12:0], which turns sNaNs with payload only in
  // [12:0] (e.g. 0x7F800001) into Inf; canonicalize any NaN to quiet NaN 0x7FC00000.
  return isnan(x) ? 0x7FC00000u : out;
}

// 3-instruction NaN-preserving & FLT_MAX-safe 2-term TF32 split (P0-1 + P1-5):
// - RTZ bit-mask (& 0xFFFFE000) NEVER overflows finite [0x7F7FF000..0x7F7FFFFF] to Inf
//   (FLT_MAX -> hi=0x7F7FE000, lo=0x79FFE000 -> hi+lo <= FLT_MAX, strictly finite!).
// - Canonical NaNs (0x7FFFFFFF / 0xFFFFFFFF / 0x7FC00000) stay qNaN in both hi & lo.
// - Low-payload sNaN (0x7F800001): hi=+Inf, rem=sNaN-Inf=0x7FC00001 -> lo=0x7FC00000 (qNaN!).
// - Zero branches, zero extra predicates, >=21 fraction bits (~3.6e-7 scalar rel err).
__device__ __forceinline__ void f32_to_tf32_split(float x, uint32_t& hi, uint32_t& lo) {
  hi = __float_as_uint(x) & 0xFFFFE000u;
  const float rem = __fsub_rn(x, __uint_as_float(hi));
  lo = __float_as_uint(rem) & 0xFFFFE000u;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// kMode: 0 = 1xTF32, 1 = 3xTF32, 2 = 2xTF32 (A_hi*B_hi + A_hi*B_lo, 20-bit B mantissa)
template <int kMode>
__device__ __forceinline__ void presplit_a4(
    float a0, float a1, float a2, float a3,
    uint32_t& a0h, uint32_t& a1h, uint32_t& a2h, uint32_t& a3h,
    uint32_t& a0l, uint32_t& a1l, uint32_t& a2l, uint32_t& a3l) {
  if constexpr (kMode == 1) {
    f32_to_tf32_split(a0, a0h, a0l);
    f32_to_tf32_split(a1, a1h, a1l);
    f32_to_tf32_split(a2, a2h, a2l);
    f32_to_tf32_split(a3, a3h, a3l);
  } else {
    a0h = f32_to_tf32_fast(a0);
    a1h = f32_to_tf32_fast(a1);
    a2h = f32_to_tf32_fast(a2);
    a3h = f32_to_tf32_fast(a3);
    a0l = 0u; a1l = 0u; a2l = 0u; a3l = 0u;
  }
}

template <int kMode>
__device__ __forceinline__ void mma_m16n8k8_presplit_a(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0h, uint32_t a1h, uint32_t a2h, uint32_t a3h,
    uint32_t a0l, uint32_t a1l, uint32_t a2l, uint32_t a3l,
    float b0, float b1) {
  if constexpr (kMode == 0) {
    mma_tf32_m16n8k8(d0, d1, d2, d3,
                     a0h, a1h, a2h, a3h,
                     f32_to_tf32_fast(b0), f32_to_tf32_fast(b1));
  } else if constexpr (kMode == 2) {
    uint32_t b0h, b0l, b1h, b1l;
    f32_to_tf32_split(b0, b0h, b0l);
    f32_to_tf32_split(b1, b1h, b1l);
    mma_tf32_m16n8k8(d0, d1, d2, d3, a0h, a1h, a2h, a3h, b0h, b1h);
    mma_tf32_m16n8k8(d0, d1, d2, d3, a0h, a1h, a2h, a3h, b0l, b1l);
  } else {
    uint32_t b0h, b0l, b1h, b1l;
    f32_to_tf32_split(b0, b0h, b0l);
    f32_to_tf32_split(b1, b1h, b1l);
    mma_tf32_m16n8k8(d0, d1, d2, d3, a0h, a1h, a2h, a3h, b0h, b1h);
    mma_tf32_m16n8k8(d0, d1, d2, d3, a0h, a1h, a2h, a3h, b0l, b1l);
    mma_tf32_m16n8k8(d0, d1, d2, d3, a0l, a1l, a2l, a3l, b0h, b1h);
  }
}

template <int kMode>
__device__ __forceinline__ void mma_m16n8k8_f32(
    float& d0, float& d1, float& d2, float& d3,
    float a0, float a1, float a2, float a3,
    float b0, float b1) {
  uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
  presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
  mma_m16n8k8_presplit_a<kMode>(d0, d1, d2, d3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
}

__device__ __forceinline__ float ex2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void st_global_cs_f32(float* ptr, float val) {
  asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void st_global_cs_f4(float* ptr, float4 val) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
}

__device__ __forceinline__ float ld_global_cs_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.cs.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr));
  return val;
}

__device__ __forceinline__ float quad_reduce_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 2));
  v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 1));
  return v;
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(kFullMask, val, mask));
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

__device__ __forceinline__ void quad_transpose_4x4(
    float4 v, int t, float& out0, float& out1, float& out2, float& out3) {
  float s0 = (t & 1) ? v.x : v.y;
  float s1 = (t & 1) ? v.z : v.w;
  float r0 = __shfl_xor_sync(kFullMask, s0, 1);
  float r1 = __shfl_xor_sync(kFullMask, s1, 1);
  float y0 = (t & 1) ? r0 : v.x;
  float y1 = (t & 1) ? v.y : r0;
  float y2 = (t & 1) ? r1 : v.z;
  float y3 = (t & 1) ? v.w : r1;
  float u0 = (t & 2) ? y0 : y2;
  float u1 = (t & 2) ? y1 : y3;
  float w0 = __shfl_xor_sync(kFullMask, u0, 2);
  float w1 = __shfl_xor_sync(kFullMask, u1, 2);
  out0 = (t & 2) ? w0 : y0;
  out1 = (t & 2) ? w1 : y1;
  out2 = (t & 2) ? y2 : w0;
  out3 = (t & 2) ? y3 : w1;
}

__device__ __forceinline__ void frag_d_to_a(
    float d0, float d1, float d2, float d3, int lane,
    float& a0, float& a1, float& a2, float& a3) {
  int t = lane & 3;
  int qbase = lane & ~3;
  int src_lo = qbase + (t >> 1);
  int src_hi = qbase + 2 + (t >> 1);
  float r0_lo_e = __shfl_sync(kFullMask, d0, src_lo);
  float r0_lo_o = __shfl_sync(kFullMask, d1, src_lo);
  float r0_hi_e = __shfl_sync(kFullMask, d0, src_hi);
  float r0_hi_o = __shfl_sync(kFullMask, d1, src_hi);
  float r1_lo_e = __shfl_sync(kFullMask, d2, src_lo);
  float r1_lo_o = __shfl_sync(kFullMask, d3, src_lo);
  float r1_hi_e = __shfl_sync(kFullMask, d2, src_hi);
  float r1_hi_o = __shfl_sync(kFullMask, d3, src_hi);
  a0 = (t & 1) ? r0_lo_o : r0_lo_e;
  a2 = (t & 1) ? r0_hi_o : r0_hi_e;
  a1 = (t & 1) ? r1_lo_o : r1_lo_e;
  a3 = (t & 1) ? r1_hi_o : r1_hi_e;
}

__device__ __forceinline__ float dot4_fma(const float4& a, const float4& b, float acc) {
  acc = __fmaf_rn(a.x, b.x, acc);
  acc = __fmaf_rn(a.y, b.y, acc);
  acc = __fmaf_rn(a.z, b.z, acc);
  acc = __fmaf_rn(a.w, b.w, acc);
  return acc;
}

// Helper: Issue 1D TMA bulk load of `n_elems` floats from `gmem_src` into `smem_buf[pad .. pad+n_elems-1]`
// where `pad = ((uintptr_t)gmem_src >> 2) & 3` so BOTH gmem+lead and smem+pad+lead are 16B-aligned!
// Must be called by tid == 0 ONLY (with mbar already initialized to arrive_count=1).
__device__ __forceinline__ void tma_issue_load_unaligned(
    float* smem_buf, const float* gmem_src, int n_elems, uint64_t* mbar) {
  const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_src)) >> 2) & 3u;
  const int lead = static_cast<int>((4u - pad) & 3u);
  if (n_elems <= lead + 3) {
    for (int i = 0; i < n_elems; ++i) {
      smem_buf[pad + i] = ld_global_cs_f32(gmem_src + i);
    }
    mbarrier_arrive_expect_tx(mbar, 0);
    return;
  }
  for (int i = 0; i < lead; ++i) {
    smem_buf[pad + i] = ld_global_cs_f32(gmem_src + i);
  }
  const int tma_elems = (n_elems - lead) & ~3;
  const uint32_t tma_bytes = static_cast<uint32_t>(tma_elems) << 2;
  mbarrier_arrive_expect_tx(mbar, tma_bytes);
  tma_bulk_load_1d(smem_buf + pad + lead, gmem_src + lead, tma_bytes, mbar);
  for (int i = lead + tma_elems; i < n_elems; ++i) {
    smem_buf[pad + i] = ld_global_cs_f32(gmem_src + i);
  }
}

// Helper: Issue 1D TMA bulk store of `n_elems` floats from `smem_buf[pad .. pad+n_elems-1]` to `gmem_dst`
// Must be called by tid == 0 AFTER fence_proxy_async_cta() + __syncthreads()!
__device__ __forceinline__ void tma_issue_store_unaligned(
    float* gmem_dst, const float* smem_buf, int n_elems) {
  const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
  const int lead = static_cast<int>((4u - pad) & 3u);
  if (n_elems <= lead + 3) {
    for (int i = 0; i < n_elems; ++i) {
      st_global_cs_f32(gmem_dst + i, smem_buf[pad + i]);
    }
    tma_store_commit();
    return;
  }
  for (int i = 0; i < lead; ++i) {
    st_global_cs_f32(gmem_dst + i, smem_buf[pad + i]);
  }
  const int tma_elems = (n_elems - lead) & ~3;
  const uint32_t tma_bytes = static_cast<uint32_t>(tma_elems) << 2;
  tma_bulk_store_1d(gmem_dst + lead, smem_buf + pad + lead, tma_bytes);
  tma_store_commit();
  for (int i = lead + tma_elems; i < n_elems; ++i) {
    st_global_cs_f32(gmem_dst + i, smem_buf[pad + i]);
  }
}

}  // namespace sm120_attn
