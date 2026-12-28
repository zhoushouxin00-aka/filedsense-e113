// SM120a (Blackwell sm_120a) Native MXFP8 / FP8-E4M3 Full-TMA Persistent Stream-K Wgrad GEMM.
//
// Architectures:
//   1. On-the-Fly Warp-Specialized MXFP8 / FP8-Tile16x32 (WS16 128x256 & WS8 128x128):
//      - Zero extra HBM pass! Reads BF16 A[K,M], B[K,N] via TMA 2D SWIZZLE_128B.
//      - Producer/Quantizer warps (56 regs via setmaxnreg.dec) transpose+quantize BF16 -> E4M3 + UE8M0
//        using ldmatrix.x4.trans + integer VIMNMX.U16 + 3-int-op exact ue8m0 + F2FP.E4M3 + stmatrix.x4
//        into a bank-conflict-free FP8 SMEM ring buffer.
//      - Consumer MMA warps (168 regs via setmaxnreg.inc) run pure ldmatrix.x4 +
//        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//        (570.6 TFLOPS hardware ceiling, exact 2.00x BF16, zero underflow across 1e-12..1e-2).
//      - Full-TMA FP32 epilogue (UTMASTG.2D / UTMAREDG.2D.ADD) supporting single, beta_one=1, dual-pair,
//        arbitrary non-aligned K, and GreenCtx sm_limit.
//   2. Pre-Quantized MXFP8 (quant_pair_bf16_to_mxfp8 + Pure 4-Stage BK=64 TMA MXFP8 GEMM):
//      - Cuts GEMM L2/HBM traffic 2x (385+ TF pure GEMM, 345+ TF E2E on 8192^3).
//
// Audited via cuobjdump: STACK:0, LOCAL:0, CALL:0 across ALL entry functions.

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace {

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mbar_addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_addr, uint32_t phase) {
  uint32_t ticks = 0x989680;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t"
      "@!p bra LAB_WAIT_%=;\n\t"
      "}\n\t"
      :: "r"(mbar_addr), "r"(phase), "r"(ticks) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_addr, const CUtensorMap* tma_desc, int32_t coord_x, int32_t coord_y, uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];"
      :: "r"(smem_addr), "l"(tma_desc), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void tma_store_2d(
    const CUtensorMap* tma_desc, int32_t coord_x, int32_t coord_y, uint32_t smem_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
      :: "l"(tma_desc), "r"(coord_x), "r"(coord_y), "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void tma_reduce_add_2d(
    const CUtensorMap* tma_desc, int32_t coord_x, int32_t coord_y, uint32_t smem_addr) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.add [%0, {%1, %2}], [%3];"
      :: "l"(tma_desc), "r"(coord_x), "r"(coord_y), "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void tma_store_commit_wait() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr) : "memory");
}

__device__ __forceinline__ void stmatrix_x4(
    uint32_t smem_addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};"
      :: "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

template <int BYTE_A, int BYTE_B>
__device__ __forceinline__ void mma_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  #define CASE_MMA(BA, BB) \
    if constexpr (BYTE_A == BA && BYTE_B == BB) { \
      asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 " \
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{" #BA ",0},%11,{" #BB ",0};" \
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"r"(sfb)); \
    }
  CASE_MMA(0,0) CASE_MMA(1,0) CASE_MMA(2,0) CASE_MMA(3,0)
  CASE_MMA(0,1) CASE_MMA(1,1) CASE_MMA(2,1) CASE_MMA(3,1)
  CASE_MMA(0,2) CASE_MMA(1,2) CASE_MMA(2,2) CASE_MMA(3,2)
  CASE_MMA(0,3) CASE_MMA(1,3) CASE_MMA(2,3) CASE_MMA(3,3)
  #undef CASE_MMA
}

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

// TILE_SCALE=0: True OCP MXFP8 (per-32-element row ue8m0 scale)
// TILE_SCALE=1: Fast 16x32 tile-scaled FP8 (1 warp-wide ue8m0 scale via redux.sync.max.u32)
template <int TILE_SCALE>
__device__ __forceinline__ void quant_16x32(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7,
    uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3,
    uint32_t& u_lo, uint32_t& u_hi) {
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  if constexpr (TILE_SCALE == 0) {
    uint32_t m_lo = max_u16x2(max_u16x2(r0 & ABS_MASK, r2 & ABS_MASK),
                              max_u16x2(r4 & ABS_MASK, r6 & ABS_MASK));
    uint32_t m_hi = max_u16x2(max_u16x2(r1 & ABS_MASK, r3 & ABS_MASK),
                              max_u16x2(r5 & ABS_MASK, r7 & ABS_MASK));
    uint32_t mp = max_u16x2(__byte_perm(m_lo, m_hi, 0x5410), __byte_perm(m_lo, m_hi, 0x7632));
    mp = max_u16x2(mp, __shfl_xor_sync(0xffffffffu, mp, 1));
    mp = max_u16x2(mp, __shfl_xor_sync(0xffffffffu, mp, 2));
    uint32_t e_lo = ((mp & 0x7fffu) + 0x1fu) >> 7;
    uint32_t e_hi = ((mp >> 16) + 0x1fu) >> 7;
    u_lo = (e_lo > 9u) ? min(e_lo - 8u, 253u) : 1u;
    u_hi = (e_hi > 9u) ? min(e_hi - 8u, 253u) : 1u;
    float inv_lo = __uint_as_float((254u - u_lo) << 23);
    float inv_hi = __uint_as_float((254u - u_hi) << 23);
    q0 = bf16x4_to_e4m3x4(r0, r2, inv_lo);
    q2 = bf16x4_to_e4m3x4(r4, r6, inv_lo);
    q1 = bf16x4_to_e4m3x4(r1, r3, inv_hi);
    q3 = bf16x4_to_e4m3x4(r5, r7, inv_hi);
  } else {
    uint32_t m0 = max_u16x2(max_u16x2(r0 & ABS_MASK, r1 & ABS_MASK),
                            max_u16x2(r2 & ABS_MASK, r3 & ABS_MASK));
    uint32_t m1 = max_u16x2(max_u16x2(r4 & ABS_MASK, r5 & ABS_MASK),
                            max_u16x2(r6 & ABS_MASK, r7 & ABS_MASK));
    uint32_t m = max_u16x2(m0, m1);
    uint32_t mx = max(m & 0x7fffu, m >> 16);
    uint32_t wmax;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(wmax) : "r"(mx));
    uint32_t e = (wmax + 0x1fu) >> 7;
    uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
    u_lo = u_hi = u;
    float inv_s = __uint_as_float((254u - u) << 23);
    q0 = bf16x4_to_e4m3x4(r0, r2, inv_s);
    q2 = bf16x4_to_e4m3x4(r4, r6, inv_s);
    q1 = bf16x4_to_e4m3x4(r1, r3, inv_s);
    q3 = bf16x4_to_e4m3x4(r5, r7, inv_s);
  }
}

__device__ __forceinline__ uint32_t swizzle128_bf16_off(int k, int mn) {
  int sub = mn >> 6;
  int lmn = mn & 63;
  int chunk = lmn >> 3;
  int col = lmn & 7;
  return static_cast<uint32_t>(sub * (128 * 32) + k * 128 + (chunk ^ (k & 7)) * 16 + col * 2);
}

__device__ __forceinline__ uint32_t fp8_block_off(int r, int c16) {
  return static_cast<uint32_t>(r * 32 + (c16 ^ ((r >> 2) & 1)) * 16);
}

__device__ __forceinline__ uint32_t swizzle128_f32_box_off(int lr, int lc) {
  return static_cast<uint32_t>(lr * 128 + ((lc >> 2) ^ (lr & 7)) * 16 + (lc & 3) * 4);
}

__device__ __forceinline__ uint32_t swizzle64_fp8_off(int r, int c16) {
  // TMA SWIZZLE_64B for 64B rows (2 rows per 128B cacheline): sw_chunk = c16 ^ ((r >> 1) & 3)
  int sw_c = c16 ^ ((r >> 1) & 3);
  return static_cast<uint32_t>(r * 64 + sw_c * 16);
}

__device__ __forceinline__ void swizzle_tile_mn(
    int tile_id, int tiles_m, int tiles_n, int group_m, int& tile_m, int& tile_n) {
  int tiles_per_group = group_m * tiles_n;
  int group_id = tile_id / tiles_per_group;
  int first_m = group_id * group_m;
  int rem_m = tiles_m - first_m;
  int cur_gm = (rem_m < group_m) ? rem_m : group_m;
  int in_group = tile_id - group_id * tiles_per_group;
  tile_m = first_m + (in_group % cur_gm);
  tile_n = in_group / cur_gm;
}

// =========================================================================
// Kernel Family 1: 16-Warp Balanced WS On-the-Fly MXFP8 / FP8-Tile (BM=128, BN=256, BK=32)
//   Warps 0..7  (256t, 168 regs): Consumer MMA (2x4 -> WM=64, WN=64)
//   Warps 8..15 (256t,  56 regs): Quantizer (1 A-block + 2 B-blocks each; warp 8 lane 0 issues TMA)
//   SMEM: 3*24576 + 2*12288 + 2*384 + 256 = 99328 B
// =========================================================================
template <bool DUAL_PAIR, int TILE_SCALE>
__device__ __forceinline__ void wgrad_ws16_128x256_impl(
    const CUtensorMap* tma_a1, const CUtensorMap* tma_b1,
    const CUtensorMap* tma_a2, const CUtensorMap* tma_b2,
    const CUtensorMap* tma_c,
    int M, int N, int K1, int K2, int beta_one, int k_lockstep) {
  constexpr int BM = 128, BN = 256, BK = 32;
  constexpr int BF_STAGES = 3, FP8_STAGES = 2;
  constexpr int BF_A = BM * BK * 2;        // 8192
  constexpr int BF_B = BN * BK * 2;        // 16384
  constexpr int BF_TX = BF_A + BF_B;       // 24576
  constexpr int FP8_A = BM * BK;           // 4096
  constexpr int FP8_B = BN * BK;           // 8192
  constexpr int FP8_ST = FP8_A + FP8_B;    // 12288
  constexpr int SF_ST = 128 + 256;         // 384
  constexpr int DATA_BYTES = BF_STAGES * BF_TX + FP8_STAGES * (FP8_ST + SF_ST); // 99072
  static_assert((BN / 32) * 8192 <= DATA_BYTES, "epilogue must not overwrite mbarriers");

  extern __shared__ uint8_t smem[];
  uint8_t* bf_a = smem;
  uint8_t* bf_b = smem + BF_STAGES * BF_A;
  uint8_t* fp8 = smem + BF_STAGES * BF_TX;
  uint8_t* sf = fp8 + FP8_STAGES * FP8_ST;
  uint64_t* mb = reinterpret_cast<uint64_t*>(smem + ((DATA_BYTES + 15) & ~15));
  uint64_t* bf_full = mb;
  uint64_t* bf_empty = bf_full + BF_STAGES;
  uint64_t* fp8_full = bf_empty + BF_STAGES;
  uint64_t* fp8_empty = fp8_full + FP8_STAGES;
  uint64_t* epi_start = fp8_empty + FP8_STAGES;
  uint64_t* epi_cons  = epi_start + 1;
  uint64_t* epi_done  = epi_cons + 1;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int tiles_m = M / BM, tiles_n = N / BN, num_tiles = tiles_m * tiles_n;
  const int k1_tiles = (K1 + BK - 1) / BK;
  const int k2_tiles = DUAL_PAIR ? ((K2 + BK - 1) / BK) : 0;
  const int k_tiles = k1_tiles + k2_tiles;
  const uint32_t P = static_cast<uint32_t>(gridDim.x), cta_id = static_cast<uint32_t>(blockIdx.x);
  const uint32_t num_tiles_u = static_cast<uint32_t>(num_tiles);
  const uint32_t k_tiles_u = static_cast<uint32_t>(k_tiles);

  // P1-1: Quotient/remainder decomposition avoids (cta_id + 1) * total_work 32-bit overflow with CALL:0!
  uint32_t iter_begin, iter_end;
  if (k_lockstep != 0) {
    const uint32_t num_slices = P / num_tiles_u;
    if (cta_id >= num_slices * num_tiles_u) return;
    const uint32_t t_id = cta_id % num_tiles_u;
    const uint32_t s_id = cta_id / num_tiles_u;
    const uint32_t qk = k_tiles_u / num_slices;
    const uint32_t rk = k_tiles_u - qk * num_slices;
    const uint32_t ks = s_id * qk + (s_id * rk) / num_slices;
    const uint32_t ke = (s_id + 1u) * qk + ((s_id + 1u) * rk) / num_slices;
    iter_begin = t_id * k_tiles_u + ks;
    iter_end = t_id * k_tiles_u + ke;
  } else {
    const uint32_t total_work = num_tiles_u * k_tiles_u;
    const uint32_t qw = total_work / P;
    const uint32_t rw = total_work - qw * P;
    iter_begin = cta_id * qw + (cta_id * rw) / P;
    iter_end = (cta_id + 1u) * qw + ((cta_id + 1u) * rw) / P;
  }
  if (iter_begin >= iter_end) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < BF_STAGES; ++s) {
      mbar_init(smem_ptr_u32(&bf_full[s]), 1);
      mbar_init(smem_ptr_u32(&bf_empty[s]), 256);
    }
    #pragma unroll
    for (int s = 0; s < FP8_STAGES; ++s) {
      mbar_init(smem_ptr_u32(&fp8_full[s]), 256);
      mbar_init(smem_ptr_u32(&fp8_empty[s]), 256);
    }
    mbar_init(smem_ptr_u32(epi_start), 512);
    mbar_init(smem_ptr_u32(epi_cons), 256);
    mbar_init(smem_ptr_u32(epi_done), 1);
    fence_proxy_async_cta();
  }
  __syncthreads();

  const uint32_t bf_a_u32 = smem_ptr_u32(bf_a), bf_b_u32 = smem_ptr_u32(bf_b), fp8_u32 = smem_ptr_u32(fp8);

  if (warp_id >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    const int qw = warp_id - 8;
    const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;
    const uint32_t st_a = fp8_block_off((mat & 1) * 8 + rim, mat >> 1);
    const uint32_t st_b = fp8_block_off((mat >> 1) * 8 + rim, mat & 1);
    const uint32_t a_ld0 = swizzle128_bf16_off((mat >> 1) * 8 + rim, qw * 16 + (mat & 1) * 8);
    const uint32_t a_ld1 = swizzle128_bf16_off(16 + (mat >> 1) * 8 + rim, qw * 16 + (mat & 1) * 8);
    const uint32_t b_ld0_0 = swizzle128_bf16_off((mat & 1) * 8 + rim, (qw * 2 + 0) * 16 + (mat >> 1) * 8);
    const uint32_t b_ld1_0 = swizzle128_bf16_off(16 + (mat & 1) * 8 + rim, (qw * 2 + 0) * 16 + (mat >> 1) * 8);
    const uint32_t b_ld0_1 = swizzle128_bf16_off((mat & 1) * 8 + rim, (qw * 2 + 1) * 16 + (mat >> 1) * 8);
    const uint32_t b_ld1_1 = swizzle128_bf16_off(16 + (mat & 1) * 8 + rim, (qw * 2 + 1) * 16 + (mat >> 1) * 8);

    auto issue_tma = [&](int m0, int n0, int k_idx, int st) {
      const CUtensorMap* ta = tma_a1;
      const CUtensorMap* tb = tma_b1;
      int kc;
      if constexpr (DUAL_PAIR) {
        if (k_idx < k1_tiles) {
          kc = k_idx * BK;
        } else {
          ta = tma_a2;
          tb = tma_b2;
          kc = (k_idx - k1_tiles) * BK;
        }
      } else {
        kc = k_idx * BK;
      }
      uint32_t m = smem_ptr_u32(&bf_full[st]);
      mbar_arrive_expect_tx(m, BF_TX);
      tma_load_2d(bf_a_u32 + st * BF_A + 0,     ta, m0 + 0,   kc, m);
      tma_load_2d(bf_a_u32 + st * BF_A + 4096,  ta, m0 + 64,  kc, m);
      tma_load_2d(bf_b_u32 + st * BF_B + 0,     tb, n0 + 0,   kc, m);
      tma_load_2d(bf_b_u32 + st * BF_B + 4096,  tb, n0 + 64,  kc, m);
      tma_load_2d(bf_b_u32 + st * BF_B + 8192,  tb, n0 + 128, kc, m);
      tma_load_2d(bf_b_u32 + st * BF_B + 12288, tb, n0 + 192, kc, m);
    };

    int bf_prod_idx = 0, bf_cons_idx = 0, fp8_prod_idx = 0;
    uint32_t epi_phase = 0;

    uint32_t iter = iter_begin;
    while (iter < iter_end) {
      const int tile_id = static_cast<int>(iter / k_tiles_u);
      const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
      const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
      const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
      const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
      const int seg_tiles = k_end - k_start;

      int tile_m, tile_n;
      swizzle_tile_mn(tile_id, tiles_m, tiles_n, 8, tile_m, tile_n);
      const int m0 = tile_m * BM, n0 = tile_n * BN;

      int pre_n = (seg_tiles < 2) ? seg_tiles : 2;
      if (qw == 0 && lane == 0) {
        for (int p = 0; p < pre_n; ++p) {
          int st = bf_prod_idx % BF_STAGES;
          if (bf_prod_idx >= BF_STAGES) {
            mbar_wait(smem_ptr_u32(&bf_empty[st]), ((bf_prod_idx / BF_STAGES) - 1) & 1);
          }
          issue_tma(m0, n0, k_start + p, st);
          bf_prod_idx++;
        }
      }

      for (int t = 0; t < seg_tiles; ++t) {
        int p = t + 2;
        if (qw == 0 && lane == 0 && p < seg_tiles) {
          int st = bf_prod_idx % BF_STAGES;
          if (bf_prod_idx >= BF_STAGES) {
            mbar_wait(smem_ptr_u32(&bf_empty[st]), ((bf_prod_idx / BF_STAGES) - 1) & 1);
          }
          issue_tma(m0, n0, k_start + p, st);
          bf_prod_idx++;
        }

        const int bs = bf_cons_idx % BF_STAGES;
        const int fs = fp8_prod_idx % FP8_STAGES;
        mbar_wait(smem_ptr_u32(&bf_full[bs]), (bf_cons_idx / BF_STAGES) & 1);
        if (fp8_prod_idx >= FP8_STAGES) {
          mbar_wait(smem_ptr_u32(&fp8_empty[fs]), ((fp8_prod_idx / FP8_STAGES) - 1) & 1);
        }

        const uint32_t ca = bf_a_u32 + bs * BF_A;
        const uint32_t cb = bf_b_u32 + bs * BF_B;
        const uint32_t fa = fp8_u32 + fs * FP8_ST;
        const uint32_t fb = fa + FP8_A;
        uint8_t* sfa_p = sf + fs * SF_ST;
        uint8_t* sfb_p = sfa_p + 128;

        {
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh;
          ldmatrix_x4_trans(r0, r1, r2, r3, ca + a_ld0);
          ldmatrix_x4_trans(r4, r5, r6, r7, ca + a_ld1);
          quant_16x32<TILE_SCALE>(r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh);
          stmatrix_x4(fa + qw * 512 + st_a, q0, q1, q2, q3);
          if (ti == 0) {
            sfa_p[((qw >> 2) * 16 + g) * 4 + (qw & 3)] = static_cast<uint8_t>(ul);
            sfa_p[((qw >> 2) * 16 + g + 8) * 4 + (qw & 3)] = static_cast<uint8_t>(uh);
          }
        }
        {
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh;
          ldmatrix_x4_trans(r0, r1, r2, r3, cb + b_ld0_0);
          ldmatrix_x4_trans(r4, r5, r6, r7, cb + b_ld1_0);
          quant_16x32<TILE_SCALE>(r0, r2, r1, r3, r4, r6, r5, r7, q0, q1, q2, q3, ul, uh);
          int nb = qw * 2;
          stmatrix_x4(fb + nb * 512 + st_b, q0, q2, q1, q3);
          if (ti == 0) {
            sfb_p[((nb >> 2) * 8 + g) * 8 + (nb & 3) * 2 + 0] = static_cast<uint8_t>(ul);
            sfb_p[((nb >> 2) * 8 + g) * 8 + (nb & 3) * 2 + 1] = static_cast<uint8_t>(uh);
          }
        }
        {
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh;
          ldmatrix_x4_trans(r0, r1, r2, r3, cb + b_ld0_1);
          ldmatrix_x4_trans(r4, r5, r6, r7, cb + b_ld1_1);
          quant_16x32<TILE_SCALE>(r0, r2, r1, r3, r4, r6, r5, r7, q0, q1, q2, q3, ul, uh);
          int nb = qw * 2 + 1;
          stmatrix_x4(fb + nb * 512 + st_b, q0, q2, q1, q3);
          if (ti == 0) {
            sfb_p[((nb >> 2) * 8 + g) * 8 + (nb & 3) * 2 + 0] = static_cast<uint8_t>(ul);
            sfb_p[((nb >> 2) * 8 + g) * 8 + (nb & 3) * 2 + 1] = static_cast<uint8_t>(uh);
          }
        }

        fence_proxy_async_cta();
        mbar_arrive(smem_ptr_u32(&bf_empty[bs]));
        mbar_arrive(smem_ptr_u32(&fp8_full[fs]));
        bf_cons_idx++;
        fp8_prod_idx++;
      }

      // Mbarrier epilogue rendezvous with Consumer warps (P0-6: 0 divergent __syncthreads/BAR.SYNC!)
      const bool has_more = (seg_end_iter < iter_end);
      mbar_arrive(smem_ptr_u32(epi_start));
      if (has_more) {
        mbar_wait(smem_ptr_u32(epi_done), epi_phase);
        epi_phase ^= 1u;
      }
      iter = seg_end_iter;
    }
    return;
  }

  // 8 Consumer MMA warps (warps 0..7)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
  const int wm = warp_id / 4, wn = warp_id % 4;
  const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;
  const uint32_t a_wb = wm * 4 * 512 + fp8_block_off((mat & 1) * 8 + rim, mat >> 1);
  const uint32_t b_wb = wn * 4 * 512 + fp8_block_off((mat >> 1) * 8 + rim, mat & 1);
  const int sfa_off = (wm * 16 + g + (ti & 1) * 8) * 4;
  const int sfb_off = (wn * 8 + g) * 8;
  int fp8_cons_idx = 0;
  uint32_t epi_phase = 0, cons_phase = 0;

  uint32_t iter = iter_begin;
  while (iter < iter_end) {
    const int tile_id = static_cast<int>(iter / k_tiles_u);
    const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
    const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const int seg_tiles = k_end - k_start;

    int tile_m, tile_n;
    swizzle_tile_mn(tile_id, tiles_m, tiles_n, 8, tile_m, tile_n);
    const int m0 = tile_m * BM, n0 = tile_n * BN;

    float acc[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int t = 0; t < seg_tiles; ++t) {
      const int fs = fp8_cons_idx % FP8_STAGES;
      mbar_wait(smem_ptr_u32(&fp8_full[fs]), (fp8_cons_idx / FP8_STAGES) & 1);
      const uint32_t fa = fp8_u32 + fs * FP8_ST + a_wb;
      const uint32_t fb = fp8_u32 + fs * FP8_ST + FP8_A + b_wb;
      const uint32_t sfa = *reinterpret_cast<const uint32_t*>(sf + fs * SF_ST + sfa_off);
      const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(sf + fs * SF_ST + 128 + sfb_off);
      const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(sf + fs * SF_ST + 128 + sfb_off + 4);

      uint32_t a_reg[4][4];
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], fa + mi * 512);
      }

      uint32_t bc[4], bn[4];
      ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], fb);
      auto do_nj = [&](auto nj_c) {
        constexpr int NJ = decltype(nj_c)::value;
        if constexpr (NJ + 1 < 4) ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], fb + (NJ + 1) * 512);
        constexpr int NE = NJ * 2, NO = NJ * 2 + 1, BE = NE & 3, BO = NO & 3;
        const uint32_t sfb = (NJ < 2) ? sfb0 : sfb1;
        auto do_mi = [&](auto mi_c) {
          constexpr int MI = decltype(mi_c)::value;
          mma_mxfp8<MI, BE>(acc[MI][NE][0], acc[MI][NE][1], acc[MI][NE][2], acc[MI][NE][3],
                            a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[0], bc[1], sfa, sfb);
          mma_mxfp8<MI, BO>(acc[MI][NO][0], acc[MI][NO][1], acc[MI][NO][2], acc[MI][NO][3],
                            a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[2], bc[3], sfa, sfb);
        };
        do_mi(std::integral_constant<int, 0>{});
        do_mi(std::integral_constant<int, 1>{});
        do_mi(std::integral_constant<int, 2>{});
        do_mi(std::integral_constant<int, 3>{});
        if constexpr (NJ + 1 < 4) {
          bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3];
        }
      };
      do_nj(std::integral_constant<int, 0>{});
      do_nj(std::integral_constant<int, 1>{});
      do_nj(std::integral_constant<int, 2>{});
      do_nj(std::integral_constant<int, 3>{});

      mbar_arrive(smem_ptr_u32(&fp8_empty[fs]));
      fp8_cons_idx++;
    }

    const bool is_full_tile = (k_start == 0 && k_end == k_tiles);
    const bool is_reduce = (beta_one != 0) || !is_full_tile;
    const bool has_more = (seg_end_iter < iter_end);
    mbar_arrive(smem_ptr_u32(epi_start));
    mbar_wait(smem_ptr_u32(epi_start), epi_phase);
    for (int s = 0; s < 2; ++s) {
      if (wm == s) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            const int c_cta = wn * 64 + ni * 8 + ti * 2;
            uint8_t* box_ptr = smem + (c_cta >> 5) * 8192;
            const int lc = c_cta & 31;
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      fence_proxy_async_cta();
      mbar_arrive(smem_ptr_u32(epi_cons));
      mbar_wait(smem_ptr_u32(epi_cons), cons_phase);
      cons_phase ^= 1u;
      if (tid == 0) {
        const int gm = m0 + s * 64;
        #pragma unroll
        for (int bn = 0; bn < 8; ++bn) {
          if (is_reduce) tma_reduce_add_2d(tma_c, n0 + bn * 32, gm, bf_a_u32 + bn * 8192);
          else tma_store_2d(tma_c, n0 + bn * 32, gm, bf_a_u32 + bn * 8192);
        }
        tma_store_commit_wait();
      }
      if (s == 0) {
        mbar_arrive(smem_ptr_u32(epi_cons));
        mbar_wait(smem_ptr_u32(epi_cons), cons_phase);
        cons_phase ^= 1u;
      }
    }
    if (has_more && tid == 0) mbar_arrive(smem_ptr_u32(epi_done));
    epi_phase ^= 1u;
    iter = seg_end_iter;
  }
}

// =========================================================================
// Kernel Family 2: 8-Warp WS On-the-Fly MXFP8 / FP8-Tile (BM=128, BN=128, BK=32, 2 CTAs/SM!)
//   Warps 0..3 (128t, 168 regs): Consumer MMA (2x2 -> WM=64, WN=64)
//   Warps 4..7 (128t,  56 regs): Quantizer (2 A-blocks + 2 B-blocks each; warp 4 lane 0 issues TMA)
//   SMEM: 2*16384 + 2*8192 + 2*256 + 256 = 49920 B -> 2 CTAs/SM (220 CTAs on 110 SMs!)
// =========================================================================
template <bool DUAL_PAIR, int TILE_SCALE>
__device__ __forceinline__ void wgrad_ws8_128x128_impl(
    const CUtensorMap* tma_a1, const CUtensorMap* tma_b1,
    const CUtensorMap* tma_a2, const CUtensorMap* tma_b2,
    const CUtensorMap* tma_c,
    int M, int N, int K1, int K2, int beta_one, int k_lockstep) {
  constexpr int BM = 128, BN = 128, BK = 32;
  constexpr int BF_STAGES = 2, FP8_STAGES = 2;
  constexpr int BF_A = BM * BK * 2, BF_B = BN * BK * 2, BF_TX = BF_A + BF_B;
  constexpr int FP8_A = BM * BK, FP8_B = BN * BK, FP8_ST = FP8_A + FP8_B;
  constexpr int SF_ST = 128 + 128; // 256
  constexpr int DATA_BYTES = BF_STAGES * BF_TX + FP8_STAGES * (FP8_ST + SF_ST); // 49664
  static_assert((BN / 32) * 8192 <= DATA_BYTES);

  extern __shared__ uint8_t smem[];
  uint8_t* bf_a = smem;
  uint8_t* bf_b = smem + BF_STAGES * BF_A;
  uint8_t* fp8 = smem + BF_STAGES * BF_TX;
  uint8_t* sf = fp8 + FP8_STAGES * FP8_ST;
  uint64_t* mb = reinterpret_cast<uint64_t*>(smem + ((DATA_BYTES + 15) & ~15));
  uint64_t* bf_full = mb;
  uint64_t* bf_empty = bf_full + BF_STAGES;
  uint64_t* fp8_full = bf_empty + BF_STAGES;
  uint64_t* fp8_empty = fp8_full + FP8_STAGES;
  uint64_t* epi_start = fp8_empty + FP8_STAGES;
  uint64_t* epi_cons  = epi_start + 1;
  uint64_t* epi_done  = epi_cons + 1;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int tiles_m = M / BM, tiles_n = N / BN, num_tiles = tiles_m * tiles_n;
  const int k1_tiles = (K1 + BK - 1) / BK;
  const int k2_tiles = DUAL_PAIR ? ((K2 + BK - 1) / BK) : 0;
  const int k_tiles = k1_tiles + k2_tiles;
  const uint32_t P = static_cast<uint32_t>(gridDim.x), cta_id = static_cast<uint32_t>(blockIdx.x);
  const uint32_t num_tiles_u = static_cast<uint32_t>(num_tiles);
  const uint32_t k_tiles_u = static_cast<uint32_t>(k_tiles);

  // P1-1: Quotient/remainder decomposition avoids (cta_id + 1) * total_work 32-bit overflow with CALL:0!
  uint32_t iter_begin, iter_end;
  if (k_lockstep != 0) {
    const uint32_t num_slices = P / num_tiles_u;
    if (cta_id >= num_slices * num_tiles_u) return;
    const uint32_t t_id = cta_id % num_tiles_u;
    const uint32_t s_id = cta_id / num_tiles_u;
    const uint32_t qk = k_tiles_u / num_slices;
    const uint32_t rk = k_tiles_u - qk * num_slices;
    const uint32_t ks = s_id * qk + (s_id * rk) / num_slices;
    const uint32_t ke = (s_id + 1u) * qk + ((s_id + 1u) * rk) / num_slices;
    iter_begin = t_id * k_tiles_u + ks;
    iter_end = t_id * k_tiles_u + ke;
  } else {
    const uint32_t total_work = num_tiles_u * k_tiles_u;
    const uint32_t qw = total_work / P;
    const uint32_t rw = total_work - qw * P;
    iter_begin = cta_id * qw + (cta_id * rw) / P;
    iter_end = (cta_id + 1u) * qw + ((cta_id + 1u) * rw) / P;
  }
  if (iter_begin >= iter_end) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < BF_STAGES; ++s) { mbar_init(smem_ptr_u32(&bf_full[s]), 1); mbar_init(smem_ptr_u32(&bf_empty[s]), 128); }
    #pragma unroll
    for (int s = 0; s < FP8_STAGES; ++s) { mbar_init(smem_ptr_u32(&fp8_full[s]), 128); mbar_init(smem_ptr_u32(&fp8_empty[s]), 128); }
    mbar_init(smem_ptr_u32(epi_start), 256);
    mbar_init(smem_ptr_u32(epi_cons), 128);
    mbar_init(smem_ptr_u32(epi_done), 1);
    fence_proxy_async_cta();
  }
  __syncthreads();

  const uint32_t bf_a_u32 = smem_ptr_u32(bf_a), bf_b_u32 = smem_ptr_u32(bf_b), fp8_u32 = smem_ptr_u32(fp8);

  if (warp_id >= 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    const int qw = warp_id - 4;
    const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;
    const uint32_t st_a = fp8_block_off((mat & 1) * 8 + rim, mat >> 1);
    const uint32_t st_b = fp8_block_off((mat >> 1) * 8 + rim, mat & 1);
    uint32_t a_ld0[2], a_ld1[2], b_ld0[2], b_ld1[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      a_ld0[i] = swizzle128_bf16_off((mat >> 1) * 8 + rim, (qw * 2 + i) * 16 + (mat & 1) * 8);
      a_ld1[i] = swizzle128_bf16_off(16 + (mat >> 1) * 8 + rim, (qw * 2 + i) * 16 + (mat & 1) * 8);
      b_ld0[i] = swizzle128_bf16_off((mat & 1) * 8 + rim, (qw * 2 + i) * 16 + (mat >> 1) * 8);
      b_ld1[i] = swizzle128_bf16_off(16 + (mat & 1) * 8 + rim, (qw * 2 + i) * 16 + (mat >> 1) * 8);
    }

    auto issue_tma = [&](int m0, int n0, int k_idx, int st) {
      const CUtensorMap* ta = tma_a1;
      const CUtensorMap* tb = tma_b1;
      int kc;
      if constexpr (DUAL_PAIR) {
        if (k_idx < k1_tiles) { kc = k_idx * BK; }
        else { ta = tma_a2; tb = tma_b2; kc = (k_idx - k1_tiles) * BK; }
      } else {
        kc = k_idx * BK;
      }
      uint32_t m = smem_ptr_u32(&bf_full[st]);
      mbar_arrive_expect_tx(m, BF_TX);
      tma_load_2d(bf_a_u32 + st * BF_A + 0,    ta, m0 + 0,  kc, m);
      tma_load_2d(bf_a_u32 + st * BF_A + 4096, ta, m0 + 64, kc, m);
      tma_load_2d(bf_b_u32 + st * BF_B + 0,    tb, n0 + 0,  kc, m);
      tma_load_2d(bf_b_u32 + st * BF_B + 4096, tb, n0 + 64, kc, m);
    };

    int bf_prod_idx = 0, bf_cons_idx = 0, fp8_prod_idx = 0;
    uint32_t epi_phase = 0;
    uint32_t iter = iter_begin;
    while (iter < iter_end) {
      const int tile_id = static_cast<int>(iter / k_tiles_u);
      const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
      const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
      const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
      const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
      const int seg_tiles = k_end - k_start;

      int tile_m, tile_n;
      swizzle_tile_mn(tile_id, tiles_m, tiles_n, 8, tile_m, tile_n);
      const int m0 = tile_m * BM, n0 = tile_n * BN;

      if (qw == 0 && lane == 0 && seg_tiles > 0) {
        int st = bf_prod_idx % BF_STAGES;
        if (bf_prod_idx >= BF_STAGES) mbar_wait(smem_ptr_u32(&bf_empty[st]), ((bf_prod_idx / BF_STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start, st);
        bf_prod_idx++;
      }
      for (int t = 0; t < seg_tiles; ++t) {
        if (qw == 0 && lane == 0 && t + 1 < seg_tiles) {
          int st = bf_prod_idx % BF_STAGES;
          if (bf_prod_idx >= BF_STAGES) mbar_wait(smem_ptr_u32(&bf_empty[st]), ((bf_prod_idx / BF_STAGES) - 1) & 1);
          issue_tma(m0, n0, k_start + t + 1, st);
          bf_prod_idx++;
        }
        int bs = bf_cons_idx % BF_STAGES, fs = fp8_prod_idx % FP8_STAGES;
        mbar_wait(smem_ptr_u32(&bf_full[bs]), (bf_cons_idx / BF_STAGES) & 1);
        if (fp8_prod_idx >= FP8_STAGES) mbar_wait(smem_ptr_u32(&fp8_empty[fs]), ((fp8_prod_idx / FP8_STAGES) - 1) & 1);
        uint32_t ca = bf_a_u32 + bs * BF_A, cb = bf_b_u32 + bs * BF_B;
        uint32_t fa = fp8_u32 + fs * FP8_ST, fb = fa + FP8_A;
        uint8_t* sfa_p = sf + fs * SF_ST;
        uint8_t* sfb_p = sfa_p + 128;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh;
          ldmatrix_x4_trans(r0, r1, r2, r3, ca + a_ld0[i]);
          ldmatrix_x4_trans(r4, r5, r6, r7, ca + a_ld1[i]);
          quant_16x32<TILE_SCALE>(r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh);
          int mb_ = qw * 2 + i;
          stmatrix_x4(fa + mb_ * 512 + st_a, q0, q1, q2, q3);
          if (ti == 0) {
            sfa_p[((mb_ >> 2) * 16 + g) * 4 + (mb_ & 3)] = static_cast<uint8_t>(ul);
            sfa_p[((mb_ >> 2) * 16 + g + 8) * 4 + (mb_ & 3)] = static_cast<uint8_t>(uh);
          }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7, q0, q1, q2, q3, ul, uh;
          ldmatrix_x4_trans(r0, r1, r2, r3, cb + b_ld0[i]);
          ldmatrix_x4_trans(r4, r5, r6, r7, cb + b_ld1[i]);
          quant_16x32<TILE_SCALE>(r0, r2, r1, r3, r4, r6, r5, r7, q0, q1, q2, q3, ul, uh);
          int nb = qw * 2 + i;
          stmatrix_x4(fb + nb * 512 + st_b, q0, q2, q1, q3);
          if (ti == 0) {
            sfb_p[((nb >> 2) * 8 + g) * 8 + (nb & 3) * 2 + 0] = static_cast<uint8_t>(ul);
            sfb_p[((nb >> 2) * 8 + g) * 8 + (nb & 3) * 2 + 1] = static_cast<uint8_t>(uh);
          }
        }
        fence_proxy_async_cta();
        mbar_arrive(smem_ptr_u32(&bf_empty[bs]));
        mbar_arrive(smem_ptr_u32(&fp8_full[fs]));
        bf_cons_idx++; fp8_prod_idx++;
      }
      const bool has_more = (seg_end_iter < iter_end);
      mbar_arrive(smem_ptr_u32(epi_start));
      if (has_more) {
        mbar_wait(smem_ptr_u32(epi_done), epi_phase);
        epi_phase ^= 1u;
      }
      iter = seg_end_iter;
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
  const int wm = warp_id >> 1, wn = warp_id & 1;
  const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;
  const uint32_t a_wb = wm * 4 * 512 + fp8_block_off((mat & 1) * 8 + rim, mat >> 1);
  const uint32_t b_wb = wn * 4 * 512 + fp8_block_off((mat >> 1) * 8 + rim, mat & 1);
  const int sfa_off = (wm * 16 + g + (ti & 1) * 8) * 4;
  const int sfb_off = (wn * 8 + g) * 8;
  int fp8_cons_idx = 0;
  uint32_t epi_phase = 0, cons_phase = 0;

  uint32_t iter = iter_begin;
  while (iter < iter_end) {
    const int tile_id = static_cast<int>(iter / k_tiles_u);
    const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
    const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const int seg_tiles = k_end - k_start;

    int tile_m, tile_n;
    swizzle_tile_mn(tile_id, tiles_m, tiles_n, 8, tile_m, tile_n);
    const int m0 = tile_m * BM, n0 = tile_n * BN;

    float acc[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int t = 0; t < seg_tiles; ++t) {
      const int fs = fp8_cons_idx % FP8_STAGES;
      mbar_wait(smem_ptr_u32(&fp8_full[fs]), (fp8_cons_idx / FP8_STAGES) & 1);
      const uint32_t fa = fp8_u32 + fs * FP8_ST + a_wb;
      const uint32_t fb = fp8_u32 + fs * FP8_ST + FP8_A + b_wb;
      const uint32_t sfa = *reinterpret_cast<const uint32_t*>(sf + fs * SF_ST + sfa_off);
      const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(sf + fs * SF_ST + 128 + sfb_off);
      const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(sf + fs * SF_ST + 128 + sfb_off + 4);
      uint32_t a_reg[4][4];
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], fa + mi * 512);
      uint32_t bc[4], bn[4];
      ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], fb);
      auto do_nj = [&](auto nj_c) {
        constexpr int NJ = decltype(nj_c)::value;
        if constexpr (NJ + 1 < 4) ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], fb + (NJ + 1) * 512);
        constexpr int NE = NJ * 2, NO = NJ * 2 + 1, BE = NE & 3, BO = NO & 3;
        const uint32_t sfb = (NJ < 2) ? sfb0 : sfb1;
        auto do_mi = [&](auto mi_c) {
          constexpr int MI = decltype(mi_c)::value;
          mma_mxfp8<MI, BE>(acc[MI][NE][0], acc[MI][NE][1], acc[MI][NE][2], acc[MI][NE][3],
                            a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[0], bc[1], sfa, sfb);
          mma_mxfp8<MI, BO>(acc[MI][NO][0], acc[MI][NO][1], acc[MI][NO][2], acc[MI][NO][3],
                            a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[2], bc[3], sfa, sfb);
        };
        do_mi(std::integral_constant<int, 0>{});
        do_mi(std::integral_constant<int, 1>{});
        do_mi(std::integral_constant<int, 2>{});
        do_mi(std::integral_constant<int, 3>{});
        if constexpr (NJ + 1 < 4) { bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3]; }
      };
      do_nj(std::integral_constant<int, 0>{});
      do_nj(std::integral_constant<int, 1>{});
      do_nj(std::integral_constant<int, 2>{});
      do_nj(std::integral_constant<int, 3>{});
      mbar_arrive(smem_ptr_u32(&fp8_empty[fs]));
      fp8_cons_idx++;
    }

    const bool is_full_tile = (k_start == 0 && k_end == k_tiles);
    const bool is_reduce = (beta_one != 0) || !is_full_tile;
    const bool has_more = (seg_end_iter < iter_end);
    mbar_arrive(smem_ptr_u32(epi_start));
    mbar_wait(smem_ptr_u32(epi_start), epi_phase);
    for (int s = 0; s < 2; ++s) {
      if (wm == s) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            const int c_cta = wn * 64 + ni * 8 + ti * 2;
            uint8_t* box_ptr = smem + (c_cta >> 5) * 8192;
            const int lc = c_cta & 31;
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      fence_proxy_async_cta();
      mbar_arrive(smem_ptr_u32(epi_cons));
      mbar_wait(smem_ptr_u32(epi_cons), cons_phase);
      cons_phase ^= 1u;
      if (tid == 0) {
        const int gm = m0 + s * 64;
        #pragma unroll
        for (int bn = 0; bn < 4; ++bn) {
          if (is_reduce) tma_reduce_add_2d(tma_c, n0 + bn * 32, gm, bf_a_u32 + bn * 8192);
          else tma_store_2d(tma_c, n0 + bn * 32, gm, bf_a_u32 + bn * 8192);
        }
        tma_store_commit_wait();
      }
      if (s == 0) {
        mbar_arrive(smem_ptr_u32(epi_cons));
        mbar_wait(smem_ptr_u32(epi_cons), cons_phase);
        cons_phase ^= 1u;
      }
    }
    if (has_more && tid == 0) mbar_arrive(smem_ptr_u32(epi_done));
    epi_phase ^= 1u;
    iter = seg_end_iter;
  }
}

}  // namespace

// =========================================================================
// Exported Entry Points (WS16 128x256 + WS8 128x128, single & dual, mxfp8 & fp8_tile)
// =========================================================================
#define DEFINE_WS16(SUFFIX, TS)                                                              \
  extern "C" __global__ void __launch_bounds__(512, 1)                                       \
      wgrad_ws16_128x256_single_##SUFFIX(                                                    \
          const __grid_constant__ CUtensorMap tma_a1,                                        \
          const __grid_constant__ CUtensorMap tma_b1,                                        \
          const __grid_constant__ CUtensorMap tma_c,                                         \
          int M, int N, int K1, int beta_one, int k_lockstep) {                              \
    wgrad_ws16_128x256_impl<false, TS>(                                                      \
        &tma_a1, &tma_b1, nullptr, nullptr, &tma_c, M, N, K1, 0, beta_one, k_lockstep);      \
  }                                                                                          \
  extern "C" __global__ void __launch_bounds__(512, 1)                                       \
      wgrad_ws16_128x256_dual_##SUFFIX(                                                      \
          const __grid_constant__ CUtensorMap tma_a1,                                        \
          const __grid_constant__ CUtensorMap tma_b1,                                        \
          const __grid_constant__ CUtensorMap tma_a2,                                        \
          const __grid_constant__ CUtensorMap tma_b2,                                        \
          const __grid_constant__ CUtensorMap tma_c,                                         \
          int M, int N, int K1, int K2, int beta_one, int k_lockstep) {                      \
    wgrad_ws16_128x256_impl<true, TS>(                                                       \
        &tma_a1, &tma_b1, &tma_a2, &tma_b2, &tma_c, M, N, K1, K2, beta_one, k_lockstep);     \
  }

#define DEFINE_WS8(SUFFIX, TS)                                                               \
  extern "C" __global__ void __launch_bounds__(256, 2)                                       \
      wgrad_ws8_128x128_single_##SUFFIX(                                                     \
          const __grid_constant__ CUtensorMap tma_a1,                                        \
          const __grid_constant__ CUtensorMap tma_b1,                                        \
          const __grid_constant__ CUtensorMap tma_c,                                         \
          int M, int N, int K1, int beta_one, int k_lockstep) {                              \
    wgrad_ws8_128x128_impl<false, TS>(                                                       \
        &tma_a1, &tma_b1, nullptr, nullptr, &tma_c, M, N, K1, 0, beta_one, k_lockstep);      \
  }                                                                                          \
  extern "C" __global__ void __launch_bounds__(256, 2)                                       \
      wgrad_ws8_128x128_dual_##SUFFIX(                                                       \
          const __grid_constant__ CUtensorMap tma_a1,                                        \
          const __grid_constant__ CUtensorMap tma_b1,                                        \
          const __grid_constant__ CUtensorMap tma_a2,                                        \
          const __grid_constant__ CUtensorMap tma_b2,                                        \
          const __grid_constant__ CUtensorMap tma_c,                                         \
          int M, int N, int K1, int K2, int beta_one, int k_lockstep) {                      \
    wgrad_ws8_128x128_impl<true, TS>(                                                        \
        &tma_a1, &tma_b1, &tma_a2, &tma_b2, &tma_c, M, N, K1, K2, beta_one, k_lockstep);     \
  }

DEFINE_WS16(mxfp8,    0)
DEFINE_WS16(fp8_tile, 1)
DEFINE_WS8(mxfp8,     0)
DEFINE_WS8(fp8_tile,  1)

// =========================================================================
// Exported Pre-Quantized MXFP8 Pair Quantizer + Pure 4-Stage BK=64 GEMM
// (for huge square / high-reuse shapes like 8192^3 and node_ffn_2k!)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
quant_pair_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ A, int M,
    const __nv_bfloat16* __restrict__ B, int N,
    int K, int K_pad64,
    uint8_t* __restrict__ A_fp8, uint8_t* __restrict__ A_sf,
    uint8_t* __restrict__ B_fp8, uint8_t* __restrict__ B_sf) {
  const int k64_blocks = K_pad64 >> 6;
  const int tiles_a = k64_blocks * (M >> 6);
  const int tiles_b = k64_blocks * (N >> 6);
  const int total_tiles = tiles_a + tiles_b;

  __shared__ alignas(16) uint16_t smem[64][64];
  const int tid = threadIdx.x;
  const int mn_local = tid & 63;
  const int k_half = tid >> 6;

  for (int bid = blockIdx.x; bid < total_tiles; bid += gridDim.x) {
    const bool is_b = (bid >= tiles_a);
    const int idx = is_b ? (bid - tiles_a) : bid;
    const int MN = is_b ? N : M;
    const int mn_blocks = MN >> 6;
    const int k64 = idx / mn_blocks;
    const int mn_blk = idx - k64 * mn_blocks;
    const int k0 = k64 << 6;
    const int mn0 = mn_blk << 6;

    const uint16_t* src = reinterpret_cast<const uint16_t*>(is_b ? B : A);
    uint8_t* dst_fp8 = is_b ? B_fp8 : A_fp8;
    uint8_t* dst_sf = is_b ? B_sf : A_sf;

    const int ld_r0 = tid >> 3;
    const int ld_c = (tid & 7) << 3;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      int r = ld_r0 + step * 16;
      int gk = k0 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gk < K) {
        v = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(gk) * MN + mn0 + ld_c);
      }
      *reinterpret_cast<uint4*>(&smem[r][ld_c ^ ((r & 7) << 3)]) = v;
    }
    __syncthreads();

    const int kr0 = k_half * 32;
    uint32_t raw[16];
    uint32_t amax2 = 0;
    constexpr uint32_t ABS_MASK = 0x7fff7fffu;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int r0_ = kr0 + i * 2 + 0;
      int r1_ = kr0 + i * 2 + 1;
      uint32_t lo = smem[r0_][mn_local ^ ((r0_ & 7) << 3)];
      uint32_t hi = smem[r1_][mn_local ^ ((r1_ & 7) << 3)];
      uint32_t p = lo | (hi << 16);
      raw[i] = p;
      amax2 = max_u16x2(amax2, p & ABS_MASK);
    }
    uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
    uint32_t e = (amax + 0x1fu) >> 7;
    uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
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

    size_t out_row = static_cast<size_t>(k64) * MN + mn0 + mn_local;
    uint8_t* out_p = dst_fp8 + out_row * 64 + k_half * 32;
    *reinterpret_cast<uint4*>(out_p + 0) = q0;
    *reinterpret_cast<uint4*>(out_p + 16) = q1;
    dst_sf[static_cast<size_t>(k64 * 2 + k_half) * MN + mn0 + mn_local] = static_cast<uint8_t>(u);
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256, 1)
wgrad_pure_mxfp8_128x256_k64_s4(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_c,
    const uint8_t* __restrict__ A_sf,
    const uint8_t* __restrict__ B_sf,
    int M, int N, int K_pad64, int beta_one) {
  constexpr int BM = 128, BN = 256, BK = 64, STAGES = 4;
  constexpr int SA_BYTES = BM * BK, SB_BYTES = BN * BK, TX_BYTES = SA_BYTES + SB_BYTES;
  constexpr int DATA_BYTES = STAGES * TX_BYTES; // 98304

  extern __shared__ uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;
  uint64_t* mb = reinterpret_cast<uint64_t*>(smem + DATA_BYTES);
  uint64_t* full_mbar = mb;
  uint64_t* empty_mbar = mb + STAGES;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id / 4, wn = warp_id % 4;
  const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;

  const int tiles_m = M / BM, tiles_n = N / BN, num_tiles = tiles_m * tiles_n;
  const int k_tiles = K_pad64 >> 6;
  const uint32_t k_tiles_u = static_cast<uint32_t>(k_tiles);
  const uint32_t total_work = static_cast<uint32_t>(num_tiles) * k_tiles_u;
  const uint32_t P = static_cast<uint32_t>(gridDim.x), cta_id = static_cast<uint32_t>(blockIdx.x);
  // P1-1: Quotient/remainder decomposition avoids (cta_id + 1) * total_work 32-bit overflow with CALL:0!
  const uint32_t qw = total_work / P;
  const uint32_t rw = total_work - qw * P;
  const uint32_t iter_begin = cta_id * qw + (cta_id * rw) / P;
  const uint32_t iter_end = (cta_id + 1u) * qw + ((cta_id + 1u) * rw) / P;
  if (iter_begin >= iter_end) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) { mbar_init(smem_ptr_u32(&full_mbar[s]), 1); mbar_init(smem_ptr_u32(&empty_mbar[s]), 256); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  const uint32_t sA_u32 = smem_ptr_u32(sA), sB_u32 = smem_ptr_u32(sB);

  const uint32_t a_off0 = swizzle64_fp8_off(wm * 64 + (mat & 1) * 8 + rim, (mat >> 1));
  const uint32_t b_off0 = static_cast<uint32_t>((wn >> 1) * 8192)
                        + swizzle64_fp8_off((wn & 1) * 64 + (mat >> 1) * 8 + rim, (mat & 1));

  int prod_idx = 0, cons_idx = 0;
  auto issue_tma = [&](int m0, int n0, int k64, int stage) {
    uint32_t mbar = smem_ptr_u32(&full_mbar[stage]);
    mbar_arrive_expect_tx(mbar, TX_BYTES);
    tma_load_2d(sA_u32 + stage * SA_BYTES, &tma_a, 0, k64 * M + m0, mbar);
    tma_load_2d(sB_u32 + stage * SB_BYTES + 0,    &tma_b, 0, k64 * N + n0,       mbar);
    tma_load_2d(sB_u32 + stage * SB_BYTES + 8192, &tma_b, 0, k64 * N + n0 + 128, mbar);
  };

  uint32_t iter = iter_begin;
  while (iter < iter_end) {
    const int tile_id = static_cast<int>(iter / k_tiles_u);
    const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
    const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const int seg_tiles = k_end - k_start;

    int tile_m, tile_n;
    swizzle_tile_mn(tile_id, tiles_m, tiles_n, 8, tile_m, tile_n);
    const int m0 = tile_m * BM, n0 = tile_n * BN;

    constexpr int PREFETCH = STAGES - 1;
    const int pre_n = (seg_tiles < PREFETCH) ? seg_tiles : PREFETCH;
    if (tid == 0) {
      for (int p = 0; p < pre_n; ++p) {
        int st = prod_idx % STAGES;
        if (prod_idx >= STAGES) mbar_wait(smem_ptr_u32(&empty_mbar[st]), ((prod_idx / STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start + p, st);
        prod_idx++;
      }
    }

    float acc[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_sf_row = m0 + wm * 64 + g + (ti & 1) * 8;
    const int b_sf_col = n0 + wn * 64 + g;

    for (int t = 0; t < seg_tiles; ++t) {
      int p = t + PREFETCH;
      if (tid == 0 && p < seg_tiles) {
        int st = prod_idx % STAGES;
        if (prod_idx >= STAGES) mbar_wait(smem_ptr_u32(&empty_mbar[st]), ((prod_idx / STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start + p, st);
        prod_idx++;
      }

      const int cs = cons_idx % STAGES;
      mbar_wait(smem_ptr_u32(&full_mbar[cs]), (cons_idx / STAGES) & 1);
      const uint32_t cur_sA = sA_u32 + cs * SA_BYTES;
      const uint32_t cur_sB = sB_u32 + cs * SB_BYTES;
      const int k64 = k_start + t;

      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const size_t k32 = static_cast<size_t>(k64 * 2 + ks);
        const uint8_t* asf = A_sf + k32 * M + a_sf_row;
        const uint32_t sfa = (uint32_t)asf[0] | ((uint32_t)asf[16] << 8) | ((uint32_t)asf[32] << 16) | ((uint32_t)asf[48] << 24);
        const uint8_t* bsf = B_sf + k32 * N + b_sf_col;
        const uint32_t sfb0 = (uint32_t)bsf[0] | ((uint32_t)bsf[8] << 8) | ((uint32_t)bsf[16] << 16) | ((uint32_t)bsf[24] << 24);
        const uint32_t sfb1 = (uint32_t)bsf[32] | ((uint32_t)bsf[40] << 8) | ((uint32_t)bsf[48] << 16) | ((uint32_t)bsf[56] << 24);

        const uint32_t a_base = cur_sA + (a_off0 ^ (ks ? 32u : 0u));
        const uint32_t b_base = cur_sB + (b_off0 ^ (ks ? 32u : 0u));
        uint32_t a_reg[4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], a_base + static_cast<uint32_t>(mi * 1024));

        uint32_t bc[4], bn[4];
        ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], b_base);
        auto do_nj = [&](auto nj_c) {
          constexpr int NJ = decltype(nj_c)::value;
          if constexpr (NJ + 1 < 4) ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], b_base + static_cast<uint32_t>((NJ + 1) * 1024));
          constexpr int NE = NJ * 2, NO = NJ * 2 + 1, BE = NE & 3, BO = NO & 3;
          const uint32_t sfb = (NJ < 2) ? sfb0 : sfb1;
          auto do_mi = [&](auto mi_c) {
            constexpr int MI = decltype(mi_c)::value;
            mma_mxfp8<MI, BE>(acc[MI][NE][0], acc[MI][NE][1], acc[MI][NE][2], acc[MI][NE][3],
                              a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[0], bc[1], sfa, sfb);
            mma_mxfp8<MI, BO>(acc[MI][NO][0], acc[MI][NO][1], acc[MI][NO][2], acc[MI][NO][3],
                              a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[2], bc[3], sfa, sfb);
          };
          do_mi(std::integral_constant<int, 0>{}); do_mi(std::integral_constant<int, 1>{});
          do_mi(std::integral_constant<int, 2>{}); do_mi(std::integral_constant<int, 3>{});
          if constexpr (NJ + 1 < 4) { bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3]; }
        };
        do_nj(std::integral_constant<int, 0>{}); do_nj(std::integral_constant<int, 1>{});
        do_nj(std::integral_constant<int, 2>{}); do_nj(std::integral_constant<int, 3>{});
      }

      fence_proxy_async_cta();
      mbar_arrive(smem_ptr_u32(&empty_mbar[cs]));
      cons_idx++;
    }

    const bool is_full_tile = (k_start == 0 && k_end == k_tiles);
    const bool is_reduce = (beta_one != 0) || !is_full_tile;
    const bool has_more = (seg_end_iter < iter_end);
    __syncthreads();
    for (int s = 0; s < 2; ++s) {
      if (wm == s) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            const int c_cta = wn * 64 + ni * 8 + ti * 2;
            uint8_t* box_ptr = smem + (c_cta >> 5) * 8192;
            const int lc = c_cta & 31;
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        const int gm = m0 + s * 64;
        #pragma unroll
        for (int bn = 0; bn < 8; ++bn) {
          if (is_reduce) tma_reduce_add_2d(&tma_c, n0 + bn * 32, gm, sA_u32 + bn * 8192);
          else tma_store_2d(&tma_c, n0 + bn * 32, gm, sA_u32 + bn * 8192);
        }
        tma_store_commit_wait();
      }
      if (s == 0 || has_more) __syncthreads();
    }
    iter = seg_end_iter;
  }
}

// =========================================================================
// Pure MXFP8 Engine:
//   1. wgrad_pure_mxfp8_128x256_dual_k64_s4   (1 CTA/SM, 4 stages, BK=64)
//   2. wgrad_pure_mxfp8_128x128_single_k64_s3 (2 CTAs/SM, 3 stages, BK=64)
//   3. wgrad_pure_mxfp8_128x128_dual_k64_s3   (2 CTAs/SM, 3 stages, BK=64)
//   4. quant_single_bf16_to_mxfp8             (single BF16 [K,D] -> MXFP8)
//   5. quant_single_f32_to_mxfp8              (single FP32 [K,D] -> MXFP8)
//   6. quant_quad_bf16_to_mxfp8               (dual-pair 4x BF16 -> MXFP8 in 1 launch)
// =========================================================================

namespace {

template <bool DUAL_PAIR>
__device__ __forceinline__ void wgrad_pure_mxfp8_128x256_dual_impl(
    const CUtensorMap* tma_a1, const CUtensorMap* tma_b1,
    const CUtensorMap* tma_a2, const CUtensorMap* tma_b2,
    const CUtensorMap* tma_c,
    const uint8_t* __restrict__ A1_sf, const uint8_t* __restrict__ B1_sf,
    const uint8_t* __restrict__ A2_sf, const uint8_t* __restrict__ B2_sf,
    int M, int N, int K1_pad64, int K2_pad64, int beta_one) {
  constexpr int BM = 128, BN = 256, BK = 64, STAGES = 4;
  constexpr int SA_BYTES = BM * BK, SB_BYTES = BN * BK, TX_BYTES = SA_BYTES + SB_BYTES;
  constexpr int DATA_BYTES = STAGES * TX_BYTES; // 98304

  extern __shared__ uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;
  uint64_t* mb = reinterpret_cast<uint64_t*>(smem + DATA_BYTES);
  uint64_t* full_mbar = mb;
  uint64_t* empty_mbar = mb + STAGES;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id / 4, wn = warp_id % 4;
  const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;

  const int tiles_m = M / BM, tiles_n = N / BN, num_tiles = tiles_m * tiles_n;
  const int k1_tiles = K1_pad64 >> 6;
  const int k2_tiles = DUAL_PAIR ? (K2_pad64 >> 6) : 0;
  const int k_tiles = k1_tiles + k2_tiles;
  const uint32_t k_tiles_u = static_cast<uint32_t>(k_tiles);
  const uint32_t total_work = static_cast<uint32_t>(num_tiles) * k_tiles_u;
  const uint32_t P = static_cast<uint32_t>(gridDim.x), cta_id = static_cast<uint32_t>(blockIdx.x);
  // P1-1: Quotient/remainder decomposition avoids (cta_id + 1) * total_work 32-bit overflow with CALL:0!
  const uint32_t qw = total_work / P;
  const uint32_t rw = total_work - qw * P;
  const uint32_t iter_begin = cta_id * qw + (cta_id * rw) / P;
  const uint32_t iter_end = (cta_id + 1u) * qw + ((cta_id + 1u) * rw) / P;
  if (iter_begin >= iter_end) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_ptr_u32(&full_mbar[s]), 1);
      mbar_init(smem_ptr_u32(&empty_mbar[s]), 256);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  const uint32_t sA_u32 = smem_ptr_u32(sA), sB_u32 = smem_ptr_u32(sB);

  const uint32_t a_off0 = swizzle64_fp8_off(wm * 64 + (mat & 1) * 8 + rim, (mat >> 1));
  const uint32_t b_off0 = static_cast<uint32_t>((wn >> 1) * 8192)
                        + swizzle64_fp8_off((wn & 1) * 64 + (mat >> 1) * 8 + rim, (mat & 1));

  int prod_idx = 0, cons_idx = 0;
  auto issue_tma = [&](int m0, int n0, int k_idx, int stage) {
    uint32_t mbar = smem_ptr_u32(&full_mbar[stage]);
    mbar_arrive_expect_tx(mbar, TX_BYTES);
    const CUtensorMap* ta = tma_a1;
    const CUtensorMap* tb = tma_b1;
    int lk64 = k_idx;
    if constexpr (DUAL_PAIR) {
      if (k_idx >= k1_tiles) {
        ta = tma_a2;
        tb = tma_b2;
        lk64 = k_idx - k1_tiles;
      }
    }
    tma_load_2d(sA_u32 + stage * SA_BYTES, ta, 0, lk64 * M + m0, mbar);
    tma_load_2d(sB_u32 + stage * SB_BYTES + 0,    tb, 0, lk64 * N + n0,       mbar);
    tma_load_2d(sB_u32 + stage * SB_BYTES + 8192, tb, 0, lk64 * N + n0 + 128, mbar);
  };

  uint32_t iter = iter_begin;
  while (iter < iter_end) {
    const int tile_id = static_cast<int>(iter / k_tiles_u);
    const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
    const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const int seg_tiles = k_end - k_start;

    int tile_m, tile_n;
    swizzle_tile_mn(tile_id, tiles_m, tiles_n, 4, tile_m, tile_n);
    const int m0 = tile_m * BM, n0 = tile_n * BN;

    constexpr int PREFETCH = 3;
    const int pre = (seg_tiles < PREFETCH) ? seg_tiles : PREFETCH;
    if (tid == 0) {
      for (int p = 0; p < pre; ++p) {
        int st = prod_idx % STAGES;
        if (prod_idx >= STAGES) mbar_wait(smem_ptr_u32(&empty_mbar[st]), ((prod_idx / STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start + p, st);
        prod_idx++;
      }
    }

    float acc[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_sf_row = m0 + wm * 64 + g + (ti & 1) * 8;
    const int b_sf_col = n0 + wn * 64 + g;

    for (int t = 0; t < seg_tiles; ++t) {
      int p = t + PREFETCH;
      if (tid == 0 && p < seg_tiles) {
        int st = prod_idx % STAGES;
        if (prod_idx >= STAGES) mbar_wait(smem_ptr_u32(&empty_mbar[st]), ((prod_idx / STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start + p, st);
        prod_idx++;
      }

      const int cs = cons_idx % STAGES;
      mbar_wait(smem_ptr_u32(&full_mbar[cs]), (cons_idx / STAGES) & 1);
      const uint32_t cur_sA = sA_u32 + cs * SA_BYTES;
      const uint32_t cur_sB = sB_u32 + cs * SB_BYTES;
      const int k_idx = k_start + t;
      const uint8_t* cur_Asf = A1_sf;
      const uint8_t* cur_Bsf = B1_sf;
      int lk64 = k_idx;
      if constexpr (DUAL_PAIR) {
        if (k_idx >= k1_tiles) {
          cur_Asf = A2_sf;
          cur_Bsf = B2_sf;
          lk64 = k_idx - k1_tiles;
        }
      }

      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const size_t k32 = static_cast<size_t>(lk64 * 2 + ks);
        const uint8_t* asf = cur_Asf + k32 * static_cast<size_t>(M) + a_sf_row;
        const uint32_t sfa = (uint32_t)asf[0] | ((uint32_t)asf[16] << 8) | ((uint32_t)asf[32] << 16) | ((uint32_t)asf[48] << 24);
        const uint8_t* bsf = cur_Bsf + k32 * static_cast<size_t>(N) + b_sf_col;
        const uint32_t sfb0 = (uint32_t)bsf[0] | ((uint32_t)bsf[8] << 8) | ((uint32_t)bsf[16] << 16) | ((uint32_t)bsf[24] << 24);
        const uint32_t sfb1 = (uint32_t)bsf[32] | ((uint32_t)bsf[40] << 8) | ((uint32_t)bsf[48] << 16) | ((uint32_t)bsf[56] << 24);

        const uint32_t a_base = cur_sA + (a_off0 ^ (ks ? 32u : 0u));
        const uint32_t b_base = cur_sB + (b_off0 ^ (ks ? 32u : 0u));
        uint32_t a_reg[4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], a_base + static_cast<uint32_t>(mi * 1024));

        uint32_t bc[4], bn[4];
        ldmatrix_x4(bc[0], bc[1], bc[2], bc[3], b_base);
        auto do_nj = [&](auto nj_c) {
          constexpr int NJ = decltype(nj_c)::value;
          if constexpr (NJ + 1 < 4) ldmatrix_x4(bn[0], bn[1], bn[2], bn[3], b_base + static_cast<uint32_t>((NJ + 1) * 1024));
          constexpr int NE = NJ * 2, NO = NJ * 2 + 1, BE = NE & 3, BO = NO & 3;
          const uint32_t sfb = (NJ < 2) ? sfb0 : sfb1;
          auto do_mi = [&](auto mi_c) {
            constexpr int MI = decltype(mi_c)::value;
            mma_mxfp8<MI, BE>(acc[MI][NE][0], acc[MI][NE][1], acc[MI][NE][2], acc[MI][NE][3],
                              a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[0], bc[1], sfa, sfb);
            mma_mxfp8<MI, BO>(acc[MI][NO][0], acc[MI][NO][1], acc[MI][NO][2], acc[MI][NO][3],
                              a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], bc[2], bc[3], sfa, sfb);
          };
          do_mi(std::integral_constant<int, 0>{}); do_mi(std::integral_constant<int, 1>{});
          do_mi(std::integral_constant<int, 2>{}); do_mi(std::integral_constant<int, 3>{});
          if constexpr (NJ + 1 < 4) { bc[0] = bn[0]; bc[1] = bn[1]; bc[2] = bn[2]; bc[3] = bn[3]; }
        };
        do_nj(std::integral_constant<int, 0>{}); do_nj(std::integral_constant<int, 1>{});
        do_nj(std::integral_constant<int, 2>{}); do_nj(std::integral_constant<int, 3>{});
      }

      fence_proxy_async_cta();
      mbar_arrive(smem_ptr_u32(&empty_mbar[cs]));
      cons_idx++;
    }

    const bool is_full_tile = (k_start == 0 && k_end == k_tiles);
    const bool is_reduce = (beta_one != 0) || !is_full_tile;
    const bool has_more = (seg_end_iter < iter_end);
    __syncthreads();
    for (int s = 0; s < 2; ++s) {
      if (wm == s) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            const int c_cta = wn * 64 + ni * 8 + ti * 2;
            uint8_t* box_ptr = smem + (c_cta >> 5) * 8192;
            const int lc = c_cta & 31;
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        const int gm = m0 + s * 64;
        #pragma unroll
        for (int bn = 0; bn < 8; ++bn) {
          if (is_reduce) tma_reduce_add_2d(tma_c, n0 + bn * 32, gm, sA_u32 + bn * 8192);
          else tma_store_2d(tma_c, n0 + bn * 32, gm, sA_u32 + bn * 8192);
        }
        tma_store_commit_wait();
      }
      if (s == 0 || has_more) __syncthreads();
    }
    iter = seg_end_iter;
  }
}

// 2-CTA/SM High-Occupancy Pure MXFP8 128x128 Kernel (STAGES=3, 49280 B SMEM, 64 acc regs/thread)
template <bool DUAL_PAIR>
__device__ __forceinline__ void wgrad_pure_mxfp8_128x128_impl(
    const CUtensorMap* tma_a1, const CUtensorMap* tma_b1,
    const CUtensorMap* tma_a2, const CUtensorMap* tma_b2,
    const CUtensorMap* tma_c,
    const uint8_t* __restrict__ A1_sf, const uint8_t* __restrict__ B1_sf,
    const uint8_t* __restrict__ A2_sf, const uint8_t* __restrict__ B2_sf,
    int M, int N, int K1_pad64, int K2_pad64, int beta_one) {
  constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
  constexpr int SA_BYTES = BM * BK, SB_BYTES = BN * BK, TX_BYTES = SA_BYTES + SB_BYTES; // 16384
  constexpr int DATA_BYTES = STAGES * TX_BYTES; // 49152

  extern __shared__ uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;
  uint64_t* mb = reinterpret_cast<uint64_t*>(smem + DATA_BYTES);
  uint64_t* full_mbar = mb;
  uint64_t* empty_mbar = mb + STAGES;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id >> 2, wn = warp_id & 3; // 2x4 warps -> WM=64, WN=32
  const int g = lane >> 2, ti = lane & 3, mat = lane >> 3, rim = lane & 7;

  const int tiles_m = M / BM, tiles_n = N / BN, num_tiles = tiles_m * tiles_n;
  const int k1_tiles = K1_pad64 >> 6;
  const int k2_tiles = DUAL_PAIR ? (K2_pad64 >> 6) : 0;
  const int k_tiles = k1_tiles + k2_tiles;
  const uint32_t k_tiles_u = static_cast<uint32_t>(k_tiles);
  const uint32_t total_work = static_cast<uint32_t>(num_tiles) * k_tiles_u;
  const uint32_t P = static_cast<uint32_t>(gridDim.x), cta_id = static_cast<uint32_t>(blockIdx.x);
  // P1-1: Quotient/remainder decomposition avoids (cta_id + 1) * total_work 32-bit overflow with CALL:0!
  const uint32_t qw = total_work / P;
  const uint32_t rw = total_work - qw * P;
  const uint32_t iter_begin = cta_id * qw + (cta_id * rw) / P;
  const uint32_t iter_end = (cta_id + 1u) * qw + ((cta_id + 1u) * rw) / P;
  if (iter_begin >= iter_end) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_ptr_u32(&full_mbar[s]), 1);
      mbar_init(smem_ptr_u32(&empty_mbar[s]), 256);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  const uint32_t sA_u32 = smem_ptr_u32(sA), sB_u32 = smem_ptr_u32(sB);

  uint32_t a_off[2][4];
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks)
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      a_off[ks][mi] = swizzle64_fp8_off(wm * 64 + mi * 16 + (mat & 1) * 8 + rim, ks * 2 + (mat >> 1));

  uint32_t b_off[2][2];
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks)
    #pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int n_cta = wn * 32 + nj * 16 + (mat >> 1) * 8 + rim;
      b_off[ks][nj] = swizzle64_fp8_off(n_cta, ks * 2 + (mat & 1));
    }

  int prod_idx = 0, cons_idx = 0;
  auto issue_tma = [&](int m0, int n0, int k_idx, int stage) {
    uint32_t mbar = smem_ptr_u32(&full_mbar[stage]);
    mbar_arrive_expect_tx(mbar, TX_BYTES);
    const CUtensorMap* ta = tma_a1;
    const CUtensorMap* tb = tma_b1;
    int lk64 = k_idx;
    if constexpr (DUAL_PAIR) {
      if (k_idx >= k1_tiles) {
        ta = tma_a2;
        tb = tma_b2;
        lk64 = k_idx - k1_tiles;
      }
    }
    tma_load_2d(sA_u32 + stage * SA_BYTES, ta, 0, lk64 * M + m0, mbar);
    tma_load_2d(sB_u32 + stage * SB_BYTES, tb, 0, lk64 * N + n0, mbar);
  };

  uint32_t iter = iter_begin;
  while (iter < iter_end) {
    const int tile_id = static_cast<int>(iter / k_tiles_u);
    const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * k_tiles_u;
    const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * k_tiles_u);
    const int seg_tiles = k_end - k_start;

    int tile_m, tile_n;
    swizzle_tile_mn(tile_id, tiles_m, tiles_n, 4, tile_m, tile_n);
    const int m0 = tile_m * BM, n0 = tile_n * BN;

    constexpr int PREFETCH = 2;
    const int pre = (seg_tiles < PREFETCH) ? seg_tiles : PREFETCH;
    if (tid == 0) {
      for (int p = 0; p < pre; ++p) {
        int st = prod_idx % STAGES;
        if (prod_idx >= STAGES) mbar_wait(smem_ptr_u32(&empty_mbar[st]), ((prod_idx / STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start + p, st);
        prod_idx++;
      }
    }

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_sf_row = m0 + wm * 64 + g + (ti & 1) * 8;
    const int b_sf_col = n0 + wn * 32 + g;

    for (int t = 0; t < seg_tiles; ++t) {
      int p = t + PREFETCH;
      if (tid == 0 && p < seg_tiles) {
        int st = prod_idx % STAGES;
        if (prod_idx >= STAGES) mbar_wait(smem_ptr_u32(&empty_mbar[st]), ((prod_idx / STAGES) - 1) & 1);
        issue_tma(m0, n0, k_start + p, st);
        prod_idx++;
      }

      const int cs = cons_idx % STAGES;
      mbar_wait(smem_ptr_u32(&full_mbar[cs]), (cons_idx / STAGES) & 1);
      const uint32_t cur_sA = sA_u32 + cs * SA_BYTES;
      const uint32_t cur_sB = sB_u32 + cs * SB_BYTES;
      const int k_idx = k_start + t;
      const uint8_t* cur_Asf = A1_sf;
      const uint8_t* cur_Bsf = B1_sf;
      int lk64 = k_idx;
      if constexpr (DUAL_PAIR) {
        if (k_idx >= k1_tiles) {
          cur_Asf = A2_sf;
          cur_Bsf = B2_sf;
          lk64 = k_idx - k1_tiles;
        }
      }

      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const size_t k32 = static_cast<size_t>(lk64 * 2 + ks);
        const uint8_t* asf = cur_Asf + k32 * static_cast<size_t>(M) + a_sf_row;
        const uint32_t sfa = (uint32_t)asf[0] | ((uint32_t)asf[16] << 8) | ((uint32_t)asf[32] << 16) | ((uint32_t)asf[48] << 24);
        const uint8_t* bsf = cur_Bsf + k32 * static_cast<size_t>(N) + b_sf_col;
        const uint32_t sfb = (uint32_t)bsf[0] | ((uint32_t)bsf[8] << 8) | ((uint32_t)bsf[16] << 16) | ((uint32_t)bsf[24] << 24);

        uint32_t a_reg[4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], cur_sA + a_off[ks][mi]);

        uint32_t b0[4], b1[4];
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], cur_sB + b_off[ks][0]);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], cur_sB + b_off[ks][1]);

        auto do_mi = [&](auto mi_c) {
          constexpr int MI = decltype(mi_c)::value;
          mma_mxfp8<MI, 0>(acc[MI][0][0], acc[MI][0][1], acc[MI][0][2], acc[MI][0][3],
                           a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], b0[0], b0[1], sfa, sfb);
          mma_mxfp8<MI, 1>(acc[MI][1][0], acc[MI][1][1], acc[MI][1][2], acc[MI][1][3],
                           a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], b0[2], b0[3], sfa, sfb);
          mma_mxfp8<MI, 2>(acc[MI][2][0], acc[MI][2][1], acc[MI][2][2], acc[MI][2][3],
                           a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], b1[0], b1[1], sfa, sfb);
          mma_mxfp8<MI, 3>(acc[MI][3][0], acc[MI][3][1], acc[MI][3][2], acc[MI][3][3],
                           a_reg[MI][0], a_reg[MI][1], a_reg[MI][2], a_reg[MI][3], b1[2], b1[3], sfa, sfb);
        };
        do_mi(std::integral_constant<int, 0>{}); do_mi(std::integral_constant<int, 1>{});
        do_mi(std::integral_constant<int, 2>{}); do_mi(std::integral_constant<int, 3>{});
      }

      fence_proxy_async_cta();
      mbar_arrive(smem_ptr_u32(&empty_mbar[cs]));
      cons_idx++;
    }

    const bool is_full_tile = (k_start == 0 && k_end == k_tiles);
    const bool is_reduce = (beta_one != 0) || !is_full_tile;
    const bool has_more = (seg_end_iter < iter_end);
    __syncthreads();
    for (int s = 0; s < 2; ++s) {
      if (wm == s) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int c_cta = wn * 32 + ni * 8 + ti * 2;
            uint8_t* box_ptr = smem + (c_cta >> 5) * 8192;
            const int lc = c_cta & 31;
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        const int gm = m0 + s * 64;
        #pragma unroll
        for (int bn = 0; bn < 4; ++bn) {
          if (is_reduce) tma_reduce_add_2d(tma_c, n0 + bn * 32, gm, sA_u32 + bn * 8192);
          else tma_store_2d(tma_c, n0 + bn * 32, gm, sA_u32 + bn * 8192);
        }
        tma_store_commit_wait();
      }
      if (s == 0 || has_more) __syncthreads();
    }
    iter = seg_end_iter;
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 1)
wgrad_pure_mxfp8_128x256_dual_k64_s4(
    const __grid_constant__ CUtensorMap tma_a1,
    const __grid_constant__ CUtensorMap tma_b1,
    const __grid_constant__ CUtensorMap tma_a2,
    const __grid_constant__ CUtensorMap tma_b2,
    const __grid_constant__ CUtensorMap tma_c,
    const uint8_t* __restrict__ A1_sf,
    const uint8_t* __restrict__ B1_sf,
    const uint8_t* __restrict__ A2_sf,
    const uint8_t* __restrict__ B2_sf,
    int M, int N, int K1_pad64, int K2_pad64, int beta_one) {
  wgrad_pure_mxfp8_128x256_dual_impl<true>(
      &tma_a1, &tma_b1, &tma_a2, &tma_b2, &tma_c,
      A1_sf, B1_sf, A2_sf, B2_sf, M, N, K1_pad64, K2_pad64, beta_one);
}

extern "C" __global__ void __launch_bounds__(256, 2)
wgrad_pure_mxfp8_128x128_single_k64_s3(
    const __grid_constant__ CUtensorMap tma_a1,
    const __grid_constant__ CUtensorMap tma_b1,
    const __grid_constant__ CUtensorMap tma_c,
    const uint8_t* __restrict__ A1_sf,
    const uint8_t* __restrict__ B1_sf,
    int M, int N, int K1_pad64, int beta_one) {
  wgrad_pure_mxfp8_128x128_impl<false>(
      &tma_a1, &tma_b1, nullptr, nullptr, &tma_c,
      A1_sf, B1_sf, nullptr, nullptr, M, N, K1_pad64, 0, beta_one);
}

extern "C" __global__ void __launch_bounds__(256, 2)
wgrad_pure_mxfp8_128x128_dual_k64_s3(
    const __grid_constant__ CUtensorMap tma_a1,
    const __grid_constant__ CUtensorMap tma_b1,
    const __grid_constant__ CUtensorMap tma_a2,
    const __grid_constant__ CUtensorMap tma_b2,
    const __grid_constant__ CUtensorMap tma_c,
    const uint8_t* __restrict__ A1_sf,
    const uint8_t* __restrict__ B1_sf,
    const uint8_t* __restrict__ A2_sf,
    const uint8_t* __restrict__ B2_sf,
    int M, int N, int K1_pad64, int K2_pad64, int beta_one) {
  wgrad_pure_mxfp8_128x128_impl<true>(
      &tma_a1, &tma_b1, &tma_a2, &tma_b2, &tma_c,
      A1_sf, B1_sf, A2_sf, B2_sf, M, N, K1_pad64, K2_pad64, beta_one);
}

extern "C" __global__ void __launch_bounds__(128, 4)
quant_single_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ X, int K, int K_pad64, int D,
    uint8_t* __restrict__ X_fp8, uint8_t* __restrict__ X_sf) {
  __shared__ uint16_t smem[64][64];
  const int tid = threadIdx.x;
  const int k_tiles = K_pad64 >> 6;
  const int d_tiles = D >> 6;
  const int total_tiles = k_tiles * d_tiles;
  const int ld_r0 = tid >> 3, ld_c = (tid & 7) << 3;
  const int k_half = tid >> 6, d_local = tid & 63;

  for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
    const int k64 = t / d_tiles;
    const int d0 = (t - k64 * d_tiles) << 6;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      int r = ld_r0 + s * 16;
      int gk = k64 * 64 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gk < K) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gk) * D + d0 + ld_c);
      }
      *reinterpret_cast<uint4*>(&smem[r][ld_c ^ ((r & 7) << 3)]) = v;
    }
    __syncthreads();

    const int kr0 = k_half * 32;
    uint32_t raw[16];
    uint32_t amax2 = 0;
    constexpr uint32_t ABS_MASK = 0x7fff7fffu;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int r0_ = kr0 + i * 2 + 0;
      int r1_ = kr0 + i * 2 + 1;
      uint32_t lo = smem[r0_][d_local ^ ((r0_ & 7) << 3)];
      uint32_t hi = smem[r1_][d_local ^ ((r1_ & 7) << 3)];
      uint32_t p = lo | (hi << 16);
      raw[i] = p;
      amax2 = max_u16x2(amax2, p & ABS_MASK);
    }
    uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
    uint32_t e = (amax + 0x1fu) >> 7;
    uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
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

    size_t out_row = static_cast<size_t>(k64) * D + d0 + d_local;
    uint8_t* out_p = X_fp8 + out_row * 64 + k_half * 32;
    *reinterpret_cast<uint4*>(out_p + 0) = q0;
    *reinterpret_cast<uint4*>(out_p + 16) = q1;
    X_sf[static_cast<size_t>(k64 * 2 + k_half) * D + d0 + d_local] = static_cast<uint8_t>(u);
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 4)
quant_single_f32_to_mxfp8(
    const float* __restrict__ X, int K, int K_pad64, int D,
    uint8_t* __restrict__ X_fp8, uint8_t* __restrict__ X_sf) {
  __shared__ float smem[64][64];
  const int tid = threadIdx.x;
  const int k_tiles = K_pad64 >> 6;
  const int d_tiles = D >> 6;
  const int total_tiles = k_tiles * d_tiles;
  const int ld_r0 = tid >> 4, ld_c = (tid & 15) << 2; // 16 threads/row x 4 floats = 64 floats, 8 rows/iter
  const int k_half = tid >> 6, d_local = tid & 63;

  for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
    const int k64 = t / d_tiles;
    const int d0 = (t - k64 * d_tiles) << 6;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      int r = ld_r0 + s * 8;
      int gk = k64 * 64 + r;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < K) {
        v = *reinterpret_cast<const float4*>(X + static_cast<size_t>(gk) * D + d0 + ld_c);
      }
      *reinterpret_cast<float4*>(&smem[r][ld_c]) = v;
    }
    __syncthreads();

    const int kr0 = k_half * 32;
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      float f = smem[kr0 + i][d_local];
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

    size_t out_row = static_cast<size_t>(k64) * D + d0 + d_local;
    uint8_t* out_p = X_fp8 + out_row * 64 + k_half * 32;
    *reinterpret_cast<uint4*>(out_p + 0) = q0;
    *reinterpret_cast<uint4*>(out_p + 16) = q1;
    X_sf[static_cast<size_t>(k64 * 2 + k_half) * D + d0 + d_local] = static_cast<uint8_t>(u);
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 4)
quant_quad_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ A1, const __nv_bfloat16* __restrict__ B1, int K1, int K1_pad64,
    const __nv_bfloat16* __restrict__ A2, const __nv_bfloat16* __restrict__ B2, int K2, int K2_pad64,
    int M, int N,
    uint8_t* __restrict__ A1_fp8, uint8_t* __restrict__ A1_sf,
    uint8_t* __restrict__ B1_fp8, uint8_t* __restrict__ B1_sf,
    uint8_t* __restrict__ A2_fp8, uint8_t* __restrict__ A2_sf,
    uint8_t* __restrict__ B2_fp8, uint8_t* __restrict__ B2_sf) {
  __shared__ uint16_t smem[64][64];
  const int tid = threadIdx.x;
  const int k1t = K1_pad64 >> 6, k2t = K2_pad64 >> 6;
  const int tm = M >> 6, tn = N >> 6;
  const int ta1 = k1t * tm, tb1 = k1t * tn, ta2 = k2t * tm, tb2 = k2t * tn;
  const int total_tiles = ta1 + tb1 + ta2 + tb2;
  const int ld_r0 = tid >> 3, ld_c = (tid & 7) << 3;
  const int k_half = tid >> 6, mn_local = tid & 63;

  for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
    const __nv_bfloat16* src;
    uint8_t* dst_fp8;
    uint8_t* dst_sf;
    int K_cur, MN, k64, mn0;
    if (t < ta1) {
      src = A1; dst_fp8 = A1_fp8; dst_sf = A1_sf; K_cur = K1; MN = M;
      k64 = t / tm; mn0 = (t - k64 * tm) << 6;
    } else if (t < ta1 + tb1) {
      int u = t - ta1;
      src = B1; dst_fp8 = B1_fp8; dst_sf = B1_sf; K_cur = K1; MN = N;
      k64 = u / tn; mn0 = (u - k64 * tn) << 6;
    } else if (t < ta1 + tb1 + ta2) {
      int u = t - ta1 - tb1;
      src = A2; dst_fp8 = A2_fp8; dst_sf = A2_sf; K_cur = K2; MN = M;
      k64 = u / tm; mn0 = (u - k64 * tm) << 6;
    } else {
      int u = t - ta1 - tb1 - ta2;
      src = B2; dst_fp8 = B2_fp8; dst_sf = B2_sf; K_cur = K2; MN = N;
      k64 = u / tn; mn0 = (u - k64 * tn) << 6;
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      int r = ld_r0 + s * 16;
      int gk = k64 * 64 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gk < K_cur) {
        v = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(gk) * MN + mn0 + ld_c);
      }
      *reinterpret_cast<uint4*>(&smem[r][ld_c ^ ((r & 7) << 3)]) = v;
    }
    __syncthreads();

    const int kr0 = k_half * 32;
    uint32_t raw[16];
    uint32_t amax2 = 0;
    constexpr uint32_t ABS_MASK = 0x7fff7fffu;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int r0_ = kr0 + i * 2 + 0;
      int r1_ = kr0 + i * 2 + 1;
      uint32_t lo = smem[r0_][mn_local ^ ((r0_ & 7) << 3)];
      uint32_t hi = smem[r1_][mn_local ^ ((r1_ & 7) << 3)];
      uint32_t p = lo | (hi << 16);
      raw[i] = p;
      amax2 = max_u16x2(amax2, p & ABS_MASK);
    }
    uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
    uint32_t e = (amax + 0x1fu) >> 7;
    uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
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

    size_t out_row = static_cast<size_t>(k64) * MN + mn0 + mn_local;
    uint8_t* out_p = dst_fp8 + out_row * 64 + k_half * 32;
    *reinterpret_cast<uint4*>(out_p + 0) = q0;
    *reinterpret_cast<uint4*>(out_p + 16) = q1;
    dst_sf[static_cast<size_t>(k64 * 2 + k_half) * MN + mn0 + mn_local] = static_cast<uint8_t>(u);
    __syncthreads();
  }
}

// =========================================================================
// Fused MXFP8-Emitting Norm & Cast Upstream Producers (0 extra quant!)
//   1. cast_dy_colsum_w256_mxfp8       (Edge-FFN, Rev-MLP, Geo-G B2-Fwd)
//   2. rms_fwd_w256_mxfp8              (Edge-FFN Fwd: f32 + bf16 + mxfp8)
//   3. rms_res_b1_proj_w256_mxfp8      (Edge-FFN B1: dx + alpha + dy_bf16 + dy_mxfp8 + proj)
//   4. rms_b2_proj_w256_mxfp8          (Edge-FFN B2-B1: u_xhat_bf16 + u_xhat_mxfp8 + dx + dgamma)
//   5. ln_fwd_w512_mxfp8               (Rev-MLP Fwd: y_f32 + y_mxfp8 + mean + rstd)
//   6. ln_b2_w512_mxfp8                (Rev-MLP B2-B1: d_packed + u_y_f32 + u_y_mxfp8 + dgamma)
// =========================================================================

namespace {

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
  uint32_t out;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_f4_bf16(const float4& v) {
  return make_uint2(pack_bf16x2_rn(v.x, v.y), pack_bf16x2_rn(v.z, v.w));
}

__device__ __forceinline__ float4 unpack_bf16_u2_f4(uint2 u) {
  return make_float4(
      __uint_as_float(u.x << 16),
      __uint_as_float(u.x & 0xffff0000u),
      __uint_as_float(u.y << 16),
      __uint_as_float(u.y & 0xffff0000u));
}

__device__ __forceinline__ float4 quant_f4_bf16_rn(const float4& v) {
  return unpack_bf16_u2_f4(pack_f4_bf16(v));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float rsqrt_exact(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  // 1 Newton-Raphson step -> full 24-bit IEEE precision, 0 SASS CALL!
  r = r * fmaf(-0.5f * x, r * r, 1.5f);
  return r;
}
__device__ __forceinline__ float rcp_exact(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  r = r * fmaf(-x, r, 2.0f);
  return r;
}

__device__ __forceinline__ float4 f4_add_p(const float4& a, const float4& b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 f4_sub_s_p(const float4& a, float s) {
  return make_float4(a.x - s, a.y - s, a.z - s, a.w - s);
}

__device__ __forceinline__ float4 f4_mul_p(const float4& a, const float4& b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 f4_scale_p(const float4& a, float s) {
  return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float f4_sum_p(const float4& a) {
  return (a.x + a.y) + (a.z + a.w);
}

__device__ __forceinline__ float f4_dot_p(const float4& a, const float4& b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 ld_cs_f4_p(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}
__device__ __forceinline__ uint2 ld_cs_u2_p(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}
__device__ __forceinline__ void st_cs_f4_p(float4* ptr, const float4& v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}
__device__ __forceinline__ void st_cs_u2_p(uint2* ptr, const uint2& v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}
__device__ __forceinline__ void st_cs_u4_p(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}


// Store 4 BF16s (uint2) at row r (0..31) and vec4 col c4 (0..D/4-1) into smem_bf16[32][D] with XOR-8 swizzle
// (col ^ ((r & 7) << 3)) so both uint2 row stores and 1-col vertical loads are 0-bank-conflict!
template <int D>
__device__ __forceinline__ void st_smem_bf16_swz(uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * D + swz_c4 * 4]) = val;
}

template <int D>
__device__ __forceinline__ void quant_emit_32x1_bf16_smem(
    const uint16_t* __restrict__ smem_bf16,
    int col, int k64, int k_half,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_sf) {
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int r0 = i * 2;
    int r1 = r0 + 1;
    uint32_t lo = smem_bf16[r0 * D + (col ^ ((r0 & 7) << 3))];
    uint32_t hi = smem_bf16[r1 * D + (col ^ ((r1 & 7) << 3))];
    uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = max_u16x2(amax2, p & ABS_MASK);
  }
  uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
  uint32_t e = (amax + 0x1fu) >> 7;
  uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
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

  const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(col);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  st_cs_u4_p(reinterpret_cast<uint4*>(out_p + 0), q0);
  st_cs_u4_p(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(col)] =
      static_cast<uint8_t>(u);
}

}  // namespace

// 1. cast_dy_colsum_w256_mxfp8: dy_f32 [rows, 256] -> (dy_fp8, dy_sf, db [256]) in ONE kernel!
//    Grid: (min(total_tiles, eff_sm*4), 1, 1), Block: (128, 1, 1) -> 64x64 tile per iteration!
extern "C" __global__ void __launch_bounds__(128, 4)
cast_dy_colsum_w256_mxfp8(
    const float* __restrict__ dy_f32,
    uint8_t* __restrict__ dy_fp8,
    uint8_t* __restrict__ dy_sf,
    float* __restrict__ db_out,
    int rows,
    int K_pad64) {
  __shared__ float smem[64][64];
  const int tid = threadIdx.x;
  const int k_tiles = K_pad64 >> 6;
  const int ld_r0 = tid >> 4, ld_c = (tid & 15) << 2;
  const int k_half = tid >> 6, col = tid & 63;

  // Persistent per-d64-block accumulator for db (gridDim.y = 4, blockIdx.y = d_blk in 0..3!)
  const int d_blk = blockIdx.y;
  const int d0 = d_blk << 6;
  float col_sum = 0.0f;

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      int r = ld_r0 + s * 8;
      int gk = k64 * 64 + r;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < rows) {
        v = *reinterpret_cast<const float4*>(dy_f32 + static_cast<size_t>(gk) * 256 + d0 + ld_c);
      }
      *reinterpret_cast<float4*>(&smem[r][ld_c]) = v;
    }
    __syncthreads();

    const int kr0 = k_half * 32;
    float vals[32];
    float amax = 0.0f;
    float s32 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      float f = smem[kr0 + i][col];
      vals[i] = f;
      s32 += f;
      amax = fmaxf(amax, fabsf(f));
    }
    col_sum += s32;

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

    size_t out_row = static_cast<size_t>(k64) * 256 + d0 + col;
    uint8_t* out_p = dy_fp8 + out_row * 64 + k_half * 32;
    *reinterpret_cast<uint4*>(out_p + 0) = q0;
    *reinterpret_cast<uint4*>(out_p + 16) = q1;
    dy_sf[static_cast<size_t>(k64 * 2 + k_half) * 256 + d0 + col] = static_cast<uint8_t>(u);
    __syncthreads();
  }

  // Reduce k_half=0 and k_half=1 into 1 atomicAdd per CTA per col!
  smem[k_half][col] = col_sum;
  __syncthreads();
  if (k_half == 0) {
    atomicAdd(&db_out[d0 + col], smem[0][col] + smem[1][col]);
  }
}

// 2. rms_fwd_w256_mxfp8: x [rows, 256], gamma [256] -> (out_f32, out_bf16, out_fp8, out_sf, rstd)
//    Grid: (K_pad64 / 64, 1, 1), Block: (128, 1, 1) -> 4 warps, 32 rows per k_half (16 KB SMEM -> 4+ CTAs/SM!)
extern "C" __global__ void __launch_bounds__(128, 5)
rms_fwd_w256_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ out_f32,
    uint2* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ rstd,
    float eps,
    int rows) {
  __shared__ uint16_t smem_bf16[32 * 256]; // 16 KB
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5; // 0..3
  const int k64 = blockIdx.x;
  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      uint2 b0 = make_uint2(0u, 0u);
      uint2 b1 = make_uint2(0u, 0u);
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * 64;
        const float4 x0 = x[base + lane];
        const float4 x1 = x[base + 32 + lane];
        float sq = f4_dot_p(x0, x0) + f4_dot_p(x1, x1);
        sq = warp_sum_f32(sq);
        const float inv = rsqrt_exact(sq * (1.0f / 256.0f) + eps);
        if (lane == 0) rstd[row] = inv;
        const float4 y0 = make_float4(x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
        const float4 y1 = make_float4(x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);
        out_f32[base + lane] = y0;
        out_f32[base + 32 + lane] = y1;
        b0 = pack_f4_bf16(y0);
        b1 = pack_f4_bf16(y1);
        st_cs_u2_p(out_bf16 + base + lane, b0);
        st_cs_u2_p(out_bf16 + base + 32 + lane, b1);
      }
      st_smem_bf16_swz<256>(smem_bf16, r_local, lane, b0);
      st_smem_bf16_swz<256>(smem_bf16, r_local, 32 + lane, b1);
    }
    __syncthreads();
    quant_emit_32x1_bf16_smem<256>(smem_bf16, tid,       k64, k_half, out_fp8, out_sf);
    quant_emit_32x1_bf16_smem<256>(smem_bf16, tid + 128, k64, k_half, out_fp8, out_sf);
    if (k_half == 0) __syncthreads();
  }
}

// 3. rms_res_b1_proj_w256_mxfp8: Edge-FFN RMSNorm B1 -> (dx, alpha, dy_bf16, dy_fp8, dy_sf, proj_bf16)
extern "C" __global__ void __launch_bounds__(128, 5)
rms_res_b1_proj_w256_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint8_t* __restrict__ dy_fp8,
    uint8_t* __restrict__ dy_sf,
    uint2* __restrict__ proj_saved_bf16,
    int save_xbar,
    int rows) {
  __shared__ uint16_t smem_bf16[32 * 256]; // 16 KB
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;
  const float4 gam0 = gamma[lane];
  const float4 gam1 = gamma[32 + lane];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      uint2 db0 = make_uint2(0u, 0u);
      uint2 db1 = make_uint2(0u, 0u);
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * 64;
        const float a = rstd[row];
        const float4 y0 = f4_scale_p(x[base + lane], a);
        const float4 y1 = f4_scale_p(x[base + 32 + lane], a);
        const float4 dh0 = ld_cs_f4_p(dx_hat_f32 + base + lane);
        const float4 dh1 = ld_cs_f4_p(dx_hat_f32 + base + 32 + lane);
        const float4 g0 = f4_mul_p(dh0, gam0);
        const float4 g1 = f4_mul_p(dh1, gam1);
        const float alpha = warp_sum_f32(f4_dot_p(y0, g0) + f4_dot_p(y1, g1)) * (1.0f / 256.0f);
        if (lane == 0) alpha_f32[row] = alpha;
        const float4 G0 = make_float4(g0.x - alpha * y0.x, g0.y - alpha * y0.y, g0.z - alpha * y0.z, g0.w - alpha * y0.w);
        const float4 G1 = make_float4(g1.x - alpha * y1.x, g1.y - alpha * y1.y, g1.z - alpha * y1.z, g1.w - alpha * y1.w);
        const float4 xbar0 = f4_scale_p(G0, a);
        const float4 xbar1 = f4_scale_p(G1, a);
        (void)save_xbar;
        // P0-4: Save unscaled pre-gamma dx_hat_bf16 so B2 computes d_gamma directly without dividing by gamma!
        st_cs_u2_p(proj_saved_bf16 + base + lane, pack_f4_bf16(dh0));
        st_cs_u2_p(proj_saved_bf16 + base + 32 + lane, pack_f4_bf16(dh1));
        const float4 dy0 = dy_f32[base + lane];
        const float4 dy1 = dy_f32[base + 32 + lane];
        dx_f32[base + lane] = f4_add_p(dy0, xbar0);
        dx_f32[base + 32 + lane] = f4_add_p(dy1, xbar1);
        db0 = pack_f4_bf16(dy0);
        db1 = pack_f4_bf16(dy1);
        st_cs_u2_p(dy_bf16 + base + lane, db0);
        st_cs_u2_p(dy_bf16 + base + 32 + lane, db1);
      }
      st_smem_bf16_swz<256>(smem_bf16, r_local, lane, db0);
      st_smem_bf16_swz<256>(smem_bf16, r_local, 32 + lane, db1);
    }
    __syncthreads();
    quant_emit_32x1_bf16_smem<256>(smem_bf16, tid,       k64, k_half, dy_fp8, dy_sf);
    quant_emit_32x1_bf16_smem<256>(smem_bf16, tid + 128, k64, k_half, dy_fp8, dy_sf);
    if (k_half == 0) __syncthreads();
  }
}

// 4. rms_b2_proj_w256_mxfp8: Edge-FFN RMSNorm B2 -> (u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, d_gamma)
//    Persistent over k64 tiles so d_gamma is reduced in registers and atomicAdded ONCE per CTA!
extern "C" __global__ void __launch_bounds__(128, 5)
rms_b2_proj_w256_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ alpha_arr,
    const uint2* __restrict__ proj_saved_bf16,
    const float4* __restrict__ u_x,
    uint2* __restrict__ u_xhat_bf16,
    uint8_t* __restrict__ u_xhat_fp8,
    uint8_t* __restrict__ u_xhat_sf,
    float4* __restrict__ d_x_rms2,
    float* __restrict__ d_gamma_out,
    float eps,
    int saved_is_xbar,
    int quantize_u_bf16,
    int rows,
    int k_tiles) {
  __shared__ uint16_t smem_bf16[32 * 256]; // 16 KB (reused at end for s_dg[4][64] float4 = 4 KB!)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        uint2 ub0 = make_uint2(0u, 0u);
        uint2 ub1 = make_uint2(0u, 0u);
        if (row < rows) {
          const int64_t idx0 = static_cast<int64_t>(row) * 64 + lane;
          const float a = rstd[row];
          const float4 y0 = f4_scale_p(x[idx0], a);
          const float4 y1 = f4_scale_p(x[idx0 + 32], a);
          const float4 u0 = u_x[idx0];
          const float4 u1 = u_x[idx0 + 32];
          const float beta = warp_sum_f32(f4_dot_p(y0, u0) + f4_dot_p(y1, u1)) * (1.0f / 256.0f);
          float4 U0 = make_float4(u0.x - beta * y0.x, u0.y - beta * y0.y, u0.z - beta * y0.z, u0.w - beta * y0.w);
          float4 U1 = make_float4(u1.x - beta * y1.x, u1.y - beta * y1.y, u1.z - beta * y1.z, u1.w - beta * y1.w);
          if (quantize_u_bf16) {
            U0 = quant_f4_bf16_rn(U0);
            U1 = quant_f4_bf16_rn(U1);
          }
          (void)saved_is_xbar;
          const float4 gam0 = gamma[lane];
          const float4 gam1 = gamma[32 + lane];
          {
            const float4 uxhat0 = make_float4(a * gam0.x * U0.x, a * gam0.y * U0.y, a * gam0.z * U0.z, a * gam0.w * U0.w);
            ub0 = pack_f4_bf16(uxhat0);
            u_xhat_bf16[idx0] = ub0;
          }
          {
            const float4 uxhat1 = make_float4(a * gam1.x * U1.x, a * gam1.y * U1.y, a * gam1.z * U1.z, a * gam1.w * U1.w);
            ub1 = pack_f4_bf16(uxhat1);
            u_xhat_bf16[idx0 + 32] = ub1;
          }
          const float4 dh0 = unpack_bf16_u2_f4(ld_cs_u2_p(proj_saved_bf16 + idx0));
          const float4 dh1 = unpack_bf16_u2_f4(ld_cs_u2_p(proj_saved_bf16 + idx0 + 32));
          const float alpha = alpha_arr[row];
          // P0-4: Direct d_gamma = sum(dh * (a * U)) without dividing by gamma (exact at gamma == 0!)
          dg0.x = fmaf(dh0.x, a * U0.x, dg0.x);
          dg0.y = fmaf(dh0.y, a * U0.y, dg0.y);
          dg0.z = fmaf(dh0.z, a * U0.z, dg0.z);
          dg0.w = fmaf(dh0.w, a * U0.w, dg0.w);
          dg1.x = fmaf(dh1.x, a * U1.x, dg1.x);
          dg1.y = fmaf(dh1.y, a * U1.y, dg1.y);
          dg1.z = fmaf(dh1.z, a * U1.z, dg1.z);
          dg1.w = fmaf(dh1.w, a * U1.w, dg1.w);
          const float4 G0 = make_float4(
              fmaf(dh0.x, gam0.x, -alpha * y0.x), fmaf(dh0.y, gam0.y, -alpha * y0.y),
              fmaf(dh0.z, gam0.z, -alpha * y0.z), fmaf(dh0.w, gam0.w, -alpha * y0.w));
          const float4 G1 = make_float4(
              fmaf(dh1.x, gam1.x, -alpha * y1.x), fmaf(dh1.y, gam1.y, -alpha * y1.y),
              fmaf(dh1.z, gam1.z, -alpha * y1.z), fmaf(dh1.w, gam1.w, -alpha * y1.w));
          const float dot_GU = warp_sum_f32(f4_dot_p(G0, U0) + f4_dot_p(G1, U1));
          const float a2 = a * a;
          const float mean_GU = dot_GU * (1.0f / 256.0f);
          const float c = mean_GU + (eps * a2) * alpha * beta;
          const float sG = -a2 * beta;
          const float sU = -a2 * alpha;
          const float sy = -a2 * c;
          st_cs_f4_p(d_x_rms2 + idx0, make_float4(
              fmaf(sG, G0.x, fmaf(sU, U0.x, sy * y0.x)),
              fmaf(sG, G0.y, fmaf(sU, U0.y, sy * y0.y)),
              fmaf(sG, G0.z, fmaf(sU, U0.z, sy * y0.z)),
              fmaf(sG, G0.w, fmaf(sU, U0.w, sy * y0.w))));
          st_cs_f4_p(d_x_rms2 + idx0 + 32, make_float4(
              fmaf(sG, G1.x, fmaf(sU, U1.x, sy * y1.x)),
              fmaf(sG, G1.y, fmaf(sU, U1.y, sy * y1.y)),
              fmaf(sG, G1.z, fmaf(sU, U1.z, sy * y1.z)),
              fmaf(sG, G1.w, fmaf(sU, U1.w, sy * y1.w))));
        }
        st_smem_bf16_swz<256>(smem_bf16, r_local, lane, ub0);
        st_smem_bf16_swz<256>(smem_bf16, r_local, 32 + lane, ub1);
      }
      __syncthreads();
      quant_emit_32x1_bf16_smem<256>(smem_bf16, tid,       k64, k_half, u_xhat_fp8, u_xhat_sf);
      quant_emit_32x1_bf16_smem<256>(smem_bf16, tid + 128, k64, k_half, u_xhat_fp8, u_xhat_sf);
      __syncthreads();
    }
  }

  // Reduce dg across 4 warps in SMEM and atomicAdd ONCE per CTA (no division by gamma!)
  float4* s_dg = reinterpret_cast<float4*>(smem_bf16);
  s_dg[wid * 64 + lane] = dg0;
  s_dg[wid * 64 + 32 + lane] = dg1;
  __syncthreads();
  if (wid == 0) {
    float4 s0 = f4_add_p(f4_add_p(s_dg[0 * 64 + lane], s_dg[1 * 64 + lane]),
                         f4_add_p(s_dg[2 * 64 + lane], s_dg[3 * 64 + lane]));
    float4 s1 = f4_add_p(f4_add_p(s_dg[0 * 64 + 32 + lane], s_dg[1 * 64 + 32 + lane]),
                         f4_add_p(s_dg[2 * 64 + 32 + lane], s_dg[3 * 64 + 32 + lane]));
    atomicAdd(&d_gamma_out[lane * 4 + 0], s0.x);
    atomicAdd(&d_gamma_out[lane * 4 + 1], s0.y);
    atomicAdd(&d_gamma_out[lane * 4 + 2], s0.z);
    atomicAdd(&d_gamma_out[lane * 4 + 3], s0.w);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 0], s1.x);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 1], s1.y);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 2], s1.z);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 3], s1.w);
  }
}

// 5. ln_fwd_w512_mxfp8: Rev-MLP LayerNorm(512) Fwd -> (y_f32, y_fp8, y_sf, mean, rstd) (REPLACES y_bf16!)
//    Grid: (K_pad64 / 64, 1, 1), Block: (64, 4, 1) = 256 threads, 32 KB SMEM -> 3 CTAs/SM!
extern "C" __global__ void __launch_bounds__(256, 2)
ln_fwd_w512_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ y_f32,
    uint8_t* __restrict__ y_fp8,
    uint8_t* __restrict__ y_sf,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ uint16_t smem_bf16[32 * 512]; // 32 KB
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];

  const int tx = threadIdx.x; // 0..63
  const int ty = threadIdx.y; // 0..3
  const int tid = ty * 64 + tx;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int k64 = blockIdx.x;
  constexpr float kInvWidth = 1.0f / 512.0f;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  const float4 b0 = beta[tx];
  const float4 b1 = beta[64 + tx];

  #pragma unroll
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + ty;
      const int row = k64 * 64 + k_half * 32 + r_local;
      float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float sum = 0.0f;
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * 128;
        x0 = x[base + tx];
        x1 = x[base + 64 + tx];
        sum = f4_sum_p(x0) + f4_sum_p(x1);
      }
      sum = warp_sum_f32(sum);
      if (lane == 0) s_sum[ty][wid] = sum;
      __syncthreads();

      float mu = 0.0f, var_part = 0.0f;
      float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row < rows) {
        mu = (s_sum[ty][0] + s_sum[ty][1]) * kInvWidth;
        c0 = f4_sub_s_p(x0, mu);
        c1 = f4_sub_s_p(x1, mu);
        var_part = f4_dot_p(c0, c0) + f4_dot_p(c1, c1);
      }
      var_part = warp_sum_f32(var_part);
      if (lane == 0) s_var[ty][wid] = var_part;
      __syncthreads();

      uint2 qb0 = make_uint2(0u, 0u);
      uint2 qb1 = make_uint2(0u, 0u);
      if (row < rows) {
        const float var = (s_var[ty][0] + s_var[ty][1]) * kInvWidth;
        const float inv = rsqrt_exact(var + eps);
        if (tx == 0) {
          mean_out[row] = mu;
          rstd_out[row] = inv;
        }
        const float4 y0 = make_float4(
            fmaf(c0.x * inv, g0.x, b0.x), fmaf(c0.y * inv, g0.y, b0.y),
            fmaf(c0.z * inv, g0.z, b0.z), fmaf(c0.w * inv, g0.w, b0.w));
        const float4 y1 = make_float4(
            fmaf(c1.x * inv, g1.x, b1.x), fmaf(c1.y * inv, g1.y, b1.y),
            fmaf(c1.z * inv, g1.z, b1.z), fmaf(c1.w * inv, g1.w, b1.w));
        const int64_t base = static_cast<int64_t>(row) * 128;
        y_f32[base + tx] = y0;
        y_f32[base + 64 + tx] = y1;
        qb0 = pack_f4_bf16(y0);
        qb1 = pack_f4_bf16(y1);
      }
      st_smem_bf16_swz<512>(smem_bf16, r_local, tx, qb0);
      st_smem_bf16_swz<512>(smem_bf16, r_local, 64 + tx, qb1);
    }
    __syncthreads();
    quant_emit_32x1_bf16_smem<512>(smem_bf16, tid,       k64, k_half, y_fp8, y_sf);
    quant_emit_32x1_bf16_smem<512>(smem_bf16, tid + 256, k64, k_half, y_fp8, y_sf);
    if (k_half == 0) __syncthreads();
  }
}

// 6. ln_b2_w512_mxfp8: Rev-MLP LayerNorm(512) B2 -> (d_packed_b1, u_y_f32, u_y_fp8, u_y_sf, d_gamma) (REPLACES u_y_bf16!)
//    Persistent over k64 tiles so d_gamma is atomicAdded ONCE per CTA!
extern "C" __global__ void __launch_bounds__(256, 2)
ln_b2_w512_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float4* __restrict__ u_in,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ d_packed_b1,
    float4* __restrict__ u_y_f32,
    uint8_t* __restrict__ u_y_fp8,
    uint8_t* __restrict__ u_y_sf,
    float* __restrict__ d_gamma_out,
    int rows,
    int k_tiles) {
  __shared__ uint16_t smem_bf16[32 * 512]; // 32 KB (reused at end for s_dw[4][128] float4 = 8 KB!)
  __shared__ float s_red[4][2][5];

  const int tx = threadIdx.x; // 0..63
  const int ty = threadIdx.y; // 0..3
  const int tid = ty * 64 + tx;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  constexpr float kInvWidth = 1.0f / 512.0f;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + ty;
        const int row = k64 * 64 + k_half * 32 + r_local;
        float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float inv = 0.0f;
        float sw = 0.0f, scw = 0.0f, su = 0.0f, scu = 0.0f, suw = 0.0f;
        if (row < rows) {
          const int64_t base = static_cast<int64_t>(row) * 128;
          const float mu = mean[row];
          inv = rstd[row];
          c0 = f4_sub_s_p(x[base + tx], mu);
          c1 = f4_sub_s_p(x[base + 64 + tx], mu);
          dy0 = grad_y[base + tx];
          dy1 = grad_y[base + 64 + tx];
          u0 = u_in[base + tx];
          u1 = u_in[base + 64 + tx];
          const float4 w0 = f4_mul_p(dy0, g0);
          const float4 w1 = f4_mul_p(dy1, g1);
          sw = f4_sum_p(w0) + f4_sum_p(w1);
          scw = f4_dot_p(c0, w0) + f4_dot_p(c1, w1);
          su = f4_sum_p(u0) + f4_sum_p(u1);
          scu = f4_dot_p(c0, u0) + f4_dot_p(c1, u1);
          suw = f4_dot_p(u0, w0) + f4_dot_p(u1, w1);
        }
        sw = warp_sum_f32(sw); scw = warp_sum_f32(scw);
        su = warp_sum_f32(su); scu = warp_sum_f32(scu); suw = warp_sum_f32(suw);
        if (lane == 0) {
          s_red[ty][wid][0] = sw;  s_red[ty][wid][1] = scw;
          s_red[ty][wid][2] = su;  s_red[ty][wid][3] = scu;
          s_red[ty][wid][4] = suw;
        }
        __syncthreads();

        uint2 ub0 = make_uint2(0u, 0u);
        uint2 ub1 = make_uint2(0u, 0u);
        if (row < rows) {
          const float r_sw  = s_red[ty][0][0] + s_red[ty][1][0];
          const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
          const float r_su  = s_red[ty][0][2] + s_red[ty][1][2];
          const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
          const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];
          const float r2 = inv * inv;
          const float r3 = r2 * inv;
          const float r3_invW = r3 * kInvWidth;
          const float corr = (r_su * r_sw * kInvWidth - r_suw) + (3.0f * kInvWidth) * r2 * r_scw * r_scu;
          const float k_x = r3_invW * corr;
          const float k_w = r3_invW * r_scu;
          const float k_u = r3_invW * r_scw;
          const float mean_w = r_sw * kInvWidth;
          const float mean_u = r_su * kInvWidth;
          const float r_invW = inv * kInvWidth;
          const float r2_scu = r2 * r_scu;
          const int64_t base = static_cast<int64_t>(row) * 128;
          {
            const float4 w0 = f4_mul_p(dy0, g0);
            d_packed_b1[base + tx] = make_float4(
                fmaf(c0.x, k_x, fmaf(k_w, mean_w - w0.x, k_u * (mean_u - u0.x))),
                fmaf(c0.y, k_x, fmaf(k_w, mean_w - w0.y, k_u * (mean_u - u0.y))),
                fmaf(c0.z, k_x, fmaf(k_w, mean_w - w0.z, k_u * (mean_u - u0.z))),
                fmaf(c0.w, k_x, fmaf(k_w, mean_w - w0.w, k_u * (mean_u - u0.w))));
            const float4 p0 = make_float4(
                r_invW * (fmaf(u0.x, 512.0f, -r_su) - c0.x * r2_scu),
                r_invW * (fmaf(u0.y, 512.0f, -r_su) - c0.y * r2_scu),
                r_invW * (fmaf(u0.z, 512.0f, -r_su) - c0.z * r2_scu),
                r_invW * (fmaf(u0.w, 512.0f, -r_su) - c0.w * r2_scu));
            const float4 uy0 = f4_mul_p(g0, p0);
            u_y_f32[base + tx] = uy0;
            ub0 = pack_f4_bf16(uy0);
            dw0.x = fmaf(dy0.x, p0.x, dw0.x); dw0.y = fmaf(dy0.y, p0.y, dw0.y);
            dw0.z = fmaf(dy0.z, p0.z, dw0.z); dw0.w = fmaf(dy0.w, p0.w, dw0.w);
          }
          {
            const float4 w1 = f4_mul_p(dy1, g1);
            d_packed_b1[base + 64 + tx] = make_float4(
                fmaf(c1.x, k_x, fmaf(k_w, mean_w - w1.x, k_u * (mean_u - u1.x))),
                fmaf(c1.y, k_x, fmaf(k_w, mean_w - w1.y, k_u * (mean_u - u1.y))),
                fmaf(c1.z, k_x, fmaf(k_w, mean_w - w1.z, k_u * (mean_u - u1.z))),
                fmaf(c1.w, k_x, fmaf(k_w, mean_w - w1.w, k_u * (mean_u - u1.w))));
            const float4 p1 = make_float4(
                r_invW * (fmaf(u1.x, 512.0f, -r_su) - c1.x * r2_scu),
                r_invW * (fmaf(u1.y, 512.0f, -r_su) - c1.y * r2_scu),
                r_invW * (fmaf(u1.z, 512.0f, -r_su) - c1.z * r2_scu),
                r_invW * (fmaf(u1.w, 512.0f, -r_su) - c1.w * r2_scu));
            const float4 uy1 = f4_mul_p(g1, p1);
            u_y_f32[base + 64 + tx] = uy1;
            ub1 = pack_f4_bf16(uy1);
            dw1.x = fmaf(dy1.x, p1.x, dw1.x); dw1.y = fmaf(dy1.y, p1.y, dw1.y);
            dw1.z = fmaf(dy1.z, p1.z, dw1.z); dw1.w = fmaf(dy1.w, p1.w, dw1.w);
          }
        }
        st_smem_bf16_swz<512>(smem_bf16, r_local, tx, ub0);
        st_smem_bf16_swz<512>(smem_bf16, r_local, 64 + tx, ub1);
        __syncthreads();  // P0-5: guard s_red[ty][wid] before next rr overwrites it!
      }
      quant_emit_32x1_bf16_smem<512>(smem_bf16, tid,       k64, k_half, u_y_fp8, u_y_sf);
      quant_emit_32x1_bf16_smem<512>(smem_bf16, tid + 256, k64, k_half, u_y_fp8, u_y_sf);
      __syncthreads();
    }
  }

  float4* s_dw = reinterpret_cast<float4*>(smem_bf16);
  s_dw[ty * 128 + tx] = dw0;
  s_dw[ty * 128 + 64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    float4 s0 = f4_add_p(f4_add_p(s_dw[0 * 128 + tx], s_dw[1 * 128 + tx]),
                         f4_add_p(s_dw[2 * 128 + tx], s_dw[3 * 128 + tx]));
    float4 s1 = f4_add_p(f4_add_p(s_dw[0 * 128 + 64 + tx], s_dw[1 * 128 + 64 + tx]),
                         f4_add_p(s_dw[2 * 128 + 64 + tx], s_dw[3 * 128 + 64 + tx]));
    atomicAdd(&d_gamma_out[tx * 4 + 0], s0.x);
    atomicAdd(&d_gamma_out[tx * 4 + 1], s0.y);
    atomicAdd(&d_gamma_out[tx * 4 + 2], s0.z);
    atomicAdd(&d_gamma_out[tx * 4 + 3], s0.w);
    atomicAdd(&d_gamma_out[(64 + tx) * 4 + 0], s1.x);
    atomicAdd(&d_gamma_out[(64 + tx) * 4 + 1], s1.y);
    atomicAdd(&d_gamma_out[(64 + tx) * 4 + 2], s1.z);
    atomicAdd(&d_gamma_out[(64 + tx) * 4 + 3], s1.w);
  }
}

// 7. rms_split_fwd_w256_mxfp8: Attention Fwd join(nodes_256, edges) -> (x_norm_f32, x_norm_fp8, x_norm_sf, inv_rms)
//    REPLACES x_norm_bf16 -> 2x less write traffic + 2x less VRAM!
extern "C" __global__ void __launch_bounds__(128, 5)
rms_split_fwd_w256_mxfp8(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ gamma4,
    float4* __restrict__ out_f32,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ inv_rms,
    float eps,
    int n_nodes,
    int total_rows) {
  __shared__ uint16_t smem_bf16[32 * 256]; // 16 KB
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;
  const float4 g0 = gamma4[lane];
  const float4 g1 = gamma4[32 + lane];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      uint2 b0 = make_uint2(0u, 0u);
      uint2 b1 = make_uint2(0u, 0u);
      if (row < total_rows) {
        const bool is_node = (row < n_nodes);
        const float4* src_ptr = is_node ? nodes4 : edges4;
        const int64_t sub_base = static_cast<int64_t>(is_node ? row : (row - n_nodes)) * 64;
        const float4 x0 = src_ptr[sub_base + lane];
        const float4 x1 = src_ptr[sub_base + 32 + lane];
        float sq = warp_sum_f32(f4_dot_p(x0, x0) + f4_dot_p(x1, x1));
        const float inv = rsqrt_exact(sq * (1.0f / 256.0f) + eps);
        if (lane == 0) inv_rms[row] = inv;
        const float4 y0 = make_float4(x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
        const float4 y1 = make_float4(x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);
        const int64_t g_base = static_cast<int64_t>(row) * 64;
        out_f32[g_base + lane] = y0;
        out_f32[g_base + 32 + lane] = y1;
        b0 = pack_f4_bf16(y0);
        b1 = pack_f4_bf16(y1);
      }
      st_smem_bf16_swz<256>(smem_bf16, r_local, lane, b0);
      st_smem_bf16_swz<256>(smem_bf16, r_local, 32 + lane, b1);
    }
    __syncthreads();
    quant_emit_32x1_bf16_smem<256>(smem_bf16, tid,       k64, k_half, out_fp8, out_sf);
    quant_emit_32x1_bf16_smem<256>(smem_bf16, tid + 128, k64, k_half, out_fp8, out_sf);
    if (k_half == 0) __syncthreads();
  }
}

// 8a. rms_split_b1_proj_w256_mxfp8: Attention Split-RMSNorm B1 -> (d_nodes_f32, d_nodes_bf16, d_edges_f32, dx_norm_bf16, alpha)
//     Saves unscaled pre-gamma dx_norm_bf16 ([total_rows, 256]) so B2 computes d_gamma exactly at gamma == 0!
extern "C" __global__ void __launch_bounds__(128, 6)
rms_split_b1_proj_w256_mxfp8(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ gamma4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    uint2* __restrict__ dx_norm_bf16_4,
    float* __restrict__ alpha_f32,
    int n_nodes,
    int total_rows) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + wid;
  if (row >= total_rows) return;

  const bool is_node = (row < n_nodes);
  const int64_t g_base = static_cast<int64_t>(row) * 64;
  const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * 64;

  const float a = inv_rms[row];
  const float4* x_ptr = is_node ? nodes4 : edges4;
  const float4 y0 = f4_scale_p(x_ptr[sub_base + lane], a);
  const float4 y1 = f4_scale_p(x_ptr[sub_base + 32 + lane], a);
  const float4 dh0 = ld_cs_f4_p(grad4 + g_base + lane);
  const float4 dh1 = ld_cs_f4_p(grad4 + g_base + 32 + lane);
  st_cs_u2_p(dx_norm_bf16_4 + g_base + lane, pack_f4_bf16(dh0));
  st_cs_u2_p(dx_norm_bf16_4 + g_base + 32 + lane, pack_f4_bf16(dh1));

  const float4 gam0 = gamma4[lane];
  const float4 gam1 = gamma4[32 + lane];
  const float4 g0 = f4_mul_p(dh0, gam0);
  const float4 g1 = f4_mul_p(dh1, gam1);
  const float alpha = warp_sum_f32(f4_dot_p(y0, g0) + f4_dot_p(y1, g1)) * (1.0f / 256.0f);
  if (lane == 0) alpha_f32[row] = alpha;

  const float4 G0 = make_float4(g0.x - alpha * y0.x, g0.y - alpha * y0.y, g0.z - alpha * y0.z, g0.w - alpha * y0.w);
  const float4 G1 = make_float4(g1.x - alpha * y1.x, g1.y - alpha * y1.y, g1.z - alpha * y1.z, g1.w - alpha * y1.w);
  const float4 xbar0 = f4_scale_p(G0, a);
  const float4 xbar1 = f4_scale_p(G1, a);

  if (is_node) {
    d_nodes4[sub_base + lane] = xbar0;
    d_nodes4[sub_base + 32 + lane] = xbar1;
    st_cs_u2_p(d_nodes_bf16_4 + sub_base + lane, pack_f4_bf16(xbar0));
    st_cs_u2_p(d_nodes_bf16_4 + sub_base + 32 + lane, pack_f4_bf16(xbar1));
  } else {
    const float4 sk0 = edges_skip4[sub_base + lane];
    const float4 sk1 = edges_skip4[sub_base + 32 + lane];
    d_edges4[sub_base + lane] = f4_add_p(sk0, xbar0);
    d_edges4[sub_base + 32 + lane] = f4_add_p(sk1, xbar1);
  }
}

// 8. rms_split_b2_proj_w256_mxfp8: Attention Split-RMSNorm B2 -> (u_xnorm_bf16, u_xnorm_fp8, u_xnorm_sf, d_nodes, d_edges, d_gamma)
extern "C" __global__ void __launch_bounds__(128, 5)
rms_split_b2_proj_w256_mxfp8(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ nodes_xbar_bf16_4,
    const uint2* __restrict__ edges_proj_bf16_4,
    const float* __restrict__ alpha_arr,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ gamma4,
    const float* __restrict__ inv_rms,
    uint2* __restrict__ u_xnorm_bf16_4,
    uint8_t* __restrict__ u_xnorm_fp8,
    uint8_t* __restrict__ u_xnorm_sf,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float* __restrict__ d_gamma_out,
    float eps,
    int edges_is_xbar,
    int quantize_u_bf16,
    int n_nodes,
    int total_rows,
    int k_tiles) {
  __shared__ uint16_t smem_bf16[32 * 256]; // 16 KB
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        uint2 ub0 = make_uint2(0u, 0u);
        uint2 ub1 = make_uint2(0u, 0u);
        if (row < total_rows) {
          const bool is_node = (row < n_nodes);
          const int64_t g_base = static_cast<int64_t>(row) * 64;
          const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * 64;
          const float4* u_ptr = is_node ? dir_nodes4 : dir_edges4;
          float4* dx_ptr = is_node ? d_nodes4 : d_edges4;
          if (u_ptr == nullptr) {
            u_xnorm_bf16_4[g_base + lane] = ub0;
            u_xnorm_bf16_4[g_base + 32 + lane] = ub1;
            const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
            st_cs_f4_p(dx_ptr + sub_base + lane, z4);
            st_cs_f4_p(dx_ptr + sub_base + 32 + lane, z4);
          } else {
            const float a = inv_rms[row];
            const float4* x_ptr = is_node ? nodes4 : edges4;
            const float4 y0 = f4_scale_p(x_ptr[sub_base + lane], a);
            const float4 y1 = f4_scale_p(x_ptr[sub_base + 32 + lane], a);
            const float4 u0 = u_ptr[sub_base + lane];
            const float4 u1 = u_ptr[sub_base + 32 + lane];
            const float beta = warp_sum_f32(f4_dot_p(y0, u0) + f4_dot_p(y1, u1)) * (1.0f / 256.0f);
            float4 U0 = make_float4(u0.x - beta * y0.x, u0.y - beta * y0.y, u0.z - beta * y0.z, u0.w - beta * y0.w);
            float4 U1 = make_float4(u1.x - beta * y1.x, u1.y - beta * y1.y, u1.z - beta * y1.z, u1.w - beta * y1.w);
            if (quantize_u_bf16) {
              U0 = quant_f4_bf16_rn(U0);
              U1 = quant_f4_bf16_rn(U1);
            }
            (void)edges_is_xbar;
            const float4 w0 = gamma4[lane];
            const float4 w1 = gamma4[32 + lane];
            {
              ub0 = pack_f4_bf16(make_float4(a * w0.x * U0.x, a * w0.y * U0.y, a * w0.z * U0.z, a * w0.w * U0.w));
              u_xnorm_bf16_4[g_base + lane] = ub0;
            }
            {
              ub1 = pack_f4_bf16(make_float4(a * w1.x * U1.x, a * w1.y * U1.y, a * w1.z * U1.z, a * w1.w * U1.w));
              u_xnorm_bf16_4[g_base + 32 + lane] = ub1;
            }
            const uint2* proj_ptr = is_node ? nodes_xbar_bf16_4 : edges_proj_bf16_4;
            const float4 dh0 = unpack_bf16_u2_f4(ld_cs_u2_p(proj_ptr + sub_base + lane));
            const float4 dh1 = unpack_bf16_u2_f4(ld_cs_u2_p(proj_ptr + sub_base + 32 + lane));
            const float alpha = alpha_arr[row];
            // P0-4: Direct d_gamma = sum(dh * (a * U)) without dividing by gamma (exact at gamma == 0!)
            dg0.x = fmaf(dh0.x, a * U0.x, dg0.x);
            dg0.y = fmaf(dh0.y, a * U0.y, dg0.y);
            dg0.z = fmaf(dh0.z, a * U0.z, dg0.z);
            dg0.w = fmaf(dh0.w, a * U0.w, dg0.w);
            dg1.x = fmaf(dh1.x, a * U1.x, dg1.x);
            dg1.y = fmaf(dh1.y, a * U1.y, dg1.y);
            dg1.z = fmaf(dh1.z, a * U1.z, dg1.z);
            dg1.w = fmaf(dh1.w, a * U1.w, dg1.w);
            const float4 G0 = make_float4(
                fmaf(dh0.x, w0.x, -alpha * y0.x), fmaf(dh0.y, w0.y, -alpha * y0.y),
                fmaf(dh0.z, w0.z, -alpha * y0.z), fmaf(dh0.w, w0.w, -alpha * y0.w));
            const float4 G1 = make_float4(
                fmaf(dh1.x, w1.x, -alpha * y1.x), fmaf(dh1.y, w1.y, -alpha * y1.y),
                fmaf(dh1.z, w1.z, -alpha * y1.z), fmaf(dh1.w, w1.w, -alpha * y1.w));
            const float dot_GU = warp_sum_f32(f4_dot_p(G0, U0) + f4_dot_p(G1, U1));
            const float a2 = a * a;
            const float mean_GU = dot_GU * (1.0f / 256.0f);
            const float c = mean_GU + (eps * a2) * alpha * beta;
            const float sG = -a2 * beta;
            const float sU = -a2 * alpha;
            const float sy = -a2 * c;
            st_cs_f4_p(dx_ptr + sub_base + lane, make_float4(
                fmaf(sG, G0.x, fmaf(sU, U0.x, sy * y0.x)),
                fmaf(sG, G0.y, fmaf(sU, U0.y, sy * y0.y)),
                fmaf(sG, G0.z, fmaf(sU, U0.z, sy * y0.z)),
                fmaf(sG, G0.w, fmaf(sU, U0.w, sy * y0.w))));
            st_cs_f4_p(dx_ptr + sub_base + 32 + lane, make_float4(
                fmaf(sG, G1.x, fmaf(sU, U1.x, sy * y1.x)),
                fmaf(sG, G1.y, fmaf(sU, U1.y, sy * y1.y)),
                fmaf(sG, G1.z, fmaf(sU, U1.z, sy * y1.z)),
                fmaf(sG, G1.w, fmaf(sU, U1.w, sy * y1.w))));
          }
        }
        st_smem_bf16_swz<256>(smem_bf16, r_local, lane, ub0);
        st_smem_bf16_swz<256>(smem_bf16, r_local, 32 + lane, ub1);
      }
      __syncthreads();
      quant_emit_32x1_bf16_smem<256>(smem_bf16, tid,       k64, k_half, u_xnorm_fp8, u_xnorm_sf);
      quant_emit_32x1_bf16_smem<256>(smem_bf16, tid + 128, k64, k_half, u_xnorm_fp8, u_xnorm_sf);
      __syncthreads();
    }
  }

  float4* s_dg = reinterpret_cast<float4*>(smem_bf16);
  s_dg[wid * 64 + lane] = dg0;
  s_dg[wid * 64 + 32 + lane] = dg1;
  __syncthreads();
  if (wid == 0) {
    float4 s0 = f4_add_p(f4_add_p(s_dg[0 * 64 + lane], s_dg[1 * 64 + lane]),
                         f4_add_p(s_dg[2 * 64 + lane], s_dg[3 * 64 + lane]));
    float4 s1 = f4_add_p(f4_add_p(s_dg[0 * 64 + 32 + lane], s_dg[1 * 64 + 32 + lane]),
                         f4_add_p(s_dg[2 * 64 + 32 + lane], s_dg[3 * 64 + 32 + lane]));
    atomicAdd(&d_gamma_out[lane * 4 + 0], s0.x);
    atomicAdd(&d_gamma_out[lane * 4 + 1], s0.y);
    atomicAdd(&d_gamma_out[lane * 4 + 2], s0.z);
    atomicAdd(&d_gamma_out[lane * 4 + 3], s0.w);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 0], s1.x);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 1], s1.y);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 2], s1.z);
    atomicAdd(&d_gamma_out[(32 + lane) * 4 + 3], s1.w);
  }
}
