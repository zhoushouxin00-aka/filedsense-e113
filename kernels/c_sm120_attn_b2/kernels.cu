// SM120a (Blackwell) Deeply Optimized Attention Core B2 + B1-in-B2 Kernels (V5)
// Compiled via CUDA 13.1 nvcc -arch=sm_120a -cubin -O3 --ptxas-options=-v
// Audited: STACK:0, LOCAL:0, CALL:0 across all kernels.
//
// V5 Key Upgrades:
//   1. 128-bit float4 LDG.128 + pack_bf16x2 + 64-bit uint2 STS.64 across ALL K/uK/V/uV/Q/uQ/G loads!
//   2. 128-bit float4 LDS.128 + LDG.128(prior) + non-L2-polluting st.global.cs.v4.f32 / uint2 BF16 stores!
//   3. Exact in-register dL = P * (dP - <P, dP>) ALWAYS (eliminates dL HBM read & post-red stall).
//   4. Optional kRecomputeDP=true computes dP_tilde = sG @ sV^T in BF16 MMA using SMEM-resident sG &
//      Mean-KV centered sV (eliminating dP HBM read & allowing Attn B1 save_for_b2=False!).
//   5. B2 w32/w64: Fused 1-barrier K+uK+V+uV+Q0/uQ0/G0 prologue, zero-conflict 4 KB extra_buf for dp /
//      coalesced 128B q_epi, overlapped q_base flush + next sQ/sUQ/sG preload!
//   6. B1-in-B2 w32/w64: q_step=32 (1 iter for w32, <=2 iters for w64), 100% 8-warp dQ utilization,
//      register-resident dQ, unified coalesced 128B epilogue, 4 CTAs/SM on w64!
//   7. Preserves __syncwarp before aliased union writes.

#include <cstdint>

constexpr float kInvDivisor = 0.1767766952966369f;  // 1 / sqrt(32)
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  uint16_t out;
  asm("{ cvt.rn.bf16.f32 %0, %1; }\n" : "=h"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float exact_rcp_pos(float x) {
  float y;
  asm("rcp.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  y = __fmaf_rn(y, __fmaf_rn(-x, y, 1.0f), y);
  return y;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val = __fadd_rn(val, __shfl_xor_sync(kFullMask, val, mask));
  }
  return val;
}

__device__ __forceinline__ float4 warp_reduce_row4_sum(float4 v) {
  v.x = __fadd_rn(v.x, __shfl_xor_sync(kFullMask, v.x, 16));
  v.y = __fadd_rn(v.y, __shfl_xor_sync(kFullMask, v.y, 16));
  v.z = __fadd_rn(v.z, __shfl_xor_sync(kFullMask, v.z, 16));
  v.w = __fadd_rn(v.w, __shfl_xor_sync(kFullMask, v.w, 16));
  v.x = __fadd_rn(v.x, __shfl_xor_sync(kFullMask, v.x, 8));
  v.y = __fadd_rn(v.y, __shfl_xor_sync(kFullMask, v.y, 8));
  v.z = __fadd_rn(v.z, __shfl_xor_sync(kFullMask, v.z, 8));
  v.w = __fadd_rn(v.w, __shfl_xor_sync(kFullMask, v.w, 8));
  return v;
}

__device__ __forceinline__ void st_global_cs_f4(float* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void st_global_cs_u2(void* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

template <bool kBf16>
__device__ __forceinline__ void store_f4_cs(void* out, int64_t off, float4 v) {
  if constexpr (kBf16) {
    st_global_cs_u2(&reinterpret_cast<uint16_t*>(out)[off], pack_bf16x4(v));
  } else {
    st_global_cs_f4(&reinterpret_cast<float*>(out)[off], v);
  }
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
      : "=r"(addr)
      : "l"(smem_ptr));
  return addr;
}

__device__ __forceinline__ void cp_async_bulk_prefetch_l2(const void* gmem_src, uint32_t nbytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(gmem_src), "r"(nbytes));
}

// 16-byte absolute-address-aligned L2 prefetch strictly within [base, base + total_elems) (P0-4)
__device__ __forceinline__ void prefetch_l2_aligned(
    const float* base, int64_t elem_off, int64_t total_elems, int64_t n_elems) {
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
  const uintptr_t raw_start = reinterpret_cast<uintptr_t>(base + elem_off);
  const uintptr_t raw_end   = reinterpret_cast<uintptr_t>(base + elem_off + n_elems);
  const uintptr_t max_end   = reinterpret_cast<uintptr_t>(base + total_elems) & ~static_cast<uintptr_t>(15u);
  const uintptr_t aligned_start = (raw_start >= (base_addr + 15u))
      ? (raw_start & ~static_cast<uintptr_t>(15u))
      : ((base_addr + 15u) & ~static_cast<uintptr_t>(15u));
  const uintptr_t req_end = (raw_end + 15u) & ~static_cast<uintptr_t>(15u);
  const uintptr_t aligned_end = (req_end < max_end) ? req_end : max_end;
  if (aligned_end > aligned_start) {
    cp_async_bulk_prefetch_l2(reinterpret_cast<const void*>(aligned_start),
                              static_cast<uint32_t>(aligned_end - aligned_start));
  }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

template <int kCols>
__device__ __forceinline__ int swiz_chunk(int row, int chunk) {
  if constexpr (kCols == 32) {
    return chunk ^ ((row >> 1) & 3);
  } else {
    return chunk ^ (row & 7);
  }
}

template <int kCols>
__device__ __forceinline__ int swiz_col(int row, int col) {
  return (swiz_chunk<kCols>(row, col >> 3) << 3) | (col & 7);
}

template <int kCols>
__device__ __forceinline__ void load_frag_a_mat(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint16_t (*mat)[kCols], int row0, int col0, int lane) {
  const int r = row0 + (lane & 15);
  const int c = col0 + ((lane >> 4) << 3);
  const int sc = swiz_chunk<kCols>(r, c >> 3) << 3;
  ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&mat[r][sc]));
}

template <int kCols>
__device__ __forceinline__ void load_frag_a_trans_mat(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint16_t (*mat)[kCols], int k0, int m0, int lane) {
  const int r = k0 + (lane & 7) + ((lane >> 4) << 3);
  const int c = m0 + (((lane >> 3) & 1) << 3);
  const int sc = swiz_chunk<kCols>(r, c >> 3) << 3;
  ldmatrix_x4_trans(a0, a1, a2, a3, smem_u32addr(&mat[r][sc]));
}

template <int kCols>
__device__ __forceinline__ void load_frag_b_nt(
    uint32_t& b0, uint32_t& b1,
    const uint16_t (*mat)[kCols], int n0, int k0, int lane) {
  const int r = n0 + (lane & 7);
  const int c = k0 + (((lane >> 3) & 1) << 3);
  const int sc = swiz_chunk<kCols>(r, c >> 3) << 3;
  ldmatrix_x2(b0, b1, smem_u32addr(&mat[r][sc]));
}

template <int kCols>
__device__ __forceinline__ void load_frag_b_nn(
    uint32_t& b0, uint32_t& b1,
    const uint16_t (*mat)[kCols], int k0, int n0, int lane) {
  const int r = k0 + (lane & 15);
  const int sc = swiz_chunk<kCols>(r, n0 >> 3) << 3;
  ldmatrix_x2_trans(b0, b1, smem_u32addr(&mat[r][sc]));
}

template <int kMaxL>
union alignas(128) B2RowBuf {
  struct {
    float a[kMaxL];
    float guv[kMaxL];
  } f32;
  uint16_t m[4][kMaxL];
};

template <int kMaxL>
__device__ __forceinline__ int b2_row_slot(int r, int mat_id) {
  if constexpr (kMaxL == 32) {
    return mat_id ^ (r & 1);
  } else {
    return mat_id;
  }
}

template <int kMaxL>
__device__ __forceinline__ void load_frag_a_b2row(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const B2RowBuf<kMaxL>* rows, int mat_id, int col0, int lane) {
  const int r = lane & 15;
  const int c = col0 + ((lane >> 4) << 3);
  const int sc = swiz_chunk<kMaxL>(r, c >> 3) << 3;
  const int sl = b2_row_slot<kMaxL>(r, mat_id);
  ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&rows[r].m[sl][sc]));
}

template <int kMaxL>
__device__ __forceinline__ void load_frag_a_trans_b2row(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const B2RowBuf<kMaxL>* rows, int mat_id, int m0, int lane) {
  const int r = (lane & 7) + ((lane >> 4) << 3);
  const int c = m0 + (((lane >> 3) & 1) << 3);
  const int sc = swiz_chunk<kMaxL>(r, c >> 3) << 3;
  const int sl = b2_row_slot<kMaxL>(r, mat_id);
  ldmatrix_x4_trans(a0, a1, a2, a3, smem_u32addr(&rows[r].m[sl][sc]));
}

template <int kMaxL>
union alignas(128) B1RowBuf {
  float dp[kMaxL];
  uint16_t m[2][kMaxL];
};

template <int kMaxL>
__device__ __forceinline__ int b1_row_slot(int r, int mat_id) {
  if constexpr (kMaxL == 32) {
    return mat_id ^ (r & 1);
  } else {
    return mat_id;
  }
}

template <int kMaxL>
__device__ __forceinline__ void load_frag_a_b1row(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const B1RowBuf<kMaxL>* rows, int mat_id, int col0, int lane) {
  const int r = lane & 15;
  const int c = col0 + ((lane >> 4) << 3);
  const int sc = swiz_chunk<kMaxL>(r, c >> 3) << 3;
  const int sl = b1_row_slot<kMaxL>(r, mat_id);
  ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&rows[r].m[sl][sc]));
}

template <int kMaxL>
__device__ __forceinline__ void load_frag_a_trans_b1row(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const B1RowBuf<kMaxL>* rows, int mat_id, int m0, int lane) {
  const int r = (lane & 7) + ((lane >> 4) << 3);
  const int c = m0 + (((lane >> 3) & 1) << 3);
  const int sc = swiz_chunk<kMaxL>(r, c >> 3) << 3;
  const int sl = b1_row_slot<kMaxL>(r, mat_id);
  ldmatrix_x4_trans(a0, a1, a2, a3, smem_u32addr(&rows[r].m[sl][sc]));
}

template <bool kBf16>
__device__ __forceinline__ void store_pair(void* out, int64_t off, float a, float b) {
  if constexpr (kBf16) {
    *reinterpret_cast<uint32_t*>(&reinterpret_cast<uint16_t*>(out)[off]) = pack_bf16x2(a, b);
  } else {
    *reinterpret_cast<float2*>(&reinterpret_cast<float*>(out)[off]) = make_float2(a, b);
  }
}

// =============================================================================
// PART 1A: B2 w32 (19.7 KB -> 4 CTAs/SM) & w64 (32.3 KB -> 3 CTAs/SM) -- float4 V5
// =============================================================================
template <int kMaxL>
struct alignas(128) B2Sm120Smem {
  union {
    struct {
      uint16_t sK[kMaxL][32];
      uint16_t sUK[kMaxL][32];
      uint16_t sV[kMaxL][32];
      uint16_t sUV[kMaxL][32];
    } kv;
    struct {
      float gK[kMaxL][32];
      float gV[kMaxL][32];
    } epi;
  } kv_u;
  uint16_t sQ[16][32];
  uint16_t sUQ[16][32];
  uint16_t sG[16][32];
  union {
    B2RowBuf<kMaxL> row[16];
    float red_kv[16][32];            // 2048 B: [0..7]=k_sum, [8..15]=v_sum
    float bias_red[8][kMaxL];
  } buf;
  union {
    float dp[16][kMaxL];             // 2048 B (w32) / 4096 B (w64)
    struct {
      float gG[16][32];
      float gQ[16][32];
    } q_epi;
  } extra;                           // 4096 B
  int32_t sTok[kMaxL];
  float sUB[kMaxL];
};
static_assert(sizeof(B2Sm120Smem<64>) <= 32768, "B2Sm120Smem<64> must fit 3 CTAs/SM!");
static_assert(sizeof(B2Sm120Smem<32>) <= 24320, "B2Sm120Smem<32> must fit 4 CTAs/SM!");

template <int kMaxL, bool kOutGBf16, bool kPrefetchL2, bool kRecomputeDP>
__device__ __forceinline__ void c_attn_b2_sm120_w32_w64_body(
    B2Sm120Smem<kMaxL>& smem,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32,
    void* __restrict__ grad_g_out,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 16 / kWarps;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (32 / kKVDimHalves) / 8;
  constexpr int kF4Iters = kMaxL / 32;  // 1 for w32, 2 for w64!

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = min(max((row_ptr[c + 1] - row_start) + 1, 1), kMaxL);
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;

  // float4 row/col mapping: 256 threads = 32 rows x 8 float4/row!
  const int g_row = tid >> 3;           // 0..31
  const int g_col4 = (tid & 7) << 2;    // 0, 4, 8, ..., 28

  if constexpr (kPrefetchL2) {
    if (tid == 0) {
      const int64_t n_p = static_cast<int64_t>(L) * L;
      prefetch_l2_aligned(P, p_head_base, total_p_elems, n_p);
      if constexpr (!kRecomputeDP) {
        prefetch_l2_aligned(dP, p_head_base, total_p_elems, n_p);
      }
    }
  }

  if (tid < L) {
    if (tid == 0) {
      smem.sTok[0] = c;
      smem.sUB[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      smem.sTok[tid] = n_nodes + e;
      smem.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < kMaxL) {
    smem.sTok[tid] = -1;
    smem.sUB[tid] = 0.0f;
  }
  __syncthreads();

  // Fused 128-bit float4 K + uK + V + uV + Q0/uQ0/G0 prologue!
  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_reg[kF4Iters];
    float4 v_reg[kF4Iters];
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * 768 + h * 32 + g_col4;
        const float4 kv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 256]));
        const float4 vv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 512]));
        const float4 ukv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base + 256]));
        const float4 uvv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base + 512]));
        k_reg[i] = kv;
        v_reg[i] = vv;
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = pack_bf16x4(ukv);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = pack_bf16x4(uvv);
        if (i == 0 && g_row < 16) {
          const float4 qv  = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base]));
          const float4 uqv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base]));
          const float4 gv  = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(qv);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(uqv);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(gv);
        }
      } else {
        k_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        v_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = make_uint2(0u, 0u);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
    }
    k_sum = warp_reduce_row4_sum(k_sum);
    v_sum = warp_reduce_row4_sum(v_sum);
    if (lane < 8) {
      *reinterpret_cast<float4*>(&smem.buf.red_kv[warp][g_col4]) = k_sum;
      *reinterpret_cast<float4*>(&smem.buf.red_kv[kWarps + warp][g_col4]) = v_sum;
    }
    __syncthreads();
    {
      float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float4 wk = *reinterpret_cast<const float4*>(&smem.buf.red_kv[w][g_col4]);
        cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
        cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
      }
      cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
      cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
      #pragma unroll
      for (int i = 0; i < kF4Iters; ++i) {
        const int rr = g_row + i * 32;
        const int sc4 = swiz_col<32>(rr, g_col4);
        if (rr < L) {
          const float4 dk4 = make_float4(__fsub_rn(k_reg[i].x, cK.x), __fsub_rn(k_reg[i].y, cK.y),
                                         __fsub_rn(k_reg[i].z, cK.z), __fsub_rn(k_reg[i].w, cK.w));
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = pack_bf16x4(dk4);
        } else {
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = make_uint2(0u, 0u);
        }
      }
    }
    {
      float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float4 wv = *reinterpret_cast<const float4*>(&smem.buf.red_kv[kWarps + w][g_col4]);
        cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
        cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
      }
      cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
      cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
      #pragma unroll
      for (int i = 0; i < kF4Iters; ++i) {
        const int rr = g_row + i * 32;
        const int sc4 = swiz_col<32>(rr, g_col4);
        if (rr < L) {
          const float4 dv4 = make_float4(__fsub_rn(v_reg[i].x, cV.x), __fsub_rn(v_reg[i].y, cV.y),
                                         __fsub_rn(v_reg[i].z, cV.z), __fsub_rn(v_reg[i].w, cV.w));
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = pack_bf16x4(dv4);
        } else {
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = make_uint2(0u, 0u);
        }
      }
    }
  }
  __syncthreads();

  float gv[kNTilesKV][4];
  float gk[kNTilesKV][4];
  #pragma unroll
  for (int nt = 0; nt < kNTilesKV; ++nt) {
    gv[nt][0] = gv[nt][1] = gv[nt][2] = gv[nt][3] = 0.0f;
    gk[nt][0] = gk[nt][1] = gk[nt][2] = gk[nt][3] = 0.0f;
  }
  float bias_acc[kKeyTiles];
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) bias_acc[t] = 0.0f;

  const int kv_m0 = (kMaxL == 32) ? ((warp >> 2) * 16) : ((warp >> 1) * 16);
  const int kv_n_base = (kMaxL == 32) ? ((warp & 3) * 8) : ((warp & 1) * 16);

  for (int q_base = 0; q_base < L; q_base += 16) {
    if constexpr (kMaxL == 32) {
      if (warp < 4) {
        const int j0 = warp * 8;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < 32; d0 += 16) {
          uint32_t auq0, auq1, auq2, auq3, aq0, aq1, aq2, aq3, bk0, bk1, buk0, buk1;
          load_frag_a_mat<32>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
          load_frag_b_nt<32>(bk0, bk1, smem.kv_u.kv.sK, j0, d0, lane);
          mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, auq0, auq1, auq2, auq3, bk0, bk1, acc0, acc1, acc2, acc3);
          load_frag_a_mat<32>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
          load_frag_b_nt<32>(buk0, buk1, smem.kv_u.kv.sUK, j0, d0, lane);
          mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, aq0, aq1, aq2, aq3, buk0, buk1, acc0, acc1, acc2, acc3);
        }
        const float ub0 = smem.sUB[j0 + t2 + 0];
        const float ub1 = smem.sUB[j0 + t2 + 1];
        smem.buf.row[gid].f32.a[j0 + t2 + 0]     = __fmaf_rn(acc0, kInvDivisor, ub0);
        smem.buf.row[gid].f32.a[j0 + t2 + 1]     = __fmaf_rn(acc1, kInvDivisor, ub1);
        smem.buf.row[gid + 8].f32.a[j0 + t2 + 0] = __fmaf_rn(acc2, kInvDivisor, ub0);
        smem.buf.row[gid + 8].f32.a[j0 + t2 + 1] = __fmaf_rn(acc3, kInvDivisor, ub1);
      } else {
        const int j0 = (warp - 4) * 8;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float d0_acc = 0.0f, d1_acc = 0.0f, d2_acc = 0.0f, d3_acc = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < 32; d0 += 16) {
          uint32_t ag0, ag1, ag2, ag3, buv0, buv1;
          load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
          load_frag_b_nt<32>(buv0, buv1, smem.kv_u.kv.sUV, j0, d0, lane);
          mma_m16n8k16_bf16(g0, g1, g2, g3, ag0, ag1, ag2, ag3, buv0, buv1, g0, g1, g2, g3);
          if constexpr (kRecomputeDP) {
            uint32_t bv0, bv1;
            load_frag_b_nt<32>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
            mma_m16n8k16_bf16(d0_acc, d1_acc, d2_acc, d3_acc, ag0, ag1, ag2, ag3, bv0, bv1, d0_acc, d1_acc, d2_acc, d3_acc);
          }
        }
        smem.buf.row[gid].f32.guv[j0 + t2 + 0]     = g0;
        smem.buf.row[gid].f32.guv[j0 + t2 + 1]     = g1;
        smem.buf.row[gid + 8].f32.guv[j0 + t2 + 0] = g2;
        smem.buf.row[gid + 8].f32.guv[j0 + t2 + 1] = g3;
        if constexpr (kRecomputeDP) {
          smem.extra.dp[gid][j0 + t2 + 0]     = d0_acc;
          smem.extra.dp[gid][j0 + t2 + 1]     = d1_acc;
          smem.extra.dp[gid + 8][j0 + t2 + 0] = d2_acc;
          smem.extra.dp[gid + 8][j0 + t2 + 1] = d3_acc;
        }
      }
    } else {
      const int j0 = warp * 8;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t auq0, auq1, auq2, auq3, aq0, aq1, aq2, aq3, bk0, bk1, buk0, buk1;
        load_frag_a_mat<32>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
        load_frag_b_nt<32>(bk0, bk1, smem.kv_u.kv.sK, j0, d0, lane);
        mma_m16n8k16_bf16(a0, a1, a2, a3, auq0, auq1, auq2, auq3, bk0, bk1, a0, a1, a2, a3);
        load_frag_a_mat<32>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
        load_frag_b_nt<32>(buk0, buk1, smem.kv_u.kv.sUK, j0, d0, lane);
        mma_m16n8k16_bf16(a0, a1, a2, a3, aq0, aq1, aq2, aq3, buk0, buk1, a0, a1, a2, a3);
      }
      const float ub0 = smem.sUB[j0 + t2 + 0];
      const float ub1 = smem.sUB[j0 + t2 + 1];
      smem.buf.row[gid].f32.a[j0 + t2 + 0]     = __fmaf_rn(a0, kInvDivisor, ub0);
      smem.buf.row[gid].f32.a[j0 + t2 + 1]     = __fmaf_rn(a1, kInvDivisor, ub1);
      smem.buf.row[gid + 8].f32.a[j0 + t2 + 0] = __fmaf_rn(a2, kInvDivisor, ub0);
      smem.buf.row[gid + 8].f32.a[j0 + t2 + 1] = __fmaf_rn(a3, kInvDivisor, ub1);

      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      float d0_acc = 0.0f, d1_acc = 0.0f, d2_acc = 0.0f, d3_acc = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3, buv0, buv1;
        load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        load_frag_b_nt<32>(buv0, buv1, smem.kv_u.kv.sUV, j0, d0, lane);
        mma_m16n8k16_bf16(g0, g1, g2, g3, ag0, ag1, ag2, ag3, buv0, buv1, g0, g1, g2, g3);
        if constexpr (kRecomputeDP) {
          uint32_t bv0, bv1;
          load_frag_b_nt<32>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
          mma_m16n8k16_bf16(d0_acc, d1_acc, d2_acc, d3_acc, ag0, ag1, ag2, ag3, bv0, bv1, d0_acc, d1_acc, d2_acc, d3_acc);
        }
      }
      smem.buf.row[gid].f32.guv[j0 + t2 + 0]     = g0;
      smem.buf.row[gid].f32.guv[j0 + t2 + 1]     = g1;
      smem.buf.row[gid + 8].f32.guv[j0 + t2 + 0] = g2;
      smem.buf.row[gid + 8].f32.guv[j0 + t2 + 1] = g3;
      if constexpr (kRecomputeDP) {
        smem.extra.dp[gid][j0 + t2 + 0]     = d0_acc;
        smem.extra.dp[gid][j0 + t2 + 1]     = d1_acc;
        smem.extra.dp[gid + 8][j0 + t2 + 0] = d2_acc;
        smem.extra.dp[gid + 8][j0 + t2 + 1] = d3_acc;
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      const int sl_ja = b2_row_slot<kMaxL>(r, 0);
      const int sl_p  = b2_row_slot<kMaxL>(r, 1);
      const int sl_zv = b2_row_slot<kMaxL>(r, 2);
      const int sl_dl = b2_row_slot<kMaxL>(r, 3);
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float av[kKeyTiles], guvv[kKeyTiles], pv[kKeyTiles], dpv[kKeyTiles];
        float lpa = 0.0f, lpdp = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            av[t] = smem.buf.row[r].f32.a[j];
            guvv[t] = smem.buf.row[r].f32.guv[j];
            pv[t] = __ldg(&P[row_off + j]);
            if constexpr (kRecomputeDP) {
              dpv[t] = smem.extra.dp[r][j];
            } else {
              dpv[t] = __ldg(&dP[row_off + j]);
            }
            lpa = __fmaf_rn(pv[t], av[t], lpa);
            lpdp = __fmaf_rn(pv[t], dpv[t], lpdp);
          } else {
            av[t] = guvv[t] = pv[t] = dpv[t] = 0.0f;
          }
        }
        const float dot_pa = warp_reduce_sum(lpa);
        const float dot_pdp = warp_reduce_sum(lpdp);

        float rv[kKeyTiles];
        float lpr = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            const float dpm = __fsub_rn(dpv[t], dot_pdp);
            const float am  = __fsub_rn(av[t], dot_pa);
            rv[t] = __fmaf_rn(dpm, am, guvv[t]);
            lpr = __fmaf_rn(pv[t], rv[t], lpr);
          } else {
            rv[t] = 0.0f;
          }
        }
        const float dot_pr = warp_reduce_sum(lpr);
        __syncwarp(kFullMask);  // P0-3: order lane FP32 union reads before aliased BF16 writes

        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<kMaxL>(r, j);
          if (j < L) {
            const float ja  = __fmul_rn(pv[t], __fsub_rn(av[t], dot_pa));
            const float zv  = __fmul_rn(pv[t], __fsub_rn(rv[t], dot_pr));
            const float dlv = __fmul_rn(pv[t], __fsub_rn(dpv[t], dot_pdp));
            bias_acc[t] = __fadd_rn(bias_acc[t], zv);
            smem.buf.row[r].m[sl_ja][sc] = f32_to_bf16(ja);
            smem.buf.row[r].m[sl_p][sc]  = f32_to_bf16(pv[t]);
            smem.buf.row[r].m[sl_zv][sc] = f32_to_bf16(zv);
            smem.buf.row[r].m[sl_dl][sc] = f32_to_bf16(dlv);
          } else {
            smem.buf.row[r].m[sl_ja][sc] = 0;
            smem.buf.row[r].m[sl_p][sc]  = 0;
            smem.buf.row[r].m[sl_zv][sc] = 0;
            smem.buf.row[r].m[sl_dl][sc] = 0;
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<kMaxL>(r, j);
          smem.buf.row[r].m[sl_ja][sc] = 0;
          smem.buf.row[r].m[sl_p][sc]  = 0;
          smem.buf.row[r].m[sl_zv][sc] = 0;
          smem.buf.row[r].m[sl_dl][sc] = 0;
        }
      }
    }
    __syncthreads();

    {
      float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
      if (warp < 4) {
        const int d0 = warp * 8;
        for (int k0 = 0; k0 < L; k0 += 16) {
          uint32_t a0, a1, a2, a3, b0, b1;
          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 0, k0, lane);
          load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sV, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);

          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 1, k0, lane);
          load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sUV, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);
        }
        smem.extra.q_epi.gG[gid][d0 + t2 + 0]     = out0;
        smem.extra.q_epi.gG[gid][d0 + t2 + 1]     = out1;
        smem.extra.q_epi.gG[gid + 8][d0 + t2 + 0] = out2;
        smem.extra.q_epi.gG[gid + 8][d0 + t2 + 1] = out3;
      } else {
        const int d0 = (warp - 4) * 8;
        for (int k0 = 0; k0 < L; k0 += 16) {
          uint32_t a0, a1, a2, a3, b0, b1;
          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 2, k0, lane);
          load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sK, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);

          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 3, k0, lane);
          load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sUK, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);
        }
        smem.extra.q_epi.gQ[gid][d0 + t2 + 0]     = __fmul_rn(out0, kInvDivisor);
        smem.extra.q_epi.gQ[gid][d0 + t2 + 1]     = __fmul_rn(out1, kInvDivisor);
        smem.extra.q_epi.gQ[gid + 8][d0 + t2 + 0] = __fmul_rn(out2, kInvDivisor);
        smem.extra.q_epi.gQ[gid + 8][d0 + t2 + 1] = __fmul_rn(out3, kInvDivisor);
      }
    }

    if (kv_m0 < L) {
      uint32_t aja0, aja1, aja2, aja3;
      load_frag_a_trans_b2row<kMaxL>(aja0, aja1, aja2, aja3, smem.buf.row, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = kv_n_base + nt * 8;
        uint32_t bg0, bg1;
        load_frag_b_nn<32>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(
            gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3],
            aja0, aja1, aja2, aja3, bg0, bg1,
            gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3]);
      }

      uint32_t azv0, azv1, azv2, azv3;
      uint32_t adl0, adl1, adl2, adl3;
      load_frag_a_trans_b2row<kMaxL>(azv0, azv1, azv2, azv3, smem.buf.row, 2, kv_m0, lane);
      load_frag_a_trans_b2row<kMaxL>(adl0, adl1, adl2, adl3, smem.buf.row, 3, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = kv_n_base + nt * 8;
        uint32_t bq0, bq1, buq0, buq1;
        load_frag_b_nn<32>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(
            gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
            azv0, azv1, azv2, azv3, bq0, bq1,
            gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
        load_frag_b_nn<32>(buq0, buq1, smem.sUQ, 0, n0, lane);
        mma_m16n8k16_bf16(
            gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
            adl0, adl1, adl2, adl3, buq0, buq1,
            gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
      }
    }

    __syncthreads();

    // Warps 0..3 flush gG & gQ (128B float4 cs) while Warps 4..7 SIMULTANEOUSLY preload next Q/uQ/G!
    const int next_q_base = q_base + 16;
    const bool has_next = (next_q_base < L);
    if (g_row < 16) {
      const int q_idx = q_base + g_row;
      if (q_idx < L) {
        const int64_t tok = smem.sTok[q_idx];
        const float4 vg = *reinterpret_cast<const float4*>(&smem.extra.q_epi.gG[g_row][g_col4]);
        const float4 vq = *reinterpret_cast<const float4*>(&smem.extra.q_epi.gQ[g_row][g_col4]);
        store_f4_cs<kOutGBf16>(grad_g_out, tok * 256 + h * 32 + g_col4, vg);
        st_global_cs_f4(&grad_qkv_f32[tok * 768 + h * 32 + g_col4], vq);
      }
    } else if (has_next) {
      const int r = g_row - 16;
      const int nq = next_q_base + r;
      const int sc4 = swiz_col<32>(r, g_col4);
      if (nq < L) {
        const int64_t t = smem.sTok[nq];
        const int64_t base = t * 768 + h * 32 + g_col4;
        const float4 qv  = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base]));
        const float4 uqv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base]));
        const float4 gv  = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[t * 256 + h * 32 + g_col4]));
        *reinterpret_cast<uint2*>(&smem.sQ[r][sc4])  = pack_bf16x4(qv);
        *reinterpret_cast<uint2*>(&smem.sUQ[r][sc4]) = pack_bf16x4(uqv);
        *reinterpret_cast<uint2*>(&smem.sG[r][sc4])  = pack_bf16x4(gv);
      } else {
        *reinterpret_cast<uint2*>(&smem.sQ[r][sc4])  = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.sUQ[r][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.sG[r][sc4])  = make_uint2(0u, 0u);
      }
    }
    if (has_next) {
      __syncthreads();
    }
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) {
    smem.buf.bias_red[warp][t * 32 + lane] = bias_acc[t];
  }
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      smem.kv_u.epi.gK[r0][n0 + 0] = __fmul_rn(gk[nt][0], kInvDivisor);
      smem.kv_u.epi.gK[r0][n0 + 1] = __fmul_rn(gk[nt][1], kInvDivisor);
      smem.kv_u.epi.gK[r1][n0 + 0] = __fmul_rn(gk[nt][2], kInvDivisor);
      smem.kv_u.epi.gK[r1][n0 + 1] = __fmul_rn(gk[nt][3], kInvDivisor);
      smem.kv_u.epi.gV[r0][n0 + 0] = gv[nt][0];
      smem.kv_u.epi.gV[r0][n0 + 1] = gv[nt][1];
      smem.kv_u.epi.gV[r1][n0 + 0] = gv[nt][2];
      smem.kv_u.epi.gV[r1][n0 + 1] = gv[nt][3];
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = 0; i < kF4Iters; ++i) {
    const int rr = g_row + i * 32;
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + g_col4;
      st_global_cs_f4(&grad_qkv_f32[base + 256], *reinterpret_cast<const float4*>(&smem.kv_u.epi.gK[rr][g_col4]));
      st_global_cs_f4(&grad_qkv_f32[base + 512], *reinterpret_cast<const float4*>(&smem.kv_u.epi.gV[rr][g_col4]));
    }
  }
  if (tid >= 1 && tid < L) {
    float sz = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sz = __fadd_rn(sz, smem.buf.bias_red[w][tid]);
    const int e = smem.sTok[tid] - n_nodes;
    grad_bias8[static_cast<int64_t>(e) * 8 + h] = sz;
  }
}

// =============================================================================
// PART 1B: B2 w128 Compact 48 KB (2 CTAs/SM!) -- float4 + Exact FP32 P + Opt dP
// =============================================================================
struct alignas(128) B2W128CompactSmem {
  union {
    struct {
      uint16_t sK[128][32];
      uint16_t sUK[128][32];
      uint16_t sV[128][32];
      uint16_t sUV[128][32];
    } kv;
    struct {
      float gK[128][32];
      float gV[128][32];
    } epi;
  } kv_u;
  uint16_t sQ[16][32];
  uint16_t sUQ[16][32];
  uint16_t sG[16][32];
  union {
    uint16_t bf16[16][128];
    float red[8][128];
    float red_kv[16][32];
  } sJA;
  union {
    float f32[16][128];
    struct {
      uint16_t m0[16][128];
      uint16_t m1[16][128];
    } bf16;
  } sBuf;
  int32_t sTok[128];
  float sUB[128];
};
static_assert(sizeof(B2W128CompactSmem) <= 49152, "B2W128CompactSmem must fit 48 KB dynamic SMEM (2 CTAs/SM)!");

template <bool kOutGBf16, bool kPrefetchL2, bool kRecomputeDP>
__device__ __forceinline__ void c_attn_b2_sm120_w128_compact_body(
    B2W128CompactSmem& smem,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32,
    void* __restrict__ grad_g_out,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = 4;
  constexpr int kQRowsPerWarp = 2;
  constexpr int kANPerWarp = 2;
  constexpr int kNTilesKV = 4;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > 128) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;
  const int g_row = tid >> 3;
  const int g_col4 = (tid & 7) << 2;

  if constexpr (kPrefetchL2) {
    if (tid == 0) {
      const int64_t n_p = static_cast<int64_t>(L) * L;
      prefetch_l2_aligned(P, p_head_base, total_p_elems, n_p);
      if constexpr (!kRecomputeDP) {
        prefetch_l2_aligned(dP, p_head_base, total_p_elems, n_p);
      }
    }
  }

  if (tid < L) {
    if (tid == 0) {
      smem.sTok[0] = c;
      smem.sUB[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      smem.sTok[tid] = n_nodes + e;
      smem.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < 128) {
    smem.sTok[tid] = -1;
    smem.sUB[tid] = 0.0f;
  }
  __syncthreads();

  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_reg[4];
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + g_col4;
        const float4 kv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 256]));
        const float4 ukv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base + 256]));
        k_reg[i] = kv;
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = pack_bf16x4(ukv);
      } else {
        k_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
    k_sum = warp_reduce_row4_sum(k_sum);
    if (lane < 8) *reinterpret_cast<float4*>(&smem.sJA.red_kv[warp][g_col4]) = k_sum;
    __syncthreads();
    float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wk = *reinterpret_cast<const float4*>(&smem.sJA.red_kv[w][g_col4]);
      cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
      cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
    }
    cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
    cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const float4 dk4 = make_float4(__fsub_rn(k_reg[i].x, cK.x), __fsub_rn(k_reg[i].y, cK.y),
                                       __fsub_rn(k_reg[i].z, cK.z), __fsub_rn(k_reg[i].w, cK.w));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = pack_bf16x4(dk4);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  {
    float4 v_reg[4];
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * 768 + h * 32 + g_col4;
        const float4 vv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 512]));
        const float4 uvv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base + 512]));
        v_reg[i] = vv;
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = pack_bf16x4(uvv);
        if (i == 0 && g_row < 16) {
          const float4 qv  = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base]));
          const float4 uqv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base]));
          const float4 gv  = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(qv);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(uqv);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(gv);
        }
      } else {
        v_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = make_uint2(0u, 0u);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
    }
    v_sum = warp_reduce_row4_sum(v_sum);
    if (lane < 8) *reinterpret_cast<float4*>(&smem.sJA.red_kv[kWarps + warp][g_col4]) = v_sum;
    __syncthreads();
    float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wv = *reinterpret_cast<const float4*>(&smem.sJA.red_kv[kWarps + w][g_col4]);
      cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
      cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
    }
    cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
    cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const float4 dv4 = make_float4(__fsub_rn(v_reg[i].x, cV.x), __fsub_rn(v_reg[i].y, cV.y),
                                       __fsub_rn(v_reg[i].z, cV.z), __fsub_rn(v_reg[i].w, cV.w));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = pack_bf16x4(dv4);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  __syncthreads();

  float gv[kNTilesKV][4];
  float gk[kNTilesKV][4];
  #pragma unroll
  for (int nt = 0; nt < kNTilesKV; ++nt) {
    gv[nt][0] = gv[nt][1] = gv[nt][2] = gv[nt][3] = 0.0f;
    gk[nt][0] = gk[nt][1] = gk[nt][2] = gk[nt][3] = 0.0f;
  }
  float bias_acc[kKeyTiles] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int kv_m0 = warp * 16;

  for (int q_base = 0; q_base < L; q_base += 16) {
    {
      float a_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) a_acc[it][0] = a_acc[it][1] = a_acc[it][2] = a_acc[it][3] = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t auq0, auq1, auq2, auq3, aq0, aq1, aq2, aq3;
        load_frag_a_mat<32>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
        load_frag_a_mat<32>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t bk0, bk1, buk0, buk1;
          load_frag_b_nt<32>(bk0, bk1, smem.kv_u.kv.sK, j0, d0, lane);
          mma_m16n8k16_bf16(a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3],
                            auq0, auq1, auq2, auq3, bk0, bk1,
                            a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3]);
          load_frag_b_nt<32>(buk0, buk1, smem.kv_u.kv.sUK, j0, d0, lane);
          mma_m16n8k16_bf16(a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3],
                            aq0, aq1, aq2, aq3, buk0, buk1,
                            a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3]);
        }
      }
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) {
        const int j0 = (warp * kANPerWarp + it) * 8;
        const float ub0 = smem.sUB[j0 + t2 + 0];
        const float ub1 = smem.sUB[j0 + t2 + 1];
        smem.sBuf.f32[gid][j0 + t2 + 0]     = __fmaf_rn(a_acc[it][0], kInvDivisor, ub0);
        smem.sBuf.f32[gid][j0 + t2 + 1]     = __fmaf_rn(a_acc[it][1], kInvDivisor, ub1);
        smem.sBuf.f32[gid + 8][j0 + t2 + 0] = __fmaf_rn(a_acc[it][2], kInvDivisor, ub0);
        smem.sBuf.f32[gid + 8][j0 + t2 + 1] = __fmaf_rn(a_acc[it][3], kInvDivisor, ub1);
      }
    }
    __syncthreads();

    uint16_t p_reg[kQRowsPerWarp][kKeyTiles];
    uint16_t dl_reg[kQRowsPerWarp][kKeyTiles];

    if constexpr (!kRecomputeDP) {
      #pragma unroll
      for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
        const int r = warp + rr * kWarps;
        const int q_idx = q_base + r;
        if (q_idx < L) {
          const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
          float av[kKeyTiles], pv[kKeyTiles], dpv[kKeyTiles];
          float lpa = 0.0f, lpdp = 0.0f;
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            if (j < L) {
              av[t] = smem.sBuf.f32[r][j];
              pv[t] = __ldg(&P[row_off + j]);
              dpv[t] = __ldg(&dP[row_off + j]);
              lpa = __fmaf_rn(pv[t], av[t], lpa);
              lpdp = __fmaf_rn(pv[t], dpv[t], lpdp);
            } else {
              av[t] = pv[t] = dpv[t] = 0.0f;
            }
          }
          const float dot_pa = warp_reduce_sum(lpa);
          const float dot_pdp = warp_reduce_sum(lpdp);
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            float ja = 0.0f, dl = 0.0f, r_part = 0.0f;
            if (j < L) {
              const float am = __fsub_rn(av[t], dot_pa);
              const float dpm = __fsub_rn(dpv[t], dot_pdp);
              ja = __fmul_rn(pv[t], am);
              dl = __fmul_rn(pv[t], dpm);
              r_part = __fmul_rn(dpm, am);
            }
            p_reg[rr][t]  = f32_to_bf16(pv[t]);
            dl_reg[rr][t] = f32_to_bf16(dl);
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = f32_to_bf16(ja);
            smem.sBuf.f32[r][j] = r_part;
          }
        } else {
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            p_reg[rr][t] = 0;
            dl_reg[rr][t] = 0;
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = 0;
          }
        }
      }
      __syncthreads();
    } else {
      float am_reg[kQRowsPerWarp][kKeyTiles];
      #pragma unroll
      for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
        const int r = warp + rr * kWarps;
        const int q_idx = q_base + r;
        if (q_idx < L) {
          const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
          float av[kKeyTiles], pv[kKeyTiles];
          float lpa = 0.0f;
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            if (j < L) {
              av[t] = smem.sBuf.f32[r][j];
              pv[t] = __ldg(&P[row_off + j]);
              lpa = __fmaf_rn(pv[t], av[t], lpa);
            } else {
              av[t] = pv[t] = 0.0f;
            }
          }
          const float dot_pa = warp_reduce_sum(lpa);
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            const float am = (j < L) ? __fsub_rn(av[t], dot_pa) : 0.0f;
            const float ja = (j < L) ? __fmul_rn(pv[t], am) : 0.0f;
            am_reg[rr][t] = am;
            p_reg[rr][t]  = f32_to_bf16(pv[t]);
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = f32_to_bf16(ja);
          }
        } else {
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            am_reg[rr][t] = 0.0f;
            p_reg[rr][t] = 0;
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = 0;
          }
        }
      }
      __syncthreads();

      {
        float dp_acc[kANPerWarp][4];
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) dp_acc[it][0] = dp_acc[it][1] = dp_acc[it][2] = dp_acc[it][3] = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < 32; d0 += 16) {
          uint32_t ag0, ag1, ag2, ag3;
          load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
          #pragma unroll
          for (int it = 0; it < kANPerWarp; ++it) {
            const int j0 = (warp * kANPerWarp + it) * 8;
            uint32_t bv0, bv1;
            load_frag_b_nt<32>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
            mma_m16n8k16_bf16(dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3],
                              ag0, ag1, ag2, ag3, bv0, bv1,
                              dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3]);
          }
        }
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          smem.sBuf.f32[gid][j0 + t2 + 0]     = dp_acc[it][0];
          smem.sBuf.f32[gid][j0 + t2 + 1]     = dp_acc[it][1];
          smem.sBuf.f32[gid + 8][j0 + t2 + 0] = dp_acc[it][2];
          smem.sBuf.f32[gid + 8][j0 + t2 + 1] = dp_acc[it][3];
        }
      }
      __syncthreads();

      #pragma unroll
      for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
        const int r = warp + rr * kWarps;
        const int q_idx = q_base + r;
        if (q_idx < L) {
          const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
          float dpv[kKeyTiles], pv[kKeyTiles];
          float lpdp = 0.0f;
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            if (j < L) {
              dpv[t] = smem.sBuf.f32[r][j];
              pv[t]  = __ldg(&P[row_off + j]);
              lpdp = __fmaf_rn(pv[t], dpv[t], lpdp);
            } else {
              dpv[t] = pv[t] = 0.0f;
            }
          }
          const float dot_pdp = warp_reduce_sum(lpdp);
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            float dl = 0.0f, r_part = 0.0f;
            if (j < L) {
              const float dpm = __fsub_rn(dpv[t], dot_pdp);
              dl = __fmul_rn(pv[t], dpm);
              r_part = __fmul_rn(dpm, am_reg[rr][t]);
            }
            dl_reg[rr][t] = f32_to_bf16(dl);
            smem.sBuf.f32[r][j] = r_part;
          }
        } else {
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) dl_reg[rr][t] = 0;
        }
      }
      __syncthreads();
    }

    {
      float g_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) g_acc[it][0] = g_acc[it][1] = g_acc[it][2] = g_acc[it][3] = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3;
        load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t buv0, buv1;
          load_frag_b_nt<32>(buv0, buv1, smem.kv_u.kv.sUV, j0, d0, lane);
          mma_m16n8k16_bf16(g_acc[it][0], g_acc[it][1], g_acc[it][2], g_acc[it][3],
                            ag0, ag1, ag2, ag3, buv0, buv1,
                            g_acc[it][0], g_acc[it][1], g_acc[it][2], g_acc[it][3]);
        }
      }
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) {
        const int j0 = (warp * kANPerWarp + it) * 8;
        smem.sBuf.f32[gid][j0 + t2 + 0]     = __fadd_rn(smem.sBuf.f32[gid][j0 + t2 + 0],     g_acc[it][0]);
        smem.sBuf.f32[gid][j0 + t2 + 1]     = __fadd_rn(smem.sBuf.f32[gid][j0 + t2 + 1],     g_acc[it][1]);
        smem.sBuf.f32[gid + 8][j0 + t2 + 0] = __fadd_rn(smem.sBuf.f32[gid + 8][j0 + t2 + 0], g_acc[it][2]);
        smem.sBuf.f32[gid + 8][j0 + t2 + 1] = __fadd_rn(smem.sBuf.f32[gid + 8][j0 + t2 + 1], g_acc[it][3]);
      }
    }
    __syncthreads();

    uint16_t zv_reg[kQRowsPerWarp][kKeyTiles];
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float rv[kKeyTiles], pv[kKeyTiles];
        float lpr = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            rv[t] = smem.sBuf.f32[r][j];
            pv[t] = __ldg(&P[row_off + j]);
            lpr = __fmaf_rn(pv[t], rv[t], lpr);
          } else {
            rv[t] = pv[t] = 0.0f;
          }
        }
        const float dot_pr = warp_reduce_sum(lpr);
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          float zv = 0.0f;
          if (j < L) {
            zv = __fmul_rn(pv[t], __fsub_rn(rv[t], dot_pr));
            bias_acc[t] = __fadd_rn(bias_acc[t], zv);
          }
          zv_reg[rr][t] = f32_to_bf16(zv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) zv_reg[rr][t] = 0;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      #pragma unroll
      for (int t = 0; t < kKeyTiles; ++t) {
        const int j = t * 32 + lane;
        const int sc = swiz_col<128>(r, j);
        smem.sBuf.bf16.m0[r][sc] = p_reg[rr][t];
        smem.sBuf.bf16.m1[r][sc] = zv_reg[rr][t];
      }
    }
    __syncthreads();

    if (warp < 4) {
      const int d0 = warp * 8;
      float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sJA.bf16, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);

        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sUV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);
      }
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) store_pair<kOutGBf16>(grad_g_out, static_cast<int64_t>(smem.sTok[r0]) * 256 + h * 32 + d0 + t2, gg0, gg1);
      if (r1 < L) store_pair<kOutGBf16>(grad_g_out, static_cast<int64_t>(smem.sTok[r1]) * 256 + h * 32 + d0 + t2, gg2, gg3);
    }
    if (kv_m0 < L) {
      uint32_t aja0, aja1, aja2, aja3;
      load_frag_a_trans_mat<128>(aja0, aja1, aja2, aja3, smem.sJA.bf16, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = nt * 8;
        uint32_t bg0, bg1;
        load_frag_b_nn<32>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3],
                          aja0, aja1, aja2, aja3, bg0, bg1,
                          gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3]);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      #pragma unroll
      for (int t = 0; t < kKeyTiles; ++t) {
        const int j = t * 32 + lane;
        smem.sBuf.bf16.m0[r][swiz_col<128>(r, j)] = dl_reg[rr][t];
      }
    }
    __syncthreads();

    if (warp < 4) {
      const int d0 = warp * 8;
      float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gq3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sBuf.bf16.m1, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sK, k0, d0, lane);
        mma_m16n8k16_bf16(gq0, gq1, gq2, gq3, a0, a1, a2, a3, b0, b1, gq0, gq1, gq2, gq3);

        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sUK, k0, d0, lane);
        mma_m16n8k16_bf16(gq0, gq1, gq2, gq3, a0, a1, a2, a3, b0, b1, gq0, gq1, gq2, gq3);
      }
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) *reinterpret_cast<float2*>(&grad_qkv_f32[static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32 + d0 + t2]) =
          make_float2(__fmul_rn(gq0, kInvDivisor), __fmul_rn(gq1, kInvDivisor));
      if (r1 < L) *reinterpret_cast<float2*>(&grad_qkv_f32[static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32 + d0 + t2]) =
          make_float2(__fmul_rn(gq2, kInvDivisor), __fmul_rn(gq3, kInvDivisor));
    }
    if (kv_m0 < L) {
      uint32_t azv0, azv1, azv2, azv3, adl0, adl1, adl2, adl3;
      load_frag_a_trans_mat<128>(azv0, azv1, azv2, azv3, smem.sBuf.bf16.m1, 0, kv_m0, lane);
      load_frag_a_trans_mat<128>(adl0, adl1, adl2, adl3, smem.sBuf.bf16.m0, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = nt * 8;
        uint32_t bq0, bq1, buq0, buq1;
        load_frag_b_nn<32>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          azv0, azv1, azv2, azv3, bq0, bq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
        load_frag_b_nn<32>(buq0, buq1, smem.sUQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          adl0, adl1, adl2, adl3, buq0, buq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
      }
    }
    __syncthreads();

    const int next_q_base = q_base + 16;
    if (next_q_base < L) {
      if (g_row < 16) {
        const int nq = next_q_base + g_row;
        const int sc4 = swiz_col<32>(g_row, g_col4);
        if (nq < L) {
          const int64_t t = smem.sTok[nq];
          const int64_t base = t * 768 + h * 32 + g_col4;
          const float4 qv  = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base]));
          const float4 uqv = __ldg(reinterpret_cast<const float4*>(&u_qkv_f32[base]));
          const float4 gv  = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[t * 256 + h * 32 + g_col4]));
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(qv);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(uqv);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(gv);
        } else {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) smem.sJA.red[warp][t * 32 + lane] = bias_acc[t];
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = nt * 8 + t2;
      smem.kv_u.epi.gK[r0][n0 + 0] = __fmul_rn(gk[nt][0], kInvDivisor);
      smem.kv_u.epi.gK[r0][n0 + 1] = __fmul_rn(gk[nt][1], kInvDivisor);
      smem.kv_u.epi.gK[r1][n0 + 0] = __fmul_rn(gk[nt][2], kInvDivisor);
      smem.kv_u.epi.gK[r1][n0 + 1] = __fmul_rn(gk[nt][3], kInvDivisor);
      smem.kv_u.epi.gV[r0][n0 + 0] = gv[nt][0];
      smem.kv_u.epi.gV[r0][n0 + 1] = gv[nt][1];
      smem.kv_u.epi.gV[r1][n0 + 0] = gv[nt][2];
      smem.kv_u.epi.gV[r1][n0 + 1] = gv[nt][3];
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rr = g_row + i * 32;
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + g_col4;
      st_global_cs_f4(&grad_qkv_f32[base + 256], *reinterpret_cast<const float4*>(&smem.kv_u.epi.gK[rr][g_col4]));
      st_global_cs_f4(&grad_qkv_f32[base + 512], *reinterpret_cast<const float4*>(&smem.kv_u.epi.gV[rr][g_col4]));
    }
  }
  if (tid >= 1 && tid < L) {
    float sz = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sz = __fadd_rn(sz, smem.sJA.red[w][tid]);
    const int e = smem.sTok[tid] - n_nodes;
    grad_bias8[static_cast<int64_t>(e) * 8 + h] = sz;
  }
}

// =============================================================================
// PART 2A: B1-in-B2 V5 Fast q_step=32 + float4 LDG.128/STG.CS.128 for w32 & w64
// =============================================================================
struct alignas(128) B1B2FastSmem32 {
  union {
    struct {
      uint16_t sK[32][32];
      uint16_t sV[32][32];
      uint16_t sQ[32][32];
      uint16_t sG[32][32];
      B1RowBuf<32> row[32];
    } work;
    struct {
      float dK[32][32];
      float dV[32][32];
      float dQ[32][32];
    } epi;
  } u;
  float red[8][32];
  int32_t sTok[32];
};
static_assert(sizeof(B1B2FastSmem32) <= 13568, "B1B2FastSmem32 must fit 7 CTAs/SM!");

template <bool kOutBf16, bool kPrefetchL2>
__device__ __forceinline__ void c_attn_b1_b2_sm120_w32_fast_body(
    B1B2FastSmem32& smem,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ P,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kWarps = 4;
  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = min(max((row_ptr[c + 1] - row_start) + 1, 1), 32);
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const bool has_prior = (prior_dqkv_f32 != nullptr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;
  const int g_row = tid >> 3;        // 0..15
  const int g_col4 = (tid & 7) << 2; // 0, 4, ..., 28

  if constexpr (kPrefetchL2) {
    if (tid == 0) {
      prefetch_l2_aligned(P, p_head_base, total_p_elems, static_cast<int64_t>(L) * L);
    }
  }

  if (tid < L) {
    smem.sTok[tid] = (tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1]);
  } else if (tid < 32) {
    smem.sTok[tid] = -1;
  }
  __syncthreads();

  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_reg[2];
    float4 v_reg[2];
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rr = g_row + i * 16;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * 768 + h * 32 + g_col4;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base]));
        const float4 kv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 256]));
        const float4 vv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 512]));
        const float4 gv = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
        k_reg[i] = kv;
        v_reg[i] = vv;
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        *reinterpret_cast<uint2*>(&smem.u.work.sQ[rr][sc4]) = pack_bf16x4(qv);
        *reinterpret_cast<uint2*>(&smem.u.work.sG[rr][sc4]) = pack_bf16x4(gv);
      } else {
        k_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        v_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<uint2*>(&smem.u.work.sQ[rr][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.u.work.sG[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
    k_sum = warp_reduce_row4_sum(k_sum);
    v_sum = warp_reduce_row4_sum(v_sum);
    if (lane < 8) {
      *reinterpret_cast<float4*>(&smem.red[warp][g_col4]) = k_sum;
      *reinterpret_cast<float4*>(&smem.red[kWarps + warp][g_col4]) = v_sum;
    }
    __syncthreads();
    float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wk = *reinterpret_cast<const float4*>(&smem.red[w][g_col4]);
      const float4 wv = *reinterpret_cast<const float4*>(&smem.red[kWarps + w][g_col4]);
      cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
      cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
      cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
      cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
    }
    cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
    cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
    cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
    cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rr = g_row + i * 16;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const float4 dk4 = make_float4(__fsub_rn(k_reg[i].x, cK.x), __fsub_rn(k_reg[i].y, cK.y),
                                       __fsub_rn(k_reg[i].z, cK.z), __fsub_rn(k_reg[i].w, cK.w));
        const float4 dv4 = make_float4(__fsub_rn(v_reg[i].x, cV.x), __fsub_rn(v_reg[i].y, cV.y),
                                       __fsub_rn(v_reg[i].z, cV.z), __fsub_rn(v_reg[i].w, cV.w));
        *reinterpret_cast<uint2*>(&smem.u.work.sK[rr][sc4]) = pack_bf16x4(dk4);
        *reinterpret_cast<uint2*>(&smem.u.work.sV[rr][sc4]) = pack_bf16x4(dv4);
      } else {
        *reinterpret_cast<uint2*>(&smem.u.work.sK[rr][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.u.work.sV[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  __syncthreads();

  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m0 = wm * 16;
  const int n_base = wn * 16;

  {
    float dp_acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    #pragma unroll
    for (int d0 = 0; d0 < 32; d0 += 16) {
      uint32_t ag0, ag1, ag2, ag3;
      load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.u.work.sG, m0, d0, lane);
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        uint32_t bv0, bv1;
        load_frag_b_nt<32>(bv0, bv1, smem.u.work.sV, n_base + it * 8, d0, lane);
        mma_m16n8k16_bf16(dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3],
                          ag0, ag1, ag2, ag3, bv0, bv1,
                          dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3]);
      }
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int j0 = n_base + it * 8;
      smem.u.work.row[m0 + gid].dp[j0 + t2 + 0]     = dp_acc[it][0];
      smem.u.work.row[m0 + gid].dp[j0 + t2 + 1]     = dp_acc[it][1];
      smem.u.work.row[m0 + gid + 8].dp[j0 + t2 + 0] = dp_acc[it][2];
      smem.u.work.row[m0 + gid + 8].dp[j0 + t2 + 1] = dp_acc[it][3];
    }
  }
  __syncthreads();

  float bias_acc = 0.0f;
  #pragma unroll 1
  for (int rr = 0; rr < 8; ++rr) {
    const int r = warp + rr * kWarps;
    const int sl_p  = b1_row_slot<32>(r, 0);
    const int sl_dl = b1_row_slot<32>(r, 1);
    const int sc = swiz_col<32>(r, lane);
    if (r < L) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(r) * L;
      float dpv = 0.0f, pv = 0.0f;
      if (lane < L) {
        dpv = smem.u.work.row[r].dp[lane];
        pv  = __ldg(&P[row_off + lane]);
      }
      const float rdot = warp_reduce_sum(__fmul_rn(pv, dpv));
      __syncwarp(kFullMask);  // P0-3
      if (lane < L) {
        const float dl = __fmul_rn(pv, __fsub_rn(dpv, rdot));
        bias_acc = __fadd_rn(bias_acc, dl);
        smem.u.work.row[r].m[sl_p][sc]  = f32_to_bf16(pv);
        smem.u.work.row[r].m[sl_dl][sc] = f32_to_bf16(dl);
      } else {
        smem.u.work.row[r].m[sl_p][sc]  = 0;
        smem.u.work.row[r].m[sl_dl][sc] = 0;
      }
    } else {
      smem.u.work.row[r].m[sl_p][sc]  = 0;
      smem.u.work.row[r].m[sl_dl][sc] = 0;
    }
  }
  __syncthreads();

  float dq[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dk[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dv[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

  if (m0 < L) {
    for (int k0 = 0; k0 < L; k0 += 16) {
      uint32_t adl0, adl1, adl2, adl3;
      load_frag_a_b1row<32>(adl0, adl1, adl2, adl3, &smem.u.work.row[m0], 1, k0, lane);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t bk0, bk1;
        load_frag_b_nn<32>(bk0, bk1, smem.u.work.sK, k0, n_base + nt * 8, lane);
        mma_m16n8k16_bf16(dq[nt][0], dq[nt][1], dq[nt][2], dq[nt][3],
                          adl0, adl1, adl2, adl3, bk0, bk1,
                          dq[nt][0], dq[nt][1], dq[nt][2], dq[nt][3]);
      }

      uint32_t td0, td1, td2, td3, tp0, tp1, tp2, tp3;
      load_frag_a_trans_b1row<32>(td0, td1, td2, td3, &smem.u.work.row[k0], 1, m0, lane);
      load_frag_a_trans_b1row<32>(tp0, tp1, tp2, tp3, &smem.u.work.row[k0], 0, m0, lane);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t bq0, bq1, bg0, bg1;
        load_frag_b_nn<32>(bq0, bq1, smem.u.work.sQ, k0, n_base + nt * 8, lane);
        mma_m16n8k16_bf16(dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3],
                          td0, td1, td2, td3, bq0, bq1,
                          dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3]);
        load_frag_b_nn<32>(bg0, bg1, smem.u.work.sG, k0, n_base + nt * 8, lane);
        mma_m16n8k16_bf16(dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3],
                          tp0, tp1, tp2, tp3, bg0, bg1,
                          dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3]);
      }
    }
  }

  __syncthreads();
  smem.red[warp][lane] = bias_acc;
  if (m0 < L) {
    const int r0 = m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int n0 = n_base + nt * 8 + t2;
      smem.u.epi.dQ[r0][n0 + 0] = __fmul_rn(dq[nt][0], kInvDivisor);
      smem.u.epi.dQ[r0][n0 + 1] = __fmul_rn(dq[nt][1], kInvDivisor);
      smem.u.epi.dQ[r1][n0 + 0] = __fmul_rn(dq[nt][2], kInvDivisor);
      smem.u.epi.dQ[r1][n0 + 1] = __fmul_rn(dq[nt][3], kInvDivisor);
      smem.u.epi.dK[r0][n0 + 0] = __fmul_rn(dk[nt][0], kInvDivisor);
      smem.u.epi.dK[r0][n0 + 1] = __fmul_rn(dk[nt][1], kInvDivisor);
      smem.u.epi.dK[r1][n0 + 0] = __fmul_rn(dk[nt][2], kInvDivisor);
      smem.u.epi.dK[r1][n0 + 1] = __fmul_rn(dk[nt][3], kInvDivisor);
      smem.u.epi.dV[r0][n0 + 0] = dv[nt][0];
      smem.u.epi.dV[r0][n0 + 1] = dv[nt][1];
      smem.u.epi.dV[r1][n0 + 0] = dv[nt][2];
      smem.u.epi.dV[r1][n0 + 1] = dv[nt][3];
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int rr = g_row + i * 16;
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + g_col4;
      float4 vq = *reinterpret_cast<const float4*>(&smem.u.epi.dQ[rr][g_col4]);
      float4 vk = *reinterpret_cast<const float4*>(&smem.u.epi.dK[rr][g_col4]);
      float4 vv = *reinterpret_cast<const float4*>(&smem.u.epi.dV[rr][g_col4]);
      if (has_prior) {
        const float4 pq = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base]));
        const float4 pk = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base + 256]));
        const float4 pv = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base + 512]));
        vq.x = __fadd_rn(vq.x, pq.x); vq.y = __fadd_rn(vq.y, pq.y); vq.z = __fadd_rn(vq.z, pq.z); vq.w = __fadd_rn(vq.w, pq.w);
        vk.x = __fadd_rn(vk.x, pk.x); vk.y = __fadd_rn(vk.y, pk.y); vk.z = __fadd_rn(vk.z, pk.z); vk.w = __fadd_rn(vk.w, pk.w);
        vv.x = __fadd_rn(vv.x, pv.x); vv.y = __fadd_rn(vv.y, pv.y); vv.z = __fadd_rn(vv.z, pv.z); vv.w = __fadd_rn(vv.w, pv.w);
      }
      store_f4_cs<kOutBf16>(dqkv_out, base,       vq);
      store_f4_cs<kOutBf16>(dqkv_out, base + 256, vk);
      store_f4_cs<kOutBf16>(dqkv_out, base + 512, vv);
    }
  }
  if (tid >= 1 && tid < L) {
    float sd = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sd = __fadd_rn(sd, smem.red[w][tid]);
    const int e = smem.sTok[tid] - n_nodes;
    d_bias8[static_cast<int64_t>(e) * 8 + h] = sd;
  }
}

struct alignas(128) B1B2FastSmem64 {
  union {
    struct {
      uint16_t sK[64][32];
      uint16_t sV[64][32];
      uint16_t sQ[32][32];
      uint16_t sG[32][32];
      B1RowBuf<64> row[32];
    } work;
    struct {
      float dK[64][32];
      float dV[64][32];
      float dQ[32][32];
    } epi;
  } u;
  float red[8][64];
  int32_t sTok[64];
};
static_assert(sizeof(B1B2FastSmem64) <= 24320, "B1B2FastSmem64 must fit 4 CTAs/SM!");

template <bool kOutBf16, bool kPrefetchL2>
__device__ __forceinline__ void c_attn_b1_b2_sm120_w64_fast_body(
    B1B2FastSmem64& smem,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ P,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = 2;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = min(max((row_ptr[c + 1] - row_start) + 1, 1), 64);
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const bool has_prior = (prior_dqkv_f32 != nullptr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;
  const int g_row = tid >> 3;        // 0..31
  const int g_col4 = (tid & 7) << 2; // 0, 4, ..., 28

  if constexpr (kPrefetchL2) {
    if (tid == 0) {
      prefetch_l2_aligned(P, p_head_base, total_p_elems, static_cast<int64_t>(L) * L);
    }
  }

  if (tid < L) {
    smem.sTok[tid] = (tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1]);
  } else if (tid < 64) {
    smem.sTok[tid] = -1;
  }
  __syncthreads();

  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_reg[2];
    float4 v_reg[2];
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * 768 + h * 32 + g_col4;
        const float4 kv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 256]));
        const float4 vv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base + 512]));
        k_reg[i] = kv;
        v_reg[i] = vv;
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        if (i == 0) {
          const float4 qv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[base]));
          const float4 gv = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
          *reinterpret_cast<uint2*>(&smem.u.work.sQ[g_row][sc4]) = pack_bf16x4(qv);
          *reinterpret_cast<uint2*>(&smem.u.work.sG[g_row][sc4]) = pack_bf16x4(gv);
        }
      } else {
        k_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        v_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i == 0) {
          *reinterpret_cast<uint2*>(&smem.u.work.sQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.u.work.sG[g_row][sc4]) = make_uint2(0u, 0u);
        }
      }
    }
    k_sum = warp_reduce_row4_sum(k_sum);
    v_sum = warp_reduce_row4_sum(v_sum);
    if (lane < 8) {
      *reinterpret_cast<float4*>(&smem.red[warp][g_col4])      = k_sum;
      *reinterpret_cast<float4*>(&smem.red[warp][32 + g_col4]) = v_sum;
    }
    __syncthreads();
    float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wk = *reinterpret_cast<const float4*>(&smem.red[w][g_col4]);
      const float4 wv = *reinterpret_cast<const float4*>(&smem.red[w][32 + g_col4]);
      cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
      cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
      cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
      cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
    }
    cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
    cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
    cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
    cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const float4 dk4 = make_float4(__fsub_rn(k_reg[i].x, cK.x), __fsub_rn(k_reg[i].y, cK.y),
                                       __fsub_rn(k_reg[i].z, cK.z), __fsub_rn(k_reg[i].w, cK.w));
        const float4 dv4 = make_float4(__fsub_rn(v_reg[i].x, cV.x), __fsub_rn(v_reg[i].y, cV.y),
                                       __fsub_rn(v_reg[i].z, cV.z), __fsub_rn(v_reg[i].w, cV.w));
        *reinterpret_cast<uint2*>(&smem.u.work.sK[rr][sc4]) = pack_bf16x4(dk4);
        *reinterpret_cast<uint2*>(&smem.u.work.sV[rr][sc4]) = pack_bf16x4(dv4);
      } else {
        *reinterpret_cast<uint2*>(&smem.u.work.sK[rr][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.u.work.sV[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  __syncthreads();

  float dk[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dv[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dq0_0 = 0.f, dq0_1 = 0.f, dq0_2 = 0.f, dq0_3 = 0.f;
  float dq1_0 = 0.f, dq1_1 = 0.f, dq1_2 = 0.f, dq1_3 = 0.f;
  float bias_acc[2] = {0.0f, 0.0f};

  const int q_wm = warp >> 2;
  const int q_wn = warp & 3;
  const int q_m0 = q_wm * 16;
  const int q_dp_jbase = q_wn * 16;
  const int q_d0 = q_wn * 8;
  const int kv_m0 = (warp >> 1) * 16;
  const int kv_n_base = (warp & 1) * 16;

  #pragma unroll 1
  for (int q_iter = 0; q_iter < 2; ++q_iter) {
    const int q_base = q_iter * 32;
    if (q_base >= L) break;

    if (q_iter == 1) {
      const int q_idx = 32 + g_row;
      const int sc4 = swiz_col<32>(g_row, g_col4);
      if (q_idx < L) {
        const int64_t tok = smem.sTok[q_idx];
        const float4 qv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[tok * 768 + h * 32 + g_col4]));
        const float4 gv = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
        *reinterpret_cast<uint2*>(&smem.u.work.sQ[g_row][sc4]) = pack_bf16x4(qv);
        *reinterpret_cast<uint2*>(&smem.u.work.sG[g_row][sc4]) = pack_bf16x4(gv);
      } else {
        *reinterpret_cast<uint2*>(&smem.u.work.sQ[g_row][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.u.work.sG[g_row][sc4]) = make_uint2(0u, 0u);
      }
      __syncthreads();
    }

    {
      float dp_acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3;
        load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.u.work.sG, q_m0, d0, lane);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          uint32_t bv0, bv1;
          load_frag_b_nt<32>(bv0, bv1, smem.u.work.sV, q_dp_jbase + it * 8, d0, lane);
          mma_m16n8k16_bf16(dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3],
                            ag0, ag1, ag2, ag3, bv0, bv1,
                            dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3]);
        }
      }
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int j0 = q_dp_jbase + it * 8;
        smem.u.work.row[q_m0 + gid].dp[j0 + t2 + 0]     = dp_acc[it][0];
        smem.u.work.row[q_m0 + gid].dp[j0 + t2 + 1]     = dp_acc[it][1];
        smem.u.work.row[q_m0 + gid + 8].dp[j0 + t2 + 0] = dp_acc[it][2];
        smem.u.work.row[q_m0 + gid + 8].dp[j0 + t2 + 1] = dp_acc[it][3];
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      const int sl_p  = b1_row_slot<64>(r, 0);
      const int sl_dl = b1_row_slot<64>(r, 1);
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float dpv[2], pv[2];
        float lsum = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            dpv[t] = smem.u.work.row[r].dp[j];
            pv[t]  = __ldg(&P[row_off + j]);
            lsum = __fmaf_rn(pv[t], dpv[t], lsum);
          } else {
            dpv[t] = pv[t] = 0.0f;
          }
        }
        const float rdot = warp_reduce_sum(lsum);
        __syncwarp(kFullMask);  // P0-3
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<64>(r, j);
          if (j < L) {
            const float dl = __fmul_rn(pv[t], __fsub_rn(dpv[t], rdot));
            bias_acc[t] = __fadd_rn(bias_acc[t], dl);
            smem.u.work.row[r].m[sl_p][sc]  = f32_to_bf16(pv[t]);
            smem.u.work.row[r].m[sl_dl][sc] = f32_to_bf16(dl);
          } else {
            smem.u.work.row[r].m[sl_p][sc]  = 0;
            smem.u.work.row[r].m[sl_dl][sc] = 0;
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<64>(r, j);
          smem.u.work.row[r].m[sl_p][sc]  = 0;
          smem.u.work.row[r].m[sl_dl][sc] = 0;
        }
      }
    }
    __syncthreads();

    if (q_base + q_m0 < L) {
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_b1row<64>(a0, a1, a2, a3, &smem.u.work.row[q_m0], 1, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.u.work.sK, k0, q_d0, lane);
        mma_m16n8k16_bf16(q0, q1, q2, q3, a0, a1, a2, a3, b0, b1, q0, q1, q2, q3);
      }
      if (q_iter == 0) {
        dq0_0 = __fmul_rn(q0, kInvDivisor); dq0_1 = __fmul_rn(q1, kInvDivisor);
        dq0_2 = __fmul_rn(q2, kInvDivisor); dq0_3 = __fmul_rn(q3, kInvDivisor);
      } else {
        dq1_0 = __fmul_rn(q0, kInvDivisor); dq1_1 = __fmul_rn(q1, kInvDivisor);
        dq1_2 = __fmul_rn(q2, kInvDivisor); dq1_3 = __fmul_rn(q3, kInvDivisor);
      }
    }

    if (kv_m0 < L) {
      #pragma unroll
      for (int q_sub = 0; q_sub < 32; q_sub += 16) {
        if (q_base + q_sub < L) {
          uint32_t adl0, adl1, adl2, adl3, ap0, ap1, ap2, ap3;
          load_frag_a_trans_b1row<64>(adl0, adl1, adl2, adl3, &smem.u.work.row[q_sub], 1, kv_m0, lane);
          load_frag_a_trans_b1row<64>(ap0, ap1, ap2, ap3, &smem.u.work.row[q_sub], 0, kv_m0, lane);
          #pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int n0 = kv_n_base + nt * 8;
            uint32_t bq0, bq1, bg0, bg1;
            load_frag_b_nn<32>(bq0, bq1, smem.u.work.sQ, q_sub, n0, lane);
            mma_m16n8k16_bf16(dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3],
                              adl0, adl1, adl2, adl3, bq0, bq1,
                              dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3]);
            load_frag_b_nn<32>(bg0, bg1, smem.u.work.sG, q_sub, n0, lane);
            mma_m16n8k16_bf16(dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3],
                              ap0, ap1, ap2, ap3, bg0, bg1,
                              dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) smem.red[warp][t * 32 + lane] = bias_acc[t];

  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      smem.u.epi.dK[r0][n0 + 0] = __fmul_rn(dk[nt][0], kInvDivisor);
      smem.u.epi.dK[r0][n0 + 1] = __fmul_rn(dk[nt][1], kInvDivisor);
      smem.u.epi.dK[r1][n0 + 0] = __fmul_rn(dk[nt][2], kInvDivisor);
      smem.u.epi.dK[r1][n0 + 1] = __fmul_rn(dk[nt][3], kInvDivisor);
      smem.u.epi.dV[r0][n0 + 0] = dv[nt][0];
      smem.u.epi.dV[r0][n0 + 1] = dv[nt][1];
      smem.u.epi.dV[r1][n0 + 0] = dv[nt][2];
      smem.u.epi.dV[r1][n0 + 1] = dv[nt][3];
    }
  }
  {
    const int r0 = q_m0 + gid;
    const int r1 = r0 + 8;
    smem.u.epi.dQ[r0][q_d0 + t2 + 0] = dq0_0;
    smem.u.epi.dQ[r0][q_d0 + t2 + 1] = dq0_1;
    smem.u.epi.dQ[r1][q_d0 + t2 + 0] = dq0_2;
    smem.u.epi.dQ[r1][q_d0 + t2 + 1] = dq0_3;
  }
  __syncthreads();

  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int rr = g_row + i * 32;
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + g_col4;
      float4 vk = *reinterpret_cast<const float4*>(&smem.u.epi.dK[rr][g_col4]);
      float4 vv = *reinterpret_cast<const float4*>(&smem.u.epi.dV[rr][g_col4]);
      if (has_prior) {
        const float4 pk = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base + 256]));
        const float4 pv = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base + 512]));
        vk.x = __fadd_rn(vk.x, pk.x); vk.y = __fadd_rn(vk.y, pk.y); vk.z = __fadd_rn(vk.z, pk.z); vk.w = __fadd_rn(vk.w, pk.w);
        vv.x = __fadd_rn(vv.x, pv.x); vv.y = __fadd_rn(vv.y, pv.y); vv.z = __fadd_rn(vv.z, pv.z); vv.w = __fadd_rn(vv.w, pv.w);
      }
      store_f4_cs<kOutBf16>(dqkv_out, base + 256, vk);
      store_f4_cs<kOutBf16>(dqkv_out, base + 512, vv);
      if (i == 0) {
        float4 vq = *reinterpret_cast<const float4*>(&smem.u.epi.dQ[g_row][g_col4]);
        if (has_prior) {
          const float4 pq = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base]));
          vq.x = __fadd_rn(vq.x, pq.x); vq.y = __fadd_rn(vq.y, pq.y); vq.z = __fadd_rn(vq.z, pq.z); vq.w = __fadd_rn(vq.w, pq.w);
        }
        store_f4_cs<kOutBf16>(dqkv_out, base, vq);
      }
    }
  }
  if (tid >= 1 && tid < L) {
    float sd = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sd = __fadd_rn(sd, smem.red[w][tid]);
    const int e = smem.sTok[tid] - n_nodes;
    d_bias8[static_cast<int64_t>(e) * 8 + h] = sd;
  }

  if (L > 32) {
    __syncthreads();
    const int r0 = q_m0 + gid;
    const int r1 = r0 + 8;
    smem.u.epi.dQ[r0][q_d0 + t2 + 0] = dq1_0;
    smem.u.epi.dQ[r0][q_d0 + t2 + 1] = dq1_1;
    smem.u.epi.dQ[r1][q_d0 + t2 + 0] = dq1_2;
    smem.u.epi.dQ[r1][q_d0 + t2 + 1] = dq1_3;
    __syncthreads();
    const int q_idx = 32 + g_row;
    if (q_idx < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[q_idx]) * 768 + h * 32 + g_col4;
      float4 vq = *reinterpret_cast<const float4*>(&smem.u.epi.dQ[g_row][g_col4]);
      if (has_prior) {
        const float4 pq = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[base]));
        vq.x = __fadd_rn(vq.x, pq.x); vq.y = __fadd_rn(vq.y, pq.y); vq.z = __fadd_rn(vq.z, pq.z); vq.w = __fadd_rn(vq.w, pq.w);
      }
      store_f4_cs<kOutBf16>(dqkv_out, base, vq);
    }
  }
}

// =============================================================================
// PART 2B: B1-in-B2 w128 (27 KB -> 3 CTAs/SM) -- float4 LDG.128/STG.CS.128
// =============================================================================
struct alignas(128) B1B2W128Smem {
  union {
    struct {
      uint16_t sK[128][32];
      uint16_t sV[128][32];
    } kv;
    float epi[128][32];
  } kv_u;
  uint16_t sQ[16][32];
  uint16_t sG[16][32];
  union {
    B1RowBuf<128> row[16];
    float q_epi[16][32];
    float red[8][128];
    float red_kv[16][32];
  } buf;
  int32_t sTok[128];
};
static_assert(sizeof(B1B2W128Smem) <= 27648, "B1B2W128Smem must fit 3 CTAs/SM!");

template <bool kOutBf16, bool kPrefetchL2>
__device__ __forceinline__ void c_attn_b1_b2_sm120_w128_body(
    B1B2W128Smem& smem,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ P,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = 4;
  constexpr int kQRowsPerWarp = 2;
  constexpr int kDPNPerWarp = 2;
  constexpr int kNTilesKV = 4;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > 128) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const bool has_prior = (prior_dqkv_f32 != nullptr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;
  const int g_row = tid >> 3;
  const int g_col4 = (tid & 7) << 2;

  if constexpr (kPrefetchL2) {
    if (tid == 0) {
      prefetch_l2_aligned(P, p_head_base, total_p_elems, static_cast<int64_t>(L) * L);
    }
  }

  if (tid < L) {
    smem.sTok[tid] = (tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1]);
  } else if (tid < 128) {
    smem.sTok[tid] = -1;
  }
  __syncthreads();

  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_reg[4];
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      if (rr < L) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[static_cast<int64_t>(smem.sTok[rr]) * 768 + 256 + h * 32 + g_col4]));
        k_reg[i] = kv;
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
      } else {
        k_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    k_sum = warp_reduce_row4_sum(k_sum);
    if (lane < 8) *reinterpret_cast<float4*>(&smem.buf.red_kv[warp][g_col4]) = k_sum;
    __syncthreads();
    float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wk = *reinterpret_cast<const float4*>(&smem.buf.red_kv[w][g_col4]);
      cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
      cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
    }
    cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
    cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const float4 dk4 = make_float4(__fsub_rn(k_reg[i].x, cK.x), __fsub_rn(k_reg[i].y, cK.y),
                                       __fsub_rn(k_reg[i].z, cK.z), __fsub_rn(k_reg[i].w, cK.w));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = pack_bf16x4(dk4);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  {
    float4 v_reg[4];
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const float4 vv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[tok * 768 + 512 + h * 32 + g_col4]));
        v_reg[i] = vv;
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        if (i == 0 && g_row < 16) {
          const float4 qv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[tok * 768 + h * 32 + g_col4]));
          const float4 gv = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4]) = pack_bf16x4(qv);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4]) = pack_bf16x4(gv);
        }
      } else {
        v_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4]) = make_uint2(0u, 0u);
        }
      }
    }
    v_sum = warp_reduce_row4_sum(v_sum);
    if (lane < 8) *reinterpret_cast<float4*>(&smem.buf.red_kv[kWarps + warp][g_col4]) = v_sum;
    __syncthreads();
    float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wv = *reinterpret_cast<const float4*>(&smem.buf.red_kv[kWarps + w][g_col4]);
      cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
      cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
    }
    cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
    cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = g_row + i * 32;
      const int sc4 = swiz_col<32>(rr, g_col4);
      if (rr < L) {
        const float4 dv4 = make_float4(__fsub_rn(v_reg[i].x, cV.x), __fsub_rn(v_reg[i].y, cV.y),
                                       __fsub_rn(v_reg[i].z, cV.z), __fsub_rn(v_reg[i].w, cV.w));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = pack_bf16x4(dv4);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  __syncthreads();

  float dk[kNTilesKV][4];
  float dv[kNTilesKV][4];
  #pragma unroll
  for (int nt = 0; nt < kNTilesKV; ++nt) {
    dk[nt][0] = dk[nt][1] = dk[nt][2] = dk[nt][3] = 0.0f;
    dv[nt][0] = dv[nt][1] = dv[nt][2] = dv[nt][3] = 0.0f;
  }
  float bias_acc[kKeyTiles] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int kv_m0 = warp * 16;

  for (int q_base = 0; q_base < L; q_base += 16) {
    {
      float dp_acc[kDPNPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kDPNPerWarp; ++it) dp_acc[it][0] = dp_acc[it][1] = dp_acc[it][2] = dp_acc[it][3] = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3;
        load_frag_a_mat<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kDPNPerWarp; ++it) {
          const int j0 = (warp * kDPNPerWarp + it) * 8;
          uint32_t bv0, bv1;
          load_frag_b_nt<32>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
          mma_m16n8k16_bf16(dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3],
                            ag0, ag1, ag2, ag3, bv0, bv1,
                            dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3]);
        }
      }
      #pragma unroll
      for (int it = 0; it < kDPNPerWarp; ++it) {
        const int j0 = (warp * kDPNPerWarp + it) * 8;
        smem.buf.row[gid].dp[j0 + t2 + 0]     = dp_acc[it][0];
        smem.buf.row[gid].dp[j0 + t2 + 1]     = dp_acc[it][1];
        smem.buf.row[gid + 8].dp[j0 + t2 + 0] = dp_acc[it][2];
        smem.buf.row[gid + 8].dp[j0 + t2 + 1] = dp_acc[it][3];
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      const int sl_p  = b1_row_slot<128>(r, 0);
      const int sl_dl = b1_row_slot<128>(r, 1);
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float dpv[kKeyTiles], pv[kKeyTiles];
        float lsum = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            dpv[t] = smem.buf.row[r].dp[j];
            pv[t] = __ldg(&P[row_off + j]);
            lsum = __fmaf_rn(pv[t], dpv[t], lsum);
          } else {
            dpv[t] = pv[t] = 0.0f;
          }
        }
        const float rdot = warp_reduce_sum(lsum);
        __syncwarp(kFullMask);  // P0-3
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<128>(r, j);
          if (j < L) {
            const float dl = __fmul_rn(pv[t], __fsub_rn(dpv[t], rdot));
            bias_acc[t] = __fadd_rn(bias_acc[t], dl);
            smem.buf.row[r].m[sl_p][sc]  = f32_to_bf16(pv[t]);
            smem.buf.row[r].m[sl_dl][sc] = f32_to_bf16(dl);
          } else {
            smem.buf.row[r].m[sl_p][sc]  = 0;
            smem.buf.row[r].m[sl_dl][sc] = 0;
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<128>(r, j);
          smem.buf.row[r].m[sl_p][sc]  = 0;
          smem.buf.row[r].m[sl_dl][sc] = 0;
        }
      }
    }
    __syncthreads();

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    if (warp < 4) {
      const int d0 = warp * 8;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_b1row<128>(a0, a1, a2, a3, smem.buf.row, 1, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.kv_u.kv.sK, k0, d0, lane);
        mma_m16n8k16_bf16(dq0, dq1, dq2, dq3, a0, a1, a2, a3, b0, b1, dq0, dq1, dq2, dq3);
      }
      dq0 = __fmul_rn(dq0, kInvDivisor);
      dq1 = __fmul_rn(dq1, kInvDivisor);
      dq2 = __fmul_rn(dq2, kInvDivisor);
      dq3 = __fmul_rn(dq3, kInvDivisor);
    }

    if (kv_m0 < L) {
      uint32_t adl0, adl1, adl2, adl3, ap0, ap1, ap2, ap3;
      load_frag_a_trans_b1row<128>(adl0, adl1, adl2, adl3, smem.buf.row, 1, kv_m0, lane);
      load_frag_a_trans_b1row<128>(ap0, ap1, ap2, ap3, smem.buf.row, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = nt * 8;
        uint32_t bq0, bq1, bg0, bg1;
        load_frag_b_nn<32>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3],
                          adl0, adl1, adl2, adl3, bq0, bq1,
                          dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3]);
        load_frag_b_nn<32>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3],
                          ap0, ap1, ap2, ap3, bg0, bg1,
                          dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3]);
      }
    }

    __syncthreads();
    if (warp < 4) {
      const int d0 = warp * 8 + t2;
      smem.buf.q_epi[gid][d0 + 0]     = dq0;
      smem.buf.q_epi[gid][d0 + 1]     = dq1;
      smem.buf.q_epi[gid + 8][d0 + 0] = dq2;
      smem.buf.q_epi[gid + 8][d0 + 1] = dq3;
    }
    const int next_q_base = q_base + 16;
    const bool has_next = (next_q_base < L);
    if (has_next && g_row >= 16) {
      const int r = g_row - 16;
      const int nq = next_q_base + r;
      const int sc4 = swiz_col<32>(r, g_col4);
      if (nq < L) {
        const int64_t tok = smem.sTok[nq];
        const float4 qv = __ldg(reinterpret_cast<const float4*>(&qkv_f32[tok * 768 + h * 32 + g_col4]));
        const float4 gv = __ldg(reinterpret_cast<const float4*>(&grad_out_f32[tok * 256 + h * 32 + g_col4]));
        *reinterpret_cast<uint2*>(&smem.sQ[r][sc4]) = pack_bf16x4(qv);
        *reinterpret_cast<uint2*>(&smem.sG[r][sc4]) = pack_bf16x4(gv);
      } else {
        *reinterpret_cast<uint2*>(&smem.sQ[r][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.sG[r][sc4]) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();
    if (g_row < 16) {
      const int q_idx = q_base + g_row;
      if (q_idx < L) {
        const int64_t off = static_cast<int64_t>(smem.sTok[q_idx]) * 768 + h * 32 + g_col4;
        float4 vq = *reinterpret_cast<const float4*>(&smem.buf.q_epi[g_row][g_col4]);
        if (has_prior) {
          const float4 pq = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[off]));
          vq.x = __fadd_rn(vq.x, pq.x); vq.y = __fadd_rn(vq.y, pq.y); vq.z = __fadd_rn(vq.z, pq.z); vq.w = __fadd_rn(vq.w, pq.w);
        }
        store_f4_cs<kOutBf16>(dqkv_out, off, vq);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) smem.buf.red[warp][t * 32 + lane] = bias_acc[t];
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = nt * 8 + t2;
      smem.kv_u.epi[r0][n0 + 0] = __fmul_rn(dk[nt][0], kInvDivisor);
      smem.kv_u.epi[r0][n0 + 1] = __fmul_rn(dk[nt][1], kInvDivisor);
      smem.kv_u.epi[r1][n0 + 0] = __fmul_rn(dk[nt][2], kInvDivisor);
      smem.kv_u.epi[r1][n0 + 1] = __fmul_rn(dk[nt][3], kInvDivisor);
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rr = g_row + i * 32;
    if (rr < L) {
      const int64_t off = static_cast<int64_t>(smem.sTok[rr]) * 768 + 256 + h * 32 + g_col4;
      float4 vk = *reinterpret_cast<const float4*>(&smem.kv_u.epi[rr][g_col4]);
      if (has_prior) {
        const float4 pk = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[off]));
        vk.x = __fadd_rn(vk.x, pk.x); vk.y = __fadd_rn(vk.y, pk.y); vk.z = __fadd_rn(vk.z, pk.z); vk.w = __fadd_rn(vk.w, pk.w);
      }
      store_f4_cs<kOutBf16>(dqkv_out, off, vk);
    }
  }
  if (tid >= 1 && tid < L) {
    float sd = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sd = __fadd_rn(sd, smem.buf.red[w][tid]);
    const int e = smem.sTok[tid] - n_nodes;
    d_bias8[static_cast<int64_t>(e) * 8 + h] = sd;
  }
  __syncthreads();
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = nt * 8 + t2;
      smem.kv_u.epi[r0][n0 + 0] = dv[nt][0];
      smem.kv_u.epi[r0][n0 + 1] = dv[nt][1];
      smem.kv_u.epi[r1][n0 + 0] = dv[nt][2];
      smem.kv_u.epi[r1][n0 + 1] = dv[nt][3];
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rr = g_row + i * 32;
    if (rr < L) {
      const int64_t off = static_cast<int64_t>(smem.sTok[rr]) * 768 + 512 + h * 32 + g_col4;
      float4 vv = *reinterpret_cast<const float4*>(&smem.kv_u.epi[rr][g_col4]);
      if (has_prior) {
        const float4 pv = __ldg(reinterpret_cast<const float4*>(&prior_dqkv_f32[off]));
        vv.x = __fadd_rn(vv.x, pv.x); vv.y = __fadd_rn(vv.y, pv.y); vv.z = __fadd_rn(vv.z, pv.z); vv.w = __fadd_rn(vv.w, pv.w);
      }
      store_f4_cs<kOutBf16>(dqkv_out, off, vv);
    }
  }
}

#define DEFINE_B2_V5(SUFFIX, OUT_G_BF16, PREFETCH_L2, RECOMP_DP, TAG)                               \
extern "C" __global__ void __launch_bounds__(256, 4)                                                \
c_attn_b2_sm120_w32_##SUFFIX##_##TAG##_kernel(                                                      \
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,                      \
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,        \
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,    \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,                                \
    float* __restrict__ grad_bias8, int n_nodes, int start_ord, int64_t total_p_elems) {            \
  (void)dL;                                                                                         \
  __shared__ B2Sm120Smem<32> smem;                                                                  \
  c_attn_b2_sm120_w32_w64_body<32, OUT_G_BF16, PREFETCH_L2, RECOMP_DP>(                             \
      smem, qkv_f32, grad_out_f32, P, dP, u_qkv_f32, u_log_cutoff, has_u_bias != 0,                 \
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_bias8,             \
      n_nodes, start_ord, total_p_elems);                                                           \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 3)                                                \
c_attn_b2_sm120_w64_##SUFFIX##_##TAG##_kernel(                                                      \
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,                      \
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,        \
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,    \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,                                \
    float* __restrict__ grad_bias8, int n_nodes, int start_ord, int64_t total_p_elems) {            \
  (void)dL;                                                                                         \
  __shared__ B2Sm120Smem<64> smem;                                                                  \
  c_attn_b2_sm120_w32_w64_body<64, OUT_G_BF16, PREFETCH_L2, RECOMP_DP>(                             \
      smem, qkv_f32, grad_out_f32, P, dP, u_qkv_f32, u_log_cutoff, has_u_bias != 0,                 \
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_bias8,             \
      n_nodes, start_ord, total_p_elems);                                                           \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 2)                                                \
c_attn_b2_sm120_w128_##SUFFIX##_##TAG##_kernel(                                                     \
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,                      \
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,        \
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,    \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,                                \
    float* __restrict__ grad_bias8, int n_nodes, int start_ord, int64_t total_p_elems) {            \
  (void)dL;                                                                                         \
  extern __shared__ __align__(128) unsigned char smem_raw[];                                        \
  auto& smem = *reinterpret_cast<B2W128CompactSmem*>(smem_raw);                                     \
  c_attn_b2_sm120_w128_compact_body<OUT_G_BF16, PREFETCH_L2, RECOMP_DP>(                            \
      smem, qkv_f32, grad_out_f32, P, dP, u_qkv_f32, u_log_cutoff, has_u_bias != 0,                 \
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_bias8,             \
      n_nodes, start_ord, total_p_elems);                                                           \
}

DEFINE_B2_V5(f32g,  false, false, false, ldg)
DEFINE_B2_V5(f32g,  false, true,  false, tma)
DEFINE_B2_V5(f32g,  false, false, true,  rdp_ldg)
DEFINE_B2_V5(f32g,  false, true,  true,  rdp)
DEFINE_B2_V5(bf16g, true,  false, false, ldg)
DEFINE_B2_V5(bf16g, true,  true,  false, tma)
DEFINE_B2_V5(bf16g, true,  false, true,  rdp_ldg)
DEFINE_B2_V5(bf16g, true,  true,  true,  rdp)

#define DEFINE_B1B2_V5(SUFFIX, OUT_BF16, PREFETCH_L2, TAG)                                          \
extern "C" __global__ void __launch_bounds__(128, 7)                                                \
c_attn_b1_b2_sm120_w32_##SUFFIX##_##TAG##_kernel(                                                   \
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,                      \
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,                          \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8,                                       \
    int n_nodes, int start_ord, int64_t total_p_elems) {                                            \
  __shared__ B1B2FastSmem32 smem;                                                                   \
  c_attn_b1_b2_sm120_w32_fast_body<OUT_BF16, PREFETCH_L2>(                                          \
      smem, grad_out_f32, qkv_f32, P, prior_dqkv_f32,                                               \
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8,                                \
      n_nodes, start_ord, total_p_elems);                                                           \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 4)                                                \
c_attn_b1_b2_sm120_w64_##SUFFIX##_##TAG##_kernel(                                                   \
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,                      \
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,                          \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8,                                       \
    int n_nodes, int start_ord, int64_t total_p_elems) {                                            \
  __shared__ B1B2FastSmem64 smem;                                                                   \
  c_attn_b1_b2_sm120_w64_fast_body<OUT_BF16, PREFETCH_L2>(                                          \
      smem, grad_out_f32, qkv_f32, P, prior_dqkv_f32,                                               \
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8,                                \
      n_nodes, start_ord, total_p_elems);                                                           \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 3)                                                \
c_attn_b1_b2_sm120_w128_##SUFFIX##_##TAG##_kernel(                                                  \
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,                      \
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,                          \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8,                                       \
    int n_nodes, int start_ord, int64_t total_p_elems) {                                            \
  extern __shared__ __align__(128) unsigned char smem_raw[];                                        \
  auto& smem = *reinterpret_cast<B1B2W128Smem*>(smem_raw);                                          \
  c_attn_b1_b2_sm120_w128_body<OUT_BF16, PREFETCH_L2>(                                              \
      smem, grad_out_f32, qkv_f32, P, prior_dqkv_f32,                                               \
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8,                                \
      n_nodes, start_ord, total_p_elems);                                                           \
}

DEFINE_B1B2_V5(f32out,  false, false, ldg)
DEFINE_B1B2_V5(f32out,  false, true,  tma)
DEFINE_B1B2_V5(bf16out, true,  false, ldg)
DEFINE_B1B2_V5(bf16out, true,  true,  tma)

extern "C" __global__ void __launch_bounds__(256) sum_heads8_sm120_kernel(
    const float* __restrict__ in8, float* __restrict__ out, int n_edges) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_edges) return;
  const int64_t v = static_cast<int64_t>(e) * 2;
  const float4 a = reinterpret_cast<const float4*>(in8)[v + 0];
  const float4 b = reinterpret_cast<const float4*>(in8)[v + 1];
  const float s0 = __fadd_rn(__fadd_rn(a.x, a.y), __fadd_rn(a.z, a.w));
  const float s1 = __fadd_rn(__fadd_rn(b.x, b.y), __fadd_rn(b.z, b.w));
  out[e] = __fadd_rn(s0, s1);
}

#include "kernels_gen.cuh"
