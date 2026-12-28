// Pure CUDA C++17 device kernels for C-phase BF16-B2 LocalAttention (sm_120).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
//
// Design:
//   * Forward + B1 (forces): use SM120 c_sm120_attn_fwd_b1.{c_attn_fwd, c_attn_b1} +
//     exact FP32 RMSNorm (bit-for-bit identical math to unpadded_c_attention.cu) with fused BF16 saves.
//   * B2 (parameter gradients): BF16 Tensor-Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
//     for all 10 matmuls in c_attn_b2 and all 4 matmuls in c_attn_b1_b2, with FP32 accumulators,
//     FP32 softmax-Hessian reductions, exact FP32 P/dP/dL reads, BF16 token I/O, and fused
//     dqkv_b1 + dqkv_fwd -> dqkv_total_bf16 accumulation.
//   * Streaming (L > 128): exact BF16-I/O streaming Stage 1/2 (B2) and Pass 1/2 (B1-in-B2).

using int32_t = int;
using int64_t = long long;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;

constexpr float kInvDivisor = 0.1767766952966369f; // float(1.0 / sqrt(32.0))
constexpr unsigned kFullMask = 0xffffffffu;

// -----------------------------------------------------------------------------
// BF16 & FP32 helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  uint16_t out;
  asm("{ cvt.rn.bf16.f32 %0, %1; }\n" : "=h"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  // cvt.rn.bf16x2.f32 d, a, b packs a into high 16 bits, b into low 16 bits.
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
  return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val = __fadd_rn(val, __shfl_xor_sync(kFullMask, val, mask));
  }
  return val;
}

__device__ __forceinline__ float dot4_fma(const float4& a, const float4& b, float acc) {
  acc = __fmaf_rn(a.x, b.x, acc);
  acc = __fmaf_rn(a.y, b.y, acc);
  acc = __fmaf_rn(a.z, b.z, acc);
  acc = __fmaf_rn(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ float4 f4_add(const float4& a, const float4& b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_sub(const float4& a, const float4& b) {
  return make_float4(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y), __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_mul(const float4& a, const float4& b) {
  return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y), __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_scale(const float4& a, float s) {
  return make_float4(__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s), __fmul_rn(a.w, s));
}

__device__ __forceinline__ float f4_sum(const float4& a) {
  return __fadd_rn(__fadd_rn(a.x, a.y), __fadd_rn(a.z, a.w));
}

__device__ __forceinline__ uint2 f4_to_bf16x4(const float4& v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float4 bf16x4_to_f4(const uint2& v) {
  return make_float4(bf16_lo_to_f32(v.x), bf16_hi_to_f32(v.x),
                     bf16_lo_to_f32(v.y), bf16_hi_to_f32(v.y));
}

// -----------------------------------------------------------------------------
// PTX shared-memory swizzle, ldmatrix, and BF16 Tensor-Core MMA helpers
// -----------------------------------------------------------------------------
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

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
      : "=r"(addr)
      : "l"(smem_ptr));
  return addr;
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
__device__ __forceinline__ void load_frag_a(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint16_t (*mat)[kCols], int row0, int col0, int lane) {
  const int r = row0 + (lane & 15);
  const int c = col0 + ((lane >> 4) << 3);
  const int sc = swiz_chunk<kCols>(r, c >> 3) << 3;
  ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&mat[r][sc]));
}

template <int kCols>
__device__ __forceinline__ void load_frag_a_trans(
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

// =============================================================================
// 1. Attention Core B2 Tensor-Core Fused Kernel Template (w32, w64, w128)
//    sizeof(B2Smem<128>) = 49,152 B (48.0 KB) -> 2 CTAs/SM on sm_120!
// =============================================================================
template <int kMaxL>
struct alignas(16) B2Smem {
  uint16_t sK[kMaxL][32];
  uint16_t sUK[kMaxL][32];
  uint16_t sV[kMaxL][32];
  uint16_t sUV[kMaxL][32];
  uint16_t sQ[16][32];
  uint16_t sUQ[16][32];
  uint16_t sG[16][32];
  uint16_t sJA[16][kMaxL];
  union {
    float f32[16][kMaxL];
    struct {
      uint16_t m0[16][kMaxL];
      uint16_t m1[16][kMaxL];
    } bf16;
  } sBuf;
  int32_t sTok[kMaxL];
  float sUB[kMaxL];
};

template <int kMaxL, int kWarps>
__device__ __forceinline__ void c_attn_b2_tc_body(
    B2Smem<kMaxL>& smem,
    const uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ grad_out_bf16,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const uint16_t* __restrict__ u_qkv_bf16,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ grad_qkv_bf16,
    uint16_t* __restrict__ grad_g_bf16,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 16 / kWarps;
  constexpr int kANPerWarp = (kMaxL / 8) / kWarps;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (32 / kKVDimHalves) / 8;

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
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;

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

  #pragma unroll
  for (int rr = warp; rr < kMaxL; rr += kWarps) {
    const int sc = swiz_col<32>(rr, lane);
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + lane;
      smem.sK[rr][sc]  = qkv_bf16[base + 256];
      smem.sUK[rr][sc] = u_qkv_bf16[base + 256];
      smem.sV[rr][sc]  = qkv_bf16[base + 512];
      smem.sUV[rr][sc] = u_qkv_bf16[base + 512];
    } else {
      smem.sK[rr][sc] = 0;
      smem.sUK[rr][sc] = 0;
      smem.sV[rr][sc] = 0;
      smem.sUV[rr][sc] = 0;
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

  const int kv_m0 = ((kKVDimHalves == 1) ? warp : (warp >> 1)) * 16;
  const int kv_n_base = (kKVDimHalves == 1) ? 0 : ((warp & 1) * 16);

  for (int q_base = 0; q_base < L; q_base += 16) {
    #pragma unroll
    for (int r = warp; r < 16; r += kWarps) {
      const int q_idx = q_base + r;
      const int sc = swiz_col<32>(r, lane);
      if (q_idx < L) {
        const int64_t t = smem.sTok[q_idx];
        const int64_t base = t * 768 + h * 32 + lane;
        smem.sQ[r][sc]  = qkv_bf16[base];
        smem.sUQ[r][sc] = u_qkv_bf16[base];
        smem.sG[r][sc]  = grad_out_bf16[(t * 8 + h) * 32 + lane];
      } else {
        smem.sQ[r][sc] = 0;
        smem.sUQ[r][sc] = 0;
        smem.sG[r][sc] = 0;
      }
    }
    __syncthreads();

    // 1a) A = (sUQ @ sK^T + sQ @ sUK^T) * kInvDivisor + sUB -> smem.sBuf.f32
    {
      float a_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) {
        a_acc[it][0] = a_acc[it][1] = a_acc[it][2] = a_acc[it][3] = 0.0f;
      }
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t auq0, auq1, auq2, auq3;
        uint32_t aq0, aq1, aq2, aq3;
        load_frag_a<32>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
        load_frag_a<32>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t bk0, bk1, buk0, buk1;
          load_frag_b_nt<32>(bk0, bk1, smem.sK, j0, d0, lane);
          mma_m16n8k16_bf16(
              a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3],
              auq0, auq1, auq2, auq3, bk0, bk1,
              a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3]);
          load_frag_b_nt<32>(buk0, buk1, smem.sUK, j0, d0, lane);
          mma_m16n8k16_bf16(
              a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3],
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

    // 1b) Softmax-Hessian Part 1: JA -> sJA, R_part -> sBuf.f32
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float av[kKeyTiles];
        float pv[kKeyTiles];
        float dpv[kKeyTiles];
        float lpa = 0.0f, lpdp = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            av[t] = smem.sBuf.f32[r][j];
            pv[t] = P[row_off + j];
            dpv[t] = dP[row_off + j];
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
          float ja = 0.0f;
          float r_part = 0.0f;
          if (j < L) {
            ja = __fmul_rn(pv[t], __fsub_rn(av[t], dot_pa));
            const float t1 = __fsub_rn(__fmul_rn(dpv[t], av[t]), __fmul_rn(dot_pdp, av[t]));
            r_part = __fsub_rn(t1, __fmul_rn(dpv[t], dot_pa));
          }
          smem.sJA[r][swiz_col<kMaxL>(r, j)] = f32_to_bf16(ja);
          smem.sBuf.f32[r][j] = r_part;
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          smem.sJA[r][swiz_col<kMaxL>(r, j)] = 0;
        }
      }
    }
    __syncthreads();

    // 1c) GUV = sG @ sUV^T -> accumulate into sBuf.f32 (now R = R_part + GUV)
    {
      float g_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) {
        g_acc[it][0] = g_acc[it][1] = g_acc[it][2] = g_acc[it][3] = 0.0f;
      }
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3;
        load_frag_a<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t buv0, buv1;
          load_frag_b_nt<32>(buv0, buv1, smem.sUV, j0, d0, lane);
          mma_m16n8k16_bf16(
              g_acc[it][0], g_acc[it][1], g_acc[it][2], g_acc[it][3],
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

    // 1d) Softmax-Hessian Part 2: Zv, stage sP (m0) and sZv (m1)
    uint16_t p_reg[kQRowsPerWarp][kKeyTiles];
    uint16_t zv_reg[kQRowsPerWarp][kKeyTiles];
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float rv[kKeyTiles];
        float pv[kKeyTiles];
        float lpr = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            rv[t] = smem.sBuf.f32[r][j];
            pv[t] = P[row_off + j];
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
          p_reg[rr][t] = f32_to_bf16(pv[t]);
          zv_reg[rr][t] = f32_to_bf16(zv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          p_reg[rr][t] = 0;
          zv_reg[rr][t] = 0;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      #pragma unroll
      for (int t = 0; t < kKeyTiles; ++t) {
        const int j = t * 32 + lane;
        const int sc = swiz_col<kMaxL>(r, j);
        smem.sBuf.bf16.m0[r][sc] = p_reg[rr][t];
        smem.sBuf.bf16.m1[r][sc] = zv_reg[rr][t];
      }
    }
    __syncthreads();

    // 2a) grad_G = sJA @ sV + sP @ sUV
    if (warp < 4) {
      const int d0 = warp * 8;
      float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sJA, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);

        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sUV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);
      }
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) {
        const int64_t off0 = (static_cast<int64_t>(smem.sTok[r0]) * 8 + h) * 32 + d0 + t2;
        *reinterpret_cast<uint32_t*>(&grad_g_bf16[off0]) = pack_bf16x2(gg0, gg1);
      }
      if (r1 < L) {
        const int64_t off1 = (static_cast<int64_t>(smem.sTok[r1]) * 8 + h) * 32 + d0 + t2;
        *reinterpret_cast<uint32_t*>(&grad_g_bf16[off1]) = pack_bf16x2(gg2, gg3);
      }
    }

    // 2b) grad_V += sJA^T @ sG
    if (kv_m0 < L) {
      uint32_t aja0, aja1, aja2, aja3;
      load_frag_a_trans<kMaxL>(aja0, aja1, aja2, aja3, smem.sJA, 0, kv_m0, lane);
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
    }
    __syncthreads();

    // 3) Stage dL into m0 (sDL), keep sZv in m1
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const float dlv = (j < L) ? dL[row_off + j] : 0.0f;
          smem.sBuf.bf16.m0[r][swiz_col<kMaxL>(r, j)] = f32_to_bf16(dlv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          smem.sBuf.bf16.m0[r][swiz_col<kMaxL>(r, j)] = 0;
        }
      }
    }
    __syncthreads();

    // 4a) grad_Q = (sZv @ sK + sDL @ sUK) * kInvDivisor
    if (warp < 4) {
      const int d0 = warp * 8;
      float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gq3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sBuf.bf16.m1, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sK, k0, d0, lane);
        mma_m16n8k16_bf16(gq0, gq1, gq2, gq3, a0, a1, a2, a3, b0, b1, gq0, gq1, gq2, gq3);

        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sUK, k0, d0, lane);
        mma_m16n8k16_bf16(gq0, gq1, gq2, gq3, a0, a1, a2, a3, b0, b1, gq0, gq1, gq2, gq3);
      }
      gq0 = __fmul_rn(gq0, kInvDivisor);
      gq1 = __fmul_rn(gq1, kInvDivisor);
      gq2 = __fmul_rn(gq2, kInvDivisor);
      gq3 = __fmul_rn(gq3, kInvDivisor);
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) {
        const int64_t off0 = static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32 + d0 + t2;
        *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[off0]) = pack_bf16x2(gq0, gq1);
      }
      if (r1 < L) {
        const int64_t off1 = static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32 + d0 + t2;
        *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[off1]) = pack_bf16x2(gq2, gq3);
      }
    }

    // 4b) grad_K += sZv^T @ sQ + sDL^T @ sUQ
    if (kv_m0 < L) {
      uint32_t azv0, azv1, azv2, azv3;
      uint32_t adl0, adl1, adl2, adl3;
      load_frag_a_trans<kMaxL>(azv0, azv1, azv2, azv3, smem.sBuf.bf16.m1, 0, kv_m0, lane);
      load_frag_a_trans<kMaxL>(adl0, adl1, adl2, adl3, smem.sBuf.bf16.m0, 0, kv_m0, lane);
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
  }

  // Write grad_K (scaled by kInvDivisor) and grad_V
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    const bool ok0 = (r0 < L);
    const bool ok1 = (r1 < L);
    const int64_t base0 = ok0 ? (static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32) : 0;
    const int64_t base1 = ok1 ? (static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32) : 0;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      if (ok0) {
        *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[base0 + 256 + n0]) =
            pack_bf16x2(__fmul_rn(gk[nt][0], kInvDivisor), __fmul_rn(gk[nt][1], kInvDivisor));
        *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[base0 + 512 + n0]) =
            pack_bf16x2(gv[nt][0], gv[nt][1]);
      }
      if (ok1) {
        *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[base1 + 256 + n0]) =
            pack_bf16x2(__fmul_rn(gk[nt][2], kInvDivisor), __fmul_rn(gk[nt][3], kInvDivisor));
        *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[base1 + 512 + n0]) =
            pack_bf16x2(gv[nt][2], gv[nt][3]);
      }
    }
  }

  // Reduce bias_acc across warps in smem.sBuf.f32
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) {
    smem.sBuf.f32[warp][t * 32 + lane] = bias_acc[t];
  }
  __syncthreads();
  if (warp == 0) {
    #pragma unroll
    for (int t = 0; t < kKeyTiles; ++t) {
      const int j = t * 32 + lane;
      if (j >= 1 && j < L) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          sum = __fadd_rn(sum, smem.sBuf.f32[w][j]);
        }
        const int e = smem.sTok[j] - n_nodes;
        grad_bias8[static_cast<int64_t>(e) * 8 + h] = sum;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b2_tc_w32_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ grad_out_bf16,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const uint16_t* __restrict__ u_qkv_bf16,
    const float* __restrict__ u_log_cutoff,
    int has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ grad_qkv_bf16,
    uint16_t* __restrict__ grad_g_bf16,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  __shared__ B2Smem<32> smem;
  c_attn_b2_tc_body<32, 4>(
      smem, qkv_bf16, grad_out_bf16, P, dP, dL, u_qkv_bf16, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_bf16, grad_g_bf16, grad_bias8,
      n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(256, 3) c_attn_b2_tc_w64_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ grad_out_bf16,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const uint16_t* __restrict__ u_qkv_bf16,
    const float* __restrict__ u_log_cutoff,
    int has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ grad_qkv_bf16,
    uint16_t* __restrict__ grad_g_bf16,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  __shared__ B2Smem<64> smem;
  c_attn_b2_tc_body<64, 8>(
      smem, qkv_bf16, grad_out_bf16, P, dP, dL, u_qkv_bf16, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_bf16, grad_g_bf16, grad_bias8,
      n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(256, 2) c_attn_b2_tc_w128_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ grad_out_bf16,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const uint16_t* __restrict__ u_qkv_bf16,
    const float* __restrict__ u_log_cutoff,
    int has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ grad_qkv_bf16,
    uint16_t* __restrict__ grad_g_bf16,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  extern __shared__ unsigned char smem_raw[];
  auto& smem = *reinterpret_cast<B2Smem<128>*>(smem_raw);
  c_attn_b2_tc_body<128, 8>(
      smem, qkv_bf16, grad_out_bf16, P, dP, dL, u_qkv_bf16, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_bf16, grad_g_bf16, grad_bias8,
      n_nodes, start_ord);
}

// =============================================================================
// 2. Attention Core B2 Streaming Stage 1 & Stage 2 (L > 128, BF16 I/O, FP32 math)
// =============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b2_stream_stage1_bf16_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ grad_out_bf16,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const uint16_t* __restrict__ u_qkv_bf16,
    const float* __restrict__ u_log_cutoff,
    int has_u_bias_int,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ grad_qkv_bf16,
    uint16_t* __restrict__ grad_g_bf16,
    float* __restrict__ JA_buf,
    float* __restrict__ Zv_buf,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sUQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile0[32][36];
  alignas(16) __shared__ float sTile1[32][36];
  alignas(16) __shared__ float sWarpM0[16][36];
  alignas(16) __shared__ float sWarpM1[16][36];
  __shared__ int sQTok[16];
  __shared__ int sKTok[32];
  __shared__ float sUB[32];

  const bool has_u_bias = (has_u_bias_int != 0);
  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_block * 16 >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    if (t_q >= 0) {
      sQ[w4 + r][lane]  = bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
      sUQ[w4 + r][lane] = bf16_to_f32(u_qkv_bf16[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
      sG[w4 + r][lane]  = bf16_to_f32(grad_out_bf16[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane]);
    } else {
      sQ[w4 + r][lane] = sUQ[w4 + r][lane] = sG[w4 + r][lane] = 0.0f;
    }
  }
  __syncthreads();

  float sum_pa[4] = {0.f, 0.f, 0.f, 0.f};
  float sum_pdp[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sUB[tid] = 0.0f; }
        else {
          const int e = csr_edges[row_start + k_idx - 1];
          sKTok[tid] = n_nodes + e;
          sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
        }
      } else { sKTok[tid] = -1; sUB[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile0[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
      sTile1[rr][lane] = (t_k >= 0) ? bf16_to_f32(u_qkv_bf16[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    float a_r[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4  = *reinterpret_cast<const float4*>(&sTile0[lane][d]);
        const float4 ukj4 = *reinterpret_cast<const float4*>(&sTile1[lane][d]);
        a_r[0] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 0][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), ukj4, a_r[0]));
        a_r[1] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 1][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), ukj4, a_r[1]));
        a_r[2] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 2][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), ukj4, a_r[2]));
        a_r[3] = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 3][d]), kj4,
                 dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), ukj4, a_r[3]));
      }
      const float ubj = sUB[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) a_r[r] = __fmaf_rn(a_r[r], kInvDivisor, ubj);
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile0[rr][lane] = (t_v >= 0) ? bf16_to_f32(u_qkv_bf16[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane]) : 0.0f;
    }
    __syncthreads();

    if (j < L) {
      float v_r[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 uvj4 = *reinterpret_cast<const float4*>(&sTile0[lane][d]);
        v_r[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), uvj4, v_r[0]);
        v_r[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), uvj4, v_r[1]);
        v_r[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), uvj4, v_r[2]);
        v_r[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), uvj4, v_r[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          const float dpv = dP[off];
          JA_buf[off] = a_r[r];
          Zv_buf[off] = v_r[r];
          sum_pa[r]  = __fmaf_rn(pv, a_r[r], sum_pa[r]);
          sum_pdp[r] = __fmaf_rn(pv, dpv, sum_pdp[r]);
        }
      }
    }
    __syncthreads();
  }

  float dot_pa[4], dot_pdp[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    dot_pa[r]  = warp_reduce_sum(sum_pa[r]);
    dot_pdp[r] = warp_reduce_sum(sum_pdp[r]);
  }

  float sum_pr[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    const int j = tile_base + lane;
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv  = P[off];
          const float dpv = dP[off];
          const float av  = JA_buf[off];
          const float guv = Zv_buf[off];
          const float ja  = __fmul_rn(pv, __fsub_rn(av, dot_pa[r]));
          const float term1 = __fsub_rn(__fmul_rn(dpv, av), __fmul_rn(dot_pdp[r], av));
          const float rv = __fadd_rn(__fsub_rn(term1, __fmul_rn(dpv, dot_pa[r])), guv);
          JA_buf[off] = ja;
          Zv_buf[off] = rv;
          sum_pr[r] = __fmaf_rn(pv, rv, sum_pr[r]);
        }
      }
    }
  }
  float dot_pr[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) dot_pr[r] = warp_reduce_sum(sum_pr[r]);

  float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
  float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();

    const int j = tile_base + lane;
    float ja_r[4] = {0.f, 0.f, 0.f, 0.f};
    float pv_r[4] = {0.f, 0.f, 0.f, 0.f};
    float zs_r[4] = {0.f, 0.f, 0.f, 0.f};
    float ds_r[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          const float ja = JA_buf[off];
          const float rv = Zv_buf[off];
          const float zv = __fmul_rn(pv, __fsub_rn(rv, dot_pr[r]));
          Zv_buf[off] = zv;
          ja_r[r] = ja;
          pv_r[r] = pv;
          zs_r[r] = __fmul_rn(zv, kInvDivisor);
          ds_r[r] = __fmul_rn(dL[off], kInvDivisor);
        }
      }
    }

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile0[rr][lane] = (t_v >= 0) ? bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane]) : 0.0f;
      sTile1[rr][lane] = (t_v >= 0) ? bf16_to_f32(u_qkv_bf16[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane]) : 0.0f;
    }
    sWarpM0[w4 + 0][lane] = ja_r[0]; sWarpM0[w4 + 1][lane] = ja_r[1];
    sWarpM0[w4 + 2][lane] = ja_r[2]; sWarpM0[w4 + 3][lane] = ja_r[3];
    sWarpM1[w4 + 0][lane] = pv_r[0]; sWarpM1[w4 + 1][lane] = pv_r[1];
    sWarpM1[w4 + 2][lane] = pv_r[2]; sWarpM1[w4 + 3][lane] = pv_r[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 v4  = make_float4(sTile0[col+0][lane], sTile0[col+1][lane], sTile0[col+2][lane], sTile0[col+3][lane]);
      const float4 uv4 = make_float4(sTile1[col+0][lane], sTile1[col+1][lane], sTile1[col+2][lane], sTile1[col+3][lane]);
      gg0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 0][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 0][col]), uv4, gg0));
      gg1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 1][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 1][col]), uv4, gg1));
      gg2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 2][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 2][col]), uv4, gg2));
      gg3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 3][col]), v4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 3][col]), uv4, gg3));
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile0[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
      sTile1[rr][lane] = (t_k >= 0) ? bf16_to_f32(u_qkv_bf16[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
    }
    sWarpM0[w4 + 0][lane] = zs_r[0]; sWarpM0[w4 + 1][lane] = zs_r[1];
    sWarpM0[w4 + 2][lane] = zs_r[2]; sWarpM0[w4 + 3][lane] = zs_r[3];
    sWarpM1[w4 + 0][lane] = ds_r[0]; sWarpM1[w4 + 1][lane] = ds_r[1];
    sWarpM1[w4 + 2][lane] = ds_r[2]; sWarpM1[w4 + 3][lane] = ds_r[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 k4  = make_float4(sTile0[col+0][lane], sTile0[col+1][lane], sTile0[col+2][lane], sTile0[col+3][lane]);
      const float4 uk4 = make_float4(sTile1[col+0][lane], sTile1[col+1][lane], sTile1[col+2][lane], sTile1[col+3][lane]);
      gq0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 0][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 0][col]), uk4, gq0));
      gq1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 1][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 1][col]), uk4, gq1));
      gq2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 2][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 2][col]), uk4, gq2));
      gq3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 3][col]), k4,
            dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 3][col]), uk4, gq3));
    }
    __syncthreads();
  }

  const float ggs[4] = {gg0, gg1, gg2, gg3};
  const float gqs[4] = {gq0, gq1, gq2, gq3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    if (t_q >= 0) {
      grad_g_bf16[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane] = f32_to_bf16(ggs[r]);
      grad_qkv_bf16[static_cast<int64_t>(t_q) * 768 + h * 32 + lane] = f32_to_bf16(gqs[r]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 3) c_attn_b2_stream_stage2_bf16_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ grad_out_bf16,
    const float* __restrict__ dL,
    const uint16_t* __restrict__ u_qkv_bf16,
    const float* __restrict__ JA_buf,
    const float* __restrict__ Zv_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ grad_qkv_bf16,
    float* __restrict__ grad_bias8,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sUQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sTileZs[32][36];
  alignas(16) __shared__ float sTileDS[32][36];
  alignas(16) __shared__ float sTileJA[32][36];
  __shared__ float sBiasAcc[4][33];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[32];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float2 gk0 = make_float2(0.f, 0.f), gk1 = make_float2(0.f, 0.f);
  float2 gk2 = make_float2(0.f, 0.f), gk3 = make_float2(0.f, 0.f);
  float2 gv0 = make_float2(0.f, 0.f), gv1 = make_float2(0.f, 0.f);
  float2 gv2 = make_float2(0.f, 0.f), gv3 = make_float2(0.f, 0.f);

  const int j_col = j_base + lane;
  float bias_acc = 0.0f;

  for (int i_base = 0; i_base < L; i_base += 32) {
    if (tid < 32) {
      const int q_idx = i_base + tid;
      sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int i_row = i_base + rr;
      const int t_q = sQTok[rr];
      if (t_q >= 0) {
        sQ[rr][lane]  = bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
        sUQ[rr][lane] = bf16_to_f32(u_qkv_bf16[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
        sG[rr][lane]  = bf16_to_f32(grad_out_bf16[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane]);
      } else {
        sQ[rr][lane] = sUQ[rr][lane] = sG[rr][lane] = 0.0f;
      }
      if (i_row < L && j_col < L) {
        const int64_t m_off = p_head_base + static_cast<int64_t>(i_row) * L + j_col;
        const float zv = Zv_buf[m_off];
        bias_acc = __fadd_rn(bias_acc, zv);
        sTileZs[rr][lane] = __fmul_rn(zv, kInvDivisor);
        sTileDS[rr][lane] = __fmul_rn(dL[m_off], kInvDivisor);
        sTileJA[rr][lane] = JA_buf[m_off];
      } else {
        sTileZs[rr][lane] = sTileDS[rr][lane] = sTileJA[rr][lane] = 0.0f;
      }
    }
    __syncthreads();

    const int q_cnt = (i_base + 32 <= L) ? 32 : (L - i_base);
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 uq2 = *reinterpret_cast<const float2*>(&sUQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 zs4 = *reinterpret_cast<const float4*>(&sTileZs[ii][sub_j * 4]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sTileDS[ii][sub_j * 4]);
      const float4 ja4 = *reinterpret_cast<const float4*>(&sTileJA[ii][sub_j * 4]);

      gk0.x = __fmaf_rn(zs4.x, q2.x, __fmaf_rn(ds4.x, uq2.x, gk0.x));
      gk0.y = __fmaf_rn(zs4.x, q2.y, __fmaf_rn(ds4.x, uq2.y, gk0.y));
      gk1.x = __fmaf_rn(zs4.y, q2.x, __fmaf_rn(ds4.y, uq2.x, gk1.x));
      gk1.y = __fmaf_rn(zs4.y, q2.y, __fmaf_rn(ds4.y, uq2.y, gk1.y));
      gk2.x = __fmaf_rn(zs4.z, q2.x, __fmaf_rn(ds4.z, uq2.x, gk2.x));
      gk2.y = __fmaf_rn(zs4.z, q2.y, __fmaf_rn(ds4.z, uq2.y, gk2.y));
      gk3.x = __fmaf_rn(zs4.w, q2.x, __fmaf_rn(ds4.w, uq2.x, gk3.x));
      gk3.y = __fmaf_rn(zs4.w, q2.y, __fmaf_rn(ds4.w, uq2.y, gk3.y));

      gv0.x = __fmaf_rn(ja4.x, g2.x, gv0.x); gv0.y = __fmaf_rn(ja4.x, g2.y, gv0.y);
      gv1.x = __fmaf_rn(ja4.y, g2.x, gv1.x); gv1.y = __fmaf_rn(ja4.y, g2.y, gv1.y);
      gv2.x = __fmaf_rn(ja4.z, g2.x, gv2.x); gv2.y = __fmaf_rn(ja4.z, g2.y, gv2.y);
      gv3.x = __fmaf_rn(ja4.w, g2.x, gv3.x); gv3.y = __fmaf_rn(ja4.w, g2.y, gv3.y);
    }
    __syncthreads();
  }

  sBiasAcc[warp][lane] = bias_acc;
  __syncthreads();
  if (warp == 0 && j_col < L && sKEdge[lane] >= 0) {
    const float bsum = __fadd_rn(
        __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]),
        __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]));
    grad_bias8[static_cast<int64_t>(sKEdge[lane]) * 8 + h] = bsum;
  }

  const float2 gks[4] = {gk0, gk1, gk2, gk3};
  const float2 gvs[4] = {gv0, gv1, gv2, gv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int k_local = sub_j * 4 + r;
    if (j_base + k_local < L) {
      const int64_t base = static_cast<int64_t>(sKTok[k_local]) * 768 + h * 32 + sub_d;
      *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[base + 256]) = pack_bf16x2(gks[r].x, gks[r].y);
      *reinterpret_cast<uint32_t*>(&grad_qkv_bf16[base + 512]) = pack_bf16x2(gvs[r].x, gvs[r].y);
    }
  }
}

// =============================================================================
// 3. Attention Core B1-in-B2 Tensor-Core Fused Kernel Template (w32, w64, w128)
//    + Streaming Pass 1/2 (L > 128), with fused + prior_dqkv_bf16
// =============================================================================
template <int kMaxL>
struct alignas(16) B1B2Smem {
  uint16_t sK[kMaxL][32];
  uint16_t sV[kMaxL][32];
  uint16_t sQ[16][32];
  uint16_t sG[16][32];
  union {
    float f32[16][kMaxL];
    struct {
      uint16_t m0[16][kMaxL]; // sP
      uint16_t m1[16][kMaxL]; // sDL
    } bf16;
  } sBuf;
  int32_t sTok[kMaxL];
};

template <int kMaxL, int kWarps>
__device__ __forceinline__ void c_attn_b1_b2_tc_body(
    B1B2Smem<kMaxL>& smem,
    const uint16_t* __restrict__ grad_out_bf16,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ P,
    const uint16_t* __restrict__ prior_dqkv_bf16,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ dqkv_out_bf16,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 16 / kWarps;
  constexpr int kANPerWarp = (kMaxL / 8) / kWarps;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (32 / kKVDimHalves) / 8;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;
  const bool has_prior = (prior_dqkv_bf16 != nullptr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;

  if (tid < L) {
    if (tid == 0) {
      smem.sTok[0] = c;
    } else {
      smem.sTok[tid] = n_nodes + csr_edges[row_start + tid - 1];
    }
  } else if (tid < kMaxL) {
    smem.sTok[tid] = -1;
  }
  __syncthreads();

  #pragma unroll
  for (int rr = warp; rr < kMaxL; rr += kWarps) {
    const int sc = swiz_col<32>(rr, lane);
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + lane;
      smem.sK[rr][sc] = qkv_bf16[base + 256];
      smem.sV[rr][sc] = qkv_bf16[base + 512];
    } else {
      smem.sK[rr][sc] = 0;
      smem.sV[rr][sc] = 0;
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
  float bias_acc[kKeyTiles];
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) bias_acc[t] = 0.0f;

  const int kv_m0 = ((kKVDimHalves == 1) ? warp : (warp >> 1)) * 16;
  const int kv_n_base = (kKVDimHalves == 1) ? 0 : ((warp & 1) * 16);

  for (int q_base = 0; q_base < L; q_base += 16) {
    #pragma unroll
    for (int r = warp; r < 16; r += kWarps) {
      const int q_idx = q_base + r;
      const int sc = swiz_col<32>(r, lane);
      if (q_idx < L) {
        const int64_t t = smem.sTok[q_idx];
        smem.sQ[r][sc] = qkv_bf16[t * 768 + h * 32 + lane];
        smem.sG[r][sc] = grad_out_bf16[(t * 8 + h) * 32 + lane];
      } else {
        smem.sQ[r][sc] = 0;
        smem.sG[r][sc] = 0;
      }
    }
    __syncthreads();

    // 1) dP = sG @ sV^T
    {
      float dp_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) {
        dp_acc[it][0] = dp_acc[it][1] = dp_acc[it][2] = dp_acc[it][3] = 0.0f;
      }
      #pragma unroll
      for (int d0 = 0; d0 < 32; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3;
        load_frag_a<32>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t bv0, bv1;
          load_frag_b_nt<32>(bv0, bv1, smem.sV, j0, d0, lane);
          mma_m16n8k16_bf16(
              dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3],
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

    // 2) Softmax VJP in FP32 -> stage sP (m0) and sDL (m1)
    uint16_t p_reg[kQRowsPerWarp][kKeyTiles];
    uint16_t dl_reg[kQRowsPerWarp][kKeyTiles];
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float dpv[kKeyTiles];
        float pv[kKeyTiles];
        float lsum = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            dpv[t] = smem.sBuf.f32[r][j];
            pv[t] = P[row_off + j];
            lsum = __fmaf_rn(pv[t], dpv[t], lsum);
          } else {
            dpv[t] = pv[t] = 0.0f;
          }
        }
        const float rdot = warp_reduce_sum(lsum);
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          float dl = 0.0f;
          if (j < L) {
            dl = __fmul_rn(pv[t], __fsub_rn(dpv[t], rdot));
            bias_acc[t] = __fadd_rn(bias_acc[t], dl);
          }
          p_reg[rr][t] = f32_to_bf16(pv[t]);
          dl_reg[rr][t] = f32_to_bf16(dl);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          p_reg[rr][t] = 0;
          dl_reg[rr][t] = 0;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      #pragma unroll
      for (int t = 0; t < kKeyTiles; ++t) {
        const int j = t * 32 + lane;
        const int sc = swiz_col<kMaxL>(r, j);
        smem.sBuf.bf16.m0[r][sc] = p_reg[rr][t];
        smem.sBuf.bf16.m1[r][sc] = dl_reg[rr][t];
      }
    }
    __syncthreads();

    // 3) dQ = (sDL @ sK) * kInvDivisor + prior_dq
    if (warp < 4) {
      const int d0 = warp * 8;
      float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sBuf.bf16.m1, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sK, k0, d0, lane);
        mma_m16n8k16_bf16(dq0, dq1, dq2, dq3, a0, a1, a2, a3, b0, b1, dq0, dq1, dq2, dq3);
      }
      dq0 = __fmul_rn(dq0, kInvDivisor);
      dq1 = __fmul_rn(dq1, kInvDivisor);
      dq2 = __fmul_rn(dq2, kInvDivisor);
      dq3 = __fmul_rn(dq3, kInvDivisor);
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) {
        const int64_t off0 = static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32 + d0 + t2;
        if (has_prior) {
          const uint32_t pr = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[off0]);
          dq0 = __fadd_rn(dq0, bf16_lo_to_f32(pr));
          dq1 = __fadd_rn(dq1, bf16_hi_to_f32(pr));
        }
        *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[off0]) = pack_bf16x2(dq0, dq1);
      }
      if (r1 < L) {
        const int64_t off1 = static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32 + d0 + t2;
        if (has_prior) {
          const uint32_t pr = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[off1]);
          dq2 = __fadd_rn(dq2, bf16_lo_to_f32(pr));
          dq3 = __fadd_rn(dq3, bf16_hi_to_f32(pr));
        }
        *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[off1]) = pack_bf16x2(dq2, dq3);
      }
    }

    // 4) dK += sDL^T @ sQ, dV += sP^T @ sG
    if (kv_m0 < L) {
      uint32_t adl0, adl1, adl2, adl3;
      uint32_t ap0, ap1, ap2, ap3;
      load_frag_a_trans<kMaxL>(adl0, adl1, adl2, adl3, smem.sBuf.bf16.m1, 0, kv_m0, lane);
      load_frag_a_trans<kMaxL>(ap0, ap1, ap2, ap3, smem.sBuf.bf16.m0, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = kv_n_base + nt * 8;
        uint32_t bq0, bq1, bg0, bg1;
        load_frag_b_nn<32>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(
            dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3],
            adl0, adl1, adl2, adl3, bq0, bq1,
            dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3]);
        load_frag_b_nn<32>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(
            dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3],
            ap0, ap1, ap2, ap3, bg0, bg1,
            dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3]);
      }
    }
    __syncthreads();
  }

  // Write dK * kInvDivisor (+ prior) and dV (+ prior)
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    const bool ok0 = (r0 < L);
    const bool ok1 = (r1 < L);
    const int64_t base0 = ok0 ? (static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32) : 0;
    const int64_t base1 = ok1 ? (static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32) : 0;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      if (ok0) {
        float k0 = __fmul_rn(dk[nt][0], kInvDivisor);
        float k1 = __fmul_rn(dk[nt][1], kInvDivisor);
        float v0 = dv[nt][0];
        float v1 = dv[nt][1];
        if (has_prior) {
          const uint32_t pk = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[base0 + 256 + n0]);
          const uint32_t pv = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[base0 + 512 + n0]);
          k0 = __fadd_rn(k0, bf16_lo_to_f32(pk)); k1 = __fadd_rn(k1, bf16_hi_to_f32(pk));
          v0 = __fadd_rn(v0, bf16_lo_to_f32(pv)); v1 = __fadd_rn(v1, bf16_hi_to_f32(pv));
        }
        *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[base0 + 256 + n0]) = pack_bf16x2(k0, k1);
        *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[base0 + 512 + n0]) = pack_bf16x2(v0, v1);
      }
      if (ok1) {
        float k2 = __fmul_rn(dk[nt][2], kInvDivisor);
        float k3 = __fmul_rn(dk[nt][3], kInvDivisor);
        float v2 = dv[nt][2];
        float v3 = dv[nt][3];
        if (has_prior) {
          const uint32_t pk = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[base1 + 256 + n0]);
          const uint32_t pv = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[base1 + 512 + n0]);
          k2 = __fadd_rn(k2, bf16_lo_to_f32(pk)); k3 = __fadd_rn(k3, bf16_hi_to_f32(pk));
          v2 = __fadd_rn(v2, bf16_lo_to_f32(pv)); v3 = __fadd_rn(v3, bf16_hi_to_f32(pv));
        }
        *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[base1 + 256 + n0]) = pack_bf16x2(k2, k3);
        *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[base1 + 512 + n0]) = pack_bf16x2(v2, v3);
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) {
    smem.sBuf.f32[warp][t * 32 + lane] = bias_acc[t];
  }
  __syncthreads();
  if (warp == 0) {
    #pragma unroll
    for (int t = 0; t < kKeyTiles; ++t) {
      const int j = t * 32 + lane;
      if (j >= 1 && j < L) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          sum = __fadd_rn(sum, smem.sBuf.f32[w][j]);
        }
        const int e = smem.sTok[j] - n_nodes;
        d_bias8[static_cast<int64_t>(e) * 8 + h] = sum;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) c_attn_b1_b2_tc_w32_kernel(
    const uint16_t* __restrict__ grad_out_bf16,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ P,
    const uint16_t* __restrict__ prior_dqkv_bf16,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ dqkv_out_bf16,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  __shared__ B1B2Smem<32> smem;
  c_attn_b1_b2_tc_body<32, 4>(
      smem, grad_out_bf16, qkv_bf16, P, prior_dqkv_bf16,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out_bf16, d_bias8, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(256, 4) c_attn_b1_b2_tc_w64_kernel(
    const uint16_t* __restrict__ grad_out_bf16,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ P,
    const uint16_t* __restrict__ prior_dqkv_bf16,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ dqkv_out_bf16,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  __shared__ B1B2Smem<64> smem;
  c_attn_b1_b2_tc_body<64, 8>(
      smem, grad_out_bf16, qkv_bf16, P, prior_dqkv_bf16,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out_bf16, d_bias8, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(256, 3) c_attn_b1_b2_tc_w128_kernel(
    const uint16_t* __restrict__ grad_out_bf16,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ P,
    const uint16_t* __restrict__ prior_dqkv_bf16,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ dqkv_out_bf16,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  __shared__ B1B2Smem<128> smem;
  c_attn_b1_b2_tc_body<128, 8>(
      smem, grad_out_bf16, qkv_bf16, P, prior_dqkv_bf16,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out_bf16, d_bias8, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 5) c_attn_b1_b2_stream_pass1_bf16_kernel(
    const uint16_t* __restrict__ grad_out_bf16,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ P,
    const uint16_t* __restrict__ prior_dqkv_bf16,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ dqkv_out_bf16,
    float* __restrict__ dL_buf,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpDS[16][36];
  __shared__ int sQTok[16];
  __shared__ int sKTok[32];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (q_block * 16 >= L) return;

  const bool has_prior = (prior_dqkv_bf16 != nullptr);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sG[w4 + r][lane] = (t_q >= 0) ? bf16_to_f32(grad_out_bf16[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane]) : 0.0f;
  }
  __syncthreads();

  float ldot[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int v_idx = tile_base + tid;
      sKTok[tid] = (v_idx < L) ? ((v_idx == 0) ? c : (n_nodes + csr_edges[row_start + v_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane] = (t_v >= 0) ? bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane]) : 0.0f;
    }
    __syncthreads();

    const int j = tile_base + lane;
    if (j < L) {
      float p[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 vj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        p[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, p[0]);
        p[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, p[1]);
        p[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, p[2]);
        p[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, p[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          ldot[r] = __fmaf_rn(pv, p[r], ldot[r]);
          dL_buf[off] = p[r];
        }
      }
    }
    __syncthreads();
  }

  float rdot[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) rdot[r] = warp_reduce_sum(ldot[r]);

  float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane]) : 0.0f;
    }

    const int j = tile_base + lane;
    float ds_lane[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float pv = P[off];
          const float dpv = dL_buf[off];
          const float dl = __fmul_rn(pv, __fsub_rn(dpv, rdot[r]));
          dL_buf[off] = dl;
          ds_lane[r] = __fmul_rn(dl, kInvDivisor);
        }
      }
    }
    sWarpDS[w4 + 0][lane] = ds_lane[0];
    sWarpDS[w4 + 1][lane] = ds_lane[1];
    sWarpDS[w4 + 2][lane] = ds_lane[2];
    sWarpDS[w4 + 3][lane] = ds_lane[3];
    __syncthreads();

    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 k4 = make_float4(sTile[col+0][lane], sTile[col+1][lane], sTile[col+2][lane], sTile[col+3][lane]);
      dq0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpDS[w4 + 0][col]), k4, dq0);
      dq1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpDS[w4 + 1][col]), k4, dq1);
      dq2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpDS[w4 + 2][col]), k4, dq2);
      dq3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpDS[w4 + 3][col]), k4, dq3);
    }
    __syncthreads();
  }

  const float dqs[4] = {dq0, dq1, dq2, dq3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    if (t_q >= 0) {
      const int64_t off = static_cast<int64_t>(t_q) * 768 + h * 32 + lane;
      float v = dqs[r];
      if (has_prior) v = __fadd_rn(v, bf16_to_f32(prior_dqkv_bf16[off]));
      dqkv_out_bf16[off] = f32_to_bf16(v);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 5) c_attn_b1_b2_stream_pass2_bf16_kernel(
    const uint16_t* __restrict__ grad_out_bf16,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ P,
    const float* __restrict__ dL_buf,
    const uint16_t* __restrict__ prior_dqkv_bf16,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    uint16_t* __restrict__ dqkv_out_bf16,
    float* __restrict__ d_bias8,
    int n_nodes,
    int start_ord) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sTileP[32][36];
  alignas(16) __shared__ float sTileDS[32][36];
  __shared__ float sBiasAcc[4][33];
  __shared__ int sKTok[32];
  __shared__ int sKEdge[32];
  __shared__ int sQTok[32];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (j_base >= L) return;

  const bool has_prior = (prior_dqkv_bf16 != nullptr);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_j = tid >> 4;
  const int sub_d = (tid & 15) << 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;

  if (tid < 32) {
    const int k_idx = j_base + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);

  const int j_col = j_base + lane;
  float bias_acc = 0.0f;

  for (int i_base = 0; i_base < L; i_base += 32) {
    if (tid < 32) {
      const int q_idx = i_base + tid;
      sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
    }
    __syncthreads();

    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int i_row = i_base + rr;
      const int t_q = sQTok[rr];
      if (t_q >= 0) {
        sQ[rr][lane] = bf16_to_f32(qkv_bf16[static_cast<int64_t>(t_q) * 768 + h * 32 + lane]);
        sG[rr][lane] = bf16_to_f32(grad_out_bf16[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane]);
      } else {
        sQ[rr][lane] = sG[rr][lane] = 0.0f;
      }
      if (i_row < L && j_col < L) {
        const int64_t m_off = p_head_base + static_cast<int64_t>(i_row) * L + j_col;
        const float dl = dL_buf[m_off];
        bias_acc = __fadd_rn(bias_acc, dl);
        sTileP[rr][lane] = P[m_off];
        sTileDS[rr][lane] = __fmul_rn(dl, kInvDivisor);
      } else {
        sTileP[rr][lane] = sTileDS[rr][lane] = 0.0f;
      }
    }
    __syncthreads();

    const int q_cnt = (i_base + 32 <= L) ? 32 : (L - i_base);
    for (int ii = 0; ii < q_cnt; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sTileDS[ii][sub_j * 4]);
      const float4 p4  = *reinterpret_cast<const float4*>(&sTileP[ii][sub_j * 4]);

      dk0.x = __fmaf_rn(ds4.x, q2.x, dk0.x); dk0.y = __fmaf_rn(ds4.x, q2.y, dk0.y);
      dk1.x = __fmaf_rn(ds4.y, q2.x, dk1.x); dk1.y = __fmaf_rn(ds4.y, q2.y, dk1.y);
      dk2.x = __fmaf_rn(ds4.z, q2.x, dk2.x); dk2.y = __fmaf_rn(ds4.z, q2.y, dk2.y);
      dk3.x = __fmaf_rn(ds4.w, q2.x, dk3.x); dk3.y = __fmaf_rn(ds4.w, q2.y, dk3.y);

      dv0.x = __fmaf_rn(p4.x, g2.x, dv0.x);  dv0.y = __fmaf_rn(p4.x, g2.y, dv0.y);
      dv1.x = __fmaf_rn(p4.y, g2.x, dv1.x);  dv1.y = __fmaf_rn(p4.y, g2.y, dv1.y);
      dv2.x = __fmaf_rn(p4.z, g2.x, dv2.x);  dv2.y = __fmaf_rn(p4.z, g2.y, dv2.y);
      dv3.x = __fmaf_rn(p4.w, g2.x, dv3.x);  dv3.y = __fmaf_rn(p4.w, g2.y, dv3.y);
    }
    __syncthreads();
  }

  sBiasAcc[warp][lane] = bias_acc;
  __syncthreads();
  if (warp == 0 && j_col < L && sKEdge[lane] >= 0) {
    const float bsum = __fadd_rn(
        __fadd_rn(sBiasAcc[0][lane], sBiasAcc[1][lane]),
        __fadd_rn(sBiasAcc[2][lane], sBiasAcc[3][lane]));
    d_bias8[static_cast<int64_t>(sKEdge[lane]) * 8 + h] = bsum;
  }

  const float2 dks[4] = {dk0, dk1, dk2, dk3};
  const float2 dvs[4] = {dv0, dv1, dv2, dv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int k_local = sub_j * 4 + r;
    if (j_base + k_local < L) {
      const int64_t base = static_cast<int64_t>(sKTok[k_local]) * 768 + h * 32 + sub_d;
      float k0 = dks[r].x, k1 = dks[r].y;
      float v0 = dvs[r].x, v1 = dvs[r].y;
      if (has_prior) {
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[base + 256]);
        const uint32_t pv = *reinterpret_cast<const uint32_t*>(&prior_dqkv_bf16[base + 512]);
        k0 = __fadd_rn(k0, bf16_lo_to_f32(pk)); k1 = __fadd_rn(k1, bf16_hi_to_f32(pk));
        v0 = __fadd_rn(v0, bf16_lo_to_f32(pv)); v1 = __fadd_rn(v1, bf16_hi_to_f32(pv));
      }
      *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[base + 256]) = pack_bf16x2(k0, k1);
      *reinterpret_cast<uint32_t*>(&dqkv_out_bf16[base + 512]) = pack_bf16x2(v0, v1);
    }
  }
}

// =============================================================================
// 4. Exact FP32 RMSNorm+Join / Split B1 / Split B2 (with fused BF16 saves/I/O)
//    Bit-for-bit identical FP32 forward & B1 math vs unpadded_c_attention.cu
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void c_rms_join_fwd_f32_and_bf16_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4,
    float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float eps) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;
  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];

  const float4* src = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * 64)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
  const float4 x0 = src[lane];
  const float4 x1 = src[lane + 32];

  float sq = 0.0f;
  sq = __fmaf_rn(x0.x, x0.x, sq); sq = __fmaf_rn(x0.y, x0.y, sq);
  sq = __fmaf_rn(x0.z, x0.z, sq); sq = __fmaf_rn(x0.w, x0.w, sq);
  sq = __fmaf_rn(x1.x, x1.x, sq); sq = __fmaf_rn(x1.y, x1.y, sq);
  sq = __fmaf_rn(x1.z, x1.z, sq); sq = __fmaf_rn(x1.w, x1.w, sq);
  sq = warp_reduce_sum(sq);

  const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 256.0f), eps)));
  if (lane == 0) inv_rms[row] = inv;

  const float4 y0 = f4_mul(f4_scale(x0, inv), w0);
  const float4 y1 = f4_mul(f4_scale(x1, inv), w1);
  float4* dst_f = out_f32_4 + static_cast<int64_t>(row) * 64;
  uint2* dst_b = out_bf16_4 + static_cast<int64_t>(row) * 64;
  dst_f[lane] = y0;
  dst_f[lane + 32] = y1;
  dst_b[lane] = f4_to_bf16x4(y0);
  dst_b[lane + 32] = f4_to_bf16x4(y1);
}

// B1 RMSNorm+Split (exact FP32 math + fused d_x_norm_bf16 save + optional edges_skip add)
extern "C" __global__ __launch_bounds__(256) void c_rms_split_b1_f32_save_bf16_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    uint2* __restrict__ grad_bf16_4) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const float4 g4 = weight4[tx];
  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float dot = 0.0f;

    if (r < total_rows) {
      const int64_t off = static_cast<int64_t>(r) * 64 + tx;
      dy4 = grad4[off];
      grad_bf16_4[off] = f4_to_bf16x4(dy4);
      x4 = (r < n_nodes)
          ? nodes4[static_cast<int64_t>(r) * 64 + tx]
          : edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      inv = inv_rms[r];
      dot = f4_sum(f4_mul(f4_mul(dy4, x4), g4));
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot = __fadd_rn(dot, __shfl_down_sync(kFullMask, dot, delta));
    }
    if ((tx & 31) == 0) warp_dots[ty][tx >> 5] = dot;
    __syncthreads();

    if (r < total_rows) {
      const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
      const float inv_sq = __fmul_rn(inv, inv);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), inv_sq);
      float4 out4 = f4_sub(f4_mul(dy4, f4_scale(g4, inv)), f4_scale(x4, c2));
      if (r < n_nodes) {
        d_nodes4[static_cast<int64_t>(r) * 64 + tx] = out4;
      } else {
        const int64_t e_off = static_cast<int64_t>(r - n_nodes) * 64 + tx;
        if (edges_skip4 != nullptr) out4 = f4_add(out4, edges_skip4[e_off]);
        d_edges4[e_off] = out4;
      }
    }
    __syncthreads();
  }
}

// B2 FwdNode RMSNorm+Split (computes d_nodes + optional nodes_add, d_edges + optional edges_add, d_gamma partials)
extern "C" __global__ __launch_bounds__(256) void c_rms_split_b1_with_dgamma_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ partials4) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const float4 g4 = weight4[tx];
  float4 acc_dg = make_float4(0.f, 0.f, 0.f, 0.f);
  __shared__ float warp_dots[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 dy4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float dot = 0.0f;

    if (r < total_rows) {
      dy4 = grad4[static_cast<int64_t>(r) * 64 + tx];
      x4 = (r < n_nodes)
          ? nodes4[static_cast<int64_t>(r) * 64 + tx]
          : edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      inv = inv_rms[r];
      const float4 ux = f4_mul(dy4, x4);
      acc_dg = f4_add(acc_dg, f4_scale(ux, inv));
      dot = f4_sum(f4_mul(ux, g4));
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot = __fadd_rn(dot, __shfl_down_sync(kFullMask, dot, delta));
    }
    if ((tx & 31) == 0) warp_dots[ty][tx >> 5] = dot;
    __syncthreads();

    if (r < total_rows) {
      const float row_dot = __fadd_rn(warp_dots[ty][0], warp_dots[ty][1]);
      const float inv_sq = __fmul_rn(inv, inv);
      const float c2 = __fmul_rn(__fmul_rn(row_dot, __fmul_rn(inv, 1.0f / 256.0f)), inv_sq);
      float4 out4 = f4_sub(f4_mul(dy4, f4_scale(g4, inv)), f4_scale(x4, c2));
      if (r < n_nodes) {
        const int64_t n_off = static_cast<int64_t>(r) * 64 + tx;
        if (nodes_add4 != nullptr) out4 = f4_add(out4, nodes_add4[n_off]);
        d_nodes4[n_off] = out4;
      } else {
        const int64_t e_off = static_cast<int64_t>(r - n_nodes) * 64 + tx;
        if (edges_add4 != nullptr) out4 = f4_add(out4, edges_add4[e_off]);
        d_edges4[e_off] = out4;
      }
    }
    __syncthreads();
  }

  __shared__ float4 smem_dg[4][64];
  smem_dg[ty][tx] = acc_dg;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] =
        f4_add(f4_add(smem_dg[0][tx], smem_dg[1][tx]),
               f4_add(smem_dg[2][tx], smem_dg[3][tx]));
  }
}

// B2 RMSNorm+Split (FP32 internal math, BF16 u_in and BF16 grad_u_out)
extern "C" __global__ __launch_bounds__(256) void c_rms_split_b2_bf16_io_kernel(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ u_bf16_4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    uint2* __restrict__ grad_u_bf16_4,
    float4* __restrict__ grad_nodes4,
    float4* __restrict__ grad_edges4,
    float4* __restrict__ partials_w4) {
  constexpr float kInvD = 1.0f / 256.0f;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const float4 w4 = weight4[tx];
  float4 acc_dw = make_float4(0.f, 0.f, 0.f, 0.f);

  __shared__ float sC[4][2];
  __shared__ float sAlpha[4][2];
  __shared__ float sBeta[4][2];
  const int row_step = gridDim.x * 4;

  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    float4 d4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ur4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float c_part = 0.0f, a_part = 0.0f, b_part = 0.0f;

    if (r < total_rows) {
      if (r < n_nodes) {
        d4 = (dir_nodes4 != nullptr) ? dir_nodes4[static_cast<int64_t>(r) * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
        x4 = nodes4[static_cast<int64_t>(r) * 64 + tx];
      } else {
        d4 = (dir_edges4 != nullptr) ? dir_edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
        x4 = edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
      }
      ur4 = bf16x4_to_f4(u_bf16_4[static_cast<int64_t>(r) * 64 + tx]);
      inv = inv_rms[r];
      s4 = f4_mul(ur4, w4);
      a_part = f4_sum(f4_mul(d4, x4));
      c_part = f4_sum(f4_mul(x4, s4));
      b_part = f4_sum(f4_mul(d4, s4));
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      a_part = __fadd_rn(a_part, __shfl_down_sync(kFullMask, a_part, delta));
      c_part = __fadd_rn(c_part, __shfl_down_sync(kFullMask, c_part, delta));
      b_part = __fadd_rn(b_part, __shfl_down_sync(kFullMask, b_part, delta));
    }
    if ((tx & 31) == 0) {
      const int wid = tx >> 5;
      sAlpha[ty][wid] = a_part;
      sC[ty][wid] = c_part;
      sBeta[ty][wid] = b_part;
    }
    __syncthreads();

    if (r < total_rows) {
      const float alpha = __fadd_rn(sAlpha[ty][0], sAlpha[ty][1]);
      const float inv2 = __fmul_rn(inv, inv);
      const float inv3_d = __fmul_rn(__fmul_rn(inv2, inv), kInvD);
      const float cross_bar = -__fmul_rn(inv3_d, alpha);

      const float4 scaled_bar = f4_add(f4_scale(d4, inv), f4_scale(x4, cross_bar));
      grad_u_bf16_4[static_cast<int64_t>(r) * 64 + tx] = f4_to_bf16x4(f4_mul(scaled_bar, w4));
      acc_dw = f4_add(acc_dw, f4_mul(scaled_bar, ur4));

      const float c_val = __fadd_rn(sC[ty][0], sC[ty][1]);
      const float beta = __fadd_rn(sBeta[ty][0], sBeta[ty][1]);
      const float three_inv2_d = __fmul_rn(3.0f, __fmul_rn(inv2, kInvD));
      const float stat_coeff = __fsub_rn(beta, __fmul_rn(three_inv2_d, __fmul_rn(c_val, alpha)));
      const float4 inner = f4_add(
          f4_add(f4_scale(s4, alpha), f4_scale(d4, c_val)),
          f4_scale(x4, stat_coeff));
      const float4 gx = f4_scale(inner, -inv3_d);
      if (r < n_nodes) {
        grad_nodes4[static_cast<int64_t>(r) * 64 + tx] = gx;
      } else {
        grad_edges4[static_cast<int64_t>(r - n_nodes) * 64 + tx] = gx;
      }
    }
    __syncthreads();
  }

  __shared__ float4 smem_dw[4][64];
  smem_dw[ty][tx] = acc_dw;
  __syncthreads();
  if (ty == 0) {
    partials_w4[static_cast<int64_t>(blockIdx.x) * 64 + tx] =
        f4_add(f4_add(smem_dw[0][tx], smem_dw[1][tx]),
               f4_add(smem_dw[2][tx], smem_dw[3][tx]));
  }
}

// =============================================================================
// 5. Vectorized helper kernels (sum_heads8, join, colsum, cast, bf16+f32 add)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void sum_heads8_kernel(
    const float* __restrict__ in8,
    float* __restrict__ out,
    int n_edges) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_edges) return;
  const float* p = in8 + static_cast<int64_t>(e) * 8;
  const float s01 = __fadd_rn(p[0], p[1]);
  const float s23 = __fadd_rn(p[2], p[3]);
  const float s45 = __fadd_rn(p[4], p[5]);
  const float s67 = __fadd_rn(p[6], p[7]);
  out[e] = __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67));
}

extern "C" __global__ __launch_bounds__(256) void reduce_float4_partials_kernel(
    const float4* __restrict__ partials4,
    float4* __restrict__ out4,
    int num_blocks,
    int vec_cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= vec_cols) return;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int b = 0; b < num_blocks; ++b) {
    acc = f4_add(acc, partials4[static_cast<int64_t>(b) * vec_cols + col]);
  }
  out4[col] = acc;
}

extern "C" __global__ __launch_bounds__(256) void c_join_rows_w256_f32_and_bf16_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4,
    int n_nodes,
    int total_rows) {
  const int64_t total_vec = static_cast<int64_t>(total_rows) * 64;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;
  const int64_t n_vec = static_cast<int64_t>(n_nodes) * 64;
  const float4 v = (idx < n_vec) ? nodes4[idx] : edges4[idx - n_vec];
  out_f32_4[idx] = v;
  out_bf16_4[idx] = f4_to_bf16x4(v);
}

// Join optional d_nd_bf16 [N, 256] + optional dy_edges_f32 [E, 256] -> out_bf16 [T, 256] + db partials [grid, 64]
extern "C" __global__ __launch_bounds__(256) void c_join_bf16_f32_colsum_w256_kernel(
    const uint2* __restrict__ nodes_bf16_4,
    const float4* __restrict__ edges_f32_4,
    uint2* __restrict__ out_bf16_4,
    float4* __restrict__ partials4,
    int n_nodes,
    int total_rows) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const int row_step = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < total_rows; base_r += row_step) {
    const int r = base_r + ty;
    if (r < total_rows) {
      const int64_t dst = static_cast<int64_t>(r) * 64 + tx;
      if (r < n_nodes) {
        if (nodes_bf16_4 != nullptr) {
          const uint2 b = nodes_bf16_4[dst];
          out_bf16_4[dst] = b;
          acc = f4_add(acc, bf16x4_to_f4(b));
        } else {
          out_bf16_4[dst] = make_uint2(0u, 0u);
        }
      } else {
        if (edges_f32_4 != nullptr) {
          const float4 v = edges_f32_4[static_cast<int64_t>(r - n_nodes) * 64 + tx];
          out_bf16_4[dst] = f4_to_bf16x4(v);
          acc = f4_add(acc, v);
        } else {
          out_bf16_4[dst] = make_uint2(0u, 0u);
        }
      }
    }
  }
  __shared__ float4 smem_acc[4][64];
  smem_acc[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(blockIdx.x) * 64 + tx] =
        f4_add(f4_add(smem_acc[0][tx], smem_acc[1][tx]),
               f4_add(smem_acc[2][tx], smem_acc[3][tx]));
  }
}

extern "C" __global__ __launch_bounds__(256) void c_bf16_add_f32_to_f32_kernel(
    const uint2* __restrict__ a_bf16_4,
    const float4* __restrict__ b_f32_4,
    float4* __restrict__ out_f32_4,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) return;
  const float4 av = bf16x4_to_f4(a_bf16_4[idx]);
  out_f32_4[idx] = (b_f32_4 != nullptr) ? f4_add(av, b_f32_4[idx]) : av;
}

extern "C" __global__ __launch_bounds__(256) void c_cast_f32_to_bf16_vec4_kernel(
    const float4* __restrict__ in4,
    uint2* __restrict__ out4,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) return;
  out4[idx] = f4_to_bf16x4(in4[idx]);
}

extern "C" __global__ __launch_bounds__(192) void c_col_sum_bf16_w768_partials_kernel(
    const uint2* __restrict__ in_bf16_4,
    float4* __restrict__ partials4,
    int total_rows) {
  // 192 threads = 768 / 4 float4 columns! Each thread accumulates one float4 column across strided rows.
  const int col = threadIdx.x;  // 0..191
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = blockIdx.x; r < total_rows; r += gridDim.x) {
    acc = f4_add(acc, bf16x4_to_f4(in_bf16_4[static_cast<int64_t>(r) * 192 + col]));
  }
  partials4[static_cast<int64_t>(blockIdx.x) * 192 + col] = acc;
}
