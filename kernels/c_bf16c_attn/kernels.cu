// Pure CUDA C++17 device kernels for C-phase centred-BF16 LocalAttention core (sm_120).
// Compiled via NVRTC to an sm_120 CUBIN (loaded via the CUDA Driver API).
//
// Design:
//   * Core inputs stay FP32 end-to-end (FP32 Fwd/B1 pipeline: qkv_f32 saved for B2, cuBLASLt BF16 projection
//     GEMMs emit FP32 u_qkv / d_context into the core).
//   * w32 / w64 / w128 (L <= 128): BF16 Tensor-Core core (tiled mma.m16n8k16.bf16, FP32 accumulate)
//     with per-window FP32 CENTERING applied before BF16 quantisation.
//   * Streaming (L > 128): exact FP32 Stage 1/2 (B2) and Pass 1/2 (B1-in-B2) kernels.
//   * BF16 only at the core -> projection boundary (grad_g_bf16, dqkv_total_bf16 after FP32 prior add).

using int32_t = int;
using int64_t = long long;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;

constexpr float kInvDivisor = 0.1767766952966369f; // float(1.0 / sqrt(32.0))
constexpr unsigned kFullMask = 0xffffffffu;

// -----------------------------------------------------------------------------
// Scalar & vector FP32 / BF16 / TF32 helpers
// -----------------------------------------------------------------------------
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

__device__ __forceinline__ void f32_to_tf32_split(float x, uint32_t& hi, uint32_t& lo) {
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(hi) : "f"(x));
  const float rem = __fsub_rn(x, __uint_as_float(hi));
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(lo) : "f"(rem));
}

// -----------------------------------------------------------------------------
// Bank-conflict-free FP32 swizzle, ldmatrix, and 3xTF32 Tensor-Core MMA helpers
//   swiz_col_f32(row, col) = col ^ ((row & 3) << 3)
//   Works for kCols in {32, 64, 128} with 0-way bank conflicts for:
//     - contiguous row loads/stores (32 threads)
//     - ldmatrix.x4 / ldmatrix.x2 (4-float / 16-byte chunks stay contiguous)
//     - transposed / column-major LDS.32 (4 rows x 8 cols per warp = 32 distinct banks)
// -----------------------------------------------------------------------------
__device__ __forceinline__ int swiz_col_f32(int row, int col) {
  return col ^ ((row & 3) << 3);
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
      : "=r"(addr)
      : "l"(smem_ptr));
  return addr;
}

__device__ __forceinline__ void ldmatrix_x4_b32(
    float& r0, float& r1, float& r2, float& r3, uint32_t addr) {
  uint32_t u0, u1, u2, u3;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
      : "r"(addr));
  r0 = __uint_as_float(u0);
  r1 = __uint_as_float(u1);
  r2 = __uint_as_float(u2);
  r3 = __uint_as_float(u3);
}

__device__ __forceinline__ void ldmatrix_x2_b32(float& r0, float& r1, uint32_t addr) {
  uint32_t u0, u1;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(u0), "=r"(u1)
      : "r"(addr));
  r0 = __uint_as_float(u0);
  r1 = __uint_as_float(u1);
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k8_3xtf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1) {
  mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1, d0, d1, d2, d3);
  mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1, d0, d1, d2, d3);
  mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1, d0, d1, d2, d3);
}

// Fragment A (16x8 row-major): mat[row0..row0+15][col0..col0+7] -> split (ah, al)
template <int kCols>
__device__ __forceinline__ void load_frag_a_3xtf32(
    uint32_t& ah0, uint32_t& ah1, uint32_t& ah2, uint32_t& ah3,
    uint32_t& al0, uint32_t& al1, uint32_t& al2, uint32_t& al3,
    const float (*mat)[kCols], int row0, int col0, int lane) {
  const int r = row0 + (lane & 15);
  const int c = col0 + ((lane >> 4) << 2);
  const int sc = swiz_col_f32(r, c);
  float f0, f1, f2, f3;
  ldmatrix_x4_b32(f0, f1, f2, f3, smem_u32addr(&mat[r][sc]));
  f32_to_tf32_split(f0, ah0, al0);
  f32_to_tf32_split(f1, ah1, al1);
  f32_to_tf32_split(f2, ah2, al2);
  f32_to_tf32_split(f3, ah3, al3);
}

// Fragment A transposed (16x8 from mat[k0..k0+7][m0..m0+15]^T) -> split (ah, al)
template <int kCols>
__device__ __forceinline__ void load_frag_a_trans_3xtf32(
    uint32_t& ah0, uint32_t& ah1, uint32_t& ah2, uint32_t& ah3,
    uint32_t& al0, uint32_t& al1, uint32_t& al2, uint32_t& al3,
    const float (*mat)[kCols], int k0, int m0, int lane) {
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = k0 + t4;
  const int r1 = r0 + 4;
  const int c0 = m0 + gid;
  const int c1 = c0 + 8;
  f32_to_tf32_split(mat[r0][swiz_col_f32(r0, c0)], ah0, al0);
  f32_to_tf32_split(mat[r0][swiz_col_f32(r0, c1)], ah1, al1);
  f32_to_tf32_split(mat[r1][swiz_col_f32(r1, c0)], ah2, al2);
  f32_to_tf32_split(mat[r1][swiz_col_f32(r1, c1)], ah3, al3);
}

// Fragment B NT (8x8 col-major from mat[n0..n0+7][k0..k0+7]^T) -> split (bh, bl)
template <int kCols>
__device__ __forceinline__ void load_frag_b_nt_3xtf32(
    uint32_t& bh0, uint32_t& bh1,
    uint32_t& bl0, uint32_t& bl1,
    const float (*mat)[kCols], int n0, int k0, int lane) {
  const int r = n0 + (lane & 7);
  const int c = k0 + (((lane >> 3) & 1) << 2);
  const int sc = swiz_col_f32(r, c);
  float f0, f1;
  ldmatrix_x2_b32(f0, f1, smem_u32addr(&mat[r][sc]));
  f32_to_tf32_split(f0, bh0, bl0);
  f32_to_tf32_split(f1, bh1, bl1);
}

// Fragment B NN (8x8 col-major from mat[k0..k0+7][n0..n0+7]) -> split (bh, bl)
template <int kCols>
__device__ __forceinline__ void load_frag_b_nn_3xtf32(
    uint32_t& bh0, uint32_t& bh1,
    uint32_t& bl0, uint32_t& bl1,
    const float (*mat)[kCols], int k0, int n0, int lane) {
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = k0 + t4;
  const int r1 = r0 + 4;
  const int c = n0 + gid;
  f32_to_tf32_split(mat[r0][swiz_col_f32(r0, c)], bh0, bl0);
  f32_to_tf32_split(mat[r1][swiz_col_f32(r1, c)], bh1, bl1);
}


// ---- BF16 Tensor-Core helpers (swizzle, ldmatrix, mma.m16n8k16.bf16) ----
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
// FP32 pre-quantization CENTERING + BF16 Tensor-Core core B2 / B1-in-B2
// -----------------------------------------------------------------------------
// Every window (centre node + its edge tokens, L <= 128) is one CTA per head. All core inputs
// arrive in FP32 (qkv_f32, u_qkv_f32, grad_out_f32); the per-window per-head per-dim centre
// vectors c are computed in FP32 (cmode: 0 = none, 1 = reference token 0 (centre node),
// 2 = FP32 window mean) and subtracted in FP32 *before* BF16 quantisation into shared memory.
//
//  Key side (always when cmode != 0; exact, no correction except +cUV):
//    A    = (UQ Kc^T + Q UKc^T)/sqrt(d) + ub      (key centring = row constant, cancels in JA/Zv)
//    GUV  = G UVc^T                                (row constant, cancels in Zv)
//    gG   = JA Vc + P UVc + 1 cUV^T                (JA rows sum to 0; P rows sum to 1)
//    gQ   = (Zv Kc + dL UKc)/sqrt(d)               (Zv, dL rows sum to 0)
//    B1B2: dP = G Vc^T (row constant, cancels in dL),  dQ = dL Kc / sqrt(d)
//  Query side (qside = 1): Q, UQ, G are also centred; exact FP32 per-key column terms and
//  FP32 rank-1 corrections restore the products:
//    A   += (cUQ . Kc_j + cQ . UKc_j)/sqrt(d)   (folded into sUB)
//    GUV += cG . UVc_j                          (sGT)
//    gK  += (colsum(Zv)_j cQ + colsum(dL)_j cUQ)/sqrt(d),   gV += colsum(JA)_j cG
//    B1B2: dP += cG . Vc_j (sDC),  dK += colsum(dL)_j cQ / sqrt(d),  dV += colsum(P)_j cG
//  All colsums / column terms are computed in FP32 from the un-quantised FP32 values.
// =============================================================================
template <int kMaxL>
struct alignas(16) B2CSmem {
  uint16_t sK[kMaxL][32];
  uint16_t sUK[kMaxL][32];
  uint16_t sV[kMaxL][32];
  uint16_t sUV[kMaxL][32];
  uint16_t sQ[16][32];
  uint16_t sUQ[16][32];
  uint16_t sG[16][32];
  union {
    uint16_t bf16[16][kMaxL];
    float f32[8 * kMaxL];
  } sJA;
  union {
    float f32[16][kMaxL];
    struct {
      uint16_t m0[16][kMaxL];
      uint16_t m1[16][kMaxL];
    } bf16;
  } sBuf;
  int32_t sTok[kMaxL];
  float sUB[kMaxL];
  float sGT[kMaxL];
  float sC[4][32];  // cQ, cUQ, cG, cUV
};

template <bool kBf16>
__device__ __forceinline__ void store_pair(void* out, int64_t off, float a, float b) {
  if constexpr (kBf16) {
    *reinterpret_cast<uint32_t*>(&reinterpret_cast<uint16_t*>(out)[off]) = pack_bf16x2(a, b);
  } else {
    *reinterpret_cast<float2*>(&reinterpret_cast<float*>(out)[off]) = make_float2(a, b);
  }
}

// FP32 centre of one (vector, dim) over the window tokens: ref -> token 0, mean -> FP32 mean.
__device__ __forceinline__ float window_center(
    const float* __restrict__ src, int64_t stride, int64_t off, const int32_t* sTok, int L, int cmode) {
  if (cmode == 1) {
    return src[static_cast<int64_t>(sTok[0]) * stride + off];
  }
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int r = 0;
  for (; r + 4 <= L; r += 4) {
    s0 = __fadd_rn(s0, src[static_cast<int64_t>(sTok[r + 0]) * stride + off]);
    s1 = __fadd_rn(s1, src[static_cast<int64_t>(sTok[r + 1]) * stride + off]);
    s2 = __fadd_rn(s2, src[static_cast<int64_t>(sTok[r + 2]) * stride + off]);
    s3 = __fadd_rn(s3, src[static_cast<int64_t>(sTok[r + 3]) * stride + off]);
  }
  for (; r < L; ++r) {
    s0 = __fadd_rn(s0, src[static_cast<int64_t>(sTok[r]) * stride + off]);
  }
  return __fdiv_rn(__fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3)), static_cast<float>(L));
}

template <int kMaxL, int kWarps, bool kOutGBf16>
__device__ __forceinline__ void c_attn_b2_bf16c_body(
    B2CSmem<kMaxL>& smem,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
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
    int cmode,
    bool qside) {
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 16 / kWarps;
  constexpr int kANPerWarp = (kMaxL / 8) / kWarps;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (32 / kKVDimHalves) / 8;
  constexpr int kThreads = kWarps * 32;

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
  if (cmode == 0) qside = false;

  if (tid < L) {
    if (tid == 0) {
      smem.sTok[0] = c;
      smem.sUB[0] = 0.0f;
    } else {
      const int e = csr_edges[row_start + tid - 1];
      smem.sTok[tid] = n_nodes + e;
      smem.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
    smem.sGT[tid] = 0.0f;
  } else if (tid < kMaxL) {
    smem.sTok[tid] = -1;
    smem.sUB[tid] = 0.0f;
    smem.sGT[tid] = 0.0f;
  }
  __syncthreads();

  // ---- FP32 centre vectors: 0 Q, 1 K, 2 V, 3 UQ, 4 UK, 5 UV, 6 G ----
  float* scratch = &smem.sBuf.f32[0][0];  // cK [0..31], cUK [32..63], cV [64..95] (free before q loop)
  for (int p = tid; p < 224; p += kThreads) {
    const int vec = p >> 5;
    const int dim = p & 31;
    const bool qvec = (vec == 0 || vec == 3 || vec == 6);
    float cv = 0.0f;
    if (cmode != 0 && (!qvec || qside) && !(cmode == 3 && (vec == 4 || vec == 5))) {
      if (vec == 6) {
        cv = window_center(grad_out_f32, 256, h * 32 + dim, smem.sTok, L, cmode);
      } else {
        const float* src = (vec < 3) ? qkv_f32 : u_qkv_f32;
        cv = window_center(src, 768, (vec % 3) * 256 + h * 32 + dim, smem.sTok, L, cmode);
      }
    }
    switch (vec) {
      case 0: smem.sC[0][dim] = cv; break;
      case 1: scratch[dim] = cv; break;
      case 2: scratch[64 + dim] = cv; break;
      case 3: smem.sC[1][dim] = cv; break;
      case 4: scratch[32 + dim] = cv; break;
      case 5: smem.sC[3][dim] = cv; break;
      default: smem.sC[2][dim] = cv; break;
    }
  }
  __syncthreads();

  {
    const float cK = scratch[lane];
    const float cUK = scratch[32 + lane];
    const float cV = scratch[64 + lane];
    const float cUV = smem.sC[3][lane];
    const float cQl = smem.sC[0][lane];
    const float cUQl = smem.sC[1][lane];
    const float cGl = smem.sC[2][lane];
    #pragma unroll
    for (int rr = warp; rr < kMaxL; rr += kWarps) {
      const int sc = swiz_col<32>(rr, lane);
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + lane;
        const float k = __fsub_rn(qkv_f32[base + 256], cK);
        const float uk = __fsub_rn(u_qkv_f32[base + 256], cUK);
        const float v = __fsub_rn(qkv_f32[base + 512], cV);
        const float uv = __fsub_rn(u_qkv_f32[base + 512], cUV);
        smem.sK[rr][sc] = f32_to_bf16(k);
        smem.sUK[rr][sc] = f32_to_bf16(uk);
        smem.sV[rr][sc] = f32_to_bf16(v);
        smem.sUV[rr][sc] = f32_to_bf16(uv);
        if (qside) {
          const float s = warp_reduce_sum(__fmaf_rn(cUQl, k, __fmul_rn(cQl, uk)));
          const float t = warp_reduce_sum(__fmul_rn(cGl, uv));
          if (lane == 0) {
            smem.sUB[rr] = __fmaf_rn(s, kInvDivisor, smem.sUB[rr]);
            smem.sGT[rr] = t;
          }
        }
      } else {
        smem.sK[rr][sc] = 0;
        smem.sUK[rr][sc] = 0;
        smem.sV[rr][sc] = 0;
        smem.sUV[rr][sc] = 0;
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
  float ja_acc[kKeyTiles];
  float dl_acc[kKeyTiles];
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) bias_acc[t] = ja_acc[t] = dl_acc[t] = 0.0f;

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
        smem.sQ[r][sc] = f32_to_bf16(__fsub_rn(qkv_f32[base], smem.sC[0][lane]));
        smem.sUQ[r][sc] = f32_to_bf16(__fsub_rn(u_qkv_f32[base], smem.sC[1][lane]));
        smem.sG[r][sc] = f32_to_bf16(__fsub_rn(grad_out_f32[t * 256 + h * 32 + lane], smem.sC[2][lane]));
      } else {
        smem.sQ[r][sc] = 0;
        smem.sUQ[r][sc] = 0;
        smem.sG[r][sc] = 0;
      }
    }
    __syncthreads();

    // 1a) A = (UQ Kc^T + Q UKc^T) * kInvDivisor + sUB -> sBuf.f32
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

    // 1b) Softmax-Hessian Part 1: JA -> sJA (BF16), R_part -> sBuf.f32, FP32 colsum(JA)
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
            ja_acc[t] = __fadd_rn(ja_acc[t], ja);
          }
          smem.sJA.bf16[r][swiz_col<kMaxL>(r, j)] = f32_to_bf16(ja);
          smem.sBuf.f32[r][j] = r_part;
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          smem.sJA.bf16[r][swiz_col<kMaxL>(r, j)] = 0;
        }
      }
    }
    __syncthreads();

    // 1c) GUV = Gc UVc^T + sGT -> accumulate into sBuf.f32 (R = R_part + GUV)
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
        const float gt0 = smem.sGT[j0 + t2 + 0];
        const float gt1 = smem.sGT[j0 + t2 + 1];
        smem.sBuf.f32[gid][j0 + t2 + 0]     = __fadd_rn(smem.sBuf.f32[gid][j0 + t2 + 0],     __fadd_rn(g_acc[it][0], gt0));
        smem.sBuf.f32[gid][j0 + t2 + 1]     = __fadd_rn(smem.sBuf.f32[gid][j0 + t2 + 1],     __fadd_rn(g_acc[it][1], gt1));
        smem.sBuf.f32[gid + 8][j0 + t2 + 0] = __fadd_rn(smem.sBuf.f32[gid + 8][j0 + t2 + 0], __fadd_rn(g_acc[it][2], gt0));
        smem.sBuf.f32[gid + 8][j0 + t2 + 1] = __fadd_rn(smem.sBuf.f32[gid + 8][j0 + t2 + 1], __fadd_rn(g_acc[it][3], gt1));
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

    // 2a) grad_G = JA Vc + P UVc + cUV
    if (warp < 4) {
      const int d0 = warp * 8;
      float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sJA.bf16, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);

        load_frag_a<kMaxL>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<32>(b0, b1, smem.sUV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);
      }
      const float cuv0 = smem.sC[3][d0 + t2 + 0];
      const float cuv1 = smem.sC[3][d0 + t2 + 1];
      gg0 = __fadd_rn(gg0, cuv0);
      gg1 = __fadd_rn(gg1, cuv1);
      gg2 = __fadd_rn(gg2, cuv0);
      gg3 = __fadd_rn(gg3, cuv1);
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) {
        const int64_t off0 = (static_cast<int64_t>(smem.sTok[r0]) * 8 + h) * 32 + d0 + t2;
        store_pair<kOutGBf16>(grad_g_out, off0, gg0, gg1);
      }
      if (r1 < L) {
        const int64_t off1 = (static_cast<int64_t>(smem.sTok[r1]) * 8 + h) * 32 + d0 + t2;
        store_pair<kOutGBf16>(grad_g_out, off1, gg2, gg3);
      }
    }

    // 2b) grad_V += JA^T Gc
    if (kv_m0 < L) {
      uint32_t aja0, aja1, aja2, aja3;
      load_frag_a_trans<kMaxL>(aja0, aja1, aja2, aja3, smem.sJA.bf16, 0, kv_m0, lane);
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

    // 3) Stage dL into m0 (sDL), keep sZv in m1; FP32 colsum(dL)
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
          dl_acc[t] = __fadd_rn(dl_acc[t], dlv);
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

    // 4a) grad_Q = (Zv Kc + dL UKc) * kInvDivisor  (FP32 output)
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
      const int r0 = q_base + gid;
      const int r1 = r0 + 8;
      if (r0 < L) {
        const int64_t off0 = static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32 + d0 + t2;
        *reinterpret_cast<float2*>(&grad_qkv_f32[off0]) =
            make_float2(__fmul_rn(gq0, kInvDivisor), __fmul_rn(gq1, kInvDivisor));
      }
      if (r1 < L) {
        const int64_t off1 = static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32 + d0 + t2;
        *reinterpret_cast<float2*>(&grad_qkv_f32[off1]) =
            make_float2(__fmul_rn(gq2, kInvDivisor), __fmul_rn(gq3, kInvDivisor));
      }
    }

    // 4b) grad_K += Zv^T Qc + dL^T UQc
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

  // ---- FP32 column sums over the window's query rows (deterministic warp-order reduction) ----
  float* colZ = smem.sJA.f32;               // colsum(Zv) = grad_bias
  float* colDL = smem.sJA.f32 + kMaxL;      // colsum(dL)
  float* colJA = smem.sJA.f32 + 2 * kMaxL;  // colsum(JA)
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) {
    smem.sBuf.f32[warp][t * 32 + lane] = bias_acc[t];
    if (qside) smem.sBuf.f32[kWarps + warp][t * 32 + lane] = dl_acc[t];
  }
  __syncthreads();
  if (tid < kMaxL) {
    float sz = 0.0f, sd = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sz = __fadd_rn(sz, smem.sBuf.f32[w][tid]);
      if (qside) sd = __fadd_rn(sd, smem.sBuf.f32[kWarps + w][tid]);
    }
    colZ[tid] = sz;
    colDL[tid] = sd;
  }
  __syncthreads();
  if (qside) {
    #pragma unroll
    for (int t = 0; t < kKeyTiles; ++t) {
      smem.sBuf.f32[warp][t * 32 + lane] = ja_acc[t];
    }
    __syncthreads();
    if (tid < kMaxL) {
      float sj = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) sj = __fadd_rn(sj, smem.sBuf.f32[w][tid]);
      colJA[tid] = sj;
    }
    __syncthreads();
  }

  // Write grad_K = (gk + colZ cQ + colDL cUQ) * kInvDivisor and grad_V = gv + colJA cG (FP32)
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    const bool ok0 = (r0 < L);
    const bool ok1 = (r1 < L);
    const int64_t base0 = ok0 ? (static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32) : 0;
    const int64_t base1 = ok1 ? (static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32) : 0;
    const float z0 = qside && ok0 ? colZ[r0] : 0.0f;
    const float z1 = qside && ok1 ? colZ[r1] : 0.0f;
    const float dl0 = qside && ok0 ? colDL[r0] : 0.0f;
    const float dl1 = qside && ok1 ? colDL[r1] : 0.0f;
    const float ja0 = qside && ok0 ? colJA[r0] : 0.0f;
    const float ja1 = qside && ok1 ? colJA[r1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      const float cq0 = smem.sC[0][n0], cq1 = smem.sC[0][n0 + 1];
      const float cuq0 = smem.sC[1][n0], cuq1 = smem.sC[1][n0 + 1];
      const float cg0 = smem.sC[2][n0], cg1 = smem.sC[2][n0 + 1];
      if (ok0) {
        const float k0 = __fmaf_rn(dl0, cuq0, __fmaf_rn(z0, cq0, gk[nt][0]));
        const float k1 = __fmaf_rn(dl0, cuq1, __fmaf_rn(z0, cq1, gk[nt][1]));
        *reinterpret_cast<float2*>(&grad_qkv_f32[base0 + 256 + n0]) =
            make_float2(__fmul_rn(k0, kInvDivisor), __fmul_rn(k1, kInvDivisor));
        *reinterpret_cast<float2*>(&grad_qkv_f32[base0 + 512 + n0]) =
            make_float2(__fmaf_rn(ja0, cg0, gv[nt][0]), __fmaf_rn(ja0, cg1, gv[nt][1]));
      }
      if (ok1) {
        const float k2 = __fmaf_rn(dl1, cuq0, __fmaf_rn(z1, cq0, gk[nt][2]));
        const float k3 = __fmaf_rn(dl1, cuq1, __fmaf_rn(z1, cq1, gk[nt][3]));
        *reinterpret_cast<float2*>(&grad_qkv_f32[base1 + 256 + n0]) =
            make_float2(__fmul_rn(k2, kInvDivisor), __fmul_rn(k3, kInvDivisor));
        *reinterpret_cast<float2*>(&grad_qkv_f32[base1 + 512 + n0]) =
            make_float2(__fmaf_rn(ja1, cg0, gv[nt][2]), __fmaf_rn(ja1, cg1, gv[nt][3]));
      }
    }
  }

  if (tid >= 1 && tid < L) {
    const int e = smem.sTok[tid] - n_nodes;
    grad_bias8[static_cast<int64_t>(e) * 8 + h] = colZ[tid];
  }
}

constexpr unsigned int kB2CW128SmemBytes = sizeof(B2CSmem<128>);

#define DEFINE_B2_BF16C_KERNELS(SUFFIX, OUT_G_BF16)                                                \
extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b2_bf16c_w32_##SUFFIX##_kernel(        \
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,                     \
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,       \
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,   \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                    \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                \
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,                               \
    float* __restrict__ grad_bias8, int n_nodes, int start_ord, int cmode, int qside) {            \
  __shared__ B2CSmem<32> smem;                                                                     \
  c_attn_b2_bf16c_body<32, 4, OUT_G_BF16>(                                                         \
      smem, qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff, has_u_bias != 0,            \
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_bias8,            \
      n_nodes, start_ord, cmode, qside != 0);                                                      \
}                                                                                                  \
extern "C" __global__ void __launch_bounds__(256, 3) c_attn_b2_bf16c_w64_##SUFFIX##_kernel(        \
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,                     \
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,       \
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,   \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                    \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                \
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,                               \
    float* __restrict__ grad_bias8, int n_nodes, int start_ord, int cmode, int qside) {            \
  __shared__ B2CSmem<64> smem;                                                                     \
  c_attn_b2_bf16c_body<64, 8, OUT_G_BF16>(                                                         \
      smem, qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff, has_u_bias != 0,            \
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_bias8,            \
      n_nodes, start_ord, cmode, qside != 0);                                                      \
}                                                                                                  \
extern "C" __global__ void __launch_bounds__(256, 2) c_attn_b2_bf16c_w128_##SUFFIX##_kernel(       \
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,                     \
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,       \
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,   \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                    \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                \
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,                               \
    float* __restrict__ grad_bias8, int n_nodes, int start_ord, int cmode, int qside) {            \
  extern __shared__ __align__(16) unsigned char smem_raw[];                                        \
  auto& smem = *reinterpret_cast<B2CSmem<128>*>(smem_raw);                                         \
  c_attn_b2_bf16c_body<128, 8, OUT_G_BF16>(                                                        \
      smem, qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff, has_u_bias != 0,            \
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_bias8,            \
      n_nodes, start_ord, cmode, qside != 0);                                                      \
}

DEFINE_B2_BF16C_KERNELS(f32g, false)
DEFINE_B2_BF16C_KERNELS(bf16g, true)

// =============================================================================
// Centred BF16 TC B1-in-B2 (w32, w64, w128) with fused FP32 + prior_dqkv_f32
// =============================================================================
template <int kMaxL>
struct alignas(16) B1B2CSmem {
  uint16_t sK[kMaxL][32];
  uint16_t sV[kMaxL][32];
  uint16_t sQ[16][32];
  uint16_t sG[16][32];
  union {
    float f32[16][kMaxL];
    struct {
      uint16_t m0[16][kMaxL];  // sP
      uint16_t m1[16][kMaxL];  // sDL
    } bf16;
  } sBuf;
  int32_t sTok[kMaxL];
  float sDC[kMaxL];        // cG . Vc_j
  float sCol[2][kMaxL];    // colsum(dL), colsum(P)
  float sC[2][32];         // cQ, cG
  float sKV[2][32];        // cK, cV
};

template <int kMaxL, int kWarps, bool kOutBf16>
__device__ __forceinline__ void c_attn_b1_b2_bf16c_body(
    B1B2CSmem<kMaxL>& smem,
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
    int cmode,
    bool qside) {
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 16 / kWarps;
  constexpr int kANPerWarp = (kMaxL / 8) / kWarps;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (32 / kKVDimHalves) / 8;
  constexpr int kThreads = kWarps * 32;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;
  const bool has_prior = (prior_dqkv_f32 != nullptr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t2 = (lane & 3) << 1;
  if (cmode == 0) qside = false;

  if (tid < L) {
    smem.sTok[tid] = (tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1]);
    smem.sDC[tid] = 0.0f;
  } else if (tid < kMaxL) {
    smem.sTok[tid] = -1;
    smem.sDC[tid] = 0.0f;
  }
  __syncthreads();

  // ---- FP32 centre vectors: 0 Q, 1 K, 2 V, 3 G ----
  for (int p = tid; p < 128; p += kThreads) {
    const int vec = p >> 5;
    const int dim = p & 31;
    const bool qvec = (vec == 0 || vec == 3);
    float cv = 0.0f;
    if (cmode != 0 && (!qvec || qside) && !(cmode == 3 && (vec == 4 || vec == 5))) {
      if (vec == 3) {
        cv = window_center(grad_out_f32, 256, h * 32 + dim, smem.sTok, L, cmode);
      } else {
        cv = window_center(qkv_f32, 768, vec * 256 + h * 32 + dim, smem.sTok, L, cmode);
      }
    }
    if (vec == 0) smem.sC[0][dim] = cv;
    else if (vec == 1) smem.sKV[0][dim] = cv;
    else if (vec == 2) smem.sKV[1][dim] = cv;
    else smem.sC[1][dim] = cv;
  }
  __syncthreads();

  {
    const float cK = smem.sKV[0][lane];
    const float cV = smem.sKV[1][lane];
    const float cGl = smem.sC[1][lane];
    #pragma unroll
    for (int rr = warp; rr < kMaxL; rr += kWarps) {
      const int sc = swiz_col<32>(rr, lane);
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * 768 + h * 32 + lane;
        const float k = __fsub_rn(qkv_f32[base + 256], cK);
        const float v = __fsub_rn(qkv_f32[base + 512], cV);
        smem.sK[rr][sc] = f32_to_bf16(k);
        smem.sV[rr][sc] = f32_to_bf16(v);
        if (qside) {
          const float u = warp_reduce_sum(__fmul_rn(cGl, v));
          if (lane == 0) smem.sDC[rr] = u;
        }
      } else {
        smem.sK[rr][sc] = 0;
        smem.sV[rr][sc] = 0;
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
  float bias_acc[kKeyTiles];
  float p_acc[kKeyTiles];
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) bias_acc[t] = p_acc[t] = 0.0f;

  const int kv_m0 = ((kKVDimHalves == 1) ? warp : (warp >> 1)) * 16;
  const int kv_n_base = (kKVDimHalves == 1) ? 0 : ((warp & 1) * 16);

  for (int q_base = 0; q_base < L; q_base += 16) {
    #pragma unroll
    for (int r = warp; r < 16; r += kWarps) {
      const int q_idx = q_base + r;
      const int sc = swiz_col<32>(r, lane);
      if (q_idx < L) {
        const int64_t t = smem.sTok[q_idx];
        smem.sQ[r][sc] = f32_to_bf16(__fsub_rn(qkv_f32[t * 768 + h * 32 + lane], smem.sC[0][lane]));
        smem.sG[r][sc] = f32_to_bf16(__fsub_rn(grad_out_f32[t * 256 + h * 32 + lane], smem.sC[1][lane]));
      } else {
        smem.sQ[r][sc] = 0;
        smem.sG[r][sc] = 0;
      }
    }
    __syncthreads();

    // 1) dP = Gc Vc^T + sDC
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
        const float u0 = smem.sDC[j0 + t2 + 0];
        const float u1 = smem.sDC[j0 + t2 + 1];
        smem.sBuf.f32[gid][j0 + t2 + 0]     = __fadd_rn(dp_acc[it][0], u0);
        smem.sBuf.f32[gid][j0 + t2 + 1]     = __fadd_rn(dp_acc[it][1], u1);
        smem.sBuf.f32[gid + 8][j0 + t2 + 0] = __fadd_rn(dp_acc[it][2], u0);
        smem.sBuf.f32[gid + 8][j0 + t2 + 1] = __fadd_rn(dp_acc[it][3], u1);
      }
    }
    __syncthreads();

    // 2) Softmax VJP in FP32 -> stage sP (m0) and sDL (m1); FP32 colsum(dL), colsum(P)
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
            p_acc[t] = __fadd_rn(p_acc[t], pv[t]);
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

    // 3) dQ = (dL Kc) * kInvDivisor + prior_dq (FP32 add)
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
          const float2 pr = *reinterpret_cast<const float2*>(&prior_dqkv_f32[off0]);
          dq0 = __fadd_rn(dq0, pr.x);
          dq1 = __fadd_rn(dq1, pr.y);
        }
        store_pair<kOutBf16>(dqkv_out, off0, dq0, dq1);
      }
      if (r1 < L) {
        const int64_t off1 = static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32 + d0 + t2;
        if (has_prior) {
          const float2 pr = *reinterpret_cast<const float2*>(&prior_dqkv_f32[off1]);
          dq2 = __fadd_rn(dq2, pr.x);
          dq3 = __fadd_rn(dq3, pr.y);
        }
        store_pair<kOutBf16>(dqkv_out, off1, dq2, dq3);
      }
    }

    // 4) dK += dL^T Qc, dV += P^T Gc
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

  // ---- FP32 column sums (deterministic warp-order reduction) ----
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) {
    smem.sBuf.f32[warp][t * 32 + lane] = bias_acc[t];
    if (qside) smem.sBuf.f32[kWarps + warp][t * 32 + lane] = p_acc[t];
  }
  __syncthreads();
  if (tid < kMaxL) {
    float sd = 0.0f, sp = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sd = __fadd_rn(sd, smem.sBuf.f32[w][tid]);
      if (qside) sp = __fadd_rn(sp, smem.sBuf.f32[kWarps + w][tid]);
    }
    smem.sCol[0][tid] = sd;
    smem.sCol[1][tid] = sp;
  }
  __syncthreads();

  // Write dK = (dk + colDL cQ) * kInvDivisor (+ prior) and dV = dv + colP cG (+ prior)
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid;
    const int r1 = r0 + 8;
    const bool ok0 = (r0 < L);
    const bool ok1 = (r1 < L);
    const int64_t base0 = ok0 ? (static_cast<int64_t>(smem.sTok[r0]) * 768 + h * 32) : 0;
    const int64_t base1 = ok1 ? (static_cast<int64_t>(smem.sTok[r1]) * 768 + h * 32) : 0;
    const float dl0 = qside && ok0 ? smem.sCol[0][r0] : 0.0f;
    const float dl1 = qside && ok1 ? smem.sCol[0][r1] : 0.0f;
    const float cp0 = qside && ok0 ? smem.sCol[1][r0] : 0.0f;
    const float cp1 = qside && ok1 ? smem.sCol[1][r1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      const float cq0 = smem.sC[0][n0], cq1 = smem.sC[0][n0 + 1];
      const float cg0 = smem.sC[1][n0], cg1 = smem.sC[1][n0 + 1];
      if (ok0) {
        float k0 = __fmul_rn(__fmaf_rn(dl0, cq0, dk[nt][0]), kInvDivisor);
        float k1 = __fmul_rn(__fmaf_rn(dl0, cq1, dk[nt][1]), kInvDivisor);
        float v0 = __fmaf_rn(cp0, cg0, dv[nt][0]);
        float v1 = __fmaf_rn(cp0, cg1, dv[nt][1]);
        if (has_prior) {
          const float2 pk = *reinterpret_cast<const float2*>(&prior_dqkv_f32[base0 + 256 + n0]);
          const float2 pv = *reinterpret_cast<const float2*>(&prior_dqkv_f32[base0 + 512 + n0]);
          k0 = __fadd_rn(k0, pk.x); k1 = __fadd_rn(k1, pk.y);
          v0 = __fadd_rn(v0, pv.x); v1 = __fadd_rn(v1, pv.y);
        }
        store_pair<kOutBf16>(dqkv_out, base0 + 256 + n0, k0, k1);
        store_pair<kOutBf16>(dqkv_out, base0 + 512 + n0, v0, v1);
      }
      if (ok1) {
        float k2 = __fmul_rn(__fmaf_rn(dl1, cq0, dk[nt][2]), kInvDivisor);
        float k3 = __fmul_rn(__fmaf_rn(dl1, cq1, dk[nt][3]), kInvDivisor);
        float v2 = __fmaf_rn(cp1, cg0, dv[nt][2]);
        float v3 = __fmaf_rn(cp1, cg1, dv[nt][3]);
        if (has_prior) {
          const float2 pk = *reinterpret_cast<const float2*>(&prior_dqkv_f32[base1 + 256 + n0]);
          const float2 pv = *reinterpret_cast<const float2*>(&prior_dqkv_f32[base1 + 512 + n0]);
          k2 = __fadd_rn(k2, pk.x); k3 = __fadd_rn(k3, pk.y);
          v2 = __fadd_rn(v2, pv.x); v3 = __fadd_rn(v3, pv.y);
        }
        store_pair<kOutBf16>(dqkv_out, base1 + 256 + n0, k2, k3);
        store_pair<kOutBf16>(dqkv_out, base1 + 512 + n0, v2, v3);
      }
    }
  }

  if (tid >= 1 && tid < L) {
    const int e = smem.sTok[tid] - n_nodes;
    d_bias8[static_cast<int64_t>(e) * 8 + h] = smem.sCol[0][tid];
  }
}

#define DEFINE_B1_B2_BF16C_KERNELS(SUFFIX, OUT_BF16)                                               \
extern "C" __global__ void __launch_bounds__(128, 6) c_attn_b1_b2_bf16c_w32_##SUFFIX##_kernel(     \
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,                      \
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,                          \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8, int n_nodes, int start_ord,           \
    int cmode, int qside) {                                                                         \
  __shared__ B1B2CSmem<32> smem;                                                                    \
  c_attn_b1_b2_bf16c_body<32, 4, OUT_BF16>(                                                         \
      smem, grad_out_f32, qkv_f32, P, prior_dqkv_f32,                                               \
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8, n_nodes, start_ord,            \
      cmode, qside != 0);                                                                           \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 4) c_attn_b1_b2_bf16c_w64_##SUFFIX##_kernel(     \
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,                      \
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,                          \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8, int n_nodes, int start_ord,           \
    int cmode, int qside) {                                                                         \
  __shared__ B1B2CSmem<64> smem;                                                                    \
  c_attn_b1_b2_bf16c_body<64, 8, OUT_BF16>(                                                         \
      smem, grad_out_f32, qkv_f32, P, prior_dqkv_f32,                                               \
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8, n_nodes, start_ord,            \
      cmode, qside != 0);                                                                           \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 3) c_attn_b1_b2_bf16c_w128_##SUFFIX##_kernel(    \
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,                      \
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,                          \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,                     \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,                 \
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8, int n_nodes, int start_ord,           \
    int cmode, int qside) {                                                                         \
  __shared__ B1B2CSmem<128> smem;                                                                   \
  c_attn_b1_b2_bf16c_body<128, 8, OUT_BF16>(                                                        \
      smem, grad_out_f32, qkv_f32, P, prior_dqkv_f32,                                               \
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8, n_nodes, start_ord,            \
      cmode, qside != 0);                                                                           \
}

DEFINE_B1_B2_BF16C_KERNELS(f32out, false)
DEFINE_B1_B2_BF16C_KERNELS(bf16out, true)

static_assert(sizeof(B2CSmem<128>) == 50176, "B2CSmem<128> size changed: update ops.cpp kB2CW128SmemBytes");

// =============================================================================
// 2. Attention Core B2 Streaming Stage 1 & Stage 2 (L > 128, exact FP32 math)
// =============================================================================
template <bool kOutGBf16>
__device__ __forceinline__ void c_attn_b2_stream_stage1_f32_body(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dL,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32,
    void* __restrict__ grad_g_out,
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
      sQ[w4 + r][lane]  = qkv_f32[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
      sUQ[w4 + r][lane] = u_qkv_f32[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
      sG[w4 + r][lane]  = grad_out_f32[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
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
      sTile0[rr][lane] = (t_k >= 0) ? qkv_f32[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
      sTile1[rr][lane] = (t_k >= 0) ? u_qkv_f32[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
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
      sTile0[rr][lane] = (t_v >= 0) ? u_qkv_f32[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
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
      sTile0[rr][lane] = (t_v >= 0) ? qkv_f32[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
      sTile1[rr][lane] = (t_v >= 0) ? u_qkv_f32[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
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
      sTile0[rr][lane] = (t_k >= 0) ? qkv_f32[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
      sTile1[rr][lane] = (t_k >= 0) ? u_qkv_f32[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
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
      const int64_t goff = (static_cast<int64_t>(t_q) * 8 + h) * 32 + lane;
      if constexpr (kOutGBf16) {
        reinterpret_cast<uint16_t*>(grad_g_out)[goff] = f32_to_bf16(ggs[r]);
      } else {
        reinterpret_cast<float*>(grad_g_out)[goff] = ggs[r];
      }
      grad_qkv_f32[static_cast<int64_t>(t_q) * 768 + h * 32 + lane] = gqs[r];
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b2_stream_stage1_f32g_kernel(
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,
    float* __restrict__ JA_buf, float* __restrict__ Zv_buf, int n_nodes, int start_ord) {
  c_attn_b2_stream_stage1_f32_body<false>(
      qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, JA_buf, Zv_buf,
      n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b2_stream_stage1_bf16g_kernel(
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,
    const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ dL,
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,
    float* __restrict__ JA_buf, float* __restrict__ Zv_buf, int n_nodes, int start_ord) {
  c_attn_b2_stream_stage1_f32_body<true>(
      qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, JA_buf, Zv_buf,
      n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 3) c_attn_b2_stream_stage2_f32_kernel(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ dL,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ JA_buf,
    const float* __restrict__ Zv_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32,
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
        sQ[rr][lane]  = qkv_f32[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sUQ[rr][lane] = u_qkv_f32[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sG[rr][lane]  = grad_out_f32[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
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
      *reinterpret_cast<float2*>(&grad_qkv_f32[base + 256]) = gks[r];
      *reinterpret_cast<float2*>(&grad_qkv_f32[base + 512]) = gvs[r];
    }
  }
}

// Streaming B1-in-B2 Pass 1 & Pass 2 (L > 128, exact FP32 math + fused FP32 prior add)
template <bool kOutBf16>
__device__ __forceinline__ void c_attn_b1_b2_stream_pass1_f32_body(
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ P,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out,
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

  const bool has_prior = (prior_dqkv_f32 != nullptr);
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
    sG[w4 + r][lane] = (t_q >= 0) ? grad_out_f32[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane] : 0.0f;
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
      sTile[rr][lane] = (t_v >= 0) ? qkv_f32[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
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
      sTile[rr][lane] = (t_k >= 0) ? qkv_f32[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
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
      if (has_prior) v = __fadd_rn(v, prior_dqkv_f32[off]);
      if constexpr (kOutBf16) {
        reinterpret_cast<uint16_t*>(dqkv_out)[off] = f32_to_bf16(v);
      } else {
        reinterpret_cast<float*>(dqkv_out)[off] = v;
      }
    }
  }
}

template <bool kOutBf16>
__device__ __forceinline__ void c_attn_b1_b2_stream_pass2_f32_body(
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ P,
    const float* __restrict__ dL_buf,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out,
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

  const bool has_prior = (prior_dqkv_f32 != nullptr);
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
        sQ[rr][lane] = qkv_f32[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sG[rr][lane] = grad_out_f32[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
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
        const float2 pk = *reinterpret_cast<const float2*>(&prior_dqkv_f32[base + 256]);
        const float2 pv = *reinterpret_cast<const float2*>(&prior_dqkv_f32[base + 512]);
        k0 = __fadd_rn(k0, pk.x); k1 = __fadd_rn(k1, pk.y);
        v0 = __fadd_rn(v0, pv.x); v1 = __fadd_rn(v1, pv.y);
      }
      if constexpr (kOutBf16) {
        *reinterpret_cast<uint32_t*>(&reinterpret_cast<uint16_t*>(dqkv_out)[base + 256]) = pack_bf16x2(k0, k1);
        *reinterpret_cast<uint32_t*>(&reinterpret_cast<uint16_t*>(dqkv_out)[base + 512]) = pack_bf16x2(v0, v1);
      } else {
        *reinterpret_cast<float2*>(&reinterpret_cast<float*>(dqkv_out)[base + 256]) = make_float2(k0, k1);
        *reinterpret_cast<float2*>(&reinterpret_cast<float*>(dqkv_out)[base + 512]) = make_float2(v0, v1);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 5) c_attn_b1_b2_stream_pass1_f32out_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ dL_buf, int n_nodes, int start_ord) {
  c_attn_b1_b2_stream_pass1_f32_body<false>(
      grad_out_f32, qkv_f32, P, prior_dqkv_f32,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, dL_buf, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 5) c_attn_b1_b2_stream_pass1_bf16out_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ dL_buf, int n_nodes, int start_ord) {
  c_attn_b1_b2_stream_pass1_f32_body<true>(
      grad_out_f32, qkv_f32, P, prior_dqkv_f32,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, dL_buf, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 5) c_attn_b1_b2_stream_pass2_f32out_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ dL_buf,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8, int n_nodes, int start_ord) {
  c_attn_b1_b2_stream_pass2_f32_body<false>(
      grad_out_f32, qkv_f32, P, dL_buf, prior_dqkv_f32,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8, n_nodes, start_ord);
}

extern "C" __global__ void __launch_bounds__(128, 5) c_attn_b1_b2_stream_pass2_bf16out_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ dL_buf,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ d_bias8, int n_nodes, int start_ord) {
  c_attn_b1_b2_stream_pass2_f32_body<true>(
      grad_out_f32, qkv_f32, P, dL_buf, prior_dqkv_f32,
      row_ptr, csr_edges, center_order, quad_ptr, dqkv_out, d_bias8, n_nodes, start_ord);
}

// =============================================================================
// 4. Head reduction helper (sum_heads8)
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
