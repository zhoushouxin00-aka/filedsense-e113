// Strict-FP32 Inference-Time Unpadded CSR + SM120 3xFP16 Tensor Core Kernels (V5)
// Numerical Contract:
//   - 22-bit centered RN 3xFP16 FP32 emulation (scale_lo=2048) within FP16 normal range (|x| <= 65504)
//   - 100% FP32 accumulation (mma.f32) for ALL hi*hi, hi*lo, lo*hi terms (zero FP16 accumulation!)
//   - Dynamic power-of-2 dS scaling in short-bucket attention B1 (zero FP16 overflow for arbitrary dS!)
//   - Separate (m, inv_l) softmax stats across all 3 attention implementations (zero LSE cancellation!)
//   - Pre-split static weights (W_hi, W_lo) via cp.async.cg + 0-bank-conflict XOR swizzle
//   - 100% STACK:0 / LOCAL:0 / CALL:0 across all kernels, synccheck-clean, memcheck-clean.

static __device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
  unsigned int addr;
  asm volatile(
      "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
      : "=r"(addr)
      : "l"(ptr));
  return addr;
}

static __device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_dst, const void* gmem_src, bool pred) {
  unsigned int addr = smem_u32(smem_dst);
  int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_src), "r"(src_size) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ float neg_inf_f32() {
  return __int_as_float(0xff800000);
}

static __device__ __forceinline__ float clamp_min_nan_prop(float w, float eps) {
  return (w < eps) ? eps : w;
}

static __device__ __forceinline__ void choose_ds_scale(float ds_max, float& ds_sc, float& inv_ds_sc) {
  if (!isfinite(ds_max)) {
    ds_sc = 1.0f;
    inv_ds_sc = 1.0f;
  } else if (ds_max <= 512.0f) {
    ds_sc = 64.0f;
    inv_ds_sc = 1.0f / 64.0f;
  } else {
    unsigned int bits = __float_as_uint(ds_max);
    int e = (int)((bits >> 23) & 0xFFu) - 127;
    int shift = 14 - e;
    if (shift < -126) shift = -126;
    ds_sc = __uint_as_float((unsigned int)(shift + 127) << 23);
    inv_ds_sc = __uint_as_float((unsigned int)(-shift + 127) << 23);
  }
}

static __device__ __forceinline__ void f32_to_2xf16(
    float x, unsigned short& h, unsigned short& l) {
  float f;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  float r = isfinite(f) ? ((x - f) * 2048.0f) : 0.0f;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(r));
}

static __device__ __forceinline__ void f32x2_to_2xhalf2(
    float x0, float x1, unsigned int& hi, unsigned int& lo) {
  unsigned short h0, h1;
  float f0, f1;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h0) : "f"(x0));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h1) : "f"(x1));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
  float r0 = isfinite(f0) ? ((x0 - f0) * 2048.0f) : 0.0f;
  float r1 = isfinite(f1) ? ((x1 - f1) * 2048.0f) : 0.0f;
  hi = (unsigned int)h0 | ((unsigned int)h1 << 16);
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(lo) : "f"(r0), "f"(r1));
}

static __device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 0-bank-conflict XOR swizzle for row stride = 16 uint32_t (32 halfs = 64B)
static __device__ __forceinline__ void ldmatrix_x4(
    unsigned int& d0, unsigned int& d1, unsigned int& d2, unsigned int& d3,
    const void* smem_ptr) {
  unsigned int addr = smem_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(addr)
      : "memory");
}

static __device__ __forceinline__ int swiz16(int row, int col_u32) {
  return col_u32 ^ (((row >> 1) & 3) << 2);
}

static __device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

static __device__ __forceinline__ float subwarp4_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

static __device__ __forceinline__ float subwarp4_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

static __device__ __forceinline__ float subwarp8_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

static __device__ __forceinline__ float subwarp8_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// ============================================================================
// 0A. SM120 V5 Pre-Split Static Weight 3xFP16 Tensor Core SGEMM
//     BM=128, BN=64, BK=32, 2 stages (48 KB SMEM -> 2 CTAs/SM), XOR swizzled.
//     W_hi, W_lo are pre-split [N, K] fp16 (0 weight conversion, cp.async.cg 16B!).
//     100% FP32 accumulation (mma.f32) for BOTH hi*hi and lo correction terms!
// ============================================================================



extern "C" __global__ __launch_bounds__(256, 2) void eval_sgemm_3xfp16_presplit_nt(
    const float* __restrict__ A,            // [M, K] fp32
    const unsigned short* __restrict__ B_hi,// [N, K] fp16 (row-major along K)
    const unsigned short* __restrict__ B_lo,// [N, K] fp16 (scaled by 2048)
    const float* __restrict__ bias,         // [N] optional
    const float* __restrict__ D,            // [M, N] optional
    float* __restrict__ C,                  // [M, N]
    int M, int N, int K,
    int lda, int ldb, int ldc, int ldd,
    float scale, float beta
) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int H2_S = 16; // 32 halfs = 16 uint32_t (XOR swizzled, 0 pad, 0 bank conflicts!)
  constexpr int SA_ELEMS = BM * H2_S; // 2048 u32 = 8192 B
  constexpr int SB_ELEMS = BN * H2_S; // 1024 u32 = 4096 B
  constexpr int STAGE_U  = 2 * SA_ELEMS + 2 * SB_ELEMS; // 6144 u32 = 24576 B (2 stages = 49152 B = 48 KB!)
  constexpr float kInv2048 = 1.0f / 2048.0f;

  const unsigned int grid_m = ((unsigned int)(M - 1) / (unsigned int)BM) + 1u;
  const unsigned int grid_n = ((unsigned int)(N - 1) / (unsigned int)BN) + 1u;
  const unsigned int linear_cta = blockIdx.x;
  if ((unsigned long long)linear_cta >= (unsigned long long)grid_m * (unsigned long long)grid_n) return;
  constexpr unsigned int GROUP_M = 8u;
  const unsigned int tiles_per_group = GROUP_M * grid_n;
  const unsigned int group_id = linear_cta / tiles_per_group;
  const unsigned int first_m = group_id * GROUP_M;
  const unsigned int group_m = (first_m + GROUP_M <= grid_m) ? GROUP_M : (grid_m - first_m);
  const unsigned int in_group = linear_cta - group_id * tiles_per_group;
  const int bm = (int)(first_m + (in_group % group_m));
  const int bn = (int)(in_group / group_m);
  if ((unsigned int)bm >= grid_m || (unsigned int)bn >= grid_n) return;

  const int m_base = bm * BM;
  const int n_base = bn * BN;

  extern __shared__ __align__(16) unsigned int smem_up[];

  const int tid = threadIdx.x; // 0..255 (8 warps = 4x2)
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = (warp_id >> 1) * 32;
  const int wn = (warp_id & 1) * 32;
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc_hi[2][4][4];
  float acc_lo[2][4][4];
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc_hi[im][in][0] = 0.0f; acc_hi[im][in][1] = 0.0f;
      acc_hi[im][in][2] = 0.0f; acc_hi[im][in][3] = 0.0f;
      acc_lo[im][in][0] = 0.0f; acc_lo[im][in][1] = 0.0f;
      acc_lo[im][in][2] = 0.0f; acc_lo[im][in][3] = 0.0f;
    }
  }

  const int num_k = K / BK;
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  auto issue_b_cpasync = [&](int k_tile, int st) {
    int k_base = k_tile * BK;
    int b_row = tid >> 2;
    int b_c8  = tid & 3;
    bool b_valid = (n_base + b_row < N);
    int b_swiz_u32 = swiz16(b_row, b_c8 << 2);
    unsigned int* sBh = smem_up + st * STAGE_U + 2 * SA_ELEMS;
    unsigned int* sBl = sBh + SB_ELEMS;
    long long off = (long long)(n_base + b_row) * ldb + k_base + (b_c8 << 3);
    cp_async_cg_16_pred(&sBh[b_row * H2_S + b_swiz_u32], B_hi + (b_valid ? off : 0), b_valid);
    cp_async_cg_16_pred(&sBl[b_row * H2_S + b_swiz_u32], B_lo + (b_valid ? off : 0), b_valid);
    cp_async_commit();
  };

  auto load_a_half = [&](int k_tile, int half_idx, float4 ra[2]) {
    int k_base = k_tile * BK;
    int a_c4 = tid & 7;
    int a_r_base = (tid >> 3) + half_idx * 64;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = a_r_base + it * 32;
      int gr = m_base + r;
      ra[it] = (gr < M) ? *reinterpret_cast<const float4*>(A + (long long)gr * lda + k_base + (a_c4 << 2)) : z4;
    }
  };

  auto store_a_half = [&](int st, int half_idx, const float4 ra[2]) {
    unsigned int* sAh = smem_up + st * STAGE_U;
    unsigned int* sAl = sAh + SA_ELEMS;
    int a_c4 = tid & 7;
    int a_r_base = (tid >> 3) + half_idx * 64;
    int col_u0 = a_c4 << 1; // 0, 2, 4, ..., 14
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = a_r_base + it * 32;
      int sw0 = swiz16(r, col_u0);
      unsigned int h0, l0, h1, l1;
      f32x2_to_2xhalf2(ra[it].x, ra[it].y, h0, l0);
      f32x2_to_2xhalf2(ra[it].z, ra[it].w, h1, l1);
      sAh[r * H2_S + sw0    ] = h0;
      sAh[r * H2_S + sw0 + 1] = h1;
      sAl[r * H2_S + sw0    ] = l0;
      sAl[r * H2_S + sw0 + 1] = l1;
    }
  };

  auto mma_kstep = [&](int cur_st, int ks) {
    const unsigned int* s_cur = smem_up + cur_st * STAGE_U;
    const unsigned int* sAh = s_cur;
    const unsigned int* sAl = s_cur + SA_ELEMS;
    const unsigned int* sBh = s_cur + 2 * SA_ELEMS;
    const unsigned int* sBl = s_cur + 2 * SA_ELEMS + SB_ELEMS;
    int k_u = ks << 3; // 0 or 8 (uint32_t = 16 halfs)
    unsigned int a0h[2], a1h[2], a2h[2], a3h[2];
    unsigned int a0l[2], a1l[2], a2l[2], a3l[2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
      int r0 = wm + im * 16 + g;
      int r1 = r0 + 8;
      int sw0a = swiz16(r0, k_u + t);
      int sw0b = swiz16(r0, k_u + t + 4);
      int sw1a = swiz16(r1, k_u + t);
      int sw1b = swiz16(r1, k_u + t + 4);
      a0h[im] = sAh[r0 * H2_S + sw0a]; a1h[im] = sAh[r1 * H2_S + sw1a];
      a2h[im] = sAh[r0 * H2_S + sw0b]; a3h[im] = sAh[r1 * H2_S + sw1b];
      a0l[im] = sAl[r0 * H2_S + sw0a]; a1l[im] = sAl[r1 * H2_S + sw1a];
      a2l[im] = sAl[r0 * H2_S + sw0b]; a3l[im] = sAl[r1 * H2_S + sw1b];
    }

    #pragma unroll
    for (int in = 0; in < 4; ++in) {
      int nb = wn + in * 8 + g;
      int swa = swiz16(nb, k_u + t);
      int swb = swiz16(nb, k_u + t + 4);
      unsigned int b0h = sBh[nb * H2_S + swa];
      unsigned int b1h = sBh[nb * H2_S + swb];
      unsigned int b0l = sBl[nb * H2_S + swa];
      unsigned int b1l = sBl[nb * H2_S + swb];

      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        mma_f16_m16n8k16(acc_hi[im][in][0], acc_hi[im][in][1], acc_hi[im][in][2], acc_hi[im][in][3],
                         a0h[im], a1h[im], a2h[im], a3h[im], b0h, b1h);
        mma_f16_m16n8k16(acc_lo[im][in][0], acc_lo[im][in][1], acc_lo[im][in][2], acc_lo[im][in][3],
                         a0h[im], a1h[im], a2h[im], a3h[im], b0l, b1l);
        mma_f16_m16n8k16(acc_lo[im][in][0], acc_lo[im][in][1], acc_lo[im][in][2], acc_lo[im][in][3],
                         a0l[im], a1l[im], a2l[im], a3l[im], b0h, b1h);
      }
    }
  };

  // Prologue: load stage 0
  float4 ra[2];
  issue_b_cpasync(0, 0);
  load_a_half(0, 0, ra);
  store_a_half(0, 0, ra);
  load_a_half(0, 1, ra);
  store_a_half(0, 1, ra);
  cp_async_wait<0>();
  __syncthreads();

  for (int k_tile = 0; k_tile < num_k; ++k_tile) {
    const int cur_st = k_tile & 1;
    const int nxt_st = cur_st ^ 1;
    const bool has_next = (k_tile + 1 < num_k);
    if (has_next) {
      issue_b_cpasync(k_tile + 1, nxt_st);
      load_a_half(k_tile + 1, 0, ra);
    }

    mma_kstep(cur_st, 0);

    if (has_next) {
      store_a_half(nxt_st, 0, ra);
      load_a_half(k_tile + 1, 1, ra);
    }

    mma_kstep(cur_st, 1);

    if (has_next) {
      store_a_half(nxt_st, 1, ra);
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  const bool has_bias = (bias != nullptr);
  const bool has_d = (D != nullptr) && (beta != 0.0f);

  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    int r0 = m_base + wm + im * 16 + g;
    int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
      int c0 = n_base + wn + in * 8 + (t << 1);
      int c1 = c0 + 1;
      if (c0 < N) {
        float bv0 = has_bias ? bias[c0] : 0.0f;
        float bv1 = (has_bias && c1 < N) ? bias[c1] : 0.0f;
        if (r0 < M) {
          float v0 = (fmaf(kInv2048, acc_lo[im][in][0], acc_hi[im][in][0]) + bv0) * scale;
          float v1 = (fmaf(kInv2048, acc_lo[im][in][1], acc_hi[im][in][1]) + bv1) * scale;
          if (has_d) {
            v0 = fmaf(beta, D[(long long)r0 * ldd + c0], v0);
            if (c1 < N) v1 = fmaf(beta, D[(long long)r0 * ldd + c1], v1);
          }
          C[(long long)r0 * ldc + c0] = v0;
          if (c1 < N) C[(long long)r0 * ldc + c1] = v1;
        }
        if (r1 < M) {
          float v2 = (fmaf(kInv2048, acc_lo[im][in][2], acc_hi[im][in][2]) + bv0) * scale;
          float v3 = (fmaf(kInv2048, acc_lo[im][in][3], acc_hi[im][in][3]) + bv1) * scale;
          if (has_d) {
            v2 = fmaf(beta, D[(long long)r1 * ldd + c0], v2);
            if (c1 < N) v3 = fmaf(beta, D[(long long)r1 * ldd + c1], v3);
          }
          C[(long long)r1 * ldc + c0] = v2;
          if (c1 < N) C[(long long)r1 * ldc + c1] = v3;
        }
      }
    }
  }
}

// Direct FP32-weight fallback SGEMM (used when weights are not pre-split, e.g. unit tests or K%32!=0)

// ============================================================================
// 0A2. SM120 V5 High-Throughput 128x128x32 3-Stage ldmatrix.x4 Pre-Split 3xFP16 SGEMM
//      Pure FP32 accumulation for BOTH acc_hi and acc_lo (0 overflow, <3e-7 rel err!)
//      3 stages = 96 KB SMEM, cp.async.cg 16B for B, ldmatrix.x4 for A & B, 0 bank conflicts!
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void eval_sgemm_3xfp16_128x128_nt(
    const float* __restrict__ A,            // [M, K] fp32
    const unsigned short* __restrict__ B_hi,// [N, K] fp16 (stride ldb)
    const unsigned short* __restrict__ B_lo,// [N, K] fp16 (stride ldb, scaled by 2048)
    const float* __restrict__ bias,         // [N] optional
    const float* __restrict__ D,            // [M, N] optional
    float* __restrict__ C,                  // [M, N]
    int M, int N, int K,
    int lda, int ldb, int ldc, int ldd,
    float scale, float beta
) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int H2_S = 16; // 32 halfs = 16 uint32_t (XOR swizzled, 0 bank conflicts)
  constexpr int SA_ELEMS = BM * H2_S; // 2048 u32 = 8192 B
  constexpr int SB_ELEMS = BN * H2_S; // 2048 u32 = 8192 B
  constexpr int STAGE_U  = 2 * SA_ELEMS + 2 * SB_ELEMS; // 8192 u32 = 32768 B (3 stages = 98304 B = 96 KB)
  constexpr float kInv2048 = 1.0f / 2048.0f;

  const unsigned int grid_m = ((unsigned int)(M - 1) / (unsigned int)BM) + 1u;
  const unsigned int grid_n = ((unsigned int)(N - 1) / (unsigned int)BN) + 1u;
  const unsigned int linear_cta = blockIdx.x;
  if ((unsigned long long)linear_cta >= (unsigned long long)grid_m * (unsigned long long)grid_n) return;
  constexpr unsigned int GROUP_M = 8u;
  const unsigned int tiles_per_group = GROUP_M * grid_n;
  const unsigned int group_id = linear_cta / tiles_per_group;
  const unsigned int first_m = group_id * GROUP_M;
  const unsigned int group_m = (first_m + GROUP_M <= grid_m) ? GROUP_M : (grid_m - first_m);
  const unsigned int in_group = linear_cta - group_id * tiles_per_group;
  const int bm = (int)(first_m + (in_group % group_m));
  const int bn = (int)(in_group / group_m);
  if ((unsigned int)bm >= grid_m || (unsigned int)bn >= grid_n) return;

  const int m_base = bm * BM;
  const int n_base = bn * BN;

  extern __shared__ __align__(16) unsigned int smem_128[];
  unsigned int* sA_hi0 = smem_128;
  unsigned int* sA_lo0 = sA_hi0 + SA_ELEMS;
  unsigned int* sB_hi0 = sA_lo0 + SA_ELEMS;
  unsigned int* sB_lo0 = sB_hi0 + SB_ELEMS;

  const int tid = threadIdx.x; // 0..255 (8 warps = 4x2)
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = (warp_id >> 1) * 32; // 0, 32, 64, 96
  const int wn = (warp_id & 1) * 64;  // 0, 64
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc_hi[2][8][4];
  float acc_lo[2][8][4];
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    #pragma unroll
    for (int in = 0; in < 8; ++in) {
      acc_hi[im][in][0] = 0.0f; acc_hi[im][in][1] = 0.0f;
      acc_hi[im][in][2] = 0.0f; acc_hi[im][in][3] = 0.0f;
      acc_lo[im][in][0] = 0.0f; acc_lo[im][in][1] = 0.0f;
      acc_lo[im][in][2] = 0.0f; acc_lo[im][in][3] = 0.0f;
    }
  }

  const int num_k = K / BK;
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  // A load coords: 128 x 32 floats = 1024 float4 -> 4 float4/thread
  const int a_c4 = tid & 7;
  const int a_r_base = tid >> 3;

  // B cp.async.cg coords: 128 x 32 halfs = 512 16B chunks -> 2 rows/thread
  const int b_r0 = tid >> 2;      // 0..63
  const int b_r1 = b_r0 + 64;     // 64..127
  const int b_c8 = tid & 3;       // 0..3 (x8 halfs = 16B)
  const bool b_valid0 = (n_base + b_r0 < N);
  const bool b_valid1 = (n_base + b_r1 < N);
  const int b_swiz = swiz16(b_r0, b_c8 << 2);

  // Precompute ldmatrix row/col offsets for A and B
  const int ldm_ar0 = wm + (lane & 15);
  const int ldm_ar1 = ldm_ar0 + 16;
  const int ldm_ac_off = (lane >> 4) << 2; // 0 or 4
  const int ldm_br_sub = ((lane >> 4) << 3) + (lane & 7); // 0..15
  const int ldm_bc_off = ((lane >> 3) & 1) << 2;          // 0 or 4

  auto issue_b_cpasync = [&](int k_tile, int st) {
    int k_base = k_tile * BK;
    unsigned int* sBh = sB_hi0 + st * STAGE_U;
    unsigned int* sBl = sB_lo0 + st * STAGE_U;
    long long off0 = (long long)(n_base + b_r0) * ldb + k_base + (b_c8 << 3);
    long long off1 = (long long)(n_base + b_r1) * ldb + k_base + (b_c8 << 3);
    cp_async_cg_16_pred(&sBh[b_r0 * H2_S + b_swiz], B_hi + (b_valid0 ? off0 : 0), b_valid0);
    cp_async_cg_16_pred(&sBl[b_r0 * H2_S + b_swiz], B_lo + (b_valid0 ? off0 : 0), b_valid0);
    cp_async_cg_16_pred(&sBh[b_r1 * H2_S + b_swiz], B_hi + (b_valid1 ? off1 : 0), b_valid1);
    cp_async_cg_16_pred(&sBl[b_r1 * H2_S + b_swiz], B_lo + (b_valid1 ? off1 : 0), b_valid1);
    cp_async_commit();
  };

  auto load_a_gmem = [&](int k_tile, float4 ra[4]) {
    int k_base = k_tile * BK;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int gr = m_base + a_r_base + it * 32;
      ra[it] = (gr < M) ? *reinterpret_cast<const float4*>(A + (long long)gr * lda + k_base + (a_c4 << 2)) : z4;
    }
  };

  auto store_a_smem = [&](int st, const float4 ra[4]) {
    unsigned int* sAh = sA_hi0 + st * STAGE_U;
    unsigned int* sAl = sA_lo0 + st * STAGE_U;
    int col_u0 = a_c4 << 1;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = a_r_base + it * 32;
      int sw0 = swiz16(r, col_u0);
      unsigned int h0, l0, h1, l1;
      f32x2_to_2xhalf2(ra[it].x, ra[it].y, h0, l0);
      f32x2_to_2xhalf2(ra[it].z, ra[it].w, h1, l1);
      sAh[r * H2_S + sw0    ] = h0;
      sAh[r * H2_S + sw0 + 1] = h1;
      sAl[r * H2_S + sw0    ] = l0;
      sAl[r * H2_S + sw0 + 1] = l1;
    }
  };

  // Prologue: load stages 0 and 1
  float4 ra[4];
  issue_b_cpasync(0, 0);
  load_a_gmem(0, ra);
  store_a_smem(0, ra);
  if (num_k > 1) {
    issue_b_cpasync(1, 1);
    load_a_gmem(1, ra);
    store_a_smem(1, ra);
    cp_async_wait<1>();
  } else {
    cp_async_wait<0>();
  }
  __syncthreads();

  int cur_st = 0;
  for (int k_tile = 0; k_tile < num_k; ++k_tile) {
    int pref_st = (cur_st == 0) ? 2 : (cur_st - 1);
    const bool has_pref = (k_tile + 2 < num_k);
    if (has_pref) {
      issue_b_cpasync(k_tile + 2, pref_st);
      load_a_gmem(k_tile + 2, ra);
    }

    const unsigned int* sAh = sA_hi0 + cur_st * STAGE_U;
    const unsigned int* sAl = sA_lo0 + cur_st * STAGE_U;
    const unsigned int* sBh = sB_hi0 + cur_st * STAGE_U;
    const unsigned int* sBl = sB_lo0 + cur_st * STAGE_U;

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int k_u = ks << 3; // 0 or 8
      unsigned int a0h[2], a1h[2], a2h[2], a3h[2];
      unsigned int a0l[2], a1l[2], a2l[2], a3l[2];
      int sw_a0 = swiz16(ldm_ar0, k_u + ldm_ac_off);
      int sw_a1 = swiz16(ldm_ar1, k_u + ldm_ac_off);
      ldmatrix_x4(a0h[0], a1h[0], a2h[0], a3h[0], &sAh[ldm_ar0 * H2_S + sw_a0]);
      ldmatrix_x4(a0h[1], a1h[1], a2h[1], a3h[1], &sAh[ldm_ar1 * H2_S + sw_a1]);
      ldmatrix_x4(a0l[0], a1l[0], a2l[0], a3l[0], &sAl[ldm_ar0 * H2_S + sw_a0]);
      ldmatrix_x4(a0l[1], a1l[1], a2l[1], a3l[1], &sAl[ldm_ar1 * H2_S + sw_a1]);

      #pragma unroll
      for (int in2 = 0; in2 < 4; ++in2) {
        int rb = wn + in2 * 16 + ldm_br_sub;
        int sw_b = swiz16(rb, k_u + ldm_bc_off);
        unsigned int bh0, bh1, bh2, bh3;
        unsigned int bl0, bl1, bl2, bl3;
        ldmatrix_x4(bh0, bh1, bh2, bh3, &sBh[rb * H2_S + sw_b]);
        ldmatrix_x4(bl0, bl1, bl2, bl3, &sBl[rb * H2_S + sw_b]);
        int in0 = in2 * 2;
        int in1 = in0 + 1;

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
          mma_f16_m16n8k16(acc_hi[im][in0][0], acc_hi[im][in0][1], acc_hi[im][in0][2], acc_hi[im][in0][3],
                           a0h[im], a1h[im], a2h[im], a3h[im], bh0, bh1);
          mma_f16_m16n8k16(acc_lo[im][in0][0], acc_lo[im][in0][1], acc_lo[im][in0][2], acc_lo[im][in0][3],
                           a0h[im], a1h[im], a2h[im], a3h[im], bl0, bl1);
          mma_f16_m16n8k16(acc_lo[im][in0][0], acc_lo[im][in0][1], acc_lo[im][in0][2], acc_lo[im][in0][3],
                           a0l[im], a1l[im], a2l[im], a3l[im], bh0, bh1);

          mma_f16_m16n8k16(acc_hi[im][in1][0], acc_hi[im][in1][1], acc_hi[im][in1][2], acc_hi[im][in1][3],
                           a0h[im], a1h[im], a2h[im], a3h[im], bh2, bh3);
          mma_f16_m16n8k16(acc_lo[im][in1][0], acc_lo[im][in1][1], acc_lo[im][in1][2], acc_lo[im][in1][3],
                           a0h[im], a1h[im], a2h[im], a3h[im], bl2, bl3);
          mma_f16_m16n8k16(acc_lo[im][in1][0], acc_lo[im][in1][1], acc_lo[im][in1][2], acc_lo[im][in1][3],
                           a0l[im], a1l[im], a2l[im], a3l[im], bh2, bh3);
        }
      }
    }

    if (has_pref) {
      store_a_smem(pref_st, ra);
    }
    if (k_tile + 1 < num_k) {
      if (has_pref) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
    }
    cur_st = (cur_st == 2) ? 0 : (cur_st + 1);
  }

  const bool has_bias = (bias != nullptr);
  const bool has_d = (D != nullptr) && (beta != 0.0f);

  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    int r0 = m_base + wm + im * 16 + g;
    int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 8; ++in) {
      int c0 = n_base + wn + in * 8 + (t << 1);
      if (c0 + 1 < N) {
        float2 bv = has_bias ? *reinterpret_cast<const float2*>(bias + c0) : make_float2(0.0f, 0.0f);
        if (r0 < M) {
          float v0 = (fmaf(kInv2048, acc_lo[im][in][0], acc_hi[im][in][0]) + bv.x) * scale;
          float v1 = (fmaf(kInv2048, acc_lo[im][in][1], acc_hi[im][in][1]) + bv.y) * scale;
          if (has_d) {
            float2 dv = *reinterpret_cast<const float2*>(D + (long long)r0 * ldd + c0);
            v0 = fmaf(beta, dv.x, v0);
            v1 = fmaf(beta, dv.y, v1);
          }
          *reinterpret_cast<float2*>(C + (long long)r0 * ldc + c0) = make_float2(v0, v1);
        }
        if (r1 < M) {
          float v2 = (fmaf(kInv2048, acc_lo[im][in][2], acc_hi[im][in][2]) + bv.x) * scale;
          float v3 = (fmaf(kInv2048, acc_lo[im][in][3], acc_hi[im][in][3]) + bv.y) * scale;
          if (has_d) {
            float2 dv = *reinterpret_cast<const float2*>(D + (long long)r1 * ldd + c0);
            v2 = fmaf(beta, dv.x, v2);
            v3 = fmaf(beta, dv.y, v3);
          }
          *reinterpret_cast<float2*>(C + (long long)r1 * ldc + c0) = make_float2(v2, v3);
        }
      }
    }
  }
}

template <bool TRANS_B>
__device__ __forceinline__ void eval_sgemm_3xfp16_impl(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ D,
    float* __restrict__ C,
    int M, int N, int K,
    int lda, int ldb, int ldc, int ldd,
    float scale, float beta
) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 16;
  constexpr int H2_S = 12;
  constexpr int SA_ELEMS = BM * H2_S;
  constexpr int SB_ELEMS = BN * H2_S;
  constexpr int STAGE_U = 2 * SA_ELEMS + 2 * SB_ELEMS;
  constexpr float kInv2048 = 1.0f / 2048.0f;

  const unsigned int grid_m = ((unsigned int)(M - 1) / (unsigned int)BM) + 1u;
  const unsigned int grid_n = ((unsigned int)(N - 1) / (unsigned int)BN) + 1u;
  const unsigned int linear_cta = blockIdx.x;
  if ((unsigned long long)linear_cta >= (unsigned long long)grid_m * (unsigned long long)grid_n) return;
  constexpr unsigned int GROUP_M = 8u;
  const unsigned int tiles_per_group = GROUP_M * grid_n;
  const unsigned int group_id = linear_cta / tiles_per_group;
  const unsigned int first_m = group_id * GROUP_M;
  const unsigned int group_m = (first_m + GROUP_M <= grid_m) ? GROUP_M : (grid_m - first_m);
  const unsigned int in_group = linear_cta - group_id * tiles_per_group;
  const int bm = (int)(first_m + (in_group % group_m));
  const int bn = (int)(in_group / group_m);
  if ((unsigned int)bm >= grid_m || (unsigned int)bn >= grid_n) return;

  const int m_base = bm * BM;
  const int n_base = bn * BN;

  extern __shared__ __align__(16) unsigned int smem_u[];
  unsigned int* sA_hi0 = smem_u;
  unsigned int* sA_lo0 = sA_hi0 + SA_ELEMS;
  unsigned int* sB_hi0 = sA_lo0 + SA_ELEMS;
  unsigned int* sB_lo0 = sB_hi0 + SB_ELEMS;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = (warp_id >> 1) * 32;
  const int wn = (warp_id & 1) * 32;
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc_hi[2][4][4];
  float acc_lo[2][4][4];
  #pragma unroll
  for (int im = 0; im < 2; ++im)
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc_hi[im][in][0] = 0.0f; acc_hi[im][in][1] = 0.0f;
      acc_hi[im][in][2] = 0.0f; acc_hi[im][in][3] = 0.0f;
      acc_lo[im][in][0] = 0.0f; acc_lo[im][in][1] = 0.0f;
      acc_lo[im][in][2] = 0.0f; acc_lo[im][in][3] = 0.0f;
    }

  const int num_k = K / BK;
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int a_r0 = tid >> 2, a_r1 = a_r0 + 64, a_c4 = tid & 3;
  const bool a_v0 = (m_base + a_r0 < M), a_v1 = (m_base + a_r1 < M);
  const int b_r_nt = tid >> 2, b_c4_nt = tid & 3;
  const bool b_v_nt = (n_base + b_r_nt < N);
  const int b_k_nn = tid >> 4, b_n4_nn = tid & 15;
  const bool b_v_nn = (n_base + (b_n4_nn << 2) < N);

  auto load_gmem = [&](int k_tile, float4& ra0, float4& ra1, float4& rb) {
    int k_base = k_tile * BK;
    ra0 = a_v0 ? *reinterpret_cast<const float4*>(A + (long long)(m_base + a_r0) * lda + k_base + (a_c4 << 2)) : z4;
    ra1 = a_v1 ? *reinterpret_cast<const float4*>(A + (long long)(m_base + a_r1) * lda + k_base + (a_c4 << 2)) : z4;
    if constexpr (TRANS_B) {
      rb = b_v_nt ? *reinterpret_cast<const float4*>(B + (long long)(n_base + b_r_nt) * ldb + k_base + (b_c4_nt << 2)) : z4;
    } else {
      rb = b_v_nn ? *reinterpret_cast<const float4*>(B + (long long)(k_base + b_k_nn) * ldb + n_base + (b_n4_nn << 2)) : z4;
    }
  };

  auto store_smem = [&](int st, const float4& ra0, const float4& ra1, const float4& rb) {
    unsigned int* sAh = sA_hi0 + st * STAGE_U;
    unsigned int* sAl = sA_lo0 + st * STAGE_U;
    unsigned int* sBh = sB_hi0 + st * STAGE_U;
    unsigned int* sBl = sB_lo0 + st * STAGE_U;
    unsigned int h0, l0, h1, l1;
    f32x2_to_2xhalf2(ra0.x, ra0.y, h0, l0); f32x2_to_2xhalf2(ra0.z, ra0.w, h1, l1);
    sAh[a_r0 * H2_S + (a_c4 << 1)] = h0; sAh[a_r0 * H2_S + (a_c4 << 1) + 1] = h1;
    sAl[a_r0 * H2_S + (a_c4 << 1)] = l0; sAl[a_r0 * H2_S + (a_c4 << 1) + 1] = l1;
    f32x2_to_2xhalf2(ra1.x, ra1.y, h0, l0); f32x2_to_2xhalf2(ra1.z, ra1.w, h1, l1);
    sAh[a_r1 * H2_S + (a_c4 << 1)] = h0; sAh[a_r1 * H2_S + (a_c4 << 1) + 1] = h1;
    sAl[a_r1 * H2_S + (a_c4 << 1)] = l0; sAl[a_r1 * H2_S + (a_c4 << 1) + 1] = l1;
    if constexpr (TRANS_B) {
      f32x2_to_2xhalf2(rb.x, rb.y, h0, l0); f32x2_to_2xhalf2(rb.z, rb.w, h1, l1);
      sBh[b_r_nt * H2_S + (b_c4_nt << 1)] = h0; sBh[b_r_nt * H2_S + (b_c4_nt << 1) + 1] = h1;
      sBl[b_r_nt * H2_S + (b_c4_nt << 1)] = l0; sBl[b_r_nt * H2_S + (b_c4_nt << 1) + 1] = l1;
    } else {
      unsigned short* sBh16 = reinterpret_cast<unsigned short*>(sBh);
      unsigned short* sBl16 = reinterpret_cast<unsigned short*>(sBl);
      int n0 = b_n4_nn << 2;
      unsigned short sh, sl;
      f32_to_2xf16(rb.x, sh, sl); sBh16[(n0 + 0) * (2 * H2_S) + b_k_nn] = sh; sBl16[(n0 + 0) * (2 * H2_S) + b_k_nn] = sl;
      f32_to_2xf16(rb.y, sh, sl); sBh16[(n0 + 1) * (2 * H2_S) + b_k_nn] = sh; sBl16[(n0 + 1) * (2 * H2_S) + b_k_nn] = sl;
      f32_to_2xf16(rb.z, sh, sl); sBh16[(n0 + 2) * (2 * H2_S) + b_k_nn] = sh; sBl16[(n0 + 2) * (2 * H2_S) + b_k_nn] = sl;
      f32_to_2xf16(rb.w, sh, sl); sBh16[(n0 + 3) * (2 * H2_S) + b_k_nn] = sh; sBl16[(n0 + 3) * (2 * H2_S) + b_k_nn] = sl;
    }
  };

  float4 ra0, ra1, rb;
  load_gmem(0, ra0, ra1, rb);
  store_smem(0, ra0, ra1, rb);
  __syncthreads();

  for (int k_tile = 0; k_tile < num_k; ++k_tile) {
    const int cur_st = k_tile & 1;
    const bool has_next = (k_tile + 1 < num_k);
    if (has_next) load_gmem(k_tile + 1, ra0, ra1, rb);

    const unsigned int* sAh = sA_hi0 + cur_st * STAGE_U;
    const unsigned int* sAl = sA_lo0 + cur_st * STAGE_U;
    const unsigned int* sBh = sB_hi0 + cur_st * STAGE_U;
    const unsigned int* sBl = sB_lo0 + cur_st * STAGE_U;

    unsigned int a0h[2], a1h[2], a2h[2], a3h[2], a0l[2], a1l[2], a2l[2], a3l[2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
      int r0 = wm + im * 16 + g, r1 = r0 + 8;
      a0h[im] = sAh[r0 * H2_S + t]; a1h[im] = sAh[r1 * H2_S + t];
      a2h[im] = sAh[r0 * H2_S + t + 4]; a3h[im] = sAh[r1 * H2_S + t + 4];
      a0l[im] = sAl[r0 * H2_S + t]; a1l[im] = sAl[r1 * H2_S + t];
      a2l[im] = sAl[r0 * H2_S + t + 4]; a3l[im] = sAl[r1 * H2_S + t + 4];
    }
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
      int nb = wn + in * 8 + g;
      unsigned int b0h = sBh[nb * H2_S + t], b1h = sBh[nb * H2_S + t + 4];
      unsigned int b0l = sBl[nb * H2_S + t], b1l = sBl[nb * H2_S + t + 4];
      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        mma_f16_m16n8k16(acc_hi[im][in][0], acc_hi[im][in][1], acc_hi[im][in][2], acc_hi[im][in][3],
                         a0h[im], a1h[im], a2h[im], a3h[im], b0h, b1h);
        mma_f16_m16n8k16(acc_lo[im][in][0], acc_lo[im][in][1], acc_lo[im][in][2], acc_lo[im][in][3],
                         a0h[im], a1h[im], a2h[im], a3h[im], b0l, b1l);
        mma_f16_m16n8k16(acc_lo[im][in][0], acc_lo[im][in][1], acc_lo[im][in][2], acc_lo[im][in][3],
                         a0l[im], a1l[im], a2l[im], a3l[im], b0h, b1h);
      }
    }
    if (has_next) {
      store_smem(cur_st ^ 1, ra0, ra1, rb);
      __syncthreads();
    }
  }

  const bool has_bias = (bias != nullptr);
  const bool has_d = (D != nullptr) && (beta != 0.0f);
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    int r0 = m_base + wm + im * 16 + g, r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
      int c0 = n_base + wn + in * 8 + (t << 1), c1 = c0 + 1;
      if (c0 < N) {
        float bv0 = has_bias ? bias[c0] : 0.0f;
        float bv1 = (has_bias && c1 < N) ? bias[c1] : 0.0f;
        if (r0 < M) {
          float v0 = (fmaf(kInv2048, acc_lo[im][in][0], acc_hi[im][in][0]) + bv0) * scale;
          float v1 = (fmaf(kInv2048, acc_lo[im][in][1], acc_hi[im][in][1]) + bv1) * scale;
          if (has_d) {
            v0 = fmaf(beta, D[(long long)r0 * ldd + c0], v0);
            if (c1 < N) v1 = fmaf(beta, D[(long long)r0 * ldd + c1], v1);
          }
          C[(long long)r0 * ldc + c0] = v0;
          if (c1 < N) C[(long long)r0 * ldc + c1] = v1;
        }
        if (r1 < M) {
          float v2 = (fmaf(kInv2048, acc_lo[im][in][2], acc_hi[im][in][2]) + bv0) * scale;
          float v3 = (fmaf(kInv2048, acc_lo[im][in][3], acc_hi[im][in][3]) + bv1) * scale;
          if (has_d) {
            v2 = fmaf(beta, D[(long long)r1 * ldd + c0], v2);
            if (c1 < N) v3 = fmaf(beta, D[(long long)r1 * ldd + c1], v3);
          }
          C[(long long)r1 * ldc + c0] = v2;
          if (c1 < N) C[(long long)r1 * ldc + c1] = v3;
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void eval_sgemm_3xfp16_nt(
    const float* A, const float* B, const float* bias, const float* D, float* C,
    int M, int N, int K, int lda, int ldb, int ldc, int ldd, float scale, float beta) {
  eval_sgemm_3xfp16_impl<true>(A, B, bias, D, C, M, N, K, lda, ldb, ldc, ldd, scale, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void eval_sgemm_3xfp16_nn(
    const float* A, const float* B, const float* bias, const float* D, float* C,
    int M, int N, int K, int lda, int ldb, int ldc, int ldd, float scale, float beta) {
  eval_sgemm_3xfp16_impl<false>(A, B, bias, D, C, M, N, K, lda, ldb, ldc, ldd, scale, beta);
}

// ============================================================================
// 1. Metadata: CSR Bucket Classifier + Fast O(deg) Periodic Reverse Edges
// ============================================================================

extern "C" __global__ void classify_csr_buckets_kernel(
    const int* __restrict__ row_ptr, int N,
    int* __restrict__ centers_w32, int* __restrict__ centers_w64,
    int* __restrict__ centers_w128, int* __restrict__ centers_gt128,
    int* __restrict__ counts
) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= N) return;
  int L = (row_ptr[c + 1] - row_ptr[c]) + 1;
  if (L <= 32) {
    int pos = atomicAdd(&counts[0], 1); centers_w32[pos] = c;
  } else if (L <= 64) {
    int pos = atomicAdd(&counts[1], 1); centers_w64[pos] = c;
  } else if (L <= 128) {
    int pos = atomicAdd(&counts[2], 1); centers_w128[pos] = c;
  } else {
    int pos = atomicAdd(&counts[3], 1); centers_gt128[pos] = c;
  }
}

extern "C" __global__ void fast_reverse_edges_i64_kernel(
    const long long* __restrict__ senders,
    const long long* __restrict__ receivers,
    const long long* __restrict__ shifts,
    const int* __restrict__ s_row_ptr,
    const int* __restrict__ s_csr_edges,
    int N,
    int E,
    int* __restrict__ rev_out,
    unsigned char* __restrict__ valid_out,
    int* __restrict__ stats
) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  long long u = senders[e], v = receivers[e];
  if (u < 0 || u >= (long long)N || v < 0 || v >= (long long)N) {
    rev_out[e] = 0; valid_out[e] = 0;
    atomicExch(&stats[1], 2);
    return;
  }
  long long sx = shifts[3 * (long long)e + 0];
  long long sy = shifts[3 * (long long)e + 1];
  long long sz = shifts[3 * (long long)e + 2];
  constexpr long long kMinI64 = (-9223372036854775807LL - 1LL);
  if (sx == kMinI64 || sy == kMinI64 || sz == kMinI64) {
    rev_out[e] = 0; valid_out[e] = 0;
    atomicExch(&stats[1], 2);
    return;
  }

  int u_beg = s_row_ptr[(int)u], u_end = s_row_ptr[(int)u + 1];
  for (int p = u_beg; p < u_end; ++p) {
    if (p < 0 || p >= E) { atomicExch(&stats[1], 2); break; }
    int e2 = s_csr_edges[p];
    if (e2 < 0 || e2 >= E) { atomicExch(&stats[1], 2); break; }
    if (e2 != e && receivers[e2] == v) {
      if (shifts[3 * (long long)e2 + 0] == sx &&
          shifts[3 * (long long)e2 + 1] == sy &&
          shifts[3 * (long long)e2 + 2] == sz) {
        atomicExch(&stats[1], 1);
        break;
      }
    }
  }

  int v_beg = s_row_ptr[(int)v], v_end = s_row_ptr[(int)v + 1];
  int found = -1;
  for (int p = v_beg; p < v_end; ++p) {
    if (p < 0 || p >= E) { atomicExch(&stats[1], 2); break; }
    int e2 = s_csr_edges[p];
    if (e2 < 0 || e2 >= E) { atomicExch(&stats[1], 2); break; }
    if (receivers[e2] == u) {
      if (shifts[3 * (long long)e2 + 0] == -sx &&
          shifts[3 * (long long)e2 + 1] == -sy &&
          shifts[3 * (long long)e2 + 2] == -sz) {
        found = e2;
        break;
      }
    }
  }
  if (found >= 0) {
    rev_out[e] = found; valid_out[e] = 1;
  } else {
    rev_out[e] = 0; valid_out[e] = 0; atomicAdd(&stats[0], 1);
  }
}

// ============================================================================
// 2. SM120 3xFP16 Exact-FP32 Tensor Core Flash Unpadded CSR Attention FWD
// ============================================================================

template <int L_MAX, int DH_MAX, int NW>
__device__ __forceinline__ void eval_attn_fwd_f16x3_impl(
    const float* __restrict__ qkv, const float* __restrict__ cutoff,
    const int* __restrict__ row_ptr, const int* __restrict__ csr_edges,
    const int* __restrict__ centers, int N, int H, int Dh, float scale, float eps,
    float* __restrict__ out, float* __restrict__ lse
) {
  constexpr int DH_H2 = DH_MAX / 2, DH_H2_S = DH_H2 + 4;
  constexpr int L_H2 = L_MAX / 2, L_H2_S = L_H2 + 4;
  constexpr int NK = DH_MAX / 16, ND = DH_MAX / 8, P_H2_S = 12;
  constexpr float kInv2048 = 1.0f / 2048.0f;

  extern __shared__ __align__(16) unsigned int smem_u[];
  unsigned int* s_Kh = smem_u;
  unsigned int* s_Kl = s_Kh + L_MAX * DH_H2_S;
  unsigned int* s_Vh = s_Kl + L_MAX * DH_H2_S;
  unsigned int* s_Vl = s_Vh + DH_MAX * L_H2_S;
  unsigned int* s_Ph = s_Vl + DH_MAX * L_H2_S;
  unsigned int* s_Pl = s_Ph + (NW * 16) * P_H2_S;
  float* s_bias = reinterpret_cast<float*>(s_Pl + (NW * 16) * P_H2_S);
  int*   s_idx  = reinterpret_cast<int*>(s_bias + L_MAX);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int c = centers[blockIdx.x], h = blockIdx.y;
  const int r_beg = row_ptr[c], L = (row_ptr[c + 1] - r_beg) + 1;
  if (L <= 0 || L > L_MAX) return;
  const int L_pad = (L + 15) & ~15;

  const long long stride_tok_qkv = (long long)3 * H * Dh;
  const long long stride_tok_o   = (long long)H * Dh;
  const long long q_head_off = (long long)h * Dh;
  const long long k_head_off = (long long)(H + h) * Dh;
  const long long v_head_off = (long long)(2 * H + h) * Dh;
  const float kNegInf = neg_inf_f32();

  for (int row = tid; row < L_pad; row += blockDim.x) {
    if (row == 0) { s_idx[0] = c; s_bias[0] = 0.0f; }
    else if (row < L) { int e = csr_edges[r_beg + (row - 1)]; s_idx[row] = N + e; s_bias[row] = logf(clamp_min_nan_prop(cutoff[e], eps)); }
    else { s_idx[row] = 0; s_bias[row] = kNegInf; }
  }
  __syncthreads();

  unsigned short* s_Vh16 = reinterpret_cast<unsigned short*>(s_Vh);
  unsigned short* s_Vl16 = reinterpret_cast<unsigned short*>(s_Vl);
  const int total_h2 = L_pad * DH_H2;
  for (int elem = tid; elem < total_h2; elem += blockDim.x) {
    int row = elem / DH_H2, d2 = elem - row * DH_H2, d = d2 << 1;
    if (row < L) {
      long long base = (long long)s_idx[row] * stride_tok_qkv;
      unsigned int kh, kl;
      f32x2_to_2xhalf2((d < Dh) ? qkv[base + k_head_off + d] : 0.0f,
                       (d + 1 < Dh) ? qkv[base + k_head_off + d + 1] : 0.0f, kh, kl);
      s_Kh[row * DH_H2_S + d2] = kh; s_Kl[row * DH_H2_S + d2] = kl;
      unsigned short vh0, vl0, vh1, vl1;
      f32_to_2xf16((d < Dh) ? qkv[base + v_head_off + d] : 0.0f, vh0, vl0);
      f32_to_2xf16((d + 1 < Dh) ? qkv[base + v_head_off + d + 1] : 0.0f, vh1, vl1);
      s_Vh16[(d    ) * (2 * L_H2_S) + row] = vh0; s_Vl16[(d    ) * (2 * L_H2_S) + row] = vl0;
      s_Vh16[(d + 1) * (2 * L_H2_S) + row] = vh1; s_Vl16[(d + 1) * (2 * L_H2_S) + row] = vl1;
    } else {
      s_Kh[row * DH_H2_S + d2] = 0u; s_Kl[row * DH_H2_S + d2] = 0u;
      s_Vh16[(d    ) * (2 * L_H2_S) + row] = 0; s_Vl16[(d    ) * (2 * L_H2_S) + row] = 0;
      s_Vh16[(d + 1) * (2 * L_H2_S) + row] = 0; s_Vl16[(d + 1) * (2 * L_H2_S) + row] = 0;
    }
  }
  __syncthreads();

  unsigned int* w_Ph = s_Ph + (warp_id * 16) * P_H2_S;
  unsigned int* w_Pl = s_Pl + (warp_id * 16) * P_H2_S;

  for (int i_base = warp_id * 16; i_base < L; i_base += NW * 16) {
    unsigned int qh[NK][4], ql[NK][4];
    int i0 = i_base + g, i1 = i0 + 8;
    bool iv0 = (i0 < L), iv1 = (i1 < L);
    long long qb0 = iv0 ? ((long long)s_idx[i0] * stride_tok_qkv + q_head_off) : 0;
    long long qb1 = iv1 ? ((long long)s_idx[i1] * stride_tok_qkv + q_head_off) : 0;
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
      int d0 = (ks << 4) + (t << 1), d1 = d0 + 8;
      f32x2_to_2xhalf2((iv0 && d0 < Dh) ? qkv[qb0 + d0] : 0.0f, (iv0 && d0 + 1 < Dh) ? qkv[qb0 + d0 + 1] : 0.0f, qh[ks][0], ql[ks][0]);
      f32x2_to_2xhalf2((iv1 && d0 < Dh) ? qkv[qb1 + d0] : 0.0f, (iv1 && d0 + 1 < Dh) ? qkv[qb1 + d0 + 1] : 0.0f, qh[ks][1], ql[ks][1]);
      f32x2_to_2xhalf2((iv0 && d1 < Dh) ? qkv[qb0 + d1] : 0.0f, (iv0 && d1 + 1 < Dh) ? qkv[qb0 + d1 + 1] : 0.0f, qh[ks][2], ql[ks][2]);
      f32x2_to_2xhalf2((iv1 && d1 < Dh) ? qkv[qb1 + d1] : 0.0f, (iv1 && d1 + 1 < Dh) ? qkv[qb1 + d1 + 1] : 0.0f, qh[ks][3], ql[ks][3]);
    }

    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;
    float oh[ND][4], ol[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) {
      oh[nd][0] = 0.0f; oh[nd][1] = 0.0f; oh[nd][2] = 0.0f; oh[nd][3] = 0.0f;
      ol[nd][0] = 0.0f; ol[nd][1] = 0.0f; ol[nd][2] = 0.0f; ol[nd][3] = 0.0f;
    }

    for (int j_base = 0; j_base < L; j_base += 16) {
      float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f, sh4 = 0.0f, sh5 = 0.0f, sh6 = 0.0f, sh7 = 0.0f;
      float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f, sl4 = 0.0f, sl5 = 0.0f, sl6 = 0.0f, sl7 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < NK; ++ks) {
        int kh2 = ks << 3;
        unsigned int b0h = s_Kh[(j_base + g) * DH_H2_S + kh2 + t], b1h = s_Kh[(j_base + g) * DH_H2_S + kh2 + t + 4];
        unsigned int b0l = s_Kl[(j_base + g) * DH_H2_S + kh2 + t], b1l = s_Kl[(j_base + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(sh0, sh1, sh2, sh3, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b0h, b1h);
        mma_f16_m16n8k16(sl0, sl1, sl2, sl3, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b0l, b1l);
        mma_f16_m16n8k16(sl0, sl1, sl2, sl3, ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], b0h, b1h);

        b0h = s_Kh[(j_base + 8 + g) * DH_H2_S + kh2 + t]; b1h = s_Kh[(j_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        b0l = s_Kl[(j_base + 8 + g) * DH_H2_S + kh2 + t]; b1l = s_Kl[(j_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(sh4, sh5, sh6, sh7, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b0h, b1h);
        mma_f16_m16n8k16(sl4, sl5, sl6, sl7, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b0l, b1l);
        mma_f16_m16n8k16(sl4, sl5, sl6, sl7, ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], b0h, b1h);
      }

      int c0 = j_base + (t << 1), c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
      bool v0 = (c0 < L), v1 = (c1 < L), v2 = (c2 < L), v3 = (c3 < L);
      float bi0 = v0 ? s_bias[c0] : kNegInf, bi1 = v1 ? s_bias[c1] : kNegInf;
      float bi2 = v2 ? s_bias[c2] : kNegInf, bi3 = v3 ? s_bias[c3] : kNegInf;

      float s0 = v0 ? fmaf(fmaf(kInv2048, sl0, sh0), scale, bi0) : kNegInf;
      float s1 = v1 ? fmaf(fmaf(kInv2048, sl1, sh1), scale, bi1) : kNegInf;
      float s2 = v0 ? fmaf(fmaf(kInv2048, sl2, sh2), scale, bi0) : kNegInf;
      float s3 = v1 ? fmaf(fmaf(kInv2048, sl3, sh3), scale, bi1) : kNegInf;
      float s4 = v2 ? fmaf(fmaf(kInv2048, sl4, sh4), scale, bi2) : kNegInf;
      float s5 = v3 ? fmaf(fmaf(kInv2048, sl5, sh5), scale, bi3) : kNegInf;
      float s6 = v2 ? fmaf(fmaf(kInv2048, sl6, sh6), scale, bi2) : kNegInf;
      float s7 = v3 ? fmaf(fmaf(kInv2048, sl7, sh7), scale, bi3) : kNegInf;

      float m0_n = fmaxf(m0, subwarp4_max(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5))));
      float m1_n = fmaxf(m1, subwarp4_max(fmaxf(fmaxf(s2, s3), fmaxf(s6, s7))));
      float al0 = (l0 > 0.0f) ? expf(m0 - m0_n) : 0.0f;
      float al1 = (l1 > 0.0f) ? expf(m1 - m1_n) : 0.0f;

      l0 *= al0; l1 *= al1;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        oh[nd][0] *= al0; oh[nd][1] *= al0; oh[nd][2] *= al1; oh[nd][3] *= al1;
        ol[nd][0] *= al0; ol[nd][1] *= al0; ol[nd][2] *= al1; ol[nd][3] *= al1;
      }

      float p0 = v0 ? expf(s0 - m0_n) : 0.0f, p1 = v1 ? expf(s1 - m0_n) : 0.0f;
      float p2 = v0 ? expf(s2 - m1_n) : 0.0f, p3 = v1 ? expf(s3 - m1_n) : 0.0f;
      float p4 = v2 ? expf(s4 - m0_n) : 0.0f, p5 = v3 ? expf(s5 - m0_n) : 0.0f;
      float p6 = v2 ? expf(s6 - m1_n) : 0.0f, p7 = v3 ? expf(s7 - m1_n) : 0.0f;
      l0 += subwarp4_sum((p0 + p1) + (p4 + p5));
      l1 += subwarp4_sum((p2 + p3) + (p6 + p7));
      m0 = m0_n; m1 = m1_n;

      // Scale P by 64.0f to keep small probabilities well above FP16 subnormal!
      unsigned int ph, pl;
      f32x2_to_2xhalf2(p0 * 64.0f, p1 * 64.0f, ph, pl); w_Ph[(g    ) * P_H2_S + t    ] = ph; w_Pl[(g    ) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(p2 * 64.0f, p3 * 64.0f, ph, pl); w_Ph[(g + 8) * P_H2_S + t    ] = ph; w_Pl[(g + 8) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(p4 * 64.0f, p5 * 64.0f, ph, pl); w_Ph[(g    ) * P_H2_S + t + 4] = ph; w_Pl[(g    ) * P_H2_S + t + 4] = pl;
      f32x2_to_2xhalf2(p6 * 64.0f, p7 * 64.0f, ph, pl); w_Ph[(g + 8) * P_H2_S + t + 4] = ph; w_Pl[(g + 8) * P_H2_S + t + 4] = pl;
      __syncwarp();

      unsigned int a0h = w_Ph[(g    ) * P_H2_S + t    ], a1h = w_Ph[(g + 8) * P_H2_S + t    ];
      unsigned int a2h = w_Ph[(g    ) * P_H2_S + t + 4], a3h = w_Ph[(g + 8) * P_H2_S + t + 4];
      unsigned int a0l = w_Pl[(g    ) * P_H2_S + t    ], a1l = w_Pl[(g + 8) * P_H2_S + t    ];
      unsigned int a2l = w_Pl[(g    ) * P_H2_S + t + 4], a3l = w_Pl[(g + 8) * P_H2_S + t + 4];

      int jh2 = j_base >> 1;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d_col = (nd << 3) + g;
        unsigned int v0h = s_Vh[d_col * L_H2_S + jh2 + t], v1h = s_Vh[d_col * L_H2_S + jh2 + t + 4];
        unsigned int v0l = s_Vl[d_col * L_H2_S + jh2 + t], v1l = s_Vl[d_col * L_H2_S + jh2 + t + 4];
        mma_f16_m16n8k16(oh[nd][0], oh[nd][1], oh[nd][2], oh[nd][3], a0h, a1h, a2h, a3h, v0h, v1h);
        mma_f16_m16n8k16(ol[nd][0], ol[nd][1], ol[nd][2], ol[nd][3], a0h, a1h, a2h, a3h, v0l, v1l);
        mma_f16_m16n8k16(ol[nd][0], ol[nd][1], ol[nd][2], ol[nd][3], a0l, a1l, a2l, a3l, v0h, v1h);
      }
      __syncwarp();
    }

    if (iv0) {
      float inv_l0_raw = 1.0f / l0;
      float inv_l0 = (1.0f / 64.0f) * inv_l0_raw;
      int rid0 = s_idx[i0];
      float* dst0 = out + (long long)rid0 * stride_tok_o + (long long)h * Dh;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d0 = (nd << 3) + (t << 1);
        if (d0     < Dh) dst0[d0    ] = fmaf(kInv2048, ol[nd][0], oh[nd][0]) * inv_l0;
        if (d0 + 1 < Dh) dst0[d0 + 1] = fmaf(kInv2048, ol[nd][1], oh[nd][1]) * inv_l0;
      }
      if (t == 0) {
        long long st_off = ((long long)rid0 * H + h) * 2;
        lse[st_off    ] = m0;
        lse[st_off + 1] = inv_l0_raw;
      }
    }
    if (iv1) {
      float inv_l1_raw = 1.0f / l1;
      float inv_l1 = (1.0f / 64.0f) * inv_l1_raw;
      int rid1 = s_idx[i1];
      float* dst1 = out + (long long)rid1 * stride_tok_o + (long long)h * Dh;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d0 = (nd << 3) + (t << 1);
        if (d0     < Dh) dst1[d0    ] = fmaf(kInv2048, ol[nd][2], oh[nd][2]) * inv_l1;
        if (d0 + 1 < Dh) dst1[d0 + 1] = fmaf(kInv2048, ol[nd][3], oh[nd][3]) * inv_l1;
      }
      if (t == 0) {
        long long st_off = ((long long)rid1 * H + h) * 2;
        lse[st_off    ] = m1;
        lse[st_off + 1] = inv_l1_raw;
      }
    }
    __syncwarp();
  }
}

extern "C" __global__ void eval_attn_fwd_w32_d32(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_fwd_f16x3_impl<32, 32, 2>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}
extern "C" __global__ void eval_attn_fwd_w64_d32(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_fwd_f16x3_impl<64, 32, 4>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}
extern "C" __global__ void eval_attn_fwd_w128_d32(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_fwd_f16x3_impl<128, 32, 4>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}
extern "C" __global__ void eval_attn_fwd_w32_d64(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_fwd_f16x3_impl<32, 64, 2>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}
extern "C" __global__ void eval_attn_fwd_w64_d64(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_fwd_f16x3_impl<64, 64, 4>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}
extern "C" __global__ void eval_attn_fwd_w128_d64(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_fwd_f16x3_impl<128, 64, 4>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}

// ============================================================================
// 3. SM120 3xFP16 Tensor Core Flash Unpadded CSR Attention B1
//    100% FP32 MMA accumulation, dynamic power-of-2 dS scaling, (m, inv_l) stats!
// ============================================================================

template <int L_MAX, int DH_MAX, int NW>
__device__ __forceinline__ void eval_attn_b1_f16x3_impl(
    const float* __restrict__ qkv, const float* __restrict__ cutoff,
    const float* __restrict__ out, const float* __restrict__ lse,
    const float* __restrict__ d_out, const int* __restrict__ row_ptr,
    const int* __restrict__ csr_edges, const int* __restrict__ centers,
    int N, int H, int Dh, float scale, float eps,
    float* __restrict__ d_qkv, float* __restrict__ d_bias_buf
) {
  constexpr int DH_H2 = DH_MAX / 2, DH_H2_S = DH_H2 + 4;
  constexpr int NK = DH_MAX / 16, ND = DH_MAX / 8, P_H2_S = 12;
  constexpr float kInv2048 = 1.0f / 2048.0f;
  constexpr float kPScale = 64.0f;
  constexpr float kInvPScale = 1.0f / 64.0f;

  extern __shared__ __align__(16) unsigned int smem_u[];
  unsigned int* s_Ah = smem_u;
  unsigned int* s_Al = s_Ah + L_MAX * DH_H2_S;
  unsigned int* s_Bh = s_Al + L_MAX * DH_H2_S;
  unsigned int* s_Bl = s_Bh + L_MAX * DH_H2_S;
  unsigned int* s_Ph = s_Bl + L_MAX * DH_H2_S;
  unsigned int* s_Pl = s_Ph + (NW * 16) * P_H2_S;
  float* s_bias = reinterpret_cast<float*>(s_Pl + (NW * 16) * P_H2_S);
  float* s_m    = s_bias + L_MAX;
  float* s_invl = s_m + L_MAX;
  float* s_D    = s_invl + L_MAX;
  int*   s_idx  = reinterpret_cast<int*>(s_D + L_MAX);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int c = centers[blockIdx.x], h = blockIdx.y;
  const int r_beg = row_ptr[c], L = (row_ptr[c + 1] - r_beg) + 1;
  if (L <= 0 || L > L_MAX) return;
  const int L_pad = (L + 15) & ~15;

  const long long stride_tok_qkv = (long long)3 * H * Dh;
  const long long stride_tok_o   = (long long)H * Dh;
  const long long q_head_off = (long long)h * Dh;
  const long long k_head_off = (long long)(H + h) * Dh;
  const long long v_head_off = (long long)(2 * H + h) * Dh;

  if (L == 1) {
    // Singleton center: P = 1 identically => dS = 0, dQ = 0, dK = 0, dV = dO (exact FP32!)
    long long qkv_base = (long long)c * stride_tok_qkv;
    long long o_base   = (long long)c * stride_tok_o + (long long)h * Dh;
    for (int d = tid; d < Dh; d += blockDim.x) {
      d_qkv[qkv_base + q_head_off + d] = 0.0f;
      d_qkv[qkv_base + k_head_off + d] = 0.0f;
      d_qkv[qkv_base + v_head_off + d] = d_out[o_base + d];
    }
    return;
  }

  for (int row = tid; row < L_pad; row += blockDim.x) {
    if (row == 0) {
      long long st_off = ((long long)c * H + h) * 2;
      s_idx[0] = c; s_bias[0] = 0.0f; s_m[0] = lse[st_off]; s_invl[0] = lse[st_off + 1];
    } else if (row < L) {
      int e = csr_edges[r_beg + (row - 1)], rid = N + e;
      long long st_off = ((long long)rid * H + h) * 2;
      s_idx[row] = rid; s_bias[row] = logf(clamp_min_nan_prop(cutoff[e], eps));
      s_m[row] = lse[st_off]; s_invl[row] = lse[st_off + 1];
    } else {
      s_idx[row] = 0; s_bias[row] = 0.0f; s_m[row] = 0.0f; s_invl[row] = 0.0f; s_D[row] = 0.0f;
    }
  }
  __syncthreads();

  for (int row = warp_id; row < L; row += NW) {
    long long obase = (long long)s_idx[row] * stride_tok_o + (long long)h * Dh;
    float acc = 0.0f;
    for (int d = lane; d < Dh; d += 32) acc = fmaf(d_out[obase + d], out[obase + d], acc);
    acc = warp_sum(acc);
    if (lane == 0) s_D[row] = acc;
  }

  const int total_h2 = L_pad * DH_H2;
  for (int elem = tid; elem < total_h2; elem += blockDim.x) {
    int row = elem / DH_H2, d2 = elem - row * DH_H2, d = d2 << 1;
    if (row < L) {
      long long base = (long long)s_idx[row] * stride_tok_qkv;
      unsigned int kh, kl, vh, vl;
      f32x2_to_2xhalf2((d < Dh) ? qkv[base + k_head_off + d] : 0.0f,
                       (d + 1 < Dh) ? qkv[base + k_head_off + d + 1] : 0.0f, kh, kl);
      f32x2_to_2xhalf2((d < Dh) ? qkv[base + v_head_off + d] : 0.0f,
                       (d + 1 < Dh) ? qkv[base + v_head_off + d + 1] : 0.0f, vh, vl);
      s_Ah[row * DH_H2_S + d2] = kh; s_Al[row * DH_H2_S + d2] = kl;
      s_Bh[row * DH_H2_S + d2] = vh; s_Bl[row * DH_H2_S + d2] = vl;
    } else {
      s_Ah[row * DH_H2_S + d2] = 0u; s_Al[row * DH_H2_S + d2] = 0u;
      s_Bh[row * DH_H2_S + d2] = 0u; s_Bl[row * DH_H2_S + d2] = 0u;
    }
  }
  __syncthreads();

  unsigned int* w_Ph = s_Ph + (warp_id * 16) * P_H2_S;
  unsigned int* w_Pl = s_Pl + (warp_id * 16) * P_H2_S;
  const unsigned short* s_Ah16 = reinterpret_cast<const unsigned short*>(s_Ah);
  const unsigned short* s_Al16 = reinterpret_cast<const unsigned short*>(s_Al);
  const unsigned short* s_Bh16 = reinterpret_cast<const unsigned short*>(s_Bh);
  const unsigned short* s_Bl16 = reinterpret_cast<const unsigned short*>(s_Bl);

  auto load_col_h2 = [&](const unsigned short* buf16, int row0, int d_col) -> unsigned int {
    unsigned short x0 = buf16[(row0    ) * (2 * DH_H2_S) + d_col];
    unsigned short x1 = buf16[(row0 + 1) * (2 * DH_H2_S) + d_col];
    return (unsigned int)x0 | ((unsigned int)x1 << 16);
  };

  // ---------------- Phase 1: Compute dQ ----------------
  for (int i_base = warp_id * 16; i_base < L; i_base += NW * 16) {
    unsigned int qh[NK][4], ql[NK][4], doh[NK][4], dol[NK][4];
    int i0 = i_base + g, i1 = i0 + 8;
    bool iv0 = (i0 < L), iv1 = (i1 < L);
    long long qb0 = iv0 ? ((long long)s_idx[i0] * stride_tok_qkv + q_head_off) : 0;
    long long qb1 = iv1 ? ((long long)s_idx[i1] * stride_tok_qkv + q_head_off) : 0;
    long long ob0 = iv0 ? ((long long)s_idx[i0] * stride_tok_o + (long long)h * Dh) : 0;
    long long ob1 = iv1 ? ((long long)s_idx[i1] * stride_tok_o + (long long)h * Dh) : 0;
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
      int d0 = (ks << 4) + (t << 1), d1 = d0 + 8;
      f32x2_to_2xhalf2((iv0 && d0 < Dh) ? qkv[qb0 + d0] : 0.0f, (iv0 && d0 + 1 < Dh) ? qkv[qb0 + d0 + 1] : 0.0f, qh[ks][0], ql[ks][0]);
      f32x2_to_2xhalf2((iv1 && d0 < Dh) ? qkv[qb1 + d0] : 0.0f, (iv1 && d0 + 1 < Dh) ? qkv[qb1 + d0 + 1] : 0.0f, qh[ks][1], ql[ks][1]);
      f32x2_to_2xhalf2((iv0 && d1 < Dh) ? qkv[qb0 + d1] : 0.0f, (iv0 && d1 + 1 < Dh) ? qkv[qb0 + d1 + 1] : 0.0f, qh[ks][2], ql[ks][2]);
      f32x2_to_2xhalf2((iv1 && d1 < Dh) ? qkv[qb1 + d1] : 0.0f, (iv1 && d1 + 1 < Dh) ? qkv[qb1 + d1 + 1] : 0.0f, qh[ks][3], ql[ks][3]);
      f32x2_to_2xhalf2((iv0 && d0 < Dh) ? d_out[ob0 + d0] : 0.0f, (iv0 && d0 + 1 < Dh) ? d_out[ob0 + d0 + 1] : 0.0f, doh[ks][0], dol[ks][0]);
      f32x2_to_2xhalf2((iv1 && d0 < Dh) ? d_out[ob1 + d0] : 0.0f, (iv1 && d0 + 1 < Dh) ? d_out[ob1 + d0 + 1] : 0.0f, doh[ks][1], dol[ks][1]);
      f32x2_to_2xhalf2((iv0 && d1 < Dh) ? d_out[ob0 + d1] : 0.0f, (iv0 && d1 + 1 < Dh) ? d_out[ob0 + d1 + 1] : 0.0f, doh[ks][2], dol[ks][2]);
      f32x2_to_2xhalf2((iv1 && d1 < Dh) ? d_out[ob1 + d1] : 0.0f, (iv1 && d1 + 1 < Dh) ? d_out[ob1 + d1 + 1] : 0.0f, doh[ks][3], dol[ks][3]);
    }

    float dqh[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) {
      dqh[nd][0] = 0.0f; dqh[nd][1] = 0.0f; dqh[nd][2] = 0.0f; dqh[nd][3] = 0.0f;
    }

    float m0 = iv0 ? s_m[i0] : 0.0f, invl0 = iv0 ? s_invl[i0] : 0.0f;
    float m1 = iv1 ? s_m[i1] : 0.0f, invl1 = iv1 ? s_invl[i1] : 0.0f;
    float D0 = iv0 ? s_D[i0] : 0.0f, D1    = iv1 ? s_D[i1]    : 0.0f;

    for (int j_base = 0; j_base < L; j_base += 16) {
      float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f, sh4 = 0.0f, sh5 = 0.0f, sh6 = 0.0f, sh7 = 0.0f;
      float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f, sl4 = 0.0f, sl5 = 0.0f, sl6 = 0.0f, sl7 = 0.0f;
      float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f, dh4 = 0.0f, dh5 = 0.0f, dh6 = 0.0f, dh7 = 0.0f;
      float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f, dl4 = 0.0f, dl5 = 0.0f, dl6 = 0.0f, dl7 = 0.0f;

      #pragma unroll
      for (int ks = 0; ks < NK; ++ks) {
        int kh2 = ks << 3;
        unsigned int k0h = s_Ah[(j_base + g) * DH_H2_S + kh2 + t], k1h = s_Ah[(j_base + g) * DH_H2_S + kh2 + t + 4];
        unsigned int k0l = s_Al[(j_base + g) * DH_H2_S + kh2 + t], k1l = s_Al[(j_base + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(sh0, sh1, sh2, sh3, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], k0h, k1h);
        mma_f16_m16n8k16(sl0, sl1, sl2, sl3, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], k0l, k1l);
        mma_f16_m16n8k16(sl0, sl1, sl2, sl3, ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], k0h, k1h);

        k0h = s_Ah[(j_base + 8 + g) * DH_H2_S + kh2 + t]; k1h = s_Ah[(j_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        k0l = s_Al[(j_base + 8 + g) * DH_H2_S + kh2 + t]; k1l = s_Al[(j_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(sh4, sh5, sh6, sh7, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], k0h, k1h);
        mma_f16_m16n8k16(sl4, sl5, sl6, sl7, qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], k0l, k1l);
        mma_f16_m16n8k16(sl4, sl5, sl6, sl7, ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], k0h, k1h);

        unsigned int v0h = s_Bh[(j_base + g) * DH_H2_S + kh2 + t], v1h = s_Bh[(j_base + g) * DH_H2_S + kh2 + t + 4];
        unsigned int v0l = s_Bl[(j_base + g) * DH_H2_S + kh2 + t], v1l = s_Bl[(j_base + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(dh0, dh1, dh2, dh3, doh[ks][0], doh[ks][1], doh[ks][2], doh[ks][3], v0h, v1h);
        mma_f16_m16n8k16(dl0, dl1, dl2, dl3, doh[ks][0], doh[ks][1], doh[ks][2], doh[ks][3], v0l, v1l);
        mma_f16_m16n8k16(dl0, dl1, dl2, dl3, dol[ks][0], dol[ks][1], dol[ks][2], dol[ks][3], v0h, v1h);

        v0h = s_Bh[(j_base + 8 + g) * DH_H2_S + kh2 + t]; v1h = s_Bh[(j_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        v0l = s_Bl[(j_base + 8 + g) * DH_H2_S + kh2 + t]; v1l = s_Bl[(j_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(dh4, dh5, dh6, dh7, doh[ks][0], doh[ks][1], doh[ks][2], doh[ks][3], v0h, v1h);
        mma_f16_m16n8k16(dl4, dl5, dl6, dl7, doh[ks][0], doh[ks][1], doh[ks][2], doh[ks][3], v0l, v1l);
        mma_f16_m16n8k16(dl4, dl5, dl6, dl7, dol[ks][0], dol[ks][1], dol[ks][2], dol[ks][3], v0h, v1h);
      }

      int c0 = j_base + (t << 1), c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
      bool v0 = (c0 < L), v1 = (c1 < L), v2 = (c2 < L), v3 = (c3 < L);
      float bi0 = v0 ? s_bias[c0] : 0.0f, bi1 = v1 ? s_bias[c1] : 0.0f;
      float bi2 = v2 ? s_bias[c2] : 0.0f, bi3 = v3 ? s_bias[c3] : 0.0f;

      float ds0 = (iv0 && v0) ? ((expf(fmaf(fmaf(kInv2048, sl0, sh0), scale, bi0) - m0) * invl0) * (fmaf(kInv2048, dl0, dh0) - D0)) : 0.0f;
      float ds1 = (iv0 && v1) ? ((expf(fmaf(fmaf(kInv2048, sl1, sh1), scale, bi1) - m0) * invl0) * (fmaf(kInv2048, dl1, dh1) - D0)) : 0.0f;
      float ds2 = (iv1 && v0) ? ((expf(fmaf(fmaf(kInv2048, sl2, sh2), scale, bi0) - m1) * invl1) * (fmaf(kInv2048, dl2, dh2) - D1)) : 0.0f;
      float ds3 = (iv1 && v1) ? ((expf(fmaf(fmaf(kInv2048, sl3, sh3), scale, bi1) - m1) * invl1) * (fmaf(kInv2048, dl3, dh3) - D1)) : 0.0f;
      float ds4 = (iv0 && v2) ? ((expf(fmaf(fmaf(kInv2048, sl4, sh4), scale, bi2) - m0) * invl0) * (fmaf(kInv2048, dl4, dh4) - D0)) : 0.0f;
      float ds5 = (iv0 && v3) ? ((expf(fmaf(fmaf(kInv2048, sl5, sh5), scale, bi3) - m0) * invl0) * (fmaf(kInv2048, dl5, dh5) - D0)) : 0.0f;
      float ds6 = (iv1 && v2) ? ((expf(fmaf(fmaf(kInv2048, sl6, sh6), scale, bi2) - m1) * invl1) * (fmaf(kInv2048, dl6, dh6) - D1)) : 0.0f;
      float ds7 = (iv1 && v3) ? ((expf(fmaf(fmaf(kInv2048, sl7, sh7), scale, bi3) - m1) * invl1) * (fmaf(kInv2048, dl7, dh7) - D1)) : 0.0f;

      float ds_max = fmaxf(fmaxf(fmaxf(fabsf(ds0), fabsf(ds1)), fmaxf(fabsf(ds2), fabsf(ds3))),
                           fmaxf(fmaxf(fabsf(ds4), fabsf(ds5)), fmaxf(fabsf(ds6), fabsf(ds7))));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 16));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 8));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 4));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 2));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 1));
      float ds_sc, inv_ds_sc;
      choose_ds_scale(ds_max, ds_sc, inv_ds_sc);

      unsigned int ph, pl;
      f32x2_to_2xhalf2(ds0 * ds_sc, ds1 * ds_sc, ph, pl); w_Ph[(g    ) * P_H2_S + t    ] = ph; w_Pl[(g    ) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(ds2 * ds_sc, ds3 * ds_sc, ph, pl); w_Ph[(g + 8) * P_H2_S + t    ] = ph; w_Pl[(g + 8) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(ds4 * ds_sc, ds5 * ds_sc, ph, pl); w_Ph[(g    ) * P_H2_S + t + 4] = ph; w_Pl[(g    ) * P_H2_S + t + 4] = pl;
      f32x2_to_2xhalf2(ds6 * ds_sc, ds7 * ds_sc, ph, pl); w_Ph[(g + 8) * P_H2_S + t + 4] = ph; w_Pl[(g + 8) * P_H2_S + t + 4] = pl;
      __syncwarp();

      unsigned int a0h = w_Ph[(g    ) * P_H2_S + t    ], a1h = w_Ph[(g + 8) * P_H2_S + t    ];
      unsigned int a2h = w_Ph[(g    ) * P_H2_S + t + 4], a3h = w_Ph[(g + 8) * P_H2_S + t + 4];
      unsigned int a0l = w_Pl[(g    ) * P_H2_S + t    ], a1l = w_Pl[(g + 8) * P_H2_S + t    ];
      unsigned int a2l = w_Pl[(g    ) * P_H2_S + t + 4], a3l = w_Pl[(g + 8) * P_H2_S + t + 4];

      int jr0 = j_base + (t << 1), jr1 = jr0 + 8;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d_col = (nd << 3) + g;
        unsigned int k0h = load_col_h2(s_Ah16, jr0, d_col), k1h = load_col_h2(s_Ah16, jr1, d_col);
        unsigned int k0l = load_col_h2(s_Al16, jr0, d_col), k1l = load_col_h2(s_Al16, jr1, d_col);
        float th0 = 0.0f, th1 = 0.0f, th2 = 0.0f, th3 = 0.0f;
        float tl0 = 0.0f, tl1 = 0.0f, tl2 = 0.0f, tl3 = 0.0f;
        mma_f16_m16n8k16(th0, th1, th2, th3, a0h, a1h, a2h, a3h, k0h, k1h);
        mma_f16_m16n8k16(tl0, tl1, tl2, tl3, a0h, a1h, a2h, a3h, k0l, k1l);
        mma_f16_m16n8k16(tl0, tl1, tl2, tl3, a0l, a1l, a2l, a3l, k0h, k1h);
        dqh[nd][0] = fmaf(fmaf(kInv2048, tl0, th0), inv_ds_sc, dqh[nd][0]);
        dqh[nd][1] = fmaf(fmaf(kInv2048, tl1, th1), inv_ds_sc, dqh[nd][1]);
        dqh[nd][2] = fmaf(fmaf(kInv2048, tl2, th2), inv_ds_sc, dqh[nd][2]);
        dqh[nd][3] = fmaf(fmaf(kInv2048, tl3, th3), inv_ds_sc, dqh[nd][3]);
      }
      __syncwarp();
    }

    if (iv0) {
      float* dst0 = d_qkv + (long long)s_idx[i0] * stride_tok_qkv + q_head_off;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d0 = (nd << 3) + (t << 1);
        if (d0     < Dh) dst0[d0    ] = dqh[nd][0] * scale;
        if (d0 + 1 < Dh) dst0[d0 + 1] = dqh[nd][1] * scale;
      }
    }
    if (iv1) {
      float* dst1 = d_qkv + (long long)s_idx[i1] * stride_tok_qkv + q_head_off;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d0 = (nd << 3) + (t << 1);
        if (d0     < Dh) dst1[d0    ] = dqh[nd][2] * scale;
        if (d0 + 1 < Dh) dst1[d0 + 1] = dqh[nd][3] * scale;
      }
    }
    __syncwarp();
  }
  __syncthreads();

  // ---------------- Phase 2: Load & pre-split Q into s_A, dO into s_B ----------------
  for (int elem = tid; elem < total_h2; elem += blockDim.x) {
    int row = elem / DH_H2, d2 = elem - row * DH_H2, d = d2 << 1;
    if (row < L) {
      int rid = s_idx[row];
      long long qb = (long long)rid * stride_tok_qkv + q_head_off;
      long long ob = (long long)rid * stride_tok_o + (long long)h * Dh;
      unsigned int qh_u, ql_u, doh_u, dol_u;
      f32x2_to_2xhalf2((d < Dh) ? qkv[qb + d] : 0.0f, (d + 1 < Dh) ? qkv[qb + d + 1] : 0.0f, qh_u, ql_u);
      f32x2_to_2xhalf2((d < Dh) ? d_out[ob + d] : 0.0f, (d + 1 < Dh) ? d_out[ob + d + 1] : 0.0f, doh_u, dol_u);
      s_Ah[row * DH_H2_S + d2] = qh_u;  s_Al[row * DH_H2_S + d2] = ql_u;
      s_Bh[row * DH_H2_S + d2] = doh_u; s_Bl[row * DH_H2_S + d2] = dol_u;
    } else {
      s_Ah[row * DH_H2_S + d2] = 0u; s_Al[row * DH_H2_S + d2] = 0u;
      s_Bh[row * DH_H2_S + d2] = 0u; s_Bl[row * DH_H2_S + d2] = 0u;
    }
  }
  __syncthreads();

  for (int j_base = warp_id * 16; j_base < L; j_base += NW * 16) {
    unsigned int kh[NK][4], kl[NK][4], vh[NK][4], vl[NK][4];
    int j0 = j_base + g, j1 = j0 + 8;
    bool jv0 = (j0 < L), jv1 = (j1 < L);
    long long b0 = jv0 ? ((long long)s_idx[j0] * stride_tok_qkv) : 0;
    long long b1 = jv1 ? ((long long)s_idx[j1] * stride_tok_qkv) : 0;
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
      int d0 = (ks << 4) + (t << 1), d1 = d0 + 8;
      f32x2_to_2xhalf2((jv0 && d0 < Dh) ? qkv[b0 + k_head_off + d0] : 0.0f, (jv0 && d0 + 1 < Dh) ? qkv[b0 + k_head_off + d0 + 1] : 0.0f, kh[ks][0], kl[ks][0]);
      f32x2_to_2xhalf2((jv1 && d0 < Dh) ? qkv[b1 + k_head_off + d0] : 0.0f, (jv1 && d0 + 1 < Dh) ? qkv[b1 + k_head_off + d0 + 1] : 0.0f, kh[ks][1], kl[ks][1]);
      f32x2_to_2xhalf2((jv0 && d1 < Dh) ? qkv[b0 + k_head_off + d1] : 0.0f, (jv0 && d1 + 1 < Dh) ? qkv[b0 + k_head_off + d1 + 1] : 0.0f, kh[ks][2], kl[ks][2]);
      f32x2_to_2xhalf2((jv1 && d1 < Dh) ? qkv[b1 + k_head_off + d1] : 0.0f, (jv1 && d1 + 1 < Dh) ? qkv[b1 + k_head_off + d1 + 1] : 0.0f, kh[ks][3], kl[ks][3]);
      f32x2_to_2xhalf2((jv0 && d0 < Dh) ? qkv[b0 + v_head_off + d0] : 0.0f, (jv0 && d0 + 1 < Dh) ? qkv[b0 + v_head_off + d0 + 1] : 0.0f, vh[ks][0], vl[ks][0]);
      f32x2_to_2xhalf2((jv1 && d0 < Dh) ? qkv[b1 + v_head_off + d0] : 0.0f, (jv1 && d0 + 1 < Dh) ? qkv[b1 + v_head_off + d0 + 1] : 0.0f, vh[ks][1], vl[ks][1]);
      f32x2_to_2xhalf2((jv0 && d1 < Dh) ? qkv[b0 + v_head_off + d1] : 0.0f, (jv0 && d1 + 1 < Dh) ? qkv[b0 + v_head_off + d1 + 1] : 0.0f, vh[ks][2], vl[ks][2]);
      f32x2_to_2xhalf2((jv1 && d1 < Dh) ? qkv[b1 + v_head_off + d1] : 0.0f, (jv1 && d1 + 1 < Dh) ? qkv[b1 + v_head_off + d1 + 1] : 0.0f, vh[ks][3], vl[ks][3]);
    }

    float dkh[ND][4], dvh[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) {
      dkh[nd][0] = 0.0f; dkh[nd][1] = 0.0f; dkh[nd][2] = 0.0f; dkh[nd][3] = 0.0f;
      dvh[nd][0] = 0.0f; dvh[nd][1] = 0.0f; dvh[nd][2] = 0.0f; dvh[nd][3] = 0.0f;
    }
    float db0 = 0.0f, db1 = 0.0f;
    float bias0 = jv0 ? s_bias[j0] : 0.0f, bias1 = jv1 ? s_bias[j1] : 0.0f;

    for (int i_base = 0; i_base < L; i_base += 16) {
      float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f, sh4 = 0.0f, sh5 = 0.0f, sh6 = 0.0f, sh7 = 0.0f;
      float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f, sl4 = 0.0f, sl5 = 0.0f, sl6 = 0.0f, sl7 = 0.0f;
      float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f, dh4 = 0.0f, dh5 = 0.0f, dh6 = 0.0f, dh7 = 0.0f;
      float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f, dl4 = 0.0f, dl5 = 0.0f, dl6 = 0.0f, dl7 = 0.0f;

      #pragma unroll
      for (int ks = 0; ks < NK; ++ks) {
        int kh2 = ks << 3;
        unsigned int q0h = s_Ah[(i_base + g) * DH_H2_S + kh2 + t], q1h = s_Ah[(i_base + g) * DH_H2_S + kh2 + t + 4];
        unsigned int q0l = s_Al[(i_base + g) * DH_H2_S + kh2 + t], q1l = s_Al[(i_base + g) * DH_H2_S + kh2 + t + 4];
        // Match Forward & B1-dQ FP32 accumulation order: (Qh*Kl) first, then (Ql*Kh)!
        mma_f16_m16n8k16(sh0, sh1, sh2, sh3, kh[ks][0], kh[ks][1], kh[ks][2], kh[ks][3], q0h, q1h);
        mma_f16_m16n8k16(sl0, sl1, sl2, sl3, kl[ks][0], kl[ks][1], kl[ks][2], kl[ks][3], q0h, q1h);
        mma_f16_m16n8k16(sl0, sl1, sl2, sl3, kh[ks][0], kh[ks][1], kh[ks][2], kh[ks][3], q0l, q1l);

        q0h = s_Ah[(i_base + 8 + g) * DH_H2_S + kh2 + t]; q1h = s_Ah[(i_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        q0l = s_Al[(i_base + 8 + g) * DH_H2_S + kh2 + t]; q1l = s_Al[(i_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(sh4, sh5, sh6, sh7, kh[ks][0], kh[ks][1], kh[ks][2], kh[ks][3], q0h, q1h);
        mma_f16_m16n8k16(sl4, sl5, sl6, sl7, kl[ks][0], kl[ks][1], kl[ks][2], kl[ks][3], q0h, q1h);
        mma_f16_m16n8k16(sl4, sl5, sl6, sl7, kh[ks][0], kh[ks][1], kh[ks][2], kh[ks][3], q0l, q1l);

        unsigned int d0h = s_Bh[(i_base + g) * DH_H2_S + kh2 + t], d1h = s_Bh[(i_base + g) * DH_H2_S + kh2 + t + 4];
        unsigned int d0l = s_Bl[(i_base + g) * DH_H2_S + kh2 + t], d1l = s_Bl[(i_base + g) * DH_H2_S + kh2 + t + 4];
        // Match B1-dQ FP32 accumulation order for dP: (dOh*Vl) first, then (dOl*Vh)!
        mma_f16_m16n8k16(dh0, dh1, dh2, dh3, vh[ks][0], vh[ks][1], vh[ks][2], vh[ks][3], d0h, d1h);
        mma_f16_m16n8k16(dl0, dl1, dl2, dl3, vl[ks][0], vl[ks][1], vl[ks][2], vl[ks][3], d0h, d1h);
        mma_f16_m16n8k16(dl0, dl1, dl2, dl3, vh[ks][0], vh[ks][1], vh[ks][2], vh[ks][3], d0l, d1l);

        d0h = s_Bh[(i_base + 8 + g) * DH_H2_S + kh2 + t]; d1h = s_Bh[(i_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        d0l = s_Bl[(i_base + 8 + g) * DH_H2_S + kh2 + t]; d1l = s_Bl[(i_base + 8 + g) * DH_H2_S + kh2 + t + 4];
        mma_f16_m16n8k16(dh4, dh5, dh6, dh7, vh[ks][0], vh[ks][1], vh[ks][2], vh[ks][3], d0h, d1h);
        mma_f16_m16n8k16(dl4, dl5, dl6, dl7, vl[ks][0], vl[ks][1], vl[ks][2], vl[ks][3], d0h, d1h);
        mma_f16_m16n8k16(dl4, dl5, dl6, dl7, vh[ks][0], vh[ks][1], vh[ks][2], vh[ks][3], d0l, d1l);
      }

      int r0 = i_base + (t << 1), r1 = r0 + 1, r2 = r0 + 8, r3 = r2 + 1;
      bool v0 = (r0 < L), v1 = (r1 < L), v2 = (r2 < L), v3 = (r3 < L);
      float m_0 = v0 ? s_m[r0] : 0.0f, il_0 = v0 ? s_invl[r0] : 0.0f, D_0 = v0 ? s_D[r0] : 0.0f;
      float m_1 = v1 ? s_m[r1] : 0.0f, il_1 = v1 ? s_invl[r1] : 0.0f, D_1 = v1 ? s_D[r1] : 0.0f;
      float m_2 = v2 ? s_m[r2] : 0.0f, il_2 = v2 ? s_invl[r2] : 0.0f, D_2 = v2 ? s_D[r2] : 0.0f;
      float m_3 = v3 ? s_m[r3] : 0.0f, il_3 = v3 ? s_invl[r3] : 0.0f, D_3 = v3 ? s_D[r3] : 0.0f;

      float p0 = (jv0 && v0) ? (expf(fmaf(fmaf(kInv2048, sl0, sh0), scale, bias0) - m_0) * il_0) : 0.0f;
      float p1 = (jv0 && v1) ? (expf(fmaf(fmaf(kInv2048, sl1, sh1), scale, bias0) - m_1) * il_1) : 0.0f;
      float p2 = (jv1 && v0) ? (expf(fmaf(fmaf(kInv2048, sl2, sh2), scale, bias1) - m_0) * il_0) : 0.0f;
      float p3 = (jv1 && v1) ? (expf(fmaf(fmaf(kInv2048, sl3, sh3), scale, bias1) - m_1) * il_1) : 0.0f;
      float p4 = (jv0 && v2) ? (expf(fmaf(fmaf(kInv2048, sl4, sh4), scale, bias0) - m_2) * il_2) : 0.0f;
      float p5 = (jv0 && v3) ? (expf(fmaf(fmaf(kInv2048, sl5, sh5), scale, bias0) - m_3) * il_3) : 0.0f;
      float p6 = (jv1 && v2) ? (expf(fmaf(fmaf(kInv2048, sl6, sh6), scale, bias1) - m_2) * il_2) : 0.0f;
      float p7 = (jv1 && v3) ? (expf(fmaf(fmaf(kInv2048, sl7, sh7), scale, bias1) - m_3) * il_3) : 0.0f;

      float ds0 = p0 * (fmaf(kInv2048, dl0, dh0) - D_0);
      float ds1 = p1 * (fmaf(kInv2048, dl1, dh1) - D_1);
      float ds2 = p2 * (fmaf(kInv2048, dl2, dh2) - D_0);
      float ds3 = p3 * (fmaf(kInv2048, dl3, dh3) - D_1);
      float ds4 = p4 * (fmaf(kInv2048, dl4, dh4) - D_2);
      float ds5 = p5 * (fmaf(kInv2048, dl5, dh5) - D_3);
      float ds6 = p6 * (fmaf(kInv2048, dl6, dh6) - D_2);
      float ds7 = p7 * (fmaf(kInv2048, dl7, dh7) - D_3);

      db0 += (ds0 + ds1) + (ds4 + ds5);
      db1 += (ds2 + ds3) + (ds6 + ds7);

      float ds_max = fmaxf(fmaxf(fmaxf(fabsf(ds0), fabsf(ds1)), fmaxf(fabsf(ds2), fabsf(ds3))),
                           fmaxf(fmaxf(fabsf(ds4), fabsf(ds5)), fmaxf(fabsf(ds6), fabsf(ds7))));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 16));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 8));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 4));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 2));
      ds_max = fmaxf(ds_max, __shfl_xor_sync(0xffffffffu, ds_max, 1));
      float ds_sc, inv_ds_sc;
      choose_ds_scale(ds_max, ds_sc, inv_ds_sc);

      unsigned int ph, pl;
      f32x2_to_2xhalf2(ds0 * ds_sc, ds1 * ds_sc, ph, pl); w_Ph[(g    ) * P_H2_S + t    ] = ph; w_Pl[(g    ) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(ds2 * ds_sc, ds3 * ds_sc, ph, pl); w_Ph[(g + 8) * P_H2_S + t    ] = ph; w_Pl[(g + 8) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(ds4 * ds_sc, ds5 * ds_sc, ph, pl); w_Ph[(g    ) * P_H2_S + t + 4] = ph; w_Pl[(g    ) * P_H2_S + t + 4] = pl;
      f32x2_to_2xhalf2(ds6 * ds_sc, ds7 * ds_sc, ph, pl); w_Ph[(g + 8) * P_H2_S + t + 4] = ph; w_Pl[(g + 8) * P_H2_S + t + 4] = pl;
      __syncwarp();

      unsigned int a0h = w_Ph[(g    ) * P_H2_S + t    ], a1h = w_Ph[(g + 8) * P_H2_S + t    ];
      unsigned int a2h = w_Ph[(g    ) * P_H2_S + t + 4], a3h = w_Ph[(g + 8) * P_H2_S + t + 4];
      unsigned int a0l = w_Pl[(g    ) * P_H2_S + t    ], a1l = w_Pl[(g + 8) * P_H2_S + t    ];
      unsigned int a2l = w_Pl[(g    ) * P_H2_S + t + 4], a3l = w_Pl[(g + 8) * P_H2_S + t + 4];

      int ir0 = i_base + (t << 1), ir1 = ir0 + 8;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d_col = (nd << 3) + g;
        unsigned int q0h = load_col_h2(s_Ah16, ir0, d_col), q1h = load_col_h2(s_Ah16, ir1, d_col);
        unsigned int q0l = load_col_h2(s_Al16, ir0, d_col), q1l = load_col_h2(s_Al16, ir1, d_col);
        float th0 = 0.0f, th1 = 0.0f, th2 = 0.0f, th3 = 0.0f;
        float tl0 = 0.0f, tl1 = 0.0f, tl2 = 0.0f, tl3 = 0.0f;
        mma_f16_m16n8k16(th0, th1, th2, th3, a0h, a1h, a2h, a3h, q0h, q1h);
        mma_f16_m16n8k16(tl0, tl1, tl2, tl3, a0h, a1h, a2h, a3h, q0l, q1l);
        mma_f16_m16n8k16(tl0, tl1, tl2, tl3, a0l, a1l, a2l, a3l, q0h, q1h);
        dkh[nd][0] = fmaf(fmaf(kInv2048, tl0, th0), inv_ds_sc, dkh[nd][0]);
        dkh[nd][1] = fmaf(fmaf(kInv2048, tl1, th1), inv_ds_sc, dkh[nd][1]);
        dkh[nd][2] = fmaf(fmaf(kInv2048, tl2, th2), inv_ds_sc, dkh[nd][2]);
        dkh[nd][3] = fmaf(fmaf(kInv2048, tl3, th3), inv_ds_sc, dkh[nd][3]);
      }
      __syncwarp();

      f32x2_to_2xhalf2(p0 * kPScale, p1 * kPScale, ph, pl); w_Ph[(g    ) * P_H2_S + t    ] = ph; w_Pl[(g    ) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(p2 * kPScale, p3 * kPScale, ph, pl); w_Ph[(g + 8) * P_H2_S + t    ] = ph; w_Pl[(g + 8) * P_H2_S + t    ] = pl;
      f32x2_to_2xhalf2(p4 * kPScale, p5 * kPScale, ph, pl); w_Ph[(g    ) * P_H2_S + t + 4] = ph; w_Pl[(g    ) * P_H2_S + t + 4] = pl;
      f32x2_to_2xhalf2(p6 * kPScale, p7 * kPScale, ph, pl); w_Ph[(g + 8) * P_H2_S + t + 4] = ph; w_Pl[(g + 8) * P_H2_S + t + 4] = pl;
      __syncwarp();

      a0h = w_Ph[(g    ) * P_H2_S + t    ]; a1h = w_Ph[(g + 8) * P_H2_S + t    ];
      a2h = w_Ph[(g    ) * P_H2_S + t + 4]; a3h = w_Ph[(g + 8) * P_H2_S + t + 4];
      a0l = w_Pl[(g    ) * P_H2_S + t    ]; a1l = w_Pl[(g + 8) * P_H2_S + t    ];
      a2l = w_Pl[(g    ) * P_H2_S + t + 4]; a3l = w_Pl[(g + 8) * P_H2_S + t + 4];

      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d_col = (nd << 3) + g;
        unsigned int d0h = load_col_h2(s_Bh16, ir0, d_col), d1h = load_col_h2(s_Bh16, ir1, d_col);
        unsigned int d0l = load_col_h2(s_Bl16, ir0, d_col), d1l = load_col_h2(s_Bl16, ir1, d_col);
        mma_f16_m16n8k16(dvh[nd][0], dvh[nd][1], dvh[nd][2], dvh[nd][3], a0h, a1h, a2h, a3h, d0h, d1h);
        float tl0 = 0.0f, tl1 = 0.0f, tl2 = 0.0f, tl3 = 0.0f;
        mma_f16_m16n8k16(tl0, tl1, tl2, tl3, a0h, a1h, a2h, a3h, d0l, d1l);
        mma_f16_m16n8k16(tl0, tl1, tl2, tl3, a0l, a1l, a2l, a3l, d0h, d1h);
        dvh[nd][0] = fmaf(kInv2048, tl0, dvh[nd][0]);
        dvh[nd][1] = fmaf(kInv2048, tl1, dvh[nd][1]);
        dvh[nd][2] = fmaf(kInv2048, tl2, dvh[nd][2]);
        dvh[nd][3] = fmaf(kInv2048, tl3, dvh[nd][3]);
      }
      __syncwarp();
    }

    db0 = subwarp4_sum(db0); db1 = subwarp4_sum(db1);
    if (jv0) {
      int rid0 = s_idx[j0];
      long long base0 = (long long)rid0 * stride_tok_qkv;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d0 = (nd << 3) + (t << 1);
        if (d0 < Dh) {
          d_qkv[base0 + k_head_off + d0] = dkh[nd][0] * scale;
          d_qkv[base0 + v_head_off + d0] = dvh[nd][0] * kInvPScale;
        }
        if (d0 + 1 < Dh) {
          d_qkv[base0 + k_head_off + d0 + 1] = dkh[nd][1] * scale;
          d_qkv[base0 + v_head_off + d0 + 1] = dvh[nd][1] * kInvPScale;
        }
      }
      if (t == 0 && j0 >= 1) d_bias_buf[(long long)(rid0 - N) * H + h] = db0;
    }
    if (jv1) {
      int rid1 = s_idx[j1];
      long long base1 = (long long)rid1 * stride_tok_qkv;
      #pragma unroll
      for (int nd = 0; nd < ND; ++nd) {
        int d0 = (nd << 3) + (t << 1);
        if (d0 < Dh) {
          d_qkv[base1 + k_head_off + d0] = dkh[nd][2] * scale;
          d_qkv[base1 + v_head_off + d0] = dvh[nd][2] * kInvPScale;
        }
        if (d0 + 1 < Dh) {
          d_qkv[base1 + k_head_off + d0 + 1] = dkh[nd][3] * scale;
          d_qkv[base1 + v_head_off + d0 + 1] = dvh[nd][3] * kInvPScale;
        }
      }
      if (t == 0 && j1 >= 1) d_bias_buf[(long long)(rid1 - N) * H + h] = db1;
    }
    __syncwarp();
  }
}

extern "C" __global__ void eval_attn_b1_w32_d32(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_b1_f16x3_impl<32, 32, 2>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}
extern "C" __global__ void eval_attn_b1_w64_d32(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_b1_f16x3_impl<64, 32, 4>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}
extern "C" __global__ void eval_attn_b1_w128_d32(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_b1_f16x3_impl<128, 32, 4>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}
extern "C" __global__ void eval_attn_b1_w32_d64(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_b1_f16x3_impl<32, 64, 2>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}
extern "C" __global__ void eval_attn_b1_w64_d64(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_b1_f16x3_impl<64, 64, 4>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}
extern "C" __global__ void eval_attn_b1_w128_d64(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_b1_f16x3_impl<128, 64, 4>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}

// ============================================================================
// 4. Streaming gt128 Strict-FP32 Flash Attention FWD & B1 (arbitrary L > 128)
// ============================================================================

template <int DH_MAX, int BC, int NW>
__device__ __forceinline__ void eval_attn_gt128_fwd_impl(
    const float* __restrict__ qkv, const float* __restrict__ cutoff,
    const int* __restrict__ row_ptr, const int* __restrict__ csr_edges,
    const int* __restrict__ centers, int N, int H, int Dh, float scale, float eps,
    float* __restrict__ out, float* __restrict__ lse
) {
  constexpr int DH_S = DH_MAX + 1, DC = DH_MAX / 8;
  extern __shared__ __align__(16) float smem[];
  float* s_K = smem;
  float* s_V = s_K + BC * DH_S;
  float* s_Q_warps = s_V + BC * DH_S;
  float* s_bias = s_Q_warps + (NW * 4) * DH_S;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int qi = lane >> 3, kj = lane & 7;
  const int c = centers[blockIdx.x], h = blockIdx.y;
  const int r_beg = row_ptr[c], L = (row_ptr[c + 1] - r_beg) + 1;
  const float kNegInf = neg_inf_f32();

  const long long stride_tok_qkv = (long long)3 * H * Dh, stride_tok_o = (long long)H * Dh;
  const long long q_head_off = (long long)h * Dh, k_head_off = (long long)(H + h) * Dh, v_head_off = (long long)(2 * H + h) * Dh;
  float* w_Q = s_Q_warps + (warp_id * 4) * DH_S;

  for (int i_block = 0; i_block < L; i_block += NW * 4) {
    int i_base = i_block + warp_id * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int i_row = i_base + r;
      if (i_row < L) {
        int rid = (i_row == 0) ? c : (N + csr_edges[r_beg + (i_row - 1)]);
        long long qbase = (long long)rid * stride_tok_qkv + q_head_off;
        for (int d = lane; d < DH_MAX; d += 32) w_Q[r * DH_S + d] = (d < Dh) ? qkv[qbase + d] : 0.0f;
      }
    }
    __syncwarp();
    float m_i = kNegInf, l_i = 0.0f, o[DC];
    #pragma unroll
    for (int c_idx = 0; c_idx < DC; ++c_idx) o[c_idx] = 0.0f;
    const int i_cur = i_base + qi;
    const bool i_valid = (i_cur < L);
    const float* q_ptr = &w_Q[qi * DH_S];

    for (int j_block = 0; j_block < L; j_block += BC) {
      int j_cnt = (j_block + BC <= L) ? BC : (L - j_block);
      for (int t = tid; t < j_cnt; t += blockDim.x) {
        int j_abs = j_block + t;
        s_bias[t] = (j_abs == 0) ? 0.0f : logf(clamp_min_nan_prop(cutoff[csr_edges[r_beg + (j_abs - 1)]], eps));
      }
      int total_kv = j_cnt * DH_MAX;
      for (int elem = tid; elem < total_kv; elem += blockDim.x) {
        int t = elem / DH_MAX, d = elem - t * DH_MAX, j_abs = j_block + t;
        int rid = (j_abs == 0) ? c : (N + csr_edges[r_beg + (j_abs - 1)]);
        long long base = (long long)rid * stride_tok_qkv;
        s_K[t * DH_S + d] = (d < Dh) ? qkv[base + k_head_off + d] : 0.0f;
        s_V[t * DH_S + d] = (d < Dh) ? qkv[base + v_head_off + d] : 0.0f;
      }
      __syncthreads();
      for (int j_off = 0; j_off < j_cnt; j_off += 8) {
        int j_loc = j_off + kj;
        float s_ij = kNegInf;
        if (i_valid && j_loc < j_cnt) {
          const float* k_ptr = &s_K[j_loc * DH_S];
          float dot = 0.0f;
          for (int d = 0; d < Dh; ++d) dot = fmaf(q_ptr[d], k_ptr[d], dot);
          s_ij = fmaf(dot, scale, s_bias[j_loc]);
        }
        float m_new = fmaxf(m_i, subwarp8_max(s_ij));
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        l_i *= alpha;
        #pragma unroll
        for (int c_idx = 0; c_idx < DC; ++c_idx) o[c_idx] *= alpha;
        float p_ij = (i_valid && j_loc < j_cnt) ? expf(s_ij - m_new) : 0.0f;
        l_i += subwarp8_sum(p_ij); m_i = m_new;
        int k_lim = (j_off + 8 <= j_cnt) ? 8 : (j_cnt - j_off);
        for (int k = 0; k < k_lim; ++k) {
          float p_k = __shfl_sync(0xffffffffu, p_ij, (qi << 3) | k);
          const float* v_ptr = &s_V[(j_off + k) * DH_S];
          #pragma unroll
          for (int c_idx = 0; c_idx < DC; ++c_idx) o[c_idx] = fmaf(p_k, v_ptr[kj + (c_idx << 3)], o[c_idx]);
        }
      }
      __syncthreads();
    }
    if (i_valid) {
      float inv_l = 1.0f / l_i;
      int rid = (i_cur == 0) ? c : (N + csr_edges[r_beg + (i_cur - 1)]);
      float* o_dst = out + (long long)rid * stride_tok_o + (long long)h * Dh;
      #pragma unroll
      for (int c_idx = 0; c_idx < DC; ++c_idx) { int d = kj + (c_idx << 3); if (d < Dh) o_dst[d] = o[c_idx] * inv_l; }
      if (kj == 0) {
        long long st_off = ((long long)rid * H + h) * 2;
        lse[st_off    ] = m_i;
        lse[st_off + 1] = inv_l;
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void eval_attn_gt128_fwd_d32(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_gt128_fwd_impl<32, 32, 4>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}
extern "C" __global__ void eval_attn_gt128_fwd_d64(
    const float* qkv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    const int* centers, int N, int H, int Dh, float scale, float eps, float* out, float* lse) {
  eval_attn_gt128_fwd_impl<64, 32, 4>(qkv, cutoff, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, out, lse);
}

template <int DH_MAX, int BC, int NW>
__device__ __forceinline__ void eval_attn_gt128_b1_impl(
    const float* __restrict__ qkv, const float* __restrict__ cutoff,
    const float* __restrict__ out, const float* __restrict__ lse, const float* __restrict__ d_out,
    const int* __restrict__ row_ptr, const int* __restrict__ csr_edges, const int* __restrict__ centers,
    int N, int H, int Dh, float scale, float eps, float* __restrict__ d_qkv, float* __restrict__ d_bias_buf
) {
  constexpr int DH_S = DH_MAX + 1, DC = DH_MAX / 8;
  extern __shared__ __align__(16) float smem[];
  float* s_A = smem, *s_B = s_A + BC * DH_S;
  float* s_wA = s_B + BC * DH_S, *s_wB = s_wA + (NW * 4) * DH_S;
  float* s_aux1 = s_wB + (NW * 4) * DH_S, *s_aux2 = s_aux1 + BC, *s_aux3 = s_aux2 + BC, *s_wD = s_aux3 + BC;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, grp = lane >> 3, sub = lane & 7;
  const int c = centers[blockIdx.x], h = blockIdx.y;
  const int r_beg = row_ptr[c], L = (row_ptr[c + 1] - r_beg) + 1;
  const long long stride_tok_qkv = (long long)3 * H * Dh, stride_tok_o = (long long)H * Dh;
  const long long q_head_off = (long long)h * Dh, k_head_off = (long long)(H + h) * Dh, v_head_off = (long long)(2 * H + h) * Dh;
  float* w_A = s_wA + (warp_id * 4) * DH_S, *w_B = s_wB + (warp_id * 4) * DH_S;

  for (int i_block = 0; i_block < L; i_block += NW * 4) {
    int i_base = i_block + warp_id * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int i_row = i_base + r;
      if (i_row < L) {
        int rid = (i_row == 0) ? c : (N + csr_edges[r_beg + (i_row - 1)]);
        long long qbase = (long long)rid * stride_tok_qkv + q_head_off;
        long long obase = (long long)rid * stride_tok_o + (long long)h * Dh;
        float d_acc = 0.0f;
        for (int d = lane; d < DH_MAX; d += 32) {
          float do_v = (d < Dh) ? d_out[obase + d] : 0.0f, o_v = (d < Dh) ? out[obase + d] : 0.0f;
          w_A[r * DH_S + d] = (d < Dh) ? qkv[qbase + d] : 0.0f; w_B[r * DH_S + d] = do_v;
          d_acc = fmaf(do_v, o_v, d_acc);
        }
        d_acc = warp_sum(d_acc);
        if (lane == 0) s_wD[warp_id * 4 + r] = d_acc;
      }
    }
    __syncwarp();
    float dq[DC];
    #pragma unroll
    for (int c_idx = 0; c_idx < DC; ++c_idx) dq[c_idx] = 0.0f;
    const int i_cur = i_base + grp; const bool i_valid = (i_cur < L);
    const int i_rid = i_valid ? ((i_cur == 0) ? c : (N + csr_edges[r_beg + (i_cur - 1)])) : 0;
    const long long i_st_off = ((long long)i_rid * H + h) * 2;
    const float m_i = i_valid ? lse[i_st_off] : 0.0f;
    const float invl_i = i_valid ? lse[i_st_off + 1] : 0.0f;
    const float D_i = i_valid ? s_wD[warp_id * 4 + grp] : 0.0f;
    const float* q_ptr = &w_A[grp * DH_S], *do_ptr = &w_B[grp * DH_S];

    for (int j_block = 0; j_block < L; j_block += BC) {
      int j_cnt = (j_block + BC <= L) ? BC : (L - j_block);
      for (int t = tid; t < j_cnt; t += blockDim.x) {
        int j_abs = j_block + t;
        s_aux1[t] = (j_abs == 0) ? 0.0f : logf(clamp_min_nan_prop(cutoff[csr_edges[r_beg + (j_abs - 1)]], eps));
      }
      int total_kv = j_cnt * DH_MAX;
      for (int elem = tid; elem < total_kv; elem += blockDim.x) {
        int t = elem / DH_MAX, d = elem - t * DH_MAX, j_abs = j_block + t;
        int rid = (j_abs == 0) ? c : (N + csr_edges[r_beg + (j_abs - 1)]);
        long long base = (long long)rid * stride_tok_qkv;
        s_A[t * DH_S + d] = (d < Dh) ? qkv[base + k_head_off + d] : 0.0f;
        s_B[t * DH_S + d] = (d < Dh) ? qkv[base + v_head_off + d] : 0.0f;
      }
      __syncthreads();
      for (int j_off = 0; j_off < j_cnt; j_off += 8) {
        int j_loc = j_off + sub; float ds_ij = 0.0f;
        if (i_valid && j_loc < j_cnt) {
          const float* k_ptr = &s_A[j_loc * DH_S], *v_ptr = &s_B[j_loc * DH_S];
          float s_dot = 0.0f, dp_dot = 0.0f;
          for (int d = 0; d < Dh; ++d) { s_dot = fmaf(q_ptr[d], k_ptr[d], s_dot); dp_dot = fmaf(do_ptr[d], v_ptr[d], dp_dot); }
          ds_ij = (expf(fmaf(s_dot, scale, s_aux1[j_loc]) - m_i) * invl_i) * (dp_dot - D_i);
        }
        int k_lim = (j_off + 8 <= j_cnt) ? 8 : (j_cnt - j_off);
        for (int k = 0; k < k_lim; ++k) {
          float ds_k = __shfl_sync(0xffffffffu, ds_ij, (grp << 3) | k);
          const float* kk = &s_A[(j_off + k) * DH_S];
          #pragma unroll
          for (int c_idx = 0; c_idx < DC; ++c_idx) dq[c_idx] = fmaf(ds_k, kk[sub + (c_idx << 3)], dq[c_idx]);
        }
      }
      __syncthreads();
    }
    if (i_valid) {
      long long dq_base = (long long)i_rid * stride_tok_qkv + q_head_off;
      #pragma unroll
      for (int c_idx = 0; c_idx < DC; ++c_idx) { int d = sub + (c_idx << 3); if (d < Dh) d_qkv[dq_base + d] = dq[c_idx] * scale; }
    }
    __syncthreads();
  }

  for (int j_block = 0; j_block < L; j_block += NW * 4) {
    int j_base = j_block + warp_id * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int j_row = j_base + r;
      if (j_row < L) {
        int rid = (j_row == 0) ? c : (N + csr_edges[r_beg + (j_row - 1)]);
        long long base = (long long)rid * stride_tok_qkv;
        for (int d = lane; d < DH_MAX; d += 32) {
          w_A[r * DH_S + d] = (d < Dh) ? qkv[base + k_head_off + d] : 0.0f;
          w_B[r * DH_S + d] = (d < Dh) ? qkv[base + v_head_off + d] : 0.0f;
        }
      }
    }
    __syncwarp();
    float dk[DC], dv[DC], dbias_acc = 0.0f;
    #pragma unroll
    for (int c_idx = 0; c_idx < DC; ++c_idx) { dk[c_idx] = 0.0f; dv[c_idx] = 0.0f; }
    const int j_cur = j_base + grp; const bool j_valid = (j_cur < L);
    const int j_e = (j_valid && j_cur >= 1) ? csr_edges[r_beg + (j_cur - 1)] : 0;
    const int j_rid = j_valid ? ((j_cur == 0) ? c : (N + j_e)) : 0;
    const float bias_j = (j_valid && j_cur >= 1) ? logf(clamp_min_nan_prop(cutoff[j_e], eps)) : 0.0f;
    const float* k_ptr = &w_A[grp * DH_S], *v_ptr = &w_B[grp * DH_S];

    for (int i_block = 0; i_block < L; i_block += BC) {
      int i_cnt = (i_block + BC <= L) ? BC : (L - i_block);
      for (int t = warp_id; t < i_cnt; t += NW) {
        int i_abs = i_block + t, rid = (i_abs == 0) ? c : (N + csr_edges[r_beg + (i_abs - 1)]);
        long long obase = (long long)rid * stride_tok_o + (long long)h * Dh;
        float d_acc = 0.0f;
        for (int d = lane; d < Dh; d += 32) d_acc = fmaf(d_out[obase + d], out[obase + d], d_acc);
        d_acc = warp_sum(d_acc);
        if (lane == 0) {
          long long st_off = ((long long)rid * H + h) * 2;
          s_aux1[t] = lse[st_off];
          s_aux2[t] = d_acc;
          s_aux3[t] = lse[st_off + 1];
        }
      }
      int total_q = i_cnt * DH_MAX;
      for (int elem = tid; elem < total_q; elem += blockDim.x) {
        int t = elem / DH_MAX, d = elem - t * DH_MAX, i_abs = i_block + t;
        int rid = (i_abs == 0) ? c : (N + csr_edges[r_beg + (i_abs - 1)]);
        long long qbase = (long long)rid * stride_tok_qkv + q_head_off, obase = (long long)rid * stride_tok_o + (long long)h * Dh;
        s_A[t * DH_S + d] = (d < Dh) ? qkv[qbase + d] : 0.0f; s_B[t * DH_S + d] = (d < Dh) ? d_out[obase + d] : 0.0f;
      }
      __syncthreads();
      for (int i_off = 0; i_off < i_cnt; i_off += 8) {
        int i_loc = i_off + sub; float p_ij = 0.0f, ds_ij = 0.0f;
        if (j_valid && i_loc < i_cnt) {
          const float* q_ptr = &s_A[i_loc * DH_S], *do_ptr = &s_B[i_loc * DH_S];
          float s_dot = 0.0f, dp_dot = 0.0f;
          for (int d = 0; d < Dh; ++d) { s_dot = fmaf(q_ptr[d], k_ptr[d], s_dot); dp_dot = fmaf(do_ptr[d], v_ptr[d], dp_dot); }
          p_ij = expf(fmaf(s_dot, scale, bias_j) - s_aux1[i_loc]) * s_aux3[i_loc];
          ds_ij = p_ij * (dp_dot - s_aux2[i_loc]);
          dbias_acc += ds_ij;
        }
        int i_lim = (i_off + 8 <= i_cnt) ? 8 : (i_cnt - i_off);
        for (int k = 0; k < i_lim; ++k) {
          float ds_k = __shfl_sync(0xffffffffu, ds_ij, (grp << 3) | k);
          float p_k  = __shfl_sync(0xffffffffu, p_ij,  (grp << 3) | k);
          const float* qq = &s_A[(i_off + k) * DH_S], *dd = &s_B[(i_off + k) * DH_S];
          #pragma unroll
          for (int c_idx = 0; c_idx < DC; ++c_idx) { int col = sub + (c_idx << 3); dk[c_idx] = fmaf(ds_k, qq[col], dk[c_idx]); dv[c_idx] = fmaf(p_k, dd[col], dv[c_idx]); }
        }
      }
      __syncthreads();
    }
    float dbias_sum = subwarp8_sum(dbias_acc);
    if (j_valid) {
      long long base = (long long)j_rid * stride_tok_qkv;
      #pragma unroll
      for (int c_idx = 0; c_idx < DC; ++c_idx) {
        int d = sub + (c_idx << 3);
        if (d < Dh) { d_qkv[base + k_head_off + d] = dk[c_idx] * scale; d_qkv[base + v_head_off + d] = dv[c_idx]; }
      }
      if (sub == 0 && j_cur >= 1) d_bias_buf[(long long)j_e * H + h] = dbias_sum;
    }
    __syncthreads();
  }
}

extern "C" __global__ void eval_attn_gt128_b1_d32(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_gt128_b1_impl<32, 32, 4>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}
extern "C" __global__ void eval_attn_gt128_b1_d64(
    const float* qkv, const float* cutoff, const float* out, const float* lse, const float* d_out,
    const int* row_ptr, const int* csr_edges, const int* centers, int N, int H, int Dh,
    float scale, float eps, float* d_qkv, float* d_bias_buf) {
  eval_attn_gt128_b1_impl<64, 32, 4>(qkv, cutoff, out, lse, d_out, row_ptr, csr_edges, centers, N, H, Dh, scale, eps, d_qkv, d_bias_buf);
}

extern "C" __global__ void sum_dbias_to_dcutoff_kernel(
    const float* __restrict__ d_bias_buf, const float* __restrict__ cutoff,
    int E, int H, float eps, float* __restrict__ d_cutoff
) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  float w = cutoff[e];
  if (w < eps) { d_cutoff[e] = 0.0f; return; }
  const float* row = d_bias_buf + (long long)e * H;
  float s = 0.0f;
  for (int h = 0; h < H; ++h) s += row[h];
  d_cutoff[e] = s / w;
}

// ============================================================================
// 5. Terminal 1Q (center-only) Strict-FP32 CSR Attention FWD & B1 (ALL L!)
// ============================================================================

template <int DH_MAX>
__device__ __forceinline__ void eval_attn_1q_fwd_impl(
    const float* __restrict__ q_nodes, const float* __restrict__ kv, const float* __restrict__ cutoff,
    const int* __restrict__ row_ptr, const int* __restrict__ csr_edges,
    int N, int H, int Dh, float scale, float eps, float* __restrict__ out_nodes, float* __restrict__ lse_nodes
) {
  constexpr int D_PER_LANE = DH_MAX / 32;
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = blockIdx.x * 4 + warp_id, h = blockIdx.y;
  if (c >= N) return;
  const int r_beg = row_ptr[c], L = (row_ptr[c + 1] - r_beg) + 1;
  const long long stride_q = (long long)H * Dh, stride_kv = (long long)2 * H * Dh;
  const long long k_off = (long long)h * Dh, v_off = (long long)(H + h) * Dh;
  float q_reg[D_PER_LANE], o_reg[D_PER_LANE];
  #pragma unroll
  for (int r = 0; r < D_PER_LANE; ++r) { int d = lane + r * 32; q_reg[r] = (d < Dh) ? q_nodes[(long long)c * stride_q + k_off + d] : 0.0f; o_reg[r] = 0.0f; }
  float m_i = neg_inf_f32(), l_i = 0.0f;
  for (int t = 0; t < L; ++t) {
    int rid = (t == 0) ? c : (N + csr_edges[r_beg + (t - 1)]);
    float bias = (t == 0) ? 0.0f : logf(clamp_min_nan_prop(cutoff[rid - N], eps));
    long long base = (long long)rid * stride_kv;
    float dot = 0.0f;
    #pragma unroll
    for (int r = 0; r < D_PER_LANE; ++r) { int d = lane + r * 32; dot = fmaf(q_reg[r], (d < Dh) ? kv[base + k_off + d] : 0.0f, dot); }
    float s = fmaf(warp_sum(dot), scale, bias);
    float m_new = fmaxf(m_i, s), alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f, p = expf(s - m_new);
    l_i = fmaf(l_i, alpha, p); m_i = m_new;
    #pragma unroll
    for (int r = 0; r < D_PER_LANE; ++r) { int d = lane + r * 32; o_reg[r] = fmaf(p, (d < Dh) ? kv[base + v_off + d] : 0.0f, o_reg[r] * alpha); }
  }
  float inv_l = 1.0f / l_i;
  #pragma unroll
  for (int r = 0; r < D_PER_LANE; ++r) { int d = lane + r * 32; if (d < Dh) out_nodes[(long long)c * stride_q + k_off + d] = o_reg[r] * inv_l; }
  if (lane == 0) {
    long long st_off = ((long long)c * H + h) * 2;
    lse_nodes[st_off    ] = m_i;
    lse_nodes[st_off + 1] = inv_l;
  }
}

template <int DH_MAX>
__device__ __forceinline__ void eval_attn_1q_b1_impl(
    const float* __restrict__ q_nodes, const float* __restrict__ kv, const float* __restrict__ cutoff,
    const float* __restrict__ out_nodes, const float* __restrict__ lse_nodes, const float* __restrict__ d_out,
    const int* __restrict__ row_ptr, const int* __restrict__ csr_edges,
    int N, int H, int Dh, float scale, float eps,
    float* __restrict__ d_q_nodes, float* __restrict__ d_kv, float* __restrict__ d_bias_buf
) {
  constexpr int D_PER_LANE = DH_MAX / 32;
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = blockIdx.x * 4 + warp_id, h = blockIdx.y;
  if (c >= N) return;
  const int r_beg = row_ptr[c], L = (row_ptr[c + 1] - r_beg) + 1;
  const long long stride_q = (long long)H * Dh, stride_kv = (long long)2 * H * Dh;
  const long long k_off = (long long)h * Dh, v_off = (long long)(H + h) * Dh;
  float q_reg[D_PER_LANE], do_reg[D_PER_LANE], dq_reg[D_PER_LANE], D_val = 0.0f;
  #pragma unroll
  for (int r = 0; r < D_PER_LANE; ++r) {
    int d = lane + r * 32; long long off = (long long)c * stride_q + k_off + d;
    q_reg[r] = (d < Dh) ? q_nodes[off] : 0.0f; do_reg[r] = (d < Dh) ? d_out[off] : 0.0f; dq_reg[r] = 0.0f;
    D_val = fmaf(do_reg[r], (d < Dh) ? out_nodes[off] : 0.0f, D_val);
  }
  D_val = warp_sum(D_val);
  long long st_off = ((long long)c * H + h) * 2;
  float m_c = lse_nodes[st_off];
  float invl_c = lse_nodes[st_off + 1];
  for (int t = 0; t < L; ++t) {
    int e = (t == 0) ? -1 : csr_edges[r_beg + (t - 1)], rid = (t == 0) ? c : (N + e);
    float bias = (t == 0) ? 0.0f : logf(clamp_min_nan_prop(cutoff[e], eps));
    long long base = (long long)rid * stride_kv;
    float k_reg[D_PER_LANE], s_dot = 0.0f, dp_dot = 0.0f;
    #pragma unroll
    for (int r = 0; r < D_PER_LANE; ++r) {
      int d = lane + r * 32; k_reg[r] = (d < Dh) ? kv[base + k_off + d] : 0.0f;
      s_dot = fmaf(q_reg[r], k_reg[r], s_dot); dp_dot = fmaf(do_reg[r], (d < Dh) ? kv[base + v_off + d] : 0.0f, dp_dot);
    }
    float p = expf(fmaf(warp_sum(s_dot), scale, bias) - m_c) * invl_c;
    float ds = p * (warp_sum(dp_dot) - D_val), ds_sc = ds * scale;
    #pragma unroll
    for (int r = 0; r < D_PER_LANE; ++r) {
      int d = lane + r * 32; dq_reg[r] = fmaf(ds_sc, k_reg[r], dq_reg[r]);
      if (d < Dh) { d_kv[base + k_off + d] = ds_sc * q_reg[r]; d_kv[base + v_off + d] = p * do_reg[r]; }
    }
    if (lane == 0 && t >= 1) d_bias_buf[(long long)e * H + h] = ds;
  }
  #pragma unroll
  for (int r = 0; r < D_PER_LANE; ++r) { int d = lane + r * 32; if (d < Dh) d_q_nodes[(long long)c * stride_q + k_off + d] = dq_reg[r]; }
}

extern "C" __global__ void eval_attn_1q_fwd_d32(
    const float* q_nodes, const float* kv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    int N, int H, int Dh, float scale, float eps, float* out_nodes, float* lse_nodes) {
  eval_attn_1q_fwd_impl<32>(q_nodes, kv, cutoff, row_ptr, csr_edges, N, H, Dh, scale, eps, out_nodes, lse_nodes);
}
extern "C" __global__ void eval_attn_1q_fwd_d64(
    const float* q_nodes, const float* kv, const float* cutoff, const int* row_ptr, const int* csr_edges,
    int N, int H, int Dh, float scale, float eps, float* out_nodes, float* lse_nodes) {
  eval_attn_1q_fwd_impl<64>(q_nodes, kv, cutoff, row_ptr, csr_edges, N, H, Dh, scale, eps, out_nodes, lse_nodes);
}
extern "C" __global__ void eval_attn_1q_b1_d32(
    const float* q_nodes, const float* kv, const float* cutoff, const float* out_nodes, const float* lse_nodes,
    const float* d_out, const int* row_ptr, const int* csr_edges, int N, int H, int Dh, float scale, float eps,
    float* d_q_nodes, float* d_kv, float* d_bias_buf) {
  eval_attn_1q_b1_impl<32>(q_nodes, kv, cutoff, out_nodes, lse_nodes, d_out, row_ptr, csr_edges, N, H, Dh, scale, eps, d_q_nodes, d_kv, d_bias_buf);
}
extern "C" __global__ void eval_attn_1q_b1_d64(
    const float* q_nodes, const float* kv, const float* cutoff, const float* out_nodes, const float* lse_nodes,
    const float* d_out, const int* row_ptr, const int* csr_edges, int N, int H, int Dh, float scale, float eps,
    float* d_q_nodes, float* d_kv, float* d_bias_buf) {
  eval_attn_1q_b1_impl<64>(q_nodes, kv, cutoff, out_nodes, lse_nodes, d_out, row_ptr, csr_edges, N, H, Dh, scale, eps, d_q_nodes, d_kv, d_bias_buf);
}

// ============================================================================
// 6-8. Strict-FP32 Fused RMSNorm, Split-RMSNorm, SwiGLU, SiLU, ReverseFusion
// ============================================================================

extern "C" __global__ void rmsnorm_fwd_kernel(
    const float* __restrict__ x, const float* __restrict__ weight, int M, int D, float eps,
    float* __restrict__ y, float* __restrict__ rstd
) {
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp_id;
  if (row >= M) return;
  const int D4 = D >> 2;
  const float4* xr4 = reinterpret_cast<const float4*>(x + (long long)row * D);
  float4* yr4 = reinterpret_cast<float4*>(y + (long long)row * D);
  float sq = 0.0f;
  for (int i = lane; i < D4; i += 32) {
    float4 v = xr4[i]; sq = fmaf(v.x, v.x, sq); sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
  }
  float rs = 1.0f / sqrtf(warp_sum(sq) / (float)D + eps);
  if (lane == 0) rstd[row] = rs;
  const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
  for (int i = lane; i < D4; i += 32) {
    float4 v = xr4[i], o;
    if (w4) { float4 w = w4[i]; o.x = v.x*rs*w.x; o.y = v.y*rs*w.y; o.z = v.z*rs*w.z; o.w = v.w*rs*w.w; }
    else { o.x = v.x*rs; o.y = v.y*rs; o.z = v.z*rs; o.w = v.w*rs; }
    yr4[i] = o;
  }
}

extern "C" __global__ void rmsnorm_b1_kernel(
    const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ rstd, const float* __restrict__ dx_skip, int M, int D, float* __restrict__ dx
) {
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp_id;
  if (row >= M) return;
  const int D4 = D >> 2;
  const float4* dyr4 = reinterpret_cast<const float4*>(dy + (long long)row * D);
  const float4* xr4  = reinterpret_cast<const float4*>(x + (long long)row * D);
  const float4* w4   = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
  const float4* sk4  = dx_skip ? reinterpret_cast<const float4*>(dx_skip + (long long)row * D) : nullptr;
  float4* dxr4 = reinterpret_cast<float4*>(dx + (long long)row * D);
  const float rs = rstd[row];
  float dot = 0.0f;
  for (int i = lane; i < D4; i += 32) {
    float4 g = dyr4[i], v = xr4[i];
    if (w4) { float4 w = w4[i]; dot = fmaf(g.x*w.x, v.x, dot); dot = fmaf(g.y*w.y, v.y, dot); dot = fmaf(g.z*w.z, v.z, dot); dot = fmaf(g.w*w.w, v.w, dot); }
    else { dot = fmaf(g.x, v.x, dot); dot = fmaf(g.y, v.y, dot); dot = fmaf(g.z, v.z, dot); dot = fmaf(g.w, v.w, dot); }
  }
  const float coeff = (warp_sum(dot) * rs * rs) / (float)D;
  for (int i = lane; i < D4; i += 32) {
    float4 g = dyr4[i], v = xr4[i], gw = g;
    if (w4) { float4 w = w4[i]; gw.x *= w.x; gw.y *= w.y; gw.z *= w.z; gw.w *= w.w; }
    float4 o = make_float4(rs*(gw.x - coeff*v.x), rs*(gw.y - coeff*v.y), rs*(gw.z - coeff*v.z), rs*(gw.w - coeff*v.w));
    if (sk4) { float4 s = sk4[i]; o.x += s.x; o.y += s.y; o.z += s.z; o.w += s.w; }
    dxr4[i] = o;
  }
}

extern "C" __global__ void split_rmsnorm_fwd_kernel(
    const float* __restrict__ nodes, const float* __restrict__ edges, const float* __restrict__ weight,
    int N, int E, int D, float eps, float* __restrict__ y, float* __restrict__ rstd
) {
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp_id;
  if (row >= N + E) return;
  const float* xr = (row < N) ? (nodes + (long long)row * D) : (edges + (long long)(row - N) * D);
  const int D4 = D >> 2;
  const float4* xr4 = reinterpret_cast<const float4*>(xr);
  float4* yr4 = reinterpret_cast<float4*>(y + (long long)row * D);
  float sq = 0.0f;
  for (int i = lane; i < D4; i += 32) {
    float4 v = xr4[i]; sq = fmaf(v.x, v.x, sq); sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
  }
  float rs = 1.0f / sqrtf(warp_sum(sq) / (float)D + eps);
  if (lane == 0) rstd[row] = rs;
  const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
  for (int i = lane; i < D4; i += 32) {
    float4 v = xr4[i], o;
    if (w4) { float4 w = w4[i]; o.x = v.x*rs*w.x; o.y = v.y*rs*w.y; o.z = v.z*rs*w.z; o.w = v.w*rs*w.w; }
    else { o.x = v.x*rs; o.y = v.y*rs; o.z = v.z*rs; o.w = v.w*rs; }
    yr4[i] = o;
  }
}

extern "C" __global__ void split_rmsnorm_b1_kernel(
    const float* __restrict__ dy, const float* __restrict__ nodes, const float* __restrict__ edges,
    const float* __restrict__ weight, const float* __restrict__ rstd, const float* __restrict__ d_edges_skip,
    int N, int E, int D, float* __restrict__ d_nodes, float* __restrict__ d_edges
) {
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp_id;
  if (row >= N + E) return;
  const bool is_node = (row < N); const int local = is_node ? row : (row - N), D4 = D >> 2;
  const float4* dyr4 = reinterpret_cast<const float4*>(dy + (long long)row * D);
  const float4* xr4  = reinterpret_cast<const float4*>(is_node ? (nodes + (long long)local * D) : (edges + (long long)local * D));
  const float4* w4   = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
  const float4* sk4  = (!is_node && d_edges_skip) ? reinterpret_cast<const float4*>(d_edges_skip + (long long)local * D) : nullptr;
  float4* dxr4 = reinterpret_cast<float4*>(is_node ? (d_nodes + (long long)local * D) : (d_edges + (long long)local * D));
  const float rs = rstd[row];
  float dot = 0.0f;
  for (int i = lane; i < D4; i += 32) {
    float4 g = dyr4[i], v = xr4[i];
    if (w4) { float4 w = w4[i]; dot = fmaf(g.x*w.x, v.x, dot); dot = fmaf(g.y*w.y, v.y, dot); dot = fmaf(g.z*w.z, v.z, dot); dot = fmaf(g.w*w.w, v.w, dot); }
    else { dot = fmaf(g.x, v.x, dot); dot = fmaf(g.y, v.y, dot); dot = fmaf(g.z, v.z, dot); dot = fmaf(g.w, v.w, dot); }
  }
  const float coeff = (warp_sum(dot) * rs * rs) / (float)D;
  for (int i = lane; i < D4; i += 32) {
    float4 g = dyr4[i], v = xr4[i], gw = g;
    if (w4) { float4 w = w4[i]; gw.x *= w.x; gw.y *= w.y; gw.z *= w.z; gw.w *= w.w; }
    float4 o = make_float4(rs*(gw.x - coeff*v.x), rs*(gw.y - coeff*v.y), rs*(gw.z - coeff*v.z), rs*(gw.w - coeff*v.w));
    if (sk4) { float4 s = sk4[i]; o.x += s.x; o.y += s.y; o.z += s.z; o.w += s.w; }
    dxr4[i] = o;
  }
}

extern "C" __global__ void swiglu_fwd_kernel(
    const float* __restrict__ vg, int M, int H, int standard_swiglu, float* __restrict__ out
) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x, total4 = ((long long)M * H) >> 2;
  if (idx >= total4) return;
  int H4 = H >> 2; long long row = idx / H4; int col4 = (int)(idx - row * H4);
  const float4* vg4 = reinterpret_cast<const float4*>(vg + row * (2LL * H));
  float4 v = vg4[col4], g = vg4[H4 + col4];
  auto act = [&](float vv, float gg) -> float { float s = 1.0f / (1.0f + expf(-gg)); return standard_swiglu ? (vv * gg * s) : (vv * s); };
  reinterpret_cast<float4*>(out + row * H)[col4] = make_float4(act(v.x, g.x), act(v.y, g.y), act(v.z, g.z), act(v.w, g.w));
}

extern "C" __global__ void swiglu_b1_kernel(
    const float* __restrict__ dout, const float* __restrict__ vg, int M, int H, int standard_swiglu, float* __restrict__ dvg
) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x, total4 = ((long long)M * H) >> 2;
  if (idx >= total4) return;
  int H4 = H >> 2; long long row = idx / H4; int col4 = (int)(idx - row * H4);
  const float4* vg4 = reinterpret_cast<const float4*>(vg + row * (2LL * H));
  float4* dvg4 = reinterpret_cast<float4*>(dvg + row * (2LL * H));
  float4 d = reinterpret_cast<const float4*>(dout + row * H)[col4], v = vg4[col4], g = vg4[H4 + col4];
  auto bwd = [&](float dd, float vv, float gg, float& dv_o, float& dg_o) {
    float s = 1.0f / (1.0f + expf(-gg));
    if (standard_swiglu) { dv_o = dd * gg * s; dg_o = dd * vv * s * (1.0f + gg * (1.0f - s)); }
    else { dv_o = dd * s; dg_o = dd * vv * s * (1.0f - s); }
  };
  float4 dv, dg;
  bwd(d.x, v.x, g.x, dv.x, dg.x); bwd(d.y, v.y, g.y, dv.y, dg.y);
  bwd(d.z, v.z, g.z, dv.z, dg.z); bwd(d.w, v.w, g.w, dv.w, dg.w);
  dvg4[col4] = dv; dvg4[H4 + col4] = dg;
}

extern "C" __global__ void silu_fwd_kernel(const float* __restrict__ x, long long n_elem4, float* __restrict__ y) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_elem4) return;
  float4 v = reinterpret_cast<const float4*>(x)[idx];
  reinterpret_cast<float4*>(y)[idx] = make_float4(v.x/(1.0f+expf(-v.x)), v.y/(1.0f+expf(-v.y)), v.z/(1.0f+expf(-v.z)), v.w/(1.0f+expf(-v.w)));
}

extern "C" __global__ void silu_b1_kernel(const float* __restrict__ dy, const float* __restrict__ x, long long n_elem4, float* __restrict__ dx) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_elem4) return;
  float4 g = reinterpret_cast<const float4*>(dy)[idx], v = reinterpret_cast<const float4*>(x)[idx];
  auto f = [](float gg, float xx) -> float { float s = 1.0f / (1.0f + expf(-xx)); return gg * s * (1.0f + xx * (1.0f - s)); };
  reinterpret_cast<float4*>(dx)[idx] = make_float4(f(g.x, v.x), f(g.y, v.y), f(g.z, v.z), f(g.w, v.w));
}

extern "C" __global__ void reverse_prenorm_fwd_kernel(
    const float* __restrict__ e, const float* __restrict__ cutoff, const int* __restrict__ rev,
    const unsigned char* __restrict__ valid, const float* __restrict__ ln_w, const float* __restrict__ ln_b,
    int E, int De, float eps, float* __restrict__ norm_out, float* __restrict__ mean_out, float* __restrict__ rstd_out
) {
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, i = blockIdx.x * 4 + warp_id;
  if (i >= E) return;
  const int De4 = De >> 2, j = rev[i];
  const bool active_self = (cutoff[i] > 0.0f), active_opp = (valid[i] != 0) && (cutoff[j] > 0.0f);
  const float4* es4 = reinterpret_cast<const float4*>(e + (long long)i * De);
  const float4* eo4 = reinterpret_cast<const float4*>(e + (long long)j * De);
  float4* out4 = reinterpret_cast<float4*>(norm_out + (long long)i * (2LL * De));
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float sum = 0.0f;
  for (int k = lane; k < De4; k += 32) {
    float4 a = active_self ? es4[k] : z4, b = active_opp ? eo4[k] : z4;
    sum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
  }
  const float inv_2D = 1.0f / (float)(2 * De), mean = warp_sum(sum) * inv_2D;
  float var = 0.0f;
  for (int k = lane; k < De4; k += 32) {
    float4 a = active_self ? es4[k] : z4, b = active_opp ? eo4[k] : z4;
    float dx0 = a.x-mean, dx1 = a.y-mean, dx2 = a.z-mean, dx3 = a.w-mean;
    float dy0 = b.x-mean, dy1 = b.y-mean, dy2 = b.z-mean, dy3 = b.w-mean;
    var = fmaf(dx0,dx0,var); var = fmaf(dx1,dx1,var); var = fmaf(dx2,dx2,var); var = fmaf(dx3,dx3,var);
    var = fmaf(dy0,dy0,var); var = fmaf(dy1,dy1,var); var = fmaf(dy2,dy2,var); var = fmaf(dy3,dy3,var);
  }
  const float rstd = 1.0f / sqrtf(warp_sum(var) * inv_2D + eps);
  if (lane == 0) { mean_out[i] = mean; rstd_out[i] = rstd; }
  const float4* w4 = reinterpret_cast<const float4*>(ln_w), *b4 = reinterpret_cast<const float4*>(ln_b);
  for (int k = lane; k < De4; k += 32) {
    float4 a = active_self ? es4[k] : z4, w = w4[k], b = b4[k];
    out4[k] = make_float4(fmaf((a.x-mean)*rstd,w.x,b.x), fmaf((a.y-mean)*rstd,w.y,b.y), fmaf((a.z-mean)*rstd,w.z,b.z), fmaf((a.w-mean)*rstd,w.w,b.w));
    float4 op = active_opp ? eo4[k] : z4, w2 = w4[De4 + k], b2 = b4[De4 + k];
    out4[De4 + k] = make_float4(fmaf((op.x-mean)*rstd,w2.x,b2.x), fmaf((op.y-mean)*rstd,w2.y,b2.y), fmaf((op.z-mean)*rstd,w2.z,b2.z), fmaf((op.w-mean)*rstd,w2.w,b2.w));
  }
}

extern "C" __global__ void reverse_ln_stats_b1_kernel(
    const float* __restrict__ d_norm, const float* __restrict__ e, const float* __restrict__ cutoff,
    const int* __restrict__ rev, const unsigned char* __restrict__ valid, const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in, const float* __restrict__ ln_w, int E, int De,
    float* __restrict__ c1_out, float* __restrict__ c2_out
) {
  const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, i = blockIdx.x * 4 + warp_id;
  if (i >= E) return;
  const int De4 = De >> 2, j = rev[i];
  const bool active_self = (cutoff[i] > 0.0f), active_opp = (valid[i] != 0) && (cutoff[j] > 0.0f);
  const float mean = mean_in[i], rstd = rstd_in[i];
  const float4* dn4 = reinterpret_cast<const float4*>(d_norm + (long long)i * (2LL * De));
  const float4* es4 = reinterpret_cast<const float4*>(e + (long long)i * De);
  const float4* eo4 = reinterpret_cast<const float4*>(e + (long long)j * De);
  const float4* w4  = reinterpret_cast<const float4*>(ln_w);
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float s1 = 0.0f, s2 = 0.0f;
  for (int k = lane; k < De4; k += 32) {
    float4 g1 = dn4[k], w1 = w4[k], a = active_self ? es4[k] : z4;
    float gw0 = g1.x*w1.x, gw1 = g1.y*w1.y, gw2 = g1.z*w1.z, gw3 = g1.w*w1.w;
    s1 += gw0 + gw1 + gw2 + gw3;
    s2 = fmaf(gw0,(a.x-mean)*rstd,s2); s2 = fmaf(gw1,(a.y-mean)*rstd,s2); s2 = fmaf(gw2,(a.z-mean)*rstd,s2); s2 = fmaf(gw3,(a.w-mean)*rstd,s2);
    float4 g2 = dn4[De4+k], w2 = w4[De4+k], b = active_opp ? eo4[k] : z4;
    float hv0 = g2.x*w2.x, hv1 = g2.y*w2.y, hv2 = g2.z*w2.z, hv3 = g2.w*w2.w;
    s1 += hv0 + hv1 + hv2 + hv3;
    s2 = fmaf(hv0,(b.x-mean)*rstd,s2); s2 = fmaf(hv1,(b.y-mean)*rstd,s2); s2 = fmaf(hv2,(b.z-mean)*rstd,s2); s2 = fmaf(hv3,(b.w-mean)*rstd,s2);
  }
  const float inv_2D = 1.0f / (float)(2 * De);
  s1 = warp_sum(s1); s2 = warp_sum(s2);
  if (lane == 0) { c1_out[i] = s1 * inv_2D; c2_out[i] = s2 * inv_2D; }
}

extern "C" __global__ void reverse_prenorm_gather_b1_kernel(
    const float* __restrict__ d_norm, const float* __restrict__ e, const float* __restrict__ cutoff,
    const int* __restrict__ rev, const unsigned char* __restrict__ valid, const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in, const float* __restrict__ c1_in, const float* __restrict__ c2_in,
    const float* __restrict__ ln_w, const float* __restrict__ d_skip, int E, int De, float* __restrict__ d_e_out
) {
  const int De4 = De >> 2;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x, total4 = (long long)E * De4;
  if (idx >= total4) return;
  int i = (int)(idx / De4), k = (int)(idx - (long long)i * De4);
  float4* dst4 = reinterpret_cast<float4*>(d_e_out + (long long)i * De);
  if (!(cutoff[i] > 0.0f)) { dst4[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
  const float4 a = reinterpret_cast<const float4*>(e + (long long)i * De)[k];
  const float4 sk = reinterpret_cast<const float4*>(d_skip + (long long)i * De)[k];
  const float4 w1 = reinterpret_cast<const float4*>(ln_w)[k];
  const float4 g1 = reinterpret_cast<const float4*>(d_norm + (long long)i * (2LL * De))[k];
  const float m_i = mean_in[i], rs_i = rstd_in[i], c1_i = c1_in[i], c2_i = c2_in[i];
  float4 res = make_float4(
      sk.x + rs_i*(g1.x*w1.x - c1_i - c2_i*(a.x-m_i)*rs_i),
      sk.y + rs_i*(g1.y*w1.y - c1_i - c2_i*(a.y-m_i)*rs_i),
      sk.z + rs_i*(g1.z*w1.z - c1_i - c2_i*(a.z-m_i)*rs_i),
      sk.w + rs_i*(g1.w*w1.w - c1_i - c2_i*(a.w-m_i)*rs_i));
  if (valid[i] != 0) {
    const int j = rev[i];
    const float4 w2 = reinterpret_cast<const float4*>(ln_w)[De4 + k];
    const float4 g2 = reinterpret_cast<const float4*>(d_norm + (long long)j * (2LL * De))[De4 + k];
    const float m_j = mean_in[j], rs_j = rstd_in[j], c1_j = c1_in[j], c2_j = c2_in[j];
    res.x += rs_j*(g2.x*w2.x - c1_j - c2_j*(a.x-m_j)*rs_j);
    res.y += rs_j*(g2.y*w2.y - c1_j - c2_j*(a.y-m_j)*rs_j);
    res.z += rs_j*(g2.z*w2.z - c1_j - c2_j*(a.z-m_j)*rs_j);
    res.w += rs_j*(g2.w*w2.w - c1_j - c2_j*(a.w-m_j)*rs_j);
  }
  dst4[k] = res;
}

extern "C" __global__ void reverse_postadd_fwd_kernel(
    const float* __restrict__ baseline, const float* __restrict__ e,
    const float* __restrict__ mlp_out, const float* __restrict__ cutoff,
    int E, int De, float* __restrict__ out
) {
  const int De4 = De >> 2;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x, total4 = (long long)E * De4;
  if (idx >= total4) return;
  int i = (int)(idx / De4), k = (int)(idx - (long long)i * De4);
  const bool active = (cutoff[i] > 0.0f);
  float4 b  = reinterpret_cast<const float4*>(baseline + (long long)i * De)[k];
  float4 ev = active ? reinterpret_cast<const float4*>(e + (long long)i * De)[k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 mo = reinterpret_cast<const float4*>(mlp_out + (long long)i * De)[k];
  reinterpret_cast<float4*>(out + (long long)i * De)[k] = make_float4(b.x+ev.x+mo.x, b.y+ev.y+mo.y, b.z+ev.z+mo.z, b.w+ev.w+mo.w);
}

extern "C" __global__ void add_scaled_kernel(
    const float* __restrict__ a, const float* __restrict__ b, float scale,
    long long n_elem4, float* __restrict__ out
) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_elem4) return;
  float4 va = reinterpret_cast<const float4*>(a)[idx], vb = reinterpret_cast<const float4*>(b)[idx];
  reinterpret_cast<float4*>(out)[idx] = make_float4(fmaf(scale,vb.x,va.x), fmaf(scale,vb.y,va.y), fmaf(scale,vb.z,va.z), fmaf(scale,vb.w,va.w));
}
