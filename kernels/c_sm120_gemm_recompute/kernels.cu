#include "sm120_ptx.cuh"

__device__ __forceinline__ void quant_store_32rows_f32_smem(
    const float* __restrict__ smem_f32,
    int stride,
    int row_start,
    int row_base_global,
    int M,
    int col,
    int k64,
    int k_half,
    int d_global,
    int D,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf) {
  float vals[32];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    int gr = row_base_global + row_start + i;
    float f = (gr < M) ? smem_f32[(row_start + i) * stride + col] : 0.0f;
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

  const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(d_global);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  *reinterpret_cast<uint4*>(out_p + 0)  = q0;
  *reinterpret_cast<uint4*>(out_p + 16) = q1;
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(d_global)] =
      static_cast<uint8_t>(u);
}


// =============================================================================
// FAMILY 1: Edge-FFN Fwd (NO p_f32 WRITE!) — Exact TF32 W1 + SwiGLU Fwd
//   Saves 96.2 MB/call HBM write + 1.44 GiB VRAM (15 layers)
//   Computes h = (v + bv) * sigmoid(g + bg) directly in registers -> stages
//   ONLY ep_h (17.4 KB) to SMEM for 128-bit coalesced h_f32 + h_bf16 stores!
// =============================================================================
template <int BM, int BN_HALF, int STAGES>
__device__ __forceinline__ void rec_tf32_w1_swiglu_fwd_nop_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int H, int K) {
  constexpr int BK = 32;
  constexpr int WARPS_M = 2, WARPS_N = 2;
  constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN_HALF / WARPS_N;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN_HALF * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN_HALF;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        float* s_a = smem_base + s * STAGE_ELEMS;
        float* s_bv = s_a + A_ELEMS;
        float* s_bg = s_bv + B_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        tma_load_2d(s_bv, &tmap_b, &mbar[s], s * BK, n0);
        tma_load_2d(s_bg, &tmap_b, &mbar[s], s * BK, H + n0);
      }
    }
  }

  float acc_v[M_ITERS][N_ITERS][4];
  float acc_g[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_v[mi][ni][0] = 0.0f; acc_v[mi][ni][1] = 0.0f; acc_v[mi][ni][2] = 0.0f; acc_v[mi][ni][3] = 0.0f;
      acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f; acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;
  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      float* ns_a = smem_base + ns * STAGE_ELEMS;
      float* ns_bv = ns_a + A_ELEMS;
      float* ns_bg = ns_bv + B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      tma_load_2d(ns_bv, &tmap_b, &mbar[ns], k_next * BK, n0);
      tma_load_2d(ns_bg, &tmap_b, &mbar[ns], k_next * BK, H + n0);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const float* s_a = smem_base + stage * STAGE_ELEMS;
    const float* s_bv = s_a + A_ELEMS;
    const float* s_bg = s_bv + B_ELEMS;

    uint32_t fa[2][M_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r = a_row_off + mi * 16;
      const int c = swiz128_f32_col(r, a_col_off);
      ldmatrix_x4_u32(fa[0][mi][0], fa[0][mi][1], fa[0][mi][2], fa[0][mi][3], smem_u32addr(s_a + r * BK + c));
      fa[0][mi][0] = cvt_rna_tf32(fa[0][mi][0]); fa[0][mi][1] = cvt_rna_tf32(fa[0][mi][1]);
      fa[0][mi][2] = cvt_rna_tf32(fa[0][mi][2]); fa[0][mi][3] = cvt_rna_tf32(fa[0][mi][3]);
    }

    #pragma unroll
    for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
      const int ks = ks_idx * 8;
      const int cur = ks_idx & 1;
      const int nxt = cur ^ 1;
      if (ks_idx < 3) {
        const int ks_n = (ks_idx + 1) * 8;
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz128_f32_col(r, ks_n + a_col_off);
          ldmatrix_x4_u32(fa[nxt][mi][0], fa[nxt][mi][1], fa[nxt][mi][2], fa[nxt][mi][3], smem_u32addr(s_a + r * BK + c));
          fa[nxt][mi][0] = cvt_rna_tf32(fa[nxt][mi][0]); fa[nxt][mi][1] = cvt_rna_tf32(fa[nxt][mi][1]);
          fa[nxt][mi][2] = cvt_rna_tf32(fa[nxt][mi][2]); fa[nxt][mi][3] = cvt_rna_tf32(fa[nxt][mi][3]);
        }
      }

      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = b_row_off + ni2 * 8;
        const int bc = swiz128_f32_col(br, ks + b_col_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BK + bc));
        bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
        ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
        bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);

        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc_v[mi][ni2][0], acc_v[mi][ni2][1], acc_v[mi][ni2][2], acc_v[mi][ni2][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv0, bv1);
          mma_m16n8k8_tf32(acc_v[mi][ni2 + 1][0], acc_v[mi][ni2 + 1][1], acc_v[mi][ni2 + 1][2], acc_v[mi][ni2 + 1][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv2, bv3);
          mma_m16n8k8_tf32(acc_g[mi][ni2][0], acc_g[mi][ni2][1], acc_g[mi][ni2][2], acc_g[mi][ni2][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg0, bg1);
          mma_m16n8k8_tf32(acc_g[mi][ni2 + 1][0], acc_g[mi][ni2 + 1][1], acc_g[mi][ni2 + 1][2], acc_g[mi][ni2 + 1][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  // Register-resident SwiGLU -> stage ONLY ep_h (17.4 KB!) to SMEM
  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_h = smem_base;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float h00 = (acc_v[mi][ni][0] + bv.x) * sigmoid_f32(acc_g[mi][ni][0] + bg.x);
      const float h01 = (acc_v[mi][ni][1] + bv.y) * sigmoid_f32(acc_g[mi][ni][1] + bg.y);
      const float h10 = (acc_v[mi][ni][2] + bv.x) * sigmoid_f32(acc_g[mi][ni][2] + bg.x);
      const float h11 = (acc_v[mi][ni][3] + bv.y) * sigmoid_f32(acc_g[mi][ni][3] + bg.y);
      *reinterpret_cast<float2*>(&ep_h[r0 * EP_STRIDE + c0]) = make_float2(h00, h01);
      *reinterpret_cast<float2*>(&ep_h[r1 * EP_STRIDE + c0]) = make_float2(h10, h11);
    }
  }
  __syncthreads();

  constexpr int VEC_COLS = BN_HALF / 4;
  constexpr int ROW_STRIDE = NUM_THREADS / VEC_COLS;
  const int cv = tid & (VEC_COLS - 1);
  const int r_start = tid / VEC_COLS;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* h_out4 = reinterpret_cast<float4*>(h_f32);
  uint2* h_bf16_u2 = reinterpret_cast<uint2*>(h_bf16);

  #pragma unroll
  for (int r = r_start; r < BM; r += ROW_STRIDE) {
    const int row = m0 + r;
    if (row < M) {
      const float4 hh = *reinterpret_cast<const float4*>(&ep_h[r * EP_STRIDE + cv * 4]);
      const int64_t h_row = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
      h_out4[h_row] = hh;
      st_cs_u2(h_bf16_u2 + h_row, pack_f4_to_bf16_u2(hh));
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_tf32_w1_swiglu_fwd_nop_64x64_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int H, int K) {
  rec_tf32_w1_swiglu_fwd_nop_impl<64, 64, 2>(tmap_a, tmap_b, b1, h_f32, h_bf16, M, H, K);
}

// Persistent Warp-Specialized Fwd (NO p_f32 write): 160t = 4 MMA warps + 1 TMA warp, STAGES=3!
extern "C" __global__ __launch_bounds__(160, 1) void sm120_rec_tf32_w1_swiglu_fwd_nop_ws_64x64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 32, STAGES = 3;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN_HALF * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);
  constexpr int EP_STRIDE = BN_HALF + 4;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  float* ep_h = reinterpret_cast<float*>(smem_raw + STAGES * STAGE_BYTES);
  uint64_t* mbar_full = reinterpret_cast<uint64_t*>(
      smem_raw + STAGES * STAGE_BYTES + BM * EP_STRIDE * sizeof(float));
  uint64_t* mbar_empty = mbar_full + STAGES;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  const int total_tiles = num_m * num_n;
  const int num_k = K / BK;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&mbar_full[s], 1);
      mbarrier_init(&mbar_empty[s], 128);
    }
    mbarrier_fence_init();
  }
  __syncthreads();

  if (warp_id == 4) {
    if (lane == 0) {
      int stage = 0;
      uint32_t empty_phase = 0;
      int issued = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
        const int m0 = bm * BM;
        const int n0 = bn * BN_HALF;
        for (int kt = 0; kt < num_k; ++kt) {
          if (issued >= STAGES) {
            mbarrier_try_wait_parity(&mbar_empty[stage], empty_phase);
          }
          float* s_a = smem_base + stage * STAGE_ELEMS;
          float* s_bv = s_a + A_ELEMS;
          float* s_bg = s_bv + B_ELEMS;
          mbarrier_arrive_expect_tx(&mbar_full[stage], STAGE_BYTES);
          tma_load_2d(s_a, &tmap_a, &mbar_full[stage], kt * BK, m0);
          tma_load_2d(s_bv, &tmap_b, &mbar_full[stage], kt * BK, n0);
          tma_load_2d(s_bg, &tmap_b, &mbar_full[stage], kt * BK, H + n0);
          ++issued;
          ++stage;
          if (stage == STAGES) { stage = 0; if (issued > STAGES) empty_phase ^= 1u; }
        }
      }
    }
    return;
  }

  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;
  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  float4* h_out4 = reinterpret_cast<float4*>(h_f32);
  uint2* h_bf16_u2 = reinterpret_cast<uint2*>(h_bf16);

  int stage = 0;
  uint32_t full_phase = 0;
  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
    const int m0 = bm * BM;
    const int n0 = bn * BN_HALF;

    float acc_v[M_ITERS][N_ITERS][4];
    float acc_g[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc_v[mi][ni][0] = 0.0f; acc_v[mi][ni][1] = 0.0f; acc_v[mi][ni][2] = 0.0f; acc_v[mi][ni][3] = 0.0f;
        acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f; acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
      }

    for (int kt = 0; kt < num_k; ++kt) {
      mbarrier_try_wait_parity(&mbar_full[stage], full_phase);
      const float* s_a = smem_base + stage * STAGE_ELEMS;
      const float* s_bv = s_a + A_ELEMS;
      const float* s_bg = s_bv + B_ELEMS;

      uint32_t fa[2][M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz128_f32_col(r, a_col_off);
        ldmatrix_x4_u32(fa[0][mi][0], fa[0][mi][1], fa[0][mi][2], fa[0][mi][3], smem_u32addr(s_a + r * BK + c));
        fa[0][mi][0] = cvt_rna_tf32(fa[0][mi][0]); fa[0][mi][1] = cvt_rna_tf32(fa[0][mi][1]);
        fa[0][mi][2] = cvt_rna_tf32(fa[0][mi][2]); fa[0][mi][3] = cvt_rna_tf32(fa[0][mi][3]);
      }

      #pragma unroll
      for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
        const int ks = ks_idx * 8;
        const int cur = ks_idx & 1;
        const int nxt = cur ^ 1;
        if (ks_idx < 3) {
          const int ks_n = (ks_idx + 1) * 8;
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r = a_row_off + mi * 16;
            const int c = swiz128_f32_col(r, ks_n + a_col_off);
            ldmatrix_x4_u32(fa[nxt][mi][0], fa[nxt][mi][1], fa[nxt][mi][2], fa[nxt][mi][3], smem_u32addr(s_a + r * BK + c));
            fa[nxt][mi][0] = cvt_rna_tf32(fa[nxt][mi][0]); fa[nxt][mi][1] = cvt_rna_tf32(fa[nxt][mi][1]);
            fa[nxt][mi][2] = cvt_rna_tf32(fa[nxt][mi][2]); fa[nxt][mi][3] = cvt_rna_tf32(fa[nxt][mi][3]);
          }
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
          const int br = b_row_off + ni2 * 8;
          const int bc = swiz128_f32_col(br, ks + b_col_off);
          uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
          ldmatrix_x4_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BK + bc));
          bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
          ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
          bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);

          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k8_tf32(acc_v[mi][ni2][0], acc_v[mi][ni2][1], acc_v[mi][ni2][2], acc_v[mi][ni2][3],
                             fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv0, bv1);
            mma_m16n8k8_tf32(acc_v[mi][ni2 + 1][0], acc_v[mi][ni2 + 1][1], acc_v[mi][ni2 + 1][2], acc_v[mi][ni2 + 1][3],
                             fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv2, bv3);
            mma_m16n8k8_tf32(acc_g[mi][ni2][0], acc_g[mi][ni2][1], acc_g[mi][ni2][2], acc_g[mi][ni2][3],
                             fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg0, bg1);
            mma_m16n8k8_tf32(acc_g[mi][ni2 + 1][0], acc_g[mi][ni2 + 1][1], acc_g[mi][ni2 + 1][2], acc_g[mi][ni2 + 1][3],
                             fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg2, bg3);
          }
        }
      }
      fence_proxy_async_cta();
      mbarrier_arrive(&mbar_empty[stage]);
      ++stage;
      if (stage == STAGES) { stage = 0; full_phase ^= 1u; }
    }

    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
      const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = warp_m * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
        const float h00 = (acc_v[mi][ni][0] + bv.x) * sigmoid_f32(acc_g[mi][ni][0] + bg.x);
        const float h01 = (acc_v[mi][ni][1] + bv.y) * sigmoid_f32(acc_g[mi][ni][1] + bg.y);
        const float h10 = (acc_v[mi][ni][2] + bv.x) * sigmoid_f32(acc_g[mi][ni][2] + bg.x);
        const float h11 = (acc_v[mi][ni][3] + bv.y) * sigmoid_f32(acc_g[mi][ni][3] + bg.y);
        *reinterpret_cast<float2*>(&ep_h[r0 * EP_STRIDE + c0]) = make_float2(h00, h01);
        *reinterpret_cast<float2*>(&ep_h[r1 * EP_STRIDE + c0]) = make_float2(h10, h11);
      }
    }
    bar_sync_consumer_128();

    const int n0_vec = n0 >> 2;
    #pragma unroll
    for (int r = r_start; r < BM; r += 8) {
      const int row = m0 + r;
      if (row < M) {
        const float4 hh = *reinterpret_cast<const float4*>(&ep_h[r * EP_STRIDE + cv * 4]);
        const int64_t h_row = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        h_out4[h_row] = hh;
        st_cs_u2(h_bf16_u2 + h_row, pack_f4_to_bf16_u2(hh));
      }
    }
    bar_sync_consumer_128();
  }
}

// =============================================================================
// FAMILY 2A: Edge-FFN B2-from-B1 — DUAL-INPUT WEIGHT-REUSE BF16 TMA KERNEL!
//   Loads W1_bf16_t ONCE, computes BOTH u_p = u_xhat @ W1^T AND p = x_hat @ W1^T + b1
//   in registers! Eliminates 96.2 MB/call of p_f32 reads!
//   Supports BK=32, STAGES=3 (48 KB -> 2 CTAs/SM!) and BK=64, STAGES=2 (64 KB).
// =============================================================================
template <int BK, int STAGES>
__device__ __forceinline__ void rec_bf16_w1_dual_gate_b2_impl(
    const CUtensorMap& tmap_u, const CUtensorMap& tmap_x, const CUtensorMap& tmap_b,
    const float* __restrict__ b1, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BK * BN_HALF;
  constexpr int STAGE_ELEMS = 2 * A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(uint16_t);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* smem_base = reinterpret_cast<uint16_t*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN_HALF;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        uint16_t* s_u = smem_base + s * STAGE_ELEMS;
        uint16_t* s_x = s_u + A_ELEMS;
        uint16_t* s_bv = s_x + A_ELEMS;
        uint16_t* s_bg = s_bv + B_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_u, &tmap_u, &mbar[s], s * BK, m0);
        tma_load_2d(s_x, &tmap_x, &mbar[s], s * BK, m0);
        tma_load_2d(s_bv, &tmap_b, &mbar[s], n0, s * BK);
        tma_load_2d(s_bg, &tmap_b, &mbar[s], H + n0, s * BK);
      }
    }
  }

  // Prefetch dh_f32 into L2 during K-loop (128 cache lines = 1 per thread)
  {
    const int pr = tid >> 1;
    const int pc = (tid & 1) * 32;
    const int row = m0 + pr;
    if (row < M) {
      prefetch_l2(dh_f32 + static_cast<int64_t>(row) * H + n0 + pc);
    }
  }

  float acc_uv[M_ITERS][N_ITERS][4];
  float acc_ug[M_ITERS][N_ITERS][4];
  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
      acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      uint16_t* ns_u = smem_base + ns * STAGE_ELEMS;
      uint16_t* ns_x = ns_u + A_ELEMS;
      uint16_t* ns_bv = ns_x + A_ELEMS;
      uint16_t* ns_bg = ns_bv + B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_u, &tmap_u, &mbar[ns], k_next * BK, m0);
      tma_load_2d(ns_x, &tmap_x, &mbar[ns], k_next * BK, m0);
      tma_load_2d(ns_bv, &tmap_b, &mbar[ns], n0, k_next * BK);
      tma_load_2d(ns_bg, &tmap_b, &mbar[ns], H + n0, k_next * BK);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const uint16_t* s_u = smem_base + stage * STAGE_ELEMS;
    const uint16_t* s_x = s_u + A_ELEMS;
    const uint16_t* s_bv = s_x + A_ELEMS;
    const uint16_t* s_bg = s_bv + B_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fu[M_ITERS][4];
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = (BK == 64) ? swiz128_bf16_col(r, ks + a_col_off)
                                 : swiz64_bf16_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], smem_u32addr(s_u + r * BK + c));
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK + c));
      }

      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_trans_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BN_HALF + bc));
        ldmatrix_x4_trans_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BN_HALF + bc));

        // WEIGHT REUSE IN REGISTERS: bv0..3 and bg0..3 multiply BOTH fu and fx!
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_uv[mi][ni2][0], acc_uv[mi][ni2][1], acc_uv[mi][ni2][2], acc_uv[mi][ni2][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_pv[mi][ni2][0], acc_pv[mi][ni2][1], acc_pv[mi][ni2][2], acc_pv[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_uv[mi][ni2 + 1][0], acc_uv[mi][ni2 + 1][1], acc_uv[mi][ni2 + 1][2], acc_uv[mi][ni2 + 1][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bv2, bv3);
          mma_m16n8k16_bf16(acc_pv[mi][ni2 + 1][0], acc_pv[mi][ni2 + 1][1], acc_pv[mi][ni2 + 1][2], acc_pv[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv2, bv3);

          mma_m16n8k16_bf16(acc_ug[mi][ni2][0], acc_ug[mi][ni2][1], acc_ug[mi][ni2][2], acc_ug[mi][ni2][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_pg[mi][ni2][0], acc_pg[mi][ni2][1], acc_pg[mi][ni2][2], acc_pg[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_ug[mi][ni2 + 1][0], acc_ug[mi][ni2 + 1][1], acc_ug[mi][ni2 + 1][2], acc_ug[mi][ni2 + 1][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bg2, bg3);
          mma_m16n8k16_bf16(acc_pg[mi][ni2 + 1][0], acc_pg[mi][ni2 + 1][1], acc_pg[mi][ni2 + 1][2], acc_pg[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  // Register-resident Gate B2 epilogue -> 2-half coalesced SMEM staging (26.1 KB <= 48 KB!)
  constexpr int EP_ROWS = 32;
  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_uh = reinterpret_cast<float*>(smem_raw);
  float* ep_dpv = ep_uh + EP_ROWS * EP_STRIDE;
  float* ep_dpg = ep_dpv + EP_ROWS * EP_STRIDE;

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);
  float4* dp_out4 = reinterpret_cast<float4*>(d_p_b1_f32);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (warp_m == half) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
        const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = mi * 16 + gid;
          const int rl1 = rl0 + 8;
          const int gr0 = m0 + half * 32 + rl0;
          const int gr1 = m0 + half * 32 + rl1;
          float2 dh0 = (gr0 < M) ? ld_cs_f2(reinterpret_cast<const float2*>(dh_f32 + static_cast<int64_t>(gr0) * H + n0 + c0)) : make_float2(0.0f, 0.0f);
          float2 dh1 = (gr1 < M) ? ld_cs_f2(reinterpret_cast<const float2*>(dh_f32 + static_cast<int64_t>(gr1) * H + n0 + c0)) : make_float2(0.0f, 0.0f);

          float uh00, dpv00, dpg00, uh01, dpv01, dpg01;
          float uh10, dpv10, dpg10, uh11, dpv11, dpg11;
          gate_b2_scalar(acc_pv[mi][ni][0] + bv.x, acc_pg[mi][ni][0] + bg.x, dh0.x, acc_uv[mi][ni][0], acc_ug[mi][ni][0], uh00, dpv00, dpg00);
          gate_b2_scalar(acc_pv[mi][ni][1] + bv.y, acc_pg[mi][ni][1] + bg.y, dh0.y, acc_uv[mi][ni][1], acc_ug[mi][ni][1], uh01, dpv01, dpg01);
          gate_b2_scalar(acc_pv[mi][ni][2] + bv.x, acc_pg[mi][ni][2] + bg.x, dh1.x, acc_uv[mi][ni][2], acc_ug[mi][ni][2], uh10, dpv10, dpg10);
          gate_b2_scalar(acc_pv[mi][ni][3] + bv.y, acc_pg[mi][ni][3] + bg.y, dh1.y, acc_uv[mi][ni][3], acc_ug[mi][ni][3], uh11, dpv11, dpg11);

          *reinterpret_cast<float2*>(&ep_uh[rl0 * EP_STRIDE + c0]) = make_float2(uh00, uh01);
          *reinterpret_cast<float2*>(&ep_uh[rl1 * EP_STRIDE + c0]) = make_float2(uh10, uh11);
          *reinterpret_cast<float2*>(&ep_dpv[rl0 * EP_STRIDE + c0]) = make_float2(dpv00, dpv01);
          *reinterpret_cast<float2*>(&ep_dpv[rl1 * EP_STRIDE + c0]) = make_float2(dpv10, dpv11);
          *reinterpret_cast<float2*>(&ep_dpg[rl0 * EP_STRIDE + c0]) = make_float2(dpg00, dpg01);
          *reinterpret_cast<float2*>(&ep_dpg[rl1 * EP_STRIDE + c0]) = make_float2(dpg10, dpg11);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 32 + r;
      if (row < M) {
        const float4 uh = *reinterpret_cast<const float4*>(&ep_uh[r * EP_STRIDE + cv * 4]);
        const float4 dpv = *reinterpret_cast<const float4*>(&ep_dpv[r * EP_STRIDE + cv * 4]);
        const float4 dpg = *reinterpret_cast<const float4*>(&ep_dpg[r * EP_STRIDE + cv * 4]);
        const int64_t h_idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        const int64_t p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
        uh_out4[h_idx] = uh;
        uh_bf16_u2[h_idx] = pack_f4_to_bf16_u2(uh);
        st_cs_f4(dp_out4 + p_idx, dpv);
        st_cs_f4(dp_out4 + p_idx + h_stride4, dpg);
      }
    }
    if (half == 0) __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_bf16_w1_dual_gate_b2_64x64_bk32_s3(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  rec_bf16_w1_dual_gate_b2_impl<32, 3>(tmap_u, tmap_x, tmap_b, b1, dh_f32, u_h_f32, u_h_bf16, d_p_b1_f32, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 1) void sm120_rec_bf16_w1_dual_gate_b2_64x64_bk64_s2(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  rec_bf16_w1_dual_gate_b2_impl<64, 2>(tmap_u, tmap_x, tmap_b, b1, dh_f32, u_h_f32, u_h_bf16, d_p_b1_f32, M, H, K);
}

// =============================================================================
// FAMILY 2B: Edge-FFN B2-from-B1 — TRIPLE-GEMM CO-RESIDENT BF16 TMA KERNEL!
//   Recomputes BOTH dh = dy_bf16 @ W2_bf16 (Phase 1 -> 16 KB smem_dh)
//   AND [u_p, p] = [u_xhat_bf16, x_hat_bf16] @ W1_bf16^T (Phase 2, Weight Reuse!)
//   SMEM = 16 KB (smem_dh) + 32 KB (2 stages x 16 KB) = 48 KB -> 2 CTAs/SM!!
//   ELIMINATES 96.2 MB p_f32 READS + 48.1 MB dh_f32 READS = -144.3 MB/call!!
// =============================================================================
template <int DP_OUT_MODE, bool EMIT_MXFP8 = false>
__device__ __forceinline__ void rec_bf16_w1_dual_dh_gate_b2_impl(
    const CUtensorMap& tmap_u, const CUtensorMap& tmap_x,
    const CUtensorMap& tmap_w1,
    const CUtensorMap& tmap_dy, const CUtensorMap& tmap_w2,
    const float* __restrict__ b1,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    uint8_t* __restrict__ u_h_fp8, uint8_t* __restrict__ u_h_sf,
    void* __restrict__ d_p_b1_out, uint8_t* __restrict__ d_p_b1_scale,
    int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BK * BN_HALF;
  constexpr int P1_STAGE_ELEMS = A_ELEMS + B_ELEMS;
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int P2_STAGE_ELEMS = 2 * A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int DH_BYTES = BM * BN_HALF * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  uint16_t* p_smem = reinterpret_cast<uint16_t*>(smem_raw + DH_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P2_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN_HALF;
  const int num_k = K / BK;

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar[2], 1);
    mbarrier_init(&mbar[3], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  // ---- PHASE 1: dy_bf16 @ W2_bf16 -> smem_dh [64x64] ----
  {
    if (tid == 0 && num_k > 0) {
      uint16_t* s_dy = p_smem;
      uint16_t* s_w2 = s_dy + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_dy, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_w2, &tmap_w2, &mbar[0], n0, 0);
    }

    float acc_dh[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc_dh[mi][ni][0] = 0.0f; acc_dh[mi][ni][1] = 0.0f; acc_dh[mi][ni][2] = 0.0f; acc_dh[mi][ni][3] = 0.0f;
      }

    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k) {
        const int ns = kn & 1;
        uint16_t* ns_dy = p_smem + ns * P1_STAGE_ELEMS;
        uint16_t* ns_w2 = ns_dy + A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(ns_dy, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(ns_w2, &tmap_w2, &mbar[ns], n0, kn * BK);
      }
      mbarrier_try_wait_parity(&mbar[st], ph);
      const uint16_t* s_dy = p_smem + st * P1_STAGE_ELEMS;
      const uint16_t* s_w2 = s_dy + A_ELEMS;

      #pragma unroll
      for (int ks = 0; ks < BK; ks += 16) {
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz64_bf16_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_dy + r * BK + c));
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
          const int br = ks + b_k_off;
          const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans_u32(b0, b1, b2, b3, smem_u32addr(s_w2 + br * BN_HALF + bc));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k16_bf16(acc_dh[mi][ni2][0], acc_dh[mi][ni2][1], acc_dh[mi][ni2][2], acc_dh[mi][ni2][3],
                              fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
            mma_m16n8k16_bf16(acc_dh[mi][ni2 + 1][0], acc_dh[mi][ni2 + 1][1], acc_dh[mi][ni2 + 1][2], acc_dh[mi][ni2 + 1][3],
                              fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b2, b3);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN_HALF + c0]) = make_float2(acc_dh[mi][ni][0], acc_dh[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN_HALF + c0]) = make_float2(acc_dh[mi][ni][2], acc_dh[mi][ni][3]);
      }
    }
  }
  __syncthreads();

  // ---- PHASE 2: Dual-Input Weight-Reuse [u_xhat, x_hat] @ W1^T ----
  if (tid == 0 && num_k > 0) {
    uint16_t* s_u = p_smem;
    uint16_t* s_x = s_u + A_ELEMS;
    uint16_t* s_bv = s_x + A_ELEMS;
    uint16_t* s_bg = s_bv + B_ELEMS;
    mbarrier_arrive_expect_tx(&mbar[2], P2_STAGE_BYTES);
    tma_load_2d(s_u, &tmap_u, &mbar[2], 0, m0);
    tma_load_2d(s_x, &tmap_x, &mbar[2], 0, m0);
    tma_load_2d(s_bv, &tmap_w1, &mbar[2], n0, 0);
    tma_load_2d(s_bg, &tmap_w1, &mbar[2], H + n0, 0);
  }

  float acc_uv[M_ITERS][N_ITERS][4];
  float acc_ug[M_ITERS][N_ITERS][4];
  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
      acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k) {
      const int ns = kn & 1;
      uint16_t* ns_u = p_smem + ns * P2_STAGE_ELEMS;
      uint16_t* ns_x = ns_u + A_ELEMS;
      uint16_t* ns_bv = ns_x + A_ELEMS;
      uint16_t* ns_bg = ns_bv + B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(ns_u, &tmap_u, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(ns_x, &tmap_x, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(ns_bv, &tmap_w1, &mbar[2 + ns], n0, kn * BK);
      tma_load_2d(ns_bg, &tmap_w1, &mbar[2 + ns], H + n0, kn * BK);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const uint16_t* s_u = p_smem + st * P2_STAGE_ELEMS;
    const uint16_t* s_x = s_u + A_ELEMS;
    const uint16_t* s_bv = s_x + A_ELEMS;
    const uint16_t* s_bg = s_bv + B_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fu[M_ITERS][4];
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], smem_u32addr(s_u + r * BK + c));
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK + c));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_trans_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BN_HALF + bc));
        ldmatrix_x4_trans_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BN_HALF + bc));

        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_uv[mi][ni2][0], acc_uv[mi][ni2][1], acc_uv[mi][ni2][2], acc_uv[mi][ni2][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_pv[mi][ni2][0], acc_pv[mi][ni2][1], acc_pv[mi][ni2][2], acc_pv[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_uv[mi][ni2 + 1][0], acc_uv[mi][ni2 + 1][1], acc_uv[mi][ni2 + 1][2], acc_uv[mi][ni2 + 1][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bv2, bv3);
          mma_m16n8k16_bf16(acc_pv[mi][ni2 + 1][0], acc_pv[mi][ni2 + 1][1], acc_pv[mi][ni2 + 1][2], acc_pv[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv2, bv3);

          mma_m16n8k16_bf16(acc_ug[mi][ni2][0], acc_ug[mi][ni2][1], acc_ug[mi][ni2][2], acc_ug[mi][ni2][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_pg[mi][ni2][0], acc_pg[mi][ni2][1], acc_pg[mi][ni2][2], acc_pg[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_ug[mi][ni2 + 1][0], acc_ug[mi][ni2 + 1][1], acc_ug[mi][ni2 + 1][2], acc_ug[mi][ni2 + 1][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bg2, bg3);
          mma_m16n8k16_bf16(acc_pg[mi][ni2 + 1][0], acc_pg[mi][ni2 + 1][1], acc_pg[mi][ni2 + 1][2], acc_pg[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  // Epilogue reuses upper 32 KB (p_smem) while reading dh straight from smem_dh (ZERO global reads!)
  constexpr int EP_ROWS = 32;
  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_uh = reinterpret_cast<float*>(p_smem);
  float* ep_dpv = ep_uh + EP_ROWS * EP_STRIDE;
  float* ep_dpg = ep_dpv + EP_ROWS * EP_STRIDE;

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (warp_m == half) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
        const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = mi * 16 + gid;
          const int rl1 = rl0 + 8;
          const int r0 = half * 32 + rl0;
          const int r1 = half * 32 + rl1;
          const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN_HALF + c0]);
          const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN_HALF + c0]);

          float uh00, dpv00, dpg00, uh01, dpv01, dpg01;
          float uh10, dpv10, dpg10, uh11, dpv11, dpg11;
          gate_b2_scalar(acc_pv[mi][ni][0] + bv.x, acc_pg[mi][ni][0] + bg.x, dh0.x, acc_uv[mi][ni][0], acc_ug[mi][ni][0], uh00, dpv00, dpg00);
          gate_b2_scalar(acc_pv[mi][ni][1] + bv.y, acc_pg[mi][ni][1] + bg.y, dh0.y, acc_uv[mi][ni][1], acc_ug[mi][ni][1], uh01, dpv01, dpg01);
          gate_b2_scalar(acc_pv[mi][ni][2] + bv.x, acc_pg[mi][ni][2] + bg.x, dh1.x, acc_uv[mi][ni][2], acc_ug[mi][ni][2], uh10, dpv10, dpg10);
          gate_b2_scalar(acc_pv[mi][ni][3] + bv.y, acc_pg[mi][ni][3] + bg.y, dh1.y, acc_uv[mi][ni][3], acc_ug[mi][ni][3], uh11, dpv11, dpg11);

          *reinterpret_cast<float2*>(&ep_uh[rl0 * EP_STRIDE + c0]) = make_float2(uh00, uh01);
          *reinterpret_cast<float2*>(&ep_uh[rl1 * EP_STRIDE + c0]) = make_float2(uh10, uh11);
          *reinterpret_cast<float2*>(&ep_dpv[rl0 * EP_STRIDE + c0]) = make_float2(dpv00, dpv01);
          *reinterpret_cast<float2*>(&ep_dpv[rl1 * EP_STRIDE + c0]) = make_float2(dpv10, dpv11);
          *reinterpret_cast<float2*>(&ep_dpg[rl0 * EP_STRIDE + c0]) = make_float2(dpg00, dpg01);
          *reinterpret_cast<float2*>(&ep_dpg[rl1 * EP_STRIDE + c0]) = make_float2(dpg10, dpg11);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 32 + r;
      const bool valid = (row < M);
      float4 dpv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 dpg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int64_t p_idx = 0;
      if (valid) {
        const float4 uh = *reinterpret_cast<const float4*>(&ep_uh[r * EP_STRIDE + cv * 4]);
        dpv = *reinterpret_cast<const float4*>(&ep_dpv[r * EP_STRIDE + cv * 4]);
        dpg = *reinterpret_cast<const float4*>(&ep_dpg[r * EP_STRIDE + cv * 4]);
        const int64_t h_idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
        uh_out4[h_idx] = uh;
        if constexpr (!EMIT_MXFP8) {
          uh_bf16_u2[h_idx] = pack_f4_to_bf16_u2(uh);
        }
      }
      store_act_f4<DP_OUT_MODE, false>(dpv, valid, d_p_b1_out, d_p_b1_scale, p_idx);
      store_act_f4<DP_OUT_MODE, false>(dpg, valid, d_p_b1_out, d_p_b1_scale, p_idx + h_stride4);
    }
    if constexpr (EMIT_MXFP8) {
      if (tid < BN_HALF) {
        quant_store_32rows_f32_smem(
            ep_uh, EP_STRIDE, 0, m0 + half * 32, M, tid,
            m0 >> 6, half, n0 + tid, H, u_h_fp8, u_h_sf);
      }
    }
    if (half == 0) __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_bf16_w1_dual_dh_gate_b2_64x64_bk32_s2(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ b1,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  rec_bf16_w1_dual_dh_gate_b2_impl<0, false>(
      tmap_u, tmap_x, tmap_w1, tmap_dy, tmap_w2, b1,
      u_h_f32, u_h_bf16, nullptr, nullptr, d_p_b1_f32, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_bf16_w1_dual_dh_gate_b2_q2_64x64_bk32_s2(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ b1,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ d_p_b1_f16, uint8_t* __restrict__ d_p_b1_scale,
    int M, int H, int K) {
  rec_bf16_w1_dual_dh_gate_b2_impl<2, false>(
      tmap_u, tmap_x, tmap_w1, tmap_dy, tmap_w2, b1,
      u_h_f32, u_h_bf16, nullptr, nullptr, d_p_b1_f16, d_p_b1_scale, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_bf16_w1_dual_dh_gate_b2_64x64_bk32_s2_mxfp8(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ b1,
    float* __restrict__ u_h_f32, uint8_t* __restrict__ u_h_fp8, uint8_t* __restrict__ u_h_sf,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  rec_bf16_w1_dual_dh_gate_b2_impl<0, true>(
      tmap_u, tmap_x, tmap_w1, tmap_dy, tmap_w2, b1,
      u_h_f32, nullptr, u_h_fp8, u_h_sf, d_p_b1_f32, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_bf16_w1_dual_dh_gate_b2_q2_64x64_bk32_s2_mxfp8(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ b1,
    float* __restrict__ u_h_f32, uint8_t* __restrict__ u_h_fp8, uint8_t* __restrict__ u_h_sf,
    void* __restrict__ d_p_b1_f16, uint8_t* __restrict__ d_p_b1_scale,
    int M, int H, int K) {
  rec_bf16_w1_dual_dh_gate_b2_impl<2, true>(
      tmap_u, tmap_x, tmap_w1, tmap_dy, tmap_w2, b1,
      u_h_f32, nullptr, u_h_fp8, u_h_sf, d_p_b1_f16, d_p_b1_scale, M, H, K);
}

// =============================================================================
// FAMILY 2C: Edge-FFN B2-from-B1 — ZERO-ERROR EXACT-TF32 p + BF16 u_p DUAL-INPUT!
//   Loads W1_f32 ONCE! Uses in-register 4-lane shuffle + cvt.rn.bf16x2.f32
//   to feed BOTH Exact-TF32 (x * rstd * gamma) @ W1_f32^T AND BF16 u_xhat @ W1_bf16^T!
//   BK=32, STAGES=2 (56 KB SMEM, SWIZZLE_128B for f32, SWIZZLE_64B for bf16).
//   BIT-EXACT TF32 reduction order matching Fwd! ZERO extra VRAM!
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 1) void sm120_rec_tf32_bf16_w1_dual_gate_b2_64x64_bk32_s2(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 32, STAGES = 2;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr uint32_t X_BYTES = BM * BK * sizeof(float);
  constexpr uint32_t U_BYTES = BM * BK * sizeof(uint16_t);
  constexpr uint32_t B_BYTES = BN_HALF * BK * sizeof(float);
  constexpr uint32_t STAGE_BYTES = X_BYTES + U_BYTES + 2 * B_BYTES;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int lbase = lane & ~3;
  const int src_lo = lbase + (tid4 >> 1);
  const int src_hi = lbase + 2 + (tid4 >> 1);

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN_HALF;

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0 && num_k > 0) {
    uint8_t* sb = smem_raw;
    mbarrier_arrive_expect_tx(&mbar[0], STAGE_BYTES);
    tma_load_2d(sb, &tmap_x, &mbar[0], 0, m0);
    tma_load_2d(sb + X_BYTES, &tmap_u, &mbar[0], 0, m0);
    tma_load_2d(sb + X_BYTES + U_BYTES, &tmap_w1, &mbar[0], 0, n0);
    tma_load_2d(sb + X_BYTES + U_BYTES + B_BYTES, &tmap_w1, &mbar[0], 0, H + n0);
  }

  // Prefetch dh_f32
  {
    const int pr = tid >> 1;
    const int pc = (tid & 1) * 32;
    const int row = m0 + pr;
    if (row < M) prefetch_l2(dh_f32 + static_cast<int64_t>(row) * H + n0 + pc);
  }

  // Loop-invariant rstd for 4 rows per thread (M_ITERS=2 -> r0, r1)
  float rstd_0[M_ITERS], rstd_1[M_ITERS];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int gr0 = m0 + warp_m * WM + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    rstd_0[mi] = (gr0 < M) ? __ldg(&rstd[gr0]) : 0.0f;
    rstd_1[mi] = (gr1 < M) ? __ldg(&rstd[gr1]) : 0.0f;
  }

  float acc_uv[M_ITERS][N_ITERS][4];
  float acc_ug[M_ITERS][N_ITERS][4];
  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
      acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int ax_col_off = (lane & 16) ? 4 : 0;
  const int au_col_off = (lane & 16) ? 8 : 0;

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k) {
      const int ns = kn & 1;
      uint8_t* nsb = smem_raw + ns * STAGE_BYTES;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(nsb, &tmap_x, &mbar[ns], kn * BK, m0);
      tma_load_2d(nsb + X_BYTES, &tmap_u, &mbar[ns], kn * BK, m0);
      tma_load_2d(nsb + X_BYTES + U_BYTES, &tmap_w1, &mbar[ns], kn * BK, n0);
      tma_load_2d(nsb + X_BYTES + U_BYTES + B_BYTES, &tmap_w1, &mbar[ns], kn * BK, H + n0);
    }

    mbarrier_try_wait_parity(&mbar[st], ph);
    const uint8_t* sb = smem_raw + st * STAGE_BYTES;
    const float* s_x = reinterpret_cast<const float*>(sb);
    const uint16_t* s_u = reinterpret_cast<const uint16_t*>(sb + X_BYTES);
    const float* s_bv = reinterpret_cast<const float*>(sb + X_BYTES + U_BYTES);
    const float* s_bg = reinterpret_cast<const float*>(sb + X_BYTES + U_BYTES + B_BYTES);

    #pragma unroll
    for (int ks16 = 0; ks16 < BK; ks16 += 16) {
      uint32_t fu[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks16 + au_col_off);
        ldmatrix_x4_u32(fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], smem_u32addr(s_u + r * BK + c));
      }

      const int k_base = kt * BK + ks16;
      const float g0 = __ldg(&gamma[k_base + tid4]);
      const float g1 = __ldg(&gamma[k_base + 4 + tid4]);
      const float g2 = __ldg(&gamma[k_base + 8 + tid4]);
      const float g3 = __ldg(&gamma[k_base + 12 + tid4]);

      uint32_t fx0[M_ITERS][4], fx1[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c0 = swiz128_f32_col(r, ks16 + ax_col_off);
        const int c1 = swiz128_f32_col(r, ks16 + 8 + ax_col_off);
        ldmatrix_x4_u32(fx0[mi][0], fx0[mi][1], fx0[mi][2], fx0[mi][3], smem_u32addr(s_x + r * BK + c0));
        ldmatrix_x4_u32(fx1[mi][0], fx1[mi][1], fx1[mi][2], fx1[mi][3], smem_u32addr(s_x + r * BK + c1));
        fx0[mi][0] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][0]) * rstd_0[mi] * g0));
        fx0[mi][1] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][1]) * rstd_1[mi] * g0));
        fx0[mi][2] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][2]) * rstd_0[mi] * g1));
        fx0[mi][3] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][3]) * rstd_1[mi] * g1));
        fx1[mi][0] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][0]) * rstd_0[mi] * g2));
        fx1[mi][1] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][1]) * rstd_1[mi] * g2));
        fx1[mi][2] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][2]) * rstd_0[mi] * g3));
        fx1[mi][3] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][3]) * rstd_1[mi] * g3));
      }

      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int n_loc = warp_n * WN + ni * 8 + gid;
        const int col0 = swiz128_f32_col(n_loc, ks16 + tid4 * 2);
        const int col1 = swiz128_f32_col(n_loc, ks16 + 8 + tid4 * 2);

        const float2 vv0 = *reinterpret_cast<const float2*>(&s_bv[n_loc * BK + col0]);
        const float2 vv1 = *reinterpret_cast<const float2*>(&s_bv[n_loc * BK + col1]);
        const uint32_t bv_bf0 = pack_f2_to_bf16_u32(vv0.x, vv0.y);
        const uint32_t bv_bf1 = pack_f2_to_bf16_u32(vv1.x, vv1.y);
        float sv0x = __shfl_sync(0xffffffff, vv0.x, src_lo);
        float sv0y = __shfl_sync(0xffffffff, vv0.y, src_lo);
        float sv1x = __shfl_sync(0xffffffff, vv0.x, src_hi);
        float sv1y = __shfl_sync(0xffffffff, vv0.y, src_hi);
        const uint32_t bv_tf0 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv0y : sv0x));
        const uint32_t bv_tf1 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv1y : sv1x));
        float sv2x = __shfl_sync(0xffffffff, vv1.x, src_lo);
        float sv2y = __shfl_sync(0xffffffff, vv1.y, src_lo);
        float sv3x = __shfl_sync(0xffffffff, vv1.x, src_hi);
        float sv3y = __shfl_sync(0xffffffff, vv1.y, src_hi);
        const uint32_t bv_tf2 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv2y : sv2x));
        const uint32_t bv_tf3 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv3y : sv3x));

        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_uv[mi][ni][0], acc_uv[mi][ni][1], acc_uv[mi][ni][2], acc_uv[mi][ni][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bv_bf0, bv_bf1);
          mma_m16n8k8_tf32(acc_pv[mi][ni][0], acc_pv[mi][ni][1], acc_pv[mi][ni][2], acc_pv[mi][ni][3],
                           fx0[mi][0], fx0[mi][1], fx0[mi][2], fx0[mi][3], bv_tf0, bv_tf1);
          mma_m16n8k8_tf32(acc_pv[mi][ni][0], acc_pv[mi][ni][1], acc_pv[mi][ni][2], acc_pv[mi][ni][3],
                           fx1[mi][0], fx1[mi][1], fx1[mi][2], fx1[mi][3], bv_tf2, bv_tf3);
        }

        const float2 vg0 = *reinterpret_cast<const float2*>(&s_bg[n_loc * BK + col0]);
        const float2 vg1 = *reinterpret_cast<const float2*>(&s_bg[n_loc * BK + col1]);
        const uint32_t bg_bf0 = pack_f2_to_bf16_u32(vg0.x, vg0.y);
        const uint32_t bg_bf1 = pack_f2_to_bf16_u32(vg1.x, vg1.y);
        float sg0x = __shfl_sync(0xffffffff, vg0.x, src_lo);
        float sg0y = __shfl_sync(0xffffffff, vg0.y, src_lo);
        float sg1x = __shfl_sync(0xffffffff, vg0.x, src_hi);
        float sg1y = __shfl_sync(0xffffffff, vg0.y, src_hi);
        const uint32_t bg_tf0 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg0y : sg0x));
        const uint32_t bg_tf1 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg1y : sg1x));
        float sg2x = __shfl_sync(0xffffffff, vg1.x, src_lo);
        float sg2y = __shfl_sync(0xffffffff, vg1.y, src_lo);
        float sg3x = __shfl_sync(0xffffffff, vg1.x, src_hi);
        float sg3y = __shfl_sync(0xffffffff, vg1.y, src_hi);
        const uint32_t bg_tf2 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg2y : sg2x));
        const uint32_t bg_tf3 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg3y : sg3x));

        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_ug[mi][ni][0], acc_ug[mi][ni][1], acc_ug[mi][ni][2], acc_ug[mi][ni][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bg_bf0, bg_bf1);
          mma_m16n8k8_tf32(acc_pg[mi][ni][0], acc_pg[mi][ni][1], acc_pg[mi][ni][2], acc_pg[mi][ni][3],
                           fx0[mi][0], fx0[mi][1], fx0[mi][2], fx0[mi][3], bg_tf0, bg_tf1);
          mma_m16n8k8_tf32(acc_pg[mi][ni][0], acc_pg[mi][ni][1], acc_pg[mi][ni][2], acc_pg[mi][ni][3],
                           fx1[mi][0], fx1[mi][1], fx1[mi][2], fx1[mi][3], bg_tf2, bg_tf3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  constexpr int EP_ROWS = 32;
  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_uh = reinterpret_cast<float*>(smem_raw);
  float* ep_dpv = ep_uh + EP_ROWS * EP_STRIDE;
  float* ep_dpg = ep_dpv + EP_ROWS * EP_STRIDE;

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);
  float4* dp_out4 = reinterpret_cast<float4*>(d_p_b1_f32);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (warp_m == half) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
        const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = mi * 16 + gid;
          const int rl1 = rl0 + 8;
          const int gr0 = m0 + half * 32 + rl0;
          const int gr1 = m0 + half * 32 + rl1;
          float2 dh0 = (gr0 < M) ? ld_cs_f2(reinterpret_cast<const float2*>(dh_f32 + static_cast<int64_t>(gr0) * H + n0 + c0)) : make_float2(0.0f, 0.0f);
          float2 dh1 = (gr1 < M) ? ld_cs_f2(reinterpret_cast<const float2*>(dh_f32 + static_cast<int64_t>(gr1) * H + n0 + c0)) : make_float2(0.0f, 0.0f);

          float uh00, dpv00, dpg00, uh01, dpv01, dpg01;
          float uh10, dpv10, dpg10, uh11, dpv11, dpg11;
          gate_b2_scalar(acc_pv[mi][ni][0] + bv.x, acc_pg[mi][ni][0] + bg.x, dh0.x, acc_uv[mi][ni][0], acc_ug[mi][ni][0], uh00, dpv00, dpg00);
          gate_b2_scalar(acc_pv[mi][ni][1] + bv.y, acc_pg[mi][ni][1] + bg.y, dh0.y, acc_uv[mi][ni][1], acc_ug[mi][ni][1], uh01, dpv01, dpg01);
          gate_b2_scalar(acc_pv[mi][ni][2] + bv.x, acc_pg[mi][ni][2] + bg.x, dh1.x, acc_uv[mi][ni][2], acc_ug[mi][ni][2], uh10, dpv10, dpg10);
          gate_b2_scalar(acc_pv[mi][ni][3] + bv.y, acc_pg[mi][ni][3] + bg.y, dh1.y, acc_uv[mi][ni][3], acc_ug[mi][ni][3], uh11, dpv11, dpg11);

          *reinterpret_cast<float2*>(&ep_uh[rl0 * EP_STRIDE + c0]) = make_float2(uh00, uh01);
          *reinterpret_cast<float2*>(&ep_uh[rl1 * EP_STRIDE + c0]) = make_float2(uh10, uh11);
          *reinterpret_cast<float2*>(&ep_dpv[rl0 * EP_STRIDE + c0]) = make_float2(dpv00, dpv01);
          *reinterpret_cast<float2*>(&ep_dpv[rl1 * EP_STRIDE + c0]) = make_float2(dpv10, dpv11);
          *reinterpret_cast<float2*>(&ep_dpg[rl0 * EP_STRIDE + c0]) = make_float2(dpg00, dpg01);
          *reinterpret_cast<float2*>(&ep_dpg[rl1 * EP_STRIDE + c0]) = make_float2(dpg10, dpg11);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 32 + r;
      if (row < M) {
        const float4 uh = *reinterpret_cast<const float4*>(&ep_uh[r * EP_STRIDE + cv * 4]);
        const float4 dpv = *reinterpret_cast<const float4*>(&ep_dpv[r * EP_STRIDE + cv * 4]);
        const float4 dpg = *reinterpret_cast<const float4*>(&ep_dpg[r * EP_STRIDE + cv * 4]);
        const int64_t h_idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        const int64_t p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
        uh_out4[h_idx] = uh;
        uh_bf16_u2[h_idx] = pack_f4_to_bf16_u2(uh);
        st_cs_f4(dp_out4 + p_idx, dpv);
        st_cs_f4(dp_out4 + p_idx + h_stride4, dpg);
      }
    }
    if (half == 0) __syncthreads();
  }
}

// =============================================================================
// FAMILY 3A & 4A: Edge-FFN B1 & B2-from-Fwd — DUAL-GEMM CO-RESIDENT (TF32 dh + BF16 p)
// =============================================================================
template <int MODE, bool SAVE_DH>
__device__ __forceinline__ void rec_w2b_bf16p_gate_impl(
    const CUtensorMap& tmap_dy, const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_x, const CUtensorMap& tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dh_f32, float* __restrict__ dp_f32,
    uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out,
    int M, int H, int K) {
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int P1_A_ELEMS = BM * BK;
  constexpr int P1_B_SUB = BK * 32;
  constexpr int P1_STAGE_ELEMS = P1_A_ELEMS + 2 * P1_B_SUB;
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(float);
  constexpr int P2_A_ELEMS = BM * BK;
  constexpr int P2_B_ELEMS = BK * BN;
  constexpr int P2_STAGE_ELEMS = P2_A_ELEMS + 2 * P2_B_ELEMS;
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int DH_BYTES = BM * BN * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  uint8_t* p_smem = smem_raw + DH_BYTES;
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P1_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;
  const int num_k = K / BK;

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar[2], 1);
    mbarrier_init(&mbar[3], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);

  // ---- PHASE 1: Exact TF32 TMA dy @ W2 -> smem_dh [64x64] ----
  {
    float* p1_base = reinterpret_cast<float*>(p_smem);
    if (tid == 0 && num_k > 0) {
      float* s_a = p1_base;
      float* s_b = s_a + P1_A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_a, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_b, &tmap_w2, &mbar[0], n0, 0);
      tma_load_2d(s_b + P1_B_SUB, &tmap_w2, &mbar[0], n0 + 32, 0);
    }

    float acc[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      }

    const int a_col_off = (lane & 16) ? 4 : 0;
    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k) {
        const int ns = kn & 1;
        float* ns_a = p1_base + ns * P1_STAGE_ELEMS;
        float* ns_b = ns_a + P1_A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(ns_a, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(ns_b, &tmap_w2, &mbar[ns], n0, kn * BK);
        tma_load_2d(ns_b + P1_B_SUB, &tmap_w2, &mbar[ns], n0 + 32, kn * BK);
      }

      mbarrier_try_wait_parity(&mbar[st], ph);
      const float* s_a = p1_base + st * P1_STAGE_ELEMS;
      const float* s_b = s_a + P1_A_ELEMS;

      #pragma unroll
      for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
        const int ks = ks_idx * 8;
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz128_f32_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
          fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
          fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
        }
        const int k0 = ks + tid4;
        const int k1 = ks + 4 + tid4;
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          const int n_loc = warp_n * WN + ni * 8 + gid;
          const int sb = n_loc >> 5;
          const int nc = n_loc & 31;
          const float* s_b_sub = s_b + sb * P1_B_SUB;
          const uint32_t b0 = cvt_rna_tf32(__float_as_uint(s_b_sub[k0 * 32 + swiz128_f32_col(k0, nc)]));
          const uint32_t b1 = cvt_rna_tf32(__float_as_uint(s_b_sub[k1 * 32 + swiz128_f32_col(k1, nc)]));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k8_tf32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
  __syncthreads();

  if constexpr (MODE == 0 && SAVE_DH) {
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    const int n0_vec = n0 >> 2;
    float4* dh_out4 = reinterpret_cast<float4*>(dh_f32);
    #pragma unroll
    for (int r = r_start; r < BM; r += 8) {
      const int row = m0 + r;
      if (row < M) {
        const float4 v = *reinterpret_cast<const float4*>(&smem_dh[r * BN + cv * 4]);
        st_cs_f4(dh_out4 + static_cast<int64_t>(row) * h_stride4 + n0_vec + cv, v);
      }
    }
  }

  // ---- PHASE 2: BF16 TMA x_hat_bf16 @ W1_bf16^T -> acc_pv, acc_pg ----
  uint16_t* p2_base = reinterpret_cast<uint16_t*>(p_smem);
  if (tid == 0 && num_k > 0) {
    uint16_t* s_x = p2_base;
    uint16_t* s_bv = s_x + P2_A_ELEMS;
    uint16_t* s_bg = s_bv + P2_B_ELEMS;
    mbarrier_arrive_expect_tx(&mbar[2], P2_STAGE_BYTES);
    tma_load_2d(s_x, &tmap_x, &mbar[2], 0, m0);
    tma_load_2d(s_bv, &tmap_w1, &mbar[2], n0, 0);
    tma_load_2d(s_bg, &tmap_w1, &mbar[2], H + n0, 0);
  }

  if constexpr (MODE == 1) {
    if (prior_f32 != nullptr) {
      const int pr = tid >> 1;
      const int pc = (tid & 1) * 32;
      const int row = m0 + pr;
      if (row < M) {
        const int64_t p_stride_f = static_cast<int64_t>(H) * 2;
        prefetch_l2(prior_f32 + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
        prefetch_l2(prior_f32 + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
      }
    }
  }

  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int a_col_bf = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k) {
      const int ns = kn & 1;
      uint16_t* ns_x = p2_base + ns * P2_STAGE_ELEMS;
      uint16_t* ns_bv = ns_x + P2_A_ELEMS;
      uint16_t* ns_bg = ns_bv + P2_B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(ns_x, &tmap_x, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(ns_bv, &tmap_w1, &mbar[2 + ns], n0, kn * BK);
      tma_load_2d(ns_bg, &tmap_w1, &mbar[2 + ns], H + n0, kn * BK);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const uint16_t* s_x = p2_base + st * P2_STAGE_ELEMS;
    const uint16_t* s_bv = s_x + P2_A_ELEMS;
    const uint16_t* s_bg = s_bv + P2_B_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks + a_col_bf);
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK + c));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_trans_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BN + bc));
        ldmatrix_x4_trans_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BN + bc));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_pv[mi][ni2][0], acc_pv[mi][ni2][1], acc_pv[mi][ni2][2], acc_pv[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_pv[mi][ni2 + 1][0], acc_pv[mi][ni2 + 1][1], acc_pv[mi][ni2 + 1][2], acc_pv[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv2, bv3);
          mma_m16n8k16_bf16(acc_pg[mi][ni2][0], acc_pg[mi][ni2][1], acc_pg[mi][ni2][2], acc_pg[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_pg[mi][ni2 + 1][0], acc_pg[mi][ni2 + 1][1], acc_pg[mi][ni2 + 1][2], acc_pg[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  constexpr int EP_ROWS = 32;
  constexpr int EP_STRIDE = BN + 4;
  float* ep_dv = reinterpret_cast<float*>(p_smem);
  float* ep_dg = ep_dv + EP_ROWS * EP_STRIDE;

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* prior_in4 = reinterpret_cast<const float4*>(prior_f32);
  float4* dp_out4 = reinterpret_cast<float4*>(dp_f32);
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);

  float4 sum_dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sum_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (warp_m == half) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
        const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = mi * 16 + gid;
          const int rl1 = rl0 + 8;
          const int r0 = half * 32 + rl0;
          const int r1 = half * 32 + rl1;
          const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN + c0]);
          const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN + c0]);

          const float s00 = sigmoid_f32(acc_pg[mi][ni][0] + bg.x);
          const float s01 = sigmoid_f32(acc_pg[mi][ni][1] + bg.y);
          const float s10 = sigmoid_f32(acc_pg[mi][ni][2] + bg.x);
          const float s11 = sigmoid_f32(acc_pg[mi][ni][3] + bg.y);
          const float dv00 = dh0.x * s00, dv01 = dh0.y * s01;
          const float dv10 = dh1.x * s10, dv11 = dh1.y * s11;
          const float dg00 = dv00 * (acc_pv[mi][ni][0] + bv.x) * (1.0f - s00);
          const float dg01 = dv01 * (acc_pv[mi][ni][1] + bv.y) * (1.0f - s01);
          const float dg10 = dv10 * (acc_pv[mi][ni][2] + bv.x) * (1.0f - s10);
          const float dg11 = dv11 * (acc_pv[mi][ni][3] + bv.y) * (1.0f - s11);

          *reinterpret_cast<float2*>(&ep_dv[rl0 * EP_STRIDE + c0]) = make_float2(dv00, dv01);
          *reinterpret_cast<float2*>(&ep_dv[rl1 * EP_STRIDE + c0]) = make_float2(dv10, dv11);
          *reinterpret_cast<float2*>(&ep_dg[rl0 * EP_STRIDE + c0]) = make_float2(dg00, dg01);
          *reinterpret_cast<float2*>(&ep_dg[rl1 * EP_STRIDE + c0]) = make_float2(dg10, dg11);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 32 + r;
      if (row < M) {
        float4 dv = *reinterpret_cast<const float4*>(&ep_dv[r * EP_STRIDE + cv * 4]);
        float4 dg = *reinterpret_cast<const float4*>(&ep_dg[r * EP_STRIDE + cv * 4]);
        const int64_t p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
        if constexpr (MODE == 1) {
          if (prior_in4 != nullptr) {
            const float4 pv = ld_cs_f4(prior_in4 + p_idx);
            const float4 pg = ld_cs_f4(prior_in4 + p_idx + h_stride4);
            dv.x += pv.x; dv.y += pv.y; dv.z += pv.z; dv.w += pv.w;
            dg.x += pg.x; dg.y += pg.y; dg.z += pg.z; dg.w += pg.w;
          }
          sum_dv.x += dv.x; sum_dv.y += dv.y; sum_dv.z += dv.z; sum_dv.w += dv.w;
          sum_dg.x += dg.x; sum_dg.y += dg.y; sum_dg.z += dg.z; sum_dg.w += dg.w;
        }
        dp_out4[p_idx] = dv;
        dp_out4[p_idx + h_stride4] = dg;
        st_cs_u2(dp_bf16_u2 + p_idx, pack_f4_to_bf16_u2(dv));
        st_cs_u2(dp_bf16_u2 + p_idx + h_stride4, pack_f4_to_bf16_u2(dg));
      }
    }
    if (half == 0) __syncthreads();
  }

  if constexpr (MODE == 1) {
    __syncthreads();
    float4* red_v = reinterpret_cast<float4*>(smem_raw);
    float4* red_g = red_v + 8 * 16;
    red_v[r_start * 16 + cv] = sum_dv;
    red_g[r_start * 16 + cv] = sum_dg;
    __syncthreads();
    if (tid < BN) {
      const float* rv = reinterpret_cast<const float*>(red_v);
      const float* rg = reinterpret_cast<const float*>(red_g);
      float tv = 0.0f, tg = 0.0f;
      #pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        tv += rv[rr * BN + tid];
        tg += rg[rr * BN + tid];
      }
      atomicAdd(&db1_out[n0 + tid], tv);
      atomicAdd(&db1_out[H + n0 + tid], tg);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_b1_savedh_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, float* __restrict__ dh_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_bf16p_gate_impl<0, true>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, dh_f32, dp_f32, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_b1_nodh_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_bf16p_gate_impl<0, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, nullptr, dp_f32, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_impl<1, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f32, nullptr, dp_f32, dp_bf16, db1_out, M, H, K);
}

// =============================================================================
// FAMILY 3B & 4B: Edge-FFN B1 & B2-from-Fwd — ZERO-ERROR EXACT-TF32 DUAL-GEMM!
//   Phase 1: Exact TF32 TMA dy @ W2 -> smem_dh [64x64] (16 KB)
//   Phase 2: Exact TF32 TMA (x * rstd * gamma) @ W1_f32^T (BK=32, 2 stages = 48 KB)
//   Total SMEM = 64 KB! exact match, zero extra VRAM!
// =============================================================================
template <int MODE, bool SAVE_DH>
__device__ __forceinline__ void rec_w2b_tf32p_gate_impl(
    const CUtensorMap& tmap_dy, const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_x, const CUtensorMap& tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dh_f32, float* __restrict__ dp_f32,
    uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out,
    int M, int H, int K) {
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int P1_A_ELEMS = BM * BK;
  constexpr int P1_B_SUB = BK * 32;
  constexpr int P1_STAGE_ELEMS = P1_A_ELEMS + 2 * P1_B_SUB;
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(float);
  constexpr int P2_A_ELEMS = BM * BK;
  constexpr int P2_B_ELEMS = BN * BK;
  constexpr int P2_STAGE_ELEMS = P2_A_ELEMS + 2 * P2_B_ELEMS;
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(float);
  constexpr int DH_BYTES = BM * BN * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  float* p_smem = reinterpret_cast<float*>(smem_raw + DH_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P2_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;
  const int num_k = K / BK;

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar[2], 1);
    mbarrier_init(&mbar[3], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;

  // ---- PHASE 1: Exact TF32 TMA dy @ W2 -> smem_dh [64x64] ----
  {
    if (tid == 0 && num_k > 0) {
      float* s_a = p_smem;
      float* s_b = s_a + P1_A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_a, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_b, &tmap_w2, &mbar[0], n0, 0);
      tma_load_2d(s_b + P1_B_SUB, &tmap_w2, &mbar[0], n0 + 32, 0);
    }

    float acc[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      }

    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k) {
        const int ns = kn & 1;
        float* ns_a = p_smem + ns * P1_STAGE_ELEMS;
        float* ns_b = ns_a + P1_A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(ns_a, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(ns_b, &tmap_w2, &mbar[ns], n0, kn * BK);
        tma_load_2d(ns_b + P1_B_SUB, &tmap_w2, &mbar[ns], n0 + 32, kn * BK);
      }

      mbarrier_try_wait_parity(&mbar[st], ph);
      const float* s_a = p_smem + st * P1_STAGE_ELEMS;
      const float* s_b = s_a + P1_A_ELEMS;

      #pragma unroll
      for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
        const int ks = ks_idx * 8;
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz128_f32_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
          fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
          fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
        }
        const int k0 = ks + tid4;
        const int k1 = ks + 4 + tid4;
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          const int n_loc = warp_n * WN + ni * 8 + gid;
          const int sb = n_loc >> 5;
          const int nc = n_loc & 31;
          const float* s_b_sub = s_b + sb * P1_B_SUB;
          const uint32_t b0 = cvt_rna_tf32(__float_as_uint(s_b_sub[k0 * 32 + swiz128_f32_col(k0, nc)]));
          const uint32_t b1 = cvt_rna_tf32(__float_as_uint(s_b_sub[k1 * 32 + swiz128_f32_col(k1, nc)]));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k8_tf32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
  __syncthreads();

  if constexpr (MODE == 0 && SAVE_DH) {
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    const int n0_vec = n0 >> 2;
    float4* dh_out4 = reinterpret_cast<float4*>(dh_f32);
    #pragma unroll
    for (int r = r_start; r < BM; r += 8) {
      const int row = m0 + r;
      if (row < M) {
        const float4 v = *reinterpret_cast<const float4*>(&smem_dh[r * BN + cv * 4]);
        st_cs_f4(dh_out4 + static_cast<int64_t>(row) * h_stride4 + n0_vec + cv, v);
      }
    }
  }

  // ---- PHASE 2: Exact TF32 TMA (x * rstd * gamma) @ W1_f32^T ----
  if (tid == 0 && num_k > 0) {
    float* s_x = p_smem;
    float* s_bv = s_x + P2_A_ELEMS;
    float* s_bg = s_bv + P2_B_ELEMS;
    mbarrier_arrive_expect_tx(&mbar[2], P2_STAGE_BYTES);
    tma_load_2d(s_x, &tmap_x, &mbar[2], 0, m0);
    tma_load_2d(s_bv, &tmap_w1, &mbar[2], 0, n0);
    tma_load_2d(s_bg, &tmap_w1, &mbar[2], 0, H + n0);
  }

  if constexpr (MODE == 1) {
    if (prior_f32 != nullptr) {
      const int pr = tid >> 1;
      const int pc = (tid & 1) * 32;
      const int row = m0 + pr;
      if (row < M) {
        const int64_t p_stride_f = static_cast<int64_t>(H) * 2;
        prefetch_l2(prior_f32 + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
        prefetch_l2(prior_f32 + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
      }
    }
  }

  float rstd_0[M_ITERS], rstd_1[M_ITERS];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int gr0 = m0 + warp_m * WM + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    rstd_0[mi] = (gr0 < M) ? __ldg(&rstd[gr0]) : 0.0f;
    rstd_1[mi] = (gr1 < M) ? __ldg(&rstd[gr1]) : 0.0f;
  }

  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k) {
      const int ns = kn & 1;
      float* ns_x = p_smem + ns * P2_STAGE_ELEMS;
      float* ns_bv = ns_x + P2_A_ELEMS;
      float* ns_bg = ns_bv + P2_B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(ns_x, &tmap_x, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(ns_bv, &tmap_w1, &mbar[2 + ns], kn * BK, n0);
      tma_load_2d(ns_bg, &tmap_w1, &mbar[2 + ns], kn * BK, H + n0);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const float* s_x = p_smem + st * P2_STAGE_ELEMS;
    const float* s_bv = s_x + P2_A_ELEMS;
    const float* s_bg = s_bv + P2_B_ELEMS;

    #pragma unroll
    for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
      const int ks = ks_idx * 8;
      const float g_lo = __ldg(&gamma[kt * BK + ks + tid4]);
      const float g_hi = __ldg(&gamma[kt * BK + ks + 4 + tid4]);
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz128_f32_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK + c));
        fx[mi][0] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][0]) * rstd_0[mi] * g_lo));
        fx[mi][1] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][1]) * rstd_1[mi] * g_lo));
        fx[mi][2] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][2]) * rstd_0[mi] * g_hi));
        fx[mi][3] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][3]) * rstd_1[mi] * g_hi));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = b_row_off + ni2 * 8;
        const int bc = swiz128_f32_col(br, ks + b_col_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BK + bc));
        bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
        ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
        bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc_pv[mi][ni2][0], acc_pv[mi][ni2][1], acc_pv[mi][ni2][2], acc_pv[mi][ni2][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv0, bv1);
          mma_m16n8k8_tf32(acc_pv[mi][ni2 + 1][0], acc_pv[mi][ni2 + 1][1], acc_pv[mi][ni2 + 1][2], acc_pv[mi][ni2 + 1][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv2, bv3);
          mma_m16n8k8_tf32(acc_pg[mi][ni2][0], acc_pg[mi][ni2][1], acc_pg[mi][ni2][2], acc_pg[mi][ni2][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg0, bg1);
          mma_m16n8k8_tf32(acc_pg[mi][ni2 + 1][0], acc_pg[mi][ni2 + 1][1], acc_pg[mi][ni2 + 1][2], acc_pg[mi][ni2 + 1][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  constexpr int EP_STRIDE = BN + 4;
  float* ep_dv = p_smem;
  float* ep_dg = ep_dv + BM * EP_STRIDE;

  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN + c0]);
      const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN + c0]);

      const float s00 = sigmoid_f32(acc_pg[mi][ni][0] + bg.x);
      const float s01 = sigmoid_f32(acc_pg[mi][ni][1] + bg.y);
      const float s10 = sigmoid_f32(acc_pg[mi][ni][2] + bg.x);
      const float s11 = sigmoid_f32(acc_pg[mi][ni][3] + bg.y);
      const float dv00 = dh0.x * s00, dv01 = dh0.y * s01;
      const float dv10 = dh1.x * s10, dv11 = dh1.y * s11;
      const float dg00 = dv00 * (acc_pv[mi][ni][0] + bv.x) * (1.0f - s00);
      const float dg01 = dv01 * (acc_pv[mi][ni][1] + bv.y) * (1.0f - s01);
      const float dg10 = dv10 * (acc_pv[mi][ni][2] + bv.x) * (1.0f - s10);
      const float dg11 = dv11 * (acc_pv[mi][ni][3] + bv.y) * (1.0f - s11);

      *reinterpret_cast<float2*>(&ep_dv[r0 * EP_STRIDE + c0]) = make_float2(dv00, dv01);
      *reinterpret_cast<float2*>(&ep_dv[r1 * EP_STRIDE + c0]) = make_float2(dv10, dv11);
      *reinterpret_cast<float2*>(&ep_dg[r0 * EP_STRIDE + c0]) = make_float2(dg00, dg01);
      *reinterpret_cast<float2*>(&ep_dg[r1 * EP_STRIDE + c0]) = make_float2(dg10, dg11);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* prior_in4 = reinterpret_cast<const float4*>(prior_f32);
  float4* dp_out4 = reinterpret_cast<float4*>(dp_f32);
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);

  float4 sum_dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sum_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int r = r_start; r < BM; r += 8) {
    const int row = m0 + r;
    if (row < M) {
      float4 dv = *reinterpret_cast<const float4*>(&ep_dv[r * EP_STRIDE + cv * 4]);
      float4 dg = *reinterpret_cast<const float4*>(&ep_dg[r * EP_STRIDE + cv * 4]);
      const int64_t p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
      if constexpr (MODE == 1) {
        if (prior_in4 != nullptr) {
          const float4 pv = ld_cs_f4(prior_in4 + p_idx);
          const float4 pg = ld_cs_f4(prior_in4 + p_idx + h_stride4);
          dv.x += pv.x; dv.y += pv.y; dv.z += pv.z; dv.w += pv.w;
          dg.x += pg.x; dg.y += pg.y; dg.z += pg.z; dg.w += pg.w;
        }
        sum_dv.x += dv.x; sum_dv.y += dv.y; sum_dv.z += dv.z; sum_dv.w += dv.w;
        sum_dg.x += dg.x; sum_dg.y += dg.y; sum_dg.z += dg.z; sum_dg.w += dg.w;
      }
      dp_out4[p_idx] = dv;
      dp_out4[p_idx + h_stride4] = dg;
      st_cs_u2(dp_bf16_u2 + p_idx, pack_f4_to_bf16_u2(dv));
      st_cs_u2(dp_bf16_u2 + p_idx + h_stride4, pack_f4_to_bf16_u2(dg));
    }
  }

  if constexpr (MODE == 1) {
    __syncthreads();
    float4* red_v = reinterpret_cast<float4*>(smem_raw);
    float4* red_g = red_v + 8 * 16;
    red_v[r_start * 16 + cv] = sum_dv;
    red_g[r_start * 16 + cv] = sum_dg;
    __syncthreads();
    if (tid < BN) {
      const float* rv = reinterpret_cast<const float*>(red_v);
      const float* rg = reinterpret_cast<const float*>(red_g);
      float tv = 0.0f, tg = 0.0f;
      #pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        tv += rv[rr * BN + tid];
        tg += rg[rr * BN + tid];
      }
      atomicAdd(&db1_out[n0 + tid], tv);
      atomicAdd(&db1_out[H + n0 + tid], tg);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 1) void sm120_rec_w2b_tf32p_gate_b1_savedh_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, float* __restrict__ dh_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_tf32p_gate_impl<0, true>(tmap_dy, tmap_w2, tmap_x, tmap_w1, rstd, gamma, b1, nullptr, dh_f32, dp_f32, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 1) void sm120_rec_w2b_tf32p_gate_b1_nodh_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_tf32p_gate_impl<0, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, rstd, gamma, b1, nullptr, nullptr, dp_f32, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 1) void sm120_rec_w2b_tf32p_gate_bwd_accum_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_tf32p_gate_impl<1, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, rstd, gamma, b1, prior_f32, nullptr, dp_f32, dp_bf16, db1_out, M, H, K);
}

// =============================================================================
// V2 OPTIMIZED KERNELS:
//   1. Fwd-NoP 128x64 (256t = 8 warps, BK=16 STAGES=3 = 48 KB -> 2 CTAs/SM = 16 warps/SM!)
//      and 128x64 (256t, BK=32 STAGES=2 = 64 KB, 1 CTA/SM)
//   2. B1 & B2-Fwd BF16p with ALL-64-ROW epilogue (overwrites smem_dh after reg load)
//      + 2-row unrolled prior loads (double-pumped HBM reads!)
//   3. Exact-TF32 2-CTA/SM kernels using BK=16 (40-42 KB SMEM -> 2x occupancy!)
// =============================================================================

template <int BK, int STAGES, bool EMIT_MXFP8 = false>
__device__ __forceinline__ void rec_tf32_w1_swiglu_fwd_nop_128x64_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int H, int K,
    uint8_t* __restrict__ h_fp8 = nullptr, uint8_t* __restrict__ h_sf = nullptr) {
  constexpr int BM = 128, BN_HALF = 64;
  constexpr int WARPS_M = 4, WARPS_N = 2;
  constexpr int NUM_THREADS = 256;
  constexpr int WM = BM / WARPS_M; // 32
  constexpr int WN = BN_HALF / WARPS_N; // 32
  constexpr int M_ITERS = WM / 16; // 2
  constexpr int N_ITERS = WN / 8;  // 4
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN_HALF * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN_HALF;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        float* s_a = smem_base + s * STAGE_ELEMS;
        float* s_bv = s_a + A_ELEMS;
        float* s_bg = s_bv + B_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        tma_load_2d(s_bv, &tmap_b, &mbar[s], s * BK, n0);
        tma_load_2d(s_bg, &tmap_b, &mbar[s], s * BK, H + n0);
      }
    }
  }

  float acc_v[M_ITERS][N_ITERS][4];
  float acc_g[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_v[mi][ni][0] = 0.0f; acc_v[mi][ni][1] = 0.0f; acc_v[mi][ni][2] = 0.0f; acc_v[mi][ni][3] = 0.0f;
      acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f; acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;
  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  constexpr int KS_STEPS = BK / 8;
  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      float* ns_a = smem_base + ns * STAGE_ELEMS;
      float* ns_bv = ns_a + A_ELEMS;
      float* ns_bg = ns_bv + B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      tma_load_2d(ns_bv, &tmap_b, &mbar[ns], k_next * BK, n0);
      tma_load_2d(ns_bg, &tmap_b, &mbar[ns], k_next * BK, H + n0);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const float* s_a = smem_base + stage * STAGE_ELEMS;
    const float* s_bv = s_a + A_ELEMS;
    const float* s_bg = s_bv + B_ELEMS;

    #pragma unroll
    for (int ks_idx = 0; ks_idx < KS_STEPS; ++ks_idx) {
      const int ks = ks_idx * 8;
      uint32_t fa[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = (BK == 32) ? swiz128_f32_col(r, ks + a_col_off)
                                 : swiz64_f32_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
        fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
        fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
      }

      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = b_row_off + ni2 * 8;
        const int bc = (BK == 32) ? swiz128_f32_col(br, ks + b_col_off)
                                  : swiz64_f32_col(br, ks + b_col_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BK + bc));
        bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
        ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
        bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc_v[mi][ni2][0], acc_v[mi][ni2][1], acc_v[mi][ni2][2], acc_v[mi][ni2][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bv0, bv1);
          mma_m16n8k8_tf32(acc_v[mi][ni2 + 1][0], acc_v[mi][ni2 + 1][1], acc_v[mi][ni2 + 1][2], acc_v[mi][ni2 + 1][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bv2, bv3);
          mma_m16n8k8_tf32(acc_g[mi][ni2][0], acc_g[mi][ni2][1], acc_g[mi][ni2][2], acc_g[mi][ni2][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bg0, bg1);
          mma_m16n8k8_tf32(acc_g[mi][ni2 + 1][0], acc_g[mi][ni2 + 1][1], acc_g[mi][ni2 + 1][2], acc_g[mi][ni2 + 1][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_h = smem_base; // 128 * 68 * 4 = 34.8 KB <= 48 KB!
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float h00 = (acc_v[mi][ni][0] + bv.x) * sigmoid_f32(acc_g[mi][ni][0] + bg.x);
      const float h01 = (acc_v[mi][ni][1] + bv.y) * sigmoid_f32(acc_g[mi][ni][1] + bg.y);
      const float h10 = (acc_v[mi][ni][2] + bv.x) * sigmoid_f32(acc_g[mi][ni][2] + bg.x);
      const float h11 = (acc_v[mi][ni][3] + bv.y) * sigmoid_f32(acc_g[mi][ni][3] + bg.y);
      *reinterpret_cast<float2*>(&ep_h[r0 * EP_STRIDE + c0]) = make_float2(h00, h01);
      *reinterpret_cast<float2*>(&ep_h[r1 * EP_STRIDE + c0]) = make_float2(h10, h11);
    }
  }
  __syncthreads();

  constexpr int VEC_COLS = BN_HALF / 4; // 16
  constexpr int ROW_STRIDE = NUM_THREADS / VEC_COLS; // 16
  const int cv = tid & (VEC_COLS - 1);
  const int r_start = tid / VEC_COLS;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* h_out4 = reinterpret_cast<float4*>(h_f32);
  uint2* h_bf16_u2 = reinterpret_cast<uint2*>(h_bf16);

  #pragma unroll
  for (int r = r_start; r < BM; r += ROW_STRIDE) {
    const int row = m0 + r;
    if (row < M) {
      const float4 hh = *reinterpret_cast<const float4*>(&ep_h[r * EP_STRIDE + cv * 4]);
      const int64_t h_row = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
      h_out4[h_row] = hh;
      if constexpr (!EMIT_MXFP8) {
        st_cs_u2(h_bf16_u2 + h_row, pack_f4_to_bf16_u2(hh));
      }
    }
  }
  if constexpr (EMIT_MXFP8) {
    const int kblk = tid >> 7;
    const int k_half = (tid >> 6) & 1;
    const int col = tid & 63;
    const int k64 = (m0 >> 6) + kblk;
    const int M_pad64 = (M + 63) & ~63;
    if (k64 * 64 < M_pad64) {
      quant_store_32rows_f32_smem(
          ep_h, EP_STRIDE, kblk * 64 + k_half * 32, m0, M, col,
          k64, k_half, n0 + col, H, h_fp8, h_sf);
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void sm120_rec_tf32_w1_swiglu_fwd_nop_128x64_bk16_s3_mxfp8(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint8_t* __restrict__ h_fp8, uint8_t* __restrict__ h_sf,
    int M, int H, int K) {
  rec_tf32_w1_swiglu_fwd_nop_128x64_impl<16, 3, true>(tmap_a, tmap_b, b1, h_f32, nullptr, M, H, K, h_fp8, h_sf);
}

extern "C" __global__ __launch_bounds__(256, 2) void sm120_rec_tf32_w1_swiglu_fwd_nop_128x64_bk16_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int H, int K) {
  rec_tf32_w1_swiglu_fwd_nop_128x64_impl<16, 3>(tmap_a, tmap_b, b1, h_f32, h_bf16, M, H, K);
}

extern "C" __global__ __launch_bounds__(256, 1) void sm120_rec_tf32_w1_swiglu_fwd_nop_128x64_bk32_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int H, int K) {
  rec_tf32_w1_swiglu_fwd_nop_128x64_impl<32, 2>(tmap_a, tmap_b, b1, h_f32, h_bf16, M, H, K);
}

// =============================================================================
// V2: B1 & B2-Fwd BF16p with ALL-64-ROW EPILOGUE + 2-ROW DOUBLE-PUMPED PRIOR LOADS!
//   Also tests 2-CTA/SM Exact-TF32 B1 & B2-Fwd using BK=16 (40 KB SMEM -> 2x occ!)
// =============================================================================
template <int MODE, bool SAVE_DH, int DP_OUT_MODE = 0, int PRIOR_MODE = 0, bool EMIT_MXFP8 = false>
__device__ __forceinline__ void rec_w2b_bf16p_gate_v2_impl(
    const CUtensorMap& tmap_dy, const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_x, const CUtensorMap& tmap_w1,
    const float* __restrict__ b1, const void* __restrict__ prior_data,
    const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dh_f32, void* __restrict__ dp_out,
    uint8_t* __restrict__ dp_scale,
    uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out,
    int M, int H, int K,
    uint8_t* __restrict__ dp_fp8 = nullptr, uint8_t* __restrict__ dp_sf = nullptr) {
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int P1_A_ELEMS = BM * BK;
  constexpr int P1_B_SUB = BK * 32;
  constexpr int P1_STAGE_ELEMS = P1_A_ELEMS + 2 * P1_B_SUB; // 16 KB
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(float);
  constexpr int P2_A_ELEMS = BM * BK;
  constexpr int P2_B_ELEMS = BK * BN;
  constexpr int P2_STAGE_ELEMS = P2_A_ELEMS + 2 * P2_B_ELEMS; // 12 KB
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int DH_BYTES = BM * BN * sizeof(float); // 16 KB

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  uint8_t* p_smem = smem_raw + DH_BYTES;
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P1_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;
  const int num_k = K / BK;

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar[2], 1);
    mbarrier_init(&mbar[3], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);

  // ---- PHASE 1: Exact TF32 TMA dy @ W2 -> smem_dh [64x64] (double-buffered fa!) ----
  {
    float* p1_base = reinterpret_cast<float*>(p_smem);
    if (tid == 0 && num_k > 0) {
      float* s_a = p1_base;
      float* s_b = s_a + P1_A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_a, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_b, &tmap_w2, &mbar[0], n0, 0);
      tma_load_2d(s_b + P1_B_SUB, &tmap_w2, &mbar[0], n0 + 32, 0);
    }

    float acc[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      }

    const int a_col_off = (lane & 16) ? 4 : 0;
    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k) {
        const int ns = kn & 1;
        float* ns_a = p1_base + ns * P1_STAGE_ELEMS;
        float* ns_b = ns_a + P1_A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(ns_a, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(ns_b, &tmap_w2, &mbar[ns], n0, kn * BK);
        tma_load_2d(ns_b + P1_B_SUB, &tmap_w2, &mbar[ns], n0 + 32, kn * BK);
      }

      mbarrier_try_wait_parity(&mbar[st], ph);
      const float* s_a = p1_base + st * P1_STAGE_ELEMS;
      const float* s_b = s_a + P1_A_ELEMS;

      uint32_t fa[2][M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz128_f32_col(r, a_col_off);
        ldmatrix_x4_u32(fa[0][mi][0], fa[0][mi][1], fa[0][mi][2], fa[0][mi][3], smem_u32addr(s_a + r * BK + c));
        fa[0][mi][0] = cvt_rna_tf32(fa[0][mi][0]); fa[0][mi][1] = cvt_rna_tf32(fa[0][mi][1]);
        fa[0][mi][2] = cvt_rna_tf32(fa[0][mi][2]); fa[0][mi][3] = cvt_rna_tf32(fa[0][mi][3]);
      }

      #pragma unroll
      for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
        const int ks = ks_idx * 8;
        const int cur = ks_idx & 1;
        const int nxt = cur ^ 1;
        if (ks_idx < 3) {
          const int ks_n = (ks_idx + 1) * 8;
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r = a_row_off + mi * 16;
            const int c = swiz128_f32_col(r, ks_n + a_col_off);
            ldmatrix_x4_u32(fa[nxt][mi][0], fa[nxt][mi][1], fa[nxt][mi][2], fa[nxt][mi][3], smem_u32addr(s_a + r * BK + c));
            fa[nxt][mi][0] = cvt_rna_tf32(fa[nxt][mi][0]); fa[nxt][mi][1] = cvt_rna_tf32(fa[nxt][mi][1]);
            fa[nxt][mi][2] = cvt_rna_tf32(fa[nxt][mi][2]); fa[nxt][mi][3] = cvt_rna_tf32(fa[nxt][mi][3]);
          }
        }
        const int k0 = ks + tid4;
        const int k1 = ks + 4 + tid4;
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          const int n_loc = warp_n * WN + ni * 8 + gid;
          const int sb = n_loc >> 5;
          const int nc = n_loc & 31;
          const float* s_b_sub = s_b + sb * P1_B_SUB;
          const uint32_t b0 = cvt_rna_tf32(__float_as_uint(s_b_sub[k0 * 32 + swiz128_f32_col(k0, nc)]));
          const uint32_t b1 = cvt_rna_tf32(__float_as_uint(s_b_sub[k1 * 32 + swiz128_f32_col(k1, nc)]));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k8_tf32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], b0, b1);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    // Issue Phase 2 kt=0 TMA IMMEDIATELY while warps write smem_dh! (p_smem is already free after __syncthreads!)
    uint16_t* p2_base = reinterpret_cast<uint16_t*>(p_smem);
    if (tid == 0 && num_k > 0) {
      uint16_t* s_x = p2_base;
      uint16_t* s_bv = s_x + P2_A_ELEMS;
      uint16_t* s_bg = s_bv + P2_B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2], P2_STAGE_BYTES);
      tma_load_2d(s_x, &tmap_x, &mbar[2], 0, m0);
      tma_load_2d(s_bv, &tmap_w1, &mbar[2], n0, 0);
      tma_load_2d(s_bg, &tmap_w1, &mbar[2], H + n0, 0);
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }

  if constexpr (MODE == 0 && SAVE_DH) {
    __syncthreads();
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    const int n0_vec = n0 >> 2;
    float4* dh_out4 = reinterpret_cast<float4*>(dh_f32);
    #pragma unroll
    for (int r = r_start; r < BM; r += 8) {
      const int row = m0 + r;
      if (row < M) {
        const float4 v = *reinterpret_cast<const float4*>(&smem_dh[r * BN + cv * 4]);
        st_cs_f4(dh_out4 + static_cast<int64_t>(row) * h_stride4 + n0_vec + cv, v);
      }
    }
  }

  // Prefetch prior_f32 into L2 during Phase 2!
  if constexpr (MODE == 1) {
    if (prior_data != nullptr && PRIOR_MODE == 0) {
      const int pr = tid >> 1;
      const int pc = (tid & 1) * 32;
      const int row = m0 + pr;
      if (row < M) {
        const int64_t p_stride_f = static_cast<int64_t>(H) * 2;
        prefetch_l2(reinterpret_cast<const float*>(prior_data) + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
        prefetch_l2(reinterpret_cast<const float*>(prior_data) + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
      }
    }
  }

  // ---- PHASE 2: BF16 TMA x_hat_bf16 @ W1_bf16^T -> acc_pv, acc_pg ----
  uint16_t* p2_base = reinterpret_cast<uint16_t*>(p_smem);
  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int a_col_bf = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k) {
      const int ns = kn & 1;
      uint16_t* ns_x = p2_base + ns * P2_STAGE_ELEMS;
      uint16_t* ns_bv = ns_x + P2_A_ELEMS;
      uint16_t* ns_bg = ns_bv + P2_B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(ns_x, &tmap_x, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(ns_bv, &tmap_w1, &mbar[2 + ns], n0, kn * BK);
      tma_load_2d(ns_bg, &tmap_w1, &mbar[2 + ns], H + n0, kn * BK);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const uint16_t* s_x = p2_base + st * P2_STAGE_ELEMS;
    const uint16_t* s_bv = s_x + P2_A_ELEMS;
    const uint16_t* s_bg = s_bv + P2_B_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks + a_col_bf);
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK + c));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_trans_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BN + bc));
        ldmatrix_x4_trans_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BN + bc));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_pv[mi][ni2][0], acc_pv[mi][ni2][1], acc_pv[mi][ni2][2], acc_pv[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_pv[mi][ni2 + 1][0], acc_pv[mi][ni2 + 1][1], acc_pv[mi][ni2 + 1][2], acc_pv[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv2, bv3);
          mma_m16n8k16_bf16(acc_pg[mi][ni2][0], acc_pg[mi][ni2][1], acc_pg[mi][ni2][2], acc_pg[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_pg[mi][ni2 + 1][0], acc_pg[mi][ni2 + 1][1], acc_pg[mi][ni2 + 1][2], acc_pg[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  // ALL-64-ROW REGISTER-RESIDENT GATE B1 (overwrites acc_pv/acc_pg IN-PLACE with dv/dg,
  // THEN writes ALL 64 rows to smem_raw[0..34.8KB) in ONE pass — ZERO idle warps!)
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN + c0]);
      const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN + c0]);

      const float s00 = sigmoid_f32(acc_pg[mi][ni][0] + bg.x);
      const float s01 = sigmoid_f32(acc_pg[mi][ni][1] + bg.y);
      const float s10 = sigmoid_f32(acc_pg[mi][ni][2] + bg.x);
      const float s11 = sigmoid_f32(acc_pg[mi][ni][3] + bg.y);
      const float dv00 = dh0.x * s00, dv01 = dh0.y * s01;
      const float dv10 = dh1.x * s10, dv11 = dh1.y * s11;
      acc_pg[mi][ni][0] = dv00 * (acc_pv[mi][ni][0] + bv.x) * (1.0f - s00);
      acc_pg[mi][ni][1] = dv01 * (acc_pv[mi][ni][1] + bv.y) * (1.0f - s01);
      acc_pg[mi][ni][2] = dv10 * (acc_pv[mi][ni][2] + bv.x) * (1.0f - s10);
      acc_pg[mi][ni][3] = dv11 * (acc_pv[mi][ni][3] + bv.y) * (1.0f - s11);
      acc_pv[mi][ni][0] = dv00; acc_pv[mi][ni][1] = dv01;
      acc_pv[mi][ni][2] = dv10; acc_pv[mi][ni][3] = dv11;
    }
  }
  __syncthreads();

  constexpr int EP_STRIDE = BN + 4;
  float* ep_dv = reinterpret_cast<float*>(smem_raw); // 2 * 64 * 68 * 4 = 34.8 KB <= 48 KB!
  float* ep_dg = ep_dv + BM * EP_STRIDE;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_dv[r0 * EP_STRIDE + c0]) = make_float2(acc_pv[mi][ni][0], acc_pv[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_dv[r1 * EP_STRIDE + c0]) = make_float2(acc_pv[mi][ni][2], acc_pv[mi][ni][3]);
      *reinterpret_cast<float2*>(&ep_dg[r0 * EP_STRIDE + c0]) = make_float2(acc_pg[mi][ni][0], acc_pg[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_dg[r1 * EP_STRIDE + c0]) = make_float2(acc_pg[mi][ni][2], acc_pg[mi][ni][3]);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);

  float4 sum_dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sum_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  // Double-pumped 2-row global store (+ prior load in MODE=1) to saturate GDDR7!
  #pragma unroll
  for (int r = r_start; r < BM; r += 16) {
    const int row0 = m0 + r;
    const int row1 = m0 + r + 8;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);
    float4 dv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pv0, pg0, pv1, pg1;
    int64_t p_idx0 = 0, p_idx1 = 0;
    if (ok0) {
      p_idx0 = static_cast<int64_t>(row0) * p_stride4 + n0_vec + cv;
      dv0 = *reinterpret_cast<const float4*>(&ep_dv[r * EP_STRIDE + cv * 4]);
      dg0 = *reinterpret_cast<const float4*>(&ep_dg[r * EP_STRIDE + cv * 4]);
      if constexpr (MODE == 1) {
        if (prior_data != nullptr) {
          pv0 = load_act_f4<PRIOR_MODE>(prior_data, prior_scale, p_idx0);
          pg0 = load_act_f4<PRIOR_MODE>(prior_data, prior_scale, p_idx0 + h_stride4);
        } else {
          pv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          pg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    if (ok1) {
      p_idx1 = static_cast<int64_t>(row1) * p_stride4 + n0_vec + cv;
      dv1 = *reinterpret_cast<const float4*>(&ep_dv[(r + 8) * EP_STRIDE + cv * 4]);
      dg1 = *reinterpret_cast<const float4*>(&ep_dg[(r + 8) * EP_STRIDE + cv * 4]);
      if constexpr (MODE == 1) {
        if (prior_data != nullptr) {
          pv1 = load_act_f4<PRIOR_MODE>(prior_data, prior_scale, p_idx1);
          pg1 = load_act_f4<PRIOR_MODE>(prior_data, prior_scale, p_idx1 + h_stride4);
        } else {
          pv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          pg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    if (ok0) {
      if constexpr (MODE == 1) {
        dv0.x += pv0.x; dv0.y += pv0.y; dv0.z += pv0.z; dv0.w += pv0.w;
        dg0.x += pg0.x; dg0.y += pg0.y; dg0.z += pg0.z; dg0.w += pg0.w;
        sum_dv.x += dv0.x; sum_dv.y += dv0.y; sum_dv.z += dv0.z; sum_dv.w += dv0.w;
        sum_dg.x += dg0.x; sum_dg.y += dg0.y; sum_dg.z += dg0.z; sum_dg.w += dg0.w;
      }
      if constexpr (!EMIT_MXFP8) {
        st_cs_u2(dp_bf16_u2 + p_idx0, pack_f4_to_bf16_u2(dv0));
        st_cs_u2(dp_bf16_u2 + p_idx0 + h_stride4, pack_f4_to_bf16_u2(dg0));
      } else if constexpr (MODE == 1) {
        *reinterpret_cast<float4*>(&ep_dv[r * EP_STRIDE + cv * 4]) = dv0;
        *reinterpret_cast<float4*>(&ep_dg[r * EP_STRIDE + cv * 4]) = dg0;
      }
    }
    store_act_f4<DP_OUT_MODE, true>(dv0, ok0, dp_out, dp_scale, p_idx0);
    store_act_f4<DP_OUT_MODE, true>(dg0, ok0, dp_out, dp_scale, p_idx0 + h_stride4);
    if (ok1) {
      if constexpr (MODE == 1) {
        dv1.x += pv1.x; dv1.y += pv1.y; dv1.z += pv1.z; dv1.w += pv1.w;
        dg1.x += pg1.x; dg1.y += pg1.y; dg1.z += pg1.z; dg1.w += pg1.w;
        sum_dv.x += dv1.x; sum_dv.y += dv1.y; sum_dv.z += dv1.z; sum_dv.w += dv1.w;
        sum_dg.x += dg1.x; sum_dg.y += dg1.y; sum_dg.z += dg1.z; sum_dg.w += dg1.w;
      }
      if constexpr (!EMIT_MXFP8) {
        st_cs_u2(dp_bf16_u2 + p_idx1, pack_f4_to_bf16_u2(dv1));
        st_cs_u2(dp_bf16_u2 + p_idx1 + h_stride4, pack_f4_to_bf16_u2(dg1));
      } else if constexpr (MODE == 1) {
        *reinterpret_cast<float4*>(&ep_dv[(r + 8) * EP_STRIDE + cv * 4]) = dv1;
        *reinterpret_cast<float4*>(&ep_dg[(r + 8) * EP_STRIDE + cv * 4]) = dg1;
      }
    }
    store_act_f4<DP_OUT_MODE, true>(dv1, ok1, dp_out, dp_scale, p_idx1);
    store_act_f4<DP_OUT_MODE, true>(dg1, ok1, dp_out, dp_scale, p_idx1 + h_stride4);
  }

  if constexpr (EMIT_MXFP8) {
    if constexpr (MODE == 1) __syncthreads();
    const int k_half = tid >> 6;
    const int col = tid & 63;
    const int k64 = m0 >> 6;
    const int P = 2 * H;
    quant_store_32rows_f32_smem(
        ep_dv, EP_STRIDE, k_half * 32, m0, M, col, k64, k_half, n0 + col, P, dp_fp8, dp_sf);
    quant_store_32rows_f32_smem(
        ep_dg, EP_STRIDE, k_half * 32, m0, M, col, k64, k_half, H + n0 + col, P, dp_fp8, dp_sf);
  }

  if constexpr (MODE == 1) {
    __syncthreads();
    float4* red_v = reinterpret_cast<float4*>(smem_raw);
    float4* red_g = red_v + 8 * 16;
    red_v[r_start * 16 + cv] = sum_dv;
    red_g[r_start * 16 + cv] = sum_dg;
    __syncthreads();
    if (tid < BN) {
      const float* rv = reinterpret_cast<const float*>(red_v);
      const float* rg = reinterpret_cast<const float*>(red_g);
      float tv = 0.0f, tg = 0.0f;
      #pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        tv += rv[rr * BN + tid];
        tg += rg[rr * BN + tid];
      }
      atomicAdd(&db1_out[n0 + tid], tv);
      atomicAdd(&db1_out[H + n0 + tid], tg);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_b1_nodh_v2_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<0, false, 0, 0>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, nullptr, nullptr, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_v2_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<1, false, 0, 0>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f32, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_b1_nodh_v2_dp16_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1,
    void* __restrict__ dp_f16, uint8_t* __restrict__ dp_scale,
    uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<0, false, 2, 0>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, nullptr, nullptr, dp_f16, dp_scale, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_v2_q2_dp16_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const void* __restrict__ prior_f16,
    const uint8_t* __restrict__ prior_scale,
    void* __restrict__ dp_f16, uint8_t* __restrict__ dp_scale,
    uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<1, false, 2, 2>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f16, prior_scale, nullptr, dp_f16, dp_scale, dp_bf16, db1_out, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_v2_dp16_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    void* __restrict__ dp_f16, uint8_t* __restrict__ dp_scale,
    uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<1, false, 2, 0>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f32, nullptr, nullptr, dp_f16, dp_scale, dp_bf16, db1_out, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_b1_nodh_v2_64x64_mxfp8(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1,
    float* __restrict__ dp_f32, uint8_t* __restrict__ dp_fp8, uint8_t* __restrict__ dp_sf,
    int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<0, false, 0, 0, true>(
      tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, nullptr, nullptr, dp_f32, nullptr, nullptr, nullptr, M, H, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_v2_64x64_mxfp8(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint8_t* __restrict__ dp_fp8, uint8_t* __restrict__ dp_sf,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<1, false, 0, 0, true>(
      tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f32, nullptr, nullptr, dp_f32, nullptr, nullptr, db1_out, M, H, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_b1_nodh_v2_dp16_64x64_mxfp8(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1,
    void* __restrict__ dp_f16, uint8_t* __restrict__ dp_scale,
    uint8_t* __restrict__ dp_fp8, uint8_t* __restrict__ dp_sf,
    int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<0, false, 2, 0, true>(
      tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, nullptr, nullptr, dp_f16, dp_scale, nullptr, nullptr, M, H, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_v2_q2_dp16_64x64_mxfp8(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const void* __restrict__ prior_f16,
    const uint8_t* __restrict__ prior_scale,
    void* __restrict__ dp_f16, uint8_t* __restrict__ dp_scale,
    uint8_t* __restrict__ dp_fp8, uint8_t* __restrict__ dp_sf,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<1, false, 2, 2, true>(
      tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f16, prior_scale, nullptr, dp_f16, dp_scale, nullptr, db1_out, M, H, K, dp_fp8, dp_sf);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_bf16p_gate_bwd_accum_v2_dp16_64x64_mxfp8(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    void* __restrict__ dp_f16, uint8_t* __restrict__ dp_scale,
    uint8_t* __restrict__ dp_fp8, uint8_t* __restrict__ dp_sf,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_bf16p_gate_v2_impl<1, false, 2, 0, true>(
      tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f32, nullptr, nullptr, dp_f16, dp_scale, nullptr, db1_out, M, H, K, dp_fp8, dp_sf);
}

// =============================================================================
// V2: Exact-TF32 2-CTA/SM B1 & B2-Fwd (Phase 2 BK=16 -> 40 KB SMEM -> 2x occupancy!)
// =============================================================================
template <int MODE, bool SAVE_DH>
__device__ __forceinline__ void rec_w2b_tf32p_bk16_gate_impl(
    const CUtensorMap& tmap_dy, const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_x, const CUtensorMap& tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dh_f32, float* __restrict__ dp_f32,
    uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out,
    int M, int H, int K) {
  constexpr int BM = 64, BN = 64, BK1 = 32, BK2 = 16;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int P1_A_ELEMS = BM * BK1;
  constexpr int P1_B_SUB = BK1 * 32;
  constexpr int P1_STAGE_ELEMS = P1_A_ELEMS + 2 * P1_B_SUB; // 16 KB -> 2 stages = 32 KB!
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(float);
  constexpr int P2_A_ELEMS = BM * BK2;
  constexpr int P2_B_ELEMS = BN * BK2;
  constexpr int P2_STAGE_ELEMS = P2_A_ELEMS + 2 * P2_B_ELEMS; // 12 KB -> 2 stages = 24 KB!
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(float);
  constexpr int DH_BYTES = BM * BN * sizeof(float); // 16 KB -> TOTAL = 48 KB -> 2 CTAs/SM!

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  float* p_smem = reinterpret_cast<float*>(smem_raw + DH_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P1_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar[2], 1);
    mbarrier_init(&mbar[3], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;

  // ---- PHASE 1: dy @ W2 (BK1=32) ----
  {
    const int num_k1 = K / BK1;
    if (tid == 0 && num_k1 > 0) {
      float* s_a = p_smem;
      float* s_b = s_a + P1_A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_a, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_b, &tmap_w2, &mbar[0], n0, 0);
      tma_load_2d(s_b + P1_B_SUB, &tmap_w2, &mbar[0], n0 + 32, 0);
    }

    float acc[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      }

    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k1; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k1) {
        const int ns = kn & 1;
        float* ns_a = p_smem + ns * P1_STAGE_ELEMS;
        float* ns_b = ns_a + P1_A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(ns_a, &tmap_dy, &mbar[ns], kn * BK1, m0);
        tma_load_2d(ns_b, &tmap_w2, &mbar[ns], n0, kn * BK1);
        tma_load_2d(ns_b + P1_B_SUB, &tmap_w2, &mbar[ns], n0 + 32, kn * BK1);
      }

      mbarrier_try_wait_parity(&mbar[st], ph);
      const float* s_a = p_smem + st * P1_STAGE_ELEMS;
      const float* s_b = s_a + P1_A_ELEMS;

      #pragma unroll
      for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
        const int ks = ks_idx * 8;
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz128_f32_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK1 + c));
          fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
          fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
        }
        const int k0 = ks + tid4;
        const int k1 = ks + 4 + tid4;
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          const int n_loc = warp_n * WN + ni * 8 + gid;
          const int sb = n_loc >> 5;
          const int nc = n_loc & 31;
          const float* s_b_sub = s_b + sb * P1_B_SUB;
          const uint32_t b0 = cvt_rna_tf32(__float_as_uint(s_b_sub[k0 * 32 + swiz128_f32_col(k0, nc)]));
          const uint32_t b1 = cvt_rna_tf32(__float_as_uint(s_b_sub[k1 * 32 + swiz128_f32_col(k1, nc)]));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k8_tf32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    if (tid == 0) {
      float* s_x = p_smem;
      float* s_bv = s_x + P2_A_ELEMS;
      float* s_bg = s_bv + P2_B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2], P2_STAGE_BYTES);
      tma_load_2d(s_x, &tmap_x, &mbar[2], 0, m0);
      tma_load_2d(s_bv, &tmap_w1, &mbar[2], 0, n0);
      tma_load_2d(s_bg, &tmap_w1, &mbar[2], 0, H + n0);
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }

  if constexpr (MODE == 0 && SAVE_DH) {
    __syncthreads();
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    const int n0_vec = n0 >> 2;
    float4* dh_out4 = reinterpret_cast<float4*>(dh_f32);
    #pragma unroll
    for (int r = r_start; r < BM; r += 8) {
      const int row = m0 + r;
      if (row < M) {
        const float4 v = *reinterpret_cast<const float4*>(&smem_dh[r * BN + cv * 4]);
        st_cs_f4(dh_out4 + static_cast<int64_t>(row) * h_stride4 + n0_vec + cv, v);
      }
    }
  }

  // ---- PHASE 2: Exact TF32 (x * rstd * gamma) @ W1^T with BK2=16 (SWIZZLE_64B -> 2 CTAs/SM!) ----
  const int num_k2 = K / BK2;
  float rstd_0[M_ITERS], rstd_1[M_ITERS];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int gr0 = m0 + warp_m * WM + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    rstd_0[mi] = (gr0 < M) ? __ldg(&rstd[gr0]) : 0.0f;
    rstd_1[mi] = (gr1 < M) ? __ldg(&rstd[gr1]) : 0.0f;
  }

  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k2; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k2) {
      const int ns = kn & 1;
      float* ns_x = p_smem + ns * P2_STAGE_ELEMS;
      float* ns_bv = ns_x + P2_A_ELEMS;
      float* ns_bg = ns_bv + P2_B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(ns_x, &tmap_x, &mbar[2 + ns], kn * BK2, m0);
      tma_load_2d(ns_bv, &tmap_w1, &mbar[2 + ns], kn * BK2, n0);
      tma_load_2d(ns_bg, &tmap_w1, &mbar[2 + ns], kn * BK2, H + n0);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const float* s_x = p_smem + st * P2_STAGE_ELEMS;
    const float* s_bv = s_x + P2_A_ELEMS;
    const float* s_bg = s_bv + P2_B_ELEMS;

    #pragma unroll
    for (int ks_idx = 0; ks_idx < 2; ++ks_idx) {
      const int ks = ks_idx * 8;
      const float g_lo = __ldg(&gamma[kt * BK2 + ks + tid4]);
      const float g_hi = __ldg(&gamma[kt * BK2 + ks + 4 + tid4]);
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_f32_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK2 + c));
        fx[mi][0] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][0]) * rstd_0[mi] * g_lo));
        fx[mi][1] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][1]) * rstd_1[mi] * g_lo));
        fx[mi][2] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][2]) * rstd_0[mi] * g_hi));
        fx[mi][3] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx[mi][3]) * rstd_1[mi] * g_hi));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = b_row_off + ni2 * 8;
        const int bc = swiz64_f32_col(br, ks + b_col_off);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + br * BK2 + bc));
        bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
        ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK2 + bc));
        bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc_pv[mi][ni2][0], acc_pv[mi][ni2][1], acc_pv[mi][ni2][2], acc_pv[mi][ni2][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv0, bv1);
          mma_m16n8k8_tf32(acc_pv[mi][ni2 + 1][0], acc_pv[mi][ni2 + 1][1], acc_pv[mi][ni2 + 1][2], acc_pv[mi][ni2 + 1][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bv2, bv3);
          mma_m16n8k8_tf32(acc_pg[mi][ni2][0], acc_pg[mi][ni2][1], acc_pg[mi][ni2][2], acc_pg[mi][ni2][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg0, bg1);
          mma_m16n8k8_tf32(acc_pg[mi][ni2 + 1][0], acc_pg[mi][ni2 + 1][1], acc_pg[mi][ni2 + 1][2], acc_pg[mi][ni2 + 1][3],
                           fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  // ALL-64-ROW epilogue!
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN + c0]);
      const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN + c0]);

      const float s00 = sigmoid_f32(acc_pg[mi][ni][0] + bg.x);
      const float s01 = sigmoid_f32(acc_pg[mi][ni][1] + bg.y);
      const float s10 = sigmoid_f32(acc_pg[mi][ni][2] + bg.x);
      const float s11 = sigmoid_f32(acc_pg[mi][ni][3] + bg.y);
      const float dv00 = dh0.x * s00, dv01 = dh0.y * s01;
      const float dv10 = dh1.x * s10, dv11 = dh1.y * s11;
      acc_pg[mi][ni][0] = dv00 * (acc_pv[mi][ni][0] + bv.x) * (1.0f - s00);
      acc_pg[mi][ni][1] = dv01 * (acc_pv[mi][ni][1] + bv.y) * (1.0f - s01);
      acc_pg[mi][ni][2] = dv10 * (acc_pv[mi][ni][2] + bv.x) * (1.0f - s10);
      acc_pg[mi][ni][3] = dv11 * (acc_pv[mi][ni][3] + bv.y) * (1.0f - s11);
      acc_pv[mi][ni][0] = dv00; acc_pv[mi][ni][1] = dv01;
      acc_pv[mi][ni][2] = dv10; acc_pv[mi][ni][3] = dv11;
    }
  }
  __syncthreads();

  constexpr int EP_STRIDE = BN + 4;
  float* ep_dv = reinterpret_cast<float*>(smem_raw);
  float* ep_dg = ep_dv + BM * EP_STRIDE;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_dv[r0 * EP_STRIDE + c0]) = make_float2(acc_pv[mi][ni][0], acc_pv[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_dv[r1 * EP_STRIDE + c0]) = make_float2(acc_pv[mi][ni][2], acc_pv[mi][ni][3]);
      *reinterpret_cast<float2*>(&ep_dg[r0 * EP_STRIDE + c0]) = make_float2(acc_pg[mi][ni][0], acc_pg[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_dg[r1 * EP_STRIDE + c0]) = make_float2(acc_pg[mi][ni][2], acc_pg[mi][ni][3]);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* prior_in4 = reinterpret_cast<const float4*>(prior_f32);
  float4* dp_out4 = reinterpret_cast<float4*>(dp_f32);
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);
  float4 sum_dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sum_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int r = r_start; r < BM; r += 8) {
    const int row = m0 + r;
    if (row < M) {
      float4 dv = *reinterpret_cast<const float4*>(&ep_dv[r * EP_STRIDE + cv * 4]);
      float4 dg = *reinterpret_cast<const float4*>(&ep_dg[r * EP_STRIDE + cv * 4]);
      const int64_t p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
      if constexpr (MODE == 1) {
        if (prior_in4 != nullptr) {
          const float4 pv = ld_cs_f4(prior_in4 + p_idx);
          const float4 pg = ld_cs_f4(prior_in4 + p_idx + h_stride4);
          dv.x += pv.x; dv.y += pv.y; dv.z += pv.z; dv.w += pv.w;
          dg.x += pg.x; dg.y += pg.y; dg.z += pg.z; dg.w += pg.w;
        }
        sum_dv.x += dv.x; sum_dv.y += dv.y; sum_dv.z += dv.z; sum_dv.w += dv.w;
        sum_dg.x += dg.x; sum_dg.y += dg.y; sum_dg.z += dg.z; sum_dg.w += dg.w;
      }
      dp_out4[p_idx] = dv;
      dp_out4[p_idx + h_stride4] = dg;
      st_cs_u2(dp_bf16_u2 + p_idx, pack_f4_to_bf16_u2(dv));
      st_cs_u2(dp_bf16_u2 + p_idx + h_stride4, pack_f4_to_bf16_u2(dg));
    }
  }

  if constexpr (MODE == 1) {
    __syncthreads();
    float4* red_v = reinterpret_cast<float4*>(smem_raw);
    float4* red_g = red_v + 8 * 16;
    red_v[r_start * 16 + cv] = sum_dv;
    red_g[r_start * 16 + cv] = sum_dg;
    __syncthreads();
    if (tid < BN) {
      const float* rv = reinterpret_cast<const float*>(red_v);
      const float* rg = reinterpret_cast<const float*>(red_g);
      float tv = 0.0f, tg = 0.0f;
      #pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        tv += rv[rr * BN + tid];
        tg += rg[rr * BN + tid];
      }
      atomicAdd(&db1_out[n0 + tid], tv);
      atomicAdd(&db1_out[H + n0 + tid], tg);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_tf32p_bk16_gate_b1_savedh_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, float* __restrict__ dh_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  rec_w2b_tf32p_bk16_gate_impl<0, true>(tmap_dy, tmap_w2, tmap_x, tmap_w1, rstd, gamma, b1, nullptr, dh_f32, dp_f32, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_w2b_tf32p_bk16_gate_bwd_accum_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  rec_w2b_tf32p_bk16_gate_impl<1, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, rstd, gamma, b1, prior_f32, nullptr, dp_f32, dp_bf16, db1_out, M, H, K);
}

// =============================================================================
// V2: Exact-TF32 p + BF16 u_p 2-CTA/SM Dual-Input Weight-Reuse (BK=16, STAGES=3 = 42 KB!)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_tf32_bf16_w1_dual_gate_b2_64x64_bk16_s3(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ rstd, const float* __restrict__ gamma,
    const float* __restrict__ b1, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 16, STAGES = 3;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr uint32_t X_BYTES = BM * BK * sizeof(float);       // 4 KB
  constexpr uint32_t U_BYTES = BM * BK * sizeof(uint16_t);    // 2 KB
  constexpr uint32_t B_BYTES = BN_HALF * BK * sizeof(float);  // 4 KB
  constexpr uint32_t STAGE_BYTES = X_BYTES + U_BYTES + 2 * B_BYTES; // 14 KB x 3 = 42 KB -> 2 CTAs/SM!

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int lbase = lane & ~3;
  const int src_lo = lbase + (tid4 >> 1);
  const int src_hi = lbase + 2 + (tid4 >> 1);

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN_HALF;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        uint8_t* sb = smem_raw + s * STAGE_BYTES;
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(sb, &tmap_x, &mbar[s], s * BK, m0);
        tma_load_2d(sb + X_BYTES, &tmap_u, &mbar[s], s * BK, m0);
        tma_load_2d(sb + X_BYTES + U_BYTES, &tmap_w1, &mbar[s], s * BK, n0);
        tma_load_2d(sb + X_BYTES + U_BYTES + B_BYTES, &tmap_w1, &mbar[s], s * BK, H + n0);
      }
    }
  }

  {
    const int pr = tid >> 1;
    const int pc = (tid & 1) * 32;
    const int row = m0 + pr;
    if (row < M) prefetch_l2(dh_f32 + static_cast<int64_t>(row) * H + n0 + pc);
  }

  float rstd_0[M_ITERS], rstd_1[M_ITERS];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int gr0 = m0 + warp_m * WM + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    rstd_0[mi] = (gr0 < M) ? __ldg(&rstd[gr0]) : 0.0f;
    rstd_1[mi] = (gr1 < M) ? __ldg(&rstd[gr1]) : 0.0f;
  }

  float acc_uv[M_ITERS][N_ITERS][4];
  float acc_ug[M_ITERS][N_ITERS][4];
  float acc_pv[M_ITERS][N_ITERS][4];
  float acc_pg[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
      acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
      acc_pv[mi][ni][0] = 0.0f; acc_pv[mi][ni][1] = 0.0f; acc_pv[mi][ni][2] = 0.0f; acc_pv[mi][ni][3] = 0.0f;
      acc_pg[mi][ni][0] = 0.0f; acc_pg[mi][ni][1] = 0.0f; acc_pg[mi][ni][2] = 0.0f; acc_pg[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int ax_col_off = (lane & 16) ? 4 : 0;
  const int au_col_off = (lane & 16) ? 8 : 0;

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + (STAGES - 1);
    if (tid == 0 && kn < num_k) {
      const int ns = kn % STAGES;
      uint8_t* nsb = smem_raw + ns * STAGE_BYTES;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(nsb, &tmap_x, &mbar[ns], kn * BK, m0);
      tma_load_2d(nsb + X_BYTES, &tmap_u, &mbar[ns], kn * BK, m0);
      tma_load_2d(nsb + X_BYTES + U_BYTES, &tmap_w1, &mbar[ns], kn * BK, n0);
      tma_load_2d(nsb + X_BYTES + U_BYTES + B_BYTES, &tmap_w1, &mbar[ns], kn * BK, H + n0);
    }

    mbarrier_try_wait_parity(&mbar[st], ph);
    const uint8_t* sb = smem_raw + st * STAGE_BYTES;
    const float* s_x = reinterpret_cast<const float*>(sb);
    const uint16_t* s_u = reinterpret_cast<const uint16_t*>(sb + X_BYTES);
    const float* s_bv = reinterpret_cast<const float*>(sb + X_BYTES + U_BYTES);
    const float* s_bg = reinterpret_cast<const float*>(sb + X_BYTES + U_BYTES + B_BYTES);

    uint32_t fu[M_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r = a_row_off + mi * 16;
      ldmatrix_x4_u32(fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], smem_u32addr(s_u + r * BK + au_col_off));
    }

    const int k_base = kt * BK;
    const float g0 = __ldg(&gamma[k_base + tid4]);
    const float g1 = __ldg(&gamma[k_base + 4 + tid4]);
    const float g2 = __ldg(&gamma[k_base + 8 + tid4]);
    const float g3 = __ldg(&gamma[k_base + 12 + tid4]);

    uint32_t fx0[M_ITERS][4], fx1[M_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r = a_row_off + mi * 16;
      const int c0 = swiz64_f32_col(r, ax_col_off);
      const int c1 = swiz64_f32_col(r, 8 + ax_col_off);
      ldmatrix_x4_u32(fx0[mi][0], fx0[mi][1], fx0[mi][2], fx0[mi][3], smem_u32addr(s_x + r * BK + c0));
      ldmatrix_x4_u32(fx1[mi][0], fx1[mi][1], fx1[mi][2], fx1[mi][3], smem_u32addr(s_x + r * BK + c1));
      fx0[mi][0] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][0]) * rstd_0[mi] * g0));
      fx0[mi][1] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][1]) * rstd_1[mi] * g0));
      fx0[mi][2] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][2]) * rstd_0[mi] * g1));
      fx0[mi][3] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx0[mi][3]) * rstd_1[mi] * g1));
      fx1[mi][0] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][0]) * rstd_0[mi] * g2));
      fx1[mi][1] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][1]) * rstd_1[mi] * g2));
      fx1[mi][2] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][2]) * rstd_0[mi] * g3));
      fx1[mi][3] = cvt_rna_tf32(__float_as_uint(__uint_as_float(fx1[mi][3]) * rstd_1[mi] * g3));
    }

    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int n_loc = warp_n * WN + ni * 8 + gid;
      const int col0 = swiz64_f32_col(n_loc, tid4 * 2);
      const int col1 = swiz64_f32_col(n_loc, 8 + tid4 * 2);

      const float2 vv0 = *reinterpret_cast<const float2*>(&s_bv[n_loc * BK + col0]);
      const float2 vv1 = *reinterpret_cast<const float2*>(&s_bv[n_loc * BK + col1]);
      const uint32_t bv_bf0 = pack_f2_to_bf16_u32(vv0.x, vv0.y);
      const uint32_t bv_bf1 = pack_f2_to_bf16_u32(vv1.x, vv1.y);
      float sv0x = __shfl_sync(0xffffffff, vv0.x, src_lo);
      float sv0y = __shfl_sync(0xffffffff, vv0.y, src_lo);
      float sv1x = __shfl_sync(0xffffffff, vv0.x, src_hi);
      float sv1y = __shfl_sync(0xffffffff, vv0.y, src_hi);
      const uint32_t bv_tf0 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv0y : sv0x));
      const uint32_t bv_tf1 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv1y : sv1x));
      float sv2x = __shfl_sync(0xffffffff, vv1.x, src_lo);
      float sv2y = __shfl_sync(0xffffffff, vv1.y, src_lo);
      float sv3x = __shfl_sync(0xffffffff, vv1.x, src_hi);
      float sv3y = __shfl_sync(0xffffffff, vv1.y, src_hi);
      const uint32_t bv_tf2 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv2y : sv2x));
      const uint32_t bv_tf3 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sv3y : sv3x));

      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        mma_m16n8k16_bf16(acc_uv[mi][ni][0], acc_uv[mi][ni][1], acc_uv[mi][ni][2], acc_uv[mi][ni][3],
                          fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bv_bf0, bv_bf1);
        mma_m16n8k8_tf32(acc_pv[mi][ni][0], acc_pv[mi][ni][1], acc_pv[mi][ni][2], acc_pv[mi][ni][3],
                         fx0[mi][0], fx0[mi][1], fx0[mi][2], fx0[mi][3], bv_tf0, bv_tf1);
        mma_m16n8k8_tf32(acc_pv[mi][ni][0], acc_pv[mi][ni][1], acc_pv[mi][ni][2], acc_pv[mi][ni][3],
                         fx1[mi][0], fx1[mi][1], fx1[mi][2], fx1[mi][3], bv_tf2, bv_tf3);
      }

      const float2 vg0 = *reinterpret_cast<const float2*>(&s_bg[n_loc * BK + col0]);
      const float2 vg1 = *reinterpret_cast<const float2*>(&s_bg[n_loc * BK + col1]);
      const uint32_t bg_bf0 = pack_f2_to_bf16_u32(vg0.x, vg0.y);
      const uint32_t bg_bf1 = pack_f2_to_bf16_u32(vg1.x, vg1.y);
      float sg0x = __shfl_sync(0xffffffff, vg0.x, src_lo);
      float sg0y = __shfl_sync(0xffffffff, vg0.y, src_lo);
      float sg1x = __shfl_sync(0xffffffff, vg0.x, src_hi);
      float sg1y = __shfl_sync(0xffffffff, vg0.y, src_hi);
      const uint32_t bg_tf0 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg0y : sg0x));
      const uint32_t bg_tf1 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg1y : sg1x));
      float sg2x = __shfl_sync(0xffffffff, vg1.x, src_lo);
      float sg2y = __shfl_sync(0xffffffff, vg1.y, src_lo);
      float sg3x = __shfl_sync(0xffffffff, vg1.x, src_hi);
      float sg3y = __shfl_sync(0xffffffff, vg1.y, src_hi);
      const uint32_t bg_tf2 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg2y : sg2x));
      const uint32_t bg_tf3 = cvt_rna_tf32(__float_as_uint((tid4 & 1) ? sg3y : sg3x));

      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        mma_m16n8k16_bf16(acc_ug[mi][ni][0], acc_ug[mi][ni][1], acc_ug[mi][ni][2], acc_ug[mi][ni][3],
                          fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], bg_bf0, bg_bf1);
        mma_m16n8k8_tf32(acc_pg[mi][ni][0], acc_pg[mi][ni][1], acc_pg[mi][ni][2], acc_pg[mi][ni][3],
                         fx0[mi][0], fx0[mi][1], fx0[mi][2], fx0[mi][3], bg_tf0, bg_tf1);
        mma_m16n8k8_tf32(acc_pg[mi][ni][0], acc_pg[mi][ni][1], acc_pg[mi][ni][2], acc_pg[mi][ni][3],
                         fx1[mi][0], fx1[mi][1], fx1[mi][2], fx1[mi][3], bg_tf2, bg_tf3);
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++st;
    if (st == STAGES) { st = 0; ph ^= 1u; }
  }

  constexpr int EP_ROWS = 32;
  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_uh = reinterpret_cast<float*>(smem_raw);
  float* ep_dpv = ep_uh + EP_ROWS * EP_STRIDE;
  float* ep_dpg = ep_dpv + EP_ROWS * EP_STRIDE;

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);
  float4* dp_out4 = reinterpret_cast<float4*>(d_p_b1_f32);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (warp_m == half) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
        const float2 bg = ld_nc_f2(reinterpret_cast<const float2*>(b1 + H + n0 + c0));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = mi * 16 + gid;
          const int rl1 = rl0 + 8;
          const int gr0 = m0 + half * 32 + rl0;
          const int gr1 = m0 + half * 32 + rl1;
          float2 dh0 = (gr0 < M) ? ld_cs_f2(reinterpret_cast<const float2*>(dh_f32 + static_cast<int64_t>(gr0) * H + n0 + c0)) : make_float2(0.0f, 0.0f);
          float2 dh1 = (gr1 < M) ? ld_cs_f2(reinterpret_cast<const float2*>(dh_f32 + static_cast<int64_t>(gr1) * H + n0 + c0)) : make_float2(0.0f, 0.0f);

          float uh00, dpv00, dpg00, uh01, dpv01, dpg01;
          float uh10, dpv10, dpg10, uh11, dpv11, dpg11;
          gate_b2_scalar(acc_pv[mi][ni][0] + bv.x, acc_pg[mi][ni][0] + bg.x, dh0.x, acc_uv[mi][ni][0], acc_ug[mi][ni][0], uh00, dpv00, dpg00);
          gate_b2_scalar(acc_pv[mi][ni][1] + bv.y, acc_pg[mi][ni][1] + bg.y, dh0.y, acc_uv[mi][ni][1], acc_ug[mi][ni][1], uh01, dpv01, dpg01);
          gate_b2_scalar(acc_pv[mi][ni][2] + bv.x, acc_pg[mi][ni][2] + bg.x, dh1.x, acc_uv[mi][ni][2], acc_ug[mi][ni][2], uh10, dpv10, dpg10);
          gate_b2_scalar(acc_pv[mi][ni][3] + bv.y, acc_pg[mi][ni][3] + bg.y, dh1.y, acc_uv[mi][ni][3], acc_ug[mi][ni][3], uh11, dpv11, dpg11);

          *reinterpret_cast<float2*>(&ep_uh[rl0 * EP_STRIDE + c0]) = make_float2(uh00, uh01);
          *reinterpret_cast<float2*>(&ep_uh[rl1 * EP_STRIDE + c0]) = make_float2(uh10, uh11);
          *reinterpret_cast<float2*>(&ep_dpv[rl0 * EP_STRIDE + c0]) = make_float2(dpv00, dpv01);
          *reinterpret_cast<float2*>(&ep_dpv[rl1 * EP_STRIDE + c0]) = make_float2(dpv10, dpv11);
          *reinterpret_cast<float2*>(&ep_dpg[rl0 * EP_STRIDE + c0]) = make_float2(dpg00, dpg01);
          *reinterpret_cast<float2*>(&ep_dpg[rl1 * EP_STRIDE + c0]) = make_float2(dpg10, dpg11);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 32 + r;
      if (row < M) {
        const float4 uh = *reinterpret_cast<const float4*>(&ep_uh[r * EP_STRIDE + cv * 4]);
        const float4 dpv = *reinterpret_cast<const float4*>(&ep_dpv[r * EP_STRIDE + cv * 4]);
        const float4 dpg = *reinterpret_cast<const float4*>(&ep_dpg[r * EP_STRIDE + cv * 4]);
        const int64_t h_idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        const int64_t p_idx = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
        uh_out4[h_idx] = uh;
        uh_bf16_u2[h_idx] = pack_f4_to_bf16_u2(uh);
        st_cs_f4(dp_out4 + p_idx, dpv);
        st_cs_f4(dp_out4 + p_idx + h_stride4, dpg);
      }
    }
    if (half == 0) __syncthreads();
  }
}

// =============================================================================
// FAMILY 5: REV-MLP RECOMPUTE KERNELS (E, 512 -> SiLU -> 512 -> 256)
//   5A. Fwd No-P: Exact TF32 x_norm [E,512] @ W1 [512,512]^T + b1 -> silu -> (h_f32, h_bf16)
//       128x128, BK=16, STAGES=3 (48 KB -> 2 CTAs/SM!), drops 48.1 MB p_rev_f32 write!
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void sm120_rec_rev_fwd_nop_128x128_bk16_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 3;
  constexpr int WM = 32, WN = 64, M_ITERS = 2, N_ITERS = 8;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS; // 4096 f32 = 16 KB x 3 = 48 KB!
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = N / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        float* s_a = smem_base + s * STAGE_ELEMS;
        float* s_b = s_a + A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        tma_load_2d(s_b, &tmap_b, &mbar[s], s * BK, n0);
      }
    }
  }

  float acc[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;
  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + (STAGES - 1);
    if (tid == 0 && kn < num_k) {
      const int ns = kn % STAGES;
      float* ns_a = smem_base + ns * STAGE_ELEMS;
      float* ns_b = ns_a + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], kn * BK, m0);
      tma_load_2d(ns_b, &tmap_b, &mbar[ns], kn * BK, n0);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const float* s_a = smem_base + stage * STAGE_ELEMS;
    const float* s_b = s_a + A_ELEMS;

    #pragma unroll
    for (int ks_idx = 0; ks_idx < 2; ++ks_idx) {
      const int ks = ks_idx * 8;
      uint32_t fa[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_f32_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
        fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
        fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = b_row_off + ni2 * 8;
        const int bc = swiz64_f32_col(br, ks + b_col_off);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_u32(b0, b1, b2, b3, smem_u32addr(s_b + br * BK + bc));
        b0 = cvt_rna_tf32(b0); b1 = cvt_rna_tf32(b1); b2 = cvt_rna_tf32(b2); b3 = cvt_rna_tf32(b3);
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc[mi][ni2][0], acc[mi][ni2][1], acc[mi][ni2][2], acc[mi][ni2][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
          mma_m16n8k8_tf32(acc[mi][ni2 + 1][0], acc[mi][ni2 + 1][1], acc[mi][ni2 + 1][2], acc[mi][ni2 + 1][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b2, b3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  // 2-half register-resident SiLU epilogue (64 rows x 132 stride x 4 = 33.8 KB <= 48 KB!)
  constexpr int EP_ROWS = 64;
  constexpr int EP_STRIDE = BN + 4;
  float* ep_h = smem_base;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int cv = tid & 31;       // 32 float4s = 128 cols
  const int r_start = tid >> 5;  // 8 rows/iter
  const int64_t h_stride4 = static_cast<int64_t>(N) >> 2;
  const int n0_vec = n0 >> 2;
  float4* h_out4 = reinterpret_cast<float4*>(h_f32);
  uint2* h_bf16_u2 = reinterpret_cast<uint2*>(h_bf16);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if ((warp_m >> 1) == half) {
      const int wm_loc = warp_m & 1;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = wm_loc * 32 + mi * 16 + gid;
          const int rl1 = rl0 + 8;
          const float p00 = acc[mi][ni][0] + bv.x, p01 = acc[mi][ni][1] + bv.y;
          const float p10 = acc[mi][ni][2] + bv.x, p11 = acc[mi][ni][3] + bv.y;
          *reinterpret_cast<float2*>(&ep_h[rl0 * EP_STRIDE + c0]) = make_float2(p00 * sigmoid_f32(p00), p01 * sigmoid_f32(p01));
          *reinterpret_cast<float2*>(&ep_h[rl1 * EP_STRIDE + c0]) = make_float2(p10 * sigmoid_f32(p10), p11 * sigmoid_f32(p11));
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 64 + r;
      if (row < M) {
        const float4 hh = *reinterpret_cast<const float4*>(&ep_h[r * EP_STRIDE + cv * 4]);
        const int64_t h_row = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        h_out4[h_row] = hh;
        st_cs_u2(h_bf16_u2 + h_row, pack_f4_to_bf16_u2(hh));
      }
    }
    if (half == 0) __syncthreads();
  }
}

// =============================================================================
// 5B & 5D: REV-MLP B1 (MODE=0, drops dh_f32, in-loop dy_bf16!) & B2-Fwd (MODE=1, prior + db1)
//   Phase 1: Exact TF32 dy [E,256] @ W2 [256,512] -> smem_dh (16 KB) (+ in-loop dy_bf16 on bn==0!)
//   Phase 2: BF16 x_norm_bf16 [E,512] @ W1_bf16_t [512,512] + b1 -> acc_p (ONLY 32 regs!!)
//   Total SMEM = 48 KB -> 2 CTAs/SM!
// =============================================================================
template <int MODE, bool SAVE_DH>
__device__ __forceinline__ void rec_rev_w2b_bf16p_silu_impl(
    const CUtensorMap& tmap_dy, const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_x, const CUtensorMap& tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dh_f32, float* __restrict__ dp_f32,
    uint16_t* __restrict__ dp_bf16, uint16_t* __restrict__ dy_bf16_opt,
    float* __restrict__ db1_out, int M, int H, int K_dy, int K_x) {
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int P1_A_ELEMS = BM * BK;
  constexpr int P1_B_SUB = BK * 32;
  constexpr int P1_STAGE_ELEMS = P1_A_ELEMS + 2 * P1_B_SUB; // 16 KB x 2 = 32 KB
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(float);
  constexpr int P2_A_ELEMS = BM * BK;
  constexpr int P2_B_ELEMS = BK * BN;
  constexpr int P2_STAGE_ELEMS = P2_A_ELEMS + P2_B_ELEMS; // 8 KB x 3 = 24 KB!
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int DH_BYTES = BM * BN * sizeof(float); // 16 KB

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  uint8_t* p_smem = smem_raw + DH_BYTES;
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P1_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < 5; ++i) mbarrier_init(&mbar[i], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);

  // ---- PHASE 1: Exact TF32 dy @ W2 -> smem_dh (+ in-loop dy_bf16 on bn==0!) ----
  {
    const int num_k1 = K_dy / BK;
    float* p1_base = reinterpret_cast<float*>(p_smem);
    if (tid == 0 && num_k1 > 0) {
      float* s_a = p1_base;
      float* s_b = s_a + P1_A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_a, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_b, &tmap_w2, &mbar[0], n0, 0);
      tma_load_2d(s_b + P1_B_SUB, &tmap_w2, &mbar[0], n0 + 32, 0);
    }

    float acc[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      }

    const int a_col_off = (lane & 16) ? 4 : 0;
    uint2* dy_bf16_u2 = reinterpret_cast<uint2*>(dy_bf16_opt);
    const int64_t kdy4 = static_cast<int64_t>(K_dy) >> 2;
    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k1; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k1) {
        const int ns = kn & 1;
        float* ns_a = p1_base + ns * P1_STAGE_ELEMS;
        float* ns_b = ns_a + P1_A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(ns_a, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(ns_b, &tmap_w2, &mbar[ns], n0, kn * BK);
        tma_load_2d(ns_b + P1_B_SUB, &tmap_w2, &mbar[ns], n0 + 32, kn * BK);
      }

      mbarrier_try_wait_parity(&mbar[st], ph);
      const float* s_a = p1_base + st * P1_STAGE_ELEMS;
      const float* s_b = s_a + P1_A_ELEMS;

      // In-loop dy_f32 -> dy_bf16 cast (ZERO extra HBM read of dy!)
      if constexpr (MODE == 0) {
        if (bn == 0 && dy_bf16_u2 != nullptr) {
          const float4* s_a4 = reinterpret_cast<const float4*>(s_a);
          const int c4 = tid & 7; // 8 float4 = 32 floats
          const int r0_c = tid >> 3; // 16 rows/iter
          #pragma unroll
          for (int r = r0_c; r < BM; r += 16) {
            const int gr = m0 + r;
            if (gr < M) {
              const int swz = c4 ^ (r & 7);
              const float4 v = s_a4[r * 8 + swz];
              st_cs_u2(dy_bf16_u2 + static_cast<int64_t>(gr) * kdy4 + kt * 8 + c4, pack_f4_to_bf16_u2(v));
            }
          }
        }
      }

      #pragma unroll
      for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
        const int ks = ks_idx * 8;
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz128_f32_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
          fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
          fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
        }
        const int k0 = ks + tid4;
        const int k1 = ks + 4 + tid4;
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          const int n_loc = warp_n * WN + ni * 8 + gid;
          const int sb = n_loc >> 5;
          const int nc = n_loc & 31;
          const float* s_b_sub = s_b + sb * P1_B_SUB;
          const uint32_t b0 = cvt_rna_tf32(__float_as_uint(s_b_sub[k0 * 32 + swiz128_f32_col(k0, nc)]));
          const uint32_t b1 = cvt_rna_tf32(__float_as_uint(s_b_sub[k1 * 32 + swiz128_f32_col(k1, nc)]));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k8_tf32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    // Launch Phase 2 first 2 stages immediately!
    uint16_t* p2_base = reinterpret_cast<uint16_t*>(p_smem);
    const int num_k2 = K_x / BK;
    if (tid == 0) {
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        if (s < num_k2) {
          uint16_t* sx = p2_base + s * P2_STAGE_ELEMS;
          uint16_t* sw = sx + P2_A_ELEMS;
          mbarrier_arrive_expect_tx(&mbar[2 + s], P2_STAGE_BYTES);
          tma_load_2d(sx, &tmap_x, &mbar[2 + s], s * BK, m0);
          tma_load_2d(sw, &tmap_w1, &mbar[2 + s], n0, s * BK);
        }
      }
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }

  if constexpr (MODE == 0 && SAVE_DH) {
    __syncthreads();
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    const int n0_vec = n0 >> 2;
    float4* dh_out4 = reinterpret_cast<float4*>(dh_f32);
    #pragma unroll
    for (int r = r_start; r < BM; r += 8) {
      const int row = m0 + r;
      if (row < M) {
        st_cs_f4(dh_out4 + static_cast<int64_t>(row) * h_stride4 + n0_vec + cv,
                 *reinterpret_cast<const float4*>(&smem_dh[r * BN + cv * 4]));
      }
    }
  }

  if constexpr (MODE == 1) {
    if (prior_f32 != nullptr) {
      const int pr = tid >> 1;
      const int pc = (tid & 1) * 32;
      const int row = m0 + pr;
      if (row < M) prefetch_l2(prior_f32 + static_cast<int64_t>(row) * H + n0 + pc);
    }
  }

  // ---- PHASE 2: BF16 x_norm_bf16 [E,512] @ W1_bf16_t [512,512] (3 stages x 8 KB = 24 KB!) ----
  const int num_k2 = K_x / BK;
  uint16_t* p2_base = reinterpret_cast<uint16_t*>(p_smem);
  float acc_p[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_p[mi][ni][0] = 0.0f; acc_p[mi][ni][1] = 0.0f; acc_p[mi][ni][2] = 0.0f; acc_p[mi][ni][3] = 0.0f;
    }

  const int a_col_bf = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k2; ++kt) {
    const int kn = kt + 2;
    if (tid == 0 && kn < num_k2) {
      const int ns = kn % 3;
      uint16_t* sx = p2_base + ns * P2_STAGE_ELEMS;
      uint16_t* sw = sx + P2_A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(sx, &tmap_x, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(sw, &tmap_w1, &mbar[2 + ns], n0, kn * BK);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const uint16_t* sx = p2_base + st * P2_STAGE_ELEMS;
    const uint16_t* sw = sx + P2_A_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks + a_col_bf);
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(sx + r * BK + c));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans_u32(b0, b1, b2, b3, smem_u32addr(sw + br * BN + bc));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_p[mi][ni2][0], acc_p[mi][ni2][1], acc_p[mi][ni2][2], acc_p[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], b0, b1);
          mma_m16n8k16_bf16(acc_p[mi][ni2 + 1][0], acc_p[mi][ni2 + 1][1], acc_p[mi][ni2 + 1][2], acc_p[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], b2, b3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++st;
    if (st == 3) { st = 0; ph ^= 1u; }
  }

  // Register-resident SiLU B1 -> stage ep_dp (17.4 KB!) into p_smem
  constexpr int EP_STRIDE = BN + 4;
  float* ep_dp = reinterpret_cast<float*>(p_smem);
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN + c0]);
      const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN + c0]);
      const float p00 = acc_p[mi][ni][0] + bv.x, p01 = acc_p[mi][ni][1] + bv.y;
      const float p10 = acc_p[mi][ni][2] + bv.x, p11 = acc_p[mi][ni][3] + bv.y;
      const float s00 = sigmoid_f32(p00), s01 = sigmoid_f32(p01);
      const float s10 = sigmoid_f32(p10), s11 = sigmoid_f32(p11);
      const float dp00 = dh0.x * s00 * (1.0f + p00 * (1.0f - s00));
      const float dp01 = dh0.y * s01 * (1.0f + p01 * (1.0f - s01));
      const float dp10 = dh1.x * s10 * (1.0f + p10 * (1.0f - s10));
      const float dp11 = dh1.y * s11 * (1.0f + p11 * (1.0f - s11));
      *reinterpret_cast<float2*>(&ep_dp[r0 * EP_STRIDE + c0]) = make_float2(dp00, dp01);
      *reinterpret_cast<float2*>(&ep_dp[r1 * EP_STRIDE + c0]) = make_float2(dp10, dp11);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* prior_in4 = reinterpret_cast<const float4*>(prior_f32);
  float4* dp_out4 = reinterpret_cast<float4*>(dp_f32);
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);
  float4 sum_dp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int r = r_start; r < BM; r += 8) {
    const int row = m0 + r;
    if (row < M) {
      float4 dp = *reinterpret_cast<const float4*>(&ep_dp[r * EP_STRIDE + cv * 4]);
      const int64_t idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
      if constexpr (MODE == 1) {
        if (prior_in4 != nullptr) {
          const float4 pv = ld_cs_f4(prior_in4 + idx);
          dp.x += pv.x; dp.y += pv.y; dp.z += pv.z; dp.w += pv.w;
        }
        sum_dp.x += dp.x; sum_dp.y += dp.y; sum_dp.z += dp.z; sum_dp.w += dp.w;
      }
      dp_out4[idx] = dp;
      st_cs_u2(dp_bf16_u2 + idx, pack_f4_to_bf16_u2(dp));
    }
  }

  if constexpr (MODE == 1) {
    if (db1_out != nullptr) {
      __syncthreads();
      float4* red = reinterpret_cast<float4*>(smem_raw);
      red[r_start * 16 + cv] = sum_dp;
      __syncthreads();
      if (tid < BN) {
        const float* rv = reinterpret_cast<const float*>(red);
        float tv = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) tv += rv[rr * BN + tid];
        atomicAdd(&db1_out[n0 + tid], tv);
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_rev_b1_bf16p_nodh_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, uint16_t* __restrict__ dy_bf16,
    int M, int H, int K_dy, int K_x) {
  rec_rev_w2b_bf16p_silu_impl<0, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, nullptr, nullptr, dp_f32, dp_bf16, dy_bf16, nullptr, M, H, K_dy, K_x);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_rev_b2_fwd_bf16p_64x64(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_w1,
    const float* __restrict__ b1, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, float* __restrict__ db1_out,
    int M, int H, int K_dy, int K_x) {
  rec_rev_w2b_bf16p_silu_impl<1, false>(tmap_dy, tmap_w2, tmap_x, tmap_w1, b1, prior_f32, nullptr, dp_f32, dp_bf16, nullptr, db1_out, M, H, K_dy, K_x);
}

// =============================================================================
// 5C: REV-MLP B2-from-B1 — TRIPLE-GEMM CO-RESIDENT WEIGHT-REUSE TMA KERNEL!
//   Phase 1: BF16 dy_bf16 [E,256] @ W2_bf16 [256,512] -> smem_dh [64x64] (16 KB)
//   Phase 2: Dual-Input Weight-Reuse [u_x_bf16, x_norm_bf16] @ W1_bf16^T (32 KB 2-stage)
//            (ONLY 64 accumulator regs -> ZERO spills, 2 CTAs/SM!)
//   Epilogue: Exact FP32 SiLU B2 -> (u_h_f32, u_h_bf16, d_p_b1_f32)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_rev_b2_b1_bf16_dual_dh_64x64(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ b1,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K_dy, int K_x) {
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BK * BN;
  constexpr int P1_STAGE_ELEMS = A_ELEMS + B_ELEMS;      // 8 KB/stage
  constexpr uint32_t P1_STAGE_BYTES = P1_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int P2_STAGE_ELEMS = 2 * A_ELEMS + B_ELEMS;  // 12 KB/stage x 2 = 24 KB!
  constexpr uint32_t P2_STAGE_BYTES = P2_STAGE_ELEMS * sizeof(uint16_t);
  constexpr int DH_BYTES = BM * BN * sizeof(float);      // 16 KB

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  uint16_t* p_smem = reinterpret_cast<uint16_t*>(smem_raw + DH_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 2 * P2_STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) mbarrier_init(&mbar[i], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  // ---- PHASE 1: dy_bf16 @ W2_bf16 -> smem_dh ----
  {
    const int num_k1 = K_dy / BK;
    if (tid == 0 && num_k1 > 0) {
      uint16_t* s_dy = p_smem;
      uint16_t* s_w2 = s_dy + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[0], P1_STAGE_BYTES);
      tma_load_2d(s_dy, &tmap_dy, &mbar[0], 0, m0);
      tma_load_2d(s_w2, &tmap_w2, &mbar[0], n0, 0);
    }

    float acc_dh[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc_dh[mi][ni][0] = 0.0f; acc_dh[mi][ni][1] = 0.0f; acc_dh[mi][ni][2] = 0.0f; acc_dh[mi][ni][3] = 0.0f;
      }

    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k1; ++kt) {
      const int kn = kt + 1;
      if (tid == 0 && kn < num_k1) {
        const int ns = kn & 1;
        uint16_t* s_dy = p_smem + ns * P1_STAGE_ELEMS;
        uint16_t* s_w2 = s_dy + A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], P1_STAGE_BYTES);
        tma_load_2d(s_dy, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(s_w2, &tmap_w2, &mbar[ns], n0, kn * BK);
      }
      mbarrier_try_wait_parity(&mbar[st], ph);
      const uint16_t* s_dy = p_smem + st * P1_STAGE_ELEMS;
      const uint16_t* s_w2 = s_dy + A_ELEMS;
      #pragma unroll
      for (int ks = 0; ks < BK; ks += 16) {
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz64_bf16_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_dy + r * BK + c));
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
          const int br = ks + b_k_off;
          const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans_u32(b0, b1, b2, b3, smem_u32addr(s_w2 + br * BN + bc));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k16_bf16(acc_dh[mi][ni2][0], acc_dh[mi][ni2][1], acc_dh[mi][ni2][2], acc_dh[mi][ni2][3],
                              fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
            mma_m16n8k16_bf16(acc_dh[mi][ni2 + 1][0], acc_dh[mi][ni2 + 1][1], acc_dh[mi][ni2 + 1][2], acc_dh[mi][ni2 + 1][3],
                              fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b2, b3);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      st ^= 1;
      if (st == 0) ph ^= 1u;
    }

    if (tid == 0) {
      uint16_t* s_u = p_smem;
      uint16_t* s_x = s_u + A_ELEMS;
      uint16_t* s_b = s_x + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2], P2_STAGE_BYTES);
      tma_load_2d(s_u, &tmap_u, &mbar[2], 0, m0);
      tma_load_2d(s_x, &tmap_x, &mbar[2], 0, m0);
      tma_load_2d(s_b, &tmap_w1, &mbar[2], n0, 0);
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc_dh[mi][ni][0], acc_dh[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc_dh[mi][ni][2], acc_dh[mi][ni][3]);
      }
    }
  }

  // ---- PHASE 2: Dual-Input Weight-Reuse [u_x_bf16, x_norm_bf16] @ W1_bf16^T ----
  const int num_k2 = K_x / BK;
  float acc_up[M_ITERS][N_ITERS][4];
  float acc_p[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_up[mi][ni][0] = 0.0f; acc_up[mi][ni][1] = 0.0f; acc_up[mi][ni][2] = 0.0f; acc_up[mi][ni][3] = 0.0f;
      acc_p[mi][ni][0] = 0.0f; acc_p[mi][ni][1] = 0.0f; acc_p[mi][ni][2] = 0.0f; acc_p[mi][ni][3] = 0.0f;
    }

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k2; ++kt) {
    const int kn = kt + 1;
    if (tid == 0 && kn < num_k2) {
      const int ns = kn & 1;
      uint16_t* s_u = p_smem + ns * P2_STAGE_ELEMS;
      uint16_t* s_x = s_u + A_ELEMS;
      uint16_t* s_b = s_x + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[2 + ns], P2_STAGE_BYTES);
      tma_load_2d(s_u, &tmap_u, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(s_x, &tmap_x, &mbar[2 + ns], kn * BK, m0);
      tma_load_2d(s_b, &tmap_w1, &mbar[2 + ns], n0, kn * BK);
    }

    mbarrier_try_wait_parity(&mbar[2 + st], ph);
    const uint16_t* s_u = p_smem + st * P2_STAGE_ELEMS;
    const uint16_t* s_x = s_u + A_ELEMS;
    const uint16_t* s_b = s_x + A_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fu[M_ITERS][4], fx[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], smem_u32addr(s_u + r * BK + c));
        ldmatrix_x4_u32(fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], smem_u32addr(s_x + r * BK + c));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans_u32(b0, b1, b2, b3, smem_u32addr(s_b + br * BN + bc));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_up[mi][ni2][0], acc_up[mi][ni2][1], acc_up[mi][ni2][2], acc_up[mi][ni2][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], b0, b1);
          mma_m16n8k16_bf16(acc_p[mi][ni2][0], acc_p[mi][ni2][1], acc_p[mi][ni2][2], acc_p[mi][ni2][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], b0, b1);
          mma_m16n8k16_bf16(acc_up[mi][ni2 + 1][0], acc_up[mi][ni2 + 1][1], acc_up[mi][ni2 + 1][2], acc_up[mi][ni2 + 1][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], b2, b3);
          mma_m16n8k16_bf16(acc_p[mi][ni2 + 1][0], acc_p[mi][ni2 + 1][1], acc_p[mi][ni2 + 1][2], acc_p[mi][ni2 + 1][3],
                            fx[mi][0], fx[mi][1], fx[mi][2], fx[mi][3], b2, b3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    st ^= 1;
    if (st == 0) ph ^= 1u;
  }

  // Register-resident SiLU B2 -> ALL-64-ROW coalesced epilogue (34.8 KB <= 40 KB!)
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni) {
    const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
    const float2 bv = ld_nc_f2(reinterpret_cast<const float2*>(b1 + n0 + c0));
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      const float2 dh0 = *reinterpret_cast<const float2*>(&smem_dh[r0 * BN + c0]);
      const float2 dh1 = *reinterpret_cast<const float2*>(&smem_dh[r1 * BN + c0]);

      const float p00 = acc_p[mi][ni][0] + bv.x, p01 = acc_p[mi][ni][1] + bv.y;
      const float p10 = acc_p[mi][ni][2] + bv.x, p11 = acc_p[mi][ni][3] + bv.y;
      const float s00 = sigmoid_f32(p00), c00 = 1.0f - s00;
      const float s01 = sigmoid_f32(p01), c01 = 1.0f - s01;
      const float s10 = sigmoid_f32(p10), c10 = 1.0f - s10;
      const float s11 = sigmoid_f32(p11), c11 = 1.0f - s11;

      const float u00 = acc_up[mi][ni][0], u01 = acc_up[mi][ni][1];
      const float u10 = acc_up[mi][ni][2], u11 = acc_up[mi][ni][3];

      acc_up[mi][ni][0] = u00 * s00 * (1.0f + p00 * c00);
      acc_up[mi][ni][1] = u01 * s01 * (1.0f + p01 * c01);
      acc_up[mi][ni][2] = u10 * s10 * (1.0f + p10 * c10);
      acc_up[mi][ni][3] = u11 * s11 * (1.0f + p11 * c11);

      acc_p[mi][ni][0] = u00 * dh0.x * (s00 * c00) * (2.0f + p00 * (c00 - s00));
      acc_p[mi][ni][1] = u01 * dh0.y * (s01 * c01) * (2.0f + p01 * (c01 - s01));
      acc_p[mi][ni][2] = u10 * dh1.x * (s10 * c10) * (2.0f + p10 * (c10 - s10));
      acc_p[mi][ni][3] = u11 * dh1.y * (s11 * c11) * (2.0f + p11 * (c11 - s11));
    }
  }
  __syncthreads();

  constexpr int EP_STRIDE = BN + 4;
  float* ep_uh = reinterpret_cast<float*>(smem_raw);
  float* ep_dp = ep_uh + BM * EP_STRIDE; // 34.8 KB <= 40 KB!
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_uh[r0 * EP_STRIDE + c0]) = make_float2(acc_up[mi][ni][0], acc_up[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_uh[r1 * EP_STRIDE + c0]) = make_float2(acc_up[mi][ni][2], acc_up[mi][ni][3]);
      *reinterpret_cast<float2*>(&ep_dp[r0 * EP_STRIDE + c0]) = make_float2(acc_p[mi][ni][0], acc_p[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_dp[r1 * EP_STRIDE + c0]) = make_float2(acc_p[mi][ni][2], acc_p[mi][ni][3]);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);
  float4* dp_out4 = reinterpret_cast<float4*>(d_p_b1_f32);

  #pragma unroll
  for (int r = r_start; r < BM; r += 8) {
    const int row = m0 + r;
    if (row < M) {
      const float4 uh = *reinterpret_cast<const float4*>(&ep_uh[r * EP_STRIDE + cv * 4]);
      const float4 dp = *reinterpret_cast<const float4*>(&ep_dp[r * EP_STRIDE + cv * 4]);
      const int64_t idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
      uh_out4[idx] = uh;
      uh_bf16_u2[idx] = pack_f4_to_bf16_u2(uh);
      st_cs_f4(dp_out4 + idx, dp);
    }
  }
}

// =============================================================================
// FAMILY 6: REV-MLP dh-ONLY RECOMPUTE (4x expansion ratio: dh_f32=48MB vs dy_bf16=12MB!)
//   6A. Rev B1 No-DH: Exact TF32 dy [E,256] @ W2 [256,512] + p_f32 -> SiLU B1 -> (dp_f32, dp_bf16, in-loop dy_bf16)
//       DROPS writing dh_f32 (-48.1 MB/call = -900 MiB peak VRAM!) with ZERO extra compute!
//       128x128, BK=16, STAGES=3 (256t, 48 KB SMEM -> 2 CTAs/SM!)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void sm120_rec_rev_b1_nodh_128x128_bk16_s3(
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ p_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, uint16_t* __restrict__ dy_bf16,
    int M, int H, int K) {
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 3;
  constexpr int WM = 32, WN = 64, M_ITERS = 2, N_ITERS = 8;
  constexpr int A_ELEMS = BM * BK;          // 2048 f32 = 8 KB
  constexpr int B_SUB_ELEMS = BK * 32;      // 512 f32 = 2 KB (4 subs for BN=128 -> 8 KB!)
  constexpr int STAGE_ELEMS = A_ELEMS + 4 * B_SUB_ELEMS; // 4096 f32 = 16 KB x 3 = 48 KB!
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        float* s_a = smem_base + s * STAGE_ELEMS;
        float* s_b = s_a + A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_dy, &mbar[s], s * BK, m0);
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
          tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_w2, &mbar[s], n0 + sb * 32, s * BK);
        }
      }
    }
  }

  // Prefetch p_f32 into L2 (128 rows x 4 cache lines = 512 CL -> 2 per thread)
  {
    #pragma unroll
    for (int cl = tid; cl < 512; cl += 256) {
      const int pr = cl >> 2;
      const int pc = (cl & 3) * 32;
      const int gr = m0 + pr;
      if (gr < M) prefetch_l2(p_f32 + static_cast<int64_t>(gr) * H + n0 + pc);
    }
  }

  float acc[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;
  uint2* dy_bf16_u2 = reinterpret_cast<uint2*>(dy_bf16);
  const int64_t k4 = static_cast<int64_t>(K) >> 2;

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int kn = kt + (STAGES - 1);
    if (tid == 0 && kn < num_k) {
      const int ns = kn % STAGES;
      float* ns_a = smem_base + ns * STAGE_ELEMS;
      float* ns_b = ns_a + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_dy, &mbar[ns], kn * BK, m0);
      #pragma unroll
      for (int sb = 0; sb < 4; ++sb) {
        tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_w2, &mbar[ns], n0 + sb * 32, kn * BK);
      }
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const float* s_a = smem_base + stage * STAGE_ELEMS;
    const float* s_b = s_a + A_ELEMS;

    // In-loop dy_f32 -> dy_bf16 cast on bn==0 (ZERO extra HBM read of dy!)
    if (bn == 0 && dy_bf16_u2 != nullptr) {
      const float4* s_a4 = reinterpret_cast<const float4*>(s_a);
      const int c4 = tid & 3;     // 4 float4 = 16 floats
      const int r0_c = tid >> 2;  // 64 rows/iter -> 2 iters for 128 rows
      #pragma unroll
      for (int r = r0_c; r < BM; r += 64) {
        const int gr = m0 + r;
        if (gr < M) {
          const int swz = c4 ^ ((r >> 1) & 3);
          st_cs_u2(dy_bf16_u2 + static_cast<int64_t>(gr) * k4 + kt * 4 + c4,
                   pack_f4_to_bf16_u2(s_a4[r * 4 + swz]));
        }
      }
    }

    #pragma unroll
    for (int ks_idx = 0; ks_idx < 2; ++ks_idx) {
      const int ks = ks_idx * 8;
      uint32_t fa[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_f32_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
        fa[mi][0] = cvt_rna_tf32(fa[mi][0]); fa[mi][1] = cvt_rna_tf32(fa[mi][1]);
        fa[mi][2] = cvt_rna_tf32(fa[mi][2]); fa[mi][3] = cvt_rna_tf32(fa[mi][3]);
      }
      const int k0 = ks + tid4;
      const int k1 = ks + 4 + tid4;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int n_loc = warp_n * WN + ni * 8 + gid;
        const int sb = n_loc >> 5;
        const int nc = n_loc & 31;
        const float* s_b_sub = s_b + sb * B_SUB_ELEMS;
        const uint32_t b0 = cvt_rna_tf32(__float_as_uint(s_b_sub[k0 * 32 + swiz128_f32_col(k0, nc)]));
        const uint32_t b1 = cvt_rna_tf32(__float_as_uint(s_b_sub[k1 * 32 + swiz128_f32_col(k1, nc)]));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  // 2-half coalesced epilogue (64 rows x 132 stride x 4 = 33.8 KB <= 48 KB -> keeps 2 CTAs/SM!)
  constexpr int EP_ROWS = 64;
  constexpr int EP_STRIDE = BN + 4;
  float* ep_dh = smem_base;
  const int cv = tid & 31;
  const int r_start = tid >> 5;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* p_in4 = reinterpret_cast<const float4*>(p_f32);
  float4* dp_out4 = reinterpret_cast<float4*>(dp_f32);
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if ((warp_m >> 1) == half) {
      const int wm_loc = warp_m & 1;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int rl0 = wm_loc * 32 + mi * 16 + gid;
          const int rl1 = rl0 + 8;
          *reinterpret_cast<float2*>(&ep_dh[rl0 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
          *reinterpret_cast<float2*>(&ep_dh[rl1 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int r = r_start; r < EP_ROWS; r += 8) {
      const int row = m0 + half * 64 + r;
      if (row < M) {
        const int64_t idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
        const float4 dh = *reinterpret_cast<const float4*>(&ep_dh[r * EP_STRIDE + cv * 4]);
        const float4 pv = ld_cs_f4(p_in4 + idx);
        const float sx = sigmoid_f32(pv.x), sy = sigmoid_f32(pv.y);
        const float sz = sigmoid_f32(pv.z), sw = sigmoid_f32(pv.w);
        const float4 dp = make_float4(
            dh.x * sx * (1.0f + pv.x * (1.0f - sx)),
            dh.y * sy * (1.0f + pv.y * (1.0f - sy)),
            dh.z * sz * (1.0f + pv.z * (1.0f - sz)),
            dh.w * sw * (1.0f + pv.w * (1.0f - sw)));
        dp_out4[idx] = dp;
        st_cs_u2(dp_bf16_u2 + idx, pack_f4_to_bf16_u2(dp));
      }
    }
    if (half == 0) __syncthreads();
  }
}

// =============================================================================
// 6B. Rev B2-from-B1 dh-Recompute (Dual-GEMM Co-Resident: BF16 dy@W2 + BF16 u_x@W1^T, reads p_f32)
//   Replaces 48.1 MB dh_f32 read with 12.0 MB dy_bf16 read (-36.1 MB) AND uses u_x_bf16 (24 MB vs 48 MB -> -24 MB!)
//   Total input bytes: 12 MB (dy_bf16) + 24 MB (u_x_bf16) + 48 MB (p_f32) = 84 MB vs 144 MB (-60 MB/call!!)
//   64x64, BK=32, 128t, 40 KB SMEM -> 2 CTAs/SM!
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void sm120_rec_rev_b2_b1_dh_bf16_64x64(
    const __grid_constant__ CUtensorMap tmap_u, const __grid_constant__ CUtensorMap tmap_w1,
    const __grid_constant__ CUtensorMap tmap_dy, const __grid_constant__ CUtensorMap tmap_w2,
    const float* __restrict__ p_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K_dy, int K_x) {
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BK * BN;
  constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS; // 8 KB/stage x 3 = 24 KB!
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(uint16_t);
  constexpr int DH_BYTES = BM * BN * sizeof(float); // 16 KB -> Total = 40 KB -> 2 CTAs/SM!

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_dh = reinterpret_cast<float*>(smem_raw);
  uint16_t* p_smem = reinterpret_cast<uint16_t*>(smem_raw + DH_BYTES);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + DH_BYTES + 3 * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN;
  int bm, bn;
  swizzle_tile_id(blockIdx.x, num_m, num_n, 8, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) mbarrier_init(&mbar[i], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  // ---- PHASE 1: BF16 dy_bf16 @ W2_bf16 -> smem_dh (3 stages x 8 KB = 24 KB) ----
  {
    const int num_k1 = K_dy / BK;
    if (tid == 0) {
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        if (s < num_k1) {
          uint16_t* sa = p_smem + s * STAGE_ELEMS;
          uint16_t* sb = sa + A_ELEMS;
          mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
          tma_load_2d(sa, &tmap_dy, &mbar[s], s * BK, m0);
          tma_load_2d(sb, &tmap_w2, &mbar[s], n0, s * BK);
        }
      }
    }

    float acc_dh[M_ITERS][N_ITERS][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        acc_dh[mi][ni][0] = 0.0f; acc_dh[mi][ni][1] = 0.0f; acc_dh[mi][ni][2] = 0.0f; acc_dh[mi][ni][3] = 0.0f;
      }

    int st = 0;
    uint32_t ph = 0;
    for (int kt = 0; kt < num_k1; ++kt) {
      const int kn = kt + 2;
      if (tid == 0 && kn < num_k1) {
        const int ns = kn % 3;
        uint16_t* sa = p_smem + ns * STAGE_ELEMS;
        uint16_t* sb = sa + A_ELEMS;
        mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
        tma_load_2d(sa, &tmap_dy, &mbar[ns], kn * BK, m0);
        tma_load_2d(sb, &tmap_w2, &mbar[ns], n0, kn * BK);
      }
      mbarrier_try_wait_parity(&mbar[st], ph);
      const uint16_t* sa = p_smem + st * STAGE_ELEMS;
      const uint16_t* sb = sa + A_ELEMS;
      #pragma unroll
      for (int ks = 0; ks < BK; ks += 16) {
        uint32_t fa[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r = a_row_off + mi * 16;
          const int c = swiz64_bf16_col(r, ks + a_col_off);
          ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(sa + r * BK + c));
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
          const int br = ks + b_k_off;
          const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans_u32(b0, b1, b2, b3, smem_u32addr(sb + br * BN + bc));
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            mma_m16n8k16_bf16(acc_dh[mi][ni2][0], acc_dh[mi][ni2][1], acc_dh[mi][ni2][2], acc_dh[mi][ni2][3],
                              fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1);
            mma_m16n8k16_bf16(acc_dh[mi][ni2 + 1][0], acc_dh[mi][ni2 + 1][1], acc_dh[mi][ni2 + 1][2], acc_dh[mi][ni2 + 1][3],
                              fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b2, b3);
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      ++st;
      if (st == 3) { st = 0; ph ^= 1u; }
    }

    const int num_k2 = K_x / BK;
    if (tid == 0) {
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        if (s < num_k2) {
          uint16_t* sa = p_smem + s * STAGE_ELEMS;
          uint16_t* sb = sa + A_ELEMS;
          mbarrier_arrive_expect_tx(&mbar[3 + s], STAGE_BYTES);
          tma_load_2d(sa, &tmap_u, &mbar[3 + s], s * BK, m0);
          tma_load_2d(sb, &tmap_w1, &mbar[3 + s], n0, s * BK);
        }
      }
    }

    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = warp_m * WM + mi * 16 + gid;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&smem_dh[r0 * BN + c0]) = make_float2(acc_dh[mi][ni][0], acc_dh[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem_dh[r1 * BN + c0]) = make_float2(acc_dh[mi][ni][2], acc_dh[mi][ni][3]);
      }
    }
  }

  // Prefetch p_f32 into L2 during Phase 2!
  {
    const int pr = tid >> 1;
    const int pc = (tid & 1) * 32;
    const int row = m0 + pr;
    if (row < M) prefetch_l2(p_f32 + static_cast<int64_t>(row) * H + n0 + pc);
  }

  // ---- PHASE 2: BF16 u_x_bf16 @ W1_bf16^T (3 stages x 8 KB = 24 KB) ----
  const int num_k2 = K_x / BK;
  float acc_up[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_up[mi][ni][0] = 0.0f; acc_up[mi][ni][1] = 0.0f; acc_up[mi][ni][2] = 0.0f; acc_up[mi][ni][3] = 0.0f;
    }

  int st = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < num_k2; ++kt) {
    const int kn = kt + 2;
    if (tid == 0 && kn < num_k2) {
      const int ns = kn % 3;
      uint16_t* sa = p_smem + ns * STAGE_ELEMS;
      uint16_t* sb = sa + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[3 + ns], STAGE_BYTES);
      tma_load_2d(sa, &tmap_u, &mbar[3 + ns], kn * BK, m0);
      tma_load_2d(sb, &tmap_w1, &mbar[3 + ns], n0, kn * BK);
    }
    mbarrier_try_wait_parity(&mbar[3 + st], ph);
    const uint16_t* sa = p_smem + st * STAGE_ELEMS;
    const uint16_t* sb = sa + A_ELEMS;
    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fu[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz64_bf16_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], smem_u32addr(sa + r * BK + c));
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int br = ks + b_k_off;
        const int bc = swiz128_bf16_col(br, ni2 * 8 + b_n_off);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans_u32(b0, b1, b2, b3, smem_u32addr(sb + br * BN + bc));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_up[mi][ni2][0], acc_up[mi][ni2][1], acc_up[mi][ni2][2], acc_up[mi][ni2][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], b0, b1);
          mma_m16n8k16_bf16(acc_up[mi][ni2 + 1][0], acc_up[mi][ni2 + 1][1], acc_up[mi][ni2 + 1][2], acc_up[mi][ni2 + 1][3],
                            fu[mi][0], fu[mi][1], fu[mi][2], fu[mi][3], b2, b3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++st;
    if (st == 3) { st = 0; ph ^= 1u; }
  }

  // Stage ep_up (17.4 KB) into p_smem, read dh from smem_dh + p_f32 coalesced float4!
  constexpr int EP_STRIDE = BN + 4;
  float* ep_up = reinterpret_cast<float*>(p_smem);
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_up[r0 * EP_STRIDE + c0]) = make_float2(acc_up[mi][ni][0], acc_up[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_up[r1 * EP_STRIDE + c0]) = make_float2(acc_up[mi][ni][2], acc_up[mi][ni][3]);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* p_in4 = reinterpret_cast<const float4*>(p_f32);
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);
  float4* dp_out4 = reinterpret_cast<float4*>(d_p_b1_f32);

  #pragma unroll
  for (int r = r_start; r < BM; r += 8) {
    const int row = m0 + r;
    if (row < M) {
      const int64_t idx = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
      const float4 dh = *reinterpret_cast<const float4*>(&smem_dh[r * BN + cv * 4]);
      const float4 up = *reinterpret_cast<const float4*>(&ep_up[r * EP_STRIDE + cv * 4]);
      const float4 pv = ld_cs_f4(p_in4 + idx);
      const float sx = sigmoid_f32(pv.x), cx = 1.0f - sx;
      const float sy = sigmoid_f32(pv.y), cy = 1.0f - sy;
      const float sz = sigmoid_f32(pv.z), cz = 1.0f - sz;
      const float sw = sigmoid_f32(pv.w), cw = 1.0f - sw;
      const float4 uh = make_float4(
          up.x * sx * (1.0f + pv.x * cx), up.y * sy * (1.0f + pv.y * cy),
          up.z * sz * (1.0f + pv.z * cz), up.w * sw * (1.0f + pv.w * cw));
      const float4 dp = make_float4(
          up.x * dh.x * (sx * cx) * (2.0f + pv.x * (cx - sx)),
          up.y * dh.y * (sy * cy) * (2.0f + pv.y * (cy - sy)),
          up.z * dh.z * (sz * cz) * (2.0f + pv.z * (cz - sz)),
          up.w * dh.w * (sw * cw) * (2.0f + pv.w * (cw - sw)));
      uh_out4[idx] = uh;
      uh_bf16_u2[idx] = pack_f4_to_bf16_u2(uh);
      st_cs_f4(dp_out4 + idx, dp);
    }
  }
}
