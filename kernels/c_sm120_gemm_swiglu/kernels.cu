#include "sm120_ptx.cuh"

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

// =============================================================================
// FAMILY 1A: 2-Block/SM TMA TF32 Dual-Half W1 + SwiGLU Fwd (64x64_s2)
// =============================================================================
template <int BM, int BN_HALF, int STAGES, int WARPS_M, int WARPS_N, int P_MODE = 0>
__device__ __forceinline__ void tf32_w1_swiglu_fwd_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const float* __restrict__ b1, void* __restrict__ p_out, uint8_t* __restrict__ p_scale,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  constexpr int BK = 32;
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
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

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
        ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
        bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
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

  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_v = smem_base;
  float* ep_g = ep_v + BM * EP_STRIDE;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_v[r0 * EP_STRIDE + c0]) = make_float2(acc_v[mi][ni][0], acc_v[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_v[r1 * EP_STRIDE + c0]) = make_float2(acc_v[mi][ni][2], acc_v[mi][ni][3]);
      *reinterpret_cast<float2*>(&ep_g[r0 * EP_STRIDE + c0]) = make_float2(acc_g[mi][ni][0], acc_g[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_g[r1 * EP_STRIDE + c0]) = make_float2(acc_g[mi][ni][2], acc_g[mi][ni][3]);
    }
  }
  __syncthreads();

  constexpr int VEC_COLS = BN_HALF / 4;
  constexpr int ROW_STRIDE = NUM_THREADS / VEC_COLS;
  const int cv = tid & (VEC_COLS - 1);
  const int r_start = tid / VEC_COLS;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;

  const float4* b1_v4 = reinterpret_cast<const float4*>(b1);
  float4* h_out4 = reinterpret_cast<float4*>(h_f32);
  uint2* h_bf16_u2 = reinterpret_cast<uint2*>(h_bf16);
  const float4 bv = ld_nc_f4(b1_v4 + n0_vec + cv);
  const float4 bg = ld_nc_f4(b1_v4 + h_stride4 + n0_vec + cv);

  #pragma unroll
  for (int r = r_start; r < BM; r += ROW_STRIDE) {
    const int row = m0 + r;
    const bool ok = (row < M);
    float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 gg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int64_t p_row = 0;
    if (ok) {
      vv = *reinterpret_cast<const float4*>(&ep_v[r * EP_STRIDE + cv * 4]);
      gg = *reinterpret_cast<const float4*>(&ep_g[r * EP_STRIDE + cv * 4]);
      vv.x += bv.x; vv.y += bv.y; vv.z += bv.z; vv.w += bv.w;
      gg.x += bg.x; gg.y += bg.y; gg.z += bg.z; gg.w += bg.w;
      p_row = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
    }
    store_act_f4<P_MODE>(vv, ok, p_out, p_scale, p_row);
    store_act_f4<P_MODE>(gg, ok, p_out, p_scale, p_row + h_stride4);
    if (ok) {
      const float4 hh = make_float4(
          vv.x * sigmoid_f32(gg.x), vv.y * sigmoid_f32(gg.y),
          vv.z * sigmoid_f32(gg.z), vv.w * sigmoid_f32(gg.w));
      const int64_t h_row = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
      h_out4[h_row] = hh;
      st_cs_u2(h_bf16_u2 + h_row, pack_f4_to_bf16_u2(hh));
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_swiglu_fwd_64x64_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, float* __restrict__ p_f32,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  tf32_w1_swiglu_fwd_impl<64, 64, 2, 2, 2, 0>(tmap_a, tmap_b, b1, p_f32, nullptr, h_f32, h_bf16, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_swiglu_fwd_64x64_s2_p16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, void* __restrict__ p_f16, uint8_t* __restrict__ p_scale,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  tf32_w1_swiglu_fwd_impl<64, 64, 2, 2, 2, 1>(tmap_a, tmap_b, b1, p_f16, p_scale, h_f32, h_bf16, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_swiglu_fwd_64x64_s2_ps16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, void* __restrict__ p_f16, uint8_t* __restrict__ p_scale,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  tf32_w1_swiglu_fwd_impl<64, 64, 2, 2, 2, 2>(tmap_a, tmap_b, b1, p_f16, p_scale, h_f32, h_bf16, M, H, K);
}

// =============================================================================
// FAMILY 1B: PERSISTENT WARP-SPECIALIZED TMA TF32 Dual-Half W1 + SwiGLU Fwd
//   160 threads = 4 MMA Consumer Warps (128t) + 1 TMA Producer Warp (32t)
//   STAGES=3 (72 KB) + separate 32-row ep_smem (17.4 KB) = 89.5 KB (<= 99 KB)
//   ZERO __syncthreads() in K-loop! Producer preloads Tile T+1 during Tile T epilogue!
// =============================================================================
template <int P_MODE = 0>
__device__ __forceinline__ void tf32_w1_swiglu_fwd_ws_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const float* __restrict__ b1, void* __restrict__ p_out, uint8_t* __restrict__ p_scale,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 32, STAGES = 3;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN_HALF * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);
  constexpr int EP_STRIDE = BN_HALF + 4; // 68 floats
  constexpr int EP_HALF_ELEMS = 32 * EP_STRIDE; // 32 rows

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_stages = reinterpret_cast<float*>(smem_raw);
  float* ep_v = reinterpret_cast<float*>(smem_raw + STAGES * STAGE_BYTES);
  float* ep_g = ep_v + EP_HALF_ELEMS;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(ep_g + EP_HALF_ELEMS);
  uint64_t* empty_mbar = full_mbar + STAGES;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], 128);
    }
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  const int total_tiles = num_m * num_n;
  const int num_k = K / BK;

  if (warp_id == 4) {
    // TMA Producer Warp
    if (lane == 0) {
      int stage = 0;
      uint32_t prod_phase = 1u; // inverted so first STAGES iterations pass immediately!
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
        const int m0 = bm * BM;
        const int n0 = bn * BN_HALF;
        for (int kt = 0; kt < num_k; ++kt) {
          mbarrier_try_wait_parity(&empty_mbar[stage], prod_phase);
          float* s_a = smem_stages + stage * STAGE_ELEMS;
          float* s_bv = s_a + A_ELEMS;
          float* s_bg = s_bv + B_ELEMS;
          mbarrier_arrive_expect_tx(&full_mbar[stage], STAGE_BYTES);
          tma_load_2d(s_a, &tmap_a, &full_mbar[stage], kt * BK, m0);
          tma_load_2d(s_bv, &tmap_b, &full_mbar[stage], kt * BK, n0);
          tma_load_2d(s_bg, &tmap_b, &full_mbar[stage], kt * BK, H + n0);
          ++stage;
          if (stage == STAGES) { stage = 0; prod_phase ^= 1u; }
        }
      }
    }
  } else {
    // 4 MMA Consumer Warps (tid 0..127)
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int a_col_off = (lane & 16) ? 4 : 0;
    const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
    const int b_col_off = (lane & 8) ? 4 : 0;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    constexpr int VEC_COLS = BN_HALF / 4; // 16
    constexpr int ROW_STRIDE = 128 / VEC_COLS; // 8
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    const float4* b1_v4 = reinterpret_cast<const float4*>(b1);
    float4* h_out4 = reinterpret_cast<float4*>(h_f32);
    uint2* h_bf16_u2 = reinterpret_cast<uint2*>(h_bf16);

    int stage = 0;
    uint32_t cons_phase = 0u;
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
        mbarrier_try_wait_parity(&full_mbar[stage], cons_phase);
        const float* s_a = smem_stages + stage * STAGE_ELEMS;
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
            ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
            bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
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
        mbarrier_arrive(&empty_mbar[stage]);
        ++stage;
        if (stage == STAGES) { stage = 0; cons_phase ^= 1u; }
      }

      // 2-pass 32-row epilogue (runs CONCURRENTLY with Producer preloading Tile T+1!)
      const int n0_vec = n0 >> 2;
      const float4 bv = ld_nc_f4(b1_v4 + n0_vec + cv);
      const float4 bg = ld_nc_f4(b1_v4 + h_stride4 + n0_vec + cv);

      #pragma unroll
      for (int wp = 0; wp < 2; ++wp) {
        if (warp_m == wp) {
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = mi * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
              const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
              *reinterpret_cast<float2*>(&ep_v[r0 * EP_STRIDE + c0]) = make_float2(acc_v[mi][ni][0], acc_v[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep_v[r1 * EP_STRIDE + c0]) = make_float2(acc_v[mi][ni][2], acc_v[mi][ni][3]);
              *reinterpret_cast<float2*>(&ep_g[r0 * EP_STRIDE + c0]) = make_float2(acc_g[mi][ni][0], acc_g[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep_g[r1 * EP_STRIDE + c0]) = make_float2(acc_g[mi][ni][2], acc_g[mi][ni][3]);
            }
          }
        }
        bar_sync_128();
        #pragma unroll
        for (int r = r_start; r < 32; r += ROW_STRIDE) {
          const int row = m0 + wp * 32 + r;
          const bool ok = (row < M);
          float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          float4 gg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          int64_t p_row = 0;
          if (ok) {
            vv = *reinterpret_cast<const float4*>(&ep_v[r * EP_STRIDE + cv * 4]);
            gg = *reinterpret_cast<const float4*>(&ep_g[r * EP_STRIDE + cv * 4]);
            vv.x += bv.x; vv.y += bv.y; vv.z += bv.z; vv.w += bv.w;
            gg.x += bg.x; gg.y += bg.y; gg.z += bg.z; gg.w += bg.w;
            p_row = static_cast<int64_t>(row) * p_stride4 + n0_vec + cv;
          }
          store_act_f4<P_MODE>(vv, ok, p_out, p_scale, p_row);
          store_act_f4<P_MODE>(gg, ok, p_out, p_scale, p_row + h_stride4);
          if (ok) {
            const float4 hh = make_float4(
                vv.x * sigmoid_f32(gg.x), vv.y * sigmoid_f32(gg.y),
                vv.z * sigmoid_f32(gg.z), vv.w * sigmoid_f32(gg.w));
            const int64_t h_row = static_cast<int64_t>(row) * h_stride4 + n0_vec + cv;
            h_out4[h_row] = hh;
            st_cs_u2(h_bf16_u2 + h_row, pack_f4_to_bf16_u2(hh));
          }
        }
        bar_sync_128();
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_swiglu_fwd_ws_64x64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, float* __restrict__ p_f32,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  tf32_w1_swiglu_fwd_ws_impl<0>(tmap_a, tmap_b, b1, p_f32, nullptr, h_f32, h_bf16, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_swiglu_fwd_ws_64x64_s3_p16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, void* __restrict__ p_f16, uint8_t* __restrict__ p_scale,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  tf32_w1_swiglu_fwd_ws_impl<1>(tmap_a, tmap_b, b1, p_f16, p_scale, h_f32, h_bf16, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_swiglu_fwd_ws_64x64_s3_ps16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ b1, void* __restrict__ p_f16, uint8_t* __restrict__ p_scale,
    float* __restrict__ h_f32, uint16_t* __restrict__ h_bf16, int M, int H, int K) {
  tf32_w1_swiglu_fwd_ws_impl<2>(tmap_a, tmap_b, b1, p_f16, p_scale, h_f32, h_bf16, M, H, K);
}

// =============================================================================
// FAMILY 2A: BF16 Dual-Half W1 + L2-Prefetched gate_b2 (2-Blk/SM AND Warp-Spec Persistent!)
// =============================================================================
template <int P_MODE = 0, int DH_MODE = 0, int DP_MODE = 0>
__device__ __forceinline__ void bf16_w1_gate_b2_64x64_s2_pf_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ d_p_b1_out, uint8_t* __restrict__ d_p_b1_scale, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 64, STAGES = 2;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BK * BN_HALF;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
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
  if (tid == 0 && num_k > 0) {
    uint16_t* s_a = smem_base;
    uint16_t* s_bv = s_a + A_ELEMS;
    uint16_t* s_bg = s_bv + B_ELEMS;
    mbarrier_arrive_expect_tx(&mbar[0], STAGE_BYTES);
    tma_load_2d(s_a, &tmap_a, &mbar[0], 0, m0);
    tma_load_2d(s_bv, &tmap_b, &mbar[0], n0, 0);
    tma_load_2d(s_bg, &tmap_b, &mbar[0], H + n0, 0);
  }

  {
    const int pr = tid >> 1;
    const int pc = (tid & 1) * 32;
    const int row = m0 + pr;
    if (row < M) {
      const int64_t p_stride_f = static_cast<int64_t>(H) * 2;
      if constexpr (P_MODE == 0) {
        const float* pf = reinterpret_cast<const float*>(p_in);
        prefetch_l2(pf + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
        prefetch_l2(pf + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
      } else if ((tid & 1) == 0) {
        const uint16_t* ph = reinterpret_cast<const uint16_t*>(p_in);
        prefetch_l2(ph + static_cast<int64_t>(row) * p_stride_f + n0);
        prefetch_l2(ph + static_cast<int64_t>(row) * p_stride_f + H + n0);
      }
      if constexpr (DH_MODE == 0) {
        prefetch_l2(reinterpret_cast<const float*>(dh_in) + static_cast<int64_t>(row) * H + n0 + pc);
      } else if ((tid & 1) == 0) {
        prefetch_l2(reinterpret_cast<const uint16_t*>(dh_in) + static_cast<int64_t>(row) * H + n0);
      }
    }
  }

  float acc_uv[M_ITERS][N_ITERS][4];
  float acc_ug[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
      acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 8 : 0;
  const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + 1;
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next & 1;
      uint16_t* ns_a = smem_base + ns * STAGE_ELEMS;
      uint16_t* ns_bv = ns_a + A_ELEMS;
      uint16_t* ns_bg = ns_bv + B_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      tma_load_2d(ns_bv, &tmap_b, &mbar[ns], n0, k_next * BK);
      tma_load_2d(ns_bg, &tmap_b, &mbar[ns], H + n0, k_next * BK);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const uint16_t* s_a = smem_base + stage * STAGE_ELEMS;
    const uint16_t* s_bv = s_a + A_ELEMS;
    const uint16_t* s_bg = s_bv + B_ELEMS;

    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      uint32_t fa[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_row_off + mi * 16;
        const int c = swiz128_bf16_col(r, ks + a_col_off);
        ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
      }
      const int bk = ks + b_k_off;
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int bn_c = swiz128_bf16_col(bk, b_n_off + ni2 * 8);
        uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
        ldmatrix_x4_trans_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + bk * BN_HALF + bn_c));
        ldmatrix_x4_trans_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + bk * BN_HALF + bn_c));
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_bf16(acc_uv[mi][ni2][0], acc_uv[mi][ni2][1], acc_uv[mi][ni2][2], acc_uv[mi][ni2][3],
                            fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bv0, bv1);
          mma_m16n8k16_bf16(acc_uv[mi][ni2 + 1][0], acc_uv[mi][ni2 + 1][1], acc_uv[mi][ni2 + 1][2], acc_uv[mi][ni2 + 1][3],
                            fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bv2, bv3);
          mma_m16n8k16_bf16(acc_ug[mi][ni2][0], acc_ug[mi][ni2][1], acc_ug[mi][ni2][2], acc_ug[mi][ni2][3],
                            fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bg0, bg1);
          mma_m16n8k16_bf16(acc_ug[mi][ni2 + 1][0], acc_ug[mi][ni2 + 1][1], acc_ug[mi][ni2 + 1][2], acc_ug[mi][ni2 + 1][3],
                            fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    stage ^= 1;
    if (stage == 0) phase ^= 1u;
  }

  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_uv = reinterpret_cast<float*>(smem_raw);
  float* ep_ug = ep_uv + BM * EP_STRIDE;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_uv[r0 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][0], acc_uv[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_uv[r1 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][2], acc_uv[mi][ni][3]);
      *reinterpret_cast<float2*>(&ep_ug[r0 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][0], acc_ug[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_ug[r1 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][2], acc_ug[mi][ni][3]);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);

  #pragma unroll
  for (int r = r_start; r < BM; r += 16) {
    const int row0 = m0 + r;
    const int row1 = m0 + r + 8;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);
    float4 vv0, gg0, dh0, uv0, ug0, vv1, gg1, dh1, uv1, ug1;
    int64_t p_idx0 = 0, h_idx0 = 0, p_idx1 = 0, h_idx1 = 0;
    if (ok0) {
      p_idx0 = static_cast<int64_t>(row0) * p_stride4 + n0_vec + cv;
      h_idx0 = static_cast<int64_t>(row0) * h_stride4 + n0_vec + cv;
      vv0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0);
      gg0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0 + h_stride4);
      dh0 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx0);
      uv0 = *reinterpret_cast<const float4*>(&ep_uv[r * EP_STRIDE + cv * 4]);
      ug0 = *reinterpret_cast<const float4*>(&ep_ug[r * EP_STRIDE + cv * 4]);
    }
    if (ok1) {
      p_idx1 = static_cast<int64_t>(row1) * p_stride4 + n0_vec + cv;
      h_idx1 = static_cast<int64_t>(row1) * h_stride4 + n0_vec + cv;
      vv1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1);
      gg1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1 + h_stride4);
      dh1 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx1);
      uv1 = *reinterpret_cast<const float4*>(&ep_uv[(r + 8) * EP_STRIDE + cv * 4]);
      ug1 = *reinterpret_cast<const float4*>(&ep_ug[(r + 8) * EP_STRIDE + cv * 4]);
    }
    float4 dpv0 = make_float4(0,0,0,0), dpg0 = make_float4(0,0,0,0);
    if (ok0) {
      float4 uh0;
      gate_b2_f4_step(vv0, gg0, dh0, uv0, ug0, uh0, dpv0, dpg0);
      uh_out4[h_idx0] = uh0;
      uh_bf16_u2[h_idx0] = pack_f4_to_bf16_u2(uh0);
    }
    store_act_f4<DP_MODE>(dpv0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0);
    store_act_f4<DP_MODE>(dpg0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0 + h_stride4);

    float4 dpv1 = make_float4(0,0,0,0), dpg1 = make_float4(0,0,0,0);
    if (ok1) {
      float4 uh1;
      gate_b2_f4_step(vv1, gg1, dh1, uv1, ug1, uh1, dpv1, dpg1);
      uh_out4[h_idx1] = uh1;
      uh_bf16_u2[h_idx1] = pack_f4_to_bf16_u2(uh1);
    }
    store_act_f4<DP_MODE>(dpv1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1);
    store_act_f4<DP_MODE>(dpg1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1 + h_stride4);
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_bf16_w1_gate_b2_64x64_s2_pf(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  bf16_w1_gate_b2_64x64_s2_pf_impl<0, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, dh_f32, nullptr, u_h_f32, u_h_bf16, d_p_b1_f32, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_bf16_w1_gate_b2_64x64_s2_pf_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  bf16_w1_gate_b2_64x64_s2_pf_impl<1, 0, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_bf16_w1_gate_b2_64x64_s2_pf_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  bf16_w1_gate_b2_64x64_s2_pf_impl<2, 2, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_bf16_w1_gate_b2_64x64_s2_pf_q3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  bf16_w1_gate_b2_64x64_s2_pf_impl<2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}

template <int P_MODE = 0, int DH_MODE = 0, int DP_MODE = 0>
__device__ __forceinline__ void bf16_w1_gate_b2_ws_64x64_s3_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ d_p_b1_out, uint8_t* __restrict__ d_p_b1_scale, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 64, STAGES = 3;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BK * BN_HALF;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(uint16_t);
  constexpr int EP_STRIDE = BN_HALF + 4;
  constexpr int EP_HALF_ELEMS = 32 * EP_STRIDE;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* smem_stages = reinterpret_cast<uint16_t*>(smem_raw);
  float* ep_uv = reinterpret_cast<float*>(smem_raw + STAGES * STAGE_BYTES);
  float* ep_ug = ep_uv + EP_HALF_ELEMS;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(ep_ug + EP_HALF_ELEMS);
  uint64_t* empty_mbar = full_mbar + STAGES;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], 128);
    }
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  const int total_tiles = num_m * num_n;
  const int num_k = K / BK;

  if (warp_id == 4) {
    if (lane == 0) {
      int stage = 0;
      uint32_t prod_phase = 1u;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
        const int m0 = bm * BM;
        const int n0 = bn * BN_HALF;
        for (int kt = 0; kt < num_k; ++kt) {
          mbarrier_try_wait_parity(&empty_mbar[stage], prod_phase);
          uint16_t* s_a = smem_stages + stage * STAGE_ELEMS;
          uint16_t* s_bv = s_a + A_ELEMS;
          uint16_t* s_bg = s_bv + B_ELEMS;
          mbarrier_arrive_expect_tx(&full_mbar[stage], STAGE_BYTES);
          tma_load_2d(s_a, &tmap_a, &full_mbar[stage], kt * BK, m0);
          tma_load_2d(s_bv, &tmap_b, &full_mbar[stage], n0, kt * BK);
          tma_load_2d(s_bg, &tmap_b, &full_mbar[stage], H + n0, kt * BK);
          ++stage;
          if (stage == STAGES) { stage = 0; prod_phase ^= 1u; }
        }
      }
    }
  } else {
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int a_col_off = (lane & 16) ? 8 : 0;
    const int b_k_off = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int b_n_off = warp_n * WN + ((lane & 16) ? 8 : 0);
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
    uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);

    int stage = 0;
    uint32_t cons_phase = 0u;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int bm, bn;
      swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
      const int m0 = bm * BM;
      const int n0 = bn * BN_HALF;

      {
        const int pr = tid >> 1;
        const int pc = (tid & 1) * 32;
        const int row = m0 + pr;
        if (row < M) {
          const int64_t p_stride_f = static_cast<int64_t>(H) * 2;
          if constexpr (P_MODE == 0) {
            const float* pf = reinterpret_cast<const float*>(p_in);
            prefetch_l2(pf + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
            prefetch_l2(pf + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
          } else if ((tid & 1) == 0) {
            const uint16_t* ph = reinterpret_cast<const uint16_t*>(p_in);
            prefetch_l2(ph + static_cast<int64_t>(row) * p_stride_f + n0);
            prefetch_l2(ph + static_cast<int64_t>(row) * p_stride_f + H + n0);
          }
          if constexpr (DH_MODE == 0) {
            prefetch_l2(reinterpret_cast<const float*>(dh_in) + static_cast<int64_t>(row) * H + n0 + pc);
          } else if ((tid & 1) == 0) {
            prefetch_l2(reinterpret_cast<const uint16_t*>(dh_in) + static_cast<int64_t>(row) * H + n0);
          }
        }
      }

      float acc_uv[M_ITERS][N_ITERS][4];
      float acc_ug[M_ITERS][N_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
          acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
        }

      for (int kt = 0; kt < num_k; ++kt) {
        mbarrier_try_wait_parity(&full_mbar[stage], cons_phase);
        const uint16_t* s_a = smem_stages + stage * STAGE_ELEMS;
        const uint16_t* s_bv = s_a + A_ELEMS;
        const uint16_t* s_bg = s_bv + B_ELEMS;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
          uint32_t fa[M_ITERS][4];
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r = a_row_off + mi * 16;
            const int c = swiz128_bf16_col(r, ks + a_col_off);
            ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + c));
          }
          const int bk = ks + b_k_off;
          #pragma unroll
          for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
            const int bn_c = swiz128_bf16_col(bk, b_n_off + ni2 * 8);
            uint32_t bv0, bv1, bv2, bv3, bg0, bg1, bg2, bg3;
            ldmatrix_x4_trans_u32(bv0, bv1, bv2, bv3, smem_u32addr(s_bv + bk * BN_HALF + bn_c));
            ldmatrix_x4_trans_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + bk * BN_HALF + bn_c));
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              mma_m16n8k16_bf16(acc_uv[mi][ni2][0], acc_uv[mi][ni2][1], acc_uv[mi][ni2][2], acc_uv[mi][ni2][3],
                                fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bv0, bv1);
              mma_m16n8k16_bf16(acc_uv[mi][ni2 + 1][0], acc_uv[mi][ni2 + 1][1], acc_uv[mi][ni2 + 1][2], acc_uv[mi][ni2 + 1][3],
                                fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bv2, bv3);
              mma_m16n8k16_bf16(acc_ug[mi][ni2][0], acc_ug[mi][ni2][1], acc_ug[mi][ni2][2], acc_ug[mi][ni2][3],
                                fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bg0, bg1);
              mma_m16n8k16_bf16(acc_ug[mi][ni2 + 1][0], acc_ug[mi][ni2 + 1][1], acc_ug[mi][ni2 + 1][2], acc_ug[mi][ni2 + 1][3],
                                fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bg2, bg3);
            }
          }
        }
        fence_proxy_async_cta();
        mbarrier_arrive(&empty_mbar[stage]);
        ++stage;
        if (stage == STAGES) { stage = 0; cons_phase ^= 1u; }
      }

      const int n0_vec = n0 >> 2;
      #pragma unroll
      for (int wp = 0; wp < 2; ++wp) {
        if (warp_m == wp) {
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = mi * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
              const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
              *reinterpret_cast<float2*>(&ep_uv[r0 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][0], acc_uv[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep_uv[r1 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][2], acc_uv[mi][ni][3]);
              *reinterpret_cast<float2*>(&ep_ug[r0 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][0], acc_ug[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep_ug[r1 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][2], acc_ug[mi][ni][3]);
            }
          }
        }
        bar_sync_128();
        #pragma unroll
        for (int r = r_start; r < 32; r += 16) {
          const int row0 = m0 + wp * 32 + r;
          const int row1 = row0 + 8;
          const bool ok0 = (row0 < M);
          const bool ok1 = (row1 < M);
          float4 vv0, gg0, dh0, uv0, ug0, vv1, gg1, dh1, uv1, ug1;
          int64_t p_idx0 = 0, h_idx0 = 0, p_idx1 = 0, h_idx1 = 0;
          if (ok0) {
            p_idx0 = static_cast<int64_t>(row0) * p_stride4 + n0_vec + cv;
            h_idx0 = static_cast<int64_t>(row0) * h_stride4 + n0_vec + cv;
            vv0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0);
            gg0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0 + h_stride4);
            dh0 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx0);
            uv0 = *reinterpret_cast<const float4*>(&ep_uv[r * EP_STRIDE + cv * 4]);
            ug0 = *reinterpret_cast<const float4*>(&ep_ug[r * EP_STRIDE + cv * 4]);
          }
          if (ok1) {
            p_idx1 = static_cast<int64_t>(row1) * p_stride4 + n0_vec + cv;
            h_idx1 = static_cast<int64_t>(row1) * h_stride4 + n0_vec + cv;
            vv1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1);
            gg1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1 + h_stride4);
            dh1 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx1);
            uv1 = *reinterpret_cast<const float4*>(&ep_uv[(r + 8) * EP_STRIDE + cv * 4]);
            ug1 = *reinterpret_cast<const float4*>(&ep_ug[(r + 8) * EP_STRIDE + cv * 4]);
          }
          float4 dpv0 = make_float4(0,0,0,0), dpg0 = make_float4(0,0,0,0);
          if (ok0) {
            float4 uh0;
            gate_b2_f4_step(vv0, gg0, dh0, uv0, ug0, uh0, dpv0, dpg0);
            uh_out4[h_idx0] = uh0;
            uh_bf16_u2[h_idx0] = pack_f4_to_bf16_u2(uh0);
          }
          store_act_f4<DP_MODE>(dpv0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0);
          store_act_f4<DP_MODE>(dpg0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0 + h_stride4);

          float4 dpv1 = make_float4(0,0,0,0), dpg1 = make_float4(0,0,0,0);
          if (ok1) {
            float4 uh1;
            gate_b2_f4_step(vv1, gg1, dh1, uv1, ug1, uh1, dpv1, dpg1);
            uh_out4[h_idx1] = uh1;
            uh_bf16_u2[h_idx1] = pack_f4_to_bf16_u2(uh1);
          }
          store_act_f4<DP_MODE>(dpv1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1);
          store_act_f4<DP_MODE>(dpg1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1 + h_stride4);
        }
        bar_sync_128();
      }
    }
  }
}


extern "C" __global__ __launch_bounds__(160, 1) void sm120_bf16_w1_gate_b2_ws_64x64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  bf16_w1_gate_b2_ws_64x64_s3_impl<0, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, dh_f32, nullptr, u_h_f32, u_h_bf16, d_p_b1_f32, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_bf16_w1_gate_b2_ws_64x64_s3_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  bf16_w1_gate_b2_ws_64x64_s3_impl<1, 0, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_bf16_w1_gate_b2_ws_64x64_s3_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  bf16_w1_gate_b2_ws_64x64_s3_impl<2, 2, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_bf16_w1_gate_b2_ws_64x64_s3_q3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  bf16_w1_gate_b2_ws_64x64_s3_impl<2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}

// =============================================================================
// FAMILY 2B: Node B2-b1 TF32 Dual-Half W1 + gate_b2 (2-Blk/SM AND Warp-Spec Persistent!)
// =============================================================================
template <int P_MODE = 0, int DH_MODE = 0, int DP_MODE = 0>
__device__ __forceinline__ void tf32_w1_gate_b2_64x64_s2_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ d_p_b1_out, uint8_t* __restrict__ d_p_b1_scale, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 32, STAGES = 2;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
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
    mbarrier_init(&mbar[0], 1); mbarrier_init(&mbar[1], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K / BK;
  if (tid == 0 && num_k > 0) {
    float* s_a = smem_base;
    float* s_bv = s_a + A_ELEMS;
    float* s_bg = s_bv + B_ELEMS;
    mbarrier_arrive_expect_tx(&mbar[0], STAGE_BYTES);
    tma_load_2d(s_a, &tmap_a, &mbar[0], 0, m0);
    tma_load_2d(s_bv, &tmap_b, &mbar[0], 0, n0);
    tma_load_2d(s_bg, &tmap_b, &mbar[0], 0, H + n0);
  }

  float acc_uv[M_ITERS][N_ITERS][4];
  float acc_ug[M_ITERS][N_ITERS][4];
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
      acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
    }

  const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_col_off = (lane & 16) ? 4 : 0;
  const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
  const int b_col_off = (lane & 8) ? 4 : 0;

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + 1;
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next & 1;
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
        ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
        bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
        bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc_uv[mi][ni2][0], acc_uv[mi][ni2][1], acc_uv[mi][ni2][2], acc_uv[mi][ni2][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv0, bv1);
          mma_m16n8k8_tf32(acc_uv[mi][ni2 + 1][0], acc_uv[mi][ni2 + 1][1], acc_uv[mi][ni2 + 1][2], acc_uv[mi][ni2 + 1][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv2, bv3);
          mma_m16n8k8_tf32(acc_ug[mi][ni2][0], acc_ug[mi][ni2][1], acc_ug[mi][ni2][2], acc_ug[mi][ni2][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg0, bg1);
          mma_m16n8k8_tf32(acc_ug[mi][ni2 + 1][0], acc_ug[mi][ni2 + 1][1], acc_ug[mi][ni2 + 1][2], acc_ug[mi][ni2 + 1][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg2, bg3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    stage ^= 1;
    if (stage == 0) phase ^= 1u;
  }

  constexpr int EP_STRIDE = BN_HALF + 4;
  float* ep_uv = smem_base;
  float* ep_ug = ep_uv + BM * EP_STRIDE;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_uv[r0 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][0], acc_uv[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_uv[r1 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][2], acc_uv[mi][ni][3]);
      *reinterpret_cast<float2*>(&ep_ug[r0 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][0], acc_ug[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_ug[r1 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][2], acc_ug[mi][ni][3]);
    }
  }
  __syncthreads();

  const int cv = tid & 15;
  const int r_start = tid >> 4;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
  uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);

  #pragma unroll
  for (int r = r_start; r < BM; r += 16) {
    const int row0 = m0 + r;
    const int row1 = m0 + r + 8;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);
    float4 vv0, gg0, dh0, uv0, ug0, vv1, gg1, dh1, uv1, ug1;
    int64_t p_idx0 = 0, h_idx0 = 0, p_idx1 = 0, h_idx1 = 0;
    if (ok0) {
      p_idx0 = static_cast<int64_t>(row0) * p_stride4 + n0_vec + cv;
      h_idx0 = static_cast<int64_t>(row0) * h_stride4 + n0_vec + cv;
      vv0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0);
      gg0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0 + h_stride4);
      dh0 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx0);
      uv0 = *reinterpret_cast<const float4*>(&ep_uv[r * EP_STRIDE + cv * 4]);
      ug0 = *reinterpret_cast<const float4*>(&ep_ug[r * EP_STRIDE + cv * 4]);
    }
    if (ok1) {
      p_idx1 = static_cast<int64_t>(row1) * p_stride4 + n0_vec + cv;
      h_idx1 = static_cast<int64_t>(row1) * h_stride4 + n0_vec + cv;
      vv1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1);
      gg1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1 + h_stride4);
      dh1 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx1);
      uv1 = *reinterpret_cast<const float4*>(&ep_uv[(r + 8) * EP_STRIDE + cv * 4]);
      ug1 = *reinterpret_cast<const float4*>(&ep_ug[(r + 8) * EP_STRIDE + cv * 4]);
    }
    float4 dpv0 = make_float4(0,0,0,0), dpg0 = make_float4(0,0,0,0);
    if (ok0) {
      float4 uh0;
      gate_b2_f4_step(vv0, gg0, dh0, uv0, ug0, uh0, dpv0, dpg0);
      uh_out4[h_idx0] = uh0;
      uh_bf16_u2[h_idx0] = pack_f4_to_bf16_u2(uh0);
    }
    store_act_f4<DP_MODE>(dpv0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0);
    store_act_f4<DP_MODE>(dpg0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0 + h_stride4);

    float4 dpv1 = make_float4(0,0,0,0), dpg1 = make_float4(0,0,0,0);
    if (ok1) {
      float4 uh1;
      gate_b2_f4_step(vv1, gg1, dh1, uv1, ug1, uh1, dpv1, dpg1);
      uh_out4[h_idx1] = uh1;
      uh_bf16_u2[h_idx1] = pack_f4_to_bf16_u2(uh1);
    }
    store_act_f4<DP_MODE>(dpv1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1);
    store_act_f4<DP_MODE>(dpg1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1 + h_stride4);
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_gate_b2_64x64_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  tf32_w1_gate_b2_64x64_s2_impl<0, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, dh_f32, nullptr, u_h_f32, u_h_bf16, d_p_b1_f32, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_gate_b2_64x64_s2_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  tf32_w1_gate_b2_64x64_s2_impl<1, 0, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_gate_b2_64x64_s2_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  tf32_w1_gate_b2_64x64_s2_impl<2, 2, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w1_gate_b2_64x64_s2_q3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  tf32_w1_gate_b2_64x64_s2_impl<2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}

template <int P_MODE = 0, int DH_MODE = 0, int DP_MODE = 0>
__device__ __forceinline__ void tf32_w1_gate_b2_ws_64x64_s3_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ d_p_b1_out, uint8_t* __restrict__ d_p_b1_scale, int M, int H, int K) {
  constexpr int BM = 64, BN_HALF = 64, BK = 32, STAGES = 3;
  constexpr int WM = 32, WN = 32, M_ITERS = 2, N_ITERS = 4;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN_HALF * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + 2 * B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);
  constexpr int EP_STRIDE = BN_HALF + 4;
  constexpr int EP_HALF_ELEMS = 32 * EP_STRIDE;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_stages = reinterpret_cast<float*>(smem_raw);
  float* ep_uv = reinterpret_cast<float*>(smem_raw + STAGES * STAGE_BYTES);
  float* ep_ug = ep_uv + EP_HALF_ELEMS;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(ep_ug + EP_HALF_ELEMS);
  uint64_t* empty_mbar = full_mbar + STAGES;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], 128);
    }
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_m = (M + BM - 1) / BM;
  const int num_n = H / BN_HALF;
  const int total_tiles = num_m * num_n;
  const int num_k = K / BK;

  if (warp_id == 4) {
    if (lane == 0) {
      int stage = 0;
      uint32_t prod_phase = 1u;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
        const int m0 = bm * BM;
        const int n0 = bn * BN_HALF;
        for (int kt = 0; kt < num_k; ++kt) {
          mbarrier_try_wait_parity(&empty_mbar[stage], prod_phase);
          float* s_a = smem_stages + stage * STAGE_ELEMS;
          float* s_bv = s_a + A_ELEMS;
          float* s_bg = s_bv + B_ELEMS;
          mbarrier_arrive_expect_tx(&full_mbar[stage], STAGE_BYTES);
          tma_load_2d(s_a, &tmap_a, &full_mbar[stage], kt * BK, m0);
          tma_load_2d(s_bv, &tmap_b, &full_mbar[stage], kt * BK, n0);
          tma_load_2d(s_bg, &tmap_b, &full_mbar[stage], kt * BK, H + n0);
          ++stage;
          if (stage == STAGES) { stage = 0; prod_phase ^= 1u; }
        }
      }
    }
  } else {
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int a_col_off = (lane & 16) ? 4 : 0;
    const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
    const int b_col_off = (lane & 8) ? 4 : 0;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int cv = tid & 15;
    const int r_start = tid >> 4;
    const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
    const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
    float4* uh_out4 = reinterpret_cast<float4*>(u_h_f32);
    uint2* uh_bf16_u2 = reinterpret_cast<uint2*>(u_h_bf16);

    int stage = 0;
    uint32_t cons_phase = 0u;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int bm, bn;
      swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
      const int m0 = bm * BM;
      const int n0 = bn * BN_HALF;

      float acc_uv[M_ITERS][N_ITERS][4];
      float acc_ug[M_ITERS][N_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          acc_uv[mi][ni][0] = 0.0f; acc_uv[mi][ni][1] = 0.0f; acc_uv[mi][ni][2] = 0.0f; acc_uv[mi][ni][3] = 0.0f;
          acc_ug[mi][ni][0] = 0.0f; acc_ug[mi][ni][1] = 0.0f; acc_ug[mi][ni][2] = 0.0f; acc_ug[mi][ni][3] = 0.0f;
        }

      for (int kt = 0; kt < num_k; ++kt) {
        mbarrier_try_wait_parity(&full_mbar[stage], cons_phase);
        const float* s_a = smem_stages + stage * STAGE_ELEMS;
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
            ldmatrix_x4_u32(bg0, bg1, bg2, bg3, smem_u32addr(s_bg + br * BK + bc));
            bv0 = cvt_rna_tf32(bv0); bv1 = cvt_rna_tf32(bv1); bv2 = cvt_rna_tf32(bv2); bv3 = cvt_rna_tf32(bv3);
            bg0 = cvt_rna_tf32(bg0); bg1 = cvt_rna_tf32(bg1); bg2 = cvt_rna_tf32(bg2); bg3 = cvt_rna_tf32(bg3);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              mma_m16n8k8_tf32(acc_uv[mi][ni2][0], acc_uv[mi][ni2][1], acc_uv[mi][ni2][2], acc_uv[mi][ni2][3],
                               fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv0, bv1);
              mma_m16n8k8_tf32(acc_uv[mi][ni2 + 1][0], acc_uv[mi][ni2 + 1][1], acc_uv[mi][ni2 + 1][2], acc_uv[mi][ni2 + 1][3],
                               fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bv2, bv3);
              mma_m16n8k8_tf32(acc_ug[mi][ni2][0], acc_ug[mi][ni2][1], acc_ug[mi][ni2][2], acc_ug[mi][ni2][3],
                               fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg0, bg1);
              mma_m16n8k8_tf32(acc_ug[mi][ni2 + 1][0], acc_ug[mi][ni2 + 1][1], acc_ug[mi][ni2 + 1][2], acc_ug[mi][ni2 + 1][3],
                               fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], bg2, bg3);
            }
          }
        }
        fence_proxy_async_cta();
        mbarrier_arrive(&empty_mbar[stage]);
        ++stage;
        if (stage == STAGES) { stage = 0; cons_phase ^= 1u; }
      }

      const int n0_vec = n0 >> 2;
      #pragma unroll
      for (int wp = 0; wp < 2; ++wp) {
        if (warp_m == wp) {
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = mi * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
              const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
              *reinterpret_cast<float2*>(&ep_uv[r0 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][0], acc_uv[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep_uv[r1 * EP_STRIDE + c0]) = make_float2(acc_uv[mi][ni][2], acc_uv[mi][ni][3]);
              *reinterpret_cast<float2*>(&ep_ug[r0 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][0], acc_ug[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep_ug[r1 * EP_STRIDE + c0]) = make_float2(acc_ug[mi][ni][2], acc_ug[mi][ni][3]);
            }
          }
        }
        bar_sync_128();
        #pragma unroll
        for (int r = r_start; r < 32; r += 16) {
          const int row0 = m0 + wp * 32 + r;
          const int row1 = row0 + 8;
          const bool ok0 = (row0 < M);
          const bool ok1 = (row1 < M);
          float4 vv0, gg0, dh0, uv0, ug0, vv1, gg1, dh1, uv1, ug1;
          int64_t p_idx0 = 0, h_idx0 = 0, p_idx1 = 0, h_idx1 = 0;
          if (ok0) {
            p_idx0 = static_cast<int64_t>(row0) * p_stride4 + n0_vec + cv;
            h_idx0 = static_cast<int64_t>(row0) * h_stride4 + n0_vec + cv;
            vv0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0);
            gg0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0 + h_stride4);
            dh0 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx0);
            uv0 = *reinterpret_cast<const float4*>(&ep_uv[r * EP_STRIDE + cv * 4]);
            ug0 = *reinterpret_cast<const float4*>(&ep_ug[r * EP_STRIDE + cv * 4]);
          }
          if (ok1) {
            p_idx1 = static_cast<int64_t>(row1) * p_stride4 + n0_vec + cv;
            h_idx1 = static_cast<int64_t>(row1) * h_stride4 + n0_vec + cv;
            vv1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1);
            gg1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1 + h_stride4);
            dh1 = load_act_f4<DH_MODE>(dh_in, dh_scale, h_idx1);
            uv1 = *reinterpret_cast<const float4*>(&ep_uv[(r + 8) * EP_STRIDE + cv * 4]);
            ug1 = *reinterpret_cast<const float4*>(&ep_ug[(r + 8) * EP_STRIDE + cv * 4]);
          }
          float4 dpv0 = make_float4(0,0,0,0), dpg0 = make_float4(0,0,0,0);
          if (ok0) {
            float4 uh0;
            gate_b2_f4_step(vv0, gg0, dh0, uv0, ug0, uh0, dpv0, dpg0);
            uh_out4[h_idx0] = uh0;
            uh_bf16_u2[h_idx0] = pack_f4_to_bf16_u2(uh0);
          }
          store_act_f4<DP_MODE>(dpv0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0);
          store_act_f4<DP_MODE>(dpg0, ok0, d_p_b1_out, d_p_b1_scale, p_idx0 + h_stride4);

          float4 dpv1 = make_float4(0,0,0,0), dpg1 = make_float4(0,0,0,0);
          if (ok1) {
            float4 uh1;
            gate_b2_f4_step(vv1, gg1, dh1, uv1, ug1, uh1, dpv1, dpg1);
            uh_out4[h_idx1] = uh1;
            uh_bf16_u2[h_idx1] = pack_f4_to_bf16_u2(uh1);
          }
          store_act_f4<DP_MODE>(dpv1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1);
          store_act_f4<DP_MODE>(dpg1, ok1, d_p_b1_out, d_p_b1_scale, p_idx1 + h_stride4);
        }
        bar_sync_128();
      }
    }
  }
}


extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_gate_b2_ws_64x64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, const float* __restrict__ dh_f32,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    float* __restrict__ d_p_b1_f32, int M, int H, int K) {
  tf32_w1_gate_b2_ws_64x64_s3_impl<0, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, dh_f32, nullptr, u_h_f32, u_h_bf16, d_p_b1_f32, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_gate_b2_ws_64x64_s3_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  tf32_w1_gate_b2_ws_64x64_s3_impl<1, 0, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_gate_b2_ws_64x64_s3_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  tf32_w1_gate_b2_ws_64x64_s3_impl<2, 2, 0>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}
extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w1_gate_b2_ws_64x64_s3_q3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ dh_in, const uint8_t* __restrict__ dh_scale,
    float* __restrict__ u_h_f32, uint16_t* __restrict__ u_h_bf16,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, int M, int H, int K) {
  tf32_w1_gate_b2_ws_64x64_s3_impl<2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, dh_in, dh_scale, u_h_f32, u_h_bf16, dp_out, dp_scale, M, H, K);
}

// =============================================================================
// FAMILY 3: W2 (A @ B^T) + Bias + Residual — 2-Blk/SM AND Warp-Spec Persistent!
// =============================================================================
template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N>
__device__ __forceinline__ void tf32_w2_bias_res_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const float* __restrict__ bias, const float* __restrict__ skip,
    float* __restrict__ y_out, int M, int N, int K) {
  constexpr int BK = 32;
  constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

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

  if (skip != nullptr) {
    constexpr int CL_PER_ROW = (BN * 4) / 128;
    constexpr int TOTAL_CL = BM * CL_PER_ROW;
    #pragma unroll
    for (int cl = tid; cl < TOTAL_CL; cl += NUM_THREADS) {
      const int pr = cl / CL_PER_ROW;
      const int pc = (cl - pr * CL_PER_ROW) * 32;
      const int row = m0 + pr;
      if (row < M) prefetch_l2(skip + static_cast<int64_t>(row) * N + n0 + pc);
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
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      float* ns_a = smem_base + ns * STAGE_ELEMS;
      float* ns_b = ns_a + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      tma_load_2d(ns_b, &tmap_b, &mbar[ns], k_next * BK, n0);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const float* s_a = smem_base + stage * STAGE_ELEMS;
    const float* s_b = s_a + A_ELEMS;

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
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_u32(b0, b1, b2, b3, smem_u32addr(s_b + br * BK + bc));
        b0 = cvt_rna_tf32(b0); b1 = cvt_rna_tf32(b1); b2 = cvt_rna_tf32(b2); b3 = cvt_rna_tf32(b3);
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k8_tf32(acc[mi][ni2][0], acc[mi][ni2][1], acc[mi][ni2][2], acc[mi][ni2][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], b0, b1);
          mma_m16n8k8_tf32(acc[mi][ni2 + 1][0], acc[mi][ni2 + 1][1], acc[mi][ni2 + 1][2], acc[mi][ni2 + 1][3],
                           fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], b2, b3);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  constexpr int EP_STRIDE = BN + 4;
  float* ep = smem_base;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep[r0 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep[r1 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  }
  __syncthreads();

  constexpr int VEC_COLS = BN / 4;
  constexpr int ROW_STRIDE = NUM_THREADS / VEC_COLS;
  const int cv = tid & (VEC_COLS - 1);
  const int r_start = tid / VEC_COLS;
  const int64_t n_stride4 = static_cast<int64_t>(N) >> 2;
  const int n0_vec = n0 >> 2;
  const float4* bias4 = reinterpret_cast<const float4*>(bias);
  const float4* skip4 = reinterpret_cast<const float4*>(skip);
  float4* y4 = reinterpret_cast<float4*>(y_out);

  float4 bval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (bias4 != nullptr) bval = ld_nc_f4(bias4 + n0_vec + cv);

  #pragma unroll
  for (int r = r_start; r < BM; r += ROW_STRIDE) {
    const int row = m0 + r;
    if (row < M) {
      const int64_t idx = static_cast<int64_t>(row) * n_stride4 + n0_vec + cv;
      float4 v = *reinterpret_cast<const float4*>(&ep[r * EP_STRIDE + cv * 4]);
      if (skip4 != nullptr) {
        const float4 s = skip4[idx];
        v.x = (v.x + bval.x) + s.x; v.y = (v.y + bval.y) + s.y;
        v.z = (v.z + bval.z) + s.z; v.w = (v.w + bval.w) + s.w;
      } else {
        v.x += bval.x; v.y += bval.y; v.z += bval.z; v.w += bval.w;
      }
      y4[idx] = v;
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2_bias_res_64x128_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias, const float* __restrict__ skip,
    float* __restrict__ y_out, int M, int N, int K) {
  tf32_w2_bias_res_impl<64, 128, 2, 2, 2>(tmap_a, tmap_b, bias, skip, y_out, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2_bias_res_128x64_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias, const float* __restrict__ skip,
    float* __restrict__ y_out, int M, int N, int K) {
  tf32_w2_bias_res_impl<128, 64, 2, 2, 2>(tmap_a, tmap_b, bias, skip, y_out, M, N, K);
}

// Persistent Warp-Specialized W2 + Bias + Res (64x128 STAGES=3 or 64x64 STAGES=4!)
template <int BM, int BN, int STAGES>
__device__ __forceinline__ void tf32_w2_bias_res_ws_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const float* __restrict__ bias, const float* __restrict__ skip,
    float* __restrict__ y_out, int M, int N, int K) {
  constexpr int BK = 32;
  constexpr int WM = BM / 2;
  constexpr int WN = BN / 2;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN * BK;
  constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);
  constexpr int EP_STRIDE = BN + 4;
  constexpr int EP_HALF_ELEMS = WM * EP_STRIDE;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_stages = reinterpret_cast<float*>(smem_raw);
  float* ep = reinterpret_cast<float*>(smem_raw + STAGES * STAGE_BYTES);
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(ep + EP_HALF_ELEMS);
  uint64_t* empty_mbar = full_mbar + STAGES;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], 128);
    }
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_m = (M + BM - 1) / BM;
  const int num_n = N / BN;
  const int total_tiles = num_m * num_n;
  const int num_k = K / BK;

  if (warp_id == 4) {
    if (lane == 0) {
      int stage = 0;
      uint32_t prod_phase = 1u;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
        const int m0 = bm * BM;
        const int n0 = bn * BN;
        for (int kt = 0; kt < num_k; ++kt) {
          mbarrier_try_wait_parity(&empty_mbar[stage], prod_phase);
          float* s_a = smem_stages + stage * STAGE_ELEMS;
          float* s_b = s_a + A_ELEMS;
          mbarrier_arrive_expect_tx(&full_mbar[stage], STAGE_BYTES);
          tma_load_2d(s_a, &tmap_a, &full_mbar[stage], kt * BK, m0);
          tma_load_2d(s_b, &tmap_b, &full_mbar[stage], kt * BK, n0);
          ++stage;
          if (stage == STAGES) { stage = 0; prod_phase ^= 1u; }
        }
      }
    }
  } else {
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int a_row_off = warp_m * WM + ((lane & 8) ? 8 : 0) + (lane & 7);
    const int a_col_off = (lane & 16) ? 4 : 0;
    const int b_row_off = warp_n * WN + ((lane & 16) ? 8 : 0) + (lane & 7);
    const int b_col_off = (lane & 8) ? 4 : 0;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    constexpr int VEC_COLS = BN / 4;
    constexpr int ROW_STRIDE = 128 / VEC_COLS;
    const int cv = tid & (VEC_COLS - 1);
    const int r_start = tid / VEC_COLS;
    const int64_t n_stride4 = static_cast<int64_t>(N) >> 2;
    const float4* bias4 = reinterpret_cast<const float4*>(bias);
    const float4* skip4 = reinterpret_cast<const float4*>(skip);
    float4* y4 = reinterpret_cast<float4*>(y_out);

    int stage = 0;
    uint32_t cons_phase = 0u;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int bm, bn;
      swizzle_tile_id(tile_id, num_m, num_n, 8, bm, bn);
      const int m0 = bm * BM;
      const int n0 = bn * BN;

      float acc[M_ITERS][N_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
          acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

      for (int kt = 0; kt < num_k; ++kt) {
        mbarrier_try_wait_parity(&full_mbar[stage], cons_phase);
        const float* s_a = smem_stages + stage * STAGE_ELEMS;
        const float* s_b = s_a + A_ELEMS;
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
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4_u32(b0, b1, b2, b3, smem_u32addr(s_b + br * BK + bc));
            b0 = cvt_rna_tf32(b0); b1 = cvt_rna_tf32(b1); b2 = cvt_rna_tf32(b2); b3 = cvt_rna_tf32(b3);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              mma_m16n8k8_tf32(acc[mi][ni2][0], acc[mi][ni2][1], acc[mi][ni2][2], acc[mi][ni2][3],
                               fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], b0, b1);
              mma_m16n8k8_tf32(acc[mi][ni2 + 1][0], acc[mi][ni2 + 1][1], acc[mi][ni2 + 1][2], acc[mi][ni2 + 1][3],
                               fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], b2, b3);
            }
          }
        }
        fence_proxy_async_cta();
        mbarrier_arrive(&empty_mbar[stage]);
        ++stage;
        if (stage == STAGES) { stage = 0; cons_phase ^= 1u; }
      }

      const int n0_vec = n0 >> 2;
      float4 bval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (bias4 != nullptr) bval = ld_nc_f4(bias4 + n0_vec + cv);

      #pragma unroll
      for (int wp = 0; wp < 2; ++wp) {
        if (warp_m == wp) {
          #pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = mi * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
              const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
              *reinterpret_cast<float2*>(&ep[r0 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
              *reinterpret_cast<float2*>(&ep[r1 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
          }
        }
        bar_sync_128();
        #pragma unroll
        for (int r = r_start; r < WM; r += ROW_STRIDE) {
          const int row = m0 + wp * WM + r;
          if (row < M) {
            const int64_t idx = static_cast<int64_t>(row) * n_stride4 + n0_vec + cv;
            float4 v = *reinterpret_cast<const float4*>(&ep[r * EP_STRIDE + cv * 4]);
            if (skip4 != nullptr) {
              const float4 s = skip4[idx];
              v.x = (v.x + bval.x) + s.x; v.y = (v.y + bval.y) + s.y;
              v.z = (v.z + bval.z) + s.z; v.w = (v.w + bval.w) + s.w;
            } else {
              v.x += bval.x; v.y += bval.y; v.z += bval.z; v.w += bval.w;
            }
            y4[idx] = v;
          }
        }
        bar_sync_128();
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w2_bias_res_ws_64x128_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias, const float* __restrict__ skip,
    float* __restrict__ y_out, int M, int N, int K) {
  tf32_w2_bias_res_ws_impl<64, 128, 3>(tmap_a, tmap_b, bias, skip, y_out, M, N, K);
}

extern "C" __global__ __launch_bounds__(160, 1) void sm120_tf32_w2_bias_res_ws_64x64_s4(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias, const float* __restrict__ skip,
    float* __restrict__ y_out, int M, int N, int K) {
  tf32_w2_bias_res_ws_impl<64, 64, 4>(tmap_a, tmap_b, bias, skip, y_out, M, N, K);
}

// =============================================================================
// FAMILY 4 & 5: SM120 TMA TF32 NN GEMM (dy @ W2) + BK=32 + L2 Prefetch (2-Blk/SM & Warp-Spec!)
// =============================================================================
template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N, int MODE, int P_MODE = 0, int AUX_MODE = 0, int DP_OUT_MODE = 0>
__device__ __forceinline__ void tf32_w2b_gate_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  constexpr int BK = 32;
  constexpr int B_SUBS = BN / 32;
  constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_SUB_ELEMS = BK * 32;
  constexpr int STAGE_ELEMS = A_ELEMS + B_SUBS * B_SUB_ELEMS;
  constexpr uint32_t STAGE_BYTES = STAGE_ELEMS * sizeof(float);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  float* smem_base = reinterpret_cast<float*>(smem_raw);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + STAGES * STAGE_BYTES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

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
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        #pragma unroll
        for (int sb = 0; sb < B_SUBS; ++sb) {
          tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[s], n0 + sb * 32, s * BK);
        }
      }
    }
  }

  {
    constexpr int CL_PER_ROW = (BN * 4) / 128;
    constexpr int TOTAL_CL = BM * CL_PER_ROW;
    const int64_t p_stride_f = static_cast<int64_t>(H) * 2;
    #pragma unroll
    for (int cl = tid; cl < TOTAL_CL; cl += NUM_THREADS) {
      const int pr = cl / CL_PER_ROW;
      const int c_idx = cl - pr * CL_PER_ROW;
      const int pc = c_idx * 32;
      const int row = m0 + pr;
      if (row < M) {
        if constexpr (P_MODE == 0) {
          const float* pf = reinterpret_cast<const float*>(p_in);
          prefetch_l2(pf + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
          prefetch_l2(pf + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
        } else if ((c_idx & 1) == 0) {
          const uint16_t* ph = reinterpret_cast<const uint16_t*>(p_in);
          prefetch_l2(ph + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
          prefetch_l2(ph + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
        }
        if constexpr (MODE == 1) {
          if (prior_in != nullptr) {
            if constexpr (AUX_MODE == 0) {
              const float* prf = reinterpret_cast<const float*>(prior_in);
              prefetch_l2(prf + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
              prefetch_l2(prf + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
            } else if ((c_idx & 1) == 0) {
              const uint16_t* prh = reinterpret_cast<const uint16_t*>(prior_in);
              prefetch_l2(prh + static_cast<int64_t>(row) * p_stride_f + n0 + pc);
              prefetch_l2(prh + static_cast<int64_t>(row) * p_stride_f + H + n0 + pc);
            }
          }
        }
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
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      float* ns_a = smem_base + ns * STAGE_ELEMS;
      float* ns_b = ns_a + A_ELEMS;
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      #pragma unroll
      for (int sb = 0; sb < B_SUBS; ++sb) {
        tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[ns], n0 + sb * 32, k_next * BK);
      }
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const float* s_a = smem_base + stage * STAGE_ELEMS;
    const float* s_b_base = s_a + A_ELEMS;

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
        const float* s_b_sub = s_b_base + sb * B_SUB_ELEMS;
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
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  constexpr int EP_STRIDE = BN + 4;
  float* ep_dh = smem_base;
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep_dh[r0 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep_dh[r1 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  }
  __syncthreads();

  constexpr int VEC_COLS = BN / 4;
  constexpr int ROW_STRIDE = NUM_THREADS / VEC_COLS;
  const int cv = tid & (VEC_COLS - 1);
  const int r_start = tid / VEC_COLS;
  const int64_t p_stride4 = static_cast<int64_t>(H) >> 1;
  const int64_t h_stride4 = static_cast<int64_t>(H) >> 2;
  const int n0_vec = n0 >> 2;
  uint2* dp_bf16_u2 = reinterpret_cast<uint2*>(dp_bf16);

  float4 sum_dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sum_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll
  for (int r = r_start; r < BM; r += 2 * ROW_STRIDE) {
    const int row0 = m0 + r;
    const int row1 = m0 + r + ROW_STRIDE;
    const bool ok0 = (row0 < M);
    const bool ok1 = ((r + ROW_STRIDE) < BM) && (row1 < M);
    float4 dh0 = make_float4(0,0,0,0), vv0, gg0, pv0 = make_float4(0,0,0,0), pg0 = make_float4(0,0,0,0);
    float4 dh1 = make_float4(0,0,0,0), vv1, gg1, pv1 = make_float4(0,0,0,0), pg1 = make_float4(0,0,0,0);
    int64_t p_idx0 = 0, h_idx0 = 0, p_idx1 = 0, h_idx1 = 0;

    if (ok0) {
      p_idx0 = static_cast<int64_t>(row0) * p_stride4 + n0_vec + cv;
      h_idx0 = static_cast<int64_t>(row0) * h_stride4 + n0_vec + cv;
      dh0 = *reinterpret_cast<const float4*>(&ep_dh[r * EP_STRIDE + cv * 4]);
      vv0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0);
      gg0 = load_act_f4<P_MODE>(p_in, p_scale, p_idx0 + h_stride4);
      if constexpr (MODE == 1) {
        if (prior_in != nullptr) {
          pv0 = load_act_f4<AUX_MODE>(prior_in, prior_scale, p_idx0);
          pg0 = load_act_f4<AUX_MODE>(prior_in, prior_scale, p_idx0 + h_stride4);
        }
      }
    }
    if (ok1) {
      p_idx1 = static_cast<int64_t>(row1) * p_stride4 + n0_vec + cv;
      h_idx1 = static_cast<int64_t>(row1) * h_stride4 + n0_vec + cv;
      dh1 = *reinterpret_cast<const float4*>(&ep_dh[(r + ROW_STRIDE) * EP_STRIDE + cv * 4]);
      vv1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1);
      gg1 = load_act_f4<P_MODE>(p_in, p_scale, p_idx1 + h_stride4);
      if constexpr (MODE == 1) {
        if (prior_in != nullptr) {
          pv1 = load_act_f4<AUX_MODE>(prior_in, prior_scale, p_idx1);
          pg1 = load_act_f4<AUX_MODE>(prior_in, prior_scale, p_idx1 + h_stride4);
        }
      }
    }
    if constexpr (MODE == 0) {
      store_act_f4<AUX_MODE>(dh0, ok0, dh_out, dh_scale, h_idx0);
      store_act_f4<AUX_MODE>(dh1, ok1, dh_out, dh_scale, h_idx1);
    }
    float4 dv0 = make_float4(0,0,0,0), dg0 = make_float4(0,0,0,0);
    if (ok0) {
      const float sx = sigmoid_f32(gg0.x), sy = sigmoid_f32(gg0.y);
      const float sz = sigmoid_f32(gg0.z), sw = sigmoid_f32(gg0.w);
      dv0 = make_float4(dh0.x * sx, dh0.y * sy, dh0.z * sz, dh0.w * sw);
      dg0 = make_float4(
          dv0.x * vv0.x * (1.0f - sx), dv0.y * vv0.y * (1.0f - sy),
          dv0.z * vv0.z * (1.0f - sz), dv0.w * vv0.w * (1.0f - sw));
      if constexpr (MODE == 1) {
        dv0.x += pv0.x; dv0.y += pv0.y; dv0.z += pv0.z; dv0.w += pv0.w;
        dg0.x += pg0.x; dg0.y += pg0.y; dg0.z += pg0.z; dg0.w += pg0.w;
        sum_dv.x += dv0.x; sum_dv.y += dv0.y; sum_dv.z += dv0.z; sum_dv.w += dv0.w;
        sum_dg.x += dg0.x; sum_dg.y += dg0.y; sum_dg.z += dg0.z; sum_dg.w += dg0.w;
      }
      st_cs_u2(dp_bf16_u2 + p_idx0, pack_f4_to_bf16_u2(dv0));
      st_cs_u2(dp_bf16_u2 + p_idx0 + h_stride4, pack_f4_to_bf16_u2(dg0));
    }
    store_act_f4<DP_OUT_MODE>(dv0, ok0, dp_out, dp_scale, p_idx0);
    store_act_f4<DP_OUT_MODE>(dg0, ok0, dp_out, dp_scale, p_idx0 + h_stride4);

    float4 dv1 = make_float4(0,0,0,0), dg1 = make_float4(0,0,0,0);
    if (ok1) {
      const float sx = sigmoid_f32(gg1.x), sy = sigmoid_f32(gg1.y);
      const float sz = sigmoid_f32(gg1.z), sw = sigmoid_f32(gg1.w);
      dv1 = make_float4(dh1.x * sx, dh1.y * sy, dh1.z * sz, dh1.w * sw);
      dg1 = make_float4(
          dv1.x * vv1.x * (1.0f - sx), dv1.y * vv1.y * (1.0f - sy),
          dv1.z * vv1.z * (1.0f - sz), dv1.w * vv1.w * (1.0f - sw));
      if constexpr (MODE == 1) {
        dv1.x += pv1.x; dv1.y += pv1.y; dv1.z += pv1.z; dv1.w += pv1.w;
        dg1.x += pg1.x; dg1.y += pg1.y; dg1.z += pg1.z; dg1.w += pg1.w;
        sum_dv.x += dv1.x; sum_dv.y += dv1.y; sum_dv.z += dv1.z; sum_dv.w += dv1.w;
        sum_dg.x += dg1.x; sum_dg.y += dg1.y; sum_dg.z += dg1.z; sum_dg.w += dg1.w;
      }
      st_cs_u2(dp_bf16_u2 + p_idx1, pack_f4_to_bf16_u2(dv1));
      st_cs_u2(dp_bf16_u2 + p_idx1 + h_stride4, pack_f4_to_bf16_u2(dg1));
    }
    store_act_f4<DP_OUT_MODE>(dv1, ok1, dp_out, dp_scale, p_idx1);
    store_act_f4<DP_OUT_MODE>(dg1, ok1, dp_out, dp_scale, p_idx1 + h_stride4);
  }

  if constexpr (MODE == 1) {
    __syncthreads();
    float4* red_v = reinterpret_cast<float4*>(smem_raw);
    float4* red_g = red_v + ROW_STRIDE * VEC_COLS;
    red_v[r_start * VEC_COLS + cv] = sum_dv;
    red_g[r_start * VEC_COLS + cv] = sum_dg;
    __syncthreads();
    if (tid < BN) {
      const float* rv = reinterpret_cast<const float*>(red_v);
      const float* rg = reinterpret_cast<const float*>(red_g);
      float tv = 0.0f, tg = 0.0f;
      #pragma unroll
      for (int rr = 0; rr < ROW_STRIDE; ++rr) {
        tv += rv[rr * BN + tid];
        tg += rg[rr * BN + tid];
      }
      atomicAdd(&db1_out[n0 + tid], tv);
      atomicAdd(&db1_out[H + n0 + tid], tg);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_64x128_s2_pf(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, float* __restrict__ dh_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 0, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, nullptr, nullptr, dh_f32, nullptr, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_128x64_s2_pf(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, float* __restrict__ dh_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 0, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, nullptr, nullptr, dh_f32, nullptr, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_64x128_s2_pf_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 0, 1, 0>(tmap_a, tmap_b, p_in, p_scale, nullptr, nullptr, dh_out, dh_scale, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_128x64_s2_pf_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 0, 1, 0>(tmap_a, tmap_b, p_in, p_scale, nullptr, nullptr, dh_out, dh_scale, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_64x128_s2_pf_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 0, 2, 2>(tmap_a, tmap_b, p_in, p_scale, nullptr, nullptr, dh_out, dh_scale, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_128x64_s2_pf_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 0, 2, 2>(tmap_a, tmap_b, p_in, p_scale, nullptr, nullptr, dh_out, dh_scale, dp_f32, nullptr, dp_bf16, nullptr, M, H, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 1, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, prior_f32, nullptr, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ p_f32, const float* __restrict__ prior_f32,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 1, 0, 0>(tmap_a, tmap_b, p_f32, nullptr, prior_f32, nullptr, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 1, 1, 0>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q1(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 1, 1, 0>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 1, 2, 0>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 1, 2, 0>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 1, 2, 2>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    float* __restrict__ dp_f32, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 1, 2, 2>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_f32, nullptr, dp_bf16, db1_out, M, H, K);
}

extern "C" __global__ __launch_bounds__(256) void sm120_dequant_sfp16_colsum_bf16(
    const void* __restrict__ x_f16, const uint8_t* __restrict__ x_scale,
    float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
    float* __restrict__ colsum, int M, int N) {
  const int tid = threadIdx.x;
  const int c4 = blockIdx.x * 64 + (tid & 63);
  const int r_id = tid >> 6;
  const int N4 = N >> 2;
  const bool col_ok = (c4 < N4);
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4* out4 = reinterpret_cast<float4*>(out_f32);
  uint2* outb = reinterpret_cast<uint2*>(out_bf16);
  const int r_start = blockIdx.y * 256 + r_id;
  const int r_end = min(M, (blockIdx.y + 1) * 256);
  for (int r = r_start; r < r_end; r += 4) {
    if (col_ok) {
      int64_t idx4 = static_cast<int64_t>(r) * N4 + c4;
      float4 v = load_act_f4<2>(x_f16, x_scale, idx4);
      st_cs_f4(out4 + idx4, v);
      st_cs_u2(outb + idx4, pack_f4_to_bf16_u2(v));
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  __shared__ float4 s_red[4][64];
  s_red[r_id][tid & 63] = acc;
  __syncthreads();
  if (tid < 256) {
    int col = blockIdx.x * 256 + tid;
    if (col < N) {
      const float* sf = reinterpret_cast<const float*>(s_red);
      float tot = sf[0 * 256 + tid] + sf[1 * 256 + tid] + sf[2 * 256 + tid] + sf[3 * 256 + tid];
      atomicAdd(&colsum[col], tot);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_64x128_s2_pf_q2_dp16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 0, 2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, nullptr, nullptr, dh_out, dh_scale, dp_out, dp_scale, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_b1_128x64_s2_pf_q2_dp16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    void* __restrict__ dh_out, uint8_t* __restrict__ dh_scale,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, uint16_t* __restrict__ dp_bf16, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 0, 2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, nullptr, nullptr, dh_out, dh_scale, dp_out, dp_scale, dp_bf16, nullptr, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q3_dp16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<64, 128, 2, 2, 2, 1, 2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_out, dp_scale, dp_bf16, db1_out, M, H, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q3_dp16(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const void* __restrict__ p_in, const uint8_t* __restrict__ p_scale,
    const void* __restrict__ prior_in, const uint8_t* __restrict__ prior_scale,
    void* __restrict__ dp_out, uint8_t* __restrict__ dp_scale, uint16_t* __restrict__ dp_bf16,
    float* __restrict__ db1_out, int M, int H, int K) {
  tf32_w2b_gate_impl<128, 64, 2, 2, 2, 1, 2, 2, 2>(tmap_a, tmap_b, p_in, p_scale, prior_in, prior_scale, nullptr, nullptr, dp_out, dp_scale, dp_bf16, db1_out, M, H, K);
}

// =============================================================================
// FAMILY 6: SM120 TMA SFP16-E8M0-G32 x FP32 NN GEMM (dp_sfp16 @ W1_f32 -> dx_hat_f32)
// =============================================================================
template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N>
__device__ __forceinline__ void sfp16_f32_nn_gemm_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const uint8_t* __restrict__ a_scale,
    float* __restrict__ c_out, int M, int N, int K) {
  constexpr int BK = 32;
  constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int B_SUBS = BN / 32;
  constexpr int A_ELEMS = BM * BK;
  constexpr int A_BYTES = A_ELEMS * 2;
  constexpr int B_SUB_ELEMS = BK * 32;
  constexpr int B_BYTES = B_SUBS * B_SUB_ELEMS * 4;
  constexpr uint32_t STAGE_BYTES = A_BYTES + B_BYTES;

  constexpr int EP_STRIDE_MBAR = BN + 4;
  constexpr int EPILOGUE_BYTES = BM * EP_STRIDE_MBAR * 4;
  constexpr int MBAR_OFFSET = (((STAGES * STAGE_BYTES > EPILOGUE_BYTES) ? (STAGES * STAGE_BYTES) : EPILOGUE_BYTES) + 15) & ~15;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + MBAR_OFFSET);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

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

  const int num_k = K >> 5;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        uint8_t* s_base = smem_raw + s * STAGE_BYTES;
        uint16_t* s_a = reinterpret_cast<uint16_t*>(s_base);
        float* s_b = reinterpret_cast<float*>(s_base + A_BYTES);
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        #pragma unroll
        for (int sb = 0; sb < B_SUBS; ++sb) {
          tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[s], n0 + sb * 32, s * BK);
        }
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

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row_xor = (gid >> 1) & 3;

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      uint8_t* ns_base = smem_raw + ns * STAGE_BYTES;
      uint16_t* ns_a = reinterpret_cast<uint16_t*>(ns_base);
      float* ns_b = reinterpret_cast<float*>(ns_base + A_BYTES);
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      #pragma unroll
      for (int sb = 0; sb < B_SUBS; ++sb) {
        tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[ns], n0 + sb * 32, k_next * BK);
      }
    }

    float sc0[M_ITERS], sc1[M_ITERS];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int gr0 = m0 + warp_m * WM + mi * 16 + gid;
      const int gr1 = gr0 + 8;
      const uint32_t e0 = (gr0 < M) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<int64_t>(gr0) * num_k + kt)) : 0u;
      const uint32_t e1 = (gr1 < M) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<int64_t>(gr1) * num_k + kt)) : 0u;
      sc0[mi] = __uint_as_float(e0 << 23);
      sc1[mi] = __uint_as_float(e1 << 23);
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const uint8_t* s_base = smem_raw + stage * STAGE_BYTES;
    const uint16_t* s_a = reinterpret_cast<const uint16_t*>(s_base);
    const float* s_b_base = reinterpret_cast<const float*>(s_base + A_BYTES);

    #pragma unroll
    for (int ks_idx = 0; ks_idx < 4; ++ks_idx) {
      const int ks = ks_idx * 8;
      const int c_base = (ks_idx ^ row_xor) << 3;
      uint32_t fa[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = warp_m * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
        const __half h0 = *reinterpret_cast<const __half*>(&s_a[r0 * BK + c_base + tid4]);
        const __half h1 = *reinterpret_cast<const __half*>(&s_a[r1 * BK + c_base + tid4]);
        const __half h2 = *reinterpret_cast<const __half*>(&s_a[r0 * BK + c_base + tid4 + 4]);
        const __half h3 = *reinterpret_cast<const __half*>(&s_a[r1 * BK + c_base + tid4 + 4]);
        fa[mi][0] = __float_as_uint(__half2float(h0) * sc0[mi]);
        fa[mi][1] = __float_as_uint(__half2float(h1) * sc1[mi]);
        fa[mi][2] = __float_as_uint(__half2float(h2) * sc0[mi]);
        fa[mi][3] = __float_as_uint(__half2float(h3) * sc1[mi]);
      }

      const int k0 = ks + tid4;
      const int k1 = ks + tid4 + 4;
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int n_loc = warp_n * WN + ni * 8 + gid;
        const int sb = n_loc >> 5;
        const int nc = n_loc & 31;
        const float* s_b_sub = s_b_base + sb * B_SUB_ELEMS;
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

  constexpr int EP_STRIDE = BN + 4;
  float* ep = reinterpret_cast<float*>(smem_raw);
  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = warp_m * WM + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int c0 = warp_n * WN + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&ep[r0 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<float2*>(&ep[r1 * EP_STRIDE + c0]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  }
  __syncthreads();

  constexpr int VEC_COLS = BN / 4;
  constexpr int ROW_STRIDE = NUM_THREADS / VEC_COLS;
  const int cv = tid & (VEC_COLS - 1);
  const int r_start = tid / VEC_COLS;
  const int64_t n_stride4 = static_cast<int64_t>(N) >> 2;
  const int n0_vec = n0 >> 2;
  float4* c4 = reinterpret_cast<float4*>(c_out);
  #pragma unroll
  for (int r = r_start; r < BM; r += ROW_STRIDE) {
    const int row = m0 + r;
    if (row < M) {
      const float4 v = *reinterpret_cast<const float4*>(&ep[r * EP_STRIDE + cv * 4]);
      st_cs_f4(c4 + static_cast<int64_t>(row) * n_stride4 + n0_vec + cv, v);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm120_sfp16_f32_nn_gemm_64x128_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f32_nn_gemm_impl<64, 128, 2, 2, 2>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 1) void sm120_sfp16_f32_nn_gemm_64x128_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f32_nn_gemm_impl<64, 128, 3, 2, 2>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_sfp16_f32_nn_gemm_128x64_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f32_nn_gemm_impl<128, 64, 2, 2, 2>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 1) void sm120_sfp16_f32_nn_gemm_64x256_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f32_nn_gemm_impl<64, 256, 2, 2, 4>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}

// =============================================================================
// FAMILY 6B: SM120 TMA FP16-TC SFP16-E8M0-G32 x FP16 NN GEMM (2x TF32 Peak!)
// =============================================================================
template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N>
__device__ __forceinline__ void sfp16_f16_nn_gemm_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const uint8_t* __restrict__ a_scale,
    float* __restrict__ c_out, int M, int N, int K) {
  constexpr int BK = 32;
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int B_SUBS = BN / 64;
  constexpr int A_ELEMS = BM * BK;
  constexpr int A_BYTES = A_ELEMS * 2;
  constexpr int B_SUB_ELEMS = BK * 64;
  constexpr int B_BYTES = B_SUBS * B_SUB_ELEMS * 2;
  constexpr uint32_t STAGE_BYTES = A_BYTES + B_BYTES;

  constexpr int EP_W_STRIDE = WN + 4;
  constexpr int EP_W_FLOATS = 8 * EP_W_STRIDE;
  constexpr int EPILOGUE_BYTES = NUM_WARPS * EP_W_FLOATS * 4;
  constexpr int MBAR_OFFSET = (((STAGES * STAGE_BYTES > EPILOGUE_BYTES) ? (STAGES * STAGE_BYTES) : EPILOGUE_BYTES) + 15) & ~15;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + MBAR_OFFSET);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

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

  const int num_k = K >> 5;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        uint8_t* s_base = smem_raw + s * STAGE_BYTES;
        uint16_t* s_a = reinterpret_cast<uint16_t*>(s_base);
        uint16_t* s_b = reinterpret_cast<uint16_t*>(s_base + A_BYTES);
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        #pragma unroll
        for (int sb = 0; sb < B_SUBS; ++sb) {
          tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[s], n0 + sb * 64, s * BK);
        }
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

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  uint32_t stage_phase = 0u;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      uint8_t* ns_base = smem_raw + ns * STAGE_BYTES;
      uint16_t* ns_a = reinterpret_cast<uint16_t*>(ns_base);
      uint16_t* ns_b = reinterpret_cast<uint16_t*>(ns_base + A_BYTES);
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      #pragma unroll
      for (int sb = 0; sb < B_SUBS; ++sb) {
        tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[ns], n0 + sb * 64, k_next * BK);
      }
    }

    float sc0[M_ITERS], sc1[M_ITERS];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const uint32_t gr0 = static_cast<uint32_t>(m0 + warp_m * WM + mi * 16 + gid);
      const uint32_t gr1 = gr0 + 8u;
      const uint32_t e0 = (gr0 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr0) * static_cast<size_t>(num_k) + kt)) : 0u;
      const uint32_t e1 = (gr1 < static_cast<uint32_t>(M)) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<size_t>(gr1) * static_cast<size_t>(num_k) + kt)) : 0u;
      sc0[mi] = __uint_as_float(e0 << 23);
      sc1[mi] = __uint_as_float(e1 << 23);
    }

    const int stage = static_cast<int>(stage_phase & 0xffu);
    mbarrier_try_wait_parity(&mbar[stage], stage_phase >> 8);
    const uint8_t* s_base = smem_raw + stage * STAGE_BYTES;
    const uint16_t* s_a = reinterpret_cast<const uint16_t*>(s_base);
    const uint16_t* s_b = reinterpret_cast<const uint16_t*>(s_base + A_BYTES);

    const int a_r_off = warp_m * WM + (lane & 15);
    const int a_r_xor = (a_r_off >> 1) & 3;
    const int a_c16_lane = (lane >> 4);
    const int b_k_lane = lane & 15;
    const int b_n_lane = (lane & 16) ? 8 : 0;

    // Split BK=32 into two k=16 halves (#pragma unroll 1) to halve live fa/bk regs -> 0 spills on CUDA 13.0.
    // Trade-off: two per-half fmaf(t, 2^e, acc) updates vs one combined fmaf(t0+t1, 2^e, acc); exact E8M0 power-of-2
    // scaling avoids mantissa rounding error on the scale multiply (<=0.5 ULP FP32 acc rounding diff, <0.6% latency).
    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const int ck = ((ks * 2 + a_c16_lane) ^ a_r_xor) << 3;
      uint32_t fa[M_ITERS][4];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_r_off + mi * 16;
        ldmatrix_x4_u32(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32addr(s_a + r * BK + ck));
      }
      const int bk_row = ks * 16 + b_k_lane;
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int n_loc = warp_n * WN + ni2 * 8 + b_n_lane;
        const int sb = n_loc >> 6;
        const int nc = n_loc & 63;
        const uint16_t* s_b_sub = s_b + sb * B_SUB_ELEMS;
        uint32_t bk0, bk1, bk2, bk3;
        ldmatrix_x4_trans_u32(bk0, bk1, bk2, bk3, smem_u32addr(s_b_sub + bk_row * 64 + swiz128_bf16_col(bk_row, nc)));

        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk0, bk1);
          acc[mi][ni2][0] = fmaf(t0, sc0[mi], acc[mi][ni2][0]);
          acc[mi][ni2][1] = fmaf(t1, sc0[mi], acc[mi][ni2][1]);
          acc[mi][ni2][2] = fmaf(t2, sc1[mi], acc[mi][ni2][2]);
          acc[mi][ni2][3] = fmaf(t3, sc1[mi], acc[mi][ni2][3]);

          t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
          mma_m16n8k16_f16(t0, t1, t2, t3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], bk2, bk3);
          acc[mi][ni2 + 1][0] = fmaf(t0, sc0[mi], acc[mi][ni2 + 1][0]);
          acc[mi][ni2 + 1][1] = fmaf(t1, sc0[mi], acc[mi][ni2 + 1][1]);
          acc[mi][ni2 + 1][2] = fmaf(t2, sc1[mi], acc[mi][ni2 + 1][2]);
          acc[mi][ni2 + 1][3] = fmaf(t3, sc1[mi], acc[mi][ni2 + 1][3]);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    const uint32_t ns = (stage_phase & 0xffu) + 1u;
    stage_phase = (ns == static_cast<uint32_t>(STAGES)) ? ((stage_phase & 0xff00u) ^ 0x100u) : ((stage_phase & 0xff00u) | ns);
  }

  float* w_ep = reinterpret_cast<float*>(smem_raw) + warp_id * EP_W_FLOATS;
  constexpr int VEC4_PER_ROW = WN / 4;
  constexpr int ROWS_PER_STEP = 32 / VEC4_PER_ROW;
  const int r_in_step = lane / VEC4_PER_ROW;
  const int c4 = lane % VEC4_PER_ROW;
  const int64_t n_stride4 = static_cast<int64_t>(N) >> 2;
  const int n_col4 = ((n0 + warp_n * WN) >> 2) + c4;
  float4* c4_out = reinterpret_cast<float4*>(c_out);

  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int col = ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&w_ep[gid * EP_W_STRIDE + col]) =
            (sub == 0) ? make_float2(acc[mi][ni][0], acc[mi][ni][1])
                       : make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
      __syncwarp();
      const int r_base = m0 + warp_m * WM + mi * 16 + sub * 8;
      #pragma unroll
      for (int rr = 0; rr < 8; rr += ROWS_PER_STEP) {
        const int lr = rr + r_in_step;
        const int row = r_base + lr;
        if (row < M) {
          const float4 v = *reinterpret_cast<const float4*>(&w_ep[lr * EP_W_STRIDE + c4 * 4]);
          st_cs_f4(c4_out + static_cast<int64_t>(row) * n_stride4 + n_col4, v);
        }
      }
      __syncwarp();
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm120_sfp16_f16_nn_gemm_64x128_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_impl<64, 128, 3, 2, 2>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 4) void sm120_sfp16_f16_nn_gemm_64x128_s4(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_impl<64, 128, 4, 2, 2>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2) void sm120_sfp16_f16_nn_gemm_128x128_bk32_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_impl<128, 128, 3, 4, 2>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 2) void sm120_sfp16_f16_nn_gemm_64x256_bk32_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_impl<64, 256, 2, 2, 4>(tmap_a, tmap_b, a_scale, c_out, M, N, K);
}

template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N, bool kHasRes = false>
__device__ __forceinline__ void sfp16_f16_nn_gemm_bk64_impl(
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    const uint8_t* __restrict__ a_scale,
    const float* res_in,
    float* c_out, int M, int N, int K) {
  constexpr int BK = 64;
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int M_ITERS = WM / 16;
  constexpr int N_ITERS = WN / 8;
  constexpr int B_SUBS = BN / 64;
  constexpr int A_ELEMS = BM * BK;
  constexpr int A_BYTES = A_ELEMS * 2;
  constexpr int B_SUB_ELEMS = BK * 64;
  constexpr int B_BYTES = B_SUBS * B_SUB_ELEMS * 2;
  constexpr uint32_t STAGE_BYTES = A_BYTES + B_BYTES;

  constexpr int EP_W_STRIDE = WN + 4;
  constexpr int EP_W_FLOATS = 8 * EP_W_STRIDE;
  constexpr int EPILOGUE_BYTES = NUM_WARPS * EP_W_FLOATS * 4;
  constexpr int MBAR_OFFSET = (((STAGES * STAGE_BYTES > EPILOGUE_BYTES) ? (STAGES * STAGE_BYTES) : EPILOGUE_BYTES) + 15) & ~15;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + MBAR_OFFSET);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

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

  const int num_k = K >> 6;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k) {
        uint8_t* s_base = smem_raw + s * STAGE_BYTES;
        uint16_t* s_a = reinterpret_cast<uint16_t*>(s_base);
        uint16_t* s_b = reinterpret_cast<uint16_t*>(s_base + A_BYTES);
        mbarrier_arrive_expect_tx(&mbar[s], STAGE_BYTES);
        tma_load_2d(s_a, &tmap_a, &mbar[s], s * BK, m0);
        #pragma unroll
        for (int sb = 0; sb < B_SUBS; ++sb) {
          tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[s], n0 + sb * 64, s * BK);
        }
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

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int a_r_off = warp_m * WM + (lane & 15);
  const int a_r_xor128 = (a_r_off & 7) << 3;
  const int a_c16_lane = (lane >> 4) << 3;
  const int b_k_lane = lane & 15;
  const int b_n_lane = (lane & 16) ? 8 : 0;
  const uint16_t* a_scale16 = reinterpret_cast<const uint16_t*>(a_scale);

  int stage = 0;
  uint32_t phase = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + (STAGES - 1);
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next % STAGES;
      uint8_t* ns_base = smem_raw + ns * STAGE_BYTES;
      uint16_t* ns_a = reinterpret_cast<uint16_t*>(ns_base);
      uint16_t* ns_b = reinterpret_cast<uint16_t*>(ns_base + A_BYTES);
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      #pragma unroll
      for (int sb = 0; sb < B_SUBS; ++sb) {
        tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[ns], n0 + sb * 64, k_next * BK);
      }
    }

    uint32_t p0[M_ITERS], p1[M_ITERS];
    #pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int gr0 = m0 + warp_m * WM + mi * 16 + gid;
      const int gr1 = gr0 + 8;
      p0[mi] = (gr0 < M) ? static_cast<uint32_t>(__ldg(a_scale16 + static_cast<int64_t>(gr0) * num_k + kt)) : 0u;
      p1[mi] = (gr1 < M) ? static_cast<uint32_t>(__ldg(a_scale16 + static_cast<int64_t>(gr1) * num_k + kt)) : 0u;
    }

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const uint8_t* s_base = smem_raw + stage * STAGE_BYTES;
    const uint16_t* s_a = reinterpret_cast<const uint16_t*>(s_base);
    const uint16_t* s_b = reinterpret_cast<const uint16_t*>(s_base + A_BYTES);

    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
      const int k_base = g * 32;
      float s0[M_ITERS], s1[M_ITERS];
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const uint32_t e0 = (g == 0) ? (p0[mi] & 0xFFu) : (p0[mi] >> 8);
        const uint32_t e1 = (g == 0) ? (p1[mi] & 0xFFu) : (p1[mi] >> 8);
        s0[mi] = __uint_as_float(e0 << 23);
        s1[mi] = __uint_as_float(e1 << 23);
      }
      uint32_t fa0[M_ITERS][4], fa1[M_ITERS][4];
      const int c0 = (k_base + a_c16_lane) ^ a_r_xor128;
      const int c1 = (k_base + 16 + a_c16_lane) ^ a_r_xor128;
      #pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r = a_r_off + mi * 16;
        ldmatrix_x4_u32(fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], smem_u32addr(s_a + r * BK + c0));
        ldmatrix_x4_u32(fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], smem_u32addr(s_a + r * BK + c1));
      }

      const int kb0 = k_base + b_k_lane;
      const int kb1 = k_base + 16 + b_k_lane;
      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int n_loc = warp_n * WN + ni2 * 8 + b_n_lane;
        const int sb = n_loc >> 6;
        const int nc = n_loc & 63;
        const uint16_t* s_b_sub = s_b + sb * B_SUB_ELEMS;
        uint32_t bk0_0, bk0_1, bk0_2, bk0_3;
        uint32_t bk1_0, bk1_1, bk1_2, bk1_3;
        ldmatrix_x4_trans_u32(bk0_0, bk0_1, bk0_2, bk0_3, smem_u32addr(s_b_sub + kb0 * 64 + swiz128_bf16_col(kb0, nc)));
        ldmatrix_x4_trans_u32(bk1_0, bk1_1, bk1_2, bk1_3, smem_u32addr(s_b_sub + kb1 * 64 + swiz128_bf16_col(kb1, nc)));

        float t[M_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          t[mi][0] = 0.0f; t[mi][1] = 0.0f; t[mi][2] = 0.0f; t[mi][3] = 0.0f;
          mma_m16n8k16_f16(t[mi][0], t[mi][1], t[mi][2], t[mi][3], fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], bk0_0, bk0_1);
        }
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_f16(t[mi][0], t[mi][1], t[mi][2], t[mi][3], fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], bk1_0, bk1_1);
        }
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          acc[mi][ni2][0] = fmaf(t[mi][0], s0[mi], acc[mi][ni2][0]);
          acc[mi][ni2][1] = fmaf(t[mi][1], s0[mi], acc[mi][ni2][1]);
          acc[mi][ni2][2] = fmaf(t[mi][2], s1[mi], acc[mi][ni2][2]);
          acc[mi][ni2][3] = fmaf(t[mi][3], s1[mi], acc[mi][ni2][3]);
        }
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          t[mi][0] = 0.0f; t[mi][1] = 0.0f; t[mi][2] = 0.0f; t[mi][3] = 0.0f;
          mma_m16n8k16_f16(t[mi][0], t[mi][1], t[mi][2], t[mi][3], fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], bk0_2, bk0_3);
        }
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          mma_m16n8k16_f16(t[mi][0], t[mi][1], t[mi][2], t[mi][3], fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], bk1_2, bk1_3);
        }
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          acc[mi][ni2 + 1][0] = fmaf(t[mi][0], s0[mi], acc[mi][ni2 + 1][0]);
          acc[mi][ni2 + 1][1] = fmaf(t[mi][1], s0[mi], acc[mi][ni2 + 1][1]);
          acc[mi][ni2 + 1][2] = fmaf(t[mi][2], s1[mi], acc[mi][ni2 + 1][2]);
          acc[mi][ni2 + 1][3] = fmaf(t[mi][3], s1[mi], acc[mi][ni2 + 1][3]);
        }
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    ++stage;
    if (stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  float* w_ep = reinterpret_cast<float*>(smem_raw) + warp_id * EP_W_FLOATS;
  constexpr int VEC4_PER_ROW = WN / 4;
  constexpr int ROWS_PER_STEP = 32 / VEC4_PER_ROW;
  const int r_in_step = lane / VEC4_PER_ROW;
  const int c4 = lane % VEC4_PER_ROW;
  const int64_t n_stride4 = static_cast<int64_t>(N) >> 2;
  const int n_col4 = ((n0 + warp_n * WN) >> 2) + c4;
  float4* c4_out = reinterpret_cast<float4*>(c_out);

  #pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      #pragma unroll
      for (int ni = 0; ni < N_ITERS; ++ni) {
        const int col = ni * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(&w_ep[gid * EP_W_STRIDE + col]) =
            (sub == 0) ? make_float2(acc[mi][ni][0], acc[mi][ni][1])
                       : make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
      __syncwarp();
      const int r_base = m0 + warp_m * WM + mi * 16 + sub * 8;
      #pragma unroll
      for (int rr = 0; rr < 8; rr += ROWS_PER_STEP) {
        const int lr = rr + r_in_step;
        const int row = r_base + lr;
        if (row < M) {
          float4 v = *reinterpret_cast<const float4*>(&w_ep[lr * EP_W_STRIDE + c4 * 4]);
          if constexpr (kHasRes) {
            const float4* r4 = reinterpret_cast<const float4*>(res_in);
            const float4 rv = ld_cs_f4(r4 + static_cast<int64_t>(row) * n_stride4 + n_col4);
            v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
          }
          st_cs_f4(c4_out + static_cast<int64_t>(row) * n_stride4 + n_col4, v);
        }
      }
      __syncwarp();
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 3) void sm120_sfp16_f16_nn_gemm_64x128_bk64_s2(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<64, 128, 2, 2, 2, false>(tmap_a, tmap_b, a_scale, nullptr, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 4) void sm120_sfp16_f16_nn_gemm_64x64_bk64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<64, 64, 3, 2, 2, false>(tmap_a, tmap_b, a_scale, nullptr, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 4) void sm120_sfp16_f16_nn_gemm_32x128_bk64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<32, 128, 3, 1, 4, false>(tmap_a, tmap_b, a_scale, nullptr, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_sfp16_f16_nn_gemm_64x128_bk64_s2_add(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, const float* res_in,
    float* c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<64, 128, 2, 2, 2, true>(tmap_a, tmap_b, a_scale, res_in, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void sm120_sfp16_f16_nn_gemm_64x64_bk64_s3_add(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, const float* res_in,
    float* c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<64, 64, 3, 2, 2, true>(tmap_a, tmap_b, a_scale, res_in, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 1) void sm120_sfp16_f16_nn_gemm_32x128_bk64_s3_add(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, const float* res_in,
    float* c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<32, 128, 3, 1, 4, true>(tmap_a, tmap_b, a_scale, res_in, c_out, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 3) void sm120_sfp16_f16_nn_gemm_64x128_bk64_s3(
    const __grid_constant__ CUtensorMap tmap_a, const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale, float* __restrict__ c_out, int M, int N, int K) {
  sfp16_f16_nn_gemm_bk64_impl<64, 128, 3, 2, 2, false>(tmap_a, tmap_b, a_scale, nullptr, c_out, M, N, K);
}

// ============================================================================
// Epilogue-Fused SFP16 x FP16 NN GEMM (BK=32, S=2, 2 CTAs/SM, 0 SPILLS!)
//   1) sm120_sfp16_f16_nn_gemm_32x256_bk32_s2_rms_res_b1_mxfp8  (Edge B1 W1 + RMS B1 + MXFP8 dy)
//   2) sm120_sfp16_f16_nn_gemm_32x256_bk32_s2_rms_res_bwd       (Edge B2 W1 + RMS Bwd + dgamma)
// Eliminates dx_hat [E, 256] FP32 HBM write+read (3.06 GB/step) & 90 launches/step!
// ============================================================================

__device__ __forceinline__ float4 _ep_ld_cs_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void _ep_st_cs_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint32_t _ep_max_u16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t _ep_bf16x4_to_e4m3x4(uint32_t bf_lo, uint32_t bf_hi, float inv_scale) {
  float f0 = __uint_as_float(bf_lo << 16) * inv_scale;
  float f1 = __uint_as_float(bf_lo & 0xffff0000u) * inv_scale;
  float f2 = __uint_as_float(bf_hi << 16) * inv_scale;
  float f3 = __uint_as_float(bf_hi & 0xffff0000u) * inv_scale;
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3), "f"(f2));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ float _ep_warp_sum_f32(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void _ep_st_smem_bf16_swz256(uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * 256 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void _ep_quant_emit_32x1_bf16_smem256(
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
    uint32_t lo = smem_bf16[r0 * 256 + (col ^ ((r0 & 7) << 3))];
    uint32_t hi = smem_bf16[r1 * 256 + (col ^ ((r1 & 7) << 3))];
    uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = _ep_max_u16x2(amax2, p & ABS_MASK);
  }
  uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
  uint32_t e = (amax + 0x1fu) >> 7;
  uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
  float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = _ep_bf16x4_to_e4m3x4(raw[0],  raw[1],  inv_s);
  q0.y = _ep_bf16x4_to_e4m3x4(raw[2],  raw[3],  inv_s);
  q0.z = _ep_bf16x4_to_e4m3x4(raw[4],  raw[5],  inv_s);
  q0.w = _ep_bf16x4_to_e4m3x4(raw[6],  raw[7],  inv_s);
  q1.x = _ep_bf16x4_to_e4m3x4(raw[8],  raw[9],  inv_s);
  q1.y = _ep_bf16x4_to_e4m3x4(raw[10], raw[11], inv_s);
  q1.z = _ep_bf16x4_to_e4m3x4(raw[12], raw[13], inv_s);
  q1.w = _ep_bf16x4_to_e4m3x4(raw[14], raw[15], inv_s);

  const size_t out_row = static_cast<size_t>(k64) * 256ULL + static_cast<size_t>(col);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  _ep_st_cs_u4(reinterpret_cast<uint4*>(out_p + 0), q0);
  _ep_st_cs_u4(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * 256ULL + static_cast<size_t>(col)] =
      static_cast<uint8_t>(u);
}

// 1) 32x256, BK=32, STAGES=2, 2x4 warps (256 threads, M_ITERS=1 -> only 32 acc regs, 0 spills, 2 CTAs/SM!)
extern "C" __global__ __launch_bounds__(256, 2) void sm120_sfp16_f16_nn_gemm_32x256_bk32_s2_rms_res_b1_mxfp8(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint8_t* __restrict__ dy_fp8,
    uint8_t* __restrict__ dy_sf,
    uint2* __restrict__ proj_saved_bf16,
    int M, int K) {
  constexpr int BM = 32, BN = 256, BK = 32, STAGES = 2;
  constexpr int WM = 16, N_ITERS = 8;
  constexpr int A_BYTES = BM * BK * 2;              // 2048
  constexpr int B_SUBS = BN / 64;                   // 4
  constexpr int B_SUB_ELEMS = BK * 64;              // 2048
  constexpr int B_BYTES = B_SUBS * B_SUB_ELEMS * 2; // 16384
  constexpr uint32_t STAGE_BYTES = A_BYTES + B_BYTES; // 18432
  // P0-1: Place mbarrier past epilogue SMEM (smem_dh [0,32768) + smem_bf16 [32768,49152))
  // so epilogue stores NEVER overwrite live mbarrier objects! Total SMEM = 49168 B (2 CTAs/SM).
  constexpr int EPILOGUE_END = 32768 + 16384;         // 49152
  constexpr int MBAR_OFFSET = EPILOGUE_END;           // 49152
  static_assert(MBAR_OFFSET >= STAGES * static_cast<int>(STAGE_BYTES) && MBAR_OFFSET >= 49152,
                "mbar must sit strictly past both TMA stages and epilogue SMEM");

  extern __shared__ __align__(1024) uint8_t smem_ep_b1[];
  const int k64 = blockIdx.x >> 1;
  const int k_half = blockIdx.x & 1;
  const int m0 = k64 * 64 + k_half * 32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = wid >> 2;  // 0..1 (each owns 16 rows -> 32 rows total!)
  const int warp_n = wid & 3;   // 0..3 (each owns 64 cols -> 256 cols total!)
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  float* smem_dh = reinterpret_cast<float*>(smem_ep_b1);
  uint16_t* smem_bf16 = reinterpret_cast<uint16_t*>(smem_ep_b1 + 32768);

  if (m0 < M) {
    uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_ep_b1 + MBAR_OFFSET);
    if (tid == 0) {
      #pragma unroll
      for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
      mbarrier_fence_init();
    }
    __syncthreads();

    const int num_k = K >> 5;
    if (tid == 0 && num_k > 0) {
      uint16_t* s_a = reinterpret_cast<uint16_t*>(smem_ep_b1);
      uint16_t* s_b = reinterpret_cast<uint16_t*>(smem_ep_b1 + A_BYTES);
      mbarrier_arrive_expect_tx(&mbar[0], STAGE_BYTES);
      tma_load_2d(s_a, &tmap_a, &mbar[0], 0, m0);
      #pragma unroll
      for (int sb = 0; sb < B_SUBS; ++sb) {
        tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[0], sb * 64, 0);
      }
    }

    float acc[N_ITERS][4];
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni)
      acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    const int a_r_off = warp_m * WM + (lane & 15);
    const int a_r_xor = (a_r_off >> 1) & 3;
    const int a_c16_lane = (lane >> 4);
    const int c0 = (a_c16_lane ^ a_r_xor) << 3;
    const int c1 = ((2 + a_c16_lane) ^ a_r_xor) << 3;
    const int b_k_lane = lane & 15;
    const int b_n_lane = (lane & 16) ? 8 : 0;
    const int gr0 = m0 + warp_m * WM + gid;
    const int gr1 = gr0 + 8;

    int stage = 0;
    uint32_t phase = 0u;
    for (int kt = 0; kt < num_k; ++kt) {
      const int k_next = kt + 1;
      if (tid == 0 && k_next < num_k) {
        const int ns = k_next & 1;
        uint8_t* ns_base = smem_ep_b1 + ns * STAGE_BYTES;
        uint16_t* ns_a = reinterpret_cast<uint16_t*>(ns_base);
        uint16_t* ns_b = reinterpret_cast<uint16_t*>(ns_base + A_BYTES);
        mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
        tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
        #pragma unroll
        for (int sb = 0; sb < B_SUBS; ++sb) {
          tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[ns], sb * 64, k_next * BK);
        }
      }

      const uint32_t e0 = (gr0 < M) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<int64_t>(gr0) * num_k + kt)) : 0u;
      const uint32_t e1 = (gr1 < M) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<int64_t>(gr1) * num_k + kt)) : 0u;
      const float sc0 = __uint_as_float(e0 << 23);
      const float sc1 = __uint_as_float(e1 << 23);

      mbarrier_try_wait_parity(&mbar[stage], phase);
      const uint8_t* s_base = smem_ep_b1 + stage * STAGE_BYTES;
      const uint16_t* s_a = reinterpret_cast<const uint16_t*>(s_base);
      const uint16_t* s_b_sub = reinterpret_cast<const uint16_t*>(s_base + A_BYTES) + warp_n * B_SUB_ELEMS;

      uint32_t fa0_0, fa0_1, fa0_2, fa0_3;
      uint32_t fa1_0, fa1_1, fa1_2, fa1_3;
      ldmatrix_x4_u32(fa0_0, fa0_1, fa0_2, fa0_3, smem_u32addr(s_a + a_r_off * BK + c0));
      ldmatrix_x4_u32(fa1_0, fa1_1, fa1_2, fa1_3, smem_u32addr(s_a + a_r_off * BK + c1));

      #pragma unroll
      for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
        const int nc = ni2 * 8 + b_n_lane;
        uint32_t bk0_0, bk0_1, bk0_2, bk0_3;
        uint32_t bk1_0, bk1_1, bk1_2, bk1_3;
        ldmatrix_x4_trans_u32(bk0_0, bk0_1, bk0_2, bk0_3, smem_u32addr(s_b_sub + b_k_lane * 64 + swiz128_bf16_col(b_k_lane, nc)));
        ldmatrix_x4_trans_u32(bk1_0, bk1_1, bk1_2, bk1_3, smem_u32addr(s_b_sub + (16 + b_k_lane) * 64 + swiz128_bf16_col(16 + b_k_lane, nc)));

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3, fa0_0, fa0_1, fa0_2, fa0_3, bk0_0, bk0_1);
        mma_m16n8k16_f16(t0, t1, t2, t3, fa1_0, fa1_1, fa1_2, fa1_3, bk1_0, bk1_1);
        acc[ni2][0] = fmaf(t0, sc0, acc[ni2][0]);
        acc[ni2][1] = fmaf(t1, sc0, acc[ni2][1]);
        acc[ni2][2] = fmaf(t2, sc1, acc[ni2][2]);
        acc[ni2][3] = fmaf(t3, sc1, acc[ni2][3]);

        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3, fa0_0, fa0_1, fa0_2, fa0_3, bk0_2, bk0_3);
        mma_m16n8k16_f16(t0, t1, t2, t3, fa1_0, fa1_1, fa1_2, fa1_3, bk1_2, bk1_3);
        acc[ni2 + 1][0] = fmaf(t0, sc0, acc[ni2 + 1][0]);
        acc[ni2 + 1][1] = fmaf(t1, sc0, acc[ni2 + 1][1]);
        acc[ni2 + 1][2] = fmaf(t2, sc1, acc[ni2 + 1][2]);
        acc[ni2 + 1][3] = fmaf(t3, sc1, acc[ni2 + 1][3]);
      }
      fence_proxy_async_cta();
      __syncthreads();
      stage ^= 1;
      if (stage == 0) phase ^= 1u;
    }

    // All 8 warps write their 16x64 acc tile into smem_dh[32][256] in one shot -> acc immediately dies!
    const int r0 = warp_m * 16 + gid;
    const int r1 = r0 + 8;
    const int swz0 = (r0 & 3) << 3;
    const int swz1 = (r1 & 3) << 3;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int col = warp_n * 64 + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&smem_dh[r0 * 256 + (col ^ swz0)]) = make_float2(acc[ni][0], acc[ni][1]);
      *reinterpret_cast<float2*>(&smem_dh[r1 * 256 + (col ^ swz1)]) = make_float2(acc[ni][2], acc[ni][3]);
    }
    __syncthreads();
  }

  // Fused RMSNorm B1 + MXFP8 dy emission over the 32 rows (8 warps x 4 rows/warp!)
  const float4 gam0 = __ldg(gamma + lane);
  const float4 gam1 = __ldg(gamma + 32 + lane);
  #pragma unroll 1
  for (int rr = 0; rr < 32; rr += 8) {
    const int r_local = rr + wid;
    const int row = m0 + r_local;
    uint2 db0 = make_uint2(0u, 0u);
    uint2 db1 = make_uint2(0u, 0u);
    if (row < M) {
      const int64_t base = static_cast<int64_t>(row) * 64;
      const float a = rstd[row];
      const float4 xv0 = x[base + lane];
      const float4 xv1 = x[base + 32 + lane];
      const float4 y0 = make_float4(xv0.x * a, xv0.y * a, xv0.z * a, xv0.w * a);
      const float4 y1 = make_float4(xv1.x * a, xv1.y * a, xv1.z * a, xv1.w * a);
      const int swz = (r_local & 3) << 3;
      const float4 dh0 = *reinterpret_cast<const float4*>(&smem_dh[r_local * 256 + ((lane * 4) ^ swz)]);
      const float4 dh1 = *reinterpret_cast<const float4*>(&smem_dh[r_local * 256 + (((32 + lane) * 4) ^ swz)]);
      const float4 g0 = make_float4(dh0.x * gam0.x, dh0.y * gam0.y, dh0.z * gam0.z, dh0.w * gam0.w);
      const float4 g1 = make_float4(dh1.x * gam1.x, dh1.y * gam1.y, dh1.z * gam1.z, dh1.w * gam1.w);
      const float dot = y0.x * g0.x + y0.y * g0.y + y0.z * g0.z + y0.w * g0.w
                      + y1.x * g1.x + y1.y * g1.y + y1.z * g1.z + y1.w * g1.w;
      const float alpha = _ep_warp_sum_f32(dot) * (1.0f / 256.0f);
      if (lane == 0) alpha_f32[row] = alpha;
      st_cs_u2(proj_saved_bf16 + base + lane, pack_f4_to_bf16_u2(dh0));
      st_cs_u2(proj_saved_bf16 + base + 32 + lane, pack_f4_to_bf16_u2(dh1));
      const float4 dy0 = dy_f32[base + lane];
      const float4 dy1 = dy_f32[base + 32 + lane];
      dx_f32[base + lane] = make_float4(
          dy0.x + (g0.x - alpha * y0.x) * a, dy0.y + (g0.y - alpha * y0.y) * a,
          dy0.z + (g0.z - alpha * y0.z) * a, dy0.w + (g0.w - alpha * y0.w) * a);
      dx_f32[base + 32 + lane] = make_float4(
          dy1.x + (g1.x - alpha * y1.x) * a, dy1.y + (g1.y - alpha * y1.y) * a,
          dy1.z + (g1.z - alpha * y1.z) * a, dy1.w + (g1.w - alpha * y1.w) * a);
      db0 = pack_f4_to_bf16_u2(dy0);
      db1 = pack_f4_to_bf16_u2(dy1);
      st_cs_u2(dy_bf16 + base + lane, db0);
      st_cs_u2(dy_bf16 + base + 32 + lane, db1);
    }
    _ep_st_smem_bf16_swz256(smem_bf16, r_local, lane, db0);
    _ep_st_smem_bf16_swz256(smem_bf16, r_local, 32 + lane, db1);
  }
  __syncthreads();
  _ep_quant_emit_32x1_bf16_smem256(smem_bf16, tid, k64, k_half, dy_fp8, dy_sf);
}

// 2) 32x256, BK=32, STAGES=2, 2x4 warps (256 threads, M_ITERS=1 -> 0 spills, 1-pass x load, 2 CTAs/SM!)
extern "C" __global__ __launch_bounds__(256, 2) void sm120_sfp16_f16_nn_gemm_32x256_bk32_s2_rms_res_bwd(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ a_scale,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float* __restrict__ dgamma_out,
    int M, int K, int has_dy) {
  constexpr int BM = 32, BN = 256, BK = 32, STAGES = 2;
  constexpr int WM = 16, N_ITERS = 8;
  constexpr int A_BYTES = BM * BK * 2;              // 2048
  constexpr int B_SUBS = BN / 64;                   // 4
  constexpr int B_SUB_ELEMS = BK * 64;              // 2048
  constexpr int B_BYTES = B_SUBS * B_SUB_ELEMS * 2; // 16384
  constexpr uint32_t STAGE_BYTES = A_BYTES + B_BYTES; // 18432
  constexpr int MBAR_OFFSET = STAGES * STAGE_BYTES;   // 36864

  extern __shared__ __align__(1024) uint8_t smem_ep_bwd[];
  const int m0 = blockIdx.x * 32;
  if (m0 >= M) return;

  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_ep_bwd + MBAR_OFFSET);
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = wid >> 2;
  const int warp_n = wid & 3;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&mbar[s], 1);
    mbarrier_fence_init();
  }
  __syncthreads();

  const int num_k = K >> 5;
  if (tid == 0 && num_k > 0) {
    uint16_t* s_a = reinterpret_cast<uint16_t*>(smem_ep_bwd);
    uint16_t* s_b = reinterpret_cast<uint16_t*>(smem_ep_bwd + A_BYTES);
    mbarrier_arrive_expect_tx(&mbar[0], STAGE_BYTES);
    tma_load_2d(s_a, &tmap_a, &mbar[0], 0, m0);
    #pragma unroll
    for (int sb = 0; sb < B_SUBS; ++sb) {
      tma_load_2d(s_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[0], sb * 64, 0);
    }
  }

  float acc[N_ITERS][4];
  #pragma unroll
  for (int ni = 0; ni < N_ITERS; ++ni)
    acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

  const int a_r_off = warp_m * WM + (lane & 15);
  const int a_r_xor = (a_r_off >> 1) & 3;
  const int a_c16_lane = (lane >> 4);
  const int c0 = (a_c16_lane ^ a_r_xor) << 3;
  const int c1 = ((2 + a_c16_lane) ^ a_r_xor) << 3;
  const int b_k_lane = lane & 15;
  const int b_n_lane = (lane & 16) ? 8 : 0;
  const int gr0 = m0 + warp_m * WM + gid;
  const int gr1 = gr0 + 8;

  int stage = 0;
  uint32_t phase = 0u;
  for (int kt = 0; kt < num_k; ++kt) {
    const int k_next = kt + 1;
    if (tid == 0 && k_next < num_k) {
      const int ns = k_next & 1;
      uint8_t* ns_base = smem_ep_bwd + ns * STAGE_BYTES;
      uint16_t* ns_a = reinterpret_cast<uint16_t*>(ns_base);
      uint16_t* ns_b = reinterpret_cast<uint16_t*>(ns_base + A_BYTES);
      mbarrier_arrive_expect_tx(&mbar[ns], STAGE_BYTES);
      tma_load_2d(ns_a, &tmap_a, &mbar[ns], k_next * BK, m0);
      #pragma unroll
      for (int sb = 0; sb < B_SUBS; ++sb) {
        tma_load_2d(ns_b + sb * B_SUB_ELEMS, &tmap_b, &mbar[ns], sb * 64, k_next * BK);
      }
    }

    const uint32_t e0 = (gr0 < M) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<int64_t>(gr0) * num_k + kt)) : 0u;
    const uint32_t e1 = (gr1 < M) ? static_cast<uint32_t>(__ldg(a_scale + static_cast<int64_t>(gr1) * num_k + kt)) : 0u;
    const float sc0 = __uint_as_float(e0 << 23);
    const float sc1 = __uint_as_float(e1 << 23);

    mbarrier_try_wait_parity(&mbar[stage], phase);
    const uint8_t* s_base = smem_ep_bwd + stage * STAGE_BYTES;
    const uint16_t* s_a = reinterpret_cast<const uint16_t*>(s_base);
    const uint16_t* s_b_sub = reinterpret_cast<const uint16_t*>(s_base + A_BYTES) + warp_n * B_SUB_ELEMS;

    uint32_t fa0_0, fa0_1, fa0_2, fa0_3;
    uint32_t fa1_0, fa1_1, fa1_2, fa1_3;
    ldmatrix_x4_u32(fa0_0, fa0_1, fa0_2, fa0_3, smem_u32addr(s_a + a_r_off * BK + c0));
    ldmatrix_x4_u32(fa1_0, fa1_1, fa1_2, fa1_3, smem_u32addr(s_a + a_r_off * BK + c1));

    #pragma unroll
    for (int ni2 = 0; ni2 < N_ITERS; ni2 += 2) {
      const int nc = ni2 * 8 + b_n_lane;
      uint32_t bk0_0, bk0_1, bk0_2, bk0_3;
      uint32_t bk1_0, bk1_1, bk1_2, bk1_3;
      ldmatrix_x4_trans_u32(bk0_0, bk0_1, bk0_2, bk0_3, smem_u32addr(s_b_sub + b_k_lane * 64 + swiz128_bf16_col(b_k_lane, nc)));
      ldmatrix_x4_trans_u32(bk1_0, bk1_1, bk1_2, bk1_3, smem_u32addr(s_b_sub + (16 + b_k_lane) * 64 + swiz128_bf16_col(16 + b_k_lane, nc)));

      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      mma_m16n8k16_f16(t0, t1, t2, t3, fa0_0, fa0_1, fa0_2, fa0_3, bk0_0, bk0_1);
      mma_m16n8k16_f16(t0, t1, t2, t3, fa1_0, fa1_1, fa1_2, fa1_3, bk1_0, bk1_1);
      acc[ni2][0] = fmaf(t0, sc0, acc[ni2][0]);
      acc[ni2][1] = fmaf(t1, sc0, acc[ni2][1]);
      acc[ni2][2] = fmaf(t2, sc1, acc[ni2][2]);
      acc[ni2][3] = fmaf(t3, sc1, acc[ni2][3]);

      t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
      mma_m16n8k16_f16(t0, t1, t2, t3, fa0_0, fa0_1, fa0_2, fa0_3, bk0_2, bk0_3);
      mma_m16n8k16_f16(t0, t1, t2, t3, fa1_0, fa1_1, fa1_2, fa1_3, bk1_2, bk1_3);
      acc[ni2 + 1][0] = fmaf(t0, sc0, acc[ni2 + 1][0]);
      acc[ni2 + 1][1] = fmaf(t1, sc0, acc[ni2 + 1][1]);
      acc[ni2 + 1][2] = fmaf(t2, sc1, acc[ni2 + 1][2]);
      acc[ni2 + 1][3] = fmaf(t3, sc1, acc[ni2 + 1][3]);
    }
    fence_proxy_async_cta();
    __syncthreads();
    stage ^= 1;
    if (stage == 0) phase ^= 1u;
  }

  // All 8 warps write their 16x64 acc tile into smem_dh[32][256] -> acc immediately dies!
  float* smem_dh = reinterpret_cast<float*>(smem_ep_bwd);
  {
    const int r0 = warp_m * 16 + gid;
    const int r1 = r0 + 8;
    const int swz0 = (r0 & 3) << 3;
    const int swz1 = (r1 & 3) << 3;
    #pragma unroll
    for (int ni = 0; ni < N_ITERS; ++ni) {
      const int col = warp_n * 64 + ni * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&smem_dh[r0 * 256 + (col ^ swz0)]) = make_float2(acc[ni][0], acc[ni][1]);
      *reinterpret_cast<float2*>(&smem_dh[r1 * 256 + (col ^ swz1)]) = make_float2(acc[ni][2], acc[ni][3]);
    }
  }
  __syncthreads();

  // 1-pass RMSNorm Bwd + register dgamma accumulation (all 128 regs free!)
  const float4 g0 = __ldg(gamma + lane);
  const float4 g1 = __ldg(gamma + 32 + lane);
  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll 1
  for (int rr = 0; rr < 32; rr += 8) {
    const int r_local = rr + wid;
    const int row = m0 + r_local;
    if (row < M) {
      const int64_t base = static_cast<int64_t>(row) * 64;
      const float4 x0 = _ep_ld_cs_f4(x + base + lane);
      const float4 x1 = _ep_ld_cs_f4(x + base + 32 + lane);
      const int swz = (r_local & 3) << 3;
      const float4 dh0 = *reinterpret_cast<const float4*>(&smem_dh[r_local * 256 + ((lane * 4) ^ swz)]);
      const float4 dh1 = *reinterpret_cast<const float4*>(&smem_dh[r_local * 256 + (((32 + lane) * 4) ^ swz)]);
      const float inv = rstd[row];

      const float4 s0 = make_float4(dh0.x * g0.x, dh0.y * g0.y, dh0.z * g0.z, dh0.w * g0.w);
      const float4 s1 = make_float4(dh1.x * g1.x, dh1.y * g1.y, dh1.z * g1.z, dh1.w * g1.w);
      float dot = s0.x * x0.x + s0.y * x0.y + s0.z * x0.z + s0.w * x0.w
                + s1.x * x1.x + s1.y * x1.y + s1.z * x1.z + s1.w * x1.w;
      dot = _ep_warp_sum_f32(dot);
      const float inv3_c = (inv * inv * inv) * (dot * (1.0f / 256.0f));

      float4 dx0 = make_float4(
          inv * s0.x - inv3_c * x0.x, inv * s0.y - inv3_c * x0.y,
          inv * s0.z - inv3_c * x0.z, inv * s0.w - inv3_c * x0.w);
      float4 dx1 = make_float4(
          inv * s1.x - inv3_c * x1.x, inv * s1.y - inv3_c * x1.y,
          inv * s1.z - inv3_c * x1.z, inv * s1.w - inv3_c * x1.w);
      if (has_dy) {
        const float4 dy0 = _ep_ld_cs_f4(dy_skip + base + lane);
        const float4 dy1 = _ep_ld_cs_f4(dy_skip + base + 32 + lane);
        dx0.x += dy0.x; dx0.y += dy0.y; dx0.z += dy0.z; dx0.w += dy0.w;
        dx1.x += dy1.x; dx1.y += dy1.y; dx1.z += dy1.z; dx1.w += dy1.w;
      }
      st_cs_f4(dx_out + base + lane, dx0);
      st_cs_f4(dx_out + base + 32 + lane, dx1);

      dg0.x = fmaf(dh0.x * x0.x, inv, dg0.x);
      dg0.y = fmaf(dh0.y * x0.y, inv, dg0.y);
      dg0.z = fmaf(dh0.z * x0.z, inv, dg0.z);
      dg0.w = fmaf(dh0.w * x0.w, inv, dg0.w);
      dg1.x = fmaf(dh1.x * x1.x, inv, dg1.x);
      dg1.y = fmaf(dh1.y * x1.y, inv, dg1.y);
      dg1.z = fmaf(dh1.z * x1.z, inv, dg1.z);
      dg1.w = fmaf(dh1.w * x1.w, inv, dg1.w);
    }
  }
  __syncthreads();

  float* smem_dg = reinterpret_cast<float*>(smem_ep_bwd);
  *reinterpret_cast<float4*>(&smem_dg[wid * 256 + lane * 4]) = dg0;
  *reinterpret_cast<float4*>(&smem_dg[wid * 256 + (32 + lane) * 4]) = dg1;
  __syncthreads();
  float sum = 0.0f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    sum += smem_dg[w * 256 + tid];
  }
  atomicAdd(dgamma_out + tid, sum);
}
