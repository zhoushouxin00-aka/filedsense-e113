// Generalized Multi-Scale SM120 TMA Fused Attention GEMM kernels (any D_e % 128 == 0: 128, 384, 512, 768, 1024...).
// Existing D_e == 256 fast-path kernels in kernels.cu remain 100% untouched!

extern "C" {

// ============================================================================
// G1. Generalized Attn Out NT Fused Split (any D % 128 == 0)
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nt_fused_split_gen_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,
    const float* __restrict__ edge_res,
    float* __restrict__ nd_f32,
    __nv_bfloat16* __restrict__ nd_bf16,
    float* __restrict__ edges_out,
    __nv_bfloat16* __restrict__ a_bf16,
    int NE, int n_nodes, int D)
{
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 4;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int num_k_tiles = D / BK;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = D / BN;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4;
  constexpr uint32_t SB_BYTES = BN * BK * 4;
  constexpr uint32_t TX_BYTES = SA_BYTES + SB_BYTES;

  const uint32_t sA_base = smem_addr(smem_raw);
  const uint32_t sB_base = sA_base + STAGES * SA_BYTES;
  uint64_t* full_mbar  = reinterpret_cast<uint64_t*>(smem_raw + STAGES * TX_BYTES);
  uint64_t* empty_mbar = full_mbar + STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], CONS_THREADS);
    }
    fence_proxy_async_cta();
  }
  __syncthreads();

  if (warp_id == CONS_WARPS) {
    if (lane == 0) {
      uint32_t stage = 0;
      uint32_t empty_phase = 1;
      int global_step = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
        int m_start = bm * BM;
        int n_start = bn * BN;
        for (int it = 0; it < num_k_tiles; ++it) {
          if (global_step >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
          int k_coord = it * BK;
          mbarrier_arrive_expect_tx(&full_mbar[stage], TX_BYTES);
          tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a, &full_mbar[stage], k_coord, m_start);
          tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES, &tmap_b, &full_mbar[stage], k_coord, n_start);
          if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
          ++global_step;
        }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  uint32_t a_off[M_TILES];
  #pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    uint32_t r = warp_m * WM + mi * 16 + a_sub_m;
    a_off[mi] = swizzle_64b_f32(r, a_sub_k) << 2;
  }
  const uint32_t b_sub_n = (lane & 7) + ((lane >> 4) << 3);
  const uint32_t b_sub_k = ((lane >> 3) & 1) << 2;
  uint32_t b_off[N_TILES / 2];
  #pragma unroll
  for (int ni = 0; ni < N_TILES; ni += 2) {
    uint32_t r = warp_n * WN + ni * 8 + b_sub_n;
    b_off[ni >> 1] = swizzle_64b_f32(r, b_sub_k) << 2;
  }

  const int cast_lr = tid >> 1;
  const int cast_half = (tid & 1) << 2;
  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    const bool do_aux = (a_bf16 != nullptr) && (bn < 2);
    const int n_halves = (grid_n == 1) ? 2 : 1;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < num_k_tiles; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const uint32_t curB_addr = sB_base + stage * SB_BYTES;

      if (do_aux) {
        int gr = m_start + cast_lr;
        if (gr < NE) {
          const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
          for (int h = 0; h < n_halves; ++h) {
            int cast_c4 = ((grid_n == 1) ? h : bn) * 8 + cast_half;
            float4 v = *reinterpret_cast<const float4*>(curA_f + swizzle_64b_f32(cast_lr, cast_c4));
            uint2 packed = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
            *reinterpret_cast<uint2*>(a_bf16 + (int64_t)gr * D + it * BK + cast_c4) = packed;
          }
        }
      }

      #pragma unroll
      for (int kk_step = 0; kk_step < 2; ++kk_step) {
        uint32_t k_xor = kk_step * 32u;
        uint32_t a_reg[M_TILES][4];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                      curA_addr + (a_off[mi] ^ k_xor));
          a_reg[mi][0] = f32_bits_to_tf32(a_reg[mi][0]);
          a_reg[mi][1] = f32_bits_to_tf32(a_reg[mi][1]);
          a_reg[mi][2] = f32_bits_to_tf32(a_reg[mi][2]);
          a_reg[mi][3] = f32_bits_to_tf32(a_reg[mi][3]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ni += 2) {
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, curB_addr + (b_off[ni >> 1] ^ k_xor));
          b0 = f32_bits_to_tf32(b0); b1 = f32_bits_to_tf32(b1);
          b2 = f32_bits_to_tf32(b2); b3 = f32_bits_to_tf32(b3);
          #pragma unroll
          for (int mi = 0; mi < M_TILES; ++mi) {
            mma_tf32_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
            mma_tf32_m16n8k8(acc[mi][ni+1][0], acc[mi][ni+1][1], acc[mi][ni+1][2], acc[mi][ni+1][3],
                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b2, b3);
          }
        }
      }
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[1][1][0], acc[2][2][0], acc[3][3][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    float* sEpi = reinterpret_cast<float*>(empty_mbar + STAGES);
    constexpr int EPI_STRIDE = 132;
    const int epi_r0 = tid >> 5;
    const int epi_c4 = (tid & 31) * 4;
    const float4 b4 = bias ? *reinterpret_cast<const float4*>(bias + n_start + epi_c4) : make_float4(0.f, 0.f, 0.f, 0.f);

    #pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if (warp_m == half_m) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          int lr0 = mi * 16 + group_id;
          int lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < N_TILES; ++ni) {
            int lc0 = warp_n * WN + ni * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(sEpi + lr0 * EPI_STRIDE + lc0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(sEpi + lr1 * EPI_STRIDE + lc0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int lr = step * 8 + epi_r0;
        int gr = m_start + half_m * 64 + lr;
        if (gr < NE) {
          float4 v = *reinterpret_cast<const float4*>(sEpi + lr * EPI_STRIDE + epi_c4);
          v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
          int gc = n_start + epi_c4;
          if (gr < n_nodes) {
            if (nd_f32) *reinterpret_cast<float4*>(nd_f32 + (int64_t)gr * D + gc) = v;
            if (nd_bf16) {
              uint2 p = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
              *reinterpret_cast<uint2*>(nd_bf16 + (int64_t)gr * D + gc) = p;
            }
          } else if (edges_out) {
            int er = gr - n_nodes;
            if (edge_res) {
              float4 rv = *reinterpret_cast<const float4*>(edge_res + (int64_t)er * D + gc);
              v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
            *reinterpret_cast<float4*>(edges_out + (int64_t)er * D + gc) = v;
          }
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
    }
  }
}

// ============================================================================
// G2. Generalized Attn Out NN Virtual-Join (any D % 128 == 0)
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nn_fused_join_gen_kernel(
    const __grid_constant__ CUtensorMap tmap_a_nodes,
    const __grid_constant__ CUtensorMap tmap_a_edges,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ a_nodes_ptr,
    const float* __restrict__ a_edges_ptr,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ a_bf16,
    float* __restrict__ db_out_partials,
    int n_nodes, int n_edges, int D)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int NE = n_nodes + n_edges;
  if (NE <= 0) return;
  const int num_k_tiles = D / BK;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = D / BN;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4;
  constexpr uint32_t SB_BYTES = BK * BN * 4;
  constexpr uint32_t TX_BOTH  = SA_BYTES + SB_BYTES;

  const uint32_t sA_base = smem_addr(smem_raw);
  uint64_t* full_mbar  = reinterpret_cast<uint64_t*>(smem_raw + STAGES * TX_BOTH);
  uint64_t* empty_mbar = full_mbar + STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], CONS_THREADS);
    }
    fence_proxy_async_cta();
  }
  __syncthreads();

  auto classify_tile = [&](int m_start) -> int {
    if (m_start + BM <= n_nodes) return (a_nodes_ptr != nullptr) ? 1 : 0;
    if (m_start >= n_nodes)      return (a_edges_ptr != nullptr) ? 2 : 0;
    return 0;
  };

  if (warp_id == CONS_WARPS) {
    if (lane == 0) {
      uint32_t stage = 0;
      uint32_t empty_phase = 1;
      int global_step = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
        int m_start = bm * BM;
        int n_start = bn * BN;
        int mode = classify_tile(m_start);
        for (int it = 0; it < num_k_tiles; ++it) {
          if (global_step >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
          int k_coord = it * BK;
          uint32_t tx = (mode != 0) ? TX_BOTH : SB_BYTES;
          mbarrier_arrive_expect_tx(&full_mbar[stage], tx);
          if (mode == 1) {
            tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a_nodes, &full_mbar[stage], k_coord, m_start);
          } else if (mode == 2) {
            tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a_edges, &full_mbar[stage], k_coord, m_start - n_nodes);
          }
          #pragma unroll
          for (int c = 0; c < BN / 32; ++c) {
            tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES + c * 4096,
                        &tmap_b, &full_mbar[stage], n_start + c * 32, k_coord);
          }
          if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
          ++global_step;
        }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  const uint32_t a_row_base = warp_m * WM + a_sub_m;

  const int aux_r_base = tid >> 2;
  const int aux_c4_sub = (tid & 3) << 2;
  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    int mode = classify_tile(m_start);
    const bool do_aux = (a_bf16 != nullptr || db_out_partials != nullptr) && (bn < 2);
    const int n_halves = (grid_n == 1) ? 2 : 1;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < num_k_tiles; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      float* curA_f = reinterpret_cast<float*>(smem_raw + stage * SA_BYTES);
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;

      if (mode == 0) {
        int k_coord = it * BK;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
          int v_idx = tid + i * 256;
          int lr = v_idx >> 3;
          int c4 = (v_idx & 7) << 2;
          int gr = m_start + lr;
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          if (gr < n_nodes) {
            if (a_nodes_ptr) v = *reinterpret_cast<const float4*>(a_nodes_ptr + (int64_t)gr * D + k_coord + c4);
          } else if (gr < NE) {
            if (a_edges_ptr) v = *reinterpret_cast<const float4*>(a_edges_ptr + (int64_t)(gr - n_nodes) * D + k_coord + c4);
          }
          *reinterpret_cast<float4*>(curA_f + swizzle_128b_f32(lr, c4)) = v;
        }
        asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
      }

      if (do_aux) {
        for (int h = 0; h < n_halves; ++h) {
          int aux_c4 = ((grid_n == 1) ? h : bn) * 16 + aux_c4_sub;
          int k_base = it * 32 + aux_c4;
          float4 csum = make_float4(0.f, 0.f, 0.f, 0.f);
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            int lr = p * 64 + aux_r_base;
            int gr = m_start + lr;
            if (gr < NE) {
              float4 v = *reinterpret_cast<const float4*>(curA_f + swizzle_128b_f32(lr, aux_c4));
              if (a_bf16 != nullptr) {
                uint2 packed = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
                *reinterpret_cast<uint2*>(a_bf16 + (int64_t)gr * D + k_base) = packed;
              }
              if (db_out_partials != nullptr) {
                csum.x += v.x; csum.y += v.y; csum.z += v.z; csum.w += v.w;
              }
            }
          }
          if (db_out_partials != nullptr) {
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
              csum.x += __shfl_down_sync(0xffffffffu, csum.x, off);
              csum.y += __shfl_down_sync(0xffffffffu, csum.y, off);
              csum.z += __shfl_down_sync(0xffffffffu, csum.z, off);
              csum.w += __shfl_down_sync(0xffffffffu, csum.w, off);
            }
            if (lane < 4) {
              *reinterpret_cast<float4*>(db_out_partials + ((int64_t)bm * CONS_WARPS + warp_id) * D + k_base) = csum;
            }
          }
        }
      }

      #pragma unroll
      for (int kk_step = 0; kk_step < 4; ++kk_step) {
        uint32_t kk = kk_step * 8u;
        uint32_t b_reg[N_TILES][2];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
          uint32_t n_local = warp_n * WN + ni * 8;
          uint32_t chunk = n_local >> 5;
          uint32_t n_in = (n_local & 31) + group_id;
          const float* cB = curB_ptr + chunk * 1024;
          b_reg[ni][0] = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp, n_in)]));
          b_reg[ni][1] = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp + 4, n_in)]));
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, curA_addr + (swizzle_128b_f32(a_row_base + mi * 16, a_sub_k + kk) << 2));
          a0 = f32_bits_to_tf32(a0); a1 = f32_bits_to_tf32(a1);
          a2 = f32_bits_to_tf32(a2); a3 = f32_bits_to_tf32(a3);
          #pragma unroll
          for (int ni = 0; ni < N_TILES; ++ni) {
            mma_tf32_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1]);
          }
        }
      }
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[1][1][0], acc[2][2][0], acc[3][3][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * D + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * D + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// G3. Generalized QKV Bwd NN Fused (any K % 32 == 0, N % 128 == 0)
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_qkv_bwd_nn_fused_gen_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ dqkv_bf16,
    float* __restrict__ db_qkv_partials,
    int NE, int K, int N)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int num_k_tiles = K / BK;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = N / BN;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4;
  constexpr uint32_t SB_BYTES = BK * BN * 4;
  constexpr uint32_t TX_BYTES = SA_BYTES + SB_BYTES;

  const uint32_t sA_base = smem_addr(smem_raw);
  uint64_t* full_mbar  = reinterpret_cast<uint64_t*>(smem_raw + STAGES * TX_BYTES);
  uint64_t* empty_mbar = full_mbar + STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], CONS_THREADS);
    }
    fence_proxy_async_cta();
  }
  __syncthreads();

  if (warp_id == CONS_WARPS) {
    if (lane == 0) {
      uint32_t stage = 0;
      uint32_t empty_phase = 1;
      int global_step = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
        int m_start = bm * BM;
        int n_start = bn * BN;
        for (int it = 0; it < num_k_tiles; ++it) {
          if (global_step >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
          int k_coord = it * BK;
          mbarrier_arrive_expect_tx(&full_mbar[stage], TX_BYTES);
          tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a, &full_mbar[stage], k_coord, m_start);
          #pragma unroll
          for (int c = 0; c < BN / 32; ++c) {
            tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES + c * 4096,
                        &tmap_b, &full_mbar[stage], n_start + c * 32, k_coord);
          }
          if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
          ++global_step;
        }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  uint32_t a_off[M_TILES];
  #pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    uint32_t r = warp_m * WM + mi * 16 + a_sub_m;
    a_off[mi] = swizzle_128b_f32(r, a_sub_k) << 2;
  }

  const int aux_r_base = tid >> 2;
  const int aux_c4_sub = (tid & 3) << 2;
  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    const bool do_aux = (dqkv_bf16 != nullptr || db_qkv_partials != nullptr) && (bn < 2);
    const int n_halves = (grid_n == 1) ? 2 : 1;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < num_k_tiles; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);

      if (do_aux) {
        const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
        for (int h = 0; h < n_halves; ++h) {
          int aux_c4 = ((grid_n == 1) ? h : bn) * 16 + aux_c4_sub;
          int k_base = it * 32 + aux_c4;
          float4 csum = make_float4(0.f, 0.f, 0.f, 0.f);
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            int lr = p * 64 + aux_r_base;
            int gr = m_start + lr;
            if (gr < NE) {
              float4 v = *reinterpret_cast<const float4*>(curA_f + swizzle_128b_f32(lr, aux_c4));
              if (dqkv_bf16 != nullptr) {
                uint2 packed = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
                *reinterpret_cast<uint2*>(dqkv_bf16 + (int64_t)gr * K + k_base) = packed;
              }
              if (db_qkv_partials != nullptr) {
                csum.x += v.x; csum.y += v.y; csum.z += v.z; csum.w += v.w;
              }
            }
          }
          if (db_qkv_partials != nullptr) {
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
              csum.x += __shfl_down_sync(0xffffffffu, csum.x, off);
              csum.y += __shfl_down_sync(0xffffffffu, csum.y, off);
              csum.z += __shfl_down_sync(0xffffffffu, csum.z, off);
              csum.w += __shfl_down_sync(0xffffffffu, csum.w, off);
            }
            if (lane < 4) {
              *reinterpret_cast<float4*>(db_qkv_partials + ((int64_t)bm * CONS_WARPS + warp_id) * K + k_base) = csum;
            }
          }
        }
      }

      #pragma unroll
      for (int kk_step = 0; kk_step < 4; ++kk_step) {
        uint32_t k_xor = kk_step * 32u;
        uint32_t kk = kk_step * 8u;
        uint32_t a_reg[M_TILES][4];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                      curA_addr + (a_off[mi] ^ k_xor));
          a_reg[mi][0] = f32_bits_to_tf32(a_reg[mi][0]);
          a_reg[mi][1] = f32_bits_to_tf32(a_reg[mi][1]);
          a_reg[mi][2] = f32_bits_to_tf32(a_reg[mi][2]);
          a_reg[mi][3] = f32_bits_to_tf32(a_reg[mi][3]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
          uint32_t n_local = warp_n * WN + ni * 8;
          uint32_t chunk = n_local >> 5;
          uint32_t n_in = (n_local & 31) + group_id;
          const float* cB = curB_ptr + chunk * 1024;
          uint32_t b0 = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp, n_in)]));
          uint32_t b1 = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp + 4, n_in)]));
          #pragma unroll
          for (int mi = 0; mi < M_TILES; ++mi) {
            mma_tf32_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
          }
        }
      }
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[1][1][0], acc[2][2][0], acc[3][3][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// G4. Generalized Attn Out NT Fused Split + MXFP8 Producer (any D % 128 == 0)
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nt_fused_split_mxfp8_gen_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,
    const float* __restrict__ edge_res,
    float* __restrict__ nd_f32,
    __nv_bfloat16* __restrict__ nd_bf16,
    float* __restrict__ edges_out,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,
    int NE, int n_nodes, int D)
{
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 4;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int num_k_tiles = D / BK;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = D / BN;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4;
  constexpr uint32_t SB_BYTES = BN * BK * 4;
  constexpr uint32_t TX_BYTES = SA_BYTES + SB_BYTES;

  const uint32_t sA_base = smem_addr(smem_raw);
  const uint32_t sB_base = sA_base + STAGES * SA_BYTES;
  uint64_t* full_mbar  = reinterpret_cast<uint64_t*>(smem_raw + STAGES * TX_BYTES);
  uint64_t* empty_mbar = full_mbar + STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], CONS_THREADS);
    }
    fence_proxy_async_cta();
  }
  __syncthreads();

  if (warp_id == CONS_WARPS) {
    if (lane == 0) {
      uint32_t stage = 0;
      uint32_t empty_phase = 1;
      int global_step = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
        int m_start = bm * BM;
        int n_start = bn * BN;
        for (int it = 0; it < num_k_tiles; ++it) {
          if (global_step >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
          int k_coord = it * BK;
          mbarrier_arrive_expect_tx(&full_mbar[stage], TX_BYTES);
          tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a, &full_mbar[stage], k_coord, m_start);
          tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES, &tmap_b, &full_mbar[stage], k_coord, n_start);
          if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
          ++global_step;
        }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  uint32_t a_off[M_TILES];
  #pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    uint32_t r = warp_m * WM + mi * 16 + a_sub_m;
    a_off[mi] = swizzle_64b_f32(r, a_sub_k) << 2;
  }
  const uint32_t b_sub_n = (lane & 7) + ((lane >> 4) << 3);
  const uint32_t b_sub_k = ((lane >> 3) & 1) << 2;
  uint32_t b_off[N_TILES / 2];
  #pragma unroll
  for (int ni = 0; ni < N_TILES; ni += 2) {
    uint32_t r = warp_n * WN + ni * 8 + b_sub_n;
    b_off[ni >> 1] = swizzle_64b_f32(r, b_sub_k) << 2;
  }

  const int k64_total = (NE + 63) >> 6;
  const int mx_blk_idx = tid >> 3;
  const int mx_blk32   = mx_blk_idx >> 3;
  const int mx_col8    = mx_blk_idx & 7;
  const int mx_sub     = tid & 7;
  const int mx_r0      = mx_blk32 * 32 + mx_sub * 4;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    const bool do_aux = (a_fp8 != nullptr) && (bn < 2);
    const int n_halves = (grid_n == 1) ? 2 : 1;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < num_k_tiles; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const uint32_t curB_addr = sB_base + stage * SB_BYTES;

      if (do_aux) {
        const int k64 = bm * 2 + (mx_blk32 >> 1);
        if (k64 < k64_total) {
          const int k_half = mx_blk32 & 1;
          const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
          const int gr0 = m_start + mx_r0;
          for (int h = 0; h < n_halves; ++h) {
            const int mx_col = ((grid_n == 1) ? h : bn) * 8 + mx_col8;
            const int gd = it * BK + mx_col;
            float v0 = (gr0 + 0 < NE) ? curA_f[swizzle_64b_f32(mx_r0 + 0, mx_col)] : 0.0f;
            float v1 = (gr0 + 1 < NE) ? curA_f[swizzle_64b_f32(mx_r0 + 1, mx_col)] : 0.0f;
            float v2 = (gr0 + 2 < NE) ? curA_f[swizzle_64b_f32(mx_r0 + 2, mx_col)] : 0.0f;
            float v3 = (gr0 + 3 < NE) ? curA_f[swizzle_64b_f32(mx_r0 + 3, mx_col)] : 0.0f;
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint32_t u = f32_amax_to_ue8m0(amax);
            float inv_s = __uint_as_float((254u - u) << 23);
            uint32_t q4 = f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s);
            const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(gd);
            *reinterpret_cast<uint32_t*>(a_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32 + mx_sub * 4)) = q4;
            if (mx_sub == 0) {
              a_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(gd)] = static_cast<uint8_t>(u);
            }
          }
        }
      }

      #pragma unroll
      for (int kk_step = 0; kk_step < 2; ++kk_step) {
        uint32_t k_xor = kk_step * 32u;
        uint32_t a_reg[M_TILES][4];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                      curA_addr + (a_off[mi] ^ k_xor));
          a_reg[mi][0] = f32_bits_to_tf32(a_reg[mi][0]);
          a_reg[mi][1] = f32_bits_to_tf32(a_reg[mi][1]);
          a_reg[mi][2] = f32_bits_to_tf32(a_reg[mi][2]);
          a_reg[mi][3] = f32_bits_to_tf32(a_reg[mi][3]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ni += 2) {
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, curB_addr + (b_off[ni >> 1] ^ k_xor));
          b0 = f32_bits_to_tf32(b0); b1 = f32_bits_to_tf32(b1);
          b2 = f32_bits_to_tf32(b2); b3 = f32_bits_to_tf32(b3);
          #pragma unroll
          for (int mi = 0; mi < M_TILES; ++mi) {
            mma_tf32_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
            mma_tf32_m16n8k8(acc[mi][ni+1][0], acc[mi][ni+1][1], acc[mi][ni+1][2], acc[mi][ni+1][3],
                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b2, b3);
          }
        }
      }
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[1][1][0], acc[2][2][0], acc[3][3][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    float* sEpi = reinterpret_cast<float*>(empty_mbar + STAGES);
    constexpr int EPI_STRIDE = 132;
    const int epi_r0 = tid >> 5;
    const int epi_c4 = (tid & 31) * 4;
    const float4 b4 = bias ? *reinterpret_cast<const float4*>(bias + n_start + epi_c4) : make_float4(0.f, 0.f, 0.f, 0.f);

    #pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if (warp_m == half_m) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          int lr0 = mi * 16 + group_id;
          int lr1 = lr0 + 8;
          #pragma unroll
          for (int ni = 0; ni < N_TILES; ++ni) {
            int lc0 = warp_n * WN + ni * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(sEpi + lr0 * EPI_STRIDE + lc0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(sEpi + lr1 * EPI_STRIDE + lc0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          }
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int lr = step * 8 + epi_r0;
        int gr = m_start + half_m * 64 + lr;
        if (gr < NE) {
          float4 v = *reinterpret_cast<const float4*>(sEpi + lr * EPI_STRIDE + epi_c4);
          v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
          int gc = n_start + epi_c4;
          if (gr < n_nodes) {
            if (nd_f32) *reinterpret_cast<float4*>(nd_f32 + (int64_t)gr * D + gc) = v;
            if (nd_bf16) {
              uint2 p = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
              *reinterpret_cast<uint2*>(nd_bf16 + (int64_t)gr * D + gc) = p;
            }
          } else if (edges_out) {
            int er = gr - n_nodes;
            if (edge_res) {
              float4 rv = *reinterpret_cast<const float4*>(edge_res + (int64_t)er * D + gc);
              v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
            *reinterpret_cast<float4*>(edges_out + (int64_t)er * D + gc) = v;
          }
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
    }
  }
}

// ============================================================================
// G5. Generalized Attn Out NN Virtual-Join + MXFP8 Producer (any D % 128 == 0)
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nn_fused_join_mxfp8_gen_kernel(
    const __grid_constant__ CUtensorMap tmap_a_nodes,
    const __grid_constant__ CUtensorMap tmap_a_edges,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ a_nodes_ptr,
    const float* __restrict__ a_edges_ptr,
    float* __restrict__ out,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,
    float* __restrict__ db_out_partials,
    int n_nodes, int n_edges, int D)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int NE = n_nodes + n_edges;
  if (NE <= 0) return;
  const int num_k_tiles = D / BK;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = D / BN;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4;
  constexpr uint32_t SB_BYTES = BK * BN * 4;
  constexpr uint32_t TX_BOTH  = SA_BYTES + SB_BYTES;

  const uint32_t sA_base = smem_addr(smem_raw);
  uint64_t* full_mbar  = reinterpret_cast<uint64_t*>(smem_raw + STAGES * TX_BOTH);
  uint64_t* empty_mbar = full_mbar + STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], CONS_THREADS);
    }
    fence_proxy_async_cta();
  }
  __syncthreads();

  auto classify_tile = [&](int m_start) -> int {
    if (m_start + BM <= n_nodes) return (a_nodes_ptr != nullptr) ? 1 : 0;
    if (m_start >= n_nodes)      return (a_edges_ptr != nullptr) ? 2 : 0;
    return 0;
  };

  if (warp_id == CONS_WARPS) {
    if (lane == 0) {
      uint32_t stage = 0;
      uint32_t empty_phase = 1;
      int global_step = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
        int m_start = bm * BM;
        int n_start = bn * BN;
        int mode = classify_tile(m_start);
        for (int it = 0; it < num_k_tiles; ++it) {
          if (global_step >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
          int k_coord = it * BK;
          uint32_t tx = (mode != 0) ? TX_BOTH : SB_BYTES;
          mbarrier_arrive_expect_tx(&full_mbar[stage], tx);
          if (mode == 1) {
            tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a_nodes, &full_mbar[stage], k_coord, m_start);
          } else if (mode == 2) {
            tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a_edges, &full_mbar[stage], k_coord, m_start - n_nodes);
          }
          #pragma unroll
          for (int c = 0; c < BN / 32; ++c) {
            tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES + c * 4096,
                        &tmap_b, &full_mbar[stage], n_start + c * 32, k_coord);
          }
          if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
          ++global_step;
        }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  const uint32_t a_row_base = warp_m * WM + a_sub_m;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    int mode = classify_tile(m_start);
    const bool do_aux = (a_fp8 != nullptr || db_out_partials != nullptr) && (bn < 2);
    const int n_halves = (grid_n == 1) ? 2 : 1;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < num_k_tiles; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      float* curA_f = reinterpret_cast<float*>(smem_raw + stage * SA_BYTES);
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;

      if (mode == 0) {
        int k_coord = it * BK;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
          int v_idx = tid + i * 256;
          int lr = v_idx >> 3;
          int c4 = (v_idx & 7) << 2;
          int gr = m_start + lr;
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          if (gr < n_nodes) {
            if (a_nodes_ptr) v = *reinterpret_cast<const float4*>(a_nodes_ptr + (int64_t)gr * D + k_coord + c4);
          } else if (gr < NE) {
            if (a_edges_ptr) v = *reinterpret_cast<const float4*>(a_edges_ptr + (int64_t)(gr - n_nodes) * D + k_coord + c4);
          }
          *reinterpret_cast<float4*>(curA_f + swizzle_128b_f32(lr, c4)) = v;
        }
        asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
      }

      if (do_aux) {
        const int k64_total = (NE + 63) >> 6;
        const int mx_blk_idx = tid >> 2;
        const int mx_blk32   = mx_blk_idx >> 4;
        const int mx_col16   = mx_blk_idx & 15;
        const int mx_sub     = tid & 3;
        const int mx_r0      = mx_blk32 * 32 + mx_sub * 8;
        const int gr0 = m_start + mx_r0;
        for (int h = 0; h < n_halves; ++h) {
          const int mx_col = ((grid_n == 1) ? h : bn) * 16 + mx_col16;
          const int gd = it * 32 + mx_col;
          float amax = 0.0f;
          float csum = 0.0f;
          #pragma unroll 1
          for (int i = 0; i < 8; ++i) {
            float x = (gr0 + i < NE) ? curA_f[swizzle_128b_f32(mx_r0 + i, mx_col)] : 0.0f;
            amax = fmaxf(amax, fabsf(x));
            csum += x;
          }
          if (a_fp8 != nullptr) {
            const int k64 = bm * 2 + (mx_blk32 >> 1);
            if (k64 < k64_total) {
              const int k_half = mx_blk32 & 1;
              amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
              amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
              uint32_t u = f32_amax_to_ue8m0(amax);
              float inv_s = __uint_as_float((254u - u) << 23);
              float a0 = (gr0 + 0 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 0, mx_col)] : 0.0f;
              float a1 = (gr0 + 1 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 1, mx_col)] : 0.0f;
              float a2 = (gr0 + 2 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 2, mx_col)] : 0.0f;
              float a3 = (gr0 + 3 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 3, mx_col)] : 0.0f;
              uint32_t qx = f32x4_to_e4m3x4(a0, a1, a2, a3, inv_s);
              a0 = (gr0 + 4 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 4, mx_col)] : 0.0f;
              a1 = (gr0 + 5 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 5, mx_col)] : 0.0f;
              a2 = (gr0 + 6 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 6, mx_col)] : 0.0f;
              a3 = (gr0 + 7 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 7, mx_col)] : 0.0f;
              uint32_t qy = f32x4_to_e4m3x4(a0, a1, a2, a3, inv_s);
              const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(gd);
              *reinterpret_cast<uint2*>(a_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32 + mx_sub * 8)) = make_uint2(qx, qy);
              if (mx_sub == 0) {
                a_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(gd)] = static_cast<uint8_t>(u);
              }
            }
          }
          if (db_out_partials != nullptr) {
            csum += __shfl_down_sync(0xffffffffu, csum, 2);
            csum += __shfl_down_sync(0xffffffffu, csum, 1);
            if (mx_sub == 0) {
              db_out_partials[static_cast<size_t>(bm * 4 + mx_blk32) * static_cast<size_t>(D) + static_cast<size_t>(gd)] = csum;
            }
          }
        }
      }

      #pragma unroll
      for (int kk_step = 0; kk_step < 4; ++kk_step) {
        uint32_t kk = kk_step * 8u;
        uint32_t b_reg[N_TILES][2];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
          uint32_t n_local = warp_n * WN + ni * 8;
          uint32_t chunk = n_local >> 5;
          uint32_t n_in = (n_local & 31) + group_id;
          const float* cB = curB_ptr + chunk * 1024;
          b_reg[ni][0] = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp, n_in)]));
          b_reg[ni][1] = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp + 4, n_in)]));
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, curA_addr + (swizzle_128b_f32(a_row_base + mi * 16, a_sub_k + kk) << 2));
          a0 = f32_bits_to_tf32(a0); a1 = f32_bits_to_tf32(a1);
          a2 = f32_bits_to_tf32(a2); a3 = f32_bits_to_tf32(a3);
          #pragma unroll
          for (int ni = 0; ni < N_TILES; ++ni) {
            mma_tf32_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1]);
          }
        }
      }
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[1][1][0], acc[2][2][0], acc[3][3][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * D + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * D + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// G6. Generalized QKV Bwd NN Fused + MXFP8 Producer (any K % 32 == 0, N % 128 == 0)
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_qkv_bwd_nn_fused_mxfp8_gen_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ out,
    uint8_t* __restrict__ dqkv_fp8,
    uint8_t* __restrict__ dqkv_sf,
    float* __restrict__ db_qkv_partials,
    int NE, int K, int N)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int num_k_tiles = K / BK;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = N / BN;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4;
  constexpr uint32_t SB_BYTES = BK * BN * 4;
  constexpr uint32_t TX_BYTES = SA_BYTES + SB_BYTES;

  const uint32_t sA_base = smem_addr(smem_raw);
  uint64_t* full_mbar  = reinterpret_cast<uint64_t*>(smem_raw + STAGES * TX_BYTES);
  uint64_t* empty_mbar = full_mbar + STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&full_mbar[s], 1);
      mbarrier_init(&empty_mbar[s], CONS_THREADS);
    }
    fence_proxy_async_cta();
  }
  __syncthreads();

  if (warp_id == CONS_WARPS) {
    if (lane == 0) {
      uint32_t stage = 0;
      uint32_t empty_phase = 1;
      int global_step = 0;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bm, bn;
        decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
        int m_start = bm * BM;
        int n_start = bn * BN;
        for (int it = 0; it < num_k_tiles; ++it) {
          if (global_step >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
          int k_coord = it * BK;
          mbarrier_arrive_expect_tx(&full_mbar[stage], TX_BYTES);
          tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a, &full_mbar[stage], k_coord, m_start);
          #pragma unroll
          for (int c = 0; c < BN / 32; ++c) {
            tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES + c * 4096,
                        &tmap_b, &full_mbar[stage], n_start + c * 32, k_coord);
          }
          if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
          ++global_step;
        }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  const uint32_t a_row_base = warp_m * WM + a_sub_m;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    const bool do_aux = (dqkv_fp8 != nullptr || db_qkv_partials != nullptr) && (bn < 2);
    const int n_halves = (grid_n == 1) ? 2 : 1;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < num_k_tiles; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);

      if (do_aux) {
        const int k64_total = (NE + 63) >> 6;
        const int mx_blk_idx = tid >> 2;
        const int mx_blk32   = mx_blk_idx >> 4;
        const int mx_col16   = mx_blk_idx & 15;
        const int mx_sub     = tid & 3;
        const int mx_r0      = mx_blk32 * 32 + mx_sub * 8;
        const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
        const int gr0 = m_start + mx_r0;
        for (int h = 0; h < n_halves; ++h) {
          const int mx_col = ((grid_n == 1) ? h : bn) * 16 + mx_col16;
          const int gd = it * 32 + mx_col;
          float amax = 0.0f;
          float csum = 0.0f;
          #pragma unroll 1
          for (int i = 0; i < 8; ++i) {
            float x = (gr0 + i < NE) ? curA_f[swizzle_128b_f32(mx_r0 + i, mx_col)] : 0.0f;
            amax = fmaxf(amax, fabsf(x));
            csum += x;
          }
          if (dqkv_fp8 != nullptr) {
            const int k64 = bm * 2 + (mx_blk32 >> 1);
            if (k64 < k64_total) {
              const int k_half = mx_blk32 & 1;
              amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
              amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
              uint32_t u = f32_amax_to_ue8m0(amax);
              float inv_s = __uint_as_float((254u - u) << 23);
              float a0 = (gr0 + 0 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 0, mx_col)] : 0.0f;
              float a1 = (gr0 + 1 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 1, mx_col)] : 0.0f;
              float a2 = (gr0 + 2 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 2, mx_col)] : 0.0f;
              float a3 = (gr0 + 3 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 3, mx_col)] : 0.0f;
              uint32_t qx = f32x4_to_e4m3x4(a0, a1, a2, a3, inv_s);
              a0 = (gr0 + 4 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 4, mx_col)] : 0.0f;
              a1 = (gr0 + 5 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 5, mx_col)] : 0.0f;
              a2 = (gr0 + 6 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 6, mx_col)] : 0.0f;
              a3 = (gr0 + 7 < NE) ? curA_f[swizzle_128b_f32(mx_r0 + 7, mx_col)] : 0.0f;
              uint32_t qy = f32x4_to_e4m3x4(a0, a1, a2, a3, inv_s);
              const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(K) + static_cast<size_t>(gd);
              *reinterpret_cast<uint2*>(dqkv_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32 + mx_sub * 8)) = make_uint2(qx, qy);
              if (mx_sub == 0) {
                dqkv_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(K) + static_cast<size_t>(gd)] = static_cast<uint8_t>(u);
              }
            }
          }
          if (db_qkv_partials != nullptr) {
            csum += __shfl_down_sync(0xffffffffu, csum, 2);
            csum += __shfl_down_sync(0xffffffffu, csum, 1);
            if (mx_sub == 0) {
              db_qkv_partials[static_cast<size_t>(bm * 4 + mx_blk32) * static_cast<size_t>(K) + static_cast<size_t>(gd)] = csum;
            }
          }
        }
      }

      #pragma unroll 1
      for (int kk_step = 0; kk_step < 4; ++kk_step) {
        uint32_t kk = kk_step * 8u;
        uint32_t b_reg[N_TILES][2];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
          uint32_t n_local = warp_n * WN + ni * 8;
          uint32_t chunk = n_local >> 5;
          uint32_t n_in = (n_local & 31) + group_id;
          const float* cB = curB_ptr + chunk * 1024;
          b_reg[ni][0] = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp, n_in)]));
          b_reg[ni][1] = f32_bits_to_tf32(__float_as_uint(cB[swizzle_128b_f32(kk + tid_in_grp + 4, n_in)]));
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, curA_addr + (swizzle_128b_f32(a_row_base + mi * 16, a_sub_k + kk) << 2));
          a0 = f32_bits_to_tf32(a0); a1 = f32_bits_to_tf32(a1);
          a2 = f32_bits_to_tf32(a2); a3 = f32_bits_to_tf32(a3);
          #pragma unroll
          for (int ni = 0; ni < N_TILES; ++ni) {
            mma_tf32_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1]);
          }
        }
      }
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[1][1][0], acc[2][2][0], acc[3][3][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

}  // extern "C"
