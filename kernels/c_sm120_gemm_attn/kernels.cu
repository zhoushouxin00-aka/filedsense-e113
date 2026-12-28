#include "ptx_common.cuh"

using namespace sm120;

// ============================================================================
// Helper: Warp-Specialized TF32 GEMM Core (NT & NN, BK=32, Split-K >= 1)
// Used by Family 1 (Small-M contract & expand, 120 calls/step)
// ============================================================================
template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N, bool B_NT, bool SPLIT_K>
__device__ __forceinline__ void tf32_smallm_body(
    const CUtensorMap& tmap_a,
    const CUtensorMap& tmap_b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int M, int N, int K,
    int split_k)
{
  constexpr int BK = 32;
  constexpr int CONS_WARPS = WARPS_M * WARPS_N;
  constexpr int CONS_THREADS = CONS_WARPS * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int M_TILES = WM / 16;
  constexpr int N_TILES = WN / 8;

  const int m_start = blockIdx.x * BM;
  const int n_start = blockIdx.y * BN;
  const int sk = SPLIT_K ? blockIdx.z : 0;
  if (m_start >= M || n_start >= N) return;

  const int total_k_tiles = K >> 5;
  int k_tile_begin = 0;
  int num_k_tiles = total_k_tiles;
  if constexpr (SPLIT_K) {
    int base_tiles = total_k_tiles / split_k;
    int rem = total_k_tiles % split_k;
    k_tile_begin = sk * base_tiles + min(sk, rem);
    num_k_tiles = base_tiles + (sk < rem ? 1 : 0);
  }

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
      for (int it = 0; it < num_k_tiles; ++it) {
        if (it >= STAGES) mbarrier_wait_parity(&empty_mbar[stage], empty_phase);
        int k_coord = (k_tile_begin + it) << 5;
        mbarrier_arrive_expect_tx(&full_mbar[stage], TX_BYTES);
        tma_load_2d(smem_raw + stage * SA_BYTES, &tmap_a, &full_mbar[stage], k_coord, m_start);
        if constexpr (B_NT) {
          tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES, &tmap_b, &full_mbar[stage], k_coord, n_start);
        } else {
          #pragma unroll
          for (int c = 0; c < BN / 32; ++c) {
            tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES + c * 4096,
                        &tmap_b, &full_mbar[stage], n_start + c * 32, k_coord);
          }
        }
        if (++stage == STAGES) { stage = 0; empty_phase ^= 1u; }
      }
    }
    return;
  }

  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  float acc[M_TILES][N_TILES][4];
  #pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi)
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const uint32_t a_sub_m = lane & 15;
  const uint32_t a_sub_k = (lane >> 4) << 2;
  uint32_t a_off[M_TILES];
  #pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    uint32_t r = warp_m * WM + mi * 16 + a_sub_m;
    a_off[mi] = swizzle_128b_f32(r, a_sub_k) << 2;
  }

  uint32_t b_off[N_TILES / 2];
  if constexpr (B_NT) {
    const uint32_t b_sub_n = (lane & 7) + ((lane >> 4) << 3);
    const uint32_t b_sub_k = ((lane >> 3) & 1) << 2;
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ni += 2) {
      uint32_t r = warp_n * WN + ni * 8 + b_sub_n;
      b_off[ni >> 1] = swizzle_128b_f32(r, b_sub_k) << 2;
    }
  }

  uint32_t phase = 0;
  uint32_t stage = 0;
  for (int it = 0; it < num_k_tiles; ++it) {
    mbarrier_wait_parity(&full_mbar[stage], phase);
    const uint32_t curA_addr = sA_base + stage * SA_BYTES;
    const uint32_t curB_addr = sB_base + stage * SB_BYTES;
    const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);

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
      if constexpr (B_NT) {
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
      } else {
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
    }
    mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
    if (++stage == STAGES) { stage = 0; phase ^= 1u; }
  }

  if constexpr (SPLIT_K) {
    // Write deterministic partial slice [sk, M, N] into L2-hot workspace!
    float* ws_slice = out + (int64_t)sk * M * N;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < M) *reinterpret_cast<float2*>(ws_slice + (int64_t)r0 * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < M) *reinterpret_cast<float2*>(ws_slice + (int64_t)r1 * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  } else {
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        float2 bv = bias ? *reinterpret_cast<const float2*>(bias + c0) : make_float2(0.0f, 0.0f);
        if (r0 < M) {
          float2 v = make_float2(acc[mi][ni][0] + bv.x, acc[mi][ni][1] + bv.y);
          if (residual) {
            float2 rv = *reinterpret_cast<const float2*>(residual + (int64_t)r0 * N + c0);
            v.x += rv.x; v.y += rv.y;
          }
          *reinterpret_cast<float2*>(out + (int64_t)r0 * N + c0) = v;
        }
        if (r1 < M) {
          float2 v = make_float2(acc[mi][ni][2] + bv.x, acc[mi][ni][3] + bv.y);
          if (residual) {
            float2 rv = *reinterpret_cast<const float2*>(residual + (int64_t)r1 * N + c0);
            v.x += rv.x; v.y += rv.y;
          }
          *reinterpret_cast<float2*>(out + (int64_t)r1 * N + c0) = v;
        }
      }
    }
  }
}

extern "C" {

// Family 1A: Small-M Expand / sk=1 NT (BM=64, BN=128, BK=32, S3, 2x2+1 warps = 160 threads)
__global__ void __launch_bounds__(160)
sm120_smallm_tf32_nt_sk1_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int M, int N, int K)
{
  tf32_smallm_body<64, 128, 2, 2, 2, true, false>(tmap_a, tmap_b, bias, residual, out, M, N, K, 1);
}

// Family 1B: Small-M Contract B1 / sk=1 NN (BM=64, BN=128, BK=32, S3, 2x2+1 warps = 160 threads)
__global__ void __launch_bounds__(160)
sm120_smallm_tf32_nn_sk1_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int M, int N, int K)
{
  tf32_smallm_body<64, 128, 2, 2, 2, false, false>(tmap_a, tmap_b, bias, residual, out, M, N, K, 1);
}

// Family 1C: Small-M Contract NT Split-K (BM=128, BN=64, BK=32, S3, 4x2+1 warps = 288 threads)
__global__ void __launch_bounds__(288)
sm120_smallm_tf32_nt_splitk_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ workspace,
    int M, int N, int K, int split_k)
{
  tf32_smallm_body<128, 64, 3, 4, 2, true, true>(tmap_a, tmap_b, nullptr, nullptr, workspace, M, N, K, split_k);
}

// Family 1D: Small-M Expand B1 NN Split-K (BM=128, BN=64, BK=32, S3, 4x2+1 warps = 288 threads)
__global__ void __launch_bounds__(288)
sm120_smallm_tf32_nn_splitk_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ workspace,
    int M, int N, int K, int split_k)
{
  tf32_smallm_body<128, 64, 3, 4, 2, false, true>(tmap_a, tmap_b, nullptr, nullptr, workspace, M, N, K, split_k);
}

// Family 1E: Ultra-fast L2-resident deterministic Split-K reduction + bias + residual
__global__ void __launch_bounds__(256)
sm120_splitk_reduce_f32_kernel(
    const float* __restrict__ workspace, // [split_k, M, N]
    const float* __restrict__ bias,      // [N] or nullptr
    const float* __restrict__ residual,  // [M, N] or nullptr
    float* __restrict__ out,             // [M, N]
    int M, int N, int split_k)
{
  const int64_t total_vec4 = ((int64_t)M * N) >> 2;
  const int64_t slice_vec4 = total_vec4;
  const int vec4_per_row = N >> 2;
  const float4* ws4 = reinterpret_cast<const float4*>(workspace);
  const float4* bias4 = reinterpret_cast<const float4*>(bias);
  const float4* res4 = reinterpret_cast<const float4*>(residual);
  float4* out4 = reinterpret_cast<float4*>(out);

  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_vec4;
       idx += (int64_t)gridDim.x * blockDim.x) {
    float4 sum = ws4[idx];
    for (int s = 1; s < split_k; ++s) {
      float4 v = ws4[s * slice_vec4 + idx];
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    if (bias4) {
      float4 bv = bias4[idx % vec4_per_row];
      sum.x += bv.x; sum.y += bv.y; sum.z += bv.z; sum.w += bv.w;
    }
    if (res4) {
      float4 rv = res4[idx];
      sum.x += rv.x; sum.y += rv.y; sum.z += rv.z; sum.w += rv.w;
    }
    out4[idx] = sum;
  }
}

// ============================================================================
// Family 2A: PERSISTENT Warp-Specialized Fused Attn Out NT ([NE, 256] @ [256, 256])
//   BM=128, BN=128, BK=16, STAGES=4, 2x4+1 warps (288 threads), 0 spills!
//   - 50/50 load-balanced on-the-fly cast A -> a_bf16 (bn=0 cols 0..7, bn=1 cols 8..15)
//   - Fused bias + split at n_nodes + nd_bf16 cast + edge_res addition!
//   - ZERO raw_out HBM materialization!
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nt_fused_split_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,       // [256] or nullptr
    const float* __restrict__ edge_res,   // [E, 256] or nullptr
    float* __restrict__ nd_f32,           // [N, 256] or nullptr
    __nv_bfloat16* __restrict__ nd_bf16,  // [N, 256] or nullptr
    float* __restrict__ edges_out,        // [E, 256] or nullptr
    __nv_bfloat16* __restrict__ a_bf16,   // [NE, 256] or nullptr
    int NE, int n_nodes)
{
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 4;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;
  constexpr int NUM_K_TILES = 256 / BK; // 16

  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = 2; // 256 / 128
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4; // 8 KB
  constexpr uint32_t SB_BYTES = BN * BK * 4; // 8 KB
  constexpr uint32_t TX_BYTES = SA_BYTES + SB_BYTES; // 16 KB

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
        for (int it = 0; it < NUM_K_TILES; ++it) {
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

  // 50/50 split on A->BF16 cast: 256 threads cast 128 rows * 8 floats = 1024 floats = 256 float4s (1 float4/thread!)
  const int cast_lr = tid >> 1;      // 0..127
  const int cast_half = (tid & 1) << 2; // 0 or 4

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    int cast_c4 = bn * 8 + cast_half; // bn=0 -> {0,4}, bn=1 -> {8,12}

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < NUM_K_TILES; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const uint32_t curB_addr = sB_base + stage * SB_BYTES;

      if (a_bf16 != nullptr) {
        int gr = m_start + cast_lr;
        if (gr < NE) {
          const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
          float4 v = *reinterpret_cast<const float4*>(curA_f + swizzle_64b_f32(cast_lr, cast_c4));
          uint2 packed = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
          *reinterpret_cast<uint2*>(a_bf16 + (int64_t)gr * 256 + it * BK + cast_c4) = packed;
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
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    // Coalesced float4 SMEM-staged Fused Bias + Split-Node/Edge Residual + nd_bf16 Cast Epilogue!
    // Uses 33KB sEpi buffer (64 rows x 132 floats) AFTER mbar -> 100% concurrent with next-tile TMA!
    float* sEpi = reinterpret_cast<float*>(empty_mbar + STAGES);
    constexpr int EPI_STRIDE = 132; // +4 float padding avoids bank conflicts
    // 256 threads = 32 vec4/row * 8 rows per step -> 8 steps cover 64 rows!
    const int epi_r0 = tid >> 5;       // 0..7
    const int epi_c4 = (tid & 31) * 4; // 0, 4, ..., 124 (full 512B = 4 cache lines per warp!)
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
            if (nd_f32) *reinterpret_cast<float4*>(nd_f32 + (int64_t)gr * 256 + gc) = v;
            if (nd_bf16) {
              uint2 p = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
              *reinterpret_cast<uint2*>(nd_bf16 + (int64_t)gr * 256 + gc) = p;
            }
          } else if (edges_out) {
            int er = gr - n_nodes;
            if (edge_res) {
              float4 rv = *reinterpret_cast<const float4*>(edge_res + (int64_t)er * 256 + gc);
              v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
            *reinterpret_cast<float4*>(edges_out + (int64_t)er * 256 + gc) = v;
          }
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
    }
  }
}

// ============================================================================
// Family 2B: PERSISTENT Warp-Specialized Fused Attn Out NN Virtual-Join
//   Computes d_context = [A_nodes; A_edges] @ W_out  ([NE, 256] @ [256, 256], NN)
//   + 50/50 load-balanced on-the-fly d_raw_out_bf16 [NE, 256]
//   + optional deterministic db_out_partials [grid_m, 256] (ZERO atomics!)
//   - ZERO d_raw_out_f32 HBM materialization!
//   - Supports A_nodes == nullptr or A_edges == nullptr cleanly!
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nn_fused_join_kernel(
    const __grid_constant__ CUtensorMap tmap_a_nodes,
    const __grid_constant__ CUtensorMap tmap_a_edges,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ a_nodes_ptr, // [n_nodes, 256] or nullptr
    const float* __restrict__ a_edges_ptr, // [n_edges, 256] or nullptr
    float* __restrict__ out,               // [NE, 256]
    __nv_bfloat16* __restrict__ a_bf16,    // [NE, 256] or nullptr
    float* __restrict__ db_out_partials,   // [grid_m, 256] or nullptr
    int n_nodes, int n_edges)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;
  constexpr int NUM_K_TILES = 256 / BK; // 8

  const int NE = n_nodes + n_edges;
  if (NE <= 0) return;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = 2;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4; // 16 KB
  constexpr uint32_t SB_BYTES = BK * BN * 4; // 16 KB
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
    // 1 = pure TMA nodes, 2 = pure TMA edges, 0 = manual load (boundary or nullptr segment)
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
        for (int it = 0; it < NUM_K_TILES; ++it) {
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

  // 50/50 split on A->BF16 + colsum: 4 threads cover 16 floats (4 float4s), 256/4 = 64 rows/pass -> 2 passes for BM=128
  const int aux_r_base = tid >> 2;   // 0..63
  const int aux_c4_sub = (tid & 3) << 2; // 0, 4, 8, 12

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    int mode = classify_tile(m_start);
    int aux_c4 = bn * 16 + aux_c4_sub; // bn=0 -> 0..12, bn=1 -> 16..28

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < NUM_K_TILES; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      float* curA_f = reinterpret_cast<float*>(smem_raw + stage * SA_BYTES);
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;

      if (mode == 0) {
        // Rare boundary tile (at most 1 of 189 tiles!) or nullptr segment: load sA via float4 into SWIZZLE_128B
        // 128 * 32 = 4096 floats = 1024 float4s -> 4 float4s per thread!
        int k_coord = it * BK;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          int v_idx = tid + i * 256;
          int lr = v_idx >> 3;        // 0..127
          int c4 = (v_idx & 7) << 2;  // 0,4,8,12,16,20,24,28
          int gr = m_start + lr;
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          if (gr < n_nodes) {
            if (a_nodes_ptr) v = *reinterpret_cast<const float4*>(a_nodes_ptr + (int64_t)gr * 256 + k_coord + c4);
          } else if (gr < NE) {
            if (a_edges_ptr) v = *reinterpret_cast<const float4*>(a_edges_ptr + (int64_t)(gr - n_nodes) * 256 + k_coord + c4);
          }
          *reinterpret_cast<float4*>(curA_f + swizzle_128b_f32(lr, c4)) = v;
        }
        asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
      }

      if (a_bf16 != nullptr || db_out_partials != nullptr) {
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
              *reinterpret_cast<uint2*>(a_bf16 + (int64_t)gr * 256 + k_base) = packed;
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
            *reinterpret_cast<float4*>(db_out_partials + ((int64_t)bm * CONS_WARPS + warp_id) * 256 + k_base) = csum;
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



      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * 256 + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * 256 + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Family 3A: PERSISTENT Warp-Specialized TF32 NT Attn QKV ([NE, 256]@[256, 768] + bias)
//   110 CTAs, BM=128, BN=128, BK=16, STAGES=4, 0 spills -> 97.5 us (97.1 TF)!
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_qkv_tf32_nt_persistent_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int M, int N, int K)
{
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 4;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int total_tiles = grid_m * grid_n;
  const int num_k_tiles = K / BK;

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

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;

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
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    // Coalesced float4 SMEM-staged epilogue (512B = 4 full 128B cache lines per warp!)
    // Uses 33KB sEpi buffer (64 rows x 132 floats) AFTER mbar -> 100% concurrent with next-tile TMA!
    float* sEpi = reinterpret_cast<float*>(empty_mbar + STAGES);
    constexpr int EPI_STRIDE = 132;
    const int epi_r0 = tid >> 5;       // 0..7
    const int epi_c4 = (tid & 31) * 4; // 0, 4, ..., 124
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
        if (gr < M) {
          float4 v = *reinterpret_cast<const float4*>(sEpi + lr * EPI_STRIDE + epi_c4);
          v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
          *reinterpret_cast<float4*>(out + (int64_t)gr * N + n_start + epi_c4) = v;
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
    }
  }
}

// ============================================================================
// Family 3B: PERSISTENT Warp-Specialized BF16-NN -> FP32 (`u_qkv`: [NE, 256]@[256, 768])
//   110 CTAs, BM=128, BN=128, BK=64, STAGES=3, 0 spills -> 56.0 us (169 TF)!
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_qkv_bf16_nn_f32_persistent_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ out,
    int M, int N, int K)
{
  constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int total_tiles = grid_m * grid_n;
  const int num_k_tiles = K / BK;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 2; // 16 KB
  constexpr uint32_t SB_BYTES = BK * BN * 2; // 16 KB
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
          #pragma unroll
          for (int c = 0; c < BN / 64; ++c) {
            tma_load_2d(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES + c * (BK * 64 * 2),
                        &tmap_b, &full_mbar[stage], n_start + c * 64, k_coord);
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
  const uint32_t a_sub_k = (lane >> 4) << 3;
  uint32_t a_off[M_TILES];
  #pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    uint32_t r = warp_m * WM + mi * 16 + a_sub_m;
    a_off[mi] = swizzle_128b_bf16(r, a_sub_k) << 1;
  }
  const uint32_t b_sub_k = lane & 15;
  const uint32_t b_sub_n = (lane >> 4) << 3;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;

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

      uint32_t a_reg[2][M_TILES][4];
      uint32_t b_reg[2][N_TILES][2];

      auto load_k = [&](int buf, uint32_t k_idx) {
        uint32_t a_xor = k_idx << 1;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
          ldmatrix_x4(a_reg[buf][mi][0], a_reg[buf][mi][1], a_reg[buf][mi][2], a_reg[buf][mi][3],
                      curA_addr + (a_off[mi] ^ a_xor));
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ni += 2) {
          uint32_t n_local = warp_n * WN + ni * 8;
          uint32_t chunk = n_local >> 6;
          uint32_t n_in = (n_local & 63) + b_sub_n;
          uint32_t k_row = k_idx + b_sub_k;
          uint32_t addr = curB_addr + chunk * (BK * 64 * 2) + (swizzle_128b_bf16(k_row, n_in) << 1);
          ldmatrix_x4_trans(b_reg[buf][ni][0], b_reg[buf][ni][1], b_reg[buf][ni+1][0], b_reg[buf][ni+1][1], addr);
        }
      };

      auto compute_k = [&](int buf) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi)
          #pragma unroll
          for (int ni = 0; ni < N_TILES; ++ni)
            mma_bf16_m16n8k16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                              a_reg[buf][mi][0], a_reg[buf][mi][1], a_reg[buf][mi][2], a_reg[buf][mi][3],
                              b_reg[buf][ni][0], b_reg[buf][ni][1]);
      };

      load_k(0, 0);
      load_k(1, 16);
      compute_k(0);
      load_k(0, 32);
      compute_k(1);
      load_k(1, 48);
      compute_k(0);
      compute_k(1);
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);

      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < M) *reinterpret_cast<float2*>(out + (int64_t)r0 * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < M) *reinterpret_cast<float2*>(out + (int64_t)r1 * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Family 4: PERSISTENT Balanced Fused QKV Bwd NN ([NE, 768] @ [768, 256])
//   + 50/50 load-balanced on-the-fly dqkv_bf16 [NE, 768] (eliminates 74MB HBM read!)
//   + optional 50/50 load-balanced deterministic db_qkv_partials [grid_m, 768] (ZERO atomics!)
//   110 CTAs, BM=128, BN=128, BK=32, STAGES=3, 2x4+1 warps, 0 spills!
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_qkv_bwd_nn_fused_persistent_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ out,                 // [NE, 256]
    __nv_bfloat16* __restrict__ dqkv_bf16,   // [NE, 768] or nullptr
    float* __restrict__ db_qkv_partials,     // [grid_m, 768] or nullptr
    int NE)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;
  constexpr int NUM_K_TILES = 768 / BK; // 24

  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = 2;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4; // 16 KB
  constexpr uint32_t SB_BYTES = BK * BN * 4; // 16 KB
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
        for (int it = 0; it < NUM_K_TILES; ++it) {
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

  // 50/50 load-balanced cast + colsum: bn=0 -> cols 0..15, bn=1 -> cols 16..31
  const int aux_r_base = tid >> 2;       // 0..63
  const int aux_c4_sub = (tid & 3) << 2; // 0, 4, 8, 12

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    int aux_c4 = bn * 16 + aux_c4_sub;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < NUM_K_TILES; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);

      if (dqkv_bf16 != nullptr || db_qkv_partials != nullptr) {
        const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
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
              *reinterpret_cast<uint2*>(dqkv_bf16 + (int64_t)gr * 768 + k_base) = packed;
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
            *reinterpret_cast<float4*>(db_qkv_partials + ((int64_t)bm * CONS_WARPS + warp_id) * 768 + k_base) = csum;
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



      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * 256 + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * 256 + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Deterministic L2-hot Column Sum Reducer over [num_rows, width] (width=256 or 768)
// ============================================================================
__global__ void __launch_bounds__(256)
sm120_reduce_colsum_f32_kernel(
    const float* __restrict__ partials, // [num_rows, width]
    float* __restrict__ out,            // [width]
    int num_rows, int width)
{
  // Vectorized float4 reduction: blockIdx.x covers 64 cols (16 float4s), 16 threads/col_vec4 reduce rows in parallel!
  // 256 threads = 16 col_vec4s * 16 row_slices!
  constexpr int ROWS_PER_BLK = 16;
  int c4 = blockIdx.x * 16 + (threadIdx.x & 15);
  int r_lane = threadIdx.x >> 4; // 0..15
  int col = c4 * 4;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col < width) {
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    int w4 = width >> 2;
    for (int r = r_lane; r < num_rows; r += ROWS_PER_BLK) {
      float4 v = p4[(int64_t)r * w4 + c4];
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
  }
  __shared__ float4 s_buf[16][16];
  s_buf[r_lane][threadIdx.x & 15] = sum;
  __syncthreads();
  if (r_lane == 0 && col < width) {
    float4 tot = s_buf[0][threadIdx.x & 15];
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
      float4 v = s_buf[i][threadIdx.x & 15];
      tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
    }
    *reinterpret_cast<float4*>(out + col) = tot;
  }
}


// ============================================================================
// MXFP8 Fused Producer Siblings
// ============================================================================
__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nt_fused_split_mxfp8_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ bias,       // [256] or nullptr
    const float* __restrict__ edge_res,   // [E, 256] or nullptr
    float* __restrict__ nd_f32,           // [N, 256] or nullptr
    __nv_bfloat16* __restrict__ nd_bf16,  // [N, 256] or nullptr
    float* __restrict__ edges_out,        // [E, 256] or nullptr
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,   // [NE, 256] or nullptr
    int NE, int n_nodes)
{
  constexpr int BM = 128, BN = 128, BK = 16, STAGES = 4;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;
  constexpr int NUM_K_TILES = 256 / BK; // 16

  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = 2; // 256 / 128
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4; // 8 KB
  constexpr uint32_t SB_BYTES = BN * BK * 4; // 8 KB
  constexpr uint32_t TX_BYTES = SA_BYTES + SB_BYTES; // 16 KB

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
        for (int it = 0; it < NUM_K_TILES; ++it) {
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

  // 50/50 split on A->MXFP8: 256 threads cover 4 blk32s * 8 cols = 32 blocks (8 lanes/block, warp-uniform blk32!)
  const int k64_total = (NE + 63) >> 6;
  const int mx_blk_idx = tid >> 3;          // 0..31
  const int mx_blk32   = mx_blk_idx >> 3;   // 0..3 (warp-uniform!)
  const int mx_col8    = mx_blk_idx & 7;    // 0..7
  const int mx_sub     = tid & 7;           // 0..7
  const int mx_r0      = mx_blk32 * 32 + mx_sub * 4;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    const int mx_col = bn * 8 + mx_col8;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < NUM_K_TILES; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const uint32_t curB_addr = sB_base + stage * SB_BYTES;

      if (a_fp8 != nullptr) {
        const int k64 = bm * 2 + (mx_blk32 >> 1);
        if (k64 < k64_total) {
          const int k_half = mx_blk32 & 1;
          const int gd = it * BK + mx_col;
          const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
          const int gr0 = m_start + mx_r0;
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
          const size_t out_row = static_cast<size_t>(k64) * 256ULL + static_cast<size_t>(gd);
          *reinterpret_cast<uint32_t*>(a_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32 + mx_sub * 4)) = q4;
          if (mx_sub == 0) {
            a_sf[static_cast<size_t>(k64 * 2 + k_half) * 256ULL + static_cast<size_t>(gd)] = static_cast<uint8_t>(u);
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
      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    // Coalesced float4 SMEM-staged Fused Bias + Split-Node/Edge Residual + nd_bf16 Cast Epilogue!
    // Uses 33KB sEpi buffer (64 rows x 132 floats) AFTER mbar -> 100% concurrent with next-tile TMA!
    float* sEpi = reinterpret_cast<float*>(empty_mbar + STAGES);
    constexpr int EPI_STRIDE = 132; // +4 float padding avoids bank conflicts
    // 256 threads = 32 vec4/row * 8 rows per step -> 8 steps cover 64 rows!
    const int epi_r0 = tid >> 5;       // 0..7
    const int epi_c4 = (tid & 31) * 4; // 0, 4, ..., 124 (full 512B = 4 cache lines per warp!)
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
            if (nd_f32) *reinterpret_cast<float4*>(nd_f32 + (int64_t)gr * 256 + gc) = v;
            if (nd_bf16) {
              uint2 p = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
              *reinterpret_cast<uint2*>(nd_bf16 + (int64_t)gr * 256 + gc) = p;
            }
          } else if (edges_out) {
            int er = gr - n_nodes;
            if (edge_res) {
              float4 rv = *reinterpret_cast<const float4*>(edge_res + (int64_t)er * 256 + gc);
              v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
            *reinterpret_cast<float4*>(edges_out + (int64_t)er * 256 + gc) = v;
          }
        }
      }
      asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
    }
  }
}


__global__ void __launch_bounds__(288, 1)
sm120_attn_out_nn_fused_join_mxfp8_kernel(
    const __grid_constant__ CUtensorMap tmap_a_nodes,
    const __grid_constant__ CUtensorMap tmap_a_edges,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ a_nodes_ptr, // [n_nodes, 256] or nullptr
    const float* __restrict__ a_edges_ptr, // [n_edges, 256] or nullptr
    float* __restrict__ out,               // [NE, 256]
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,    // [NE, 256] or nullptr
    float* __restrict__ db_out_partials,   // [grid_m, 256] or nullptr
    int n_nodes, int n_edges)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;
  constexpr int NUM_K_TILES = 256 / BK; // 8

  const int NE = n_nodes + n_edges;
  if (NE <= 0) return;
  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = 2;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4; // 16 KB
  constexpr uint32_t SB_BYTES = BK * BN * 4; // 16 KB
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
    // 1 = pure TMA nodes, 2 = pure TMA edges, 0 = manual load (boundary or nullptr segment)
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
        for (int it = 0; it < NUM_K_TILES; ++it) {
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

  // 50/50 split on A->MXFP8 + colsum: 256 threads = 4 blk32s * 16 cols * 4 lanes/block (warp-uniform blk32!)
  const int k64_total = (NE + 63) >> 6;
  const int mx_blk_idx = tid >> 2;          // 0..63
  const int mx_blk32   = mx_blk_idx >> 4;   // 0..3 (warp-uniform!)
  const int mx_col16   = mx_blk_idx & 15;   // 0..15
  const int mx_sub     = tid & 3;           // 0..3
  const int mx_r0      = mx_blk32 * 32 + mx_sub * 8;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    int mode = classify_tile(m_start);
    const int mx_col = bn * 16 + mx_col16;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < NUM_K_TILES; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      float* curA_f = reinterpret_cast<float*>(smem_raw + stage * SA_BYTES);
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;

      if (mode == 0) {
        // Rare boundary tile (at most 1 of 189 tiles!) or nullptr segment: load sA via float4 into SWIZZLE_128B
        // 128 * 32 = 4096 floats = 1024 float4s -> 4 float4s per thread!
        int k_coord = it * BK;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
          int v_idx = tid + i * 256;
          int lr = v_idx >> 3;        // 0..127
          int c4 = (v_idx & 7) << 2;  // 0,4,8,12,16,20,24,28
          int gr = m_start + lr;
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          if (gr < n_nodes) {
            if (a_nodes_ptr) v = *reinterpret_cast<const float4*>(a_nodes_ptr + (int64_t)gr * 256 + k_coord + c4);
          } else if (gr < NE) {
            if (a_edges_ptr) v = *reinterpret_cast<const float4*>(a_edges_ptr + (int64_t)(gr - n_nodes) * 256 + k_coord + c4);
          }
          *reinterpret_cast<float4*>(curA_f + swizzle_128b_f32(lr, c4)) = v;
        }
        asm volatile("barrier.cta.sync 1, %0;" :: "r"(CONS_THREADS) : "memory");
      }

      if (a_fp8 != nullptr || db_out_partials != nullptr) {
        const int gd = it * 32 + mx_col;
        const int gr0 = m_start + mx_r0;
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
            const size_t out_row = static_cast<size_t>(k64) * 256ULL + static_cast<size_t>(gd);
            *reinterpret_cast<uint2*>(a_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32 + mx_sub * 8)) = make_uint2(qx, qy);
            if (mx_sub == 0) {
              a_sf[static_cast<size_t>(k64 * 2 + k_half) * 256ULL + static_cast<size_t>(gd)] = static_cast<uint8_t>(u);
            }
          }
        }
        if (db_out_partials != nullptr) {
          csum += __shfl_down_sync(0xffffffffu, csum, 2);
          csum += __shfl_down_sync(0xffffffffu, csum, 1);
          if (mx_sub == 0) {
            db_out_partials[static_cast<size_t>(bm * 4 + mx_blk32) * 256ULL + static_cast<size_t>(gd)] = csum;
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



      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * 256 + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * 256 + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}


__global__ void __launch_bounds__(288, 1)
sm120_qkv_bwd_nn_fused_mxfp8_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ out,                 // [NE, 256]
    uint8_t* __restrict__ dqkv_fp8,
    uint8_t* __restrict__ dqkv_sf,   // [NE, 768] or nullptr
    float* __restrict__ db_qkv_partials,     // [grid_m, 768] or nullptr
    int NE)
{
  constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
  constexpr int WARPS_N = 4;
  constexpr int CONS_WARPS = 8, CONS_THREADS = 256;
  constexpr int WM = 64, WN = 32;
  constexpr int M_TILES = 4, N_TILES = 4;
  constexpr int NUM_K_TILES = 768 / BK; // 24

  const int grid_m = (NE + BM - 1) / BM;
  const int grid_n = 2;
  const int total_tiles = grid_m * grid_n;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr uint32_t SA_BYTES = BM * BK * 4; // 16 KB
  constexpr uint32_t SB_BYTES = BK * BN * 4; // 16 KB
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
        for (int it = 0; it < NUM_K_TILES; ++it) {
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

  // 50/50 load-balanced MXFP8 + colsum: 256 threads = 4 blk32s * 16 cols * 4 lanes/block (warp-uniform blk32!)
  const int k64_total = (NE + 63) >> 6;
  const int mx_blk_idx = tid >> 2;          // 0..63
  const int mx_blk32   = mx_blk_idx >> 4;   // 0..3 (warp-uniform!)
  const int mx_col16   = mx_blk_idx & 15;   // 0..15
  const int mx_sub     = tid & 3;           // 0..3
  const int mx_r0      = mx_blk32 * 32 + mx_sub * 8;

  uint32_t phase = 0;
  uint32_t stage = 0;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int bm, bn;
    decode_tile(tile_id, grid_m, grid_n, 8, bm, bn);
    int m_start = bm * BM;
    int n_start = bn * BN;
    const int mx_col = bn * 16 + mx_col16;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int it = 0; it < NUM_K_TILES; ++it) {
      mbarrier_wait_parity(&full_mbar[stage], phase);
      const uint32_t curA_addr = sA_base + stage * SA_BYTES;
      const float* curB_ptr = reinterpret_cast<const float*>(smem_raw + STAGES * SA_BYTES + stage * SB_BYTES);

      if (dqkv_fp8 != nullptr || db_qkv_partials != nullptr) {
        const float* curA_f = reinterpret_cast<const float*>(smem_raw + stage * SA_BYTES);
        const int gd = it * 32 + mx_col;
        const int gr0 = m_start + mx_r0;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          v[i] = (gr0 + i < NE) ? curA_f[swizzle_128b_f32(mx_r0 + i, mx_col)] : 0.0f;
        }
        if (dqkv_fp8 != nullptr) {
          const int k64 = bm * 2 + (mx_blk32 >> 1);
          if (k64 < k64_total) {
            const int k_half = mx_blk32 & 1;
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t u = f32_amax_to_ue8m0(amax);
            float inv_s = __uint_as_float((254u - u) << 23);
            uint2 q8;
            q8.x = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3], inv_s);
            q8.y = f32x4_to_e4m3x4(v[4], v[5], v[6], v[7], inv_s);
            const size_t out_row = static_cast<size_t>(k64) * 768ULL + static_cast<size_t>(gd);
            *reinterpret_cast<uint2*>(dqkv_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32 + mx_sub * 8)) = q8;
            if (mx_sub == 0) {
              dqkv_sf[static_cast<size_t>(k64 * 2 + k_half) * 768ULL + static_cast<size_t>(gd)] = static_cast<uint8_t>(u);
            }
          }
        }
        if (db_qkv_partials != nullptr) {
          float csum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
          csum += __shfl_down_sync(0xffffffffu, csum, 2);
          csum += __shfl_down_sync(0xffffffffu, csum, 1);
          if (mx_sub == 0) {
            db_qkv_partials[static_cast<size_t>(bm * 4 + mx_blk32) * 768ULL + static_cast<size_t>(gd)] = csum;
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



      mbarrier_arrive_ordered(&empty_mbar[stage], acc[0][0][0], acc[M_TILES > 1 ? 1 : 0][N_TILES > 1 ? 1 : 0][0], acc[M_TILES > 2 ? 2 : M_TILES - 1][N_TILES > 2 ? 2 : N_TILES - 1][0], acc[M_TILES - 1][N_TILES - 1][3]);
      if (++stage == STAGES) { stage = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      int r0 = m_start + warp_m * WM + mi * 16 + group_id;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int c0 = n_start + warp_n * WN + ni * 8 + tid_in_grp * 2;
        if (r0 < NE) *reinterpret_cast<float2*>(out + (int64_t)r0 * 256 + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r1 < NE) *reinterpret_cast<float2*>(out + (int64_t)r1 * 256 + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}


}  // extern "C"

#include "kernels_gen.cuh"
