// SM120 (Blackwell sm_120a) FULL-TMA (TMA 2D Load + TMA 2D Store / Hardware TMA 2D Reduce-Add)
// Persistent Stream-K BF16->FP32 Wgrad GEMM (v3).
//
// Hardware SASS verified:
//   - TMA 2D Async Load (SWIZZLE_128B) + mbarrier full/empty ring buffer (0 __syncthreads in K-loop)
//   - ldmatrix.sync.aligned.m8n8.x4.trans + double-buffered B-reg pipeline
//   - mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - Hardware TMA 2D Bulk Store (UTMASTG.2D) & Hardware TMA 2D FP32 L2 Reduce-Add (UTMAREDG.2D.ADD)
//     via SWIZZLE_128B bank-conflict-free SMEM staging!
//   - Zero spills (STACK:0, LOCAL:0, CALL:0) across ALL kernels.

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
      :: "r"(mbar_addr), "r"(tx_bytes));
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
    uint32_t smem_addr,
    const CUtensorMap* tma_desc,
    int32_t coord_x,
    int32_t coord_y,
    uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];"
      :: "r"(smem_addr), "l"(tma_desc), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void tma_store_2d(
    const CUtensorMap* tma_desc,
    int32_t coord_x,
    int32_t coord_y,
    uint32_t smem_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
      :: "l"(tma_desc), "r"(coord_x), "r"(coord_y), "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void tma_reduce_add_2d(
    const CUtensorMap* tma_desc,
    int32_t coord_x,
    int32_t coord_y,
    uint32_t smem_addr) {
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
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ int ld_acquire_s32(const int* addr) {
  int val;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

// Swizzle 128B offset for BF16 inputs (64 BF16 = 128B per swizzle sub-tile)
template <int BK>
__device__ __forceinline__ uint32_t swizzle128_bf16_off(int row_k, int col_bf16) {
  int sub = col_bf16 >> 6;
  int loc = col_bf16 & 63;
  return static_cast<uint32_t>(sub * (128 * BK) + row_k * 128 + (((loc >> 3) ^ (row_k & 7)) << 4));
}

// Swizzle 128B offset for FP32 TMA output box of (box_n=32 floats = 128B, box_m=64 rows)
// Byte offset inside a single (64 x 32) float box: 64 * 128 = 8192 bytes!
__device__ __forceinline__ uint32_t swizzle128_f32_box_off(int row_m, int col_f32) {
  // col_f32 in [0..31], even (float2 store -> 8 bytes, chunk = col_f32 >> 2 in [0..7], sub_pair = (col_f32 >> 1) & 1)
  int chunk = col_f32 >> 2;
  int sw_chunk = chunk ^ (row_m & 7);
  int in_chunk_byte = (col_f32 & 3) * 4;
  return static_cast<uint32_t>(row_m * 128 + sw_chunk * 16 + in_chunk_byte);
}

__device__ __forceinline__ void swizzle_tile_mn(
    int tile_idx, int tiles_m, int tiles_n, int group_m, int& tile_m, int& tile_n) {
  int tiles_per_group = group_m * tiles_n;
  int group_id = tile_idx / tiles_per_group;
  int first_m = group_id * group_m;
  int gm = tiles_m - first_m;
  if (gm > group_m) gm = group_m;
  int in_group = tile_idx - group_id * tiles_per_group;
  tile_m = first_m + (in_group % gm);
  tile_n = in_group / gm;
}

template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES, bool DUAL_PAIR>
__device__ __forceinline__ void wgrad_streamk_tma_impl(
    const CUtensorMap* __restrict__ tma_a1,
    const CUtensorMap* __restrict__ tma_b1,
    const CUtensorMap* __restrict__ tma_a2,
    const CUtensorMap* __restrict__ tma_b2,
    const CUtensorMap* __restrict__ tma_c,
    float* __restrict__ C,
    float* __restrict__ workspace,
    int* __restrict__ sem_arrived,
    int* __restrict__ sem_done,
    int M, int N, int K1, int K2,
    int beta_one, int use_atomic_split, int coop_reduce) {
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int NUM_THREADS = NUM_WARPS * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  static_assert(WM % 16 == 0 && WN % 16 == 0);
  static_assert(BM % 64 == 0 && BN % 64 == 0);
  static_assert(BK % 16 == 0);

  constexpr int MMA_M = WM / 16;
  constexpr int MMA_N = WN / 8;
  constexpr int MMA_N2 = WN / 16;
  constexpr int K_STEPS = BK / 16;
  constexpr uint32_t SA_STAGE_BYTES = BM * BK * 2;
  constexpr uint32_t SB_STAGE_BYTES = BN * BK * 2;
  constexpr uint32_t TX_BYTES = SA_STAGE_BYTES + SB_STAGE_BYTES;
  constexpr uint32_t MAIN_SMEM_BYTES = STAGES * (SA_STAGE_BYTES + SB_STAGE_BYTES);
  constexpr int TILE_ELEMS = BM * BN;

  // Epilogue TMA staging: boxes of 64 rows x 32 floats (8192 bytes each).
  // A 64-row strip across BN cols needs (BN / 32) * 8192 = BN * 256 bytes.
  // Check how many 64-row strips fit inside MAIN_SMEM_BYTES simultaneously:
  constexpr int STRIP_BYTES = BN * 64 * 4;
  constexpr int MAX_STRIPS = (MAIN_SMEM_BYTES / STRIP_BYTES >= (BM / 64)) ? (BM / 64) : (MAIN_SMEM_BYTES / STRIP_BYTES);
  static_assert(MAX_STRIPS >= 1, "SMEM must fit at least one 64xBN FP32 strip");

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* sA_base = smem_raw;
  uint8_t* sB_base = smem_raw + STAGES * SA_STAGE_BYTES;
  uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem_raw + MAIN_SMEM_BYTES);
  uint64_t* full_mbar = mbar_base;
  uint64_t* empty_mbar = mbar_base + STAGES;
  int* s_flag = reinterpret_cast<int*>(mbar_base + 2 * STAGES);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

  const int tiles_m = M / BM;
  const int tiles_n = N / BN;
  const int num_tiles = tiles_m * tiles_n;

  const int k1_tiles = (K1 + BK - 1) / BK;
  const int k2_tiles = DUAL_PAIR ? ((K2 + BK - 1) / BK) : 0;
  const int k_tiles_per_tile = k1_tiles + k2_tiles;
  const uint32_t num_tiles_u = static_cast<uint32_t>(num_tiles);
  const uint32_t ktpt_u = static_cast<uint32_t>(k_tiles_per_tile);
  const uint32_t total_work = num_tiles_u * ktpt_u;
  const uint32_t P = static_cast<uint32_t>(gridDim.x);
  const uint32_t cta_id = static_cast<uint32_t>(blockIdx.x);

  const bool k_lockstep = (use_atomic_split != 0 && coop_reduce == 2 && P >= num_tiles_u);
  uint32_t iter_begin, iter_end;
  if (k_lockstep) {
    const uint32_t num_slices = P / num_tiles_u;
    if (cta_id >= num_slices * num_tiles_u) return;
    const uint32_t t_id = cta_id % num_tiles_u;
    const uint32_t s_id = cta_id / num_tiles_u;
    const uint32_t qk = ktpt_u / num_slices;
    const uint32_t rk = ktpt_u - qk * num_slices;
    const uint32_t ks = s_id * qk + (s_id * rk) / num_slices;
    const uint32_t ke = (s_id + 1u) * qk + ((s_id + 1u) * rk) / num_slices;
    iter_begin = t_id * ktpt_u + ks;
    iter_end = t_id * ktpt_u + ke;
  } else {
    const uint32_t qw = total_work / P;
    const uint32_t rw = total_work - qw * P;
    iter_begin = cta_id * qw + (cta_id * rw) / P;
    iter_end = (cta_id + 1u) * qw + ((cta_id + 1u) * rw) / P;
  }
  if (iter_begin >= iter_end) return;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_ptr_u32(&full_mbar[s]), 1);
      mbar_init(smem_ptr_u32(&empty_mbar[s]), NUM_THREADS);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  const uint32_t sA_u32 = smem_ptr_u32(sA_base);
  const uint32_t sB_u32 = smem_ptr_u32(sB_base);

  const int mat_id = lane >> 3;
  const int row_in_mat = lane & 7;
  const int a_m_lane = (mat_id & 1) * 8;
  const int a_k_lane = (mat_id >> 1) * 8 + row_in_mat;
  const int b_n_lane = (mat_id >> 1) * 8;
  const int b_k_lane = (mat_id & 1) * 8 + row_in_mat;

  uint32_t a_off[K_STEPS][MMA_M];
  #pragma unroll
  for (int ks = 0; ks < K_STEPS; ++ks) {
    #pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
      a_off[ks][mi] = swizzle128_bf16_off<BK>(ks * 16 + a_k_lane, warp_m * WM + mi * 16 + a_m_lane);
    }
  }
  uint32_t b_off[K_STEPS][MMA_N2];
  #pragma unroll
  for (int ks = 0; ks < K_STEPS; ++ks) {
    #pragma unroll
    for (int nj = 0; nj < MMA_N2; ++nj) {
      b_off[ks][nj] = swizzle128_bf16_off<BK>(ks * 16 + b_k_lane, warp_n * WN + nj * 16 + b_n_lane);
    }
  }

  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;

  int global_prod_idx = 0;
  int global_cons_idx = 0;

  auto issue_tma = [&](int m0, int n0, int k_idx, int stage) {
    const CUtensorMap* ta = tma_a1;
    const CUtensorMap* tb = tma_b1;
    int k_coord;
    if constexpr (DUAL_PAIR) {
      if (k_idx < k1_tiles) {
        k_coord = k_idx * BK;
      } else {
        ta = tma_a2;
        tb = tma_b2;
        k_coord = (k_idx - k1_tiles) * BK;
      }
    } else {
      k_coord = k_idx * BK;
    }
    uint32_t mbar_a = smem_ptr_u32(&full_mbar[stage]);
    mbar_arrive_expect_tx(mbar_a, TX_BYTES);
    uint32_t dst_a = sA_u32 + stage * SA_STAGE_BYTES;
    uint32_t dst_b = sB_u32 + stage * SB_STAGE_BYTES;
    #pragma unroll
    for (int sm = 0; sm < BM; sm += 64) {
      tma_load_2d(dst_a + (sm / 64) * (128 * BK), ta, m0 + sm, k_coord, mbar_a);
    }
    #pragma unroll
    for (int sn = 0; sn < BN; sn += 64) {
      tma_load_2d(dst_b + (sn / 64) * (128 * BK), tb, n0 + sn, k_coord, mbar_a);
    }
  };

  // Helper: Stage accumulators into smem_raw (SWIZZLE_128B FP32 boxes of 64x32) and
  // emit TMA 2D Bulk Store (reduce=false) or Hardware TMA 2D Reduce-Add (reduce=true)!
  auto tma_epilogue = [&](float (&acc)[MMA_M][MMA_N][4], int m0, int n0, bool is_reduce, bool has_more_tiles) {
    constexpr int NUM_STRIPS = BM / 64;
    constexpr int BOXES_N = BN / 32;
    __syncthreads();

    if constexpr (MAX_STRIPS >= NUM_STRIPS) {
      #pragma unroll
      for (int mi = 0; mi < MMA_M; ++mi) {
        const int r0_cta = warp_m * WM + mi * 16 + group_id;
        const int s_idx = r0_cta >> 6;
        const int lr0 = r0_cta & 63;
        const int lr1 = lr0 + 8;
        uint8_t* strip_ptr = smem_raw + s_idx * STRIP_BYTES;
        #pragma unroll
        for (int ni = 0; ni < MMA_N; ++ni) {
          const int c_cta = warp_n * WN + ni * 8 + tid_in_group * 2;
          const int box_n = c_cta >> 5;
          const int lc = c_cta & 31;
          uint8_t* box_ptr = strip_ptr + box_n * 8192;
          *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) =
              make_float2(acc[mi][ni][0], acc[mi][ni][1]);
          *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) =
              make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STRIPS; ++s) {
          const int gm = m0 + s * 64;
          const uint32_t strip_u32 = sA_u32 + s * STRIP_BYTES;
          #pragma unroll
          for (int bn = 0; bn < BOXES_N; ++bn) {
            const int gn = n0 + bn * 32;
            const uint32_t box_u32 = strip_u32 + bn * 8192;
            if (is_reduce) {
              tma_reduce_add_2d(tma_c, gn, gm, box_u32);
            } else {
              tma_store_2d(tma_c, gn, gm, box_u32);
            }
          }
        }
        tma_store_commit_wait();
      }
      if (has_more_tiles) __syncthreads();
    } else {
      #pragma unroll 1
      for (int strip_base = 0; strip_base < NUM_STRIPS; strip_base += MAX_STRIPS) {
        const int cur_strips = (strip_base + MAX_STRIPS <= NUM_STRIPS) ? MAX_STRIPS : (NUM_STRIPS - strip_base);
        const int m_lo = strip_base * 64;
        const int m_hi = (strip_base + cur_strips) * 64;
        #pragma unroll
        for (int mi = 0; mi < MMA_M; ++mi) {
          const int r0_cta = warp_m * WM + mi * 16 + group_id;
          if (r0_cta >= m_lo && r0_cta < m_hi) {
            const int s_idx = (r0_cta - m_lo) >> 6;
            const int lr0 = r0_cta & 63;
            const int lr1 = lr0 + 8;
            uint8_t* strip_ptr = smem_raw + s_idx * STRIP_BYTES;
            #pragma unroll
            for (int ni = 0; ni < MMA_N; ++ni) {
              const int c_cta = warp_n * WN + ni * 8 + tid_in_group * 2;
              const int box_n = c_cta >> 5;
              const int lc = c_cta & 31;
              uint8_t* box_ptr = strip_ptr + box_n * 8192;
              *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr0, lc)) =
                  make_float2(acc[mi][ni][0], acc[mi][ni][1]);
              *reinterpret_cast<float2*>(box_ptr + swizzle128_f32_box_off(lr1, lc)) =
                  make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (tid == 0) {
          #pragma unroll
          for (int s = 0; s < cur_strips; ++s) {
            const int gm = m0 + (strip_base + s) * 64;
            const uint32_t strip_u32 = sA_u32 + s * STRIP_BYTES;
            #pragma unroll
            for (int bn = 0; bn < BOXES_N; ++bn) {
              const int gn = n0 + bn * 32;
              const uint32_t box_u32 = strip_u32 + bn * 8192;
              if (is_reduce) {
                tma_reduce_add_2d(tma_c, gn, gm, box_u32);
              } else {
                tma_store_2d(tma_c, gn, gm, box_u32);
              }
            }
          }
          tma_store_commit_wait();
        }
        if (strip_base + MAX_STRIPS < NUM_STRIPS || has_more_tiles) __syncthreads();
      }
    }
  };

  uint32_t iter = iter_begin;
  while (iter < iter_end) {
    const int tile_id = static_cast<int>(iter / static_cast<uint32_t>(k_tiles_per_tile));
    const int k_start = static_cast<int>(iter - static_cast<uint32_t>(tile_id) * static_cast<uint32_t>(k_tiles_per_tile));
    const uint32_t tile_end_iter = static_cast<uint32_t>(tile_id + 1) * static_cast<uint32_t>(k_tiles_per_tile);
    const uint32_t seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int k_end = static_cast<int>(seg_end_iter - static_cast<uint32_t>(tile_id) * static_cast<uint32_t>(k_tiles_per_tile));
    const int seg_tiles = k_end - k_start;

    int tile_m, tile_n;
    swizzle_tile_mn(tile_id, tiles_m, tiles_n, 8, tile_m, tile_n);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    constexpr int PREFETCH = STAGES - 1;
    const int pre_n = (seg_tiles < PREFETCH) ? seg_tiles : PREFETCH;
    if (tid == 0) {
      for (int p = 0; p < pre_n; ++p) {
        int p_stage = global_prod_idx % STAGES;
        if (global_prod_idx >= STAGES) {
          uint32_t p_phase = ((global_prod_idx / STAGES) - 1) & 1;
          mbar_wait(smem_ptr_u32(&empty_mbar[p_stage]), p_phase);
        }
        issue_tma(m0, n0, k_start + p, p_stage);
        global_prod_idx++;
      }
    }

    float acc[MMA_M][MMA_N][4];
    #pragma unroll
    for (int mi = 0; mi < MMA_M; ++mi) {
      #pragma unroll
      for (int ni = 0; ni < MMA_N; ++ni) {
        acc[mi][ni][0] = 0.0f;
        acc[mi][ni][1] = 0.0f;
        acc[mi][ni][2] = 0.0f;
        acc[mi][ni][3] = 0.0f;
      }
    }

    for (int t = 0; t < seg_tiles; ++t) {
      int p = t + PREFETCH;
      if (tid == 0 && p < seg_tiles) {
        int p_stage = global_prod_idx % STAGES;
        if (global_prod_idx >= STAGES) {
          uint32_t p_phase = ((global_prod_idx / STAGES) - 1) & 1;
          mbar_wait(smem_ptr_u32(&empty_mbar[p_stage]), p_phase);
        }
        issue_tma(m0, n0, k_start + p, p_stage);
        global_prod_idx++;
      }

      const int c_stage = global_cons_idx % STAGES;
      const uint32_t c_phase = (global_cons_idx / STAGES) & 1;
      mbar_wait(smem_ptr_u32(&full_mbar[c_stage]), c_phase);

      const uint32_t cur_sA = sA_u32 + c_stage * SA_STAGE_BYTES;
      const uint32_t cur_sB = sB_u32 + c_stage * SB_STAGE_BYTES;

      #pragma unroll
      for (int ks = 0; ks < K_STEPS; ++ks) {
        uint32_t a_reg[MMA_M][4];
        #pragma unroll
        for (int mi = 0; mi < MMA_M; ++mi) {
          ldmatrix_x4_trans(
              a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
              cur_sA + a_off[ks][mi]);
        }

        uint32_t b_cur[4], b_nxt[4];
        ldmatrix_x4_trans(b_cur[0], b_cur[1], b_cur[2], b_cur[3], cur_sB + b_off[ks][0]);

        #pragma unroll
        for (int nj = 0; nj < MMA_N2; ++nj) {
          if (nj + 1 < MMA_N2) {
            ldmatrix_x4_trans(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], cur_sB + b_off[ks][nj + 1]);
          }
          const int n_even = nj * 2;
          const int n_odd = nj * 2 + 1;
          #pragma unroll
          for (int mi = 0; mi < MMA_M; ++mi) {
            mma_m16n8k16_bf16(
                acc[mi][n_even][0], acc[mi][n_even][1], acc[mi][n_even][2], acc[mi][n_even][3],
                a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                b_cur[0], b_cur[1],
                acc[mi][n_even][0], acc[mi][n_even][1], acc[mi][n_even][2], acc[mi][n_even][3]);
            mma_m16n8k16_bf16(
                acc[mi][n_odd][0], acc[mi][n_odd][1], acc[mi][n_odd][2], acc[mi][n_odd][3],
                a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                b_cur[2], b_cur[3],
                acc[mi][n_odd][0], acc[mi][n_odd][1], acc[mi][n_odd][2], acc[mi][n_odd][3]);
          }
          if (nj + 1 < MMA_N2) {
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
          }
        }
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // P0-6: order generic SMEM reads before TMA refill
      mbar_arrive(smem_ptr_u32(&empty_mbar[c_stage]));
      global_cons_idx++;
    }

    // ---- Epilogue ----
    const bool is_full_tile = (k_start == 0 && k_end == k_tiles_per_tile);

    if (is_full_tile) {
      // Hardware TMA 2D Bulk Store (beta=0) or Hardware TMA 2D FP32 L2 Reduce-Add (beta=1)!
      tma_epilogue(acc, m0, n0, beta_one != 0, seg_end_iter < iter_end);
    } else if (use_atomic_split) {
      // Hardware TMA 2D FP32 L2 Reduce-Add directly into C[M, N]!
      tma_epilogue(acc, m0, n0, true, seg_end_iter < iter_end);
    } else {
      // Deterministic Zero-Memset Workspace Reduction (overflow-free 64-bit product, ZERO SASS CALLs!)
      const uint64_t T0 = static_cast<uint64_t>(tile_id) * static_cast<uint64_t>(ktpt_u);
      const uint64_t T1 = T0 + static_cast<uint64_t>(ktpt_u);
      const uint64_t tw64 = static_cast<uint64_t>(total_work);
      const uint64_t P64 = static_cast<uint64_t>(P);
      float inv_tw;
      asm("rcp.approx.f32 %0, %1;" : "=f"(inv_tw) : "f"(static_cast<float>(total_work)));
      auto div_tw_exact = [&](uint64_t num) -> int {
        float est = static_cast<float>(num) * inv_tw;
        uint32_t q = (est >= static_cast<float>(P - 1u)) ? (P - 1u) : static_cast<uint32_t>(est);
        while (q > 0u && static_cast<uint64_t>(q) * tw64 > num) --q;
        while (q < P - 1u && static_cast<uint64_t>(q + 1u) * tw64 <= num) ++q;
        return static_cast<int>(q);
      };
      const int first_cta = div_tw_exact((T0 + 1ULL) * P64 - 1ULL);
      const int last_cta = div_tw_exact(T1 * P64 - 1ULL);
      const int num_sharers = last_cta - first_cta + 1;
      const int my_rank = static_cast<int>(cta_id) - first_cta;

      const int my_slot = static_cast<int>(cta_id) * 2 + (my_rank == 0 ? 1 : 0);
      float* my_ws = workspace + static_cast<size_t>(my_slot) * TILE_ELEMS;

      #pragma unroll
      for (int mi = 0; mi < MMA_M; ++mi) {
        const int lr0 = warp_m * WM + mi * 16 + group_id;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < MMA_N; ++ni) {
          const int lc0 = warp_n * WN + ni * 8 + tid_in_group * 2;
          *reinterpret_cast<float2*>(my_ws + lr0 * BN + lc0) =
              make_float2(acc[mi][ni][0], acc[mi][ni][1]);
          *reinterpret_cast<float2*>(my_ws + lr1 * BN + lc0) =
              make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }

      __syncthreads();
      __threadfence();

      if (coop_reduce && num_sharers > 2) {
        if (tid == 0) {
          int _prev_unused;
          asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
                       : "=r"(_prev_unused) : "l"(&sem_arrived[tile_id]), "r"(1) : "memory");
          while (ld_acquire_s32(&sem_arrived[tile_id]) < num_sharers) {}
        }
        __syncthreads();

        constexpr int VEC4_ELEMS = TILE_ELEMS / 4;
        const int slice_begin = (my_rank * VEC4_ELEMS) / num_sharers;
        const int slice_end = ((my_rank + 1) * VEC4_ELEMS) / num_sharers;

        for (int idx = slice_begin + tid; idx < slice_end; idx += NUM_THREADS) {
          float4 sum = reinterpret_cast<const float4*>(
              workspace + static_cast<size_t>(first_cta * 2 + 1) * TILE_ELEMS)[idx];
          for (int h = first_cta + 1; h <= last_cta; ++h) {
            float4 v = reinterpret_cast<const float4*>(
                workspace + static_cast<size_t>(h * 2) * TILE_ELEMS)[idx];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
          }
          int elem = idx * 4;
          int lr = elem / BN;
          int lc = elem % BN;
          float4* dst = reinterpret_cast<float4*>(C + static_cast<size_t>(m0 + lr) * N + (n0 + lc));
          if (beta_one) {
            float4 cur = *dst;
            sum.x += cur.x; sum.y += cur.y; sum.z += cur.z; sum.w += cur.w;
          }
          *dst = sum;
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) {
          int prev_done;
          asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
                       : "=r"(prev_done) : "l"(&sem_done[tile_id]), "r"(1) : "memory");
          if (prev_done == num_sharers - 1) {
            asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(&sem_arrived[tile_id]), "r"(0) : "memory");
            asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(&sem_done[tile_id]), "r"(0) : "memory");
          }
        }
      } else {
        if (tid == 0) {
          int prev;
          // P0-4: GPU-scope acq_rel ensures last-arriver acquires all prior sharers' workspace writes!
          asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
                       : "=r"(prev) : "l"(&sem_arrived[tile_id]), "r"(1) : "memory");
          *s_flag = (prev == num_sharers - 1) ? 1 : 0;
        }
        __syncthreads();
        if (*s_flag) {
          if (tid == 0) {
            asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(&sem_arrived[tile_id]), "r"(0) : "memory");
          }
          constexpr int VEC4_ELEMS = TILE_ELEMS / 4;
          for (int idx = tid; idx < VEC4_ELEMS; idx += NUM_THREADS) {
            float4 sum = reinterpret_cast<const float4*>(
                workspace + static_cast<size_t>(first_cta * 2 + 1) * TILE_ELEMS)[idx];
            for (int h = first_cta + 1; h <= last_cta; ++h) {
              float4 v = reinterpret_cast<const float4*>(
                  workspace + static_cast<size_t>(h * 2) * TILE_ELEMS)[idx];
              sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            int elem = idx * 4;
            int lr = elem / BN;
            int lc = elem % BN;
            float4* dst = reinterpret_cast<float4*>(C + static_cast<size_t>(m0 + lr) * N + (n0 + lc));
            if (beta_one) {
              float4 cur = *dst;
              sum.x += cur.x; sum.y += cur.y; sum.z += cur.z; sum.w += cur.w;
            }
            *dst = sum;
          }
        }
      }
    }

    iter = seg_end_iter;
  }
}

}  // namespace

#define DEFINE_STREAMK_PAIR(NAME, BM, BN, BK, WM, WN, STAGES)                                   \
  extern "C" __global__ void __launch_bounds__((WM) * (WN) * 32)                                \
      wgrad_sk_single_##NAME(                                                                   \
          const __grid_constant__ CUtensorMap tma_a1,                                           \
          const __grid_constant__ CUtensorMap tma_b1,                                           \
          const __grid_constant__ CUtensorMap tma_c,                                            \
          float* __restrict__ C,                                                                \
          float* __restrict__ workspace,                                                        \
          int* __restrict__ sem_arrived,                                                        \
          int* __restrict__ sem_done,                                                           \
          int M, int N, int K1, int beta_one, int use_atomic, int coop_reduce) {                \
    wgrad_streamk_tma_impl<BM, BN, BK, WM, WN, STAGES, false>(                                  \
        &tma_a1, &tma_b1, nullptr, nullptr, &tma_c,                                             \
        C, workspace, sem_arrived, sem_done, M, N, K1, 0, beta_one, use_atomic, coop_reduce);   \
  }                                                                                             \
  extern "C" __global__ void __launch_bounds__((WM) * (WN) * 32)                                \
      wgrad_sk_dual_##NAME(                                                                     \
          const __grid_constant__ CUtensorMap tma_a1,                                           \
          const __grid_constant__ CUtensorMap tma_b1,                                           \
          const __grid_constant__ CUtensorMap tma_a2,                                           \
          const __grid_constant__ CUtensorMap tma_b2,                                           \
          const __grid_constant__ CUtensorMap tma_c,                                            \
          float* __restrict__ C,                                                                \
          float* __restrict__ workspace,                                                        \
          int* __restrict__ sem_arrived,                                                        \
          int* __restrict__ sem_done,                                                           \
          int M, int N, int K1, int K2, int beta_one, int use_atomic, int coop_reduce) {        \
    wgrad_streamk_tma_impl<BM, BN, BK, WM, WN, STAGES, true>(                                   \
        &tma_a1, &tma_b1, &tma_a2, &tma_b2, &tma_c,                                             \
        C, workspace, sem_arrived, sem_done, M, N, K1, K2, beta_one, use_atomic, coop_reduce);  \
  }

DEFINE_STREAMK_PAIR(64x64_k32_s3,    64,  64, 32, 2, 2, 3)
DEFINE_STREAMK_PAIR(64x128_k32_s3,   64, 128, 32, 2, 2, 3)
DEFINE_STREAMK_PAIR(128x64_k32_s3,  128,  64, 32, 2, 2, 3)
DEFINE_STREAMK_PAIR(64x128_k64_s3,   64, 128, 64, 2, 2, 3)
DEFINE_STREAMK_PAIR(128x64_k64_s3,  128,  64, 64, 2, 2, 3)
DEFINE_STREAMK_PAIR(128x128_k64_s3, 128, 128, 64, 2, 4, 3)
DEFINE_STREAMK_PAIR(128x128_k32_s5, 128, 128, 32, 2, 4, 5)
DEFINE_STREAMK_PAIR(128x256_k32_s4, 128, 256, 32, 2, 4, 4)
DEFINE_STREAMK_PAIR(256x128_k32_s4, 256, 128, 32, 4, 2, 4)
