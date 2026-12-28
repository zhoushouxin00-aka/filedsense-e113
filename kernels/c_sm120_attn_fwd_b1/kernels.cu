// SM120a (Blackwell) 1D TMA + PTX Tensor-Core Attention Core Forward & First-Backward (B1) — v5
// Key SM120a v5 optimizations:
//   - Hardware cvt.rna.tf32.f32 + NaN/Inf/FLT_MAX-safe 2-term TF32 split (P0-1 + P1-5)
//   - Hoisted A-fragment pre-splitting outside inner nt/dt loops (4x-16x fewer A splits in 3xTF32)
//   - 8-warp (256-thread, 4x2 warp grid) B1 w64 kernel with 2 CTAs/SM = 16 warps/SM (2x warps/SM vs v4!)
//   - Swizzled swiz64/swiz32 sFlat for !kSaveB2 + 4-way parallel d_bias8 reduction
//   - 100% coalesced 128B float4 streaming stores (st.global.cs.v4.f32) for O, dV, dQ, dK
//   - Full 2xTF32 (kMode=2: A_hi*B_hi + A_hi*B_lo) B1 kernels for scientific precision ablation
//   - Preserves fence.proxy.async.shared::cta & 0 bytes stack frame / 0 spills.
#include "ptx_common.cuh"

using namespace sm120_attn;

template <int kMaxW, int kThreads>
__device__ __forceinline__ void flush_tok32_cs(
    const float* __restrict__ sMat,
    const int32_t* __restrict__ sTok,
    float* __restrict__ dst,
    int64_t row_stride,
    int64_t col_offset,
    int L,
    int tid) {
  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    if (static_cast<int>(row) < L) {
      const float4 v = *reinterpret_cast<const float4*>(&sMat[swiz32(row, col)]);
      const int64_t tok = static_cast<int64_t>(sTok[row]);
      st_global_cs_f4(dst + tok * row_stride + col_offset + col, v);
    }
  }
}

template <int kMaxW, int kRows, int kWarps, bool kUseCS>
__device__ __forceinline__ void flush_rows_to_global(
    const float* __restrict__ sMat,
    float* __restrict__ dst,
    int64_t head_base,
    int row_start,
    int L,
    int warp,
    int lane) {
  auto swizW = [](uint32_t r, uint32_t c) -> uint32_t {
    if constexpr (kMaxW == 32) return swiz32(r, c);
    else if constexpr (kMaxW == 64) return swiz64(r, c);
    else return swiz128(r, c);
  };
  for (int lr = warp; lr < kRows; lr += kWarps) {
    const int gr = row_start + lr;
    if (gr < L) {
      float* row_dst = dst + head_base + static_cast<int64_t>(gr) * L;
      #pragma unroll
      for (int c_base = 0; c_base < kMaxW; c_base += 32) {
        const int c = c_base + lane;
        if (c < L) {
          const float val = sMat[swizW(lr, c)];
          if constexpr (kUseCS) st_global_cs_f32(row_dst + c, val);
          else row_dst[c] = val;
        }
      }
    }
  }
}

// =============================================================================
// 1A. SM120a 1D-TMA + Hoisted Pre-Split + Coalesced O Forward Kernels (w32, w64)
// =============================================================================
template <int kMaxW, int kWarps, int kMode>
__device__ __forceinline__ void attn_fwd_tma_impl(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kThreads = kWarps * 32;
  constexpr int kNTiles = kMaxW / 8;
  constexpr int kStageRows = 32;

  union SharedKV {
    float sK[kMaxW * 32];
    float sPFlat[kStageRows * kMaxW + 4];
  };
  alignas(16) __shared__ SharedKV uK;
  alignas(16) __shared__ float sV[kMaxW * 32];
  __shared__ int32_t sTok[kMaxW];
  __shared__ float sBiasLog2[kMaxW];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  for (int i = tid; i < kMaxW; i += kThreads) {
    if (i < L) {
      if (i == 0) {
        sTok[0] = c;
        sBiasLog2[0] = 0.0f;
      } else {
        const int e = csr_edges[row_start + i - 1];
        sTok[i] = n_nodes + e;
        sBiasLog2[i] = __fmul_rn(log_cutoff[e], kLog2E);
      }
    } else {
      sTok[i] = -1;
      sBiasLog2[i] = 0.0f;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    cp_async_cg_16_pred(&uK.sK[swiz32(row, col)], qkv + tok * 768 + 256 + h * 32 + col, valid);
  }
  cp_async_commit();

  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    cp_async_cg_16_pred(&sV[swiz32(row, col)], qkv + tok * 768 + 512 + h * 32 + col, valid);
  }
  cp_async_commit();

  cp_async_wait<1>();
  __syncthreads();

  const int q_base = warp * 16;
  const int r0 = q_base + groupID;
  const int r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  float4 q0_lo = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 q0_hi = make_float4(0.f, 0.f, 0.f, 0.f);
  if (r0_ok) {
    const float* qp = qkv + static_cast<int64_t>(sTok[r0]) * 768 + h * 32;
    q0_lo = *reinterpret_cast<const float4*>(qp + (t << 2));
    q0_hi = *reinterpret_cast<const float4*>(qp + 16 + (t << 2));
  }
  float4 q1_lo = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 q1_hi = make_float4(0.f, 0.f, 0.f, 0.f);
  if (r1_ok) {
    const float* qp = qkv + static_cast<int64_t>(sTok[r1]) * 768 + h * 32;
    q1_lo = *reinterpret_cast<const float4*>(qp + (t << 2));
    q1_hi = *reinterpret_cast<const float4*>(qp + 16 + (t << 2));
  }

  float q0_a[4][2];
  float q1_a[4][2];
  quad_transpose_4x4(q0_lo, t, q0_a[0][0], q0_a[0][1], q0_a[1][0], q0_a[1][1]);
  quad_transpose_4x4(q0_hi, t, q0_a[2][0], q0_a[2][1], q0_a[3][0], q0_a[3][1]);
  quad_transpose_4x4(q1_lo, t, q1_a[0][0], q1_a[0][1], q1_a[1][0], q1_a[1][1]);
  quad_transpose_4x4(q1_hi, t, q1_a[2][0], q1_a[2][1], q1_a[3][0], q1_a[3][1]);

  float S[kNTiles][4];
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
  }

  const uint32_t ldm_row_off = lane & 7;
  const uint32_t ldm_col_off = ((lane >> 3) & 1) << 2;

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(q0_a[ks][0], q1_a[ks][0], q0_a[ks][1], q1_a[ks][1],
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const uint32_t n_off = nt << 3;
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u,
                  smem_addr(&uK.sK[swiz32(n_off + ldm_row_off, k_off + ldm_col_off)]));
      mma_m16n8k8_presplit_a<kMode>(
          S[nt][0], S[nt][1], S[nt][2], S[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  float rmax0 = -INFINITY;
  float rmax1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1);
    const int c1 = c0 + 1;
    const bool ok0 = (c0 < L);
    const bool ok1 = (c1 < L);
    const float b0 = ok0 ? sBiasLog2[c0] : 0.0f;
    const float b1 = ok1 ? sBiasLog2[c1] : 0.0f;
    S[nt][0] = ok0 ? __fmaf_rn(S[nt][0], kScaleLog2E, b0) : -INFINITY;
    S[nt][1] = ok1 ? __fmaf_rn(S[nt][1], kScaleLog2E, b1) : -INFINITY;
    S[nt][2] = ok0 ? __fmaf_rn(S[nt][2], kScaleLog2E, b0) : -INFINITY;
    S[nt][3] = ok1 ? __fmaf_rn(S[nt][3], kScaleLog2E, b1) : -INFINITY;
    rmax0 = fmaxf(rmax0, fmaxf(S[nt][0], S[nt][1]));
    rmax1 = fmaxf(rmax1, fmaxf(S[nt][2], S[nt][3]));
  }
  rmax0 = quad_reduce_max(rmax0);
  rmax1 = quad_reduce_max(rmax1);

  float rsum0 = 0.0f;
  float rsum1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1);
    const int c1 = c0 + 1;
    const bool ok0 = (c0 < L);
    const bool ok1 = (c1 < L);
    const float e0 = (r0_ok && ok0) ? ex2_approx(__fsub_rn(S[nt][0], rmax0)) : 0.0f;
    const float e1 = (r0_ok && ok1) ? ex2_approx(__fsub_rn(S[nt][1], rmax0)) : 0.0f;
    const float e2 = (r1_ok && ok0) ? ex2_approx(__fsub_rn(S[nt][2], rmax1)) : 0.0f;
    const float e3 = (r1_ok && ok1) ? ex2_approx(__fsub_rn(S[nt][3], rmax1)) : 0.0f;
    S[nt][0] = e0; S[nt][1] = e1; S[nt][2] = e2; S[nt][3] = e3;
    rsum0 = __fadd_rn(rsum0, __fadd_rn(e0, e1));
    rsum1 = __fadd_rn(rsum1, __fadd_rn(e2, e3));
  }
  rsum0 = quad_reduce_sum(rsum0);
  rsum1 = quad_reduce_sum(rsum1);
  const float inv0 = r0_ok ? __fdiv_rn(1.0f, rsum0) : 0.0f;
  const float inv1 = r1_ok ? __fdiv_rn(1.0f, rsum1) : 0.0f;

  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    S[nt][0] = __fmul_rn(S[nt][0], inv0);
    S[nt][1] = __fmul_rn(S[nt][1], inv0);
    S[nt][2] = __fmul_rn(S[nt][2], inv1);
    S[nt][3] = __fmul_rn(S[nt][3], inv1);
  }

  cp_async_wait<0>();
  __syncthreads();

  // Stage P through dead uK.sPFlat -> 1D TMA Bulk Store
  #pragma unroll
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      const int n_rows = min(kStageRows, L - blk);
      float* gmem_dst = P + p_head_base + static_cast<int64_t>(blk) * L;
      const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
      if (q_base >= blk && q_base < blk + kStageRows) {
        const int lr0 = r0 - blk;
        const int lr1 = r1 - blk;
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int c0 = (nt << 3) + (t << 1);
          const int c1 = c0 + 1;
          if (r0_ok) {
            if (c0 < L) uK.sPFlat[pad + lr0 * L + c0] = S[nt][0];
            if (c1 < L) uK.sPFlat[pad + lr0 * L + c1] = S[nt][1];
          }
          if (r1_ok) {
            if (c0 < L) uK.sPFlat[pad + lr1 * L + c0] = S[nt][2];
            if (c1 < L) uK.sPFlat[pad + lr1 * L + c1] = S[nt][3];
          }
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      if (tid == 0) {
        tma_issue_store_unaligned(gmem_dst, uK.sPFlat, n_rows * L);
      }
      if (blk + kStageRows < L) {
        if (tid == 0) tma_store_wait_read<0>();
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
  }

  // Compute O = P @ V directly from registers (overlaps 100% with the last 1D TMA Bulk Store!)
  float O[4][4] = {
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  #pragma unroll
  for (int kt = 0; kt < kNTiles; ++kt) {
    const uint32_t k_off = kt << 3;
    float pa0, pa1, pa2, pa3;
    frag_d_to_a(S[kt][0], S[kt][1], S[kt][2], S[kt][3], lane, pa0, pa1, pa2, pa3);
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(pa0, pa1, pa2, pa3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = dt << 3;
      const float b0 = sV[swiz32(k_off + t,     d_off + groupID)];
      const float b1 = sV[swiz32(k_off + t + 4, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          O[dt][0], O[dt][1], O[dt][2], O[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  // Coalesced 128B streaming flush of O through dead sV (still overlaps with last P TMA store!)
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sV[swiz32(r0, c)]) = make_float2(O[dt][0], O[dt][1]);
    *reinterpret_cast<float2*>(&sV[swiz32(r1, c)]) = make_float2(O[dt][2], O[dt][3]);
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(sV, sTok, out, 256, static_cast<int64_t>(h) * 32, L, tid);

  if (tid == 0) tma_store_wait_read<0>();
}

// =============================================================================
// 1B. SM120a 8-warp 1-shot Swizzled ldmatrix_x4 Forward Kernel for w128 (0 spills!)
// =============================================================================
template <int kMode>
__device__ __forceinline__ void attn_fwd_w128_impl(
    const float* __restrict__ qkv,
    const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out,
    float* __restrict__ P,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kMaxW = 128;
  constexpr int kWarps = 8;
  constexpr int kThreads = 256;
  constexpr int kNTiles = 16;
  constexpr int kStageRows = 32;

  union SharedKV {
    float sK[kMaxW * 32];
    float sPStage[kStageRows * kMaxW];
  };
  alignas(16) __shared__ SharedKV uK;
  alignas(16) __shared__ float sV[kMaxW * 32];
  alignas(16) __shared__ float sO[kStageRows * 32];
  __shared__ int32_t sTok[kMaxW];
  __shared__ float sBiasLog2[kMaxW];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  {
    const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
    if (q_off < 0 || q_off * 8 + static_cast<int64_t>(h + 1) * L * L > total_p_elems) return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) { sTok[0] = c; sBiasLog2[0] = 0.0f; }
      else {
        const int e = csr_edges[row_start + tid - 1];
        sTok[tid] = n_nodes + e;
        sBiasLog2[tid] = __fmul_rn(log_cutoff[e], kLog2E);
      }
    } else { sTok[tid] = -1; sBiasLog2[tid] = 0.0f; }
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    cp_async_cg_16_pred(&uK.sK[swiz32(row, col)], qkv + tok * 768 + 256 + h * 32 + col, valid);
  }
  cp_async_commit();
  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    cp_async_cg_16_pred(&sV[swiz32(row, col)], qkv + tok * 768 + 512 + h * 32 + col, valid);
  }
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();

  const int q_base = warp * 16;
  const int r0 = q_base + groupID;
  const int r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  float S[kNTiles][4];
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    S[nt][0] = 0.f; S[nt][1] = 0.f; S[nt][2] = 0.f; S[nt][3] = 0.f;
  }

  const uint32_t ldm_row_off = lane & 7;
  const uint32_t ldm_col_off = ((lane >> 3) & 1) << 2;

  auto run_qkt_half = [&](int ks_base, const float4& q0_v, const float4& q1_v) {
    float q0_0, q0_1, q0_2, q0_3;
    float q1_0, q1_1, q1_2, q1_3;
    quad_transpose_4x4(q0_v, t, q0_0, q0_1, q0_2, q0_3);
    quad_transpose_4x4(q1_v, t, q1_0, q1_1, q1_2, q1_3);
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t k_off = static_cast<uint32_t>(ks_base + sub) << 3;
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(sub == 0 ? q0_0 : q0_2, sub == 0 ? q1_0 : q1_2,
                         sub == 0 ? q0_1 : q0_3, sub == 0 ? q1_1 : q1_3,
                         a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const uint32_t n_off = nt << 3;
        uint32_t b0_u, b1_u;
        ldmatrix_x2(b0_u, b1_u, smem_addr(&uK.sK[swiz32(n_off + ldm_row_off, k_off + ldm_col_off)]));
        mma_m16n8k8_presplit_a<kMode>(
            S[nt][0], S[nt][1], S[nt][2], S[nt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
            __uint_as_float(b0_u), __uint_as_float(b1_u));
      }
    }
  };
  {
    float4 q0_v = make_float4(0.f, 0.f, 0.f, 0.f), q1_v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0_ok) q0_v = *reinterpret_cast<const float4*>(qkv + static_cast<int64_t>(sTok[r0]) * 768 + h * 32 + (t << 2));
    if (r1_ok) q1_v = *reinterpret_cast<const float4*>(qkv + static_cast<int64_t>(sTok[r1]) * 768 + h * 32 + (t << 2));
    run_qkt_half(0, q0_v, q1_v);
  }
  {
    float4 q0_v = make_float4(0.f, 0.f, 0.f, 0.f), q1_v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0_ok) q0_v = *reinterpret_cast<const float4*>(qkv + static_cast<int64_t>(sTok[r0]) * 768 + h * 32 + 16 + (t << 2));
    if (r1_ok) q1_v = *reinterpret_cast<const float4*>(qkv + static_cast<int64_t>(sTok[r1]) * 768 + h * 32 + 16 + (t << 2));
    run_qkt_half(2, q0_v, q1_v);
  }

  float rmax0 = -INFINITY, rmax1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const bool ok0 = (c0 < L), ok1 = (c1 < L);
    const float b0 = ok0 ? sBiasLog2[c0] : 0.0f, b1 = ok1 ? sBiasLog2[c1] : 0.0f;
    S[nt][0] = ok0 ? __fmaf_rn(S[nt][0], kScaleLog2E, b0) : -INFINITY;
    S[nt][1] = ok1 ? __fmaf_rn(S[nt][1], kScaleLog2E, b1) : -INFINITY;
    S[nt][2] = ok0 ? __fmaf_rn(S[nt][2], kScaleLog2E, b0) : -INFINITY;
    S[nt][3] = ok1 ? __fmaf_rn(S[nt][3], kScaleLog2E, b1) : -INFINITY;
    rmax0 = fmaxf(rmax0, fmaxf(S[nt][0], S[nt][1]));
    rmax1 = fmaxf(rmax1, fmaxf(S[nt][2], S[nt][3]));
  }
  rmax0 = quad_reduce_max(rmax0);
  rmax1 = quad_reduce_max(rmax1);

  float rsum0 = 0.0f, rsum1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const bool ok0 = (c0 < L), ok1 = (c1 < L);
    const float e0 = (r0_ok && ok0) ? ex2_approx(__fsub_rn(S[nt][0], rmax0)) : 0.0f;
    const float e1 = (r0_ok && ok1) ? ex2_approx(__fsub_rn(S[nt][1], rmax0)) : 0.0f;
    const float e2 = (r1_ok && ok0) ? ex2_approx(__fsub_rn(S[nt][2], rmax1)) : 0.0f;
    const float e3 = (r1_ok && ok1) ? ex2_approx(__fsub_rn(S[nt][3], rmax1)) : 0.0f;
    S[nt][0] = e0; S[nt][1] = e1; S[nt][2] = e2; S[nt][3] = e3;
    rsum0 = __fadd_rn(rsum0, __fadd_rn(e0, e1));
    rsum1 = __fadd_rn(rsum1, __fadd_rn(e2, e3));
  }
  rsum0 = quad_reduce_sum(rsum0);
  rsum1 = quad_reduce_sum(rsum1);
  const float inv0 = r0_ok ? __fdiv_rn(1.0f, rsum0) : 0.0f;
  const float inv1 = r1_ok ? __fdiv_rn(1.0f, rsum1) : 0.0f;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    S[nt][0] = __fmul_rn(S[nt][0], inv0); S[nt][1] = __fmul_rn(S[nt][1], inv0);
    S[nt][2] = __fmul_rn(S[nt][2], inv1); S[nt][3] = __fmul_rn(S[nt][3], inv1);
  }

  cp_async_wait<0>();
  __syncthreads();

  const int64_t p_head_base = static_cast<int64_t>(quad_ptr[c]) * 8 + static_cast<int64_t>(h) * L * L;
  const uint32_t ldm_a_row = lane & 15;
  const uint32_t ldm_a_col = (lane >> 4) << 2;
  #pragma unroll 1
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      if (q_base >= blk && q_base < blk + kStageRows) {
        const uint32_t lr0 = static_cast<uint32_t>(r0 - blk);
        const uint32_t lr1 = static_cast<uint32_t>(r1 - blk);
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const uint32_t c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
          uK.sPStage[swiz128(lr0, c0)] = S[nt][0];
          uK.sPStage[swiz128(lr0, c1)] = S[nt][1];
          uK.sPStage[swiz128(lr1, c0)] = S[nt][2];
          uK.sPStage[swiz128(lr1, c1)] = S[nt][3];
        }
      }
      __syncthreads();
      flush_rows_to_global<128, kStageRows, kWarps, true>(uK.sPStage, P, p_head_base, blk, L, warp, lane);
      if (q_base >= blk && q_base < blk + kStageRows) {
        const uint32_t lr_base = static_cast<uint32_t>(q_base - blk);
        const uint32_t lr0 = static_cast<uint32_t>(r0 - blk);
        const uint32_t lr1 = static_cast<uint32_t>(r1 - blk);
        #pragma unroll 1
        for (int dh = 0; dh < 2; ++dh) {
          float O[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
          #pragma unroll 1
          for (int kt = 0; kt < kNTiles; ++kt) {
            const uint32_t k_off = kt << 3;
            uint32_t a0_u, a1_u, a2_u, a3_u;
            ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&uK.sPStage[swiz128(lr_base + ldm_a_row, k_off + ldm_a_col)]));
            uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
            presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                               __uint_as_float(a2_u), __uint_as_float(a3_u),
                               a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
              const uint32_t d_off = static_cast<uint32_t>((dh * 2 + dt) << 3);
              const float b0 = sV[swiz32(k_off + t, d_off + groupID)];
              const float b1 = sV[swiz32(k_off + t + 4, d_off + groupID)];
              mma_m16n8k8_presplit_a<kMode>(
                  O[dt][0], O[dt][1], O[dt][2], O[dt][3],
                  a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
            }
          }
          #pragma unroll
          for (int dt = 0; dt < 2; ++dt) {
            const uint32_t c = static_cast<uint32_t>((dh * 2 + dt) << 3) + (t << 1);
            *reinterpret_cast<float2*>(&sO[swiz32(lr0, c)]) = make_float2(O[dt][0], O[dt][1]);
            *reinterpret_cast<float2*>(&sO[swiz32(lr1, c)]) = make_float2(O[dt][2], O[dt][3]);
          }
        }
      }
      __syncthreads();
      {
        const uint32_t row = tid >> 3;
        const uint32_t col = (tid & 7) << 2;
        const int gr = blk + static_cast<int>(row);
        if (gr < L) {
          const float4 v = *reinterpret_cast<const float4*>(&sO[swiz32(row, col)]);
          st_global_cs_f4(out + (static_cast<int64_t>(sTok[gr]) * 8 + h) * 32 + col, v);
        }
      }
      if (blk + kStageRows < L) __syncthreads();
    }
  }
}

// =============================================================================
// 2A. SM120a 5-Stage Full-Overlap 1D-TMA B1 Kernel for w32 (2 warps, 64 threads)
// =============================================================================
template <bool kSaveB2, int kMode>
__device__ __forceinline__ void attn_b1_w32_impl(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kMaxW = 32;
  constexpr int kThreads = 64;
  constexpr int kNTiles = 4;

  union SharedKV {
    float sKV[kMaxW * 32];
    float sDPFlat[kMaxW * kMaxW + 4];
  };
  alignas(16) __shared__ SharedKV uKV;
  alignas(16) __shared__ float sQG[kMaxW * 32];
  alignas(16) __shared__ float sFlat[kMaxW * kMaxW + 4];
  __shared__ int32_t sTok[kMaxW];
  alignas(8) __shared__ uint64_t mbar;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const float* p_src = P + p_head_base;
  const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_src)) >> 2) & 3u;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  // Stage 1: Kick off 1D TMA Bulk Load of entire P[L*L] immediately!
  if (tid == 0) {
    mbarrier_init(&mbar, 1);
    tma_issue_load_unaligned(sFlat, p_src, L * L, &mbar);
  }
  if (tid < kMaxW) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    const uint32_t dst_idx = swiz32(row, col);
    cp_async_cg_16_pred(&uKV.sKV[dst_idx], qkv + tok * 768 + 512 + h * 32 + col, valid);
    cp_async_cg_16_pred(&sQG[dst_idx], grad_out + (tok * 8 + h) * 32 + col, valid);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int q_base = warp * 16;
  const int r0 = q_base + groupID;
  const int r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  // dP = sG @ sV^T (overlaps with 1D TMA P load!)
  float dP[kNTiles][4];
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    dP[nt][0] = 0.f; dP[nt][1] = 0.f; dP[nt][2] = 0.f; dP[nt][3] = 0.f;
  }

  const uint32_t ldm_a_row = lane & 15;
  const uint32_t ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7;
  const uint32_t ldm_b_col = ((lane >> 3) & 1) << 2;

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0_u, a1_u, a2_u, a3_u;
    ldmatrix_x4(a0_u, a1_u, a2_u, a3_u,
                smem_addr(&sQG[swiz32(q_base + ldm_a_row, k_off + ldm_a_col)]));
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                       __uint_as_float(a2_u), __uint_as_float(a3_u),
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const uint32_t n_off = nt << 3;
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u,
                  smem_addr(&uKV.sKV[swiz32(n_off + ldm_b_row, k_off + ldm_b_col)]));
      mma_m16n8k8_presplit_a<kMode>(
          dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  if (tid == 0) mbarrier_wait_parity(&mbar, 0);
  __syncthreads();

  // Stage 2: If kSaveB2, flush dP_out via 1D TMA Bulk Store using dead uKV.sDPFlat
  if constexpr (kSaveB2) {
    float* gmem_dst = dP_out + p_head_base;
    const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
      if (r0_ok) {
        if (c0 < L) uKV.sDPFlat[pad + r0 * L + c0] = dP[nt][0];
        if (c1 < L) uKV.sDPFlat[pad + r0 * L + c1] = dP[nt][1];
      }
      if (r1_ok) {
        if (c0 < L) uKV.sDPFlat[pad + r1 * L + c0] = dP[nt][2];
        if (c1 < L) uKV.sDPFlat[pad + r1 * L + c1] = dP[nt][3];
      }
    }
    fence_proxy_async_cta();
    __syncthreads();
    if (tid == 0) {
      tma_issue_store_unaligned(gmem_dst, uKV.sDPFlat, L * L);
      tma_store_wait_read<0>();
    }
    __syncthreads();
  }

  // Stage 3: Kick off sK cp.async early into dead uKV.sKV!
  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    cp_async_cg_16_pred(&uKV.sKV[swiz32(row, col)], qkv + tok * 768 + 256 + h * 32 + col, valid);
  }
  cp_async_commit();

  // Compute D & dL (overlaps with sK cp.async!)
  float D0 = 0.0f, D1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    D0 = __fmaf_rn(p0, dP[nt][0], D0);
    D0 = __fmaf_rn(p1, dP[nt][1], D0);
    D1 = __fmaf_rn(p2, dP[nt][2], D1);
    D1 = __fmaf_rn(p3, dP[nt][3], D1);
  }
  D0 = quad_reduce_sum(D0);
  D1 = quad_reduce_sum(D1);

  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    dP[nt][0] = __fmul_rn(p0, __fsub_rn(dP[nt][0], D0));
    dP[nt][1] = __fmul_rn(p1, __fsub_rn(dP[nt][1], D0));
    dP[nt][2] = __fmul_rn(p2, __fsub_rn(dP[nt][2], D1));
    dP[nt][3] = __fmul_rn(p3, __fsub_rn(dP[nt][3], D1));
  }

  // Compute dV = sP^T @ sG (overlaps with sK cp.async!)
  float dV[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  const int j_base = warp * 16;
  const int j0 = j_base + groupID;
  const int j1 = j_base + groupID + 8;
  const bool j0_ok = (j0 < L);
  const bool j1_ok = (j1 < L);
  #pragma unroll 1
  for (int kt = 0; kt < kNTiles; ++kt) {
    const int i0 = (kt << 3) + t, i1 = i0 + 4;
    const float a0 = (i0 < L && j0_ok) ? sFlat[pad_p + i0 * L + j0] : 0.0f;
    const float a1 = (i0 < L && j1_ok) ? sFlat[pad_p + i0 * L + j1] : 0.0f;
    const float a2 = (i1 < L && j0_ok) ? sFlat[pad_p + i1 * L + j0] : 0.0f;
    const float a3 = (i1 < L && j1_ok) ? sFlat[pad_p + i1 * L + j1] : 0.0f;
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = dt << 3;
      const float b0 = sQG[swiz32(i0, d_off + groupID)];
      const float b1 = sQG[swiz32(i1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dV[dt][0], dV[dt][1], dV[dt][2], dV[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  // Coalesced 128B flush of dV via dead sQG
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(j0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sQG[swiz32(j1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(sQG, sTok, dqkv, 768, 512 + static_cast<int64_t>(h) * 32, L, tid);
  __syncthreads();

  // Stage 4: Load sQ into sQG, write dL into sFlat (swiz32 when !kSaveB2!)
  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    cp_async_cg_16_pred(&sQG[swiz32(row, col)], qkv + tok * 768 + h * 32 + col, valid);
  }
  cp_async_commit();

  float* dl_dst = kSaveB2 ? (dL_out + p_head_base) : nullptr;
  const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    if constexpr (kSaveB2) {
      if (r0_ok) {
        if (c0 < L) sFlat[pad_dl + r0 * L + c0] = dP[nt][0];
        if (c1 < L) sFlat[pad_dl + r0 * L + c1] = dP[nt][1];
      }
      if (r1_ok) {
        if (c0 < L) sFlat[pad_dl + r1 * L + c0] = dP[nt][2];
        if (c1 < L) sFlat[pad_dl + r1 * L + c1] = dP[nt][3];
      }
    } else {
      sFlat[swiz32(r0, c0)] = (r0_ok && c0 < L) ? dP[nt][0] : 0.0f;
      sFlat[swiz32(r0, c1)] = (r0_ok && c1 < L) ? dP[nt][1] : 0.0f;
      sFlat[swiz32(r1, c0)] = (r1_ok && c0 < L) ? dP[nt][2] : 0.0f;
      sFlat[swiz32(r1, c1)] = (r1_ok && c1 < L) ? dP[nt][3] : 0.0f;
    }
  }
  if constexpr (kSaveB2) fence_proxy_async_cta();
  cp_async_wait<1>();
  __syncthreads();

  if constexpr (kSaveB2) {
    if (tid == 0) tma_issue_store_unaligned(dl_dst, sFlat, L * L);
    __syncthreads();
  }

  // dQ = sFlat @ sK * kInvDivisor (overlaps with sQ load and dL_out TMA store!)
  float dQ[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < kNTiles; ++kt) {
    const int k0 = (kt << 3) + t, k1 = k0 + 4;
    float a0, a1, a2, a3;
    if constexpr (kSaveB2) {
      a0 = (r0_ok && k0 < L) ? sFlat[pad_dl + r0 * L + k0] : 0.0f;
      a1 = (r1_ok && k0 < L) ? sFlat[pad_dl + r1 * L + k0] : 0.0f;
      a2 = (r0_ok && k1 < L) ? sFlat[pad_dl + r0 * L + k1] : 0.0f;
      a3 = (r1_ok && k1 < L) ? sFlat[pad_dl + r1 * L + k1] : 0.0f;
    } else {
      a0 = sFlat[swiz32(r0, k0)];
      a1 = sFlat[swiz32(r1, k0)];
      a2 = sFlat[swiz32(r0, k1)];
      a3 = sFlat[swiz32(r1, k1)];
    }
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = dt << 3;
      const float b0 = uKV.sKV[swiz32(k0, d_off + groupID)];
      const float b1 = uKV.sKV[swiz32(k1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dQ[dt][0], dQ[dt][1], dQ[dt][2], dQ[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  // Coalesced 128B flush of dQ via dead uKV.sKV
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r0, c)]) = make_float2(
        __fmul_rn(dQ[dt][0], kInvDivisor), __fmul_rn(dQ[dt][1], kInvDivisor));
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r1, c)]) = make_float2(
        __fmul_rn(dQ[dt][2], kInvDivisor), __fmul_rn(dQ[dt][3], kInvDivisor));
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(uKV.sKV, sTok, dqkv, 768, static_cast<int64_t>(h) * 32, L, tid);

  // Stage 5: dK = sFlat^T @ sQ * kInvDivisor
  float dK[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < kNTiles; ++kt) {
    const int i0 = (kt << 3) + t, i1 = i0 + 4;
    float a0, a1, a2, a3;
    if constexpr (kSaveB2) {
      a0 = (i0 < L && j0_ok) ? sFlat[pad_dl + i0 * L + j0] : 0.0f;
      a1 = (i0 < L && j1_ok) ? sFlat[pad_dl + i0 * L + j1] : 0.0f;
      a2 = (i1 < L && j0_ok) ? sFlat[pad_dl + i1 * L + j0] : 0.0f;
      a3 = (i1 < L && j1_ok) ? sFlat[pad_dl + i1 * L + j1] : 0.0f;
    } else {
      a0 = sFlat[swiz32(i0, j0)];
      a1 = sFlat[swiz32(i0, j1)];
      a2 = sFlat[swiz32(i1, j0)];
      a3 = sFlat[swiz32(i1, j1)];
    }
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = dt << 3;
      const float b0 = sQG[swiz32(i0, d_off + groupID)];
      const float b1 = sQG[swiz32(i1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dK[dt][0], dK[dt][1], dK[dt][2], dK[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  __syncthreads();
  // Stage dK into dead sQG + 2-way parallel d_bias8 into dead uKV.sKV
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(j0, c)]) = make_float2(
        __fmul_rn(dK[dt][0], kInvDivisor), __fmul_rn(dK[dt][1], kInvDivisor));
    *reinterpret_cast<float2*>(&sQG[swiz32(j1, c)]) = make_float2(
        __fmul_rn(dK[dt][2], kInvDivisor), __fmul_rn(dK[dt][3], kInvDivisor));
  }
  {
    const int bj = tid & 31;
    const int part = tid >> 5;
    float pacc = 0.0f;
    if (bj >= 1 && bj < L) {
      for (int i = part; i < L; i += 2) {
        pacc = __fadd_rn(pacc, kSaveB2 ? sFlat[pad_dl + i * L + bj] : sFlat[swiz32(i, bj)]);
      }
    }
    uKV.sKV[part * 32 + bj] = pacc;
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(sQG, sTok, dqkv, 768, 256 + static_cast<int64_t>(h) * 32, L, tid);
  if (tid >= 1 && tid < L && tid < kMaxW && d_bias8 != nullptr) {
    const float acc = __fadd_rn(uKV.sKV[tid], uKV.sKV[32 + tid]);
    const int edge = sTok[tid] - n_nodes;
    d_bias8[static_cast<int64_t>(edge) * 8 + h] = acc;
  }

  if constexpr (kSaveB2) {
    if (tid == 0) tma_store_wait_read<0>();
  }
}

// =============================================================================
// 2B. SM120a 8-Warp (256-thread, 4x2 grid) 1D-TMA B1 Kernel for w64 (2 CTAs/SM = 16 warps/SM)
// =============================================================================
template <bool kSaveB2, int kMode>
__device__ __forceinline__ void attn_b1_w64_v5_impl(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  constexpr int kMaxW = 64;
  constexpr int kThreads = 256;
  constexpr int kStageRows = 32;

  union SharedKV {
    float sKV[kMaxW * 32];
    float sDPFlat[kSaveB2 ? (kStageRows * kMaxW + 4) : 1];
  };
  alignas(16) __shared__ SharedKV uKV;
  alignas(16) __shared__ float sQG[kMaxW * 32];
  alignas(16) __shared__ float sFlat[kMaxW * kMaxW + 4];
  alignas(16) __shared__ float sD[kMaxW][2];
  __shared__ int32_t sTok[kMaxW];
  alignas(8) __shared__ uint64_t mbar;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh >> 3);
  const int h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const float* p_src = P + p_head_base;
  const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_src)) >> 2) & 3u;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  // 4x2 warp grid: qw in 0..3 (16 rows), kw in 0..1 (32 cols in dP; 16 dims in dV/dQ/dK)
  const int qw = warp >> 1;
  const int kw = warp & 1;
  const int q_base = qw * 16;
  const int k_base = kw * 32;
  const int d_base = kw * 16;
  const int r0 = q_base + groupID;
  const int r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  // Stage 1: Kick off 1D TMA Bulk Load of entire P[L*L] immediately!
  if (tid == 0) {
    mbarrier_init(&mbar, 1);
    tma_issue_load_unaligned(sFlat, p_src, L * L, &mbar);
  }
  if (tid < kMaxW) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    const uint32_t dst_idx = swiz32(row, col);
    cp_async_cg_16_pred(&uKV.sKV[dst_idx], qkv + tok * 768 + 512 + h * 32 + col, valid);
    cp_async_cg_16_pred(&sQG[dst_idx], grad_out + (tok * 8 + h) * 32 + col, valid);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // Stage 2: dP = sG @ sV^T (each warp computes 16x32 tile -> only 16 regs/thread!)
  float dP[4][4] = {
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const uint32_t ldm_a_row = lane & 15;
  const uint32_t ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7;
  const uint32_t ldm_b_col = ((lane >> 3) & 1) << 2;

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0_u, a1_u, a2_u, a3_u;
    ldmatrix_x4(a0_u, a1_u, a2_u, a3_u,
                smem_addr(&sQG[swiz32(q_base + ldm_a_row, k_off + ldm_a_col)]));
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                       __uint_as_float(a2_u), __uint_as_float(a3_u),
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t n_off = static_cast<uint32_t>(k_base) + (nt << 3);
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u,
                  smem_addr(&uKV.sKV[swiz32(n_off + ldm_b_row, k_off + ldm_b_col)]));
      mma_m16n8k8_presplit_a<kMode>(
          dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  // Wait for 1D TMA P load & ensure sV in uKV.sKV is dead
  if (tid == 0) mbarrier_wait_parity(&mbar, 0);
  __syncthreads();

  // Stage 3: Either TMA-store dP_out (kSaveB2) OR immediately overlap sK cp.async (!kSaveB2)!
  if constexpr (kSaveB2) {
    #pragma unroll
    for (int blk = 0; blk < kMaxW; blk += kStageRows) {
      if (blk < L) {
        const int n_rows = min(kStageRows, L - blk);
        float* gmem_dst = dP_out + p_head_base + static_cast<int64_t>(blk) * L;
        const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
        if (q_base >= blk && q_base < blk + kStageRows) {
          const int lr0 = r0 - blk;
          const int lr1 = r1 - blk;
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
            if (r0_ok) {
              if (c0 < L) uKV.sDPFlat[pad + lr0 * L + c0] = dP[nt][0];
              if (c1 < L) uKV.sDPFlat[pad + lr0 * L + c1] = dP[nt][1];
            }
            if (r1_ok) {
              if (c0 < L) uKV.sDPFlat[pad + lr1 * L + c0] = dP[nt][2];
              if (c1 < L) uKV.sDPFlat[pad + lr1 * L + c1] = dP[nt][3];
            }
          }
        }
        fence_proxy_async_cta();
        __syncthreads();
        if (tid == 0) {
          tma_issue_store_unaligned(gmem_dst, uKV.sDPFlat, n_rows * L);
        }
        if (blk + kStageRows < L) {
          if (tid == 0) tma_store_wait_read<0>();
          __syncthreads();
        } else {
          __syncwarp();
        }
      }
    }
  } else {
    #pragma unroll
    for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
      const uint32_t row = idx >> 3;
      const uint32_t col = (idx & 7) << 2;
      const bool valid = (static_cast<int>(row) < L);
      const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
      cp_async_cg_16_pred(&uKV.sKV[swiz32(row, col)], qkv + tok * 768 + 256 + h * 32 + col, valid);
    }
    cp_async_commit();
  }

  // Stage 4: Compute D (2-warp partial reduction via sD[64][2]) & dL in registers
  float pD0 = 0.0f, pD1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    pD0 = __fmaf_rn(p0, dP[nt][0], pD0);
    pD0 = __fmaf_rn(p1, dP[nt][1], pD0);
    pD1 = __fmaf_rn(p2, dP[nt][2], pD1);
    pD1 = __fmaf_rn(p3, dP[nt][3], pD1);
  }
  pD0 = quad_reduce_sum(pD0);
  pD1 = quad_reduce_sum(pD1);
  if (t == 0) {
    sD[r0][kw] = pD0;
    sD[r1][kw] = pD1;
  }
  __syncthreads();

  const float D0 = __fadd_rn(sD[r0][0], sD[r0][1]);
  const float D1 = __fadd_rn(sD[r1][0], sD[r1][1]);
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    dP[nt][0] = __fmul_rn(p0, __fsub_rn(dP[nt][0], D0));
    dP[nt][1] = __fmul_rn(p1, __fsub_rn(dP[nt][1], D0));
    dP[nt][2] = __fmul_rn(p2, __fsub_rn(dP[nt][2], D1));
    dP[nt][3] = __fmul_rn(p3, __fsub_rn(dP[nt][3], D1));
  }

  // Stage 5: Compute dV = P^T @ sG (8 warps, 4x2 grid -> only 8 regs/thread!)
  float dV[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int i0 = (kt << 3) + t, i1 = i0 + 4;
    const float a0 = (i0 < L && r0_ok) ? sFlat[pad_p + i0 * L + r0] : 0.0f;
    const float a1 = (i0 < L && r1_ok) ? sFlat[pad_p + i0 * L + r1] : 0.0f;
    const float a2 = (i1 < L && r0_ok) ? sFlat[pad_p + i1 * L + r0] : 0.0f;
    const float a3 = (i1 < L && r1_ok) ? sFlat[pad_p + i1 * L + r1] : 0.0f;
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const uint32_t d_off = static_cast<uint32_t>(d_base) + (dt << 3);
      const float b0 = sQG[swiz32(i0, d_off + groupID)];
      const float b1 = sQG[swiz32(i1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dV[dt][0], dV[dt][1], dV[dt][2], dV[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  // Coalesced 128B flush of dV through dead sQG
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(r0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sQG[swiz32(r1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(sQG, sTok, dqkv, 768, 512 + static_cast<int64_t>(h) * 32, L, tid);

  // Stage 6: Wait for dP_out TMA store (if kSaveB2), load sK (if kSaveB2) & sQ, write dL to sFlat!
  if constexpr (kSaveB2) {
    if (tid == 0) tma_store_wait_read<0>();
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < kMaxW * 8; idx += kThreads) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    const uint32_t dst_idx = swiz32(row, col);
    if constexpr (kSaveB2) {
      cp_async_cg_16_pred(&uKV.sKV[dst_idx], qkv + tok * 768 + 256 + h * 32 + col, valid);
    }
    cp_async_cg_16_pred(&sQG[dst_idx], qkv + tok * 768 + h * 32 + col, valid);
  }
  cp_async_commit();

  float* dl_dst = kSaveB2 ? (dL_out + p_head_base) : nullptr;
  const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    if constexpr (kSaveB2) {
      if (r0_ok) {
        if (c0 < L) sFlat[pad_dl + r0 * L + c0] = dP[nt][0];
        if (c1 < L) sFlat[pad_dl + r0 * L + c1] = dP[nt][1];
      }
      if (r1_ok) {
        if (c0 < L) sFlat[pad_dl + r1 * L + c0] = dP[nt][2];
        if (c1 < L) sFlat[pad_dl + r1 * L + c1] = dP[nt][3];
      }
    } else {
      sFlat[swiz64(r0, c0)] = (r0_ok && c0 < L) ? dP[nt][0] : 0.0f;
      sFlat[swiz64(r0, c1)] = (r0_ok && c1 < L) ? dP[nt][1] : 0.0f;
      sFlat[swiz64(r1, c0)] = (r1_ok && c0 < L) ? dP[nt][2] : 0.0f;
      sFlat[swiz64(r1, c1)] = (r1_ok && c1 < L) ? dP[nt][3] : 0.0f;
    }
  }
  if constexpr (kSaveB2) {
    fence_proxy_async_cta();
    cp_async_wait<0>();
  } else {
    cp_async_wait<1>();
  }
  __syncthreads();

  if constexpr (kSaveB2) {
    if (tid == 0) tma_issue_store_unaligned(dl_dst, sFlat, L * L);
    __syncthreads();
  }

  // Stage 7: Compute dQ = sFlat @ sK * kInvDivisor (overlaps sQ load & dL TMA store!)
  float dQ[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int k0 = (kt << 3) + t, k1 = k0 + 4;
    float a0, a1, a2, a3;
    if constexpr (kSaveB2) {
      a0 = (r0_ok && k0 < L) ? sFlat[pad_dl + r0 * L + k0] : 0.0f;
      a1 = (r1_ok && k0 < L) ? sFlat[pad_dl + r1 * L + k0] : 0.0f;
      a2 = (r0_ok && k1 < L) ? sFlat[pad_dl + r0 * L + k1] : 0.0f;
      a3 = (r1_ok && k1 < L) ? sFlat[pad_dl + r1 * L + k1] : 0.0f;
    } else {
      a0 = sFlat[swiz64(r0, k0)];
      a1 = sFlat[swiz64(r1, k0)];
      a2 = sFlat[swiz64(r0, k1)];
      a3 = sFlat[swiz64(r1, k1)];
    }
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const uint32_t d_off = static_cast<uint32_t>(d_base) + (dt << 3);
      const float b0 = uKV.sKV[swiz32(k0, d_off + groupID)];
      const float b1 = uKV.sKV[swiz32(k1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dQ[dt][0], dQ[dt][1], dQ[dt][2], dQ[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  if constexpr (!kSaveB2) cp_async_wait<0>();
  __syncthreads();

  // Coalesced 128B flush of dQ through dead uKV.sKV
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r0, c)]) = make_float2(
        __fmul_rn(dQ[dt][0], kInvDivisor), __fmul_rn(dQ[dt][1], kInvDivisor));
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r1, c)]) = make_float2(
        __fmul_rn(dQ[dt][2], kInvDivisor), __fmul_rn(dQ[dt][3], kInvDivisor));
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(uKV.sKV, sTok, dqkv, 768, static_cast<int64_t>(h) * 32, L, tid);

  // Stage 8: Compute dK = sFlat^T @ sQ * kInvDivisor
  float dK[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int i0 = (kt << 3) + t, i1 = i0 + 4;
    float a0, a1, a2, a3;
    if constexpr (kSaveB2) {
      a0 = (i0 < L && r0_ok) ? sFlat[pad_dl + i0 * L + r0] : 0.0f;
      a1 = (i0 < L && r1_ok) ? sFlat[pad_dl + i0 * L + r1] : 0.0f;
      a2 = (i1 < L && r0_ok) ? sFlat[pad_dl + i1 * L + r0] : 0.0f;
      a3 = (i1 < L && r1_ok) ? sFlat[pad_dl + i1 * L + r1] : 0.0f;
    } else {
      a0 = sFlat[swiz64(i0, r0)];
      a1 = sFlat[swiz64(i0, r1)];
      a2 = sFlat[swiz64(i1, r0)];
      a3 = sFlat[swiz64(i1, r1)];
    }
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const uint32_t d_off = static_cast<uint32_t>(d_base) + (dt << 3);
      const float b0 = sQG[swiz32(i0, d_off + groupID)];
      const float b1 = sQG[swiz32(i1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dK[dt][0], dK[dt][1], dK[dt][2], dK[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }

  __syncthreads();
  // Stage dK into dead sQG + 4-way parallel d_bias8 into dead uKV.sKV
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(r0, c)]) = make_float2(
        __fmul_rn(dK[dt][0], kInvDivisor), __fmul_rn(dK[dt][1], kInvDivisor));
    *reinterpret_cast<float2*>(&sQG[swiz32(r1, c)]) = make_float2(
        __fmul_rn(dK[dt][2], kInvDivisor), __fmul_rn(dK[dt][3], kInvDivisor));
  }
  {
    const int bj = tid & 63;
    const int part = tid >> 6;
    float pacc = 0.0f;
    if (bj >= 1 && bj < L) {
      for (int i = part; i < L; i += 4) {
        pacc = __fadd_rn(pacc, kSaveB2 ? sFlat[pad_dl + i * L + bj] : sFlat[swiz64(i, bj)]);
      }
    }
    uKV.sKV[part * 64 + bj] = pacc;
  }
  __syncthreads();
  flush_tok32_cs<kMaxW, kThreads>(sQG, sTok, dqkv, 768, 256 + static_cast<int64_t>(h) * 32, L, tid);
  if (tid >= 1 && tid < L && tid < kMaxW && d_bias8 != nullptr) {
    const float acc = __fadd_rn(
        __fadd_rn(uKV.sKV[tid], uKV.sKV[64 + tid]),
        __fadd_rn(uKV.sKV[128 + tid], uKV.sKV[192 + tid]));
    const int edge = sTok[tid] - n_nodes;
    d_bias8[static_cast<int64_t>(edge) * 8 + h] = acc;
  }

  if constexpr (kSaveB2) {
    if (tid == 0) tma_store_wait_read<0>();
  }
}

// =============================================================================
// 3. SM120a 1D-TMA Tensor-Core B1 Kernel for w128 (8 warps, 45.0 KB SMEM -> 2 CTAs/SM, 0 spills!)
// =============================================================================
template <bool kSaveB2, int kMode>
__device__ __forceinline__ void attn_b1_w128_impl(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv,
    float* __restrict__ d_bias8,
    float* __restrict__ dP_out,
    float* __restrict__ dL_out,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems) {
  alignas(16) __shared__ float sV[128 * 32];
  alignas(16) __shared__ float sK[128 * 32];
  alignas(16) __shared__ float sBuf[16 * 128 + 4];
  alignas(16) __shared__ float sQG[16 * 32];
  alignas(16) __shared__ float sDQ[16 * 32];
  alignas(16) __shared__ float sD[16][8];
  __shared__ int32_t sTok[128];
  alignas(8) __shared__ uint64_t mbar;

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
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const int j_base = warp * 16;

  if (tid == 0) mbarrier_init(&mbar, 1);
  if (tid < 128) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const uint32_t row = idx >> 3;
    const uint32_t col = (idx & 7) << 2;
    const bool valid = (static_cast<int>(row) < L);
    const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
    const uint32_t dst_idx = swiz32(row, col);
    cp_async_cg_16_pred(&sV[dst_idx], qkv + tok * 768 + 512 + h * 32 + col, valid);
    cp_async_cg_16_pred(&sK[dst_idx], qkv + tok * 768 + 256 + h * 32 + col, valid);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float dK[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dV[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float bias_acc = 0.0f;

  const uint32_t ldm_a_row = lane & 15;
  const uint32_t ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7;
  const uint32_t ldm_b_col = ((lane >> 3) & 1) << 2;
  const int j0 = j_base + groupID;
  const int j1 = j_base + groupID + 8;
  const bool j0_ok = (j0 < L);
  const bool j1_ok = (j1 < L);

  uint32_t mbar_parity = 0;

  for (int q_base = 0; q_base < L; q_base += 16) {
    const int q_cnt = min(16, L - q_base);
    const float* p_slab = P + p_head_base + static_cast<int64_t>(q_base) * L;
    const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_slab)) >> 2) & 3u;

    if (tid == 0) tma_issue_load_unaligned(sBuf, p_slab, q_cnt * L, &mbar);
    if (tid < 16 * 8) {
      const uint32_t row = tid >> 3;
      const uint32_t col = (tid & 7) << 2;
      const int q_idx = q_base + static_cast<int>(row);
      const bool valid = (q_idx < L);
      const int64_t tok = valid ? static_cast<int64_t>(sTok[q_idx]) : 0;
      cp_async_cg_16_pred(&sQG[swiz32(row, col)], grad_out + (tok * 8 + h) * 32 + col, valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dP[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t k_off = ks << 3;
      uint32_t a0_u, a1_u, a2_u, a3_u;
      ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&sQG[swiz32(ldm_a_row, k_off + ldm_a_col)]));
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                         __uint_as_float(a2_u), __uint_as_float(a3_u),
                         a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const uint32_t n_off = static_cast<uint32_t>(j_base) + (nt << 3);
        uint32_t b0_u, b1_u;
        ldmatrix_x2(b0_u, b1_u, smem_addr(&sV[swiz32(n_off + ldm_b_row, k_off + ldm_b_col)]));
        mma_m16n8k8_presplit_a<kMode>(
            dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
            __uint_as_float(b0_u), __uint_as_float(b1_u));
      }
    }

    if (tid == 0) mbarrier_wait_parity(&mbar, mbar_parity);
    mbar_parity ^= 1u;
    __syncthreads();

    const bool lr0_ok = (groupID < q_cnt);
    const bool lr1_ok = (groupID + 8 < q_cnt);

    float pD0 = 0.0f, pD1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      const float p0 = (lr0_ok && c0 < L) ? sBuf[pad_p + groupID * L + c0] : 0.0f;
      const float p1 = (lr0_ok && c1 < L) ? sBuf[pad_p + groupID * L + c1] : 0.0f;
      const float p2 = (lr1_ok && c0 < L) ? sBuf[pad_p + (groupID + 8) * L + c0] : 0.0f;
      const float p3 = (lr1_ok && c1 < L) ? sBuf[pad_p + (groupID + 8) * L + c1] : 0.0f;
      pD0 = __fmaf_rn(p0, dP[nt][0], pD0);
      pD0 = __fmaf_rn(p1, dP[nt][1], pD0);
      pD1 = __fmaf_rn(p2, dP[nt][2], pD1);
      pD1 = __fmaf_rn(p3, dP[nt][3], pD1);
    }
    pD0 = quad_reduce_sum(pD0);
    pD1 = quad_reduce_sum(pD1);
    if (t == 0) { sD[groupID][warp] = pD0; sD[groupID + 8][warp] = pD1; }

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      const int i0 = (kt << 3) + t, i1 = i0 + 4;
      const float a0 = (i0 < q_cnt && j0_ok) ? sBuf[pad_p + i0 * L + j0] : 0.0f;
      const float a1 = (i0 < q_cnt && j1_ok) ? sBuf[pad_p + i0 * L + j1] : 0.0f;
      const float a2 = (i1 < q_cnt && j0_ok) ? sBuf[pad_p + i1 * L + j0] : 0.0f;
      const float a3 = (i1 < q_cnt && j1_ok) ? sBuf[pad_p + i1 * L + j1] : 0.0f;
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t d_off = dt << 3;
        const float b0 = sQG[swiz32(i0, d_off + groupID)];
        const float b1 = sQG[swiz32(i1, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dV[dt][0], dV[dt][1], dV[dt][2], dV[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    __syncthreads();

    float D0 = 0.0f, D1 = 0.0f;
    #pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      D0 = __fadd_rn(D0, sD[groupID][ww]);
      D1 = __fadd_rn(D1, sD[groupID + 8][ww]);
    }

    float dL[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      const float p0 = (lr0_ok && c0 < L) ? sBuf[pad_p + groupID * L + c0] : 0.0f;
      const float p1 = (lr0_ok && c1 < L) ? sBuf[pad_p + groupID * L + c1] : 0.0f;
      const float p2 = (lr1_ok && c0 < L) ? sBuf[pad_p + (groupID + 8) * L + c0] : 0.0f;
      const float p3 = (lr1_ok && c1 < L) ? sBuf[pad_p + (groupID + 8) * L + c1] : 0.0f;
      dL[nt][0] = __fmul_rn(p0, __fsub_rn(dP[nt][0], D0));
      dL[nt][1] = __fmul_rn(p1, __fsub_rn(dP[nt][1], D0));
      dL[nt][2] = __fmul_rn(p2, __fsub_rn(dP[nt][2], D1));
      dL[nt][3] = __fmul_rn(p3, __fsub_rn(dP[nt][3], D1));
    }
    __syncthreads();

    if (tid < 16 * 8) {
      const uint32_t row = tid >> 3;
      const uint32_t col = (tid & 7) << 2;
      const int q_idx = q_base + static_cast<int>(row);
      const bool valid = (q_idx < L);
      const int64_t tok = valid ? static_cast<int64_t>(sTok[q_idx]) : 0;
      cp_async_cg_16_pred(&sQG[swiz32(row, col)], qkv + tok * 768 + h * 32 + col, valid);
    }
    cp_async_commit();

    if constexpr (kSaveB2) {
      float* dp_dst = dP_out + p_head_base + static_cast<int64_t>(q_base) * L;
      const uint32_t pad_dp = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp_dst)) >> 2) & 3u;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
        if (lr0_ok) {
          if (c0 < L) sBuf[pad_dp + groupID * L + c0] = dP[nt][0];
          if (c1 < L) sBuf[pad_dp + groupID * L + c1] = dP[nt][1];
        }
        if (lr1_ok) {
          if (c0 < L) sBuf[pad_dp + (groupID + 8) * L + c0] = dP[nt][2];
          if (c1 < L) sBuf[pad_dp + (groupID + 8) * L + c1] = dP[nt][3];
        }
      }
      fence_proxy_async_cta();
      __syncthreads();
      if (tid == 0) {
        tma_issue_store_unaligned(dp_dst, sBuf, q_cnt * L);
        tma_store_wait_read<0>();
      }
      __syncthreads();
    }

    float* dl_dst = kSaveB2 ? (dL_out + p_head_base + static_cast<int64_t>(q_base) * L) : nullptr;
    const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      if constexpr (kSaveB2) {
        if (lr0_ok) {
          if (c0 < L) sBuf[pad_dl + groupID * L + c0] = dL[nt][0];
          if (c1 < L) sBuf[pad_dl + groupID * L + c1] = dL[nt][1];
        }
        if (lr1_ok) {
          if (c0 < L) sBuf[pad_dl + (groupID + 8) * L + c0] = dL[nt][2];
          if (c1 < L) sBuf[pad_dl + (groupID + 8) * L + c1] = dL[nt][3];
        }
      } else {
        sBuf[swiz128(groupID, c0)] = (lr0_ok && c0 < L) ? dL[nt][0] : 0.0f;
        sBuf[swiz128(groupID, c1)] = (lr0_ok && c1 < L) ? dL[nt][1] : 0.0f;
        sBuf[swiz128(groupID + 8, c0)] = (lr1_ok && c0 < L) ? dL[nt][2] : 0.0f;
        sBuf[swiz128(groupID + 8, c1)] = (lr1_ok && c1 < L) ? dL[nt][3] : 0.0f;
      }
    }
    if constexpr (kSaveB2) fence_proxy_async_cta();
    cp_async_wait<0>();
    __syncthreads();

    if constexpr (kSaveB2) {
      if (tid == 0) tma_issue_store_unaligned(dl_dst, sBuf, q_cnt * L);
      __syncthreads();
    }

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      const int i0 = (kt << 3) + t, i1 = i0 + 4;
      float a0, a1, a2, a3;
      if constexpr (kSaveB2) {
        a0 = (i0 < q_cnt && j0_ok) ? sBuf[pad_dl + i0 * L + j0] : 0.0f;
        a1 = (i0 < q_cnt && j1_ok) ? sBuf[pad_dl + i0 * L + j1] : 0.0f;
        a2 = (i1 < q_cnt && j0_ok) ? sBuf[pad_dl + i1 * L + j0] : 0.0f;
        a3 = (i1 < q_cnt && j1_ok) ? sBuf[pad_dl + i1 * L + j1] : 0.0f;
      } else {
        a0 = sBuf[swiz128(i0, j0)];
        a1 = sBuf[swiz128(i0, j1)];
        a2 = sBuf[swiz128(i1, j0)];
        a3 = sBuf[swiz128(i1, j1)];
      }
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t d_off = dt << 3;
        const float b0 = sQG[swiz32(i0, d_off + groupID)];
        const float b1 = sQG[swiz32(i1, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dK[dt][0], dK[dt][1], dK[dt][2], dK[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }

    if (lane < 16) {
      const int j = j_base + lane;
      if (j >= 1 && j < L) {
        for (int ii = 0; ii < q_cnt; ++ii) {
          bias_acc = __fadd_rn(bias_acc, kSaveB2 ? sBuf[pad_dl + ii * L + j] : sBuf[swiz128(ii, j)]);
        }
      }
    }

    const uint32_t d_off = (warp & 3) << 3;
    const int k_start = (warp >> 2) * 8;
    float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
      const int k0 = ((k_start + kt) << 3) + t, k1 = k0 + 4;
      float a0, a1, a2, a3;
      if constexpr (kSaveB2) {
        a0 = (lr0_ok && k0 < L) ? sBuf[pad_dl + groupID * L + k0] : 0.0f;
        a1 = (lr1_ok && k0 < L) ? sBuf[pad_dl + (groupID + 8) * L + k0] : 0.0f;
        a2 = (lr0_ok && k1 < L) ? sBuf[pad_dl + groupID * L + k1] : 0.0f;
        a3 = (lr1_ok && k1 < L) ? sBuf[pad_dl + (groupID + 8) * L + k1] : 0.0f;
      } else {
        a0 = sBuf[swiz128(groupID, k0)];
        a1 = sBuf[swiz128(groupID + 8, k0)];
        a2 = sBuf[swiz128(groupID, k1)];
        a3 = sBuf[swiz128(groupID + 8, k1)];
      }
      const float b0 = sK[swiz32(k0, d_off + groupID)];
      const float b1 = sK[swiz32(k1, d_off + groupID)];
      mma_m16n8k8_f32<kMode>(dq0, dq1, dq2, dq3, a0, a1, a2, a3, b0, b1);
    }
    if (warp >= 4) {
      const uint32_t c = d_off + (t << 1);
      *reinterpret_cast<float2*>(&sDQ[swiz32(groupID, c)]) = make_float2(dq0, dq1);
      *reinterpret_cast<float2*>(&sDQ[swiz32(groupID + 8, c)]) = make_float2(dq2, dq3);
    }
    __syncthreads();
    if (warp < 4) {
      const uint32_t c = d_off + (t << 1);
      const float2 p0 = *reinterpret_cast<const float2*>(&sDQ[swiz32(groupID, c)]);
      const float2 p1 = *reinterpret_cast<const float2*>(&sDQ[swiz32(groupID + 8, c)]);
      *reinterpret_cast<float2*>(&sDQ[swiz32(groupID, c)]) = make_float2(
          __fmul_rn(__fadd_rn(dq0, p0.x), kInvDivisor),
          __fmul_rn(__fadd_rn(dq1, p0.y), kInvDivisor));
      *reinterpret_cast<float2*>(&sDQ[swiz32(groupID + 8, c)]) = make_float2(
          __fmul_rn(__fadd_rn(dq2, p1.x), kInvDivisor),
          __fmul_rn(__fadd_rn(dq3, p1.y), kInvDivisor));
    }
    __syncthreads();
    if (tid < 16 * 8) {
      const uint32_t row = tid >> 3;
      const uint32_t col = (tid & 7) << 2;
      const int gr = q_base + static_cast<int>(row);
      if (gr < L) {
        const float4 v = *reinterpret_cast<const float4*>(&sDQ[swiz32(row, col)]);
        st_global_cs_f4(dqkv + static_cast<int64_t>(sTok[gr]) * 768 + h * 32 + col, v);
      }
    }
    if constexpr (kSaveB2) {
      if (tid == 0) tma_store_wait_read<0>();
    }
    fence_proxy_async_cta();  // P0-6: order generic SMEM access before next TMA refill
    __syncthreads();
  }

  // Coalesced 128B flush of dK (via dead sK) and dV (via dead sV)
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sK[swiz32(j0, c)]) = make_float2(
        __fmul_rn(dK[dt][0], kInvDivisor), __fmul_rn(dK[dt][1], kInvDivisor));
    *reinterpret_cast<float2*>(&sK[swiz32(j1, c)]) = make_float2(
        __fmul_rn(dK[dt][2], kInvDivisor), __fmul_rn(dK[dt][3], kInvDivisor));
    *reinterpret_cast<float2*>(&sV[swiz32(j0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sV[swiz32(j1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok32_cs<128, 256>(sK, sTok, dqkv, 768, 256 + static_cast<int64_t>(h) * 32, L, tid);
  flush_tok32_cs<128, 256>(sV, sTok, dqkv, 768, 512 + static_cast<int64_t>(h) * 32, L, tid);

  if (lane < 16 && d_bias8 != nullptr) {
    const int j = j_base + lane;
    if (j >= 1 && j < L) d_bias8[static_cast<int64_t>(sTok[j] - n_nodes) * 8 + h] = bias_acc;
  }
}

// =============================================================================
// 4. Exact FP32 Streaming Fallbacks (L > 128, 0 spills!) & sum_heads8
// =============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_fwd_streaming(
    const float* __restrict__ qkv, const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out, float* __restrict__ P, int n_nodes, int64_t total_p_elems) {
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpP[16][36];
  __shared__ int32_t sQTok[16];
  __shared__ int32_t sKTok[32];
  __shared__ float sBias[32];

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh >> 3, h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1) return;
  if (q_block * 16 >= L) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  if (q_off < 0 || ll > (total_p_elems >> 3)) return;
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * ll;
  if (p_head_base > total_p_elems - ll) return;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sQ[w4 + r][lane] = (t_q >= 0) ? qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane] : 0.0f;
  }
  __syncthreads();

  float rmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();
    if (tile_base + lane < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) rmax[r] = fmaxf(rmax[r], __fmaf_rn(s[r], kInvDivisor, bj));
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rmax[r] = warp_reduce_max(rmax[r]);

  float rsum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();
    if (tile_base + lane < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) rsum[r] = __fadd_rn(rsum[r], expf(__fsub_rn(__fmaf_rn(s[r], kInvDivisor, bj), rmax[r])));
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rsum[r] = warp_reduce_sum(rsum[r]);

  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();
    float p_lane[4] = {0.f, 0.f, 0.f, 0.f};
    const int j = tile_base + lane;
    if (j < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s[0] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s[0]);
        s[1] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s[1]);
        s[2] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s[2]);
        s[3] = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fmaf_rn(s[r], kInvDivisor, bj), rmax[r])), rsum[r]);
          p_lane[r] = pv;
          P[p_head_base + static_cast<int64_t>(i_base + r) * L + j] = pv;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane] = (t_v >= 0) ? qkv[static_cast<int64_t>(t_v) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    sWarpP[w4 + 0][lane] = p_lane[0]; sWarpP[w4 + 1][lane] = p_lane[1];
    sWarpP[w4 + 2][lane] = p_lane[2]; sWarpP[w4 + 3][lane] = p_lane[3];
    __syncthreads();
    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 p0 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 0][col]);
      const float4 p1 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 1][col]);
      const float4 p2 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 2][col]);
      const float4 p3 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 3][col]);
      const float4 v4 = make_float4(sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      o0 = dot4_fma(p0, v4, o0); o1 = dot4_fma(p1, v4, o1);
      o2 = dot4_fma(p2, v4, o2); o3 = dot4_fma(p3, v4, o3);
    }
    __syncthreads();
  }
  if (i_base + 0 < L) out[(static_cast<int64_t>(sQTok[w4 + 0]) * 8 + h) * 32 + lane] = o0;
  if (i_base + 1 < L) out[(static_cast<int64_t>(sQTok[w4 + 1]) * 8 + h) * 32 + lane] = o1;
  if (i_base + 2 < L) out[(static_cast<int64_t>(sQTok[w4 + 2]) * 8 + h) * 32 + lane] = o2;
  if (i_base + 3 < L) out[(static_cast<int64_t>(sQTok[w4 + 3]) * 8 + h) * 32 + lane] = o3;
}

template <bool kSaveB2>
__device__ __forceinline__ void attn_b1_stream_pass1_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ dP_out, float* __restrict__ dL_out, int n_nodes, int64_t total_p_elems) {
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpDS[16][36];
  __shared__ int32_t sQTok[16];
  __shared__ int32_t sKTok[32];

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh >> 3, h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1) return;
  if (q_block * 16 >= L) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  if (q_off < 0 || ll > (total_p_elems >> 3)) return;
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * ll;
  if (p_head_base > total_p_elems - ll) return;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sG[w4 + r][lane] = (t_q >= 0) ? grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane] : 0.0f;
  }
  __syncthreads();

  float rdot[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 512 + h * 32 + lane] : 0.0f;
    }
    __syncthreads();
    const int j = tile_base + lane;
    if (j < L) {
      float dp[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 vj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        dp[0] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, dp[0]);
        dp[1] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, dp[1]);
        dp[2] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, dp[2]);
        dp[3] = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, dp[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          rdot[r] = __fmaf_rn(P[idx], dp[r], rdot[r]);
          dP_out[idx] = dp[r];
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rdot[r] = warp_reduce_sum(rdot[r]);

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
      sTile[rr][lane] = (t_k >= 0) ? qkv[static_cast<int64_t>(t_k) * 768 + 256 + h * 32 + lane] : 0.0f;
    }
    const int j = tile_base + lane;
    float ds_lane[4] = {0.f, 0.f, 0.f, 0.f};
    if (j < L) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t idx = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float dl = __fmul_rn(P[idx], __fsub_rn(dP_out[idx], rdot[r]));
          dL_out[idx] = dl;
          ds_lane[r] = __fmul_rn(dl, kInvDivisor);
        }
      }
    }
    sWarpDS[w4 + 0][lane] = ds_lane[0]; sWarpDS[w4 + 1][lane] = ds_lane[1];
    sWarpDS[w4 + 2][lane] = ds_lane[2]; sWarpDS[w4 + 3][lane] = ds_lane[3];
    __syncthreads();
    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 ds0 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 0][col]);
      const float4 ds1 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 1][col]);
      const float4 ds2 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 2][col]);
      const float4 ds3 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 3][col]);
      const float4 k4 = make_float4(sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      dq0 = dot4_fma(ds0, k4, dq0); dq1 = dot4_fma(ds1, k4, dq1);
      dq2 = dot4_fma(ds2, k4, dq2); dq3 = dot4_fma(ds3, k4, dq3);
    }
    __syncthreads();
  }
  if (i_base + 0 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 0]) * 768 + h * 32 + lane] = dq0;
  if (i_base + 1 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 1]) * 768 + h * 32 + lane] = dq1;
  if (i_base + 2 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 2]) * 768 + h * 32 + lane] = dq2;
  if (i_base + 3 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 3]) * 768 + h * 32 + lane] = dq3;
}

extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_b1_stream_pass2(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const float* __restrict__ dL_buf, const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_bias8, int n_nodes, int64_t total_p_elems) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  __shared__ int32_t sKTok[16];
  __shared__ int32_t sKEdge[16];
  __shared__ int32_t sQTok[32];

  const int k_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh >> 3, h = bh & 7;
  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1) return;
  if (k_block * 16 >= L) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, w4 = warp * 4;
  const int j_base = k_block * 16 + w4;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  if (q_off < 0 || ll > (total_p_elems >> 3)) return;
  const int64_t p_head_base = q_off * 8 + static_cast<int64_t>(h) * ll;
  if (p_head_base > total_p_elems - ll) return;

  if (tid < 16) {
    const int k_idx = k_block * 16 + tid;
    if (k_idx < L) {
      if (k_idx == 0) { sKTok[tid] = c; sKEdge[tid] = -1; }
      else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; sKEdge[tid] = e; }
    } else { sKTok[tid] = -1; sKEdge[tid] = -1; }
  }
  __syncthreads();

  float dk[4] = {0.f, 0.f, 0.f, 0.f}, dv[4] = {0.f, 0.f, 0.f, 0.f}, db[4] = {0.f, 0.f, 0.f, 0.f};
  for (int q_base = 0; q_base < L; q_base += 32) {
    if (tid < 32) {
      const int q_idx = q_base + tid;
      sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_q = sQTok[rr];
      if (t_q >= 0) {
        sQ[rr][lane] = qkv[static_cast<int64_t>(t_q) * 768 + h * 32 + lane];
        sG[rr][lane] = grad_out[(static_cast<int64_t>(t_q) * 8 + h) * 32 + lane];
      } else { sQ[rr][lane] = 0.0f; sG[rr][lane] = 0.0f; }
    }
    __syncthreads();
    const int q_cnt = min(32, L - q_base);
    for (int ii = 0; ii < q_cnt; ++ii) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_base + ii) * L;
      const float qv = sQ[ii][lane], gv = sG[ii][lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int j = j_base + r;
        if (j < L) {
          const float dl = dL_buf[row_off + j], pv = P[row_off + j];
          dk[r] = __fmaf_rn(__fmul_rn(dl, kInvDivisor), qv, dk[r]);
          dv[r] = __fmaf_rn(pv, gv, dv[r]);
          if (lane == 0) db[r] = __fadd_rn(db[r], dl);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = j_base + r;
    if (j < L) {
      const int64_t base = static_cast<int64_t>(sKTok[w4 + r]) * 768 + h * 32 + lane;
      dqkv[base + 256] = dk[r]; dqkv[base + 512] = dv[r];
      if (lane == 0 && j >= 1 && d_bias8 != nullptr) d_bias8[static_cast<int64_t>(sKEdge[w4 + r]) * 8 + h] = db[r];
    }
  }
}

extern "C" __global__ void sm120_sum_heads8(
    const float* __restrict__ in8, float* __restrict__ out, int n_edges) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_edges) return;
  const float4 a = *reinterpret_cast<const float4*>(in8 + static_cast<int64_t>(idx) * 8);
  const float4 b = *reinterpret_cast<const float4*>(in8 + static_cast<int64_t>(idx) * 8 + 4);
  out[idx] = __fadd_rn(__fadd_rn(__fadd_rn(a.x, a.y), __fadd_rn(a.z, a.w)),
                       __fadd_rn(__fadd_rn(b.x, b.y), __fadd_rn(b.z, b.w)));
}

// =============================================================================
// 5. Exported C-linkage entry points
// =============================================================================
#define FWD_ARGS \
    const float* __restrict__ qkv, const float* __restrict__ log_cutoff, \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges, \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr, \
    float* __restrict__ out, float* __restrict__ P, int n_nodes, int start_ord, int64_t total_p_elems

#define B1_ARGS \
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P, \
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges, \
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr, \
    float* __restrict__ dqkv, float* __restrict__ d_bias8, \
    float* __restrict__ dP_out, float* __restrict__ dL_out, int n_nodes, int start_ord, int64_t total_p_elems

// Fwd: 1xTF32 & 3xTF32
extern "C" __global__ void __launch_bounds__(64, 10) sm120_attn_fwd_w32_tf32(FWD_ARGS) {
  attn_fwd_tma_impl<32, 2, 0>(qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(128, 5) sm120_attn_fwd_w64_tf32(FWD_ARGS) {
  attn_fwd_tma_impl<64, 4, 0>(qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_fwd_w128_tf32(FWD_ARGS) {
  attn_fwd_w128_impl<0>(qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems);
}

extern "C" __global__ void __launch_bounds__(64, 8) sm120_attn_fwd_w32_3xtf32(FWD_ARGS) {
  attn_fwd_tma_impl<32, 2, 1>(qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_fwd_w64_3xtf32(FWD_ARGS) {
  attn_fwd_tma_impl<64, 4, 1>(qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_fwd_w128_3xtf32(FWD_ARGS) {
  attn_fwd_w128_impl<1>(qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems);
}

// B1: 1xTF32 (kMode=0)
extern "C" __global__ void __launch_bounds__(64, 8) sm120_attn_b1_w32_s1_tf32(B1_ARGS) {
  attn_b1_w32_impl<true, 0>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(64, 8) sm120_attn_b1_w32_s0_tf32(B1_ARGS) {
  attn_b1_w32_impl<false, 0>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 3) sm120_attn_b1_w64_s1_tf32(B1_ARGS) {
  attn_b1_w64_v5_impl<true, 0>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 3) sm120_attn_b1_w64_s0_tf32(B1_ARGS) {
  attn_b1_w64_v5_impl<false, 0>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s1_tf32(B1_ARGS) {
  attn_b1_w128_impl<true, 0>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s0_tf32(B1_ARGS) {
  attn_b1_w128_impl<false, 0>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}

// B1: 3xTF32 (kMode=1)
extern "C" __global__ void __launch_bounds__(64, 6) sm120_attn_b1_w32_s1_3xtf32(B1_ARGS) {
  attn_b1_w32_impl<true, 1>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(64, 6) sm120_attn_b1_w32_s0_3xtf32(B1_ARGS) {
  attn_b1_w32_impl<false, 1>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 3) sm120_attn_b1_w64_s1_3xtf32(B1_ARGS) {
  attn_b1_w64_v5_impl<true, 1>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 3) sm120_attn_b1_w64_s0_3xtf32(B1_ARGS) {
  attn_b1_w64_v5_impl<false, 1>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s1_3xtf32(B1_ARGS) {
  attn_b1_w128_impl<true, 1>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s0_3xtf32(B1_ARGS) {
  attn_b1_w128_impl<false, 1>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}

// B1: 2xTF32 (kMode=2: A_hi*B_hi + A_hi*B_lo, 20-bit mantissa on V/G/K/Q)
extern "C" __global__ void __launch_bounds__(64, 8) sm120_attn_b1_w32_s1_2xtf32(B1_ARGS) {
  attn_b1_w32_impl<true, 2>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(64, 8) sm120_attn_b1_w32_s0_2xtf32(B1_ARGS) {
  attn_b1_w32_impl<false, 2>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 3) sm120_attn_b1_w64_s1_2xtf32(B1_ARGS) {
  attn_b1_w64_v5_impl<true, 2>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 3) sm120_attn_b1_w64_s0_2xtf32(B1_ARGS) {
  attn_b1_w64_v5_impl<false, 2>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s1_2xtf32(B1_ARGS) {
  attn_b1_w128_impl<true, 2>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s0_2xtf32(B1_ARGS) {
  attn_b1_w128_impl<false, 2>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_bias8, dP_out, dL_out, n_nodes, start_ord, total_p_elems);
}

extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_b1_stream_pass1_s1(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ dP_out, float* __restrict__ dL_out, int n_nodes, int64_t total_p_elems) {
  attn_b1_stream_pass1_impl<true>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, dP_out, dL_out, n_nodes, total_p_elems);
}
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_b1_stream_pass1_s0(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ dP_out, float* __restrict__ dL_out, int n_nodes, int64_t total_p_elems) {
  attn_b1_stream_pass1_impl<false>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, dP_out, dL_out, n_nodes, total_p_elems);
}

#include "kernels_gen.cuh"
