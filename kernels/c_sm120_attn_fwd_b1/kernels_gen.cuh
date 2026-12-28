#pragma once
// Generalized Multi-Head & Multi-HeadDim (H >= 1, Dh in [1..64]) SM120a Attention Fwd & B1
// Zero edits to existing (H=8, Dh=32) fast path; 100% STACK:0, LOCAL:0.

// =============================================================================
// Helpers for DH_PAD=32 (arbitrary Dh <= 32, safe for non-mul4 e.g. Dh=18)
// and DH_PAD=64 (kExactDh64=true: pure 16B cp.async/float4; false: safe Dh in [33..63])
// =============================================================================
template <int kMaxW, int kThreads>
__device__ __forceinline__ void load_tok32_gen(
    float* __restrict__ sMat,
    const int32_t* __restrict__ sTok,
    const float* __restrict__ src,
    int64_t row_stride,
    int64_t col_offset,
    int L,
    int Dh,
    int tid) {
  #pragma unroll 1
  for (int idx = tid; idx < kMaxW * 32; idx += kThreads) {
    const uint32_t row = idx >> 5;
    const uint32_t col = idx & 31;
    float v = 0.0f;
    if (static_cast<int>(row) < L && static_cast<int>(col) < Dh) {
      const int64_t tok = static_cast<int64_t>(sTok[row]);
      v = __ldg(src + tok * row_stride + col_offset + col);
    }
    sMat[swiz32(row, col)] = v;
  }
}

template <int kMaxW, int kThreads>
__device__ __forceinline__ void flush_tok32_gen_cs(
    const float* __restrict__ sMat,
    const int32_t* __restrict__ sTok,
    float* __restrict__ dst,
    int64_t row_stride,
    int64_t col_offset,
    int L,
    int Dh,
    int tid) {
  #pragma unroll 1
  for (int idx = tid; idx < kMaxW * 32; idx += kThreads) {
    const uint32_t row = idx >> 5;
    const uint32_t col = idx & 31;
    if (static_cast<int>(row) < L && static_cast<int>(col) < Dh) {
      const int64_t tok = static_cast<int64_t>(sTok[row]);
      st_global_cs_f32(dst + tok * row_stride + col_offset + col, sMat[swiz32(row, col)]);
    }
  }
}

template <int kMaxW, int kThreads, bool kExactDh64>
__device__ __forceinline__ void load_tok64_gen(
    float* __restrict__ sMat,
    const int32_t* __restrict__ sTok,
    const float* __restrict__ src,
    int64_t row_stride,
    int64_t col_offset,
    int L,
    int Dh,
    int tid) {
  if constexpr (kExactDh64) {
    #pragma unroll
    for (int idx = tid; idx < kMaxW * 16; idx += kThreads) {
      const uint32_t row = idx >> 4;
      const uint32_t col = (idx & 15) << 2;
      const bool valid = (static_cast<int>(row) < L);
      const int64_t tok = valid ? static_cast<int64_t>(sTok[row]) : 0;
      cp_async_cg_16_pred(&sMat[swiz64(row, col)], src + tok * row_stride + col_offset + col, valid);
    }
  } else {
    #pragma unroll 1
    for (int idx = tid; idx < kMaxW * 64; idx += kThreads) {
      const uint32_t row = idx >> 6;
      const uint32_t col = idx & 63;
      float v = 0.0f;
      if (static_cast<int>(row) < L && static_cast<int>(col) < Dh) {
        const int64_t tok = static_cast<int64_t>(sTok[row]);
        v = __ldg(src + tok * row_stride + col_offset + col);
      }
      sMat[swiz64(row, col)] = v;
    }
  }
}

template <int kMaxW, int kThreads, bool kExactDh64>
__device__ __forceinline__ void flush_tok64_gen_cs(
    const float* __restrict__ sMat,
    const int32_t* __restrict__ sTok,
    float* __restrict__ dst,
    int64_t row_stride,
    int64_t col_offset,
    int L,
    int Dh,
    int tid) {
  if constexpr (kExactDh64) {
    #pragma unroll
    for (int idx = tid; idx < kMaxW * 16; idx += kThreads) {
      const uint32_t row = idx >> 4;
      const uint32_t col = (idx & 15) << 2;
      if (static_cast<int>(row) < L) {
        const float4 v = *reinterpret_cast<const float4*>(&sMat[swiz64(row, col)]);
        const int64_t tok = static_cast<int64_t>(sTok[row]);
        st_global_cs_f4(dst + tok * row_stride + col_offset + col, v);
      }
    }
  } else {
    #pragma unroll 1
    for (int idx = tid; idx < kMaxW * 64; idx += kThreads) {
      const uint32_t row = idx >> 6;
      const uint32_t col = idx & 63;
      if (static_cast<int>(row) < L && static_cast<int>(col) < Dh) {
        const int64_t tok = static_cast<int64_t>(sTok[row]);
        st_global_cs_f32(dst + tok * row_stride + col_offset + col, sMat[swiz64(row, col)]);
      }
    }
  }
}

__device__ __forceinline__ float4 load_q4_safe(const float* qp, int col_base, int Dh) {
  float4 v;
  v.x = (col_base + 0 < Dh) ? __ldg(qp + col_base + 0) : 0.0f;
  v.y = (col_base + 1 < Dh) ? __ldg(qp + col_base + 1) : 0.0f;
  v.z = (col_base + 2 < Dh) ? __ldg(qp + col_base + 2) : 0.0f;
  v.w = (col_base + 3 < Dh) ? __ldg(qp + col_base + 3) : 0.0f;
  return v;
}

// =============================================================================
// GEN32 FORWARD (Dh <= 32, arbitrary H >= 1): w32, w64, w128
// =============================================================================
template <int kMaxW, int kWarps, int kMode>
__device__ __forceinline__ void attn_fwd_gen32_w32_w64_impl(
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
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float scale_log2e) {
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
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  for (int i = tid; i < kMaxW; i += kThreads) {
    if (i < L) {
      if (i == 0) { sTok[0] = c; sBiasLog2[0] = 0.0f; }
      else {
        const int e = csr_edges[row_start + i - 1];
        sTok[i] = n_nodes + e;
        sBiasLog2[i] = __fmul_rn(log_cutoff[e], kLog2E);
      }
    } else { sTok[i] = -1; sBiasLog2[i] = 0.0f; }
  }
  __syncthreads();

  load_tok32_gen<kMaxW, kThreads>(uK.sK, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  load_tok32_gen<kMaxW, kThreads>(sV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  __syncthreads();

  const int q_base = warp * 16;
  const int r0 = q_base + groupID;
  const int r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L);
  const bool r1_ok = (r1 < L);

  float4 q0_lo = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 q0_hi = make_float4(0.f, 0.f, 0.f, 0.f);
  if (r0_ok) {
    const float* qp = qkv + static_cast<int64_t>(sTok[r0]) * qkv_stride + head_col;
    q0_lo = load_q4_safe(qp, t << 2, head_dim);
    q0_hi = load_q4_safe(qp, 16 + (t << 2), head_dim);
  }
  float4 q1_lo = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 q1_hi = make_float4(0.f, 0.f, 0.f, 0.f);
  if (r1_ok) {
    const float* qp = qkv + static_cast<int64_t>(sTok[r1]) * qkv_stride + head_col;
    q1_lo = load_q4_safe(qp, t << 2, head_dim);
    q1_hi = load_q4_safe(qp, 16 + (t << 2), head_dim);
  }

  float q0_a[4][2], q1_a[4][2];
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

  float rmax0 = -INFINITY, rmax1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const bool ok0 = (c0 < L), ok1 = (c1 < L);
    const float b0 = ok0 ? sBiasLog2[c0] : 0.0f, b1 = ok1 ? sBiasLog2[c1] : 0.0f;
    S[nt][0] = ok0 ? __fmaf_rn(S[nt][0], scale_log2e, b0) : -INFINITY;
    S[nt][1] = ok1 ? __fmaf_rn(S[nt][1], scale_log2e, b1) : -INFINITY;
    S[nt][2] = ok0 ? __fmaf_rn(S[nt][2], scale_log2e, b0) : -INFINITY;
    S[nt][3] = ok1 ? __fmaf_rn(S[nt][3], scale_log2e, b1) : -INFINITY;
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
    S[nt][0] = __fmul_rn(S[nt][0], inv0);
    S[nt][1] = __fmul_rn(S[nt][1], inv0);
    S[nt][2] = __fmul_rn(S[nt][2], inv1);
    S[nt][3] = __fmul_rn(S[nt][3], inv1);
  }
  __syncthreads();

  #pragma unroll
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      const int n_rows = min(kStageRows, L - blk);
      float* gmem_dst = P + p_head_base + static_cast<int64_t>(blk) * L;
      const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
      if (q_base >= blk && q_base < blk + kStageRows) {
        const int lr0 = r0 - blk, lr1 = r1 - blk;
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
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
      if (tid == 0) tma_issue_store_unaligned(gmem_dst, uK.sPFlat, n_rows * L);
      if (blk + kStageRows < L) {
        if (tid == 0) tma_store_wait_read<0>();
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
  }

  float O[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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

  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sV[swiz32(r0, c)]) = make_float2(O[dt][0], O[dt][1]);
    *reinterpret_cast<float2*>(&sV[swiz32(r1, c)]) = make_float2(O[dt][2], O[dt][3]);
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(sV, sTok, out, D_e, head_col, L, head_dim, tid);
  if (tid == 0) tma_store_wait_read<0>();
}

template <int kMode>
__device__ __forceinline__ void attn_fwd_gen32_w128_impl(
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
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float scale_log2e) {
  constexpr int kMaxW = 128;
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
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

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

  load_tok32_gen<kMaxW, kThreads>(uK.sK, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  load_tok32_gen<kMaxW, kThreads>(sV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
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
    float q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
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
    if (r0_ok) q0_v = load_q4_safe(qkv + static_cast<int64_t>(sTok[r0]) * qkv_stride + head_col, t << 2, head_dim);
    if (r1_ok) q1_v = load_q4_safe(qkv + static_cast<int64_t>(sTok[r1]) * qkv_stride + head_col, t << 2, head_dim);
    run_qkt_half(0, q0_v, q1_v);
  }
  {
    float4 q0_v = make_float4(0.f, 0.f, 0.f, 0.f), q1_v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0_ok) q0_v = load_q4_safe(qkv + static_cast<int64_t>(sTok[r0]) * qkv_stride + head_col, 16 + (t << 2), head_dim);
    if (r1_ok) q1_v = load_q4_safe(qkv + static_cast<int64_t>(sTok[r1]) * qkv_stride + head_col, 16 + (t << 2), head_dim);
    run_qkt_half(2, q0_v, q1_v);
  }

  float rmax0 = -INFINITY, rmax1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const bool ok0 = (c0 < L), ok1 = (c1 < L);
    const float b0 = ok0 ? sBiasLog2[c0] : 0.0f, b1 = ok1 ? sBiasLog2[c1] : 0.0f;
    S[nt][0] = ok0 ? __fmaf_rn(S[nt][0], scale_log2e, b0) : -INFINITY;
    S[nt][1] = ok1 ? __fmaf_rn(S[nt][1], scale_log2e, b1) : -INFINITY;
    S[nt][2] = ok0 ? __fmaf_rn(S[nt][2], scale_log2e, b0) : -INFINITY;
    S[nt][3] = ok1 ? __fmaf_rn(S[nt][3], scale_log2e, b1) : -INFINITY;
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
    S[nt][0] = __fmul_rn(S[nt][0], inv0);
    S[nt][1] = __fmul_rn(S[nt][1], inv0);
    S[nt][2] = __fmul_rn(S[nt][2], inv1);
    S[nt][3] = __fmul_rn(S[nt][3], inv1);
  }
  __syncthreads();

  #pragma unroll
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      if (q_base >= blk && q_base < blk + kStageRows) {
        const int lr0 = r0 - blk, lr1 = r1 - blk;
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int c0 = (nt << 3) + (t << 1);
          *reinterpret_cast<float2*>(&uK.sPStage[swiz128(lr0, c0)]) = make_float2(S[nt][0], S[nt][1]);
          *reinterpret_cast<float2*>(&uK.sPStage[swiz128(lr1, c0)]) = make_float2(S[nt][2], S[nt][3]);
        }
      }
      __syncthreads();
      flush_rows_to_global<128, kStageRows, 8, true>(uK.sPStage, P, p_head_base, blk, L, warp, lane);
      __syncthreads();
    }
  }

  float O[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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

  #pragma unroll
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      if (q_base >= blk && q_base < blk + kStageRows) {
        const int lr0 = r0 - blk, lr1 = r1 - blk;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
          const uint32_t c = (dt << 3) + (t << 1);
          *reinterpret_cast<float2*>(&sO[swiz32(lr0, c)]) = make_float2(O[dt][0], O[dt][1]);
          *reinterpret_cast<float2*>(&sO[swiz32(lr1, c)]) = make_float2(O[dt][2], O[dt][3]);
        }
      }
      __syncthreads();
      for (int idx = tid; idx < kStageRows * 32; idx += kThreads) {
        const uint32_t lr = idx >> 5;
        const uint32_t col = idx & 31;
        const int gr = blk + static_cast<int>(lr);
        if (gr < L && static_cast<int>(col) < head_dim) {
          const int64_t tok = static_cast<int64_t>(sTok[gr]);
          st_global_cs_f32(out + tok * D_e + head_col + col, sO[swiz32(lr, col)]);
        }
      }
      __syncthreads();
    }
  }
}

// =============================================================================
// GEN64 FORWARD (32 < Dh <= 64, arbitrary H >= 1; kExactDh64=true for Dh==64!)
// =============================================================================
template <int kMaxW, int kWarps, int kMode, bool kExactDh64>
__device__ __forceinline__ void attn_fwd_gen64_w32_w64_impl(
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
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float scale_log2e) {
  constexpr int kThreads = kWarps * 32;
  constexpr int kNTiles = kMaxW / 8;
  constexpr int kStageRows = 32;

  union SharedKV {
    float sK[kMaxW * 64];
    float sPFlat[kStageRows * kMaxW + 4];
  };
  alignas(16) __shared__ SharedKV uK;
  alignas(16) __shared__ float sV[kMaxW * 64];
  __shared__ int32_t sTok[kMaxW];
  __shared__ float sBiasLog2[kMaxW];

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  for (int i = tid; i < kMaxW; i += kThreads) {
    if (i < L) {
      if (i == 0) { sTok[0] = c; sBiasLog2[0] = 0.0f; }
      else {
        const int e = csr_edges[row_start + i - 1];
        sTok[i] = n_nodes + e;
        sBiasLog2[i] = __fmul_rn(log_cutoff[e], kLog2E);
      }
    } else { sTok[i] = -1; sBiasLog2[i] = 0.0f; }
  }
  __syncthreads();

  load_tok64_gen<kMaxW, kThreads, kExactDh64>(uK.sK, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) cp_async_commit();
  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) { cp_async_commit(); cp_async_wait<1>(); }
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

  #pragma unroll 1
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int d_base = chunk * 16;
    float4 q0_v = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q1_v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0_ok) {
      const float* qp = qkv + static_cast<int64_t>(sTok[r0]) * qkv_stride + head_col;
      q0_v = kExactDh64 ? *reinterpret_cast<const float4*>(qp + d_base + (t << 2))
                        : load_q4_safe(qp, d_base + (t << 2), head_dim);
    }
    if (r1_ok) {
      const float* qp = qkv + static_cast<int64_t>(sTok[r1]) * qkv_stride + head_col;
      q1_v = kExactDh64 ? *reinterpret_cast<const float4*>(qp + d_base + (t << 2))
                        : load_q4_safe(qp, d_base + (t << 2), head_dim);
    }
    float q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
    quad_transpose_4x4(q0_v, t, q0_0, q0_1, q0_2, q0_3);
    quad_transpose_4x4(q1_v, t, q1_0, q1_1, q1_2, q1_3);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t k_off = static_cast<uint32_t>(d_base + (sub << 3));
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(sub == 0 ? q0_0 : q0_2, sub == 0 ? q1_0 : q1_2,
                         sub == 0 ? q0_1 : q0_3, sub == 0 ? q1_1 : q1_3,
                         a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const uint32_t n_off = nt << 3;
        uint32_t b0_u, b1_u;
        ldmatrix_x2(b0_u, b1_u, smem_addr(&uK.sK[swiz64(n_off + ldm_row_off, k_off + ldm_col_off)]));
        mma_m16n8k8_presplit_a<kMode>(
            S[nt][0], S[nt][1], S[nt][2], S[nt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
            __uint_as_float(b0_u), __uint_as_float(b1_u));
      }
    }
  }

  float rmax0 = -INFINITY, rmax1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const bool ok0 = (c0 < L), ok1 = (c1 < L);
    const float b0 = ok0 ? sBiasLog2[c0] : 0.0f, b1 = ok1 ? sBiasLog2[c1] : 0.0f;
    S[nt][0] = ok0 ? __fmaf_rn(S[nt][0], scale_log2e, b0) : -INFINITY;
    S[nt][1] = ok1 ? __fmaf_rn(S[nt][1], scale_log2e, b1) : -INFINITY;
    S[nt][2] = ok0 ? __fmaf_rn(S[nt][2], scale_log2e, b0) : -INFINITY;
    S[nt][3] = ok1 ? __fmaf_rn(S[nt][3], scale_log2e, b1) : -INFINITY;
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
    S[nt][0] = __fmul_rn(S[nt][0], inv0);
    S[nt][1] = __fmul_rn(S[nt][1], inv0);
    S[nt][2] = __fmul_rn(S[nt][2], inv1);
    S[nt][3] = __fmul_rn(S[nt][3], inv1);
  }
  if constexpr (kExactDh64) cp_async_wait<0>();
  __syncthreads();

  // Stage P through dead uK.sPFlat -> 1D TMA Bulk Store
  #pragma unroll
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      const int n_rows = min(kStageRows, L - blk);
      float* gmem_dst = P + p_head_base + static_cast<int64_t>(blk) * L;
      const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
      if (q_base >= blk && q_base < blk + kStageRows) {
        const int lr0 = r0 - blk, lr1 = r1 - blk;
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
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
      if (tid == 0) tma_issue_store_unaligned(gmem_dst, uK.sPFlat, n_rows * L);
      if (tid == 0) tma_store_wait_read<0>();
      __syncthreads();
    }
  }

  // Compute O = P @ V in two 32-col halves (0 extra regs vs Dh=32!), stage into dead uK.sK!
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const uint32_t d_base = static_cast<uint32_t>(half) << 5;
    float O[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    #pragma unroll
    for (int kt = 0; kt < kNTiles; ++kt) {
      const uint32_t k_off = kt << 3;
      float pa0, pa1, pa2, pa3;
      frag_d_to_a(S[kt][0], S[kt][1], S[kt][2], S[kt][3], lane, pa0, pa1, pa2, pa3);
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(pa0, pa1, pa2, pa3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t d_off = d_base + (dt << 3);
        const float b0 = sV[swiz64(k_off + t,     d_off + groupID)];
        const float b1 = sV[swiz64(k_off + t + 4, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            O[dt][0], O[dt][1], O[dt][2], O[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t c = d_base + (dt << 3) + (t << 1);
      *reinterpret_cast<float2*>(&uK.sK[swiz64(r0, c)]) = make_float2(O[dt][0], O[dt][1]);
      *reinterpret_cast<float2*>(&uK.sK[swiz64(r1, c)]) = make_float2(O[dt][2], O[dt][3]);
    }
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(uK.sK, sTok, out, D_e, head_col, L, head_dim, tid);
}

// w128 GEN64 Forward uses dynamic SMEM (66,560 B <= 99 KB on SM120!)
struct alignas(16) FwdW128Gen64Smem {
  union {
    float sK[128 * 64];        // 32,768 B
    float sPStage[32 * 128];   // 16,384 B
  } uK;
  float sV[128 * 64];          // 32,768 B
  int32_t sTok[128];           // 512 B
  float sBiasLog2[128];        // 512 B
};
static_assert(sizeof(FwdW128Gen64Smem) <= 67584, "FwdW128Gen64Smem fits 99KB dynamic SMEM");

template <int kMode, bool kExactDh64>
__device__ __forceinline__ void attn_fwd_gen64_w128_impl(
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
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float scale_log2e) {
  constexpr int kMaxW = 128;
  constexpr int kThreads = 256;
  constexpr int kNTiles = 16;
  constexpr int kStageRows = 32;

  extern __shared__ char smem_raw[];
  FwdW128Gen64Smem& sm = *reinterpret_cast<FwdW128Gen64Smem*>(smem_raw);

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;

  if (tid < kMaxW) {
    if (tid < L) {
      if (tid == 0) { sm.sTok[0] = c; sm.sBiasLog2[0] = 0.0f; }
      else {
        const int e = csr_edges[row_start + tid - 1];
        sm.sTok[tid] = n_nodes + e;
        sm.sBiasLog2[tid] = __fmul_rn(log_cutoff[e], kLog2E);
      }
    } else { sm.sTok[tid] = -1; sm.sBiasLog2[tid] = 0.0f; }
  }
  __syncthreads();

  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sm.uK.sK, sm.sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) cp_async_commit();
  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sm.sV, sm.sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) { cp_async_commit(); cp_async_wait<1>(); }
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

  #pragma unroll 1
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int d_base = chunk * 16;
    float4 q0_v = make_float4(0.f, 0.f, 0.f, 0.f), q1_v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0_ok) {
      const float* qp = qkv + static_cast<int64_t>(sm.sTok[r0]) * qkv_stride + head_col;
      q0_v = kExactDh64 ? *reinterpret_cast<const float4*>(qp + d_base + (t << 2))
                        : load_q4_safe(qp, d_base + (t << 2), head_dim);
    }
    if (r1_ok) {
      const float* qp = qkv + static_cast<int64_t>(sm.sTok[r1]) * qkv_stride + head_col;
      q1_v = kExactDh64 ? *reinterpret_cast<const float4*>(qp + d_base + (t << 2))
                        : load_q4_safe(qp, d_base + (t << 2), head_dim);
    }
    float q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
    quad_transpose_4x4(q0_v, t, q0_0, q0_1, q0_2, q0_3);
    quad_transpose_4x4(q1_v, t, q1_0, q1_1, q1_2, q1_3);
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t k_off = static_cast<uint32_t>(d_base + (sub << 3));
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(sub == 0 ? q0_0 : q0_2, sub == 0 ? q1_0 : q1_2,
                         sub == 0 ? q0_1 : q0_3, sub == 0 ? q1_1 : q1_3,
                         a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const uint32_t n_off = nt << 3;
        uint32_t b0_u, b1_u;
        ldmatrix_x2(b0_u, b1_u, smem_addr(&sm.uK.sK[swiz64(n_off + ldm_row_off, k_off + ldm_col_off)]));
        mma_m16n8k8_presplit_a<kMode>(
            S[nt][0], S[nt][1], S[nt][2], S[nt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
            __uint_as_float(b0_u), __uint_as_float(b1_u));
      }
    }
  }

  float rmax0 = -INFINITY, rmax1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const bool ok0 = (c0 < L), ok1 = (c1 < L);
    const float b0 = ok0 ? sm.sBiasLog2[c0] : 0.0f, b1 = ok1 ? sm.sBiasLog2[c1] : 0.0f;
    S[nt][0] = ok0 ? __fmaf_rn(S[nt][0], scale_log2e, b0) : -INFINITY;
    S[nt][1] = ok1 ? __fmaf_rn(S[nt][1], scale_log2e, b1) : -INFINITY;
    S[nt][2] = ok0 ? __fmaf_rn(S[nt][2], scale_log2e, b0) : -INFINITY;
    S[nt][3] = ok1 ? __fmaf_rn(S[nt][3], scale_log2e, b1) : -INFINITY;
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
    S[nt][0] = __fmul_rn(S[nt][0], inv0);
    S[nt][1] = __fmul_rn(S[nt][1], inv0);
    S[nt][2] = __fmul_rn(S[nt][2], inv1);
    S[nt][3] = __fmul_rn(S[nt][3], inv1);
  }
  if constexpr (kExactDh64) cp_async_wait<0>();
  __syncthreads();

  #pragma unroll
  for (int blk = 0; blk < kMaxW; blk += kStageRows) {
    if (blk < L) {
      if (q_base >= blk && q_base < blk + kStageRows) {
        const int lr0 = r0 - blk, lr1 = r1 - blk;
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int c0 = (nt << 3) + (t << 1);
          *reinterpret_cast<float2*>(&sm.uK.sPStage[swiz128(lr0, c0)]) = make_float2(S[nt][0], S[nt][1]);
          *reinterpret_cast<float2*>(&sm.uK.sPStage[swiz128(lr1, c0)]) = make_float2(S[nt][2], S[nt][3]);
        }
      }
      __syncthreads();
      flush_rows_to_global<128, kStageRows, 8, true>(sm.uK.sPStage, P, p_head_base, blk, L, warp, lane);
      __syncthreads();
    }
  }

  // O = P @ V in two 32-col halves, staged into dead sm.uK.sK!
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const uint32_t d_base = static_cast<uint32_t>(half) << 5;
    float O[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    #pragma unroll
    for (int kt = 0; kt < kNTiles; ++kt) {
      const uint32_t k_off = kt << 3;
      float pa0, pa1, pa2, pa3;
      frag_d_to_a(S[kt][0], S[kt][1], S[kt][2], S[kt][3], lane, pa0, pa1, pa2, pa3);
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(pa0, pa1, pa2, pa3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t d_off = d_base + (dt << 3);
        const float b0 = sm.sV[swiz64(k_off + t,     d_off + groupID)];
        const float b1 = sm.sV[swiz64(k_off + t + 4, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            O[dt][0], O[dt][1], O[dt][2], O[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t c = d_base + (dt << 3) + (t << 1);
      *reinterpret_cast<float2*>(&sm.uK.sK[swiz64(r0, c)]) = make_float2(O[dt][0], O[dt][1]);
      *reinterpret_cast<float2*>(&sm.uK.sK[swiz64(r1, c)]) = make_float2(O[dt][2], O[dt][3]);
    }
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(sm.uK.sK, sm.sTok, out, D_e, head_col, L, head_dim, tid);
}

// =============================================================================
// GEN64 B1 (32 < Dh <= 64, arbitrary H >= 1; kExactDh64=true for Dh==64!)
// =============================================================================
template <bool kSaveB2, int kMode, bool kExactDh64>
__device__ __forceinline__ void attn_b1_gen64_w32_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int start_ord, int64_t total_p_elems,
    int num_heads, int head_dim, float inv_sqrt_dh) {
  constexpr int kMaxW = 32;
  constexpr int kThreads = 64;
  constexpr int kNTiles = 4;

  union SharedKV {
    float sKV[kMaxW * 64];
    float sDPFlat[kMaxW * kMaxW + 4];
  };
  alignas(16) __shared__ SharedKV uKV;
  alignas(16) __shared__ float sQG[kMaxW * 64];
  alignas(16) __shared__ float sFlat[kMaxW * kMaxW + 4];
  __shared__ int32_t sTok[kMaxW];
  alignas(8) __shared__ uint64_t mbar;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const float* p_src = P + p_head_base;
  const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_src)) >> 2) & 3u;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, t = lane & 3;

  if (tid == 0) { mbarrier_init(&mbar, 1); tma_issue_load_unaligned(sFlat, p_src, L * L, &mbar); }
  if (tid < kMaxW) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  load_tok64_gen<kMaxW, kThreads, kExactDh64>(uKV.sKV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sQG, sTok, grad_out, D_e, head_col, L, head_dim, tid);
  if constexpr (kExactDh64) { cp_async_commit(); cp_async_wait<0>(); }
  __syncthreads();

  const int q_base = warp * 16;
  const int r0 = q_base + groupID, r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L), r1_ok = (r1 < L);

  float dP[kNTiles][4];
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) { dP[nt][0] = 0.f; dP[nt][1] = 0.f; dP[nt][2] = 0.f; dP[nt][3] = 0.f; }

  const uint32_t ldm_a_row = lane & 15, ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7, ldm_b_col = ((lane >> 3) & 1) << 2;

  #pragma unroll 1
  for (int ks = 0; ks < 8; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0_u, a1_u, a2_u, a3_u;
    ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&sQG[swiz64(q_base + ldm_a_row, k_off + ldm_a_col)]));
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                       __uint_as_float(a2_u), __uint_as_float(a3_u),
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const uint32_t n_off = nt << 3;
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u, smem_addr(&uKV.sKV[swiz64(n_off + ldm_b_row, k_off + ldm_b_col)]));
      mma_m16n8k8_presplit_a<kMode>(
          dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  if (tid == 0) mbarrier_wait_parity(&mbar, 0);
  __syncthreads();

  if constexpr (kSaveB2) {
    float* gmem_dst = dP_out + p_head_base;
    const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
      if (r0_ok) { if (c0 < L) uKV.sDPFlat[pad + r0 * L + c0] = dP[nt][0]; if (c1 < L) uKV.sDPFlat[pad + r0 * L + c1] = dP[nt][1]; }
      if (r1_ok) { if (c0 < L) uKV.sDPFlat[pad + r1 * L + c0] = dP[nt][2]; if (c1 < L) uKV.sDPFlat[pad + r1 * L + c1] = dP[nt][3]; }
    }
    fence_proxy_async_cta();
    __syncthreads();
    if (tid == 0) { tma_issue_store_unaligned(gmem_dst, uKV.sDPFlat, L * L); tma_store_wait_read<0>(); }
    __syncthreads();
  }

  load_tok64_gen<kMaxW, kThreads, kExactDh64>(uKV.sKV, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) cp_async_commit();

  float D0 = 0.0f, D1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    D0 = __fmaf_rn(p0, dP[nt][0], D0); D0 = __fmaf_rn(p1, dP[nt][1], D0);
    D1 = __fmaf_rn(p2, dP[nt][2], D1); D1 = __fmaf_rn(p3, dP[nt][3], D1);
  }
  D0 = quad_reduce_sum(D0); D1 = quad_reduce_sum(D1);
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

  const int j0 = r0, j1 = r1;
  const bool j0_ok = r0_ok, j1_ok = r1_ok;
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const uint32_t d_base = static_cast<uint32_t>(half) << 5;
    float dV[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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
        const uint32_t d_off = d_base + (dt << 3);
        const float b0 = sQG[swiz64(i0, d_off + groupID)];
        const float b1 = sQG[swiz64(i1, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dV[dt][0], dV[dt][1], dV[dt][2], dV[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t c = d_base + (dt << 3) + (t << 1);
      *reinterpret_cast<float2*>(&sQG[swiz64(j0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
      *reinterpret_cast<float2*>(&sQG[swiz64(j1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
    }
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(sQG, sTok, dqkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  __syncthreads();

  float* dl_dst = kSaveB2 ? (dL_out + p_head_base) : nullptr;
  const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    if constexpr (kSaveB2) {
      if (r0_ok) { if (c0 < L) sFlat[pad_dl + r0 * L + c0] = dP[nt][0]; if (c1 < L) sFlat[pad_dl + r0 * L + c1] = dP[nt][1]; }
      if (r1_ok) { if (c0 < L) sFlat[pad_dl + r1 * L + c0] = dP[nt][2]; if (c1 < L) sFlat[pad_dl + r1 * L + c1] = dP[nt][3]; }
    } else {
      sFlat[swiz32(r0, c0)] = (r0_ok && c0 < L) ? dP[nt][0] : 0.0f;
      sFlat[swiz32(r0, c1)] = (r0_ok && c1 < L) ? dP[nt][1] : 0.0f;
      sFlat[swiz32(r1, c0)] = (r1_ok && c0 < L) ? dP[nt][2] : 0.0f;
      sFlat[swiz32(r1, c1)] = (r1_ok && c1 < L) ? dP[nt][3] : 0.0f;
    }
  }
  if constexpr (kSaveB2) fence_proxy_async_cta();
  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sQG, sTok, qkv, qkv_stride, head_col, L, head_dim, tid);
  if constexpr (kExactDh64) { cp_async_commit(); cp_async_wait<0>(); }
  __syncthreads();
  if constexpr (kSaveB2) {
    if (tid == 0) tma_issue_store_unaligned(dl_dst, sFlat, L * L);
    __syncthreads();
  }

  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const uint32_t d_base = static_cast<uint32_t>(half) << 5;
    float dQ[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    #pragma unroll
    for (int kt = 0; kt < kNTiles; ++kt) {
      const uint32_t k_off = kt << 3;
      float da0, da1, da2, da3;
      frag_d_to_a(dP[kt][0], dP[kt][1], dP[kt][2], dP[kt][3], lane, da0, da1, da2, da3);
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(da0, da1, da2, da3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t d_off = d_base + (dt << 3);
        const float b0 = uKV.sKV[swiz64(k_off + t,     d_off + groupID)];
        const float b1 = uKV.sKV[swiz64(k_off + t + 4, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dQ[dt][0], dQ[dt][1], dQ[dt][2], dQ[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t c = d_base + (dt << 3) + (t << 1);
      *reinterpret_cast<float2*>(&uKV.sKV[swiz64(r0, c)]) = make_float2(__fmul_rn(dQ[dt][0], inv_sqrt_dh), __fmul_rn(dQ[dt][1], inv_sqrt_dh));
      *reinterpret_cast<float2*>(&uKV.sKV[swiz64(r1, c)]) = make_float2(__fmul_rn(dQ[dt][2], inv_sqrt_dh), __fmul_rn(dQ[dt][3], inv_sqrt_dh));
    }
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(uKV.sKV, sTok, dqkv, qkv_stride, head_col, L, head_dim, tid);

  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const uint32_t d_base = static_cast<uint32_t>(half) << 5;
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
        a0 = sFlat[swiz32(i0, j0)]; a1 = sFlat[swiz32(i0, j1)];
        a2 = sFlat[swiz32(i1, j0)]; a3 = sFlat[swiz32(i1, j1)];
      }
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t d_off = d_base + (dt << 3);
        const float b0 = sQG[swiz64(i0, d_off + groupID)];
        const float b1 = sQG[swiz64(i1, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dK[dt][0], dK[dt][1], dK[dt][2], dK[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t c = d_base + (dt << 3) + (t << 1);
      *reinterpret_cast<float2*>(&sQG[swiz64(j0, c)]) = make_float2(__fmul_rn(dK[dt][0], inv_sqrt_dh), __fmul_rn(dK[dt][1], inv_sqrt_dh));
      *reinterpret_cast<float2*>(&sQG[swiz64(j1, c)]) = make_float2(__fmul_rn(dK[dt][2], inv_sqrt_dh), __fmul_rn(dK[dt][3], inv_sqrt_dh));
    }
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(sQG, sTok, dqkv, qkv_stride, D_e + head_col, L, head_dim, tid);

  if (tid >= 1 && tid < L && tid < kMaxW && d_biasH != nullptr) {
    float acc = 0.0f;
    for (int i = 0; i < L; ++i) acc = __fadd_rn(acc, kSaveB2 ? sFlat[pad_dl + i * L + tid] : sFlat[swiz32(i, tid)]);
    d_biasH[static_cast<int64_t>(sTok[tid] - n_nodes) * num_heads + h] = acc;
  }
  if constexpr (kSaveB2) { if (tid == 0) tma_store_wait_read<0>(); }
}

struct alignas(16) B1W64Gen64Smem {
  union {
    float sKV[64 * 64];         // 16,384 B
    float sDPFlat[32 * 64 + 4]; //  8,208 B
  } uKV;
  float sQG[64 * 64];           // 16,384 B
  float sFlat[64 * 64 + 4];     // 16,400 B
  float sD[64][2];              //    512 B
  int32_t sTok[64];             //    256 B
  alignas(8) uint64_t mbar;     //      8 B
};
static_assert(sizeof(B1W64Gen64Smem) <= 50176, "B1W64Gen64Smem fits 2 CTAs/SM on SM120");

template <bool kSaveB2, int kMode, bool kExactDh64>
__device__ __forceinline__ void attn_b1_gen64_w64_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int start_ord, int64_t total_p_elems,
    int num_heads, int head_dim, float inv_sqrt_dh) {
  constexpr int kMaxW = 64;
  constexpr int kThreads = 256;
  constexpr int kStageRows = 32;

  extern __shared__ char smem_raw[];
  B1W64Gen64Smem& sm = *reinterpret_cast<B1W64Gen64Smem*>(smem_raw);

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const float* p_src = P + p_head_base;
  const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_src)) >> 2) & 3u;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, t = lane & 3;
  const int qw = warp >> 1, kw = warp & 1;
  const int q_base = qw * 16, k_base = kw * 32, d_base = kw * 32;
  const int r0 = q_base + groupID, r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L), r1_ok = (r1 < L);

  if (tid == 0) { mbarrier_init(&sm.mbar, 1); tma_issue_load_unaligned(sm.sFlat, p_src, L * L, &sm.mbar); }
  if (tid < kMaxW) {
    sm.sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sm.uKV.sKV, sm.sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sm.sQG, sm.sTok, grad_out, D_e, head_col, L, head_dim, tid);
  if constexpr (kExactDh64) { cp_async_commit(); cp_async_wait<0>(); }
  __syncthreads();

  float dP[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  const uint32_t ldm_a_row = lane & 15, ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7, ldm_b_col = ((lane >> 3) & 1) << 2;

  #pragma unroll 1
  for (int ks = 0; ks < 8; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0_u, a1_u, a2_u, a3_u;
    ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&sm.sQG[swiz64(q_base + ldm_a_row, k_off + ldm_a_col)]));
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                       __uint_as_float(a2_u), __uint_as_float(a3_u),
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t n_off = static_cast<uint32_t>(k_base) + (nt << 3);
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u, smem_addr(&sm.uKV.sKV[swiz64(n_off + ldm_b_row, k_off + ldm_b_col)]));
      mma_m16n8k8_presplit_a<kMode>(
          dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  if (tid == 0) mbarrier_wait_parity(&sm.mbar, 0);
  __syncthreads();

  if constexpr (kSaveB2) {
    #pragma unroll
    for (int blk = 0; blk < kMaxW; blk += kStageRows) {
      if (blk < L) {
        const int n_rows = min(kStageRows, L - blk);
        float* gmem_dst = dP_out + p_head_base + static_cast<int64_t>(blk) * L;
        const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
        if (q_base >= blk && q_base < blk + kStageRows) {
          const int lr0 = r0 - blk, lr1 = r1 - blk;
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
            if (r0_ok) { if (c0 < L) sm.uKV.sDPFlat[pad + lr0 * L + c0] = dP[nt][0]; if (c1 < L) sm.uKV.sDPFlat[pad + lr0 * L + c1] = dP[nt][1]; }
            if (r1_ok) { if (c0 < L) sm.uKV.sDPFlat[pad + lr1 * L + c0] = dP[nt][2]; if (c1 < L) sm.uKV.sDPFlat[pad + lr1 * L + c1] = dP[nt][3]; }
          }
        }
        fence_proxy_async_cta();
        __syncthreads();
        if (tid == 0) { tma_issue_store_unaligned(gmem_dst, sm.uKV.sDPFlat, n_rows * L); tma_store_wait_read<0>(); }
        __syncthreads();
      }
    }
  }
  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sm.uKV.sKV, sm.sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) cp_async_commit();

  float pD0 = 0.0f, pD1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sm.sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sm.sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sm.sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sm.sFlat[pad_p + r1 * L + c1] : 0.0f;
    pD0 = __fmaf_rn(p0, dP[nt][0], pD0); pD0 = __fmaf_rn(p1, dP[nt][1], pD0);
    pD1 = __fmaf_rn(p2, dP[nt][2], pD1); pD1 = __fmaf_rn(p3, dP[nt][3], pD1);
  }
  pD0 = quad_reduce_sum(pD0); pD1 = quad_reduce_sum(pD1);
  if (t == 0) { sm.sD[r0][kw] = pD0; sm.sD[r1][kw] = pD1; }
  __syncthreads();

  const float D0 = __fadd_rn(sm.sD[r0][0], sm.sD[r0][1]);
  const float D1 = __fadd_rn(sm.sD[r1][0], sm.sD[r1][1]);
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sm.sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sm.sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sm.sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sm.sFlat[pad_p + r1 * L + c1] : 0.0f;
    dP[nt][0] = __fmul_rn(p0, __fsub_rn(dP[nt][0], D0));
    dP[nt][1] = __fmul_rn(p1, __fsub_rn(dP[nt][1], D0));
    dP[nt][2] = __fmul_rn(p2, __fsub_rn(dP[nt][2], D1));
    dP[nt][3] = __fmul_rn(p3, __fsub_rn(dP[nt][3], D1));
  }

  float dV[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int i0 = (kt << 3) + t, i1 = i0 + 4;
    const float a0 = (i0 < L && r0_ok) ? sm.sFlat[pad_p + i0 * L + r0] : 0.0f;
    const float a1 = (i0 < L && r1_ok) ? sm.sFlat[pad_p + i0 * L + r1] : 0.0f;
    const float a2 = (i1 < L && r0_ok) ? sm.sFlat[pad_p + i1 * L + r0] : 0.0f;
    const float a3 = (i1 < L && r1_ok) ? sm.sFlat[pad_p + i1 * L + r1] : 0.0f;
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = static_cast<uint32_t>(d_base) + (dt << 3);
      const float b0 = sm.sQG[swiz64(i0, d_off + groupID)];
      const float b1 = sm.sQG[swiz64(i1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dV[dt][0], dV[dt][1], dV[dt][2], dV[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sm.sQG[swiz64(r0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sm.sQG[swiz64(r1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(sm.sQG, sm.sTok, dqkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  __syncthreads();

  load_tok64_gen<kMaxW, kThreads, kExactDh64>(sm.sQG, sm.sTok, qkv, qkv_stride, head_col, L, head_dim, tid);
  if constexpr (kExactDh64) cp_async_commit();

  float* dl_dst = kSaveB2 ? (dL_out + p_head_base) : nullptr;
  const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    if constexpr (kSaveB2) {
      if (r0_ok) { if (c0 < L) sm.sFlat[pad_dl + r0 * L + c0] = dP[nt][0]; if (c1 < L) sm.sFlat[pad_dl + r0 * L + c1] = dP[nt][1]; }
      if (r1_ok) { if (c0 < L) sm.sFlat[pad_dl + r1 * L + c0] = dP[nt][2]; if (c1 < L) sm.sFlat[pad_dl + r1 * L + c1] = dP[nt][3]; }
    } else {
      sm.sFlat[swiz64(r0, c0)] = (r0_ok && c0 < L) ? dP[nt][0] : 0.0f;
      sm.sFlat[swiz64(r0, c1)] = (r0_ok && c1 < L) ? dP[nt][1] : 0.0f;
      sm.sFlat[swiz64(r1, c0)] = (r1_ok && c0 < L) ? dP[nt][2] : 0.0f;
      sm.sFlat[swiz64(r1, c1)] = (r1_ok && c1 < L) ? dP[nt][3] : 0.0f;
    }
  }
  if constexpr (kSaveB2) fence_proxy_async_cta();
  if constexpr (kExactDh64) cp_async_wait<1>();
  __syncthreads();
  if constexpr (kSaveB2) {
    if (tid == 0) tma_issue_store_unaligned(dl_dst, sm.sFlat, L * L);
    __syncthreads();
  }

  float dQ[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int k0 = (kt << 3) + t, k1 = k0 + 4;
    float a0, a1, a2, a3;
    if constexpr (kSaveB2) {
      a0 = (r0_ok && k0 < L) ? sm.sFlat[pad_dl + r0 * L + k0] : 0.0f;
      a1 = (r1_ok && k0 < L) ? sm.sFlat[pad_dl + r1 * L + k0] : 0.0f;
      a2 = (r0_ok && k1 < L) ? sm.sFlat[pad_dl + r0 * L + k1] : 0.0f;
      a3 = (r1_ok && k1 < L) ? sm.sFlat[pad_dl + r1 * L + k1] : 0.0f;
    } else {
      a0 = sm.sFlat[swiz64(r0, k0)]; a1 = sm.sFlat[swiz64(r1, k0)];
      a2 = sm.sFlat[swiz64(r0, k1)]; a3 = sm.sFlat[swiz64(r1, k1)];
    }
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = static_cast<uint32_t>(d_base) + (dt << 3);
      const float b0 = sm.uKV.sKV[swiz64(k0, d_off + groupID)];
      const float b1 = sm.uKV.sKV[swiz64(k1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dQ[dt][0], dQ[dt][1], dQ[dt][2], dQ[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }
  if constexpr (kExactDh64) cp_async_wait<0>();
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sm.uKV.sKV[swiz64(r0, c)]) = make_float2(__fmul_rn(dQ[dt][0], inv_sqrt_dh), __fmul_rn(dQ[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sm.uKV.sKV[swiz64(r1, c)]) = make_float2(__fmul_rn(dQ[dt][2], inv_sqrt_dh), __fmul_rn(dQ[dt][3], inv_sqrt_dh));
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(sm.uKV.sKV, sm.sTok, dqkv, qkv_stride, head_col, L, head_dim, tid);

  float dK[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int i0 = (kt << 3) + t, i1 = i0 + 4;
    float a0, a1, a2, a3;
    if constexpr (kSaveB2) {
      a0 = (i0 < L && r0_ok) ? sm.sFlat[pad_dl + i0 * L + r0] : 0.0f;
      a1 = (i0 < L && r1_ok) ? sm.sFlat[pad_dl + i0 * L + r1] : 0.0f;
      a2 = (i1 < L && r0_ok) ? sm.sFlat[pad_dl + i1 * L + r0] : 0.0f;
      a3 = (i1 < L && r1_ok) ? sm.sFlat[pad_dl + i1 * L + r1] : 0.0f;
    } else {
      a0 = sm.sFlat[swiz64(i0, r0)]; a1 = sm.sFlat[swiz64(i0, r1)];
      a2 = sm.sFlat[swiz64(i1, r0)]; a3 = sm.sFlat[swiz64(i1, r1)];
    }
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = static_cast<uint32_t>(d_base) + (dt << 3);
      const float b0 = sm.sQG[swiz64(i0, d_off + groupID)];
      const float b1 = sm.sQG[swiz64(i1, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dK[dt][0], dK[dt][1], dK[dt][2], dK[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sm.sQG[swiz64(r0, c)]) = make_float2(__fmul_rn(dK[dt][0], inv_sqrt_dh), __fmul_rn(dK[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sm.sQG[swiz64(r1, c)]) = make_float2(__fmul_rn(dK[dt][2], inv_sqrt_dh), __fmul_rn(dK[dt][3], inv_sqrt_dh));
  }
  {
    const int bj = tid & 63, part = tid >> 6;
    float pacc = 0.0f;
    if (bj >= 1 && bj < L) {
      for (int i = part; i < L; i += 4)
        pacc = __fadd_rn(pacc, kSaveB2 ? sm.sFlat[pad_dl + i * L + bj] : sm.sFlat[swiz64(i, bj)]);
    }
    sm.uKV.sKV[part * 64 + bj] = pacc;
  }
  __syncthreads();
  flush_tok64_gen_cs<kMaxW, kThreads, kExactDh64>(sm.sQG, sm.sTok, dqkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if (tid >= 1 && tid < L && tid < kMaxW && d_biasH != nullptr) {
    const float acc = __fadd_rn(
        __fadd_rn(sm.uKV.sKV[tid], sm.uKV.sKV[64 + tid]),
        __fadd_rn(sm.uKV.sKV[128 + tid], sm.uKV.sKV[192 + tid]));
    if (sm.sTok[tid] >= n_nodes) d_biasH[static_cast<int64_t>(sm.sTok[tid] - n_nodes) * num_heads + h] = acc;
  }
  if constexpr (kSaveB2) { if (tid == 0) tma_store_wait_read<0>(); }
}

// =============================================================================
// GEN32 B1 (Dh <= 32, arbitrary H >= 1): w32, w64, w128
// =============================================================================
template <bool kSaveB2, int kMode>
__device__ __forceinline__ void attn_b1_gen32_w32_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int start_ord, int64_t total_p_elems,
    int num_heads, int head_dim, float inv_sqrt_dh) {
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
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const float* p_src = P + p_head_base;
  const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_src)) >> 2) & 3u;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, t = lane & 3;

  if (tid == 0) { mbarrier_init(&mbar, 1); tma_issue_load_unaligned(sFlat, p_src, L * L, &mbar); }
  if (tid < kMaxW) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  load_tok32_gen<kMaxW, kThreads>(uKV.sKV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  load_tok32_gen<kMaxW, kThreads>(sQG, sTok, grad_out, D_e, head_col, L, head_dim, tid);
  __syncthreads();

  const int q_base = warp * 16;
  const int r0 = q_base + groupID, r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L), r1_ok = (r1 < L);

  float dP[kNTiles][4];
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) { dP[nt][0] = 0.f; dP[nt][1] = 0.f; dP[nt][2] = 0.f; dP[nt][3] = 0.f; }

  const uint32_t ldm_a_row = lane & 15, ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7, ldm_b_col = ((lane >> 3) & 1) << 2;

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0_u, a1_u, a2_u, a3_u;
    ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&sQG[swiz32(q_base + ldm_a_row, k_off + ldm_a_col)]));
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                       __uint_as_float(a2_u), __uint_as_float(a3_u),
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const uint32_t n_off = nt << 3;
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u, smem_addr(&uKV.sKV[swiz32(n_off + ldm_b_row, k_off + ldm_b_col)]));
      mma_m16n8k8_presplit_a<kMode>(
          dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  if (tid == 0) mbarrier_wait_parity(&mbar, 0);
  __syncthreads();

  if constexpr (kSaveB2) {
    float* gmem_dst = dP_out + p_head_base;
    const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
      if (r0_ok) { if (c0 < L) uKV.sDPFlat[pad + r0 * L + c0] = dP[nt][0]; if (c1 < L) uKV.sDPFlat[pad + r0 * L + c1] = dP[nt][1]; }
      if (r1_ok) { if (c0 < L) uKV.sDPFlat[pad + r1 * L + c0] = dP[nt][2]; if (c1 < L) uKV.sDPFlat[pad + r1 * L + c1] = dP[nt][3]; }
    }
    fence_proxy_async_cta();
    __syncthreads();
    if (tid == 0) { tma_issue_store_unaligned(gmem_dst, uKV.sDPFlat, L * L); tma_store_wait_read<0>(); }
    __syncthreads();
  }

  load_tok32_gen<kMaxW, kThreads>(uKV.sKV, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);

  float D0 = 0.0f, D1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    D0 = __fmaf_rn(p0, dP[nt][0], D0); D0 = __fmaf_rn(p1, dP[nt][1], D0);
    D1 = __fmaf_rn(p2, dP[nt][2], D1); D1 = __fmaf_rn(p3, dP[nt][3], D1);
  }
  D0 = quad_reduce_sum(D0); D1 = quad_reduce_sum(D1);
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

  float dV[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  const int j0 = r0, j1 = r1;
  const bool j0_ok = r0_ok, j1_ok = r1_ok;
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
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(j0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sQG[swiz32(j1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(sQG, sTok, dqkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  __syncthreads();

  float* dl_dst = kSaveB2 ? (dL_out + p_head_base) : nullptr;
  const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
  #pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c0 = (nt << 3) + (t << 1), c1 = c0 + 1;
    if constexpr (kSaveB2) {
      if (r0_ok) { if (c0 < L) sFlat[pad_dl + r0 * L + c0] = dP[nt][0]; if (c1 < L) sFlat[pad_dl + r0 * L + c1] = dP[nt][1]; }
      if (r1_ok) { if (c0 < L) sFlat[pad_dl + r1 * L + c0] = dP[nt][2]; if (c1 < L) sFlat[pad_dl + r1 * L + c1] = dP[nt][3]; }
    } else {
      sFlat[swiz32(r0, c0)] = (r0_ok && c0 < L) ? dP[nt][0] : 0.0f;
      sFlat[swiz32(r0, c1)] = (r0_ok && c1 < L) ? dP[nt][1] : 0.0f;
      sFlat[swiz32(r1, c0)] = (r1_ok && c0 < L) ? dP[nt][2] : 0.0f;
      sFlat[swiz32(r1, c1)] = (r1_ok && c1 < L) ? dP[nt][3] : 0.0f;
    }
  }
  if constexpr (kSaveB2) fence_proxy_async_cta();
  load_tok32_gen<kMaxW, kThreads>(sQG, sTok, qkv, qkv_stride, head_col, L, head_dim, tid);
  __syncthreads();
  if constexpr (kSaveB2) {
    if (tid == 0) tma_issue_store_unaligned(dl_dst, sFlat, L * L);
    __syncthreads();
  }

  float dQ[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll
  for (int kt = 0; kt < kNTiles; ++kt) {
    const uint32_t k_off = kt << 3;
    float da0, da1, da2, da3;
    frag_d_to_a(dP[kt][0], dP[kt][1], dP[kt][2], dP[kt][3], lane, da0, da1, da2, da3);
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(da0, da1, da2, da3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t d_off = dt << 3;
      const float b0 = uKV.sKV[swiz32(k_off + t,     d_off + groupID)];
      const float b1 = uKV.sKV[swiz32(k_off + t + 4, d_off + groupID)];
      mma_m16n8k8_presplit_a<kMode>(
          dQ[dt][0], dQ[dt][1], dQ[dt][2], dQ[dt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
    }
  }
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r0, c)]) = make_float2(__fmul_rn(dQ[dt][0], inv_sqrt_dh), __fmul_rn(dQ[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r1, c)]) = make_float2(__fmul_rn(dQ[dt][2], inv_sqrt_dh), __fmul_rn(dQ[dt][3], inv_sqrt_dh));
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(uKV.sKV, sTok, dqkv, qkv_stride, head_col, L, head_dim, tid);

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
      a0 = sFlat[swiz32(i0, j0)]; a1 = sFlat[swiz32(i0, j1)];
      a2 = sFlat[swiz32(i1, j0)]; a3 = sFlat[swiz32(i1, j1)];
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
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(j0, c)]) = make_float2(__fmul_rn(dK[dt][0], inv_sqrt_dh), __fmul_rn(dK[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sQG[swiz32(j1, c)]) = make_float2(__fmul_rn(dK[dt][2], inv_sqrt_dh), __fmul_rn(dK[dt][3], inv_sqrt_dh));
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(sQG, sTok, dqkv, qkv_stride, D_e + head_col, L, head_dim, tid);

  if (tid >= 1 && tid < L && tid < kMaxW && d_biasH != nullptr) {
    float acc = 0.0f;
    for (int i = 0; i < L; ++i) acc = __fadd_rn(acc, kSaveB2 ? sFlat[pad_dl + i * L + tid] : sFlat[swiz32(i, tid)]);
    d_biasH[static_cast<int64_t>(sTok[tid] - n_nodes) * num_heads + h] = acc;
  }
  if constexpr (kSaveB2) { if (tid == 0) tma_store_wait_read<0>(); }
}

template <bool kSaveB2, int kMode>
__device__ __forceinline__ void attn_b1_gen32_w64_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int start_ord, int64_t total_p_elems,
    int num_heads, int head_dim, float inv_sqrt_dh) {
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
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > kMaxW) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const float* p_src = P + p_head_base;
  const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_src)) >> 2) & 3u;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, t = lane & 3;
  const int qw = warp >> 1, kw = warp & 1;
  const int q_base = qw * 16, k_base = kw * 32, d_base = kw * 16;
  const int r0 = q_base + groupID, r1 = q_base + groupID + 8;
  const bool r0_ok = (r0 < L), r1_ok = (r1 < L);

  if (tid == 0) { mbarrier_init(&mbar, 1); tma_issue_load_unaligned(sFlat, p_src, L * L, &mbar); }
  if (tid < kMaxW) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  load_tok32_gen<kMaxW, kThreads>(uKV.sKV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  load_tok32_gen<kMaxW, kThreads>(sQG, sTok, grad_out, D_e, head_col, L, head_dim, tid);
  __syncthreads();

  float dP[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  const uint32_t ldm_a_row = lane & 15, ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7, ldm_b_col = ((lane >> 3) & 1) << 2;

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t k_off = ks << 3;
    uint32_t a0_u, a1_u, a2_u, a3_u;
    ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&sQG[swiz32(q_base + ldm_a_row, k_off + ldm_a_col)]));
    uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
    presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                       __uint_as_float(a2_u), __uint_as_float(a3_u),
                       a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t n_off = static_cast<uint32_t>(k_base) + (nt << 3);
      uint32_t b0_u, b1_u;
      ldmatrix_x2(b0_u, b1_u, smem_addr(&uKV.sKV[swiz32(n_off + ldm_b_row, k_off + ldm_b_col)]));
      mma_m16n8k8_presplit_a<kMode>(
          dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
          a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
          __uint_as_float(b0_u), __uint_as_float(b1_u));
    }
  }

  if (tid == 0) mbarrier_wait_parity(&mbar, 0);
  __syncthreads();

  if constexpr (kSaveB2) {
    #pragma unroll
    for (int blk = 0; blk < kMaxW; blk += kStageRows) {
      if (blk < L) {
        const int n_rows = min(kStageRows, L - blk);
        float* gmem_dst = dP_out + p_head_base + static_cast<int64_t>(blk) * L;
        const uint32_t pad = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gmem_dst)) >> 2) & 3u;
        if (q_base >= blk && q_base < blk + kStageRows) {
          const int lr0 = r0 - blk, lr1 = r1 - blk;
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
            if (r0_ok) { if (c0 < L) uKV.sDPFlat[pad + lr0 * L + c0] = dP[nt][0]; if (c1 < L) uKV.sDPFlat[pad + lr0 * L + c1] = dP[nt][1]; }
            if (r1_ok) { if (c0 < L) uKV.sDPFlat[pad + lr1 * L + c0] = dP[nt][2]; if (c1 < L) uKV.sDPFlat[pad + lr1 * L + c1] = dP[nt][3]; }
          }
        }
        fence_proxy_async_cta();
        __syncthreads();
        if (tid == 0) { tma_issue_store_unaligned(gmem_dst, uKV.sDPFlat, n_rows * L); tma_store_wait_read<0>(); }
        __syncthreads();
      }
    }
  }
  load_tok32_gen<kMaxW, kThreads>(uKV.sKV, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);

  float pD0 = 0.0f, pD1 = 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    const float p0 = (r0_ok && c0 < L) ? sFlat[pad_p + r0 * L + c0] : 0.0f;
    const float p1 = (r0_ok && c1 < L) ? sFlat[pad_p + r0 * L + c1] : 0.0f;
    const float p2 = (r1_ok && c0 < L) ? sFlat[pad_p + r1 * L + c0] : 0.0f;
    const float p3 = (r1_ok && c1 < L) ? sFlat[pad_p + r1 * L + c1] : 0.0f;
    pD0 = __fmaf_rn(p0, dP[nt][0], pD0); pD0 = __fmaf_rn(p1, dP[nt][1], pD0);
    pD1 = __fmaf_rn(p2, dP[nt][2], pD1); pD1 = __fmaf_rn(p3, dP[nt][3], pD1);
  }
  pD0 = quad_reduce_sum(pD0); pD1 = quad_reduce_sum(pD1);
  if (t == 0) { sD[r0][kw] = pD0; sD[r1][kw] = pD1; }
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

  float dV[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(r0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sQG[swiz32(r1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(sQG, sTok, dqkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  __syncthreads();

  load_tok32_gen<kMaxW, kThreads>(sQG, sTok, qkv, qkv_stride, head_col, L, head_dim, tid);

  float* dl_dst = kSaveB2 ? (dL_out + p_head_base) : nullptr;
  const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = k_base + (nt << 3) + (t << 1), c1 = c0 + 1;
    if constexpr (kSaveB2) {
      if (r0_ok) { if (c0 < L) sFlat[pad_dl + r0 * L + c0] = dP[nt][0]; if (c1 < L) sFlat[pad_dl + r0 * L + c1] = dP[nt][1]; }
      if (r1_ok) { if (c0 < L) sFlat[pad_dl + r1 * L + c0] = dP[nt][2]; if (c1 < L) sFlat[pad_dl + r1 * L + c1] = dP[nt][3]; }
    } else {
      sFlat[swiz64(r0, c0)] = (r0_ok && c0 < L) ? dP[nt][0] : 0.0f;
      sFlat[swiz64(r0, c1)] = (r0_ok && c1 < L) ? dP[nt][1] : 0.0f;
      sFlat[swiz64(r1, c0)] = (r1_ok && c0 < L) ? dP[nt][2] : 0.0f;
      sFlat[swiz64(r1, c1)] = (r1_ok && c1 < L) ? dP[nt][3] : 0.0f;
    }
  }
  if constexpr (kSaveB2) fence_proxy_async_cta();
  __syncthreads();
  if constexpr (kSaveB2) {
    if (tid == 0) tma_issue_store_unaligned(dl_dst, sFlat, L * L);
    __syncthreads();
  }

  float dQ[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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
      a0 = sFlat[swiz64(r0, k0)]; a1 = sFlat[swiz64(r1, k0)];
      a2 = sFlat[swiz64(r0, k1)]; a3 = sFlat[swiz64(r1, k1)];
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
  __syncthreads();
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r0, c)]) = make_float2(__fmul_rn(dQ[dt][0], inv_sqrt_dh), __fmul_rn(dQ[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&uKV.sKV[swiz32(r1, c)]) = make_float2(__fmul_rn(dQ[dt][2], inv_sqrt_dh), __fmul_rn(dQ[dt][3], inv_sqrt_dh));
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(uKV.sKV, sTok, dqkv, qkv_stride, head_col, L, head_dim, tid);

  float dK[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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
      a0 = sFlat[swiz64(i0, r0)]; a1 = sFlat[swiz64(i0, r1)];
      a2 = sFlat[swiz64(i1, r0)]; a3 = sFlat[swiz64(i1, r1)];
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
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const uint32_t c = static_cast<uint32_t>(d_base) + (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sQG[swiz32(r0, c)]) = make_float2(__fmul_rn(dK[dt][0], inv_sqrt_dh), __fmul_rn(dK[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sQG[swiz32(r1, c)]) = make_float2(__fmul_rn(dK[dt][2], inv_sqrt_dh), __fmul_rn(dK[dt][3], inv_sqrt_dh));
  }
  {
    const int bj = tid & 63, part = tid >> 6;
    float pacc = 0.0f;
    if (bj >= 1 && bj < L) {
      for (int i = part; i < L; i += 4)
        pacc = __fadd_rn(pacc, kSaveB2 ? sFlat[pad_dl + i * L + bj] : sFlat[swiz64(i, bj)]);
    }
    uKV.sKV[part * 64 + bj] = pacc;
  }
  __syncthreads();
  flush_tok32_gen_cs<kMaxW, kThreads>(sQG, sTok, dqkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if (tid >= 1 && tid < L && tid < kMaxW && d_biasH != nullptr) {
    const float acc = __fadd_rn(
        __fadd_rn(uKV.sKV[tid], uKV.sKV[64 + tid]),
        __fadd_rn(uKV.sKV[128 + tid], uKV.sKV[192 + tid]));
    d_biasH[static_cast<int64_t>(sTok[tid] - n_nodes) * num_heads + h] = acc;
  }
  if constexpr (kSaveB2) { if (tid == 0) tma_store_wait_read<0>(); }
}

template <bool kSaveB2, int kMode>
__device__ __forceinline__ void attn_b1_gen32_w128_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int start_ord, int64_t total_p_elems,
    int num_heads, int head_dim, float inv_sqrt_dh) {
  alignas(16) __shared__ float sV[128 * 32];
  alignas(16) __shared__ float sK[128 * 32];
  alignas(16) __shared__ float sBuf[16 * 128 + 4];
  alignas(16) __shared__ float sQG[16 * 32];
  alignas(16) __shared__ float sDQ[16 * 32];
  alignas(16) __shared__ float sD[16][8];
  __shared__ int32_t sTok[128];
  alignas(8) __shared__ uint64_t mbar;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > 128) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, t = lane & 3;
  const int j_base = warp * 16;

  if (tid == 0) mbarrier_init(&mbar, 1);
  if (tid < 128) {
    sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  load_tok32_gen<128, 256>(sV, sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  load_tok32_gen<128, 256>(sK, sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  __syncthreads();

  float dK[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dV[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float bias_acc = 0.0f;

  const uint32_t ldm_a_row = lane & 15, ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7, ldm_b_col = ((lane >> 3) & 1) << 2;
  const int j0 = j_base + groupID, j1 = j_base + groupID + 8;
  const bool j0_ok = (j0 < L), j1_ok = (j1 < L);
  uint32_t mbar_parity = 0;

  for (int q_base = 0; q_base < L; q_base += 16) {
    const int q_cnt = min(16, L - q_base);
    const float* p_slab = P + p_head_base + static_cast<int64_t>(q_base) * L;
    const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_slab)) >> 2) & 3u;

    if (tid == 0) tma_issue_load_unaligned(sBuf, p_slab, q_cnt * L, &mbar);
    for (int idx = tid; idx < 16 * 32; idx += 256) {
      const uint32_t row = idx >> 5, col = idx & 31;
      const int q_idx = q_base + static_cast<int>(row);
      float v = 0.0f;
      if (q_idx < L && static_cast<int>(col) < head_dim) {
        v = __ldg(grad_out + static_cast<int64_t>(sTok[q_idx]) * D_e + head_col + col);
      }
      sQG[swiz32(row, col)] = v;
    }
    __syncthreads();

    float dP[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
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

    const bool lr0_ok = (groupID < q_cnt), lr1_ok = (groupID + 8 < q_cnt);
    float pD0 = 0.0f, pD1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      const float p0 = (lr0_ok && c0 < L) ? sBuf[pad_p + groupID * L + c0] : 0.0f;
      const float p1 = (lr0_ok && c1 < L) ? sBuf[pad_p + groupID * L + c1] : 0.0f;
      const float p2 = (lr1_ok && c0 < L) ? sBuf[pad_p + (groupID + 8) * L + c0] : 0.0f;
      const float p3 = (lr1_ok && c1 < L) ? sBuf[pad_p + (groupID + 8) * L + c1] : 0.0f;
      pD0 = __fmaf_rn(p0, dP[nt][0], pD0); pD0 = __fmaf_rn(p1, dP[nt][1], pD0);
      pD1 = __fmaf_rn(p2, dP[nt][2], pD1); pD1 = __fmaf_rn(p3, dP[nt][3], pD1);
    }
    pD0 = quad_reduce_sum(pD0); pD1 = quad_reduce_sum(pD1);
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
    for (int ww = 0; ww < 8; ++ww) { D0 = __fadd_rn(D0, sD[groupID][ww]); D1 = __fadd_rn(D1, sD[groupID + 8][ww]); }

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

    for (int idx = tid; idx < 16 * 32; idx += 256) {
      const uint32_t row = idx >> 5, col = idx & 31;
      const int q_idx = q_base + static_cast<int>(row);
      float v = 0.0f;
      if (q_idx < L && static_cast<int>(col) < head_dim) {
        v = __ldg(qkv + static_cast<int64_t>(sTok[q_idx]) * qkv_stride + head_col + col);
      }
      sQG[swiz32(row, col)] = v;
    }

    if constexpr (kSaveB2) {
      float* dp_dst = dP_out + p_head_base + static_cast<int64_t>(q_base) * L;
      const uint32_t pad_dp = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp_dst)) >> 2) & 3u;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
        if (lr0_ok) { if (c0 < L) sBuf[pad_dp + groupID * L + c0] = dP[nt][0]; if (c1 < L) sBuf[pad_dp + groupID * L + c1] = dP[nt][1]; }
        if (lr1_ok) { if (c0 < L) sBuf[pad_dp + (groupID + 8) * L + c0] = dP[nt][2]; if (c1 < L) sBuf[pad_dp + (groupID + 8) * L + c1] = dP[nt][3]; }
      }
      fence_proxy_async_cta();
      __syncthreads();
      if (tid == 0) { tma_issue_store_unaligned(dp_dst, sBuf, q_cnt * L); tma_store_wait_read<0>(); }
      __syncthreads();
    }

    float* dl_dst = kSaveB2 ? (dL_out + p_head_base + static_cast<int64_t>(q_base) * L) : nullptr;
    const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      if constexpr (kSaveB2) {
        if (lr0_ok) { if (c0 < L) sBuf[pad_dl + groupID * L + c0] = dL[nt][0]; if (c1 < L) sBuf[pad_dl + groupID * L + c1] = dL[nt][1]; }
        if (lr1_ok) { if (c0 < L) sBuf[pad_dl + (groupID + 8) * L + c0] = dL[nt][2]; if (c1 < L) sBuf[pad_dl + (groupID + 8) * L + c1] = dL[nt][3]; }
      } else {
        sBuf[swiz128(groupID, c0)] = (lr0_ok && c0 < L) ? dL[nt][0] : 0.0f;
        sBuf[swiz128(groupID, c1)] = (lr0_ok && c1 < L) ? dL[nt][1] : 0.0f;
        sBuf[swiz128(groupID + 8, c0)] = (lr1_ok && c0 < L) ? dL[nt][2] : 0.0f;
        sBuf[swiz128(groupID + 8, c1)] = (lr1_ok && c1 < L) ? dL[nt][3] : 0.0f;
      }
    }
    if constexpr (kSaveB2) fence_proxy_async_cta();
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
        a0 = sBuf[swiz128(i0, j0)]; a1 = sBuf[swiz128(i0, j1)];
        a2 = sBuf[swiz128(i1, j0)]; a3 = sBuf[swiz128(i1, j1)];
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
        a0 = sBuf[swiz128(groupID, k0)]; a1 = sBuf[swiz128(groupID + 8, k0)];
        a2 = sBuf[swiz128(groupID, k1)]; a3 = sBuf[swiz128(groupID + 8, k1)];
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
          __fmul_rn(__fadd_rn(dq0, p0.x), inv_sqrt_dh), __fmul_rn(__fadd_rn(dq1, p0.y), inv_sqrt_dh));
      *reinterpret_cast<float2*>(&sDQ[swiz32(groupID + 8, c)]) = make_float2(
          __fmul_rn(__fadd_rn(dq2, p1.x), inv_sqrt_dh), __fmul_rn(__fadd_rn(dq3, p1.y), inv_sqrt_dh));
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 32; idx += 256) {
      const uint32_t row = idx >> 5, col = idx & 31;
      const int gr = q_base + static_cast<int>(row);
      if (gr < L && static_cast<int>(col) < head_dim) {
        st_global_cs_f32(dqkv + static_cast<int64_t>(sTok[gr]) * qkv_stride + head_col + col, sDQ[swiz32(row, col)]);
      }
    }
    if constexpr (kSaveB2) { if (tid == 0) tma_store_wait_read<0>(); }
    fence_proxy_async_cta();
    __syncthreads();
  }

  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sK[swiz32(j0, c)]) = make_float2(__fmul_rn(dK[dt][0], inv_sqrt_dh), __fmul_rn(dK[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sK[swiz32(j1, c)]) = make_float2(__fmul_rn(dK[dt][2], inv_sqrt_dh), __fmul_rn(dK[dt][3], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sV[swiz32(j0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sV[swiz32(j1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok32_gen_cs<128, 256>(sK, sTok, dqkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  flush_tok32_gen_cs<128, 256>(sV, sTok, dqkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);

  if (lane < 16 && d_biasH != nullptr) {
    const int j = j_base + lane;
    if (j >= 1 && j < L) d_biasH[static_cast<int64_t>(sTok[j] - n_nodes) * num_heads + h] = bias_acc;
  }
}

struct alignas(16) B1W128Gen64Smem {
  float sV[128 * 64];         // 32,768 B
  float sK[128 * 64];         // 32,768 B
  float sBuf[16 * 128 + 4];   //  8,208 B
  float sQG[16 * 64];         //  4,096 B
  float sDQ[16 * 64];         //  4,096 B
  float sD[16][8];            //    512 B
  int32_t sTok[128];          //    512 B
  alignas(8) uint64_t mbar;   //      8 B
};
static_assert(sizeof(B1W128Gen64Smem) <= 84000, "B1W128Gen64Smem fits 99KB dynamic SMEM");

template <bool kSaveB2, int kMode, bool kExactDh64>
__device__ __forceinline__ void attn_b1_gen64_w128_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int start_ord, int64_t total_p_elems,
    int num_heads, int head_dim, float inv_sqrt_dh) {
  extern __shared__ char smem_raw[];
  B1W128Gen64Smem& sm = *reinterpret_cast<B1W128Gen64Smem*>(smem_raw);

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || L > 128) return;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, t = lane & 3;
  const int j_base = warp * 16;

  if (tid == 0) mbarrier_init(&sm.mbar, 1);
  if (tid < 128) {
    sm.sTok[tid] = (tid < L) ? ((tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1])) : -1;
  }
  __syncthreads();

  load_tok64_gen<128, 256, kExactDh64>(sm.sV, sm.sTok, qkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);
  load_tok64_gen<128, 256, kExactDh64>(sm.sK, sm.sTok, qkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  if constexpr (kExactDh64) { cp_async_commit(); cp_async_wait<0>(); }
  __syncthreads();

  float dK[8][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},
                    {0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dV[8][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},
                    {0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float bias_acc = 0.0f;

  const uint32_t ldm_a_row = lane & 15, ldm_a_col = (lane >> 4) << 2;
  const uint32_t ldm_b_row = lane & 7, ldm_b_col = ((lane >> 3) & 1) << 2;
  const int j0 = j_base + groupID, j1 = j_base + groupID + 8;
  const bool j0_ok = (j0 < L), j1_ok = (j1 < L);
  uint32_t mbar_parity = 0;

  for (int q_base = 0; q_base < L; q_base += 16) {
    const int q_cnt = min(16, L - q_base);
    const float* p_slab = P + p_head_base + static_cast<int64_t>(q_base) * L;
    const uint32_t pad_p = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p_slab)) >> 2) & 3u;

    if (tid == 0) tma_issue_load_unaligned(sm.sBuf, p_slab, q_cnt * L, &sm.mbar);
    if constexpr (kExactDh64) {
      const uint32_t row = tid >> 4, col = (tid & 15) << 2;
      const int q_idx = q_base + static_cast<int>(row);
      const bool valid = (q_idx < L);
      const int64_t tok = valid ? static_cast<int64_t>(sm.sTok[q_idx]) : 0;
      cp_async_cg_16_pred(&sm.sQG[swiz64(row, col)], grad_out + tok * D_e + head_col + col, valid);
      cp_async_commit(); cp_async_wait<0>();
    } else {
      for (int idx = tid; idx < 16 * 64; idx += 256) {
        const uint32_t row = idx >> 6, col = idx & 63;
        const int q_idx = q_base + static_cast<int>(row);
        float v = 0.0f;
        if (q_idx < L && static_cast<int>(col) < head_dim) {
          v = __ldg(grad_out + static_cast<int64_t>(sm.sTok[q_idx]) * D_e + head_col + col);
        }
        sm.sQG[swiz64(row, col)] = v;
      }
    }
    __syncthreads();

    float dP[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    #pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      const uint32_t k_off = ks << 3;
      uint32_t a0_u, a1_u, a2_u, a3_u;
      ldmatrix_x4(a0_u, a1_u, a2_u, a3_u, smem_addr(&sm.sQG[swiz64(ldm_a_row, k_off + ldm_a_col)]));
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(__uint_as_float(a0_u), __uint_as_float(a1_u),
                         __uint_as_float(a2_u), __uint_as_float(a3_u),
                         a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const uint32_t n_off = static_cast<uint32_t>(j_base) + (nt << 3);
        uint32_t b0_u, b1_u;
        ldmatrix_x2(b0_u, b1_u, smem_addr(&sm.sV[swiz64(n_off + ldm_b_row, k_off + ldm_b_col)]));
        mma_m16n8k8_presplit_a<kMode>(
            dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l,
            __uint_as_float(b0_u), __uint_as_float(b1_u));
      }
    }

    if (tid == 0) mbarrier_wait_parity(&sm.mbar, mbar_parity);
    mbar_parity ^= 1u;
    __syncthreads();

    const bool lr0_ok = (groupID < q_cnt), lr1_ok = (groupID + 8 < q_cnt);
    float pD0 = 0.0f, pD1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      const float p0 = (lr0_ok && c0 < L) ? sm.sBuf[pad_p + groupID * L + c0] : 0.0f;
      const float p1 = (lr0_ok && c1 < L) ? sm.sBuf[pad_p + groupID * L + c1] : 0.0f;
      const float p2 = (lr1_ok && c0 < L) ? sm.sBuf[pad_p + (groupID + 8) * L + c0] : 0.0f;
      const float p3 = (lr1_ok && c1 < L) ? sm.sBuf[pad_p + (groupID + 8) * L + c1] : 0.0f;
      pD0 = __fmaf_rn(p0, dP[nt][0], pD0); pD0 = __fmaf_rn(p1, dP[nt][1], pD0);
      pD1 = __fmaf_rn(p2, dP[nt][2], pD1); pD1 = __fmaf_rn(p3, dP[nt][3], pD1);
    }
    pD0 = quad_reduce_sum(pD0); pD1 = quad_reduce_sum(pD1);
    if (t == 0) { sm.sD[groupID][warp] = pD0; sm.sD[groupID + 8][warp] = pD1; }

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      const int i0 = (kt << 3) + t, i1 = i0 + 4;
      const float a0 = (i0 < q_cnt && j0_ok) ? sm.sBuf[pad_p + i0 * L + j0] : 0.0f;
      const float a1 = (i0 < q_cnt && j1_ok) ? sm.sBuf[pad_p + i0 * L + j1] : 0.0f;
      const float a2 = (i1 < q_cnt && j0_ok) ? sm.sBuf[pad_p + i1 * L + j0] : 0.0f;
      const float a3 = (i1 < q_cnt && j1_ok) ? sm.sBuf[pad_p + i1 * L + j1] : 0.0f;
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const uint32_t d_off = dt << 3;
        const float b0 = sm.sQG[swiz64(i0, d_off + groupID)];
        const float b1 = sm.sQG[swiz64(i1, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dV[dt][0], dV[dt][1], dV[dt][2], dV[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }
    __syncthreads();

    float D0 = 0.0f, D1 = 0.0f;
    #pragma unroll
    for (int ww = 0; ww < 8; ++ww) { D0 = __fadd_rn(D0, sm.sD[groupID][ww]); D1 = __fadd_rn(D1, sm.sD[groupID + 8][ww]); }

    float dL[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      const float p0 = (lr0_ok && c0 < L) ? sm.sBuf[pad_p + groupID * L + c0] : 0.0f;
      const float p1 = (lr0_ok && c1 < L) ? sm.sBuf[pad_p + groupID * L + c1] : 0.0f;
      const float p2 = (lr1_ok && c0 < L) ? sm.sBuf[pad_p + (groupID + 8) * L + c0] : 0.0f;
      const float p3 = (lr1_ok && c1 < L) ? sm.sBuf[pad_p + (groupID + 8) * L + c1] : 0.0f;
      dL[nt][0] = __fmul_rn(p0, __fsub_rn(dP[nt][0], D0));
      dL[nt][1] = __fmul_rn(p1, __fsub_rn(dP[nt][1], D0));
      dL[nt][2] = __fmul_rn(p2, __fsub_rn(dP[nt][2], D1));
      dL[nt][3] = __fmul_rn(p3, __fsub_rn(dP[nt][3], D1));
    }
    __syncthreads();

    if constexpr (kExactDh64) {
      const uint32_t row = tid >> 4, col = (tid & 15) << 2;
      const int q_idx = q_base + static_cast<int>(row);
      const bool valid = (q_idx < L);
      const int64_t tok = valid ? static_cast<int64_t>(sm.sTok[q_idx]) : 0;
      cp_async_cg_16_pred(&sm.sQG[swiz64(row, col)], qkv + tok * qkv_stride + head_col + col, valid);
      cp_async_commit();
    } else {
      for (int idx = tid; idx < 16 * 64; idx += 256) {
        const uint32_t row = idx >> 6, col = idx & 63;
        const int q_idx = q_base + static_cast<int>(row);
        float v = 0.0f;
        if (q_idx < L && static_cast<int>(col) < head_dim) {
          v = __ldg(qkv + static_cast<int64_t>(sm.sTok[q_idx]) * qkv_stride + head_col + col);
        }
        sm.sQG[swiz64(row, col)] = v;
      }
    }

    if constexpr (kSaveB2) {
      float* dp_dst = dP_out + p_head_base + static_cast<int64_t>(q_base) * L;
      const uint32_t pad_dp = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp_dst)) >> 2) & 3u;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
        if (lr0_ok) { if (c0 < L) sm.sBuf[pad_dp + groupID * L + c0] = dP[nt][0]; if (c1 < L) sm.sBuf[pad_dp + groupID * L + c1] = dP[nt][1]; }
        if (lr1_ok) { if (c0 < L) sm.sBuf[pad_dp + (groupID + 8) * L + c0] = dP[nt][2]; if (c1 < L) sm.sBuf[pad_dp + (groupID + 8) * L + c1] = dP[nt][3]; }
      }
      fence_proxy_async_cta();
      __syncthreads();
      if (tid == 0) { tma_issue_store_unaligned(dp_dst, sm.sBuf, q_cnt * L); tma_store_wait_read<0>(); }
      __syncthreads();
    }

    float* dl_dst = kSaveB2 ? (dL_out + p_head_base + static_cast<int64_t>(q_base) * L) : nullptr;
    const uint32_t pad_dl = kSaveB2 ? ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dl_dst)) >> 2) & 3u) : 0u;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = j_base + (nt << 3) + (t << 1), c1 = c0 + 1;
      if constexpr (kSaveB2) {
        if (lr0_ok) { if (c0 < L) sm.sBuf[pad_dl + groupID * L + c0] = dL[nt][0]; if (c1 < L) sm.sBuf[pad_dl + groupID * L + c1] = dL[nt][1]; }
        if (lr1_ok) { if (c0 < L) sm.sBuf[pad_dl + (groupID + 8) * L + c0] = dL[nt][2]; if (c1 < L) sm.sBuf[pad_dl + (groupID + 8) * L + c1] = dL[nt][3]; }
      } else {
        sm.sBuf[swiz128(groupID, c0)] = (lr0_ok && c0 < L) ? dL[nt][0] : 0.0f;
        sm.sBuf[swiz128(groupID, c1)] = (lr0_ok && c1 < L) ? dL[nt][1] : 0.0f;
        sm.sBuf[swiz128(groupID + 8, c0)] = (lr1_ok && c0 < L) ? dL[nt][2] : 0.0f;
        sm.sBuf[swiz128(groupID + 8, c1)] = (lr1_ok && c1 < L) ? dL[nt][3] : 0.0f;
      }
    }
    if constexpr (kSaveB2) fence_proxy_async_cta();
    if constexpr (kExactDh64) cp_async_wait<0>();
    __syncthreads();
    if constexpr (kSaveB2) {
      if (tid == 0) tma_issue_store_unaligned(dl_dst, sm.sBuf, q_cnt * L);
      __syncthreads();
    }

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      const int i0 = (kt << 3) + t, i1 = i0 + 4;
      float a0, a1, a2, a3;
      if constexpr (kSaveB2) {
        a0 = (i0 < q_cnt && j0_ok) ? sm.sBuf[pad_dl + i0 * L + j0] : 0.0f;
        a1 = (i0 < q_cnt && j1_ok) ? sm.sBuf[pad_dl + i0 * L + j1] : 0.0f;
        a2 = (i1 < q_cnt && j0_ok) ? sm.sBuf[pad_dl + i1 * L + j0] : 0.0f;
        a3 = (i1 < q_cnt && j1_ok) ? sm.sBuf[pad_dl + i1 * L + j1] : 0.0f;
      } else {
        a0 = sm.sBuf[swiz128(i0, j0)]; a1 = sm.sBuf[swiz128(i0, j1)];
        a2 = sm.sBuf[swiz128(i1, j0)]; a3 = sm.sBuf[swiz128(i1, j1)];
      }
      uint32_t a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l;
      presplit_a4<kMode>(a0, a1, a2, a3, a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l);
      #pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const uint32_t d_off = dt << 3;
        const float b0 = sm.sQG[swiz64(i0, d_off + groupID)];
        const float b1 = sm.sQG[swiz64(i1, d_off + groupID)];
        mma_m16n8k8_presplit_a<kMode>(
            dK[dt][0], dK[dt][1], dK[dt][2], dK[dt][3],
            a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l, b0, b1);
      }
    }

    if (lane < 16) {
      const int j = j_base + lane;
      if (j >= 1 && j < L) {
        for (int ii = 0; ii < q_cnt; ++ii) {
          bias_acc = __fadd_rn(bias_acc, kSaveB2 ? sm.sBuf[pad_dl + ii * L + j] : sm.sBuf[swiz128(ii, j)]);
        }
      }
    }

    const uint32_t d_off = static_cast<uint32_t>(warp) << 3;
    float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
      const int k0 = (kt << 3) + t, k1 = k0 + 4;
      float a0, a1, a2, a3;
      if constexpr (kSaveB2) {
        a0 = (lr0_ok && k0 < L) ? sm.sBuf[pad_dl + groupID * L + k0] : 0.0f;
        a1 = (lr1_ok && k0 < L) ? sm.sBuf[pad_dl + (groupID + 8) * L + k0] : 0.0f;
        a2 = (lr0_ok && k1 < L) ? sm.sBuf[pad_dl + groupID * L + k1] : 0.0f;
        a3 = (lr1_ok && k1 < L) ? sm.sBuf[pad_dl + (groupID + 8) * L + k1] : 0.0f;
      } else {
        a0 = sm.sBuf[swiz128(groupID, k0)]; a1 = sm.sBuf[swiz128(groupID + 8, k0)];
        a2 = sm.sBuf[swiz128(groupID, k1)]; a3 = sm.sBuf[swiz128(groupID + 8, k1)];
      }
      const float b0 = sm.sK[swiz64(k0, d_off + groupID)];
      const float b1 = sm.sK[swiz64(k1, d_off + groupID)];
      mma_m16n8k8_f32<kMode>(dq0, dq1, dq2, dq3, a0, a1, a2, a3, b0, b1);
    }
    {
      const uint32_t c = d_off + (t << 1);
      *reinterpret_cast<float2*>(&sm.sDQ[swiz64(groupID, c)]) = make_float2(__fmul_rn(dq0, inv_sqrt_dh), __fmul_rn(dq1, inv_sqrt_dh));
      *reinterpret_cast<float2*>(&sm.sDQ[swiz64(groupID + 8, c)]) = make_float2(__fmul_rn(dq2, inv_sqrt_dh), __fmul_rn(dq3, inv_sqrt_dh));
    }
    __syncthreads();
    if constexpr (kExactDh64) {
      const uint32_t row = tid >> 4, col = (tid & 15) << 2;
      const int gr = q_base + static_cast<int>(row);
      if (gr < L) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.sDQ[swiz64(row, col)]);
        st_global_cs_f4(dqkv + static_cast<int64_t>(sm.sTok[gr]) * qkv_stride + head_col + col, v);
      }
    } else {
      for (int idx = tid; idx < 16 * 64; idx += 256) {
        const uint32_t row = idx >> 6, col = idx & 63;
        const int gr = q_base + static_cast<int>(row);
        if (gr < L && static_cast<int>(col) < head_dim) {
          st_global_cs_f32(dqkv + static_cast<int64_t>(sm.sTok[gr]) * qkv_stride + head_col + col, sm.sDQ[swiz64(row, col)]);
        }
      }
    }
    if constexpr (kSaveB2) { if (tid == 0) tma_store_wait_read<0>(); }
    fence_proxy_async_cta();
    __syncthreads();
  }

  #pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const uint32_t c = (dt << 3) + (t << 1);
    *reinterpret_cast<float2*>(&sm.sK[swiz64(j0, c)]) = make_float2(__fmul_rn(dK[dt][0], inv_sqrt_dh), __fmul_rn(dK[dt][1], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sm.sK[swiz64(j1, c)]) = make_float2(__fmul_rn(dK[dt][2], inv_sqrt_dh), __fmul_rn(dK[dt][3], inv_sqrt_dh));
    *reinterpret_cast<float2*>(&sm.sV[swiz64(j0, c)]) = make_float2(dV[dt][0], dV[dt][1]);
    *reinterpret_cast<float2*>(&sm.sV[swiz64(j1, c)]) = make_float2(dV[dt][2], dV[dt][3]);
  }
  __syncthreads();
  flush_tok64_gen_cs<128, 256, kExactDh64>(sm.sK, sm.sTok, dqkv, qkv_stride, D_e + head_col, L, head_dim, tid);
  flush_tok64_gen_cs<128, 256, kExactDh64>(sm.sV, sm.sTok, dqkv, qkv_stride, 2 * D_e + head_col, L, head_dim, tid);

  if (lane < 16 && d_biasH != nullptr) {
    const int j = j_base + lane;
    if (j >= 1 && j < L) d_biasH[static_cast<int64_t>(sm.sTok[j] - n_nodes) * num_heads + h] = bias_acc;
  }
}

// =============================================================================
// Generalized Exact FP32 Streaming Kernels (L > 128, ANY H >= 1, Dh in [1..64])
// =============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_fwd_streaming_gen(
    const float* __restrict__ qkv, const float* __restrict__ log_cutoff,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ out, float* __restrict__ P,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  alignas(16) __shared__ float sQ[16][68];
  alignas(16) __shared__ float sTile[32][68];
  alignas(16) __shared__ float sWarpP[16][36];
  __shared__ int32_t sQTok[16];
  __shared__ int32_t sKTok[32];
  __shared__ float sBias[32];

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || q_block * 16 >= L) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  if (q_off < 0 || ll > (total_p_elems / num_heads)) return;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (p_head_base > total_p_elems - ll) return;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sQ[w4 + r][lane]      = (t_q >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_q) * qkv_stride + head_col + lane)      : 0.0f;
    sQ[w4 + r][lane + 32] = (t_q >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_q) * qkv_stride + head_col + lane + 32) : 0.0f;
  }
  __syncthreads();

  auto load_kv_tile = [&](int tile_base, int64_t slice_off, bool load_bias) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      if (k_idx < L) {
        if (k_idx == 0) { sKTok[tid] = c; if (load_bias) sBias[tid] = 0.0f; }
        else { const int e = csr_edges[row_start + k_idx - 1]; sKTok[tid] = n_nodes + e; if (load_bias) sBias[tid] = log_cutoff[e]; }
      } else { sKTok[tid] = -1; if (load_bias) sBias[tid] = 0.0f; }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane]      = (t_k >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_k) * qkv_stride + slice_off + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_k >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_k) * qkv_stride + slice_off + head_col + lane + 32) : 0.0f;
    }
    __syncthreads();
  };

  float rmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    load_kv_tile(tile_base, D_e, true);
    if (tile_base + lane < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      for (int d = 0; d < head_dim; ++d) {
        const float kv = sTile[lane][d];
        s[0] = __fmaf_rn(sQ[w4 + 0][d], kv, s[0]); s[1] = __fmaf_rn(sQ[w4 + 1][d], kv, s[1]);
        s[2] = __fmaf_rn(sQ[w4 + 2][d], kv, s[2]); s[3] = __fmaf_rn(sQ[w4 + 3][d], kv, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) rmax[r] = fmaxf(rmax[r], __fmaf_rn(s[r], inv_sqrt_dh, bj));
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rmax[r] = warp_reduce_max(rmax[r]);

  float rsum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    load_kv_tile(tile_base, D_e, true);
    if (tile_base + lane < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      for (int d = 0; d < head_dim; ++d) {
        const float kv = sTile[lane][d];
        s[0] = __fmaf_rn(sQ[w4 + 0][d], kv, s[0]); s[1] = __fmaf_rn(sQ[w4 + 1][d], kv, s[1]);
        s[2] = __fmaf_rn(sQ[w4 + 2][d], kv, s[2]); s[3] = __fmaf_rn(sQ[w4 + 3][d], kv, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) rsum[r] = __fadd_rn(rsum[r], expf(__fsub_rn(__fmaf_rn(s[r], inv_sqrt_dh, bj), rmax[r])));
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) rsum[r] = warp_reduce_sum(rsum[r]);

  float o0_lo = 0.f, o1_lo = 0.f, o2_lo = 0.f, o3_lo = 0.f;
  float o0_hi = 0.f, o1_hi = 0.f, o2_hi = 0.f, o3_hi = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    load_kv_tile(tile_base, D_e, true);
    float p_lane[4] = {0.f, 0.f, 0.f, 0.f};
    const int j = tile_base + lane;
    if (j < L) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      for (int d = 0; d < head_dim; ++d) {
        const float kv = sTile[lane][d];
        s[0] = __fmaf_rn(sQ[w4 + 0][d], kv, s[0]); s[1] = __fmaf_rn(sQ[w4 + 1][d], kv, s[1]);
        s[2] = __fmaf_rn(sQ[w4 + 2][d], kv, s[2]); s[3] = __fmaf_rn(sQ[w4 + 3][d], kv, s[3]);
      }
      const float bj = sBias[lane];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const float pv = __fdiv_rn(expf(__fsub_rn(__fmaf_rn(s[r], inv_sqrt_dh, bj), rmax[r])), rsum[r]);
          p_lane[r] = pv;
          P[p_head_base + static_cast<int64_t>(i_base + r) * L + j] = pv;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane]      = (t_v >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_v) * qkv_stride + 2 * D_e + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_v >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_v) * qkv_stride + 2 * D_e + head_col + lane + 32) : 0.0f;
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
      const float4 vlo = make_float4(sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      o0_lo = dot4_fma(p0, vlo, o0_lo); o1_lo = dot4_fma(p1, vlo, o1_lo);
      o2_lo = dot4_fma(p2, vlo, o2_lo); o3_lo = dot4_fma(p3, vlo, o3_lo);
      if (head_dim > 32) {
        const float4 vhi = make_float4(sTile[col + 0][lane + 32], sTile[col + 1][lane + 32], sTile[col + 2][lane + 32], sTile[col + 3][lane + 32]);
        o0_hi = dot4_fma(p0, vhi, o0_hi); o1_hi = dot4_fma(p1, vhi, o1_hi);
        o2_hi = dot4_fma(p2, vhi, o2_hi); o3_hi = dot4_fma(p3, vhi, o3_hi);
      }
    }
    __syncthreads();
  }
  if (lane < head_dim) {
    if (i_base + 0 < L) out[static_cast<int64_t>(sQTok[w4 + 0]) * D_e + head_col + lane] = o0_lo;
    if (i_base + 1 < L) out[static_cast<int64_t>(sQTok[w4 + 1]) * D_e + head_col + lane] = o1_lo;
    if (i_base + 2 < L) out[static_cast<int64_t>(sQTok[w4 + 2]) * D_e + head_col + lane] = o2_lo;
    if (i_base + 3 < L) out[static_cast<int64_t>(sQTok[w4 + 3]) * D_e + head_col + lane] = o3_lo;
  }
  if (lane + 32 < head_dim) {
    if (i_base + 0 < L) out[static_cast<int64_t>(sQTok[w4 + 0]) * D_e + head_col + lane + 32] = o0_hi;
    if (i_base + 1 < L) out[static_cast<int64_t>(sQTok[w4 + 1]) * D_e + head_col + lane + 32] = o1_hi;
    if (i_base + 2 < L) out[static_cast<int64_t>(sQTok[w4 + 2]) * D_e + head_col + lane + 32] = o2_hi;
    if (i_base + 3 < L) out[static_cast<int64_t>(sQTok[w4 + 3]) * D_e + head_col + lane + 32] = o3_hi;
  }
}

template <bool kSaveB2>
__device__ __forceinline__ void attn_b1_stream_pass1_gen_impl(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  alignas(16) __shared__ float sG[16][68];
  alignas(16) __shared__ float sTile[32][68];
  alignas(16) __shared__ float sWarpDS[16][36];
  __shared__ int32_t sQTok[16];
  __shared__ int32_t sKTok[32];

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || q_block * 16 >= L) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  if (q_off < 0 || ll > (total_p_elems / num_heads)) return;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (p_head_base > total_p_elems - ll) return;

  if (tid < 16) {
    const int q_idx = q_block * 16 + tid;
    sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int t_q = sQTok[w4 + r];
    sG[w4 + r][lane]      = (t_q >= 0 && lane < head_dim)      ? __ldg(grad_out + static_cast<int64_t>(t_q) * D_e + head_col + lane)      : 0.0f;
    sG[w4 + r][lane + 32] = (t_q >= 0 && lane + 32 < head_dim) ? __ldg(grad_out + static_cast<int64_t>(t_q) * D_e + head_col + lane + 32) : 0.0f;
  }
  __syncthreads();

  float D[4] = {0.f, 0.f, 0.f, 0.f};
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane]      = (t_v >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_v) * qkv_stride + 2 * D_e + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_v >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_v) * qkv_stride + 2 * D_e + head_col + lane + 32) : 0.0f;
    }
    __syncthreads();
    const int j = tile_base + lane;
    if (j < L) {
      float dp[4] = {0.f, 0.f, 0.f, 0.f};
      for (int d = 0; d < head_dim; ++d) {
        const float vv = sTile[lane][d];
        dp[0] = __fmaf_rn(sG[w4 + 0][d], vv, dp[0]); dp[1] = __fmaf_rn(sG[w4 + 1][d], vv, dp[1]);
        dp[2] = __fmaf_rn(sG[w4 + 2][d], vv, dp[2]); dp[3] = __fmaf_rn(sG[w4 + 3][d], vv, dp[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          if constexpr (kSaveB2) dP_out[off] = dp[r];
          D[r] = __fmaf_rn(P[off], dp[r], D[r]);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) D[r] = warp_reduce_sum(D[r]);

  float dq0_lo = 0.f, dq1_lo = 0.f, dq2_lo = 0.f, dq3_lo = 0.f;
  float dq0_hi = 0.f, dq1_hi = 0.f, dq2_hi = 0.f, dq3_hi = 0.f;
  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int k_idx = tile_base + tid;
      sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_v = sKTok[rr];
      sTile[rr][lane]      = (t_v >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_v) * qkv_stride + 2 * D_e + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_v >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_v) * qkv_stride + 2 * D_e + head_col + lane + 32) : 0.0f;
    }
    __syncthreads();
    float ds_lane[4] = {0.f, 0.f, 0.f, 0.f};
    const int j = tile_base + lane;
    if (j < L) {
      float dp[4] = {0.f, 0.f, 0.f, 0.f};
      for (int d = 0; d < head_dim; ++d) {
        const float vv = sTile[lane][d];
        dp[0] = __fmaf_rn(sG[w4 + 0][d], vv, dp[0]); dp[1] = __fmaf_rn(sG[w4 + 1][d], vv, dp[1]);
        dp[2] = __fmaf_rn(sG[w4 + 2][d], vv, dp[2]); dp[3] = __fmaf_rn(sG[w4 + 3][d], vv, dp[3]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (i_base + r < L) {
          const int64_t off = p_head_base + static_cast<int64_t>(i_base + r) * L + j;
          const float dlv = __fmul_rn(P[off], __fsub_rn(dp[r], D[r]));
          dL_out[off] = dlv;
          ds_lane[r] = __fmul_rn(dlv, inv_sqrt_dh);
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_k = sKTok[rr];
      sTile[rr][lane]      = (t_k >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_k) * qkv_stride + D_e + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_k >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_k) * qkv_stride + D_e + head_col + lane + 32) : 0.0f;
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
      const float4 klo = make_float4(sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      dq0_lo = dot4_fma(ds0, klo, dq0_lo); dq1_lo = dot4_fma(ds1, klo, dq1_lo);
      dq2_lo = dot4_fma(ds2, klo, dq2_lo); dq3_lo = dot4_fma(ds3, klo, dq3_lo);
      if (head_dim > 32) {
        const float4 khi = make_float4(sTile[col + 0][lane + 32], sTile[col + 1][lane + 32], sTile[col + 2][lane + 32], sTile[col + 3][lane + 32]);
        dq0_hi = dot4_fma(ds0, khi, dq0_hi); dq1_hi = dot4_fma(ds1, khi, dq1_hi);
        dq2_hi = dot4_fma(ds2, khi, dq2_hi); dq3_hi = dot4_fma(ds3, khi, dq3_hi);
      }
    }
    __syncthreads();
  }
  if (lane < head_dim) {
    if (i_base + 0 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 0]) * qkv_stride + head_col + lane] = dq0_lo;
    if (i_base + 1 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 1]) * qkv_stride + head_col + lane] = dq1_lo;
    if (i_base + 2 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 2]) * qkv_stride + head_col + lane] = dq2_lo;
    if (i_base + 3 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 3]) * qkv_stride + head_col + lane] = dq3_lo;
  }
  if (lane + 32 < head_dim) {
    if (i_base + 0 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 0]) * qkv_stride + head_col + lane + 32] = dq0_hi;
    if (i_base + 1 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 1]) * qkv_stride + head_col + lane + 32] = dq1_hi;
    if (i_base + 2 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 2]) * qkv_stride + head_col + lane + 32] = dq2_hi;
    if (i_base + 3 < L) dqkv[static_cast<int64_t>(sQTok[w4 + 3]) * qkv_stride + head_col + lane + 32] = dq3_hi;
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_b1_stream_pass2_gen(
    const float* __restrict__ grad_out, const float* __restrict__ qkv,
    const float* __restrict__ P, const float* __restrict__ dL,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ d_biasH,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  alignas(16) __shared__ float sTile[32][68];
  alignas(16) __shared__ float sWarpM[16][36];
  __shared__ int32_t sKTok[16];
  __shared__ int32_t sQTok[32];

  const int k_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  if (L < 1 || k_block * 16 >= L) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, w4 = warp * 4;
  const int j_base = k_block * 16 + w4;
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  if (q_off < 0 || ll > (total_p_elems / num_heads)) return;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (p_head_base > total_p_elems - ll) return;

  if (tid < 16) {
    const int k_idx = k_block * 16 + tid;
    sKTok[tid] = (k_idx < L) ? ((k_idx == 0) ? c : (n_nodes + csr_edges[row_start + k_idx - 1])) : -1;
  }
  __syncthreads();

  float dk0_lo = 0.f, dk1_lo = 0.f, dk2_lo = 0.f, dk3_lo = 0.f;
  float dk0_hi = 0.f, dk1_hi = 0.f, dk2_hi = 0.f, dk3_hi = 0.f;
  float dv0_lo = 0.f, dv1_lo = 0.f, dv2_lo = 0.f, dv3_lo = 0.f;
  float dv0_hi = 0.f, dv1_hi = 0.f, dv2_hi = 0.f, dv3_hi = 0.f;
  float db[4] = {0.f, 0.f, 0.f, 0.f};

  for (int tile_base = 0; tile_base < L; tile_base += 32) {
    if (tid < 32) {
      const int q_idx = tile_base + tid;
      sQTok[tid] = (q_idx < L) ? ((q_idx == 0) ? c : (n_nodes + csr_edges[row_start + q_idx - 1])) : -1;
    }
    __syncthreads();
    const int i = tile_base + lane;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = j_base + r;
      const float dlv = (i < L && j < L) ? dL[p_head_base + static_cast<int64_t>(i) * L + j] : 0.0f;
      sWarpM[w4 + r][lane] = __fmul_rn(dlv, inv_sqrt_dh);
      db[r] = __fadd_rn(db[r], dlv);
    }
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_q = sQTok[rr];
      sTile[rr][lane]      = (t_q >= 0 && lane < head_dim)      ? __ldg(qkv + static_cast<int64_t>(t_q) * qkv_stride + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_q >= 0 && lane + 32 < head_dim) ? __ldg(qkv + static_cast<int64_t>(t_q) * qkv_stride + head_col + lane + 32) : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 m0 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 0][col]);
      const float4 m1 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 1][col]);
      const float4 m2 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 2][col]);
      const float4 m3 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 3][col]);
      const float4 qlo = make_float4(sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      dk0_lo = dot4_fma(m0, qlo, dk0_lo); dk1_lo = dot4_fma(m1, qlo, dk1_lo);
      dk2_lo = dot4_fma(m2, qlo, dk2_lo); dk3_lo = dot4_fma(m3, qlo, dk3_lo);
      if (head_dim > 32) {
        const float4 qhi = make_float4(sTile[col + 0][lane + 32], sTile[col + 1][lane + 32], sTile[col + 2][lane + 32], sTile[col + 3][lane + 32]);
        dk0_hi = dot4_fma(m0, qhi, dk0_hi); dk1_hi = dot4_fma(m1, qhi, dk1_hi);
        dk2_hi = dot4_fma(m2, qhi, dk2_hi); dk3_hi = dot4_fma(m3, qhi, dk3_hi);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = j_base + r;
      sWarpM[w4 + r][lane] = (i < L && j < L) ? P[p_head_base + static_cast<int64_t>(i) * L + j] : 0.0f;
    }
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int t_q = sQTok[rr];
      sTile[rr][lane]      = (t_q >= 0 && lane < head_dim)      ? __ldg(grad_out + static_cast<int64_t>(t_q) * D_e + head_col + lane)      : 0.0f;
      sTile[rr][lane + 32] = (t_q >= 0 && lane + 32 < head_dim) ? __ldg(grad_out + static_cast<int64_t>(t_q) * D_e + head_col + lane + 32) : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int col = 0; col < 32; col += 4) {
      const float4 p0 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 0][col]);
      const float4 p1 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 1][col]);
      const float4 p2 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 2][col]);
      const float4 p3 = *reinterpret_cast<const float4*>(&sWarpM[w4 + 3][col]);
      const float4 glo = make_float4(sTile[col + 0][lane], sTile[col + 1][lane], sTile[col + 2][lane], sTile[col + 3][lane]);
      dv0_lo = dot4_fma(p0, glo, dv0_lo); dv1_lo = dot4_fma(p1, glo, dv1_lo);
      dv2_lo = dot4_fma(p2, glo, dv2_lo); dv3_lo = dot4_fma(p3, glo, dv3_lo);
      if (head_dim > 32) {
        const float4 ghi = make_float4(sTile[col + 0][lane + 32], sTile[col + 1][lane + 32], sTile[col + 2][lane + 32], sTile[col + 3][lane + 32]);
        dv0_hi = dot4_fma(p0, ghi, dv0_hi); dv1_hi = dot4_fma(p1, ghi, dv1_hi);
        dv2_hi = dot4_fma(p2, ghi, dv2_hi); dv3_hi = dot4_fma(p3, ghi, dv3_hi);
      }
    }
    __syncthreads();
  }

  if (lane < head_dim) {
    if (j_base + 0 < L) { const int64_t tk = sKTok[w4 + 0]; dqkv[tk * qkv_stride + D_e + head_col + lane] = dk0_lo; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane] = dv0_lo; }
    if (j_base + 1 < L) { const int64_t tk = sKTok[w4 + 1]; dqkv[tk * qkv_stride + D_e + head_col + lane] = dk1_lo; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane] = dv1_lo; }
    if (j_base + 2 < L) { const int64_t tk = sKTok[w4 + 2]; dqkv[tk * qkv_stride + D_e + head_col + lane] = dk2_lo; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane] = dv2_lo; }
    if (j_base + 3 < L) { const int64_t tk = sKTok[w4 + 3]; dqkv[tk * qkv_stride + D_e + head_col + lane] = dk3_lo; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane] = dv3_lo; }
  }
  if (lane + 32 < head_dim) {
    if (j_base + 0 < L) { const int64_t tk = sKTok[w4 + 0]; dqkv[tk * qkv_stride + D_e + head_col + lane + 32] = dk0_hi; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane + 32] = dv0_hi; }
    if (j_base + 1 < L) { const int64_t tk = sKTok[w4 + 1]; dqkv[tk * qkv_stride + D_e + head_col + lane + 32] = dk1_hi; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane + 32] = dv1_hi; }
    if (j_base + 2 < L) { const int64_t tk = sKTok[w4 + 2]; dqkv[tk * qkv_stride + D_e + head_col + lane + 32] = dk2_hi; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane + 32] = dv2_hi; }
    if (j_base + 3 < L) { const int64_t tk = sKTok[w4 + 3]; dqkv[tk * qkv_stride + D_e + head_col + lane + 32] = dk3_hi; dqkv[tk * qkv_stride + 2 * D_e + head_col + lane + 32] = dv3_hi; }
  }
  #pragma unroll
  for (int r = 0; r < 4; ++r) db[r] = warp_reduce_sum(db[r]);
  if (lane == 0 && d_biasH != nullptr) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = j_base + r;
      if (j >= 1 && j < L) d_biasH[static_cast<int64_t>(sKTok[w4 + r] - n_nodes) * num_heads + h] = db[r];
    }
  }
}

extern "C" __global__ void sm120_sum_heads_gen(
    const float* __restrict__ d_biasH, float* __restrict__ d_bias, int n_edges, int num_heads) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_edges) return;
  const float* p = d_biasH + static_cast<int64_t>(idx) * num_heads;
  float acc = 0.0f;
  for (int h = 0; h < num_heads; ++h) acc = __fadd_rn(acc, p[h]);
  d_bias[idx] = acc;
}

#define FWD_GEN_ARGS \
  const float* __restrict__ qkv, const float* __restrict__ log_cutoff, \
  const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges, \
  const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr, \
  float* __restrict__ out, float* __restrict__ P, int n_nodes, int start_ord, int64_t total_p_elems, \
  int num_heads, int head_dim, float scale_log2e
#define FWD_GEN_PASS qkv, log_cutoff, row_ptr, csr_edges, center_order, quad_ptr, out, P, n_nodes, start_ord, total_p_elems, num_heads, head_dim, scale_log2e

#define B1_GEN_ARGS \
  const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P, \
  const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges, \
  const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr, \
  float* __restrict__ dqkv, float* __restrict__ d_biasH, \
  float* __restrict__ dP_out, float* __restrict__ dL_out, int n_nodes, int start_ord, int64_t total_p_elems, \
  int num_heads, int head_dim, float inv_sqrt_dh
#define B1_GEN_PASS grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr, dqkv, d_biasH, dP_out, dL_out, n_nodes, start_ord, total_p_elems, num_heads, head_dim, inv_sqrt_dh

extern "C" __global__ void __launch_bounds__(64, 8)  sm120_attn_fwd_w32_tf32_gen32(FWD_GEN_ARGS)   { attn_fwd_gen32_w32_w64_impl<32, 2, 0>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_fwd_w64_tf32_gen32(FWD_GEN_ARGS)   { attn_fwd_gen32_w32_w64_impl<64, 4, 0>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_fwd_w128_tf32_gen32(FWD_GEN_ARGS)  { attn_fwd_gen32_w128_impl<0>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 8)  sm120_attn_fwd_w32_3xtf32_gen32(FWD_GEN_ARGS) { attn_fwd_gen32_w32_w64_impl<32, 2, 1>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_fwd_w64_3xtf32_gen32(FWD_GEN_ARGS) { attn_fwd_gen32_w32_w64_impl<64, 4, 1>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_fwd_w128_3xtf32_gen32(FWD_GEN_ARGS){ attn_fwd_gen32_w128_impl<1>(FWD_GEN_PASS); }

extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_fwd_w32_tf32_dh64(FWD_GEN_ARGS)    { attn_fwd_gen64_w32_w64_impl<32, 2, 0, true>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(128, 3) sm120_attn_fwd_w64_tf32_dh64(FWD_GEN_ARGS)    { attn_fwd_gen64_w32_w64_impl<64, 4, 0, true>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_fwd_w128_tf32_dh64(FWD_GEN_ARGS)   { attn_fwd_gen64_w128_impl<0, true>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_fwd_w32_3xtf32_dh64(FWD_GEN_ARGS)  { attn_fwd_gen64_w32_w64_impl<32, 2, 1, true>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(128, 3) sm120_attn_fwd_w64_3xtf32_dh64(FWD_GEN_ARGS)  { attn_fwd_gen64_w32_w64_impl<64, 4, 1, true>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_fwd_w128_3xtf32_dh64(FWD_GEN_ARGS) { attn_fwd_gen64_w128_impl<1, true>(FWD_GEN_PASS); }

extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_fwd_w32_tf32_gen64(FWD_GEN_ARGS)   { attn_fwd_gen64_w32_w64_impl<32, 2, 0, false>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(128, 3) sm120_attn_fwd_w64_tf32_gen64(FWD_GEN_ARGS)   { attn_fwd_gen64_w32_w64_impl<64, 4, 0, false>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_fwd_w128_tf32_gen64(FWD_GEN_ARGS)  { attn_fwd_gen64_w128_impl<0, false>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_fwd_w32_3xtf32_gen64(FWD_GEN_ARGS) { attn_fwd_gen64_w32_w64_impl<32, 2, 1, false>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(128, 3) sm120_attn_fwd_w64_3xtf32_gen64(FWD_GEN_ARGS) { attn_fwd_gen64_w32_w64_impl<64, 4, 1, false>(FWD_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_fwd_w128_3xtf32_gen64(FWD_GEN_ARGS){ attn_fwd_gen64_w128_impl<1, false>(FWD_GEN_PASS); }

extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_b1_w32_s1_tf32_gen32(B1_GEN_ARGS)   { attn_b1_gen32_w32_impl<true, 0>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_b1_w32_s0_tf32_gen32(B1_GEN_ARGS)   { attn_b1_gen32_w32_impl<false, 0>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_tf32_gen32(B1_GEN_ARGS)   { attn_b1_gen32_w64_impl<true, 0>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_tf32_gen32(B1_GEN_ARGS)   { attn_b1_gen32_w64_impl<false, 0>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s1_tf32_gen32(B1_GEN_ARGS)  { attn_b1_gen32_w128_impl<true, 0>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_tf32_gen32(B1_GEN_ARGS)  { attn_b1_gen32_w128_impl<false, 0>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_b1_w32_s1_3xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w32_impl<true, 1>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_b1_w32_s0_3xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w32_impl<false, 1>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_3xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w64_impl<true, 1>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_3xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w64_impl<false, 1>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_3xtf32_gen32(B1_GEN_ARGS){ attn_b1_gen32_w128_impl<true, 1>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_3xtf32_gen32(B1_GEN_ARGS){ attn_b1_gen32_w128_impl<false, 1>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_b1_w32_s1_2xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w32_impl<true, 2>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 6)  sm120_attn_b1_w32_s0_2xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w32_impl<false, 2>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_2xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w64_impl<true, 2>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_2xtf32_gen32(B1_GEN_ARGS) { attn_b1_gen32_w64_impl<false, 2>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w128_s1_2xtf32_gen32(B1_GEN_ARGS){ attn_b1_gen32_w128_impl<true, 2>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_2xtf32_gen32(B1_GEN_ARGS){ attn_b1_gen32_w128_impl<false, 2>(B1_GEN_PASS); }

extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s1_tf32_dh64(B1_GEN_ARGS)    { attn_b1_gen64_w32_impl<true, 0, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s0_tf32_dh64(B1_GEN_ARGS)    { attn_b1_gen64_w32_impl<false, 0, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_tf32_dh64(B1_GEN_ARGS)    { attn_b1_gen64_w64_impl<true, 0, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_tf32_dh64(B1_GEN_ARGS)    { attn_b1_gen64_w64_impl<false, 0, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_tf32_dh64(B1_GEN_ARGS)   { attn_b1_gen64_w128_impl<true, 0, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_tf32_dh64(B1_GEN_ARGS)   { attn_b1_gen64_w128_impl<false, 0, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s1_3xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w32_impl<true, 1, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s0_3xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w32_impl<false, 1, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_3xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w64_impl<true, 1, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_3xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w64_impl<false, 1, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_3xtf32_dh64(B1_GEN_ARGS) { attn_b1_gen64_w128_impl<true, 1, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_3xtf32_dh64(B1_GEN_ARGS) { attn_b1_gen64_w128_impl<false, 1, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s1_2xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w32_impl<true, 2, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s0_2xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w32_impl<false, 2, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_2xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w64_impl<true, 2, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_2xtf32_dh64(B1_GEN_ARGS)  { attn_b1_gen64_w64_impl<false, 2, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_2xtf32_dh64(B1_GEN_ARGS) { attn_b1_gen64_w128_impl<true, 2, true>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_2xtf32_dh64(B1_GEN_ARGS) { attn_b1_gen64_w128_impl<false, 2, true>(B1_GEN_PASS); }

extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s1_tf32_gen64(B1_GEN_ARGS)   { attn_b1_gen64_w32_impl<true, 0, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s0_tf32_gen64(B1_GEN_ARGS)   { attn_b1_gen64_w32_impl<false, 0, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_tf32_gen64(B1_GEN_ARGS)   { attn_b1_gen64_w64_impl<true, 0, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_tf32_gen64(B1_GEN_ARGS)   { attn_b1_gen64_w64_impl<false, 0, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_tf32_gen64(B1_GEN_ARGS)  { attn_b1_gen64_w128_impl<true, 0, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_tf32_gen64(B1_GEN_ARGS)  { attn_b1_gen64_w128_impl<false, 0, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s1_3xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w32_impl<true, 1, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s0_3xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w32_impl<false, 1, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_3xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w64_impl<true, 1, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_3xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w64_impl<false, 1, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_3xtf32_gen64(B1_GEN_ARGS){ attn_b1_gen64_w128_impl<true, 1, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_3xtf32_gen64(B1_GEN_ARGS){ attn_b1_gen64_w128_impl<false, 1, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s1_2xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w32_impl<true, 2, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(64, 4)  sm120_attn_b1_w32_s0_2xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w32_impl<false, 2, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s1_2xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w64_impl<true, 2, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) sm120_attn_b1_w64_s0_2xtf32_gen64(B1_GEN_ARGS) { attn_b1_gen64_w64_impl<false, 2, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s1_2xtf32_gen64(B1_GEN_ARGS){ attn_b1_gen64_w128_impl<true, 2, false>(B1_GEN_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) sm120_attn_b1_w128_s0_2xtf32_gen64(B1_GEN_ARGS){ attn_b1_gen64_w128_impl<false, 2, false>(B1_GEN_PASS); }

extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_b1_stream_pass1_s1_gen(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  attn_b1_stream_pass1_gen_impl<true>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr,
                                      dqkv, dP_out, dL_out, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}
extern "C" __global__ void __launch_bounds__(128, 4) sm120_attn_b1_stream_pass1_s0_gen(
    const float* __restrict__ grad_out, const float* __restrict__ qkv, const float* __restrict__ P,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ dqkv, float* __restrict__ dP_out, float* __restrict__ dL_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  attn_b1_stream_pass1_gen_impl<false>(grad_out, qkv, P, row_ptr, csr_edges, center_order, quad_ptr,
                                       dqkv, dP_out, dL_out, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}
