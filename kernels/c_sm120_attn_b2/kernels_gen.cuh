#pragma once
// Generalized Multi-Head & Multi-HeadDim (H >= 1, Dh in [1..64]) SM120a Mean-KV BF16 TC
// Attention Core B2 (dP & rdp) + B1-in-B2 + Exact FP32 Streaming (gt128).
// Zero edits to existing (H=8, Dh=32) fast path; 100% STACK:0, LOCAL:0, CALL:0.

__device__ __forceinline__ void st_global_cs_f32_gen(float* ptr, float v) {
  asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(ptr), "f"(v) : "memory");
}

template <bool kBf16>
__device__ __forceinline__ void store_elem_cs(void* out, int64_t off, float v) {
  if constexpr (kBf16) {
    reinterpret_cast<uint16_t*>(out)[off] = f32_to_bf16(v);
  } else {
    st_global_cs_f32_gen(&reinterpret_cast<float*>(out)[off], v);
  }
}

template <bool kBf16, bool kExactDh>
__device__ __forceinline__ void store_pair_gen(
    void* out, int64_t row_off, int col, int head_dim, float a, float b) {
  if constexpr (kExactDh) {
    store_pair<kBf16>(out, row_off + col, a, b);
  } else {
    if (col + 0 < head_dim) store_elem_cs<kBf16>(out, row_off + col + 0, a);
    if (col + 1 < head_dim) store_elem_cs<kBf16>(out, row_off + col + 1, b);
  }
}

__device__ __forceinline__ float4 load_f4_safe_b2(const float* base, int col4, int head_dim) {
  float4 v;
  v.x = (col4 + 0 < head_dim) ? __ldg(base + col4 + 0) : 0.0f;
  v.y = (col4 + 1 < head_dim) ? __ldg(base + col4 + 1) : 0.0f;
  v.z = (col4 + 2 < head_dim) ? __ldg(base + col4 + 2) : 0.0f;
  v.w = (col4 + 3 < head_dim) ? __ldg(base + col4 + 3) : 0.0f;
  return v;
}

template <bool kBf16, bool kExactDh>
__device__ __forceinline__ void store_f4_gen(
    void* out, int64_t row_off, int col4, int head_dim, float4 v) {
  if constexpr (kExactDh) {
    store_f4_cs<kBf16>(out, row_off + col4, v);
  } else {
    if (col4 + 0 < head_dim) store_elem_cs<kBf16>(out, row_off + col4 + 0, v.x);
    if (col4 + 1 < head_dim) store_elem_cs<kBf16>(out, row_off + col4 + 1, v.y);
    if (col4 + 2 < head_dim) store_elem_cs<kBf16>(out, row_off + col4 + 2, v.z);
    if (col4 + 3 < head_dim) store_elem_cs<kBf16>(out, row_off + col4 + 3, v.w);
  }
}

__device__ __forceinline__ float4 warp_reduce_pair16_f4(float4 v) {
  v.x = __fadd_rn(v.x, __shfl_xor_sync(kFullMask, v.x, 16));
  v.y = __fadd_rn(v.y, __shfl_xor_sync(kFullMask, v.y, 16));
  v.z = __fadd_rn(v.z, __shfl_xor_sync(kFullMask, v.z, 16));
  v.w = __fadd_rn(v.w, __shfl_xor_sync(kFullMask, v.w, 16));
  return v;
}

// =============================================================================
// PART G1A: Generalized B2 w32 & w64 (kDhPad in {32, 64}, kExactDh for Dh==64)
// =============================================================================
template <int kMaxL, int kDhPad>
struct alignas(128) B2GenSmem {
  union {
    struct {
      uint16_t sK[kMaxL][kDhPad];
      uint16_t sUK[kMaxL][kDhPad];
      uint16_t sV[kMaxL][kDhPad];
      uint16_t sUV[kMaxL][kDhPad];
    } kv;
    struct {
      float gK[kMaxL][kDhPad];
      float gV[kMaxL][kDhPad];
    } epi;
  } kv_u;
  uint16_t sQ[16][kDhPad];
  uint16_t sUQ[16][kDhPad];
  uint16_t sG[16][kDhPad];
  union {
    B2RowBuf<kMaxL> row[16];
    float red_kv[16][kDhPad];
    float bias_red[8][kMaxL];
  } buf;
  union {
    float dp[16][kMaxL];
    struct {
      float gG[16][kDhPad];
      float gQ[16][kDhPad];
    } q_epi;
  } extra;
  int32_t sTok[kMaxL];
  float sUB[kMaxL];
};
static_assert(sizeof(B2GenSmem<32, 32>) <= 24320, "B2GenSmem<32,32> fits 4 CTAs/SM");
static_assert(sizeof(B2GenSmem<64, 32>) <= 32768, "B2GenSmem<64,32> fits 3 CTAs/SM");
static_assert(sizeof(B2GenSmem<32, 64>) <= 36864, "B2GenSmem<32,64> fits static 48KB");
static_assert(sizeof(B2GenSmem<64, 64>) <= 57344, "B2GenSmem<64,64> fits dynamic 99KB");

template <int kMaxL, int kDhPad, bool kExactDh, bool kOutGBf16, bool kRecomputeDP>
__device__ __forceinline__ void c_attn_b2_sm120_gen_w32_w64_body(
    B2GenSmem<kMaxL, kDhPad>& smem,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32,
    void* __restrict__ grad_g_out,
    float* __restrict__ grad_biasH,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float inv_sqrt_dh) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 16 / kWarps;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (kDhPad / kKVDimHalves) / 8;
  constexpr int kF4RowsPerStep = (kDhPad == 32) ? 32 : 16;
  constexpr int kF4Iters = kMaxL / kF4RowsPerStep;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = min(max((row_ptr[c + 1] - row_start) + 1, 1), kMaxL);
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t2 = (lane & 3) << 1;
  const int g_row = (kDhPad == 32) ? (tid >> 3) : (tid >> 4);
  const int g_col4 = (kDhPad == 32) ? ((tid & 7) << 2) : ((tid & 15) << 2);

  if (tid == 0) {
    const int64_t n_p = static_cast<int64_t>(L) * L;
    prefetch_l2_aligned(P, p_head_base, total_p_elems, n_p);
    if constexpr (!kRecomputeDP) prefetch_l2_aligned(dP, p_head_base, total_p_elems, n_p);
  }

  if (tid < L) {
    if (tid == 0) { smem.sTok[0] = c; smem.sUB[0] = 0.0f; }
    else {
      const int e = csr_edges[row_start + tid - 1];
      smem.sTok[tid] = n_nodes + e;
      smem.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < kMaxL) {
    smem.sTok[tid] = -1; smem.sUB[tid] = 0.0f;
  }
  __syncthreads();

  auto ld4 = [&](const float* p) -> float4 {
    if constexpr (kExactDh) return __ldg(reinterpret_cast<const float4*>(p + g_col4));
    else return load_f4_safe_b2(p, g_col4, head_dim);
  };

  // Mean-KV centering prologue + Q0/uQ0/G0 load
  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_reg[kF4Iters], v_reg[kF4Iters];
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      const int sc4 = swiz_col<kDhPad>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * qkv_stride + head_col;
        const float4 kv = ld4(qkv_f32 + base + D_e);
        const float4 vv = ld4(qkv_f32 + base + 2 * D_e);
        const float4 ukv = ld4(u_qkv_f32 + base + D_e);
        const float4 uvv = ld4(u_qkv_f32 + base + 2 * D_e);
        k_reg[i] = kv; v_reg[i] = vv;
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = pack_bf16x4(ukv);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = pack_bf16x4(uvv);
        if (i == 0 && g_row < 16) {
          const float4 qv  = ld4(qkv_f32 + base);
          const float4 uqv = ld4(u_qkv_f32 + base);
          const float4 gv  = ld4(grad_out_f32 + tok * D_e + head_col);
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(qv);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(uqv);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(gv);
        }
      } else {
        k_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        v_reg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = make_uint2(0u, 0u);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
    }
    if constexpr (kDhPad == 32) {
      k_sum = warp_reduce_row4_sum(k_sum);
      v_sum = warp_reduce_row4_sum(v_sum);
      if (lane < 8) {
        *reinterpret_cast<float4*>(&smem.buf.red_kv[warp][g_col4]) = k_sum;
        *reinterpret_cast<float4*>(&smem.buf.red_kv[kWarps + warp][g_col4]) = v_sum;
      }
    } else {
      k_sum = warp_reduce_pair16_f4(k_sum);
      v_sum = warp_reduce_pair16_f4(v_sum);
      if (lane < 16) {
        *reinterpret_cast<float4*>(&smem.buf.red_kv[warp][g_col4]) = k_sum;
        *reinterpret_cast<float4*>(&smem.buf.red_kv[kWarps + warp][g_col4]) = v_sum;
      }
    }
    __syncthreads();
    {
      float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float4 wk = *reinterpret_cast<const float4*>(&smem.buf.red_kv[w][g_col4]);
        const float4 wv = *reinterpret_cast<const float4*>(&smem.buf.red_kv[kWarps + w][g_col4]);
        cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
        cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
        cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
        cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
      }
      cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
      cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
      cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
      cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
      #pragma unroll
      for (int i = 0; i < kF4Iters; ++i) {
        const int rr = g_row + i * kF4RowsPerStep;
        const int sc4 = swiz_col<kDhPad>(rr, g_col4);
        if (rr < L) {
          const float4 dk4 = make_float4(__fsub_rn(k_reg[i].x, cK.x), __fsub_rn(k_reg[i].y, cK.y),
                                         __fsub_rn(k_reg[i].z, cK.z), __fsub_rn(k_reg[i].w, cK.w));
          const float4 dv4 = make_float4(__fsub_rn(v_reg[i].x, cV.x), __fsub_rn(v_reg[i].y, cV.y),
                                         __fsub_rn(v_reg[i].z, cV.z), __fsub_rn(v_reg[i].w, cV.w));
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = pack_bf16x4(dk4);
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = pack_bf16x4(dv4);
        } else {
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = make_uint2(0u, 0u);
        }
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
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) bias_acc[t] = 0.0f;

  const int kv_m0 = (kMaxL == 32) ? ((warp >> 2) * 16) : ((warp >> 1) * 16);
  const int kv_n_base = (kMaxL == 32) ? ((warp & 3) * (kDhPad / 4)) : ((warp & 1) * (kDhPad / 2));

  for (int q_base = 0; q_base < L; q_base += 16) {
    if constexpr (kMaxL == 32) {
      if (warp < 4) {
        const int j0 = warp * 8;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < kDhPad; d0 += 16) {
          uint32_t auq0, auq1, auq2, auq3, aq0, aq1, aq2, aq3, bk0, bk1, buk0, buk1;
          load_frag_a_mat<kDhPad>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
          load_frag_b_nt<kDhPad>(bk0, bk1, smem.kv_u.kv.sK, j0, d0, lane);
          mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, auq0, auq1, auq2, auq3, bk0, bk1, acc0, acc1, acc2, acc3);
          load_frag_a_mat<kDhPad>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
          load_frag_b_nt<kDhPad>(buk0, buk1, smem.kv_u.kv.sUK, j0, d0, lane);
          mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, aq0, aq1, aq2, aq3, buk0, buk1, acc0, acc1, acc2, acc3);
        }
        const float ub0 = smem.sUB[j0 + t2 + 0], ub1 = smem.sUB[j0 + t2 + 1];
        smem.buf.row[gid].f32.a[j0 + t2 + 0]     = __fmaf_rn(acc0, inv_sqrt_dh, ub0);
        smem.buf.row[gid].f32.a[j0 + t2 + 1]     = __fmaf_rn(acc1, inv_sqrt_dh, ub1);
        smem.buf.row[gid + 8].f32.a[j0 + t2 + 0] = __fmaf_rn(acc2, inv_sqrt_dh, ub0);
        smem.buf.row[gid + 8].f32.a[j0 + t2 + 1] = __fmaf_rn(acc3, inv_sqrt_dh, ub1);
      } else {
        const int j0 = (warp - 4) * 8;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float d0_acc = 0.0f, d1_acc = 0.0f, d2_acc = 0.0f, d3_acc = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < kDhPad; d0 += 16) {
          uint32_t ag0, ag1, ag2, ag3, buv0, buv1;
          load_frag_a_mat<kDhPad>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
          load_frag_b_nt<kDhPad>(buv0, buv1, smem.kv_u.kv.sUV, j0, d0, lane);
          mma_m16n8k16_bf16(g0, g1, g2, g3, ag0, ag1, ag2, ag3, buv0, buv1, g0, g1, g2, g3);
          if constexpr (kRecomputeDP) {
            uint32_t bv0, bv1;
            load_frag_b_nt<kDhPad>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
            mma_m16n8k16_bf16(d0_acc, d1_acc, d2_acc, d3_acc, ag0, ag1, ag2, ag3, bv0, bv1, d0_acc, d1_acc, d2_acc, d3_acc);
          }
        }
        smem.buf.row[gid].f32.guv[j0 + t2 + 0]     = g0;
        smem.buf.row[gid].f32.guv[j0 + t2 + 1]     = g1;
        smem.buf.row[gid + 8].f32.guv[j0 + t2 + 0] = g2;
        smem.buf.row[gid + 8].f32.guv[j0 + t2 + 1] = g3;
        if constexpr (kRecomputeDP) {
          smem.extra.dp[gid][j0 + t2 + 0]     = d0_acc;
          smem.extra.dp[gid][j0 + t2 + 1]     = d1_acc;
          smem.extra.dp[gid + 8][j0 + t2 + 0] = d2_acc;
          smem.extra.dp[gid + 8][j0 + t2 + 1] = d3_acc;
        }
      }
    } else {
      const int j0 = warp * 8;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < kDhPad; d0 += 16) {
        uint32_t auq0, auq1, auq2, auq3, aq0, aq1, aq2, aq3, bk0, bk1, buk0, buk1;
        load_frag_a_mat<kDhPad>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
        load_frag_b_nt<kDhPad>(bk0, bk1, smem.kv_u.kv.sK, j0, d0, lane);
        mma_m16n8k16_bf16(a0, a1, a2, a3, auq0, auq1, auq2, auq3, bk0, bk1, a0, a1, a2, a3);
        load_frag_a_mat<kDhPad>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
        load_frag_b_nt<kDhPad>(buk0, buk1, smem.kv_u.kv.sUK, j0, d0, lane);
        mma_m16n8k16_bf16(a0, a1, a2, a3, aq0, aq1, aq2, aq3, buk0, buk1, a0, a1, a2, a3);
      }
      const float ub0 = smem.sUB[j0 + t2 + 0], ub1 = smem.sUB[j0 + t2 + 1];
      smem.buf.row[gid].f32.a[j0 + t2 + 0]     = __fmaf_rn(a0, inv_sqrt_dh, ub0);
      smem.buf.row[gid].f32.a[j0 + t2 + 1]     = __fmaf_rn(a1, inv_sqrt_dh, ub1);
      smem.buf.row[gid + 8].f32.a[j0 + t2 + 0] = __fmaf_rn(a2, inv_sqrt_dh, ub0);
      smem.buf.row[gid + 8].f32.a[j0 + t2 + 1] = __fmaf_rn(a3, inv_sqrt_dh, ub1);

      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      float d0_acc = 0.0f, d1_acc = 0.0f, d2_acc = 0.0f, d3_acc = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < kDhPad; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3, buv0, buv1;
        load_frag_a_mat<kDhPad>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        load_frag_b_nt<kDhPad>(buv0, buv1, smem.kv_u.kv.sUV, j0, d0, lane);
        mma_m16n8k16_bf16(g0, g1, g2, g3, ag0, ag1, ag2, ag3, buv0, buv1, g0, g1, g2, g3);
        if constexpr (kRecomputeDP) {
          uint32_t bv0, bv1;
          load_frag_b_nt<kDhPad>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
          mma_m16n8k16_bf16(d0_acc, d1_acc, d2_acc, d3_acc, ag0, ag1, ag2, ag3, bv0, bv1, d0_acc, d1_acc, d2_acc, d3_acc);
        }
      }
      smem.buf.row[gid].f32.guv[j0 + t2 + 0]     = g0;
      smem.buf.row[gid].f32.guv[j0 + t2 + 1]     = g1;
      smem.buf.row[gid + 8].f32.guv[j0 + t2 + 0] = g2;
      smem.buf.row[gid + 8].f32.guv[j0 + t2 + 1] = g3;
      if constexpr (kRecomputeDP) {
        smem.extra.dp[gid][j0 + t2 + 0]     = d0_acc;
        smem.extra.dp[gid][j0 + t2 + 1]     = d1_acc;
        smem.extra.dp[gid + 8][j0 + t2 + 0] = d2_acc;
        smem.extra.dp[gid + 8][j0 + t2 + 1] = d3_acc;
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      const int q_idx = q_base + r;
      const int sl_ja = b2_row_slot<kMaxL>(r, 0);
      const int sl_p  = b2_row_slot<kMaxL>(r, 1);
      const int sl_zv = b2_row_slot<kMaxL>(r, 2);
      const int sl_dl = b2_row_slot<kMaxL>(r, 3);
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float av[kKeyTiles], guvv[kKeyTiles], pv[kKeyTiles], dpv[kKeyTiles];
        float lpa = 0.0f, lpdp = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            av[t] = smem.buf.row[r].f32.a[j];
            guvv[t] = smem.buf.row[r].f32.guv[j];
            pv[t] = __ldg(&P[row_off + j]);
            dpv[t] = kRecomputeDP ? smem.extra.dp[r][j] : __ldg(&dP[row_off + j]);
            lpa = __fmaf_rn(pv[t], av[t], lpa);
            lpdp = __fmaf_rn(pv[t], dpv[t], lpdp);
          } else { av[t] = guvv[t] = pv[t] = dpv[t] = 0.0f; }
        }
        const float dot_pa = warp_reduce_sum(lpa);
        const float dot_pdp = warp_reduce_sum(lpdp);

        float rv[kKeyTiles];
        float lpr = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            const float dpm = __fsub_rn(dpv[t], dot_pdp);
            const float am  = __fsub_rn(av[t], dot_pa);
            rv[t] = __fmaf_rn(dpm, am, guvv[t]);
            lpr = __fmaf_rn(pv[t], rv[t], lpr);
          } else { rv[t] = 0.0f; }
        }
        const float dot_pr = warp_reduce_sum(lpr);
        __syncwarp(kFullMask);

        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<kMaxL>(r, j);
          if (j < L) {
            const float ja  = __fmul_rn(pv[t], __fsub_rn(av[t], dot_pa));
            const float zv  = __fmul_rn(pv[t], __fsub_rn(rv[t], dot_pr));
            const float dlv = __fmul_rn(pv[t], __fsub_rn(dpv[t], dot_pdp));
            bias_acc[t] = __fadd_rn(bias_acc[t], zv);
            smem.buf.row[r].m[sl_ja][sc] = f32_to_bf16(ja);
            smem.buf.row[r].m[sl_p][sc]  = f32_to_bf16(pv[t]);
            smem.buf.row[r].m[sl_zv][sc] = f32_to_bf16(zv);
            smem.buf.row[r].m[sl_dl][sc] = f32_to_bf16(dlv);
          } else {
            smem.buf.row[r].m[sl_ja][sc] = 0;
            smem.buf.row[r].m[sl_p][sc]  = 0;
            smem.buf.row[r].m[sl_zv][sc] = 0;
            smem.buf.row[r].m[sl_dl][sc] = 0;
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<kMaxL>(r, j);
          smem.buf.row[r].m[sl_ja][sc] = 0;
          smem.buf.row[r].m[sl_p][sc]  = 0;
          smem.buf.row[r].m[sl_zv][sc] = 0;
          smem.buf.row[r].m[sl_dl][sc] = 0;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int half = 0; half < (kDhPad / 32); ++half) {
      float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
      if (warp < 4) {
        const int d0 = half * 32 + warp * 8;
        for (int k0 = 0; k0 < L; k0 += 16) {
          uint32_t a0, a1, a2, a3, b0, b1;
          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 0, k0, lane);
          load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sV, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);
          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 1, k0, lane);
          load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sUV, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);
        }
        smem.extra.q_epi.gG[gid][d0 + t2 + 0]     = out0;
        smem.extra.q_epi.gG[gid][d0 + t2 + 1]     = out1;
        smem.extra.q_epi.gG[gid + 8][d0 + t2 + 0] = out2;
        smem.extra.q_epi.gG[gid + 8][d0 + t2 + 1] = out3;
      } else {
        const int d0 = half * 32 + (warp - 4) * 8;
        for (int k0 = 0; k0 < L; k0 += 16) {
          uint32_t a0, a1, a2, a3, b0, b1;
          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 2, k0, lane);
          load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sK, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);
          load_frag_a_b2row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 3, k0, lane);
          load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sUK, k0, d0, lane);
          mma_m16n8k16_bf16(out0, out1, out2, out3, a0, a1, a2, a3, b0, b1, out0, out1, out2, out3);
        }
        smem.extra.q_epi.gQ[gid][d0 + t2 + 0]     = __fmul_rn(out0, inv_sqrt_dh);
        smem.extra.q_epi.gQ[gid][d0 + t2 + 1]     = __fmul_rn(out1, inv_sqrt_dh);
        smem.extra.q_epi.gQ[gid + 8][d0 + t2 + 0] = __fmul_rn(out2, inv_sqrt_dh);
        smem.extra.q_epi.gQ[gid + 8][d0 + t2 + 1] = __fmul_rn(out3, inv_sqrt_dh);
      }
    }

    if (kv_m0 < L) {
      uint32_t aja0, aja1, aja2, aja3;
      load_frag_a_trans_b2row<kMaxL>(aja0, aja1, aja2, aja3, smem.buf.row, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = kv_n_base + nt * 8;
        uint32_t bg0, bg1;
        load_frag_b_nn<kDhPad>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3],
                          aja0, aja1, aja2, aja3, bg0, bg1,
                          gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3]);
      }

      uint32_t azv0, azv1, azv2, azv3, adl0, adl1, adl2, adl3;
      load_frag_a_trans_b2row<kMaxL>(azv0, azv1, azv2, azv3, smem.buf.row, 2, kv_m0, lane);
      load_frag_a_trans_b2row<kMaxL>(adl0, adl1, adl2, adl3, smem.buf.row, 3, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = kv_n_base + nt * 8;
        uint32_t bq0, bq1, buq0, buq1;
        load_frag_b_nn<kDhPad>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          azv0, azv1, azv2, azv3, bq0, bq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
        load_frag_b_nn<kDhPad>(buq0, buq1, smem.sUQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          adl0, adl1, adl2, adl3, buq0, buq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
      }
    }
    __syncthreads();

    const int next_q_base = q_base + 16;
    const bool has_next = (next_q_base < L);
    if (g_row < 16) {
      const int q_idx = q_base + g_row;
      if (q_idx < L) {
        const int64_t tok = smem.sTok[q_idx];
        const float4 vg = *reinterpret_cast<const float4*>(&smem.extra.q_epi.gG[g_row][g_col4]);
        const float4 vq = *reinterpret_cast<const float4*>(&smem.extra.q_epi.gQ[g_row][g_col4]);
        store_f4_gen<kOutGBf16, kExactDh>(grad_g_out, tok * D_e + head_col, g_col4, head_dim, vg);
        store_f4_gen<false, kExactDh>(grad_qkv_f32, tok * qkv_stride + head_col, g_col4, head_dim, vq);
      }
    }
    if (has_next) {
      if (g_row < 16) {
        const int nq = next_q_base + g_row;
        const int sc4 = swiz_col<kDhPad>(g_row, g_col4);
        if (nq < L) {
          const int64_t t = smem.sTok[nq];
          const int64_t base = t * qkv_stride + head_col;
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(ld4(qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(ld4(u_qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(ld4(grad_out_f32 + t * D_e + head_col));
        } else {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) smem.buf.bias_red[warp][t * 32 + lane] = bias_acc[t];
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      smem.kv_u.epi.gK[r0][n0 + 0] = __fmul_rn(gk[nt][0], inv_sqrt_dh);
      smem.kv_u.epi.gK[r0][n0 + 1] = __fmul_rn(gk[nt][1], inv_sqrt_dh);
      smem.kv_u.epi.gK[r1][n0 + 0] = __fmul_rn(gk[nt][2], inv_sqrt_dh);
      smem.kv_u.epi.gK[r1][n0 + 1] = __fmul_rn(gk[nt][3], inv_sqrt_dh);
      smem.kv_u.epi.gV[r0][n0 + 0] = gv[nt][0];
      smem.kv_u.epi.gV[r0][n0 + 1] = gv[nt][1];
      smem.kv_u.epi.gV[r1][n0 + 0] = gv[nt][2];
      smem.kv_u.epi.gV[r1][n0 + 1] = gv[nt][3];
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = 0; i < kF4Iters; ++i) {
    const int rr = g_row + i * kF4RowsPerStep;
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + head_col;
      store_f4_gen<false, kExactDh>(grad_qkv_f32, base + D_e, g_col4, head_dim,
                                    *reinterpret_cast<const float4*>(&smem.kv_u.epi.gK[rr][g_col4]));
      store_f4_gen<false, kExactDh>(grad_qkv_f32, base + 2 * D_e, g_col4, head_dim,
                                    *reinterpret_cast<const float4*>(&smem.kv_u.epi.gV[rr][g_col4]));
    }
  }
  if (tid >= 1 && tid < L) {
    float sz = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sz = __fadd_rn(sz, smem.buf.bias_red[w][tid]);
    grad_biasH[static_cast<int64_t>(smem.sTok[tid] - n_nodes) * num_heads + h] = sz;
  }
}

// =============================================================================
// PART G1B: Generalized B2 w128 (kDhPad in {32, 64}, dynamic SMEM <= 86 KB)
// =============================================================================
template <int kDhPad>
struct alignas(128) B2W128GenSmem {
  union {
    struct {
      uint16_t sK[128][kDhPad];
      uint16_t sUK[128][kDhPad];
      uint16_t sV[128][kDhPad];
      uint16_t sUV[128][kDhPad];
    } kv;
    struct {
      float gK[128][kDhPad];
      float gV[128][kDhPad];
    } epi;
  } kv_u;
  uint16_t sQ[16][kDhPad];
  uint16_t sUQ[16][kDhPad];
  uint16_t sG[16][kDhPad];
  union {
    uint16_t bf16[16][128];
    float red[8][128];
    float red_kv[16][kDhPad];
  } sJA;
  union {
    float f32[16][128];
    struct {
      uint16_t m0[16][128];
      uint16_t m1[16][128];
    } bf16;
  } sBuf;
  int32_t sTok[128];
  float sUB[128];
};
static_assert(sizeof(B2W128GenSmem<32>) <= 49152, "B2W128GenSmem<32> fits 48KB");
static_assert(sizeof(B2W128GenSmem<64>) <= 86016, "B2W128GenSmem<64> fits 99KB");

template <int kDhPad, bool kExactDh, bool kOutGBf16, bool kRecomputeDP>
__device__ __forceinline__ void c_attn_b2_sm120_gen_w128_body(
    B2W128GenSmem<kDhPad>& smem,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ u_log_cutoff,
    bool has_u_bias,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32,
    void* __restrict__ grad_g_out,
    float* __restrict__ grad_biasH,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float inv_sqrt_dh) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = 4;
  constexpr int kQRowsPerWarp = 2;
  constexpr int kANPerWarp = 2;
  constexpr int kNTilesKV = kDhPad / 8;
  constexpr int kF4RowsPerStep = (kDhPad == 32) ? 32 : 16;
  constexpr int kF4Iters = 128 / kF4RowsPerStep;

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
  const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t2 = (lane & 3) << 1;
  const int g_row = (kDhPad == 32) ? (tid >> 3) : (tid >> 4);
  const int g_col4 = (kDhPad == 32) ? ((tid & 7) << 2) : ((tid & 15) << 2);

  if (tid == 0) {
    const int64_t n_p = static_cast<int64_t>(L) * L;
    prefetch_l2_aligned(P, p_head_base, total_p_elems, n_p);
    if constexpr (!kRecomputeDP) prefetch_l2_aligned(dP, p_head_base, total_p_elems, n_p);
  }

  if (tid < L) {
    if (tid == 0) { smem.sTok[0] = c; smem.sUB[0] = 0.0f; }
    else {
      const int e = csr_edges[row_start + tid - 1];
      smem.sTok[tid] = n_nodes + e;
      smem.sUB[tid] = has_u_bias ? u_log_cutoff[e] : 0.0f;
    }
  } else if (tid < 128) {
    smem.sTok[tid] = -1; smem.sUB[tid] = 0.0f;
  }
  __syncthreads();

  auto ld4 = [&](const float* p) -> float4 {
    if constexpr (kExactDh) return __ldg(reinterpret_cast<const float4*>(p + g_col4));
    else return load_f4_safe_b2(p, g_col4, head_dim);
  };

  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  // Pass 1: K + uK centering
  {
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      const int sc4 = swiz_col<kDhPad>(rr, g_col4);
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + head_col;
        const float4 kv = ld4(qkv_f32 + base + D_e);
        const float4 ukv = ld4(u_qkv_f32 + base + D_e);
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = pack_bf16x4(ukv);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUK[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
    if constexpr (kDhPad == 32) {
      k_sum = warp_reduce_row4_sum(k_sum);
      if (lane < 8) *reinterpret_cast<float4*>(&smem.sJA.red_kv[warp][g_col4]) = k_sum;
    } else {
      k_sum = warp_reduce_pair16_f4(k_sum);
      if (lane < 16) *reinterpret_cast<float4*>(&smem.sJA.red_kv[warp][g_col4]) = k_sum;
    }
    __syncthreads();
    float4 cK = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wk = *reinterpret_cast<const float4*>(&smem.sJA.red_kv[w][g_col4]);
      cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
      cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
    }
    cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
    cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
    #pragma unroll 1
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      const int sc4 = swiz_col<kDhPad>(rr, g_col4);
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + head_col;
        const float4 kv = ld4(qkv_f32 + base + D_e);
        const float4 dk4 = make_float4(__fsub_rn(kv.x, cK.x), __fsub_rn(kv.y, cK.y),
                                       __fsub_rn(kv.z, cK.z), __fsub_rn(kv.w, cK.w));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = pack_bf16x4(dk4);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = make_uint2(0u, 0u);
      }
    }
  }
  // Pass 2: V + uV centering + Q0/uQ0/G0 load
  {
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      const int sc4 = swiz_col<kDhPad>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * qkv_stride + head_col;
        const float4 vv = ld4(qkv_f32 + base + 2 * D_e);
        const float4 uvv = ld4(u_qkv_f32 + base + 2 * D_e);
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = pack_bf16x4(uvv);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(ld4(qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(ld4(u_qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(ld4(grad_out_f32 + tok * D_e + head_col));
        }
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sUV[rr][sc4]) = make_uint2(0u, 0u);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
    }
    if constexpr (kDhPad == 32) {
      v_sum = warp_reduce_row4_sum(v_sum);
      if (lane < 8) *reinterpret_cast<float4*>(&smem.sJA.red_kv[kWarps + warp][g_col4]) = v_sum;
    } else {
      v_sum = warp_reduce_pair16_f4(v_sum);
      if (lane < 16) *reinterpret_cast<float4*>(&smem.sJA.red_kv[kWarps + warp][g_col4]) = v_sum;
    }
    __syncthreads();
    float4 cV = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wv = *reinterpret_cast<const float4*>(&smem.sJA.red_kv[kWarps + w][g_col4]);
      cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
      cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
    }
    cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
    cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
    #pragma unroll 1
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      const int sc4 = swiz_col<kDhPad>(rr, g_col4);
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + head_col;
        const float4 vv = ld4(qkv_f32 + base + 2 * D_e);
        const float4 dv4 = make_float4(__fsub_rn(vv.x, cV.x), __fsub_rn(vv.y, cV.y),
                                       __fsub_rn(vv.z, cV.z), __fsub_rn(vv.w, cV.w));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = pack_bf16x4(dv4);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = make_uint2(0u, 0u);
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
  float bias_acc[kKeyTiles] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int kv_m0 = warp * 16;

  for (int q_base = 0; q_base < L; q_base += 16) {
    {
      float a_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) a_acc[it][0] = a_acc[it][1] = a_acc[it][2] = a_acc[it][3] = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < kDhPad; d0 += 16) {
        uint32_t auq0, auq1, auq2, auq3, aq0, aq1, aq2, aq3;
        load_frag_a_mat<kDhPad>(auq0, auq1, auq2, auq3, smem.sUQ, 0, d0, lane);
        load_frag_a_mat<kDhPad>(aq0, aq1, aq2, aq3, smem.sQ, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t bk0, bk1, buk0, buk1;
          load_frag_b_nt<kDhPad>(bk0, bk1, smem.kv_u.kv.sK, j0, d0, lane);
          mma_m16n8k16_bf16(a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3],
                            auq0, auq1, auq2, auq3, bk0, bk1,
                            a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3]);
          load_frag_b_nt<kDhPad>(buk0, buk1, smem.kv_u.kv.sUK, j0, d0, lane);
          mma_m16n8k16_bf16(a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3],
                            aq0, aq1, aq2, aq3, buk0, buk1,
                            a_acc[it][0], a_acc[it][1], a_acc[it][2], a_acc[it][3]);
        }
      }
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) {
        const int j0 = (warp * kANPerWarp + it) * 8;
        const float ub0 = smem.sUB[j0 + t2 + 0], ub1 = smem.sUB[j0 + t2 + 1];
        smem.sBuf.f32[gid][j0 + t2 + 0]     = __fmaf_rn(a_acc[it][0], inv_sqrt_dh, ub0);
        smem.sBuf.f32[gid][j0 + t2 + 1]     = __fmaf_rn(a_acc[it][1], inv_sqrt_dh, ub1);
        smem.sBuf.f32[gid + 8][j0 + t2 + 0] = __fmaf_rn(a_acc[it][2], inv_sqrt_dh, ub0);
        smem.sBuf.f32[gid + 8][j0 + t2 + 1] = __fmaf_rn(a_acc[it][3], inv_sqrt_dh, ub1);
      }
    }
    __syncthreads();

    uint16_t p_reg[kQRowsPerWarp][kKeyTiles];
    uint16_t dl_reg[kQRowsPerWarp][kKeyTiles];

    if constexpr (!kRecomputeDP) {
      #pragma unroll
      for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
        const int r = warp + rr * kWarps, q_idx = q_base + r;
        if (q_idx < L) {
          const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
          float av[kKeyTiles], pv[kKeyTiles], dpv[kKeyTiles];
          float lpa = 0.0f, lpdp = 0.0f;
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            if (j < L) {
              av[t] = smem.sBuf.f32[r][j];
              pv[t] = __ldg(&P[row_off + j]);
              dpv[t] = __ldg(&dP[row_off + j]);
              lpa = __fmaf_rn(pv[t], av[t], lpa);
              lpdp = __fmaf_rn(pv[t], dpv[t], lpdp);
            } else { av[t] = pv[t] = dpv[t] = 0.0f; }
          }
          const float dot_pa = warp_reduce_sum(lpa), dot_pdp = warp_reduce_sum(lpdp);
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            float ja = 0.0f, dl = 0.0f, r_part = 0.0f;
            if (j < L) {
              const float am = __fsub_rn(av[t], dot_pa), dpm = __fsub_rn(dpv[t], dot_pdp);
              ja = __fmul_rn(pv[t], am); dl = __fmul_rn(pv[t], dpm); r_part = __fmul_rn(dpm, am);
            }
            p_reg[rr][t] = f32_to_bf16(pv[t]); dl_reg[rr][t] = f32_to_bf16(dl);
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = f32_to_bf16(ja);
            smem.sBuf.f32[r][j] = r_part;
          }
        } else {
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            p_reg[rr][t] = 0; dl_reg[rr][t] = 0;
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = 0;
          }
        }
      }
      __syncthreads();
    } else {
      float am_reg[kQRowsPerWarp][kKeyTiles];
      #pragma unroll
      for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
        const int r = warp + rr * kWarps, q_idx = q_base + r;
        if (q_idx < L) {
          const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
          float av[kKeyTiles], pv[kKeyTiles];
          float lpa = 0.0f;
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            if (j < L) { av[t] = smem.sBuf.f32[r][j]; pv[t] = __ldg(&P[row_off + j]); lpa = __fmaf_rn(pv[t], av[t], lpa); }
            else { av[t] = pv[t] = 0.0f; }
          }
          const float dot_pa = warp_reduce_sum(lpa);
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            const float am = (j < L) ? __fsub_rn(av[t], dot_pa) : 0.0f;
            am_reg[rr][t] = am;
            p_reg[rr][t] = f32_to_bf16(pv[t]);
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = f32_to_bf16((j < L) ? __fmul_rn(pv[t], am) : 0.0f);
          }
        } else {
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            am_reg[rr][t] = 0.0f; p_reg[rr][t] = 0;
            smem.sJA.bf16[r][swiz_col<128>(r, j)] = 0;
          }
        }
      }
      __syncthreads();
      {
        float dp_acc[kANPerWarp][4];
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) dp_acc[it][0] = dp_acc[it][1] = dp_acc[it][2] = dp_acc[it][3] = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < kDhPad; d0 += 16) {
          uint32_t ag0, ag1, ag2, ag3;
          load_frag_a_mat<kDhPad>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
          #pragma unroll
          for (int it = 0; it < kANPerWarp; ++it) {
            const int j0 = (warp * kANPerWarp + it) * 8;
            uint32_t bv0, bv1;
            load_frag_b_nt<kDhPad>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
            mma_m16n8k16_bf16(dp_acc[it][0], dp_acc[it][1], dp_acc[it][2], dp_acc[it][3],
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
      #pragma unroll
      for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
        const int r = warp + rr * kWarps, q_idx = q_base + r;
        if (q_idx < L) {
          const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
          float dpv[kKeyTiles], pv[kKeyTiles];
          float lpdp = 0.0f;
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            if (j < L) { dpv[t] = smem.sBuf.f32[r][j]; pv[t] = __ldg(&P[row_off + j]); lpdp = __fmaf_rn(pv[t], dpv[t], lpdp); }
            else { dpv[t] = pv[t] = 0.0f; }
          }
          const float dot_pdp = warp_reduce_sum(lpdp);
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) {
            const int j = t * 32 + lane;
            float dl = 0.0f, r_part = 0.0f;
            if (j < L) {
              const float dpm = __fsub_rn(dpv[t], dot_pdp);
              dl = __fmul_rn(pv[t], dpm); r_part = __fmul_rn(dpm, am_reg[rr][t]);
            }
            dl_reg[rr][t] = f32_to_bf16(dl);
            smem.sBuf.f32[r][j] = r_part;
          }
        } else {
          #pragma unroll
          for (int t = 0; t < kKeyTiles; ++t) dl_reg[rr][t] = 0;
        }
      }
      __syncthreads();
    }

    {
      float g_acc[kANPerWarp][4];
      #pragma unroll
      for (int it = 0; it < kANPerWarp; ++it) g_acc[it][0] = g_acc[it][1] = g_acc[it][2] = g_acc[it][3] = 0.0f;
      #pragma unroll
      for (int d0 = 0; d0 < kDhPad; d0 += 16) {
        uint32_t ag0, ag1, ag2, ag3;
        load_frag_a_mat<kDhPad>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
        #pragma unroll
        for (int it = 0; it < kANPerWarp; ++it) {
          const int j0 = (warp * kANPerWarp + it) * 8;
          uint32_t buv0, buv1;
          load_frag_b_nt<kDhPad>(buv0, buv1, smem.kv_u.kv.sUV, j0, d0, lane);
          mma_m16n8k16_bf16(g_acc[it][0], g_acc[it][1], g_acc[it][2], g_acc[it][3],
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

    uint16_t zv_reg[kQRowsPerWarp][kKeyTiles];
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps, q_idx = q_base + r;
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float rv[kKeyTiles], pv[kKeyTiles];
        float lpr = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) { rv[t] = smem.sBuf.f32[r][j]; pv[t] = __ldg(&P[row_off + j]); lpr = __fmaf_rn(pv[t], rv[t], lpr); }
          else { rv[t] = pv[t] = 0.0f; }
        }
        const float dot_pr = warp_reduce_sum(lpr);
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          float zv = 0.0f;
          if (j < L) { zv = __fmul_rn(pv[t], __fsub_rn(rv[t], dot_pr)); bias_acc[t] = __fadd_rn(bias_acc[t], zv); }
          zv_reg[rr][t] = f32_to_bf16(zv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) zv_reg[rr][t] = 0;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      #pragma unroll
      for (int t = 0; t < kKeyTiles; ++t) {
        const int j = t * 32 + lane;
        const int sc = swiz_col<128>(r, j);
        smem.sBuf.bf16.m0[r][sc] = p_reg[rr][t];
        smem.sBuf.bf16.m1[r][sc] = zv_reg[rr][t];
      }
    }
    __syncthreads();

    if (warp < (kDhPad / 8)) {
      const int d0 = warp * 8;
      float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sJA.bf16, 0, k0, lane);
        load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);
        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sUV, k0, d0, lane);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1, gg0, gg1, gg2, gg3);
      }
      const int r0 = q_base + gid, r1 = r0 + 8;
      if (r0 < L) store_pair_gen<kOutGBf16, kExactDh>(grad_g_out, static_cast<int64_t>(smem.sTok[r0]) * D_e + head_col, d0 + t2, head_dim, gg0, gg1);
      if (r1 < L) store_pair_gen<kOutGBf16, kExactDh>(grad_g_out, static_cast<int64_t>(smem.sTok[r1]) * D_e + head_col, d0 + t2, head_dim, gg2, gg3);
    }
    if (kv_m0 < L) {
      uint32_t aja0, aja1, aja2, aja3;
      load_frag_a_trans_mat<128>(aja0, aja1, aja2, aja3, smem.sJA.bf16, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = nt * 8;
        uint32_t bg0, bg1;
        load_frag_b_nn<kDhPad>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3],
                          aja0, aja1, aja2, aja3, bg0, bg1,
                          gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3]);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps;
      #pragma unroll
      for (int t = 0; t < kKeyTiles; ++t) {
        const int j = t * 32 + lane;
        smem.sBuf.bf16.m0[r][swiz_col<128>(r, j)] = dl_reg[rr][t];
      }
    }
    __syncthreads();

    if (warp < (kDhPad / 8)) {
      const int d0 = warp * 8;
      float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gq3 = 0.0f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sBuf.bf16.m1, 0, k0, lane);
        load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sK, k0, d0, lane);
        mma_m16n8k16_bf16(gq0, gq1, gq2, gq3, a0, a1, a2, a3, b0, b1, gq0, gq1, gq2, gq3);
        load_frag_a_mat<128>(a0, a1, a2, a3, smem.sBuf.bf16.m0, 0, k0, lane);
        load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sUK, k0, d0, lane);
        mma_m16n8k16_bf16(gq0, gq1, gq2, gq3, a0, a1, a2, a3, b0, b1, gq0, gq1, gq2, gq3);
      }
      const int r0 = q_base + gid, r1 = r0 + 8;
      if (r0 < L) store_pair_gen<false, kExactDh>(grad_qkv_f32, static_cast<int64_t>(smem.sTok[r0]) * qkv_stride + head_col, d0 + t2, head_dim, __fmul_rn(gq0, inv_sqrt_dh), __fmul_rn(gq1, inv_sqrt_dh));
      if (r1 < L) store_pair_gen<false, kExactDh>(grad_qkv_f32, static_cast<int64_t>(smem.sTok[r1]) * qkv_stride + head_col, d0 + t2, head_dim, __fmul_rn(gq2, inv_sqrt_dh), __fmul_rn(gq3, inv_sqrt_dh));
    }
    if (kv_m0 < L) {
      uint32_t azv0, azv1, azv2, azv3, adl0, adl1, adl2, adl3;
      load_frag_a_trans_mat<128>(azv0, azv1, azv2, azv3, smem.sBuf.bf16.m1, 0, kv_m0, lane);
      load_frag_a_trans_mat<128>(adl0, adl1, adl2, adl3, smem.sBuf.bf16.m0, 0, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = nt * 8;
        uint32_t bq0, bq1, buq0, buq1;
        load_frag_b_nn<kDhPad>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          azv0, azv1, azv2, azv3, bq0, bq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
        load_frag_b_nn<kDhPad>(buq0, buq1, smem.sUQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          adl0, adl1, adl2, adl3, buq0, buq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
      }
    }
    __syncthreads();

    const int next_q_base = q_base + 16;
    if (next_q_base < L) {
      if (g_row < 16) {
        const int nq = next_q_base + g_row;
        const int sc4 = swiz_col<kDhPad>(g_row, g_col4);
        if (nq < L) {
          const int64_t t = smem.sTok[nq];
          const int64_t base = t * qkv_stride + head_col;
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = pack_bf16x4(ld4(qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = pack_bf16x4(ld4(u_qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = pack_bf16x4(ld4(grad_out_f32 + t * D_e + head_col));
        } else {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4])  = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sUQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4])  = make_uint2(0u, 0u);
        }
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) smem.sJA.red[warp][t * 32 + lane] = bias_acc[t];
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = nt * 8 + t2;
      smem.kv_u.epi.gK[r0][n0 + 0] = __fmul_rn(gk[nt][0], inv_sqrt_dh);
      smem.kv_u.epi.gK[r0][n0 + 1] = __fmul_rn(gk[nt][1], inv_sqrt_dh);
      smem.kv_u.epi.gK[r1][n0 + 0] = __fmul_rn(gk[nt][2], inv_sqrt_dh);
      smem.kv_u.epi.gK[r1][n0 + 1] = __fmul_rn(gk[nt][3], inv_sqrt_dh);
      smem.kv_u.epi.gV[r0][n0 + 0] = gv[nt][0];
      smem.kv_u.epi.gV[r0][n0 + 1] = gv[nt][1];
      smem.kv_u.epi.gV[r1][n0 + 0] = gv[nt][2];
      smem.kv_u.epi.gV[r1][n0 + 1] = gv[nt][3];
    }
  }
  __syncthreads();

  #pragma unroll 1
  for (int i = 0; i < kF4Iters; ++i) {
    const int rr = g_row + i * kF4RowsPerStep;
    if (rr < L) {
      const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + head_col;
      store_f4_gen<false, kExactDh>(grad_qkv_f32, base + D_e, g_col4, head_dim,
                                    *reinterpret_cast<const float4*>(&smem.kv_u.epi.gK[rr][g_col4]));
      store_f4_gen<false, kExactDh>(grad_qkv_f32, base + 2 * D_e, g_col4, head_dim,
                                    *reinterpret_cast<const float4*>(&smem.kv_u.epi.gV[rr][g_col4]));
    }
  }
  if (tid >= 1 && tid < L) {
    float sz = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sz = __fadd_rn(sz, smem.sJA.red[w][tid]);
    grad_biasH[static_cast<int64_t>(smem.sTok[tid] - n_nodes) * num_heads + h] = sz;
  }
}

// =============================================================================
// PART G2: Generalized B1-in-B2 (w32, w64, w128; kDhPad in {32, 64})
// =============================================================================
template <int kMaxL, int kDhPad>
struct alignas(128) B1B2GenSmem {
  union {
    struct {
      uint16_t sK[kMaxL][kDhPad];
      uint16_t sV[kMaxL][kDhPad];
    } kv;
    float epi[kMaxL][kDhPad];
  } kv_u;
  uint16_t sQ[16][kDhPad];
  uint16_t sG[16][kDhPad];
  union {
    B1RowBuf<kMaxL> row[16];
    float red_kv[16][kDhPad];
    float bias_red[8][kMaxL];
  } buf;
  int32_t sTok[kMaxL];
};
static_assert(sizeof(B1B2GenSmem<32, 32>)  <= 16384, "B1B2GenSmem<32,32>");
static_assert(sizeof(B1B2GenSmem<64, 32>)  <= 24576, "B1B2GenSmem<64,32>");
static_assert(sizeof(B1B2GenSmem<128, 32>) <= 32768, "B1B2GenSmem<128,32>");
static_assert(sizeof(B1B2GenSmem<32, 64>)  <= 24576, "B1B2GenSmem<32,64>");
static_assert(sizeof(B1B2GenSmem<64, 64>)  <= 32768, "B1B2GenSmem<64,64>");
static_assert(sizeof(B1B2GenSmem<128, 64>) <= 57344, "B1B2GenSmem<128,64>");

template <int kMaxL, int kDhPad, bool kExactDh, bool kOutBf16>
__device__ __forceinline__ void c_attn_b1_b2_sm120_gen_body(
    B1B2GenSmem<kMaxL, kDhPad>& smem,
    const float* __restrict__ grad_out_f32,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ P,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order,
    const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out,
    float* __restrict__ d_biasH,
    int n_nodes,
    int start_ord,
    int64_t total_p_elems,
    int num_heads,
    int head_dim,
    float inv_sqrt_dh) {
  constexpr int kWarps = 8;
  constexpr int kKeyTiles = kMaxL / 32;
  constexpr int kQRowsPerWarp = 2;
  constexpr int kKVKeyGroups = kMaxL / 16;
  constexpr int kKVDimHalves = kWarps / kKVKeyGroups;
  constexpr int kNTilesKV = (kDhPad / kKVDimHalves) / 8;
  constexpr int kF4RowsPerStep = (kDhPad == 32) ? 32 : 16;
  constexpr int kF4Iters = kMaxL / kF4RowsPerStep;

  const int bh = blockIdx.x;
  const int ord_idx = start_ord + (bh / num_heads);
  const int h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = min(max((row_ptr[c + 1] - row_start) + 1, 1), kMaxL);
  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * L * L;
  if (q_off < 0 || p_head_base + static_cast<int64_t>(L) * L > total_p_elems) return;
  const bool has_prior = (prior_dqkv_f32 != nullptr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t2 = (lane & 3) << 1;
  const int g_row = (kDhPad == 32) ? (tid >> 3) : (tid >> 4);
  const int g_col4 = (kDhPad == 32) ? ((tid & 7) << 2) : ((tid & 15) << 2);

  if (tid == 0) prefetch_l2_aligned(P, p_head_base, total_p_elems, static_cast<int64_t>(L) * L);

  if (tid < L) smem.sTok[tid] = (tid == 0) ? c : (n_nodes + csr_edges[row_start + tid - 1]);
  else if (tid < kMaxL) smem.sTok[tid] = -1;
  __syncthreads();

  auto ld4 = [&](const float* p) -> float4 {
    if constexpr (kExactDh) return __ldg(reinterpret_cast<const float4*>(p + g_col4));
    else return load_f4_safe_b2(p, g_col4, head_dim);
  };

  // Mean-KV centering prologue for K and V
  const float inv_L = exact_rcp_pos(static_cast<float>(L));
  {
    float4 k_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      if (rr < L) {
        const int64_t base = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + head_col;
        const float4 kv = ld4(qkv_f32 + base + D_e);
        const float4 vv = ld4(qkv_f32 + base + 2 * D_e);
        k_sum.x = __fadd_rn(k_sum.x, kv.x); k_sum.y = __fadd_rn(k_sum.y, kv.y);
        k_sum.z = __fadd_rn(k_sum.z, kv.z); k_sum.w = __fadd_rn(k_sum.w, kv.w);
        v_sum.x = __fadd_rn(v_sum.x, vv.x); v_sum.y = __fadd_rn(v_sum.y, vv.y);
        v_sum.z = __fadd_rn(v_sum.z, vv.z); v_sum.w = __fadd_rn(v_sum.w, vv.w);
      }
    }
    if constexpr (kDhPad == 32) {
      k_sum = warp_reduce_row4_sum(k_sum); v_sum = warp_reduce_row4_sum(v_sum);
      if (lane < 8) {
        *reinterpret_cast<float4*>(&smem.buf.red_kv[warp][g_col4]) = k_sum;
        *reinterpret_cast<float4*>(&smem.buf.red_kv[kWarps + warp][g_col4]) = v_sum;
      }
    } else {
      k_sum = warp_reduce_pair16_f4(k_sum); v_sum = warp_reduce_pair16_f4(v_sum);
      if (lane < 16) {
        *reinterpret_cast<float4*>(&smem.buf.red_kv[warp][g_col4]) = k_sum;
        *reinterpret_cast<float4*>(&smem.buf.red_kv[kWarps + warp][g_col4]) = v_sum;
      }
    }
    __syncthreads();
    float4 cK = make_float4(0.f, 0.f, 0.f, 0.f), cV = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 wk = *reinterpret_cast<const float4*>(&smem.buf.red_kv[w][g_col4]);
      const float4 wv = *reinterpret_cast<const float4*>(&smem.buf.red_kv[kWarps + w][g_col4]);
      cK.x = __fadd_rn(cK.x, wk.x); cK.y = __fadd_rn(cK.y, wk.y);
      cK.z = __fadd_rn(cK.z, wk.z); cK.w = __fadd_rn(cK.w, wk.w);
      cV.x = __fadd_rn(cV.x, wv.x); cV.y = __fadd_rn(cV.y, wv.y);
      cV.z = __fadd_rn(cV.z, wv.z); cV.w = __fadd_rn(cV.w, wv.w);
    }
    cK.x = __fmul_rn(cK.x, inv_L); cK.y = __fmul_rn(cK.y, inv_L);
    cK.z = __fmul_rn(cK.z, inv_L); cK.w = __fmul_rn(cK.w, inv_L);
    cV.x = __fmul_rn(cV.x, inv_L); cV.y = __fmul_rn(cV.y, inv_L);
    cV.z = __fmul_rn(cV.z, inv_L); cV.w = __fmul_rn(cV.w, inv_L);
    #pragma unroll 1
    for (int i = 0; i < kF4Iters; ++i) {
      const int rr = g_row + i * kF4RowsPerStep;
      const int sc4 = swiz_col<kDhPad>(rr, g_col4);
      if (rr < L) {
        const int64_t tok = smem.sTok[rr];
        const int64_t base = tok * qkv_stride + head_col;
        const float4 kv = ld4(qkv_f32 + base + D_e);
        const float4 vv = ld4(qkv_f32 + base + 2 * D_e);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = pack_bf16x4(make_float4(
            __fsub_rn(kv.x, cK.x), __fsub_rn(kv.y, cK.y), __fsub_rn(kv.z, cK.z), __fsub_rn(kv.w, cK.w)));
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = pack_bf16x4(make_float4(
            __fsub_rn(vv.x, cV.x), __fsub_rn(vv.y, cV.y), __fsub_rn(vv.z, cV.z), __fsub_rn(vv.w, cV.w)));
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4]) = pack_bf16x4(ld4(qkv_f32 + base));
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4]) = pack_bf16x4(ld4(grad_out_f32 + tok * D_e + head_col));
        }
      } else {
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sK[rr][sc4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.kv_u.kv.sV[rr][sc4]) = make_uint2(0u, 0u);
        if (i == 0 && g_row < 16) {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4]) = make_uint2(0u, 0u);
        }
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
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) bias_acc[t] = 0.0f;

  const int kv_m0 = (kMaxL == 32) ? ((warp >> 2) * 16) : ((kMaxL == 64) ? ((warp >> 1) * 16) : (warp * 16));
  const int kv_n_base = (kMaxL == 32) ? ((warp & 3) * (kDhPad / 4)) : ((kMaxL == 64) ? ((warp & 1) * (kDhPad / 2)) : 0);
  constexpr int kDPNPerWarp = (kMaxL == 128) ? 2 : 1;

  for (int q_base = 0; q_base < L; q_base += 16) {
    // 1. dP = sG @ sV^T
    if (warp < (kMaxL / (8 * kDPNPerWarp))) {
      #pragma unroll
      for (int it = 0; it < kDPNPerWarp; ++it) {
        const int j0 = (warp * kDPNPerWarp + it) * 8;
        float dp0 = 0.f, dp1 = 0.f, dp2 = 0.f, dp3 = 0.f;
        #pragma unroll
        for (int d0 = 0; d0 < kDhPad; d0 += 16) {
          uint32_t ag0, ag1, ag2, ag3, bv0, bv1;
          load_frag_a_mat<kDhPad>(ag0, ag1, ag2, ag3, smem.sG, 0, d0, lane);
          load_frag_b_nt<kDhPad>(bv0, bv1, smem.kv_u.kv.sV, j0, d0, lane);
          mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, ag0, ag1, ag2, ag3, bv0, bv1, dp0, dp1, dp2, dp3);
        }
        smem.buf.row[gid].dp[j0 + t2 + 0]     = dp0;
        smem.buf.row[gid].dp[j0 + t2 + 1]     = dp1;
        smem.buf.row[gid + 8].dp[j0 + t2 + 0] = dp2;
        smem.buf.row[gid + 8].dp[j0 + t2 + 1] = dp3;
      }
    }
    __syncthreads();

    // 2. Softmax VJP: dL = P * (dP - <P, dP>), pack P & dL into BF16 B1RowBuf
    #pragma unroll 1
    for (int rr = 0; rr < kQRowsPerWarp; ++rr) {
      const int r = warp + rr * kWarps, q_idx = q_base + r;
      const int sl_p  = b1_row_slot<kMaxL>(r, 0);
      const int sl_dl = b1_row_slot<kMaxL>(r, 1);
      if (q_idx < L) {
        const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * L;
        float pv[kKeyTiles], dpv[kKeyTiles];
        float lpdp = 0.0f;
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          if (j < L) {
            pv[t] = __ldg(&P[row_off + j]);
            dpv[t] = smem.buf.row[r].dp[j];
            lpdp = __fmaf_rn(pv[t], dpv[t], lpdp);
          } else { pv[t] = dpv[t] = 0.0f; }
        }
        const float dot_pdp = warp_reduce_sum(lpdp);
        __syncwarp(kFullMask);
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<kMaxL>(r, j);
          if (j < L) {
            const float dlv = __fmul_rn(pv[t], __fsub_rn(dpv[t], dot_pdp));
            bias_acc[t] = __fadd_rn(bias_acc[t], dlv);
            smem.buf.row[r].m[sl_p][sc]  = f32_to_bf16(pv[t]);
            smem.buf.row[r].m[sl_dl][sc] = f32_to_bf16(dlv);
          } else {
            smem.buf.row[r].m[sl_p][sc] = 0;
            smem.buf.row[r].m[sl_dl][sc] = 0;
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < kKeyTiles; ++t) {
          const int j = t * 32 + lane;
          const int sc = swiz_col<kMaxL>(r, j);
          smem.buf.row[r].m[sl_p][sc] = 0;
          smem.buf.row[r].m[sl_dl][sc] = 0;
        }
      }
    }
    __syncthreads();

    // 3. dQ = dL @ K * inv_sqrt_dh (+ prior_dQ), store directly
    if (warp < (kDhPad / 8)) {
      const int d0 = warp * 8;
      float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
      for (int k0 = 0; k0 < L; k0 += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_a_b1row<kMaxL>(a0, a1, a2, a3, smem.buf.row, 1, k0, lane);
        load_frag_b_nn<kDhPad>(b0, b1, smem.kv_u.kv.sK, k0, d0, lane);
        mma_m16n8k16_bf16(dq0, dq1, dq2, dq3, a0, a1, a2, a3, b0, b1, dq0, dq1, dq2, dq3);
      }
      dq0 = __fmul_rn(dq0, inv_sqrt_dh); dq1 = __fmul_rn(dq1, inv_sqrt_dh);
      dq2 = __fmul_rn(dq2, inv_sqrt_dh); dq3 = __fmul_rn(dq3, inv_sqrt_dh);
      const int r0 = q_base + gid, r1 = r0 + 8;
      if (r0 < L) {
        const int64_t off0 = static_cast<int64_t>(smem.sTok[r0]) * qkv_stride + head_col;
        if (has_prior) {
          if (d0 + t2 + 0 < head_dim) dq0 = __fadd_rn(dq0, __ldg(&prior_dqkv_f32[off0 + d0 + t2 + 0]));
          if (d0 + t2 + 1 < head_dim) dq1 = __fadd_rn(dq1, __ldg(&prior_dqkv_f32[off0 + d0 + t2 + 1]));
        }
        store_pair_gen<kOutBf16, kExactDh>(dqkv_out, off0, d0 + t2, head_dim, dq0, dq1);
      }
      if (r1 < L) {
        const int64_t off1 = static_cast<int64_t>(smem.sTok[r1]) * qkv_stride + head_col;
        if (has_prior) {
          if (d0 + t2 + 0 < head_dim) dq2 = __fadd_rn(dq2, __ldg(&prior_dqkv_f32[off1 + d0 + t2 + 0]));
          if (d0 + t2 + 1 < head_dim) dq3 = __fadd_rn(dq3, __ldg(&prior_dqkv_f32[off1 + d0 + t2 + 1]));
        }
        store_pair_gen<kOutBf16, kExactDh>(dqkv_out, off1, d0 + t2, head_dim, dq2, dq3);
      }
    }

    // 4. Accumulate dV = P^T @ G and dK = dL^T @ Q
    if (kv_m0 < L) {
      uint32_t ap0, ap1, ap2, ap3, adl0, adl1, adl2, adl3;
      load_frag_a_trans_b1row<kMaxL>(ap0, ap1, ap2, ap3, smem.buf.row, 0, kv_m0, lane);
      load_frag_a_trans_b1row<kMaxL>(adl0, adl1, adl2, adl3, smem.buf.row, 1, kv_m0, lane);
      #pragma unroll
      for (int nt = 0; nt < kNTilesKV; ++nt) {
        const int n0 = kv_n_base + nt * 8;
        uint32_t bg0, bg1, bq0, bq1;
        load_frag_b_nn<kDhPad>(bg0, bg1, smem.sG, 0, n0, lane);
        mma_m16n8k16_bf16(gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3],
                          ap0, ap1, ap2, ap3, bg0, bg1,
                          gv[nt][0], gv[nt][1], gv[nt][2], gv[nt][3]);
        load_frag_b_nn<kDhPad>(bq0, bq1, smem.sQ, 0, n0, lane);
        mma_m16n8k16_bf16(gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3],
                          adl0, adl1, adl2, adl3, bq0, bq1,
                          gk[nt][0], gk[nt][1], gk[nt][2], gk[nt][3]);
      }
    }
    __syncthreads();

    const int next_q_base = q_base + 16;
    if (next_q_base < L) {
      if (g_row < 16) {
        const int nq = next_q_base + g_row;
        const int sc4 = swiz_col<kDhPad>(g_row, g_col4);
        if (nq < L) {
          const int64_t t = smem.sTok[nq];
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4]) = pack_bf16x4(ld4(qkv_f32 + t * qkv_stride + head_col));
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4]) = pack_bf16x4(ld4(grad_out_f32 + t * D_e + head_col));
        } else {
          *reinterpret_cast<uint2*>(&smem.sQ[g_row][sc4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&smem.sG[g_row][sc4]) = make_uint2(0u, 0u);
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: flush dK then dV through shared kv_u.epi + reduce bias_acc
  #pragma unroll
  for (int t = 0; t < kKeyTiles; ++t) smem.buf.bias_red[warp][t * 32 + lane] = bias_acc[t];
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      smem.kv_u.epi[r0][n0 + 0] = __fmul_rn(gk[nt][0], inv_sqrt_dh);
      smem.kv_u.epi[r0][n0 + 1] = __fmul_rn(gk[nt][1], inv_sqrt_dh);
      smem.kv_u.epi[r1][n0 + 0] = __fmul_rn(gk[nt][2], inv_sqrt_dh);
      smem.kv_u.epi[r1][n0 + 1] = __fmul_rn(gk[nt][3], inv_sqrt_dh);
    }
  }
  __syncthreads();
  #pragma unroll 1
  for (int i = 0; i < kF4Iters; ++i) {
    const int rr = g_row + i * kF4RowsPerStep;
    if (rr < L) {
      const int64_t off_k = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + D_e + head_col;
      float4 vk = *reinterpret_cast<const float4*>(&smem.kv_u.epi[rr][g_col4]);
      if (has_prior) {
        const float4 pk = ld4(prior_dqkv_f32 + off_k);
        vk = make_float4(__fadd_rn(vk.x, pk.x), __fadd_rn(vk.y, pk.y), __fadd_rn(vk.z, pk.z), __fadd_rn(vk.w, pk.w));
      }
      store_f4_gen<kOutBf16, kExactDh>(dqkv_out, off_k, g_col4, head_dim, vk);
    }
  }
  __syncthreads();
  if (kv_m0 < L) {
    const int r0 = kv_m0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < kNTilesKV; ++nt) {
      const int n0 = kv_n_base + nt * 8 + t2;
      smem.kv_u.epi[r0][n0 + 0] = gv[nt][0];
      smem.kv_u.epi[r0][n0 + 1] = gv[nt][1];
      smem.kv_u.epi[r1][n0 + 0] = gv[nt][2];
      smem.kv_u.epi[r1][n0 + 1] = gv[nt][3];
    }
  }
  __syncthreads();
  #pragma unroll 1
  for (int i = 0; i < kF4Iters; ++i) {
    const int rr = g_row + i * kF4RowsPerStep;
    if (rr < L) {
      const int64_t off_v = static_cast<int64_t>(smem.sTok[rr]) * qkv_stride + 2 * D_e + head_col;
      float4 vv = *reinterpret_cast<const float4*>(&smem.kv_u.epi[rr][g_col4]);
      if (has_prior) {
        const float4 pv = ld4(prior_dqkv_f32 + off_v);
        vv = make_float4(__fadd_rn(vv.x, pv.x), __fadd_rn(vv.y, pv.y), __fadd_rn(vv.z, pv.z), __fadd_rn(vv.w, pv.w));
      }
      store_f4_gen<kOutBf16, kExactDh>(dqkv_out, off_v, g_col4, head_dim, vv);
    }
  }
  if (tid >= 1 && tid < L && d_biasH != nullptr) {
    float sz = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sz = __fadd_rn(sz, smem.buf.bias_red[w][tid]);
    d_biasH[static_cast<int64_t>(smem.sTok[tid] - n_nodes) * num_heads + h] = sz;
  }
}

// =============================================================================
// PART G3: Exact FP32 Streaming Fallbacks (L > 128, ANY H >= 1, Dh in [1..64])
// =============================================================================
template <bool kOutGBf16>
__device__ __forceinline__ void b2_stream_stage1_gen_impl(
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,
    const float* __restrict__ P, const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, bool has_u_bias,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ sJA_out, float* __restrict__ sZ_out, float* __restrict__ sDL_out,
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int i = q_block * 4 + warp;
  if (i >= L) return;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (q_off < 0 || p_head_base < 0 || p_head_base > total_p_elems - ll) return;

  const int64_t tok_i = (i == 0) ? c : (n_nodes + csr_edges[row_start + i - 1]);
  const int64_t qbase_i = tok_i * qkv_stride + head_col;
  const int64_t gbase_i = tok_i * D_e + head_col;

  __shared__ float sQ[4][64], sUQ[4][64], sG[4][64];
  sQ[warp][lane]       = (lane < head_dim)      ? __ldg(&qkv_f32[qbase_i + lane]) : 0.0f;
  sQ[warp][lane + 32]  = (lane + 32 < head_dim) ? __ldg(&qkv_f32[qbase_i + lane + 32]) : 0.0f;
  sUQ[warp][lane]      = (lane < head_dim)      ? __ldg(&u_qkv_f32[qbase_i + lane]) : 0.0f;
  sUQ[warp][lane + 32] = (lane + 32 < head_dim) ? __ldg(&u_qkv_f32[qbase_i + lane + 32]) : 0.0f;
  sG[warp][lane]       = (lane < head_dim)      ? __ldg(&grad_out_f32[gbase_i + lane]) : 0.0f;
  sG[warp][lane + 32]  = (lane + 32 < head_dim) ? __ldg(&grad_out_f32[gbase_i + lane + 32]) : 0.0f;
  __syncwarp(kFullMask);

  const int64_t row_off = p_head_base + static_cast<int64_t>(i) * L;
  const bool recompute_dp = (dP == nullptr);

  // Pass 1: dot_pa, dot_pdp
  float lpa = 0.0f, lpdp = 0.0f;
  for (int j = lane; j < L; j += 32) {
    const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t kb = tok_j * qkv_stride + D_e + head_col;
    const int64_t vb = tok_j * qkv_stride + 2 * D_e + head_col;
    float a_val = 0.0f, dp_val = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      a_val = __fmaf_rn(sUQ[warp][d], __ldg(&qkv_f32[kb + d]), a_val);
      a_val = __fmaf_rn(sQ[warp][d],  __ldg(&u_qkv_f32[kb + d]), a_val);
      if (recompute_dp) dp_val = __fmaf_rn(sG[warp][d], __ldg(&qkv_f32[vb + d]), dp_val);
    }
    const float ub = (j > 0 && has_u_bias) ? __ldg(&u_log_cutoff[csr_edges[row_start + j - 1]]) : 0.0f;
    a_val = __fmaf_rn(a_val, inv_sqrt_dh, ub);
    if (!recompute_dp) dp_val = __ldg(&dP[row_off + j]);
    const float pv = __ldg(&P[row_off + j]);
    lpa = __fmaf_rn(pv, a_val, lpa);
    lpdp = __fmaf_rn(pv, dp_val, lpdp);
  }
  const float dot_pa = warp_reduce_sum(lpa);
  const float dot_pdp = warp_reduce_sum(lpdp);

  // Pass 2: dot_pr and write JA, dL
  float lpr = 0.0f;
  for (int j = lane; j < L; j += 32) {
    const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t kb = tok_j * qkv_stride + D_e + head_col;
    const int64_t vb = tok_j * qkv_stride + 2 * D_e + head_col;
    float a_val = 0.0f, guv_val = 0.0f, dp_val = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      a_val = __fmaf_rn(sUQ[warp][d], __ldg(&qkv_f32[kb + d]), a_val);
      a_val = __fmaf_rn(sQ[warp][d],  __ldg(&u_qkv_f32[kb + d]), a_val);
      guv_val = __fmaf_rn(sG[warp][d], __ldg(&u_qkv_f32[vb + d]), guv_val);
      if (recompute_dp) dp_val = __fmaf_rn(sG[warp][d], __ldg(&qkv_f32[vb + d]), dp_val);
    }
    const float ub = (j > 0 && has_u_bias) ? __ldg(&u_log_cutoff[csr_edges[row_start + j - 1]]) : 0.0f;
    a_val = __fmaf_rn(a_val, inv_sqrt_dh, ub);
    if (!recompute_dp) dp_val = __ldg(&dP[row_off + j]);
    const float pv = __ldg(&P[row_off + j]);
    const float am = __fsub_rn(a_val, dot_pa);
    const float dpm = __fsub_rn(dp_val, dot_pdp);
    const float rv = __fmaf_rn(dpm, am, guv_val);
    lpr = __fmaf_rn(pv, rv, lpr);
    sJA_out[row_off + j] = __fmul_rn(pv, am);
    sDL_out[row_off + j] = __fmul_rn(pv, dpm);
    sZ_out[row_off + j]  = rv;
  }
  const float dot_pr = warp_reduce_sum(lpr);

  // Pass 3: finalize Z, accumulate gG and gQ
  float gg_lo = 0.f, gg_hi = 0.f, gq_lo = 0.f, gq_hi = 0.f;
  for (int j = lane; j < L; j += 32) {
    const float pv = __ldg(&P[row_off + j]);
    const float zv = __fmul_rn(pv, __fsub_rn(sZ_out[row_off + j], dot_pr));
    sZ_out[row_off + j] = zv;
  }
  __syncwarp(kFullMask);
  for (int j = 0; j < L; ++j) {
    const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t kb = tok_j * qkv_stride + D_e + head_col;
    const int64_t vb = tok_j * qkv_stride + 2 * D_e + head_col;
    const float pv = __ldg(&P[row_off + j]);
    const float ja = sJA_out[row_off + j];
    const float zv = sZ_out[row_off + j];
    const float dl = sDL_out[row_off + j];
    if (lane < head_dim) {
      gg_lo = __fmaf_rn(ja, __ldg(&qkv_f32[vb + lane]), gg_lo);
      gg_lo = __fmaf_rn(pv, __ldg(&u_qkv_f32[vb + lane]), gg_lo);
      gq_lo = __fmaf_rn(zv, __ldg(&qkv_f32[kb + lane]), gq_lo);
      gq_lo = __fmaf_rn(dl, __ldg(&u_qkv_f32[kb + lane]), gq_lo);
    }
    if (lane + 32 < head_dim) {
      gg_hi = __fmaf_rn(ja, __ldg(&qkv_f32[vb + lane + 32]), gg_hi);
      gg_hi = __fmaf_rn(pv, __ldg(&u_qkv_f32[vb + lane + 32]), gg_hi);
      gq_hi = __fmaf_rn(zv, __ldg(&qkv_f32[kb + lane + 32]), gq_hi);
      gq_hi = __fmaf_rn(dl, __ldg(&u_qkv_f32[kb + lane + 32]), gq_hi);
    }
  }
  if (lane < head_dim) {
    store_elem_cs<kOutGBf16>(grad_g_out, gbase_i + lane, gg_lo);
    grad_qkv_f32[qbase_i + lane] = __fmul_rn(gq_lo, inv_sqrt_dh);
  }
  if (lane + 32 < head_dim) {
    store_elem_cs<kOutGBf16>(grad_g_out, gbase_i + lane + 32, gg_hi);
    grad_qkv_f32[qbase_i + lane + 32] = __fmul_rn(gq_hi, inv_sqrt_dh);
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) c_attn_b2_stream_stage1_f32g_gen_kernel(
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,
    const float* __restrict__ P, const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ sJA_out, float* __restrict__ sZ_out, float* __restrict__ sDL_out,
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  b2_stream_stage1_gen_impl<false>(
      qkv_f32, grad_out_f32, P, dP, u_qkv_f32, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, sJA_out, sZ_out, sDL_out,
      grad_qkv_f32, grad_g_out, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}

extern "C" __global__ void __launch_bounds__(128, 2) c_attn_b2_stream_stage1_bf16g_gen_kernel(
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,
    const float* __restrict__ P, const float* __restrict__ dP,
    const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ sJA_out, float* __restrict__ sZ_out, float* __restrict__ sDL_out,
    float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  b2_stream_stage1_gen_impl<true>(
      qkv_f32, grad_out_f32, P, dP, u_qkv_f32, u_log_cutoff, has_u_bias != 0,
      row_ptr, csr_edges, center_order, quad_ptr, sJA_out, sZ_out, sDL_out,
      grad_qkv_f32, grad_g_out, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}

extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b2_stream_stage2_gen_kernel(
    const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32,
    const float* __restrict__ u_qkv_f32,
    const float* __restrict__ sJA_in, const float* __restrict__ sZ_in, const float* __restrict__ sDL_in,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ grad_qkv_f32, float* __restrict__ grad_biasH,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  const int k_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = k_block * 4 + warp;
  if (j >= L) return;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (q_off < 0 || p_head_base < 0 || p_head_base > total_p_elems - ll) return;

  float gk_lo = 0.f, gk_hi = 0.f, gv_lo = 0.f, gv_hi = 0.f, db = 0.f;
  for (int i = 0; i < L; ++i) {
    const int64_t tok_i = (i == 0) ? c : (n_nodes + csr_edges[row_start + i - 1]);
    const int64_t qb = tok_i * qkv_stride + head_col;
    const int64_t gb = tok_i * D_e + head_col;
    const int64_t off = p_head_base + static_cast<int64_t>(i) * L + j;
    const float ja = sJA_in[off], zv = sZ_in[off], dl = sDL_in[off];
    if (lane == 0) db = __fadd_rn(db, zv);
    if (lane < head_dim) {
      gv_lo = __fmaf_rn(ja, __ldg(&grad_out_f32[gb + lane]), gv_lo);
      gk_lo = __fmaf_rn(zv, __ldg(&qkv_f32[qb + lane]), gk_lo);
      gk_lo = __fmaf_rn(dl, __ldg(&u_qkv_f32[qb + lane]), gk_lo);
    }
    if (lane + 32 < head_dim) {
      gv_hi = __fmaf_rn(ja, __ldg(&grad_out_f32[gb + lane + 32]), gv_hi);
      gk_hi = __fmaf_rn(zv, __ldg(&qkv_f32[qb + lane + 32]), gk_hi);
      gk_hi = __fmaf_rn(dl, __ldg(&u_qkv_f32[qb + lane + 32]), gk_hi);
    }
  }
  const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
  const int64_t kb = tok_j * qkv_stride + D_e + head_col;
  const int64_t vb = tok_j * qkv_stride + 2 * D_e + head_col;
  if (lane < head_dim) {
    grad_qkv_f32[kb + lane] = __fmul_rn(gk_lo, inv_sqrt_dh);
    grad_qkv_f32[vb + lane] = gv_lo;
  }
  if (lane + 32 < head_dim) {
    grad_qkv_f32[kb + lane + 32] = __fmul_rn(gk_hi, inv_sqrt_dh);
    grad_qkv_f32[vb + lane + 32] = gv_hi;
  }
  if (lane == 0 && j >= 1 && grad_biasH != nullptr) {
    grad_biasH[static_cast<int64_t>(tok_j - n_nodes) * num_heads + h] = db;
  }
}

template <bool kOutBf16>
__device__ __forceinline__ void b1_b2_stream_pass1_gen_impl(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ sDL_out, void* __restrict__ dqkv_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int i = q_block * 4 + warp;
  if (i >= L) return;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (q_off < 0 || p_head_base < 0 || p_head_base > total_p_elems - ll) return;

  const int64_t tok_i = (i == 0) ? c : (n_nodes + csr_edges[row_start + i - 1]);
  const int64_t gb_i = tok_i * D_e + head_col;
  const int64_t qb_i = tok_i * qkv_stride + head_col;
  __shared__ float sG[4][64];
  sG[warp][lane]      = (lane < head_dim)      ? __ldg(&grad_out_f32[gb_i + lane]) : 0.0f;
  sG[warp][lane + 32] = (lane + 32 < head_dim) ? __ldg(&grad_out_f32[gb_i + lane + 32]) : 0.0f;
  __syncwarp(kFullMask);

  const int64_t row_off = p_head_base + static_cast<int64_t>(i) * L;
  float lpdp = 0.0f;
  for (int j = lane; j < L; j += 32) {
    const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t vb = tok_j * qkv_stride + 2 * D_e + head_col;
    float dp = 0.0f;
    for (int d = 0; d < head_dim; ++d) dp = __fmaf_rn(sG[warp][d], __ldg(&qkv_f32[vb + d]), dp);
    sDL_out[row_off + j] = dp;
    lpdp = __fmaf_rn(__ldg(&P[row_off + j]), dp, lpdp);
  }
  const float dot_pdp = warp_reduce_sum(lpdp);
  for (int j = lane; j < L; j += 32) {
    sDL_out[row_off + j] = __fmul_rn(__ldg(&P[row_off + j]), __fsub_rn(sDL_out[row_off + j], dot_pdp));
  }
  __syncwarp(kFullMask);

  float dq_lo = 0.f, dq_hi = 0.f;
  for (int j = 0; j < L; ++j) {
    const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
    const int64_t kb = tok_j * qkv_stride + D_e + head_col;
    const float dl = sDL_out[row_off + j];
    if (lane < head_dim)      dq_lo = __fmaf_rn(dl, __ldg(&qkv_f32[kb + lane]), dq_lo);
    if (lane + 32 < head_dim) dq_hi = __fmaf_rn(dl, __ldg(&qkv_f32[kb + lane + 32]), dq_hi);
  }
  dq_lo = __fmul_rn(dq_lo, inv_sqrt_dh);
  dq_hi = __fmul_rn(dq_hi, inv_sqrt_dh);
  if (prior_dqkv_f32 != nullptr) {
    if (lane < head_dim)      dq_lo = __fadd_rn(dq_lo, __ldg(&prior_dqkv_f32[qb_i + lane]));
    if (lane + 32 < head_dim) dq_hi = __fadd_rn(dq_hi, __ldg(&prior_dqkv_f32[qb_i + lane + 32]));
  }
  if (lane < head_dim)      store_elem_cs<kOutBf16>(dqkv_out, qb_i + lane, dq_lo);
  if (lane + 32 < head_dim) store_elem_cs<kOutBf16>(dqkv_out, qb_i + lane + 32, dq_hi);
}

template <bool kOutBf16>
__device__ __forceinline__ void b1_b2_stream_pass2_gen_impl(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ sDL_in,
    const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ d_biasH,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  const int k_block = blockIdx.x, bh = blockIdx.y;
  const int ord_idx = bh / num_heads, h = bh % num_heads;
  const int64_t D_e = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t qkv_stride = D_e * 3;
  const int64_t head_col = static_cast<int64_t>(h) * head_dim;

  const int c = center_order[ord_idx];
  const int row_start = row_ptr[c];
  const int L = (row_ptr[c + 1] - row_start) + 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = k_block * 4 + warp;
  if (j >= L) return;

  const int64_t q_off = static_cast<int64_t>(quad_ptr[c]);
  const int64_t ll = static_cast<int64_t>(L) * L;
  const int64_t p_head_base = q_off * num_heads + static_cast<int64_t>(h) * ll;
  if (q_off < 0 || p_head_base < 0 || p_head_base > total_p_elems - ll) return;

  float dk_lo = 0.f, dk_hi = 0.f, dv_lo = 0.f, dv_hi = 0.f, db = 0.f;
  for (int i = 0; i < L; ++i) {
    const int64_t tok_i = (i == 0) ? c : (n_nodes + csr_edges[row_start + i - 1]);
    const int64_t qb = tok_i * qkv_stride + head_col;
    const int64_t gb = tok_i * D_e + head_col;
    const int64_t off = p_head_base + static_cast<int64_t>(i) * L + j;
    const float pv = __ldg(&P[off]);
    const float dl = sDL_in[off];
    if (lane == 0) db = __fadd_rn(db, dl);
    if (lane < head_dim) {
      dk_lo = __fmaf_rn(dl, __ldg(&qkv_f32[qb + lane]), dk_lo);
      dv_lo = __fmaf_rn(pv, __ldg(&grad_out_f32[gb + lane]), dv_lo);
    }
    if (lane + 32 < head_dim) {
      dk_hi = __fmaf_rn(dl, __ldg(&qkv_f32[qb + lane + 32]), dk_hi);
      dv_hi = __fmaf_rn(pv, __ldg(&grad_out_f32[gb + lane + 32]), dv_hi);
    }
  }
  dk_lo = __fmul_rn(dk_lo, inv_sqrt_dh);
  dk_hi = __fmul_rn(dk_hi, inv_sqrt_dh);
  const int64_t tok_j = (j == 0) ? c : (n_nodes + csr_edges[row_start + j - 1]);
  const int64_t kb = tok_j * qkv_stride + D_e + head_col;
  const int64_t vb = tok_j * qkv_stride + 2 * D_e + head_col;
  if (prior_dqkv_f32 != nullptr) {
    if (lane < head_dim) {
      dk_lo = __fadd_rn(dk_lo, __ldg(&prior_dqkv_f32[kb + lane]));
      dv_lo = __fadd_rn(dv_lo, __ldg(&prior_dqkv_f32[vb + lane]));
    }
    if (lane + 32 < head_dim) {
      dk_hi = __fadd_rn(dk_hi, __ldg(&prior_dqkv_f32[kb + lane + 32]));
      dv_hi = __fadd_rn(dv_hi, __ldg(&prior_dqkv_f32[vb + lane + 32]));
    }
  }
  if (lane < head_dim) {
    store_elem_cs<kOutBf16>(dqkv_out, kb + lane, dk_lo);
    store_elem_cs<kOutBf16>(dqkv_out, vb + lane, dv_lo);
  }
  if (lane + 32 < head_dim) {
    store_elem_cs<kOutBf16>(dqkv_out, kb + lane + 32, dk_hi);
    store_elem_cs<kOutBf16>(dqkv_out, vb + lane + 32, dv_hi);
  }
  if (lane == 0 && j >= 1 && d_biasH != nullptr) {
    d_biasH[static_cast<int64_t>(tok_j - n_nodes) * num_heads + h] = db;
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b1_b2_stream_pass1_f32out_gen_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ sDL_out, void* __restrict__ dqkv_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  b1_b2_stream_pass1_gen_impl<false>(grad_out_f32, qkv_f32, P, prior_dqkv_f32, row_ptr, csr_edges, center_order, quad_ptr,
                                     sDL_out, dqkv_out, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}
extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b1_b2_stream_pass1_bf16out_gen_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    float* __restrict__ sDL_out, void* __restrict__ dqkv_out,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  b1_b2_stream_pass1_gen_impl<true>(grad_out_f32, qkv_f32, P, prior_dqkv_f32, row_ptr, csr_edges, center_order, quad_ptr,
                                    sDL_out, dqkv_out, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}
extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b1_b2_stream_pass2_f32out_gen_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ sDL_in, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ d_biasH,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  b1_b2_stream_pass2_gen_impl<false>(grad_out_f32, qkv_f32, P, sDL_in, prior_dqkv_f32, row_ptr, csr_edges, center_order, quad_ptr,
                                     dqkv_out, d_biasH, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}
extern "C" __global__ void __launch_bounds__(128, 4) c_attn_b1_b2_stream_pass2_bf16out_gen_kernel(
    const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32,
    const float* __restrict__ P, const float* __restrict__ sDL_in, const float* __restrict__ prior_dqkv_f32,
    const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges,
    const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr,
    void* __restrict__ dqkv_out, float* __restrict__ d_biasH,
    int n_nodes, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh) {
  b1_b2_stream_pass2_gen_impl<true>(grad_out_f32, qkv_f32, P, sDL_in, prior_dqkv_f32, row_ptr, csr_edges, center_order, quad_ptr,
                                    dqkv_out, d_biasH, n_nodes, total_p_elems, num_heads, head_dim, inv_sqrt_dh);
}

extern "C" __global__ void __launch_bounds__(256) sum_heads_gen_sm120_kernel(
    const float* __restrict__ dbH, float* __restrict__ db, int n_edges, int num_heads) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_edges) return;
  const float* p = dbH + static_cast<int64_t>(e) * num_heads;
  float s = 0.0f;
  for (int h = 0; h < num_heads; ++h) s = __fadd_rn(s, p[h]);
  db[e] = s;
}

// =============================================================================
// PART G4: Entry Points (gen32, dh64, gen64)
// =============================================================================
#define B2_GEN_SIG \
  const float* __restrict__ qkv_f32, const float* __restrict__ grad_out_f32, \
  const float* __restrict__ P, const float* __restrict__ dP, \
  const float* __restrict__ u_qkv_f32, const float* __restrict__ u_log_cutoff, int has_u_bias, \
  const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges, \
  const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr, \
  float* __restrict__ grad_qkv_f32, void* __restrict__ grad_g_out, float* __restrict__ grad_biasH, \
  int n_nodes, int start_ord, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh

#define B2_GEN_CALL(SMEM) \
  SMEM, qkv_f32, grad_out_f32, P, dP, u_qkv_f32, u_log_cutoff, has_u_bias != 0, \
  row_ptr, csr_edges, center_order, quad_ptr, grad_qkv_f32, grad_g_out, grad_biasH, \
  n_nodes, start_ord, total_p_elems, num_heads, head_dim, inv_sqrt_dh

#define DEF_B2_GEN_W32(NAME, DHPAD, EXACT, BF16G, RDP, OCC) \
  extern "C" __global__ void __launch_bounds__(256, OCC) NAME(B2_GEN_SIG) { \
    __shared__ B2GenSmem<32, DHPAD> smem; \
    c_attn_b2_sm120_gen_w32_w64_body<32, DHPAD, EXACT, BF16G, RDP>(B2_GEN_CALL(smem)); \
  }

#define DEF_B2_GEN_W64_DYN(NAME, DHPAD, EXACT, BF16G, RDP, OCC) \
  extern "C" __global__ void __launch_bounds__(256, OCC) NAME(B2_GEN_SIG) { \
    extern __shared__ __align__(128) uint8_t smem_gen_raw[]; \
    auto& sm = *reinterpret_cast<B2GenSmem<64, DHPAD>*>(smem_gen_raw); \
    c_attn_b2_sm120_gen_w32_w64_body<64, DHPAD, EXACT, BF16G, RDP>(B2_GEN_CALL(sm)); \
  }

#define DEF_B2_GEN_W128_DYN(NAME, DHPAD, EXACT, BF16G, RDP, OCC) \
  extern "C" __global__ void __launch_bounds__(256, OCC) NAME(B2_GEN_SIG) { \
    extern __shared__ __align__(128) uint8_t smem_gen_raw[]; \
    c_attn_b2_sm120_gen_w128_body<DHPAD, EXACT, BF16G, RDP>( \
        B2_GEN_CALL(*reinterpret_cast<B2W128GenSmem<DHPAD>*>(smem_gen_raw))); \
  }

// gen32 (Dh <= 32)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_f32g_gen32,      32, false, false, false, 3)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_f32g_rdp_gen32,  32, false, false, true,  3)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_bf16g_gen32,     32, false, true,  false, 3)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_bf16g_rdp_gen32, 32, false, true,  true,  3)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_f32g_gen32,      32, false, false, false, 2)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_f32g_rdp_gen32,  32, false, false, true,  2)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_bf16g_gen32,     32, false, true,  false, 2)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_bf16g_rdp_gen32, 32, false, true,  true,  2)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_f32g_gen32,      32, false, false, false, 1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_f32g_rdp_gen32,  32, false, false, true,  1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_bf16g_gen32,     32, false, true,  false, 1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_bf16g_rdp_gen32, 32, false, true,  true,  1)

// dh64 (Dh == 64 exact 128-bit fast path!)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_f32g_dh64,      64, true, false, false, 2)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_f32g_rdp_dh64,  64, true, false, true,  2)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_bf16g_dh64,     64, true, true,  false, 2)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_bf16g_rdp_dh64, 64, true, true,  true,  2)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_f32g_dh64,      64, true, false, false, 1)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_f32g_rdp_dh64,  64, true, false, true,  1)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_bf16g_dh64,     64, true, true,  false, 1)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_bf16g_rdp_dh64, 64, true, true,  true,  1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_f32g_dh64,      64, true, false, false, 1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_f32g_rdp_dh64,  64, true, false, true,  1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_bf16g_dh64,     64, true, true,  false, 1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_bf16g_rdp_dh64, 64, true, true,  true,  1)

// gen64 (32 < Dh < 64, e.g. Dh == 48)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_f32g_gen64,      64, false, false, false, 2)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_f32g_rdp_gen64,  64, false, false, true,  2)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_bf16g_gen64,     64, false, true,  false, 2)
DEF_B2_GEN_W32(c_attn_b2_sm120_w32_bf16g_rdp_gen64, 64, false, true,  true,  2)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_f32g_gen64,      64, false, false, false, 1)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_f32g_rdp_gen64,  64, false, false, true,  1)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_bf16g_gen64,     64, false, true,  false, 1)
DEF_B2_GEN_W64_DYN(c_attn_b2_sm120_w64_bf16g_rdp_gen64, 64, false, true,  true,  1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_f32g_gen64,      64, false, false, false, 1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_f32g_rdp_gen64,  64, false, false, true,  1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_bf16g_gen64,     64, false, true,  false, 1)
DEF_B2_GEN_W128_DYN(c_attn_b2_sm120_w128_bf16g_rdp_gen64, 64, false, true,  true,  1)

#define B1B2_GEN_SIG \
  const float* __restrict__ grad_out_f32, const float* __restrict__ qkv_f32, \
  const float* __restrict__ P, const float* __restrict__ prior_dqkv_f32, \
  const int32_t* __restrict__ row_ptr, const int32_t* __restrict__ csr_edges, \
  const int32_t* __restrict__ center_order, const int32_t* __restrict__ quad_ptr, \
  void* __restrict__ dqkv_out, float* __restrict__ d_biasH, \
  int n_nodes, int start_ord, int64_t total_p_elems, int num_heads, int head_dim, float inv_sqrt_dh

#define DEF_B1B2_GEN(NAME, MAXL, DHPAD, EXACT, BF16OUT, OCC) \
  extern "C" __global__ void __launch_bounds__(256, OCC) NAME(B1B2_GEN_SIG) { \
    extern __shared__ __align__(128) uint8_t smem_gen_raw[]; \
    c_attn_b1_b2_sm120_gen_body<MAXL, DHPAD, EXACT, BF16OUT>( \
        *reinterpret_cast<B1B2GenSmem<MAXL, DHPAD>*>(smem_gen_raw), \
        grad_out_f32, qkv_f32, P, prior_dqkv_f32, row_ptr, csr_edges, center_order, quad_ptr, \
        dqkv_out, d_biasH, n_nodes, start_ord, total_p_elems, num_heads, head_dim, inv_sqrt_dh); \
  }

DEF_B1B2_GEN(c_attn_b1_b2_sm120_w32_f32out_gen32,   32,  32, false, false, 4)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w32_bf16out_gen32,  32,  32, false, true,  4)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w64_f32out_gen32,   64,  32, false, false, 3)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w64_bf16out_gen32,  64,  32, false, true,  3)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w128_f32out_gen32,  128, 32, false, false, 2)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w128_bf16out_gen32, 128, 32, false, true,  2)

DEF_B1B2_GEN(c_attn_b1_b2_sm120_w32_f32out_dh64,   32,  64, true, false, 3)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w32_bf16out_dh64,  32,  64, true, true,  3)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w64_f32out_dh64,   64,  64, true, false, 2)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w64_bf16out_dh64,  64,  64, true, true,  2)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w128_f32out_dh64,  128, 64, true, false, 1)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w128_bf16out_dh64, 128, 64, true, true,  1)

DEF_B1B2_GEN(c_attn_b1_b2_sm120_w32_f32out_gen64,   32,  64, false, false, 3)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w32_bf16out_gen64,  32,  64, false, true,  3)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w64_f32out_gen64,   64,  64, false, false, 2)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w64_bf16out_gen64,  64,  64, false, true,  2)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w128_f32out_gen64,  128, 64, false, false, 1)
DEF_B1B2_GEN(c_attn_b1_b2_sm120_w128_bf16out_gen64, 128, 64, false, true,  1)
