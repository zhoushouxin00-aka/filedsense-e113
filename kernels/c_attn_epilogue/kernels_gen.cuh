extern __shared__ __align__(16) float4 smem_f4[];
// Generalized width-D kernels (D % 4 == 0; MXFP8 kernels for D % 128 == 0) for Multi-Scale SM120 Attention.
// Existing width=256 fast-path kernels in kernels.cu remain 100% untouched.

using uint8_t = unsigned char;

__device__ __forceinline__ uint2 ld_cs_u2_g(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_u4_g(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ float4 unpack_bf16_u2_g(uint2 v) {
  return make_float4(
      __uint_as_float(v.x << 16),
      __uint_as_float(v.x & 0xffff0000u),
      __uint_as_float(v.y << 16),
      __uint_as_float(v.y & 0xffff0000u));
}

__device__ __forceinline__ float4 quant_f4_bf16_rn_g(float4 v) {
  return unpack_bf16_u2_g(pack_f4_to_bf16_u2(v));
}

__device__ __forceinline__ float4 f4_mul_g(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 f4_scale_g(float4 a, float s) {
  return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float f4_dot_g(float4 a, float4 b) {
  return __fmaf_rn(a.x, b.x, __fmaf_rn(a.y, b.y, __fmaf_rn(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ uint32_t max_u16x2_g(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t bf16x4_to_e4m3x4_g(uint32_t bf_lo, uint32_t bf_hi, float inv_scale) {
  float f0 = __uint_as_float(bf_lo << 16) * inv_scale;
  float f1 = __uint_as_float(bf_lo & 0xffff0000u) * inv_scale;
  float f2 = __uint_as_float(bf_hi << 16) * inv_scale;
  float f3 = __uint_as_float(bf_hi & 0xffff0000u) * inv_scale;
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3), "f"(f2));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

// XOR-8 swizzle over 32x128 BF16 SMEM tile (8 KB): 0 bank conflicts on both row stores and col gathers.
__device__ __forceinline__ void st_smem_bf16_swz_128(uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * 128 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void quant_emit_32x1_bf16_smem_128(
    const uint16_t* __restrict__ smem_bf16,
    int col_local, int col_global, int D, int k64, int k_half,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_sf) {
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int r0 = i * 2;
    int r1 = r0 + 1;
    uint32_t lo = smem_bf16[r0 * 128 + (col_local ^ ((r0 & 7) << 3))];
    uint32_t hi = smem_bf16[r1 * 128 + (col_local ^ ((r1 & 7) << 3))];
    uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = max_u16x2_g(amax2, p & ABS_MASK);
  }
  uint32_t amax = (amax2 & 0x7fffu) > (amax2 >> 16) ? (amax2 & 0x7fffu) : (amax2 >> 16);
  uint32_t e = (amax + 0x1fu) >> 7;
  uint32_t u = (e > 9u) ? ((e - 8u < 253u) ? (e - 8u) : 253u) : 1u;
  float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = bf16x4_to_e4m3x4_g(raw[0],  raw[1],  inv_s);
  q0.y = bf16x4_to_e4m3x4_g(raw[2],  raw[3],  inv_s);
  q0.z = bf16x4_to_e4m3x4_g(raw[4],  raw[5],  inv_s);
  q0.w = bf16x4_to_e4m3x4_g(raw[6],  raw[7],  inv_s);
  q1.x = bf16x4_to_e4m3x4_g(raw[8],  raw[9],  inv_s);
  q1.y = bf16x4_to_e4m3x4_g(raw[10], raw[11], inv_s);
  q1.z = bf16x4_to_e4m3x4_g(raw[12], raw[13], inv_s);
  q1.w = bf16x4_to_e4m3x4_g(raw[14], raw[15], inv_s);

  const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(D) + static_cast<size_t>(col_global);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  st_cs_u4_g(reinterpret_cast<uint4*>(out_p + 0), q0);
  st_cs_u4_g(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(D) + static_cast<size_t>(col_global)] =
      static_cast<uint8_t>(u);
}

// -----------------------------------------------------------------------------
// G1. Generalized Fwd RMSNorm+Join (any D % 4 == 0): blk=(32, 4, 1)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 6) void c_rms_join_fwd_gen_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4,
    float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float eps) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;
  const float inv_width = 1.0f / static_cast<float>(vec_cols * 4);
  const float4* src = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * vec_cols)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * vec_cols);

  float sq = 0.0f;
  for (int c = lane; c < vec_cols; c += 32) {
    const float4 x = src[c];
    sq += f4_dot_g(x, x);
  }
  sq = warp_allreduce_sum(sq);
  const float inv = rsqrt_exact_f32(sq * inv_width + eps);
  if (lane == 0) inv_rms[row] = inv;

  const int64_t dst_base = static_cast<int64_t>(row) * vec_cols;
  for (int c = lane; c < vec_cols; c += 32) {
    const float4 x = src[c];
    const float4 w = weight4[c];
    const float4 y = make_float4(x.x * inv * w.x, x.y * inv * w.y, x.z * inv * w.z, x.w * inv * w.w);
    out_f32_4[dst_base + c] = y;
    st_cs_u2(out_bf16_4 + dst_base + c, pack_f4_to_bf16_u2(y));
  }
}

// -----------------------------------------------------------------------------
// G2. Generalized B1 RMSNorm+Split (any D % 4 == 0): blk=(32, 4, 1)
// -----------------------------------------------------------------------------
template <bool kSaveGradBf16>
__device__ __forceinline__ void rms_split_b1_gen_impl(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    uint2* __restrict__ grad_bf16_4) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;
  const float inv_width = 1.0f / static_cast<float>(vec_cols * 4);
  const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
  const bool is_node = (row < n_nodes);
  const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
  const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);

  float dot = 0.0f;
  for (int c = lane; c < vec_cols; c += 32) {
    const float4 dy = ld_cs_f4(grad4 + g_base + c);
    if constexpr (kSaveGradBf16) {
      st_cs_u2(grad_bf16_4 + g_base + c, pack_f4_to_bf16_u2(dy));
    }
    const float4 x = x_ptr[c];
    const float4 w = weight4[c];
    dot += f4_dot_g(f4_mul_g(dy, w), x);
  }
  dot = warp_allreduce_sum(dot);
  const float inv = inv_rms[row];
  const float c2 = (inv * inv * inv) * (dot * inv_width);

  for (int c = lane; c < vec_cols; c += 32) {
    const float4 dy = grad4[g_base + c];
    const float4 x = x_ptr[c];
    const float4 w = weight4[c];
    const float4 s = f4_mul_g(dy, w);
    float4 out = make_float4(
        inv * s.x - c2 * x.x, inv * s.y - c2 * x.y,
        inv * s.z - c2 * x.z, inv * s.w - c2 * x.w);
    if (is_node) {
      d_nodes4[sub_base + c] = out;
      st_cs_u2(d_nodes_bf16_4 + sub_base + c, pack_f4_to_bf16_u2(out));
    } else {
      if (edges_skip4 != nullptr) {
        out = f4_add(out, ld_cs_f4(edges_skip4 + sub_base + c));
      }
      d_edges4[sub_base + c] = out;
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 6) void c_rms_split_b1_f32_dual_nodes_gen_kernel(
    const float4* __restrict__ grad4, const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4, const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms, const float4* __restrict__ edges_skip4,
    int n_nodes, int total_rows, int vec_cols,
    float4* __restrict__ d_nodes4, uint2* __restrict__ d_nodes_bf16_4, float4* __restrict__ d_edges4) {
  rms_split_b1_gen_impl<false>(grad4, nodes4, edges4, weight4, inv_rms, edges_skip4,
                               n_nodes, total_rows, vec_cols, d_nodes4, d_nodes_bf16_4, d_edges4, nullptr);
}

extern "C" __global__ __launch_bounds__(128, 6) void c_rms_split_b1_f32_save_all_gen_kernel(
    const float4* __restrict__ grad4, const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4, const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms, const float4* __restrict__ edges_skip4,
    int n_nodes, int total_rows, int vec_cols,
    float4* __restrict__ d_nodes4, uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4, uint2* __restrict__ grad_bf16_4) {
  rms_split_b1_gen_impl<true>(grad4, nodes4, edges4, weight4, inv_rms, edges_skip4,
                              n_nodes, total_rows, vec_cols, d_nodes4, d_nodes_bf16_4, d_edges4, grad_bf16_4);
}

// -----------------------------------------------------------------------------
// G3. Generalized B2 FwdNode RMSNorm+Split+dgamma+d_nodes_bf16+db_con (any D % 4 == 0)
//     Dynamic SMEM = 8 * vec_cols * sizeof(float4) (s_dg[4][vec_cols] + s_db[4][vec_cols])
// -----------------------------------------------------------------------------
template <bool kEdgesBetaOne>
__device__ __forceinline__ void c_rms_split_b1_with_dgamma_dual_gen_impl(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4,
    float4* __restrict__ dbcon_partials4) {
    float4* s_dg = smem_f4;
  float4* s_db = smem_f4 + 4 * vec_cols;

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const float inv_width = 1.0f / static_cast<float>(vec_cols * 4);
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int c = lane; c < vec_cols; c += 32) {
    s_dg[wy * vec_cols + c] = z4;
    s_db[wy * vec_cols + c] = z4;
  }

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
    const bool is_node = (row < n_nodes);
    const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
    const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);
    const float inv = inv_rms[row];

    float dot = 0.0f;
    for (int c = lane; c < vec_cols; c += 32) {
      const float4 dy = ld_cs_f4(grad4 + g_base + c);
      const float4 x = ld_cs_f4(x_ptr + c);
      const float4 w = weight4[c];
      dot += f4_dot_g(f4_mul_g(dy, w), x);
    }
    dot = warp_allreduce_sum(dot);
    const float c2 = (inv * inv * inv) * (dot * inv_width);

    for (int c = lane; c < vec_cols; c += 32) {
      const float4 dy = grad4[g_base + c];
      const float4 x = x_ptr[c];
      const float4 w = weight4[c];
      const float4 s = f4_mul_g(dy, w);
      float4 dg = s_dg[wy * vec_cols + c];
      dg.x += dy.x * x.x * inv; dg.y += dy.y * x.y * inv;
      dg.z += dy.z * x.z * inv; dg.w += dy.w * x.w * inv;
      s_dg[wy * vec_cols + c] = dg;

      float4 out = make_float4(
          inv * s.x - c2 * x.x, inv * s.y - c2 * x.y,
          inv * s.z - c2 * x.z, inv * s.w - c2 * x.w);
      if (is_node) {
        if (nodes_add4 != nullptr) out = f4_add(out, ld_cs_f4(nodes_add4 + sub_base + c));
        d_nodes4[sub_base + c] = out;
        d_nodes_bf16_4[sub_base + c] = pack_f4_to_bf16_u2(out);
        s_db[wy * vec_cols + c] = f4_add(s_db[wy * vec_cols + c], out);
      } else {
        if (edges_add4 != nullptr) out = f4_add(out, ld_cs_f4(edges_add4 + sub_base + c));
        if constexpr (kEdgesBetaOne) out = f4_add(out, ld_cs_f4(d_edges4 + sub_base + c));
        d_edges4[sub_base + c] = out;
      }
    }
  }

  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * vec_cols;
    for (int c = lane; c < vec_cols; c += 32) {
      dgamma_partials4[pbase + c] = f4_add(
          f4_add(s_dg[0 * vec_cols + c], s_dg[1 * vec_cols + c]),
          f4_add(s_dg[2 * vec_cols + c], s_dg[3 * vec_cols + c]));
      dbcon_partials4[pbase + c] = f4_add(
          f4_add(s_db[0 * vec_cols + c], s_db[1 * vec_cols + c]),
          f4_add(s_db[2 * vec_cols + c], s_db[3 * vec_cols + c]));
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void c_rms_split_b1_with_dgamma_dual_gen_kernel(
    const float4* __restrict__ grad4, const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4, const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms, const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4, int n_nodes, int total_rows, int vec_cols,
    float4* __restrict__ d_nodes4, uint2* __restrict__ d_nodes_bf16_4, float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4, float4* __restrict__ dbcon_partials4) {
  c_rms_split_b1_with_dgamma_dual_gen_impl<false>(
      grad4, nodes4, edges4, weight4, inv_rms, nodes_add4, edges_add4,
      n_nodes, total_rows, vec_cols, d_nodes4, d_nodes_bf16_4, d_edges4, dgamma_partials4, dbcon_partials4);
}

extern "C" __global__ __launch_bounds__(128, 4) void c_rms_split_b1_with_dgamma_dual_eprior_gen_kernel(
    const float4* __restrict__ grad4, const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4, const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms, const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4, int n_nodes, int total_rows, int vec_cols,
    float4* __restrict__ d_nodes4, uint2* __restrict__ d_nodes_bf16_4, float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4, float4* __restrict__ dbcon_partials4) {
  c_rms_split_b1_with_dgamma_dual_gen_impl<true>(
      grad4, nodes4, edges4, weight4, inv_rms, nodes_add4, edges_add4,
      n_nodes, total_rows, vec_cols, d_nodes4, d_nodes_bf16_4, d_edges4, dgamma_partials4, dbcon_partials4);
}

// -----------------------------------------------------------------------------
// G4. Generalized B2 RMSNorm+Split Dual FP32+BF16 (any D % 4 == 0)
//     Dynamic SMEM = 4 * vec_cols * sizeof(float4) (s_dg[4][vec_cols])
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void c_rms_split_b2_f32_dual_gen_kernel(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const float4* __restrict__ dx_norm4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ u_xnorm_f32_4,
    uint2* __restrict__ u_xnorm_bf16_4,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4) {
    float4* s_dg = smem_f4;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const float inv_width = 1.0f / static_cast<float>(vec_cols * 4);
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int c = lane; c < vec_cols; c += 32) {
    s_dg[wy * vec_cols + c] = z4;
  }

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
    const bool is_node = (row < n_nodes);
    const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
    const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);
    const float4* u_ptr = is_node
        ? (dir_nodes4 ? (dir_nodes4 + sub_base) : nullptr)
        : (dir_edges4 ? (dir_edges4 + sub_base) : nullptr);

    float dot_ux = 0.0f, dot_us = 0.0f, dot_xs = 0.0f;
    for (int c = lane; c < vec_cols; c += 32) {
      const float4 dh = ld_cs_f4(dx_norm4 + g_base + c);
      const float4 x = x_ptr[c];
      const float4 u = u_ptr ? u_ptr[c] : z4;
      const float4 w = weight4[c];
      const float4 s = f4_mul_g(dh, w);
      dot_ux += f4_dot_g(u, x);
      dot_us += f4_dot_g(u, s);
      dot_xs += f4_dot_g(x, s);
    }
    const float A = warp_allreduce_sum(dot_ux) * inv_width;
    const float C = warp_allreduce_sum(dot_us);
    const float B = warp_allreduce_sum(dot_xs) * inv_width;

    const float r = inv_rms[row];
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r5 = r3 * r2;
    const float r3_A = r3 * A;
    const float x_coeff = 3.0f * r5 * A * B - r3 * C * inv_width;
    float4* dx_dst = is_node ? (d_nodes4 + sub_base) : (d_edges4 + sub_base);

    for (int c = lane; c < vec_cols; c += 32) {
      const float4 dh = dx_norm4[g_base + c];
      const float4 x = x_ptr[c];
      const float4 u = u_ptr ? u_ptr[c] : z4;
      const float4 w = weight4[c];
      const float4 s = f4_mul_g(dh, w);
      const float4 sb = make_float4(
          r * u.x - r3_A * x.x, r * u.y - r3_A * x.y,
          r * u.z - r3_A * x.z, r * u.w - r3_A * x.w);
      const float4 uxn = f4_mul_g(sb, w);
      u_xnorm_f32_4[g_base + c] = uxn;
      u_xnorm_bf16_4[g_base + c] = pack_f4_to_bf16_u2(uxn);

      float4 dg = s_dg[wy * vec_cols + c];
      dg.x += dh.x * sb.x; dg.y += dh.y * sb.y;
      dg.z += dh.z * sb.z; dg.w += dh.w * sb.w;
      s_dg[wy * vec_cols + c] = dg;

      const float4 gx = make_float4(
          -r3 * (B * u.x + A * s.x) + x_coeff * x.x,
          -r3 * (B * u.y + A * s.y) + x_coeff * x.y,
          -r3 * (B * u.z + A * s.z) + x_coeff * x.z,
          -r3 * (B * u.w + A * s.w) + x_coeff * x.w);
      st_cs_f4(dx_dst + c, gx);
    }
  }

  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * vec_cols;
    for (int c = lane; c < vec_cols; c += 32) {
      dgamma_partials4[pbase + c] = f4_add(
          f4_add(s_dg[0 * vec_cols + c], s_dg[1 * vec_cols + c]),
          f4_add(s_dg[2 * vec_cols + c], s_dg[3 * vec_cols + c]));
    }
  }
}

// -----------------------------------------------------------------------------
// G5. Generalized Join + Dual FP32/BF16 + ColSum (any D % 4 == 0): blk=(64, 4, 1)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void c_join_rows_f32_bf16_colsum_gen_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4,
    float4* __restrict__ colsum_partials4) {
  __shared__ float4 s_sum[4][64];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int c_base = 0; c_base < vec_cols; c_base += 64) {
    const int col4 = c_base + tx;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (col4 < vec_cols) {
      for (int row = r_start + ty; row < r_end; row += 4) {
        float4 v;
        if (row < n_nodes) {
          v = nodes4 ? ld_cs_f4(nodes4 + static_cast<int64_t>(row) * vec_cols + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
          v = edges4 ? ld_cs_f4(edges4 + static_cast<int64_t>(row - n_nodes) * vec_cols + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const int64_t dst = static_cast<int64_t>(row) * vec_cols + col4;
        out_f32_4[dst] = v;
        st_cs_u2(out_bf16_4 + dst, pack_f4_to_bf16_u2(v));
        acc = f4_add(acc, v);
      }
    }
    s_sum[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col4 < vec_cols) {
      colsum_partials4[static_cast<int64_t>(blockIdx.x) * vec_cols + col4] =
          f4_add(f4_add(s_sum[0][tx], s_sum[1][tx]), f4_add(s_sum[2][tx], s_sum[3][tx]));
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// G6. Generalized Split u_raw_out [T, D] -> (u_nd_f32, u_nd_bf16, d_de): blk=(64, 4, 1)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void c_split_raw_out_b2_gen_kernel(
    const float4* __restrict__ u_raw_out4,
    const float4* __restrict__ u_edges4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ u_nd_f32_4,
    uint2* __restrict__ u_nd_bf16_4,
    float4* __restrict__ d_de4) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int tx = threadIdx.x;
  for (int col4 = tx; col4 < vec_cols; col4 += 64) {
    const float4 v = ld_cs_f4(u_raw_out4 + static_cast<int64_t>(row) * vec_cols + col4);
    if (row < n_nodes) {
      const int64_t n_off = static_cast<int64_t>(row) * vec_cols + col4;
      u_nd_f32_4[n_off] = v;
      u_nd_bf16_4[n_off] = pack_f4_to_bf16_u2(v);
    } else if (d_de4 != nullptr) {
      const int64_t e_off = static_cast<int64_t>(row - n_nodes) * vec_cols + col4;
      float4 out = v;
      if (u_edges4 != nullptr) out = f4_add(out, ld_cs_f4(u_edges4 + e_off));
      d_de4[e_off] = out;
    }
  }
}

// -----------------------------------------------------------------------------
// G7. Generalized Join rows -> (out_f32, out_bf16) & Bias+Split+EdgeResidual: blk=(64, 4, 1)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void c_join_rows_f32_and_bf16_gen_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int tx = threadIdx.x;
  for (int col4 = tx; col4 < vec_cols; col4 += 64) {
    float4 v;
    if (row < n_nodes) {
      v = nodes4 ? ld_cs_f4(nodes4 + static_cast<int64_t>(row) * vec_cols + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
      v = edges4 ? ld_cs_f4(edges4 + static_cast<int64_t>(row - n_nodes) * vec_cols + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int64_t dst = static_cast<int64_t>(row) * vec_cols + col4;
    out_f32_4[dst] = v;
    st_cs_u2(out_bf16_4 + dst, pack_f4_to_bf16_u2(v));
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void c_bias_split_edge_residual_gen_kernel(
    const float4* __restrict__ raw_out4,
    const float4* __restrict__ bias4,
    const float4* __restrict__ edges4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ nd_f32_4,
    float4* __restrict__ edges_next4) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int tx = threadIdx.x;
  for (int col4 = tx; col4 < vec_cols; col4 += 64) {
    float4 v = ld_cs_f4(raw_out4 + static_cast<int64_t>(row) * vec_cols + col4);
    if (bias4 != nullptr) v = f4_add(v, bias4[col4]);
    if (row < n_nodes) {
      nd_f32_4[static_cast<int64_t>(row) * vec_cols + col4] = v;
    } else {
      const int64_t e_off = static_cast<int64_t>(row - n_nodes) * vec_cols + col4;
      edges_next4[e_off] = f4_add(v, ld_cs_f4(edges4 + e_off));
    }
  }
}

// -----------------------------------------------------------------------------
// G8. Generalized Split-RMSNorm B1 Projection-Residual (any D % 4 == 0, P0-4 exact at gamma==0!)
//     Saves unscaled pre-gamma dx_norm_bf16 [total_rows, D] + alpha_f32 [total_rows].
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 6) void c_rms_split_b1_proj_gen_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    uint2* __restrict__ dx_norm_bf16_4,
    float* __restrict__ alpha_f32) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;
  const float inv_width = 1.0f / static_cast<float>(vec_cols * 4);
  const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
  const bool is_node = (row < n_nodes);
  const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
  const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);
  const float a = inv_rms[row];

  float dot_yg = 0.0f;
  for (int c = lane; c < vec_cols; c += 32) {
    const float4 dh = ld_cs_f4(grad4 + g_base + c);
    st_cs_u2(dx_norm_bf16_4 + g_base + c, pack_f4_to_bf16_u2(dh));
    const float4 y = f4_scale_g(x_ptr[c], a);
    const float4 g = f4_mul_g(dh, weight4[c]);
    dot_yg += f4_dot_g(y, g);
  }
  const float alpha = warp_allreduce_sum(dot_yg) * inv_width;
  if (lane == 0) alpha_f32[row] = alpha;

  for (int c = lane; c < vec_cols; c += 32) {
    const float4 dh = grad4[g_base + c];
    const float4 y = f4_scale_g(x_ptr[c], a);
    const float4 g = f4_mul_g(dh, weight4[c]);
    const float4 G = make_float4(
        g.x - alpha * y.x, g.y - alpha * y.y,
        g.z - alpha * y.z, g.w - alpha * y.w);
    float4 xbar = f4_scale_g(G, a);
    if (is_node) {
      d_nodes4[sub_base + c] = xbar;
      st_cs_u2(d_nodes_bf16_4 + sub_base + c, pack_f4_to_bf16_u2(xbar));
    } else {
      if (edges_skip4 != nullptr) xbar = f4_add(xbar, ld_cs_f4(edges_skip4 + sub_base + c));
      d_edges4[sub_base + c] = xbar;
    }
  }
}

// -----------------------------------------------------------------------------
// G9. Generalized Split-RMSNorm B2 Projection-Residual (any D % 4 == 0, P0-4 exact at gamma==0!)
//     Dynamic SMEM = 4 * vec_cols * sizeof(float4) (s_dg[4][vec_cols])
// -----------------------------------------------------------------------------
template <bool kQuantizeUBf16, bool kOutF32>
__device__ __forceinline__ void c_rms_split_b2_proj_gen_impl(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ dx_norm_bf16_4,
    const float* __restrict__ alpha_arr,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    int vec_cols,
    float eps,
    float4* __restrict__ u_xnorm_f32_4,
    uint2* __restrict__ u_xnorm_bf16_4,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4) {
    float4* s_dg = smem_f4;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const float inv_width = 1.0f / static_cast<float>(vec_cols * 4);
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  const uint2 zu2 = make_uint2(0u, 0u);

  for (int c = lane; c < vec_cols; c += 32) {
    s_dg[wy * vec_cols + c] = z4;
  }

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
    const bool is_node = (row < n_nodes);
    const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
    const float4* u_ptr = is_node ? dir_nodes4 : dir_edges4;
    float4* dx_dst = is_node ? (d_nodes4 + sub_base) : (d_edges4 + sub_base);

    if (u_ptr == nullptr) {
      for (int c = lane; c < vec_cols; c += 32) {
        if constexpr (kOutF32) u_xnorm_f32_4[g_base + c] = z4;
        u_xnorm_bf16_4[g_base + c] = zu2;
        st_cs_f4(dx_dst + c, z4);
      }
      continue;
    }

    const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);
    const float4* u_row = u_ptr + sub_base;
    const float a = inv_rms[row];
    const float alpha = alpha_arr[row];

    float dot_yu = 0.0f;
    for (int c = lane; c < vec_cols; c += 32) {
      const float4 y = f4_scale_g(x_ptr[c], a);
      dot_yu += f4_dot_g(y, u_row[c]);
    }
    const float beta = warp_allreduce_sum(dot_yu) * inv_width;

    float dot_GU = 0.0f;
    for (int c = lane; c < vec_cols; c += 32) {
      const float4 y = f4_scale_g(x_ptr[c], a);
      const float4 u = u_row[c];
      float4 U = make_float4(u.x - beta * y.x, u.y - beta * y.y, u.z - beta * y.z, u.w - beta * y.w);
      if constexpr (kQuantizeUBf16) U = quant_f4_bf16_rn_g(U);
      const float4 dh = unpack_bf16_u2_g(ld_cs_u2_g(dx_norm_bf16_4 + g_base + c));
      const float4 w = weight4[c];
      const float4 G = make_float4(
          __fmaf_rn(dh.x, w.x, -alpha * y.x), __fmaf_rn(dh.y, w.y, -alpha * y.y),
          __fmaf_rn(dh.z, w.z, -alpha * y.z), __fmaf_rn(dh.w, w.w, -alpha * y.w));
      dot_GU += f4_dot_g(G, U);
    }
    const float mean_GU = warp_allreduce_sum(dot_GU) * inv_width;
    const float a2 = a * a;
    const float c_val = mean_GU + (eps * a2) * alpha * beta;
    const float sG = -a2 * beta;
    const float sU = -a2 * alpha;
    const float sy = -a2 * c_val;

    for (int c = lane; c < vec_cols; c += 32) {
      const float4 y = f4_scale_g(x_ptr[c], a);
      const float4 u = u_row[c];
      float4 U = make_float4(u.x - beta * y.x, u.y - beta * y.y, u.z - beta * y.z, u.w - beta * y.w);
      if constexpr (kQuantizeUBf16) U = quant_f4_bf16_rn_g(U);
      const float4 w = weight4[c];
      const float4 uxn = make_float4(a * w.x * U.x, a * w.y * U.y, a * w.z * U.z, a * w.w * U.w);
      if constexpr (kOutF32) u_xnorm_f32_4[g_base + c] = uxn;
      u_xnorm_bf16_4[g_base + c] = pack_f4_to_bf16_u2(uxn);

      const float4 dh = unpack_bf16_u2_g(dx_norm_bf16_4[g_base + c]);
      float4 dg = s_dg[wy * vec_cols + c];
      dg.x = __fmaf_rn(dh.x, a * U.x, dg.x);
      dg.y = __fmaf_rn(dh.y, a * U.y, dg.y);
      dg.z = __fmaf_rn(dh.z, a * U.z, dg.z);
      dg.w = __fmaf_rn(dh.w, a * U.w, dg.w);
      s_dg[wy * vec_cols + c] = dg;

      const float4 G = make_float4(
          __fmaf_rn(dh.x, w.x, -alpha * y.x), __fmaf_rn(dh.y, w.y, -alpha * y.y),
          __fmaf_rn(dh.z, w.z, -alpha * y.z), __fmaf_rn(dh.w, w.w, -alpha * y.w));
      st_cs_f4(dx_dst + c, make_float4(
          __fmaf_rn(sG, G.x, __fmaf_rn(sU, U.x, sy * y.x)),
          __fmaf_rn(sG, G.y, __fmaf_rn(sU, U.y, sy * y.y)),
          __fmaf_rn(sG, G.z, __fmaf_rn(sU, U.z, sy * y.z)),
          __fmaf_rn(sG, G.w, __fmaf_rn(sU, U.w, sy * y.w))));
    }
  }

  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * vec_cols;
    for (int c = lane; c < vec_cols; c += 32) {
      dgamma_partials4[pbase + c] = f4_add(
          f4_add(s_dg[0 * vec_cols + c], s_dg[1 * vec_cols + c]),
          f4_add(s_dg[2 * vec_cols + c], s_dg[3 * vec_cols + c]));
    }
  }
}

#define DEFINE_RMS_B2_PROJ_GEN(NAME, QUANT_U, OUT_F32) \
  extern "C" __global__ __launch_bounds__(128, 4) void NAME( \
      const float4* __restrict__ dir_nodes4, const float4* __restrict__ dir_edges4, \
      const uint2* __restrict__ dx_norm_bf16_4, const float* __restrict__ alpha_arr, \
      const float4* __restrict__ nodes4, const float4* __restrict__ edges4, \
      const float4* __restrict__ weight4, const float* __restrict__ inv_rms, \
      int n_nodes, int total_rows, int vec_cols, float eps, \
      float4* __restrict__ u_xnorm_f32_4, uint2* __restrict__ u_xnorm_bf16_4, \
      float4* __restrict__ d_nodes4, float4* __restrict__ d_edges4, \
      float4* __restrict__ dgamma_partials4) { \
    c_rms_split_b2_proj_gen_impl<QUANT_U, OUT_F32>( \
        dir_nodes4, dir_edges4, dx_norm_bf16_4, alpha_arr, nodes4, edges4, weight4, inv_rms, \
        n_nodes, total_rows, vec_cols, eps, u_xnorm_f32_4, u_xnorm_bf16_4, d_nodes4, d_edges4, dgamma_partials4); \
  }

DEFINE_RMS_B2_PROJ_GEN(c_rms_split_b2_proj_gen_uF32_dual_kernel,    false, true)
DEFINE_RMS_B2_PROJ_GEN(c_rms_split_b2_proj_gen_uF32_bf16out_kernel, false, false)
DEFINE_RMS_B2_PROJ_GEN(c_rms_split_b2_proj_gen_uBF16_dual_kernel,   true,  true)
DEFINE_RMS_B2_PROJ_GEN(c_rms_split_b2_proj_gen_uBF16_bf16out_kernel, true, false)

// -----------------------------------------------------------------------------
// G10a. Generalized Fwd Split-RMSNorm + Fused MXFP8 Quant (any D % 128 == 0):
//       blk=(128, 1, 1), grid=(Kp/64), 8.1 KB SMEM -> 5+ CTAs/SM!
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void c_rms_split_fwd_mxfp8_gen_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    float4* __restrict__ out_f32_4,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ inv_rms,
    float eps,
    int n_nodes,
    int total_rows,
    int D) {
  __shared__ uint16_t smem_bf16[32 * 128]; // 8 KB
  __shared__ float s_inv[32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;
  const int vec_cols = D >> 2;
  const float inv_width = 1.0f / static_cast<float>(D);

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    // Pass 1: compute inv_rms for 32 rows
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      if (row < total_rows) {
        const bool is_node = (row < n_nodes);
        const float4* src = is_node
            ? (nodes4 + static_cast<int64_t>(row) * vec_cols)
            : (edges4 + static_cast<int64_t>(row - n_nodes) * vec_cols);
        float sq = 0.0f;
        for (int c = lane; c < vec_cols; c += 32) {
          const float4 x = src[c];
          sq += f4_dot_g(x, x);
        }
        sq = warp_allreduce_sum(sq);
        const float inv = rsqrt_exact_f32(sq * inv_width + eps);
        if (lane == 0) {
          inv_rms[row] = inv;
          s_inv[r_local] = inv;
        }
      }
    }
    __syncthreads();

    // Pass 2: 128-col chunks -> write out_f32 + emit MXFP8 (fp8, sf)
    #pragma unroll 1
    for (int c_chunk = 0; c_chunk < D; c_chunk += 128) {
      const int c4 = (c_chunk >> 2) + lane;
      const float4 g = weight4[c4];
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        uint2 ub = make_uint2(0u, 0u);
        if (row < total_rows) {
          const bool is_node = (row < n_nodes);
          const float4* src = is_node
              ? (nodes4 + static_cast<int64_t>(row) * vec_cols)
              : (edges4 + static_cast<int64_t>(row - n_nodes) * vec_cols);
          const float inv = s_inv[r_local];
          const float4 x = src[c4];
          const float4 y = make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w);
          out_f32_4[static_cast<int64_t>(row) * vec_cols + c4] = y;
          ub = pack_f4_to_bf16_u2(y);
        }
        st_smem_bf16_swz_128(smem_bf16, r_local, lane, ub);
      }
      __syncthreads();
      quant_emit_32x1_bf16_smem_128(smem_bf16, tid, c_chunk + tid, D, k64, k_half, out_fp8, out_sf);
      __syncthreads();
    }
  }
}

// -----------------------------------------------------------------------------
// G10b. Generalized B2 Split-RMSNorm Projection-Residual + Fused MXFP8 Quant (any D % 128 == 0):
//       blk=(128, 1, 1), persistent grid=(parts), dynamic SMEM = 4 * vec_cols * 16 B (s_dg).
//       Zero atomics, 100% deterministic, P0-4 exact at gamma == 0!
// -----------------------------------------------------------------------------
template <bool kQuantizeUBf16>
__device__ __forceinline__ void c_rms_split_b2_proj_mxfp8_gen_impl(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ dx_norm_bf16_4,
    const float* __restrict__ alpha_arr,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    uint2* __restrict__ u_xnorm_bf16_4,
    uint8_t* __restrict__ u_xnorm_fp8,
    uint8_t* __restrict__ u_xnorm_sf,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4,
    float eps,
    int n_nodes,
    int total_rows,
    int D,
    int k_tiles) {
  __shared__ uint16_t smem_bf16[32 * 128]; // 8 KB
  __shared__ float s_a[32];
  __shared__ float s_alpha[32];
  __shared__ float s_beta[32];
  __shared__ float s_c[32];
    float4* s_dg = smem_f4;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int vec_cols = D >> 2;
  const float inv_width = 1.0f / static_cast<float>(D);
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  const uint2 zu2 = make_uint2(0u, 0u);

  for (int c = lane; c < vec_cols; c += 32) {
    s_dg[wid * vec_cols + c] = z4;
  }

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      // Pass 1: row reductions (beta, mean_GU -> c)
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        if (row < total_rows) {
          const bool is_node = (row < n_nodes);
          const float4* u_ptr = is_node ? dir_nodes4 : dir_edges4;
          if (u_ptr != nullptr) {
            const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
            const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
            const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);
            const float4* u_row = u_ptr + sub_base;
            const float a = inv_rms[row];
            const float alpha = alpha_arr[row];

            float dot_yu = 0.0f;
            for (int c = lane; c < vec_cols; c += 32) {
              dot_yu += f4_dot_g(f4_scale_g(x_ptr[c], a), u_row[c]);
            }
            const float beta = warp_allreduce_sum(dot_yu) * inv_width;

            float dot_GU = 0.0f;
            for (int c = lane; c < vec_cols; c += 32) {
              const float4 y = f4_scale_g(x_ptr[c], a);
              const float4 u = u_row[c];
              float4 U = make_float4(u.x - beta * y.x, u.y - beta * y.y, u.z - beta * y.z, u.w - beta * y.w);
              if constexpr (kQuantizeUBf16) U = quant_f4_bf16_rn_g(U);
              const float4 dh = unpack_bf16_u2_g(ld_cs_u2_g(dx_norm_bf16_4 + g_base + c));
              const float4 w = weight4[c];
              const float4 G = make_float4(
                  __fmaf_rn(dh.x, w.x, -alpha * y.x), __fmaf_rn(dh.y, w.y, -alpha * y.y),
                  __fmaf_rn(dh.z, w.z, -alpha * y.z), __fmaf_rn(dh.w, w.w, -alpha * y.w));
              dot_GU += f4_dot_g(G, U);
            }
            const float mean_GU = warp_allreduce_sum(dot_GU) * inv_width;
            const float c_val = mean_GU + (eps * a * a) * alpha * beta;
            if (lane == 0) {
              s_a[r_local] = a;
              s_alpha[r_local] = alpha;
              s_beta[r_local] = beta;
              s_c[r_local] = c_val;
            }
          }
        }
      }
      __syncthreads();

      // Pass 2: 128-col chunks -> write u_xnorm_bf16, d_x_rms2, s_dg, and emit MXFP8
      #pragma unroll 1
      for (int c_chunk = 0; c_chunk < D; c_chunk += 128) {
        const int c4 = (c_chunk >> 2) + lane;
        const float4 w = weight4[c4];
        #pragma unroll 1
        for (int rr = 0; rr < 32; rr += 4) {
          const int r_local = rr + wid;
          const int row = k64 * 64 + k_half * 32 + r_local;
          uint2 ub = zu2;
          if (row < total_rows) {
            const bool is_node = (row < n_nodes);
            const int64_t g_base = static_cast<int64_t>(row) * vec_cols;
            const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * vec_cols;
            const float4* u_ptr = is_node ? dir_nodes4 : dir_edges4;
            float4* dx_dst = is_node ? (d_nodes4 + sub_base) : (d_edges4 + sub_base);
            if (u_ptr == nullptr) {
              u_xnorm_bf16_4[g_base + c4] = zu2;
              st_cs_f4(dx_dst + c4, z4);
            } else {
              const float a = s_a[r_local];
              const float alpha = s_alpha[r_local];
              const float beta = s_beta[r_local];
              const float c_val = s_c[r_local];
              const float4* x_ptr = is_node ? (nodes4 + sub_base) : (edges4 + sub_base);
              const float4 y = f4_scale_g(x_ptr[c4], a);
              const float4 u = u_ptr[sub_base + c4];
              float4 U = make_float4(u.x - beta * y.x, u.y - beta * y.y, u.z - beta * y.z, u.w - beta * y.w);
              if constexpr (kQuantizeUBf16) U = quant_f4_bf16_rn_g(U);
              ub = pack_f4_to_bf16_u2(make_float4(a * w.x * U.x, a * w.y * U.y, a * w.z * U.z, a * w.w * U.w));
              u_xnorm_bf16_4[g_base + c4] = ub;

              const float4 dh = unpack_bf16_u2_g(dx_norm_bf16_4[g_base + c4]);
              float4 dg = s_dg[wid * vec_cols + c4];
              dg.x = __fmaf_rn(dh.x, a * U.x, dg.x);
              dg.y = __fmaf_rn(dh.y, a * U.y, dg.y);
              dg.z = __fmaf_rn(dh.z, a * U.z, dg.z);
              dg.w = __fmaf_rn(dh.w, a * U.w, dg.w);
              s_dg[wid * vec_cols + c4] = dg;

              const float4 G = make_float4(
                  __fmaf_rn(dh.x, w.x, -alpha * y.x), __fmaf_rn(dh.y, w.y, -alpha * y.y),
                  __fmaf_rn(dh.z, w.z, -alpha * y.z), __fmaf_rn(dh.w, w.w, -alpha * y.w));
              const float a2 = a * a;
              const float sG = -a2 * beta;
              const float sU = -a2 * alpha;
              const float sy = -a2 * c_val;
              st_cs_f4(dx_dst + c4, make_float4(
                  __fmaf_rn(sG, G.x, __fmaf_rn(sU, U.x, sy * y.x)),
                  __fmaf_rn(sG, G.y, __fmaf_rn(sU, U.y, sy * y.y)),
                  __fmaf_rn(sG, G.z, __fmaf_rn(sU, U.z, sy * y.z)),
                  __fmaf_rn(sG, G.w, __fmaf_rn(sU, U.w, sy * y.w))));
            }
          }
          st_smem_bf16_swz_128(smem_bf16, r_local, lane, ub);
        }
        __syncthreads();
        quant_emit_32x1_bf16_smem_128(smem_bf16, tid, c_chunk + tid, D, k64, k_half, u_xnorm_fp8, u_xnorm_sf);
        __syncthreads();
      }
    }
  }

  __syncthreads();
  if (wid == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * vec_cols;
    for (int c = lane; c < vec_cols; c += 32) {
      dgamma_partials4[pbase + c] = f4_add(
          f4_add(s_dg[0 * vec_cols + c], s_dg[1 * vec_cols + c]),
          f4_add(s_dg[2 * vec_cols + c], s_dg[3 * vec_cols + c]));
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 3) void c_rms_split_b2_proj_mxfp8_gen_uF32_kernel(
    const float4* __restrict__ dir_nodes4, const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ dx_norm_bf16_4, const float* __restrict__ alpha_arr,
    const float4* __restrict__ nodes4, const float4* __restrict__ edges4,
    const float4* __restrict__ weight4, const float* __restrict__ inv_rms,
    uint2* __restrict__ u_xnorm_bf16_4, uint8_t* __restrict__ u_xnorm_fp8,
    uint8_t* __restrict__ u_xnorm_sf, float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4, float4* __restrict__ dgamma_partials4,
    float eps, int n_nodes, int total_rows, int D, int k_tiles) {
  c_rms_split_b2_proj_mxfp8_gen_impl<false>(
      dir_nodes4, dir_edges4, dx_norm_bf16_4, alpha_arr, nodes4, edges4, weight4, inv_rms,
      u_xnorm_bf16_4, u_xnorm_fp8, u_xnorm_sf, d_nodes4, d_edges4, dgamma_partials4,
      eps, n_nodes, total_rows, D, k_tiles);
}

extern "C" __global__ __launch_bounds__(128, 3) void c_rms_split_b2_proj_mxfp8_gen_uBF16_kernel(
    const float4* __restrict__ dir_nodes4, const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ dx_norm_bf16_4, const float* __restrict__ alpha_arr,
    const float4* __restrict__ nodes4, const float4* __restrict__ edges4,
    const float4* __restrict__ weight4, const float* __restrict__ inv_rms,
    uint2* __restrict__ u_xnorm_bf16_4, uint8_t* __restrict__ u_xnorm_fp8,
    uint8_t* __restrict__ u_xnorm_sf, float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4, float4* __restrict__ dgamma_partials4,
    float eps, int n_nodes, int total_rows, int D, int k_tiles) {
  c_rms_split_b2_proj_mxfp8_gen_impl<true>(
      dir_nodes4, dir_edges4, dx_norm_bf16_4, alpha_arr, nodes4, edges4, weight4, inv_rms,
      u_xnorm_bf16_4, u_xnorm_fp8, u_xnorm_sf, d_nodes4, d_edges4, dgamma_partials4,
      eps, n_nodes, total_rows, D, k_tiles);
}
