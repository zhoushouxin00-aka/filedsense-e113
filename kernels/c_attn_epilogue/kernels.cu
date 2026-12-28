// Pure CUDA C++17 device kernels for Stage-1 Attention RMSNorm + Cast/Colsum Fusion (sm_120).
// Eliminates c_rms_split under-occupancy regression (+0.97 ms), dead d_x_norm_bf16 writes (375 MB/step),
// and standalone c_cast_f32_to_bf16 + sum(dim=0) + split/add calls in attn_bf16c.py / attn_tf32c.py.

using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;

__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
  float4 v;
  asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_f4(float4* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_cs_u2(uint2* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_f4_to_bf16_u2(float4 v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float rsqrt_exact_f32(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return __fmul_rn(y, __fmaf_rn(__fmul_rn(-0.5f, x), __fmul_rn(y, y), 1.5f));
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// -----------------------------------------------------------------------------
// 1. Fwd RMSNorm+Join (width=256): exact rsqrt + streaming BF16 save
//    blk=(32, 4, 1), grid=((total_rows + 3) / 4)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 8) void c_rms_join_fwd_f32_and_bf16_opt_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4,
    float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float eps) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;

  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];
  const float4* src = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * 64)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
  const float4 x0 = src[lane];
  const float4 x1 = src[lane + 32];

  float sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w
           + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
  sq = warp_allreduce_sum(sq);

  const float inv = rsqrt_exact_f32(sq * (1.0f / 256.0f) + eps);
  if (lane == 0) inv_rms[row] = inv;

  const float4 y0 = make_float4(x0.x * inv * w0.x, x0.y * inv * w0.y, x0.z * inv * w0.z, x0.w * inv * w0.w);
  const float4 y1 = make_float4(x1.x * inv * w1.x, x1.y * inv * w1.y, x1.z * inv * w1.z, x1.w * inv * w1.w);

  const int64_t dst_base = static_cast<int64_t>(row) * 64;
  out_f32_4[dst_base + lane] = y0;
  out_f32_4[dst_base + lane + 32] = y1;
  st_cs_u2(out_bf16_4 + dst_base + lane, pack_f4_to_bf16_u2(y0));
  st_cs_u2(out_bf16_4 + dst_base + lane + 32, pack_f4_to_bf16_u2(y1));
}

// -----------------------------------------------------------------------------
// 2. B1 RMSNorm+Split (width=256): 1 warp/row (ZERO __syncthreads()!), full grid,
//    fuses d_nodes_256_bf16 write AND skips dead d_x_norm_bf16 write when save_dxnorm_bf16==0!
//    blk=(32, 4, 1), grid=((total_rows + 3) / 4)
// -----------------------------------------------------------------------------
template <bool kSaveGradBf16>
__device__ __forceinline__ void rms_split_b1_impl(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    uint2* __restrict__ grad_bf16_4) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;

  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];
  const int64_t g_base = static_cast<int64_t>(row) * 64;

  const float4 dy0 = grad4[g_base + lane];
  const float4 dy1 = grad4[g_base + lane + 32];
  if constexpr (kSaveGradBf16) {
    st_cs_u2(grad_bf16_4 + g_base + lane, pack_f4_to_bf16_u2(dy0));
    st_cs_u2(grad_bf16_4 + g_base + lane + 32, pack_f4_to_bf16_u2(dy1));
  }

  const float4* x_ptr = (row < n_nodes)
      ? (nodes4 + static_cast<int64_t>(row) * 64)
      : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
  const float4 x0 = x_ptr[lane];
  const float4 x1 = x_ptr[lane + 32];
  const float inv = inv_rms[row];

  const float4 s0 = make_float4(dy0.x * w0.x, dy0.y * w0.y, dy0.z * w0.z, dy0.w * w0.w);
  const float4 s1 = make_float4(dy1.x * w1.x, dy1.y * w1.y, dy1.z * w1.z, dy1.w * w1.w);
  float dot = s0.x * x0.x + s0.y * x0.y + s0.z * x0.z + s0.w * x0.w
            + s1.x * x1.x + s1.y * x1.y + s1.z * x1.z + s1.w * x1.w;
  dot = warp_allreduce_sum(dot);

  const float c2 = (inv * inv * inv) * (dot * (1.0f / 256.0f));
  float4 out0 = make_float4(inv * s0.x - c2 * x0.x, inv * s0.y - c2 * x0.y,
                            inv * s0.z - c2 * x0.z, inv * s0.w - c2 * x0.w);
  float4 out1 = make_float4(inv * s1.x - c2 * x1.x, inv * s1.y - c2 * x1.y,
                            inv * s1.z - c2 * x1.z, inv * s1.w - c2 * x1.w);

  if (row < n_nodes) {
    const int64_t n_base = static_cast<int64_t>(row) * 64;
    d_nodes4[n_base + lane] = out0;
    d_nodes4[n_base + lane + 32] = out1;
    st_cs_u2(d_nodes_bf16_4 + n_base + lane, pack_f4_to_bf16_u2(out0));
    st_cs_u2(d_nodes_bf16_4 + n_base + lane + 32, pack_f4_to_bf16_u2(out1));
  } else {
    const int64_t e_base = static_cast<int64_t>(row - n_nodes) * 64;
    if (edges_skip4 != nullptr) {
      out0 = f4_add(out0, ld_cs_f4(edges_skip4 + e_base + lane));
      out1 = f4_add(out1, ld_cs_f4(edges_skip4 + e_base + lane + 32));
    }
    d_edges4[e_base + lane] = out0;
    d_edges4[e_base + lane + 32] = out1;
  }
}

extern "C" __global__ __launch_bounds__(128, 8) void c_rms_split_b1_f32_dual_nodes_opt_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4) {
  rms_split_b1_impl<false>(
      grad4, nodes4, edges4, weight4, inv_rms, edges_skip4,
      n_nodes, total_rows, d_nodes4, d_nodes_bf16_4, d_edges4, nullptr);
}

extern "C" __global__ __launch_bounds__(128, 8) void c_rms_split_b1_f32_save_all_opt_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ edges_skip4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    uint2* __restrict__ grad_bf16_4) {
  rms_split_b1_impl<true>(
      grad4, nodes4, edges4, weight4, inv_rms, edges_skip4,
      n_nodes, total_rows, d_nodes4, d_nodes_bf16_4, d_edges4, grad_bf16_4);
}

// -----------------------------------------------------------------------------
// 3. B2 FwdNode RMSNorm+Split+dgamma+d_nodes_bf16+db_con (width=256):
//    1 warp/row, blk=(32, 4, 1), 880 CTAs, contiguous row chunks, ZERO __syncthreads() in loop!
//    Eliminates 30x c_cast_f32_to_bf16(d_nodes_256_fwd) + 30x d_nodes_256_fwd.sum(0) + under-occupancy!
// -----------------------------------------------------------------------------
template <bool kEdgesBetaOne>
__device__ __forceinline__ void c_rms_split_b1_with_dgamma_dual_opt_impl(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4,
    float4* __restrict__ dbcon_partials4) {
  __shared__ float4 s_dg[4][64];
  __shared__ float4 s_db[4][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t g_base = static_cast<int64_t>(row) * 64;
    const float4 dy0 = ld_cs_f4(grad4 + g_base + lane);
    const float4 dy1 = ld_cs_f4(grad4 + g_base + lane + 32);
    const float4* x_ptr = (row < n_nodes)
        ? (nodes4 + static_cast<int64_t>(row) * 64)
        : (edges4 + static_cast<int64_t>(row - n_nodes) * 64);
    const float4 x0 = ld_cs_f4(x_ptr + lane);
    const float4 x1 = ld_cs_f4(x_ptr + lane + 32);
    const float inv = inv_rms[row];

    const float4 s0 = make_float4(dy0.x * w0.x, dy0.y * w0.y, dy0.z * w0.z, dy0.w * w0.w);
    const float4 s1 = make_float4(dy1.x * w1.x, dy1.y * w1.y, dy1.z * w1.z, dy1.w * w1.w);
    float dot = s0.x * x0.x + s0.y * x0.y + s0.z * x0.z + s0.w * x0.w
              + s1.x * x1.x + s1.y * x1.y + s1.z * x1.z + s1.w * x1.w;
    dot = warp_allreduce_sum(dot);

    dg0.x += dy0.x * x0.x * inv; dg0.y += dy0.y * x0.y * inv;
    dg0.z += dy0.z * x0.z * inv; dg0.w += dy0.w * x0.w * inv;
    dg1.x += dy1.x * x1.x * inv; dg1.y += dy1.y * x1.y * inv;
    dg1.z += dy1.z * x1.z * inv; dg1.w += dy1.w * x1.w * inv;

    const float c2 = (inv * inv * inv) * (dot * (1.0f / 256.0f));
    float4 out0 = make_float4(inv * s0.x - c2 * x0.x, inv * s0.y - c2 * x0.y,
                              inv * s0.z - c2 * x0.z, inv * s0.w - c2 * x0.w);
    float4 out1 = make_float4(inv * s1.x - c2 * x1.x, inv * s1.y - c2 * x1.y,
                              inv * s1.z - c2 * x1.z, inv * s1.w - c2 * x1.w);

    if (row < n_nodes) {
      const int64_t n_base = static_cast<int64_t>(row) * 64;
      if (nodes_add4 != nullptr) {
        out0 = f4_add(out0, ld_cs_f4(nodes_add4 + n_base + lane));
        out1 = f4_add(out1, ld_cs_f4(nodes_add4 + n_base + lane + 32));
      }
      d_nodes4[n_base + lane] = out0;
      d_nodes4[n_base + lane + 32] = out1;
      d_nodes_bf16_4[n_base + lane] = pack_f4_to_bf16_u2(out0);
      d_nodes_bf16_4[n_base + lane + 32] = pack_f4_to_bf16_u2(out1);
      db0 = f4_add(db0, out0);
      db1 = f4_add(db1, out1);
    } else {
      const int64_t e_base = static_cast<int64_t>(row - n_nodes) * 64;
      if (edges_add4 != nullptr) {
        out0 = f4_add(out0, ld_cs_f4(edges_add4 + e_base + lane));
        out1 = f4_add(out1, ld_cs_f4(edges_add4 + e_base + lane + 32));
      }
      if constexpr (kEdgesBetaOne) {
        out0 = f4_add(out0, ld_cs_f4(d_edges4 + e_base + lane));
        out1 = f4_add(out1, ld_cs_f4(d_edges4 + e_base + lane + 32));
      }
      d_edges4[e_base + lane] = out0;
      d_edges4[e_base + lane + 32] = out1;
    }
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  s_db[wy][lane] = db0;
  s_db[wy][32 + lane] = db1;
  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 64;
    dgamma_partials4[pbase + lane] = f4_add(f4_add(s_dg[0][lane], s_dg[1][lane]), f4_add(s_dg[2][lane], s_dg[3][lane]));
    dgamma_partials4[pbase + 32 + lane] = f4_add(f4_add(s_dg[0][32 + lane], s_dg[1][32 + lane]), f4_add(s_dg[2][32 + lane], s_dg[3][32 + lane]));
    dbcon_partials4[pbase + lane] = f4_add(f4_add(s_db[0][lane], s_db[1][lane]), f4_add(s_db[2][lane], s_db[3][lane]));
    dbcon_partials4[pbase + 32 + lane] = f4_add(f4_add(s_db[0][32 + lane], s_db[1][32 + lane]), f4_add(s_db[2][32 + lane], s_db[3][32 + lane]));
  }
}

extern "C" __global__ __launch_bounds__(128, 6) void c_rms_split_b1_with_dgamma_dual_opt_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4,
    float4* __restrict__ dbcon_partials4) {
  c_rms_split_b1_with_dgamma_dual_opt_impl<false>(
      grad4, nodes4, edges4, weight4, inv_rms, nodes_add4, edges_add4,
      n_nodes, total_rows, d_nodes4, d_nodes_bf16_4, d_edges4, dgamma_partials4, dbcon_partials4);
}

extern "C" __global__ __launch_bounds__(128, 6) void c_rms_split_b1_with_dgamma_dual_opt_eprior_kernel(
    const float4* __restrict__ grad4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ nodes_add4,
    const float4* __restrict__ edges_add4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ d_nodes4,
    uint2* __restrict__ d_nodes_bf16_4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4,
    float4* __restrict__ dbcon_partials4) {
  c_rms_split_b1_with_dgamma_dual_opt_impl<true>(
      grad4, nodes4, edges4, weight4, inv_rms, nodes_add4, edges_add4,
      n_nodes, total_rows, d_nodes4, d_nodes_bf16_4, d_edges4, dgamma_partials4, dbcon_partials4);
}

// -----------------------------------------------------------------------------
// 4. B2 RMSNorm+Split Second-Order Backward with Dual FP32+BF16 u_x_norm output:
//    Replaces c_ops.c_rms_split_b2 + c_cast_f32_to_bf16(u_x_norm_f32) (30x T x 256 cast!).
//    1 warp/row, blk=(32, 4, 1), 880 CTAs, st_cs on deferred d_nodes/d_edges.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 6) void c_rms_split_b2_f32_dual_opt_kernel(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const float4* __restrict__ dx_norm4,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float4* __restrict__ u_xnorm_f32_4,
    uint2* __restrict__ u_xnorm_bf16_4,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4) {
  __shared__ float4 s_dg[4][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];
  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t g_base = static_cast<int64_t>(row) * 64;
    const float4 dh0 = ld_cs_f4(dx_norm4 + g_base + lane);
    const float4 dh1 = ld_cs_f4(dx_norm4 + g_base + lane + 32);

    float4 x0, x1, u0, u1;
    if (row < n_nodes) {
      const int64_t n_base = static_cast<int64_t>(row) * 64;
      x0 = nodes4[n_base + lane];
      x1 = nodes4[n_base + lane + 32];
      u0 = dir_nodes4 ? dir_nodes4[n_base + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      u1 = dir_nodes4 ? dir_nodes4[n_base + lane + 32] : make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
      const int64_t e_base = static_cast<int64_t>(row - n_nodes) * 64;
      x0 = edges4[e_base + lane];
      x1 = edges4[e_base + lane + 32];
      u0 = dir_edges4 ? dir_edges4[e_base + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      u1 = dir_edges4 ? dir_edges4[e_base + lane + 32] : make_float4(0.f, 0.f, 0.f, 0.f);
    }

    const float4 s0 = make_float4(dh0.x * w0.x, dh0.y * w0.y, dh0.z * w0.z, dh0.w * w0.w);
    const float4 s1 = make_float4(dh1.x * w1.x, dh1.y * w1.y, dh1.z * w1.z, dh1.w * w1.w);

    float dot_ux = u0.x * x0.x + u0.y * x0.y + u0.z * x0.z + u0.w * x0.w
                 + u1.x * x1.x + u1.y * x1.y + u1.z * x1.z + u1.w * x1.w;
    float dot_us = u0.x * s0.x + u0.y * s0.y + u0.z * s0.z + u0.w * s0.w
                 + u1.x * s1.x + u1.y * s1.y + u1.z * s1.z + u1.w * s1.w;
    float dot_xs = x0.x * s0.x + x0.y * s0.y + x0.z * s0.z + x0.w * s0.w
                 + x1.x * s1.x + x1.y * s1.y + x1.z * s1.z + x1.w * s1.w;

    const float A = warp_allreduce_sum(dot_ux) * (1.0f / 256.0f);
    const float C = warp_allreduce_sum(dot_us);
    const float B = warp_allreduce_sum(dot_xs) * (1.0f / 256.0f);

    const float r = inv_rms[row];
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r5 = r3 * r2;
    const float r3_A = r3 * A;
    const float x_coeff = 3.0f * r5 * A * B - r3 * C * (1.0f / 256.0f);

    const float4 sb0 = make_float4(
        r * u0.x - r3_A * x0.x, r * u0.y - r3_A * x0.y,
        r * u0.z - r3_A * x0.z, r * u0.w - r3_A * x0.w);
    const float4 sb1 = make_float4(
        r * u1.x - r3_A * x1.x, r * u1.y - r3_A * x1.y,
        r * u1.z - r3_A * x1.z, r * u1.w - r3_A * x1.w);

    const float4 uxn0 = make_float4(sb0.x * w0.x, sb0.y * w0.y, sb0.z * w0.z, sb0.w * w0.w);
    const float4 uxn1 = make_float4(sb1.x * w1.x, sb1.y * w1.y, sb1.z * w1.z, sb1.w * w1.w);

    u_xnorm_f32_4[g_base + lane] = uxn0;
    u_xnorm_f32_4[g_base + lane + 32] = uxn1;
    u_xnorm_bf16_4[g_base + lane] = pack_f4_to_bf16_u2(uxn0);
    u_xnorm_bf16_4[g_base + lane + 32] = pack_f4_to_bf16_u2(uxn1);

    dg0.x += dh0.x * sb0.x; dg0.y += dh0.y * sb0.y; dg0.z += dh0.z * sb0.z; dg0.w += dh0.w * sb0.w;
    dg1.x += dh1.x * sb1.x; dg1.y += dh1.y * sb1.y; dg1.z += dh1.z * sb1.z; dg1.w += dh1.w * sb1.w;

    const float4 gx0 = make_float4(
        -r3 * (B * u0.x + A * s0.x) + x_coeff * x0.x,
        -r3 * (B * u0.y + A * s0.y) + x_coeff * x0.y,
        -r3 * (B * u0.z + A * s0.z) + x_coeff * x0.z,
        -r3 * (B * u0.w + A * s0.w) + x_coeff * x0.w);
    const float4 gx1 = make_float4(
        -r3 * (B * u1.x + A * s1.x) + x_coeff * x1.x,
        -r3 * (B * u1.y + A * s1.y) + x_coeff * x1.y,
        -r3 * (B * u1.z + A * s1.z) + x_coeff * x1.z,
        -r3 * (B * u1.w + A * s1.w) + x_coeff * x1.w);

    if (row < n_nodes) {
      const int64_t n_base = static_cast<int64_t>(row) * 64;
      st_cs_f4(d_nodes4 + n_base + lane, gx0);
      st_cs_f4(d_nodes4 + n_base + lane + 32, gx1);
    } else {
      const int64_t e_base = static_cast<int64_t>(row - n_nodes) * 64;
      st_cs_f4(d_edges4 + e_base + lane, gx0);
      st_cs_f4(d_edges4 + e_base + lane + 32, gx1);
    }
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 64;
    dgamma_partials4[pbase + lane] = f4_add(f4_add(s_dg[0][lane], s_dg[1][lane]), f4_add(s_dg[2][lane], s_dg[3][lane]));
    dgamma_partials4[pbase + 32 + lane] = f4_add(f4_add(s_dg[0][32 + lane], s_dg[1][32 + lane]), f4_add(s_dg[2][32 + lane], s_dg[3][32 + lane]));
  }
}

// -----------------------------------------------------------------------------
// 5. Fused Join + Dual FP32/BF16 + ColSum (width=256):
//    Replaces c_join_rows_w256_f32_and_bf16 + d_raw_out_fwd_f32.sum(dim=0)!
//    blk=(64, 4, 1), 660 CTAs
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void c_join_rows_w256_f32_bf16_colsum_opt_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ out_f32_4,
    uint2* __restrict__ out_bf16_4,
    float4* __restrict__ colsum_partials4) {
  __shared__ float4 s_sum[4][64];
  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + ty; row < r_end; row += 4) {
    float4 v;
    if (row < n_nodes) {
      v = nodes4 ? ld_cs_f4(nodes4 + static_cast<int64_t>(row) * 64 + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
      v = edges4 ? ld_cs_f4(edges4 + static_cast<int64_t>(row - n_nodes) * 64 + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int64_t dst = static_cast<int64_t>(row) * 64 + col4;
    out_f32_4[dst] = v;
    st_cs_u2(out_bf16_4 + dst, pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }

  s_sum[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    colsum_partials4[static_cast<int64_t>(blockIdx.x) * 64 + col4] =
        f4_add(f4_add(s_sum[0][col4], s_sum[1][col4]), f4_add(s_sum[2][col4], s_sum[3][col4]));
  }
}

// -----------------------------------------------------------------------------
// 6. Width-General Fused Cast FP32->BF16 + Exact FP32 ColSum (width in {256, 768, 1024}):
//    Replaces c_cast_f32_to_bf16(x) + x.sum(dim=0) in ONE pass!
//    blk=(64, 4, 1) -> each thread loops over width_vec4 in strides of 64 (1, 3, or 4 iterations).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void c_cast_colsum_f32_bf16_opt_kernel(
    const float4* __restrict__ in_f32_4,
    uint2* __restrict__ out_bf16_4,
    float4* __restrict__ partials4,
    int rows,
    int vec_cols) {
  // Supports up to width=1024 (vec_cols <= 256) with 16 KB max smem -> actually use register tiling
  // per 64-col chunk so smem is only 4*64*16 = 4 KB!
  __shared__ float4 s_sum[4][64];
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int c_base = 0; c_base < vec_cols; c_base += 64) {
    const int col4 = c_base + tx;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (col4 < vec_cols) {
      for (int row = r_start + ty; row < r_end; row += 4) {
        const int64_t idx = static_cast<int64_t>(row) * vec_cols + col4;
        const float4 v = ld_cs_f4(in_f32_4 + idx);
        out_bf16_4[idx] = pack_f4_to_bf16_u2(v);
        acc = f4_add(acc, v);
      }
    }
    s_sum[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col4 < vec_cols) {
      partials4[static_cast<int64_t>(blockIdx.x) * vec_cols + col4] =
          f4_add(f4_add(s_sum[0][tx], s_sum[1][tx]), f4_add(s_sum[2][tx], s_sum[3][tx]));
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// 7. Fused Split u_raw_out [T, 256] -> (u_nd_f32 [N, 256], u_nd_bf16 [N, 256], d_de [E, 256] = u_de + u_edges):
//    Replaces narrow().contiguous() DtoD copy + c_cast_f32_to_bf16(u_nd) + (u_de + u_edges) in 1 kernel!
//    blk=(256, 1, 1), 64 threads/row -> 4 rows/CTA.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void c_split_raw_out_b2_w256_opt_kernel(
    const float4* __restrict__ u_raw_out4,
    const float4* __restrict__ u_edges4,
    int n_nodes,
    int total_rows,
    float4* __restrict__ u_nd_f32_4,
    uint2* __restrict__ u_nd_bf16_4,
    float4* __restrict__ d_de4) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 4 + (tid >> 6);
  if (row >= total_rows) return;
  const int col4 = tid & 63;

  const float4 v = ld_cs_f4(u_raw_out4 + static_cast<int64_t>(row) * 64 + col4);
  if (row < n_nodes) {
    const int64_t n_off = static_cast<int64_t>(row) * 64 + col4;
    u_nd_f32_4[n_off] = v;
    u_nd_bf16_4[n_off] = pack_f4_to_bf16_u2(v);
  } else if (d_de4 != nullptr) {
    const int64_t e_off = static_cast<int64_t>(row - n_nodes) * 64 + col4;
    float4 out = v;
    if (u_edges4 != nullptr) {
      out = f4_add(out, ld_cs_f4(u_edges4 + e_off));
    }
    d_de4[e_off] = out;
  }
}

// -----------------------------------------------------------------------------
// 8. Coalesced multi-CTA partials reduction (blk=(8, 32, 1), 8/24/32 CTAs)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 6) void reduce_partials_f32_opt_kernel(
    const float4* __restrict__ partials,
    float4* __restrict__ out,
    int parts,
    int vec_cols) {
  __shared__ float4 s_warp[8][8];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col4 = blockIdx.x * 8 + tx;
  const int wid = ty >> 2;
  const int sub = ty & 3;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < vec_cols) {
    for (int r = ty; r < parts; r += 32) {
      acc = f4_add(acc, partials[static_cast<int64_t>(r) * vec_cols + col4]);
    }
  }
  acc.x += __shfl_down_sync(0xffffffffu, acc.x, 16);
  acc.y += __shfl_down_sync(0xffffffffu, acc.y, 16);
  acc.z += __shfl_down_sync(0xffffffffu, acc.z, 16);
  acc.w += __shfl_down_sync(0xffffffffu, acc.w, 16);
  acc.x += __shfl_down_sync(0xffffffffu, acc.x, 8);
  acc.y += __shfl_down_sync(0xffffffffu, acc.y, 8);
  acc.z += __shfl_down_sync(0xffffffffu, acc.z, 8);
  acc.w += __shfl_down_sync(0xffffffffu, acc.w, 8);

  if (sub == 0) s_warp[wid][tx] = acc;
  __syncthreads();
  if (ty == 0 && col4 < vec_cols) {
    float4 s = s_warp[0][tx];
    #pragma unroll
    for (int w = 1; w < 8; ++w) s = f4_add(s, s_warp[w][tx]);
    out[col4] = s;
  }
}

#include "kernels_gen.cuh"
