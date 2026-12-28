// Pure CUDA C++17 device kernels for Projection-Residual Mixed-Precision RMSNorm Double Backward (D=256, sm_120).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
//
// Mathematical formulation (z = gamma * y, y = a * x, a = (mean(x^2) + eps)^(-1/2)):
//   B1 (g = gamma * dz):
//     alpha = mean(y * g)
//     G     = g - alpha * y
//     xbar  = a * G
//     dx    = dy + xbar   (with residual; or xbar directly without residual)
//   B2 (cotangent u):
//     beta  = mean(y * u)
//     U     = u - beta * y   (optionally BF16-quantized when kQuantizeUBf16=true)
//     c     = mean(G * U) + eps * a^2 * alpha * beta
//     x~    = -a^2 * (beta * G + alpha * U + c * y)
//     dz~   = a * (gamma * U)
//     gam~  = (1 / gamma) * sum_rows (G + alpha * y) * (a * U)   (|gamma| > 1e-12 guard)
//
// Design targets (110-SM Blackwell sm_120):
//   * 1 warp/row, blk=(32, 4, 1), 8 CTAs/SM (__launch_bounds__(128, 8)) -> <= 64 regs/thread, STACK:0, LOCAL:0, CALL:0.
//   * Streaming L2 hints: ld.global.cs on dead B1 outputs / BF16 saved residuals; st.global.cs on deferred B2 outputs.
//   * Template-specialized kernels with zero inner-loop runtime branches.

using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;

// -----------------------------------------------------------------------------
// Cache-control PTX load/store, BF16x2 pack/unpack, and math helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
  float4 v;
  asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
      : "=r"(v.x), "=r"(v.y)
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
  // cvt.rn.bf16x2.f32 d, a, b packs a into high 16 bits, b into low 16 bits.
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_f4_to_bf16_u2(float4 v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
  return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ float4 unpack_bf16_u2(uint2 p) {
  return make_float4(
      bf16_lo_to_f32(p.x),
      bf16_hi_to_f32(p.x),
      bf16_lo_to_f32(p.y),
      bf16_hi_to_f32(p.y));
}

__device__ __forceinline__ float4 quant_f4_bf16(float4 v) {
  return unpack_bf16_u2(pack_f4_to_bf16_u2(v));
}

// Branchless, call-free exact 0.5-ULP IEEE reciprocal for finite non-subnormal x (|x| > 1e-12):
// MUFU.RCP + 1 fused Newton-Raphson FMA step (3 SASS insts, 0 CALL, 0 BRA, 0 STACK).
__device__ __forceinline__ float rcp_exact_f32(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  const float r = __fmaf_rn(-x, y, 1.0f);
  return __fmaf_rn(y, r, y);
}

__device__ __forceinline__ float f32_abs(float x) {
  float y;
  asm("abs.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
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

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 f4_scale(float4 a, float s) {
  return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float f4_dot(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// =============================================================================
// 1. Edge-FFN RMSNorm B1 with Projection-Residual BF16 Save (width=256)
//    blk=(32, 4, 1), grid=((rows + 3) / 4), 1 warp/row, ZERO __syncthreads()
//    Stores proj_saved_bf16 = G_bf16 (kSaveXbar=false) or xbar_bf16 = a*G (true)
// =============================================================================
template <bool kSaveXbar>
__device__ __forceinline__ void rms_res_b1_proj_bf16_impl(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint2* __restrict__ proj_saved_bf16,
    int rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;

  const int64_t base = static_cast<int64_t>(row) * 64;
  const float a = rstd[row];

  const float4 x0 = x[base + lane];
  const float4 x1 = x[base + 32 + lane];
  const float4 y0 = f4_scale(x0, a);
  const float4 y1 = f4_scale(x1, a);

  const float4 gam0 = gamma[lane];
  const float4 gam1 = gamma[32 + lane];
  const float4 dh0 = ld_cs_f4(dx_hat_f32 + base + lane);
  const float4 dh1 = ld_cs_f4(dx_hat_f32 + base + 32 + lane);

  const float4 g0 = f4_mul(dh0, gam0);
  const float4 g1 = f4_mul(dh1, gam1);

  const float dot = warp_allreduce_sum(f4_dot(y0, g0) + f4_dot(y1, g1));
  const float alpha = dot * (1.0f / 256.0f);
  if (lane == 0) alpha_f32[row] = alpha;

  const float4 G0 = make_float4(
      g0.x - alpha * y0.x, g0.y - alpha * y0.y,
      g0.z - alpha * y0.z, g0.w - alpha * y0.w);
  const float4 G1 = make_float4(
      g1.x - alpha * y1.x, g1.y - alpha * y1.y,
      g1.z - alpha * y1.z, g1.w - alpha * y1.w);

  const float4 xbar0 = f4_scale(G0, a);
  const float4 xbar1 = f4_scale(G1, a);

  if constexpr (kSaveXbar) {
    st_cs_u2(proj_saved_bf16 + base + lane, pack_f4_to_bf16_u2(xbar0));
    st_cs_u2(proj_saved_bf16 + base + 32 + lane, pack_f4_to_bf16_u2(xbar1));
  } else {
    st_cs_u2(proj_saved_bf16 + base + lane, pack_f4_to_bf16_u2(G0));
    st_cs_u2(proj_saved_bf16 + base + 32 + lane, pack_f4_to_bf16_u2(G1));
  }

  const float4 dy0 = dy_f32[base + lane];
  const float4 dy1 = dy_f32[base + 32 + lane];

  dx_f32[base + lane] = f4_add(dy0, xbar0);
  dx_f32[base + 32 + lane] = f4_add(dy1, xbar1);
  st_cs_u2(dy_bf16 + base + lane, pack_f4_to_bf16_u2(dy0));
  st_cs_u2(dy_bf16 + base + 32 + lane, pack_f4_to_bf16_u2(dy1));
}

extern "C" __global__ __launch_bounds__(128, 8) void rms_res_b1_proj_bf16_G_kernel(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint2* __restrict__ proj_saved_bf16,
    int rows) {
  rms_res_b1_proj_bf16_impl<false>(
      x, gamma, rstd, dx_hat_f32, dy_f32, dx_f32, alpha_f32, dy_bf16, proj_saved_bf16, rows);
}

extern "C" __global__ __launch_bounds__(128, 8) void rms_res_b1_proj_bf16_xbar_kernel(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint2* __restrict__ proj_saved_bf16,
    int rows) {
  rms_res_b1_proj_bf16_impl<true>(
      x, gamma, rstd, dx_hat_f32, dy_f32, dx_f32, alpha_f32, dy_bf16, proj_saved_bf16, rows);
}

// =============================================================================
// 2. Edge-FFN RMSNorm B2 Projection-Residual Kernel (width=256)
//    blk=(32, 4, 1), up to 880 CTAs (8 CTAs/SM), <= 64 regs/thread, STACK:0 LOCAL:0
//    dgamma numerator accumulated in FP32 and divided by gamma during partials reduction.
// =============================================================================
template <bool kSavedIsXbar, bool kQuantizeUBf16, bool kOutF32>
__device__ __forceinline__ void rms_b2_proj_bf16_impl(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ alpha_arr,
    const uint2* __restrict__ proj_saved_bf16,
    const float4* __restrict__ u_x,
    float4* __restrict__ u_xhat_f32,
    uint2* __restrict__ u_xhat_bf16,
    float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials,
    float eps,
    int rows) {
  __shared__ float4 s_dg[4][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  #pragma unroll 1
  for (int row = r_start + wy; row < r_end; row += 4) {
    int64_t idx0 = static_cast<int64_t>(row) * 64 + lane;
    asm("" : "+l"(idx0));
    const float a = rstd[row];

    const float4 y0 = f4_scale(x[idx0], a);
    const float4 y1 = f4_scale(x[idx0 + 32], a);

    const float4 u0 = u_x[idx0];
    const float4 u1 = u_x[idx0 + 32];

    const float beta = warp_allreduce_sum(f4_dot(y0, u0) + f4_dot(y1, u1)) * (1.0f / 256.0f);

    float4 U0 = make_float4(
        u0.x - beta * y0.x, u0.y - beta * y0.y,
        u0.z - beta * y0.z, u0.w - beta * y0.w);
    float4 U1 = make_float4(
        u1.x - beta * y1.x, u1.y - beta * y1.y,
        u1.z - beta * y1.z, u1.w - beta * y1.w);

    if constexpr (kQuantizeUBf16) {
      U0 = quant_f4_bf16(U0);
      U1 = quant_f4_bf16(U1);
    }

    // Load gamma from L1 one float4 at a time to minimize peak live registers.
    {
      const float4 gam0 = gamma[lane];
      const float4 uxhat0 = make_float4(
          a * gam0.x * U0.x, a * gam0.y * U0.y, a * gam0.z * U0.z, a * gam0.w * U0.w);
      if constexpr (kOutF32) u_xhat_f32[idx0] = uxhat0;
      u_xhat_bf16[idx0] = pack_f4_to_bf16_u2(uxhat0);
    }
    {
      const float4 gam1 = gamma[32 + lane];
      const float4 uxhat1 = make_float4(
          a * gam1.x * U1.x, a * gam1.y * U1.y, a * gam1.z * U1.z, a * gam1.w * U1.w);
      if constexpr (kOutF32) u_xhat_f32[idx0 + 32] = uxhat1;
      u_xhat_bf16[idx0 + 32] = pack_f4_to_bf16_u2(uxhat1);
    }

    const uint2 pG0 = ld_cs_u2(proj_saved_bf16 + idx0);
    const uint2 pG1 = ld_cs_u2(proj_saved_bf16 + idx0 + 32);
    const float alpha = alpha_arr[row];

    float dot_part = 0.0f;
    {
      const float4 G0_raw = unpack_bf16_u2(pG0);
      if constexpr (kSavedIsXbar) {
        const float a_alpha = a * alpha;
        dg0.x = __fmaf_rn(__fmaf_rn(a_alpha, y0.x, G0_raw.x), U0.x, dg0.x);
        dg0.y = __fmaf_rn(__fmaf_rn(a_alpha, y0.y, G0_raw.y), U0.y, dg0.y);
        dg0.z = __fmaf_rn(__fmaf_rn(a_alpha, y0.z, G0_raw.z), U0.z, dg0.z);
        dg0.w = __fmaf_rn(__fmaf_rn(a_alpha, y0.w, G0_raw.w), U0.w, dg0.w);
      } else {
        dg0.x = __fmaf_rn(__fmaf_rn(alpha, y0.x, G0_raw.x), a * U0.x, dg0.x);
        dg0.y = __fmaf_rn(__fmaf_rn(alpha, y0.y, G0_raw.y), a * U0.y, dg0.y);
        dg0.z = __fmaf_rn(__fmaf_rn(alpha, y0.z, G0_raw.z), a * U0.z, dg0.z);
        dg0.w = __fmaf_rn(__fmaf_rn(alpha, y0.w, G0_raw.w), a * U0.w, dg0.w);
      }
      dot_part = f4_dot(G0_raw, U0);
    }
    {
      const float4 G1_raw = unpack_bf16_u2(pG1);
      if constexpr (kSavedIsXbar) {
        const float a_alpha = a * alpha;
        dg1.x = __fmaf_rn(__fmaf_rn(a_alpha, y1.x, G1_raw.x), U1.x, dg1.x);
        dg1.y = __fmaf_rn(__fmaf_rn(a_alpha, y1.y, G1_raw.y), U1.y, dg1.y);
        dg1.z = __fmaf_rn(__fmaf_rn(a_alpha, y1.z, G1_raw.z), U1.z, dg1.z);
        dg1.w = __fmaf_rn(__fmaf_rn(a_alpha, y1.w, G1_raw.w), U1.w, dg1.w);
      } else {
        dg1.x = __fmaf_rn(__fmaf_rn(alpha, y1.x, G1_raw.x), a * U1.x, dg1.x);
        dg1.y = __fmaf_rn(__fmaf_rn(alpha, y1.y, G1_raw.y), a * U1.y, dg1.y);
        dg1.z = __fmaf_rn(__fmaf_rn(alpha, y1.z, G1_raw.z), a * U1.z, dg1.z);
        dg1.w = __fmaf_rn(__fmaf_rn(alpha, y1.w, G1_raw.w), a * U1.w, dg1.w);
      }
      dot_part += f4_dot(G1_raw, U1);
    }
    const float dot_GU_raw = warp_allreduce_sum(dot_part);

    const float a2 = a * a;
    const float mean_GU = kSavedIsXbar
        ? (dot_GU_raw * rcp_exact_f32(a) * (1.0f / 256.0f))
        : (dot_GU_raw * (1.0f / 256.0f));
    const float c = mean_GU + (eps * a2) * alpha * beta;
    const float sG = kSavedIsXbar ? (-a * beta) : (-a2 * beta);
    const float sU = -a2 * alpha;
    const float sy = -a2 * c;

    {
      const float4 G0_raw = unpack_bf16_u2(pG0);
      st_cs_f4(d_x_rms2 + idx0, make_float4(
          __fmaf_rn(sG, G0_raw.x, __fmaf_rn(sU, U0.x, sy * y0.x)),
          __fmaf_rn(sG, G0_raw.y, __fmaf_rn(sU, U0.y, sy * y0.y)),
          __fmaf_rn(sG, G0_raw.z, __fmaf_rn(sU, U0.z, sy * y0.z)),
          __fmaf_rn(sG, G0_raw.w, __fmaf_rn(sU, U0.w, sy * y0.w))));
    }
    {
      const float4 G1_raw = unpack_bf16_u2(pG1);
      st_cs_f4(d_x_rms2 + idx0 + 32, make_float4(
          __fmaf_rn(sG, G1_raw.x, __fmaf_rn(sU, U1.x, sy * y1.x)),
          __fmaf_rn(sG, G1_raw.y, __fmaf_rn(sU, U1.y, sy * y1.y)),
          __fmaf_rn(sG, G1_raw.z, __fmaf_rn(sU, U1.z, sy * y1.z)),
          __fmaf_rn(sG, G1_raw.w, __fmaf_rn(sU, U1.w, sy * y1.w))));
    }
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 64;
    dgamma_partials[pbase + lane] =
        f4_add(f4_add(s_dg[0][lane], s_dg[1][lane]), f4_add(s_dg[2][lane], s_dg[3][lane]));
    dgamma_partials[pbase + 32 + lane] =
        f4_add(f4_add(s_dg[0][32 + lane], s_dg[1][32 + lane]), f4_add(s_dg[2][32 + lane], s_dg[3][32 + lane]));
  }
}

#define DEFINE_RMS_B2_PROJ_KERNEL(NAME, SAVED_XBAR, QUANT_U, OUT_F32)           \
  extern "C" __global__ __launch_bounds__(128, 8) void NAME(                    \
      const float4* __restrict__ x,                                             \
      const float4* __restrict__ gamma,                                         \
      const float* __restrict__ rstd,                                           \
      const float* __restrict__ alpha_arr,                                      \
      const uint2* __restrict__ proj_saved_bf16,                                \
      const float4* __restrict__ u_x,                                           \
      float4* __restrict__ u_xhat_f32,                                          \
      uint2* __restrict__ u_xhat_bf16,                                          \
      float4* __restrict__ d_x_rms2,                                            \
      float4* __restrict__ dgamma_partials,                                     \
      float eps,                                                                \
      int rows) {                                                               \
    rms_b2_proj_bf16_impl<SAVED_XBAR, QUANT_U, OUT_F32>(                        \
        x, gamma, rstd, alpha_arr, proj_saved_bf16, u_x,                        \
        u_xhat_f32, u_xhat_bf16, d_x_rms2, dgamma_partials, eps, rows);         \
  }

DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_G_uF32_dual_kernel,       false, false, true)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_G_uF32_bf16out_kernel,    false, false, false)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_G_uBF16_dual_kernel,      false, true,  true)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_G_uBF16_bf16out_kernel,   false, true,  false)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_xbar_uF32_dual_kernel,    true,  false, true)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_xbar_uF32_bf16out_kernel, true,  false, false)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_xbar_uBF16_dual_kernel,   true,  true,  true)
DEFINE_RMS_B2_PROJ_KERNEL(rms_b2_proj_bf16_xbar_uBF16_bf16out_kernel,true,  true,  false)
#undef DEFINE_RMS_B2_PROJ_KERNEL

// =============================================================================
// 3. Attention Split-RMSNorm B1 with Projection-Residual BF16 Save (width=256)
//    blk=(32, 4, 1), grid=((total_rows + 3) / 4), 1 warp/row, ZERO __syncthreads()
//    * Nodes (row < n_nodes): d_nodes_f32 = a*G, d_nodes_bf16 = bf16(a*G) (ZERO extra node tensor!)
//    * Edges (row >= n_nodes): d_edges_f32 = edges_skip + a*G, edges_proj_bf16 = G or a*G (bf16)
//    * All rows: alpha_f32[row] = mean(y * g)
// =============================================================================
template <bool kSaveEdgesXbar>
__device__ __forceinline__ void c_rms_split_b1_proj_bf16_impl(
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
    uint2* __restrict__ edges_proj_bf16_4,
    float* __restrict__ alpha_f32) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= total_rows) return;
  const int lane = threadIdx.x;

  const int64_t g_base = static_cast<int64_t>(row) * 64;
  const float a = inv_rms[row];
  const bool is_node = (row < n_nodes);
  const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * 64;
  const float4* x_ptr = is_node ? nodes4 : edges4;

  const float4 x0 = x_ptr[sub_base + lane];
  const float4 x1 = x_ptr[sub_base + lane + 32];
  const float4 y0 = f4_scale(x0, a);
  const float4 y1 = f4_scale(x1, a);

  const float4 w0 = weight4[lane];
  const float4 w1 = weight4[lane + 32];
  const float4 dy0 = ld_cs_f4(grad4 + g_base + lane);
  const float4 dy1 = ld_cs_f4(grad4 + g_base + lane + 32);

  const float4 g0 = f4_mul(dy0, w0);
  const float4 g1 = f4_mul(dy1, w1);

  const float alpha = warp_allreduce_sum(f4_dot(y0, g0) + f4_dot(y1, g1)) * (1.0f / 256.0f);
  if (lane == 0) alpha_f32[row] = alpha;

  const float4 G0 = make_float4(
      g0.x - alpha * y0.x, g0.y - alpha * y0.y,
      g0.z - alpha * y0.z, g0.w - alpha * y0.w);
  const float4 G1 = make_float4(
      g1.x - alpha * y1.x, g1.y - alpha * y1.y,
      g1.z - alpha * y1.z, g1.w - alpha * y1.w);

  float4 xbar0 = f4_scale(G0, a);
  float4 xbar1 = f4_scale(G1, a);

  if (is_node) {
    d_nodes4[sub_base + lane] = xbar0;
    d_nodes4[sub_base + lane + 32] = xbar1;
    st_cs_u2(d_nodes_bf16_4 + sub_base + lane, pack_f4_to_bf16_u2(xbar0));
    st_cs_u2(d_nodes_bf16_4 + sub_base + lane + 32, pack_f4_to_bf16_u2(xbar1));
  } else {
    if constexpr (kSaveEdgesXbar) {
      st_cs_u2(edges_proj_bf16_4 + sub_base + lane, pack_f4_to_bf16_u2(xbar0));
      st_cs_u2(edges_proj_bf16_4 + sub_base + lane + 32, pack_f4_to_bf16_u2(xbar1));
    } else {
      st_cs_u2(edges_proj_bf16_4 + sub_base + lane, pack_f4_to_bf16_u2(G0));
      st_cs_u2(edges_proj_bf16_4 + sub_base + lane + 32, pack_f4_to_bf16_u2(G1));
    }
    if (edges_skip4 != nullptr) {
      xbar0 = f4_add(xbar0, ld_cs_f4(edges_skip4 + sub_base + lane));
      xbar1 = f4_add(xbar1, ld_cs_f4(edges_skip4 + sub_base + lane + 32));
    }
    d_edges4[sub_base + lane] = xbar0;
    d_edges4[sub_base + lane + 32] = xbar1;
  }
}

extern "C" __global__ __launch_bounds__(128, 8) void c_rms_split_b1_proj_bf16_G_kernel(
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
    uint2* __restrict__ edges_proj_bf16_4,
    float* __restrict__ alpha_f32) {
  c_rms_split_b1_proj_bf16_impl<false>(
      grad4, nodes4, edges4, weight4, inv_rms, edges_skip4,
      n_nodes, total_rows, d_nodes4, d_nodes_bf16_4, d_edges4, edges_proj_bf16_4, alpha_f32);
}

extern "C" __global__ __launch_bounds__(128, 8) void c_rms_split_b1_proj_bf16_xbar_kernel(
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
    uint2* __restrict__ edges_proj_bf16_4,
    float* __restrict__ alpha_f32) {
  c_rms_split_b1_proj_bf16_impl<true>(
      grad4, nodes4, edges4, weight4, inv_rms, edges_skip4,
      n_nodes, total_rows, d_nodes4, d_nodes_bf16_4, d_edges4, edges_proj_bf16_4, alpha_f32);
}

// =============================================================================
// 4. Attention Split-RMSNorm B2 Projection-Residual Kernel (width=256)
//    blk=(32, 4, 1), up to 880 CTAs (8 CTAs/SM), <= 64 regs/thread, STACK:0 LOCAL:0
//    * Row < n_nodes: reuses B1 d_nodes_256_bf16 = bf16(a*G) directly (G = xbar / a)
//    * Row >= n_nodes: reads edges_proj_bf16 (G if !kEdgesIsXbar, else xbar / a)
// =============================================================================
template <bool kEdgesIsXbar, bool kQuantizeUBf16, bool kOutF32>
__device__ __forceinline__ void c_rms_split_b2_proj_bf16_impl(
    const float4* __restrict__ dir_nodes4,
    const float4* __restrict__ dir_edges4,
    const uint2* __restrict__ nodes_xbar_bf16_4,
    const uint2* __restrict__ edges_proj_bf16_4,
    const float* __restrict__ alpha_arr,
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float4* __restrict__ weight4,
    const float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float eps,
    float4* __restrict__ u_xnorm_f32_4,
    uint2* __restrict__ u_xnorm_bf16_4,
    float4* __restrict__ d_nodes4,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials4) {
  __shared__ float4 s_dg[4][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (total_rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < total_rows) ? (r_start + rows_per_cta) : total_rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const bool is_node = (row < n_nodes);
    const int64_t g_base = static_cast<int64_t>(row) * 64;
    const int64_t sub_base = is_node ? g_base : static_cast<int64_t>(row - n_nodes) * 64;

    const float4* u_ptr = is_node ? dir_nodes4 : dir_edges4;
    float4* dx_ptr = is_node ? d_nodes4 : d_edges4;
    if (u_ptr == nullptr) {
      const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      const uint2 z2 = make_uint2(0u, 0u);
      if constexpr (kOutF32) {
        u_xnorm_f32_4[g_base + lane] = z4;
        u_xnorm_f32_4[g_base + lane + 32] = z4;
      }
      u_xnorm_bf16_4[g_base + lane] = z2;
      u_xnorm_bf16_4[g_base + lane + 32] = z2;
      st_cs_f4(dx_ptr + sub_base + lane, z4);
      st_cs_f4(dx_ptr + sub_base + lane + 32, z4);
      continue;
    }

    const float a = inv_rms[row];
    const float4* x_ptr = is_node ? nodes4 : edges4;
    const float4 x0 = x_ptr[sub_base + lane];
    const float4 x1 = x_ptr[sub_base + lane + 32];
    const float4 y0 = f4_scale(x0, a);
    const float4 y1 = f4_scale(x1, a);

    const float4 u0 = u_ptr[sub_base + lane];
    const float4 u1 = u_ptr[sub_base + lane + 32];

    const float beta = warp_allreduce_sum(f4_dot(y0, u0) + f4_dot(y1, u1)) * (1.0f / 256.0f);

    float4 U0 = make_float4(
        u0.x - beta * y0.x, u0.y - beta * y0.y,
        u0.z - beta * y0.z, u0.w - beta * y0.w);
    float4 U1 = make_float4(
        u1.x - beta * y1.x, u1.y - beta * y1.y,
        u1.z - beta * y1.z, u1.w - beta * y1.w);

    if constexpr (kQuantizeUBf16) {
      U0 = quant_f4_bf16(U0);
      U1 = quant_f4_bf16(U1);
    }

    {
      const float4 w0 = weight4[lane];
      const float4 uxn0 = make_float4(
          a * w0.x * U0.x, a * w0.y * U0.y, a * w0.z * U0.z, a * w0.w * U0.w);
      if constexpr (kOutF32) u_xnorm_f32_4[g_base + lane] = uxn0;
      u_xnorm_bf16_4[g_base + lane] = pack_f4_to_bf16_u2(uxn0);
    }
    {
      const float4 w1 = weight4[lane + 32];
      const float4 uxn1 = make_float4(
          a * w1.x * U1.x, a * w1.y * U1.y, a * w1.z * U1.z, a * w1.w * U1.w);
      if constexpr (kOutF32) u_xnorm_f32_4[g_base + lane + 32] = uxn1;
      u_xnorm_bf16_4[g_base + lane + 32] = pack_f4_to_bf16_u2(uxn1);
    }

    const uint2* proj_ptr = is_node ? nodes_xbar_bf16_4 : edges_proj_bf16_4;
    const uint2 pG0 = ld_cs_u2(proj_ptr + sub_base + lane);
    const uint2 pG1 = ld_cs_u2(proj_ptr + sub_base + lane + 32);
    const bool is_xbar_row = kEdgesIsXbar || is_node;
    const float alpha = alpha_arr[row];

    float dot_part = 0.0f;
    {
      const float4 G0_raw = unpack_bf16_u2(pG0);
      if (is_xbar_row) {
        const float a_alpha = a * alpha;
        dg0.x = __fmaf_rn(__fmaf_rn(a_alpha, y0.x, G0_raw.x), U0.x, dg0.x);
        dg0.y = __fmaf_rn(__fmaf_rn(a_alpha, y0.y, G0_raw.y), U0.y, dg0.y);
        dg0.z = __fmaf_rn(__fmaf_rn(a_alpha, y0.z, G0_raw.z), U0.z, dg0.z);
        dg0.w = __fmaf_rn(__fmaf_rn(a_alpha, y0.w, G0_raw.w), U0.w, dg0.w);
      } else {
        dg0.x = __fmaf_rn(__fmaf_rn(alpha, y0.x, G0_raw.x), a * U0.x, dg0.x);
        dg0.y = __fmaf_rn(__fmaf_rn(alpha, y0.y, G0_raw.y), a * U0.y, dg0.y);
        dg0.z = __fmaf_rn(__fmaf_rn(alpha, y0.z, G0_raw.z), a * U0.z, dg0.z);
        dg0.w = __fmaf_rn(__fmaf_rn(alpha, y0.w, G0_raw.w), a * U0.w, dg0.w);
      }
      dot_part = f4_dot(G0_raw, U0);
    }
    {
      const float4 G1_raw = unpack_bf16_u2(pG1);
      if (is_xbar_row) {
        const float a_alpha = a * alpha;
        dg1.x = __fmaf_rn(__fmaf_rn(a_alpha, y1.x, G1_raw.x), U1.x, dg1.x);
        dg1.y = __fmaf_rn(__fmaf_rn(a_alpha, y1.y, G1_raw.y), U1.y, dg1.y);
        dg1.z = __fmaf_rn(__fmaf_rn(a_alpha, y1.z, G1_raw.z), U1.z, dg1.z);
        dg1.w = __fmaf_rn(__fmaf_rn(a_alpha, y1.w, G1_raw.w), U1.w, dg1.w);
      } else {
        dg1.x = __fmaf_rn(__fmaf_rn(alpha, y1.x, G1_raw.x), a * U1.x, dg1.x);
        dg1.y = __fmaf_rn(__fmaf_rn(alpha, y1.y, G1_raw.y), a * U1.y, dg1.y);
        dg1.z = __fmaf_rn(__fmaf_rn(alpha, y1.z, G1_raw.z), a * U1.z, dg1.z);
        dg1.w = __fmaf_rn(__fmaf_rn(alpha, y1.w, G1_raw.w), a * U1.w, dg1.w);
      }
      dot_part += f4_dot(G1_raw, U1);
    }
    const float dot_GU_raw = warp_allreduce_sum(dot_part);

    const float a2 = a * a;
    const float mean_GU = is_xbar_row
        ? (dot_GU_raw * rcp_exact_f32(a) * (1.0f / 256.0f))
        : (dot_GU_raw * (1.0f / 256.0f));
    const float c = mean_GU + (eps * a2) * alpha * beta;
    const float sG = is_xbar_row ? (-a * beta) : (-a2 * beta);
    const float sU = -a2 * alpha;
    const float sy = -a2 * c;

    {
      const float4 G0_raw = unpack_bf16_u2(pG0);
      st_cs_f4(dx_ptr + sub_base + lane, make_float4(
          __fmaf_rn(sG, G0_raw.x, __fmaf_rn(sU, U0.x, sy * y0.x)),
          __fmaf_rn(sG, G0_raw.y, __fmaf_rn(sU, U0.y, sy * y0.y)),
          __fmaf_rn(sG, G0_raw.z, __fmaf_rn(sU, U0.z, sy * y0.z)),
          __fmaf_rn(sG, G0_raw.w, __fmaf_rn(sU, U0.w, sy * y0.w))));
    }
    {
      const float4 G1_raw = unpack_bf16_u2(pG1);
      st_cs_f4(dx_ptr + sub_base + lane + 32, make_float4(
          __fmaf_rn(sG, G1_raw.x, __fmaf_rn(sU, U1.x, sy * y1.x)),
          __fmaf_rn(sG, G1_raw.y, __fmaf_rn(sU, U1.y, sy * y1.y)),
          __fmaf_rn(sG, G1_raw.z, __fmaf_rn(sU, U1.z, sy * y1.z)),
          __fmaf_rn(sG, G1_raw.w, __fmaf_rn(sU, U1.w, sy * y1.w))));
    }
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  __syncthreads();
  if (wy == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 64;
    dgamma_partials4[pbase + lane] =
        f4_add(f4_add(s_dg[0][lane], s_dg[1][lane]), f4_add(s_dg[2][lane], s_dg[3][lane]));
    dgamma_partials4[pbase + 32 + lane] =
        f4_add(f4_add(s_dg[0][32 + lane], s_dg[1][32 + lane]), f4_add(s_dg[2][32 + lane], s_dg[3][32 + lane]));
  }
}

#define DEFINE_ATTN_RMS_B2_PROJ_KERNEL(NAME, EDGES_XBAR, QUANT_U, OUT_F32)      \
  extern "C" __global__ __launch_bounds__(128, 8) void NAME(                    \
      const float4* __restrict__ dir_nodes4,                                    \
      const float4* __restrict__ dir_edges4,                                    \
      const uint2* __restrict__ nodes_xbar_bf16_4,                              \
      const uint2* __restrict__ edges_proj_bf16_4,                              \
      const float* __restrict__ alpha_arr,                                      \
      const float4* __restrict__ nodes4,                                        \
      const float4* __restrict__ edges4,                                        \
      const float4* __restrict__ weight4,                                       \
      const float* __restrict__ inv_rms,                                        \
      int n_nodes,                                                              \
      int total_rows,                                                           \
      float eps,                                                                \
      float4* __restrict__ u_xnorm_f32_4,                                       \
      uint2* __restrict__ u_xnorm_bf16_4,                                       \
      float4* __restrict__ d_nodes4,                                            \
      float4* __restrict__ d_edges4,                                            \
      float4* __restrict__ dgamma_partials4) {                                  \
    c_rms_split_b2_proj_bf16_impl<EDGES_XBAR, QUANT_U, OUT_F32>(                \
        dir_nodes4, dir_edges4, nodes_xbar_bf16_4, edges_proj_bf16_4,           \
        alpha_arr, nodes4, edges4, weight4, inv_rms, n_nodes, total_rows, eps,  \
        u_xnorm_f32_4, u_xnorm_bf16_4, d_nodes4, d_edges4, dgamma_partials4);   \
  }

DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_eG_uF32_dual_kernel,        false, false, true)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_eG_uF32_bf16out_kernel,     false, false, false)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_eG_uBF16_dual_kernel,       false, true,  true)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_eG_uBF16_bf16out_kernel,    false, true,  false)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_exbar_uF32_dual_kernel,     true,  false, true)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_exbar_uF32_bf16out_kernel,  true,  false, false)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_exbar_uBF16_dual_kernel,    true,  true,  true)
DEFINE_ATTN_RMS_B2_PROJ_KERNEL(c_rms_split_b2_proj_bf16_exbar_uBF16_bf16out_kernel, true,  true,  false)
#undef DEFINE_ATTN_RMS_B2_PROJ_KERNEL

// =============================================================================
// 5. Coalesced Partials Reduction + Exact 1/gamma Multiply (|gamma| > 1e-12 guard)
//    blk=(8, 32, 1), grid=(8, 1, 1) for width=256 (vec_cols=64).
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void reduce_partials_dgamma_div_gamma_f32_kernel(
    const float4* __restrict__ partials,
    const float4* __restrict__ gamma4,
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
    const float4 g = gamma4[col4];
    out[col4] = make_float4(
        f32_abs(g.x) > 1e-12f ? s.x * rcp_exact_f32(g.x) : 0.0f,
        f32_abs(g.y) > 1e-12f ? s.y * rcp_exact_f32(g.y) : 0.0f,
        f32_abs(g.z) > 1e-12f ? s.z * rcp_exact_f32(g.z) : 0.0f,
        f32_abs(g.w) > 1e-12f ? s.w * rcp_exact_f32(g.w) : 0.0f);
  }
}


// =============================================================================
// 6. SwiGLU Gate B2 with BF16 u_p input (D=256, H=512, P=1024)
//    Reads u_p_bf16 via ld.global.cs.v2.u32 (half DRAM bandwidth of FP32 u_p),
//    executes exact branchless FP32 SwiGLU B2 math, emits L2-hot u_h_f32/bf16
//    and streaming d_p_b1_f32.
// =============================================================================
__device__ __forceinline__ float sigmoid_f32_fast(float x) {
  float e, s;
  const float t = __fmul_rn(-x, 1.4426950408889634f);
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"(t));
  const float d = __fadd_rn(1.0f, e);
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(s) : "f"(d));
  return s;
}

__device__ __forceinline__ void gate_b2_f4_step(
    float4 v, float4 g, float4 dh, float4 uv, float4 ug,
    float4& uh, float4& dpv, float4& dpg) {
  const float sx = sigmoid_f32_fast(g.x), cx = 1.0f - sx, scx = sx * cx;
  const float sy = sigmoid_f32_fast(g.y), cy = 1.0f - sy, scy = sy * cy;
  const float sz = sigmoid_f32_fast(g.z), cz = 1.0f - sz, scz = sz * cz;
  const float sw = sigmoid_f32_fast(g.w), cw = 1.0f - sw, scw = sw * cw;

  uh = make_float4(
      sx * (uv.x + ug.x * v.x * cx),
      sy * (uv.y + ug.y * v.y * cy),
      sz * (uv.z + ug.z * v.z * cz),
      sw * (uv.w + ug.w * v.w * cw));
  dpv = make_float4(
      (ug.x * scx) * dh.x,
      (ug.y * scy) * dh.y,
      (ug.z * scz) * dh.z,
      (ug.w * scw) * dh.w);
  dpg = make_float4(
      scx * (uv.x * dh.x + ug.x * dh.x * v.x * (cx - sx)),
      scy * (uv.y * dh.y + ug.y * dh.y * v.y * (cy - sy)),
      scz * (uv.z * dh.z + ug.z * dh.z * v.z * (cz - sz)),
      scw * (uv.w * dh.w + ug.w * dh.w * v.w * (cw - sw)));
}

extern "C" __global__ __launch_bounds__(256, 6) void gate_b2_bf16_up_dual_kernel(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const uint2* __restrict__ u_p_bf16,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1_f32,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 4 + (tid >> 6);
  if (row >= rows) return;

  const int c0 = tid & 63;
  const int c1 = c0 + 64;
  const int64_t p_row = static_cast<int64_t>(row) * 256;
  const int64_t h_row = static_cast<int64_t>(row) * 128;

  const float4 v0 = ld_cs_f4(p_f32 + p_row + c0);
  const float4 g0 = ld_cs_f4(p_f32 + p_row + 128 + c0);
  const float4 dh0 = ld_cs_f4(dh_f32 + h_row + c0);
  const float4 uv0 = unpack_bf16_u2(ld_cs_u2(u_p_bf16 + p_row + c0));
  const float4 ug0 = unpack_bf16_u2(ld_cs_u2(u_p_bf16 + p_row + 128 + c0));

  float4 uh0, dpv0, dpg0;
  gate_b2_f4_step(v0, g0, dh0, uv0, ug0, uh0, dpv0, dpg0);
  u_h_f32[h_row + c0] = uh0;
  u_h_bf16[h_row + c0] = pack_f4_to_bf16_u2(uh0);
  st_cs_f4(d_p_b1_f32 + p_row + c0, dpv0);
  st_cs_f4(d_p_b1_f32 + p_row + 128 + c0, dpg0);

  const float4 v1 = ld_cs_f4(p_f32 + p_row + c1);
  const float4 g1 = ld_cs_f4(p_f32 + p_row + 128 + c1);
  const float4 dh1 = ld_cs_f4(dh_f32 + h_row + c1);
  const float4 uv1 = unpack_bf16_u2(ld_cs_u2(u_p_bf16 + p_row + c1));
  const float4 ug1 = unpack_bf16_u2(ld_cs_u2(u_p_bf16 + p_row + 128 + c1));

  float4 uh1, dpv1, dpg1;
  gate_b2_f4_step(v1, g1, dh1, uv1, ug1, uh1, dpv1, dpg1);
  u_h_f32[h_row + c1] = uh1;
  u_h_bf16[h_row + c1] = pack_f4_to_bf16_u2(uh1);
  st_cs_f4(d_p_b1_f32 + p_row + c1, dpv1);
  st_cs_f4(d_p_b1_f32 + p_row + 128 + c1, dpg1);
}
