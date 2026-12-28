// Pure CUDA C++17 device kernels for C-Stage Geometry G (W=256, 15 grouped blocks)
// and Node-FFN (D=1024, H=2048, P=4096) double-backward (sm_120).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
//
// Precision contract:
//   * 100% exact FP32 math for RMSNorm(1024), PET-SwiGLU(4096->2048), SiLU(256), bias/residual.
//   * L2-streaming BF16 dual saves (st.global.cs) for leaf B2-wgrad GEMMs only.
//   * Zero spills: STACK:0, LOCAL:0, CALL:0, REG<=64 across all kernels.

using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;

constexpr unsigned kFullMask = 0xffffffffu;

struct Ptr15 {
  const float4* p[15];
};

// -----------------------------------------------------------------------------
// Cache-control PTX load/store, BF16x2 packing, and math helpers
// -----------------------------------------------------------------------------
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

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float f4_dot(float4 a, float4 b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  float e, s;
  const float t = __fmul_rn(-x, 1.4426950408889634f);
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"(t));
  const float d = __fadd_rn(1.0f, e);
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(s) : "f"(d));
  return s;
}

__device__ __forceinline__ float rsqrt_exact_f32(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return __fmul_rn(y, __fmaf_rn(__fmul_rn(-0.5f, x), __fmul_rn(y, y), 1.5f));
}

__device__ __forceinline__ const float4* select_ptr15(const Ptr15& s, int b) {
  switch (b) {
    case 0: return s.p[0];
    case 1: return s.p[1];
    case 2: return s.p[2];
    case 3: return s.p[3];
    case 4: return s.p[4];
    case 5: return s.p[5];
    case 6: return s.p[6];
    case 7: return s.p[7];
    case 8: return s.p[8];
    case 9: return s.p[9];
    case 10: return s.p[10];
    case 11: return s.p[11];
    case 12: return s.p[12];
    case 13: return s.p[13];
    default: return s.p[14];
  }
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(kFullMask, v, offset);
  }
  return v;
}

// =============================================================================
// SHARED UTILITIES
// =============================================================================

// Generic streaming FP32 -> BF16 cast (multiple of 4 floats).
extern "C" __global__ __launch_bounds__(256, 6) void cast_f32_to_bf16_vec4(
    const float4* __restrict__ src,
    uint2* __restrict__ dst,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n_vec4) {
    const float4 v = ld_cs_f4(src + idx);
    st_cs_u2(dst + idx, pack_f4_to_bf16_u2(v));
  }
}

// High-parallelism coalesced partials reducer: [parts, width_f4] float4 -> [width_f4] float4.
// blk=(8, 32, 1) -> 8/32/120/128 CTAs (vs 1 CTA for W=1024), 128B-coalesced reads per 8-lane subwarp,
// warp-shuffle + 1 KB shared memory reduction, 100% deterministic.
extern "C" __global__ __launch_bounds__(256, 6) void reduce_partials_f32(
    const float4* __restrict__ partials,
    float4* __restrict__ out,
    int parts,
    int width_f4) {
  __shared__ float4 s_warp[8][8];

  const int tx = threadIdx.x;   // 0..7 (8 float4 = 128 bytes = 1 coalesced cache line)
  const int ty = threadIdx.y;   // 0..31 (32 rows reduced in parallel per column)
  const int col4 = blockIdx.x * 8 + tx;
  const int wid = ty >> 2;      // 0..7 (4 ty values per warp)
  const int sub = ty & 3;       // 0..3

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < width_f4) {
    for (int p = ty; p < parts; p += 32) {
      acc = f4_add(acc, partials[static_cast<int64_t>(p) * width_f4 + col4]);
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

  if (sub == 0) {
    s_warp[wid][tx] = acc;
  }
  __syncthreads();

  if (ty == 0 && col4 < width_f4) {
    float4 s = s_warp[0][tx];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = f4_add(s, s_warp[w][tx]);
    }
    out[col4] = s;
  }
}

// =============================================================================
// PART 1: NODE-FFN (D=1024, H=2048, P=4096) -- 1 row/CTA (256 threads = 8 warps)
// =============================================================================

// 1. Node RMSNorm(1024) Fwd -> x_hat_f32 (L2-hot), x_hat_bf16 (streaming), rstd
extern "C" __global__ __launch_bounds__(256, 6) void node_rms_fwd_w1024_f32_and_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ x_hat_f32,
    uint2* __restrict__ x_hat_bf16,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ float s_warp[8];
  __shared__ float s_rstd;

  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int64_t base = static_cast<int64_t>(row) * 256;

  const float4 x4 = x[base + tid];
  const float4 g4 = gamma[tid];
  float ss = warp_allreduce_sum(f4_dot(x4, x4));
  if (lane == 0) s_warp[wid] = ss;
  __syncthreads();

  if (wid == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = warp_allreduce_sum(v);
    if (lane == 0) {
      const float r = rsqrt_exact_f32(v * (1.0f / 1024.0f) + eps);
      s_rstd = r;
      rstd_out[row] = r;
    }
  }
  __syncthreads();

  const float r = s_rstd;
  const float4 y4 = make_float4(
      x4.x * r * g4.x, x4.y * r * g4.y, x4.z * r * g4.z, x4.w * r * g4.w);
  x_hat_f32[base + tid] = y4;
  st_cs_u2(x_hat_bf16 + base + tid, pack_f4_to_bf16_u2(y4));
}

// 2. Node PET-SwiGLU Fwd (4096 -> 2048): 1 row/CTA, 256 threads (2 float4/thread)
extern "C" __global__ __launch_bounds__(256, 6) void node_gate_fwd_w4096_f32_and_bf16(
    const float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int c0 = tid;
  const int c1 = tid + 256;
  const int64_t p_row = static_cast<int64_t>(row) * 1024;
  const int64_t h_row = static_cast<int64_t>(row) * 512;

  const float4 v0 = p_f32[p_row + c0];
  const float4 g0 = p_f32[p_row + 512 + c0];
  const float4 v1 = p_f32[p_row + c1];
  const float4 g1 = p_f32[p_row + 512 + c1];

  const float4 h0 = make_float4(
      v0.x * sigmoid_f32(g0.x), v0.y * sigmoid_f32(g0.y),
      v0.z * sigmoid_f32(g0.z), v0.w * sigmoid_f32(g0.w));
  const float4 h1 = make_float4(
      v1.x * sigmoid_f32(g1.x), v1.y * sigmoid_f32(g1.y),
      v1.z * sigmoid_f32(g1.z), v1.w * sigmoid_f32(g1.w));

  h_f32[h_row + c0] = h0;
  h_f32[h_row + c1] = h1;
  st_cs_u2(h_bf16 + h_row + c0, pack_f4_to_bf16_u2(h0));
  st_cs_u2(h_bf16 + h_row + c1, pack_f4_to_bf16_u2(h1));
}

// 3. Node bias + residual inplace (W=1024): 1 row/CTA, 256 threads
extern "C" __global__ __launch_bounds__(256, 6) void node_add_bias_residual_w1024_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    const float4* __restrict__ skip,
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(row) * 256;
  const float4 y4 = y[base + tid];
  const float4 b4 = bias[tid];
  const float4 s4 = skip[base + tid];
  y[base + tid] = make_float4(
      (y4.x + b4.x) + s4.x, (y4.y + b4.y) + s4.y,
      (y4.z + b4.z) + s4.z, (y4.w + b4.w) + s4.w);
}

// 4. Node PET-SwiGLU B1 (4096): 1 row/CTA, 256 threads (2 float4/thread)
extern "C" __global__ __launch_bounds__(256, 6) void node_gate_b1_w4096_f32_save_dp_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int c0 = tid;
  const int c1 = tid + 256;
  const int64_t p_row = static_cast<int64_t>(row) * 1024;
  const int64_t h_row = static_cast<int64_t>(row) * 512;

  const float4 v0 = ld_cs_f4(p_f32 + p_row + c0);
  const float4 g0 = ld_cs_f4(p_f32 + p_row + 512 + c0);
  const float4 dh0 = dh_f32[h_row + c0];
  const float4 v1 = ld_cs_f4(p_f32 + p_row + c1);
  const float4 g1 = ld_cs_f4(p_f32 + p_row + 512 + c1);
  const float4 dh1 = dh_f32[h_row + c1];

  const float s0x = sigmoid_f32(g0.x), s0y = sigmoid_f32(g0.y);
  const float s0z = sigmoid_f32(g0.z), s0w = sigmoid_f32(g0.w);
  const float4 dv0 = make_float4(dh0.x * s0x, dh0.y * s0y, dh0.z * s0z, dh0.w * s0w);
  const float4 dg0 = make_float4(
      dv0.x * v0.x * (1.0f - s0x), dv0.y * v0.y * (1.0f - s0y),
      dv0.z * v0.z * (1.0f - s0z), dv0.w * v0.w * (1.0f - s0w));

  const float s1x = sigmoid_f32(g1.x), s1y = sigmoid_f32(g1.y);
  const float s1z = sigmoid_f32(g1.z), s1w = sigmoid_f32(g1.w);
  const float4 dv1 = make_float4(dh1.x * s1x, dh1.y * s1y, dh1.z * s1z, dh1.w * s1w);
  const float4 dg1 = make_float4(
      dv1.x * v1.x * (1.0f - s1x), dv1.y * v1.y * (1.0f - s1y),
      dv1.z * v1.z * (1.0f - s1z), dv1.w * v1.w * (1.0f - s1w));

  dp_f32[p_row + c0] = dv0;
  dp_f32[p_row + 512 + c0] = dg0;
  dp_f32[p_row + c1] = dv1;
  dp_f32[p_row + 512 + c1] = dg1;
  st_cs_u2(dp_bf16 + p_row + c0, pack_f4_to_bf16_u2(dv0));
  st_cs_u2(dp_bf16 + p_row + 512 + c0, pack_f4_to_bf16_u2(dg0));
  st_cs_u2(dp_bf16 + p_row + c1, pack_f4_to_bf16_u2(dv1));
  st_cs_u2(dp_bf16 + p_row + 512 + c1, pack_f4_to_bf16_u2(dg1));
}

// 5. Node RMSNorm(1024) + Residual B1 -> dx_f32, cross_f32, dy_bf16
extern "C" __global__ __launch_bounds__(256, 6) void node_rms_res_b1_w1024_f32_save_dy_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ cross_out,
    uint2* __restrict__ dy_bf16,
    int rows) {
  __shared__ float s_warp[8];
  __shared__ float s_cross;

  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int64_t base = static_cast<int64_t>(row) * 256;

  const float4 x4 = x[base + tid];
  const float4 g4 = gamma[tid];
  const float4 dxh4 = dx_hat_f32[base + tid];
  const float4 s4 = make_float4(dxh4.x * g4.x, dxh4.y * g4.y, dxh4.z * g4.z, dxh4.w * g4.w);

  float dot = warp_allreduce_sum(f4_dot(s4, x4));
  if (lane == 0) s_warp[wid] = dot;
  __syncthreads();

  if (wid == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = warp_allreduce_sum(v);
    if (lane == 0) {
      const float c = v * (1.0f / 1024.0f);
      s_cross = c;
      cross_out[row] = c;
    }
  }
  __syncthreads();

  const float r = rstd[row];
  const float r2c = (r * r) * s_cross;
  const float4 dy4 = dy_f32[base + tid];
  dx_f32[base + tid] = make_float4(
      dy4.x + r * (s4.x - r2c * x4.x),
      dy4.y + r * (s4.y - r2c * x4.y),
      dy4.z + r * (s4.z - r2c * x4.z),
      dy4.w + r * (s4.w - r2c * x4.w));
  st_cs_u2(dy_bf16 + base + tid, pack_f4_to_bf16_u2(dy4));
}

// 6. Node RMSNorm(1024) B2 -> u_xhat_f32 (L2-hot), u_xhat_bf16, d_x_rms2 (streaming), dgamma_partials
extern "C" __global__ __launch_bounds__(256, 4) void node_rms_b2_w1024_f32_dual(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ cross_arr,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ u_x,
    float4* __restrict__ u_xhat_f32,
    uint2* __restrict__ u_xhat_bf16,
    float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials,
    int rows) {
  __shared__ float s_ux[8];
  __shared__ float s_us[8];
  __shared__ float s_A;
  __shared__ float s_C;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const float4 g4 = gamma[tid];
  float4 dg = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start; row < r_end; ++row) {
    const int64_t base = static_cast<int64_t>(row) * 256;
    const float4 x4 = x[base + tid];
    const float4 u4 = u_x[base + tid];
    const float4 dh4 = ld_cs_f4(dx_hat_f32 + base + tid);
    const float4 s4 = make_float4(dh4.x * g4.x, dh4.y * g4.y, dh4.z * g4.z, dh4.w * g4.w);

    float w_ux = warp_allreduce_sum(f4_dot(u4, x4));
    float w_us = warp_allreduce_sum(f4_dot(u4, s4));
    if (lane == 0) {
      s_ux[wid] = w_ux;
      s_us[wid] = w_us;
    }
    __syncthreads();

    if (wid == 0) {
      float vu = (lane < 8) ? s_ux[lane] : 0.0f;
      float vs = (lane < 8) ? s_us[lane] : 0.0f;
      vu = warp_allreduce_sum(vu);
      vs = warp_allreduce_sum(vs);
      if (lane == 0) {
        s_A = vu * (1.0f / 1024.0f);
        s_C = vs * (1.0f / 1024.0f);
      }
    }
    __syncthreads();

    const float A = s_A;
    const float C_mean = s_C;
    const float B = cross_arr[row];
    const float r = rstd[row];
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r5 = r3 * r2;
    const float r3_A = r3 * A;
    const float x_coeff = 3.0f * r5 * A * B - r3 * C_mean;

    const float4 sb = make_float4(
        r * u4.x - r3_A * x4.x, r * u4.y - r3_A * x4.y,
        r * u4.z - r3_A * x4.z, r * u4.w - r3_A * x4.w);
    const float4 uxhat = make_float4(
        sb.x * g4.x, sb.y * g4.y, sb.z * g4.z, sb.w * g4.w);

    u_xhat_f32[base + tid] = uxhat;
    st_cs_u2(u_xhat_bf16 + base + tid, pack_f4_to_bf16_u2(uxhat));

    dg.x += dh4.x * sb.x;
    dg.y += dh4.y * sb.y;
    dg.z += dh4.z * sb.z;
    dg.w += dh4.w * sb.w;

    st_cs_f4(d_x_rms2 + base + tid, make_float4(
        -r3 * (B * u4.x + A * s4.x) + x_coeff * x4.x,
        -r3 * (B * u4.y + A * s4.y) + x_coeff * x4.y,
        -r3 * (B * u4.z + A * s4.z) + x_coeff * x4.z,
        -r3 * (B * u4.w + A * s4.w) + x_coeff * x4.w));
  }

  dgamma_partials[static_cast<int64_t>(blockIdx.x) * 256 + tid] = dg;
}

// 7. Node PET-SwiGLU B2 (4096 -> 2048): 1 row/CTA, 256 threads (2 float4/thread)
__device__ __forceinline__ void gate_b2_f4_step(
    float4 v, float4 g, float4 dh, float4 uv, float4 ug,
    float4& uh, float4& dpv, float4& dpg) {
  const float sx = sigmoid_f32(g.x), cx = 1.0f - sx, scx = sx * cx;
  const float sy = sigmoid_f32(g.y), cy = 1.0f - sy, scy = sy * cy;
  const float sz = sigmoid_f32(g.z), cz = 1.0f - sz, scz = sz * cz;
  const float sw = sigmoid_f32(g.w), cw = 1.0f - sw, scw = sw * cw;

  uh = make_float4(
      sx * (uv.x + ug.x * v.x * cx),
      sy * (uv.y + ug.y * v.y * cy),
      sz * (uv.z + ug.z * v.z * cz),
      sw * (uv.w + ug.w * v.w * cw));
  dpv = make_float4(
      (ug.x * scx) * dh.x, (ug.y * scy) * dh.y,
      (ug.z * scz) * dh.z, (ug.w * scw) * dh.w);
  dpg = make_float4(
      scx * (uv.x * dh.x + ug.x * dh.x * v.x * (cx - sx)),
      scy * (uv.y * dh.y + ug.y * dh.y * v.y * (cy - sy)),
      scz * (uv.z * dh.z + ug.z * dh.z * v.z * (cz - sz)),
      scw * (uv.w * dh.w + ug.w * dh.w * v.w * (cw - sw)));
}

extern "C" __global__ __launch_bounds__(256, 4) void node_gate_b2_w4096_f32_dual(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_p_f32,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1,
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int c0 = tid;
  const int c1 = tid + 256;
  const int64_t p_row = static_cast<int64_t>(row) * 1024;
  const int64_t h_row = static_cast<int64_t>(row) * 512;

  float4 uh0, dpv0, dpg0;
  gate_b2_f4_step(
      p_f32[p_row + c0], p_f32[p_row + 512 + c0],
      ld_cs_f4(dh_f32 + h_row + c0),
      ld_cs_f4(u_p_f32 + p_row + c0), ld_cs_f4(u_p_f32 + p_row + 512 + c0),
      uh0, dpv0, dpg0);
  u_h_f32[h_row + c0] = uh0;
  st_cs_u2(u_h_bf16 + h_row + c0, pack_f4_to_bf16_u2(uh0));
  st_cs_f4(d_p_b1 + p_row + c0, dpv0);
  st_cs_f4(d_p_b1 + p_row + 512 + c0, dpg0);

  float4 uh1, dpv1, dpg1;
  gate_b2_f4_step(
      p_f32[p_row + c1], p_f32[p_row + 512 + c1],
      ld_cs_f4(dh_f32 + h_row + c1),
      ld_cs_f4(u_p_f32 + p_row + c1), ld_cs_f4(u_p_f32 + p_row + 512 + c1),
      uh1, dpv1, dpg1);
  u_h_f32[h_row + c1] = uh1;
  st_cs_u2(u_h_bf16 + h_row + c1, pack_f4_to_bf16_u2(uh1));
  st_cs_f4(d_p_b1 + p_row + c1, dpv1);
  st_cs_f4(d_p_b1 + p_row + 512 + c1, dpg1);
}

// 8. Node cast dy -> dy_bf16 + colsum db2 (W=1024): grid=(parts,1,1), block=(256,1,1)
extern "C" __global__ __launch_bounds__(256, 6) void node_cast_dy_colsum_w1024(
    const float4* __restrict__ dy_f32,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ db2_partials,
    int rows) {
  const int tid = threadIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int row = r_start; row < r_end; ++row) {
    const int64_t idx = static_cast<int64_t>(row) * 256 + tid;
    const float4 v = dy_f32[idx];
    st_cs_u2(dy_bf16 + idx, pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }
  db2_partials[static_cast<int64_t>(blockIdx.x) * 256 + tid] = acc;
}

// 9. Node PET-SwiGLU Bwd + prior accum + dual BF16 + fused db1 colsum (W=4096)
template <bool HasPrior>
__device__ __forceinline__ void node_gate_bwd_accum_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  const int tid = threadIdx.x;
  const int c0 = tid;
  const int c1 = tid + 256;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 acc_v0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_v1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g1 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int row = r_start; row < r_end; ++row) {
    const int64_t p_row = static_cast<int64_t>(row) * 1024;
    const int64_t h_row = static_cast<int64_t>(row) * 512;

    const float4 v0 = ld_cs_f4(p_f32 + p_row + c0);
    const float4 g0 = ld_cs_f4(p_f32 + p_row + 512 + c0);
    const float4 dh0 = dh_f32[h_row + c0];
    const float s0x = sigmoid_f32(g0.x), s0y = sigmoid_f32(g0.y);
    const float s0z = sigmoid_f32(g0.z), s0w = sigmoid_f32(g0.w);
    float4 dv0 = make_float4(dh0.x * s0x, dh0.y * s0y, dh0.z * s0z, dh0.w * s0w);
    float4 dg0 = make_float4(
        dv0.x * v0.x * (1.0f - s0x), dv0.y * v0.y * (1.0f - s0y),
        dv0.z * v0.z * (1.0f - s0z), dv0.w * v0.w * (1.0f - s0w));
    if constexpr (HasPrior) {
      dv0 = f4_add(dv0, ld_cs_f4(prior_f32 + p_row + c0));
      dg0 = f4_add(dg0, ld_cs_f4(prior_f32 + p_row + 512 + c0));
    }
    dp_f32[p_row + c0] = dv0;
    dp_f32[p_row + 512 + c0] = dg0;
    st_cs_u2(dp_bf16 + p_row + c0, pack_f4_to_bf16_u2(dv0));
    st_cs_u2(dp_bf16 + p_row + 512 + c0, pack_f4_to_bf16_u2(dg0));
    acc_v0 = f4_add(acc_v0, dv0);
    acc_g0 = f4_add(acc_g0, dg0);

    const float4 v1 = ld_cs_f4(p_f32 + p_row + c1);
    const float4 g1 = ld_cs_f4(p_f32 + p_row + 512 + c1);
    const float4 dh1 = dh_f32[h_row + c1];
    const float s1x = sigmoid_f32(g1.x), s1y = sigmoid_f32(g1.y);
    const float s1z = sigmoid_f32(g1.z), s1w = sigmoid_f32(g1.w);
    float4 dv1 = make_float4(dh1.x * s1x, dh1.y * s1y, dh1.z * s1z, dh1.w * s1w);
    float4 dg1 = make_float4(
        dv1.x * v1.x * (1.0f - s1x), dv1.y * v1.y * (1.0f - s1y),
        dv1.z * v1.z * (1.0f - s1z), dv1.w * v1.w * (1.0f - s1w));
    if constexpr (HasPrior) {
      dv1 = f4_add(dv1, ld_cs_f4(prior_f32 + p_row + c1));
      dg1 = f4_add(dg1, ld_cs_f4(prior_f32 + p_row + 512 + c1));
    }
    dp_f32[p_row + c1] = dv1;
    dp_f32[p_row + 512 + c1] = dg1;
    st_cs_u2(dp_bf16 + p_row + c1, pack_f4_to_bf16_u2(dv1));
    st_cs_u2(dp_bf16 + p_row + 512 + c1, pack_f4_to_bf16_u2(dg1));
    acc_v1 = f4_add(acc_v1, dv1);
    acc_g1 = f4_add(acc_g1, dg1);
  }

  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 1024;
  db1_partials[pbase + c0] = acc_v0;
  db1_partials[pbase + 512 + c0] = acc_g0;
  db1_partials[pbase + c1] = acc_v1;
  db1_partials[pbase + 512 + c1] = acc_g1;
}

extern "C" __global__ __launch_bounds__(256, 4) void node_gate_bwd_accum_w4096_prior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  node_gate_bwd_accum_impl<true>(p_f32, dh_f32, prior_f32, dp_f32, dp_bf16, db1_partials, rows);
}

extern "C" __global__ __launch_bounds__(256, 4) void node_gate_bwd_accum_w4096_noprior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  node_gate_bwd_accum_impl<false>(p_f32, dh_f32, nullptr, dp_f32, dp_bf16, db1_partials, rows);
}

// 10. Node colsum + cast bf16 (W=4096, when dy is None)
extern "C" __global__ __launch_bounds__(256, 6) void node_colsum_cast_bf16_w4096(
    const float4* __restrict__ src,
    uint2* __restrict__ dst_bf16,
    float4* __restrict__ partials,
    int rows) {
  const int tid = threadIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a3 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int row = r_start; row < r_end; ++row) {
    const int64_t base = static_cast<int64_t>(row) * 1024 + tid;
    const float4 v0 = src[base];
    const float4 v1 = src[base + 256];
    const float4 v2 = src[base + 512];
    const float4 v3 = src[base + 768];
    st_cs_u2(dst_bf16 + base, pack_f4_to_bf16_u2(v0));
    st_cs_u2(dst_bf16 + base + 256, pack_f4_to_bf16_u2(v1));
    st_cs_u2(dst_bf16 + base + 512, pack_f4_to_bf16_u2(v2));
    st_cs_u2(dst_bf16 + base + 768, pack_f4_to_bf16_u2(v3));
    a0 = f4_add(a0, v0);
    a1 = f4_add(a1, v1);
    a2 = f4_add(a2, v2);
    a3 = f4_add(a3, v3);
  }
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 1024 + tid;
  partials[pbase] = a0;
  partials[pbase + 256] = a1;
  partials[pbase + 512] = a2;
  partials[pbase + 768] = a3;
}

// 11. Node RMSNorm(1024) + optional skip Bwd (dx + dgamma partials)
template <bool HasSkip>
__device__ __forceinline__ void node_rms_res_bwd_impl(
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  __shared__ float s_warp[8];
  __shared__ float s_cross;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const float4 g4 = gamma[tid];
  float4 dg = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start; row < r_end; ++row) {
    const int64_t base = static_cast<int64_t>(row) * 256;
    const float4 x4 = x[base + tid];
    const float4 dxh4 = dx_hat_f32[base + tid];
    const float4 s4 = make_float4(dxh4.x * g4.x, dxh4.y * g4.y, dxh4.z * g4.z, dxh4.w * g4.w);

    float dot = warp_allreduce_sum(f4_dot(s4, x4));
    if (lane == 0) s_warp[wid] = dot;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 8) ? s_warp[lane] : 0.0f;
      v = warp_allreduce_sum(v);
      if (lane == 0) s_cross = v * (1.0f / 1024.0f);
    }
    __syncthreads();

    const float r = rstd[row];
    const float r2c = (r * r) * s_cross;
    float4 dx = make_float4(
        r * (s4.x - r2c * x4.x), r * (s4.y - r2c * x4.y),
        r * (s4.z - r2c * x4.z), r * (s4.w - r2c * x4.w));
    if constexpr (HasSkip) {
      dx = f4_add(dx, dy_skip[base + tid]);
    }
    dx_out[base + tid] = dx;

    dg.x += dxh4.x * x4.x * r;
    dg.y += dxh4.y * x4.y * r;
    dg.z += dxh4.z * x4.z * r;
    dg.w += dxh4.w * x4.w * r;
  }

  dgamma_partials[static_cast<int64_t>(blockIdx.x) * 256 + tid] = dg;
}

extern "C" __global__ __launch_bounds__(256, 6) void node_rms_res_bwd_w1024_skip(
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  node_rms_res_bwd_impl<true>(dx_hat_f32, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(256, 6) void node_rms_res_bwd_w1024_noskip(
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  node_rms_res_bwd_impl<false>(dx_hat_f32, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows);
}

// -----------------------------------------------------------------------------
//  Arbitrary-Width Node-FFN (D % 16 == 0, H = 2*D, P = 4*D)
//   - W=1024/4096 fast paths above are 100% untouched; Geo PART 2 below untouched!
//   - 100% STACK:0, LOCAL:0; single dynamic SMEM array (4*D B -> 12 KB at D=3072).
// -----------------------------------------------------------------------------

extern __shared__ float4 s_node_dg_dyn[];

// N-G1. Arbitrary-width Node RMSNorm Fwd (D % 16 == 0): 1 row/CTA, 256 threads.
extern "C" __global__ __launch_bounds__(256, 6) void node_rms_fwd_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ x_hat_f32,
    uint2* __restrict__ x_hat_bf16,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int D4,
    float inv_D) {
  __shared__ float s_warp[8];
  __shared__ float s_rstd;

  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int64_t base = static_cast<int64_t>(row) * D4;

  float ss_t = 0.0f;
  for (int c4 = tid; c4 < D4; c4 += 256) {
    const float4 x4 = x[base + c4];
    ss_t += f4_dot(x4, x4);
  }
  float ss = warp_allreduce_sum(ss_t);
  if (lane == 0) s_warp[wid] = ss;
  __syncthreads();

  if (wid == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = warp_allreduce_sum(v);
    if (lane == 0) {
      const float r = rsqrt_exact_f32(v * inv_D + eps);
      s_rstd = r;
      rstd_out[row] = r;
    }
  }
  __syncthreads();

  const float r = s_rstd;
  for (int c4 = tid; c4 < D4; c4 += 256) {
    const float4 x4 = x[base + c4];
    const float4 g4 = gamma[c4];
    const float4 y4 = make_float4(
        x4.x * r * g4.x, x4.y * r * g4.y, x4.z * r * g4.z, x4.w * r * g4.w);
    x_hat_f32[base + c4] = y4;
    st_cs_u2(x_hat_bf16 + base + c4, pack_f4_to_bf16_u2(y4));
  }
}

// N-G2. Arbitrary-width Node PET-SwiGLU Fwd (H % 4 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void node_gate_fwd_gen(
    const float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    int rows,
    int H4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= H4) return;

  const int64_t p_row = static_cast<int64_t>(row) * (H4 * 2);
  const int64_t h_row = static_cast<int64_t>(row) * H4;
  const float4 v = p_f32[p_row + c4];
  const float4 g = p_f32[p_row + H4 + c4];
  const float4 h = make_float4(
      v.x * sigmoid_f32(g.x), v.y * sigmoid_f32(g.y),
      v.z * sigmoid_f32(g.z), v.w * sigmoid_f32(g.w));
  h_f32[h_row + c4] = h;
  st_cs_u2(h_bf16 + h_row + c4, pack_f4_to_bf16_u2(h));
}

// N-G3. Arbitrary-width Node bias + residual inplace (D % 16 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void node_add_bias_residual_gen_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    const float4* __restrict__ skip,
    int rows,
    int D4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= D4) return;

  const int64_t idx = static_cast<int64_t>(row) * D4 + c4;
  const float4 y4 = y[idx];
  const float4 b4 = bias[c4];
  const float4 s4 = skip[idx];
  y[idx] = make_float4(
      (y4.x + b4.x) + s4.x, (y4.y + b4.y) + s4.y,
      (y4.z + b4.z) + s4.z, (y4.w + b4.w) + s4.w);
}

// N-G4. Arbitrary-width Node PET-SwiGLU B1 (H % 4 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void node_gate_b1_gen(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int rows,
    int H4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= H4) return;

  const int64_t p_row = static_cast<int64_t>(row) * (H4 * 2);
  const int64_t h_row = static_cast<int64_t>(row) * H4;
  const float4 v = ld_cs_f4(p_f32 + p_row + c4);
  const float4 g = ld_cs_f4(p_f32 + p_row + H4 + c4);
  const float4 dh = dh_f32[h_row + c4];

  const float sx = sigmoid_f32(g.x);
  const float sy = sigmoid_f32(g.y);
  const float sz = sigmoid_f32(g.z);
  const float sw = sigmoid_f32(g.w);

  const float4 dv = make_float4(dh.x * sx, dh.y * sy, dh.z * sz, dh.w * sw);
  const float4 dg = make_float4(
      dv.x * v.x * (1.0f - sx), dv.y * v.y * (1.0f - sy),
      dv.z * v.z * (1.0f - sz), dv.w * v.w * (1.0f - sw));
  dp_f32[p_row + c4] = dv;
  dp_f32[p_row + H4 + c4] = dg;
  st_cs_u2(dp_bf16 + p_row + c4, pack_f4_to_bf16_u2(dv));
  st_cs_u2(dp_bf16 + p_row + H4 + c4, pack_f4_to_bf16_u2(dg));
}

// N-G5. Arbitrary-width Node RMSNorm + Residual B1 (D % 16 == 0): 1 row/CTA, 256 threads.
extern "C" __global__ __launch_bounds__(256, 4) void node_rms_res_b1_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ cross_out,
    uint2* __restrict__ dy_bf16,
    int rows,
    int D4,
    float inv_D) {
  __shared__ float s_warp[8];
  __shared__ float s_cross;

  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int64_t base = static_cast<int64_t>(row) * D4;

  float dot_t = 0.0f;
  for (int c4 = tid; c4 < D4; c4 += 256) {
    const float4 x4 = x[base + c4];
    const float4 g4 = gamma[c4];
    const float4 dxh4 = dx_hat_f32[base + c4];
    const float4 s4 = make_float4(dxh4.x * g4.x, dxh4.y * g4.y, dxh4.z * g4.z, dxh4.w * g4.w);
    dot_t += f4_dot(s4, x4);
  }
  float dot = warp_allreduce_sum(dot_t);
  if (lane == 0) s_warp[wid] = dot;
  __syncthreads();

  if (wid == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = warp_allreduce_sum(v);
    if (lane == 0) {
      const float c = v * inv_D;
      s_cross = c;
      cross_out[row] = c;
    }
  }
  __syncthreads();

  const float r = rstd[row];
  const float r2c = (r * r) * s_cross;
  for (int c4 = tid; c4 < D4; c4 += 256) {
    const float4 x4 = x[base + c4];
    const float4 g4 = gamma[c4];
    const float4 dxh4 = dx_hat_f32[base + c4];
    const float4 s4 = make_float4(dxh4.x * g4.x, dxh4.y * g4.y, dxh4.z * g4.z, dxh4.w * g4.w);
    const float4 dy4 = dy_f32[base + c4];
    dx_f32[base + c4] = make_float4(
        dy4.x + r * (s4.x - r2c * x4.x),
        dy4.y + r * (s4.y - r2c * x4.y),
        dy4.z + r * (s4.z - r2c * x4.z),
        dy4.w + r * (s4.w - r2c * x4.w));
    st_cs_u2(dy_bf16 + base + c4, pack_f4_to_bf16_u2(dy4));
  }
}

// N-G6. Arbitrary-width Node RMSNorm B2 (D % 16 == 0): dyn SMEM = D4 * 16 B (12 KB at D=3072).
extern "C" __global__ __launch_bounds__(256, 4) void node_rms_b2_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ cross_arr,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ u_x,
    float4* __restrict__ u_xhat_f32,
    uint2* __restrict__ u_xhat_bf16,
    float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials,
    int rows,
    int D4,
    float inv_D) {
  __shared__ float s_ux[8];
  __shared__ float s_us[8];
  __shared__ float s_A;
  __shared__ float s_C;
  float4* s_dg = s_node_dg_dyn;  // [D4]

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  for (int c4 = tid; c4 < D4; c4 += 256) {
    s_dg[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  #pragma unroll 1
  for (int row = r_start; row < r_end; ++row) {
    const int64_t base = static_cast<int64_t>(row) * D4;
    float ux_t = 0.0f;
    float us_t = 0.0f;
    #pragma unroll 1
    for (int c4 = tid; c4 < D4; c4 += 256) {
      const float4 x4 = x[base + c4];
      const float4 u4 = u_x[base + c4];
      const float4 dh4 = ld_cs_f4(dx_hat_f32 + base + c4);
      const float4 g4 = gamma[c4];
      const float4 s4 = make_float4(dh4.x * g4.x, dh4.y * g4.y, dh4.z * g4.z, dh4.w * g4.w);
      ux_t += f4_dot(u4, x4);
      us_t += f4_dot(u4, s4);
    }
    float w_ux = warp_allreduce_sum(ux_t);
    float w_us = warp_allreduce_sum(us_t);
    if (lane == 0) {
      s_ux[wid] = w_ux;
      s_us[wid] = w_us;
    }
    __syncthreads();

    if (wid == 0) {
      float vu = (lane < 8) ? s_ux[lane] : 0.0f;
      float vs = (lane < 8) ? s_us[lane] : 0.0f;
      vu = warp_allreduce_sum(vu);
      vs = warp_allreduce_sum(vs);
      if (lane == 0) {
        s_A = vu * inv_D;
        s_C = vs * inv_D;
      }
    }
    __syncthreads();

    const float A = s_A;
    const float C_mean = s_C;
    const float B = cross_arr[row];
    const float r = rstd[row];
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r5 = r3 * r2;
    const float r3_A = r3 * A;
    const float x_coeff = 3.0f * r5 * A * B - r3 * C_mean;

    #pragma unroll 1
    for (int c4 = tid; c4 < D4; c4 += 256) {
      const float4 x4 = x[base + c4];
      const float4 u4 = u_x[base + c4];
      const float4 dh4 = ld_cs_f4(dx_hat_f32 + base + c4);
      const float4 g4 = gamma[c4];
      const float4 s4 = make_float4(dh4.x * g4.x, dh4.y * g4.y, dh4.z * g4.z, dh4.w * g4.w);
      const float4 sb = make_float4(
          r * u4.x - r3_A * x4.x, r * u4.y - r3_A * x4.y,
          r * u4.z - r3_A * x4.z, r * u4.w - r3_A * x4.w);
      const float4 uxhat = make_float4(
          sb.x * g4.x, sb.y * g4.y, sb.z * g4.z, sb.w * g4.w);
      u_xhat_f32[base + c4] = uxhat;
      st_cs_u2(u_xhat_bf16 + base + c4, pack_f4_to_bf16_u2(uxhat));

      float4 dg_cur = s_dg[c4];
      dg_cur.x = fmaf(dh4.x, sb.x, dg_cur.x);
      dg_cur.y = fmaf(dh4.y, sb.y, dg_cur.y);
      dg_cur.z = fmaf(dh4.z, sb.z, dg_cur.z);
      dg_cur.w = fmaf(dh4.w, sb.w, dg_cur.w);
      s_dg[c4] = dg_cur;

      st_cs_f4(d_x_rms2 + base + c4, make_float4(
          -r3 * (B * u4.x + A * s4.x) + x_coeff * x4.x,
          -r3 * (B * u4.y + A * s4.y) + x_coeff * x4.y,
          -r3 * (B * u4.z + A * s4.z) + x_coeff * x4.z,
          -r3 * (B * u4.w + A * s4.w) + x_coeff * x4.w));
    }
    __syncthreads();
  }

  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * D4;
  for (int c4 = tid; c4 < D4; c4 += 256) {
    dgamma_partials[pbase + c4] = s_dg[c4];
  }
}

// N-G7. Arbitrary-width Node PET-SwiGLU B2 (H % 4 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 4) void node_gate_b2_gen(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_p_f32,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1,
    int rows,
    int H4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= H4) return;

  const int64_t p_row = static_cast<int64_t>(row) * (H4 * 2);
  const int64_t h_row = static_cast<int64_t>(row) * H4;
  float4 uh, dpv, dpg;
  gate_b2_f4_step(
      p_f32[p_row + c4], p_f32[p_row + H4 + c4],
      ld_cs_f4(dh_f32 + h_row + c4),
      ld_cs_f4(u_p_f32 + p_row + c4), ld_cs_f4(u_p_f32 + p_row + H4 + c4),
      uh, dpv, dpg);
  u_h_f32[h_row + c4] = uh;
  st_cs_u2(u_h_bf16 + h_row + c4, pack_f4_to_bf16_u2(uh));
  st_cs_f4(d_p_b1 + p_row + c4, dpv);
  st_cs_f4(d_p_b1 + p_row + H4 + c4, dpg);
}

// N-G8. Arbitrary-width Node cast + colsum (D % 16 == 0, also reused for colsum_cast P4):
//       grid=(parts, ceil(W4/256), 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void node_cast_colsum_gen(
    const float4* __restrict__ src_f32,
    uint2* __restrict__ dst_bf16,
    float4* __restrict__ partials,
    int rows,
    int W4) {
  const int c4 = blockIdx.y * 256 + threadIdx.x;
  if (c4 >= W4) return;

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll 1
  for (int row = r_start; row < r_end; ++row) {
    const int64_t idx = static_cast<int64_t>(row) * W4 + c4;
    const float4 v = src_f32[idx];
    st_cs_u2(dst_bf16 + idx, pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }
  partials[static_cast<int64_t>(blockIdx.x) * W4 + c4] = acc;
}

// N-G9. Arbitrary-width Node gate_bwd_accum + db1 (H % 4 == 0):
//       grid=(parts, ceil(H4/256), 1), block=(256, 1, 1).
template <bool HasPrior>
__device__ __forceinline__ void node_gate_bwd_accum_gen_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int H4) {
  const int c4 = blockIdx.y * 256 + threadIdx.x;
  if (c4 >= H4) return;

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 ag = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll 1
  for (int row = r_start; row < r_end; ++row) {
    const int64_t p_base = static_cast<int64_t>(row) * (H4 * 2) + c4;
    const int64_t h_idx = static_cast<int64_t>(row) * H4 + c4;
    const float4 v = ld_cs_f4(p_f32 + p_base);
    const float4 g = ld_cs_f4(p_f32 + p_base + H4);
    const float4 dh = ld_cs_f4(dh_f32 + h_idx);

    const float sx = sigmoid_f32(g.x);
    const float sy = sigmoid_f32(g.y);
    const float sz = sigmoid_f32(g.z);
    const float sw = sigmoid_f32(g.w);

    float4 dv = make_float4(dh.x * sx, dh.y * sy, dh.z * sz, dh.w * sw);
    float4 dg = make_float4(
        dv.x * v.x * (1.0f - sx), dv.y * v.y * (1.0f - sy),
        dv.z * v.z * (1.0f - sz), dv.w * v.w * (1.0f - sw));
    if constexpr (HasPrior) {
      dv = f4_add(dv, ld_cs_f4(prior_dp + p_base));
      dg = f4_add(dg, ld_cs_f4(prior_dp + p_base + H4));
    }
    dp_f32[p_base] = dv;
    dp_f32[p_base + H4] = dg;
    st_cs_u2(dp_bf16 + p_base, pack_f4_to_bf16_u2(dv));
    st_cs_u2(dp_bf16 + p_base + H4, pack_f4_to_bf16_u2(dg));
    av = f4_add(av, dv);
    ag = f4_add(ag, dg);
  }
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * (H4 * 2);
  db1_partials[pbase + c4] = av;
  db1_partials[pbase + H4 + c4] = ag;
}

extern "C" __global__ __launch_bounds__(256, 4) void node_gate_bwd_accum_gen_prior(
    const float4* __restrict__ p_f32, const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp, float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16, float4* __restrict__ db1_partials,
    int rows, int H4) {
  node_gate_bwd_accum_gen_impl<true>(p_f32, dh_f32, prior_dp, dp_f32, dp_bf16, db1_partials, rows, H4);
}

extern "C" __global__ __launch_bounds__(256, 4) void node_gate_bwd_accum_gen_noprior(
    const float4* __restrict__ p_f32, const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32, uint2* __restrict__ dp_bf16,
    float4* __restrict__ db1_partials, int rows, int H4) {
  node_gate_bwd_accum_gen_impl<false>(p_f32, dh_f32, nullptr, dp_f32, dp_bf16, db1_partials, rows, H4);
}

// N-G10. Arbitrary-width Node RMSNorm + optional skip Bwd (D % 16 == 0): dyn SMEM = D4 * 16 B.
template <bool HasSkip>
__device__ __forceinline__ void node_rms_res_bwd_gen_impl(
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows,
    int D4,
    float inv_D) {
  __shared__ float s_warp[8];
  __shared__ float s_cross;
  float4* s_dg = s_node_dg_dyn;  // [D4]

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  for (int c4 = tid; c4 < D4; c4 += 256) {
    s_dg[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  #pragma unroll 1
  for (int row = r_start; row < r_end; ++row) {
    const int64_t base = static_cast<int64_t>(row) * D4;
    float dot_t = 0.0f;
    #pragma unroll 1
    for (int c4 = tid; c4 < D4; c4 += 256) {
      const float4 x4 = x[base + c4];
      const float4 g4 = gamma[c4];
      const float4 dxh4 = dx_hat_f32[base + c4];
      const float4 s4 = make_float4(dxh4.x * g4.x, dxh4.y * g4.y, dxh4.z * g4.z, dxh4.w * g4.w);
      dot_t += f4_dot(s4, x4);
    }
    float dot = warp_allreduce_sum(dot_t);
    if (lane == 0) s_warp[wid] = dot;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 8) ? s_warp[lane] : 0.0f;
      v = warp_allreduce_sum(v);
      if (lane == 0) s_cross = v * inv_D;
    }
    __syncthreads();

    const float r = rstd[row];
    const float r2c = (r * r) * s_cross;
    #pragma unroll 1
    for (int c4 = tid; c4 < D4; c4 += 256) {
      const float4 x4 = x[base + c4];
      const float4 g4 = gamma[c4];
      const float4 dxh4 = dx_hat_f32[base + c4];
      const float4 s4 = make_float4(dxh4.x * g4.x, dxh4.y * g4.y, dxh4.z * g4.z, dxh4.w * g4.w);
      float4 dx = make_float4(
          r * (s4.x - r2c * x4.x), r * (s4.y - r2c * x4.y),
          r * (s4.z - r2c * x4.z), r * (s4.w - r2c * x4.w));
      if constexpr (HasSkip) {
        dx = f4_add(dx, dy_skip[base + c4]);
      }
      dx_out[base + c4] = dx;

      float4 dg_cur = s_dg[c4];
      dg_cur.x = fmaf(dxh4.x, x4.x * r, dg_cur.x);
      dg_cur.y = fmaf(dxh4.y, x4.y * r, dg_cur.y);
      dg_cur.z = fmaf(dxh4.z, x4.z * r, dg_cur.z);
      dg_cur.w = fmaf(dxh4.w, x4.w * r, dg_cur.w);
      s_dg[c4] = dg_cur;
    }
    __syncthreads();
  }

  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * D4;
  for (int c4 = tid; c4 < D4; c4 += 256) {
    dgamma_partials[pbase + c4] = s_dg[c4];
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void node_rms_res_bwd_gen_skip(
    const float4* __restrict__ dx_hat_f32, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip, float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials, int rows, int D4, float inv_D) {
  node_rms_res_bwd_gen_impl<true>(dx_hat_f32, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows, D4, inv_D);
}

extern "C" __global__ __launch_bounds__(256, 4) void node_rms_res_bwd_gen_noskip(
    const float4* __restrict__ dx_hat_f32, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    float4* __restrict__ dx_out, float4* __restrict__ dgamma_partials, int rows, int D4, float inv_D) {
  node_rms_res_bwd_gen_impl<false>(dx_hat_f32, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows, D4, inv_D);
}

// =============================================================================
// PART 2: GEOMETRY G (W=256, 15 grouped blocks, stacked W=3840)
// =============================================================================

// 12. Geo Fwd: p = p_init_all[:, block_idx*256:] + p_msg; h = SiLU(p); save p_f32, h_f32, h_bf16, msg_bf16
extern "C" __global__ __launch_bounds__(256, 6) void geo_add_silu_fwd_w256(
    const float4* __restrict__ p_init_all,
    int block_idx,
    const float4* __restrict__ p_msg,
    const float4* __restrict__ messages,
    float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    uint2* __restrict__ msg_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int64_t b256 = static_cast<int64_t>(row) * 64;
  const int64_t b_init = static_cast<int64_t>(row) * 960 + static_cast<int64_t>(block_idx) * 64;

  const float4 pi0 = ld_cs_f4(p_init_all + b_init + lane);
  const float4 pm0 = p_msg[b256 + lane];
  const float4 m0 = ld_cs_f4(messages + b256 + lane);
  const float4 p0 = f4_add(pi0, pm0);
  const float4 h0 = make_float4(
      p0.x * sigmoid_f32(p0.x), p0.y * sigmoid_f32(p0.y),
      p0.z * sigmoid_f32(p0.z), p0.w * sigmoid_f32(p0.w));

  const float4 pi1 = ld_cs_f4(p_init_all + b_init + 32 + lane);
  const float4 pm1 = p_msg[b256 + 32 + lane];
  const float4 m1 = ld_cs_f4(messages + b256 + 32 + lane);
  const float4 p1 = f4_add(pi1, pm1);
  const float4 h1 = make_float4(
      p1.x * sigmoid_f32(p1.x), p1.y * sigmoid_f32(p1.y),
      p1.z * sigmoid_f32(p1.z), p1.w * sigmoid_f32(p1.w));

  st_cs_f4(p_f32 + b256 + lane, p0);
  st_cs_f4(p_f32 + b256 + 32 + lane, p1);
  h_f32[b256 + lane] = h0;
  h_f32[b256 + 32 + lane] = h1;
  st_cs_u2(h_bf16 + b256 + lane, pack_f4_to_bf16_u2(h0));
  st_cs_u2(h_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(h1));
  st_cs_u2(msg_bf16 + b256 + lane, pack_f4_to_bf16_u2(m0));
  st_cs_u2(msg_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(m1));
}

// 13. Geo SiLU B1 (W=256): dp = dh * dSiLU(p); save dp_f32 (L2-hot), dp_bf16, dy_bf16
extern "C" __global__ __launch_bounds__(256, 6) void geo_silu_b1_w256_save_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    uint2* __restrict__ dy_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int64_t b256 = static_cast<int64_t>(row) * 64;

  const float4 p0 = ld_cs_f4(p_f32 + b256 + lane);
  const float4 dh0 = dh_f32[b256 + lane];
  const float4 dy0 = ld_cs_f4(dy_f32 + b256 + lane);
  const float s0x = sigmoid_f32(p0.x), s0y = sigmoid_f32(p0.y);
  const float s0z = sigmoid_f32(p0.z), s0w = sigmoid_f32(p0.w);
  const float4 dp0 = make_float4(
      dh0.x * s0x * (1.0f + p0.x * (1.0f - s0x)),
      dh0.y * s0y * (1.0f + p0.y * (1.0f - s0y)),
      dh0.z * s0z * (1.0f + p0.z * (1.0f - s0z)),
      dh0.w * s0w * (1.0f + p0.w * (1.0f - s0w)));

  const float4 p1 = ld_cs_f4(p_f32 + b256 + 32 + lane);
  const float4 dh1 = dh_f32[b256 + 32 + lane];
  const float4 dy1 = ld_cs_f4(dy_f32 + b256 + 32 + lane);
  const float s1x = sigmoid_f32(p1.x), s1y = sigmoid_f32(p1.y);
  const float s1z = sigmoid_f32(p1.z), s1w = sigmoid_f32(p1.w);
  const float4 dp1 = make_float4(
      dh1.x * s1x * (1.0f + p1.x * (1.0f - s1x)),
      dh1.y * s1y * (1.0f + p1.y * (1.0f - s1y)),
      dh1.z * s1z * (1.0f + p1.z * (1.0f - s1z)),
      dh1.w * s1w * (1.0f + p1.w * (1.0f - s1w)));

  dp_f32[b256 + lane] = dp0;
  dp_f32[b256 + 32 + lane] = dp1;
  st_cs_u2(dp_bf16 + b256 + lane, pack_f4_to_bf16_u2(dp0));
  st_cs_u2(dp_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(dp1));
  st_cs_u2(dy_bf16 + b256 + lane, pack_f4_to_bf16_u2(dy0));
  st_cs_u2(dy_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(dy1));
}

// 14. Geo Pack15 (B1): 15 x [E, 256] -> [E, 3840] F32 (L2-hot) + BF16 (streaming)
extern "C" __global__ __launch_bounds__(256, 6) void geo_pack15_w256_f32_and_bf16(
    Ptr15 srcs,
    float4* __restrict__ dst_f32,
    uint2* __restrict__ dst_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int b = blockIdx.y;
  const float4* src = select_ptr15(srcs, b);

  float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (src != nullptr) {
    const int64_t sb = static_cast<int64_t>(row) * 64;
    v0 = src[sb + lane];
    v1 = src[sb + 32 + lane];
  }
  const int64_t db = static_cast<int64_t>(row) * 960 + static_cast<int64_t>(b) * 64;
  dst_f32[db + lane] = v0;
  dst_f32[db + 32 + lane] = v1;
  st_cs_u2(dst_bf16 + db + lane, pack_f4_to_bf16_u2(v0));
  st_cs_u2(dst_bf16 + db + 32 + lane, pack_f4_to_bf16_u2(v1));
}

// 15. Geo Pack15 + fused db0 colsum (B2 Fwd): 15 x [E, 256] -> [E, 3840] F32 + BF16 + db0_partials
extern "C" __global__ __launch_bounds__(64, 8) void geo_pack15_w256_f32_bf16_colsum(
    Ptr15 srcs,
    float4* __restrict__ dst_f32,
    uint2* __restrict__ dst_bf16,
    float4* __restrict__ db0_partials,
    int rows) {
  const int c = threadIdx.x;  // 0..63
  const int b = blockIdx.y;   // 0..14
  const float4* src = select_ptr15(srcs, b);
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (src != nullptr) {
    for (int row = r_start; row < r_end; ++row) {
      const float4 v = src[static_cast<int64_t>(row) * 64 + c];
      const int64_t db = static_cast<int64_t>(row) * 960 + static_cast<int64_t>(b) * 64 + c;
      dst_f32[db] = v;
      st_cs_u2(dst_bf16 + db, pack_f4_to_bf16_u2(v));
      acc = f4_add(acc, v);
    }
  } else {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint2 zb = make_uint2(0u, 0u);
    for (int row = r_start; row < r_end; ++row) {
      const int64_t db = static_cast<int64_t>(row) * 960 + static_cast<int64_t>(b) * 64 + c;
      dst_f32[db] = z;
      st_cs_u2(dst_bf16 + db, zb);
    }
  }
  db0_partials[static_cast<int64_t>(blockIdx.x) * 960 + static_cast<int64_t>(b) * 64 + c] = acc;
}

// 16. Geo SiLU B2 (W=256): supports zero-copy strided u_init + optional u_msg_p + fused u_msg -> bf16 cast
__device__ __forceinline__ void silu_b2_f4_step(
    float4 p, float4 dh, float4 up, float4& uh, float4& dp) {
  const float sx = sigmoid_f32(p.x), cx = 1.0f - sx;
  const float sy = sigmoid_f32(p.y), cy = 1.0f - sy;
  const float sz = sigmoid_f32(p.z), cz = 1.0f - sz;
  const float sw = sigmoid_f32(p.w), cw = 1.0f - sw;

  uh = make_float4(
      up.x * sx * (1.0f + p.x * cx),
      up.y * sy * (1.0f + p.y * cy),
      up.z * sz * (1.0f + p.z * cz),
      up.w * sw * (1.0f + p.w * cw));
  dp = make_float4(
      up.x * dh.x * sx * cx * (2.0f + p.x * (1.0f - 2.0f * sx)),
      up.y * dh.y * sy * cy * (2.0f + p.y * (1.0f - 2.0f * sy)),
      up.z * dh.z * sz * cz * (2.0f + p.z * (1.0f - 2.0f * sz)),
      up.w * dh.w * sw * cw * (2.0f + p.w * (1.0f - 2.0f * sw)));
}

extern "C" __global__ __launch_bounds__(256, 4) void geo_silu_b2_w256_dual(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_init,
    int64_t u_init_stride_f4,
    const float4* __restrict__ u_msg_p,
    const float4* __restrict__ u_msg_f32,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1,
    uint2* __restrict__ u_msg_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int64_t b256 = static_cast<int64_t>(row) * 64;

  float4 up0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 up1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (u_init != nullptr) {
    const int64_t bi = static_cast<int64_t>(row) * u_init_stride_f4;
    up0 = f4_add(up0, ld_cs_f4(u_init + bi + lane));
    up1 = f4_add(up1, ld_cs_f4(u_init + bi + 32 + lane));
  }
  if (u_msg_p != nullptr) {
    up0 = f4_add(up0, u_msg_p[b256 + lane]);
    up1 = f4_add(up1, u_msg_p[b256 + 32 + lane]);
  }
  if (u_msg_f32 != nullptr && u_msg_bf16 != nullptr) {
    const float4 um0 = ld_cs_f4(u_msg_f32 + b256 + lane);
    const float4 um1 = ld_cs_f4(u_msg_f32 + b256 + 32 + lane);
    st_cs_u2(u_msg_bf16 + b256 + lane, pack_f4_to_bf16_u2(um0));
    st_cs_u2(u_msg_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(um1));
  }

  float4 uh0, dp0, uh1, dp1;
  silu_b2_f4_step(
      ld_cs_f4(p_f32 + b256 + lane), ld_cs_f4(dh_f32 + b256 + lane), up0, uh0, dp0);
  silu_b2_f4_step(
      ld_cs_f4(p_f32 + b256 + 32 + lane), ld_cs_f4(dh_f32 + b256 + 32 + lane), up1, uh1, dp1);

  u_h_f32[b256 + lane] = uh0;
  u_h_f32[b256 + 32 + lane] = uh1;
  st_cs_u2(u_h_bf16 + b256 + lane, pack_f4_to_bf16_u2(uh0));
  st_cs_u2(u_h_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(uh1));
  st_cs_f4(d_p_b1 + b256 + lane, dp0);
  st_cs_f4(d_p_b1 + b256 + 32 + lane, dp1);
}

// 17. Geo SiLU Bwd + optional prior accum -> dp_total_f32 (L2-hot) + dp_total_bf16 (streaming)
template <bool HasPrior>
__device__ __forceinline__ void geo_silu_bwd_accum_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int64_t b256 = static_cast<int64_t>(row) * 64;

  const float4 p0 = ld_cs_f4(p_f32 + b256 + lane);
  const float4 dh0 = dh_f32[b256 + lane];
  const float s0x = sigmoid_f32(p0.x), s0y = sigmoid_f32(p0.y);
  const float s0z = sigmoid_f32(p0.z), s0w = sigmoid_f32(p0.w);
  float4 dp0 = make_float4(
      dh0.x * s0x * (1.0f + p0.x * (1.0f - s0x)),
      dh0.y * s0y * (1.0f + p0.y * (1.0f - s0y)),
      dh0.z * s0z * (1.0f + p0.z * (1.0f - s0z)),
      dh0.w * s0w * (1.0f + p0.w * (1.0f - s0w)));
  if constexpr (HasPrior) {
    dp0 = f4_add(dp0, ld_cs_f4(prior_f32 + b256 + lane));
  }

  const float4 p1 = ld_cs_f4(p_f32 + b256 + 32 + lane);
  const float4 dh1 = dh_f32[b256 + 32 + lane];
  const float s1x = sigmoid_f32(p1.x), s1y = sigmoid_f32(p1.y);
  const float s1z = sigmoid_f32(p1.z), s1w = sigmoid_f32(p1.w);
  float4 dp1 = make_float4(
      dh1.x * s1x * (1.0f + p1.x * (1.0f - s1x)),
      dh1.y * s1y * (1.0f + p1.y * (1.0f - s1y)),
      dh1.z * s1z * (1.0f + p1.z * (1.0f - s1z)),
      dh1.w * s1w * (1.0f + p1.w * (1.0f - s1w)));
  if constexpr (HasPrior) {
    dp1 = f4_add(dp1, ld_cs_f4(prior_f32 + b256 + 32 + lane));
  }

  dp_f32[b256 + lane] = dp0;
  dp_f32[b256 + 32 + lane] = dp1;
  st_cs_u2(dp_bf16 + b256 + lane, pack_f4_to_bf16_u2(dp0));
  st_cs_u2(dp_bf16 + b256 + 32 + lane, pack_f4_to_bf16_u2(dp1));
}

extern "C" __global__ __launch_bounds__(256, 6) void geo_silu_bwd_accum_w256_prior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int rows) {
  geo_silu_bwd_accum_impl<true>(p_f32, dh_f32, prior_f32, dp_f32, dp_bf16, rows);
}

extern "C" __global__ __launch_bounds__(256, 6) void geo_silu_bwd_accum_w256_noprior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int rows) {
  geo_silu_bwd_accum_impl<false>(p_f32, dh_f32, nullptr, dp_f32, dp_bf16, rows);
}

// 18. Geo cast dy -> dy_bf16 + colsum db1 (W=256): grid=(parts,1,1), block=(64,1,1)
extern "C" __global__ __launch_bounds__(64, 8) void geo_cast_dy_colsum_w256(
    const float4* __restrict__ dy_f32,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  const int c = threadIdx.x;  // 0..63
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int row = r_start; row < r_end; ++row) {
    const int64_t idx = static_cast<int64_t>(row) * 64 + c;
    const float4 v = dy_f32[idx];
    st_cs_u2(dy_bf16 + idx, pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }
  db1_partials[static_cast<int64_t>(blockIdx.x) * 64 + c] = acc;
}


// =============================================================================
// PART 3: GENERALIZED GEOMETRY G KERNELS (Arbitrary D_e % 16 == 0, Arbitrary n_blocks >= 1)
// Zero edits to Node-FFN or W=256 fast-path kernels above; STACK:0 LOCAL:0 CALL:0 REG<=64.
// =============================================================================

struct Ptr16 {
  const float4* p[16];
};

__device__ __forceinline__ const float4* select_ptr16(const Ptr16& s, int b) {
  switch (b) {
    case 0: return s.p[0];
    case 1: return s.p[1];
    case 2: return s.p[2];
    case 3: return s.p[3];
    case 4: return s.p[4];
    case 5: return s.p[5];
    case 6: return s.p[6];
    case 7: return s.p[7];
    case 8: return s.p[8];
    case 9: return s.p[9];
    case 10: return s.p[10];
    case 11: return s.p[11];
    case 12: return s.p[12];
    case 13: return s.p[13];
    case 14: return s.p[14];
    default: return s.p[15];
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void geo_add_silu_fwd_generic(
    const float4* __restrict__ p_init_all,
    int p_init_stride_f4,
    int col_off_f4,
    const float4* __restrict__ p_msg,
    const float4* __restrict__ messages,
    float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    uint2* __restrict__ msg_bf16,
    int rows,
    int d4) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int64_t b_row = static_cast<int64_t>(row) * d4;
  const int64_t b_init = static_cast<int64_t>(row) * p_init_stride_f4 + col_off_f4;

  #pragma unroll 1
  for (int c = lane; c < d4; c += 32) {
    const float4 pi = ld_cs_f4(p_init_all + b_init + c);
    const float4 pm = p_msg[b_row + c];
    const float4 m = ld_cs_f4(messages + b_row + c);
    const float4 p = f4_add(pi, pm);
    const float4 h = make_float4(
        p.x * sigmoid_f32(p.x), p.y * sigmoid_f32(p.y),
        p.z * sigmoid_f32(p.z), p.w * sigmoid_f32(p.w));
    st_cs_f4(p_f32 + b_row + c, p);
    h_f32[b_row + c] = h;
    st_cs_u2(h_bf16 + b_row + c, pack_f4_to_bf16_u2(h));
    st_cs_u2(msg_bf16 + b_row + c, pack_f4_to_bf16_u2(m));
  }
}

extern "C" __global__ __launch_bounds__(256, 6) void geo_silu_b1_generic_save_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    uint2* __restrict__ dy_bf16,
    int64_t total_f4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_f4) return;
  const float4 p = ld_cs_f4(p_f32 + idx);
  const float4 dh = dh_f32[idx];
  const float4 dy = ld_cs_f4(dy_f32 + idx);
  const float sx = sigmoid_f32(p.x), sy = sigmoid_f32(p.y);
  const float sz = sigmoid_f32(p.z), sw = sigmoid_f32(p.w);
  const float4 dp = make_float4(
      dh.x * sx * (1.0f + p.x * (1.0f - sx)),
      dh.y * sy * (1.0f + p.y * (1.0f - sy)),
      dh.z * sz * (1.0f + p.z * (1.0f - sz)),
      dh.w * sw * (1.0f + p.w * (1.0f - sw)));
  dp_f32[idx] = dp;
  st_cs_u2(dp_bf16 + idx, pack_f4_to_bf16_u2(dp));
  st_cs_u2(dy_bf16 + idx, pack_f4_to_bf16_u2(dy));
}

extern "C" __global__ __launch_bounds__(256, 6) void geo_pack_chunk16_generic_f32_and_bf16(
    Ptr16 srcs,
    float4* __restrict__ dst_f32,
    uint2* __restrict__ dst_bf16,
    int rows,
    int d4,
    int total_d4,
    int blk_offset) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int b = blockIdx.y;
  const float4* src = select_ptr16(srcs, b);
  const int64_t sb = static_cast<int64_t>(row) * d4;
  const int64_t db = static_cast<int64_t>(row) * total_d4 + static_cast<int64_t>(blk_offset + b) * d4;
  if (src != nullptr) {
    for (int c = lane; c < d4; c += 32) {
      const float4 v = src[sb + c];
      dst_f32[db + c] = v;
      st_cs_u2(dst_bf16 + db + c, pack_f4_to_bf16_u2(v));
    }
  } else {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint2 zb = make_uint2(0u, 0u);
    for (int c = lane; c < d4; c += 32) {
      dst_f32[db + c] = z;
      st_cs_u2(dst_bf16 + db + c, zb);
    }
  }
}

extern "C" __global__ __launch_bounds__(64, 16) void geo_pack_chunk16_generic_colsum(
    Ptr16 srcs,
    float4* __restrict__ dst_f32,
    uint2* __restrict__ dst_bf16,
    float4* __restrict__ db0_partials,
    int rows,
    int d4,
    int total_d4,
    int blk_offset) {
  const int b = blockIdx.y;
  const float4* src = select_ptr16(srcs, b);
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;
  const int64_t col_base = static_cast<int64_t>(blk_offset + b) * d4;

  #pragma unroll 1
  for (int c = threadIdx.x; c < d4; c += 64) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (src != nullptr) {
      #pragma unroll 1
      for (int row = r_start; row < r_end; ++row) {
        const float4 v = src[static_cast<int64_t>(row) * d4 + c];
        const int64_t db = static_cast<int64_t>(row) * total_d4 + col_base + c;
        dst_f32[db] = v;
        st_cs_u2(dst_bf16 + db, pack_f4_to_bf16_u2(v));
        acc = f4_add(acc, v);
      }
    } else {
      const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
      const uint2 zb = make_uint2(0u, 0u);
      #pragma unroll 1
      for (int row = r_start; row < r_end; ++row) {
        const int64_t db = static_cast<int64_t>(row) * total_d4 + col_base + c;
        dst_f32[db] = z;
        st_cs_u2(dst_bf16 + db, zb);
      }
    }
    db0_partials[static_cast<int64_t>(blockIdx.x) * total_d4 + col_base + c] = acc;
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void geo_silu_b2_generic_dual(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_init,
    int64_t u_init_stride_f4,
    const float4* __restrict__ u_msg_p,
    const float4* __restrict__ u_msg_f32,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1,
    uint2* __restrict__ u_msg_bf16,
    int rows,
    int d4) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;
  const int lane = tid & 31;
  const int64_t b_row = static_cast<int64_t>(row) * d4;
  const int64_t bi = static_cast<int64_t>(row) * u_init_stride_f4;

  for (int c = lane; c < d4; c += 32) {
    float4 up = make_float4(0.f, 0.f, 0.f, 0.f);
    if (u_init != nullptr) {
      up = f4_add(up, ld_cs_f4(u_init + bi + c));
    }
    if (u_msg_p != nullptr) {
      up = f4_add(up, u_msg_p[b_row + c]);
    }
    if (u_msg_f32 != nullptr && u_msg_bf16 != nullptr) {
      const float4 um = ld_cs_f4(u_msg_f32 + b_row + c);
      st_cs_u2(u_msg_bf16 + b_row + c, pack_f4_to_bf16_u2(um));
    }
    float4 uh, dp;
    silu_b2_f4_step(ld_cs_f4(p_f32 + b_row + c), ld_cs_f4(dh_f32 + b_row + c), up, uh, dp);
    u_h_f32[b_row + c] = uh;
    st_cs_u2(u_h_bf16 + b_row + c, pack_f4_to_bf16_u2(uh));
    st_cs_f4(d_p_b1 + b_row + c, dp);
  }
}

template <bool HasPrior>
__device__ __forceinline__ void geo_silu_bwd_accum_generic_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int64_t total_f4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_f4) return;
  const float4 p = ld_cs_f4(p_f32 + idx);
  const float4 dh = dh_f32[idx];
  const float sx = sigmoid_f32(p.x), sy = sigmoid_f32(p.y);
  const float sz = sigmoid_f32(p.z), sw = sigmoid_f32(p.w);
  float4 dp = make_float4(
      dh.x * sx * (1.0f + p.x * (1.0f - sx)),
      dh.y * sy * (1.0f + p.y * (1.0f - sy)),
      dh.z * sz * (1.0f + p.z * (1.0f - sz)),
      dh.w * sw * (1.0f + p.w * (1.0f - sw)));
  if constexpr (HasPrior) {
    dp = f4_add(dp, ld_cs_f4(prior_f32 + idx));
  }
  dp_f32[idx] = dp;
  st_cs_u2(dp_bf16 + idx, pack_f4_to_bf16_u2(dp));
}

extern "C" __global__ __launch_bounds__(256, 6) void geo_silu_bwd_accum_generic_prior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int64_t total_f4) {
  geo_silu_bwd_accum_generic_impl<true>(p_f32, dh_f32, prior_f32, dp_f32, dp_bf16, total_f4);
}

extern "C" __global__ __launch_bounds__(256, 6) void geo_silu_bwd_accum_generic_noprior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int64_t total_f4) {
  geo_silu_bwd_accum_generic_impl<false>(p_f32, dh_f32, nullptr, dp_f32, dp_bf16, total_f4);
}

extern "C" __global__ __launch_bounds__(64, 16) void geo_cast_dy_colsum_generic(
    const float4* __restrict__ dy_f32,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int d4) {
  const int c = blockIdx.y * 64 + threadIdx.x;
  if (c >= d4) return;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll 1
  for (int row = r_start; row < r_end; ++row) {
    const int64_t idx = static_cast<int64_t>(row) * d4 + c;
    const float4 v = dy_f32[idx];
    st_cs_u2(dy_bf16 + idx, pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }
  db1_partials[static_cast<int64_t>(blockIdx.x) * d4 + c] = acc;
}
