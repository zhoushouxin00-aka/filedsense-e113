// Pure CUDA device kernels for C-phase (double-backward) BF16-B2 edge-FFN (D=256, H=512, P=1024).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
//
// Precision contract:
//   - Forward & B1: exact FP32 elementwise math + FP32 outputs (paired with TF32/FP32 GEMMs),
//     producing BF16 saved copies ONLY where B2 is the sole consumer.
//   - B2: BF16-resident activations/gradients for DRAM bandwidth, FP32 elementwise math &
//     FP32 accumulations (parameter gradients, bias sums, residual outputs).

__device__ __forceinline__ unsigned int pack_bf16x2(float lo, float hi) {
  unsigned int out;
  // PTX cvt.rn.bf16x2.f32 d, a, b packs a into high 16 bits, b into low 16 bits.
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float bf16_lo_to_f32(unsigned int packed) {
  return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(unsigned int packed) {
  return __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ float4 unpack_bf16_u2(uint2 p) {
  return make_float4(
      bf16_lo_to_f32(p.x),
      bf16_hi_to_f32(p.x),
      bf16_lo_to_f32(p.y),
      bf16_hi_to_f32(p.y));
}

__device__ __forceinline__ uint2 pack_f4_to_bf16_u2(float4 v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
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
// 1. Forward RMSNorm (width=256):
//    fp32 x, gamma -> fp32 x_hat_f32 (for TF32 w_in), bf16 x_hat_bf16 (saved for B2), fp32 rstd.
//    Grid: ((rows + 7) / 8, 1, 1), Block: (32, 8, 1) — 1 warp per row, 0 smem.
// -----------------------------------------------------------------------------
extern "C" __global__ void rms_norm_fwd_f32_and_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ out_f32,
    uint2* __restrict__ out_bf16,
    float* __restrict__ rstd,
    float eps,
    int rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 8 + threadIdx.y;
  if (row >= rows) return;

  const int base = row * 64;
  const float4 x0 = x[base + lane];
  const float4 x1 = x[base + 32 + lane];

  float sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w
           + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
  sq = warp_allreduce_sum(sq);

  const float inv = 1.0f / sqrtf(sq * (1.0f / 256.0f) + eps);
  if (lane == 0) {
    rstd[row] = inv;
  }

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];

  const float4 y0 = make_float4(x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
  const float4 y1 = make_float4(x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);

  out_f32[base + lane] = y0;
  out_f32[base + 32 + lane] = y1;
  out_bf16[base + lane] = pack_f4_to_bf16_u2(y0);
  out_bf16[base + 32 + lane] = pack_f4_to_bf16_u2(y1);
}

// -----------------------------------------------------------------------------
// 2. Forward Gate (width 1024 -> 512):
//    fp32 p[rows, 1024] -> fp32 h_f32[rows, 512], bf16 h_bf16[rows, 512], bf16 p_bf16[rows, 1024].
//    Grid: ((rows * 128 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void gate_fwd_f32_and_bf16(
    const float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    uint2* __restrict__ p_bf16,
    int total_vec4) {
  const int vec_idx = blockIdx.x * 256 + threadIdx.x;
  if (vec_idx >= total_vec4) return;

  const int row = vec_idx >> 7;     // / 128
  const int col4 = vec_idx & 127;   // % 128
  const int p_base = row * 256 + col4;

  const float4 v = p_f32[p_base];
  const float4 g = p_f32[p_base + 128];

  const float4 h = make_float4(
      v.x * sigmoid_f32(g.x),
      v.y * sigmoid_f32(g.y),
      v.z * sigmoid_f32(g.z),
      v.w * sigmoid_f32(g.w));

  h_f32[vec_idx] = h;
  h_bf16[vec_idx] = pack_f4_to_bf16_u2(h);
  p_bf16[p_base] = pack_f4_to_bf16_u2(v);
  p_bf16[p_base + 128] = pack_f4_to_bf16_u2(g);
}

// -----------------------------------------------------------------------------
// 3. Forward bias + residual in-place (width=256):
//    y[r, c] += bias[c] + skip[r, c]  (matches c_bias_residual_inplace_kernel).
//    Grid: ((rows * 64 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void add_bias_residual_w256_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    const float4* __restrict__ skip,
    int total_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;

  const int col4 = idx & 63;
  const float4 yv = y[idx];
  const float4 bv = bias[col4];
  const float4 sv = skip[idx];
  y[idx] = make_float4(
      (yv.x + bv.x) + sv.x,
      (yv.y + bv.y) + sv.y,
      (yv.z + bv.z) + sv.z,
      (yv.w + bv.w) + sv.w);
}

// -----------------------------------------------------------------------------
// 4. B1 Gate Backward (width 1024, exact FP32 + save BF16 copies for B2):
//    fp32 p_f32[rows, 1024], fp32 dh_f32[rows, 512]
//      -> fp32 dp_f32[rows, 1024], bf16 dp_bf16[rows, 1024], bf16 dh_bf16[rows, 512].
//    Grid: ((rows * 128 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void gate_b1_f32_save_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    uint2* __restrict__ dh_bf16,
    int total_vec4) {
  const int vec_idx = blockIdx.x * 256 + threadIdx.x;
  if (vec_idx >= total_vec4) return;

  const int row = vec_idx >> 7;
  const int col4 = vec_idx & 127;
  const int p_base = row * 256 + col4;

  const float4 v = p_f32[p_base];
  const float4 g = p_f32[p_base + 128];
  const float4 dh = dh_f32[vec_idx];

  const float sx = sigmoid_f32(g.x);
  const float sy = sigmoid_f32(g.y);
  const float sz = sigmoid_f32(g.z);
  const float sw = sigmoid_f32(g.w);

  const float4 dv = make_float4(dh.x * sx, dh.y * sy, dh.z * sz, dh.w * sw);
  const float4 dg = make_float4(
      dh.x * v.x * (1.0f - sx) * sx,
      dh.y * v.y * (1.0f - sy) * sy,
      dh.z * v.z * (1.0f - sz) * sz,
      dh.w * v.w * (1.0f - sw) * sw);

  dp_f32[p_base] = dv;
  dp_f32[p_base + 128] = dg;
  dp_bf16[p_base] = pack_f4_to_bf16_u2(dv);
  dp_bf16[p_base + 128] = pack_f4_to_bf16_u2(dg);
  dh_bf16[vec_idx] = pack_f4_to_bf16_u2(dh);
}

// -----------------------------------------------------------------------------
// 5. B1 RMSNorm + Residual Backward (width=256, exact FP32 + save BF16 copies for B2):
//    fp32 x, gamma, rstd, dx_hat_f32, dy_f32
//      -> fp32 dx_f32, fp32 cross_f32[rows], bf16 dx_hat_bf16, bf16 dy_bf16.
//    Grid: ((rows + 7) / 8, 1, 1), Block: (32, 8, 1) — 1 warp per row.
// -----------------------------------------------------------------------------
extern "C" __global__ void rms_res_b1_f32_save_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ cross_f32,
    uint2* __restrict__ dx_hat_bf16,
    uint2* __restrict__ dy_bf16,
    int rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 8 + threadIdx.y;
  if (row >= rows) return;

  const int base = row * 64;
  const float4 x0 = x[base + lane];
  const float4 x1 = x[base + 32 + lane];
  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  const float4 dh0 = dx_hat_f32[base + lane];
  const float4 dh1 = dx_hat_f32[base + 32 + lane];
  const float4 dy0 = dy_f32[base + lane];
  const float4 dy1 = dy_f32[base + 32 + lane];

  const float inv = rstd[row];

  const float4 s0 = make_float4(dh0.x * g0.x, dh0.y * g0.y, dh0.z * g0.z, dh0.w * g0.w);
  const float4 s1 = make_float4(dh1.x * g1.x, dh1.y * g1.y, dh1.z * g1.z, dh1.w * g1.w);

  float dot = s0.x * x0.x + s0.y * x0.y + s0.z * x0.z + s0.w * x0.w
            + s1.x * x1.x + s1.y * x1.y + s1.z * x1.z + s1.w * x1.w;
  dot = warp_allreduce_sum(dot);
  const float cross = dot * (1.0f / 256.0f);
  if (lane == 0) {
    cross_f32[row] = cross;
  }

  const float inv3_cross = (inv * inv * inv) * cross;
  dx_f32[base + lane] = make_float4(
      dy0.x + inv * s0.x - inv3_cross * x0.x,
      dy0.y + inv * s0.y - inv3_cross * x0.y,
      dy0.z + inv * s0.z - inv3_cross * x0.z,
      dy0.w + inv * s0.w - inv3_cross * x0.w);
  dx_f32[base + 32 + lane] = make_float4(
      dy1.x + inv * s1.x - inv3_cross * x1.x,
      dy1.y + inv * s1.y - inv3_cross * x1.y,
      dy1.z + inv * s1.z - inv3_cross * x1.z,
      dy1.w + inv * s1.w - inv3_cross * x1.w);

  dx_hat_bf16[base + lane] = pack_f4_to_bf16_u2(dh0);
  dx_hat_bf16[base + 32 + lane] = pack_f4_to_bf16_u2(dh1);
  dy_bf16[base + lane] = pack_f4_to_bf16_u2(dy0);
  dy_bf16[base + 32 + lane] = pack_f4_to_bf16_u2(dy1);
}

// -----------------------------------------------------------------------------
// 6. B2 RMSNorm Second-Order Backward (width=256):
//    Inputs: fp32 x, gamma, rstd, cross, u_x; bf16 dx_hat_bf16.
//    Outputs: bf16 u_xhat_bf16, fp32 d_x_rms2, fp32 dgamma_partials[parts, 256].
//    Persistent grid: (parts, 1, 1), Block: (32, 8, 1) — 1 warp per row.
// -----------------------------------------------------------------------------
extern "C" __global__ void rms_b2_f32_to_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ cross_arr,
    const uint2* __restrict__ dx_hat_bf16,
    const float4* __restrict__ u_x,
    uint2* __restrict__ u_xhat_bf16,
    float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials,
    int rows) {
  __shared__ float4 s_dg[8][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + wy; row < rows; row += stride) {
    const int base = row * 64;
    const float4 x0 = x[base + lane];
    const float4 x1 = x[base + 32 + lane];
    const float4 u0 = u_x[base + lane];
    const float4 u1 = u_x[base + 32 + lane];
    const float4 dh0 = unpack_bf16_u2(dx_hat_bf16[base + lane]);
    const float4 dh1 = unpack_bf16_u2(dx_hat_bf16[base + 32 + lane]);

    const float4 s0 = make_float4(dh0.x * g0.x, dh0.y * g0.y, dh0.z * g0.z, dh0.w * g0.w);
    const float4 s1 = make_float4(dh1.x * g1.x, dh1.y * g1.y, dh1.z * g1.z, dh1.w * g1.w);

    float dot_ux = u0.x * x0.x + u0.y * x0.y + u0.z * x0.z + u0.w * x0.w
                 + u1.x * x1.x + u1.y * x1.y + u1.z * x1.z + u1.w * x1.w;
    float dot_us = u0.x * s0.x + u0.y * s0.y + u0.z * s0.z + u0.w * s0.w
                 + u1.x * s1.x + u1.y * s1.y + u1.z * s1.z + u1.w * s1.w;

    const float A = warp_allreduce_sum(dot_ux) * (1.0f / 256.0f);
    const float C = warp_allreduce_sum(dot_us);
    const float B = cross_arr[row];

    const float r = rstd[row];
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r5 = r3 * r2;
    const float r3_A = r3 * A;
    const float x_coeff = 3.0f * r5 * A * B - r3 * C * (1.0f / 256.0f);

    // scaled_bar = r * u - r^3 * A * x
    const float4 sb0 = make_float4(
        r * u0.x - r3_A * x0.x, r * u0.y - r3_A * x0.y,
        r * u0.z - r3_A * x0.z, r * u0.w - r3_A * x0.w);
    const float4 sb1 = make_float4(
        r * u1.x - r3_A * x1.x, r * u1.y - r3_A * x1.y,
        r * u1.z - r3_A * x1.z, r * u1.w - r3_A * x1.w);

    // u_xhat = gamma * scaled_bar -> pack BF16
    const float4 uxhat0 = make_float4(sb0.x * g0.x, sb0.y * g0.y, sb0.z * g0.z, sb0.w * g0.w);
    const float4 uxhat1 = make_float4(sb1.x * g1.x, sb1.y * g1.y, sb1.z * g1.z, sb1.w * g1.w);
    u_xhat_bf16[base + lane] = pack_f4_to_bf16_u2(uxhat0);
    u_xhat_bf16[base + 32 + lane] = pack_f4_to_bf16_u2(uxhat1);

    // dgamma += dx_hat * scaled_bar
    dg0.x += dh0.x * sb0.x; dg0.y += dh0.y * sb0.y; dg0.z += dh0.z * sb0.z; dg0.w += dh0.w * sb0.w;
    dg1.x += dh1.x * sb1.x; dg1.y += dh1.y * sb1.y; dg1.z += dh1.z * sb1.z; dg1.w += dh1.w * sb1.w;

    // d_x_rms2 = -r^3 * (B * u + A * s) + x_coeff * x
    d_x_rms2[base + lane] = make_float4(
        -r3 * (B * u0.x + A * s0.x) + x_coeff * x0.x,
        -r3 * (B * u0.y + A * s0.y) + x_coeff * x0.y,
        -r3 * (B * u0.z + A * s0.z) + x_coeff * x0.z,
        -r3 * (B * u0.w + A * s0.w) + x_coeff * x0.w);
    d_x_rms2[base + 32 + lane] = make_float4(
        -r3 * (B * u1.x + A * s1.x) + x_coeff * x1.x,
        -r3 * (B * u1.y + A * s1.y) + x_coeff * x1.y,
        -r3 * (B * u1.z + A * s1.z) + x_coeff * x1.z,
        -r3 * (B * u1.w + A * s1.w) + x_coeff * x1.w);
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  __syncthreads();
  if (wy == 0) {
    float4 a0 = s_dg[0][lane];
    float4 a1 = s_dg[0][32 + lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      a0 = f4_add(a0, s_dg[w][lane]);
      a1 = f4_add(a1, s_dg[w][32 + lane]);
    }
    const int pbase = blockIdx.x * 64;
    dgamma_partials[pbase + lane] = a0;
    dgamma_partials[pbase + 32 + lane] = a1;
  }
}

// -----------------------------------------------------------------------------
// 7. B2 Gate Double-Backward (width 1024 -> 512 + 1024, BF16 I/O, FP32 math):
//    Inputs: bf16 p_bf16[rows, 1024], bf16 dh_bf16[rows, 512], bf16 u_p_bf16[rows, 1024].
//    Outputs: bf16 u_h_bf16[rows, 512], bf16 d_p_b1_bf16[rows, 1024].
//    Vectorized 128-bit (uint4 = 8 bf16) loads & stores.
//    Grid: ((rows * 64 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
__device__ __forceinline__ void gate_b2_pair(
    unsigned int pv_p, unsigned int pg_p, unsigned int dh_p,
    unsigned int uv_p, unsigned int ug_p,
    unsigned int& uh_out, unsigned int& dpv_out, unsigned int& dpg_out) {
  float v0 = bf16_lo_to_f32(pv_p), v1 = bf16_hi_to_f32(pv_p);
  float g0 = bf16_lo_to_f32(pg_p), g1 = bf16_hi_to_f32(pg_p);
  float dh0 = bf16_lo_to_f32(dh_p), dh1 = bf16_hi_to_f32(dh_p);
  float uv0 = bf16_lo_to_f32(uv_p), uv1 = bf16_hi_to_f32(uv_p);
  float ug0 = bf16_lo_to_f32(ug_p), ug1 = bf16_hi_to_f32(ug_p);

  float s0 = sigmoid_f32(g0), c0 = 1.0f - s0, sc0 = s0 * c0;
  float uh0 = s0 * (uv0 + ug0 * v0 * c0);
  float dpv0 = (ug0 * sc0) * dh0;
  float dpg0 = sc0 * (uv0 * dh0 + ug0 * dh0 * v0 * (1.0f - 2.0f * s0));

  float s1 = sigmoid_f32(g1), c1 = 1.0f - s1, sc1 = s1 * c1;
  float uh1 = s1 * (uv1 + ug1 * v1 * c1);
  float dpv1 = (ug1 * sc1) * dh1;
  float dpg1 = sc1 * (uv1 * dh1 + ug1 * dh1 * v1 * (1.0f - 2.0f * s1));

  uh_out = pack_bf16x2(uh0, uh1);
  dpv_out = pack_bf16x2(dpv0, dpv1);
  dpg_out = pack_bf16x2(dpg0, dpg1);
}

extern "C" __global__ void gate_b2_bf16_io(
    const uint4* __restrict__ p_bf16,
    const uint4* __restrict__ dh_bf16,
    const uint4* __restrict__ u_p_bf16,
    uint4* __restrict__ u_h_bf16,
    uint4* __restrict__ d_p_b1_bf16,
    int total_vec8) {
  const int vec_idx = blockIdx.x * 256 + threadIdx.x;
  if (vec_idx >= total_vec8) return;

  const int row = vec_idx >> 6;    // / 64
  const int col8 = vec_idx & 63;   // % 64
  const int p_base = row * 128 + col8;

  const uint4 pv = p_bf16[p_base];
  const uint4 pg = p_bf16[p_base + 64];
  const uint4 dh = dh_bf16[vec_idx];
  const uint4 uv = u_p_bf16[p_base];
  const uint4 ug = u_p_bf16[p_base + 64];

  uint4 uh_r, dpv_r, dpg_r;
  gate_b2_pair(pv.x, pg.x, dh.x, uv.x, ug.x, uh_r.x, dpv_r.x, dpg_r.x);
  gate_b2_pair(pv.y, pg.y, dh.y, uv.y, ug.y, uh_r.y, dpv_r.y, dpg_r.y);
  gate_b2_pair(pv.z, pg.z, dh.z, uv.z, ug.z, uh_r.z, dpv_r.z, dpg_r.z);
  gate_b2_pair(pv.w, pg.w, dh.w, uv.w, ug.w, uh_r.w, dpv_r.w, dpg_r.w);

  u_h_bf16[vec_idx] = uh_r;
  d_p_b1_bf16[p_base] = dpv_r;
  d_p_b1_bf16[p_base + 64] = dpg_r;
}

// -----------------------------------------------------------------------------
// 8. B2 FwdNode: cast dy_b2 (fp32 -> bf16) + fused column-sum db2 (width=256).
//    Persistent grid: (parts, 1, 1), Block: (64, 4, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void cast_dy_colsum_db2(
    const float4* __restrict__ dy_f32,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ db2_partials,
    int rows) {
  __shared__ float4 s_db[4][64];

  const int col4 = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;    // 0..3
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 4;
  for (int row = blockIdx.x * 4 + ty; row < rows; row += stride) {
    const int idx = row * 64 + col4;
    const float4 v = dy_f32[idx];
    dy_bf16[idx] = pack_f4_to_bf16_u2(v);
    acc = f4_add(acc, v);
  }

  s_db[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    float4 s = f4_add(f4_add(s_db[0][col4], s_db[1][col4]), f4_add(s_db[2][col4], s_db[3][col4]));
    db2_partials[blockIdx.x * 64 + col4] = s;
  }
}

// -----------------------------------------------------------------------------
// 9. B2 FwdNode: fused gate_bwd(p_bf16, dh_bf16) + optional prior_dp_bf16 + col-sum db1 (width=1024).
//    has_prior: 0 or 1. Writes dp_total_bf16[rows, 1024] and db1_partials[parts, 1024].
//    Persistent grid: (parts, 1, 1), Block: (128, 2, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void gate_bwd_accum_bf16_db1(
    const uint2* __restrict__ p_bf16,
    const uint2* __restrict__ dh_bf16,
    const uint2* __restrict__ prior_dp_bf16,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int has_prior) {
  __shared__ float4 s_db[2][256];

  const int col4 = threadIdx.x;  // 0..127 (v in 0..127, g in 128..255)
  const int ty = threadIdx.y;    // 0..1
  float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 2;
  for (int row = blockIdx.x * 2 + ty; row < rows; row += stride) {
    const int p_base = row * 256 + col4;
    const int h_idx = row * 128 + col4;

    const float4 v = unpack_bf16_u2(p_bf16[p_base]);
    const float4 g = unpack_bf16_u2(p_bf16[p_base + 128]);
    const float4 dh = unpack_bf16_u2(dh_bf16[h_idx]);

    const float sx = sigmoid_f32(g.x);
    const float sy = sigmoid_f32(g.y);
    const float sz = sigmoid_f32(g.z);
    const float sw = sigmoid_f32(g.w);

    float4 dv = make_float4(dh.x * sx, dh.y * sy, dh.z * sz, dh.w * sw);
    float4 dg = make_float4(
        dh.x * v.x * (1.0f - sx) * sx,
        dh.y * v.y * (1.0f - sy) * sy,
        dh.z * v.z * (1.0f - sz) * sz,
        dh.w * v.w * (1.0f - sw) * sw);

    if (has_prior) {
      const float4 pv = unpack_bf16_u2(prior_dp_bf16[p_base]);
      const float4 pg = unpack_bf16_u2(prior_dp_bf16[p_base + 128]);
      dv = f4_add(dv, pv);
      dg = f4_add(dg, pg);
    }

    dp_total_bf16[p_base] = pack_f4_to_bf16_u2(dv);
    dp_total_bf16[p_base + 128] = pack_f4_to_bf16_u2(dg);
    acc_v = f4_add(acc_v, dv);
    acc_g = f4_add(acc_g, dg);
  }

  s_db[ty][col4] = acc_v;
  s_db[ty][128 + col4] = acc_g;
  __syncthreads();
  if (ty == 0) {
    const int pbase = blockIdx.x * 256;
    db1_partials[pbase + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
    db1_partials[pbase + 128 + col4] = f4_add(s_db[0][128 + col4], s_db[1][128 + col4]);
  }
}

// -----------------------------------------------------------------------------
// 10. B2 FwdNode (pure force loss, dy_b2 == None): column-sum of bf16 [rows, 1024] -> fp32 partials.
//     Persistent grid: (parts, 1, 1), Block: (128, 2, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void col_sum_bf16_w1024(
    const uint2* __restrict__ in_bf16,
    float4* __restrict__ partials,
    int rows) {
  __shared__ float4 s_db[2][256];

  const int col4 = threadIdx.x;  // 0..127
  const int ty = threadIdx.y;    // 0..1
  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 2;
  for (int row = blockIdx.x * 2 + ty; row < rows; row += stride) {
    const int base = row * 256 + col4;
    acc0 = f4_add(acc0, unpack_bf16_u2(in_bf16[base]));
    acc1 = f4_add(acc1, unpack_bf16_u2(in_bf16[base + 128]));
  }

  s_db[ty][col4] = acc0;
  s_db[ty][128 + col4] = acc1;
  __syncthreads();
  if (ty == 0) {
    const int pbase = blockIdx.x * 256;
    partials[pbase + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
    partials[pbase + 128 + col4] = f4_add(s_db[0][128 + col4], s_db[1][128 + col4]);
  }
}

// -----------------------------------------------------------------------------
// 11. B2 FwdNode RMSNorm + optional residual backward (width=256, exact FP32).
//     Persistent grid: (parts, 1, 1), Block: (32, 8, 1) — 1 warp per row.
// -----------------------------------------------------------------------------
extern "C" __global__ void rms_res_bwd_f32(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows,
    int has_dy) {
  __shared__ float4 s_dg[8][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + wy; row < rows; row += stride) {
    const int base = row * 64;
    const float4 x0 = x[base + lane];
    const float4 x1 = x[base + 32 + lane];
    const float4 dh0 = dx_hat[base + lane];
    const float4 dh1 = dx_hat[base + 32 + lane];
    const float inv = rstd[row];

    const float4 s0 = make_float4(dh0.x * g0.x, dh0.y * g0.y, dh0.z * g0.z, dh0.w * g0.w);
    const float4 s1 = make_float4(dh1.x * g1.x, dh1.y * g1.y, dh1.z * g1.z, dh1.w * g1.w);

    float dot = s0.x * x0.x + s0.y * x0.y + s0.z * x0.z + s0.w * x0.w
              + s1.x * x1.x + s1.y * x1.y + s1.z * x1.z + s1.w * x1.w;
    dot = warp_allreduce_sum(dot);
    const float inv3_c = (inv * inv * inv) * (dot * (1.0f / 256.0f));

    float4 dx0 = make_float4(
        inv * s0.x - inv3_c * x0.x, inv * s0.y - inv3_c * x0.y,
        inv * s0.z - inv3_c * x0.z, inv * s0.w - inv3_c * x0.w);
    float4 dx1 = make_float4(
        inv * s1.x - inv3_c * x1.x, inv * s1.y - inv3_c * x1.y,
        inv * s1.z - inv3_c * x1.z, inv * s1.w - inv3_c * x1.w);

    if (has_dy) {
      dx0 = f4_add(dx0, dy_skip[base + lane]);
      dx1 = f4_add(dx1, dy_skip[base + 32 + lane]);
    }
    dx_out[base + lane] = dx0;
    dx_out[base + 32 + lane] = dx1;

    dg0.x += dh0.x * x0.x * inv; dg0.y += dh0.y * x0.y * inv;
    dg0.z += dh0.z * x0.z * inv; dg0.w += dh0.w * x0.w * inv;
    dg1.x += dh1.x * x1.x * inv; dg1.y += dh1.y * x1.y * inv;
    dg1.z += dh1.z * x1.z * inv; dg1.w += dh1.w * x1.w * inv;
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  __syncthreads();
  if (wy == 0) {
    float4 a0 = s_dg[0][lane];
    float4 a1 = s_dg[0][32 + lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      a0 = f4_add(a0, s_dg[w][lane]);
      a1 = f4_add(a1, s_dg[w][32 + lane]);
    }
    const int pbase = blockIdx.x * 64;
    dgamma_partials[pbase + lane] = a0;
    dgamma_partials[pbase + 32 + lane] = a1;
  }
}

// -----------------------------------------------------------------------------
// 12. Generic partials reduction: [parts, width] fp32 -> [width] fp32 (width % 4 == 0).
//     Grid: ((vec_cols + 31) / 32, 1, 1), Block: (32, 8, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void reduce_partials_f32(
    const float4* __restrict__ partials,
    float4* __restrict__ out,
    int parts,
    int vec_cols) {
  __shared__ float4 sdata[8][32];
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int col4 = blockIdx.x * 32 + lane;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < vec_cols) {
    for (int r = wy; r < parts; r += 8) {
      acc = f4_add(acc, partials[r * vec_cols + col4]);
    }
  }
  sdata[wy][lane] = acc;
  __syncthreads();
  if (wy == 0 && col4 < vec_cols) {
    float4 s = sdata[0][lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = f4_add(s, sdata[w][lane]);
    }
    out[col4] = s;
  }
}

// =============================================================================
// Reverse-Edge R (MLP 512 -> SiLU -> 512 -> 256 + residual) BF16-B2 kernels
// =============================================================================

// -----------------------------------------------------------------------------
// 13. R Forward SiLU + cast x to bf16 (width=512):
//     fp32 p[rows, 512], x[rows, 512] -> h_f32, h_bf16, p_bf16, x_bf16.
//     Grid: ((rows * 128 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void silu_fwd_f32_and_bf16_with_x(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ x_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    uint2* __restrict__ p_bf16,
    uint2* __restrict__ x_bf16,
    int total_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;

  const float4 p = p_f32[idx];
  const float4 x = x_f32[idx];
  const float4 h = make_float4(
      p.x * sigmoid_f32(p.x),
      p.y * sigmoid_f32(p.y),
      p.z * sigmoid_f32(p.z),
      p.w * sigmoid_f32(p.w));

  h_f32[idx] = h;
  h_bf16[idx] = pack_f4_to_bf16_u2(h);
  p_bf16[idx] = pack_f4_to_bf16_u2(p);
  x_bf16[idx] = pack_f4_to_bf16_u2(x);
}

// -----------------------------------------------------------------------------
// 14. R B1 SiLU backward + save bf16 (dp_bf16, dh_bf16, dy_bf16):
//     fp32 p[rows, 512], dh[rows, 512], dy[rows, 256]
//     -> dp_f32[rows, 512], dp_bf16[rows, 512], dh_bf16[rows, 512], dy_bf16[rows, 256].
//     Grid: ((rows * 128 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void silu_b1_f32_save_bf16_and_dy(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    uint2* __restrict__ dh_bf16,
    uint2* __restrict__ dy_bf16,
    int total_vec4,
    int dy_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;

  const float4 p = p_f32[idx];
  const float4 dh = dh_f32[idx];

  const float sx = sigmoid_f32(p.x);
  const float sy = sigmoid_f32(p.y);
  const float sz = sigmoid_f32(p.z);
  const float sw = sigmoid_f32(p.w);

  const float4 dp = make_float4(
      dh.x * sx * (1.0f + p.x * (1.0f - sx)),
      dh.y * sy * (1.0f + p.y * (1.0f - sy)),
      dh.z * sz * (1.0f + p.z * (1.0f - sz)),
      dh.w * sw * (1.0f + p.w * (1.0f - sw)));

  dp_f32[idx] = dp;
  dp_bf16[idx] = pack_f4_to_bf16_u2(dp);
  dh_bf16[idx] = pack_f4_to_bf16_u2(dh);

  if (idx < dy_vec4) {
    dy_bf16[idx] = pack_f4_to_bf16_u2(dy_f32[idx]);
  }
}

// -----------------------------------------------------------------------------
// 15. Generic vec4 fp32 -> bf16 cast (numel % 4 == 0, 16-byte aligned).
//     Grid: ((total_vec4 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void cast_f32_to_bf16_vec4(
    const float4* __restrict__ in_f32,
    uint2* __restrict__ out_bf16,
    int total_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;
  out_bf16[idx] = pack_f4_to_bf16_u2(in_f32[idx]);
}

// -----------------------------------------------------------------------------
// 16. R B2 B1Node: SiLU second derivative (BF16 I/O, FP32 math):
//     p_bf16, dh_bf16, u_p_bf16 -> u_h_bf16, d_p_b1_bf16 (all [rows, 512]).
//     Grid: ((total_vec4 + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void silu_b2_bf16_io(
    const uint2* __restrict__ p_bf16,
    const uint2* __restrict__ dh_bf16,
    const uint2* __restrict__ u_p_bf16,
    uint2* __restrict__ u_h_bf16,
    uint2* __restrict__ d_p_b1_bf16,
    int total_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;

  const float4 p = unpack_bf16_u2(p_bf16[idx]);
  const float4 dh = unpack_bf16_u2(dh_bf16[idx]);
  const float4 up = unpack_bf16_u2(u_p_bf16[idx]);

  const float sx = sigmoid_f32(p.x);
  const float sy = sigmoid_f32(p.y);
  const float sz = sigmoid_f32(p.z);
  const float sw = sigmoid_f32(p.w);

  const float cx = 1.0f - sx;
  const float cy = 1.0f - sy;
  const float cz = 1.0f - sz;
  const float cw = 1.0f - sw;

  const float4 uh = make_float4(
      up.x * sx * (1.0f + p.x * cx),
      up.y * sy * (1.0f + p.y * cy),
      up.z * sz * (1.0f + p.z * cz),
      up.w * sw * (1.0f + p.w * cw));

  const float4 dp = make_float4(
      up.x * dh.x * sx * cx * (2.0f + p.x * (1.0f - 2.0f * sx)),
      up.y * dh.y * sy * cy * (2.0f + p.y * (1.0f - 2.0f * sy)),
      up.z * dh.z * sz * cz * (2.0f + p.z * (1.0f - 2.0f * sz)),
      up.w * dh.w * sw * cw * (2.0f + p.w * (1.0f - 2.0f * sw)));

  u_h_bf16[idx] = pack_f4_to_bf16_u2(uh);
  d_p_b1_bf16[idx] = pack_f4_to_bf16_u2(dp);
}

// -----------------------------------------------------------------------------
// 17. R B2 FwdNode: fused silu_bwd(p_bf16, dh_bf16) + optional prior_dp_bf16 + col-sum db1 (width=512).
//     Persistent grid: (parts, 1, 1), Block: (128, 2, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void silu_bwd_accum_bf16_db1(
    const uint2* __restrict__ p_bf16,
    const uint2* __restrict__ dh_bf16,
    const uint2* __restrict__ prior_dp_bf16,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int has_prior) {
  __shared__ float4 s_db[2][128];

  const int col4 = threadIdx.x;  // 0..127 (512 / 4)
  const int ty = threadIdx.y;    // 0..1
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 2;
  for (int row = blockIdx.x * 2 + ty; row < rows; row += stride) {
    const int idx = row * 128 + col4;
    const float4 p = unpack_bf16_u2(p_bf16[idx]);
    const float4 dh = unpack_bf16_u2(dh_bf16[idx]);

    const float sx = sigmoid_f32(p.x);
    const float sy = sigmoid_f32(p.y);
    const float sz = sigmoid_f32(p.z);
    const float sw = sigmoid_f32(p.w);

    float4 dp = make_float4(
        dh.x * sx * (1.0f + p.x * (1.0f - sx)),
        dh.y * sy * (1.0f + p.y * (1.0f - sy)),
        dh.z * sz * (1.0f + p.z * (1.0f - sz)),
        dh.w * sw * (1.0f + p.w * (1.0f - sw)));

    if (has_prior) {
      dp = f4_add(dp, unpack_bf16_u2(prior_dp_bf16[idx]));
    }

    dp_total_bf16[idx] = pack_f4_to_bf16_u2(dp);
    acc = f4_add(acc, dp);
  }

  s_db[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    db1_partials[blockIdx.x * 128 + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
  }
}

// -----------------------------------------------------------------------------
// 18. R B2 FwdNode (pure force loss, dy_b2 == None): column-sum of bf16 [rows, 512] -> fp32 partials.
//     Persistent grid: (parts, 1, 1), Block: (128, 2, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void col_sum_bf16_w512(
    const uint2* __restrict__ in_bf16,
    float4* __restrict__ partials,
    int rows) {
  __shared__ float4 s_db[2][128];

  const int col4 = threadIdx.x;  // 0..127
  const int ty = threadIdx.y;    // 0..1
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 2;
  for (int row = blockIdx.x * 2 + ty; row < rows; row += stride) {
    acc = f4_add(acc, unpack_bf16_u2(in_bf16[row * 128 + col4]));
  }

  s_db[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    partials[blockIdx.x * 128 + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
  }
}
