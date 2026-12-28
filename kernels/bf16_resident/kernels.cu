// Pure CUDA device kernels for BF16-resident NC edge-FFN (D=256, H=512, P=1024).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
// All elementwise arithmetic is performed in IEEE FP32 registers; only DRAM
// activation/gradient storage uses BF16 where appropriate.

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

// -----------------------------------------------------------------------------
// 1. Forward RMSNorm (width=256): fp32 x + fp32 gamma -> bf16 x_hat + fp32 rstd
// Grid: ((rows + 7) / 8, 1, 1), Block: (32, 8, 1) — 1 warp per row, 0 smem.
// -----------------------------------------------------------------------------
extern "C" __global__ void rms_norm_f32_to_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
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

  const float y0x = x0.x * inv * g0.x;
  const float y0y = x0.y * inv * g0.y;
  const float y0z = x0.z * inv * g0.z;
  const float y0w = x0.w * inv * g0.w;

  const float y1x = x1.x * inv * g1.x;
  const float y1y = x1.y * inv * g1.y;
  const float y1z = x1.z * inv * g1.z;
  const float y1w = x1.w * inv * g1.w;

  out_bf16[base + lane] = make_uint2(pack_bf16x2(y0x, y0y), pack_bf16x2(y0z, y0w));
  out_bf16[base + 32 + lane] = make_uint2(pack_bf16x2(y1x, y1y), pack_bf16x2(y1z, y1w));
}

// -----------------------------------------------------------------------------
// 2. Forward Gate + Bias (width 1024 -> 512):
//    Reads bf16 p_raw[rows, 1024] and fp32 b1[1024], computes
//    h = (v + b1_v) * sigmoid(g + b1_g) in FP32, writes bf16 h[rows, 512].
//    Vectorized 128-bit (uint4 = 8 bf16) loads and stores.
//    Grid: ((rows * 64 + 511) / 512, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void gate_bf16_bias_to_bf16(
    const uint4* __restrict__ p_bf16,
    const float4* __restrict__ b1,
    uint4* __restrict__ h_bf16,
    int total_vecs) {
  const int start = blockIdx.x * 512 + threadIdx.x;
  #pragma unroll
  for (int item = 0; item < 2; ++item) {
    const int vec_idx = start + item * 256;
    if (vec_idx < total_vecs) {
      const int row = vec_idx >> 6;     // / 64
      const int col8 = vec_idx & 63;    // % 64, 8 bf16 per vec
      const int p_base = row * 128 + col8;

      const uint4 v_raw = p_bf16[p_base];
      const uint4 g_raw = p_bf16[p_base + 64];

      const float4 bv0 = b1[col8 * 2];
      const float4 bv1 = b1[col8 * 2 + 1];
      const float4 bg0 = b1[128 + col8 * 2];
      const float4 bg1 = b1[128 + col8 * 2 + 1];

      const float h0 = (bf16_lo_to_f32(v_raw.x) + bv0.x) * sigmoid_f32(bf16_lo_to_f32(g_raw.x) + bg0.x);
      const float h1 = (bf16_hi_to_f32(v_raw.x) + bv0.y) * sigmoid_f32(bf16_hi_to_f32(g_raw.x) + bg0.y);
      const float h2 = (bf16_lo_to_f32(v_raw.y) + bv0.z) * sigmoid_f32(bf16_lo_to_f32(g_raw.y) + bg0.z);
      const float h3 = (bf16_hi_to_f32(v_raw.y) + bv0.w) * sigmoid_f32(bf16_hi_to_f32(g_raw.y) + bg0.w);

      const float h4 = (bf16_lo_to_f32(v_raw.z) + bv1.x) * sigmoid_f32(bf16_lo_to_f32(g_raw.z) + bg1.x);
      const float h5 = (bf16_hi_to_f32(v_raw.z) + bv1.y) * sigmoid_f32(bf16_hi_to_f32(g_raw.z) + bg1.y);
      const float h6 = (bf16_lo_to_f32(v_raw.w) + bv1.z) * sigmoid_f32(bf16_lo_to_f32(g_raw.w) + bg1.z);
      const float h7 = (bf16_hi_to_f32(v_raw.w) + bv1.w) * sigmoid_f32(bf16_hi_to_f32(g_raw.w) + bg1.w);

      h_bf16[vec_idx] = make_uint4(
          pack_bf16x2(h0, h1),
          pack_bf16x2(h2, h3),
          pack_bf16x2(h4, h5),
          pack_bf16x2(h6, h7));
    }
  }
}

// -----------------------------------------------------------------------------
// 3. Fused Cast dy (fp32 -> bf16) + Column Sum for db2 (fp32), width=256.
//    Grid: (num_parts, 1, 1), Block: (64, 4, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void cast_dy_colsum_db2(
    const float4* __restrict__ dy,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ partials,
    int rows) {
  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  const int stride = gridDim.x * 4;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int r = blockIdx.x * 4 + ty; r < rows; r += stride) {
    const float4 g = dy[r * 64 + col4];
    acc.x += g.x;
    acc.y += g.y;
    acc.z += g.z;
    acc.w += g.w;
    dy_bf16[r * 64 + col4] = make_uint2(pack_bf16x2(g.x, g.y), pack_bf16x2(g.z, g.w));
  }

  __shared__ float4 smem[4][64];
  smem[ty][col4] = acc;
  __syncthreads();

  if (ty == 0) {
    float4 s = smem[0][col4];
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
      const float4 t = smem[i][col4];
      s.x += t.x;
      s.y += t.y;
      s.z += t.z;
      s.w += t.w;
    }
    partials[blockIdx.x * 64 + col4] = s;
  }
}

// -----------------------------------------------------------------------------
// 4. Backward Gate + Fused db1 Partial Reduction (width 512 -> 1024):
//    Reads bf16 p_raw[rows, 1024], fp32 b1[1024], bf16 dh[rows, 512].
//    Computes dv, dg in FP32, writes bf16 dp[rows, 1024] and fp32 partials[num_parts, 1024].
//    Grid: (num_parts, 1, 1), Block: (128, 2, 1) — 4 elements/thread (uint2).
// -----------------------------------------------------------------------------
extern "C" __global__ void gate_bwd_bf16_db1(
    const uint2* __restrict__ p_bf16,
    const float4* __restrict__ b1,
    const uint2* __restrict__ dh_bf16,
    uint2* __restrict__ dp_bf16,
    float4* __restrict__ partials,
    int rows) {
  const int col4 = threadIdx.x;  // 0..127 -> cols 4*col4 .. 4*col4+3
  const int ty = threadIdx.y;    // 0..1
  const int stride = gridDim.x * 2;

  const float4 bv = b1[col4];
  const float4 bg = b1[128 + col4];

  float4 acc_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc_g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  for (int r = blockIdx.x * 2 + ty; r < rows; r += stride) {
    const int p_idx = r * 256 + col4;
    const uint2 v_u2 = p_bf16[p_idx];
    const uint2 g_u2 = p_bf16[p_idx + 128];
    const uint2 dh_u2 = dh_bf16[r * 128 + col4];

    const float v0 = bf16_lo_to_f32(v_u2.x) + bv.x;
    const float v1 = bf16_hi_to_f32(v_u2.x) + bv.y;
    const float v2 = bf16_lo_to_f32(v_u2.y) + bv.z;
    const float v3 = bf16_hi_to_f32(v_u2.y) + bv.w;

    const float s0 = sigmoid_f32(bf16_lo_to_f32(g_u2.x) + bg.x);
    const float s1 = sigmoid_f32(bf16_hi_to_f32(g_u2.x) + bg.y);
    const float s2 = sigmoid_f32(bf16_lo_to_f32(g_u2.y) + bg.z);
    const float s3 = sigmoid_f32(bf16_hi_to_f32(g_u2.y) + bg.w);

    const float dh0 = bf16_lo_to_f32(dh_u2.x);
    const float dh1 = bf16_hi_to_f32(dh_u2.x);
    const float dh2 = bf16_lo_to_f32(dh_u2.y);
    const float dh3 = bf16_hi_to_f32(dh_u2.y);

    const float dv0 = dh0 * s0;
    const float dv1 = dh1 * s1;
    const float dv2 = dh2 * s2;
    const float dv3 = dh3 * s3;

    const float dg0 = (dh0 * v0) * (1.0f - s0) * s0;
    const float dg1 = (dh1 * v1) * (1.0f - s1) * s1;
    const float dg2 = (dh2 * v2) * (1.0f - s2) * s2;
    const float dg3 = (dh3 * v3) * (1.0f - s3) * s3;

    acc_v.x += dv0; acc_v.y += dv1; acc_v.z += dv2; acc_v.w += dv3;
    acc_g.x += dg0; acc_g.y += dg1; acc_g.z += dg2; acc_g.w += dg3;

    dp_bf16[p_idx] = make_uint2(pack_bf16x2(dv0, dv1), pack_bf16x2(dv2, dv3));
    dp_bf16[p_idx + 128] = make_uint2(pack_bf16x2(dg0, dg1), pack_bf16x2(dg2, dg3));
  }

  __shared__ float4 smem_v[128];
  __shared__ float4 smem_g[128];
  if (ty == 1) {
    smem_v[col4] = acc_v;
    smem_g[col4] = acc_g;
  }
  __syncthreads();

  if (ty == 0) {
    const float4 tv = smem_v[col4];
    const float4 tg = smem_g[col4];
    acc_v.x += tv.x; acc_v.y += tv.y; acc_v.z += tv.z; acc_v.w += tv.w;
    acc_g.x += tg.x; acc_g.y += tg.y; acc_g.z += tg.z; acc_g.w += tg.w;
    const int p_out = blockIdx.x * 256 + col4;
    partials[p_out] = acc_v;
    partials[p_out + 128] = acc_g;
  }
}

// -----------------------------------------------------------------------------
// 5. Backward RMSNorm + Residual Add (width=256, all FP32):
//    Reads dx_hat, x, gamma, rstd, dy -> writes dx[rows, 256] and dgamma partials.
//    Grid: (num_parts, 1, 1), Block: (32, 8, 1) — 1 warp per row, 0 row-loop sync.
// -----------------------------------------------------------------------------
extern "C" __global__ void rms_norm_residual_bwd_f32(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy,
    float4* __restrict__ dx,
    float4* __restrict__ partials,
    int rows) {
  const int lane = threadIdx.x;  // 0..31
  const int wid = threadIdx.y;   // 0..7
  const int stride = gridDim.x * 8;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];

  float4 acc_dg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc_dg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  for (int r = blockIdx.x * 8 + wid; r < rows; r += stride) {
    const int base = r * 64;
    const float inv = rstd[r];

    const float4 x0 = x[base + lane];
    const float4 x1 = x[base + 32 + lane];
    const float4 u0 = dx_hat[base + lane];
    const float4 u1 = dx_hat[base + 32 + lane];
    const float4 res0 = dy[base + lane];
    const float4 res1 = dy[base + 32 + lane];

    const float xn0x = x0.x * inv, xn0y = x0.y * inv, xn0z = x0.z * inv, xn0w = x0.w * inv;
    const float xn1x = x1.x * inv, xn1y = x1.y * inv, xn1z = x1.z * inv, xn1w = x1.w * inv;

    acc_dg0.x += u0.x * xn0x; acc_dg0.y += u0.y * xn0y; acc_dg0.z += u0.z * xn0z; acc_dg0.w += u0.w * xn0w;
    acc_dg1.x += u1.x * xn1x; acc_dg1.y += u1.y * xn1y; acc_dg1.z += u1.z * xn1z; acc_dg1.w += u1.w * xn1w;

    const float gu0x = g0.x * u0.x, gu0y = g0.y * u0.y, gu0z = g0.z * u0.z, gu0w = g0.w * u0.w;
    const float gu1x = g1.x * u1.x, gu1y = g1.y * u1.y, gu1z = g1.z * u1.z, gu1w = g1.w * u1.w;

    float dot = gu0x * xn0x + gu0y * xn0y + gu0z * xn0z + gu0w * xn0w
              + gu1x * xn1x + gu1y * xn1y + gu1z * xn1z + gu1w * xn1w;
    dot = warp_allreduce_sum(dot);
    const float mean_dot = dot * (1.0f / 256.0f);

    dx[base + lane] = make_float4(
        res0.x + inv * (gu0x - xn0x * mean_dot),
        res0.y + inv * (gu0y - xn0y * mean_dot),
        res0.z + inv * (gu0z - xn0z * mean_dot),
        res0.w + inv * (gu0w - xn0w * mean_dot));
    dx[base + 32 + lane] = make_float4(
        res1.x + inv * (gu1x - xn1x * mean_dot),
        res1.y + inv * (gu1y - xn1y * mean_dot),
        res1.z + inv * (gu1z - xn1z * mean_dot),
        res1.w + inv * (gu1w - xn1w * mean_dot));
  }

  __shared__ float4 smem0[8][32];
  __shared__ float4 smem1[8][32];
  smem0[wid][lane] = acc_dg0;
  smem1[wid][lane] = acc_dg1;
  __syncthreads();

  if (wid == 0) {
    float4 s0 = smem0[0][lane];
    float4 s1 = smem1[0][lane];
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
      const float4 t0 = smem0[i][lane];
      const float4 t1 = smem1[i][lane];
      s0.x += t0.x; s0.y += t0.y; s0.z += t0.z; s0.w += t0.w;
      s1.x += t1.x; s1.y += t1.y; s1.z += t1.z; s1.w += t1.w;
    }
    partials[blockIdx.x * 64 + lane] = s0;
    partials[blockIdx.x * 64 + 32 + lane] = s1;
  }
}

// -----------------------------------------------------------------------------
// 6. Deterministic Stage-2 Partial Reduction: partials[num_parts, cols] -> out[cols]
//    Grid: ((cols + 255) / 256, 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
extern "C" __global__ void reduce_partials_f32(
    const float* __restrict__ partials,
    float* __restrict__ out,
    int num_parts,
    int cols) {
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= cols) return;
  float sum = 0.0f;
  for (int p = 0; p < num_parts; ++p) {
    sum += partials[p * cols + col];
  }
  out[col] = sum;
}

// -----------------------------------------------------------------------------
// 7. Safety fallback: in-place fp32 bias add y[rows, 256] += bias[256]
// -----------------------------------------------------------------------------
extern "C" __global__ void add_bias_w256_f32_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    int rows) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * 64;
  if (idx < total) {
    const int col4 = idx & 63;
    float4 v = y[idx];
    const float4 b = bias[col4];
    v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
    y[idx] = v;
  }
}
