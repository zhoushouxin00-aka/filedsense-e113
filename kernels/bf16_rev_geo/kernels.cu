// Pure CUDA C++17 device kernels for BF16-resident NC Reverse-Edge (R) and Geometry (G) blocks.
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
// All elementwise arithmetic (LayerNorm, SiLU, bias, affine reductions, residual stream)
// runs in IEEE FP32 registers; only DRAM activation/gradient storage uses BF16 where appropriate.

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

__device__ __forceinline__ float silu_fwd_f32(float x) {
  const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
  return __fmul_rn(x, sig);
}

__device__ __forceinline__ float silu_bwd_f32(float g, float x) {
  const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
  const float slope = __fmaf_rn(x, __fsub_rn(1.0f, sig), 1.0f);
  return __fmul_rn(__fmul_rn(g, sig), slope);
}

// =============================================================================
// Shared helpers: cast_f32_to_bf16, cast_colsum_w256, add_bias_w256,
// add_bias_residual_w256, reduce_partials_f32
// =============================================================================

extern "C" __global__ void cast_f32_to_bf16_vec4(
    const float4* __restrict__ src,
    uint2* __restrict__ dst,
    int total_vec4) {
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec4; idx += stride) {
    const float4 v = src[idx];
    dst[idx] = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
  }
}

extern "C" __global__ void add_bias_w256_f32_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    int rows) {
  const int total_vecs = rows * 64;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;
  const int col = idx & 63;
  const float4 v = y[idx];
  const float4 b = bias[col];
  y[idx] = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
}

extern "C" __global__ void add_bias_residual_w256_f32(
    const float4* __restrict__ update,
    const float4* __restrict__ residual,
    const float4* __restrict__ bias,
    float4* __restrict__ out,
    int rows) {
  const int total_vecs = rows * 64;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;
  const int col = idx & 63;
  const float4 u = update[idx];
  const float4 r = residual[idx];
  const float4 b = bias[col];
  out[idx] = make_float4(
      r.x + (u.x + b.x),
      r.y + (u.y + b.y),
      r.z + (u.z + b.z),
      r.w + (u.w + b.w));
}

// Cast FP32 dy[rows, 256] -> BF16 dy_bf16[rows, 256] AND accumulate FP32 column sum partials[num_parts, 256].
// Grid: (num_parts, 1, 1), Block: (64, 4, 1) — 64 float4 cols = 256 floats.
extern "C" __global__ void cast_dy_colsum_w256(
    const float4* __restrict__ dy,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ partials,
    int rows) {
  const int col = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int step = gridDim.x * 4;
  int row = blockIdx.x * 4 + ty;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (; row < rows; row += step) {
    const int idx = row * 64 + col;
    const float4 v = dy[idx];
    dy_bf16[idx] = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }

  __shared__ float4 smem[4][64];
  smem[ty][col] = acc;
  __syncthreads();
  if (ty == 0) {
    const float4 s0 = smem[0][col];
    const float4 s1 = smem[1][col];
    const float4 s2 = smem[2][col];
    const float4 s3 = smem[3][col];
    partials[blockIdx.x * 64 + col] = make_float4(
        (s0.x + s1.x) + (s2.x + s3.x),
        (s0.y + s1.y) + (s2.y + s3.y),
        (s0.z + s1.z) + (s2.z + s3.z),
        (s0.w + s1.w) + (s2.w + s3.w));
  }
}

// Generic FP32 reduction: partials[num_parts, cols] -> out[cols].
// Grid: ((cols + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void reduce_partials_f32(
    const float* __restrict__ partials,
    float* __restrict__ out,
    int num_parts,
    int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float sum = 0.0f;
  for (int p = 0; p < num_parts; ++p) {
    sum += partials[static_cast<long long>(p) * cols + c];
  }
  out[c] = sum;
}

// =============================================================================
// Block R (Reverse-Edge Fusion): width 256 -> packed 512 -> MLP 512->512->256
// =============================================================================

struct Moments {
  float mean;
  float sum;
};

__device__ __forceinline__ void welford_update(Moments& value, float x, float inv_count) {
  const float delta = __fsub_rn(x, value.mean);
  value.mean = __fmaf_rn(delta, inv_count, value.mean);
  value.sum = __fmaf_rn(delta, __fsub_rn(x, value.mean), value.sum);
}

__device__ __forceinline__ Moments welford_combine(Moments first, Moments second, float count) {
  const float delta = __fsub_rn(first.mean, second.mean);
  const float square = __fmul_rn(__fmul_rn(delta, delta), count);
  return {__fmaf_rn(second.mean, 0.5f, __fmul_rn(first.mean, 0.5f)),
          __fmaf_rn(square, 0.5f, __fadd_rn(first.sum, second.sum))};
}

__device__ __forceinline__ Moments warp_moments(float4 x) {
  Moments value{0.0f, 0.0f};
  welford_update(value, x.x, 1.0f);
  welford_update(value, x.y, 0.5f);
  welford_update(value, x.z, 1.0f / 3.0f);
  welford_update(value, x.w, 0.25f);
  #pragma unroll
  for (int offset = 16, count = 4; offset > 0; offset >>= 1, count *= 2) {
    const Moments other{__shfl_down_sync(0xffffffffu, value.mean, offset),
                        __shfl_down_sync(0xffffffffu, value.sum, offset)};
    value = welford_combine(value, other, static_cast<float>(count));
  }
  return value;
}

__device__ __forceinline__ float ln_affine(float x, float mean, float inv, float weight, float bias) {
  return __fmaf_rn(weight, __fmul_rn(inv, __fsub_rn(x, mean)), bias);
}

__device__ __forceinline__ void write_normed_bf16(
    uint2* normalized_bf16, int row, int column, float4 value, float2 stats,
    float4 gamma, float4 beta) {
  const float y0 = ln_affine(value.x, stats.x, stats.y, gamma.x, beta.x);
  const float y1 = ln_affine(value.y, stats.x, stats.y, gamma.y, beta.y);
  const float y2 = ln_affine(value.z, stats.x, stats.y, gamma.z, beta.z);
  const float y3 = ln_affine(value.w, stats.x, stats.y, gamma.w, beta.w);
  normalized_bf16[static_cast<long long>(row) * 128 + column] =
      make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
}

// Paired reverse LayerNorm forward: FP32 edges (+ optional baseline -> residual) -> BF16 normed[E, 512] + FP32 mean/inv.
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void paired_rev_fwd_f32_to_bf16(
    const float4* __restrict__ edges,
    const float4* __restrict__ baseline,
    const float4* __restrict__ weight,
    const float4* __restrict__ bias,
    const float* __restrict__ cutoff,
    const long long* __restrict__ reverse,
    const unsigned char* __restrict__ valid,
    float4* __restrict__ residual,
    uint2* __restrict__ normalized_bf16,
    float* __restrict__ mean_out,
    float* __restrict__ inv_out,
    float eps,
    int rows) {
  const int owner = static_cast<int>(blockIdx.x);
  if (owner >= rows) return;
  const bool exists = valid[owner] != 0;
  const int mate = exists ? static_cast<int>(reverse[owner]) : owner;
  if (exists && mate < owner) {
    return;
  }
  const bool distinct = exists && mate != owner;
  const int thread = threadIdx.x;
  const int half = thread >> 6;
  const int column = thread & 63;
  const int row = (half == 0) ? owner : mate;
  const bool read = (half == 0 || exists) && cutoff[row] > 0.0f;
  const float4 value = read
      ? edges[static_cast<long long>(row) * 64 + column]
      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ Moments warp[4];
  __shared__ float2 stats[2];
  const Moments local = warp_moments(value);
  if ((thread & 31) == 0) {
    warp[thread >> 5] = local;
  }
  __syncthreads();
  if (thread == 0 || (thread == 64 && distinct)) {
    const int left = half * 2;
    const int right = left ^ 2;
    const Moments even = welford_combine(warp[left], warp[right], 128.0f);
    const Moments odd = welford_combine(warp[left + 1], warp[right + 1], 128.0f);
    const Moments all = welford_combine(even, odd, 256.0f);
    const float rstd = rsqrtf(__fadd_rn(__fmul_rn(all.sum, 0.001953125f), eps));
    stats[half] = make_float2(all.mean, rstd);
    mean_out[row] = all.mean;
    inv_out[row] = rstd;
  }
  __syncthreads();

  write_normed_bf16(normalized_bf16, owner, thread, value, stats[0], weight[thread], bias[thread]);
  if (distinct) {
    write_normed_bf16(normalized_bf16, mate, thread ^ 64, value, stats[1],
                      weight[thread ^ 64], bias[thread ^ 64]);
  }
  if (residual != nullptr && (half == 0 || distinct)) {
    const float4 prior = baseline[static_cast<long long>(row) * 64 + column];
    residual[static_cast<long long>(row) * 64 + column] = make_float4(
        __fadd_rn(prior.x, value.x), __fadd_rn(prior.y, value.y),
        __fadd_rn(prior.z, value.z), __fadd_rn(prior.w, value.w));
  }
}

// Forward SiLU + FP32 bias on BF16 preactivation [E, 512] -> BF16 h[E, 512].
// Grid: ((rows * 64 + 255) / 256, 1, 1), Block: (256, 1, 1). Each thread handles 1 uint4 = 8 bf16.
extern "C" __global__ void silu_bias_fwd_bf16_w512(
    const uint4* __restrict__ p_bf16,
    const float4* __restrict__ bias,
    uint4* __restrict__ h_bf16,
    int total_vecs) {
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs; idx += stride) {
    const int col = idx & 63;  // 0..63 (each uint4 = 8 elements = 2 float4 bias)
    const uint4 p = p_bf16[idx];
    const float4 b0 = bias[col * 2];
    const float4 b1 = bias[col * 2 + 1];

    const float x0 = bf16_lo_to_f32(p.x) + b0.x;
    const float x1 = bf16_hi_to_f32(p.x) + b0.y;
    const float x2 = bf16_lo_to_f32(p.y) + b0.z;
    const float x3 = bf16_hi_to_f32(p.y) + b0.w;
    const float x4 = bf16_lo_to_f32(p.z) + b1.x;
    const float x5 = bf16_hi_to_f32(p.z) + b1.y;
    const float x6 = bf16_lo_to_f32(p.w) + b1.z;
    const float x7 = bf16_hi_to_f32(p.w) + b1.w;

    h_bf16[idx] = make_uint4(
        pack_bf16x2(silu_fwd_f32(x0), silu_fwd_f32(x1)),
        pack_bf16x2(silu_fwd_f32(x2), silu_fwd_f32(x3)),
        pack_bf16x2(silu_fwd_f32(x4), silu_fwd_f32(x5)),
        pack_bf16x2(silu_fwd_f32(x6), silu_fwd_f32(x7)));
  }
}

// Backward SiLU + FP32 bias on BF16 [E, 512]: reads dh_bf16, p_bf16, b0_f32 -> writes dp0_bf16 + db0 partials[num_parts, 512].
// Grid: (2, num_parts, 1), Block: (32, 4, 1).
// Each lane handles 1 uint4 = 8 cols; blockIdx.x in {0, 1} covers 64 uint4 = 512 cols.
extern "C" __global__ void silu_bwd_bf16_db0_w512(
    const uint4* __restrict__ dh_bf16,
    const uint4* __restrict__ p_bf16,
    const float4* __restrict__ bias,
    uint4* __restrict__ dp_bf16,
    float4* __restrict__ partials,
    int rows) {
  const int lane = threadIdx.x;  // 0..31
  const int ty = threadIdx.y;    // 0..3
  const int col = blockIdx.x * 32 + lane;  // 0..63 (each = 8 cols)

  const float4 b0 = bias[col * 2];
  const float4 b1 = bias[col * 2 + 1];

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  const int step = gridDim.y * 4;
  for (int row = blockIdx.y * 4 + ty; row < rows; row += step) {
    const long long addr = static_cast<long long>(row) * 64 + col;
    const uint4 g = dh_bf16[addr];
    const uint4 p = p_bf16[addr];

    const float d0 = silu_bwd_f32(bf16_lo_to_f32(g.x), bf16_lo_to_f32(p.x) + b0.x);
    const float d1 = silu_bwd_f32(bf16_hi_to_f32(g.x), bf16_hi_to_f32(p.x) + b0.y);
    const float d2 = silu_bwd_f32(bf16_lo_to_f32(g.y), bf16_lo_to_f32(p.y) + b0.z);
    const float d3 = silu_bwd_f32(bf16_hi_to_f32(g.y), bf16_hi_to_f32(p.y) + b0.w);
    const float d4 = silu_bwd_f32(bf16_lo_to_f32(g.z), bf16_lo_to_f32(p.z) + b1.x);
    const float d5 = silu_bwd_f32(bf16_hi_to_f32(g.z), bf16_hi_to_f32(p.z) + b1.y);
    const float d6 = silu_bwd_f32(bf16_lo_to_f32(g.w), bf16_lo_to_f32(p.w) + b1.z);
    const float d7 = silu_bwd_f32(bf16_hi_to_f32(g.w), bf16_hi_to_f32(p.w) + b1.w);

    dp_bf16[addr] = make_uint4(
        pack_bf16x2(d0, d1), pack_bf16x2(d2, d3),
        pack_bf16x2(d4, d5), pack_bf16x2(d6, d7));

    a0 += d0; a1 += d1; a2 += d2; a3 += d3;
    a4 += d4; a5 += d5; a6 += d6; a7 += d7;
  }

  __shared__ float4 smem0[4][32];
  __shared__ float4 smem1[4][32];
  smem0[ty][lane] = make_float4(a0, a1, a2, a3);
  smem1[ty][lane] = make_float4(a4, a5, a6, a7);
  __syncthreads();
  if (ty == 0) {
    const float4 p00 = smem0[0][lane], p01 = smem0[1][lane], p02 = smem0[2][lane], p03 = smem0[3][lane];
    const float4 p10 = smem1[0][lane], p11 = smem1[1][lane], p12 = smem1[2][lane], p13 = smem1[3][lane];
    const long long out_base = static_cast<long long>(blockIdx.y) * 128 + col * 2;
    partials[out_base] = make_float4(
        (p00.x + p01.x) + (p02.x + p03.x),
        (p00.y + p01.y) + (p02.y + p03.y),
        (p00.z + p01.z) + (p02.z + p03.z),
        (p00.w + p01.w) + (p02.w + p03.w));
    partials[out_base + 1] = make_float4(
        (p10.x + p11.x) + (p12.x + p13.x),
        (p10.y + p11.y) + (p12.y + p13.y),
        (p10.z + p11.z) + (p12.z + p13.z),
        (p10.w + p11.w) + (p12.w + p13.w));
  }
}

__device__ __forceinline__ float4 native_dx_128(
    float4 x, float4 dy, float4 gamma, float m, float inv, float smem_red[2][4]) {
  float sum_a = 0.0f;
  float sum_b = 0.0f;
  auto accum = [&](float xi, float gi, float wi) {
    const float prod = __fmul_rn(gi, wi);
    sum_a = __fadd_rn(sum_a, prod);
    sum_b = __fmaf_rn(__fmul_rn(prod, __fsub_rn(xi, m)), inv, sum_b);
  };
  accum(x.x, dy.x, gamma.x);
  accum(x.y, dy.y, gamma.y);
  accum(x.z, dy.z, gamma.z);
  accum(x.w, dy.w, gamma.w);

  #pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum_a = __fadd_rn(sum_a, __shfl_down_sync(0xffffffffu, sum_a, delta));
    sum_b = __fadd_rn(sum_b, __shfl_down_sync(0xffffffffu, sum_b, delta));
  }
  if ((threadIdx.x & 31) == 0) {
    smem_red[0][threadIdx.x >> 5] = sum_a;
    smem_red[1][threadIdx.x >> 5] = sum_b;
  }
  __syncthreads();
  const float a = __fadd_rn(__fadd_rn(smem_red[0][0], smem_red[0][2]),
                            __fadd_rn(smem_red[0][1], smem_red[0][3]));
  const float b = __fadd_rn(__fadd_rn(smem_red[1][0], smem_red[1][2]),
                            __fadd_rn(smem_red[1][1], smem_red[1][3]));
  __syncthreads();

  const float scale_inv = __fmul_rn(0.001953125f, inv);
  auto finish = [&](float xi, float gi, float wi) {
    const float corr = __fmul_rn(__fmul_rn(__fsub_rn(xi, m), inv), b);
    const float dxi = __fmaf_rn(__fmul_rn(512.0f, wi), gi, -corr);
    return __fmul_rn(__fsub_rn(dxi, a), scale_inv);
  };
  return make_float4(
      finish(x.x, dy.x, gamma.x),
      finish(x.y, dy.y, gamma.y),
      finish(x.z, dy.z, gamma.z),
      finish(x.w, dy.w, gamma.w));
}

__device__ __forceinline__ float4 load_bf16x4_as_f32(const uint2* ptr, long long idx) {
  const uint2 v = ptr[idx];
  return make_float4(
      bf16_lo_to_f32(v.x), bf16_hi_to_f32(v.x),
      bf16_lo_to_f32(v.y), bf16_hi_to_f32(v.y));
}

__device__ __forceinline__ void write_edge_vjp_exact(
    float4* __restrict__ output,
    const float4* __restrict__ residual,
    int row,
    int column,
    float4 direct,
    float4 reflected,
    bool active) {
  auto pos_zero = [](float v) { return v == 0.0f ? 0.0f : v; };
  reflected = make_float4(pos_zero(reflected.x), pos_zero(reflected.y),
                          pos_zero(reflected.z), pos_zero(reflected.w));
  if (active) {
    const float4 skip = residual[static_cast<long long>(row) * 64 + column];
    output[static_cast<long long>(row) * 64 + column] = make_float4(
        __fadd_rn(__fadd_rn(direct.x, skip.x), reflected.x),
        __fadd_rn(__fadd_rn(direct.y, skip.y), reflected.y),
        __fadd_rn(__fadd_rn(direct.z, skip.z), reflected.z),
        __fadd_rn(__fadd_rn(direct.w, skip.w), reflected.w));
  } else {
    output[static_cast<long long>(row) * 64 + column] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

// Paired reverse LayerNorm backward reading BF16 upstream[E, 512], FP32 edges/weight/mean/inv/residual_grad.
// Writes FP32 d_edges[E, 256] and FP32 partials_dg/partials_db[num_ctas, 512].
// Grid: (num_ctas, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void paired_rev_bwd_bf16_to_f32(
    const float4* __restrict__ edges,
    const uint2* __restrict__ upstream_bf16,
    const float4* __restrict__ weight,
    const float* __restrict__ mean,
    const float* __restrict__ inverse,
    const float4* __restrict__ residual_grad,
    const float* __restrict__ cutoff,
    const long long* __restrict__ reverse,
    const unsigned char* __restrict__ valid,
    int rows,
    float4* __restrict__ d_edges,
    float4* __restrict__ partials_dg,
    float4* __restrict__ partials_db) {
  const int thread = threadIdx.x;  // 0..127
  const int half = thread >> 6;    // 0 or 1
  const int column = thread & 63;  // 0..63

  const float4 gamma = weight[thread];
  float4 acc_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc_db = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ float4 smem_vec[2][64];
  __shared__ float smem_red[2][4];

  auto accum_affine = [&](float4 x, float4 dy, float m, float inv) {
    acc_dg.x = __fmaf_rn(__fmul_rn(dy.x, __fsub_rn(x.x, m)), inv, acc_dg.x);
    acc_dg.y = __fmaf_rn(__fmul_rn(dy.y, __fsub_rn(x.y, m)), inv, acc_dg.y);
    acc_dg.z = __fmaf_rn(__fmul_rn(dy.z, __fsub_rn(x.z, m)), inv, acc_dg.z);
    acc_dg.w = __fmaf_rn(__fmul_rn(dy.w, __fsub_rn(x.w, m)), inv, acc_dg.w);
    acc_db.x = __fadd_rn(acc_db.x, dy.x);
    acc_db.y = __fadd_rn(acc_db.y, dy.y);
    acc_db.z = __fadd_rn(acc_db.z, dy.z);
    acc_db.w = __fadd_rn(acc_db.w, dy.w);
  };

  for (int owner = static_cast<int>(blockIdx.x); owner < rows; owner += static_cast<int>(gridDim.x)) {
    const bool exists = valid[owner] != 0;
    const int mate = exists ? static_cast<int>(reverse[owner]) : owner;
    if (exists && mate < owner) {
      continue;
    }
    const bool distinct = exists && mate != owner;
    const bool active_owner = cutoff[owner] > 0.0f;
    const bool active_mate = exists && (cutoff[mate] > 0.0f);

    const int load_row = (half == 0) ? owner : mate;
    const bool do_load = (half == 0) ? active_owner : active_mate;
    smem_vec[half][column] = do_load
        ? edges[static_cast<long long>(load_row) * 64 + column]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();

    const float4 x_owner = smem_vec[half][column];
    const float4 dy_owner = load_bf16x4_as_f32(upstream_bf16, static_cast<long long>(owner) * 128 + thread);
    const float m_owner = mean[owner];
    const float inv_owner = inverse[owner];
    accum_affine(x_owner, dy_owner, m_owner, inv_owner);
    const float4 dx_owner = native_dx_128(x_owner, dy_owner, gamma, m_owner, inv_owner, smem_red);

    if (distinct) {
      const float4 x_mate = smem_vec[1 ^ half][column];
      __syncthreads();
      const float4 dy_mate = load_bf16x4_as_f32(upstream_bf16, static_cast<long long>(mate) * 128 + thread);
      const float m_mate = mean[mate];
      const float inv_mate = inverse[mate];
      accum_affine(x_mate, dy_mate, m_mate, inv_mate);
      const float4 dx_mate = native_dx_128(x_mate, dy_mate, gamma, m_mate, inv_mate, smem_red);

      if (half == 0) {
        smem_vec[1][column] = dx_mate;
      } else {
        smem_vec[0][column] = dx_mate;
      }
      __syncthreads();

      const int out_row = (half == 0) ? owner : mate;
      const bool out_active = (half == 0) ? active_owner : active_mate;
      const float4 out_direct = (half == 0) ? dx_owner : smem_vec[1][column];
      const float4 out_refl = (half == 0) ? smem_vec[0][column] : dx_owner;
      write_edge_vjp_exact(d_edges, residual_grad, out_row, column, out_direct, out_refl, out_active);
    } else {
      if (half == 1) {
        smem_vec[0][column] = exists ? dx_owner : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      __syncthreads();
      if (half == 0) {
        write_edge_vjp_exact(d_edges, residual_grad, owner, column, dx_owner, smem_vec[0][column], active_owner);
      }
    }
    __syncthreads();
  }

  partials_dg[static_cast<long long>(blockIdx.x) * 128 + thread] = acc_dg;
  partials_db[static_cast<long long>(blockIdx.x) * 128 + thread] = acc_db;
}

// =============================================================================
// Block G (Geometry Re-injection, 15 blocks grouped): width 256, stacked 3840
// =============================================================================

// Forward add + FP32 bias + SiLU on BF16 p_init_all[E, 3840] (block k) + p_msg[E, 256] + b0_f32[256]
// -> hidden_bf16[E, 256], preact_bf16[E, 256].
// Grid: ((rows * 32 + 255) / 256, 1, 1), Block: (256, 1, 1). Each thread handles 1 uint4 = 8 cols.
extern "C" __global__ void geo_add_silu_bias_fwd_bf16(
    const uint4* __restrict__ p_init_all_bf16,
    int block_idx,
    const uint4* __restrict__ p_msg_bf16,
    const float4* __restrict__ b0_f32,
    uint4* __restrict__ hidden_bf16,
    uint4* __restrict__ preact_bf16,
    int rows) {
  const int total_vecs = rows * 32;  // 256 / 8 = 32 uint4 per row
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs; idx += stride) {
    const int row = idx >> 5;
    const int col = idx & 31;  // 0..31
    const uint4 a = p_init_all_bf16[static_cast<long long>(row) * 480 + block_idx * 32 + col];
    const uint4 b = p_msg_bf16[idx];
    const float4 bias0 = b0_f32[col * 2];
    const float4 bias1 = b0_f32[col * 2 + 1];

    const float p0 = (bf16_lo_to_f32(a.x) + bf16_lo_to_f32(b.x)) + bias0.x;
    const float p1 = (bf16_hi_to_f32(a.x) + bf16_hi_to_f32(b.x)) + bias0.y;
    const float p2 = (bf16_lo_to_f32(a.y) + bf16_lo_to_f32(b.y)) + bias0.z;
    const float p3 = (bf16_hi_to_f32(a.y) + bf16_hi_to_f32(b.y)) + bias0.w;
    const float p4 = (bf16_lo_to_f32(a.z) + bf16_lo_to_f32(b.z)) + bias1.x;
    const float p5 = (bf16_hi_to_f32(a.z) + bf16_hi_to_f32(b.z)) + bias1.y;
    const float p6 = (bf16_lo_to_f32(a.w) + bf16_lo_to_f32(b.w)) + bias1.z;
    const float p7 = (bf16_hi_to_f32(a.w) + bf16_hi_to_f32(b.w)) + bias1.w;

    preact_bf16[idx] = make_uint4(
        pack_bf16x2(p0, p1), pack_bf16x2(p2, p3),
        pack_bf16x2(p4, p5), pack_bf16x2(p6, p7));
    hidden_bf16[idx] = make_uint4(
        pack_bf16x2(silu_fwd_f32(p0), silu_fwd_f32(p1)),
        pack_bf16x2(silu_fwd_f32(p2), silu_fwd_f32(p3)),
        pack_bf16x2(silu_fwd_f32(p4), silu_fwd_f32(p5)),
        pack_bf16x2(silu_fwd_f32(p6), silu_fwd_f32(p7)));
  }
}

// Backward SiLU + scatter into dp_init_all_bf16[E, 3840] (block k) + optional dp_msg_bf16[E, 256] + db0 partials[num_parts, 256].
// Grid: (1, num_parts, 1), Block: (32, 4, 1).
extern "C" __global__ void geo_silu_bwd_scatter_db0_bf16(
    const uint4* __restrict__ dh_bf16,
    const uint4* __restrict__ preact_bf16,
    int block_idx,
    int rows,
    uint4* __restrict__ dp_msg_bf16,       // nullable (nullptr skips duplicate write!)
    uint4* __restrict__ dp_init_all_bf16,  // [E, 3840] (480 uint4/row)
    float4* __restrict__ partials) {
  const int col = threadIdx.x;  // 0..31 (32 * 8 = 256 cols)
  const int ty = threadIdx.y;   // 0..3

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  const int step = gridDim.y * 4;
  for (int row = blockIdx.y * 4 + ty; row < rows; row += step) {
    const long long addr = static_cast<long long>(row) * 32 + col;
    const uint4 g = dh_bf16[addr];
    const uint4 x = preact_bf16[addr];

    const float d0 = silu_bwd_f32(bf16_lo_to_f32(g.x), bf16_lo_to_f32(x.x));
    const float d1 = silu_bwd_f32(bf16_hi_to_f32(g.x), bf16_hi_to_f32(x.x));
    const float d2 = silu_bwd_f32(bf16_lo_to_f32(g.y), bf16_lo_to_f32(x.y));
    const float d3 = silu_bwd_f32(bf16_hi_to_f32(g.y), bf16_hi_to_f32(x.y));
    const float d4 = silu_bwd_f32(bf16_lo_to_f32(g.z), bf16_lo_to_f32(x.z));
    const float d5 = silu_bwd_f32(bf16_hi_to_f32(g.z), bf16_hi_to_f32(x.z));
    const float d6 = silu_bwd_f32(bf16_lo_to_f32(g.w), bf16_lo_to_f32(x.w));
    const float d7 = silu_bwd_f32(bf16_hi_to_f32(g.w), bf16_hi_to_f32(x.w));

    const uint4 dp = make_uint4(
        pack_bf16x2(d0, d1), pack_bf16x2(d2, d3),
        pack_bf16x2(d4, d5), pack_bf16x2(d6, d7));
    if (dp_msg_bf16 != nullptr) {
      dp_msg_bf16[addr] = dp;
    }
    dp_init_all_bf16[static_cast<long long>(row) * 480 + block_idx * 32 + col] = dp;

    a0 += d0; a1 += d1; a2 += d2; a3 += d3;
    a4 += d4; a5 += d5; a6 += d6; a7 += d7;
  }

  __shared__ float4 smem0[4][32];
  __shared__ float4 smem1[4][32];
  smem0[ty][col] = make_float4(a0, a1, a2, a3);
  smem1[ty][col] = make_float4(a4, a5, a6, a7);
  __syncthreads();
  if (ty == 0) {
    const float4 p00 = smem0[0][col], p01 = smem0[1][col], p02 = smem0[2][col], p03 = smem0[3][col];
    const float4 p10 = smem1[0][col], p11 = smem1[1][col], p12 = smem1[2][col], p13 = smem1[3][col];
    const long long out_base = static_cast<long long>(blockIdx.y) * 64 + col * 2;
    partials[out_base] = make_float4(
        (p00.x + p01.x) + (p02.x + p03.x),
        (p00.y + p01.y) + (p02.y + p03.y),
        (p00.z + p01.z) + (p02.z + p03.z),
        (p00.w + p01.w) + (p02.w + p03.w));
    partials[out_base + 1] = make_float4(
        (p10.x + p11.x) + (p12.x + p13.x),
        (p10.y + p11.y) + (p12.y + p13.y),
        (p10.z + p11.z) + (p12.z + p13.z),
        (p10.w + p11.w) + (p12.w + p13.w));
  }
}

// Backward SiLU reading BF16 dh/preact, scattering FP32 dp into dp_init_all_f32[E, 3840] (for fp32init variant)
// + FP32 db0 partials[num_parts, 256].
// Grid: (1, num_parts, 1), Block: (32, 4, 1).
extern "C" __global__ void geo_silu_bwd_scatter_f32_db0(
    const uint4* __restrict__ dh_bf16,
    const uint4* __restrict__ preact_bf16,
    int block_idx,
    int rows,
    float4* __restrict__ dp_init_all_f32,  // [E, 3840] (960 float4/row)
    float4* __restrict__ partials) {
  const int col = threadIdx.x;  // 0..31 (each handles 8 cols = 2 float4)
  const int ty = threadIdx.y;   // 0..3

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  const int step = gridDim.y * 4;
  for (int row = blockIdx.y * 4 + ty; row < rows; row += step) {
    const long long addr = static_cast<long long>(row) * 32 + col;
    const uint4 g = dh_bf16[addr];
    const uint4 x = preact_bf16[addr];

    const float d0 = silu_bwd_f32(bf16_lo_to_f32(g.x), bf16_lo_to_f32(x.x));
    const float d1 = silu_bwd_f32(bf16_hi_to_f32(g.x), bf16_hi_to_f32(x.x));
    const float d2 = silu_bwd_f32(bf16_lo_to_f32(g.y), bf16_lo_to_f32(x.y));
    const float d3 = silu_bwd_f32(bf16_hi_to_f32(g.y), bf16_hi_to_f32(x.y));
    const float d4 = silu_bwd_f32(bf16_lo_to_f32(g.z), bf16_lo_to_f32(x.z));
    const float d5 = silu_bwd_f32(bf16_hi_to_f32(g.z), bf16_hi_to_f32(x.z));
    const float d6 = silu_bwd_f32(bf16_lo_to_f32(g.w), bf16_lo_to_f32(x.w));
    const float d7 = silu_bwd_f32(bf16_hi_to_f32(g.w), bf16_hi_to_f32(x.w));

    const long long dst_base = static_cast<long long>(row) * 960 + block_idx * 64 + col * 2;
    dp_init_all_f32[dst_base] = make_float4(d0, d1, d2, d3);
    dp_init_all_f32[dst_base + 1] = make_float4(d4, d5, d6, d7);

    a0 += d0; a1 += d1; a2 += d2; a3 += d3;
    a4 += d4; a5 += d5; a6 += d6; a7 += d7;
  }

  __shared__ float4 smem0[4][32];
  __shared__ float4 smem1[4][32];
  smem0[ty][col] = make_float4(a0, a1, a2, a3);
  smem1[ty][col] = make_float4(a4, a5, a6, a7);
  __syncthreads();
  if (ty == 0) {
    const float4 p00 = smem0[0][col], p01 = smem0[1][col], p02 = smem0[2][col], p03 = smem0[3][col];
    const float4 p10 = smem1[0][col], p11 = smem1[1][col], p12 = smem1[2][col], p13 = smem1[3][col];
    const long long out_base = static_cast<long long>(blockIdx.y) * 64 + col * 2;
    partials[out_base] = make_float4(
        (p00.x + p01.x) + (p02.x + p03.x),
        (p00.y + p01.y) + (p02.y + p03.y),
        (p00.z + p01.z) + (p02.z + p03.z),
        (p00.w + p01.w) + (p02.w + p03.w));
    partials[out_base + 1] = make_float4(
        (p10.x + p11.x) + (p12.x + p13.x),
        (p10.y + p11.y) + (p12.y + p13.y),
        (p10.z + p11.z) + (p12.z + p13.z),
        (p10.w + p11.w) + (p12.w + p13.w));
  }
}
