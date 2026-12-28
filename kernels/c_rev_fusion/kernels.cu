// Pure CUDA C++17 device kernels for Stage-3 Fusion #1:
// Fused Reverse-Edge LayerNorm(W=512) + MLP(512 -> SiLU -> 512 -> 256) + Residual (sm_120).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
//
// Precision contract (100% FP32 exact math on all norm/activation/dgrad paths):
//   - Fwd: ln_fwd_w512_f32_and_bf16 outputs y_f32 (for TF32/FP32 w1), y_bf16 (for plain wgrad dW1_fwd),
//     mean, rstd in ONE single-pass warp-shuffle float4 sweep (eliminates redundant x_c read/cast in silu_fwd!).
//   - B1:  ln_b1_w512_f32 computes exact FP32 LayerNorm dx in ONE single-pass 2-warp/row sweep.
//   - B2 (from B1): ln_b2_w512_f32_dual uses 2 warps (64 threads x 2 float4) per row (halving register
//     pressure vs 1-warp 4-turn kernel for 2x occupancy + full FMA), outputs u_y_f32, fused u_y_bf16
//     (eliminates cast_f32_to_bf16_vec4!), d_packed_b1 (via st.global.cs), and d_ln_w_b1 partials.
//   - B2 (from Fwd): ln_bwd_accum_affine_w512_f32 fuses LayerNorm dx + dgamma + dbeta + prior_d_packed_b1
//     accumulation into ONE single-pass sweep (eliminates PyTorch native_layer_norm_backward,
//     slow 813 GB/s reverse_affine_columns, AND 2.41 ms ReverseNorm aten::add [E,512]!).

using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;

constexpr int kVec4Cols = 128;  // 512 / 4
constexpr float kInvWidth = 1.0f / 512.0f;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_f4_to_bf16_u2(const float4& v) {
  return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float4 f4_add(const float4& a, const float4& b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 f4_sub_s(const float4& a, float s) {
  return make_float4(a.x - s, a.y - s, a.z - s, a.w - s);
}

__device__ __forceinline__ float4 f4_mul(const float4& a, const float4& b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float f4_sum(const float4& a) {
  return (a.x + a.y) + (a.z + a.w);
}

__device__ __forceinline__ float f4_dot(const float4& a, const float4& b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(kFullMask, v, offset);
  }
  return v;
}

// Cache-streaming non-allocating store/load for tensors not reused immediately (avoids L2 thrash).
__device__ __forceinline__ void stcs_f4(float4* ptr, const float4& v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void stcs_u2(uint2* ptr, const uint2& v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ float4 ldcs_f4(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// =============================================================================
// 1. Forward LayerNorm(W=512) -> y_f32, y_bf16 (streaming store), mean, rstd
//    Launch: grid = ((rows + 3) / 4, 1, 1), block = (64, 4, 1) -> 2 warps/row, 2 float4/thread
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ln_fwd_w512_f32_and_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ y_f32,
    uint2* __restrict__ y_bf16,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];

  const int tx = threadIdx.x;   // 0..63 (2 warps per row)
  const int ty = threadIdx.y;   // 0..3  (4 rows per CTA)
  const int row = blockIdx.x * 4 + ty;
  const int lane = tx & 31;
  const int wid = tx >> 5;

  float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float sum = 0.0f;

  if (row < rows) {
    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    x0 = x[base + tx];
    x1 = x[base + 64 + tx];
    sum = f4_sum(x0) + f4_sum(x1);
  }
  sum = warp_allreduce_sum(sum);
  if (lane == 0) s_sum[ty][wid] = sum;
  __syncthreads();

  float mu = 0.0f;
  float var_part = 0.0f;
  float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (row < rows) {
    mu = (s_sum[ty][0] + s_sum[ty][1]) * kInvWidth;
    c0 = f4_sub_s(x0, mu);
    c1 = f4_sub_s(x1, mu);
    var_part = f4_dot(c0, c0) + f4_dot(c1, c1);
  }
  var_part = warp_allreduce_sum(var_part);
  if (lane == 0) s_var[ty][wid] = var_part;
  __syncthreads();

  if (row < rows) {
    const float var = (s_var[ty][0] + s_var[ty][1]) * kInvWidth;
    const float inv = rsqrtf(var + eps);
    if (tx == 0) {
      mean_out[row] = mu;
      rstd_out[row] = inv;
    }

    const float4 g0 = gamma[tx];
    const float4 g1 = gamma[64 + tx];
    const float4 b0 = beta[tx];
    const float4 b1 = beta[64 + tx];

    const float4 y0 = make_float4(
        fmaf(c0.x * inv, g0.x, b0.x), fmaf(c0.y * inv, g0.y, b0.y),
        fmaf(c0.z * inv, g0.z, b0.z), fmaf(c0.w * inv, g0.w, b0.w));
    const float4 y1 = make_float4(
        fmaf(c1.x * inv, g1.x, b1.x), fmaf(c1.y * inv, g1.y, b1.y),
        fmaf(c1.z * inv, g1.z, b1.z), fmaf(c1.w * inv, g1.w, b1.w));

    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    y_f32[base + tx] = y0;
    y_f32[base + 64 + tx] = y1;
    // y_bf16 is only read in B2 -> stream past L2 to keep y_f32 hot for w1 GEMM.
    stcs_u2(&y_bf16[base + tx], pack_f4_to_bf16_u2(y0));
    stcs_u2(&y_bf16[base + 64 + tx], pack_f4_to_bf16_u2(y1));
  }
}

// =============================================================================
// 2. Leaner Forward SiLU (W=512): p_f32 -> h_f32, h_bf16 (no redundant x_c cast!)
//    Launch: grid = ((total_vec4 + 255) / 256, 1, 1), block = (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void silu_fwd_f32_and_h_bf16(
    const float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    int total_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;
  const float4 p = p_f32[idx];
  const float4 h = make_float4(
      p.x * sigmoid_f32(p.x),
      p.y * sigmoid_f32(p.y),
      p.z * sigmoid_f32(p.z),
      p.w * sigmoid_f32(p.w));
  h_f32[idx] = h;
  stcs_u2(&h_bf16[idx], pack_f4_to_bf16_u2(h));
}

// =============================================================================
// 3. B1 LayerNorm Backward (W=512): exact FP32 dx_f32 only (no dgamma/dbeta needed in B1)
//    Launch: grid = ((rows + 3) / 4, 1, 1), block = (64, 4, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ln_b1_w512_f32(
    const float4* __restrict__ x,
    const float4* __restrict__ dy,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    int rows) {
  __shared__ float s_sw[4][2];
  __shared__ float s_scw[4][2];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int row = blockIdx.x * 4 + ty;
  const int lane = tx & 31;
  const int wid = tx >> 5;

  float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 w0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float inv = 0.0f;
  float sw = 0.0f;
  float scw = 0.0f;

  if (row < rows) {
    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    const float mu = mean[row];
    inv = rstd[row];
    const float4 g0 = gamma[tx];
    const float4 g1 = gamma[64 + tx];
    c0 = f4_sub_s(x[base + tx], mu);
    c1 = f4_sub_s(x[base + 64 + tx], mu);
    w0 = f4_mul(dy[base + tx], g0);
    w1 = f4_mul(dy[base + 64 + tx], g1);
    sw = f4_sum(w0) + f4_sum(w1);
    scw = f4_dot(c0, w0) + f4_dot(c1, w1);
  }

  sw = warp_allreduce_sum(sw);
  scw = warp_allreduce_sum(scw);
  if (lane == 0) {
    s_sw[ty][wid] = sw;
    s_scw[ty][wid] = scw;
  }
  __syncthreads();

  if (row < rows) {
    const float row_sw = (s_sw[ty][0] + s_sw[ty][1]) * kInvWidth;
    const float row_scw = (s_scw[ty][0] + s_scw[ty][1]) * (kInvWidth * inv * inv);
    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    dx_out[base + tx] = make_float4(
        inv * ((w0.x - row_sw) - c0.x * row_scw),
        inv * ((w0.y - row_sw) - c0.y * row_scw),
        inv * ((w0.z - row_sw) - c0.z * row_scw),
        inv * ((w0.w - row_sw) - c0.w * row_scw));
    dx_out[base + 64 + tx] = make_float4(
        inv * ((w1.x - row_sw) - c1.x * row_scw),
        inv * ((w1.y - row_sw) - c1.y * row_scw),
        inv * ((w1.z - row_sw) - c1.z * row_scw),
        inv * ((w1.w - row_sw) - c1.w * row_scw));
  }
}

// =============================================================================
// 4. B2 (from B1) LayerNorm Double-Backward (W=512, 2 warps/row, dual f32+bf16 u_y)
//    Replaces: reduce_and_finish_reverse_layer_norm (6.84 ms) + cast_f32_to_bf16_vec4 (0.85 ms)
//    Launch: grid = (parts, 1, 1), block = (64, 4, 1), parts = min(440, (rows + 3) / 4)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ln_b2_w512_f32_dual(
    const float4* __restrict__ x,            // [E, 512] packed
    const float4* __restrict__ grad_y,       // [E, 512] dx_norm from B1
    const float4* __restrict__ gamma,        // [512]
    const float4* __restrict__ u_in,         // [E, 512] incoming tangent on packed
    const float* __restrict__ mean,          // [E]
    const float* __restrict__ rstd,          // [E]
    float4* __restrict__ d_packed_b1,        // [E, 512] -> token to FwdNode.backward
    float4* __restrict__ u_y_f32,            // [E, 512] -> for w1 B1-backward dgrad
    uint2* __restrict__ u_y_bf16,            // [E, 512] -> for plain wgrad dW1_b1 (FUSED!)
    float4* __restrict__ dgamma_partials,    // [parts, 512]
    int rows) {
  __shared__ float s_red[4][2][5];
  __shared__ float4 s_dw[4][kVec4Cols];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;

    float sw = 0.0f, scw = 0.0f, su = 0.0f, scu = 0.0f, suw = 0.0f;
    if (row < rows) {
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
      const float mu = mean[row];
      inv = rstd[row];
      c0 = f4_sub_s(x[base + tx], mu);
      c1 = f4_sub_s(x[base + 64 + tx], mu);
      dy0 = ldcs_f4(&grad_y[base + tx]);
      dy1 = ldcs_f4(&grad_y[base + 64 + tx]);
      u0 = ldcs_f4(&u_in[base + tx]);
      u1 = ldcs_f4(&u_in[base + 64 + tx]);

      const float4 w0 = f4_mul(dy0, g0);
      const float4 w1 = f4_mul(dy1, g1);
      sw = f4_sum(w0) + f4_sum(w1);
      scw = f4_dot(c0, w0) + f4_dot(c1, w1);
      su = f4_sum(u0) + f4_sum(u1);
      scu = f4_dot(c0, u0) + f4_dot(c1, u1);
      suw = f4_dot(u0, w0) + f4_dot(u1, w1);
    }

    sw = warp_allreduce_sum(sw);
    scw = warp_allreduce_sum(scw);
    su = warp_allreduce_sum(su);
    scu = warp_allreduce_sum(scu);
    suw = warp_allreduce_sum(suw);
    if (lane == 0) {
      s_red[ty][wid][0] = sw;
      s_red[ty][wid][1] = scw;
      s_red[ty][wid][2] = su;
      s_red[ty][wid][3] = scu;
      s_red[ty][wid][4] = suw;
    }
    __syncthreads();

    if (row < rows) {
      const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
      const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
      const float r_su = s_red[ty][0][2] + s_red[ty][1][2];
      const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
      const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];

      const float r2 = inv * inv;
      const float r3 = r2 * inv;
      const float r3_invW = r3 * kInvWidth;

      const float corr = (r_su * r_sw * kInvWidth - r_suw)
                       + (3.0f * kInvWidth) * r2 * r_scw * r_scu;
      const float k_x = r3_invW * corr;
      const float k_w = r3_invW * r_scu;
      const float k_u = r3_invW * r_scw;
      const float mean_w = r_sw * kInvWidth;
      const float mean_u = r_su * kInvWidth;
      const float r_invW = inv * kInvWidth;
      const float r2_scu = r2 * r_scu;

      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;

      // Half 0 (cols 0..255)
      {
        const float4 w0 = f4_mul(dy0, g0);
        const float4 dx0 = make_float4(
            fmaf(c0.x, k_x, fmaf(k_w, mean_w - w0.x, k_u * (mean_u - u0.x))),
            fmaf(c0.y, k_x, fmaf(k_w, mean_w - w0.y, k_u * (mean_u - u0.y))),
            fmaf(c0.z, k_x, fmaf(k_w, mean_w - w0.z, k_u * (mean_u - u0.z))),
            fmaf(c0.w, k_x, fmaf(k_w, mean_w - w0.w, k_u * (mean_u - u0.w))));
        stcs_f4(&d_packed_b1[base + tx], dx0);

        const float4 p0 = make_float4(
            r_invW * (fmaf(u0.x, 512.0f, -r_su) - c0.x * r2_scu),
            r_invW * (fmaf(u0.y, 512.0f, -r_su) - c0.y * r2_scu),
            r_invW * (fmaf(u0.z, 512.0f, -r_su) - c0.z * r2_scu),
            r_invW * (fmaf(u0.w, 512.0f, -r_su) - c0.w * r2_scu));
        const float4 uy0 = f4_mul(g0, p0);
        u_y_f32[base + tx] = uy0;
        stcs_u2(&u_y_bf16[base + tx], pack_f4_to_bf16_u2(uy0));

        dw0.x = fmaf(dy0.x, p0.x, dw0.x);
        dw0.y = fmaf(dy0.y, p0.y, dw0.y);
        dw0.z = fmaf(dy0.z, p0.z, dw0.z);
        dw0.w = fmaf(dy0.w, p0.w, dw0.w);
      }
      // Half 1 (cols 256..511)
      {
        const float4 w1 = f4_mul(dy1, g1);
        const float4 dx1 = make_float4(
            fmaf(c1.x, k_x, fmaf(k_w, mean_w - w1.x, k_u * (mean_u - u1.x))),
            fmaf(c1.y, k_x, fmaf(k_w, mean_w - w1.y, k_u * (mean_u - u1.y))),
            fmaf(c1.z, k_x, fmaf(k_w, mean_w - w1.z, k_u * (mean_u - u1.z))),
            fmaf(c1.w, k_x, fmaf(k_w, mean_w - w1.w, k_u * (mean_u - u1.w))));
        stcs_f4(&d_packed_b1[base + 64 + tx], dx1);

        const float4 p1 = make_float4(
            r_invW * (fmaf(u1.x, 512.0f, -r_su) - c1.x * r2_scu),
            r_invW * (fmaf(u1.y, 512.0f, -r_su) - c1.y * r2_scu),
            r_invW * (fmaf(u1.z, 512.0f, -r_su) - c1.z * r2_scu),
            r_invW * (fmaf(u1.w, 512.0f, -r_su) - c1.w * r2_scu));
        const float4 uy1 = f4_mul(g1, p1);
        u_y_f32[base + 64 + tx] = uy1;
        stcs_u2(&u_y_bf16[base + 64 + tx], pack_f4_to_bf16_u2(uy1));

        dw1.x = fmaf(dy1.x, p1.x, dw1.x);
        dw1.y = fmaf(dy1.y, p1.y, dw1.y);
        dw1.z = fmaf(dy1.z, p1.z, dw1.z);
        dw1.w = fmaf(dy1.w, p1.w, dw1.w);
      }
    }
    __syncthreads();
  }

  s_dw[ty][tx] = dw0;
  s_dw[ty][64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dgamma_partials[pbase + tx] =
        f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx]));
    dgamma_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_dw[0][64 + tx], s_dw[1][64 + tx]),
               f4_add(s_dw[2][64 + tx], s_dw[3][64 + tx]));
  }
}

// =============================================================================
// 5. B2 (from Fwd) Single-Pass Fused LayerNorm Backward + Affine + Prior Accum (W=512)
//    Replaces ALL THREE of:
//      (a) aten::native_layer_norm_backward (2.64 ms)
//      (b) e113_norm_affine_small::reverse  (3.57 ms, 813 GB/s)
//      (c) ReverseNorm -> aten::add [E,512] (2.41 ms)
//    = 8.62 ms/step replaced by ONE ~3.5 ms single-pass kernel!
//    Launch: grid = (parts, 1, 1), block = (64, 4, 1), parts = min(440, (rows + 3) / 4)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void ln_bwd_accum_affine_w512_f32(
    const float4* __restrict__ x,             // [E, 512] packed
    const float4* __restrict__ dy,            // [E, 512] dx_norm_fwd
    const float4* __restrict__ gamma,         // [512]
    const float* __restrict__ mean,           // [E]
    const float* __restrict__ rstd,           // [E]
    const float4* __restrict__ prior_dx_b1,   // [E, 512] optional (nullptr if absent)
    float4* __restrict__ dx_total_out,        // [E, 512]
    float4* __restrict__ dgamma_partials,     // [parts, 512]
    float4* __restrict__ dbeta_partials,      // [parts, 512]
    int rows,
    int has_prior) {
  __shared__ float s_sw[4][2];
  __shared__ float s_scw[4][2];
  __shared__ float4 s_acc[4][kVec4Cols];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float sw = 0.0f;
    float scw = 0.0f;

    if (row < rows) {
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
      const float mu = mean[row];
      inv = rstd[row];
      c0 = f4_sub_s(ldcs_f4(&x[base + tx]), mu);
      c1 = f4_sub_s(ldcs_f4(&x[base + 64 + tx]), mu);
      dy0 = dy[base + tx];
      dy1 = dy[base + 64 + tx];

      db0 = f4_add(db0, dy0);
      db1 = f4_add(db1, dy1);
      dw0.x = fmaf(dy0.x, c0.x * inv, dw0.x);
      dw0.y = fmaf(dy0.y, c0.y * inv, dw0.y);
      dw0.z = fmaf(dy0.z, c0.z * inv, dw0.z);
      dw0.w = fmaf(dy0.w, c0.w * inv, dw0.w);
      dw1.x = fmaf(dy1.x, c1.x * inv, dw1.x);
      dw1.y = fmaf(dy1.y, c1.y * inv, dw1.y);
      dw1.z = fmaf(dy1.z, c1.z * inv, dw1.z);
      dw1.w = fmaf(dy1.w, c1.w * inv, dw1.w);

      w0 = f4_mul(dy0, g0);
      w1 = f4_mul(dy1, g1);
      sw = f4_sum(w0) + f4_sum(w1);
      scw = f4_dot(c0, w0) + f4_dot(c1, w1);
    }

    sw = warp_allreduce_sum(sw);
    scw = warp_allreduce_sum(scw);
    if (lane == 0) {
      s_sw[ty][wid] = sw;
      s_scw[ty][wid] = scw;
    }
    __syncthreads();

    if (row < rows) {
      const float row_sw = (s_sw[ty][0] + s_sw[ty][1]) * kInvWidth;
      const float row_scw = (s_scw[ty][0] + s_scw[ty][1]) * (kInvWidth * inv * inv);
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;

      float4 out0 = make_float4(
          inv * ((w0.x - row_sw) - c0.x * row_scw),
          inv * ((w0.y - row_sw) - c0.y * row_scw),
          inv * ((w0.z - row_sw) - c0.z * row_scw),
          inv * ((w0.w - row_sw) - c0.w * row_scw));
      float4 out1 = make_float4(
          inv * ((w1.x - row_sw) - c1.x * row_scw),
          inv * ((w1.y - row_sw) - c1.y * row_scw),
          inv * ((w1.z - row_sw) - c1.z * row_scw),
          inv * ((w1.w - row_sw) - c1.w * row_scw));

      if (has_prior) {
        out0 = f4_add(out0, ldcs_f4(&prior_dx_b1[base + tx]));
        out1 = f4_add(out1, ldcs_f4(&prior_dx_b1[base + 64 + tx]));
      }
      dx_total_out[base + tx] = out0;
      dx_total_out[base + 64 + tx] = out1;
    }
    __syncthreads();
  }

  // Reuse s_acc sequentially for dgamma then dbeta to keep shared memory at 8 KB!
  s_acc[ty][tx] = dw0;
  s_acc[ty][64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dgamma_partials[pbase + tx] =
        f4_add(f4_add(s_acc[0][tx], s_acc[1][tx]), f4_add(s_acc[2][tx], s_acc[3][tx]));
    dgamma_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_acc[0][64 + tx], s_acc[1][64 + tx]),
               f4_add(s_acc[2][64 + tx], s_acc[3][64 + tx]));
  }
  __syncthreads();

  s_acc[ty][tx] = db0;
  s_acc[ty][64 + tx] = db1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dbeta_partials[pbase + tx] =
        f4_add(f4_add(s_acc[0][tx], s_acc[1][tx]), f4_add(s_acc[2][tx], s_acc[3][tx]));
    dbeta_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_acc[0][64 + tx], s_acc[1][64 + tx]),
               f4_add(s_acc[2][64 + tx], s_acc[3][64 + tx]));
  }
}

// =============================================================================
// 6. Fast partial reduction for w=512 (128 float4 cols) with optional prior vector add
//    Launch: grid = (4, 1, 1), block = (32, 8, 1) -> 4 CTAs x 32 lanes = 128 float4 cols
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void reduce_partials_w512_add(
    const float4* __restrict__ partials,
    const float4* __restrict__ prior_opt,
    float4* __restrict__ out,
    int num_parts,
    int has_prior) {
  __shared__ float4 sdata[8][32];
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int col4 = blockIdx.x * 32 + lane;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < kVec4Cols) {
    for (int p = wy; p < num_parts; p += 8) {
      acc = f4_add(acc, partials[static_cast<int64_t>(p) * kVec4Cols + col4]);
    }
  }
  sdata[wy][lane] = acc;
  __syncthreads();
  if (wy == 0 && col4 < kVec4Cols) {
    float4 s = sdata[0][lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = f4_add(s, sdata[w][lane]);
    }
    if (has_prior) {
      s = f4_add(s, prior_opt[col4]);
    }
    out[col4] = s;
  }
}

// =============================================================================
//  Fused Reverse-Edge Gather + LayerNorm(W=512) + SFP16-E8M0-G32 d_packed_b1
// Eliminates c_reverse_prepare_w256_kernel (3.71 ms/step) + [E, 512] packed/u_packed
// materialization (-1.5 GB VRAM) + halves d_packed_b1 HBM traffic!
// =============================================================================
using uint8_t = unsigned char;

__device__ __forceinline__ uint32_t pack_fp16x2(float lo, float hi) {
  uint32_t out;
  asm("{ cvt.rn.f16x2.f32 %0, %2, %1; }\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint2 pack_f4_to_fp16_u2(const float4& v) {
  return make_uint2(pack_fp16x2(v.x, v.y), pack_fp16x2(v.z, v.w));
}

__device__ __forceinline__ uint2 ldcs_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 unpack_fp16_u2_to_f4(const uint2& u) {
  float x, y, z, w;
  uint16_t h0 = static_cast<uint16_t>(u.x & 0xffffu);
  uint16_t h1 = static_cast<uint16_t>(u.x >> 16);
  uint16_t h2 = static_cast<uint16_t>(u.y & 0xffffu);
  uint16_t h3 = static_cast<uint16_t>(u.y >> 16);
  asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h0));
  asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h1));
  asm("cvt.f32.f16 %0, %1;" : "=f"(z) : "h"(h2));
  asm("cvt.f32.f16 %0, %1;" : "=f"(w) : "h"(h3));
  return make_float4(x, y, z, w);
}

// Store 4 floats in SFP16-E8M0-G32 format.
// Thread group: tx in 0..63 (lane = tx & 31). Every 8 threads = 32 floats = 1 scale byte.
// Every 16 threads = 2 scale bytes written via coalesced 16-bit streaming store.
// MUST be called convergently across warp!
__device__ __forceinline__ void store_sfp16_w512_f4(
    const float4& v, bool valid, uint2* data_u2, uint8_t* scale_out, int64_t idx4) {
  float m = valid ? fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) : 0.0f;
  m = fmaxf(m, __shfl_xor_sync(kFullMask, m, 4));
  m = fmaxf(m, __shfl_xor_sync(kFullMask, m, 2));
  m = fmaxf(m, __shfl_xor_sync(kFullMask, m, 1));
  uint32_t em = (__float_as_uint(m) >> 23) & 0xFFu;
  uint32_t es = (m == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
  uint32_t es_hi = __shfl_down_sync(kFullMask, es, 8);
  float inv_s = __uint_as_float((254u - es) << 23);
  if (valid) {
    if ((threadIdx.x & 15) == 0) {
      uint16_t packed = static_cast<uint16_t>(es | (es_hi << 8));
      asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(scale_out + (idx4 >> 3)), "h"(packed) : "memory");
    }
    float4 vs = make_float4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    if (es == 240u) {
      vs.x = isfinite(vs.x) ? fminf(fmaxf(vs.x, -32752.0f), 32752.0f) : vs.x;
      vs.y = isfinite(vs.y) ? fminf(fmaxf(vs.y, -32752.0f), 32752.0f) : vs.y;
      vs.z = isfinite(vs.z) ? fminf(fmaxf(vs.z, -32752.0f), 32752.0f) : vs.z;
      vs.w = isfinite(vs.w) ? fminf(fmaxf(vs.w, -32752.0f), 32752.0f) : vs.w;
    }
    stcs_u2(data_u2 + idx4, pack_f4_to_fp16_u2(vs));
  }
}

__device__ __forceinline__ float4 load_sfp16_w512_f4(
    const uint2* data_u2, const uint8_t* scale_in, int64_t idx4) {
  float4 f = unpack_fp16_u2_to_f4(ldcs_u2(data_u2 + idx4));
  uint32_t es = static_cast<uint32_t>(__ldg(scale_in + (idx4 >> 3)));
  float s = __uint_as_float(es << 23);
  return make_float4(f.x * s, f.y * s, f.z * s, f.w * s);
}

// 7. Fused prepare_reverse + ln_fwd_w512 (eliminates c_reverse_prepare + packed [E, 512]!)
extern "C" __global__ __launch_bounds__(256) void rev_ln_fwd_w512_f32_and_bf16(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    float4* __restrict__ y_f32,
    uint2* __restrict__ y_bf16,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int row = blockIdx.x * 4 + ty;
  const int lane = tx & 31;
  const int wid = tx >> 5;

  float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float sum = 0.0f;

  if (row < rows) {
    const bool active = (cutoff[row] > 0.0f);
    const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
    if (active) x0 = edges4[r_off];
    residual4[r_off] = f4_add(baseline4[r_off], x0);

    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
    const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    const int64_t opp = is_valid ? opp_raw : 0;
    if (is_valid && (cutoff[opp] > 0.0f)) {
      x1 = edges4[opp * 64 + tx];
    }
    sum = f4_sum(x0) + f4_sum(x1);
  }
  sum = warp_allreduce_sum(sum);
  if (lane == 0) s_sum[ty][wid] = sum;
  __syncthreads();

  float mu = 0.0f;
  float var_part = 0.0f;
  float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (row < rows) {
    mu = (s_sum[ty][0] + s_sum[ty][1]) * kInvWidth;
    c0 = f4_sub_s(x0, mu);
    c1 = f4_sub_s(x1, mu);
    var_part = f4_dot(c0, c0) + f4_dot(c1, c1);
  }
  var_part = warp_allreduce_sum(var_part);
  if (lane == 0) s_var[ty][wid] = var_part;
  __syncthreads();

  if (row < rows) {
    const float var = (s_var[ty][0] + s_var[ty][1]) * kInvWidth;
    const float inv = rsqrtf(var + eps);
    if (tx == 0) {
      mean_out[row] = mu;
      rstd_out[row] = inv;
    }

    const float4 g0 = gamma[tx];
    const float4 g1 = gamma[64 + tx];
    const float4 b0 = beta[tx];
    const float4 b1 = beta[64 + tx];

    const float4 y0 = make_float4(
        fmaf(c0.x * inv, g0.x, b0.x), fmaf(c0.y * inv, g0.y, b0.y),
        fmaf(c0.z * inv, g0.z, b0.z), fmaf(c0.w * inv, g0.w, b0.w));
    const float4 y1 = make_float4(
        fmaf(c1.x * inv, g1.x, b1.x), fmaf(c1.y * inv, g1.y, b1.y),
        fmaf(c1.z * inv, g1.z, b1.z), fmaf(c1.w * inv, g1.w, b1.w));

    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    y_f32[base + tx] = y0;
    y_f32[base + 64 + tx] = y1;
    stcs_u2(&y_bf16[base + tx], pack_f4_to_bf16_u2(y0));
    stcs_u2(&y_bf16[base + 64 + tx], pack_f4_to_bf16_u2(y1));
  }
}

// 8. Fused edges-gather + ln_b1_w512 + optional dy_res add into half 0
extern "C" __global__ __launch_bounds__(256) void rev_ln_b1_w512_f32(
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ dy_norm,
    const float4* __restrict__ dy_res_opt,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    int rows,
    int has_dy_res) {
  __shared__ float s_sw[4][2];
  __shared__ float s_scw[4][2];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.x * 4 + ty;
  const int lane = tx & 31;
  const int wid = tx >> 5;

  float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 w0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float inv = 0.0f;
  float sw = 0.0f;
  float scw = 0.0f;

  if (row < rows) {
    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    const float mu = mean[row];
    inv = rstd[row];
    const bool active = (cutoff[row] > 0.0f);
    const float4 x0 = active ? edges4[static_cast<int64_t>(row) * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
    const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    const int64_t opp = is_valid ? opp_raw : 0;
    const float4 x1 = (is_valid && (cutoff[opp] > 0.0f)) ? edges4[opp * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);

    const float4 g0 = gamma[tx];
    const float4 g1 = gamma[64 + tx];
    c0 = f4_sub_s(x0, mu);
    c1 = f4_sub_s(x1, mu);
    w0 = f4_mul(dy_norm[base + tx], g0);
    w1 = f4_mul(dy_norm[base + 64 + tx], g1);
    sw = f4_sum(w0) + f4_sum(w1);
    scw = f4_dot(c0, w0) + f4_dot(c1, w1);
  }

  sw = warp_allreduce_sum(sw);
  scw = warp_allreduce_sum(scw);
  if (lane == 0) {
    s_sw[ty][wid] = sw;
    s_scw[ty][wid] = scw;
  }
  __syncthreads();

  if (row < rows) {
    const float row_sw = (s_sw[ty][0] + s_sw[ty][1]) * kInvWidth;
    const float row_scw = (s_scw[ty][0] + s_scw[ty][1]) * (kInvWidth * inv * inv);
    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    float4 out0 = make_float4(
        inv * ((w0.x - row_sw) - c0.x * row_scw),
        inv * ((w0.y - row_sw) - c0.y * row_scw),
        inv * ((w0.z - row_sw) - c0.z * row_scw),
        inv * ((w0.w - row_sw) - c0.w * row_scw));
    if (has_dy_res) {
      out0 = f4_add(out0, dy_res_opt[static_cast<int64_t>(row) * 64 + tx]);
    }
    dx_out[base + tx] = out0;
    dx_out[base + 64 + tx] = make_float4(
        inv * ((w1.x - row_sw) - c1.x * row_scw),
        inv * ((w1.y - row_sw) - c1.y * row_scw),
        inv * ((w1.z - row_sw) - c1.z * row_scw),
        inv * ((w1.w - row_sw) - c1.w * row_scw));
  }
}

// 9. Lean reverse transpose (reads ONLY packed_plus_res [E, 512] -> writes edge_grad [E, 256]!)
extern "C" __global__ __launch_bounds__(256) void rev_transpose_w256_f32(
    const float4* __restrict__ packed_grad4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    float4* __restrict__ edge_grad4,
    int rows) {
  const int tx = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;
  float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
  if (cutoff[row] > 0.0f) {
    const float4 dg = packed_grad4[static_cast<int64_t>(row) * 128 + tx];
    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
    const bool opp_ok = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    float4 refg = opp_ok
        ? packed_grad4[opp_raw * 128 + 64 + tx]
        : make_float4(0.f, 0.f, 0.f, 0.f);
    eg = f4_add(dg, refg);
  }
  edge_grad4[static_cast<int64_t>(row) * 64 + tx] = eg;
}

extern "C" __global__ __launch_bounds__(256) void rev_transpose_sfp16_w256(
    const uint2* __restrict__ packed_f16,
    const uint8_t* __restrict__ packed_scale,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    float4* __restrict__ edge_grad4,
    int rows) {
  const int tx = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;
  float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
  if (cutoff[row] > 0.0f) {
    const float4 dg = load_sfp16_w512_f4(packed_f16, packed_scale, static_cast<int64_t>(row) * 128 + tx);
    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
    const bool opp_ok = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    float4 refg = opp_ok
        ? load_sfp16_w512_f4(packed_f16, packed_scale, opp_raw * 128 + 64 + tx)
        : make_float4(0.f, 0.f, 0.f, 0.f);
    eg = f4_add(dg, refg);
  }
  edge_grad4[static_cast<int64_t>(row) * 64 + tx] = eg;
}

// 10. Fused prepare_reverse(u_edges, u_baseline) + ln_b2_w512_dual + SFP16 d_packed_b1!
//     Eliminates c_reverse_prepare in B2-B1 AND packed/u_packed [E,512] reads AND halves d_packed_b1!
extern "C" __global__ __launch_bounds__(256) void rev_ln_b2_w512_dual_q2(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    float4* __restrict__ u_y_f32,
    uint2* __restrict__ u_y_bf16,
    float4* __restrict__ dgamma_partials,
    int rows,
    int has_u_edges,
    int has_u_base) {
  __shared__ float s_red[4][2][5];
  __shared__ float4 s_dw[4][kVec4Cols];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    const bool ok = (row < rows);
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;

    float sw = 0.0f, scw = 0.0f, su = 0.0f, scu = 0.0f, suw = 0.0f;
    if (ok) {
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
      const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
      const float mu = mean[row];
      inv = rstd[row];
      const bool active = (cutoff[row] > 0.0f);
      const float4 x0 = active ? edges4[r_off] : make_float4(0.f, 0.f, 0.f, 0.f);
      if (has_u_edges && active) u0 = u_edges4[r_off];
      float4 ur = u0;
      if (has_u_base) ur = f4_add(ur, u_base_opt[r_off]);
      u_res4[r_off] = ur;

      const bool is_valid_raw = valid[row];
      const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
      const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
      const int64_t opp = is_valid ? opp_raw : 0;
      const bool opp_active = is_valid && (cutoff[opp] > 0.0f);
      const float4 x1 = opp_active ? edges4[opp * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
      if (has_u_edges && opp_active) u1 = u_edges4[opp * 64 + tx];

      c0 = f4_sub_s(x0, mu);
      c1 = f4_sub_s(x1, mu);
      dy0 = ldcs_f4(&grad_y[base + tx]);
      dy1 = ldcs_f4(&grad_y[base + 64 + tx]);

      const float4 w0 = f4_mul(dy0, g0);
      const float4 w1 = f4_mul(dy1, g1);
      sw = f4_sum(w0) + f4_sum(w1);
      scw = f4_dot(c0, w0) + f4_dot(c1, w1);
      su = f4_sum(u0) + f4_sum(u1);
      scu = f4_dot(c0, u0) + f4_dot(c1, u1);
      suw = f4_dot(u0, w0) + f4_dot(u1, w1);
    }

    sw = warp_allreduce_sum(sw);
    scw = warp_allreduce_sum(scw);
    su = warp_allreduce_sum(su);
    scu = warp_allreduce_sum(scu);
    suw = warp_allreduce_sum(suw);
    if (lane == 0) {
      s_red[ty][wid][0] = sw;
      s_red[ty][wid][1] = scw;
      s_red[ty][wid][2] = su;
      s_red[ty][wid][3] = scu;
      s_red[ty][wid][4] = suw;
    }
    __syncthreads();

    float4 dx0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dx1 = make_float4(0.f, 0.f, 0.f, 0.f);
    int64_t base = 0;
    if (ok) {
      const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
      const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
      const float r_su = s_red[ty][0][2] + s_red[ty][1][2];
      const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
      const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];

      const float r2 = inv * inv;
      const float r3 = r2 * inv;
      const float r3_invW = r3 * kInvWidth;

      const float corr = (r_su * r_sw * kInvWidth - r_suw)
                       + (3.0f * kInvWidth) * r2 * r_scw * r_scu;
      const float k_x = r3_invW * corr;
      const float k_w = r3_invW * r_scu;
      const float k_u = r3_invW * r_scw;
      const float mean_w = r_sw * kInvWidth;
      const float mean_u = r_su * kInvWidth;
      const float r_invW = inv * kInvWidth;
      const float r2_scu = r2 * r_scu;

      base = static_cast<int64_t>(row) * kVec4Cols;

      {
        const float4 w0 = f4_mul(dy0, g0);
        dx0 = make_float4(
            fmaf(c0.x, k_x, fmaf(k_w, mean_w - w0.x, k_u * (mean_u - u0.x))),
            fmaf(c0.y, k_x, fmaf(k_w, mean_w - w0.y, k_u * (mean_u - u0.y))),
            fmaf(c0.z, k_x, fmaf(k_w, mean_w - w0.z, k_u * (mean_u - u0.z))),
            fmaf(c0.w, k_x, fmaf(k_w, mean_w - w0.w, k_u * (mean_u - u0.w))));
        const float4 p0 = make_float4(
            r_invW * (fmaf(u0.x, 512.0f, -r_su) - c0.x * r2_scu),
            r_invW * (fmaf(u0.y, 512.0f, -r_su) - c0.y * r2_scu),
            r_invW * (fmaf(u0.z, 512.0f, -r_su) - c0.z * r2_scu),
            r_invW * (fmaf(u0.w, 512.0f, -r_su) - c0.w * r2_scu));
        const float4 uy0 = f4_mul(g0, p0);
        u_y_f32[base + tx] = uy0;
        stcs_u2(&u_y_bf16[base + tx], pack_f4_to_bf16_u2(uy0));
        dw0.x = fmaf(dy0.x, p0.x, dw0.x);
        dw0.y = fmaf(dy0.y, p0.y, dw0.y);
        dw0.z = fmaf(dy0.z, p0.z, dw0.z);
        dw0.w = fmaf(dy0.w, p0.w, dw0.w);
      }
      {
        const float4 w1 = f4_mul(dy1, g1);
        dx1 = make_float4(
            fmaf(c1.x, k_x, fmaf(k_w, mean_w - w1.x, k_u * (mean_u - u1.x))),
            fmaf(c1.y, k_x, fmaf(k_w, mean_w - w1.y, k_u * (mean_u - u1.y))),
            fmaf(c1.z, k_x, fmaf(k_w, mean_w - w1.z, k_u * (mean_u - u1.z))),
            fmaf(c1.w, k_x, fmaf(k_w, mean_w - w1.w, k_u * (mean_u - u1.w))));
        const float4 p1 = make_float4(
            r_invW * (fmaf(u1.x, 512.0f, -r_su) - c1.x * r2_scu),
            r_invW * (fmaf(u1.y, 512.0f, -r_su) - c1.y * r2_scu),
            r_invW * (fmaf(u1.z, 512.0f, -r_su) - c1.z * r2_scu),
            r_invW * (fmaf(u1.w, 512.0f, -r_su) - c1.w * r2_scu));
        const float4 uy1 = f4_mul(g1, p1);
        u_y_f32[base + 64 + tx] = uy1;
        stcs_u2(&u_y_bf16[base + 64 + tx], pack_f4_to_bf16_u2(uy1));
        dw1.x = fmaf(dy1.x, p1.x, dw1.x);
        dw1.y = fmaf(dy1.y, p1.y, dw1.y);
        dw1.z = fmaf(dy1.z, p1.z, dw1.z);
        dw1.w = fmaf(dy1.w, p1.w, dw1.w);
      }
    }
    store_sfp16_w512_f4(dx0, ok, d_packed_b1_f16, d_packed_b1_scale, base + tx);
    store_sfp16_w512_f4(dx1, ok, d_packed_b1_f16, d_packed_b1_scale, base + 64 + tx);
    __syncthreads();
  }

  s_dw[ty][tx] = dw0;
  s_dw[ty][64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dgamma_partials[pbase + tx] =
        f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx]));
    dgamma_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_dw[0][64 + tx], s_dw[1][64 + tx]),
               f4_add(s_dw[2][64 + tx], s_dw[3][64 + tx]));
  }
}

// 11. Fused edges-gather + ln_bwd_accum_affine + SFP16 prior + optional dy_res add!
extern "C" __global__ __launch_bounds__(256) void rev_ln_bwd_accum_affine_w512_q2(
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ dy,
    const float4* __restrict__ dy_res_opt,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const uint2* __restrict__ prior_f16,
    const uint8_t* __restrict__ prior_scale,
    float4* __restrict__ dx_total_out,
    float4* __restrict__ dgamma_partials,
    float4* __restrict__ dbeta_partials,
    int rows,
    int has_prior,
    int has_dy_res) {
  __shared__ float s_sw[4][2];
  __shared__ float s_scw[4][2];
  __shared__ float4 s_acc[4][kVec4Cols];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float inv = 0.0f;
    float sw = 0.0f;
    float scw = 0.0f;

    if (row < rows) {
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
      const float mu = mean[row];
      inv = rstd[row];
      const bool active = (cutoff[row] > 0.0f);
      const float4 x0 = active ? edges4[static_cast<int64_t>(row) * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
      const bool is_valid_raw = valid[row];
      const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
      const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
      const int64_t opp = is_valid ? opp_raw : 0;
      const float4 x1 = (is_valid && (cutoff[opp] > 0.0f)) ? edges4[opp * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);

      c0 = f4_sub_s(x0, mu);
      c1 = f4_sub_s(x1, mu);
      dy0 = dy[base + tx];
      dy1 = dy[base + 64 + tx];

      db0 = f4_add(db0, dy0);
      db1 = f4_add(db1, dy1);
      dw0.x = fmaf(dy0.x, c0.x * inv, dw0.x);
      dw0.y = fmaf(dy0.y, c0.y * inv, dw0.y);
      dw0.z = fmaf(dy0.z, c0.z * inv, dw0.z);
      dw0.w = fmaf(dy0.w, c0.w * inv, dw0.w);
      dw1.x = fmaf(dy1.x, c1.x * inv, dw1.x);
      dw1.y = fmaf(dy1.y, c1.y * inv, dw1.y);
      dw1.z = fmaf(dy1.z, c1.z * inv, dw1.z);
      dw1.w = fmaf(dy1.w, c1.w * inv, dw1.w);

      w0 = f4_mul(dy0, g0);
      w1 = f4_mul(dy1, g1);
      sw = f4_sum(w0) + f4_sum(w1);
      scw = f4_dot(c0, w0) + f4_dot(c1, w1);
    }

    sw = warp_allreduce_sum(sw);
    scw = warp_allreduce_sum(scw);
    if (lane == 0) {
      s_sw[ty][wid] = sw;
      s_scw[ty][wid] = scw;
    }
    __syncthreads();

    if (row < rows) {
      const float row_sw = (s_sw[ty][0] + s_sw[ty][1]) * kInvWidth;
      const float row_scw = (s_scw[ty][0] + s_scw[ty][1]) * (kInvWidth * inv * inv);
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;

      float4 out0 = make_float4(
          inv * ((w0.x - row_sw) - c0.x * row_scw),
          inv * ((w0.y - row_sw) - c0.y * row_scw),
          inv * ((w0.z - row_sw) - c0.z * row_scw),
          inv * ((w0.w - row_sw) - c0.w * row_scw));
      float4 out1 = make_float4(
          inv * ((w1.x - row_sw) - c1.x * row_scw),
          inv * ((w1.y - row_sw) - c1.y * row_scw),
          inv * ((w1.z - row_sw) - c1.z * row_scw),
          inv * ((w1.w - row_sw) - c1.w * row_scw));

      if (has_prior) {
        out0 = f4_add(out0, load_sfp16_w512_f4(prior_f16, prior_scale, base + tx));
        out1 = f4_add(out1, load_sfp16_w512_f4(prior_f16, prior_scale, base + 64 + tx));
      }
      if (has_dy_res) {
        out0 = f4_add(out0, dy_res_opt[static_cast<int64_t>(row) * 64 + tx]);
      }
      dx_total_out[base + tx] = out0;
      dx_total_out[base + 64 + tx] = out1;
    }
    __syncthreads();
  }

  s_acc[ty][tx] = dw0;
  s_acc[ty][64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dgamma_partials[pbase + tx] =
        f4_add(f4_add(s_acc[0][tx], s_acc[1][tx]), f4_add(s_acc[2][tx], s_acc[3][tx]));
    dgamma_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_acc[0][64 + tx], s_acc[1][64 + tx]),
               f4_add(s_acc[2][64 + tx], s_acc[3][64 + tx]));
  }
  __syncthreads();

  s_acc[ty][tx] = db0;
  s_acc[ty][64 + tx] = db1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dbeta_partials[pbase + tx] =
        f4_add(f4_add(s_acc[0][tx], s_acc[1][tx]), f4_add(s_acc[2][tx], s_acc[3][tx]));
    dbeta_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_acc[0][64 + tx], s_acc[1][64 + tx]),
               f4_add(s_acc[2][64 + tx], s_acc[3][64 + tx]));
  }
}

// =============================================================================
//  Direct MXFP8-Emitting Raw-Reverse LayerNorm(W=512) Fwd & B2-Q2 Kernels
// =============================================================================
__device__ __forceinline__ uint32_t rev_max_u16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t rev_bf16x4_to_e4m3x4(uint32_t bf_lo, uint32_t bf_hi, float inv_scale) {
  float f0 = __uint_as_float(bf_lo << 16) * inv_scale;
  float f1 = __uint_as_float(bf_lo & 0xffff0000u) * inv_scale;
  float f2 = __uint_as_float(bf_hi << 16) * inv_scale;
  float f3 = __uint_as_float(bf_hi & 0xffff0000u) * inv_scale;
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3), "f"(f2));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ void rev_stcs_u4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void rev_st_smem_bf16_swz512(
    uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * 512 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void rev_quant_emit_32x1_bf16_smem512(
    const uint16_t* __restrict__ smem_bf16,
    int col, int k64, int k_half,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_sf) {
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int r0 = i * 2;
    const int r1 = r0 + 1;
    const uint32_t lo = smem_bf16[r0 * 512 + (col ^ ((r0 & 7) << 3))];
    const uint32_t hi = smem_bf16[r1 * 512 + (col ^ ((r1 & 7) << 3))];
    const uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = rev_max_u16x2(amax2, p & ABS_MASK);
  }
  const uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
  const uint32_t e = (amax + 0x1fu) >> 7;
  const uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
  const float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = rev_bf16x4_to_e4m3x4(raw[0],  raw[1],  inv_s);
  q0.y = rev_bf16x4_to_e4m3x4(raw[2],  raw[3],  inv_s);
  q0.z = rev_bf16x4_to_e4m3x4(raw[4],  raw[5],  inv_s);
  q0.w = rev_bf16x4_to_e4m3x4(raw[6],  raw[7],  inv_s);
  q1.x = rev_bf16x4_to_e4m3x4(raw[8],  raw[9],  inv_s);
  q1.y = rev_bf16x4_to_e4m3x4(raw[10], raw[11], inv_s);
  q1.z = rev_bf16x4_to_e4m3x4(raw[12], raw[13], inv_s);
  q1.w = rev_bf16x4_to_e4m3x4(raw[14], raw[15], inv_s);

  const size_t out_row = static_cast<size_t>(k64) * 512ULL + static_cast<size_t>(col);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  rev_stcs_u4(reinterpret_cast<uint4*>(out_p + 0), q0);
  rev_stcs_u4(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * 512ULL + static_cast<size_t>(col)] =
      static_cast<uint8_t>(u);
}

// 12. Fused edges-gather + residual + ln_fwd_w512 -> (residual, y_f32, y_fp8, y_sf, mean, rstd)
//     Grid: (k_tiles, 1, 1), Block: (64, 4, 1) -> 64 rows per CTA (2 x 32-row k_halves, 32 KB SMEM -> 2 CTAs/SM)
extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_fwd_w512_f32_and_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    float4* __restrict__ y_f32,
    uint8_t* __restrict__ y_fp8,
    uint8_t* __restrict__ y_sf,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512]; // 32 KB
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int tid = ty * 64 + tx; // 0..255
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int k64 = blockIdx.x;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  const float4 b0 = beta[tx];
  const float4 b1 = beta[64 + tx];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + ty;
      const int row = k64 * 64 + k_half * 32 + r_local;
      float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float sum = 0.0f;
      if (row < rows) {
        const bool active = (cutoff[row] > 0.0f);
        const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
        if (active) x0 = edges4[r_off];
        residual4[r_off] = f4_add(baseline4[r_off], x0);

        const bool is_valid_raw = valid[row];
        const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
        const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
        const int64_t opp = is_valid ? opp_raw : 0;
        if (is_valid && (cutoff[opp] > 0.0f)) {
          x1 = edges4[opp * 64 + tx];
        }
        sum = f4_sum(x0) + f4_sum(x1);
      }
      sum = warp_allreduce_sum(sum);
      if (lane == 0) s_sum[ty][wid] = sum;
      __syncthreads();

      float mu = 0.0f;
      float var_part = 0.0f;
      float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row < rows) {
        mu = (s_sum[ty][0] + s_sum[ty][1]) * kInvWidth;
        c0 = f4_sub_s(x0, mu);
        c1 = f4_sub_s(x1, mu);
        var_part = f4_dot(c0, c0) + f4_dot(c1, c1);
      }
      var_part = warp_allreduce_sum(var_part);
      if (lane == 0) s_var[ty][wid] = var_part;
      __syncthreads();

      uint2 qb0 = make_uint2(0u, 0u);
      uint2 qb1 = make_uint2(0u, 0u);
      if (row < rows) {
        const float var = (s_var[ty][0] + s_var[ty][1]) * kInvWidth;
        const float inv = rsqrtf(var + eps);
        if (tx == 0) {
          mean_out[row] = mu;
          rstd_out[row] = inv;
        }
        const float4 y0 = make_float4(
            fmaf(c0.x * inv, g0.x, b0.x), fmaf(c0.y * inv, g0.y, b0.y),
            fmaf(c0.z * inv, g0.z, b0.z), fmaf(c0.w * inv, g0.w, b0.w));
        const float4 y1 = make_float4(
            fmaf(c1.x * inv, g1.x, b1.x), fmaf(c1.y * inv, g1.y, b1.y),
            fmaf(c1.z * inv, g1.z, b1.z), fmaf(c1.w * inv, g1.w, b1.w));
        const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
        y_f32[base + tx] = y0;
        y_f32[base + 64 + tx] = y1;
        qb0 = pack_f4_to_bf16_u2(y0);
        qb1 = pack_f4_to_bf16_u2(y1);
      }
      rev_st_smem_bf16_swz512(smem_bf16, r_local, tx, qb0);
      rev_st_smem_bf16_swz512(smem_bf16, r_local, 64 + tx, qb1);
    }
    __syncthreads();
    rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid,       k64, k_half, y_fp8, y_sf);
    rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid + 256, k64, k_half, y_fp8, y_sf);
    if (k_half == 0) __syncthreads();
  }
}

// 13. Fused edges-gather + rev_ln_b2_w512_dual_q2 -> (u_res, d_packed_b1_sfp16, u_y_f32, u_y_mxfp8, dgamma_partials)
//     Persistent over k64 tiles; reuses 32 KB smem_bf16 at end for s_dw[4][128] (8 KB) -> 2 CTAs/SM, 0 spills!
extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_b2_w512_dual_q2_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    float4* __restrict__ u_y_f32,
    uint8_t* __restrict__ u_y_fp8,
    uint8_t* __restrict__ u_y_sf,
    float4* __restrict__ dgamma_partials,
    int rows,
    int k_tiles,
    int has_u_edges,
    int has_u_base) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512]; // 32 KB (reused at end for s_dw[4][128] = 8 KB)
  __shared__ float s_red[4][2][5];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int tid = ty * 64 + tx; // 0..255
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + ty;
        const int row = k64 * 64 + k_half * 32 + r_local;
        const bool ok = (row < rows);
        float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float inv = 0.0f;

        float sw = 0.0f, scw = 0.0f, su = 0.0f, scu = 0.0f, suw = 0.0f;
        if (ok) {
          const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
          const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
          const float mu = mean[row];
          inv = rstd[row];
          const bool active = (cutoff[row] > 0.0f);
          const float4 x0 = active ? edges4[r_off] : make_float4(0.f, 0.f, 0.f, 0.f);
          if (has_u_edges && active) u0 = u_edges4[r_off];
          float4 ur = u0;
          if (has_u_base) ur = f4_add(ur, u_base_opt[r_off]);
          u_res4[r_off] = ur;

          const bool is_valid_raw = valid[row];
          const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
          const bool opp_ok = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
          const int64_t opp = opp_ok ? opp_raw : 0;
          const bool opp_active = opp_ok && (cutoff[opp] > 0.0f);
          const float4 x1 = opp_active ? edges4[opp * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
          if (has_u_edges && opp_active) u1 = u_edges4[opp * 64 + tx];

          c0 = f4_sub_s(x0, mu);
          c1 = f4_sub_s(x1, mu);
          dy0 = ldcs_f4(&grad_y[base + tx]);
          dy1 = ldcs_f4(&grad_y[base + 64 + tx]);

          const float4 w0 = f4_mul(dy0, g0);
          const float4 w1 = f4_mul(dy1, g1);
          sw = f4_sum(w0) + f4_sum(w1);
          scw = f4_dot(c0, w0) + f4_dot(c1, w1);
          su = f4_sum(u0) + f4_sum(u1);
          scu = f4_dot(c0, u0) + f4_dot(c1, u1);
          suw = f4_dot(u0, w0) + f4_dot(u1, w1);
        }

        sw = warp_allreduce_sum(sw);
        scw = warp_allreduce_sum(scw);
        su = warp_allreduce_sum(su);
        scu = warp_allreduce_sum(scu);
        suw = warp_allreduce_sum(suw);
        if (lane == 0) {
          s_red[ty][wid][0] = sw;
          s_red[ty][wid][1] = scw;
          s_red[ty][wid][2] = su;
          s_red[ty][wid][3] = scu;
          s_red[ty][wid][4] = suw;
        }
        __syncthreads();

        float4 dx0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dx1 = make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 ub0 = make_uint2(0u, 0u);
        uint2 ub1 = make_uint2(0u, 0u);
        int64_t base = 0;
        if (ok) {
          const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
          const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
          const float r_su = s_red[ty][0][2] + s_red[ty][1][2];
          const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
          const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];

          const float r2 = inv * inv;
          const float r3 = r2 * inv;
          const float r3_invW = r3 * kInvWidth;

          const float corr = (r_su * r_sw * kInvWidth - r_suw)
                           + (3.0f * kInvWidth) * r2 * r_scu * r_scw;
          const float k_x = r3_invW * corr;
          const float k_w = r3_invW * r_scu;
          const float k_u = r3_invW * r_scw;
          const float mean_w = r_sw * kInvWidth;
          const float mean_u = r_su * kInvWidth;

          const float r_invW = inv * kInvWidth;
          const float r2_scu = r2 * r_scu;
          base = static_cast<int64_t>(row) * kVec4Cols;

          {
            const float4 w0 = f4_mul(dy0, g0);
            dx0 = make_float4(
                fmaf(c0.x, k_x, fmaf(k_w, mean_w - w0.x, k_u * (mean_u - u0.x))),
                fmaf(c0.y, k_x, fmaf(k_w, mean_w - w0.y, k_u * (mean_u - u0.y))),
                fmaf(c0.z, k_x, fmaf(k_w, mean_w - w0.z, k_u * (mean_u - u0.z))),
                fmaf(c0.w, k_x, fmaf(k_w, mean_w - w0.w, k_u * (mean_u - u0.w))));
            const float4 p0 = make_float4(
                r_invW * (fmaf(u0.x, 512.0f, -r_su) - c0.x * r2_scu),
                r_invW * (fmaf(u0.y, 512.0f, -r_su) - c0.y * r2_scu),
                r_invW * (fmaf(u0.z, 512.0f, -r_su) - c0.z * r2_scu),
                r_invW * (fmaf(u0.w, 512.0f, -r_su) - c0.w * r2_scu));
            const float4 uy0 = f4_mul(g0, p0);
            u_y_f32[base + tx] = uy0;
            ub0 = pack_f4_to_bf16_u2(uy0);
            dw0.x = fmaf(dy0.x, p0.x, dw0.x);
            dw0.y = fmaf(dy0.y, p0.y, dw0.y);
            dw0.z = fmaf(dy0.z, p0.z, dw0.z);
            dw0.w = fmaf(dy0.w, p0.w, dw0.w);
          }
          {
            const float4 w1 = f4_mul(dy1, g1);
            dx1 = make_float4(
                fmaf(c1.x, k_x, fmaf(k_w, mean_w - w1.x, k_u * (mean_u - u1.x))),
                fmaf(c1.y, k_x, fmaf(k_w, mean_w - w1.y, k_u * (mean_u - u1.y))),
                fmaf(c1.z, k_x, fmaf(k_w, mean_w - w1.z, k_u * (mean_u - u1.z))),
                fmaf(c1.w, k_x, fmaf(k_w, mean_w - w1.w, k_u * (mean_u - u1.w))));
            const float4 p1 = make_float4(
                r_invW * (fmaf(u1.x, 512.0f, -r_su) - c1.x * r2_scu),
                r_invW * (fmaf(u1.y, 512.0f, -r_su) - c1.y * r2_scu),
                r_invW * (fmaf(u1.z, 512.0f, -r_su) - c1.z * r2_scu),
                r_invW * (fmaf(u1.w, 512.0f, -r_su) - c1.w * r2_scu));
            const float4 uy1 = f4_mul(g1, p1);
            u_y_f32[base + 64 + tx] = uy1;
            ub1 = pack_f4_to_bf16_u2(uy1);
            dw1.x = fmaf(dy1.x, p1.x, dw1.x);
            dw1.y = fmaf(dy1.y, p1.y, dw1.y);
            dw1.z = fmaf(dy1.z, p1.z, dw1.z);
            dw1.w = fmaf(dy1.w, p1.w, dw1.w);
          }
        }
        store_sfp16_w512_f4(dx0, ok, d_packed_b1_f16, d_packed_b1_scale, base + tx);
        store_sfp16_w512_f4(dx1, ok, d_packed_b1_f16, d_packed_b1_scale, base + 64 + tx);
        rev_st_smem_bf16_swz512(smem_bf16, r_local, tx, ub0);
        rev_st_smem_bf16_swz512(smem_bf16, r_local, 64 + tx, ub1);
        __syncthreads();
      }
      rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid,       k64, k_half, u_y_fp8, u_y_sf);
      rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid + 256, k64, k_half, u_y_fp8, u_y_sf);
      __syncthreads();
    }
  }

  float4 (*s_dw)[kVec4Cols] = reinterpret_cast<float4 (*)[kVec4Cols]>(smem_bf16);
  s_dw[ty][tx] = dw0;
  s_dw[ty][64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dgamma_partials[pbase + tx] =
        f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx]));
    dgamma_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_dw[0][64 + tx], s_dw[1][64 + tx]),
               f4_add(s_dw[2][64 + tx], s_dw[3][64 + tx]));
  }
}

// =============================================================================
//  Pair-Fused Reverse-Edge LayerNorm(W=512) B1 & BwdAccum
// Eliminates dx_tmp [E, 512] allocation/write/read, rev_transpose_w256_f32
// launch, AND redundant 2x global reads of edges [E, 256] (FP32 parity (pair-fused reduction order)).
// =============================================================================
extern "C" __global__ __launch_bounds__(64, 16) void rev_ln_b1_pair_w512_f32(
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ dy_norm,
    const float4* __restrict__ dy_res_opt,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ d_edges4,
    int rows,
    int has_dy_res) {
  __shared__ float s_sw[2];
  __shared__ float s_scw[2];

  const int row = blockIdx.x;
  if (row >= rows) return;
  const bool is_valid_raw = valid[row];
  const int64_t opp_raw = is_valid_raw ? reverse[row] : static_cast<int64_t>(row);
  const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
  const int64_t opp = is_valid ? opp_raw : static_cast<int64_t>(row);
  const bool mutual = is_valid && (opp != row) && valid[opp] && (reverse[opp] == static_cast<int64_t>(row));
  if (mutual && opp < row) return;  // Handled by reciprocal pair owner (opp < row)

  const int tx = threadIdx.x;  // 0..63
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const bool paired = mutual && (opp > row);
  const bool active_r = (cutoff[row] > 0.0f);
  const float4 x_r = active_r ? edges4[static_cast<int64_t>(row) * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
  const bool active_o = is_valid && (cutoff[opp] > 0.0f);
  const float4 x_o = active_o
      ? ((opp == row) ? x_r : edges4[opp * 64 + tx])
      : make_float4(0.f, 0.f, 0.f, 0.f);

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];

  // --- Row r: x0 = x_r, x1 = x_o ---
  float4 out0_r, out1_r;
  {
    const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
    const float mu = mean[row];
    const float inv = rstd[row];
    const float4 c0 = f4_sub_s(x_r, mu);
    const float4 c1 = f4_sub_s(x_o, mu);
    const float4 w0 = f4_mul(dy_norm[base + tx], g0);
    const float4 w1 = f4_mul(dy_norm[base + 64 + tx], g1);
    float sw = warp_allreduce_sum(f4_sum(w0) + f4_sum(w1));
    float scw = warp_allreduce_sum(f4_dot(c0, w0) + f4_dot(c1, w1));
    if (lane == 0) {
      s_sw[wid] = sw;
      s_scw[wid] = scw;
    }
    __syncthreads();
    const float row_sw = (s_sw[0] + s_sw[1]) * kInvWidth;
    const float row_scw = (s_scw[0] + s_scw[1]) * (kInvWidth * inv * inv);
    out0_r = make_float4(
        inv * ((w0.x - row_sw) - c0.x * row_scw),
        inv * ((w0.y - row_sw) - c0.y * row_scw),
        inv * ((w0.z - row_sw) - c0.z * row_scw),
        inv * ((w0.w - row_sw) - c0.w * row_scw));
    if (has_dy_res) {
      out0_r = f4_add(out0_r, dy_res_opt[static_cast<int64_t>(row) * 64 + tx]);
    }
    out1_r = make_float4(
        inv * ((w1.x - row_sw) - c1.x * row_scw),
        inv * ((w1.y - row_sw) - c1.y * row_scw),
        inv * ((w1.z - row_sw) - c1.z * row_scw),
        inv * ((w1.w - row_sw) - c1.w * row_scw));
  }

  if (!paired) {
    float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_r) {
      eg = is_valid ? f4_add(out0_r, out1_r) : out0_r;
    }
    d_edges4[static_cast<int64_t>(row) * 64 + tx] = eg;
    return;
  }

  // --- Row opp: x0 = x_o, x1 = x_r ---
  __syncthreads();
  float4 out0_o, out1_o;
  {
    const int64_t base = opp * kVec4Cols;
    const float mu = mean[opp];
    const float inv = rstd[opp];
    const float4 c0 = f4_sub_s(x_o, mu);
    const float4 c1 = f4_sub_s(x_r, mu);
    const float4 w0 = f4_mul(dy_norm[base + tx], g0);
    const float4 w1 = f4_mul(dy_norm[base + 64 + tx], g1);
    float sw = warp_allreduce_sum(f4_sum(w0) + f4_sum(w1));
    float scw = warp_allreduce_sum(f4_dot(c0, w0) + f4_dot(c1, w1));
    if (lane == 0) {
      s_sw[wid] = sw;
      s_scw[wid] = scw;
    }
    __syncthreads();
    const float row_sw = (s_sw[0] + s_sw[1]) * kInvWidth;
    const float row_scw = (s_scw[0] + s_scw[1]) * (kInvWidth * inv * inv);
    out0_o = make_float4(
        inv * ((w0.x - row_sw) - c0.x * row_scw),
        inv * ((w0.y - row_sw) - c0.y * row_scw),
        inv * ((w0.z - row_sw) - c0.z * row_scw),
        inv * ((w0.w - row_sw) - c0.w * row_scw));
    if (has_dy_res) {
      out0_o = f4_add(out0_o, dy_res_opt[opp * 64 + tx]);
    }
    out1_o = make_float4(
        inv * ((w1.x - row_sw) - c1.x * row_scw),
        inv * ((w1.y - row_sw) - c1.y * row_scw),
        inv * ((w1.z - row_sw) - c1.z * row_scw),
        inv * ((w1.w - row_sw) - c1.w * row_scw));
  }

  d_edges4[static_cast<int64_t>(row) * 64 + tx] = active_r ? f4_add(out0_r, out1_o) : make_float4(0.f, 0.f, 0.f, 0.f);
  d_edges4[opp * 64 + tx] = active_o ? f4_add(out0_o, out1_r) : make_float4(0.f, 0.f, 0.f, 0.f);
}

extern "C" __global__ __launch_bounds__(64, 12) void rev_ln_bwd_accum_pair_w512_q2(
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ dy,
    const float4* __restrict__ dy_res_opt,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const uint2* __restrict__ prior_f16,
    const uint8_t* __restrict__ prior_scale,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials,
    float4* __restrict__ dbeta_partials,
    int rows,
    int has_prior,
    int has_dy_res) {
  __shared__ float s_sw[2];
  __shared__ float s_scw[2];

  const int tx = threadIdx.x;  // 0..63
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int64_t stride = static_cast<int64_t>(gridDim.x);
  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < static_cast<int64_t>(rows); row += stride) {
    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : row;
    const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    const int64_t opp = is_valid ? opp_raw : row;
    const bool mutual = is_valid && (opp != row) && valid[opp] && (reverse[opp] == row);
    if (mutual && opp < row) continue;

    const bool paired = mutual && (opp > row);
    const bool active_r = (cutoff[row] > 0.0f);
    const float4 x_r = active_r ? edges4[row * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
    const bool active_o = is_valid && (cutoff[opp] > 0.0f);
    const float4 x_o = active_o
        ? ((opp == row) ? x_r : edges4[opp * 64 + tx])
        : make_float4(0.f, 0.f, 0.f, 0.f);

    // --- Row r ---
    float4 out0_r, out1_r;
    {
      const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
      const float mu = mean[row];
      const float inv = rstd[row];
      const float4 c0 = f4_sub_s(x_r, mu);
      const float4 c1 = f4_sub_s(x_o, mu);
      const float4 dy0 = dy[base + tx];
      const float4 dy1 = dy[base + 64 + tx];
      db0 = f4_add(db0, dy0);
      db1 = f4_add(db1, dy1);
      dw0.x = fmaf(dy0.x, c0.x * inv, dw0.x);
      dw0.y = fmaf(dy0.y, c0.y * inv, dw0.y);
      dw0.z = fmaf(dy0.z, c0.z * inv, dw0.z);
      dw0.w = fmaf(dy0.w, c0.w * inv, dw0.w);
      dw1.x = fmaf(dy1.x, c1.x * inv, dw1.x);
      dw1.y = fmaf(dy1.y, c1.y * inv, dw1.y);
      dw1.z = fmaf(dy1.z, c1.z * inv, dw1.z);
      dw1.w = fmaf(dy1.w, c1.w * inv, dw1.w);

      const float4 w0 = f4_mul(dy0, g0);
      const float4 w1 = f4_mul(dy1, g1);
      float sw = warp_allreduce_sum(f4_sum(w0) + f4_sum(w1));
      float scw = warp_allreduce_sum(f4_dot(c0, w0) + f4_dot(c1, w1));
      if (lane == 0) { s_sw[wid] = sw; s_scw[wid] = scw; }
      __syncthreads();
      const float row_sw = (s_sw[0] + s_sw[1]) * kInvWidth;
      const float row_scw = (s_scw[0] + s_scw[1]) * (kInvWidth * inv * inv);
      out0_r = make_float4(
          inv * ((w0.x - row_sw) - c0.x * row_scw),
          inv * ((w0.y - row_sw) - c0.y * row_scw),
          inv * ((w0.z - row_sw) - c0.z * row_scw),
          inv * ((w0.w - row_sw) - c0.w * row_scw));
      out1_r = make_float4(
          inv * ((w1.x - row_sw) - c1.x * row_scw),
          inv * ((w1.y - row_sw) - c1.y * row_scw),
          inv * ((w1.z - row_sw) - c1.z * row_scw),
          inv * ((w1.w - row_sw) - c1.w * row_scw));
      if (has_prior) {
        out0_r = f4_add(out0_r, load_sfp16_w512_f4(prior_f16, prior_scale, base + tx));
        out1_r = f4_add(out1_r, load_sfp16_w512_f4(prior_f16, prior_scale, base + 64 + tx));
      }
      if (has_dy_res) {
        out0_r = f4_add(out0_r, dy_res_opt[static_cast<int64_t>(row) * 64 + tx]);
      }
    }

    if (!paired) {
      float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
      if (active_r) {
        eg = is_valid ? f4_add(out0_r, out1_r) : out0_r;
      }
      d_edges4[static_cast<int64_t>(row) * 64 + tx] = eg;
      __syncthreads();
      continue;
    }

    // --- Row opp ---
    __syncthreads();
    float4 out0_o, out1_o;
    {
      const int64_t base = opp * kVec4Cols;
      const float mu = mean[opp];
      const float inv = rstd[opp];
      const float4 c0 = f4_sub_s(x_o, mu);
      const float4 c1 = f4_sub_s(x_r, mu);
      const float4 dy0 = dy[base + tx];
      const float4 dy1 = dy[base + 64 + tx];
      db0 = f4_add(db0, dy0);
      db1 = f4_add(db1, dy1);
      dw0.x = fmaf(dy0.x, c0.x * inv, dw0.x);
      dw0.y = fmaf(dy0.y, c0.y * inv, dw0.y);
      dw0.z = fmaf(dy0.z, c0.z * inv, dw0.z);
      dw0.w = fmaf(dy0.w, c0.w * inv, dw0.w);
      dw1.x = fmaf(dy1.x, c1.x * inv, dw1.x);
      dw1.y = fmaf(dy1.y, c1.y * inv, dw1.y);
      dw1.z = fmaf(dy1.z, c1.z * inv, dw1.z);
      dw1.w = fmaf(dy1.w, c1.w * inv, dw1.w);

      const float4 w0 = f4_mul(dy0, g0);
      const float4 w1 = f4_mul(dy1, g1);
      float sw = warp_allreduce_sum(f4_sum(w0) + f4_sum(w1));
      float scw = warp_allreduce_sum(f4_dot(c0, w0) + f4_dot(c1, w1));
      if (lane == 0) { s_sw[wid] = sw; s_scw[wid] = scw; }
      __syncthreads();
      const float row_sw = (s_sw[0] + s_sw[1]) * kInvWidth;
      const float row_scw = (s_scw[0] + s_scw[1]) * (kInvWidth * inv * inv);
      out0_o = make_float4(
          inv * ((w0.x - row_sw) - c0.x * row_scw),
          inv * ((w0.y - row_sw) - c0.y * row_scw),
          inv * ((w0.z - row_sw) - c0.z * row_scw),
          inv * ((w0.w - row_sw) - c0.w * row_scw));
      out1_o = make_float4(
          inv * ((w1.x - row_sw) - c1.x * row_scw),
          inv * ((w1.y - row_sw) - c1.y * row_scw),
          inv * ((w1.z - row_sw) - c1.z * row_scw),
          inv * ((w1.w - row_sw) - c1.w * row_scw));
      if (has_prior) {
        out0_o = f4_add(out0_o, load_sfp16_w512_f4(prior_f16, prior_scale, base + tx));
        out1_o = f4_add(out1_o, load_sfp16_w512_f4(prior_f16, prior_scale, base + 64 + tx));
      }
      if (has_dy_res) {
        out0_o = f4_add(out0_o, dy_res_opt[opp * 64 + tx]);
      }
    }

    d_edges4[static_cast<int64_t>(row) * 64 + tx] = active_r ? f4_add(out0_r, out1_o) : make_float4(0.f, 0.f, 0.f, 0.f);
    d_edges4[opp * 64 + tx] = active_o ? f4_add(out0_o, out1_r) : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
  }

  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
  dgamma_partials[pbase + tx] = dw0;
  dgamma_partials[pbase + 64 + tx] = dw1;
  dbeta_partials[pbase + tx] = db0;
  dbeta_partials[pbase + 64 + tx] = db1;
}

// =============================================================================
//  Direct SFP16 + MXFP8 Emitting Raw-Reverse LayerNorm(W=512) Fwd & B2
// Eliminates 25.5 MB/call FP32 intermediate (x_norm_f32 / u_y_f32) -> 2x lower BW!
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_fwd_w512_sfp16_and_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    uint2* __restrict__ y_f16,
    uint8_t* __restrict__ y_scale,
    uint8_t* __restrict__ y_fp8,
    uint8_t* __restrict__ y_sf,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512]; // 32 KB
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int tid = ty * 64 + tx; // 0..255
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int k64 = blockIdx.x;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  const float4 b0 = beta[tx];
  const float4 b1 = beta[64 + tx];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + ty;
      const int row = k64 * 64 + k_half * 32 + r_local;
      const bool ok = (row < rows);
      float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float sum = 0.0f;
      if (ok) {
        const bool active = (cutoff[row] > 0.0f);
        const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
        if (active) x0 = edges4[r_off];
        residual4[r_off] = f4_add(baseline4[r_off], x0);

        const bool is_valid_raw = valid[row];
        const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
        const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
        const int64_t opp = is_valid ? opp_raw : 0;
        if (is_valid && (cutoff[opp] > 0.0f)) {
          x1 = edges4[opp * 64 + tx];
        }
        sum = f4_sum(x0) + f4_sum(x1);
      }
      sum = warp_allreduce_sum(sum);
      if (lane == 0) s_sum[ty][wid] = sum;
      __syncthreads();

      float mu = 0.0f;
      float var_part = 0.0f;
      float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (ok) {
        mu = (s_sum[ty][0] + s_sum[ty][1]) * kInvWidth;
        c0 = f4_sub_s(x0, mu);
        c1 = f4_sub_s(x1, mu);
        var_part = f4_dot(c0, c0) + f4_dot(c1, c1);
      }
      var_part = warp_allreduce_sum(var_part);
      if (lane == 0) s_var[ty][wid] = var_part;
      __syncthreads();

      float4 y0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 y1 = make_float4(0.f, 0.f, 0.f, 0.f);
      uint2 qb0 = make_uint2(0u, 0u);
      uint2 qb1 = make_uint2(0u, 0u);
      int64_t base = 0;
      if (ok) {
        const float var = (s_var[ty][0] + s_var[ty][1]) * kInvWidth;
        const float inv = rsqrtf(var + eps);
        if (tx == 0) {
          mean_out[row] = mu;
          rstd_out[row] = inv;
        }
        y0 = make_float4(
            fmaf(c0.x * inv, g0.x, b0.x), fmaf(c0.y * inv, g0.y, b0.y),
            fmaf(c0.z * inv, g0.z, b0.z), fmaf(c0.w * inv, g0.w, b0.w));
        y1 = make_float4(
            fmaf(c1.x * inv, g1.x, b1.x), fmaf(c1.y * inv, g1.y, b1.y),
            fmaf(c1.z * inv, g1.z, b1.z), fmaf(c1.w * inv, g1.w, b1.w));
        base = static_cast<int64_t>(row) * kVec4Cols;
        qb0 = pack_f4_to_bf16_u2(y0);
        qb1 = pack_f4_to_bf16_u2(y1);
      }
      store_sfp16_w512_f4(y0, ok, y_f16, y_scale, base + tx);
      store_sfp16_w512_f4(y1, ok, y_f16, y_scale, base + 64 + tx);
      rev_st_smem_bf16_swz512(smem_bf16, r_local, tx, qb0);
      rev_st_smem_bf16_swz512(smem_bf16, r_local, 64 + tx, qb1);
    }
    __syncthreads();
    rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid,       k64, k_half, y_fp8, y_sf);
    rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid + 256, k64, k_half, y_fp8, y_sf);
    if (k_half == 0) __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_b2_w512_dual_q2_sfp16_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    uint2* __restrict__ u_y_f16,
    uint8_t* __restrict__ u_y_scale,
    uint8_t* __restrict__ u_y_fp8,
    uint8_t* __restrict__ u_y_sf,
    float4* __restrict__ dgamma_partials,
    int rows,
    int k_tiles,
    int has_u_edges,
    int has_u_base) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512]; // 32 KB
  __shared__ float s_red[4][2][5];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int tid = ty * 64 + tx; // 0..255
  const int lane = tx & 31;
  const int wid = tx >> 5;

  const float4 g0 = gamma[tx];
  const float4 g1 = gamma[64 + tx];
  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + ty;
        const int row = k64 * 64 + k_half * 32 + r_local;
        const bool ok = (row < rows);
        float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dy0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dy1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float inv = 0.0f;

        float sw = 0.0f, scw = 0.0f, su = 0.0f, scu = 0.0f, suw = 0.0f;
        if (ok) {
          const int64_t base = static_cast<int64_t>(row) * kVec4Cols;
          const int64_t r_off = static_cast<int64_t>(row) * 64 + tx;
          const float mu = mean[row];
          inv = rstd[row];
          const bool active = (cutoff[row] > 0.0f);
          const float4 x0 = active ? edges4[r_off] : make_float4(0.f, 0.f, 0.f, 0.f);
          if (has_u_edges && active) u0 = u_edges4[r_off];
          float4 ur = u0;
          if (has_u_base) ur = f4_add(ur, u_base_opt[r_off]);
          u_res4[r_off] = ur;

          const bool is_valid_raw = valid[row];
          const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
          const bool opp_ok = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
          const int64_t opp = opp_ok ? opp_raw : 0;
          const bool opp_active = opp_ok && (cutoff[opp] > 0.0f);
          const float4 x1 = opp_active ? edges4[opp * 64 + tx] : make_float4(0.f, 0.f, 0.f, 0.f);
          if (has_u_edges && opp_active) u1 = u_edges4[opp * 64 + tx];

          c0 = f4_sub_s(x0, mu);
          c1 = f4_sub_s(x1, mu);
          dy0 = ldcs_f4(&grad_y[base + tx]);
          dy1 = ldcs_f4(&grad_y[base + 64 + tx]);

          const float4 w0 = f4_mul(dy0, g0);
          const float4 w1 = f4_mul(dy1, g1);
          sw = f4_sum(w0) + f4_sum(w1);
          scw = f4_dot(c0, w0) + f4_dot(c1, w1);
          su = f4_sum(u0) + f4_sum(u1);
          scu = f4_dot(c0, u0) + f4_dot(c1, u1);
          suw = f4_dot(u0, w0) + f4_dot(u1, w1);
        }

        sw = warp_allreduce_sum(sw);
        scw = warp_allreduce_sum(scw);
        su = warp_allreduce_sum(su);
        scu = warp_allreduce_sum(scu);
        suw = warp_allreduce_sum(suw);
        if (lane == 0) {
          s_red[ty][wid][0] = sw;
          s_red[ty][wid][1] = scw;
          s_red[ty][wid][2] = su;
          s_red[ty][wid][3] = scu;
          s_red[ty][wid][4] = suw;
        }
        __syncthreads();

        float4 dx0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dx1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 uy0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 uy1 = make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 ub0 = make_uint2(0u, 0u);
        uint2 ub1 = make_uint2(0u, 0u);
        int64_t base = 0;
        if (ok) {
          const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
          const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
          const float r_su = s_red[ty][0][2] + s_red[ty][1][2];
          const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
          const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];

          const float r2 = inv * inv;
          const float r3 = r2 * inv;
          const float r3_invW = r3 * kInvWidth;

          const float corr = (r_su * r_sw * kInvWidth - r_suw)
                           + (3.0f * kInvWidth) * r2 * r_scu * r_scw;
          const float k_x = r3_invW * corr;
          const float k_w = r3_invW * r_scu;
          const float k_u = r3_invW * r_scw;
          const float mean_w = r_sw * kInvWidth;
          const float mean_u = r_su * kInvWidth;

          const float r_invW = inv * kInvWidth;
          const float r2_scu = r2 * r_scu;
          base = static_cast<int64_t>(row) * kVec4Cols;

          {
            const float4 w0 = f4_mul(dy0, g0);
            dx0 = make_float4(
                fmaf(c0.x, k_x, fmaf(k_w, mean_w - w0.x, k_u * (mean_u - u0.x))),
                fmaf(c0.y, k_x, fmaf(k_w, mean_w - w0.y, k_u * (mean_u - u0.y))),
                fmaf(c0.z, k_x, fmaf(k_w, mean_w - w0.z, k_u * (mean_u - u0.z))),
                fmaf(c0.w, k_x, fmaf(k_w, mean_w - w0.w, k_u * (mean_u - u0.w))));
            const float4 p0 = make_float4(
                r_invW * (fmaf(u0.x, 512.0f, -r_su) - c0.x * r2_scu),
                r_invW * (fmaf(u0.y, 512.0f, -r_su) - c0.y * r2_scu),
                r_invW * (fmaf(u0.z, 512.0f, -r_su) - c0.z * r2_scu),
                r_invW * (fmaf(u0.w, 512.0f, -r_su) - c0.w * r2_scu));
            uy0 = f4_mul(g0, p0);
            ub0 = pack_f4_to_bf16_u2(uy0);
            dw0.x = fmaf(dy0.x, p0.x, dw0.x);
            dw0.y = fmaf(dy0.y, p0.y, dw0.y);
            dw0.z = fmaf(dy0.z, p0.z, dw0.z);
            dw0.w = fmaf(dy0.w, p0.w, dw0.w);
          }
          {
            const float4 w1 = f4_mul(dy1, g1);
            dx1 = make_float4(
                fmaf(c1.x, k_x, fmaf(k_w, mean_w - w1.x, k_u * (mean_u - u1.x))),
                fmaf(c1.y, k_x, fmaf(k_w, mean_w - w1.y, k_u * (mean_u - u1.y))),
                fmaf(c1.z, k_x, fmaf(k_w, mean_w - w1.z, k_u * (mean_u - u1.z))),
                fmaf(c1.w, k_x, fmaf(k_w, mean_w - w1.w, k_u * (mean_u - u1.w))));
            const float4 p1 = make_float4(
                r_invW * (fmaf(u1.x, 512.0f, -r_su) - c1.x * r2_scu),
                r_invW * (fmaf(u1.y, 512.0f, -r_su) - c1.y * r2_scu),
                r_invW * (fmaf(u1.z, 512.0f, -r_su) - c1.z * r2_scu),
                r_invW * (fmaf(u1.w, 512.0f, -r_su) - c1.w * r2_scu));
            uy1 = f4_mul(g1, p1);
            ub1 = pack_f4_to_bf16_u2(uy1);
            dw1.x = fmaf(dy1.x, p1.x, dw1.x);
            dw1.y = fmaf(dy1.y, p1.y, dw1.y);
            dw1.z = fmaf(dy1.z, p1.z, dw1.z);
            dw1.w = fmaf(dy1.w, p1.w, dw1.w);
          }
        }
        store_sfp16_w512_f4(dx0, ok, d_packed_b1_f16, d_packed_b1_scale, base + tx);
        store_sfp16_w512_f4(dx1, ok, d_packed_b1_f16, d_packed_b1_scale, base + 64 + tx);
        store_sfp16_w512_f4(uy0, ok, u_y_f16, u_y_scale, base + tx);
        store_sfp16_w512_f4(uy1, ok, u_y_f16, u_y_scale, base + 64 + tx);
        rev_st_smem_bf16_swz512(smem_bf16, r_local, tx, ub0);
        rev_st_smem_bf16_swz512(smem_bf16, r_local, 64 + tx, ub1);
        __syncthreads();
      }
      rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid,       k64, k_half, u_y_fp8, u_y_sf);
      rev_quant_emit_32x1_bf16_smem512(smem_bf16, tid + 256, k64, k_half, u_y_fp8, u_y_sf);
      __syncthreads();
    }
  }

  float4 (*s_dw)[kVec4Cols] = reinterpret_cast<float4 (*)[kVec4Cols]>(smem_bf16);
  s_dw[ty][tx] = dw0;
  s_dw[ty][64 + tx] = dw1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * kVec4Cols;
    dgamma_partials[pbase + tx] =
        f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx]));
    dgamma_partials[pbase + 64 + tx] =
        f4_add(f4_add(s_dw[0][64 + tx], s_dw[1][64 + tx]),
               f4_add(s_dw[2][64 + tx], s_dw[3][64 + tx]));
  }
}


// =============================================================================
//  Arbitrary-Width Reverse-Edge Fusion & LayerNorm Kernels
// Supports ALL D_e % 16 == 0 (W = 2*D_e % 32 == 0): 96, 128, 144, 192, 256, 384, 512, 768+
// Preserves 100% involution ownership safety & es==240 isfinite clamp, STACK:0 LOCAL:0!
// =============================================================================

__device__ __forceinline__ void store_sfp16_generic_f4(
    const float4& v, bool valid, uint2* data_u2, uint8_t* scale_out, int64_t row, int col4, int W4) {
  float m = valid ? fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) : 0.0f;
  m = fmaxf(m, __shfl_xor_sync(kFullMask, m, 4));
  m = fmaxf(m, __shfl_xor_sync(kFullMask, m, 2));
  m = fmaxf(m, __shfl_xor_sync(kFullMask, m, 1));
  uint32_t em = (__float_as_uint(m) >> 23) & 0xFFu;
  uint32_t es = (m == 0.0f) ? 127u : (em > 15u ? (em < 254u ? (em - 14u) : 240u) : 1u);
  float inv_s = __uint_as_float((254u - es) << 23);
  if (valid) {
    if ((threadIdx.x & 7) == 0) {
      scale_out[row * static_cast<int64_t>(W4 >> 3) + (col4 >> 3)] = static_cast<uint8_t>(es);
    }
    float4 vs = make_float4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    if (es == 240u) {
      vs.x = isfinite(vs.x) ? fminf(fmaxf(vs.x, -32752.0f), 32752.0f) : vs.x;
      vs.y = isfinite(vs.y) ? fminf(fmaxf(vs.y, -32752.0f), 32752.0f) : vs.y;
      vs.z = isfinite(vs.z) ? fminf(fmaxf(vs.z, -32752.0f), 32752.0f) : vs.z;
      vs.w = isfinite(vs.w) ? fminf(fmaxf(vs.w, -32752.0f), 32752.0f) : vs.w;
    }
    stcs_u2(data_u2 + row * static_cast<int64_t>(W4) + col4, pack_f4_to_fp16_u2(vs));
  }
}

__device__ __forceinline__ float4 load_sfp16_generic_f4(
    const uint2* data_u2, const uint8_t* scale_in, int64_t row, int col4, int W4) {
  uint32_t e = static_cast<uint32_t>(scale_in[row * static_cast<int64_t>(W4 >> 3) + (col4 >> 3)]);
  float sc = __uint_as_float(e << 23);
  float4 v = unpack_fp16_u2_to_f4(ldcs_u2(data_u2 + row * static_cast<int64_t>(W4) + col4));
  return make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
}

__device__ __forceinline__ void rev_st_smem_bf16_swz256(
    uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * 256 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void rev_quant_emit_32x1_bf16_smem256(
    const uint16_t* __restrict__ smem_bf16,
    int col_local, int col_global, int W, int k64, int k_half,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_sf) {
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int r0 = i * 2;
    const int r1 = r0 + 1;
    const uint32_t lo = smem_bf16[r0 * 256 + (col_local ^ ((r0 & 7) << 3))];
    const uint32_t hi = smem_bf16[r1 * 256 + (col_local ^ ((r1 & 7) << 3))];
    const uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = rev_max_u16x2(amax2, p & ABS_MASK);
  }
  const uint32_t amax = max(amax2 & 0x7fffu, amax2 >> 16);
  const uint32_t e = (amax + 0x1fu) >> 7;
  const uint32_t u = (e > 9u) ? min(e - 8u, 253u) : 1u;
  const float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = rev_bf16x4_to_e4m3x4(raw[0],  raw[1],  inv_s);
  q0.y = rev_bf16x4_to_e4m3x4(raw[2],  raw[3],  inv_s);
  q0.z = rev_bf16x4_to_e4m3x4(raw[4],  raw[5],  inv_s);
  q0.w = rev_bf16x4_to_e4m3x4(raw[6],  raw[7],  inv_s);
  q1.x = rev_bf16x4_to_e4m3x4(raw[8],  raw[9],  inv_s);
  q1.y = rev_bf16x4_to_e4m3x4(raw[10], raw[11], inv_s);
  q1.z = rev_bf16x4_to_e4m3x4(raw[12], raw[13], inv_s);
  q1.w = rev_bf16x4_to_e4m3x4(raw[14], raw[15], inv_s);

  const size_t out_row = static_cast<size_t>(k64) * static_cast<size_t>(W) + static_cast<size_t>(col_global);
  uint8_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<size_t>(k_half * 32);
  rev_stcs_u4(reinterpret_cast<uint4*>(out_p + 0), q0);
  rev_stcs_u4(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<size_t>(k64 * 2 + k_half) * static_cast<size_t>(W) + static_cast<size_t>(col_global)] =
      static_cast<uint8_t>(u);
}

// Generic partials reduction for any width_f4 (grid = ((width_f4 + 31)/32, 1, 1), block = (32, 8, 1))
extern "C" __global__ __launch_bounds__(256) void reduce_partials_generic_add(
    const float4* __restrict__ partials,
    const float4* __restrict__ prior_opt,
    float4* __restrict__ out,
    int num_parts,
    int width_f4,
    int has_prior) {
  __shared__ float4 sdata[8][32];
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int col4 = blockIdx.x * 32 + lane;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < width_f4) {
    for (int p = wy; p < num_parts; p += 8) {
      acc = f4_add(acc, partials[static_cast<int64_t>(p) * width_f4 + col4]);
    }
  }
  sdata[wy][lane] = acc;
  __syncthreads();
  if (wy == 0 && col4 < width_f4) {
    float4 s = sdata[0][lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = f4_add(s, sdata[w][lane]);
    }
    if (has_prior) {
      s = f4_add(s, prior_opt[col4]);
    }
    out[col4] = s;
  }
}

// Generic Raw-Reverse LayerNorm Fwd (any D_e % 16 == 0, W = 2*D_e) -> residual, y_f32, y_bf16, mean, rstd
extern "C" __global__ __launch_bounds__(256) void rev_ln_fwd_generic_f32_bf16(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    float4* __restrict__ y_f32,
    uint2* __restrict__ y_bf16,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int D4) {
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];
  const int tx = threadIdx.x; // 0..63
  const int ty = threadIdx.y; // 0..3
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int row = blockIdx.x * 4 + ty;
  const int W4 = D4 * 2;
  const float invW = 1.0f / static_cast<float>(W4 * 4);

  const bool ok = (row < rows);
  bool active = false, opp_active = false;
  int64_t opp = 0;
  float sum = 0.0f;
  if (ok) {
    active = (cutoff[row] > 0.0f);
    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
    const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    opp = is_valid ? opp_raw : 0;
    opp_active = is_valid && (cutoff[opp] > 0.0f);

    for (int c4 = tx; c4 < W4; c4 += 64) {
      float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (c4 < D4) {
        const int64_t off = static_cast<int64_t>(row) * D4 + c4;
        if (active) xv = edges4[off];
        residual4[off] = f4_add(baseline4[off], xv);
      } else if (opp_active) {
        xv = edges4[opp * D4 + (c4 - D4)];
      }
      sum += f4_sum(xv);
    }
  }
  sum = warp_allreduce_sum(sum);
  if (lane == 0) s_sum[ty][wid] = sum;
  __syncthreads();

  float mu = 0.0f;
  float var_part = 0.0f;
  if (ok) {
    mu = (s_sum[ty][0] + s_sum[ty][1]) * invW;
    for (int c4 = tx; c4 < W4; c4 += 64) {
      float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (c4 < D4) {
        if (active) xv = edges4[static_cast<int64_t>(row) * D4 + c4];
      } else if (opp_active) {
        xv = edges4[opp * D4 + (c4 - D4)];
      }
      float4 cv = f4_sub_s(xv, mu);
      var_part += f4_dot(cv, cv);
    }
  }
  var_part = warp_allreduce_sum(var_part);
  if (lane == 0) s_var[ty][wid] = var_part;
  __syncthreads();

  if (ok) {
    const float inv = rsqrtf((s_var[ty][0] + s_var[ty][1]) * invW + eps);
    if (tx == 0) {
      mean_out[row] = mu;
      rstd_out[row] = inv;
    }
    const int64_t base = static_cast<int64_t>(row) * W4;
    for (int c4 = tx; c4 < W4; c4 += 64) {
      float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (c4 < D4) {
        if (active) xv = edges4[static_cast<int64_t>(row) * D4 + c4];
      } else if (opp_active) {
        xv = edges4[opp * D4 + (c4 - D4)];
      }
      const float4 cv = f4_sub_s(xv, mu);
      const float4 gv = gamma[c4];
      const float4 bv = beta[c4];
      const float4 yv = make_float4(
          fmaf(cv.x * inv, gv.x, bv.x), fmaf(cv.y * inv, gv.y, bv.y),
          fmaf(cv.z * inv, gv.z, bv.z), fmaf(cv.w * inv, gv.w, bv.w));
      y_f32[base + c4] = yv;
      stcs_u2(&y_bf16[base + c4], pack_f4_to_bf16_u2(yv));
    }
  }
}

// Generic Direct SFP16/F32 + MXFP8 Raw-Reverse LayerNorm Fwd (W % 256 == 0: D_e = 128, 256, 384, 512, 768)
// Fixed 16 KB swizzled SMEM (smem_bf16[32*256]) -> 3+ CTAs/SM, STACK:0 LOCAL:0!
template <bool EMIT_SFP16>
__device__ __forceinline__ void rev_ln_fwd_generic_mxfp8_impl(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    float4* __restrict__ y_f32,
    uint2* __restrict__ y_f16,
    uint8_t* __restrict__ y_scale,
    uint8_t* __restrict__ y_fp8,
    uint8_t* __restrict__ y_sf,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int D4) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 256]; // 16 KB
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];
  __shared__ float s_mu[32];
  __shared__ float s_inv[32];

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int tid = ty * 64 + tx; // 0..255
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int k64 = blockIdx.x;
  const int W4 = D4 * 2;
  const int W = W4 * 4;
  const float invW = 1.0f / static_cast<float>(W);

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    // Pass A: compute residual, mean, rstd for all 32 rows
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + ty;
      const int row = k64 * 64 + k_half * 32 + r_local;
      const bool ok = (row < rows);
      bool active = false, opp_active = false;
      int64_t opp = 0;
      float sum = 0.0f;
      if (ok) {
        active = (cutoff[row] > 0.0f);
        const bool is_valid_raw = valid[row];
        const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
        const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
        opp = is_valid ? opp_raw : 0;
        opp_active = is_valid && (cutoff[opp] > 0.0f);
        for (int c4 = tx; c4 < W4; c4 += 64) {
          float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
          if (c4 < D4) {
            const int64_t off = static_cast<int64_t>(row) * D4 + c4;
            if (active) xv = edges4[off];
            residual4[off] = f4_add(baseline4[off], xv);
          } else if (opp_active) {
            xv = edges4[opp * D4 + (c4 - D4)];
          }
          sum += f4_sum(xv);
        }
      }
      sum = warp_allreduce_sum(sum);
      if (lane == 0) s_sum[ty][wid] = sum;
      __syncthreads();

      float mu = 0.0f;
      float var_part = 0.0f;
      if (ok) {
        mu = (s_sum[ty][0] + s_sum[ty][1]) * invW;
        for (int c4 = tx; c4 < W4; c4 += 64) {
          float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
          if (c4 < D4) {
            if (active) xv = edges4[static_cast<int64_t>(row) * D4 + c4];
          } else if (opp_active) {
            xv = edges4[opp * D4 + (c4 - D4)];
          }
          float4 cv = f4_sub_s(xv, mu);
          var_part += f4_dot(cv, cv);
        }
      }
      var_part = warp_allreduce_sum(var_part);
      if (lane == 0) s_var[ty][wid] = var_part;
      __syncthreads();

      if (tx == 0) {
        if (ok) {
          const float inv = rsqrtf((s_var[ty][0] + s_var[ty][1]) * invW + eps);
          mean_out[row] = mu;
          rstd_out[row] = inv;
          s_mu[r_local] = mu;
          s_inv[r_local] = inv;
        } else {
          s_mu[r_local] = 0.0f;
          s_inv[r_local] = 0.0f;
        }
      }
    }
    __syncthreads();

    // Pass B: stream 256 columns (64 float4) at a time -> SFP16/F32 + MXFP8
    #pragma unroll 1
    for (int c4_tile = 0; c4_tile < W4; c4_tile += 64) {
      const int c4 = c4_tile + tx;
      const float4 gv = gamma[c4];
      const float4 bv = beta[c4];
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + ty;
        const int row = k64 * 64 + k_half * 32 + r_local;
        const bool ok = (row < rows);
        float4 yv = make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 qb = make_uint2(0u, 0u);
        if (ok) {
          float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
          if (c4 < D4) {
            if (cutoff[row] > 0.0f) xv = edges4[static_cast<int64_t>(row) * D4 + c4];
          } else {
            const bool is_valid_raw = valid[row];
            const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
            if (is_valid_raw && opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows) && cutoff[opp_raw] > 0.0f) {
              xv = edges4[opp_raw * D4 + (c4 - D4)];
            }
          }
          const float mu = s_mu[r_local];
          const float inv = s_inv[r_local];
          const float4 cv = f4_sub_s(xv, mu);
          yv = make_float4(
              fmaf(cv.x * inv, gv.x, bv.x), fmaf(cv.y * inv, gv.y, bv.y),
              fmaf(cv.z * inv, gv.z, bv.z), fmaf(cv.w * inv, gv.w, bv.w));
          if constexpr (!EMIT_SFP16) {
            y_f32[static_cast<int64_t>(row) * W4 + c4] = yv;
          }
          qb = pack_f4_to_bf16_u2(yv);
        }
        if constexpr (EMIT_SFP16) {
          store_sfp16_generic_f4(yv, ok, y_f16, y_scale, static_cast<int64_t>(row), c4, W4);
        }
        rev_st_smem_bf16_swz256(smem_bf16, r_local, tx, qb);
      }
      __syncthreads();
      rev_quant_emit_32x1_bf16_smem256(smem_bf16, tid, c4_tile * 4 + tid, W, k64, k_half, y_fp8, y_sf);
      __syncthreads();
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_fwd_generic_sfp16_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    uint2* __restrict__ y_f16,
    uint8_t* __restrict__ y_scale,
    uint8_t* __restrict__ y_fp8,
    uint8_t* __restrict__ y_sf,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int D4) {
  rev_ln_fwd_generic_mxfp8_impl<true>(
      edges4, baseline4, cutoff, reverse, valid, gamma, beta, residual4,
      nullptr, y_f16, y_scale, y_fp8, y_sf, mean_out, rstd_out, eps, rows, D4);
}

extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_fwd_generic_f32_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ baseline4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ residual4,
    float4* __restrict__ y_f32,
    uint8_t* __restrict__ y_fp8,
    uint8_t* __restrict__ y_sf,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int D4) {
  rev_ln_fwd_generic_mxfp8_impl<false>(
      edges4, baseline4, cutoff, reverse, valid, gamma, beta, residual4,
      y_f32, nullptr, nullptr, y_fp8, y_sf, mean_out, rstd_out, eps, rows, D4);
}

__device__ __forceinline__ void f4_atomic_add(float4* dst, const float4& v) {
  float* p = reinterpret_cast<float*>(dst);
  atomicAdd(p + 0, v.x);
  atomicAdd(p + 1, v.y);
  atomicAdd(p + 2, v.z);
  atomicAdd(p + 3, v.w);
}

// Fast device-side involution check (0 D2H sync, 100% CUDA Graph safe):
// Sets *non_inv_flag = 1 iff any valid row fails 0 <= opp < rows && valid[opp] && reverse[opp] == row.
extern "C" __global__ __launch_bounds__(256) void rev_check_involution_flag(
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    int rows,
    int* __restrict__ non_inv_flag) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  if (!valid[row]) return;
  const int64_t opp = reverse[row];
  if (opp < 0 || opp >= static_cast<int64_t>(rows) || !valid[opp] || reverse[opp] != static_cast<int64_t>(row)) {
    atomicExch(non_inv_flag, 1);
  }
}

extern "C" __global__ __launch_bounds__(256) void rev_zero_if_non_inv(
    float4* __restrict__ dst,
    int64_t n4,
    const int* __restrict__ non_inv_flag) {
  if (*non_inv_flag == 0) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < n4; i += step) {
    dst[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

// Generic Pair-Fused Involution Reverse-Edge LayerNorm B1 (arbitrary D_e % 16 == 0)
// Exact on both mutual involutions (zero-atomic fast path) and arbitrary asymmetric maps (scatter-add fallback).
extern "C" __global__ __launch_bounds__(64, 12) void rev_ln_b1_pair_generic_f32(
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ dy_norm,
    const float4* __restrict__ dy_res_opt,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ d_edges4,
    const int* __restrict__ non_inv_flag,
    int rows,
    int has_dy_res,
    int D4) {
  __shared__ float s_red[2][4]; // [wid][sw_r, scw_r, sw_o, scw_o]
  const int row = blockIdx.x;
  if (row >= rows) return;
  const bool is_inv = (non_inv_flag == nullptr) || (*non_inv_flag == 0);
  const bool is_valid_raw = valid[row];
  const int64_t opp_raw = is_valid_raw ? reverse[row] : static_cast<int64_t>(row);
  const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
  const int64_t opp = is_valid ? opp_raw : static_cast<int64_t>(row);
  const bool mutual = is_inv && is_valid && (opp != row) && valid[opp] && (reverse[opp] == static_cast<int64_t>(row));
  if (mutual && opp < row) return;

  const int tx = threadIdx.x; // 0..63
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int W4 = D4 * 2;
  const float invW = 1.0f / static_cast<float>(W4 * 4);

  const bool paired = mutual && (opp > row);
  const bool active_r = (cutoff[row] > 0.0f);
  const bool active_o = is_valid && (cutoff[opp] > 0.0f);
  const float mu_r = mean[row];
  const float inv_r = rstd[row];
  const float mu_o = paired ? mean[opp] : 0.0f;
  const float inv_o = paired ? rstd[opp] : 0.0f;
  const int64_t base_r = static_cast<int64_t>(row) * W4;
  const int64_t base_o = opp * W4;

  float sw_r = 0.f, scw_r = 0.f, sw_o = 0.f, scw_o = 0.f;
  for (int c4 = tx; c4 < D4; c4 += 64) {
    const float4 x_r = active_r ? edges4[static_cast<int64_t>(row) * D4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 x_o = active_o ? ((opp == row) ? x_r : edges4[opp * D4 + c4]) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 g0 = gamma[c4];
    const float4 g1 = gamma[D4 + c4];
    {
      const float4 c0 = f4_sub_s(x_r, mu_r);
      const float4 c1 = f4_sub_s(x_o, mu_r);
      const float4 w0 = f4_mul(dy_norm[base_r + c4], g0);
      const float4 w1 = f4_mul(dy_norm[base_r + D4 + c4], g1);
      sw_r += f4_sum(w0) + f4_sum(w1);
      scw_r += f4_dot(c0, w0) + f4_dot(c1, w1);
    }
    if (paired) {
      const float4 c0 = f4_sub_s(x_o, mu_o);
      const float4 c1 = f4_sub_s(x_r, mu_o);
      const float4 w0 = f4_mul(dy_norm[base_o + c4], g0);
      const float4 w1 = f4_mul(dy_norm[base_o + D4 + c4], g1);
      sw_o += f4_sum(w0) + f4_sum(w1);
      scw_o += f4_dot(c0, w0) + f4_dot(c1, w1);
    }
  }
  sw_r = warp_allreduce_sum(sw_r);
  scw_r = warp_allreduce_sum(scw_r);
  sw_o = warp_allreduce_sum(sw_o);
  scw_o = warp_allreduce_sum(scw_o);
  if (lane == 0) {
    s_red[wid][0] = sw_r;
    s_red[wid][1] = scw_r;
    s_red[wid][2] = sw_o;
    s_red[wid][3] = scw_o;
  }
  __syncthreads();

  const float row_sw_r = (s_red[0][0] + s_red[1][0]) * invW;
  const float row_scw_r = (s_red[0][1] + s_red[1][1]) * (invW * inv_r * inv_r);
  const float row_sw_o = (s_red[0][2] + s_red[1][2]) * invW;
  const float row_scw_o = (s_red[0][3] + s_red[1][3]) * (invW * inv_o * inv_o);

  for (int c4 = tx; c4 < D4; c4 += 64) {
    const float4 x_r = active_r ? edges4[static_cast<int64_t>(row) * D4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 x_o = active_o ? ((opp == row) ? x_r : edges4[opp * D4 + c4]) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 g0 = gamma[c4];
    const float4 g1 = gamma[D4 + c4];

    const float4 c0_r = f4_sub_s(x_r, mu_r);
    const float4 c1_r = f4_sub_s(x_o, mu_r);
    const float4 w0_r = f4_mul(dy_norm[base_r + c4], g0);
    const float4 w1_r = f4_mul(dy_norm[base_r + D4 + c4], g1);
    float4 out0_r = make_float4(
        inv_r * ((w0_r.x - row_sw_r) - c0_r.x * row_scw_r),
        inv_r * ((w0_r.y - row_sw_r) - c0_r.y * row_scw_r),
        inv_r * ((w0_r.z - row_sw_r) - c0_r.z * row_scw_r),
        inv_r * ((w0_r.w - row_sw_r) - c0_r.w * row_scw_r));
    if (has_dy_res) out0_r = f4_add(out0_r, dy_res_opt[static_cast<int64_t>(row) * D4 + c4]);
    float4 out1_r = make_float4(
        inv_r * ((w1_r.x - row_sw_r) - c1_r.x * row_scw_r),
        inv_r * ((w1_r.y - row_sw_r) - c1_r.y * row_scw_r),
        inv_r * ((w1_r.z - row_sw_r) - c1_r.z * row_scw_r),
        inv_r * ((w1_r.w - row_sw_r) - c1_r.w * row_scw_r));

    if (!is_inv) {
      if (active_r) f4_atomic_add(&d_edges4[static_cast<int64_t>(row) * D4 + c4], out0_r);
      if (active_o) f4_atomic_add(&d_edges4[opp * D4 + c4], out1_r);
    } else if (!paired) {
      float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
      if (active_r) eg = (is_valid && opp == row) ? f4_add(out0_r, out1_r) : out0_r;
      d_edges4[static_cast<int64_t>(row) * D4 + c4] = eg;
    } else {
      const float4 c0_o = f4_sub_s(x_o, mu_o);
      const float4 c1_o = f4_sub_s(x_r, mu_o);
      const float4 w0_o = f4_mul(dy_norm[base_o + c4], g0);
      const float4 w1_o = f4_mul(dy_norm[base_o + D4 + c4], g1);
      float4 out0_o = make_float4(
          inv_o * ((w0_o.x - row_sw_o) - c0_o.x * row_scw_o),
          inv_o * ((w0_o.y - row_sw_o) - c0_o.y * row_scw_o),
          inv_o * ((w0_o.z - row_sw_o) - c0_o.z * row_scw_o),
          inv_o * ((w0_o.w - row_sw_o) - c0_o.w * row_scw_o));
      if (has_dy_res) out0_o = f4_add(out0_o, dy_res_opt[opp * D4 + c4]);
      float4 out1_o = make_float4(
          inv_o * ((w1_o.x - row_sw_o) - c1_o.x * row_scw_o),
          inv_o * ((w1_o.y - row_sw_o) - c1_o.y * row_scw_o),
          inv_o * ((w1_o.z - row_sw_o) - c1_o.z * row_scw_o),
          inv_o * ((w1_o.w - row_sw_o) - c1_o.w * row_scw_o));
      d_edges4[static_cast<int64_t>(row) * D4 + c4] = active_r ? f4_add(out0_r, out1_o) : make_float4(0.f, 0.f, 0.f, 0.f);
      d_edges4[opp * D4 + c4] = active_o ? f4_add(out0_o, out1_r) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
}

// Generic Raw-Reverse LayerNorm B2 (any D_e % 16 == 0) -> u_res, d_packed_b1_sfp16, u_y_f32, u_y_bf16, dgamma_partials
extern "C" __global__ __launch_bounds__(256) void rev_ln_b2_generic_dual_q2(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    float4* __restrict__ u_y_f32,
    uint2* __restrict__ u_y_bf16,
    float4* __restrict__ dgamma_partials,
    int rows,
    int has_u_edges,
    int has_u_base,
    int D4) {
  __shared__ float s_red[4][2][5];
  __shared__ float4 s_dw[4][64];

  const int tx = threadIdx.x; // 0..63
  const int ty = threadIdx.y; // 0..3
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int W4 = D4 * 2;
  const float Wf = static_cast<float>(W4 * 4);
  const float invW = 1.0f / Wf;
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * W4;

  // Zero-init this CTA's partials row in L2
  for (int c4 = ty * 64 + tx; c4 < W4; c4 += 256) {
    dgamma_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    const bool ok = (row < rows);
    bool active = false, opp_active = false;
    int64_t opp = 0;
    float mu = 0.0f, inv = 0.0f;
    float sw = 0.f, scw = 0.f, su = 0.f, scu = 0.f, suw = 0.f;

    if (ok) {
      mu = mean[row];
      inv = rstd[row];
      active = (cutoff[row] > 0.0f);
      const bool is_valid_raw = valid[row];
      const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
      const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
      opp = is_valid ? opp_raw : 0;
      opp_active = is_valid && (cutoff[opp] > 0.0f);
      const int64_t base = static_cast<int64_t>(row) * W4;

      for (int c4 = tx; c4 < W4; c4 += 64) {
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 uv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c4 < D4) {
          const int64_t r_off = static_cast<int64_t>(row) * D4 + c4;
          if (active) {
            xv = edges4[r_off];
            if (has_u_edges) uv = u_edges4[r_off];
          }
          float4 ur = uv;
          if (has_u_base) ur = f4_add(ur, u_base_opt[r_off]);
          u_res4[r_off] = ur;
        } else if (opp_active) {
          const int64_t o_off = opp * D4 + (c4 - D4);
          xv = edges4[o_off];
          if (has_u_edges) uv = u_edges4[o_off];
        }
        const float4 cv = f4_sub_s(xv, mu);
        const float4 dyv = ldcs_f4(&grad_y[base + c4]);
        const float4 wv = f4_mul(dyv, gamma[c4]);
        sw += f4_sum(wv);
        scw += f4_dot(cv, wv);
        su += f4_sum(uv);
        scu += f4_dot(cv, uv);
        suw += f4_dot(uv, wv);
      }
    }

    sw = warp_allreduce_sum(sw);
    scw = warp_allreduce_sum(scw);
    su = warp_allreduce_sum(su);
    scu = warp_allreduce_sum(scu);
    suw = warp_allreduce_sum(suw);
    if (lane == 0) {
      s_red[ty][wid][0] = sw;
      s_red[ty][wid][1] = scw;
      s_red[ty][wid][2] = su;
      s_red[ty][wid][3] = scu;
      s_red[ty][wid][4] = suw;
    }
    __syncthreads();

    float k_x = 0.f, k_w = 0.f, k_u = 0.f, mean_w = 0.f, mean_u = 0.f, r_invW = 0.f, r2_scu = 0.f, r_su = 0.f;
    if (ok) {
      const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
      const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
      r_su = s_red[ty][0][2] + s_red[ty][1][2];
      const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
      const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];
      const float r2 = inv * inv;
      const float r3_invW = (r2 * inv) * invW;
      const float corr = (r_su * r_sw * invW - r_suw) + (3.0f * invW) * r2 * r_scw * r_scu;
      k_x = r3_invW * corr;
      k_w = r3_invW * r_scu;
      k_u = r3_invW * r_scw;
      mean_w = r_sw * invW;
      mean_u = r_su * invW;
      r_invW = inv * invW;
      r2_scu = r2 * r_scu;
    }

    const int64_t base = static_cast<int64_t>(row) * W4;
    for (int c4_tile = 0; c4_tile < W4; c4_tile += 64) {
      const int c4 = c4_tile + tx;
      const bool col_ok = ok && (c4 < W4);
      float4 dxv = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 dw_acc = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col_ok) {
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 uv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c4 < D4) {
          if (active) {
            const int64_t r_off = static_cast<int64_t>(row) * D4 + c4;
            xv = edges4[r_off];
            if (has_u_edges) uv = u_edges4[r_off];
          }
        } else if (opp_active) {
          const int64_t o_off = opp * D4 + (c4 - D4);
          xv = edges4[o_off];
          if (has_u_edges) uv = u_edges4[o_off];
        }
        const float4 cv = f4_sub_s(xv, mu);
        const float4 dyv = ldcs_f4(&grad_y[base + c4]);
        const float4 gv = gamma[c4];
        const float4 wv = f4_mul(dyv, gv);
        dxv = make_float4(
            fmaf(cv.x, k_x, fmaf(k_w, mean_w - wv.x, k_u * (mean_u - uv.x))),
            fmaf(cv.y, k_x, fmaf(k_w, mean_w - wv.y, k_u * (mean_u - uv.y))),
            fmaf(cv.z, k_x, fmaf(k_w, mean_w - wv.z, k_u * (mean_u - uv.z))),
            fmaf(cv.w, k_x, fmaf(k_w, mean_w - wv.w, k_u * (mean_u - uv.w))));
        const float r2_scu_invW = r2_scu * invW;
        const float4 pv = make_float4(
            inv * ((uv.x - mean_u) - cv.x * r2_scu_invW),
            inv * ((uv.y - mean_u) - cv.y * r2_scu_invW),
            inv * ((uv.z - mean_u) - cv.z * r2_scu_invW),
            inv * ((uv.w - mean_u) - cv.w * r2_scu_invW));
        const float4 uyv = f4_mul(gv, pv);
        u_y_f32[base + c4] = uyv;
        stcs_u2(&u_y_bf16[base + c4], pack_f4_to_bf16_u2(uyv));
        dw_acc = make_float4(dyv.x * pv.x, dyv.y * pv.y, dyv.z * pv.z, dyv.w * pv.w);
      }
      store_sfp16_generic_f4(dxv, col_ok, d_packed_b1_f16, d_packed_b1_scale, static_cast<int64_t>(row), c4, W4);
      s_dw[ty][tx] = dw_acc;
      __syncthreads();
      if (ty == 0 && c4 < W4) {
        dgamma_partials[pbase + c4] = f4_add(
            dgamma_partials[pbase + c4],
            f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx])));
      }
      __syncthreads();
    }
  }
}

// Generic Direct SFP16/F32 + MXFP8 Raw-Reverse LayerNorm B2 (W % 256 == 0: D_e = 128, 256, 384, 512, 768)
template <bool EMIT_SFP16>
__device__ __forceinline__ void rev_ln_b2_generic_mxfp8_impl(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    float4* __restrict__ u_y_f32,
    uint2* __restrict__ u_y_f16,
    uint8_t* __restrict__ u_y_scale,
    uint8_t* __restrict__ u_y_fp8,
    uint8_t* __restrict__ u_y_sf,
    float4* __restrict__ dgamma_partials,
    int rows,
    int k_tiles,
    int has_u_edges,
    int has_u_base,
    int D4) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 256]; // 16 KB
  __shared__ float s_red[4][2][5];
  __shared__ float s_row_coeff[32][8]; // [k_x, k_w, k_u, mean_w, mean_u, r_invW, r2_scu, r_su] = 1 KB
  __shared__ float4 s_dw[4][64];       // 4 KB

  const int tx = threadIdx.x;   // 0..63
  const int ty = threadIdx.y;   // 0..3
  const int tid = ty * 64 + tx; // 0..255
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int W4 = D4 * 2;
  const int W = W4 * 4;
  const float Wf = static_cast<float>(W);
  const float invW = 1.0f / Wf;
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * W4;

  for (int c4 = tid; c4 < W4; c4 += 256) {
    dgamma_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      // Pass A: compute 5 row reductions + write u_res4 + cache row coeffs for 32 rows
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + ty;
        const int row = k64 * 64 + k_half * 32 + r_local;
        const bool ok = (row < rows);
        float mu = 0.f, inv = 0.f;
        float sw = 0.f, scw = 0.f, su = 0.f, scu = 0.f, suw = 0.f;
        if (ok) {
          mu = mean[row];
          inv = rstd[row];
          const bool active = (cutoff[row] > 0.0f);
          const bool is_valid_raw = valid[row];
          const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
          const bool opp_ok = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
          const int64_t opp = opp_ok ? opp_raw : 0;
          const bool opp_active = opp_ok && (cutoff[opp] > 0.0f);
          const int64_t base = static_cast<int64_t>(row) * W4;

          for (int c4 = tx; c4 < W4; c4 += 64) {
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 uv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c4 < D4) {
              const int64_t r_off = static_cast<int64_t>(row) * D4 + c4;
              if (active) {
                xv = edges4[r_off];
                if (has_u_edges) uv = u_edges4[r_off];
              }
              float4 ur = uv;
              if (has_u_base) ur = f4_add(ur, u_base_opt[r_off]);
              u_res4[r_off] = ur;
            } else if (opp_active) {
              const int64_t o_off = opp * D4 + (c4 - D4);
              xv = edges4[o_off];
              if (has_u_edges) uv = u_edges4[o_off];
            }
            const float4 cv = f4_sub_s(xv, mu);
            const float4 dyv = ldcs_f4(&grad_y[base + c4]);
            const float4 wv = f4_mul(dyv, gamma[c4]);
            sw += f4_sum(wv);
            scw += f4_dot(cv, wv);
            su += f4_sum(uv);
            scu += f4_dot(cv, uv);
            suw += f4_dot(uv, wv);
          }
        }
        sw = warp_allreduce_sum(sw);
        scw = warp_allreduce_sum(scw);
        su = warp_allreduce_sum(su);
        scu = warp_allreduce_sum(scu);
        suw = warp_allreduce_sum(suw);
        if (lane == 0) {
          s_red[ty][wid][0] = sw;
          s_red[ty][wid][1] = scw;
          s_red[ty][wid][2] = su;
          s_red[ty][wid][3] = scu;
          s_red[ty][wid][4] = suw;
        }
        __syncthreads();

        if (tx == 0) {
          if (ok) {
            const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
            const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
            const float r_su = s_red[ty][0][2] + s_red[ty][1][2];
            const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
            const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];
            const float r2 = inv * inv;
            const float r3_invW = (r2 * inv) * invW;
            const float corr = (r_su * r_sw * invW - r_suw) + (3.0f * invW) * r2 * r_scu * r_scw;
            s_row_coeff[r_local][0] = r3_invW * corr;
            s_row_coeff[r_local][1] = r3_invW * r_scu;
            s_row_coeff[r_local][2] = r3_invW * r_scw;
            s_row_coeff[r_local][3] = r_sw * invW;
            s_row_coeff[r_local][4] = r_su * invW;
            s_row_coeff[r_local][5] = inv;
            s_row_coeff[r_local][6] = (r2 * r_scu) * invW;
            s_row_coeff[r_local][7] = 0.0f;
          } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_row_coeff[r_local][k] = 0.0f;
          }
        }
        __syncthreads();
      }

      // Pass B: stream 256 columns (64 float4) at a time -> d_packed_b1_sfp16 + u_y_(sfp16|f32) + u_y_mxfp8 + dgamma
      #pragma unroll 1
      for (int c4_tile = 0; c4_tile < W4; c4_tile += 64) {
        const int c4 = c4_tile + tx;
        const float4 gv = gamma[c4];
        float4 dw_tile = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll 1
        for (int rr = 0; rr < 32; rr += 4) {
          const int r_local = rr + ty;
          const int row = k64 * 64 + k_half * 32 + r_local;
          const bool ok = (row < rows);
          float4 dxv = make_float4(0.f, 0.f, 0.f, 0.f);
          float4 uyv = make_float4(0.f, 0.f, 0.f, 0.f);
          uint2 ub = make_uint2(0u, 0u);
          if (ok) {
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 uv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c4 < D4) {
              if (cutoff[row] > 0.0f) {
                const int64_t r_off = static_cast<int64_t>(row) * D4 + c4;
                xv = edges4[r_off];
                if (has_u_edges) uv = u_edges4[r_off];
              }
            } else {
              const bool is_valid_raw = valid[row];
              const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
              if (is_valid_raw && opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows) && cutoff[opp_raw] > 0.0f) {
                const int64_t o_off = opp_raw * D4 + (c4 - D4);
                xv = edges4[o_off];
                if (has_u_edges) uv = u_edges4[o_off];
              }
            }
            const float mu = mean[row];
            const float4 cv = f4_sub_s(xv, mu);
            const float4 dyv = ldcs_f4(&grad_y[static_cast<int64_t>(row) * W4 + c4]);
            const float4 wv = f4_mul(dyv, gv);
            const float k_x = s_row_coeff[r_local][0];
            const float k_w = s_row_coeff[r_local][1];
            const float k_u = s_row_coeff[r_local][2];
            const float mean_w = s_row_coeff[r_local][3];
            const float mean_u = s_row_coeff[r_local][4];
            const float inv_c = s_row_coeff[r_local][5];
            const float r2_scu_invW = s_row_coeff[r_local][6];

            dxv = make_float4(
                fmaf(cv.x, k_x, fmaf(k_w, mean_w - wv.x, k_u * (mean_u - uv.x))),
                fmaf(cv.y, k_x, fmaf(k_w, mean_w - wv.y, k_u * (mean_u - uv.y))),
                fmaf(cv.z, k_x, fmaf(k_w, mean_w - wv.z, k_u * (mean_u - uv.z))),
                fmaf(cv.w, k_x, fmaf(k_w, mean_w - wv.w, k_u * (mean_u - uv.w))));
            const float4 pv = make_float4(
                inv_c * ((uv.x - mean_u) - cv.x * r2_scu_invW),
                inv_c * ((uv.y - mean_u) - cv.y * r2_scu_invW),
                inv_c * ((uv.z - mean_u) - cv.z * r2_scu_invW),
                inv_c * ((uv.w - mean_u) - cv.w * r2_scu_invW));
            uyv = f4_mul(gv, pv);
            if constexpr (!EMIT_SFP16) {
              u_y_f32[static_cast<int64_t>(row) * W4 + c4] = uyv;
            }
            ub = pack_f4_to_bf16_u2(uyv);
            dw_tile.x = fmaf(dyv.x, pv.x, dw_tile.x);
            dw_tile.y = fmaf(dyv.y, pv.y, dw_tile.y);
            dw_tile.z = fmaf(dyv.z, pv.z, dw_tile.z);
            dw_tile.w = fmaf(dyv.w, pv.w, dw_tile.w);
          }
          store_sfp16_generic_f4(dxv, ok, d_packed_b1_f16, d_packed_b1_scale, static_cast<int64_t>(row), c4, W4);
          if constexpr (EMIT_SFP16) {
            store_sfp16_generic_f4(uyv, ok, u_y_f16, u_y_scale, static_cast<int64_t>(row), c4, W4);
          }
          rev_st_smem_bf16_swz256(smem_bf16, r_local, tx, ub);
        }
        s_dw[ty][tx] = dw_tile;
        __syncthreads();
        rev_quant_emit_32x1_bf16_smem256(smem_bf16, tid, c4_tile * 4 + tid, W, k64, k_half, u_y_fp8, u_y_sf);
        if (ty == 0) {
          dgamma_partials[pbase + c4] = f4_add(
              dgamma_partials[pbase + c4],
              f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx])));
        }
        __syncthreads();
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_b2_generic_dual_q2_sfp16_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    uint2* __restrict__ u_y_f16,
    uint8_t* __restrict__ u_y_scale,
    uint8_t* __restrict__ u_y_fp8,
    uint8_t* __restrict__ u_y_sf,
    float4* __restrict__ dgamma_partials,
    int rows, int k_tiles, int has_u_edges, int has_u_base, int D4) {
  rev_ln_b2_generic_mxfp8_impl<true>(
      edges4, u_edges4, u_base_opt, cutoff, reverse, valid, grad_y, gamma, mean, rstd,
      u_res4, d_packed_b1_f16, d_packed_b1_scale, nullptr, u_y_f16, u_y_scale,
      u_y_fp8, u_y_sf, dgamma_partials, rows, k_tiles, has_u_edges, has_u_base, D4);
}

extern "C" __global__ __launch_bounds__(256, 2) void rev_ln_b2_generic_dual_q2_mxfp8(
    const float4* __restrict__ edges4,
    const float4* __restrict__ u_edges4,
    const float4* __restrict__ u_base_opt,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ u_res4,
    uint2* __restrict__ d_packed_b1_f16,
    uint8_t* __restrict__ d_packed_b1_scale,
    float4* __restrict__ u_y_f32,
    uint8_t* __restrict__ u_y_fp8,
    uint8_t* __restrict__ u_y_sf,
    float4* __restrict__ dgamma_partials,
    int rows, int k_tiles, int has_u_edges, int has_u_base, int D4) {
  rev_ln_b2_generic_mxfp8_impl<false>(
      edges4, u_edges4, u_base_opt, cutoff, reverse, valid, grad_y, gamma, mean, rstd,
      u_res4, d_packed_b1_f16, d_packed_b1_scale, u_y_f32, nullptr, nullptr,
      u_y_fp8, u_y_sf, dgamma_partials, rows, k_tiles, has_u_edges, has_u_base, D4);
}

// Generic Pair-Fused Involution Reverse-Edge LayerNorm BwdAccum (arbitrary D_e % 16 == 0)
extern "C" __global__ __launch_bounds__(64, 8) void rev_ln_bwd_accum_pair_generic_q2(
    const float4* __restrict__ edges4,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const float4* __restrict__ dy,
    const float4* __restrict__ dy_res_opt,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const uint2* __restrict__ prior_f16,
    const uint8_t* __restrict__ prior_scale,
    float4* __restrict__ d_edges4,
    float4* __restrict__ dgamma_partials,
    float4* __restrict__ dbeta_partials,
    const int* __restrict__ non_inv_flag,
    int rows,
    int has_prior,
    int has_dy_res,
    int D4) {
  __shared__ float s_red[2][4]; // [wid][sw_r, scw_r, sw_o, scw_o]
  const int tx = threadIdx.x;   // 0..63
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int W4 = D4 * 2;
  const float invW = 1.0f / static_cast<float>(W4 * 4);
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * W4;
  const bool is_inv = (non_inv_flag == nullptr) || (*non_inv_flag == 0);

  for (int c4 = tx; c4 < W4; c4 += 64) {
    dgamma_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
    dbeta_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  const int64_t stride = static_cast<int64_t>(gridDim.x);
  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < static_cast<int64_t>(rows); row += stride) {
    const bool is_valid_raw = valid[row];
    const int64_t opp_raw = is_valid_raw ? reverse[row] : row;
    const bool is_valid = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
    const int64_t opp = is_valid ? opp_raw : row;
    const bool mutual = is_inv && is_valid && (opp != row) && valid[opp] && (reverse[opp] == row);
    if (mutual && opp < row) continue;

    const bool paired = mutual && (opp > row);
    const bool active_r = (cutoff[row] > 0.0f);
    const bool active_o = is_valid && (cutoff[opp] > 0.0f);
    const float mu_r = mean[row];
    const float inv_r = rstd[row];
    const float mu_o = paired ? mean[opp] : 0.0f;
    const float inv_o = paired ? rstd[opp] : 0.0f;
    const int64_t base_r = row * W4;
    const int64_t base_o = opp * W4;

    float sw_r = 0.f, scw_r = 0.f, sw_o = 0.f, scw_o = 0.f;
    for (int c4 = tx; c4 < D4; c4 += 64) {
      const float4 x_r = active_r ? edges4[row * D4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 x_o = active_o ? ((opp == row) ? x_r : edges4[opp * D4 + c4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 g0 = gamma[c4];
      const float4 g1 = gamma[D4 + c4];

      float4 dw0 = dgamma_partials[pbase + c4];
      float4 dw1 = dgamma_partials[pbase + D4 + c4];
      float4 db0 = dbeta_partials[pbase + c4];
      float4 db1 = dbeta_partials[pbase + D4 + c4];
      {
        const float4 c0 = f4_sub_s(x_r, mu_r);
        const float4 c1 = f4_sub_s(x_o, mu_r);
        const float4 dy0 = dy[base_r + c4];
        const float4 dy1 = dy[base_r + D4 + c4];
        db0 = f4_add(db0, dy0);
        db1 = f4_add(db1, dy1);
        dw0.x = fmaf(dy0.x, c0.x * inv_r, dw0.x); dw0.y = fmaf(dy0.y, c0.y * inv_r, dw0.y);
        dw0.z = fmaf(dy0.z, c0.z * inv_r, dw0.z); dw0.w = fmaf(dy0.w, c0.w * inv_r, dw0.w);
        dw1.x = fmaf(dy1.x, c1.x * inv_r, dw1.x); dw1.y = fmaf(dy1.y, c1.y * inv_r, dw1.y);
        dw1.z = fmaf(dy1.z, c1.z * inv_r, dw1.z); dw1.w = fmaf(dy1.w, c1.w * inv_r, dw1.w);
        const float4 w0 = f4_mul(dy0, g0);
        const float4 w1 = f4_mul(dy1, g1);
        sw_r += f4_sum(w0) + f4_sum(w1);
        scw_r += f4_dot(c0, w0) + f4_dot(c1, w1);
      }
      if (paired) {
        const float4 c0 = f4_sub_s(x_o, mu_o);
        const float4 c1 = f4_sub_s(x_r, mu_o);
        const float4 dy0 = dy[base_o + c4];
        const float4 dy1 = dy[base_o + D4 + c4];
        db0 = f4_add(db0, dy0);
        db1 = f4_add(db1, dy1);
        dw0.x = fmaf(dy0.x, c0.x * inv_o, dw0.x); dw0.y = fmaf(dy0.y, c0.y * inv_o, dw0.y);
        dw0.z = fmaf(dy0.z, c0.z * inv_o, dw0.z); dw0.w = fmaf(dy0.w, c0.w * inv_o, dw0.w);
        dw1.x = fmaf(dy1.x, c1.x * inv_o, dw1.x); dw1.y = fmaf(dy1.y, c1.y * inv_o, dw1.y);
        dw1.z = fmaf(dy1.z, c1.z * inv_o, dw1.z); dw1.w = fmaf(dy1.w, c1.w * inv_o, dw1.w);
        const float4 w0 = f4_mul(dy0, g0);
        const float4 w1 = f4_mul(dy1, g1);
        sw_o += f4_sum(w0) + f4_sum(w1);
        scw_o += f4_dot(c0, w0) + f4_dot(c1, w1);
      }
      dgamma_partials[pbase + c4] = dw0;
      dgamma_partials[pbase + D4 + c4] = dw1;
      dbeta_partials[pbase + c4] = db0;
      dbeta_partials[pbase + D4 + c4] = db1;
    }

    sw_r = warp_allreduce_sum(sw_r);
    scw_r = warp_allreduce_sum(scw_r);
    sw_o = warp_allreduce_sum(sw_o);
    scw_o = warp_allreduce_sum(scw_o);
    if (lane == 0) {
      s_red[wid][0] = sw_r;
      s_red[wid][1] = scw_r;
      s_red[wid][2] = sw_o;
      s_red[wid][3] = scw_o;
    }
    __syncthreads();

    const float row_sw_r = (s_red[0][0] + s_red[1][0]) * invW;
    const float row_scw_r = (s_red[0][1] + s_red[1][1]) * (invW * inv_r * inv_r);
    const float row_sw_o = (s_red[0][2] + s_red[1][2]) * invW;
    const float row_scw_o = (s_red[0][3] + s_red[1][3]) * (invW * inv_o * inv_o);

    for (int c4 = tx; c4 < D4; c4 += 64) {
      const float4 x_r = active_r ? edges4[row * D4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 x_o = active_o ? ((opp == row) ? x_r : edges4[opp * D4 + c4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 g0 = gamma[c4];
      const float4 g1 = gamma[D4 + c4];

      const float4 c0_r = f4_sub_s(x_r, mu_r);
      const float4 c1_r = f4_sub_s(x_o, mu_r);
      const float4 w0_r = f4_mul(dy[base_r + c4], g0);
      const float4 w1_r = f4_mul(dy[base_r + D4 + c4], g1);
      float4 out0_r = make_float4(
          inv_r * ((w0_r.x - row_sw_r) - c0_r.x * row_scw_r),
          inv_r * ((w0_r.y - row_sw_r) - c0_r.y * row_scw_r),
          inv_r * ((w0_r.z - row_sw_r) - c0_r.z * row_scw_r),
          inv_r * ((w0_r.w - row_sw_r) - c0_r.w * row_scw_r));
      float4 out1_r = make_float4(
          inv_r * ((w1_r.x - row_sw_r) - c1_r.x * row_scw_r),
          inv_r * ((w1_r.y - row_sw_r) - c1_r.y * row_scw_r),
          inv_r * ((w1_r.z - row_sw_r) - c1_r.z * row_scw_r),
          inv_r * ((w1_r.w - row_sw_r) - c1_r.w * row_scw_r));
      if (has_prior) {
        out0_r = f4_add(out0_r, load_sfp16_generic_f4(prior_f16, prior_scale, row, c4, W4));
        out1_r = f4_add(out1_r, load_sfp16_generic_f4(prior_f16, prior_scale, row, D4 + c4, W4));
      }
      if (has_dy_res) out0_r = f4_add(out0_r, dy_res_opt[row * D4 + c4]);

      if (!is_inv) {
        if (active_r) f4_atomic_add(&d_edges4[row * D4 + c4], out0_r);
        if (active_o) f4_atomic_add(&d_edges4[opp * D4 + c4], out1_r);
      } else if (!paired) {
        float4 eg = make_float4(0.f, 0.f, 0.f, 0.f);
        if (active_r) eg = (is_valid && opp == row) ? f4_add(out0_r, out1_r) : out0_r;
        d_edges4[row * D4 + c4] = eg;
      } else {
        const float4 c0_o = f4_sub_s(x_o, mu_o);
        const float4 c1_o = f4_sub_s(x_r, mu_o);
        const float4 w0_o = f4_mul(dy[base_o + c4], g0);
        const float4 w1_o = f4_mul(dy[base_o + D4 + c4], g1);
        float4 out0_o = make_float4(
            inv_o * ((w0_o.x - row_sw_o) - c0_o.x * row_scw_o),
            inv_o * ((w0_o.y - row_sw_o) - c0_o.y * row_scw_o),
            inv_o * ((w0_o.z - row_sw_o) - c0_o.z * row_scw_o),
            inv_o * ((w0_o.w - row_sw_o) - c0_o.w * row_scw_o));
        float4 out1_o = make_float4(
            inv_o * ((w1_o.x - row_sw_o) - c1_o.x * row_scw_o),
            inv_o * ((w1_o.y - row_sw_o) - c1_o.y * row_scw_o),
            inv_o * ((w1_o.z - row_sw_o) - c1_o.z * row_scw_o),
            inv_o * ((w1_o.w - row_sw_o) - c1_o.w * row_scw_o));
        if (has_prior) {
          out0_o = f4_add(out0_o, load_sfp16_generic_f4(prior_f16, prior_scale, opp, c4, W4));
          out1_o = f4_add(out1_o, load_sfp16_generic_f4(prior_f16, prior_scale, opp, D4 + c4, W4));
        }
        if (has_dy_res) out0_o = f4_add(out0_o, dy_res_opt[opp * D4 + c4]);
        d_edges4[row * D4 + c4] = active_r ? f4_add(out0_r, out1_o) : make_float4(0.f, 0.f, 0.f, 0.f);
        d_edges4[opp * D4 + c4] = active_o ? f4_add(out0_o, out1_r) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(256) void rev_transpose_sfp16_generic(
    const uint2* __restrict__ packed_f16,
    const uint8_t* __restrict__ packed_scale,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    float4* __restrict__ d_edges4,
    const int* __restrict__ non_inv_flag,
    int rows,
    int D4) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.x * 4 + ty;
  if (row >= rows) return;
  const int W4 = D4 * 2;
  const bool is_inv = (non_inv_flag == nullptr) || (*non_inv_flag == 0);
  const bool active = (cutoff[row] > 0.0f);
  const bool is_valid_raw = valid[row];
  const int64_t opp_raw = is_valid_raw ? reverse[row] : 0;
  const bool opp_ok = is_valid_raw && (opp_raw >= 0 && opp_raw < static_cast<int64_t>(rows));
  if (is_inv) {
    for (int c4 = tx; c4 < D4; c4 += 64) {
      float4 out = make_float4(0.f, 0.f, 0.f, 0.f);
      if (active) {
        out = load_sfp16_generic_f4(packed_f16, packed_scale, static_cast<int64_t>(row), c4, W4);
        if (opp_ok) {
          out = f4_add(out, load_sfp16_generic_f4(packed_f16, packed_scale, opp_raw, D4 + c4, W4));
        }
      }
      d_edges4[static_cast<int64_t>(row) * D4 + c4] = out;
    }
  } else {
    const bool opp_active = opp_ok && (cutoff[opp_raw] > 0.0f);
    for (int c4 = tx; c4 < D4; c4 += 64) {
      if (active) {
        const float4 p0 = load_sfp16_generic_f4(packed_f16, packed_scale, static_cast<int64_t>(row), c4, W4);
        f4_atomic_add(&d_edges4[static_cast<int64_t>(row) * D4 + c4], p0);
      }
      if (opp_active) {
        const float4 p1 = load_sfp16_generic_f4(packed_f16, packed_scale, static_cast<int64_t>(row), D4 + c4, W4);
        f4_atomic_add(&d_edges4[opp_raw * D4 + c4], p1);
      }
    }
  }
}

// Generic Packed-Path LayerNorm Fwd / B1 / B2 / BwdAccum (arbitrary W % 32 == 0)
extern "C" __global__ __launch_bounds__(256) void ln_fwd_generic_f32_and_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    float4* __restrict__ y_f32,
    uint2* __restrict__ y_bf16,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int W4) {
  __shared__ float s_sum[4][2];
  __shared__ float s_var[4][2];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int lane = tx & 31, wid = tx >> 5;
  const int row = blockIdx.x * 4 + ty;
  const bool ok = (row < rows);
  const float invW = 1.0f / static_cast<float>(W4 * 4);
  const int64_t base = static_cast<int64_t>(row) * W4;

  float sum = 0.0f;
  if (ok) {
    for (int c4 = tx; c4 < W4; c4 += 64) sum += f4_sum(x[base + c4]);
  }
  sum = warp_allreduce_sum(sum);
  if (lane == 0) s_sum[ty][wid] = sum;
  __syncthreads();

  float mu = 0.0f, vp = 0.0f;
  if (ok) {
    mu = (s_sum[ty][0] + s_sum[ty][1]) * invW;
    for (int c4 = tx; c4 < W4; c4 += 64) {
      float4 c = f4_sub_s(x[base + c4], mu);
      vp += f4_dot(c, c);
    }
  }
  vp = warp_allreduce_sum(vp);
  if (lane == 0) s_var[ty][wid] = vp;
  __syncthreads();

  if (ok) {
    const float inv = rsqrtf((s_var[ty][0] + s_var[ty][1]) * invW + eps);
    if (tx == 0) { mean_out[row] = mu; rstd_out[row] = inv; }
    for (int c4 = tx; c4 < W4; c4 += 64) {
      const float4 c = f4_sub_s(x[base + c4], mu);
      const float4 g = gamma[c4], b = beta[c4];
      const float4 y = make_float4(
          fmaf(c.x * inv, g.x, b.x), fmaf(c.y * inv, g.y, b.y),
          fmaf(c.z * inv, g.z, b.z), fmaf(c.w * inv, g.w, b.w));
      y_f32[base + c4] = y;
      stcs_u2(&y_bf16[base + c4], pack_f4_to_bf16_u2(y));
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void ln_b1_generic_f32(
    const float4* __restrict__ x,
    const float4* __restrict__ dy,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    int rows,
    int W4) {
  __shared__ float s_sw[4][2], s_scw[4][2];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int lane = tx & 31, wid = tx >> 5;
  const int row = blockIdx.x * 4 + ty;
  const bool ok = (row < rows);
  const float invW = 1.0f / static_cast<float>(W4 * 4);
  const int64_t base = static_cast<int64_t>(row) * W4;

  float mu = 0.f, inv = 0.f, sw = 0.f, scw = 0.f;
  if (ok) {
    mu = mean[row]; inv = rstd[row];
    for (int c4 = tx; c4 < W4; c4 += 64) {
      const float4 c = f4_sub_s(x[base + c4], mu);
      const float4 w = f4_mul(dy[base + c4], gamma[c4]);
      sw += f4_sum(w);
      scw += f4_dot(c, w);
    }
  }
  sw = warp_allreduce_sum(sw);
  scw = warp_allreduce_sum(scw);
  if (lane == 0) { s_sw[ty][wid] = sw; s_scw[ty][wid] = scw; }
  __syncthreads();

  if (ok) {
    const float r_sw = (s_sw[ty][0] + s_sw[ty][1]) * invW;
    const float r_scw = (s_scw[ty][0] + s_scw[ty][1]) * (invW * inv * inv);
    for (int c4 = tx; c4 < W4; c4 += 64) {
      const float4 c = f4_sub_s(x[base + c4], mu);
      const float4 w = f4_mul(dy[base + c4], gamma[c4]);
      dx_out[base + c4] = make_float4(
          inv * ((w.x - r_sw) - c.x * r_scw), inv * ((w.y - r_sw) - c.y * r_scw),
          inv * ((w.z - r_sw) - c.z * r_scw), inv * ((w.w - r_sw) - c.w * r_scw));
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void ln_b2_generic_f32_dual(
    const float4* __restrict__ x,
    const float4* __restrict__ grad_y,
    const float4* __restrict__ gamma,
    const float4* __restrict__ u_in,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    float4* __restrict__ u_y_f32,
    uint2* __restrict__ u_y_bf16,
    float4* __restrict__ dgamma_partials,
    int rows,
    int W4) {
  __shared__ float s_red[4][2][5];
  __shared__ float4 s_dw[4][64];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int lane = tx & 31, wid = tx >> 5;
  const float Wf = static_cast<float>(W4 * 4);
  const float invW = 1.0f / Wf;
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * W4;

  for (int c4 = ty * 64 + tx; c4 < W4; c4 += 256) dgamma_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  __syncthreads();

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    const bool ok = (row < rows);
    float mu = 0.f, inv = 0.f;
    float sw = 0.f, scw = 0.f, su = 0.f, scu = 0.f, suw = 0.f;
    const int64_t base = static_cast<int64_t>(row) * W4;
    if (ok) {
      mu = mean[row]; inv = rstd[row];
      for (int c4 = tx; c4 < W4; c4 += 64) {
        const float4 c = f4_sub_s(x[base + c4], mu);
        const float4 dy = ldcs_f4(&grad_y[base + c4]);
        const float4 u = u_in[base + c4];
        const float4 w = f4_mul(dy, gamma[c4]);
        sw += f4_sum(w); scw += f4_dot(c, w);
        su += f4_sum(u); scu += f4_dot(c, u); suw += f4_dot(u, w);
      }
    }
    sw = warp_allreduce_sum(sw); scw = warp_allreduce_sum(scw);
    su = warp_allreduce_sum(su); scu = warp_allreduce_sum(scu); suw = warp_allreduce_sum(suw);
    if (lane == 0) {
      s_red[ty][wid][0] = sw; s_red[ty][wid][1] = scw;
      s_red[ty][wid][2] = su; s_red[ty][wid][3] = scu; s_red[ty][wid][4] = suw;
    }
    __syncthreads();

    float k_x = 0.f, k_w = 0.f, k_u = 0.f, mean_w = 0.f, mean_u = 0.f, r_invW = 0.f, r2_scu = 0.f, r_su = 0.f;
    if (ok) {
      const float r_sw = s_red[ty][0][0] + s_red[ty][1][0];
      const float r_scw = s_red[ty][0][1] + s_red[ty][1][1];
      r_su = s_red[ty][0][2] + s_red[ty][1][2];
      const float r_scu = s_red[ty][0][3] + s_red[ty][1][3];
      const float r_suw = s_red[ty][0][4] + s_red[ty][1][4];
      const float r2 = inv * inv;
      const float r3_invW = (r2 * inv) * invW;
      const float corr = (r_su * r_sw * invW - r_suw) + (3.0f * invW) * r2 * r_scw * r_scu;
      k_x = r3_invW * corr; k_w = r3_invW * r_scu; k_u = r3_invW * r_scw;
      mean_w = r_sw * invW; mean_u = r_su * invW;
      r_invW = inv * invW; r2_scu = r2 * r_scu;
    }

    for (int c4_tile = 0; c4_tile < W4; c4_tile += 64) {
      const int c4 = c4_tile + tx;
      float4 dw_acc = make_float4(0.f, 0.f, 0.f, 0.f);
      if (ok && c4 < W4) {
        const float4 c = f4_sub_s(x[base + c4], mu);
        const float4 dy = ldcs_f4(&grad_y[base + c4]);
        const float4 u = u_in[base + c4];
        const float4 g = gamma[c4];
        const float4 w = f4_mul(dy, g);
        stcs_f4(&dx_out[base + c4], make_float4(
            fmaf(c.x, k_x, fmaf(k_w, mean_w - w.x, k_u * (mean_u - u.x))),
            fmaf(c.y, k_x, fmaf(k_w, mean_w - w.y, k_u * (mean_u - u.y))),
            fmaf(c.z, k_x, fmaf(k_w, mean_w - w.z, k_u * (mean_u - u.z))),
            fmaf(c.w, k_x, fmaf(k_w, mean_w - w.w, k_u * (mean_u - u.w)))));
        const float r2_scu_invW = r2_scu * invW;
        const float4 p = make_float4(
            inv * ((u.x - mean_u) - c.x * r2_scu_invW),
            inv * ((u.y - mean_u) - c.y * r2_scu_invW),
            inv * ((u.z - mean_u) - c.z * r2_scu_invW),
            inv * ((u.w - mean_u) - c.w * r2_scu_invW));
        const float4 uy = f4_mul(g, p);
        u_y_f32[base + c4] = uy;
        stcs_u2(&u_y_bf16[base + c4], pack_f4_to_bf16_u2(uy));
        dw_acc = make_float4(dy.x * p.x, dy.y * p.y, dy.z * p.z, dy.w * p.w);
      }
      s_dw[ty][tx] = dw_acc;
      __syncthreads();
      if (ty == 0 && c4 < W4) {
        dgamma_partials[pbase + c4] = f4_add(
            dgamma_partials[pbase + c4],
            f4_add(f4_add(s_dw[0][tx], s_dw[1][tx]), f4_add(s_dw[2][tx], s_dw[3][tx])));
      }
      __syncthreads();
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void ln_bwd_accum_affine_generic_f32(
    const float4* __restrict__ x,
    const float4* __restrict__ dy,
    const float4* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float4* __restrict__ prior_dx_b1,
    float4* __restrict__ dx_total_out,
    float4* __restrict__ dgamma_partials,
    float4* __restrict__ dbeta_partials,
    int rows,
    int has_prior,
    int W4) {
  __shared__ float s_sw[4][2], s_scw[4][2];
  __shared__ float4 s_acc[4][64];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int lane = tx & 31, wid = tx >> 5;
  const float invW = 1.0f / static_cast<float>(W4 * 4);
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * W4;

  for (int c4 = ty * 64 + tx; c4 < W4; c4 += 256) {
    dgamma_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
    dbeta_partials[pbase + c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  const int stride = gridDim.x * 4;
  for (int base_r = blockIdx.x * 4; base_r < rows; base_r += stride) {
    const int row = base_r + ty;
    const bool ok = (row < rows);
    const int64_t base = static_cast<int64_t>(row) * W4;
    float mu = 0.f, inv = 0.f, sw = 0.f, scw = 0.f;
    if (ok) {
      mu = mean[row]; inv = rstd[row];
      for (int c4 = tx; c4 < W4; c4 += 64) {
        const float4 c = f4_sub_s(x[base + c4], mu);
        const float4 w = f4_mul(dy[base + c4], gamma[c4]);
        sw += f4_sum(w); scw += f4_dot(c, w);
      }
    }
    sw = warp_allreduce_sum(sw); scw = warp_allreduce_sum(scw);
    if (lane == 0) { s_sw[ty][wid] = sw; s_scw[ty][wid] = scw; }
    __syncthreads();

    const float r_sw = ok ? ((s_sw[ty][0] + s_sw[ty][1]) * invW) : 0.f;
    const float r_scw = ok ? ((s_scw[ty][0] + s_scw[ty][1]) * (invW * inv * inv)) : 0.f;

    for (int c4_tile = 0; c4_tile < W4; c4_tile += 64) {
      const int c4 = c4_tile + tx;
      float4 dw_acc = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 db_acc = make_float4(0.f, 0.f, 0.f, 0.f);
      if (ok && c4 < W4) {
        const float4 c = f4_sub_s(x[base + c4], mu);
        const float4 d = dy[base + c4];
        const float4 w = f4_mul(d, gamma[c4]);
        float4 out = make_float4(
            inv * ((w.x - r_sw) - c.x * r_scw), inv * ((w.y - r_sw) - c.y * r_scw),
            inv * ((w.z - r_sw) - c.z * r_scw), inv * ((w.w - r_sw) - c.w * r_scw));
        if (has_prior) out = f4_add(out, ldcs_f4(&prior_dx_b1[base + c4]));
        dx_total_out[base + c4] = out;
        dw_acc = make_float4(d.x * c.x * inv, d.y * c.y * inv, d.z * c.z * inv, d.w * c.w * inv);
        db_acc = d;
      }
      s_acc[ty][tx] = dw_acc;
      __syncthreads();
      if (ty == 0 && c4 < W4) {
        dgamma_partials[pbase + c4] = f4_add(
            dgamma_partials[pbase + c4],
            f4_add(f4_add(s_acc[0][tx], s_acc[1][tx]), f4_add(s_acc[2][tx], s_acc[3][tx])));
      }
      __syncthreads();
      s_acc[ty][tx] = db_acc;
      __syncthreads();
      if (ty == 0 && c4 < W4) {
        dbeta_partials[pbase + c4] = f4_add(
            dbeta_partials[pbase + c4],
            f4_add(f4_add(s_acc[0][tx], s_acc[1][tx]), f4_add(s_acc[2][tx], s_acc[3][tx])));
      }
      __syncthreads();
    }
  }
}

// Generic Elementwise SiLU / Bias-Residual / Colsum helpers (arbitrary width % 16 == 0)
extern "C" __global__ __launch_bounds__(256) void rev_add_bias_residual_generic_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    const float4* __restrict__ res,
    int rows,
    int D4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total = static_cast<int64_t>(rows) * D4;
  if (idx >= total) return;
  const int c4 = static_cast<int>(idx % D4);
  const float4 v = f4_add(f4_add(y[idx], bias[c4]), res[idx]);
  y[idx] = v;
}

extern "C" __global__ __launch_bounds__(256) void rev_silu_b1_generic_save_dp_dy_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    int64_t total_f4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_f4) return;
  const float4 p = ldcs_f4(&p_f32[idx]);
  const float4 dh = dh_f32[idx];
  const float sx = sigmoid_f32(p.x), sy = sigmoid_f32(p.y);
  const float sz = sigmoid_f32(p.z), sw = sigmoid_f32(p.w);
  const float4 dp = make_float4(
      dh.x * sx * (1.0f + p.x * (1.0f - sx)),
      dh.y * sy * (1.0f + p.y * (1.0f - sy)),
      dh.z * sz * (1.0f + p.z * (1.0f - sz)),
      dh.w * sw * (1.0f + p.w * (1.0f - sw)));
  dp_f32[idx] = dp;
  stcs_u2(&dp_bf16[idx], pack_f4_to_bf16_u2(dp));
}

extern "C" __global__ __launch_bounds__(256) void rev_silu_b2_generic_dual(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ up_f32,
    float4* __restrict__ uh_f32,
    uint2* __restrict__ uh_bf16,
    float4* __restrict__ dp_b1_f32,
    int64_t total_f4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_f4) return;
  const float4 p = ldcs_f4(&p_f32[idx]);
  const float4 dh = ldcs_f4(&dh_f32[idx]);
  const float4 up = up_f32[idx];
  const float sx = sigmoid_f32(p.x), cx = 1.0f - sx;
  const float sy = sigmoid_f32(p.y), cy = 1.0f - sy;
  const float sz = sigmoid_f32(p.z), cz = 1.0f - sz;
  const float sw = sigmoid_f32(p.w), cw = 1.0f - sw;
  const float4 uh = make_float4(
      up.x * sx * (1.0f + p.x * cx), up.y * sy * (1.0f + p.y * cy),
      up.z * sz * (1.0f + p.z * cz), up.w * sw * (1.0f + p.w * cw));
  const float4 dp = make_float4(
      up.x * dh.x * sx * cx * (2.0f + p.x * (1.0f - 2.0f * sx)),
      up.y * dh.y * sy * cy * (2.0f + p.y * (1.0f - 2.0f * sy)),
      up.z * dh.z * sz * cz * (2.0f + p.z * (1.0f - 2.0f * sz)),
      up.w * dh.w * sw * cw * (2.0f + p.w * (1.0f - 2.0f * sw)));
  uh_f32[idx] = uh;
  stcs_u2(&uh_bf16[idx], pack_f4_to_bf16_u2(uh));
  stcs_f4(&dp_b1_f32[idx], dp);
}

extern "C" __global__ __launch_bounds__(64) void rev_silu_bwd_accum_generic_db1(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_opt,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    float4* __restrict__ db_partials,
    int rows,
    int has_prior,
    int W4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  if (c4 >= W4) return;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int row = r_start; row < r_end; ++row) {
    const int64_t idx = static_cast<int64_t>(row) * W4 + c4;
    const float4 p = ldcs_f4(&p_f32[idx]);
    const float4 dh = dh_f32[idx];
    const float sx = sigmoid_f32(p.x), sy = sigmoid_f32(p.y);
    const float sz = sigmoid_f32(p.z), sw = sigmoid_f32(p.w);
    float4 dp = make_float4(
        dh.x * sx * (1.0f + p.x * (1.0f - sx)),
        dh.y * sy * (1.0f + p.y * (1.0f - sy)),
        dh.z * sz * (1.0f + p.z * (1.0f - sz)),
        dh.w * sw * (1.0f + p.w * (1.0f - sw)));
    if (has_prior) dp = f4_add(dp, ldcs_f4(&prior_opt[idx]));
    dp_f32[idx] = dp;
    stcs_u2(&dp_bf16[idx], pack_f4_to_bf16_u2(dp));
    acc = f4_add(acc, dp);
  }
  db_partials[static_cast<int64_t>(blockIdx.x) * W4 + c4] = acc;
}

extern "C" __global__ __launch_bounds__(64) void rev_cast_colsum_generic(
    const float4* __restrict__ src,
    uint2* __restrict__ dst_bf16,
    float4* __restrict__ partials,
    int rows,
    int D4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  if (c4 >= D4) return;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int row = r_start; row < r_end; ++row) {
    const int64_t idx = static_cast<int64_t>(row) * D4 + c4;
    const float4 v = src[idx];
    stcs_u2(&dst_bf16[idx], pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }
  partials[static_cast<int64_t>(blockIdx.x) * D4 + c4] = acc;
}
