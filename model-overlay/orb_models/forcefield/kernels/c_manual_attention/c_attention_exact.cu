#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

constexpr float kDivisor = 5.656854248046875f;  // float(sqrt(32.0))

__device__ __forceinline__ float warp_reduce_max(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    float other = __shfl_xor_sync(0xffffffffu, val, mask);
    val = (val > other) ? val : other;
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    val = __fadd_rn(val, __shfl_xor_sync(0xffffffffu, val, mask));
  }
  return val;
}

__device__ __forceinline__ float dot4_fma(const float4& a, const float4& b, float acc) {
  acc = __fmaf_rn(a.x, b.x, acc);
  acc = __fmaf_rn(a.y, b.y, acc);
  acc = __fmaf_rn(a.z, b.z, acc);
  acc = __fmaf_rn(a.w, b.w, acc);
  return acc;
}

// =============================================================================
// 1. Forward V4 Kernel (2D grid: q_blocks x (B*8), ~10 KB static smem -> 75% occ)
//    LDS.128 vectorized dot products + sWarpM L1 broadcast (ZERO __shfl_sync in matmul)
// =============================================================================
template <int kTiles>
__global__ void __launch_bounds__(128, 8) c_attn_forward_v4_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ key_bias,
    float* __restrict__ out,
    float* __restrict__ P,
    int W) {
  constexpr int kMaxW = kTiles * 32;
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpP[16][36];
  __shared__ float sBias[kMaxW];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int b = bh >> 3;
  const int h = bh & 7;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(bh) * W * W;

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = w4 + r;
    const int q_idx = q_block * 16 + row;
    sQ[row][lane] = (q_idx < W)
        ? qkv[((static_cast<int64_t>(b) * W + q_idx) * 3) * 256 + h * 32 + lane]
        : 0.0f;
  }
  for (int j = tid; j < W; j += 128) {
    sBias[j] = key_bias[static_cast<int64_t>(b) * W + j];
  }
  __syncthreads();

  float logits[4][kTiles];
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int k_idx = tile_base + rr;
        sTile[rr][lane] = (k_idx < W)
            ? qkv[((static_cast<int64_t>(b) * W + k_idx) * 3) * 256 + 256 + h * 32 + lane]
            : 0.0f;
      }
      __syncthreads();

      const int j = tile_base + lane;
      const bool j_ok = (j < W);
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        s0 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), kj4, s0);
        s1 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), kj4, s1);
        s2 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), kj4, s2);
        s3 = dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), kj4, s3);
      }
      const float bj = j_ok ? sBias[j] : 0.0f;
      logits[0][tile] = j_ok ? __fadd_rn(__fdiv_rn(s0, kDivisor), bj) : -INFINITY;
      logits[1][tile] = j_ok ? __fadd_rn(__fdiv_rn(s1, kDivisor), bj) : -INFINITY;
      logits[2][tile] = j_ok ? __fadd_rn(__fdiv_rn(s2, kDivisor), bj) : -INFINITY;
      logits[3][tile] = j_ok ? __fadd_rn(__fdiv_rn(s3, kDivisor), bj) : -INFINITY;
      __syncthreads();
    } else {
      logits[0][tile] = logits[1][tile] = logits[2][tile] = logits[3][tile] = -INFINITY;
    }
  }

  float P_reg[4][kTiles];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      P_reg[r][tile] = 0.0f;
    }
    const int q_idx = i_base + r;
    if (q_idx < W) {
      float lmax = -INFINITY;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        if (logits[r][tile] > lmax) lmax = logits[r][tile];
      }
      const float rmax = warp_reduce_max(lmax);

      float exps[kTiles];
      float lsum = 0.0f;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        const float e = (j < W) ? expf(__fsub_rn(logits[r][tile], rmax)) : 0.0f;
        exps[tile] = e;
        lsum = __fadd_rn(lsum, e);
      }
      const float rsum = warp_reduce_sum(lsum);

      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * W;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        if (j < W) {
          const float pv = __fdiv_rn(exps[tile], rsum);
          P_reg[r][tile] = pv;
          P[row_off + j] = pv;
        }
      }
    }
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int v_idx = tile_base + rr;
        sTile[rr][lane] = (v_idx < W)
            ? qkv[((static_cast<int64_t>(b) * W + v_idx) * 3) * 256 + 512 + h * 32 + lane]
            : 0.0f;
      }
      sWarpP[w4 + 0][lane] = P_reg[0][tile];
      sWarpP[w4 + 1][lane] = P_reg[1][tile];
      sWarpP[w4 + 2][lane] = P_reg[2][tile];
      sWarpP[w4 + 3][lane] = P_reg[3][tile];
      __syncthreads();

      #pragma unroll
      for (int c = 0; c < 32; c += 4) {
        const float4 p0 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 0][c]);
        const float4 p1 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 1][c]);
        const float4 p2 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 2][c]);
        const float4 p3 = *reinterpret_cast<const float4*>(&sWarpP[w4 + 3][c]);
        const float4 v4 = make_float4(
            sTile[c + 0][lane], sTile[c + 1][lane], sTile[c + 2][lane], sTile[c + 3][lane]);
        o0 = dot4_fma(p0, v4, o0);
        o1 = dot4_fma(p1, v4, o1);
        o2 = dot4_fma(p2, v4, o2);
        o3 = dot4_fma(p3, v4, o3);
      }
      __syncthreads();
    }
  }

  if (i_base + 0 < W) out[((static_cast<int64_t>(b) * W + i_base + 0) * 8 + h) * 32 + lane] = o0;
  if (i_base + 1 < W) out[((static_cast<int64_t>(b) * W + i_base + 1) * 8 + h) * 32 + lane] = o1;
  if (i_base + 2 < W) out[((static_cast<int64_t>(b) * W + i_base + 2) * 8 + h) * 32 + lane] = o2;
  if (i_base + 3 < W) out[((static_cast<int64_t>(b) * W + i_base + 3) * 8 + h) * 32 + lane] = o3;
}

// =============================================================================
// 2. B1 Pass 1 V4 (2D grid: q_blocks x (B*8), ~12 KB static smem -> 62% occ)
// =============================================================================
template <int kTiles, bool kSaveDP>
__global__ void __launch_bounds__(128, 7) c_attn_b1_pass1_v4_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    float* __restrict__ dqkv,
    float* __restrict__ d_part_bias,
    float* __restrict__ dS_buf,
    float* __restrict__ dP_out,
    int W,
    int q_blocks) {
  constexpr int kMaxW = kTiles * 32;
  constexpr int kPstride = kMaxW + 1;
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile[32][36];
  alignas(16) __shared__ float sWarpDS[16][36];
  __shared__ float sBiasAcc[4][kPstride];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int b = bh >> 3;
  const int h = bh & 7;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(bh) * W * W;

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = w4 + r;
    const int q_idx = q_block * 16 + row;
    sG[row][lane] = (q_idx < W)
        ? grad_out[((static_cast<int64_t>(b) * W + q_idx) * 8 + h) * 32 + lane]
        : 0.0f;
  }
  for (int idx = tid; idx < 4 * kPstride; idx += 128) {
    (&sBiasAcc[0][0])[idx] = 0.0f;
  }
  __syncthreads();

  float dp[4][kTiles];
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int v_idx = tile_base + rr;
        sTile[rr][lane] = (v_idx < W)
            ? qkv[((static_cast<int64_t>(b) * W + v_idx) * 3) * 256 + 512 + h * 32 + lane]
            : 0.0f;
      }
      __syncthreads();

      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 vj4 = *reinterpret_cast<const float4*>(&sTile[lane][d]);
        p0 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), vj4, p0);
        p1 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), vj4, p1);
        p2 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), vj4, p2);
        p3 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), vj4, p3);
      }
      dp[0][tile] = p0;
      dp[1][tile] = p1;
      dp[2][tile] = p2;
      dp[3][tile] = p3;
      __syncthreads();
    } else {
      dp[0][tile] = dp[1][tile] = dp[2][tile] = dp[3][tile] = 0.0f;
    }
  }

  float dS_reg[4][kTiles];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      dS_reg[r][tile] = 0.0f;
    }
    const int q_idx = i_base + r;
    if (q_idx < W) {
      float probs[kTiles];
      float lsum = 0.0f;
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * W;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        const float pv = (j < W) ? P[row_off + j] : 0.0f;
        probs[tile] = pv;
        if (j < W) {
          lsum = __fmaf_rn(pv, dp[r][tile], lsum);
        }
      }
      const float rdot = warp_reduce_sum(lsum);

      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        if (j < W) {
          const float dl = __fmul_rn(probs[tile], __fsub_rn(dp[r][tile], rdot));
          const float ds = __fdiv_rn(dl, kDivisor);
          dS_reg[r][tile] = ds;
          sBiasAcc[warp][j] = __fadd_rn(sBiasAcc[warp][j], dl);
          dS_buf[row_off + j] = ds;
          if constexpr (kSaveDP) {
            dP_out[row_off + j] = dp[r][tile];
          }
        }
      }
    }
  }

  float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int k_idx = tile_base + rr;
        sTile[rr][lane] = (k_idx < W)
            ? qkv[((static_cast<int64_t>(b) * W + k_idx) * 3) * 256 + 256 + h * 32 + lane]
            : 0.0f;
      }
      sWarpDS[w4 + 0][lane] = dS_reg[0][tile];
      sWarpDS[w4 + 1][lane] = dS_reg[1][tile];
      sWarpDS[w4 + 2][lane] = dS_reg[2][tile];
      sWarpDS[w4 + 3][lane] = dS_reg[3][tile];
      __syncthreads();

      #pragma unroll
      for (int c = 0; c < 32; c += 4) {
        const float4 ds0 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 0][c]);
        const float4 ds1 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 1][c]);
        const float4 ds2 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 2][c]);
        const float4 ds3 = *reinterpret_cast<const float4*>(&sWarpDS[w4 + 3][c]);
        const float4 k4 = make_float4(
            sTile[c + 0][lane], sTile[c + 1][lane], sTile[c + 2][lane], sTile[c + 3][lane]);
        dq0 = dot4_fma(ds0, k4, dq0);
        dq1 = dot4_fma(ds1, k4, dq1);
        dq2 = dot4_fma(ds2, k4, dq2);
        dq3 = dot4_fma(ds3, k4, dq3);
      }
      __syncthreads();
    }
  }

  if (i_base + 0 < W) dqkv[((static_cast<int64_t>(b) * W + i_base + 0) * 3) * 256 + h * 32 + lane] = dq0;
  if (i_base + 1 < W) dqkv[((static_cast<int64_t>(b) * W + i_base + 1) * 3) * 256 + h * 32 + lane] = dq1;
  if (i_base + 2 < W) dqkv[((static_cast<int64_t>(b) * W + i_base + 2) * 3) * 256 + h * 32 + lane] = dq2;
  if (i_base + 3 < W) dqkv[((static_cast<int64_t>(b) * W + i_base + 3) * 3) * 256 + h * 32 + lane] = dq3;

  const int64_t part_base = (static_cast<int64_t>(bh) * q_blocks + q_block) * W;
  for (int j = tid; j < W; j += 128) {
    float s = __fadd_rn(
        __fadd_rn(sBiasAcc[0][j], sBiasAcc[1][j]),
        __fadd_rn(sBiasAcc[2][j], sBiasAcc[3][j]));
    d_part_bias[part_base + j] = s;
  }
}

// =============================================================================
// 3. B1 Pass 2 V4 (4-key x 2-dim register outer product with LDS.128 + LDS.64)
//    4.5x fewer shared memory load instructions than V2, 0 bank conflicts!
// =============================================================================
__global__ void __launch_bounds__(128, 5) c_attn_b1_pass2_v4_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ qkv,
    const float* __restrict__ P,
    const float* __restrict__ dS_buf,
    float* __restrict__ dqkv,
    int W) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sTileP[32][36];
  alignas(16) __shared__ float sTileDS[32][36];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int b = bh >> 3;
  const int h = bh & 7;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_j = tid >> 4;          // 0..7 -> 4 contiguous keys (sub_j*4 .. sub_j*4+3)
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30 -> 2 contiguous dims
  const int64_t p_head_base = static_cast<int64_t>(bh) * W * W;

  float2 dk0 = make_float2(0.f, 0.f), dk1 = make_float2(0.f, 0.f);
  float2 dk2 = make_float2(0.f, 0.f), dk3 = make_float2(0.f, 0.f);
  float2 dv0 = make_float2(0.f, 0.f), dv1 = make_float2(0.f, 0.f);
  float2 dv2 = make_float2(0.f, 0.f), dv3 = make_float2(0.f, 0.f);
  const int j_col = j_base + lane;

  for (int i_base = 0; i_base < W; i_base += 32) {
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int i_row = i_base + rr;
      if (i_row < W) {
        sQ[rr][lane] = qkv[((static_cast<int64_t>(b) * W + i_row) * 3) * 256 + h * 32 + lane];
        sG[rr][lane] = grad_out[((static_cast<int64_t>(b) * W + i_row) * 8 + h) * 32 + lane];
      } else {
        sQ[rr][lane] = 0.0f;
        sG[rr][lane] = 0.0f;
      }
      if (i_row < W && j_col < W) {
        const int64_t m_off = p_head_base + static_cast<int64_t>(i_row) * W + j_col;
        sTileP[rr][lane] = P[m_off];
        sTileDS[rr][lane] = dS_buf[m_off];
      } else {
        sTileP[rr][lane] = 0.0f;
        sTileDS[rr][lane] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int ii = 0; ii < 32; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sTileDS[ii][sub_j * 4]);
      const float4 p4  = *reinterpret_cast<const float4*>(&sTileP[ii][sub_j * 4]);

      dk0.x = __fmaf_rn(ds4.x, q2.x, dk0.x); dk0.y = __fmaf_rn(ds4.x, q2.y, dk0.y);
      dk1.x = __fmaf_rn(ds4.y, q2.x, dk1.x); dk1.y = __fmaf_rn(ds4.y, q2.y, dk1.y);
      dk2.x = __fmaf_rn(ds4.z, q2.x, dk2.x); dk2.y = __fmaf_rn(ds4.z, q2.y, dk2.y);
      dk3.x = __fmaf_rn(ds4.w, q2.x, dk3.x); dk3.y = __fmaf_rn(ds4.w, q2.y, dk3.y);

      dv0.x = __fmaf_rn(p4.x, g2.x, dv0.x);  dv0.y = __fmaf_rn(p4.x, g2.y, dv0.y);
      dv1.x = __fmaf_rn(p4.y, g2.x, dv1.x);  dv1.y = __fmaf_rn(p4.y, g2.y, dv1.y);
      dv2.x = __fmaf_rn(p4.z, g2.x, dv2.x);  dv2.y = __fmaf_rn(p4.z, g2.y, dv2.y);
      dv3.x = __fmaf_rn(p4.w, g2.x, dv3.x);  dv3.y = __fmaf_rn(p4.w, g2.y, dv3.y);
    }
    __syncthreads();
  }

  const float2 dks[4] = {dk0, dk1, dk2, dk3};
  const float2 dvs[4] = {dv0, dv1, dv2, dv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = j_base + sub_j * 4 + r;
    if (j < W) {
      const int64_t base = ((static_cast<int64_t>(b) * W + j) * 3) * 256 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&dqkv[base + 256]) = dks[r];
      *reinterpret_cast<float2*>(&dqkv[base + 512]) = dvs[r];
    }
  }
}

// =============================================================================
// 4. B2 Stage 1 V4 (LDS.128 dot products + sWarpM0/M1 L1 broadcast, 0 shuffles)
// =============================================================================
template <int kTiles>
__global__ void __launch_bounds__(128, 4) c_attn_b2_stage1_v4_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ P,
    const float* __restrict__ dP,
    const float* __restrict__ dS,
    const float* __restrict__ u_qkv,
    const float* __restrict__ u_key_bias,
    bool has_u_bias,
    float* __restrict__ grad_qkv,
    float* __restrict__ grad_grad_out,
    float* __restrict__ grad_part_bias,
    float* __restrict__ JA_buf,
    float* __restrict__ Zs_buf,
    int W,
    int q_blocks) {
  constexpr int kMaxW = kTiles * 32;
  constexpr int kPstride = kMaxW + 1;
  alignas(16) __shared__ float sQ[16][36];
  alignas(16) __shared__ float sUQ[16][36];
  alignas(16) __shared__ float sG[16][36];
  alignas(16) __shared__ float sTile0[32][36];
  alignas(16) __shared__ float sTile1[32][36];
  alignas(16) __shared__ float sWarpM0[16][36];
  alignas(16) __shared__ float sWarpM1[16][36];
  __shared__ float sBiasAcc[4][kPstride];
  __shared__ float sUB[kMaxW];

  const int q_block = blockIdx.x;
  const int bh = blockIdx.y;
  const int b = bh >> 3;
  const int h = bh & 7;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w4 = warp * 4;
  const int i_base = q_block * 16 + w4;
  const int64_t p_head_base = static_cast<int64_t>(bh) * W * W;

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = w4 + r;
    const int q_idx = q_block * 16 + row;
    if (q_idx < W) {
      const int64_t qbase = ((static_cast<int64_t>(b) * W + q_idx) * 3) * 256 + h * 32 + lane;
      const int64_t gbase = ((static_cast<int64_t>(b) * W + q_idx) * 8 + h) * 32 + lane;
      sQ[row][lane]  = qkv[qbase];
      sUQ[row][lane] = u_qkv[qbase];
      sG[row][lane]  = grad_out[gbase];
    } else {
      sQ[row][lane] = sUQ[row][lane] = sG[row][lane] = 0.0f;
    }
  }
  for (int j = tid; j < W; j += 128) {
    sUB[j] = has_u_bias ? u_key_bias[static_cast<int64_t>(b) * W + j] : 0.0f;
  }
  for (int idx = tid; idx < 4 * kPstride; idx += 128) {
    (&sBiasAcc[0][0])[idx] = 0.0f;
  }
  __syncthreads();

  float A[4][kTiles];
  float GUV[4][kTiles];
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int k_idx = tile_base + rr;
        if (k_idx < W) {
          const int64_t base = ((static_cast<int64_t>(b) * W + k_idx) * 3) * 256 + 256 + h * 32 + lane;
          sTile0[rr][lane] = qkv[base];
          sTile1[rr][lane] = u_qkv[base];
        } else {
          sTile0[rr][lane] = 0.0f;
          sTile1[rr][lane] = 0.0f;
        }
      }
      __syncthreads();

      const int j = tile_base + lane;
      const bool j_ok = (j < W);
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 kj4  = *reinterpret_cast<const float4*>(&sTile0[lane][d]);
        const float4 ukj4 = *reinterpret_cast<const float4*>(&sTile1[lane][d]);
        a0 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 0][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 0][d]), ukj4, a0));
        a1 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 1][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 1][d]), ukj4, a1));
        a2 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 2][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 2][d]), ukj4, a2));
        a3 = dot4_fma(*reinterpret_cast<const float4*>(&sUQ[w4 + 3][d]), kj4,
             dot4_fma(*reinterpret_cast<const float4*>(&sQ[w4 + 3][d]), ukj4, a3));
      }
      const float ubj = j_ok ? sUB[j] : 0.0f;
      A[0][tile] = j_ok ? __fadd_rn(__fdiv_rn(a0, kDivisor), ubj) : 0.0f;
      A[1][tile] = j_ok ? __fadd_rn(__fdiv_rn(a1, kDivisor), ubj) : 0.0f;
      A[2][tile] = j_ok ? __fadd_rn(__fdiv_rn(a2, kDivisor), ubj) : 0.0f;
      A[3][tile] = j_ok ? __fadd_rn(__fdiv_rn(a3, kDivisor), ubj) : 0.0f;
      __syncthreads();

      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int v_idx = tile_base + rr;
        sTile0[rr][lane] = (v_idx < W)
            ? u_qkv[((static_cast<int64_t>(b) * W + v_idx) * 3) * 256 + 512 + h * 32 + lane]
            : 0.0f;
      }
      __syncthreads();

      float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
      #pragma unroll
      for (int d = 0; d < 32; d += 4) {
        const float4 uvj4 = *reinterpret_cast<const float4*>(&sTile0[lane][d]);
        v0 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 0][d]), uvj4, v0);
        v1 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 1][d]), uvj4, v1);
        v2 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 2][d]), uvj4, v2);
        v3 = dot4_fma(*reinterpret_cast<const float4*>(&sG[w4 + 3][d]), uvj4, v3);
      }
      GUV[0][tile] = j_ok ? v0 : 0.0f;
      GUV[1][tile] = j_ok ? v1 : 0.0f;
      GUV[2][tile] = j_ok ? v2 : 0.0f;
      GUV[3][tile] = j_ok ? v3 : 0.0f;
      __syncthreads();
    } else {
      A[0][tile] = A[1][tile] = A[2][tile] = A[3][tile] = 0.0f;
      GUV[0][tile] = GUV[1][tile] = GUV[2][tile] = GUV[3][tile] = 0.0f;
    }
  }

  float P_loc[4][kTiles];
  float JA_loc[4][kTiles];
  float Zs_loc[4][kTiles];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      P_loc[r][tile] = JA_loc[r][tile] = Zs_loc[r][tile] = 0.0f;
    }
    const int q_idx = i_base + r;
    if (q_idx < W) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * W;
      float dp_row[kTiles];
      float sum_pa = 0.0f;
      float sum_pdp = 0.0f;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        const float pv  = (j < W) ? P[row_off + j]  : 0.0f;
        const float dpv = (j < W) ? dP[row_off + j] : 0.0f;
        P_loc[r][tile] = pv;
        dp_row[tile]   = dpv;
        if (j < W) {
          sum_pa  = __fmaf_rn(pv, A[r][tile], sum_pa);
          sum_pdp = __fmaf_rn(pv, dpv, sum_pdp);
        }
      }
      const float dot_pa  = warp_reduce_sum(sum_pa);
      const float dot_pdp = warp_reduce_sum(sum_pdp);

      float R_row[kTiles];
      float sum_pr = 0.0f;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        if (j < W) {
          const float ja = __fmul_rn(P_loc[r][tile], __fsub_rn(A[r][tile], dot_pa));
          JA_loc[r][tile] = ja;
          JA_buf[row_off + j] = ja;

          const float term1 = __fsub_rn(__fmul_rn(dp_row[tile], A[r][tile]), __fmul_rn(dot_pdp, A[r][tile]));
          const float prob_adj = __fsub_rn(term1, __fmul_rn(dp_row[tile], dot_pa));
          const float rv = __fadd_rn(prob_adj, GUV[r][tile]);
          R_row[tile] = rv;
          sum_pr = __fmaf_rn(P_loc[r][tile], rv, sum_pr);
        } else {
          R_row[tile] = 0.0f;
        }
      }
      const float dot_pr = warp_reduce_sum(sum_pr);

      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        if (j < W) {
          const float zv = __fmul_rn(P_loc[r][tile], __fsub_rn(R_row[tile], dot_pr));
          const float zs = __fdiv_rn(zv, kDivisor);
          Zs_loc[r][tile] = zs;
          Zs_buf[row_off + j] = zs;
          sBiasAcc[warp][j] = __fadd_rn(sBiasAcc[warp][j], zv);
        }
      }
    }
  }

  // 1) Fused grad_G = JA @ V + P @ U_V via sWarpM0/M1 L1 broadcast (0 shuffles)
  float gg0 = 0.f, gg1 = 0.f, gg2 = 0.f, gg3 = 0.f;
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int v_idx = tile_base + rr;
        if (v_idx < W) {
          const int64_t base = ((static_cast<int64_t>(b) * W + v_idx) * 3) * 256 + 512 + h * 32 + lane;
          sTile0[rr][lane] = qkv[base];
          sTile1[rr][lane] = u_qkv[base];
        } else {
          sTile0[rr][lane] = 0.0f;
          sTile1[rr][lane] = 0.0f;
        }
      }
      sWarpM0[w4 + 0][lane] = JA_loc[0][tile];
      sWarpM0[w4 + 1][lane] = JA_loc[1][tile];
      sWarpM0[w4 + 2][lane] = JA_loc[2][tile];
      sWarpM0[w4 + 3][lane] = JA_loc[3][tile];
      sWarpM1[w4 + 0][lane] = P_loc[0][tile];
      sWarpM1[w4 + 1][lane] = P_loc[1][tile];
      sWarpM1[w4 + 2][lane] = P_loc[2][tile];
      sWarpM1[w4 + 3][lane] = P_loc[3][tile];
      __syncthreads();

      #pragma unroll
      for (int c = 0; c < 32; c += 4) {
        const float4 v4  = make_float4(sTile0[c+0][lane], sTile0[c+1][lane], sTile0[c+2][lane], sTile0[c+3][lane]);
        const float4 uv4 = make_float4(sTile1[c+0][lane], sTile1[c+1][lane], sTile1[c+2][lane], sTile1[c+3][lane]);
        gg0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 0][c]), v4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 0][c]), uv4, gg0));
        gg1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 1][c]), v4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 1][c]), uv4, gg1));
        gg2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 2][c]), v4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 2][c]), uv4, gg2));
        gg3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 3][c]), v4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 3][c]), uv4, gg3));
      }
      __syncthreads();
    }
  }
  if (i_base + 0 < W) grad_grad_out[((static_cast<int64_t>(b) * W + i_base + 0) * 8 + h) * 32 + lane] = gg0;
  if (i_base + 1 < W) grad_grad_out[((static_cast<int64_t>(b) * W + i_base + 1) * 8 + h) * 32 + lane] = gg1;
  if (i_base + 2 < W) grad_grad_out[((static_cast<int64_t>(b) * W + i_base + 2) * 8 + h) * 32 + lane] = gg2;
  if (i_base + 3 < W) grad_grad_out[((static_cast<int64_t>(b) * W + i_base + 3) * 8 + h) * 32 + lane] = gg3;

  // Reuse P_loc registers for dS rows
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int q_idx = i_base + r;
    if (q_idx < W) {
      const int64_t row_off = p_head_base + static_cast<int64_t>(q_idx) * W;
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        const int j = tile * 32 + lane;
        P_loc[r][tile] = (j < W) ? dS[row_off + j] : 0.0f;
      }
    } else {
      #pragma unroll
      for (int tile = 0; tile < kTiles; ++tile) {
        P_loc[r][tile] = 0.0f;
      }
    }
  }

  // 2) Fused grad_Q = Zs @ K + dS @ U_K via sWarpM0/M1 L1 broadcast (0 shuffles)
  float gq0 = 0.f, gq1 = 0.f, gq2 = 0.f, gq3 = 0.f;
  #pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    const int tile_base = tile * 32;
    if (tile_base < W) {
      #pragma unroll
      for (int rr = warp; rr < 32; rr += 4) {
        const int k_idx = tile_base + rr;
        if (k_idx < W) {
          const int64_t base = ((static_cast<int64_t>(b) * W + k_idx) * 3) * 256 + 256 + h * 32 + lane;
          sTile0[rr][lane] = qkv[base];
          sTile1[rr][lane] = u_qkv[base];
        } else {
          sTile0[rr][lane] = 0.0f;
          sTile1[rr][lane] = 0.0f;
        }
      }
      sWarpM0[w4 + 0][lane] = Zs_loc[0][tile];
      sWarpM0[w4 + 1][lane] = Zs_loc[1][tile];
      sWarpM0[w4 + 2][lane] = Zs_loc[2][tile];
      sWarpM0[w4 + 3][lane] = Zs_loc[3][tile];
      sWarpM1[w4 + 0][lane] = P_loc[0][tile];
      sWarpM1[w4 + 1][lane] = P_loc[1][tile];
      sWarpM1[w4 + 2][lane] = P_loc[2][tile];
      sWarpM1[w4 + 3][lane] = P_loc[3][tile];
      __syncthreads();

      #pragma unroll
      for (int c = 0; c < 32; c += 4) {
        const float4 k4  = make_float4(sTile0[c+0][lane], sTile0[c+1][lane], sTile0[c+2][lane], sTile0[c+3][lane]);
        const float4 uk4 = make_float4(sTile1[c+0][lane], sTile1[c+1][lane], sTile1[c+2][lane], sTile1[c+3][lane]);
        gq0 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 0][c]), k4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 0][c]), uk4, gq0));
        gq1 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 1][c]), k4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 1][c]), uk4, gq1));
        gq2 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 2][c]), k4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 2][c]), uk4, gq2));
        gq3 = dot4_fma(*reinterpret_cast<const float4*>(&sWarpM0[w4 + 3][c]), k4,
              dot4_fma(*reinterpret_cast<const float4*>(&sWarpM1[w4 + 3][c]), uk4, gq3));
      }
      __syncthreads();
    }
  }
  if (i_base + 0 < W) grad_qkv[((static_cast<int64_t>(b) * W + i_base + 0) * 3) * 256 + h * 32 + lane] = gq0;
  if (i_base + 1 < W) grad_qkv[((static_cast<int64_t>(b) * W + i_base + 1) * 3) * 256 + h * 32 + lane] = gq1;
  if (i_base + 2 < W) grad_qkv[((static_cast<int64_t>(b) * W + i_base + 2) * 3) * 256 + h * 32 + lane] = gq2;
  if (i_base + 3 < W) grad_qkv[((static_cast<int64_t>(b) * W + i_base + 3) * 3) * 256 + h * 32 + lane] = gq3;

  const int64_t part_base = (static_cast<int64_t>(bh) * q_blocks + q_block) * W;
  for (int j = tid; j < W; j += 128) {
    float s = __fadd_rn(
        __fadd_rn(sBiasAcc[0][j], sBiasAcc[1][j]),
        __fadd_rn(sBiasAcc[2][j], sBiasAcc[3][j]));
    grad_part_bias[part_base + j] = s;
  }
}

// =============================================================================
// 5. B2 Stage 2 V4 (4-key x 2-dim register outer product with LDS.128 + LDS.64)
// =============================================================================
__global__ void __launch_bounds__(128, 3) c_attn_b2_stage2_v4_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ u_qkv,
    const float* __restrict__ grad_out,
    const float* __restrict__ dS,
    const float* __restrict__ JA_buf,
    const float* __restrict__ Zs_buf,
    float* __restrict__ grad_qkv,
    int W) {
  alignas(16) __shared__ float sQ[32][36];
  alignas(16) __shared__ float sUQ[32][36];
  alignas(16) __shared__ float sG[32][36];
  alignas(16) __shared__ float sTileZs[32][36];
  alignas(16) __shared__ float sTileDS[32][36];
  alignas(16) __shared__ float sTileJA[32][36];

  const int j_base = blockIdx.x * 32;
  const int bh = blockIdx.y;
  const int b = bh >> 3;
  const int h = bh & 7;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_j = tid >> 4;          // 0..7 -> 4 contiguous keys
  const int sub_d = (tid & 15) << 1;   // 0, 2, ..., 30 -> 2 contiguous dims
  const int64_t p_head_base = static_cast<int64_t>(bh) * W * W;

  float2 gk0 = make_float2(0.f, 0.f), gk1 = make_float2(0.f, 0.f);
  float2 gk2 = make_float2(0.f, 0.f), gk3 = make_float2(0.f, 0.f);
  float2 gv0 = make_float2(0.f, 0.f), gv1 = make_float2(0.f, 0.f);
  float2 gv2 = make_float2(0.f, 0.f), gv3 = make_float2(0.f, 0.f);
  const int j_col = j_base + lane;

  for (int i_base = 0; i_base < W; i_base += 32) {
    #pragma unroll
    for (int rr = warp; rr < 32; rr += 4) {
      const int i_row = i_base + rr;
      if (i_row < W) {
        const int64_t qbase = ((static_cast<int64_t>(b) * W + i_row) * 3) * 256 + h * 32 + lane;
        const int64_t gbase = ((static_cast<int64_t>(b) * W + i_row) * 8 + h) * 32 + lane;
        sQ[rr][lane]  = qkv[qbase];
        sUQ[rr][lane] = u_qkv[qbase];
        sG[rr][lane]  = grad_out[gbase];
      } else {
        sQ[rr][lane] = sUQ[rr][lane] = sG[rr][lane] = 0.0f;
      }
      if (i_row < W && j_col < W) {
        const int64_t m_off = p_head_base + static_cast<int64_t>(i_row) * W + j_col;
        sTileZs[rr][lane] = Zs_buf[m_off];
        sTileDS[rr][lane] = dS[m_off];
        sTileJA[rr][lane] = JA_buf[m_off];
      } else {
        sTileZs[rr][lane] = sTileDS[rr][lane] = sTileJA[rr][lane] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int ii = 0; ii < 32; ++ii) {
      const float2 q2  = *reinterpret_cast<const float2*>(&sQ[ii][sub_d]);
      const float2 uq2 = *reinterpret_cast<const float2*>(&sUQ[ii][sub_d]);
      const float2 g2  = *reinterpret_cast<const float2*>(&sG[ii][sub_d]);
      const float4 zs4 = *reinterpret_cast<const float4*>(&sTileZs[ii][sub_j * 4]);
      const float4 ds4 = *reinterpret_cast<const float4*>(&sTileDS[ii][sub_j * 4]);
      const float4 ja4 = *reinterpret_cast<const float4*>(&sTileJA[ii][sub_j * 4]);

      gk0.x = __fmaf_rn(zs4.x, q2.x, __fmaf_rn(ds4.x, uq2.x, gk0.x));
      gk0.y = __fmaf_rn(zs4.x, q2.y, __fmaf_rn(ds4.x, uq2.y, gk0.y));
      gk1.x = __fmaf_rn(zs4.y, q2.x, __fmaf_rn(ds4.y, uq2.x, gk1.x));
      gk1.y = __fmaf_rn(zs4.y, q2.y, __fmaf_rn(ds4.y, uq2.y, gk1.y));
      gk2.x = __fmaf_rn(zs4.z, q2.x, __fmaf_rn(ds4.z, uq2.x, gk2.x));
      gk2.y = __fmaf_rn(zs4.z, q2.y, __fmaf_rn(ds4.z, uq2.y, gk2.y));
      gk3.x = __fmaf_rn(zs4.w, q2.x, __fmaf_rn(ds4.w, uq2.x, gk3.x));
      gk3.y = __fmaf_rn(zs4.w, q2.y, __fmaf_rn(ds4.w, uq2.y, gk3.y));

      gv0.x = __fmaf_rn(ja4.x, g2.x, gv0.x); gv0.y = __fmaf_rn(ja4.x, g2.y, gv0.y);
      gv1.x = __fmaf_rn(ja4.y, g2.x, gv1.x); gv1.y = __fmaf_rn(ja4.y, g2.y, gv1.y);
      gv2.x = __fmaf_rn(ja4.z, g2.x, gv2.x); gv2.y = __fmaf_rn(ja4.z, g2.y, gv2.y);
      gv3.x = __fmaf_rn(ja4.w, g2.x, gv3.x); gv3.y = __fmaf_rn(ja4.w, g2.y, gv3.y);
    }
    __syncthreads();
  }

  const float2 gks[4] = {gk0, gk1, gk2, gk3};
  const float2 gvs[4] = {gv0, gv1, gv2, gv3};
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = j_base + sub_j * 4 + r;
    if (j < W) {
      const int64_t base = ((static_cast<int64_t>(b) * W + j) * 3) * 256 + h * 32 + sub_d;
      *reinterpret_cast<float2*>(&grad_qkv[base + 256]) = gks[r];
      *reinterpret_cast<float2*>(&grad_qkv[base + 512]) = gvs[r];
    }
  }
}

__global__ void sum_part_bias_kernel(
    const float* __restrict__ part_bias,
    float* __restrict__ out_bias,
    int B,
    int M,
    int W) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = B * W;
  if (idx >= total) return;
  int b = idx / W;
  int j = idx - b * W;
  const float* base = part_bias + static_cast<int64_t>(b) * M * W + j;
  float acc = 0.0f;
  for (int m = 0; m < M; ++m) {
    acc = __fadd_rn(acc, base[m * W]);
  }
  out_bias[idx] = acc;
}

template <int kTiles>
void launch_fwd_impl(const at::Tensor& qkv, const at::Tensor& key_bias, at::Tensor& out, at::Tensor& P, int B, int W) {
  int q_blocks = (W + 15) / 16;
  c_attn_forward_v4_kernel<kTiles><<<dim3(q_blocks, B * 8), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      qkv.data_ptr<float>(), key_bias.data_ptr<float>(), out.data_ptr<float>(), P.data_ptr<float>(), W);
}

template <int kTiles, bool kSaveDP>
void launch_b1_impl(
    const at::Tensor& grad_out, const at::Tensor& qkv, const at::Tensor& P,
    at::Tensor& dqkv, at::Tensor& d_part_bias, at::Tensor& dS_buf, at::Tensor& dP_out,
    int B, int W, int q_blocks, int k_blocks) {
  auto stream = at::cuda::getCurrentCUDAStream();
  c_attn_b1_pass1_v4_kernel<kTiles, kSaveDP><<<dim3(q_blocks, B * 8), 128, 0, stream>>>(
      grad_out.data_ptr<float>(), qkv.data_ptr<float>(), P.data_ptr<float>(),
      dqkv.data_ptr<float>(), d_part_bias.data_ptr<float>(), dS_buf.data_ptr<float>(),
      kSaveDP ? dP_out.data_ptr<float>() : nullptr, W, q_blocks);
  c_attn_b1_pass2_v4_kernel<<<dim3(k_blocks, B * 8), 128, 0, stream>>>(
      grad_out.data_ptr<float>(), qkv.data_ptr<float>(), P.data_ptr<float>(),
      dS_buf.data_ptr<float>(), dqkv.data_ptr<float>(), W);
}

template <int kTiles>
void launch_b2_impl(
    const at::Tensor& qkv, const at::Tensor& grad_out, const at::Tensor& P,
    const at::Tensor& dP, const at::Tensor& dS,
    const at::Tensor& u_qkv, const at::Tensor& u_key_bias, bool has_u_bias,
    at::Tensor& grad_qkv, at::Tensor& grad_grad_out, at::Tensor& grad_part_bias,
    at::Tensor& JA_buf, at::Tensor& Zs_buf, int B, int W, int q_blocks, int k_blocks) {
  auto stream = at::cuda::getCurrentCUDAStream();
  c_attn_b2_stage1_v4_kernel<kTiles><<<dim3(q_blocks, B * 8), 128, 0, stream>>>(
      qkv.data_ptr<float>(), grad_out.data_ptr<float>(), P.data_ptr<float>(),
      dP.data_ptr<float>(), dS.data_ptr<float>(),
      u_qkv.data_ptr<float>(), has_u_bias ? u_key_bias.data_ptr<float>() : nullptr, has_u_bias,
      grad_qkv.data_ptr<float>(), grad_grad_out.data_ptr<float>(), grad_part_bias.data_ptr<float>(),
      JA_buf.data_ptr<float>(), Zs_buf.data_ptr<float>(), W, q_blocks);
  c_attn_b2_stage2_v4_kernel<<<dim3(k_blocks, B * 8), 128, 0, stream>>>(
      qkv.data_ptr<float>(), u_qkv.data_ptr<float>(), grad_out.data_ptr<float>(),
      dS.data_ptr<float>(), JA_buf.data_ptr<float>(), Zs_buf.data_ptr<float>(),
      grad_qkv.data_ptr<float>(), W);
}

std::tuple<at::Tensor, at::Tensor> forward_op(const at::Tensor& qkv, const at::Tensor& key_bias) {
  c10::cuda::CUDAGuard guard(qkv.device());
  int B = static_cast<int>(qkv.size(0));
  int W = static_cast<int>(qkv.size(1));
  auto opts = qkv.options();
  auto out = at::empty({B, W, 8, 32}, opts);
  auto P = at::empty({B, 8, W, W}, opts);
  if (B == 0 || W == 0) return {out, P};
  if (W <= 32) launch_fwd_impl<1>(qkv, key_bias, out, P, B, W);
  else if (W <= 64) launch_fwd_impl<2>(qkv, key_bias, out, P, B, W);
  else if (W <= 96) launch_fwd_impl<3>(qkv, key_bias, out, P, B, W);
  else if (W <= 128) launch_fwd_impl<4>(qkv, key_bias, out, P, B, W);
  else launch_fwd_impl<5>(qkv, key_bias, out, P, B, W);
  return {out, P};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> b1_op(
    const at::Tensor& grad_out,
    const at::Tensor& qkv,
    const at::Tensor& P,
    bool save_for_b2) {
  c10::cuda::CUDAGuard guard(qkv.device());
  int B = static_cast<int>(qkv.size(0));
  int W = static_cast<int>(qkv.size(1));
  auto opts = qkv.options();
  auto dqkv = at::empty_like(qkv);
  auto d_key_bias = at::empty({B, W}, opts);
  auto dS_buf = at::empty({B, 8, W, W}, opts);
  at::Tensor dP_out = save_for_b2 ? at::empty({B, 8, W, W}, opts) : at::Tensor();
  if (B == 0 || W == 0) return {dqkv, d_key_bias, dP_out, dS_buf};

  int q_blocks = (W + 15) / 16;
  int k_blocks = (W + 31) / 32;
  auto d_part_bias = at::empty({B, 8 * q_blocks, W}, opts);

  if (save_for_b2) {
    if (W <= 32) launch_b1_impl<1, true>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else if (W <= 64) launch_b1_impl<2, true>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else if (W <= 96) launch_b1_impl<3, true>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else if (W <= 128) launch_b1_impl<4, true>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else launch_b1_impl<5, true>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
  } else {
    if (W <= 32) launch_b1_impl<1, false>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else if (W <= 64) launch_b1_impl<2, false>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else if (W <= 96) launch_b1_impl<3, false>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else if (W <= 128) launch_b1_impl<4, false>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
    else launch_b1_impl<5, false>(grad_out, qkv, P, dqkv, d_part_bias, dS_buf, dP_out, B, W, q_blocks, k_blocks);
  }

  int total_bw = B * W;
  sum_part_bias_kernel<<<(total_bw + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      d_part_bias.data_ptr<float>(), d_key_bias.data_ptr<float>(), B, 8 * q_blocks, W);
  return {dqkv, d_key_bias, dP_out, dS_buf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> b2_op(
    const at::Tensor& qkv,
    const at::Tensor& grad_out,
    const at::Tensor& P,
    const at::Tensor& dP,
    const at::Tensor& dS,
    const at::Tensor& u_qkv,
    const c10::optional<at::Tensor>& u_key_bias_opt) {
  c10::cuda::CUDAGuard guard(qkv.device());
  int B = static_cast<int>(qkv.size(0));
  int W = static_cast<int>(qkv.size(1));
  auto opts = qkv.options();
  auto grad_qkv = at::empty_like(qkv);
  auto grad_grad_out = at::empty_like(grad_out);
  auto grad_key_bias = at::empty({B, W}, opts);
  if (B == 0 || W == 0) return {grad_qkv, grad_key_bias, grad_grad_out};

  int q_blocks = (W + 15) / 16;
  int k_blocks = (W + 31) / 32;
  auto grad_part_bias = at::empty({B, 8 * q_blocks, W}, opts);
  auto JA_buf = at::empty({B, 8, W, W}, opts);
  auto Zs_buf = at::empty({B, 8, W, W}, opts);
  bool has_ub = u_key_bias_opt.has_value() && u_key_bias_opt->defined();
  at::Tensor ub = has_ub ? *u_key_bias_opt : at::Tensor();

  if (W <= 32) launch_b2_impl<1>(qkv, grad_out, P, dP, dS, u_qkv, ub, has_ub, grad_qkv, grad_grad_out, grad_part_bias, JA_buf, Zs_buf, B, W, q_blocks, k_blocks);
  else if (W <= 64) launch_b2_impl<2>(qkv, grad_out, P, dP, dS, u_qkv, ub, has_ub, grad_qkv, grad_grad_out, grad_part_bias, JA_buf, Zs_buf, B, W, q_blocks, k_blocks);
  else if (W <= 96) launch_b2_impl<3>(qkv, grad_out, P, dP, dS, u_qkv, ub, has_ub, grad_qkv, grad_grad_out, grad_part_bias, JA_buf, Zs_buf, B, W, q_blocks, k_blocks);
  else if (W <= 128) launch_b2_impl<4>(qkv, grad_out, P, dP, dS, u_qkv, ub, has_ub, grad_qkv, grad_grad_out, grad_part_bias, JA_buf, Zs_buf, B, W, q_blocks, k_blocks);
  else launch_b2_impl<5>(qkv, grad_out, P, dP, dS, u_qkv, ub, has_ub, grad_qkv, grad_grad_out, grad_part_bias, JA_buf, Zs_buf, B, W, q_blocks, k_blocks);

  int total_bw = B * W;
  sum_part_bias_kernel<<<(total_bw + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      grad_part_bias.data_ptr<float>(), grad_key_bias.data_ptr<float>(), B, 8 * q_blocks, W);
  return {grad_qkv, grad_key_bias, grad_grad_out};
}

}  // namespace

TORCH_LIBRARY(e113_c_attention_exact, m) {
  m.def("forward(Tensor qkv, Tensor key_bias) -> (Tensor, Tensor)");
  m.def("b1(Tensor grad_out, Tensor qkv, Tensor P, bool save_for_b2) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("b2(Tensor qkv, Tensor grad_out, Tensor P, Tensor dP, Tensor dS, Tensor u_qkv, Tensor? u_key_bias) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_c_attention_exact, CUDA, m) {
  m.impl("forward", &forward_op);
  m.impl("b1", &b1_op);
  m.impl("b2", &b2_op);
}
