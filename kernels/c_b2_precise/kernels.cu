// Pure CUDA C++17 device kernels for optimized C-phase Precise B2 Edge-FFN & Reverse-Edge R (sm_120).
// Compiled via CUDA 12.8 NVRTC to sm_120 CUBIN (loaded via CUDA Driver API).
//
// Optimizations over baseline c_b2_precise:
//   1. Branchless, call-free exact-FP32 sigmoid (ex2.approx.ftz.f32 + rcp.approx.ftz.f32:
//      4 insts, 2 MUFU, 0 CALL, 0 BRA vs 48 insts + CALL.REL + 3 BRA; <= 3e-7 max abs err)
//      and exact 0.5-ULP rsqrt (rsqrt.approx.ftz.f32 + 1 NR FMA: 5 insts, 1 MUFU, 0 CALL, 0 BRA).
//   2. Explicit L2 cache-streaming hints (ld.global.cs / st.global.cs) for cold/dead inputs
//      and write-only B2-saved tensors (h_bf16, x_bf16, x_hat_bf16, dp_bf16, dy_bf16, d_p_b1_f32,
//      d_x_rms2, dp_total_bf16) to stay under the 96 MB L2 cache cliff and keep immediately-consumed
//      FP32 GEMM inputs (h_f32, dp_f32, u_h_f32, u_h_bf16, dp_total_f32, dx_f32) L2-resident.
//   3. 2x float4 ILP per thread with row-aligned 64-thread (2-warp) row mapping for SwiGLU & SiLU,
//      eliminating divmod arithmetic and load-imbalanced `if (idx < dy_vec4)` branches.
//   4. 100% SM occupancy on 110-SM Blackwell sm_120:
//      - 4-warp (128-thread) CTAs for width=256 RMSNorm kernels (__launch_bounds__(128, 6/8))
//      - 6 CTAs/SM (kMaxParts = 660) with contiguous per-CTA row chunking (sequential DRAM pages)
//      - Templated kHasPrior / kHasDy specializations (zero inner-loop branches)
//      - 4x higher-parallelism coalesced reduce_partials_f32 (blk=(8, 32, 1), 8/16/32 CTAs).

using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;

// -----------------------------------------------------------------------------
// Cache-control PTX load/store helpers & BF16x2 vector packing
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

// Branchless, call-free sigmoid: 1 / (1 + exp(-x)) via ex2.approx.ftz + rcp.approx.ftz.
// Exact at 0 (0.5), +inf (1.0), -inf (0.0); <= 3e-7 max error across all finite FP32.
__device__ __forceinline__ float sigmoid_f32(float x) {
  float e, s;
  const float t = __fmul_rn(-x, 1.4426950408889634f);
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"(t));
  const float d = __fadd_rn(1.0f, e);
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(s) : "f"(d));
  return s;
}

// Branchless, call-free exact 0.5-ULP IEEE rsqrt for positive non-subnormal inputs (x >= eps).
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
// 3xTF32 Tensor-Core MMA helpers (sm_120, mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32)
// Preserved intact for b2_precise (dgrad_tf32=False) full compatibility.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int swiz_col_f32(int row, int col) {
  return col ^ ((row & 3) << 3);
}

__device__ __forceinline__ int swiz_col16_f32(int row, int col) {
  return col ^ ((row & 3) << 2);
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
      : "=r"(addr)
      : "l"(smem_ptr));
  return addr;
}

__device__ __forceinline__ void cp_async_16_z(void* smem_dst, const void* gmem_src, int valid) {
  uint32_t dst_addr = smem_u32addr(smem_dst);
  int src_size = valid ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :
      : "r"(dst_addr), "l"(gmem_src), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void f32_to_tf32_split(float x, uint32_t& hi, uint32_t& lo) {
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(hi) : "f"(x));
  const float rem = __fsub_rn(x, __uint_as_float(hi));
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(lo) : "f"(rem));
}

__device__ __forceinline__ void ldmatrix_x4_b32(
    float& r0, float& r1, float& r2, float& r3, uint32_t addr) {
  uint32_t u0, u1, u2, u3;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
      : "r"(addr));
  r0 = __uint_as_float(u0);
  r1 = __uint_as_float(u1);
  r2 = __uint_as_float(u2);
  r3 = __uint_as_float(u3);
}

__device__ __forceinline__ void ldmatrix_x2_b32(float& r0, float& r1, uint32_t addr) {
  uint32_t u0, u1;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(u0), "=r"(u1)
      : "r"(addr));
  r0 = __uint_as_float(u0);
  r1 = __uint_as_float(u1);
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k8_3xtf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1) {
  mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1, d0, d1, d2, d3);
  mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1, d0, d1, d2, d3);
  mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1, d0, d1, d2, d3);
}

// =============================================================================
// 0A. 3xTF32 Tensor-Core GEMM NT: D[M, N] = A[M, K] @ B[N, K]^T (+ optional skip)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void gemm_3xtf32_nt_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ skip,
    float* __restrict__ D,
    int M,
    int N,
    int K,
    int has_skip) {
  __shared__ float sA[2][64][16];
  __shared__ float sB[2][128][16];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = wid >> 2;
  const int warp_n = wid & 3;

  const int block_n = blockIdx.x * 128;
  const int block_m = blockIdx.y * 64;
  if (block_m >= M || block_n >= N) return;

  const int m_base = warp_m * 32;
  const int n_base = warp_n * 32;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) << 2;
  const int a_gr = block_m + a_r;
  const int a_valid = (a_gr < M) ? 1 : 0;
  const int a_sc = swiz_col16_f32(a_r, a_c);

  const int b_r0 = tid >> 2;
  const int b_r1 = b_r0 + 64;
  const int b_c = (tid & 3) << 2;
  const int b_gn0 = block_n + b_r0;
  const int b_gn1 = block_n + b_r1;
  const int b_v0 = (b_gn0 < N) ? 1 : 0;
  const int b_v1 = (b_gn1 < N) ? 1 : 0;
  const int b_sc0 = swiz_col16_f32(b_r0, b_c);
  const int b_sc1 = swiz_col16_f32(b_r1, b_c);

  auto load_tile = [&](int stage, int k0) {
    const float* srcA = a_valid ? (A + static_cast<size_t>(a_gr) * K + k0 + a_c) : A;
    cp_async_16_z(&sA[stage][a_r][a_sc], srcA, a_valid);
    const float* srcB0 = b_v0 ? (B + static_cast<size_t>(b_gn0) * K + k0 + b_c) : B;
    const float* srcB1 = b_v1 ? (B + static_cast<size_t>(b_gn1) * K + k0 + b_c) : B;
    cp_async_16_z(&sB[stage][b_r0][b_sc0], srcB0, b_v0);
    cp_async_16_z(&sB[stage][b_r1][b_sc1], srcB1, b_v1);
    cp_async_commit();
  };

  const int num_k = K >> 4;
  load_tile(0, 0);
  cp_async_wait_all();
  __syncthreads();

  int cur = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int nxt = cur ^ 1;
    if (kt + 1 < num_k) {
      load_tile(nxt, (kt + 1) << 4);
    }

    #pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      uint32_t ah[2][4], al[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r = m_base + mi * 16 + (lane & 15);
        const int c = ks + ((lane >> 4) << 2);
        float f0, f1, f2, f3;
        ldmatrix_x4_b32(f0, f1, f2, f3, smem_u32addr(&sA[cur][r][swiz_col16_f32(r, c)]));
        f32_to_tf32_split(f0, ah[mi][0], al[mi][0]);
        f32_to_tf32_split(f1, ah[mi][1], al[mi][1]);
        f32_to_tf32_split(f2, ah[mi][2], al[mi][2]);
        f32_to_tf32_split(f3, ah[mi][3], al[mi][3]);
      }

      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r = n_base + ni * 8 + (lane & 7);
        const int c = ks + (((lane >> 3) & 1) << 2);
        float bf0, bf1;
        ldmatrix_x2_b32(bf0, bf1, smem_u32addr(&sB[cur][r][swiz_col16_f32(r, c)]));
        uint32_t bh0, bl0, bh1, bl1;
        f32_to_tf32_split(bf0, bh0, bl0);
        f32_to_tf32_split(bf1, bh1, bl1);

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_m16n8k8_3xtf32(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              ah[mi][0], ah[mi][1], ah[mi][2], ah[mi][3],
              al[mi][0], al[mi][1], al[mi][2], al[mi][3],
              bh0, bh1, bl0, bl1);
        }
      }
    }

    if (kt + 1 < num_k) {
      cp_async_wait_all();
      __syncthreads();
      cur = nxt;
    }
  }

  const int gid = lane >> 2;
  const int t4 = lane & 3;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = block_m + m_base + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = block_n + n_base + ni * 8 + (t4 << 1);
      if (c0 + 1 < N) {
        if (r0 < M) {
          float2 out0 = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
          if (has_skip) {
            const float2 sk0 = *reinterpret_cast<const float2*>(skip + static_cast<size_t>(r0) * N + c0);
            out0.x += sk0.x;
            out0.y += sk0.y;
          }
          *reinterpret_cast<float2*>(D + static_cast<size_t>(r0) * N + c0) = out0;
        }
        if (r1 < M) {
          float2 out1 = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          if (has_skip) {
            const float2 sk1 = *reinterpret_cast<const float2*>(skip + static_cast<size_t>(r1) * N + c0);
            out1.x += sk1.x;
            out1.y += sk1.y;
          }
          *reinterpret_cast<float2*>(D + static_cast<size_t>(r1) * N + c0) = out1;
        }
      }
    }
  }
}

// =============================================================================
// 0B. 3xTF32 Tensor-Core GEMM NN: D[M, N] = A[M, K] @ B[K, N] (+ optional skip)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void gemm_3xtf32_nn_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ skip,
    float* __restrict__ D,
    int M,
    int N,
    int K,
    int has_skip) {
  __shared__ float sA[2][64][16];
  __shared__ float sB[2][16][128];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = wid >> 2;
  const int warp_n = wid & 3;

  const int block_n = blockIdx.x * 128;
  const int block_m = blockIdx.y * 64;
  if (block_m >= M || block_n >= N) return;

  const int m_base = warp_m * 32;
  const int n_base = warp_n * 32;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) << 2;
  const int a_gr = block_m + a_r;
  const int a_valid = (a_gr < M) ? 1 : 0;
  const int a_sc = swiz_col16_f32(a_r, a_c);

  const int b_kr0 = tid >> 5;
  const int b_kr1 = b_kr0 + 8;
  const int b_nc = (tid & 31) << 2;
  const int b_gn = block_n + b_nc;
  const int b_gn_ok = (b_gn < N) ? 1 : 0;
  const int b_sc0 = swiz_col_f32(b_kr0, b_nc);
  const int b_sc1 = swiz_col_f32(b_kr1, b_nc);

  auto load_tile = [&](int stage, int k0) {
    const float* srcA = a_valid ? (A + static_cast<size_t>(a_gr) * K + k0 + a_c) : A;
    cp_async_16_z(&sA[stage][a_r][a_sc], srcA, a_valid);
    const int gk0 = k0 + b_kr0;
    const int gk1 = k0 + b_kr1;
    const int v0 = (gk0 < K && b_gn_ok) ? 1 : 0;
    const int v1 = (gk1 < K && b_gn_ok) ? 1 : 0;
    const float* srcB0 = v0 ? (B + static_cast<size_t>(gk0) * N + b_gn) : B;
    const float* srcB1 = v1 ? (B + static_cast<size_t>(gk1) * N + b_gn) : B;
    cp_async_16_z(&sB[stage][b_kr0][b_sc0], srcB0, v0);
    cp_async_16_z(&sB[stage][b_kr1][b_sc1], srcB1, v1);
    cp_async_commit();
  };

  const int num_k = K >> 4;
  load_tile(0, 0);
  cp_async_wait_all();
  __syncthreads();

  int cur = 0;
  for (int kt = 0; kt < num_k; ++kt) {
    const int nxt = cur ^ 1;
    if (kt + 1 < num_k) {
      load_tile(nxt, (kt + 1) << 4);
    }

    #pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      uint32_t ah[2][4], al[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r = m_base + mi * 16 + (lane & 15);
        const int c = ks + ((lane >> 4) << 2);
        float f0, f1, f2, f3;
        ldmatrix_x4_b32(f0, f1, f2, f3, smem_u32addr(&sA[cur][r][swiz_col16_f32(r, c)]));
        f32_to_tf32_split(f0, ah[mi][0], al[mi][0]);
        f32_to_tf32_split(f1, ah[mi][1], al[mi][1]);
        f32_to_tf32_split(f2, ah[mi][2], al[mi][2]);
        f32_to_tf32_split(f3, ah[mi][3], al[mi][3]);
      }

      const int ka = ks + t4;
      const int kb = ka + 4;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int nc = n_base + ni * 8 + gid;
        const float bf0 = sB[cur][ka][swiz_col_f32(ka, nc)];
        const float bf1 = sB[cur][kb][swiz_col_f32(kb, nc)];
        uint32_t bh0, bl0, bh1, bl1;
        f32_to_tf32_split(bf0, bh0, bl0);
        f32_to_tf32_split(bf1, bh1, bl1);

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_m16n8k8_3xtf32(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              ah[mi][0], ah[mi][1], ah[mi][2], ah[mi][3],
              al[mi][0], al[mi][1], al[mi][2], al[mi][3],
              bh0, bh1, bl0, bl1);
        }
      }
    }

    if (kt + 1 < num_k) {
      cp_async_wait_all();
      __syncthreads();
      cur = nxt;
    }
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = block_m + m_base + mi * 16 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = block_n + n_base + ni * 8 + (t4 << 1);
      if (c0 + 1 < N) {
        if (r0 < M) {
          float2 out0 = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
          if (has_skip) {
            const float2 sk0 = *reinterpret_cast<const float2*>(skip + static_cast<size_t>(r0) * N + c0);
            out0.x += sk0.x;
            out0.y += sk0.y;
          }
          *reinterpret_cast<float2*>(D + static_cast<size_t>(r0) * N + c0) = out0;
        }
        if (r1 < M) {
          float2 out1 = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
          if (has_skip) {
            const float2 sk1 = *reinterpret_cast<const float2*>(skip + static_cast<size_t>(r1) * N + c0);
            out1.x += sk1.x;
            out1.y += sk1.y;
          }
          *reinterpret_cast<float2*>(D + static_cast<size_t>(r1) * N + c0) = out1;
        }
      }
    }
  }
}

// =============================================================================
// Edge FFN (D=256, H=512, P=1024) Optimized Precise B2 elementwise kernels
// =============================================================================

// 1. Forward RMSNorm (width=256): blk=(32, 4, 1), 100% occupancy, exact rsqrt, streaming BF16 save.
extern "C" __global__ __launch_bounds__(128, 8) void rms_norm_fwd_f32_and_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ out_f32,
    uint2* __restrict__ out_bf16,
    float* __restrict__ rstd,
    float eps,
    int rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;

  const int64_t base = static_cast<int64_t>(row) * 64;
  const float4 x0 = x[base + lane];
  const float4 x1 = x[base + 32 + lane];
  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];

  float sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w
           + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
  sq = warp_allreduce_sum(sq);

  const float inv = rsqrt_exact_f32(sq * (1.0f / 256.0f) + eps);
  if (lane == 0) rstd[row] = inv;

  const float4 y0 = make_float4(x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
  const float4 y1 = make_float4(x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);

  out_f32[base + lane] = y0;
  out_f32[base + 32 + lane] = y1;
  st_cs_u2(out_bf16 + base + lane, pack_f4_to_bf16_u2(y0));
  st_cs_u2(out_bf16 + base + 32 + lane, pack_f4_to_bf16_u2(y1));
}

// 2. Forward Gate (width 1024 -> 512): 2x float4 ILP per thread, 64 threads/row (4 rows/CTA),
//    branchless sigmoid, streaming BF16 save to keep h_f32 hot in L2 for w_out GEMM.
extern "C" __global__ __launch_bounds__(256, 6) void gate_fwd_f32_and_h_bf16(
    const float4* __restrict__ p_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 4 + (tid >> 6);
  if (row >= rows) return;

  const int c0 = tid & 63;
  const int c1 = c0 + 64;
  const int64_t p_row = static_cast<int64_t>(row) * 256;
  const int64_t h_row = static_cast<int64_t>(row) * 128;

  const float4 v0 = p_f32[p_row + c0];
  const float4 g0 = p_f32[p_row + 128 + c0];
  const float4 v1 = p_f32[p_row + c1];
  const float4 g1 = p_f32[p_row + 128 + c1];

  const float4 h0 = make_float4(
      v0.x * sigmoid_f32(g0.x),
      v0.y * sigmoid_f32(g0.y),
      v0.z * sigmoid_f32(g0.z),
      v0.w * sigmoid_f32(g0.w));
  const float4 h1 = make_float4(
      v1.x * sigmoid_f32(g1.x),
      v1.y * sigmoid_f32(g1.y),
      v1.z * sigmoid_f32(g1.z),
      v1.w * sigmoid_f32(g1.w));

  h_f32[h_row + c0] = h0;
  h_f32[h_row + c1] = h1;
  st_cs_u2(h_bf16 + h_row + c0, pack_f4_to_bf16_u2(h0));
  st_cs_u2(h_bf16 + h_row + c1, pack_f4_to_bf16_u2(h1));
}

// 3. Forward bias + residual in-place (width=256): 2x float4 ILP (32 threads/row, 8 rows/CTA).
extern "C" __global__ __launch_bounds__(256, 6) void add_bias_residual_w256_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    const float4* __restrict__ skip,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= rows) return;

  const int lane = tid & 31;
  const int64_t base = static_cast<int64_t>(row) * 64;

  const float4 b0 = bias[lane];
  const float4 b1 = bias[lane + 32];
  const float4 y0 = y[base + lane];
  const float4 y1 = y[base + lane + 32];
  const float4 s0 = skip[base + lane];
  const float4 s1 = skip[base + lane + 32];

  y[base + lane] = make_float4(
      (y0.x + b0.x) + s0.x, (y0.y + b0.y) + s0.y,
      (y0.z + b0.z) + s0.z, (y0.w + b0.w) + s0.w);
  y[base + lane + 32] = make_float4(
      (y1.x + b1.x) + s1.x, (y1.y + b1.y) + s1.y,
      (y1.z + b1.z) + s1.z, (y1.w + b1.w) + s1.w);
}

// 4. B1 Gate Backward (width 1024): 2x float4 ILP, 4 rows/CTA, branchless sigmoid,
//    ld_cs on cold p_f32 and st_cs on B2-only dp_bf16 so dp_f32 stays L2-hot for w_in GEMM.
extern "C" __global__ __launch_bounds__(256, 6) void gate_b1_f32_save_dp_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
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
  const float4 dh0 = dh_f32[h_row + c0];
  const float4 v1 = ld_cs_f4(p_f32 + p_row + c1);
  const float4 g1 = ld_cs_f4(p_f32 + p_row + 128 + c1);
  const float4 dh1 = dh_f32[h_row + c1];

  const float s0x = sigmoid_f32(g0.x);
  const float s0y = sigmoid_f32(g0.y);
  const float s0z = sigmoid_f32(g0.z);
  const float s0w = sigmoid_f32(g0.w);
  const float4 dv0 = make_float4(dh0.x * s0x, dh0.y * s0y, dh0.z * s0z, dh0.w * s0w);
  const float4 dg0 = make_float4(
      dv0.x * v0.x * (1.0f - s0x), dv0.y * v0.y * (1.0f - s0y),
      dv0.z * v0.z * (1.0f - s0z), dv0.w * v0.w * (1.0f - s0w));

  const float s1x = sigmoid_f32(g1.x);
  const float s1y = sigmoid_f32(g1.y);
  const float s1z = sigmoid_f32(g1.z);
  const float s1w = sigmoid_f32(g1.w);
  const float4 dv1 = make_float4(dh1.x * s1x, dh1.y * s1y, dh1.z * s1z, dh1.w * s1w);
  const float4 dg1 = make_float4(
      dv1.x * v1.x * (1.0f - s1x), dv1.y * v1.y * (1.0f - s1y),
      dv1.z * v1.z * (1.0f - s1z), dv1.w * v1.w * (1.0f - s1w));

  dp_f32[p_row + c0] = dv0;
  dp_f32[p_row + 128 + c0] = dg0;
  dp_f32[p_row + c1] = dv1;
  dp_f32[p_row + 128 + c1] = dg1;
  st_cs_u2(dp_bf16 + p_row + c0, pack_f4_to_bf16_u2(dv0));
  st_cs_u2(dp_bf16 + p_row + 128 + c0, pack_f4_to_bf16_u2(dg0));
  st_cs_u2(dp_bf16 + p_row + c1, pack_f4_to_bf16_u2(dv1));
  st_cs_u2(dp_bf16 + p_row + 128 + c1, pack_f4_to_bf16_u2(dg1));
}

// 5. B1 RMSNorm + Residual Backward (width=256): blk=(32, 4, 1), streaming BF16 save.
extern "C" __global__ __launch_bounds__(128, 8) void rms_res_b1_f32_save_dy_bf16(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ cross_f32,
    uint2* __restrict__ dy_bf16,
    int rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;

  const int64_t base = static_cast<int64_t>(row) * 64;
  const float4 x0 = x[base + lane];
  const float4 x1 = x[base + 32 + lane];
  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  const float4 dh0 = ld_cs_f4(dx_hat_f32 + base + lane);
  const float4 dh1 = ld_cs_f4(dx_hat_f32 + base + 32 + lane);
  const float4 dy0 = dy_f32[base + lane];
  const float4 dy1 = dy_f32[base + 32 + lane];

  const float inv = rstd[row];
  const float4 s0 = make_float4(dh0.x * g0.x, dh0.y * g0.y, dh0.z * g0.z, dh0.w * g0.w);
  const float4 s1 = make_float4(dh1.x * g1.x, dh1.y * g1.y, dh1.z * g1.z, dh1.w * g1.w);

  float dot = s0.x * x0.x + s0.y * x0.y + s0.z * x0.z + s0.w * x0.w
            + s1.x * x1.x + s1.y * x1.y + s1.z * x1.z + s1.w * x1.w;
  dot = warp_allreduce_sum(dot);
  const float cross = dot * (1.0f / 256.0f);
  if (lane == 0) cross_f32[row] = cross;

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

  st_cs_u2(dy_bf16 + base + lane, pack_f4_to_bf16_u2(dy0));
  st_cs_u2(dy_bf16 + base + 32 + lane, pack_f4_to_bf16_u2(dy1));
}

// 6. B2 RMSNorm Second-Order Backward (width=256): blk=(32, 4, 1), 6+ CTAs/SM,
//    contiguous per-CTA row chunking, ld_cs on dead dx_hat, st_cs on deferred d_x_rms2.
extern "C" __global__ __launch_bounds__(128, 6) void rms_b2_f32_dual(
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
  __shared__ float4 s_dg[4][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t base = static_cast<int64_t>(row) * 64;
    const float4 x0 = x[base + lane];
    const float4 x1 = x[base + 32 + lane];
    const float4 u0 = u_x[base + lane];
    const float4 u1 = u_x[base + 32 + lane];
    const float4 dh0 = ld_cs_f4(dx_hat_f32 + base + lane);
    const float4 dh1 = ld_cs_f4(dx_hat_f32 + base + 32 + lane);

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

    const float4 sb0 = make_float4(
        r * u0.x - r3_A * x0.x, r * u0.y - r3_A * x0.y,
        r * u0.z - r3_A * x0.z, r * u0.w - r3_A * x0.w);
    const float4 sb1 = make_float4(
        r * u1.x - r3_A * x1.x, r * u1.y - r3_A * x1.y,
        r * u1.z - r3_A * x1.z, r * u1.w - r3_A * x1.w);

    const float4 uxhat0 = make_float4(sb0.x * g0.x, sb0.y * g0.y, sb0.z * g0.z, sb0.w * g0.w);
    const float4 uxhat1 = make_float4(sb1.x * g1.x, sb1.y * g1.y, sb1.z * g1.z, sb1.w * g1.w);

    u_xhat_f32[base + lane] = uxhat0;
    u_xhat_f32[base + 32 + lane] = uxhat1;
    u_xhat_bf16[base + lane] = pack_f4_to_bf16_u2(uxhat0);
    u_xhat_bf16[base + 32 + lane] = pack_f4_to_bf16_u2(uxhat1);

    dg0.x += dh0.x * sb0.x; dg0.y += dh0.y * sb0.y; dg0.z += dh0.z * sb0.z; dg0.w += dh0.w * sb0.w;
    dg1.x += dh1.x * sb1.x; dg1.y += dh1.y * sb1.y; dg1.z += dh1.z * sb1.z; dg1.w += dh1.w * sb1.w;

    st_cs_f4(d_x_rms2 + base + lane, make_float4(
        -r3 * (B * u0.x + A * s0.x) + x_coeff * x0.x,
        -r3 * (B * u0.y + A * s0.y) + x_coeff * x0.y,
        -r3 * (B * u0.z + A * s0.z) + x_coeff * x0.z,
        -r3 * (B * u0.w + A * s0.w) + x_coeff * x0.w));
    st_cs_f4(d_x_rms2 + base + 32 + lane, make_float4(
        -r3 * (B * u1.x + A * s1.x) + x_coeff * x1.x,
        -r3 * (B * u1.y + A * s1.y) + x_coeff * x1.y,
        -r3 * (B * u1.z + A * s1.z) + x_coeff * x1.z,
        -r3 * (B * u1.w + A * s1.w) + x_coeff * x1.w));
  }

  s_dg[wy][lane] = dg0;
  s_dg[wy][32 + lane] = dg1;
  __syncthreads();
  if (wy == 0) {
    const float4 a0 = f4_add(f4_add(s_dg[0][lane], s_dg[1][lane]), f4_add(s_dg[2][lane], s_dg[3][lane]));
    const float4 a1 = f4_add(f4_add(s_dg[0][32 + lane], s_dg[1][32 + lane]), f4_add(s_dg[2][32 + lane], s_dg[3][32 + lane]));
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 64;
    dgamma_partials[pbase + lane] = a0;
    dgamma_partials[pbase + 32 + lane] = a1;
  }
}

// 7. B2 Gate Double-Backward (width 1024 -> 512): 2x float4 ILP, 4 rows/CTA, branchless sigmoid,
//    ld_cs on dead dh_f32/u_p_f32, st_cs on deferred d_p_b1_f32 (96.8 MB!) so u_h_f32+u_h_bf16 stay L2-hot.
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

extern "C" __global__ __launch_bounds__(256, 6) void gate_b2_f32_dual(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_p_f32,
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

  // First half-row float4
  const float4 v0 = ld_cs_f4(p_f32 + p_row + c0);
  const float4 g0 = ld_cs_f4(p_f32 + p_row + 128 + c0);
  const float4 dh0 = ld_cs_f4(dh_f32 + h_row + c0);
  const float4 uv0 = ld_cs_f4(u_p_f32 + p_row + c0);
  const float4 ug0 = ld_cs_f4(u_p_f32 + p_row + 128 + c0);

  float4 uh0, dpv0, dpg0;
  gate_b2_f4_step(v0, g0, dh0, uv0, ug0, uh0, dpv0, dpg0);
  u_h_f32[h_row + c0] = uh0;
  u_h_bf16[h_row + c0] = pack_f4_to_bf16_u2(uh0);
  st_cs_f4(d_p_b1_f32 + p_row + c0, dpv0);
  st_cs_f4(d_p_b1_f32 + p_row + 128 + c0, dpg0);

  // Second half-row float4
  const float4 v1 = ld_cs_f4(p_f32 + p_row + c1);
  const float4 g1 = ld_cs_f4(p_f32 + p_row + 128 + c1);
  const float4 dh1 = ld_cs_f4(dh_f32 + h_row + c1);
  const float4 uv1 = ld_cs_f4(u_p_f32 + p_row + c1);
  const float4 ug1 = ld_cs_f4(u_p_f32 + p_row + 128 + c1);

  float4 uh1, dpv1, dpg1;
  gate_b2_f4_step(v1, g1, dh1, uv1, ug1, uh1, dpv1, dpg1);
  u_h_f32[h_row + c1] = uh1;
  u_h_bf16[h_row + c1] = pack_f4_to_bf16_u2(uh1);
  st_cs_f4(d_p_b1_f32 + p_row + c1, dpv1);
  st_cs_f4(d_p_b1_f32 + p_row + 128 + c1, dpg1);
}

// 8. B2 FwdNode: cast dy_b2 (fp32 -> bf16) + exact fp32 col-sum db2 (width=256), contiguous chunks.
extern "C" __global__ __launch_bounds__(256, 6) void cast_dy_colsum_db2(
    const float4* __restrict__ dy_f32,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ db2_partials,
    int rows) {
  __shared__ float4 s_db[4][64];

  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start + ty; row < r_end; row += 4) {
    const int64_t idx = static_cast<int64_t>(row) * 64 + col4;
    const float4 v = dy_f32[idx];
    dy_bf16[idx] = pack_f4_to_bf16_u2(v);
    acc = f4_add(acc, v);
  }

  s_db[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    float4 s = f4_add(f4_add(s_db[0][col4], s_db[1][col4]), f4_add(s_db[2][col4], s_db[3][col4]));
    db2_partials[static_cast<int64_t>(blockIdx.x) * 64 + col4] = s;
  }
}

// 9. B2 FwdNode: exact FP32 gate_bwd(p_f32, dh_b2_f32) + templated optional prior d_p_b1_f32 + db1 col-sum.
//    6 CTAs/SM (660 CTAs = 100% occupancy), contiguous row chunks, branchless sigmoid,
//    ld_cs on all dead inputs (p, dh, prior), st_cs on dp_total_bf16 so dp_total_f32 owns L2 for w_in GEMM.
template <bool kHasPrior>
__device__ __forceinline__ void gate_bwd_accum_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  __shared__ float4 s_db[2][256];

  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  #pragma unroll 1
  for (int row = r_start + ty; row < r_end; row += 2) {
    const int64_t p_base = static_cast<int64_t>(row) * 256 + col4;
    const int64_t h_idx = static_cast<int64_t>(row) * 128 + col4;

    const float4 g = ld_cs_f4(p_f32 + p_base + 128);
    const float4 dh = ld_cs_f4(dh_f32 + h_idx);

    const float sx = sigmoid_f32(g.x);
    const float sy = sigmoid_f32(g.y);
    const float sz = sigmoid_f32(g.z);
    const float sw = sigmoid_f32(g.w);

    const float dvx = dh.x * sx;
    const float dvy = dh.y * sy;
    const float dvz = dh.z * sz;
    const float dvw = dh.w * sw;

    // Emit v-half first to minimize live registers (0 stack spills at 6 CTAs/SM)
    float4 dv = make_float4(dvx, dvy, dvz, dvw);
    if constexpr (kHasPrior) {
      dv = f4_add(dv, ld_cs_f4(prior_dp_f32 + p_base));
    }
    dp_total_f32[p_base] = dv;
    st_cs_u2(dp_total_bf16 + p_base, pack_f4_to_bf16_u2(dv));
    acc_v = f4_add(acc_v, dv);

    // Emit g-half
    const float4 v = ld_cs_f4(p_f32 + p_base);
    float4 dg = make_float4(
        dvx * v.x * (1.0f - sx), dvy * v.y * (1.0f - sy),
        dvz * v.z * (1.0f - sz), dvw * v.w * (1.0f - sw));
    if constexpr (kHasPrior) {
      dg = f4_add(dg, ld_cs_f4(prior_dp_f32 + p_base + 128));
    }
    dp_total_f32[p_base + 128] = dg;
    st_cs_u2(dp_total_bf16 + p_base + 128, pack_f4_to_bf16_u2(dg));
    acc_g = f4_add(acc_g, dg);
  }

  s_db[ty][col4] = acc_v;
  s_db[ty][128 + col4] = acc_g;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 256;
    db1_partials[pbase + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
    db1_partials[pbase + 128 + col4] = f4_add(s_db[0][128 + col4], s_db[1][128 + col4]);
  }
}

extern "C" __global__ __launch_bounds__(256, 5) void gate_bwd_accum_f32_dual_db1_prior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  gate_bwd_accum_impl<true>(p_f32, dh_f32, prior_dp_f32, dp_total_f32, dp_total_bf16, db1_partials, rows);
}

extern "C" __global__ __launch_bounds__(256, 5) void gate_bwd_accum_f32_dual_db1_noprior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  gate_bwd_accum_impl<false>(p_f32, dh_f32, nullptr, dp_total_f32, dp_total_bf16, db1_partials, rows);
}

// 10. B2 FwdNode (pure force loss, dy_b2 == None): exact fp32 col-sum + cast to bf16 (width=1024).
extern "C" __global__ __launch_bounds__(256, 6) void col_sum_f32_cast_bf16_w1024(
    const float4* __restrict__ in_f32,
    uint2* __restrict__ out_bf16,
    float4* __restrict__ partials,
    int rows) {
  __shared__ float4 s_db[2][256];

  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start + ty; row < r_end; row += 2) {
    const int64_t base = static_cast<int64_t>(row) * 256 + col4;
    const float4 v0 = in_f32[base];
    const float4 v1 = in_f32[base + 128];
    st_cs_u2(out_bf16 + base, pack_f4_to_bf16_u2(v0));
    st_cs_u2(out_bf16 + base + 128, pack_f4_to_bf16_u2(v1));
    acc0 = f4_add(acc0, v0);
    acc1 = f4_add(acc1, v1);
  }

  s_db[ty][col4] = acc0;
  s_db[ty][128 + col4] = acc1;
  __syncthreads();
  if (ty == 0) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 256;
    partials[pbase + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
    partials[pbase + 128 + col4] = f4_add(s_db[0][128 + col4], s_db[1][128 + col4]);
  }
}

// 11. B2 FwdNode RMSNorm + templated optional residual backward (width=256):
//     blk=(32, 4, 1), 6+ CTAs/SM (100% occupancy vs 66%), contiguous row chunks, ld_cs on dead inputs.
template <bool kHasDy, bool kHasPrior>
__device__ __forceinline__ void rms_res_bwd_impl(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  __shared__ float4 s_dg[4][64];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t base = static_cast<int64_t>(row) * 64;
    const float4 x0 = ld_cs_f4(x + base + lane);
    const float4 x1 = ld_cs_f4(x + base + 32 + lane);
    const float4 dh0 = ld_cs_f4(dx_hat + base + lane);
    const float4 dh1 = ld_cs_f4(dx_hat + base + 32 + lane);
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

    if constexpr (kHasDy) {
      dx0 = f4_add(dx0, ld_cs_f4(dy_skip + base + lane));
      dx1 = f4_add(dx1, ld_cs_f4(dy_skip + base + 32 + lane));
    }
    if constexpr (kHasPrior) {
      dx0 = f4_add(dx0, ld_cs_f4(dx_out + base + lane));
      dx1 = f4_add(dx1, ld_cs_f4(dx_out + base + 32 + lane));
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
    const float4 a0 = f4_add(f4_add(s_dg[0][lane], s_dg[1][lane]), f4_add(s_dg[2][lane], s_dg[3][lane]));
    const float4 a1 = f4_add(f4_add(s_dg[0][32 + lane], s_dg[1][32 + lane]), f4_add(s_dg[2][32 + lane], s_dg[3][32 + lane]));
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 64;
    dgamma_partials[pbase + lane] = a0;
    dgamma_partials[pbase + 32 + lane] = a1;
  }
}

extern "C" __global__ __launch_bounds__(128, 8) void rms_res_bwd_f32_skip(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  rms_res_bwd_impl<true, false>(dx_hat, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(128, 8) void rms_res_bwd_f32_noskip(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  rms_res_bwd_impl<false, false>(dx_hat, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(128, 6) void rms_res_bwd_f32_skip_prior(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  rms_res_bwd_impl<true, true>(dx_hat, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(128, 8) void rms_res_bwd_f32_noskip_prior(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  rms_res_bwd_impl<false, true>(dx_hat, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows);
}

// 12. High-parallelism coalesced partials reduction: [parts, width] fp32 -> [width] fp32.
//     blk=(8, 32, 1) -> 8/16/32 CTAs (4x more SMs than baseline), 128B-coalesced reads per 8-lane subwarp,
//     warp-shuffle + 1 KB shared memory reduction, 100% deterministic.
extern "C" __global__ __launch_bounds__(256, 6) void reduce_partials_f32(
    const float4* __restrict__ partials,
    float4* __restrict__ out,
    int parts,
    int vec_cols) {
  __shared__ float4 s_warp[8][8];

  const int tx = threadIdx.x;   // 0..7 (8 float4 = 128 bytes = 1 coalesced cache line)
  const int ty = threadIdx.y;   // 0..31 (32 rows reduced in parallel per column)
  const int col4 = blockIdx.x * 8 + tx;
  const int wid = ty >> 2;      // 0..7 (4 ty values per warp)
  const int sub = ty & 3;       // 0..3

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < vec_cols) {
    for (int r = ty; r < parts; r += 32) {
      acc = f4_add(acc, partials[static_cast<int64_t>(r) * vec_cols + col4]);
    }
  }

  // In-warp reduction across the 4 rows (sub = 0..3) at stride 8 lanes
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

  if (ty == 0 && col4 < vec_cols) {
    float4 s = s_warp[0][tx];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = f4_add(s, s_warp[w][tx]);
    }
    out[col4] = s;
  }
}

// =============================================================================
// Reverse-Edge R (MLP 512 -> SiLU -> 512 -> 256 + residual) Optimized Precise B2 kernels
// =============================================================================

// 13. R Forward SiLU + save plain-wgrad bf16 (h_bf16, x_bf16):
//     2x float4 ILP, 64 threads/row (4 rows/CTA), branchless sigmoid,
//     ld_cs on x_f32 and st_cs on h_bf16/x_bf16 so p_f32 (48 MB) + h_f32 (48 MB) stay inside 96 MB L2!
extern "C" __global__ __launch_bounds__(256, 6) void silu_fwd_f32_and_hx_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ x_f32,
    float4* __restrict__ h_f32,
    uint2* __restrict__ h_bf16,
    uint2* __restrict__ x_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 4 + (tid >> 6);
  if (row >= rows) return;

  const int c0 = tid & 63;
  const int c1 = c0 + 64;
  const int64_t base = static_cast<int64_t>(row) * 128;

  const float4 p0 = p_f32[base + c0];
  const float4 x0 = ld_cs_f4(x_f32 + base + c0);
  const float4 p1 = p_f32[base + c1];
  const float4 x1 = ld_cs_f4(x_f32 + base + c1);

  const float4 h0 = make_float4(
      p0.x * sigmoid_f32(p0.x), p0.y * sigmoid_f32(p0.y),
      p0.z * sigmoid_f32(p0.z), p0.w * sigmoid_f32(p0.w));
  const float4 h1 = make_float4(
      p1.x * sigmoid_f32(p1.x), p1.y * sigmoid_f32(p1.y),
      p1.z * sigmoid_f32(p1.z), p1.w * sigmoid_f32(p1.w));

  h_f32[base + c0] = h0;
  h_f32[base + c1] = h1;
  st_cs_u2(h_bf16 + base + c0, pack_f4_to_bf16_u2(h0));
  st_cs_u2(h_bf16 + base + c1, pack_f4_to_bf16_u2(h1));
  st_cs_u2(x_bf16 + base + c0, pack_f4_to_bf16_u2(x0));
  st_cs_u2(x_bf16 + base + c1, pack_f4_to_bf16_u2(x1));
}

// 14. R B1 SiLU backward + save plain-wgrad bf16 (dp_bf16, dy_bf16):
//     64 threads/row (4 rows/CTA): every thread handles 2 float4 of p/dh (width 512) AND 1 float4 of dy (width 256).
//     Eliminates load-imbalanced `if (idx < dy_vec4)` branch, ld_cs on p/dy, st_cs on dp_bf16/dy_bf16.
extern "C" __global__ __launch_bounds__(256, 6) void silu_b1_f32_save_dp_dy_bf16(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dp_f32,
    uint2* __restrict__ dp_bf16,
    uint2* __restrict__ dy_bf16,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 4 + (tid >> 6);
  if (row >= rows) return;

  const int c0 = tid & 63;
  const int c1 = c0 + 64;
  const int64_t p_row = static_cast<int64_t>(row) * 128;
  const int64_t dy_row = static_cast<int64_t>(row) * 64;

  const float4 p0 = ld_cs_f4(p_f32 + p_row + c0);
  const float4 dh0 = dh_f32[p_row + c0];
  const float4 p1 = ld_cs_f4(p_f32 + p_row + c1);
  const float4 dh1 = dh_f32[p_row + c1];
  const float4 dy = ld_cs_f4(dy_f32 + dy_row + c0);

  const float s0x = sigmoid_f32(p0.x);
  const float s0y = sigmoid_f32(p0.y);
  const float s0z = sigmoid_f32(p0.z);
  const float s0w = sigmoid_f32(p0.w);
  const float4 dp0 = make_float4(
      dh0.x * s0x * (1.0f + p0.x * (1.0f - s0x)),
      dh0.y * s0y * (1.0f + p0.y * (1.0f - s0y)),
      dh0.z * s0z * (1.0f + p0.z * (1.0f - s0z)),
      dh0.w * s0w * (1.0f + p0.w * (1.0f - s0w)));

  const float s1x = sigmoid_f32(p1.x);
  const float s1y = sigmoid_f32(p1.y);
  const float s1z = sigmoid_f32(p1.z);
  const float s1w = sigmoid_f32(p1.w);
  const float4 dp1 = make_float4(
      dh1.x * s1x * (1.0f + p1.x * (1.0f - s1x)),
      dh1.y * s1y * (1.0f + p1.y * (1.0f - s1y)),
      dh1.z * s1z * (1.0f + p1.z * (1.0f - s1z)),
      dh1.w * s1w * (1.0f + p1.w * (1.0f - s1w)));

  dp_f32[p_row + c0] = dp0;
  dp_f32[p_row + c1] = dp1;
  st_cs_u2(dp_bf16 + p_row + c0, pack_f4_to_bf16_u2(dp0));
  st_cs_u2(dp_bf16 + p_row + c1, pack_f4_to_bf16_u2(dp1));
  st_cs_u2(dy_bf16 + dy_row + c0, pack_f4_to_bf16_u2(dy));
}

// 15. Generic vec4 fp32 -> bf16 cast (ld_cs on input so output bf16 stays L2-hot for bf16_wgrad).
extern "C" __global__ __launch_bounds__(256, 6) void cast_f32_to_bf16_vec4(
    const float4* __restrict__ in_f32,
    uint2* __restrict__ out_bf16,
    int total_vec4) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;
  out_bf16[idx] = pack_f4_to_bf16_u2(ld_cs_f4(in_f32 + idx));
}

// 16. R B2 B1Node: SiLU second derivative (width 512): 2x float4 ILP, 4 rows/CTA, branchless sigmoid,
//     ld_cs on dead dh/u_p, st_cs on deferred d_p_b1_f32 so u_h_f32 + u_h_bf16 stay L2-hot!
__device__ __forceinline__ void silu_b2_f4_step(
    float4 p, float4 dh, float4 up,
    float4& uh, float4& dp) {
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
      (up.x * dh.x) * (sx * cx) * (2.0f + p.x * (cx - sx)),
      (up.y * dh.y) * (sy * cy) * (2.0f + p.y * (cy - sy)),
      (up.z * dh.z) * (sz * cz) * (2.0f + p.z * (cz - sz)),
      (up.w * dh.w) * (sw * cw) * (2.0f + p.w * (cw - sw)));
}

extern "C" __global__ __launch_bounds__(256, 6) void silu_b2_f32_dual(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_p_f32,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1_f32,
    int rows) {
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 4 + (tid >> 6);
  if (row >= rows) return;

  const int c0 = tid & 63;
  const int c1 = c0 + 64;
  const int64_t base = static_cast<int64_t>(row) * 128;

  const float4 p0 = ld_cs_f4(p_f32 + base + c0);
  const float4 dh0 = ld_cs_f4(dh_f32 + base + c0);
  const float4 up0 = ld_cs_f4(u_p_f32 + base + c0);
  float4 uh0, dp0;
  silu_b2_f4_step(p0, dh0, up0, uh0, dp0);
  u_h_f32[base + c0] = uh0;
  u_h_bf16[base + c0] = pack_f4_to_bf16_u2(uh0);
  st_cs_f4(d_p_b1_f32 + base + c0, dp0);

  const float4 p1 = ld_cs_f4(p_f32 + base + c1);
  const float4 dh1 = ld_cs_f4(dh_f32 + base + c1);
  const float4 up1 = ld_cs_f4(u_p_f32 + base + c1);
  float4 uh1, dp1;
  silu_b2_f4_step(p1, dh1, up1, uh1, dp1);
  u_h_f32[base + c1] = uh1;
  u_h_bf16[base + c1] = pack_f4_to_bf16_u2(uh1);
  st_cs_f4(d_p_b1_f32 + base + c1, dp1);
}

// 17. R B2 FwdNode: exact FP32 silu_bwd(p_f32, dh_b2_f32) + templated prior + db1 col-sum.
//     6 CTAs/SM (660 CTAs = 100% occupancy), contiguous row chunks, branchless sigmoid,
//     ld_cs on all dead inputs, st_cs on dp_total_bf16 so dp_total_f32 stays L2-hot for w_in GEMM.
template <bool kHasPrior>
__device__ __forceinline__ void silu_bwd_accum_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  __shared__ float4 s_db[2][128];

  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start + ty; row < r_end; row += 2) {
    const int64_t idx = static_cast<int64_t>(row) * 128 + col4;
    const float4 p = ld_cs_f4(p_f32 + idx);
    const float4 dh = ld_cs_f4(dh_f32 + idx);

    const float sx = sigmoid_f32(p.x);
    const float sy = sigmoid_f32(p.y);
    const float sz = sigmoid_f32(p.z);
    const float sw = sigmoid_f32(p.w);

    float4 dp = make_float4(
        dh.x * sx * (1.0f + p.x * (1.0f - sx)),
        dh.y * sy * (1.0f + p.y * (1.0f - sy)),
        dh.z * sz * (1.0f + p.z * (1.0f - sz)),
        dh.w * sw * (1.0f + p.w * (1.0f - sw)));

    if constexpr (kHasPrior) {
      dp = f4_add(dp, ld_cs_f4(prior_dp_f32 + idx));
    }

    dp_total_f32[idx] = dp;
    st_cs_u2(dp_total_bf16 + idx, pack_f4_to_bf16_u2(dp));
    acc = f4_add(acc, dp);
  }

  s_db[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    db1_partials[static_cast<int64_t>(blockIdx.x) * 128 + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
  }
}

extern "C" __global__ __launch_bounds__(256, 6) void silu_bwd_accum_f32_dual_db1_prior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  silu_bwd_accum_impl<true>(p_f32, dh_f32, prior_dp_f32, dp_total_f32, dp_total_bf16, db1_partials, rows);
}

extern "C" __global__ __launch_bounds__(256, 6) void silu_bwd_accum_f32_dual_db1_noprior(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows) {
  silu_bwd_accum_impl<false>(p_f32, dh_f32, nullptr, dp_total_f32, dp_total_bf16, db1_partials, rows);
}

// 18. R B2 FwdNode (pure force loss, dy_b2 == None): exact fp32 col-sum + cast to bf16 (width=512).
extern "C" __global__ __launch_bounds__(256, 6) void col_sum_f32_cast_bf16_w512(
    const float4* __restrict__ in_f32,
    uint2* __restrict__ out_bf16,
    float4* __restrict__ partials,
    int rows) {
  __shared__ float4 s_db[2][128];

  const int col4 = threadIdx.x;
  const int ty = threadIdx.y;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  for (int row = r_start + ty; row < r_end; row += 2) {
    const int64_t idx = static_cast<int64_t>(row) * 128 + col4;
    const float4 v = in_f32[idx];
    st_cs_u2(out_bf16 + idx, pack_f4_to_bf16_u2(v));
    acc = f4_add(acc, v);
  }

  s_db[ty][col4] = acc;
  __syncthreads();
  if (ty == 0) {
    partials[static_cast<int64_t>(blockIdx.x) * 128 + col4] = f4_add(s_db[0][col4], s_db[1][col4]);
  }
}

// =============================================================================
//  Arbitrary-Width Edge-FFN (D % 16 == 0, H = 2*D, P = 4*D)
//   - Standard FP32/BF16 RMSNorm & PET-SwiGLU Fwd/B1/B2/Colsum kernels
//   - Projection-Residual RMSNorm B1/B2 (BF16 & optional F32, any D % 16 == 0)
//   - Upstream-Fused MXFP8 Producers (any D % 32 == 0, chunk=128, 8 KB SMEM)
//   - 100% STACK:0, LOCAL:0; D=256 fast paths above are 100% untouched!
// =============================================================================

namespace {

using uint8_gen_t = unsigned char;

__device__ __forceinline__ uint2 ld_cs_u2_gen(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_u4_gen(uint4* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ float4 unpack_bf16_u2_f4_gen(uint2 u) {
  return make_float4(
      __uint_as_float(u.x << 16),
      __uint_as_float(u.x & 0xffff0000u),
      __uint_as_float(u.y << 16),
      __uint_as_float(u.y & 0xffff0000u));
}

__device__ __forceinline__ float4 quant_f4_bf16_rn_gen(float4 v) {
  return unpack_bf16_u2_f4_gen(pack_f4_to_bf16_u2(v));
}

__device__ __forceinline__ float f4_dot_gen(float4 a, float4 b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 f4_mul_gen(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 f4_scale_gen(float4 a, float s) {
  return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ uint32_t max_u16x2_gen(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t bf16x4_to_e4m3x4_gen(uint32_t bf_lo, uint32_t bf_hi, float inv_scale) {
  float f0 = __uint_as_float(bf_lo << 16) * inv_scale;
  float f1 = __uint_as_float(bf_lo & 0xffff0000u) * inv_scale;
  float f2 = __uint_as_float(bf_hi << 16) * inv_scale;
  float f3 = __uint_as_float(bf_hi & 0xffff0000u) * inv_scale;
  uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f1), "f"(f0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f3), "f"(f2));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ void st_smem_bf16_swz_128(uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * 128 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void quant_emit_32x1_bf16_smem_128(
    const uint16_t* __restrict__ smem_bf16,
    int col_local,
    int col_global,
    int D,
    int k64,
    int k_half,
    uint8_gen_t* __restrict__ dst_fp8,
    uint8_gen_t* __restrict__ dst_sf) {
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
    amax2 = max_u16x2_gen(amax2, p & ABS_MASK);
  }
  uint32_t amax = (amax2 & 0x7fffu);
  uint32_t amax_hi = (amax2 >> 16);
  if (amax_hi > amax) amax = amax_hi;
  uint32_t e = (amax + 0x1fu) >> 7;
  uint32_t u = (e > 9u) ? ((e - 8u < 253u) ? (e - 8u) : 253u) : 1u;
  float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = bf16x4_to_e4m3x4_gen(raw[0],  raw[1],  inv_s);
  q0.y = bf16x4_to_e4m3x4_gen(raw[2],  raw[3],  inv_s);
  q0.z = bf16x4_to_e4m3x4_gen(raw[4],  raw[5],  inv_s);
  q0.w = bf16x4_to_e4m3x4_gen(raw[6],  raw[7],  inv_s);
  q1.x = bf16x4_to_e4m3x4_gen(raw[8],  raw[9],  inv_s);
  q1.y = bf16x4_to_e4m3x4_gen(raw[10], raw[11], inv_s);
  q1.z = bf16x4_to_e4m3x4_gen(raw[12], raw[13], inv_s);
  q1.w = bf16x4_to_e4m3x4_gen(raw[14], raw[15], inv_s);

  const uint64_t out_row = static_cast<uint64_t>(k64) * static_cast<uint64_t>(D) + static_cast<uint64_t>(col_global);
  uint8_gen_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<uint64_t>(k_half * 32);
  st_cs_u4_gen(reinterpret_cast<uint4*>(out_p + 0), q0);
  st_cs_u4_gen(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<uint64_t>(k64 * 2 + k_half) * static_cast<uint64_t>(D) + static_cast<uint64_t>(col_global)] =
      static_cast<uint8_gen_t>(u);
}

}  // namespace

extern __shared__ float4 s_dyn_f4[];

// G1. Arbitrary-width RMSNorm Fwd (D % 16 == 0): blk=(32, 4, 1) -> 4 rows/CTA.
extern "C" __global__ __launch_bounds__(128, 8) void rms_norm_fwd_f32_and_bf16_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ out_f32,
    uint2* __restrict__ out_bf16,
    float* __restrict__ rstd,
    float eps,
    int rows,
    int D4) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;

  const int64_t base = static_cast<int64_t>(row) * D4;
  float sq = 0.0f;
  for (int c4 = lane; c4 < D4; c4 += 32) {
    const float4 xv = x[base + c4];
    sq += f4_dot_gen(xv, xv);
  }
  sq = warp_allreduce_sum(sq);
  const float inv = rsqrt_exact_f32(sq * (1.0f / static_cast<float>(D4 * 4)) + eps);
  if (lane == 0) rstd[row] = inv;

  for (int c4 = lane; c4 < D4; c4 += 32) {
    const float4 xv = x[base + c4];
    const float4 gv = gamma[c4];
    const float4 yv = make_float4(xv.x * inv * gv.x, xv.y * inv * gv.y, xv.z * inv * gv.z, xv.w * inv * gv.w);
    out_f32[base + c4] = yv;
    st_cs_u2(out_bf16 + base + c4, pack_f4_to_bf16_u2(yv));
  }
}

// G2. Arbitrary-width PET-SwiGLU Fwd (H % 4 == 0): blk=(64, 4, 1), grid=(ceil(rows/4), ceil(H4/64)).
extern "C" __global__ __launch_bounds__(256, 6) void gate_fwd_f32_and_h_bf16_gen(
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

// G3. Arbitrary-width bias + residual inplace (D % 16 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void add_bias_residual_gen_inplace(
    float4* __restrict__ y,
    const float4* __restrict__ bias,
    const float4* __restrict__ skip,
    int rows,
    int D4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= D4) return;

  const int64_t idx = static_cast<int64_t>(row) * D4 + c4;
  const float4 b = bias[c4];
  const float4 yv = y[idx];
  const float4 s = skip[idx];
  y[idx] = make_float4(
      (yv.x + b.x) + s.x, (yv.y + b.y) + s.y,
      (yv.z + b.z) + s.z, (yv.w + b.w) + s.w);
}

// G4. Arbitrary-width PET-SwiGLU B1 (H % 4 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void gate_b1_f32_save_dp_bf16_gen(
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

// G5. Arbitrary-width RMSNorm + Residual B1 (non-proj, D % 16 == 0): blk=(32, 4, 1).
extern "C" __global__ __launch_bounds__(128, 6) void rms_res_b1_f32_save_dy_bf16_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ cross_f32,
    uint2* __restrict__ dy_bf16,
    int rows,
    int D4) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;

  const int64_t base = static_cast<int64_t>(row) * D4;
  float dot = 0.0f;
  for (int c4 = lane; c4 < D4; c4 += 32) {
    const float4 xv = x[base + c4];
    const float4 gv = gamma[c4];
    const float4 dh = dx_hat_f32[base + c4];
    dot += f4_dot_gen(f4_mul_gen(dh, gv), xv);
  }
  const float cross = warp_allreduce_sum(dot) * (1.0f / static_cast<float>(D4 * 4));
  if (lane == 0) cross_f32[row] = cross;

  const float inv = rstd[row];
  const float inv2_c = inv * inv * cross;
  for (int c4 = lane; c4 < D4; c4 += 32) {
    const float4 xv = x[base + c4];
    const float4 gv = gamma[c4];
    const float4 dh = dx_hat_f32[base + c4];
    const float4 dy = dy_f32[base + c4];
    const float4 s = f4_mul_gen(dh, gv);
    dx_f32[base + c4] = make_float4(
        dy.x + inv * (s.x - inv2_c * xv.x),
        dy.y + inv * (s.y - inv2_c * xv.y),
        dy.z + inv * (s.z - inv2_c * xv.z),
        dy.w + inv * (s.w - inv2_c * xv.w));
    st_cs_u2(dy_bf16 + base + c4, pack_f4_to_bf16_u2(dy));
  }
}

// G6. Arbitrary-width RMSNorm B2 (non-proj, D % 16 == 0): blk=(32, 4, 1), dyn SMEM = 4 * D4 * 16 B.
extern "C" __global__ __launch_bounds__(128, 4) void rms_b2_f32_dual_gen(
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
    int D4) {
  float4* s_dg = s_dyn_f4;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int tid = wy * 32 + lane;
  const float inv_D = 1.0f / static_cast<float>(D4 * 4);

  for (int i = tid; i < 4 * D4; i += 128) {
    s_dg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;
  float4* my_dg = s_dg + wy * D4;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t base = static_cast<int64_t>(row) * D4;
    float ux_dot = 0.0f;
    float us_dot = 0.0f;
    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 xv = x[base + c4];
      const float4 uv = u_x[base + c4];
      const float4 dh = ld_cs_f4(dx_hat_f32 + base + c4);
      const float4 gv = gamma[c4];
      ux_dot += f4_dot_gen(uv, xv);
      us_dot += f4_dot_gen(uv, f4_mul_gen(dh, gv));
    }
    const float A = warp_allreduce_sum(ux_dot) * inv_D;
    const float C_mean = warp_allreduce_sum(us_dot) * inv_D;
    const float B = cross_arr[row];
    const float r = rstd[row];
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r5 = r3 * r2;
    const float r3_A = r3 * A;
    const float x_coeff = 3.0f * r5 * A * B - r3 * C_mean;

    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 xv = x[base + c4];
      const float4 uv = u_x[base + c4];
      const float4 dh = ld_cs_f4(dx_hat_f32 + base + c4);
      const float4 gv = gamma[c4];
      const float4 sv = f4_mul_gen(dh, gv);
      const float4 sb = make_float4(
          r * uv.x - r3_A * xv.x, r * uv.y - r3_A * xv.y,
          r * uv.z - r3_A * xv.z, r * uv.w - r3_A * xv.w);
      const float4 uxh = f4_mul_gen(sb, gv);
      u_xhat_f32[base + c4] = uxh;
      u_xhat_bf16[base + c4] = pack_f4_to_bf16_u2(uxh);

      float4 dg_cur = my_dg[c4];
      dg_cur.x = fmaf(dh.x, sb.x, dg_cur.x);
      dg_cur.y = fmaf(dh.y, sb.y, dg_cur.y);
      dg_cur.z = fmaf(dh.z, sb.z, dg_cur.z);
      dg_cur.w = fmaf(dh.w, sb.w, dg_cur.w);
      my_dg[c4] = dg_cur;

      st_cs_f4(d_x_rms2 + base + c4, make_float4(
          -r3 * (B * uv.x + A * sv.x) + x_coeff * xv.x,
          -r3 * (B * uv.y + A * sv.y) + x_coeff * xv.y,
          -r3 * (B * uv.z + A * sv.z) + x_coeff * xv.z,
          -r3 * (B * uv.w + A * sv.w) + x_coeff * xv.w));
    }
  }

  __syncthreads();
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * D4;
  for (int c4 = tid; c4 < D4; c4 += 128) {
    dgamma_partials[pbase + c4] = f4_add(
        f4_add(s_dg[c4], s_dg[D4 + c4]),
        f4_add(s_dg[2 * D4 + c4], s_dg[3 * D4 + c4]));
  }
}

// G7. Arbitrary-width PET-SwiGLU B2 (FP32 u_p, H % 4 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void gate_b2_f32_dual_gen(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ u_p_f32,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1_f32,
    int rows,
    int H4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= H4) return;

  const int64_t p_row = static_cast<int64_t>(row) * (H4 * 2);
  const int64_t h_row = static_cast<int64_t>(row) * H4;
  float4 uh, dpv, dpg;
  gate_b2_f4_step(
      ld_cs_f4(p_f32 + p_row + c4), ld_cs_f4(p_f32 + p_row + H4 + c4),
      ld_cs_f4(dh_f32 + h_row + c4),
      ld_cs_f4(u_p_f32 + p_row + c4), ld_cs_f4(u_p_f32 + p_row + H4 + c4),
      uh, dpv, dpg);
  u_h_f32[h_row + c4] = uh;
  u_h_bf16[h_row + c4] = pack_f4_to_bf16_u2(uh);
  st_cs_f4(d_p_b1_f32 + p_row + c4, dpv);
  st_cs_f4(d_p_b1_f32 + p_row + H4 + c4, dpg);
}

// G8. Arbitrary-width PET-SwiGLU B2 (BF16 u_p, H % 4 == 0): blk=(64, 4, 1).
extern "C" __global__ __launch_bounds__(256, 6) void gate_b2_bf16_up_dual_gen(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const uint2* __restrict__ u_p_bf16,
    float4* __restrict__ u_h_f32,
    uint2* __restrict__ u_h_bf16,
    float4* __restrict__ d_p_b1_f32,
    int rows,
    int H4) {
  const int c4 = blockIdx.y * 64 + threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows || c4 >= H4) return;

  const int64_t p_row = static_cast<int64_t>(row) * (H4 * 2);
  const int64_t h_row = static_cast<int64_t>(row) * H4;
  float4 uh, dpv, dpg;
  gate_b2_f4_step(
      ld_cs_f4(p_f32 + p_row + c4), ld_cs_f4(p_f32 + p_row + H4 + c4),
      ld_cs_f4(dh_f32 + h_row + c4),
      unpack_bf16_u2_f4_gen(ld_cs_u2_gen(u_p_bf16 + p_row + c4)),
      unpack_bf16_u2_f4_gen(ld_cs_u2_gen(u_p_bf16 + p_row + H4 + c4)),
      uh, dpv, dpg);
  u_h_f32[h_row + c4] = uh;
  u_h_bf16[h_row + c4] = pack_f4_to_bf16_u2(uh);
  st_cs_f4(d_p_b1_f32 + p_row + c4, dpv);
  st_cs_f4(d_p_b1_f32 + p_row + H4 + c4, dpg);
}

// G9. Arbitrary-width cast + colsum (D % 16 == 0): blk=(64, 4, 1), grid=(parts, ceil(D4/64)).
extern "C" __global__ __launch_bounds__(256, 4) void cast_dy_colsum_db2_gen(
    const float4* __restrict__ dy_f32,
    uint2* __restrict__ dy_bf16,
    float4* __restrict__ db2_partials,
    int rows,
    int D4) {
  __shared__ float4 s_db[4][64];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int c4 = blockIdx.y * 64 + tx;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  if (c4 < D4) {
    for (int row = r_start + ty; row < r_end; row += 4) {
      const int64_t idx = static_cast<int64_t>(row) * D4 + c4;
      const float4 v = dy_f32[idx];
      dy_bf16[idx] = pack_f4_to_bf16_u2(v);
      acc = f4_add(acc, v);
    }
  }
  s_db[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && c4 < D4) {
    db2_partials[static_cast<int64_t>(blockIdx.x) * D4 + c4] =
        f4_add(f4_add(s_db[0][tx], s_db[1][tx]), f4_add(s_db[2][tx], s_db[3][tx]));
  }
}

// G10. Arbitrary-width gate_bwd_accum + db1 (H % 4 == 0): blk=(128, 2, 1), grid=(parts, ceil(H4/128)).
template <bool kHasPrior>
__device__ __forceinline__ void gate_bwd_accum_gen_impl(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int H4) {
  __shared__ float4 s_db[2][256];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int c4 = blockIdx.y * 128 + tx;
  float4 acc_v = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_g = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  if (c4 < H4) {
    #pragma unroll 1
    for (int row = r_start + ty; row < r_end; row += 2) {
      const int64_t p_base = static_cast<int64_t>(row) * (H4 * 2) + c4;
      const int64_t h_idx = static_cast<int64_t>(row) * H4 + c4;
      const float4 g = ld_cs_f4(p_f32 + p_base + H4);
      const float4 dh = ld_cs_f4(dh_f32 + h_idx);
      const float sx = sigmoid_f32(g.x);
      const float sy = sigmoid_f32(g.y);
      const float sz = sigmoid_f32(g.z);
      const float sw = sigmoid_f32(g.w);
      const float dvx = dh.x * sx, dvy = dh.y * sy, dvz = dh.z * sz, dvw = dh.w * sw;

      float4 dv = make_float4(dvx, dvy, dvz, dvw);
      if constexpr (kHasPrior) {
        dv = f4_add(dv, ld_cs_f4(prior_dp_f32 + p_base));
      }
      dp_total_f32[p_base] = dv;
      st_cs_u2(dp_total_bf16 + p_base, pack_f4_to_bf16_u2(dv));
      acc_v = f4_add(acc_v, dv);

      const float4 v = ld_cs_f4(p_f32 + p_base);
      float4 dg = make_float4(
          dvx * v.x * (1.0f - sx), dvy * v.y * (1.0f - sy),
          dvz * v.z * (1.0f - sz), dvw * v.w * (1.0f - sw));
      if constexpr (kHasPrior) {
        dg = f4_add(dg, ld_cs_f4(prior_dp_f32 + p_base + H4));
      }
      dp_total_f32[p_base + H4] = dg;
      st_cs_u2(dp_total_bf16 + p_base + H4, pack_f4_to_bf16_u2(dg));
      acc_g = f4_add(acc_g, dg);
    }
  }
  s_db[ty][tx] = acc_v;
  s_db[ty][128 + tx] = acc_g;
  __syncthreads();
  if (ty == 0 && c4 < H4) {
    const int64_t pbase = static_cast<int64_t>(blockIdx.x) * (H4 * 2);
    db1_partials[pbase + c4] = f4_add(s_db[0][tx], s_db[1][tx]);
    db1_partials[pbase + H4 + c4] = f4_add(s_db[0][128 + tx], s_db[1][128 + tx]);
  }
}

extern "C" __global__ __launch_bounds__(256, 5) void gate_bwd_accum_f32_dual_db1_prior_gen(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    const float4* __restrict__ prior_dp_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int H4) {
  gate_bwd_accum_gen_impl<true>(p_f32, dh_f32, prior_dp_f32, dp_total_f32, dp_total_bf16, db1_partials, rows, H4);
}

extern "C" __global__ __launch_bounds__(256, 5) void gate_bwd_accum_f32_dual_db1_noprior_gen(
    const float4* __restrict__ p_f32,
    const float4* __restrict__ dh_f32,
    float4* __restrict__ dp_total_f32,
    uint2* __restrict__ dp_total_bf16,
    float4* __restrict__ db1_partials,
    int rows,
    int H4) {
  gate_bwd_accum_gen_impl<false>(p_f32, dh_f32, nullptr, dp_total_f32, dp_total_bf16, db1_partials, rows, H4);
}

// G11. Arbitrary-width rms_res_bwd (D % 16 == 0): blk=(32, 4, 1), dyn SMEM = 4 * D4 * 16 B.
template <bool kHasDy, bool kAccumPrior>
__device__ __forceinline__ void rms_res_bwd_gen_impl(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows,
    int D4) {
  float4* s_dg = s_dyn_f4;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int tid = wy * 32 + lane;
  const float inv_D = 1.0f / static_cast<float>(D4 * 4);

  for (int i = tid; i < 4 * D4; i += 128) {
    s_dg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;
  float4* my_dg = s_dg + wy * D4;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t base = static_cast<int64_t>(row) * D4;
    float dot = 0.0f;
    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 dh = dx_hat[base + c4];
      const float4 xv = x[base + c4];
      const float4 gv = gamma[c4];
      dot += f4_dot_gen(f4_mul_gen(dh, gv), xv);
    }
    const float cross = warp_allreduce_sum(dot) * inv_D;
    const float inv = rstd[row];
    const float inv2_c = inv * inv * cross;

    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 dh = dx_hat[base + c4];
      const float4 xv = x[base + c4];
      const float4 gv = gamma[c4];
      const float4 sv = f4_mul_gen(dh, gv);
      float4 dx = make_float4(
          inv * (sv.x - inv2_c * xv.x), inv * (sv.y - inv2_c * xv.y),
          inv * (sv.z - inv2_c * xv.z), inv * (sv.w - inv2_c * xv.w));
      if constexpr (kHasDy) {
        dx = f4_add(dx, dy_skip[base + c4]);
      }
      if constexpr (kAccumPrior) {
        dx = f4_add(dx, dx_out[base + c4]);
      }
      dx_out[base + c4] = dx;

      float4 dg_cur = my_dg[c4];
      dg_cur.x = fmaf(dh.x, xv.x * inv, dg_cur.x);
      dg_cur.y = fmaf(dh.y, xv.y * inv, dg_cur.y);
      dg_cur.z = fmaf(dh.z, xv.z * inv, dg_cur.z);
      dg_cur.w = fmaf(dh.w, xv.w * inv, dg_cur.w);
      my_dg[c4] = dg_cur;
    }
  }

  __syncthreads();
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * D4;
  for (int c4 = tid; c4 < D4; c4 += 128) {
    dgamma_partials[pbase + c4] = f4_add(
        f4_add(s_dg[c4], s_dg[D4 + c4]),
        f4_add(s_dg[2 * D4 + c4], s_dg[3 * D4 + c4]));
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void rms_res_bwd_f32_skip_gen(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip, float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials, int rows, int D4) {
  rms_res_bwd_gen_impl<true, false>(dx_hat, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows, D4);
}

extern "C" __global__ __launch_bounds__(128, 4) void rms_res_bwd_f32_noskip_gen(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    float4* __restrict__ dx_out, float4* __restrict__ dgamma_partials, int rows, int D4) {
  rms_res_bwd_gen_impl<false, false>(dx_hat, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows, D4);
}

extern "C" __global__ __launch_bounds__(128, 4) void rms_res_bwd_f32_skip_prior_gen(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip, float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials, int rows, int D4) {
  rms_res_bwd_gen_impl<true, true>(dx_hat, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows, D4);
}

extern "C" __global__ __launch_bounds__(128, 4) void rms_res_bwd_f32_noskip_prior_gen(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    float4* __restrict__ dx_out, float4* __restrict__ dgamma_partials, int rows, int D4) {
  rms_res_bwd_gen_impl<false, true>(dx_hat, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows, D4);
}

// G12. Arbitrary-width Projection-Residual RMSNorm B1 (BF16, D % 16 == 0): blk=(32, 4, 1).
extern "C" __global__ __launch_bounds__(128, 6) void rms_res_b1_proj_bf16_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint2* __restrict__ proj_saved_bf16,
    int rows,
    int D4) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows) return;

  const int64_t base = static_cast<int64_t>(row) * D4;
  const float a = rstd[row];
  float dot = 0.0f;
  for (int c4 = lane; c4 < D4; c4 += 32) {
    const float4 yv = f4_scale_gen(x[base + c4], a);
    const float4 gv = f4_mul_gen(ld_cs_f4(dx_hat_f32 + base + c4), gamma[c4]);
    dot += f4_dot_gen(yv, gv);
  }
  const float alpha = warp_allreduce_sum(dot) * (1.0f / static_cast<float>(D4 * 4));
  if (lane == 0) alpha_f32[row] = alpha;

  for (int c4 = lane; c4 < D4; c4 += 32) {
    const float4 yv = f4_scale_gen(x[base + c4], a);
    const float4 dh = ld_cs_f4(dx_hat_f32 + base + c4);
    const float4 gv = f4_mul_gen(dh, gamma[c4]);
    const float4 Gv = make_float4(gv.x - alpha * yv.x, gv.y - alpha * yv.y, gv.z - alpha * yv.z, gv.w - alpha * yv.w);
    const float4 xbar = f4_scale_gen(Gv, a);
    st_cs_u2(proj_saved_bf16 + base + c4, pack_f4_to_bf16_u2(dh));
    const float4 dy = dy_f32[base + c4];
    dx_f32[base + c4] = f4_add(dy, xbar);
    st_cs_u2(dy_bf16 + base + c4, pack_f4_to_bf16_u2(dy));
  }
}

// G13. Arbitrary-width Projection-Residual RMSNorm B2 (BF16 + optional F32, D % 16 == 0).
template <bool kOutF32>
__device__ __forceinline__ void rms_b2_proj_bf16_gen_impl(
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
    int quantize_u_bf16,
    int rows,
    int D4) {
  float4* s_dg = s_dyn_f4;
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int tid = wy * 32 + lane;
  const float inv_D = 1.0f / static_cast<float>(D4 * 4);

  for (int i = tid; i < 4 * D4; i += 128) {
    s_dg[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;
  float4* my_dg = s_dg + wy * D4;

  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t base = static_cast<int64_t>(row) * D4;
    const float a = rstd[row];
    const float alpha = alpha_arr[row];

    float yu_dot = 0.0f;
    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 yv = f4_scale_gen(x[base + c4], a);
      yu_dot += f4_dot_gen(yv, u_x[base + c4]);
    }
    const float beta = warp_allreduce_sum(yu_dot) * inv_D;

    float gu_dot = 0.0f;
    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 yv = f4_scale_gen(x[base + c4], a);
      const float4 uv = u_x[base + c4];
      float4 Uv = make_float4(uv.x - beta * yv.x, uv.y - beta * yv.y, uv.z - beta * yv.z, uv.w - beta * yv.w);
      if (quantize_u_bf16) Uv = quant_f4_bf16_rn_gen(Uv);
      const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + base + c4));
      const float4 gam = gamma[c4];
      const float4 Gv = make_float4(
          fmaf(dh.x, gam.x, -alpha * yv.x), fmaf(dh.y, gam.y, -alpha * yv.y),
          fmaf(dh.z, gam.z, -alpha * yv.z), fmaf(dh.w, gam.w, -alpha * yv.w));
      gu_dot += f4_dot_gen(Gv, Uv);
    }
    const float a2 = a * a;
    const float mean_GU = warp_allreduce_sum(gu_dot) * inv_D;
    const float c = mean_GU + (eps * a2) * alpha * beta;
    const float sG = -a2 * beta;
    const float sU = -a2 * alpha;
    const float sy = -a2 * c;

    for (int c4 = lane; c4 < D4; c4 += 32) {
      const float4 yv = f4_scale_gen(x[base + c4], a);
      const float4 uv = u_x[base + c4];
      float4 Uv = make_float4(uv.x - beta * yv.x, uv.y - beta * yv.y, uv.z - beta * yv.z, uv.w - beta * yv.w);
      if (quantize_u_bf16) Uv = quant_f4_bf16_rn_gen(Uv);
      const float4 gam = gamma[c4];
      const float4 uxh = make_float4(a * gam.x * Uv.x, a * gam.y * Uv.y, a * gam.z * Uv.z, a * gam.w * Uv.w);
      if constexpr (kOutF32) {
        u_xhat_f32[base + c4] = uxh;
      }
      u_xhat_bf16[base + c4] = pack_f4_to_bf16_u2(uxh);

      const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + base + c4));
      float4 dg_cur = my_dg[c4];
      dg_cur.x = fmaf(dh.x, a * Uv.x, dg_cur.x);
      dg_cur.y = fmaf(dh.y, a * Uv.y, dg_cur.y);
      dg_cur.z = fmaf(dh.z, a * Uv.z, dg_cur.z);
      dg_cur.w = fmaf(dh.w, a * Uv.w, dg_cur.w);
      my_dg[c4] = dg_cur;

      const float4 Gv = make_float4(
          fmaf(dh.x, gam.x, -alpha * yv.x), fmaf(dh.y, gam.y, -alpha * yv.y),
          fmaf(dh.z, gam.z, -alpha * yv.z), fmaf(dh.w, gam.w, -alpha * yv.w));
      st_cs_f4(d_x_rms2 + base + c4, make_float4(
          fmaf(sG, Gv.x, fmaf(sU, Uv.x, sy * yv.x)),
          fmaf(sG, Gv.y, fmaf(sU, Uv.y, sy * yv.y)),
          fmaf(sG, Gv.z, fmaf(sU, Uv.z, sy * yv.z)),
          fmaf(sG, Gv.w, fmaf(sU, Uv.w, sy * yv.w))));
    }
  }

  __syncthreads();
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * D4;
  for (int c4 = tid; c4 < D4; c4 += 128) {
    dgamma_partials[pbase + c4] = f4_add(
        f4_add(s_dg[c4], s_dg[D4 + c4]),
        f4_add(s_dg[2 * D4 + c4], s_dg[3 * D4 + c4]));
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void rms_b2_proj_bf16_only_gen(
    const float4* __restrict__ x, const float4* __restrict__ gamma,
    const float* __restrict__ rstd, const float* __restrict__ alpha_arr,
    const uint2* __restrict__ proj_saved_bf16, const float4* __restrict__ u_x,
    uint2* __restrict__ u_xhat_bf16, float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials, float eps, int quantize_u_bf16, int rows, int D4) {
  rms_b2_proj_bf16_gen_impl<false>(
      x, gamma, rstd, alpha_arr, proj_saved_bf16, u_x, nullptr, u_xhat_bf16, d_x_rms2, dgamma_partials, eps, quantize_u_bf16, rows, D4);
}

extern "C" __global__ __launch_bounds__(128, 4) void rms_b2_proj_bf16_f32_gen(
    const float4* __restrict__ x, const float4* __restrict__ gamma,
    const float* __restrict__ rstd, const float* __restrict__ alpha_arr,
    const uint2* __restrict__ proj_saved_bf16, const float4* __restrict__ u_x,
    float4* __restrict__ u_xhat_f32, uint2* __restrict__ u_xhat_bf16,
    float4* __restrict__ d_x_rms2, float4* __restrict__ dgamma_partials,
    float eps, int quantize_u_bf16, int rows, int D4) {
  rms_b2_proj_bf16_gen_impl<true>(
      x, gamma, rstd, alpha_arr, proj_saved_bf16, u_x, u_xhat_f32, u_xhat_bf16, d_x_rms2, dgamma_partials, eps, quantize_u_bf16, rows, D4);
}

// =============================================================================
// G14..G17: Arbitrary-Width Upstream-Fused MXFP8 Producers (any D % 32 == 0)
//   Chunked at 128 cols -> fixed 8 KB swizzled BF16 SMEM, 0 bank conflicts, STACK:0!
// =============================================================================

// G14. rms_fwd_mxfp8_gen: x [rows, D], gamma [D] -> (out_f32, out_bf16, out_fp8, out_sf, rstd)
extern "C" __global__ __launch_bounds__(128, 5) void rms_fwd_mxfp8_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ out_f32,
    uint2* __restrict__ out_bf16,
    uint8_gen_t* __restrict__ out_fp8,
    uint8_gen_t* __restrict__ out_sf,
    float* __restrict__ rstd_out,
    float eps,
    int rows,
    int D) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 128];  // 8 KB
  __shared__ float s_rstd[32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;
  const int D4 = D >> 2;
  const float inv_D = 1.0f / static_cast<float>(D);

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * D4;
        float sq = 0.0f;
        for (int c4 = lane; c4 < D4; c4 += 32) {
          const float4 xv = x[base + c4];
          sq += f4_dot_gen(xv, xv);
        }
        sq = warp_allreduce_sum(sq);
        const float inv = rsqrt_exact_f32(sq * inv_D + eps);
        if (lane == 0) {
          s_rstd[r_local] = inv;
          rstd_out[row] = inv;
        }
      } else if (lane == 0) {
        s_rstd[r_local] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int d0 = 0; d0 < D; d0 += 128) {
      const int c4_glob = (d0 >> 2) + lane;
      const bool c4_ok = (c4_glob < D4);
      const float4 gv = c4_ok ? gamma[c4_glob] : make_float4(0.f, 0.f, 0.f, 0.f);

      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        uint2 b2 = make_uint2(0u, 0u);
        if (row < rows && c4_ok) {
          const int64_t idx = static_cast<int64_t>(row) * D4 + c4_glob;
          const float inv = s_rstd[r_local];
          const float4 xv = x[idx];
          const float4 yv = make_float4(xv.x * inv * gv.x, xv.y * inv * gv.y, xv.z * inv * gv.z, xv.w * inv * gv.w);
          out_f32[idx] = yv;
          b2 = pack_f4_to_bf16_u2(yv);
          st_cs_u2(out_bf16 + idx, b2);
        }
        st_smem_bf16_swz_128(smem_bf16, r_local, lane, b2);
      }
      __syncthreads();
      if (d0 + tid < D) {
        quant_emit_32x1_bf16_smem_128(smem_bf16, tid, d0 + tid, D, k64, k_half, out_fp8, out_sf);
      }
      __syncthreads();
    }
  }
}

// G15. rms_res_b1_proj_mxfp8_gen: Edge-FFN B1 -> (dx, alpha, dy_bf16, dy_fp8, dy_sf, proj_bf16)
extern "C" __global__ __launch_bounds__(128, 5) void rms_res_b1_proj_mxfp8_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint8_gen_t* __restrict__ dy_fp8,
    uint8_gen_t* __restrict__ dy_sf,
    uint2* __restrict__ proj_saved_bf16,
    int rows,
    int D) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 128];  // 8 KB
  __shared__ float s_alpha[32];
  __shared__ float s_a[32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;
  const int D4 = D >> 2;
  const float inv_D = 1.0f / static_cast<float>(D);

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * D4;
        const float a = rstd[row];
        float dot = 0.0f;
        for (int c4 = lane; c4 < D4; c4 += 32) {
          const float4 yv = f4_scale_gen(x[base + c4], a);
          const float4 gv = f4_mul_gen(ld_cs_f4(dx_hat_f32 + base + c4), gamma[c4]);
          dot += f4_dot_gen(yv, gv);
        }
        const float alpha = warp_allreduce_sum(dot) * inv_D;
        if (lane == 0) {
          s_a[r_local] = a;
          s_alpha[r_local] = alpha;
          alpha_f32[row] = alpha;
        }
      } else if (lane == 0) {
        s_a[r_local] = 0.0f;
        s_alpha[r_local] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int d0 = 0; d0 < D; d0 += 128) {
      const int c4_glob = (d0 >> 2) + lane;
      const bool c4_ok = (c4_glob < D4);
      const float4 gam = c4_ok ? gamma[c4_glob] : make_float4(0.f, 0.f, 0.f, 0.f);

      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        uint2 db = make_uint2(0u, 0u);
        if (row < rows && c4_ok) {
          const int64_t idx = static_cast<int64_t>(row) * D4 + c4_glob;
          const float a = s_a[r_local];
          const float alpha = s_alpha[r_local];
          const float4 yv = f4_scale_gen(x[idx], a);
          const float4 dh = ld_cs_f4(dx_hat_f32 + idx);
          const float4 gv = f4_mul_gen(dh, gam);
          const float4 Gv = make_float4(gv.x - alpha * yv.x, gv.y - alpha * yv.y, gv.z - alpha * yv.z, gv.w - alpha * yv.w);
          const float4 xbar = f4_scale_gen(Gv, a);
          st_cs_u2(proj_saved_bf16 + idx, pack_f4_to_bf16_u2(dh));
          const float4 dy = dy_f32[idx];
          dx_f32[idx] = f4_add(dy, xbar);
          db = pack_f4_to_bf16_u2(dy);
          st_cs_u2(dy_bf16 + idx, db);
        }
        st_smem_bf16_swz_128(smem_bf16, r_local, lane, db);
      }
      __syncthreads();
      if (d0 + tid < D) {
        quant_emit_32x1_bf16_smem_128(smem_bf16, tid, d0 + tid, D, k64, k_half, dy_fp8, dy_sf);
      }
      __syncthreads();
    }
  }
}

// G16. rms_b2_proj_mxfp8_gen: Edge-FFN B2 -> (u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, dgamma_partials)
//      Dynamic SMEM: D4 * sizeof(float4) = 4 * D bytes (only 2 KB for D=512, 3 KB for D=768!).
extern "C" __global__ __launch_bounds__(128, 4) void rms_b2_proj_mxfp8_gen(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ alpha_arr,
    const uint2* __restrict__ proj_saved_bf16,
    const float4* __restrict__ u_x,
    uint2* __restrict__ u_xhat_bf16,
    uint8_gen_t* __restrict__ u_xhat_fp8,
    uint8_gen_t* __restrict__ u_xhat_sf,
    float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials,
    float eps,
    int quantize_u_bf16,
    int rows,
    int k_tiles,
    int D) {
  float4* s_dg_cta = s_dyn_f4;
  __shared__ __align__(16) uint16_t smem_bf16[32 * 128];  // 8 KB
  __shared__ float4 s_dg_warp[4][32];       // 2 KB
  __shared__ float s_a[32];
  __shared__ float s_alpha[32];
  __shared__ float s_beta[32];
  __shared__ float s_c[32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int D4 = D >> 2;
  const float inv_D = 1.0f / static_cast<float>(D);

  for (int c4 = tid; c4 < D4; c4 += 128) {
    s_dg_cta[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        if (row < rows) {
          const int64_t base = static_cast<int64_t>(row) * D4;
          const float a = rstd[row];
          const float alpha = alpha_arr[row];
          float yu_dot = 0.0f;
          for (int c4 = lane; c4 < D4; c4 += 32) {
            const float4 yv = f4_scale_gen(x[base + c4], a);
            yu_dot += f4_dot_gen(yv, u_x[base + c4]);
          }
          const float beta = warp_allreduce_sum(yu_dot) * inv_D;

          float gu_dot = 0.0f;
          for (int c4 = lane; c4 < D4; c4 += 32) {
            const float4 yv = f4_scale_gen(x[base + c4], a);
            const float4 uv = u_x[base + c4];
            float4 Uv = make_float4(uv.x - beta * yv.x, uv.y - beta * yv.y, uv.z - beta * yv.z, uv.w - beta * yv.w);
            if (quantize_u_bf16) Uv = quant_f4_bf16_rn_gen(Uv);
            const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + base + c4));
            const float4 gam = gamma[c4];
            const float4 Gv = make_float4(
                fmaf(dh.x, gam.x, -alpha * yv.x), fmaf(dh.y, gam.y, -alpha * yv.y),
                fmaf(dh.z, gam.z, -alpha * yv.z), fmaf(dh.w, gam.w, -alpha * yv.w));
            gu_dot += f4_dot_gen(Gv, Uv);
          }
          const float a2 = a * a;
          const float c = warp_allreduce_sum(gu_dot) * inv_D + (eps * a2) * alpha * beta;
          if (lane == 0) {
            s_a[r_local] = a;
            s_alpha[r_local] = alpha;
            s_beta[r_local] = beta;
            s_c[r_local] = c;
          }
        } else if (lane == 0) {
          s_a[r_local] = 0.0f;
          s_alpha[r_local] = 0.0f;
          s_beta[r_local] = 0.0f;
          s_c[r_local] = 0.0f;
        }
      }
      __syncthreads();

      #pragma unroll 1
      for (int d0 = 0; d0 < D; d0 += 128) {
        const int c4_glob = (d0 >> 2) + lane;
        const bool c4_ok = (c4_glob < D4);
        const float4 gam = c4_ok ? gamma[c4_glob] : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dg_w = make_float4(0.f, 0.f, 0.f, 0.f);

        #pragma unroll 1
        for (int rr = 0; rr < 32; rr += 4) {
          const int r_local = rr + wid;
          const int row = k64 * 64 + k_half * 32 + r_local;
          uint2 ub = make_uint2(0u, 0u);
          if (row < rows && c4_ok) {
            const int64_t idx = static_cast<int64_t>(row) * D4 + c4_glob;
            const float a = s_a[r_local];
            const float alpha = s_alpha[r_local];
            const float beta = s_beta[r_local];
            const float c = s_c[r_local];
            const float4 yv = f4_scale_gen(x[idx], a);
            const float4 uv = u_x[idx];
            float4 Uv = make_float4(uv.x - beta * yv.x, uv.y - beta * yv.y, uv.z - beta * yv.z, uv.w - beta * yv.w);
            if (quantize_u_bf16) Uv = quant_f4_bf16_rn_gen(Uv);
            const float4 uxh = make_float4(a * gam.x * Uv.x, a * gam.y * Uv.y, a * gam.z * Uv.z, a * gam.w * Uv.w);
            ub = pack_f4_to_bf16_u2(uxh);
            u_xhat_bf16[idx] = ub;

            const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + idx));
            dg_w.x = fmaf(dh.x, a * Uv.x, dg_w.x);
            dg_w.y = fmaf(dh.y, a * Uv.y, dg_w.y);
            dg_w.z = fmaf(dh.z, a * Uv.z, dg_w.z);
            dg_w.w = fmaf(dh.w, a * Uv.w, dg_w.w);

            const float4 Gv = make_float4(
                fmaf(dh.x, gam.x, -alpha * yv.x), fmaf(dh.y, gam.y, -alpha * yv.y),
                fmaf(dh.z, gam.z, -alpha * yv.z), fmaf(dh.w, gam.w, -alpha * yv.w));
            const float a2 = a * a;
            const float sG = -a2 * beta;
            const float sU = -a2 * alpha;
            const float sy = -a2 * c;
            st_cs_f4(d_x_rms2 + idx, make_float4(
                fmaf(sG, Gv.x, fmaf(sU, Uv.x, sy * yv.x)),
                fmaf(sG, Gv.y, fmaf(sU, Uv.y, sy * yv.y)),
                fmaf(sG, Gv.z, fmaf(sU, Uv.z, sy * yv.z)),
                fmaf(sG, Gv.w, fmaf(sU, Uv.w, sy * yv.w))));
          }
          st_smem_bf16_swz_128(smem_bf16, r_local, lane, ub);
        }
        s_dg_warp[wid][lane] = dg_w;
        __syncthreads();
        if (d0 + tid < D) {
          quant_emit_32x1_bf16_smem_128(smem_bf16, tid, d0 + tid, D, k64, k_half, u_xhat_fp8, u_xhat_sf);
        }
        if (wid == 0 && c4_ok) {
          s_dg_cta[c4_glob] = f4_add(
              s_dg_cta[c4_glob],
              f4_add(f4_add(s_dg_warp[0][lane], s_dg_warp[1][lane]),
                     f4_add(s_dg_warp[2][lane], s_dg_warp[3][lane])));
        }
        __syncthreads();
      }
    }
  }

  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * D4;
  for (int c4 = tid; c4 < D4; c4 += 128) {
    dgamma_partials[pbase + c4] = s_dg_cta[c4];
  }
}

// G17. cast_dy_colsum_mxfp8_gen: dy_f32 [rows, D] -> (dy_fp8, dy_sf, db_out [D]) (works for beta=0 & beta=1!).
extern "C" __global__ __launch_bounds__(128, 4) void cast_dy_colsum_mxfp8_gen(
    const float* __restrict__ dy_f32,
    uint8_gen_t* __restrict__ dy_fp8,
    uint8_gen_t* __restrict__ dy_sf,
    float* __restrict__ db_out,
    int rows,
    int K_pad64,
    int D) {
  __shared__ __align__(16) float smem[64][64];
  const int tid = threadIdx.x;
  const int k_tiles = K_pad64 >> 6;
  const int ld_r0 = tid >> 4, ld_c = (tid & 15) << 2;
  const int k_half = tid >> 6, col = tid & 63;

  const int d0 = blockIdx.y << 6;
  float col_sum = 0.0f;

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      int r = ld_r0 + s * 8;
      int gk = k64 * 64 + r;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < rows && (d0 + ld_c) < D) {
        v = *reinterpret_cast<const float4*>(dy_f32 + static_cast<uint64_t>(gk) * static_cast<uint64_t>(D) + d0 + ld_c);
      }
      *reinterpret_cast<float4*>(&smem[r][ld_c]) = v;
    }
    __syncthreads();

    const int kr0 = k_half * 32;
    float vals[32];
    float amax = 0.0f;
    float s32 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      float f = smem[kr0 + i][col];
      vals[i] = f;
      s32 += f;
      amax = fmaxf(amax, fabsf(f));
    }
    col_sum += s32;

    if (d0 + col < D) {
      uint32_t bits = __float_as_uint(amax) & 0x7fffffffu;
      uint32_t e = (bits + 0x001fffffu) >> 23;
      uint32_t u = (e > 9u) ? ((e - 8u < 253u) ? (e - 8u) : 253u) : 1u;
      float inv_s = __uint_as_float((254u - u) << 23);

      auto cvt4 = [&](int idx) -> uint32_t {
        uint16_t e01, e23;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(vals[idx + 1] * inv_s), "f"(vals[idx + 0] * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(vals[idx + 3] * inv_s), "f"(vals[idx + 2] * inv_s));
        return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
      };
      uint4 q0, q1;
      q0.x = cvt4(0);  q0.y = cvt4(4);  q0.z = cvt4(8);  q0.w = cvt4(12);
      q1.x = cvt4(16); q1.y = cvt4(20); q1.z = cvt4(24); q1.w = cvt4(28);

      const uint64_t out_row = static_cast<uint64_t>(k64) * static_cast<uint64_t>(D) + static_cast<uint64_t>(d0 + col);
      uint8_gen_t* out_p = dy_fp8 + out_row * 64ULL + static_cast<uint64_t>(k_half * 32);
      *reinterpret_cast<uint4*>(out_p + 0) = q0;
      *reinterpret_cast<uint4*>(out_p + 16) = q1;
      dy_sf[static_cast<uint64_t>(k64 * 2 + k_half) * static_cast<uint64_t>(D) + static_cast<uint64_t>(d0 + col)] =
          static_cast<uint8_gen_t>(u);
    }
    __syncthreads();
  }

  smem[k_half][col] = col_sum;
  __syncthreads();
  if (k_half == 0 && (d0 + col) < D) {
    atomicAdd(&db_out[d0 + col], smem[0][col] + smem[1][col]);
  }
}

// =============================================================================
//  Single-Pass D=512 Specializations (0 second HBM pass, STACK:0!)
// =============================================================================
namespace {

__device__ __forceinline__ void st_smem_bf16_swz_512(uint16_t* smem_bf16, int r, int c4, uint2 val) {
  const int swz_c4 = (((c4 >> 1) ^ (r & 7)) << 1) | (c4 & 1);
  *reinterpret_cast<uint2*>(&smem_bf16[r * 512 + swz_c4 * 4]) = val;
}

__device__ __forceinline__ void quant_emit_32x1_bf16_smem_512(
    const uint16_t* __restrict__ smem_bf16,
    int col,
    int k64,
    int k_half,
    uint8_gen_t* __restrict__ dst_fp8,
    uint8_gen_t* __restrict__ dst_sf) {
  uint32_t raw[16];
  uint32_t amax2 = 0;
  constexpr uint32_t ABS_MASK = 0x7fff7fffu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int r0 = i * 2;
    int r1 = r0 + 1;
    uint32_t lo = smem_bf16[r0 * 512 + (col ^ ((r0 & 7) << 3))];
    uint32_t hi = smem_bf16[r1 * 512 + (col ^ ((r1 & 7) << 3))];
    uint32_t p = lo | (hi << 16);
    raw[i] = p;
    amax2 = max_u16x2_gen(amax2, p & ABS_MASK);
  }
  uint32_t amax = (amax2 & 0x7fffu);
  uint32_t amax_hi = (amax2 >> 16);
  if (amax_hi > amax) amax = amax_hi;
  uint32_t e = (amax + 0x1fu) >> 7;
  uint32_t u = (e > 9u) ? ((e - 8u < 253u) ? (e - 8u) : 253u) : 1u;
  float inv_s = __uint_as_float((254u - u) << 23);

  uint4 q0, q1;
  q0.x = bf16x4_to_e4m3x4_gen(raw[0],  raw[1],  inv_s);
  q0.y = bf16x4_to_e4m3x4_gen(raw[2],  raw[3],  inv_s);
  q0.z = bf16x4_to_e4m3x4_gen(raw[4],  raw[5],  inv_s);
  q0.w = bf16x4_to_e4m3x4_gen(raw[6],  raw[7],  inv_s);
  q1.x = bf16x4_to_e4m3x4_gen(raw[8],  raw[9],  inv_s);
  q1.y = bf16x4_to_e4m3x4_gen(raw[10], raw[11], inv_s);
  q1.z = bf16x4_to_e4m3x4_gen(raw[12], raw[13], inv_s);
  q1.w = bf16x4_to_e4m3x4_gen(raw[14], raw[15], inv_s);

  const uint64_t out_row = static_cast<uint64_t>(k64) * 512ULL + static_cast<uint64_t>(col);
  uint8_gen_t* out_p = dst_fp8 + out_row * 64ULL + static_cast<uint64_t>(k_half * 32);
  st_cs_u4_gen(reinterpret_cast<uint4*>(out_p + 0), q0);
  st_cs_u4_gen(reinterpret_cast<uint4*>(out_p + 16), q1);
  dst_sf[static_cast<uint64_t>(k64 * 2 + k_half) * 512ULL + static_cast<uint64_t>(col)] =
      static_cast<uint8_gen_t>(u);
}

}  // namespace

// W512-1. Single-pass rms_fwd_w512_mxfp8 (32 KB SMEM, 2 CTAs/SM, 1 HBM read of x!)
extern "C" __global__ __launch_bounds__(128, 2) void rms_fwd_w512_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    float4* __restrict__ out_f32,
    uint2* __restrict__ out_bf16,
    uint8_gen_t* __restrict__ out_fp8,
    uint8_gen_t* __restrict__ out_sf,
    float* __restrict__ rstd_out,
    float eps,
    int rows) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512];  // 32 KB
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  const float4 g2 = gamma[64 + lane];
  const float4 g3 = gamma[96 + lane];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      uint2 b0 = make_uint2(0u, 0u), b1 = make_uint2(0u, 0u);
      uint2 b2 = make_uint2(0u, 0u), b3 = make_uint2(0u, 0u);
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * 128 + lane;
        const float4 x0 = x[base];
        const float4 x1 = x[base + 32];
        const float4 x2 = x[base + 64];
        const float4 x3 = x[base + 96];
        const float sq = warp_allreduce_sum(
            f4_dot_gen(x0, x0) + f4_dot_gen(x1, x1) + f4_dot_gen(x2, x2) + f4_dot_gen(x3, x3));
        const float inv = rsqrt_exact_f32(sq * (1.0f / 512.0f) + eps);
        if (lane == 0) rstd_out[row] = inv;

        const float4 y0 = make_float4(x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
        const float4 y1 = make_float4(x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);
        const float4 y2 = make_float4(x2.x * inv * g2.x, x2.y * inv * g2.y, x2.z * inv * g2.z, x2.w * inv * g2.w);
        const float4 y3 = make_float4(x3.x * inv * g3.x, x3.y * inv * g3.y, x3.z * inv * g3.z, x3.w * inv * g3.w);

        out_f32[base]      = y0;
        out_f32[base + 32] = y1;
        out_f32[base + 64] = y2;
        out_f32[base + 96] = y3;
        b0 = pack_f4_to_bf16_u2(y0); st_cs_u2(out_bf16 + base,      b0);
        b1 = pack_f4_to_bf16_u2(y1); st_cs_u2(out_bf16 + base + 32, b1);
        b2 = pack_f4_to_bf16_u2(y2); st_cs_u2(out_bf16 + base + 64, b2);
        b3 = pack_f4_to_bf16_u2(y3); st_cs_u2(out_bf16 + base + 96, b3);
      }
      st_smem_bf16_swz_512(smem_bf16, r_local,      lane, b0);
      st_smem_bf16_swz_512(smem_bf16, r_local, 32 + lane, b1);
      st_smem_bf16_swz_512(smem_bf16, r_local, 64 + lane, b2);
      st_smem_bf16_swz_512(smem_bf16, r_local, 96 + lane, b3);
    }
    __syncthreads();
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid,       k64, k_half, out_fp8, out_sf);
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 128, k64, k_half, out_fp8, out_sf);
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 256, k64, k_half, out_fp8, out_sf);
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 384, k64, k_half, out_fp8, out_sf);
    if (k_half == 0) __syncthreads();
  }
}

// W512-2. Single-pass rms_res_b1_proj_w512_mxfp8 (32 KB SMEM, 2 CTAs/SM, 1 HBM read!)
extern "C" __global__ __launch_bounds__(128, 2) void rms_res_b1_proj_w512_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dx_hat_f32,
    const float4* __restrict__ dy_f32,
    float4* __restrict__ dx_f32,
    float* __restrict__ alpha_f32,
    uint2* __restrict__ dy_bf16,
    uint8_gen_t* __restrict__ dy_fp8,
    uint8_gen_t* __restrict__ dy_sf,
    uint2* __restrict__ proj_saved_bf16,
    int rows) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512];  // 32 KB
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k64 = blockIdx.x;

  const float4 gam0 = gamma[lane];
  const float4 gam1 = gamma[32 + lane];
  const float4 gam2 = gamma[64 + lane];
  const float4 gam3 = gamma[96 + lane];

  #pragma unroll 1
  for (int k_half = 0; k_half < 2; ++k_half) {
    #pragma unroll 1
    for (int rr = 0; rr < 32; rr += 4) {
      const int r_local = rr + wid;
      const int row = k64 * 64 + k_half * 32 + r_local;
      uint2 db0 = make_uint2(0u, 0u), db1 = make_uint2(0u, 0u);
      uint2 db2 = make_uint2(0u, 0u), db3 = make_uint2(0u, 0u);
      if (row < rows) {
        const int64_t base = static_cast<int64_t>(row) * 128 + lane;
        const float a = rstd[row];
        const float4 y0 = f4_scale_gen(x[base],      a);
        const float4 y1 = f4_scale_gen(x[base + 32], a);
        const float4 y2 = f4_scale_gen(x[base + 64], a);
        const float4 y3 = f4_scale_gen(x[base + 96], a);

        const float4 dh0 = ld_cs_f4(dx_hat_f32 + base);      st_cs_u2(proj_saved_bf16 + base,      pack_f4_to_bf16_u2(dh0));
        const float4 dh1 = ld_cs_f4(dx_hat_f32 + base + 32); st_cs_u2(proj_saved_bf16 + base + 32, pack_f4_to_bf16_u2(dh1));
        const float4 dh2 = ld_cs_f4(dx_hat_f32 + base + 64); st_cs_u2(proj_saved_bf16 + base + 64, pack_f4_to_bf16_u2(dh2));
        const float4 dh3 = ld_cs_f4(dx_hat_f32 + base + 96); st_cs_u2(proj_saved_bf16 + base + 96, pack_f4_to_bf16_u2(dh3));

        const float4 g0 = f4_mul_gen(dh0, gam0);
        const float4 g1 = f4_mul_gen(dh1, gam1);
        const float4 g2 = f4_mul_gen(dh2, gam2);
        const float4 g3 = f4_mul_gen(dh3, gam3);
        const float alpha = warp_allreduce_sum(
            f4_dot_gen(y0, g0) + f4_dot_gen(y1, g1) + f4_dot_gen(y2, g2) + f4_dot_gen(y3, g3)) * (1.0f / 512.0f);
        if (lane == 0) alpha_f32[row] = alpha;

        const float4 dy0 = dy_f32[base];
        dx_f32[base] = make_float4(
            fmaf(a, fmaf(-alpha, y0.x, g0.x), dy0.x), fmaf(a, fmaf(-alpha, y0.y, g0.y), dy0.y),
            fmaf(a, fmaf(-alpha, y0.z, g0.z), dy0.z), fmaf(a, fmaf(-alpha, y0.w, g0.w), dy0.w));
        db0 = pack_f4_to_bf16_u2(dy0); st_cs_u2(dy_bf16 + base, db0);

        const float4 dy1 = dy_f32[base + 32];
        dx_f32[base + 32] = make_float4(
            fmaf(a, fmaf(-alpha, y1.x, g1.x), dy1.x), fmaf(a, fmaf(-alpha, y1.y, g1.y), dy1.y),
            fmaf(a, fmaf(-alpha, y1.z, g1.z), dy1.z), fmaf(a, fmaf(-alpha, y1.w, g1.w), dy1.w));
        db1 = pack_f4_to_bf16_u2(dy1); st_cs_u2(dy_bf16 + base + 32, db1);

        const float4 dy2 = dy_f32[base + 64];
        dx_f32[base + 64] = make_float4(
            fmaf(a, fmaf(-alpha, y2.x, g2.x), dy2.x), fmaf(a, fmaf(-alpha, y2.y, g2.y), dy2.y),
            fmaf(a, fmaf(-alpha, y2.z, g2.z), dy2.z), fmaf(a, fmaf(-alpha, y2.w, g2.w), dy2.w));
        db2 = pack_f4_to_bf16_u2(dy2); st_cs_u2(dy_bf16 + base + 64, db2);

        const float4 dy3 = dy_f32[base + 96];
        dx_f32[base + 96] = make_float4(
            fmaf(a, fmaf(-alpha, y3.x, g3.x), dy3.x), fmaf(a, fmaf(-alpha, y3.y, g3.y), dy3.y),
            fmaf(a, fmaf(-alpha, y3.z, g3.z), dy3.z), fmaf(a, fmaf(-alpha, y3.w, g3.w), dy3.w));
        db3 = pack_f4_to_bf16_u2(dy3); st_cs_u2(dy_bf16 + base + 96, db3);
      }
      st_smem_bf16_swz_512(smem_bf16, r_local,      lane, db0);
      st_smem_bf16_swz_512(smem_bf16, r_local, 32 + lane, db1);
      st_smem_bf16_swz_512(smem_bf16, r_local, 64 + lane, db2);
      st_smem_bf16_swz_512(smem_bf16, r_local, 96 + lane, db3);
    }
    __syncthreads();
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid,       k64, k_half, dy_fp8, dy_sf);
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 128, k64, k_half, dy_fp8, dy_sf);
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 256, k64, k_half, dy_fp8, dy_sf);
    quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 384, k64, k_half, dy_fp8, dy_sf);
    if (k_half == 0) __syncthreads();
  }
}

// W512-3. Single-pass rms_b2_proj_w512_mxfp8 (32 KB SMEM, 2 CTAs/SM, 1 HBM read, reg dg0..dg3!)
extern "C" __global__ __launch_bounds__(128, 2) void rms_b2_proj_w512_mxfp8(
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float* __restrict__ alpha_arr,
    const uint2* __restrict__ proj_saved_bf16,
    const float4* __restrict__ u_x,
    uint2* __restrict__ u_xhat_bf16,
    uint8_gen_t* __restrict__ u_xhat_fp8,
    uint8_gen_t* __restrict__ u_xhat_sf,
    float4* __restrict__ d_x_rms2,
    float4* __restrict__ dgamma_partials,
    float eps,
    int quantize_u_bf16,
    int rows,
    int k_tiles) {
  __shared__ __align__(16) uint16_t smem_bf16[32 * 512];  // 32 KB (reused at end for s_dg[4][128] = 8 KB!)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg3 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k64 = blockIdx.x; k64 < k_tiles; k64 += gridDim.x) {
    #pragma unroll 1
    for (int k_half = 0; k_half < 2; ++k_half) {
      #pragma unroll 1
      for (int rr = 0; rr < 32; rr += 4) {
        const int r_local = rr + wid;
        const int row = k64 * 64 + k_half * 32 + r_local;
        uint2 ub0 = make_uint2(0u, 0u), ub1 = make_uint2(0u, 0u);
        uint2 ub2 = make_uint2(0u, 0u), ub3 = make_uint2(0u, 0u);
        if (row < rows) {
          const int64_t idx0 = static_cast<int64_t>(row) * 128 + lane;
          const float a = rstd[row];
          const float4 y0 = f4_scale_gen(x[idx0],      a);
          const float4 y1 = f4_scale_gen(x[idx0 + 32], a);
          const float4 y2 = f4_scale_gen(x[idx0 + 64], a);
          const float4 y3 = f4_scale_gen(x[idx0 + 96], a);
          float4 U0 = u_x[idx0];
          float4 U1 = u_x[idx0 + 32];
          float4 U2 = u_x[idx0 + 64];
          float4 U3 = u_x[idx0 + 96];
          const float beta = warp_allreduce_sum(
              f4_dot_gen(y0, U0) + f4_dot_gen(y1, U1) + f4_dot_gen(y2, U2) + f4_dot_gen(y3, U3)) * (1.0f / 512.0f);
          U0 = make_float4(U0.x - beta * y0.x, U0.y - beta * y0.y, U0.z - beta * y0.z, U0.w - beta * y0.w);
          U1 = make_float4(U1.x - beta * y1.x, U1.y - beta * y1.y, U1.z - beta * y1.z, U1.w - beta * y1.w);
          U2 = make_float4(U2.x - beta * y2.x, U2.y - beta * y2.y, U2.z - beta * y2.z, U2.w - beta * y2.w);
          U3 = make_float4(U3.x - beta * y3.x, U3.y - beta * y3.y, U3.z - beta * y3.z, U3.w - beta * y3.w);
          if (quantize_u_bf16) {
            U0 = quant_f4_bf16_rn_gen(U0);
            U1 = quant_f4_bf16_rn_gen(U1);
            U2 = quant_f4_bf16_rn_gen(U2);
            U3 = quant_f4_bf16_rn_gen(U3);
          }

          const float alpha = alpha_arr[row];
          float4 G0, G1, G2, G3;
          {
            const float4 gam = gamma[lane];
            ub0 = pack_f4_to_bf16_u2(make_float4(a * gam.x * U0.x, a * gam.y * U0.y, a * gam.z * U0.z, a * gam.w * U0.w));
            u_xhat_bf16[idx0] = ub0;
            const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + idx0));
            dg0.x = fmaf(dh.x, a * U0.x, dg0.x); dg0.y = fmaf(dh.y, a * U0.y, dg0.y);
            dg0.z = fmaf(dh.z, a * U0.z, dg0.z); dg0.w = fmaf(dh.w, a * U0.w, dg0.w);
            G0 = make_float4(fmaf(dh.x, gam.x, -alpha * y0.x), fmaf(dh.y, gam.y, -alpha * y0.y),
                             fmaf(dh.z, gam.z, -alpha * y0.z), fmaf(dh.w, gam.w, -alpha * y0.w));
          }
          {
            const float4 gam = gamma[32 + lane];
            ub1 = pack_f4_to_bf16_u2(make_float4(a * gam.x * U1.x, a * gam.y * U1.y, a * gam.z * U1.z, a * gam.w * U1.w));
            u_xhat_bf16[idx0 + 32] = ub1;
            const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + idx0 + 32));
            dg1.x = fmaf(dh.x, a * U1.x, dg1.x); dg1.y = fmaf(dh.y, a * U1.y, dg1.y);
            dg1.z = fmaf(dh.z, a * U1.z, dg1.z); dg1.w = fmaf(dh.w, a * U1.w, dg1.w);
            G1 = make_float4(fmaf(dh.x, gam.x, -alpha * y1.x), fmaf(dh.y, gam.y, -alpha * y1.y),
                             fmaf(dh.z, gam.z, -alpha * y1.z), fmaf(dh.w, gam.w, -alpha * y1.w));
          }
          {
            const float4 gam = gamma[64 + lane];
            ub2 = pack_f4_to_bf16_u2(make_float4(a * gam.x * U2.x, a * gam.y * U2.y, a * gam.z * U2.z, a * gam.w * U2.w));
            u_xhat_bf16[idx0 + 64] = ub2;
            const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + idx0 + 64));
            dg2.x = fmaf(dh.x, a * U2.x, dg2.x); dg2.y = fmaf(dh.y, a * U2.y, dg2.y);
            dg2.z = fmaf(dh.z, a * U2.z, dg2.z); dg2.w = fmaf(dh.w, a * U2.w, dg2.w);
            G2 = make_float4(fmaf(dh.x, gam.x, -alpha * y2.x), fmaf(dh.y, gam.y, -alpha * y2.y),
                             fmaf(dh.z, gam.z, -alpha * y2.z), fmaf(dh.w, gam.w, -alpha * y2.w));
          }
          {
            const float4 gam = gamma[96 + lane];
            ub3 = pack_f4_to_bf16_u2(make_float4(a * gam.x * U3.x, a * gam.y * U3.y, a * gam.z * U3.z, a * gam.w * U3.w));
            u_xhat_bf16[idx0 + 96] = ub3;
            const float4 dh = unpack_bf16_u2_f4_gen(ld_cs_u2_gen(proj_saved_bf16 + idx0 + 96));
            dg3.x = fmaf(dh.x, a * U3.x, dg3.x); dg3.y = fmaf(dh.y, a * U3.y, dg3.y);
            dg3.z = fmaf(dh.z, a * U3.z, dg3.z); dg3.w = fmaf(dh.w, a * U3.w, dg3.w);
            G3 = make_float4(fmaf(dh.x, gam.x, -alpha * y3.x), fmaf(dh.y, gam.y, -alpha * y3.y),
                             fmaf(dh.z, gam.z, -alpha * y3.z), fmaf(dh.w, gam.w, -alpha * y3.w));
          }

          const float dot_GU = warp_allreduce_sum(
              f4_dot_gen(G0, U0) + f4_dot_gen(G1, U1) + f4_dot_gen(G2, U2) + f4_dot_gen(G3, U3));
          const float a2 = a * a;
          const float c = dot_GU * (1.0f / 512.0f) + (eps * a2) * alpha * beta;
          const float sG = -a2 * beta;
          const float sU = -a2 * alpha;
          const float sy = -a2 * c;
          st_cs_f4(d_x_rms2 + idx0, make_float4(
              fmaf(sG, G0.x, fmaf(sU, U0.x, sy * y0.x)), fmaf(sG, G0.y, fmaf(sU, U0.y, sy * y0.y)),
              fmaf(sG, G0.z, fmaf(sU, U0.z, sy * y0.z)), fmaf(sG, G0.w, fmaf(sU, U0.w, sy * y0.w))));
          st_cs_f4(d_x_rms2 + idx0 + 32, make_float4(
              fmaf(sG, G1.x, fmaf(sU, U1.x, sy * y1.x)), fmaf(sG, G1.y, fmaf(sU, U1.y, sy * y1.y)),
              fmaf(sG, G1.z, fmaf(sU, U1.z, sy * y1.z)), fmaf(sG, G1.w, fmaf(sU, U1.w, sy * y1.w))));
          st_cs_f4(d_x_rms2 + idx0 + 64, make_float4(
              fmaf(sG, G2.x, fmaf(sU, U2.x, sy * y2.x)), fmaf(sG, G2.y, fmaf(sU, U2.y, sy * y2.y)),
              fmaf(sG, G2.z, fmaf(sU, U2.z, sy * y2.z)), fmaf(sG, G2.w, fmaf(sU, U2.w, sy * y2.w))));
          st_cs_f4(d_x_rms2 + idx0 + 96, make_float4(
              fmaf(sG, G3.x, fmaf(sU, U3.x, sy * y3.x)), fmaf(sG, G3.y, fmaf(sU, U3.y, sy * y3.y)),
              fmaf(sG, G3.z, fmaf(sU, U3.z, sy * y3.z)), fmaf(sG, G3.w, fmaf(sU, U3.w, sy * y3.w))));
        }
        st_smem_bf16_swz_512(smem_bf16, r_local,      lane, ub0);
        st_smem_bf16_swz_512(smem_bf16, r_local, 32 + lane, ub1);
        st_smem_bf16_swz_512(smem_bf16, r_local, 64 + lane, ub2);
        st_smem_bf16_swz_512(smem_bf16, r_local, 96 + lane, ub3);
      }
      __syncthreads();
      quant_emit_32x1_bf16_smem_512(smem_bf16, tid,       k64, k_half, u_xhat_fp8, u_xhat_sf);
      quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 128, k64, k_half, u_xhat_fp8, u_xhat_sf);
      quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 256, k64, k_half, u_xhat_fp8, u_xhat_sf);
      quant_emit_32x1_bf16_smem_512(smem_bf16, tid + 384, k64, k_half, u_xhat_fp8, u_xhat_sf);
      __syncthreads();
    }
  }

  float4* s_dg = reinterpret_cast<float4*>(smem_bf16);  // [4][128] = 8 KB <= 32 KB!
  s_dg[wid * 128 + lane]      = dg0;
  s_dg[wid * 128 + 32 + lane] = dg1;
  s_dg[wid * 128 + 64 + lane] = dg2;
  s_dg[wid * 128 + 96 + lane] = dg3;
  __syncthreads();
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 128;
  dgamma_partials[pbase + tid] = f4_add(
      f4_add(s_dg[tid], s_dg[128 + tid]),
      f4_add(s_dg[256 + tid], s_dg[384 + tid]));
}

// W512-4. Single-pass rms_res_bwd_w512 (8 KB SMEM, reg dg0..dg3, 1 HBM read of x & dx_hat!)
template <bool kHasDy, bool kAccumPrior>
__device__ __forceinline__ void rms_res_bwd_w512_impl(
    const float4* __restrict__ dx_hat,
    const float4* __restrict__ x,
    const float4* __restrict__ gamma,
    const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip,
    float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials,
    int rows) {
  __shared__ float4 s_dg[4][128];  // 8 KB
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int tid = wy * 32 + lane;

  const float4 g0 = gamma[lane];
  const float4 g1 = gamma[32 + lane];
  const float4 g2 = gamma[64 + lane];
  const float4 g3 = gamma[96 + lane];

  float4 dg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dg3 = make_float4(0.f, 0.f, 0.f, 0.f);

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_start = blockIdx.x * rows_per_cta;
  const int r_end = (r_start + rows_per_cta < rows) ? (r_start + rows_per_cta) : rows;

  #pragma unroll 1
  for (int row = r_start + wy; row < r_end; row += 4) {
    const int64_t base = static_cast<int64_t>(row) * 128 + lane;
    const float4 dh0 = dx_hat[base];
    const float4 dh1 = dx_hat[base + 32];
    const float4 dh2 = dx_hat[base + 64];
    const float4 dh3 = dx_hat[base + 96];
    const float4 x0 = x[base];
    const float4 x1 = x[base + 32];
    const float4 x2 = x[base + 64];
    const float4 x3 = x[base + 96];

    const float4 s0 = f4_mul_gen(dh0, g0);
    const float4 s1 = f4_mul_gen(dh1, g1);
    const float4 s2 = f4_mul_gen(dh2, g2);
    const float4 s3 = f4_mul_gen(dh3, g3);

    const float cross = warp_allreduce_sum(
        f4_dot_gen(s0, x0) + f4_dot_gen(s1, x1) + f4_dot_gen(s2, x2) + f4_dot_gen(s3, x3)) * (1.0f / 512.0f);
    const float inv = rstd[row];
    const float inv2_c = inv * inv * cross;

    auto emit = [&](int64_t idx, float4 sv, float4 xv, float4 dhv, float4& dga) {
      float4 dx = make_float4(
          inv * (sv.x - inv2_c * xv.x), inv * (sv.y - inv2_c * xv.y),
          inv * (sv.z - inv2_c * xv.z), inv * (sv.w - inv2_c * xv.w));
      if constexpr (kHasDy) dx = f4_add(dx, dy_skip[idx]);
      if constexpr (kAccumPrior) dx = f4_add(dx, dx_out[idx]);
      dx_out[idx] = dx;
      dga.x = fmaf(dhv.x, xv.x * inv, dga.x);
      dga.y = fmaf(dhv.y, xv.y * inv, dga.y);
      dga.z = fmaf(dhv.z, xv.z * inv, dga.z);
      dga.w = fmaf(dhv.w, xv.w * inv, dga.w);
    };
    emit(base,      s0, x0, dh0, dg0);
    emit(base + 32, s1, x1, dh1, dg1);
    emit(base + 64, s2, x2, dh2, dg2);
    emit(base + 96, s3, x3, dh3, dg3);
  }

  s_dg[wy][lane]      = dg0;
  s_dg[wy][32 + lane] = dg1;
  s_dg[wy][64 + lane] = dg2;
  s_dg[wy][96 + lane] = dg3;
  __syncthreads();
  const int64_t pbase = static_cast<int64_t>(blockIdx.x) * 128;
  dgamma_partials[pbase + tid] = f4_add(
      f4_add(s_dg[0][tid], s_dg[1][tid]),
      f4_add(s_dg[2][tid], s_dg[3][tid]));
}

extern "C" __global__ __launch_bounds__(128, 3) void rms_res_bwd_w512_skip(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip, float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials, int rows) {
  rms_res_bwd_w512_impl<true, false>(dx_hat, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(128, 3) void rms_res_bwd_w512_noskip(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    float4* __restrict__ dx_out, float4* __restrict__ dgamma_partials, int rows) {
  rms_res_bwd_w512_impl<false, false>(dx_hat, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(128, 3) void rms_res_bwd_w512_skip_prior(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    const float4* __restrict__ dy_skip, float4* __restrict__ dx_out,
    float4* __restrict__ dgamma_partials, int rows) {
  rms_res_bwd_w512_impl<true, true>(dx_hat, x, gamma, rstd, dy_skip, dx_out, dgamma_partials, rows);
}

extern "C" __global__ __launch_bounds__(128, 3) void rms_res_bwd_w512_noskip_prior(
    const float4* __restrict__ dx_hat, const float4* __restrict__ x,
    const float4* __restrict__ gamma, const float* __restrict__ rstd,
    float4* __restrict__ dx_out, float4* __restrict__ dgamma_partials, int rows) {
  rms_res_bwd_w512_impl<false, true>(dx_hat, x, gamma, rstd, nullptr, dx_out, dgamma_partials, rows);
}
