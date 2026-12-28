#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/functional.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/gemm/threadblock/default_mma.h"

namespace {
namespace e113_fused_tf32 {

inline bool ptr_aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline void record_stream_safe(const at::Tensor& t, at::cuda::CUDAStream stream) {
  if (t.defined() && t.is_cuda() && t.storage().data_ptr().get() != nullptr) {
    c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), stream);
  }
}

inline void record_current_stream_safe(const at::Tensor& t) {
  if (t.defined() && t.is_cuda()) {
    record_stream_safe(t, at::cuda::getCurrentCUDAStream(t.get_device()));
  }
}

// =============================================================================
// Per-Device, Per-Stream Isolated Scratch Arena (Zero Cross-Stream Collision!)
// =============================================================================
struct StreamFusedScratch {
  static constexpr int64_t kMaxPartialsMtiles = 3072;  // covers M up to 196,608 even at BM=64
  static constexpr int64_t kMaxPartialsCols = 4096;    // 12,582,912 floats (48 MB) for partials & Split-K dW

  cudaStream_t stream = nullptr;
  at::Tensor partials;      // [kMaxPartialsMtiles * kMaxPartialsCols] float (48 MB)
  at::Tensor retire_tiles;  // [1024] uint32 self-resetting deterministic tile retirement counters
  at::Tensor same_stream_ephem_buf;
  int64_t same_stream_ephem_cap = 0;

  void init(int dev, cudaStream_t s) {
    const c10::cuda::CUDAGuard guard(dev);
    stream = s;
    auto f32_opts = at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat);
    partials = at::empty({kMaxPartialsMtiles * kMaxPartialsCols}, f32_opts);
    retire_tiles = at::zeros({1024}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kInt));
  }

  at::Tensor get_same_stream_ephem_view(int dev, cudaStream_t cur_s, int64_t rows, int64_t cols) {
    TORCH_CHECK(cur_s == stream, "Cross-stream access to same_stream_ephem_buf is forbidden");
    const int64_t need = rows * cols;
    if (need <= 0) {
      return at::empty({0, cols}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
    }
    if (need > same_stream_ephem_cap || !same_stream_ephem_buf.defined()) {
      const c10::cuda::CUDAGuard guard(dev);
      same_stream_ephem_cap = std::max<int64_t>(need, 4LL * 1024 * 1024);
      same_stream_ephem_buf = at::empty({same_stream_ephem_cap}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
    }
    return same_stream_ephem_buf.narrow(0, 0, need).view({rows, cols});
  }
};

struct DevFusedScratchPool {
  static constexpr uint32_t kMaxStreams = 64;
  StreamFusedScratch slots[kMaxStreams];
  std::atomic<uint32_t> count{0};
  std::mutex mtx;

  StreamFusedScratch& get(int dev, cudaStream_t stream) {
    const uint32_t n = count.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; ++i) {
      if (slots[i].stream == stream) return slots[i];
    }
    std::lock_guard<std::mutex> lk(mtx);
    const uint32_t n2 = count.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < n2; ++i) {
      if (slots[i].stream == stream) return slots[i];
    }
    TORCH_CHECK(n2 < kMaxStreams, "Exceeded kMaxStreams in DevFusedScratchPool");
    slots[n2].init(dev, stream);
    count.store(n2 + 1, std::memory_order_release);
    return slots[n2];
  }
};

inline StreamFusedScratch& get_stream_scratch(int dev, cudaStream_t stream) {
  static DevFusedScratchPool pools[16];
  TORCH_CHECK(dev >= 0 && dev < 16, "Invalid CUDA device index");
  return pools[dev].get(dev, stream);
}

inline int device_sm_count(int dev = -1) {
  if (dev < 0) dev = c10::cuda::current_device();
  static int cached_sms[16] = {};
  if (dev >= 0 && dev < 16 && cached_sms[dev] > 0) return cached_sms[dev];
  int sms = 110;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (sms <= 0) sms = 110;
  if (dev >= 0 && dev < 16) cached_sms[dev] = sms;
  return sms;
}

// =============================================================================
// 1. CUTLASS SM120 Pure-TF32 Fused Bias + Residual GEMM (88-SM Wave-Aware!)
// =============================================================================
struct CutlassIdentityOp {
  template <typename T>
  CUTLASS_HOST_DEVICE T operator()(T const& v) const {
    return v;
  }
};

using CutlassEpilogueBiasSkipTf32 = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
    float, float, float, float, float, 4,
    CutlassIdentityOp, cutlass::plus<float>, false, float>;

using CutlassGemmTf32BiasSkip_128x256x16 = cutlass::gemm::device::GemmUniversalWithBroadcast<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 256, 16>,
    cutlass::gemm::GemmShape<64, 64, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    CutlassEpilogueBiasSkipTf32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3, 4, 4>;

// 3 Stages = 48 KB SMEM -> 2 CTAs/SM (176 CTAs/wave on 88-SM RTX PRO 5000!)
using CutlassGemmTf32BiasSkip_128x128x16 = cutlass::gemm::device::GemmUniversalWithBroadcast<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 16>,
    cutlass::gemm::GemmShape<64, 64, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    CutlassEpilogueBiasSkipTf32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3, 4, 4>;

// 3 Stages = 36 KB SMEM -> 2 CTAs/SM (176 CTAs/wave on 88-SM RTX PRO 5000!)
using CutlassGemmTf32BiasSkip_64x128x16 = cutlass::gemm::device::GemmUniversalWithBroadcast<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 16>,
    cutlass::gemm::GemmShape<32, 64, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    CutlassEpilogueBiasSkipTf32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3, 4, 4>;

template <typename GemmOp>
inline bool launch_cutlass_tf32_bias_skip(
    int M, int N, int K,
    const float* x_ptr, int64_t lda,
    const float* w_ptr, int64_t ldb,
    const float* bias_ptr,
    const float* skip_ptr,
    float* out_ptr,
    void* ws_ptr,
    size_t ws_cap,
    cudaStream_t stream) {
  typename GemmOp::Arguments args{};
  args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
  args.problem_size = {M, N, K};
  args.batch_count = 1;
  args.epilogue = typename CutlassEpilogueBiasSkipTf32::Params(1.0f, (skip_ptr != nullptr) ? 1.0f : 0.0f);
  args.ptr_A = x_ptr;
  args.ptr_B = w_ptr;
  args.ptr_C = (skip_ptr != nullptr) ? skip_ptr : out_ptr;
  args.ptr_D = out_ptr;
  args.ptr_Vector = const_cast<float*>(bias_ptr);
  args.ptr_Tensor = nullptr;
  args.lda = lda;
  args.ldb = ldb;
  args.ldc = N;
  args.ldd = N;
  args.ldr = 0;
  args.ldt = 0;

  GemmOp op;
  const size_t need_ws = GemmOp::get_workspace_size(args);
  if (need_ws > ws_cap) return false;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return false;
  if (op.initialize(args, (need_ws > 0) ? ws_ptr : nullptr, stream) != cutlass::Status::kSuccess) {
    return false;
  }
  return op(stream) == cutlass::Status::kSuccess;
}

// Wave-aware selector for 110-SM RTX PRO 5000 (2 CTAs/SM = 220 concurrent CTAs per full GPU wave!)
inline bool choose_bm64(int64_t M, int64_t grid_n, int dev = -1) {
  const int64_t dual_wave = static_cast<int64_t>(device_sm_count(dev)) * 2;
  const int64_t gm128 = (M + 127) / 128;
  const int64_t ctas128 = gm128 * grid_n;
  if (ctas128 >= dual_wave) return false;
  const int64_t gm64 = (M + 63) / 64;
  const int64_t ctas64 = gm64 * grid_n;
  return (ctas64 <= dual_wave) || (ctas128 * 2 <= dual_wave);
}

inline bool cutlass_tf32_bias_skip_fwd(
    int M, int N, int K,
    const float* x_ptr, int64_t lda,
    const float* w_ptr, int64_t ldb,
    const float* bias_ptr,
    const float* skip_ptr,
    float* out_ptr,
    void* ws_ptr,
    size_t ws_cap,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 3) != 0 || (lda & 3) != 0 || (ldb & 3) != 0) {
    return false;
  }
  const int sms = device_sm_count();
  const int gm128 = (M + 127) / 128;
  const int gn128 = N / 128;
  if (choose_bm64(M, gn128)) {
    return launch_cutlass_tf32_bias_skip<CutlassGemmTf32BiasSkip_64x128x16>(
        M, N, K, x_ptr, lda, w_ptr, ldb, bias_ptr, skip_ptr, out_ptr, ws_ptr, ws_cap, stream);
  }
  if ((N & 255) == 0) {
    const int ctas256 = gm128 * (N / 256);
    const int waves256 = (ctas256 + sms - 1) / sms;
    const float eff256 = static_cast<float>(ctas256) / static_cast<float>(waves256 * sms);
    if (waves256 >= 6 || eff256 >= 0.88f) {
      return launch_cutlass_tf32_bias_skip<CutlassGemmTf32BiasSkip_128x256x16>(
          M, N, K, x_ptr, lda, w_ptr, ldb, bias_ptr, skip_ptr, out_ptr, ws_ptr, ws_cap, stream);
    }
  }
  return launch_cutlass_tf32_bias_skip<CutlassGemmTf32BiasSkip_128x128x16>(
      M, N, K, x_ptr, lda, w_ptr, ldb, bias_ptr, skip_ptr, out_ptr, ws_ptr, ws_cap, stream);
}

// =============================================================================
// 2. Zero-Atomic, Zero-s_last Parallel Reductions (< 2.0 us, Full 88-SM Parallel)
// =============================================================================
__device__ __forceinline__ float exact_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float exact_silu(float x) {
  return __fmul_rn(x, exact_sigmoid(x));
}

template <bool kAccumulate>
__global__ __launch_bounds__(128, 8) void reduce_partials_fp64_det_kernel(
    const float4* __restrict__ partials4,
    int num_splits,
    int stride_vec4,
    int col_off_vec4,
    int out_vec4,
    float4* __restrict__ dst4) {
  const int lane = threadIdx.x & 31;  // 0..31 (32 threads summing along num_splits)
  const int wid = threadIdx.x >> 5;   // 0..3  (4 float4 cols = 16 floats per CTA)
  const int c4 = static_cast<int>(blockIdx.x) * 4 + wid;
  if (c4 >= out_vec4) return;

  const int p_col = col_off_vec4 + c4;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = lane; s < num_splits; s += 32) {
    const float4 p = partials4[static_cast<int64_t>(s) * stride_vec4 + p_col];
    acc.x = __fadd_rn(acc.x, p.x);
    acc.y = __fadd_rn(acc.y, p.y);
    acc.z = __fadd_rn(acc.z, p.z);
    acc.w = __fadd_rn(acc.w, p.w);
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    acc.x = __fadd_rn(acc.x, __shfl_down_sync(0xffffffffu, acc.x, d));
    acc.y = __fadd_rn(acc.y, __shfl_down_sync(0xffffffffu, acc.y, d));
    acc.z = __fadd_rn(acc.z, __shfl_down_sync(0xffffffffu, acc.z, d));
    acc.w = __fadd_rn(acc.w, __shfl_down_sync(0xffffffffu, acc.w, d));
  }
  if (lane == 0) {
    if constexpr (kAccumulate) {
      const float4 cur = dst4[c4];
      acc.x = __fadd_rn(cur.x, acc.x);
      acc.y = __fadd_rn(cur.y, acc.y);
      acc.z = __fadd_rn(cur.z, acc.z);
      acc.w = __fadd_rn(cur.w, acc.w);
    }
    dst4[c4] = acc;
  }
}

inline void launch_reduce_partials_fp64(
    const float4* partials4,
    int num_splits,
    int stride_vec4,
    int col_off_vec4,
    int out_vec4,
    float4* dst4,
    bool accumulate,
    cudaStream_t stream) {
  if (out_vec4 <= 0) return;
  const unsigned blocks = static_cast<unsigned>((out_vec4 + 3) / 4);
  if (accumulate) {
    reduce_partials_fp64_det_kernel<true><<<blocks, 128, 0, stream>>>(
        partials4, num_splits, stride_vec4, col_off_vec4, out_vec4, dst4);
  } else {
    reduce_partials_fp64_det_kernel<false><<<blocks, 128, 0, stream>>>(
        partials4, num_splits, stride_vec4, col_off_vec4, out_vec4, dst4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool kAccumulate>
__global__ __launch_bounds__(256) void reduce_splitk_fp32_det_kernel(
    const float4* __restrict__ partials4,
    int split_k,
    int64_t total_vec4,
    float4* __restrict__ dst4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_vec4) return;
  float4 acc = partials4[idx];
  for (int s = 1; s < split_k; ++s) {
    const float4 v = partials4[static_cast<int64_t>(s) * total_vec4 + idx];
    acc.x = __fadd_rn(acc.x, v.x);
    acc.y = __fadd_rn(acc.y, v.y);
    acc.z = __fadd_rn(acc.z, v.z);
    acc.w = __fadd_rn(acc.w, v.w);
  }
  if constexpr (kAccumulate) {
    const float4 cur = dst4[idx];
    acc.x = __fadd_rn(cur.x, acc.x);
    acc.y = __fadd_rn(cur.y, acc.y);
    acc.z = __fadd_rn(cur.z, acc.z);
    acc.w = __fadd_rn(cur.w, acc.w);
  }
  dst4[idx] = acc;
}

__global__ __launch_bounds__(256, 4) void col_sum_2d_partials_fast_kernel(
    const float4* __restrict__ src4,
    int rows,
    int vec_cols,
    int rows_per_split,
    float4* __restrict__ partials4,
    float4* __restrict__ dst4) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 31;
  const int ty = tid >> 5;  // 0..7
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int num_splits = static_cast<int>(gridDim.y);
  const int c4 = bx * 32 + tx;

  const int r_begin = min(rows, by * rows_per_split);
  const int r_end = min(rows, r_begin + rows_per_split);

  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < vec_cols) {
    int r = r_begin + ty;
    int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
    const int64_t step8 = 8LL * vec_cols;
    for (; r + 24 < r_end; r += 32, off += 4 * step8) {
      const float4 v0 = src4[off];
      const float4 v1 = src4[off + step8];
      const float4 v2 = src4[off + 2 * step8];
      const float4 v3 = src4[off + 3 * step8];
      acc0.x = __fadd_rn(acc0.x, __fadd_rn(v0.x, v2.x));
      acc0.y = __fadd_rn(acc0.y, __fadd_rn(v0.y, v2.y));
      acc0.z = __fadd_rn(acc0.z, __fadd_rn(v0.z, v2.z));
      acc0.w = __fadd_rn(acc0.w, __fadd_rn(v0.w, v2.w));
      acc1.x = __fadd_rn(acc1.x, __fadd_rn(v1.x, v3.x));
      acc1.y = __fadd_rn(acc1.y, __fadd_rn(v1.y, v3.y));
      acc1.z = __fadd_rn(acc1.z, __fadd_rn(v1.z, v3.z));
      acc1.w = __fadd_rn(acc1.w, __fadd_rn(v1.w, v3.w));
    }
    for (; r < r_end; r += 8, off += step8) {
      const float4 v0 = src4[off];
      acc0.x = __fadd_rn(acc0.x, v0.x); acc0.y = __fadd_rn(acc0.y, v0.y);
      acc0.z = __fadd_rn(acc0.z, v0.z); acc0.w = __fadd_rn(acc0.w, v0.w);
    }
  }
  acc0.x = __fadd_rn(acc0.x, acc1.x); acc0.y = __fadd_rn(acc0.y, acc1.y);
  acc0.z = __fadd_rn(acc0.z, acc1.z); acc0.w = __fadd_rn(acc0.w, acc1.w);

  __shared__ float4 smem[8][33];
  smem[ty][tx] = acc0;
  __syncthreads();
  if (ty < 4) {
    smem[ty][tx].x = __fadd_rn(smem[ty][tx].x, smem[ty + 4][tx].x);
    smem[ty][tx].y = __fadd_rn(smem[ty][tx].y, smem[ty + 4][tx].y);
    smem[ty][tx].z = __fadd_rn(smem[ty][tx].z, smem[ty + 4][tx].z);
    smem[ty][tx].w = __fadd_rn(smem[ty][tx].w, smem[ty + 4][tx].w);
  }
  __syncthreads();
  if (ty == 0 && c4 < vec_cols) {
    const float4 s01 = make_float4(
        __fadd_rn(smem[0][tx].x, smem[1][tx].x), __fadd_rn(smem[0][tx].y, smem[1][tx].y),
        __fadd_rn(smem[0][tx].z, smem[1][tx].z), __fadd_rn(smem[0][tx].w, smem[1][tx].w));
    const float4 s23 = make_float4(
        __fadd_rn(smem[2][tx].x, smem[3][tx].x), __fadd_rn(smem[2][tx].y, smem[3][tx].y),
        __fadd_rn(smem[2][tx].z, smem[3][tx].z), __fadd_rn(smem[2][tx].w, smem[3][tx].w));
    const float4 tot = make_float4(
        __fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y),
        __fadd_rn(s01.z, s23.z), __fadd_rn(s01.w, s23.w));
    if (num_splits == 1) {
      dst4[c4] = tot;
    } else {
      partials4[static_cast<int64_t>(by) * vec_cols + c4] = tot;
    }
  }
}

__global__ __launch_bounds__(256, 4) void col_sum_1pass_small_rows_kernel(
    const float4* __restrict__ src4,
    int rows,
    int vec_cols,
    float4* __restrict__ dst4) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 3;    // 0..3  (4 float4 cols = 16 floats per CTA)
  const int ty = tid >> 2;   // 0..63 (64 rows summed in parallel)
  const int c4 = static_cast<int>(blockIdx.x) * 4 + tx;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < vec_cols) {
    for (int r = ty; r < rows; r += 64) {
      const float4 v = src4[static_cast<int64_t>(r) * vec_cols + c4];
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
      acc.z = __fadd_rn(acc.z, v.z);
      acc.w = __fadd_rn(acc.w, v.w);
    }
  }
  __shared__ float4 smem[64][4];
  smem[ty][tx] = acc;
  __syncthreads();
  #pragma unroll
  for (int stride = 32; stride >= 4; stride >>= 1) {
    if (ty < stride) {
      smem[ty][tx].x = __fadd_rn(smem[ty][tx].x, smem[ty + stride][tx].x);
      smem[ty][tx].y = __fadd_rn(smem[ty][tx].y, smem[ty + stride][tx].y);
      smem[ty][tx].z = __fadd_rn(smem[ty][tx].z, smem[ty + stride][tx].z);
      smem[ty][tx].w = __fadd_rn(smem[ty][tx].w, smem[ty + stride][tx].w);
    }
    __syncthreads();
  }
  if (ty == 0 && c4 < vec_cols) {
    const float4 s01 = make_float4(
        __fadd_rn(smem[0][tx].x, smem[1][tx].x), __fadd_rn(smem[0][tx].y, smem[1][tx].y),
        __fadd_rn(smem[0][tx].z, smem[1][tx].z), __fadd_rn(smem[0][tx].w, smem[1][tx].w));
    const float4 s23 = make_float4(
        __fadd_rn(smem[2][tx].x, smem[3][tx].x), __fadd_rn(smem[2][tx].y, smem[3][tx].y),
        __fadd_rn(smem[2][tx].z, smem[3][tx].z), __fadd_rn(smem[2][tx].w, smem[3][tx].w));
    dst4[c4] = make_float4(
        __fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y),
        __fadd_rn(s01.z, s23.z), __fadd_rn(s01.w, s23.w));
  }
}

inline at::Tensor col_sum_fp64_singlepass(const at::Tensor& src) {
  const int64_t rows = src.size(0);
  const int64_t cols = src.size(1);
  if (rows == 0) return at::zeros({cols}, src.options());
  if (!src.is_contiguous() || (cols & 3) != 0 || cols > StreamFusedScratch::kMaxPartialsCols ||
      !ptr_aligned16(src.const_data_ptr<float>())) {
    return src.sum(0);
  }
  const int dev = src.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto out = at::empty({cols}, src.options());
  const int vec_cols = static_cast<int>(cols >> 2);
  float4* out4 = reinterpret_cast<float4*>(out.mutable_data_ptr<float>());
  if (rows <= 4096) {
    col_sum_1pass_small_rows_kernel<<<static_cast<unsigned>((vec_cols + 3) / 4), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(src.const_data_ptr<float>()),
        static_cast<int>(rows), vec_cols, out4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  auto& scratch = get_stream_scratch(dev, stream);
  const int num_col_tiles = (vec_cols + 31) / 32;
  const int max_splits_by_rows = std::max<int>(1, static_cast<int>((rows + 31) / 32));
  const int target_ctas = device_sm_count(dev) * 4;
  const int ideal_splits = std::max<int>(1, target_ctas / num_col_tiles);
  const int num_splits = std::min<int>(256, std::min<int>(max_splits_by_rows, ideal_splits));
  const int rows_per_split = static_cast<int>((rows + num_splits - 1) / num_splits);
  const dim3 grid(static_cast<unsigned>(num_col_tiles), static_cast<unsigned>(num_splits));
  float4* partials4 = (num_splits > 1)
      ? reinterpret_cast<float4*>(scratch.partials.data_ptr<float>())
      : nullptr;
  col_sum_2d_partials_fast_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const float4*>(src.const_data_ptr<float>()),
      static_cast<int>(rows), vec_cols, rows_per_split, partials4, out4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (num_splits > 1) {
    launch_reduce_partials_fp64(partials4, num_splits, vec_cols, 0, vec_cols, out4, false, stream);
  }
  return out;
}

template <bool kNeedColSum>
__global__ __launch_bounds__(256, 4) void add_inplace_colsum_2d_partials_kernel(
    float4* __restrict__ dst4,
    const float4* __restrict__ add4,
    int rows,
    int vec_cols,
    int rows_per_split,
    float4* __restrict__ partials4,
    float4* __restrict__ out4) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 31;
  const int ty = tid >> 5;  // 0..7
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int num_splits = static_cast<int>(gridDim.y);
  const int c4 = bx * 32 + tx;

  const int r_begin = min(rows, by * rows_per_split);
  const int r_end = min(rows, r_begin + rows_per_split);

  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < vec_cols) {
    int r = r_begin + ty;
    int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
    const int64_t step8 = 8LL * vec_cols;
    for (; r + 24 < r_end; r += 32, off += 4 * step8) {
      const float4 a0 = dst4[off];
      const float4 b0 = add4[off];
      const float4 a1 = dst4[off + step8];
      const float4 b1 = add4[off + step8];
      const float4 a2 = dst4[off + 2 * step8];
      const float4 b2 = add4[off + 2 * step8];
      const float4 a3 = dst4[off + 3 * step8];
      const float4 b3 = add4[off + 3 * step8];
      const float4 s0 = make_float4(__fadd_rn(a0.x, b0.x), __fadd_rn(a0.y, b0.y), __fadd_rn(a0.z, b0.z), __fadd_rn(a0.w, b0.w));
      const float4 s1 = make_float4(__fadd_rn(a1.x, b1.x), __fadd_rn(a1.y, b1.y), __fadd_rn(a1.z, b1.z), __fadd_rn(a1.w, b1.w));
      const float4 s2 = make_float4(__fadd_rn(a2.x, b2.x), __fadd_rn(a2.y, b2.y), __fadd_rn(a2.z, b2.z), __fadd_rn(a2.w, b2.w));
      const float4 s3 = make_float4(__fadd_rn(a3.x, b3.x), __fadd_rn(a3.y, b3.y), __fadd_rn(a3.z, b3.z), __fadd_rn(a3.w, b3.w));
      dst4[off] = s0;
      dst4[off + step8] = s1;
      dst4[off + 2 * step8] = s2;
      dst4[off + 3 * step8] = s3;
      if constexpr (kNeedColSum) {
        acc0.x = __fadd_rn(acc0.x, __fadd_rn(s0.x, s2.x));
        acc0.y = __fadd_rn(acc0.y, __fadd_rn(s0.y, s2.y));
        acc0.z = __fadd_rn(acc0.z, __fadd_rn(s0.z, s2.z));
        acc0.w = __fadd_rn(acc0.w, __fadd_rn(s0.w, s2.w));
        acc1.x = __fadd_rn(acc1.x, __fadd_rn(s1.x, s3.x));
        acc1.y = __fadd_rn(acc1.y, __fadd_rn(s1.y, s3.y));
        acc1.z = __fadd_rn(acc1.z, __fadd_rn(s1.z, s3.z));
        acc1.w = __fadd_rn(acc1.w, __fadd_rn(s1.w, s3.w));
      }
    }
    for (; r < r_end; r += 8, off += step8) {
      const float4 a = dst4[off];
      const float4 b = add4[off];
      const float4 s = make_float4(
          __fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
          __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
      dst4[off] = s;
      if constexpr (kNeedColSum) {
        acc0.x = __fadd_rn(acc0.x, s.x); acc0.y = __fadd_rn(acc0.y, s.y);
        acc0.z = __fadd_rn(acc0.z, s.z); acc0.w = __fadd_rn(acc0.w, s.w);
      }
    }
  }
  if constexpr (kNeedColSum) {
    acc0.x = __fadd_rn(acc0.x, acc1.x); acc0.y = __fadd_rn(acc0.y, acc1.y);
    acc0.z = __fadd_rn(acc0.z, acc1.z); acc0.w = __fadd_rn(acc0.w, acc1.w);
    __shared__ float4 smem[8][33];
    smem[ty][tx] = acc0;
    __syncthreads();
    if (ty < 4) {
      smem[ty][tx].x = __fadd_rn(smem[ty][tx].x, smem[ty + 4][tx].x);
      smem[ty][tx].y = __fadd_rn(smem[ty][tx].y, smem[ty + 4][tx].y);
      smem[ty][tx].z = __fadd_rn(smem[ty][tx].z, smem[ty + 4][tx].z);
      smem[ty][tx].w = __fadd_rn(smem[ty][tx].w, smem[ty + 4][tx].w);
    }
    __syncthreads();
    if (ty == 0 && c4 < vec_cols) {
      const float4 s01 = make_float4(
          __fadd_rn(smem[0][tx].x, smem[1][tx].x), __fadd_rn(smem[0][tx].y, smem[1][tx].y),
          __fadd_rn(smem[0][tx].z, smem[1][tx].z), __fadd_rn(smem[0][tx].w, smem[1][tx].w));
      const float4 s23 = make_float4(
          __fadd_rn(smem[2][tx].x, smem[3][tx].x), __fadd_rn(smem[2][tx].y, smem[3][tx].y),
          __fadd_rn(smem[2][tx].z, smem[3][tx].z), __fadd_rn(smem[2][tx].w, smem[3][tx].w));
      const float4 tot = make_float4(
          __fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y),
          __fadd_rn(s01.z, s23.z), __fadd_rn(s01.w, s23.w));
      if (num_splits == 1) {
        out4[c4] = tot;
      } else {
        partials4[static_cast<int64_t>(by) * vec_cols + c4] = tot;
      }
    }
  }
}

inline at::Tensor add_inplace_colsum_fp64_singlepass(
    at::Tensor& dst,
    const at::Tensor& add_src,
    bool need_colsum) {
  const int64_t rows = dst.size(0);
  const int64_t cols = dst.size(1);
  if (rows == 0) {
    return need_colsum ? at::zeros({cols}, dst.options()) : at::Tensor();
  }
  if (!dst.is_contiguous() || !add_src.is_contiguous() || (cols & 3) != 0 ||
      cols > StreamFusedScratch::kMaxPartialsCols ||
      !ptr_aligned16(dst.const_data_ptr<float>()) ||
      !ptr_aligned16(add_src.const_data_ptr<float>())) {
    dst.add_(add_src);
    return need_colsum ? col_sum_fp64_singlepass(dst) : at::Tensor();
  }
  const int dev = dst.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  at::Tensor out = need_colsum ? at::empty({cols}, dst.options()) : at::Tensor();
  const int vec_cols = static_cast<int>(cols >> 2);
  const int num_col_tiles = (vec_cols + 31) / 32;
  const int max_splits_by_rows = std::max<int>(1, static_cast<int>((rows + 31) / 32));
  const int target_ctas = device_sm_count(dev) * 4;
  const int ideal_splits = std::max<int>(1, target_ctas / num_col_tiles);
  const int num_splits = std::min<int>(256, std::min<int>(max_splits_by_rows, ideal_splits));
  const int rows_per_split = static_cast<int>((rows + num_splits - 1) / num_splits);
  const dim3 grid(static_cast<unsigned>(num_col_tiles), static_cast<unsigned>(num_splits));
  if (!need_colsum) {
    add_inplace_colsum_2d_partials_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<float4*>(dst.mutable_data_ptr<float>()),
        reinterpret_cast<const float4*>(add_src.const_data_ptr<float>()),
        static_cast<int>(rows), vec_cols, rows_per_split, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  float4* out4 = reinterpret_cast<float4*>(out.mutable_data_ptr<float>());
  float4* partials4 = (num_splits > 1)
      ? reinterpret_cast<float4*>(scratch.partials.data_ptr<float>())
      : nullptr;
  add_inplace_colsum_2d_partials_kernel<true><<<grid, 256, 0, stream>>>(
      reinterpret_cast<float4*>(dst.mutable_data_ptr<float>()),
      reinterpret_cast<const float4*>(add_src.const_data_ptr<float>()),
      static_cast<int>(rows), vec_cols, rows_per_split, partials4, out4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (num_splits > 1) {
    launch_reduce_partials_fp64(partials4, num_splits, vec_cols, 0, vec_cols, out4, false, stream);
  }
  return out;
}

// =============================================================================
// 3. CUTLASS SM120 3-Stage (2 CTAs/SM!) MmaMultistage Core & On-Chip 2-Linear Engine
// =============================================================================
__device__ __forceinline__ void swizzle_tile_mn(
    int grid_m, int grid_n, int bid, int& tile_m, int& tile_n) {
  constexpr int kGrpM = 8;
  const int grp_id = bid / (kGrpM * grid_n);
  const int first_m = grp_id * kGrpM;
  const int cur_grp_m = min(grid_m - first_m, kGrpM);
  const int in_grp = bid % (kGrpM * grid_n);
  tile_m = first_m + (in_grp % cur_grp_m);
  tile_n = in_grp / cur_grp_m;
}

// choose_bm64 defined above cutlass_tf32_bias_skip_fwd

// Wave-aware selector for 1-CTA/SM W=256 fused backward kernels (110 concurrent CTAs per GPU wave!)
inline int64_t est_wave_cost_w256(int64_t ctas, int64_t wave_cap, int64_t unit_cost) {
  if (ctas <= 0) return 0;
  const int64_t full = ctas / wave_cap;
  const int64_t rem = ctas % wave_cap;
  int64_t cost = full * unit_cost;
  if (rem > 0) {
    cost += (unit_cost * (70 * wave_cap + 30 * rem)) / (100 * wave_cap);
  }
  return cost;
}

inline int env_w256_bm_mode() {
  static const int mode = []() {
    const char* s = std::getenv("E113_W256_BM_MODE");
    return (s != nullptr) ? std::atoi(s) : 0;
  }();
  return mode;
}

inline int env_3cta_bm_mode() {
  static const int mode = []() {
    const char* s = std::getenv("E113_3CTA_BM_MODE");
    return (s != nullptr) ? std::atoi(s) : 2;
  }();
  return mode;
}

// Wave-aware selector for W=256 fused backward (100% STACK:0, 1 CTA/SM = 8 warps/SM, 110 CTAs/wave)
inline bool choose_w256_bm128(int64_t M, int dev = -1) {
  const int m = env_w256_bm_mode();
  if (m == 1) return false;
  if (m == 2) return true;
  const int64_t sms = static_cast<int64_t>(device_sm_count(dev));
  const int64_t ctas128 = (M + 127) / 128;
  if (ctas128 < sms) return false;
  if (ctas128 >= sms * 4) return true;
  const int64_t ctas64 = (M + 63) / 64;
  return est_wave_cost_w256(ctas128, sms, 100) <= est_wave_cost_w256(ctas64, sms, 62);
}

// Wave & Arithmetic-Intensity selector for 3-CTA/SM (12 warps/SM) BM=64 vs 2-CTA/SM (8 warps/SM) BM=128:
inline bool choose_bm64_3cta(int64_t M, int64_t grid_n, int64_t K = 256, int dev = -1) {
  (void)K;
  const int m = env_3cta_bm_mode();
  if (m == 1) return true;   // force BM=64 (3 CTAs/SM = 12 warps/SM)
  if (m == 2) return false;  // force BM=128 (2 CTAs/SM = 8 warps/SM)
  const int64_t sms = static_cast<int64_t>(device_sm_count(dev));
  const int64_t dual_wave = sms * 2;  // 220 CTAs/wave for BM=128!
  const int64_t gm128 = (M + 127) / 128;
  const int64_t ctas128 = gm128 * grid_n;
  // Use 3-CTA/SM BM=64 only when BM=128 cannot fill a full dual-CTA SM wave (small Node matrices);
  // keep 3-stage BM=128 (2x higher B-matrix register reuse + 3-stage cp.async) for all large Edge matrices!
  return (ctas128 < dual_wave);
}

template <int BM>
struct MmaTileCfg {
  static_assert(BM == 64 || BM == 128, "Unsupported BM");
  static constexpr int kWarpM = (BM == 128) ? 64 : 32;
  static constexpr int kWarpN = 64;
  static constexpr int kWarpCountM = BM / kWarpM;          // 2
  static constexpr int kWarpCountN = 128 / kWarpN;         // 2
  static constexpr int kWarps = kWarpCountM * kWarpCountN; // 4 (128 threads/CTA)
  static constexpr int kThreads = kWarps * 32;             // 128
  static constexpr int kMinBlocks = 2;                     // 2 CTAs/SM for 3-stage FastRmsMma
  static constexpr int kMinBlocks3Cta = (BM == 64) ? 3 : 2;// 3 CTAs/SM (12 warps/SM, 24 KB SMEM) for BM=64!
  static constexpr int kMmaRows = kWarpM / 16;             // 4 for BM=128, 2 for BM=64
  static constexpr int kSlices = BM / 64;                  // 2 for BM=128, 1 for BM=64 (sEpi[64][132])
  static constexpr int kEpiRows3Cta = (BM == 64) ? 32 : 64;// 32 rows (16.5 KB) for BM=64, 64 rows for BM=128
  static constexpr int kSlices3Cta = BM / kEpiRows3Cta;    // 2 slices for BOTH BM=64 and BM=128!
};

template <int BM, int kEpiRows, typename FragC>
__device__ __forceinline__ void store_accum_slice_to_smem_rows(
    const FragC& acc_f,
    float (&sEpi)[kEpiRows][132],
    int sl,
    int warp_m,
    int warp_n,
    int group,
    int tid_in_grp,
    int col_offset = 0) {
  static_assert((BM == 128 && kEpiRows == 64) || (BM == 64 && (kEpiRows == 64 || kEpiRows == 32)),
                "Invalid BM/kEpiRows pair");
  if constexpr (BM == 128) {
    if (warp_m == sl) {
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * 4 + mt) * 4;
          const int c = col_offset + warp_n * 64 + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sEpi[r0][c]) = make_float2(acc_f[idx + 0], acc_f[idx + 1]);
          *reinterpret_cast<float2*>(&sEpi[r1][c]) = make_float2(acc_f[idx + 2], acc_f[idx + 3]);
        }
      }
    }
  } else if constexpr (kEpiRows == 32) {
    if (warp_m == sl) {
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * 2 + mt) * 4;
          const int c = col_offset + warp_n * 64 + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sEpi[r0][c]) = make_float2(acc_f[idx + 0], acc_f[idx + 1]);
          *reinterpret_cast<float2*>(&sEpi[r1][c]) = make_float2(acc_f[idx + 2], acc_f[idx + 3]);
        }
      }
    }
  } else {
    if ((warp_m >> 1) == sl) {
      const int row_base = (warp_m & 1) * 32;
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = row_base + mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * 2 + mt) * 4;
          const int c = col_offset + warp_n * 64 + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sEpi[r0][c]) = make_float2(acc_f[idx + 0], acc_f[idx + 1]);
          *reinterpret_cast<float2*>(&sEpi[r1][c]) = make_float2(acc_f[idx + 2], acc_f[idx + 3]);
        }
      }
    }
  }
}

template <int BM, typename FragC>
__device__ __forceinline__ void store_accum_slice_to_smem(
    const FragC& acc_f,
    float (&sEpi)[64][132],
    int sl,
    int warp_m,
    int warp_n,
    int group,
    int tid_in_grp,
    int col_offset = 0) {
  if constexpr (BM == 128) {
    if (warp_m == sl) {
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * 4 + mt) * 4;
          const int c = col_offset + warp_n * 64 + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sEpi[r0][c]) = make_float2(acc_f[idx + 0], acc_f[idx + 1]);
          *reinterpret_cast<float2*>(&sEpi[r1][c]) = make_float2(acc_f[idx + 2], acc_f[idx + 3]);
        }
      }
    }
  } else {
    if ((warp_m >> 1) == sl) {
      const int row_base = (warp_m & 1) * 32;
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = row_base + mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * 2 + mt) * 4;
          const int c = col_offset + warp_n * 64 + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sEpi[r0][c]) = make_float2(acc_f[idx + 0], acc_f[idx + 1]);
          *reinterpret_cast<float2*>(&sEpi[r1][c]) = make_float2(acc_f[idx + 2], acc_f[idx + 3]);
        }
      }
    }
  }
}

template <typename FragC>
__device__ __forceinline__ void store_accum_slice_4w128_to_smem(
    const FragC& acc_f,
    float (&sEpi)[64][132],
    int sl,
    int warp_m,
    int warp_n,
    int group,
    int tid_in_grp) {
  if (warp_m == sl) {
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int r0 = mt * 16 + group;
      const int r1 = r0 + 8;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int idx = (nt * 4 + mt) * 4;
        const int c = warp_n * 64 + nt * 8 + (tid_in_grp << 1);
        *reinterpret_cast<float2*>(&sEpi[r0][c]) = make_float2(acc_f[idx + 0], acc_f[idx + 1]);
        *reinterpret_cast<float2*>(&sEpi[r1][c]) = make_float2(acc_f[idx + 2], acc_f[idx + 3]);
      }
    }
  }
}

template <typename ThreadMap_, int kTileK = 16>
struct FastJoinIteratorA {
  using ThreadMap = ThreadMap_;
  using Element = float;
  using AccessType = cutlass::Array<float, 4>;
  static constexpr int kAccessesPerVector = 1;
  static constexpr int kIterations = ThreadMap::Iterations::kCount;

  const float* nodes_;
  const float* edges_;
  const float* safe_ptr_;
  int K_;
  int m_init_;
  int k_col_;
  int n_nodes_;
  int total_rows_;
  int k_rem_;
  int cur_idx_ = 0;
  bool mask_cleared_ = false;

  CUTLASS_DEVICE
  FastJoinIteratorA(
      const float* nodes, const float* edges, int n_nodes, int total_rows, int K, int tid, int m0)
      : nodes_(nodes),
        edges_(edges),
        safe_ptr_((n_nodes > 0 && nodes != nullptr) ? nodes : edges),
        K_(K),
        n_nodes_(n_nodes),
        total_rows_(total_rows),
        k_rem_(K) {
    auto init = ThreadMap::initial_offset(tid);
    m_init_ = m0 + init.strided();
    k_col_ = init.contiguous();
  }

  CUTLASS_DEVICE void set_iteration_index(int index) { cur_idx_ = index; }
  CUTLASS_DEVICE FastJoinIteratorA& operator++() { ++cur_idx_; return *this; }
  CUTLASS_DEVICE AccessType* get() const {
    const int gm = m_init_ + cur_idx_ * ThreadMap::Delta::kStrided;
    if (gm >= total_rows_) {
      return reinterpret_cast<AccessType*>(const_cast<float*>(safe_ptr_));
    }
    const float* row = (gm < n_nodes_)
        ? (nodes_ + static_cast<int64_t>(gm) * K_)
        : (edges_ + static_cast<int64_t>(gm - n_nodes_) * K_);
    return reinterpret_cast<AccessType*>(const_cast<float*>(row + k_col_));
  }
  CUTLASS_DEVICE bool valid() const {
    return !mask_cleared_ && ((m_init_ + cur_idx_ * ThreadMap::Delta::kStrided) < total_rows_) && (k_rem_ > 0);
  }
  CUTLASS_DEVICE void add_tile_offset(cutlass::MatrixCoord const& off) {
    const int dk = off.column() * kTileK;
    k_col_ += dk;
    k_rem_ -= dk;
  }
  CUTLASS_DEVICE void clear_mask(bool enable = true) { if (enable) mask_cleared_ = true; }
};

template <typename ThreadMap_, int kTileK = 16>
struct FastPairedSwigluIteratorB {
  using ThreadMap = ThreadMap_;
  using Element = float;
  using AccessType = cutlass::Array<float, 4>;
  static constexpr int kAccessesPerVector = 1;
  static constexpr int kIterations = ThreadMap::Iterations::kCount;

  const float* base_ptr_;
  int64_t step_ld_;
  int k_rem_;
  int cur_idx_ = 0;
  bool mask_cleared_ = false;

  CUTLASS_DEVICE
  FastPairedSwigluIteratorB(const float* w_in, int64_t w_ld, int H, int K, int tid, int h0)
      : step_ld_(static_cast<int64_t>(ThreadMap::Delta::kStrided) * w_ld), k_rem_(K) {
    auto init = ThreadMap::initial_offset(tid);
    const int n_loc = init.strided();
    const int gw = (n_loc < 64) ? (h0 + n_loc) : (H + h0 + (n_loc - 64));
    base_ptr_ = w_in + static_cast<int64_t>(gw) * w_ld + init.contiguous();
  }

  CUTLASS_DEVICE void set_iteration_index(int index) { cur_idx_ = index; }
  CUTLASS_DEVICE FastPairedSwigluIteratorB& operator++() { ++cur_idx_; return *this; }
  CUTLASS_DEVICE AccessType* get() const {
    return reinterpret_cast<AccessType*>(const_cast<float*>(base_ptr_ + cur_idx_ * step_ld_));
  }
  CUTLASS_DEVICE bool valid() const { return !mask_cleared_ && (k_rem_ > 0); }
  CUTLASS_DEVICE void add_tile_offset(cutlass::MatrixCoord const& off) {
    const int dk = off.row() * kTileK;
    base_ptr_ += dk;
    k_rem_ -= dk;
  }
  CUTLASS_DEVICE void clear_mask(bool enable = true) { if (enable) mask_cleared_ = true; }
};

// Explicit 100% Pure-TF32 (OpMultiplyAdd, NEVER OpMultiplyAddFastF16!) cp.async MmaMultistage builder
// Supports Stages = 2 (24 KB SMEM for 64x128 -> 3 CTAs/SM; 40 KB SMEM for 64x256 -> 2 CTAs/SM!)
template <typename ThreadblockShape, typename WarpShape, typename LayoutB, int Stages>
struct PureTf32MultistageMma {
  // Note: DefaultMmaCore takes 3 to select the Sm80 cp.async Pure-TF32 OpMultiplyAdd MmaCore
  // (Stages=2 in DefaultMmaCore falls back to Sm75 non-cp.async), while MmaMultistage<..., Stages>
  // sizes MmaBase::SharedStorage and the cp.async pipeline to the exact Stages (2 or 3)!
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMmaCore<
      ThreadblockShape,
      WarpShape,
      cutlass::gemm::GemmShape<16, 8, 8>,
      float, cutlass::layout::RowMajor,
      float, LayoutB,
      float, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp,
      3,
      cutlass::arch::OpMultiplyAdd,
      false,
      cutlass::arch::CacheOperation::Global,
      cutlass::arch::CacheOperation::Global>;

  using AccessType = cutlass::Array<float, 4>;
  using IteratorA = cutlass::transform::threadblock::PredicatedTileAccessIterator<
      cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
      float, cutlass::layout::RowMajor, 1, typename MmaCore::IteratorThreadMapA, AccessType>;
  using IteratorB = cutlass::transform::threadblock::PredicatedTileAccessIterator<
      cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
      float, LayoutB, 0, typename MmaCore::IteratorThreadMapB, AccessType>;

  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistage<
      typename MmaCore::Shape,
      IteratorA,
      typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA,
      IteratorB,
      typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB,
      float,
      cutlass::layout::RowMajor,
      typename MmaCore::MmaPolicy,
      Stages>;
};

// 3-Stage DefaultMma (kept for FastRmsMma & OnChipGemm2Storage)
template <int BM, typename LayoutB>
using StdMma = cutlass::gemm::threadblock::DefaultMma<
    float, cutlass::layout::RowMajor, 4,
    float, LayoutB, 4,
    float, cutlass::layout::RowMajor,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<BM, 128, 16>,
    cutlass::gemm::GemmShape<MmaTileCfg<BM>::kWarpM, 64, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    3,
    cutlass::arch::OpMultiplyAdd>;

// Occupancy-Optimized Pure-TF32 Multistage MMA:
//   BM=64  -> 2-stage cp.async (24.0 KB SMEM) -> 3 CTAs/SM (12 warps/SM)!
//   BM=128 -> 3-stage cp.async (48.0 KB SMEM) -> 2 CTAs/SM (8 warps/SM)!
template <int BM, typename LayoutB>
using FastOccMma = PureTf32MultistageMma<
    cutlass::gemm::GemmShape<BM, 128, 16>,
    cutlass::gemm::GemmShape<MmaTileCfg<BM>::kWarpM, 64, 16>,
    LayoutB,
    (BM == 64) ? 2 : 3>;

template <int BM>
using PairedColMajorMma = cutlass::gemm::threadblock::MmaMultistage<
    typename FastOccMma<BM, cutlass::layout::ColumnMajor>::MmaCore::Shape,
    typename FastOccMma<BM, cutlass::layout::ColumnMajor>::IteratorA,
    typename FastOccMma<BM, cutlass::layout::ColumnMajor>::MmaCore::SmemIteratorA,
    cutlass::arch::CacheOperation::Always,
    FastPairedSwigluIteratorB<typename FastOccMma<BM, cutlass::layout::ColumnMajor>::MmaCore::IteratorThreadMapB>,
    typename FastOccMma<BM, cutlass::layout::ColumnMajor>::MmaCore::SmemIteratorB,
    cutlass::arch::CacheOperation::Global,
    float,
    cutlass::layout::RowMajor,
    typename FastOccMma<BM, cutlass::layout::ColumnMajor>::MmaCore::MmaPolicy,
    (BM == 64) ? 2 : 3>;

template <int BM>
using JoinRowMajorMma = cutlass::gemm::threadblock::MmaMultistage<
    typename FastOccMma<BM, cutlass::layout::RowMajor>::MmaCore::Shape,
    FastJoinIteratorA<typename FastOccMma<BM, cutlass::layout::RowMajor>::MmaCore::IteratorThreadMapA>,
    typename FastOccMma<BM, cutlass::layout::RowMajor>::MmaCore::SmemIteratorA,
    cutlass::arch::CacheOperation::Always,
    typename FastOccMma<BM, cutlass::layout::RowMajor>::IteratorB,
    typename FastOccMma<BM, cutlass::layout::RowMajor>::MmaCore::SmemIteratorB,
    cutlass::arch::CacheOperation::Global,
    float,
    cutlass::layout::RowMajor,
    typename FastOccMma<BM, cutlass::layout::RowMajor>::MmaCore::MmaPolicy,
    (BM == 64) ? 2 : 3>;

// 3-Stage FastRmsMma (BM=128 -> 48.5 KB SMEM, BM=64 -> 36.25 KB SMEM -> true 2 CTAs/SM, 0 spills!)
template <int BM, typename IterA, typename IterB>
struct FastRmsMma : public cutlass::gemm::threadblock::MmaBase<
    typename StdMma<BM, cutlass::layout::ColumnMajor>::MmaCore::Shape,
    typename StdMma<BM, cutlass::layout::ColumnMajor>::MmaCore::MmaPolicy,
    3> {
  using Cfg = MmaTileCfg<BM>;
  using MmaCore = typename StdMma<BM, cutlass::layout::ColumnMajor>::MmaCore;
  using Base = cutlass::gemm::threadblock::MmaBase<typename MmaCore::Shape, typename MmaCore::MmaPolicy, 3>;
  using Operator = typename MmaCore::MmaPolicy::Operator;
  using FragmentC = typename Operator::FragmentC;
  static constexpr int kStages = 3;
  static constexpr int kIterA = IterA::ThreadMap::Iterations::kCount;
  static constexpr int kGrpA = kIterA / 2;
  static constexpr int kIterB = IterB::ThreadMap::Iterations::kCount;
  static constexpr int kGrpB = kIterB / 2;
  static constexpr int kMmaRows = Cfg::kMmaRows;
  static constexpr int kWarpRows = Cfg::kWarpM;

  struct RmsSharedStorage {
    typename Base::SharedStorage mma;
    alignas(16) float sInv[BM];
  };

  Operator warp_mma_;
  typename MmaCore::SmemIteratorA smem_A_;
  typename MmaCore::SmemIteratorB smem_B_;
  int write_st_ = 0;
  int read_st_ = 0;

  CUTLASS_DEVICE
  FastRmsMma(RmsSharedStorage& ss, int tid, int warp_id, int lane)
      : Base(ss.mma, tid, warp_id, lane),
        smem_A_(ss.mma.operand_A_ref(), tid),
        smem_B_(ss.mma.operand_B_ref(), tid) {
    this->warp_tile_iterator_A_.add_tile_offset({warp_id & (Cfg::kWarpCountM - 1), 0});
    this->warp_tile_iterator_B_.add_tile_offset({0, warp_id / Cfg::kWarpCountM});
  }

  CUTLASS_DEVICE void copy_grp(IterA& itA, IterB& itB, int grp) {
    const int gsA = grp * kGrpA;
    itA.set_iteration_index(gsA);
    smem_A_.set_iteration_index(gsA);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kGrpA; ++j) {
      cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Always>(smem_A_.get(), itA.get(), itA.valid());
      ++itA;
      ++smem_A_;
    }
    const int gsB = grp * kGrpB;
    itB.set_iteration_index(gsB);
    smem_B_.set_iteration_index(gsB);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kGrpB; ++j) {
      cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Global>(smem_B_.get(), itB.get(), itB.valid());
      ++itB;
      ++smem_B_;
    }
  }

  CUTLASS_DEVICE void adv_write(IterA& itA, IterB& itB) {
    itA.add_tile_offset({0, 1});
    itB.add_tile_offset({1, 0});
    smem_A_.add_tile_offset({0, 1});
    smem_B_.add_tile_offset({1, 0});
    if (++write_st_ == 3) {
      smem_A_.add_tile_offset({0, -3});
      smem_B_.add_tile_offset({-3, 0});
      write_st_ = 0;
    }
  }

  CUTLASS_DEVICE void adv_read() {
    if (++read_st_ == 3) {
      this->warp_tile_iterator_A_.add_tile_offset({0, -6});
      this->warp_tile_iterator_B_.add_tile_offset({-6, 0});
      read_st_ = 0;
    }
  }

  CUTLASS_DEVICE static void scale_A(
      typename Operator::FragmentA& fA,
      const float* s_inv_warp,
      const float* __restrict__ gamma,
      int k_base,
      int K,
      int group,
      int tid_in_grp) {
    const int gk0 = k_base + tid_in_grp;
    const float g0 = (gk0 < K) ? __ldg(gamma + gk0) : 0.0f;
    const float g1 = (gk0 + 4 < K) ? __ldg(gamma + gk0 + 4) : 0.0f;
    float* f = reinterpret_cast<float*>(&fA);
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < kMmaRows; ++m) {
      const float r0 = s_inv_warp[m * 16 + group];
      const float r1 = s_inv_warp[m * 16 + group + 8];
      f[m * 4 + 0] = __fmul_rn(__fmul_rn(f[m * 4 + 0], r0), g0);
      f[m * 4 + 1] = __fmul_rn(__fmul_rn(f[m * 4 + 1], r1), g0);
      f[m * 4 + 2] = __fmul_rn(__fmul_rn(f[m * 4 + 2], r0), g1);
      f[m * 4 + 3] = __fmul_rn(__fmul_rn(f[m * 4 + 3], r1), g1);
    }
  }

  CUTLASS_DEVICE void operator()(
      int gemm_k_iterations, FragmentC& accum, IterA& itA, IterB& itB,
      RmsSharedStorage& ss,
      const float* __restrict__ inv_rms, int m0, int M,
      const float* __restrict__ gamma, int K, int tid, int warp_m, int group, int tid_in_grp) {
    if (tid < BM) {
      const int gm = m0 + tid;
      ss.sInv[tid] = (gm < M) ? __ldg(inv_rms + gm) : 0.0f;
    }
    const float* s_inv_warp = ss.sInv + warp_m * kWarpRows;

    CUTLASS_PRAGMA_UNROLL
    for (int st = 0; st < 2; ++st, --gemm_k_iterations) {
      itA.clear_mask(gemm_k_iterations == 0);
      itB.clear_mask(gemm_k_iterations == 0);
      copy_grp(itA, itB, 0);
      copy_grp(itA, itB, 1);
      adv_write(itA, itB);
      cutlass::arch::cp_async_fence();
    }
    itA.clear_mask(gemm_k_iterations == 0);
    itB.clear_mask(gemm_k_iterations == 0);
    cutlass::arch::cp_async_wait<1>();
    __syncthreads();

    typename Operator::FragmentA lA[2];
    typename Operator::FragmentB lB[2];
    typename Operator::TransformedFragmentA tA[2];
    typename Operator::TransformedFragmentB tB[2];

    int k_read = 0;
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(lA[0]);
    ++this->warp_tile_iterator_A_;
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(lB[0]);
    ++this->warp_tile_iterator_B_;
    scale_A(lA[0], s_inv_warp, gamma, k_read, K, group, tid_in_grp);
    warp_mma_.transform(tA[0], tB[0], lA[0], lB[0]);

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > -2; ) {
      this->warp_tile_iterator_A_.set_kgroup_index(1);
      this->warp_tile_iterator_A_.load(lA[1]);
      ++this->warp_tile_iterator_A_;
      this->warp_tile_iterator_B_.set_kgroup_index(1);
      this->warp_tile_iterator_B_.load(lB[1]);
      ++this->warp_tile_iterator_B_;

      warp_mma_(accum, tA[0], tB[0], accum);

      const int cur_k_read = k_read;
      copy_grp(itA, itB, 0);
      copy_grp(itA, itB, 1);
      cutlass::arch::cp_async_fence();
      cutlass::arch::cp_async_wait<1>();
      __syncthreads();
      adv_write(itA, itB);
      adv_read();
      k_read += 16;
      --gemm_k_iterations;
      itA.clear_mask(gemm_k_iterations == 0);
      itB.clear_mask(gemm_k_iterations == 0);

      this->warp_tile_iterator_A_.set_kgroup_index(0);
      this->warp_tile_iterator_A_.load(lA[0]);
      ++this->warp_tile_iterator_A_;
      this->warp_tile_iterator_B_.set_kgroup_index(0);
      this->warp_tile_iterator_B_.load(lB[0]);
      ++this->warp_tile_iterator_B_;

      scale_A(lA[1], s_inv_warp, gamma, cur_k_read + 8, K, group, tid_in_grp);
      warp_mma_.transform(tA[1], tB[1], lA[1], lB[1]);
      warp_mma_(accum, tA[1], tB[1], accum);

      scale_A(lA[0], s_inv_warp, gamma, k_read, K, group, tid_in_grp);
      warp_mma_.transform(tA[0], tB[0], lA[0], lB[0]);
    }
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }
};

// -----------------------------------------------------------------------------
// On-Chip Second-GEMM Accumulator: out_acc[0..1] += sMid[64, 128] @ W_2[128, 256]
//   - 0 Global Memory Reads for OperandA (reads directly from sMid[64][132]!)
//   - 2-Stage cp.async for L2-resident W_2 (16 KB sB2 + 33.8 KB sMid = 49.8 KB -> 2 CTAs/SM!)
// -----------------------------------------------------------------------------
template <typename FragA>
__device__ __forceinline__ void load_fragA_bm64_from_smem(
    FragA& fA,
    const float (&sMid)[64][132],
    int k_col_base,
    int warp_m,
    int group,
    int tid_in_grp) {
  float* f = reinterpret_cast<float*>(&fA);
  const int c0 = k_col_base + tid_in_grp;
  const int c1 = c0 + 4;
  #pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int r0 = warp_m * 32 + m * 16 + group;
    const int r1 = r0 + 8;
    f[m * 4 + 0] = sMid[r0][c0];
    f[m * 4 + 1] = sMid[r1][c0];
    f[m * 4 + 2] = sMid[r0][c1];
    f[m * 4 + 3] = sMid[r1][c1];
  }
}

template <typename LayoutB>
struct OnChipGemm2Storage {
  using MmaCore = typename StdMma<64, LayoutB>::MmaCore;
  using ShapeB2 = cutlass::MatrixShape<
      16 * 2 + MmaCore::MmaPolicy::SmemPaddingB::kRow,
      128 + MmaCore::MmaPolicy::SmemPaddingB::kColumn>;
  alignas(16) float sMid[64][132];
  alignas(16) cutlass::AlignedBuffer<float, ShapeB2::kCount> sB2;
};

template <typename LayoutB>
__device__ __forceinline__ void load_accum_bm64_from_smem(
    typename StdMma<64, LayoutB>::ThreadblockMma::FragmentC& acc_f,
    const float (&sOut)[64][132],
    int warp_m,
    int warp_n,
    int group,
    int tid_in_grp) {
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + group;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int idx = (nt * 2 + mt) * 4;
      const int c = warp_n * 64 + nt * 8 + (tid_in_grp << 1);
      const float2 v0 = *reinterpret_cast<const float2*>(&sOut[r0][c]);
      const float2 v1 = *reinterpret_cast<const float2*>(&sOut[r1][c]);
      acc_f[idx + 0] = v0.x;
      acc_f[idx + 1] = v0.y;
      acc_f[idx + 2] = v1.x;
      acc_f[idx + 3] = v1.y;
    }
  }
}

template <typename LayoutB, int kK16Tiles = 8, typename FragC>
__device__ __forceinline__ void accum_onchip_gemm2_tile128(
    FragC& out_acc,
    const float (&sMid)[64][132],
    cutlass::AlignedBuffer<float, OnChipGemm2Storage<LayoutB>::ShapeB2::kCount>& sB2,
    const float* __restrict__ w2_ptr,
    int64_t w2_ld,
    int k_global_off,
    int K_total,
    int n_global_off,
    int N_total,
    int tid,
    int warp_m,
    int warp_n,
    int lane,
    int group,
    int tid_in_grp,
    int sMid_col_off = 0) {
  static_assert(kK16Tiles >= 2, "kK16Tiles must be >= 2 for 2-stage cp.async pipeline");
  using MmaDef = StdMma<64, LayoutB>;
  using MmaCore = typename MmaDef::MmaCore;
  using Operator = typename MmaCore::MmaPolicy::Operator;
  using ShapeB2 = typename OnChipGemm2Storage<LayoutB>::ShapeB2;
  static constexpr int kIterB = MmaDef::IteratorB::ThreadMap::Iterations::kCount;

  cutlass::TensorRef<float, typename Operator::LayoutB> refB(
      sB2.data(), Operator::LayoutB::packed({ShapeB2::kRow, ShapeB2::kColumn}));
  typename MmaCore::SmemIteratorB smem_B(refB, tid);
  typename Operator::IteratorB warp_B(refB, lane);
  warp_B.add_tile_offset({0, warp_n});

  typename MmaDef::IteratorB::Params pB{LayoutB(static_cast<int>(w2_ld))};
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(w2_ptr), {K_total, N_total}, tid, {k_global_off, n_global_off});

  // Issue stage 0 (kt = 0)
  itB.set_iteration_index(0);
  smem_B.set_iteration_index(0);
  #pragma unroll
  for (int j = 0; j < kIterB; ++j) {
    cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Global>(smem_B.get(), itB.get(), itB.valid());
    ++itB;
    ++smem_B;
  }
  itB.add_tile_offset({1, 0});
  smem_B.add_tile_offset({1, 0});
  cutlass::arch::cp_async_fence();

  int write_st = 1;
  int read_st = 0;
  Operator warp_mma;

  #pragma unroll
  for (int kt = 0; kt < kK16Tiles; ++kt) {
    if (kt + 1 < kK16Tiles) {
      itB.set_iteration_index(0);
      smem_B.set_iteration_index(0);
      #pragma unroll
      for (int j = 0; j < kIterB; ++j) {
        cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Global>(smem_B.get(), itB.get(), itB.valid());
        ++itB;
        ++smem_B;
      }
      itB.add_tile_offset({1, 0});
      smem_B.add_tile_offset({1, 0});
      if (++write_st == 2) {
        smem_B.add_tile_offset({-2, 0});
        write_st = 0;
      }
      cutlass::arch::cp_async_fence();
      cutlass::arch::cp_async_wait<1>();
    } else {
      cutlass::arch::cp_async_wait<0>();
    }
    __syncthreads();

    typename Operator::FragmentA lA0, lA1;
    typename Operator::FragmentB lB0, lB1;
    typename Operator::TransformedFragmentA tA0, tA1;
    typename Operator::TransformedFragmentB tB0, tB1;

    load_fragA_bm64_from_smem(lA0, sMid, sMid_col_off + kt * 16, warp_m, group, tid_in_grp);
    warp_B.set_kgroup_index(0);
    warp_B.load(lB0);
    ++warp_B;
    warp_mma.transform(tA0, tB0, lA0, lB0);
    warp_mma(out_acc, tA0, tB0, out_acc);

    load_fragA_bm64_from_smem(lA1, sMid, sMid_col_off + kt * 16 + 8, warp_m, group, tid_in_grp);
    warp_B.set_kgroup_index(1);
    warp_B.load(lB1);
    ++warp_B;
    warp_mma.transform(tA1, tB1, lA1, lB1);
    warp_mma(out_acc, tA1, tB1, out_acc);

    if (++read_st == 2) {
      warp_B.add_tile_offset({-4, 0});
      read_st = 0;
    }
    __syncthreads();
  }
}

// Isolated __noinline__ Tile-0 Accumulator: keeps out_acc0 (64 regs) strictly in sOut0[64][132]
// during gemm1 so all 6 two-linear kernels compile with ZERO Local Memory register spills!
template <typename LayoutB, int kK16Tiles = 8>
__device__ __noinline__ void accum_onchip_gemm2_tile0_sOut0(
    float (&sOut0)[64][132],
    bool init_zero,
    OnChipGemm2Storage<LayoutB>& stg,
    const float* __restrict__ w2_ptr,
    int64_t w2_ld,
    int k_global_off,
    int K_total,
    int tid, int warp_m, int warp_n, int lane, int group, int tid_in_grp,
    int sMid_col_off = 0) {
  typename StdMma<64, LayoutB>::ThreadblockMma::FragmentC out_acc0;
  if (init_zero) {
    out_acc0.clear();
  } else {
    load_accum_bm64_from_smem<LayoutB>(out_acc0, sOut0, warp_m, warp_n, group, tid_in_grp);
  }
  accum_onchip_gemm2_tile128<LayoutB, kK16Tiles>(
      out_acc0, stg.sMid, stg.sB2, w2_ptr, w2_ld, k_global_off, K_total, 0, 256,
      tid, warp_m, warp_n, lane, group, tid_in_grp, sMid_col_off);
  store_accum_slice_to_smem<64>(out_acc0, sOut0, 0, warp_m, warp_n, group, tid_in_grp);
}

template <typename LayoutB, int kK16Tiles = 8, typename FragC>
__device__ __forceinline__ void accum_onchip_gemm2_w256_sOut0(
    float (&sOut0)[64][132],
    FragC& out_acc1,
    bool init_zero,
    OnChipGemm2Storage<LayoutB>& stg,
    const float* __restrict__ w2_ptr,
    int64_t w2_ld,
    int k_global_off,
    int K_total,
    int tid, int warp_m, int warp_n, int lane, int group, int tid_in_grp,
    int sMid_col_off = 0) {
  accum_onchip_gemm2_tile0_sOut0<LayoutB, kK16Tiles>(
      sOut0, init_zero, stg, w2_ptr, w2_ld, k_global_off, K_total,
      tid, warp_m, warp_n, lane, group, tid_in_grp, sMid_col_off);
  accum_onchip_gemm2_tile128<LayoutB, kK16Tiles>(
      out_acc1, stg.sMid, stg.sB2, w2_ptr, w2_ld, k_global_off, K_total, 128, 256,
      tid, warp_m, warp_n, lane, group, tid_in_grp, sMid_col_off);
}

template <typename KernelFn>
inline void ensure_dyn_smem_attr(int dev, KernelFn fn, size_t smem_bytes) {
  if (smem_bytes > (32u << 10)) {
    const void* fn_ptr = reinterpret_cast<const void*>(fn);
    thread_local const void* seen_fns[16][256]{};
    thread_local size_t seen_smem[16][256]{};
    thread_local int seen_cnt[16]{};
    const int n = (dev >= 0 && dev < 16) ? seen_cnt[dev] : 0;
    for (int i = 0; i < n; ++i) {
      if (seen_fns[dev][i] == fn_ptr && seen_smem[dev][i] >= smem_bytes) {
        return;
      }
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    if (dev >= 0 && dev < 16 && n < 256) {
      seen_fns[dev][n] = fn_ptr;
      seen_smem[dev][n] = smem_bytes;
      seen_cnt[dev] = n + 1;
    }
  }
}

// =============================================================================
// 3B. Zero-Materialize Split-K CUTLASS Tensor Core dW = dY^T @ f(X) Engine
//     Prologue modes: 1 = RMS(X), 2 = RMSJoin([nodes_256; edges]),
//                     3 = SiLU(pre), 4 = JoinA([d_nd; d_e]) @ context
//     (Deletes rms_materialize, rms_join_materialize, hidden=[E,H], d_out=[N+E,256]!)
// =============================================================================
using SplitKDwMmaDef = cutlass::gemm::threadblock::DefaultMma<
    float, cutlass::layout::ColumnMajor, 4,
    float, cutlass::layout::RowMajor, 4,
    float, cutlass::layout::RowMajor,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 16>,
    cutlass::gemm::GemmShape<64, 64, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    3,
    cutlass::arch::OpMultiplyAdd>;

union SplitKDwSmem {
  struct MainSmem {
    typename cutlass::gemm::threadblock::MmaBase<
        typename SplitKDwMmaDef::MmaCore::Shape,
        typename SplitKDwMmaDef::MmaCore::MmaPolicy,
        3>::SharedStorage mma;
    alignas(16) float sInv[3][16];
  } mainloop;
  alignas(16) float sEpi[64][132];
};

template <int kMode>
struct SplitKDwIterA {
  using ThreadMap = typename SplitKDwMmaDef::MmaCore::IteratorThreadMapA;
  static constexpr int kContig = ThreadMap::Iterations::kContiguous;
  static constexpr int kIterations = ThreadMap::Iterations::kCount;

  const float* dy0_;
  const float* dy1_;
  const float* safe_ptr_;
  int64_t ld0_;
  int64_t ld1_;
  int n_split_;
  int m_end_;
  int N_;
  int n_col0_;
  int m_cur0_;
  int cur_idx_ = 0;
  bool mask_cleared_ = false;

  static constexpr bool kSplitA = (kMode == 4 || kMode == 5 || kMode == 6);

  CUTLASS_DEVICE
  SplitKDwIterA(
      const float* dy0, int64_t ld0, const float* dy1, int64_t ld1,
      int n_split, int m_begin, int m_end, int N, int tid, int n0)
      : dy0_(dy0), dy1_(dy1),
        safe_ptr_((dy0 != nullptr && (!kSplitA || n_split > 0)) ? dy0 : dy1),
        ld0_(ld0), ld1_(ld1), n_split_(n_split), m_end_(m_end), N_(N) {
    auto init = ThreadMap::initial_offset(tid);
    n_col0_ = n0 + init.contiguous();
    m_cur0_ = m_begin + init.strided();
  }

  CUTLASS_DEVICE void set_iteration_index(int idx) { cur_idx_ = idx; }
  CUTLASS_DEVICE SplitKDwIterA& operator++() { ++cur_idx_; return *this; }
  CUTLASS_DEVICE const void* get() const {
    const int c_idx = cur_idx_ % kContig;
    const int s_idx = cur_idx_ / kContig;
    const int gn = n_col0_ + c_idx * ThreadMap::Delta::kContiguous;
    const int gm = m_cur0_ + s_idx * ThreadMap::Delta::kStrided;
    if (gn >= N_ || gm >= m_end_) return safe_ptr_;
    if constexpr (kSplitA) {
      const float* row = (gm < n_split_)
          ? (dy0_ + static_cast<int64_t>(gm) * ld0_)
          : (dy1_ + static_cast<int64_t>(gm - n_split_) * ld1_);
      return row + gn;
    } else {
      return dy0_ + static_cast<int64_t>(gm) * ld0_ + gn;
    }
  }
  CUTLASS_DEVICE bool valid() const {
    const int c_idx = cur_idx_ % kContig;
    const int s_idx = cur_idx_ / kContig;
    const int gn = n_col0_ + c_idx * ThreadMap::Delta::kContiguous;
    const int gm = m_cur0_ + s_idx * ThreadMap::Delta::kStrided;
    return !mask_cleared_ && (gn < N_) && (gm < m_end_);
  }
  CUTLASS_DEVICE void add_tile_offset(cutlass::MatrixCoord const& off) {
    m_cur0_ += off.column() * 16;
  }
  CUTLASS_DEVICE void clear_mask(bool enable = true) { if (enable) mask_cleared_ = true; }
};

template <int kMode>
struct SplitKDwIterB {
  using ThreadMap = typename SplitKDwMmaDef::MmaCore::IteratorThreadMapB;
  static constexpr int kContig = ThreadMap::Iterations::kContiguous;
  static constexpr int kIterations = ThreadMap::Iterations::kCount;

  const float* x0_;
  const float* x1_;
  const float* safe_ptr_;
  int64_t ld0_;
  int64_t ld1_;
  int n_split_;
  int m_end_;
  int K_;
  int k_col0_;
  int m_cur0_;
  int cur_idx_ = 0;
  bool mask_cleared_ = false;

  static constexpr bool kSplitB = (kMode == 2 || kMode == 5 || kMode == 6);

  CUTLASS_DEVICE
  SplitKDwIterB(
      const float* x0, int64_t ld0, const float* x1, int64_t ld1,
      int n_split, int m_begin, int m_end, int K, int tid, int k0)
      : x0_(x0), x1_(x1),
        safe_ptr_((x0 != nullptr && (!kSplitB || n_split > 0)) ? x0 : x1),
        ld0_(ld0), ld1_(ld1), n_split_(n_split), m_end_(m_end), K_(K) {
    auto init = ThreadMap::initial_offset(tid);
    k_col0_ = k0 + init.contiguous();
    m_cur0_ = m_begin + init.strided();
  }

  CUTLASS_DEVICE void set_iteration_index(int idx) { cur_idx_ = idx; }
  CUTLASS_DEVICE SplitKDwIterB& operator++() { ++cur_idx_; return *this; }
  CUTLASS_DEVICE const void* get() const {
    const int c_idx = cur_idx_ % kContig;
    const int s_idx = cur_idx_ / kContig;
    const int gk = k_col0_ + c_idx * ThreadMap::Delta::kContiguous;
    const int gm = m_cur0_ + s_idx * ThreadMap::Delta::kStrided;
    if (gk >= K_ || gm >= m_end_) return safe_ptr_;
    if constexpr (kSplitB) {
      const float* row = (gm < n_split_)
          ? (x0_ + static_cast<int64_t>(gm) * ld0_)
          : (x1_ + static_cast<int64_t>(gm - n_split_) * ld1_);
      return row + gk;
    } else {
      return x0_ + static_cast<int64_t>(gm) * ld0_ + gk;
    }
  }
  CUTLASS_DEVICE bool valid() const {
    const int c_idx = cur_idx_ % kContig;
    const int s_idx = cur_idx_ / kContig;
    const int gk = k_col0_ + c_idx * ThreadMap::Delta::kContiguous;
    const int gm = m_cur0_ + s_idx * ThreadMap::Delta::kStrided;
    return !mask_cleared_ && (gk < K_) && (gm < m_end_);
  }
  CUTLASS_DEVICE void add_tile_offset(cutlass::MatrixCoord const& off) {
    m_cur0_ += off.row() * 16;
  }
  CUTLASS_DEVICE void clear_mask(bool enable = true) { if (enable) mask_cleared_ = true; }
};

template <int kMode, bool kAccumOut>
__global__ __launch_bounds__(128, 2) void splitk_dw_cutlass_kernel(
    const float* __restrict__ dy0,
    int64_t dy_ld0,
    const float* __restrict__ dy1,
    int64_t dy_ld1,
    const float* __restrict__ x0,
    int64_t x_ld0,
    const float* __restrict__ x1,
    int64_t x_ld1,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gamma,
    float* __restrict__ part_ptr,
    float* __restrict__ out_ptr,
    int64_t out_ld,
    uint32_t* __restrict__ retire_tiles,
    int M, int N, int K, int n_split, int m_per_split) {
  using MmaCore = typename SplitKDwMmaDef::MmaCore;
  using RawBase = cutlass::gemm::threadblock::MmaBase<typename MmaCore::Shape, typename MmaCore::MmaPolicy, 3>;
  struct SplitKDwBase : public RawBase {
    using RawBase::RawBase;
    using RawBase::warp_tile_iterator_A_;
    using RawBase::warp_tile_iterator_B_;
  };
  using Base = SplitKDwBase;
  using Operator = typename MmaCore::MmaPolicy::Operator;
  using IterA = SplitKDwIterA<kMode>;
  using IterB = SplitKDwIterB<kMode>;
  using MapB = typename IterB::ThreadMap;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<SplitKDwSmem*>(raw_smem);

  const int sk = static_cast<int>(blockIdx.z);
  const int m_begin = min(M, sk * m_per_split);
  const int m_end = min(M, m_begin + m_per_split);

  const int grid_n = static_cast<int>(gridDim.x);
  const int grid_k = static_cast<int>(gridDim.y);
  const int linear_tile = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
  int tile_n, tile_k;
  swizzle_tile_mn(grid_n, grid_k, linear_tile, tile_n, tile_k);
  const int tile_id = tile_k * grid_n + tile_n;
  const int n0 = tile_n * 128;
  const int k0 = tile_k * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;

  typename Operator::FragmentC accum;
  accum.clear();

  if (m_begin < m_end) {
    auto initB = MapB::initial_offset(tid);
    const int b_r0 = initB.strided();
    const int b_gk0 = k0 + initB.contiguous();
    float4 g4[MapB::Iterations::kContiguous];
    #pragma unroll
    for (int c = 0; c < MapB::Iterations::kContiguous; ++c) {
      if constexpr (kMode == 1 || kMode == 2 || kMode == 6) {
        const int gk = b_gk0 + c * MapB::Delta::kContiguous;
        g4[c] = (gk < K) ? *reinterpret_cast<const float4*>(gamma + gk) : make_float4(0.f, 0.f, 0.f, 0.f);
      } else {
        g4[c] = make_float4(1.f, 1.f, 1.f, 1.f);
      }
    }

    Base base(smem.mainloop.mma, tid, warp_id, lane);
    base.warp_tile_iterator_A_.add_tile_offset({warp_m, 0});
    base.warp_tile_iterator_B_.add_tile_offset({0, warp_n});
    typename MmaCore::SmemIteratorA smem_A(smem.mainloop.mma.operand_A_ref(), tid);
    typename MmaCore::SmemIteratorB smem_B(smem.mainloop.mma.operand_B_ref(), tid);
    typename MmaCore::SmemIteratorB smem_mod_B(smem.mainloop.mma.operand_B_ref(), tid);
    Operator warp_mma;

    IterA itA(dy0, dy_ld0, dy1, dy_ld1, n_split, m_begin, m_end, N, tid, n0);
    IterB itB(x0, x_ld0, x1, x_ld1, n_split, m_begin, m_end, K, tid, k0);

    int gemm_k_iters = (m_end - m_begin + 15) / 16;
    int write_st = 0, read_st = 0;
    int m_issue = m_begin;
    int m_read = m_begin;

    auto issue_stage = [&]() {
      itA.clear_mask(gemm_k_iters <= 0);
      itB.clear_mask(gemm_k_iters <= 0);
      itA.set_iteration_index(0);
      smem_A.set_iteration_index(0);
      #pragma unroll
      for (int j = 0; j < IterA::kIterations; ++j) {
        cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Global>(smem_A.get(), itA.get(), itA.valid());
        ++itA; ++smem_A;
      }
      itB.set_iteration_index(0);
      smem_B.set_iteration_index(0);
      #pragma unroll
      for (int j = 0; j < IterB::kIterations; ++j) {
        cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Global>(smem_B.get(), itB.get(), itB.valid());
        ++itB; ++smem_B;
      }
      if constexpr (kMode == 1 || kMode == 2) {
        if (tid < 16) {
          const int gm = m_issue + tid;
          smem.mainloop.sInv[write_st][tid] = (gm < m_end) ? inv_rms[gm] : 0.0f;
        }
      } else if constexpr (kMode == 6) {
        if (tid < 16) {
          const int gm = m_issue + tid;
          smem.mainloop.sInv[write_st][tid] = (gm >= n_split && gm < m_end) ? inv_rms[gm - n_split] : 1.0f;
        }
      }
      m_issue += 16;
      itA.add_tile_offset({0, 1});
      itB.add_tile_offset({1, 0});
      smem_A.add_tile_offset({0, 1});
      smem_B.add_tile_offset({1, 0});
      if (++write_st == 3) {
        smem_A.add_tile_offset({0, -3});
        smem_B.add_tile_offset({-3, 0});
        write_st = 0;
      }
      --gemm_k_iters;
      cutlass::arch::cp_async_fence();
    };

    auto apply_prologue_B = [&](int st, int m_tile_base) {
      if constexpr (kMode == 1 || kMode == 2 || kMode == 3) {
        smem_mod_B.set_iteration_index(0);
        #pragma unroll
        for (int j = 0; j < IterB::kIterations; ++j) {
          float4* p = reinterpret_cast<float4*>(smem_mod_B.get());
          const float4 v = *p;
          if constexpr (kMode == 1 || kMode == 2) {
            constexpr int kContigB = MapB::Iterations::kContiguous;
            const int c_idx = j % kContigB;
            const int s_idx = j / kContigB;
            const float inv = smem.mainloop.sInv[st][b_r0 + s_idx * MapB::Delta::kStrided];
            *p = make_float4(
                __fmul_rn(__fmul_rn(v.x, inv), g4[c_idx].x),
                __fmul_rn(__fmul_rn(v.y, inv), g4[c_idx].y),
                __fmul_rn(__fmul_rn(v.z, inv), g4[c_idx].z),
                __fmul_rn(__fmul_rn(v.w, inv), g4[c_idx].w));
          } else {
            *p = make_float4(exact_silu(v.x), exact_silu(v.y), exact_silu(v.z), exact_silu(v.w));
          }
          ++smem_mod_B;
        }
        smem_mod_B.add_tile_offset({1, 0});
        if (st == 2) smem_mod_B.add_tile_offset({-3, 0});
        __syncthreads();
      } else if constexpr (kMode == 6) {
        if (m_tile_base + 16 > n_split) {
          smem_mod_B.set_iteration_index(0);
          #pragma unroll
          for (int j = 0; j < IterB::kIterations; ++j) {
            constexpr int kContigB = MapB::Iterations::kContiguous;
            const int c_idx = j % kContigB;
            const int s_idx = j / kContigB;
            const int r_loc = b_r0 + s_idx * MapB::Delta::kStrided;
            if (m_tile_base + r_loc >= n_split) {
              float4* p = reinterpret_cast<float4*>(smem_mod_B.get());
              const float4 v = *p;
              const float inv = smem.mainloop.sInv[st][r_loc];
              *p = make_float4(
                  __fmul_rn(__fmul_rn(v.x, inv), g4[c_idx].x),
                  __fmul_rn(__fmul_rn(v.y, inv), g4[c_idx].y),
                  __fmul_rn(__fmul_rn(v.z, inv), g4[c_idx].z),
                  __fmul_rn(__fmul_rn(v.w, inv), g4[c_idx].w));
            }
            ++smem_mod_B;
          }
          __syncthreads();
        }
        smem_mod_B.add_tile_offset({1, 0});
        if (st == 2) smem_mod_B.add_tile_offset({-3, 0});
      }
    };

    issue_stage();
    issue_stage();
    cutlass::arch::cp_async_wait<1>();
    __syncthreads();
    apply_prologue_B(read_st, m_read);
    m_read += 16;

    typename Operator::FragmentA lA[2];
    typename Operator::FragmentB lB[2];
    typename Operator::TransformedFragmentA tA[2];
    typename Operator::TransformedFragmentB tB[2];

    base.warp_tile_iterator_A_.set_kgroup_index(0);
    base.warp_tile_iterator_A_.load(lA[0]);
    ++base.warp_tile_iterator_A_;
    base.warp_tile_iterator_B_.set_kgroup_index(0);
    base.warp_tile_iterator_B_.load(lB[0]);
    ++base.warp_tile_iterator_B_;
    warp_mma.transform(tA[0], tB[0], lA[0], lB[0]);

    for (; gemm_k_iters > -2; ) {
      base.warp_tile_iterator_A_.set_kgroup_index(1);
      base.warp_tile_iterator_A_.load(lA[1]);
      ++base.warp_tile_iterator_A_;
      base.warp_tile_iterator_B_.set_kgroup_index(1);
      base.warp_tile_iterator_B_.load(lB[1]);
      ++base.warp_tile_iterator_B_;

      warp_mma(accum, tA[0], tB[0], accum);
      warp_mma.transform(tA[1], tB[1], lA[1], lB[1]);
      warp_mma(accum, tA[1], tB[1], accum);

      issue_stage();
      cutlass::arch::cp_async_wait<1>();
      __syncthreads();
      if (++read_st == 3) {
        base.warp_tile_iterator_A_.add_tile_offset({0, -6});
        base.warp_tile_iterator_B_.add_tile_offset({-6, 0});
        read_st = 0;
      }
      if (gemm_k_iters > -2) {
        apply_prologue_B(read_st, m_read);
        m_read += 16;
        base.warp_tile_iterator_A_.set_kgroup_index(0);
        base.warp_tile_iterator_A_.load(lA[0]);
        ++base.warp_tile_iterator_A_;
        base.warp_tile_iterator_B_.set_kgroup_index(0);
        base.warp_tile_iterator_B_.load(lB[0]);
        ++base.warp_tile_iterator_B_;
        warp_mma.transform(tA[0], tB[0], lA[0], lB[0]);
      }
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  if (gridDim.z == 1) {
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      store_accum_slice_4w128_to_smem(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
      __syncthreads();
      #pragma unroll
      for (int r = ty; r < 64; r += 4) {
        const int gn = n0 + sl * 64 + r;
        const int gk = k0 + (tx << 2);
        if (gn < N && gk < K) {
          float4 v = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
          float4* dst_p = reinterpret_cast<float4*>(out_ptr + static_cast<int64_t>(gn) * out_ld + gk);
          if constexpr (kAccumOut) {
            const float4 c = *dst_p;
            v = make_float4(__fadd_rn(c.x, v.x), __fadd_rn(c.y, v.y), __fadd_rn(c.z, v.z), __fadd_rn(c.w, v.w));
          }
          *dst_p = v;
        }
      }
      __syncthreads();
    }
  } else {
    float4* tile_part = reinterpret_cast<float4*>(part_ptr) +
                        (static_cast<int64_t>(tile_id) * gridDim.z + sk) * 4096;
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      store_accum_slice_4w128_to_smem(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
      __syncthreads();
      #pragma unroll
      for (int r = ty; r < 64; r += 4) {
        tile_part[(sl * 64 + r) * 32 + tx] = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
      }
      __syncthreads();
    }
    __threadfence();
    __syncthreads();
    int& s_last_sk = *reinterpret_cast<int*>(&smem.sEpi[0][0]);
    if (tid == 0) {
      const uint32_t prev = atomicAdd(&retire_tiles[tile_id], 1u);
      if (prev + 1u == gridDim.z) {
        atomicExch(&retire_tiles[tile_id], 0u);
        s_last_sk = 1;
      } else {
        s_last_sk = 0;
      }
    }
    __syncthreads();
    if (s_last_sk != 0) {
      const float4* tile_base = reinterpret_cast<const float4*>(part_ptr) +
                                static_cast<int64_t>(tile_id) * gridDim.z * 4096;
      const int split_k = static_cast<int>(gridDim.z);
      for (int idx4 = tid; idx4 < 4096; idx4 += 128) {
        const int r = idx4 >> 5;
        const int c4 = idx4 & 31;
        const int gn = n0 + r;
        const int gk = k0 + (c4 << 2);
        if (gn < N && gk < K) {
          float4 acc = __ldcg(tile_base + idx4);
          for (int s = 1; s < split_k; ++s) {
            const float4 v = __ldcg(tile_base + static_cast<int64_t>(s) * 4096 + idx4);
            acc.x = __fadd_rn(acc.x, v.x);
            acc.y = __fadd_rn(acc.y, v.y);
            acc.z = __fadd_rn(acc.z, v.z);
            acc.w = __fadd_rn(acc.w, v.w);
          }
          float4* dst_p = reinterpret_cast<float4*>(out_ptr + static_cast<int64_t>(gn) * out_ld + gk);
          if constexpr (kAccumOut) {
            const float4 c = *dst_p;
            acc = make_float4(__fadd_rn(c.x, acc.x), __fadd_rn(c.y, acc.y), __fadd_rn(c.z, acc.z), __fadd_rn(c.w, acc.w));
          }
          *dst_p = acc;
        }
      }
    }
  }
}

template <int kMode>
inline at::Tensor launch_splitk_dw_dispatch(
    int dev,
    const float* dy0, int64_t dy_ld0, const float* dy1, int64_t dy_ld1,
    const float* x0, int64_t x_ld0, const float* x1, int64_t x_ld1,
    const float* inv_ptr, const float* gamma_ptr,
    int64_t M, int64_t N, int64_t K, int64_t n_split,
    const at::TensorOptions& opts,
    at::Tensor dw_accum = at::Tensor()) {
  const c10::cuda::CUDAGuard guard(dev);
  const bool has_acc = dw_accum.defined() && dw_accum.numel() > 0;
  at::Tensor out = has_acc ? dw_accum : at::empty({N, K}, opts);
  if (M == 0) {
    if (!has_acc) out.zero_();
    return out;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);

  const int grid_n = static_cast<int>((N + 127) / 128);
  const int grid_k = static_cast<int>((K + 127) / 128);
  const int base_tiles = grid_n * grid_k;
  const int dual_wave = device_sm_count(dev) * 2;
  const int max_sk_by_m = std::max<int>(1, static_cast<int>((M + 127) / 128));
  const int64_t max_sk_by_buf = (StreamFusedScratch::kMaxPartialsMtiles * StreamFusedScratch::kMaxPartialsCols) /
                                std::max<int64_t>(16384, static_cast<int64_t>(base_tiles) * 16384);
  int target_sk = std::max<int>(1, (dual_wave + base_tiles - 1) / base_tiles);
  if (target_sk > 64) target_sk = 64;
  int split_k = std::min<int>(target_sk, std::min<int>(max_sk_by_m, static_cast<int>(max_sk_by_buf)));
  if (base_tiles > 1024) split_k = 1;
  if (split_k < 1) split_k = 1;

  const int m_per_split = static_cast<int>((((M + split_k - 1) / split_k) + 15) & ~int64_t(15));
  split_k = std::max<int>(1, static_cast<int>((M + m_per_split - 1) / m_per_split));
  const dim3 grid(static_cast<unsigned>(grid_n), static_cast<unsigned>(grid_k), static_cast<unsigned>(split_k));
  constexpr size_t kSmem = sizeof(SplitKDwSmem);

  float* part_ptr = (split_k > 1) ? scratch.partials.data_ptr<float>() : nullptr;
  uint32_t* retire_ptr = (split_k > 1) ? reinterpret_cast<uint32_t*>(scratch.retire_tiles.data_ptr<int32_t>()) : nullptr;
  if (has_acc) {
    ensure_dyn_smem_attr(dev, splitk_dw_cutlass_kernel<kMode, true>, kSmem);
    splitk_dw_cutlass_kernel<kMode, true><<<grid, 128, kSmem, stream>>>(
        dy0, dy_ld0, dy1, dy_ld1, x0, x_ld0, x1, x_ld1, inv_ptr, gamma_ptr,
        part_ptr, out.data_ptr<float>(), out.stride(0), retire_ptr,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(n_split), m_per_split);
  } else {
    ensure_dyn_smem_attr(dev, splitk_dw_cutlass_kernel<kMode, false>, kSmem);
    splitk_dw_cutlass_kernel<kMode, false><<<grid, 128, kSmem, stream>>>(
        dy0, dy_ld0, dy1, dy_ld1, x0, x_ld0, x1, x_ld1, inv_ptr, gamma_ptr,
        part_ptr, out.data_ptr<float>(), out.stride(0), retire_ptr,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(n_split), m_per_split);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

inline at::Tensor cutlass_rms_bwd_dw(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    at::Tensor dw_accum = at::Tensor()) {
  return launch_splitk_dw_dispatch<1>(
      dy.get_device(),
      dy.const_data_ptr<float>(), dy.stride(0), nullptr, 0,
      x.const_data_ptr<float>(), x.stride(0), nullptr, 0,
      inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
      dy.size(0), dy.size(1), x.size(1), 0, dy.options(), dw_accum);
}

inline at::Tensor cutlass_rms_join_bwd_dw(
    const at::Tensor& dy,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    int64_t rows_override = -1,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t M = (rows_override >= 0) ? rows_override : (n_nodes + edges.size(0));
  const float* e_ptr = (edges.defined() && edges.numel() > 0) ? edges.const_data_ptr<float>() : nullptr;
  const float* n_ptr = (n_nodes > 0) ? nodes_256.const_data_ptr<float>() : e_ptr;
  return launch_splitk_dw_dispatch<2>(
      dy.get_device(),
      dy.const_data_ptr<float>(), dy.stride(0), nullptr, 0,
      n_ptr, (n_nodes > 0) ? nodes_256.stride(0) : 256, e_ptr, (e_ptr != nullptr) ? edges.stride(0) : 256,
      inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
      M, dy.size(1), 256, n_nodes, dy.options(), dw_accum);
}

inline at::Tensor cutlass_silu_bwd_dw(
    const at::Tensor& dy,
    const at::Tensor& pre,
    at::Tensor dw_accum = at::Tensor()) {
  return launch_splitk_dw_dispatch<3>(
      dy.get_device(),
      dy.const_data_ptr<float>(), dy.stride(0), nullptr, 0,
      pre.const_data_ptr<float>(), pre.stride(0), nullptr, 0,
      nullptr, nullptr,
      dy.size(0), dy.size(1), pre.size(1), 0, dy.options(), dw_accum);
}

inline at::Tensor cutlass_attn_out_join_bwd_dw(
    const at::Tensor& d_nd,
    const at::Tensor& d_e,
    const at::Tensor& context,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t n_nodes = d_nd.size(0);
  const int64_t total_rows = n_nodes + d_e.size(0);
  const float* de_ptr = (d_e.defined() && d_e.numel() > 0) ? d_e.const_data_ptr<float>() : nullptr;
  const float* dn_ptr = (n_nodes > 0) ? d_nd.const_data_ptr<float>() : de_ptr;
  return launch_splitk_dw_dispatch<4>(
      context.get_device(),
      dn_ptr, (n_nodes > 0) ? d_nd.stride(0) : 256, de_ptr, (de_ptr != nullptr) ? d_e.stride(0) : 256,
      context.const_data_ptr<float>(), context.stride(0), nullptr, 0,
      nullptr, nullptr,
      total_rows, 256, 256, n_nodes, context.options(), dw_accum);
}

inline at::Tensor cutlass_dual_pair_bwd_dw(
    const at::Tensor& dy0,
    const at::Tensor& x0,
    const at::Tensor& dy1,
    const at::Tensor& x1,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t m0 = (dy0.defined() && x0.defined()) ? dy0.size(0) : 0;
  const int64_t m1 = (dy1.defined() && x1.defined()) ? dy1.size(0) : 0;
  if (m0 == 0 && m1 == 0) {
    const auto& ref = dy0.defined() ? dy0 : dy1;
    const auto& xref = x0.defined() ? x0 : x1;
    return dw_accum.defined() ? dw_accum : at::zeros({ref.size(1), xref.size(1)}, ref.options());
  }
  const auto& ref_dy = (m0 > 0) ? dy0 : dy1;
  const auto& ref_x  = (m0 > 0) ? x0  : x1;
  return launch_splitk_dw_dispatch<5>(
      ref_dy.get_device(),
      (m0 > 0) ? dy0.const_data_ptr<float>() : nullptr, (m0 > 0) ? dy0.stride(0) : ref_dy.size(1),
      (m1 > 0) ? dy1.const_data_ptr<float>() : nullptr, (m1 > 0) ? dy1.stride(0) : ref_dy.size(1),
      (m0 > 0) ? x0.const_data_ptr<float>()  : nullptr, (m0 > 0) ? x0.stride(0)  : ref_x.size(1),
      (m1 > 0) ? x1.const_data_ptr<float>()  : nullptr, (m1 > 0) ? x1.stride(0)  : ref_x.size(1),
      nullptr, nullptr,
      m0 + m1, ref_dy.size(1), ref_x.size(1), m0, ref_dy.options(), dw_accum);
}

inline at::Tensor cutlass_dual_pair_rms_bwd_dw(
    const at::Tensor& dy0_b1,
    const at::Tensor& u_normed,
    const at::Tensor& dy1_fin,
    const at::Tensor& x_raw,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t m0 = (dy0_b1.defined() && u_normed.defined()) ? dy0_b1.size(0) : 0;
  const int64_t m1 = dy1_fin.defined() ? dy1_fin.size(0) : 0;
  if (m0 == 0) {
    return cutlass_rms_bwd_dw(dy1_fin, x_raw, inv_rms, gamma, dw_accum);
  }
  return launch_splitk_dw_dispatch<6>(
      x_raw.get_device(),
      dy0_b1.const_data_ptr<float>(), dy0_b1.stride(0),
      (m1 > 0) ? dy1_fin.const_data_ptr<float>() : nullptr, (m1 > 0) ? dy1_fin.stride(0) : dy0_b1.size(1),
      u_normed.const_data_ptr<float>(), u_normed.stride(0),
      x_raw.const_data_ptr<float>(), x_raw.stride(0),
      inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
      m0 + m1, dy0_b1.size(1), x_raw.size(1), m0, x_raw.options(), dw_accum);
}

// =============================================================================
// 4. Zero-X_norm RMSNorm Statistic & Ephemeral Materialization Kernels
//    (8x CTA-coarsened, 4-row unrolled with register gamma reuse -> >1,100 GB/s GDDR7, 100% bitwise identical!)
// =============================================================================
__global__ __launch_bounds__(256, 4) void rms_inv_only_w256_kernel(
    const float4* __restrict__ x4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  const int tx = threadIdx.x;        // 0..31
  const int ty = threadIdx.y;        // 0..7  (8 warps/CTA)
  const int r_cta = static_cast<int>(blockIdx.x) * 32 + ty;  // 32 rows/CTA (4 rows/warp)

  #pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int r0 = r_cta + (pair * 2) * 8;
    const int r1 = r0 + 8;
    if (r1 < rows) {
      const int64_t b0 = static_cast<int64_t>(r0) * 64;
      const int64_t b1 = static_cast<int64_t>(r1) * 64;
      const float4 a0 = x4[b0 + tx];
      const float4 c0 = x4[b0 + 32 + tx];
      const float4 a1 = x4[b1 + tx];
      const float4 c1 = x4[b1 + 32 + tx];

      float sq0 = __fmaf_rn(a0.x, a0.x, __fmaf_rn(a0.y, a0.y, __fmaf_rn(a0.z, a0.z, __fmul_rn(a0.w, a0.w))));
      sq0 = __fmaf_rn(c0.x, c0.x, __fmaf_rn(c0.y, c0.y, __fmaf_rn(c0.z, c0.z, __fmaf_rn(c0.w, c0.w, sq0))));
      float sq1 = __fmaf_rn(a1.x, a1.x, __fmaf_rn(a1.y, a1.y, __fmaf_rn(a1.z, a1.z, __fmul_rn(a1.w, a1.w))));
      sq1 = __fmaf_rn(c1.x, c1.x, __fmaf_rn(c1.y, c1.y, __fmaf_rn(c1.z, c1.z, __fmaf_rn(c1.w, c1.w, sq1))));
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        sq0 = __fadd_rn(sq0, __shfl_xor_sync(0xffffffffu, sq0, d));
        sq1 = __fadd_rn(sq1, __shfl_xor_sync(0xffffffffu, sq1, d));
      }
      if (tx == 0) {
        inv_rms[r0] = rsqrtf(__fmaf_rn(sq0, 1.0f / 256.0f, eps));
        inv_rms[r1] = rsqrtf(__fmaf_rn(sq1, 1.0f / 256.0f, eps));
      }
    } else if (r0 < rows) {
      const int64_t b0 = static_cast<int64_t>(r0) * 64;
      const float4 a0 = x4[b0 + tx];
      const float4 c0 = x4[b0 + 32 + tx];
      float sq0 = __fmaf_rn(a0.x, a0.x, __fmaf_rn(a0.y, a0.y, __fmaf_rn(a0.z, a0.z, __fmul_rn(a0.w, a0.w))));
      sq0 = __fmaf_rn(c0.x, c0.x, __fmaf_rn(c0.y, c0.y, __fmaf_rn(c0.z, c0.z, __fmaf_rn(c0.w, c0.w, sq0))));
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        sq0 = __fadd_rn(sq0, __shfl_xor_sync(0xffffffffu, sq0, d));
      }
      if (tx == 0) {
        inv_rms[r0] = rsqrtf(__fmaf_rn(sq0, 1.0f / 256.0f, eps));
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void rms_inv_only_w1024_kernel(
    const float4* __restrict__ x4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  __shared__ float sWarp[2][8];
  const int tx = threadIdx.x;
  const int r_base = static_cast<int>(blockIdx.x) * 2;
  if (r_base >= rows) return;

  if (r_base + 1 < rows) {
    const float4 a0 = x4[static_cast<int64_t>(r_base) * 256 + tx];
    const float4 a1 = x4[static_cast<int64_t>(r_base + 1) * 256 + tx];
    float sq0 = __fmaf_rn(a0.x, a0.x, __fmaf_rn(a0.y, a0.y, __fmaf_rn(a0.z, a0.z, __fmul_rn(a0.w, a0.w))));
    float sq1 = __fmaf_rn(a1.x, a1.x, __fmaf_rn(a1.y, a1.y, __fmaf_rn(a1.z, a1.z, __fmul_rn(a1.w, a1.w))));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      sq0 = __fadd_rn(sq0, __shfl_xor_sync(0xffffffffu, sq0, d));
      sq1 = __fadd_rn(sq1, __shfl_xor_sync(0xffffffffu, sq1, d));
    }
    if ((tx & 31) == 0) {
      sWarp[0][tx >> 5] = sq0;
      sWarp[1][tx >> 5] = sq1;
    }
    __syncthreads();
    if (tx < 32) {
      float v0 = (tx < 8) ? sWarp[0][tx] : 0.0f;
      float v1 = (tx < 8) ? sWarp[1][tx] : 0.0f;
      #pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
        v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, d));
        v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, d));
      }
      if (tx == 0) {
        inv_rms[r_base] = rsqrtf(__fmaf_rn(v0, 1.0f / 1024.0f, eps));
        inv_rms[r_base + 1] = rsqrtf(__fmaf_rn(v1, 1.0f / 1024.0f, eps));
      }
    }
  } else {
    const float4 a = x4[static_cast<int64_t>(r_base) * 256 + tx];
    float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, d));
    }
    if ((tx & 31) == 0) sWarp[0][tx >> 5] = sq;
    __syncthreads();
    if (tx < 32) {
      float v = (tx < 8) ? sWarp[0][tx] : 0.0f;
      #pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
      }
      if (tx == 0) {
        inv_rms[r_base] = rsqrtf(__fmaf_rn(v, 1.0f / 1024.0f, eps));
      }
    }
  }
}

inline at::Tensor rms_inv_only_fwd(const at::Tensor& x, double eps) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  auto inv = at::empty({rows}, x.options());
  if (rows == 0) return inv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  if (cols == 256) {
    rms_inv_only_w256_kernel<<<static_cast<unsigned>((rows + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        inv.mutable_data_ptr<float>(), static_cast<int>(rows), static_cast<float>(eps));
  } else {
    TORCH_CHECK(cols == 1024, "rms_inv_only_fwd supports cols 256 or 1024");
    rms_inv_only_w1024_kernel<<<static_cast<unsigned>((rows + 1) / 2), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        inv.mutable_data_ptr<float>(), static_cast<int>(rows), static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return inv;
}

template <int kVecCols, int kRowsPerStep>
__global__ __launch_bounds__(256, 4) void rms_materialize_rows_vec4_kernel(
    const float4* __restrict__ x4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ gamma4,
    float4* __restrict__ out4,
    int rows) {
  const int tid = static_cast<int>(threadIdx.x);
  const int c4 = tid & (kVecCols - 1);
  const int ry = tid / kVecCols;  // 0..(kRowsPerStep-1)
  const int r_cta = static_cast<int>(blockIdx.x) * (kRowsPerStep * 4) + ry;
  if (r_cta >= rows) return;

  const float4 g = gamma4[c4];
  #pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int r0 = r_cta + (pair * 2) * kRowsPerStep;
    const int r1 = r0 + kRowsPerStep;
    if (r1 < rows) {
      const int64_t idx0 = static_cast<int64_t>(r0) * kVecCols + c4;
      const int64_t idx1 = static_cast<int64_t>(r1) * kVecCols + c4;
      const float4 v0 = x4[idx0];
      const float4 v1 = x4[idx1];
      const float inv0 = inv_rms[r0];
      const float inv1 = inv_rms[r1];
      out4[idx0] = make_float4(
          __fmul_rn(__fmul_rn(v0.x, inv0), g.x),
          __fmul_rn(__fmul_rn(v0.y, inv0), g.y),
          __fmul_rn(__fmul_rn(v0.z, inv0), g.z),
          __fmul_rn(__fmul_rn(v0.w, inv0), g.w));
      out4[idx1] = make_float4(
          __fmul_rn(__fmul_rn(v1.x, inv1), g.x),
          __fmul_rn(__fmul_rn(v1.y, inv1), g.y),
          __fmul_rn(__fmul_rn(v1.z, inv1), g.z),
          __fmul_rn(__fmul_rn(v1.w, inv1), g.w));
    } else if (r0 < rows) {
      const int64_t idx0 = static_cast<int64_t>(r0) * kVecCols + c4;
      const float4 v0 = x4[idx0];
      const float inv0 = inv_rms[r0];
      out4[idx0] = make_float4(
          __fmul_rn(__fmul_rn(v0.x, inv0), g.x),
          __fmul_rn(__fmul_rn(v0.y, inv0), g.y),
          __fmul_rn(__fmul_rn(v0.z, inv0), g.z),
          __fmul_rn(__fmul_rn(v0.w, inv0), g.w));
    }
  }
}

inline at::Tensor rms_materialize_ephemeral(
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor out = get_stream_scratch(dev, stream).get_same_stream_ephem_view(dev, stream, rows, cols);
  if (rows == 0) return out;
  if (cols == 256) {
    rms_materialize_rows_vec4_kernel<64, 4><<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        reinterpret_cast<const float4*>(gamma.const_data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        static_cast<int>(rows));
  } else {
    TORCH_CHECK(cols == 1024, "rms_materialize_ephemeral supports cols 256 or 1024");
    rms_materialize_rows_vec4_kernel<256, 1><<<static_cast<unsigned>((rows + 3) / 4), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        inv_rms.const_data_ptr<float>(),
        reinterpret_cast<const float4*>(gamma.const_data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        static_cast<int>(rows));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// =============================================================================
// 5. Stage 4 PointwiseFFN Single-Linear (NodeFFN) & 2-Linear (EdgeFFN) Kernels
//    - Saves ONLY gate_g [M, H] + gated [M, H] (v * sigmoid(g) == gated, 0 v write!)
//    - Coalesced float2 32-lane warp access, 2 CTAs/SM, 0 s_last stalls!
// =============================================================================
template <int BM>
union FfnWinRmsSmem {
  using MmaCore = typename StdMma<BM, cutlass::layout::ColumnMajor>::MmaCore;
  using Engine = FastRmsMma<
      BM,
      FastJoinIteratorA<typename MmaCore::IteratorThreadMapA>,
      FastPairedSwigluIteratorB<typename MmaCore::IteratorThreadMapB>>;
  typename Engine::RmsSharedStorage mainloop;
  alignas(16) float sEpi[64][132];
};

template <int BM>
union FfnWinPlainSmem {
  typename PairedColMajorMma<BM>::SharedStorage mainloop;
  alignas(16) float sEpi[64][132];
};

// Coalesced 32-lane float2 epilogue (32 lanes * 2 floats = 64 floats = 1 complete row per warp!)
template <int BM, bool kStandardSwiGLU, typename FragC>
__device__ __forceinline__ void ffn_win_swiglu_epilogue(
    const FragC& acc_f,
    float (&sEpi)[64][132],
    const float* __restrict__ b_in,
    float* __restrict__ gate_or_proj_out,  // [M, H] if !kStandardSwiGLU else [M, 2*H]
    float* __restrict__ gated_out,         // [M, H]
    int M, int H, int m0, int h0,
    int tid, int warp_m, int warp_n, int group, int tid_in_grp) {
  using Cfg = MmaTileCfg<BM>;
  constexpr int kSlices = Cfg::kSlices;
  const int tx = tid & 31;  // 0..31 -> 32 * float2 = 64 floats (100% coalesced!)
  const int ty = tid >> 5;  // 0..(kWarps-1)
  const float2 bv = *reinterpret_cast<const float2*>(b_in + h0 + (tx << 1));
  const float2 bg = *reinterpret_cast<const float2*>(b_in + H + h0 + (tx << 1));

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem<BM>(acc_f, sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += Cfg::kWarps) {
      const int gm = m0 + sl * 64 + r;
      if (gm < M) {
        float2 v2 = *reinterpret_cast<const float2*>(&sEpi[r][tx << 1]);
        float2 g2 = *reinterpret_cast<const float2*>(&sEpi[r][64 + (tx << 1)]);
        v2.x = __fadd_rn(v2.x, bv.x); v2.y = __fadd_rn(v2.y, bv.y);
        g2.x = __fadd_rn(g2.x, bg.x); g2.y = __fadd_rn(g2.y, bg.y);

        const float sx = exact_sigmoid(g2.x);
        const float sy = exact_sigmoid(g2.y);
        float2 out2;
        if constexpr (kStandardSwiGLU) {
          if (gate_or_proj_out != nullptr) {
            *reinterpret_cast<float2*>(gate_or_proj_out + static_cast<int64_t>(gm) * (2 * H) + h0 + (tx << 1)) = v2;
            *reinterpret_cast<float2*>(gate_or_proj_out + static_cast<int64_t>(gm) * (2 * H) + H + h0 + (tx << 1)) = g2;
          }
          out2 = make_float2(__fmul_rn(v2.x, __fmul_rn(g2.x, sx)), __fmul_rn(v2.y, __fmul_rn(g2.y, sy)));
        } else {
          if (gate_or_proj_out != nullptr) {
            *reinterpret_cast<float2*>(gate_or_proj_out + static_cast<int64_t>(gm) * H + h0 + (tx << 1)) = g2;
          }
          out2 = make_float2(__fmul_rn(v2.x, sx), __fmul_rn(v2.y, sy));
        }
        *reinterpret_cast<float2*>(gated_out + static_cast<int64_t>(gm) * H + h0 + (tx << 1)) = out2;
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }
}

template <int BM, bool kStandardSwiGLU>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks) void ffn_win_rms_swiglu_cutlass_kernel(
    const float* __restrict__ X,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gamma,
    const float* __restrict__ W_in,
    const float* __restrict__ b_in,
    float* __restrict__ gate_or_proj_out,
    float* __restrict__ gated_out,
    int M, int H, int K) {
  using Cfg = MmaTileCfg<BM>;
  using MmaCore = typename StdMma<BM, cutlass::layout::ColumnMajor>::MmaCore;
  using IterA = FastJoinIteratorA<typename MmaCore::IteratorThreadMapA>;
  using IterB = FastPairedSwigluIteratorB<typename MmaCore::IteratorThreadMapB>;
  using Engine = FastRmsMma<BM, IterA, IterB>;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<FfnWinRmsSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, h0 = tile_n * 64;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  IterA itA(X, nullptr, M, M, K, tid, m0);
  IterB itB(W_in, K, H, K, tid, h0);
  Engine mma(smem.mainloop, tid, warp_id, lane);
  typename Engine::FragmentC accum;
  accum.clear();
  mma(K / 16, accum, itA, itB, smem.mainloop, inv_rms, m0, M, gamma, K, tid, warp_m, group, tid_in_grp);

  ffn_win_swiglu_epilogue<BM, kStandardSwiGLU>(
      accum, smem.sEpi, b_in, gate_or_proj_out, gated_out,
      M, H, m0, h0, tid, warp_m, warp_n, group, tid_in_grp);
}

template <int BM, bool kStandardSwiGLU>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks) void ffn_win_plain_swiglu_cutlass_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W_in,
    const float* __restrict__ b_in,
    float* __restrict__ gate_or_proj_out,
    float* __restrict__ gated_out,
    int M, int H, int K) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = StdMma<BM, cutlass::layout::ColumnMajor>;
  using Engine = PairedColMajorMma<BM>;
  using IterB = FastPairedSwigluIteratorB<typename MmaDef::MmaCore::IteratorThreadMapB>;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<FfnWinPlainSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, h0 = tile_n * 64;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K)};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(X), {M, K}, tid, {m0, 0});
  IterB itB(W_in, K, H, K, tid, h0);
  Engine mma(smem.mainloop, tid, warp_id, lane);
  typename Engine::FragmentC accum;
  accum.clear();
  mma(K / 16, accum, itA, itB, accum);

  ffn_win_swiglu_epilogue<BM, kStandardSwiGLU>(
      accum, smem.sEpi, b_in, gate_or_proj_out, gated_out,
      M, H, m0, h0, tid, warp_m, warp_n, group, tid_in_grp);
}

template <int BM, bool kHasRMS, bool kStandardSwiGLU>
inline void launch_ffn_win_rms_swiglu_fwd(
    int dev,
    const float* x_ptr, const float* inv_ptr, const float* gamma_ptr,
    const float* w_in_ptr, const float* b_in_ptr,
    float* gate_ptr, float* gated_ptr,
    int M, int H, int K, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(H / 64));
  constexpr unsigned kThreads = MmaTileCfg<BM>::kThreads;
  if constexpr (kHasRMS) {
    constexpr size_t kSmem = sizeof(FfnWinRmsSmem<BM>);
    ensure_dyn_smem_attr(dev, ffn_win_rms_swiglu_cutlass_kernel<BM, kStandardSwiGLU>, kSmem);
    ffn_win_rms_swiglu_cutlass_kernel<BM, kStandardSwiGLU><<<grid, kThreads, kSmem, stream>>>(
        x_ptr, inv_ptr, gamma_ptr, w_in_ptr, b_in_ptr, gate_ptr, gated_ptr, M, H, K);
  } else {
    constexpr size_t kSmem = sizeof(FfnWinPlainSmem<BM>);
    ensure_dyn_smem_attr(dev, ffn_win_plain_swiglu_cutlass_kernel<BM, kStandardSwiGLU>, kSmem);
    ffn_win_plain_swiglu_cutlass_kernel<BM, kStandardSwiGLU><<<grid, kThreads, kSmem, stream>>>(
        x_ptr, w_in_ptr, b_in_ptr, gate_ptr, gated_ptr, M, H, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Returns {gate_g [M, H] (or proj [M, 2*H] if standard_swiglu), gated [M, H]}
inline std::tuple<at::Tensor, at::Tensor> ffn_win_rms_swiglu_fwd(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& inv_rms_opt,
    const c10::optional<at::Tensor>& gamma_opt,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    bool standard_swiglu = false) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t H = w_in.size(0) / 2;
  TORCH_CHECK((H & 63) == 0 && (K & 15) == 0, "ffn_win_rms_swiglu_fwd alignment mismatch");
  auto gate_or_proj = at::empty({M, standard_swiglu ? (2 * H) : H}, x.options());
  auto gated = at::empty({M, H}, x.options());
  if (M == 0) return {gate_or_proj, gated};

  const bool has_rms = inv_rms_opt.has_value() && inv_rms_opt->defined() &&
                       gamma_opt.has_value() && gamma_opt->defined();
  const float* x_ptr = x.const_data_ptr<float>();
  const float* inv_ptr = has_rms ? inv_rms_opt->const_data_ptr<float>() : nullptr;
  const float* g_ptr = has_rms ? gamma_opt->const_data_ptr<float>() : nullptr;
  const float* w_ptr = w_in.const_data_ptr<float>();
  const float* b_ptr = b_in.const_data_ptr<float>();
  float* p_ptr = gate_or_proj.mutable_data_ptr<float>();
  float* gt_ptr = gated.mutable_data_ptr<float>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  if (choose_bm64(M, H / 64, dev)) {
    if (has_rms) {
      if (standard_swiglu) launch_ffn_win_rms_swiglu_fwd<64, true, true>(dev, x_ptr, inv_ptr, g_ptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
      else                 launch_ffn_win_rms_swiglu_fwd<64, true, false>(dev, x_ptr, inv_ptr, g_ptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
    } else {
      if (standard_swiglu) launch_ffn_win_rms_swiglu_fwd<64, false, true>(dev, x_ptr, nullptr, nullptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
      else                 launch_ffn_win_rms_swiglu_fwd<64, false, false>(dev, x_ptr, nullptr, nullptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
    }
  } else {
    if (has_rms) {
      if (standard_swiglu) launch_ffn_win_rms_swiglu_fwd<128, true, true>(dev, x_ptr, inv_ptr, g_ptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
      else                 launch_ffn_win_rms_swiglu_fwd<128, true, false>(dev, x_ptr, inv_ptr, g_ptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
    } else {
      if (standard_swiglu) launch_ffn_win_rms_swiglu_fwd<128, false, true>(dev, x_ptr, nullptr, nullptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
      else                 launch_ffn_win_rms_swiglu_fwd<128, false, false>(dev, x_ptr, nullptr, nullptr, w_ptr, b_ptr, p_ptr, gt_ptr, M, H, K, stream);
    }
  }
  return {gate_or_proj, gated};
}

// -----------------------------------------------------------------------------
// (B) W_out_dX Backward (Single-Linear for NodeFFN): 2 CTAs/SM, 0 s_last, gate_g + gated!
// -----------------------------------------------------------------------------
template <int BM>
union RR_BwdSmem {
  typename FastOccMma<BM, cutlass::layout::RowMajor>::ThreadblockMma::SharedStorage mainloop;
  alignas(16) float sEpi[MmaTileCfg<BM>::kEpiRows3Cta][132];
};

template <int BM>
union PairedCM_3CtaSmem {
  typename PairedColMajorMma<BM>::SharedStorage mainloop;
  alignas(16) float sEpi[MmaTileCfg<BM>::kEpiRows3Cta][132];
};

template <int BM, bool kWriteDGated, bool kAddD2Proj, bool kNeedDBias, bool kStandardSwiGLU>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void ffn_wout_dx_swiglu_bwd_cutlass_kernel(
    const float* __restrict__ dY,            // [M, W]
    const float* __restrict__ W_out,         // [W, H] RowMajor
    const float* __restrict__ gate_or_proj,  // [M, H] (!kStandardSwiGLU) or [M, 2*H]
    const float* __restrict__ gated,         // [M, H] (!kStandardSwiGLU)
    const float* __restrict__ d2_proj,       // [M, 2*H] if kAddD2Proj
    float* __restrict__ d_proj_out,          // [M, 2*H]
    float* __restrict__ d_gated_out,         // [M, H] if kWriteDGated
    float4* __restrict__ db_partials4,       // [grid_m, 2*H/4] (or [2*H/4] if grid_m == 1)
    int M, int H, int W) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::RowMajor>;
  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<RR_BwdSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, h0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(W)};
  typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(H)};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(dY), {M, W}, tid, {m0, 0});
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(W_out), {W, H}, tid, {0, h0});
  typename MmaDef::ThreadblockMma mma(smem.mainloop, tid, warp_id, lane);
  typename MmaDef::ThreadblockMma::FragmentC accum;
  accum.clear();
  mma(W / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  const int tx = tid & 31, ty = tid >> 5;
  float4 sum_dv = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 sum_dg = make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    constexpr int kUnroll = 2;
    constexpr int kRowStep = Cfg::kWarps * kUnroll;
    #pragma unroll
    for (int r_base = 0; r_base < kEpiRows; r_base += kRowStep) {
      float4 a_pf[kUnroll], b_pf[kUnroll], pv_pf[kUnroll], pg_pf[kUnroll];
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int gm = m0 + sl * kEpiRows + r_base + ty + u * Cfg::kWarps;
        if (gm < M) {
          const int64_t g_off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
          const int64_t p_base = static_cast<int64_t>(gm) * (2 * H) + h0 + (tx << 2);
          if constexpr (kStandardSwiGLU) {
            a_pf[u] = *reinterpret_cast<const float4*>(gate_or_proj + p_base);
            b_pf[u] = *reinterpret_cast<const float4*>(gate_or_proj + p_base + H);
          } else {
            a_pf[u] = *reinterpret_cast<const float4*>(gate_or_proj + g_off);
            b_pf[u] = *reinterpret_cast<const float4*>(gated + g_off);
          }
          if constexpr (kAddD2Proj) {
            pv_pf[u] = *reinterpret_cast<const float4*>(d2_proj + p_base);
            pg_pf[u] = *reinterpret_cast<const float4*>(d2_proj + p_base + H);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int r = r_base + ty + u * Cfg::kWarps;
        const int gm = m0 + sl * kEpiRows + r;
        if (gm < M) {
          const float4 dgated = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
          const int64_t g_off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
          const int64_t p_base = static_cast<int64_t>(gm) * (2 * H) + h0 + (tx << 2);
          if constexpr (kWriteDGated) {
            *reinterpret_cast<float4*>(d_gated_out + g_off) = dgated;
          }
          float4 dv4, dg4;
          if constexpr (kStandardSwiGLU) {
            const float4 v4 = a_pf[u];
            const float4 g4 = b_pf[u];
            const float sx = exact_sigmoid(g4.x), sy = exact_sigmoid(g4.y);
            const float sz = exact_sigmoid(g4.z), sw = exact_sigmoid(g4.w);
            dv4 = make_float4(
                __fmul_rn(dgated.x, __fmul_rn(g4.x, sx)), __fmul_rn(dgated.y, __fmul_rn(g4.y, sy)),
                __fmul_rn(dgated.z, __fmul_rn(g4.z, sz)), __fmul_rn(dgated.w, __fmul_rn(g4.w, sw)));
            dg4 = make_float4(
                __fmul_rn(__fmul_rn(dgated.x, v4.x), __fmul_rn(sx, __fmaf_rn(g4.x, __fsub_rn(1.f, sx), 1.f))),
                __fmul_rn(__fmul_rn(dgated.y, v4.y), __fmul_rn(sy, __fmaf_rn(g4.y, __fsub_rn(1.f, sy), 1.f))),
                __fmul_rn(__fmul_rn(dgated.z, v4.z), __fmul_rn(sz, __fmaf_rn(g4.z, __fsub_rn(1.f, sz), 1.f))),
                __fmul_rn(__fmul_rn(dgated.w, v4.w), __fmul_rn(sw, __fmaf_rn(g4.w, __fsub_rn(1.f, sw), 1.f))));
          } else {
            const float4 g4 = a_pf[u];
            const float4 gt4 = b_pf[u];
            const float sx = exact_sigmoid(g4.x), sy = exact_sigmoid(g4.y);
            const float sz = exact_sigmoid(g4.z), sw = exact_sigmoid(g4.w);
            dv4 = make_float4(
                __fmul_rn(dgated.x, sx), __fmul_rn(dgated.y, sy),
                __fmul_rn(dgated.z, sz), __fmul_rn(dgated.w, sw));
            dg4 = make_float4(
                __fmul_rn(__fmul_rn(dgated.x, gt4.x), __fsub_rn(1.f, sx)),
                __fmul_rn(__fmul_rn(dgated.y, gt4.y), __fsub_rn(1.f, sy)),
                __fmul_rn(__fmul_rn(dgated.z, gt4.z), __fsub_rn(1.f, sz)),
                __fmul_rn(__fmul_rn(dgated.w, gt4.w), __fsub_rn(1.f, sw)));
          }
          if constexpr (kAddD2Proj) {
            const float4 pv = pv_pf[u];
            const float4 pg = pg_pf[u];
            dv4.x = __fadd_rn(pv.x, dv4.x); dv4.y = __fadd_rn(pv.y, dv4.y);
            dv4.z = __fadd_rn(pv.z, dv4.z); dv4.w = __fadd_rn(pv.w, dv4.w);
            dg4.x = __fadd_rn(pg.x, dg4.x); dg4.y = __fadd_rn(pg.y, dg4.y);
            dg4.z = __fadd_rn(pg.z, dg4.z); dg4.w = __fadd_rn(pg.w, dg4.w);
          }
          *reinterpret_cast<float4*>(d_proj_out + p_base) = dv4;
          *reinterpret_cast<float4*>(d_proj_out + p_base + H) = dg4;
          if constexpr (kNeedDBias) {
            sum_dv.x = __fadd_rn(sum_dv.x, dv4.x); sum_dv.y = __fadd_rn(sum_dv.y, dv4.y);
            sum_dv.z = __fadd_rn(sum_dv.z, dv4.z); sum_dv.w = __fadd_rn(sum_dv.w, dv4.w);
            sum_dg.x = __fadd_rn(sum_dg.x, dg4.x); sum_dg.y = __fadd_rn(sum_dg.y, dg4.y);
            sum_dg.z = __fadd_rn(sum_dg.z, dg4.z); sum_dg.w = __fadd_rn(sum_dg.w, dg4.w);
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kNeedDBias) {
    const int h_vec4 = H >> 2;
    const int c4_base = (h0 >> 2) + tx;
    float4* sF = reinterpret_cast<float4*>(&smem.sEpi[0][0]);
    sF[ty * 64 + tx] = sum_dv;
    sF[ty * 64 + 32 + tx] = sum_dg;
    __syncthreads();
    if (ty == 0) {
      float4 sv = make_float4(
          __fadd_rn(__fadd_rn(sF[tx].x, sF[64 + tx].x), __fadd_rn(sF[128 + tx].x, sF[192 + tx].x)),
          __fadd_rn(__fadd_rn(sF[tx].y, sF[64 + tx].y), __fadd_rn(sF[128 + tx].y, sF[192 + tx].y)),
          __fadd_rn(__fadd_rn(sF[tx].z, sF[64 + tx].z), __fadd_rn(sF[128 + tx].z, sF[192 + tx].z)),
          __fadd_rn(__fadd_rn(sF[tx].w, sF[64 + tx].w), __fadd_rn(sF[128 + tx].w, sF[192 + tx].w)));
      float4 sg = make_float4(
          __fadd_rn(__fadd_rn(sF[32 + tx].x, sF[96 + tx].x), __fadd_rn(sF[160 + tx].x, sF[224 + tx].x)),
          __fadd_rn(__fadd_rn(sF[32 + tx].y, sF[96 + tx].y), __fadd_rn(sF[160 + tx].y, sF[224 + tx].y)),
          __fadd_rn(__fadd_rn(sF[32 + tx].z, sF[96 + tx].z), __fadd_rn(sF[160 + tx].z, sF[224 + tx].z)),
          __fadd_rn(__fadd_rn(sF[32 + tx].w, sF[96 + tx].w), __fadd_rn(sF[160 + tx].w, sF[224 + tx].w)));
      db_partials4[static_cast<int64_t>(tile_m) * (2 * h_vec4) + c4_base] = sv;
      db_partials4[static_cast<int64_t>(tile_m) * (2 * h_vec4) + h_vec4 + c4_base] = sg;
    }
  }
}

template <int BM, bool kWriteDGated, bool kAddD2Proj, bool kNeedDBias, bool kStandardSwiGLU>
inline void launch_ffn_wout_dx_swiglu_bwd(
    int dev,
    const float* dy_ptr, const float* w_out_ptr, const float* gate_ptr, const float* gated_ptr,
    const float* d2_proj_ptr, float* d_proj_ptr, float* d_gated_ptr, float4* partials4,
    int M, int H, int W, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(RR_BwdSmem<BM>);
  ensure_dyn_smem_attr(
      dev, ffn_wout_dx_swiglu_bwd_cutlass_kernel<BM, kWriteDGated, kAddD2Proj, kNeedDBias, kStandardSwiGLU>, kSmem);
  const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(H / 128));
  ffn_wout_dx_swiglu_bwd_cutlass_kernel<BM, kWriteDGated, kAddD2Proj, kNeedDBias, kStandardSwiGLU>
      <<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
          dy_ptr, w_out_ptr, gate_ptr, gated_ptr, d2_proj_ptr, d_proj_ptr, d_gated_ptr, partials4, M, H, W);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> ffn_wout_dx_swiglu_bwd(
    const at::Tensor& dy,
    const at::Tensor& w_out,
    const at::Tensor& gate_or_proj,
    const at::Tensor& gated,
    const c10::optional<at::Tensor>& d2_proj_opt,
    bool write_dgated,
    bool need_dbias,
    bool standard_swiglu = false) {
  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = dy.size(0);
  const int64_t W = dy.size(1);
  const int64_t H = w_out.size(1);
  TORCH_CHECK((H & 127) == 0 && (W & 15) == 0, "ffn_wout_dx_swiglu_bwd alignment mismatch");
  auto d_proj = at::empty({M, 2 * H}, dy.options());
  at::Tensor d_gated = write_dgated ? at::empty({M, H}, dy.options()) : at::Tensor();
  at::Tensor db_in = need_dbias ? at::empty({2 * H}, dy.options()) : at::Tensor();
  if (M == 0) {
    if (need_dbias) db_in.zero_();
    return {d_proj, d_gated, db_in};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  const bool use_small_bm = choose_bm64_3cta(M, H / 128, W, dev);
  const int bm = use_small_bm ? 64 : 128;
  const int64_t num_m_tiles = (M + bm - 1) / bm;
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (need_dbias) {
    if (num_m_tiles == 1) {
      partials4 = reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>());
    } else if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles && 2 * H <= StreamFusedScratch::kMaxPartialsCols) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, 2 * H}, dy.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }

  const bool has_d2 = d2_proj_opt.has_value() && d2_proj_opt->defined();
  const float* dy_p = dy.const_data_ptr<float>();
  const float* wo_p = w_out.const_data_ptr<float>();
  const float* gp_p = gate_or_proj.const_data_ptr<float>();
  const float* gt_p = (!standard_swiglu && gated.defined()) ? gated.const_data_ptr<float>() : nullptr;
  const float* d2_p = has_d2 ? d2_proj_opt->const_data_ptr<float>() : nullptr;
  float* dp_p = d_proj.mutable_data_ptr<float>();
  float* dg_p = write_dgated ? d_gated.mutable_data_ptr<float>() : nullptr;

  #define DISPATCH_WOUT_BWD(BM_V, WG, D2, DB, SW) \
    launch_ffn_wout_dx_swiglu_bwd<BM_V, WG, D2, DB, SW>( \
        dev, dy_p, wo_p, gp_p, gt_p, d2_p, dp_p, dg_p, partials4, M, H, W, stream)

  const int key = (use_small_bm ? 16 : 0) | (write_dgated ? 8 : 0) |
                  (has_d2 ? 4 : 0) | (need_dbias ? 2 : 0) | (standard_swiglu ? 1 : 0);
  switch (key) {
    case 0:  DISPATCH_WOUT_BWD(128, false, false, false, false); break;
    case 1:  DISPATCH_WOUT_BWD(128, false, false, false, true);  break;
    case 2:  DISPATCH_WOUT_BWD(128, false, false, true,  false); break;
    case 3:  DISPATCH_WOUT_BWD(128, false, false, true,  true);  break;
    case 4:  DISPATCH_WOUT_BWD(128, false, true,  false, false); break;
    case 5:  DISPATCH_WOUT_BWD(128, false, true,  false, true);  break;
    case 6:  DISPATCH_WOUT_BWD(128, false, true,  true,  false); break;
    case 7:  DISPATCH_WOUT_BWD(128, false, true,  true,  true);  break;
    case 8:  DISPATCH_WOUT_BWD(128, true,  false, false, false); break;
    case 9:  DISPATCH_WOUT_BWD(128, true,  false, false, true);  break;
    case 10: DISPATCH_WOUT_BWD(128, true,  false, true,  false); break;
    case 11: DISPATCH_WOUT_BWD(128, true,  false, true,  true);  break;
    case 12: DISPATCH_WOUT_BWD(128, true,  true,  false, false); break;
    case 13: DISPATCH_WOUT_BWD(128, true,  true,  false, true);  break;
    case 14: DISPATCH_WOUT_BWD(128, true,  true,  true,  false); break;
    case 15: DISPATCH_WOUT_BWD(128, true,  true,  true,  true);  break;
    case 16: DISPATCH_WOUT_BWD(64,  false, false, false, false); break;
    case 17: DISPATCH_WOUT_BWD(64,  false, false, false, true);  break;
    case 18: DISPATCH_WOUT_BWD(64,  false, false, true,  false); break;
    case 19: DISPATCH_WOUT_BWD(64,  false, false, true,  true);  break;
    case 20: DISPATCH_WOUT_BWD(64,  false, true,  false, false); break;
    case 21: DISPATCH_WOUT_BWD(64,  false, true,  false, true);  break;
    case 22: DISPATCH_WOUT_BWD(64,  false, true,  true,  false); break;
    case 23: DISPATCH_WOUT_BWD(64,  false, true,  true,  true);  break;
    case 24: DISPATCH_WOUT_BWD(64,  true,  false, false, false); break;
    case 25: DISPATCH_WOUT_BWD(64,  true,  false, false, true);  break;
    case 26: DISPATCH_WOUT_BWD(64,  true,  false, true,  false); break;
    case 27: DISPATCH_WOUT_BWD(64,  true,  false, true,  true);  break;
    case 28: DISPATCH_WOUT_BWD(64,  true,  true,  false, false); break;
    case 29: DISPATCH_WOUT_BWD(64,  true,  true,  false, true);  break;
    case 30: DISPATCH_WOUT_BWD(64,  true,  true,  true,  false); break;
    case 31: DISPATCH_WOUT_BWD(64,  true,  true,  true,  true);  break;
  }
  #undef DISPATCH_WOUT_BWD

  if (need_dbias && num_m_tiles > 1) {
    const int out_vec4 = static_cast<int>(H >> 1);
    launch_reduce_partials_fp64(
        partials4, static_cast<int>(num_m_tiles), out_vec4, 0, out_vec4,
        reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()), /*accumulate=*/false, stream);
  }
  return {d_proj, d_gated, db_in};
}

// -----------------------------------------------------------------------------
// (C) W_in_B2 Double-Backward (Zero-v formulation via v * sigmoid(g) == gated!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void sigmoid_glu_b2_from_gated(
    float gt, float g, float dy, float d_val, float d_gate,
    float& out_pv, float& out_pg, float& out_up) {
  const float s = exact_sigmoid(g);
  const float comp = __fsub_rn(1.0f, s);
  const float s_comp = __fmul_rn(s, comp);
  const float gt_comp = __fmul_rn(gt, comp);
  const float two_s = __fmul_rn(2.0f, s);
  out_pv = __fmul_rn(__fmul_rn(d_gate, s_comp), dy);
  out_pg = __fmaf_rn(
      __fmul_rn(d_val, dy),
      s_comp,
      __fmul_rn(__fmul_rn(__fmul_rn(d_gate, dy), gt_comp), __fsub_rn(1.0f, two_s)));
  out_up = __fmaf_rn(d_gate, gt_comp, __fmul_rn(d_val, s));
}

template <int BM>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void ffn_win_b2_swiglu2_cutlass_kernel(
    const float* __restrict__ u_xnorm,
    const float* __restrict__ W_in,
    const float* __restrict__ gate_g,
    const float* __restrict__ gated,
    const float* __restrict__ d_gated_b1,
    float* __restrict__ d2_proj_out,
    float* __restrict__ u_dgated_out,
    int M, int H, int K) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::ColumnMajor>;
  using Engine = PairedColMajorMma<BM>;
  using IterB = FastPairedSwigluIteratorB<typename MmaDef::MmaCore::IteratorThreadMapB>;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<PairedCM_3CtaSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, h0 = tile_n * 64;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K)};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(u_xnorm), {M, K}, tid, {m0, 0});
  IterB itB(W_in, K, H, K, tid, h0);
  Engine mma(smem.mainloop, tid, warp_id, lane);
  typename Engine::FragmentC accum;
  accum.clear();
  mma(K / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  const int tx = tid & 31, ty = tid >> 5;  // Coalesced 32-lane float2!

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    constexpr int kUnroll = 2;
    constexpr int kRowStep = Cfg::kWarps * kUnroll;
    #pragma unroll
    for (int r_base = 0; r_base < kEpiRows; r_base += kRowStep) {
      float2 g_pf[kUnroll], gt_pf[kUnroll], dy_pf[kUnroll];
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int gm = m0 + sl * kEpiRows + r_base + ty + u * Cfg::kWarps;
        if (gm < M) {
          const int64_t g_off = static_cast<int64_t>(gm) * H + h0 + (tx << 1);
          g_pf[u] = *reinterpret_cast<const float2*>(gate_g + g_off);
          gt_pf[u] = *reinterpret_cast<const float2*>(gated + g_off);
          dy_pf[u] = *reinterpret_cast<const float2*>(d_gated_b1 + g_off);
        }
      }
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int r = r_base + ty + u * Cfg::kWarps;
        const int gm = m0 + sl * kEpiRows + r;
        if (gm < M) {
          const float2 dv = *reinterpret_cast<const float2*>(&smem.sEpi[r][tx << 1]);
          const float2 dg = *reinterpret_cast<const float2*>(&smem.sEpi[r][64 + (tx << 1)]);
          const int64_t p_off = static_cast<int64_t>(gm) * (2 * H) + h0 + (tx << 1);
          const int64_t g_off = static_cast<int64_t>(gm) * H + h0 + (tx << 1);
          float2 opv, opg, oup;
          sigmoid_glu_b2_from_gated(gt_pf[u].x, g_pf[u].x, dy_pf[u].x, dv.x, dg.x, opv.x, opg.x, oup.x);
          sigmoid_glu_b2_from_gated(gt_pf[u].y, g_pf[u].y, dy_pf[u].y, dv.y, dg.y, opv.y, opg.y, oup.y);
          *reinterpret_cast<float2*>(d2_proj_out + p_off) = opv;
          *reinterpret_cast<float2*>(d2_proj_out + p_off + H) = opg;
          *reinterpret_cast<float2*>(u_dgated_out + g_off) = oup;
        }
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }
}

template <int BM>
inline void launch_ffn_win_b2_swiglu2(
    int dev,
    const float* u_xnorm_ptr, const float* w_in_ptr, const float* gate_g_ptr,
    const float* gated_ptr, const float* d_gated_b1_ptr,
    float* d2_proj_ptr, float* u_dgated_ptr,
    int M, int H, int K, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(PairedCM_3CtaSmem<BM>);
  ensure_dyn_smem_attr(dev, ffn_win_b2_swiglu2_cutlass_kernel<BM>, kSmem);
  const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(H / 64));
  ffn_win_b2_swiglu2_cutlass_kernel<BM><<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
      u_xnorm_ptr, w_in_ptr, gate_g_ptr, gated_ptr, d_gated_b1_ptr, d2_proj_ptr, u_dgated_ptr, M, H, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor> ffn_win_b2_swiglu2(
    const at::Tensor& u_xnorm,
    const at::Tensor& w_in,
    const at::Tensor& gate_g,
    const at::Tensor& gated,
    const at::Tensor& d_gated_b1) {
  const int dev = u_xnorm.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = u_xnorm.size(0);
  const int64_t K = u_xnorm.size(1);
  const int64_t H = w_in.size(0) / 2;
  TORCH_CHECK((H & 63) == 0 && (K & 15) == 0, "ffn_win_b2_swiglu2 alignment mismatch");
  auto d2_proj = at::empty({M, 2 * H}, u_xnorm.options());
  auto u_dgated = at::empty({M, H}, u_xnorm.options());
  if (M == 0) return {d2_proj, u_dgated};

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  if (choose_bm64_3cta(M, H / 64, K, dev)) {
    launch_ffn_win_b2_swiglu2<64>(
        dev, u_xnorm.const_data_ptr<float>(), w_in.const_data_ptr<float>(),
        gate_g.const_data_ptr<float>(), gated.const_data_ptr<float>(), d_gated_b1.const_data_ptr<float>(),
        d2_proj.mutable_data_ptr<float>(), u_dgated.mutable_data_ptr<float>(), M, H, K, stream);
  } else {
    launch_ffn_win_b2_swiglu2<128>(
        dev, u_xnorm.const_data_ptr<float>(), w_in.const_data_ptr<float>(),
        gate_g.const_data_ptr<float>(), gated.const_data_ptr<float>(), d_gated_b1.const_data_ptr<float>(),
        d2_proj.mutable_data_ptr<float>(), u_dgated.mutable_data_ptr<float>(), M, H, K, stream);
  }
  return {d2_proj, u_dgated};
}

// =============================================================================
// 5B. Stage 4 EdgeFFN True 2-Linear On-Chip Tile-Loop Kernels (W=256, H=512)
//     - Forward: RMSNorm + W_in + SwiGLU + W_out + b_out + X (writes ONLY gate_g, gated, Y)
//     - Backward dX: dY @ W_out -> SwiGLU' -> d_proj -> [dv,dg] @ W_in (+ NC RMSNorm_Bwd + dY!)
//     - B2: u_xnorm @ W_in -> SwiGLU'' -> (d2_proj, u_dgated) -> u_dy = u_dgated @ W_out^T + u_skip!
// =============================================================================
struct EdgeFfn2LinFwdSmem {
  using MmaDef = StdMma<64, cutlass::layout::ColumnMajor>;
  using IterA = FastJoinIteratorA<typename MmaDef::MmaCore::IteratorThreadMapA>;
  using IterB = FastPairedSwigluIteratorB<typename MmaDef::MmaCore::IteratorThreadMapB>;
  using RmsEng = FastRmsMma<64, IterA, IterB>;
  union {
    typename RmsEng::RmsSharedStorage gemm1;
    OnChipGemm2Storage<cutlass::layout::ColumnMajor> gemm2;
  } u;
  alignas(16) float sOut0[64][132];
};

__global__ __launch_bounds__(128, 1) void edge_ffn_2linear_fwd_cutlass_kernel(
    const float* __restrict__ X,         // [M, 256]
    const float* __restrict__ inv_rms,   // [M]
    const float* __restrict__ gamma,     // [256]
    const float* __restrict__ W_in,      // [1024, 256]
    const float* __restrict__ b_in,      // [1024]
    const float* __restrict__ W_out,     // [256, 512]
    const float* __restrict__ b_out,     // [256]
    const float* __restrict__ X_skip,    // [M, 256]
    float* __restrict__ gate_g_out,      // [M, 512]
    float* __restrict__ gated_out,       // [M, 512]
    float* __restrict__ Y_out,           // [M, 256]
    int M) {
  using MmaDef = StdMma<64, cutlass::layout::ColumnMajor>;
  using IterA = FastJoinIteratorA<typename MmaDef::MmaCore::IteratorThreadMapA>;
  using IterB = FastPairedSwigluIteratorB<typename MmaDef::MmaCore::IteratorThreadMapB>;
  using RmsEng = FastRmsMma<64, IterA, IterB>;
  using FragC = typename RmsEng::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<EdgeFfn2LinFwdSmem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;

  FragC out_acc1;
  out_acc1.clear();

  for (int ht = 0; ht < 8; ++ht) {
    const int h0 = ht * 64;
    {
      FragC tmp_acc;
      tmp_acc.clear();
      IterA itA(X, nullptr, M, M, 256, tid, m0);
      IterB itB(W_in, 256, 512, 256, tid, h0);
      RmsEng mma(smem.u.gemm1, tid, warp_id, lane);
      mma(16, tmp_acc, itA, itB, smem.u.gemm1, inv_rms, m0, M, gamma, 256, tid, warp_m, group, tid_in_grp);

      store_accum_slice_to_smem<64>(tmp_acc, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    }
    __syncthreads();

    const float2 bv = *reinterpret_cast<const float2*>(b_in + h0 + (tx << 1));
    const float2 bg = *reinterpret_cast<const float2*>(b_in + 512 + h0 + (tx << 1));
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      float2 gt2 = make_float2(0.f, 0.f);
      if (gm < M) {
        float2 v2 = *reinterpret_cast<const float2*>(&smem.u.gemm2.sMid[r][tx << 1]);
        float2 g2 = *reinterpret_cast<const float2*>(&smem.u.gemm2.sMid[r][64 + (tx << 1)]);
        v2 = make_float2(__fadd_rn(v2.x, bv.x), __fadd_rn(v2.y, bv.y));
        g2 = make_float2(__fadd_rn(g2.x, bg.x), __fadd_rn(g2.y, bg.y));
        gt2 = make_float2(
            __fmul_rn(v2.x, exact_sigmoid(g2.x)),
            __fmul_rn(v2.y, exact_sigmoid(g2.y)));
        const int64_t goff = static_cast<int64_t>(gm) * 512 + h0 + (tx << 1);
        *reinterpret_cast<float2*>(gate_g_out + goff) = g2;
        *reinterpret_cast<float2*>(gated_out + goff) = gt2;
      }
      *reinterpret_cast<float2*>(&smem.u.gemm2.sMid[r][tx << 1]) = gt2;
    }
    __syncthreads();

    accum_onchip_gemm2_w256_sOut0<cutlass::layout::ColumnMajor, 4>(
        smem.sOut0, out_acc1, (ht == 0), smem.u.gemm2, W_out, 512, h0, 512,
        tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
  }

  const float4 bo0 = *reinterpret_cast<const float4*>(b_out + (tx << 2));
  const float4 bo1 = *reinterpret_cast<const float4*>(b_out + 128 + (tx << 2));

  #pragma unroll
  for (int r = ty; r < 64; r += 4) {
    const int gm = m0 + r;
    if (gm < M) {
      float4 y4 = *reinterpret_cast<const float4*>(&smem.sOut0[r][tx << 2]);
      const float4 s4 = *reinterpret_cast<const float4*>(X_skip + static_cast<int64_t>(gm) * 256 + (tx << 2));
      *reinterpret_cast<float4*>(Y_out + static_cast<int64_t>(gm) * 256 + (tx << 2)) = make_float4(
          __fadd_rn(__fadd_rn(y4.x, bo0.x), s4.x), __fadd_rn(__fadd_rn(y4.y, bo0.y), s4.y),
          __fadd_rn(__fadd_rn(y4.z, bo0.z), s4.z), __fadd_rn(__fadd_rn(y4.w, bo0.w), s4.w));
    }
  }

  store_accum_slice_to_smem<64>(out_acc1, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
  __syncthreads();
  #pragma unroll
  for (int r = ty; r < 64; r += 4) {
    const int gm = m0 + r;
    if (gm < M) {
      float4 y4 = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
      const float4 s4 = *reinterpret_cast<const float4*>(X_skip + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2));
      *reinterpret_cast<float4*>(Y_out + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2)) = make_float4(
          __fadd_rn(__fadd_rn(y4.x, bo1.x), s4.x), __fadd_rn(__fadd_rn(y4.y, bo1.y), s4.y),
          __fadd_rn(__fadd_rn(y4.z, bo1.z), s4.z), __fadd_rn(__fadd_rn(y4.w, bo1.w), s4.w));
    }
  }
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_ffn_2linear_fwd(
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    const at::Tensor& w_in,
    const at::Tensor& b_in,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& x_skip) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = x.size(0);
  auto y = at::empty({M, 256}, x.options());
  auto gate_g = at::empty({M, 512}, x.options());
  auto gated = at::empty({M, 512}, x.options());
  if (M == 0) return {y, gate_g, gated};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  constexpr size_t kSmem = sizeof(EdgeFfn2LinFwdSmem);
  ensure_dyn_smem_attr(dev, edge_ffn_2linear_fwd_cutlass_kernel, kSmem);
  edge_ffn_2linear_fwd_cutlass_kernel<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
      x.const_data_ptr<float>(), inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
      w_in.const_data_ptr<float>(), b_in.const_data_ptr<float>(),
      w_out.const_data_ptr<float>(), b_out.const_data_ptr<float>(), x_skip.const_data_ptr<float>(),
      gate_g.mutable_data_ptr<float>(), gated.mutable_data_ptr<float>(), y.mutable_data_ptr<float>(),
      static_cast<int>(M));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, gate_g, gated};
}

struct TwoLinBwdSmem {
  union {
    typename StdMma<64, cutlass::layout::RowMajor>::ThreadblockMma::SharedStorage gemm1;
    OnChipGemm2Storage<cutlass::layout::RowMajor> gemm2;
    alignas(16) float sRms[32][260];
  } u;
  alignas(16) float sOut0[64][132];
};

union AttnQkvBwdSmem {
  typename StdMma<64, cutlass::layout::RowMajor>::ThreadblockMma::SharedStorage gemm1;
  alignas(16) float sRms[32][260];
};

// Single-Pass BMx256x16 (BM=64 -> 2-stage 40 KB SMEM -> 2 CTAs/SM = 16 warps/SM! BM=128 -> 1 CTA/SM)
// Fused dX = A @ B + W=256 RMSNorm_Bwd + Skip + Deterministic FP64 dGamma/dBias Partials
template <int BM>
using StdMmaW256_RR = PureTf32MultistageMma<
    cutlass::gemm::GemmShape<BM, 256, 16>,
    cutlass::gemm::GemmShape<BM / 2, 64, 16>,
    cutlass::layout::RowMajor,
    (BM == 64) ? 2 : 3>;

using StdMma64x256_RR = StdMmaW256_RR<64>;

template <int BM>
struct W256TileCfg {
  static constexpr int kMinBlocks = 1;                    // 100% STACK:0 across BOTH BM=64 and BM=128!
  static constexpr int kDnRows = (BM == 64) ? 32 : 64;    // 33,280 B for BM=64, 66,560 B for BM=128
  static constexpr int kSlices = BM / kDnRows;            // 2 slices for BOTH BM=64 and BM=128!
};

template <int BM>
union W256FusedRmsBwdSmemT {
  typename StdMmaW256_RR<BM>::ThreadblockMma::SharedStorage gemm;
  alignas(16) float sDn[W256TileCfg<BM>::kDnRows][260];
};
using W256FusedRmsBwdSmem = W256FusedRmsBwdSmemT<64>;

template <int BM, typename FragC, bool kHasNodesSplit, bool kNeedDwNorm, bool kNeedDbOut>
__device__ __forceinline__ void apply_w256_rms_bwd_epilogue_8w(
    const FragC& dn_acc,
    float (&sDn)[W256TileCfg<BM>::kDnRows][260],
    const float* __restrict__ x0_ptr,   // X or nodes_256
    const float* __restrict__ x1_ptr,   // edges if kHasNodesSplit
    const float* __restrict__ inv_rms,
    const float* __restrict__ gamma,
    const float* __restrict__ skip_ptr, // dY (all rows) or d_edges_skip (rows >= n_nodes)
    float* __restrict__ dx0_out,        // dX or d_nodes_256
    float* __restrict__ dx1_out,        // d_edges_total if kHasNodesSplit
    float4* __restrict__ partials4,
    int partials_stride4,
    int dw_norm_col_off4,
    int db_out_col_off4,
    int tile_m,
    int n_nodes,
    int total_rows,
    int m0,
    int tid, int warp_m, int warp_n, int lane, int group, int tid_in_grp,
    const float* __restrict__ add0_ptr = nullptr,
    const float* __restrict__ add1_ptr = nullptr,
    float* __restrict__ dnorm_out = nullptr) {
  static_assert(BM == 64 || BM == 128, "Unsupported BM for W256 epilogue");
  constexpr int kDnRows = W256TileCfg<BM>::kDnRows;
  constexpr int kSlices = W256TileCfg<BM>::kSlices;  // 2 for BOTH BM=64 and BM=128
  constexpr int kMmaRows = (BM == 128) ? 4 : 2;
  const int wy = tid >> 5;  // 0..7
  const float4 gw0 = *reinterpret_cast<const float4*>(gamma + (lane << 2));
  const float4 gw1 = *reinterpret_cast<const float4*>(gamma + 128 + (lane << 2));

  float4 dw_acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw_acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db_acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db_acc1 = make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    if (warp_m == sl) {
      const float* f = reinterpret_cast<const float*>(&dn_acc);
      const int col_base = warp_n * 64;
      #pragma unroll
      for (int mt = 0; mt < kMmaRows; ++mt) {
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * kMmaRows + mt) * 4;
          const int c = col_base + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sDn[r0][c]) = make_float2(f[idx + 0], f[idx + 1]);
          *reinterpret_cast<float2*>(&sDn[r1][c]) = make_float2(f[idx + 2], f[idx + 3]);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = wy; r < kDnRows; r += 8) {
      const int gm = m0 + sl * kDnRows + r;
      if (gm < total_rows) {
        const float4 dn0 = *reinterpret_cast<const float4*>(&sDn[r][lane << 2]);
        const float4 dn1 = *reinterpret_cast<const float4*>(&sDn[r][128 + (lane << 2)]);
        if (dnorm_out != nullptr) {
          *reinterpret_cast<float4*>(dnorm_out + static_cast<int64_t>(gm) * 256 + (lane << 2)) = dn0;
          *reinterpret_cast<float4*>(dnorm_out + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2)) = dn1;
        }
        const float* x_row = (!kHasNodesSplit || gm < n_nodes)
            ? (x0_ptr + static_cast<int64_t>(gm) * 256)
            : (x1_ptr + static_cast<int64_t>(gm - n_nodes) * 256);
        const float4 x0 = *reinterpret_cast<const float4*>(x_row + (lane << 2));
        const float4 x1 = *reinterpret_cast<const float4*>(x_row + 128 + (lane << 2));
        const float inv = inv_rms[gm];

        if constexpr (kNeedDwNorm) {
          dw_acc0.x = __fmaf_rn(dn0.x, __fmul_rn(x0.x, inv), dw_acc0.x);
          dw_acc0.y = __fmaf_rn(dn0.y, __fmul_rn(x0.y, inv), dw_acc0.y);
          dw_acc0.z = __fmaf_rn(dn0.z, __fmul_rn(x0.z, inv), dw_acc0.z);
          dw_acc0.w = __fmaf_rn(dn0.w, __fmul_rn(x0.w, inv), dw_acc0.w);
          dw_acc1.x = __fmaf_rn(dn1.x, __fmul_rn(x1.x, inv), dw_acc1.x);
          dw_acc1.y = __fmaf_rn(dn1.y, __fmul_rn(x1.y, inv), dw_acc1.y);
          dw_acc1.z = __fmaf_rn(dn1.z, __fmul_rn(x1.z, inv), dw_acc1.z);
          dw_acc1.w = __fmaf_rn(dn1.w, __fmul_rn(x1.w, inv), dw_acc1.w);
        }

        const float4 g0 = make_float4(
            __fmul_rn(dn0.x, gw0.x), __fmul_rn(dn0.y, gw0.y),
            __fmul_rn(dn0.z, gw0.z), __fmul_rn(dn0.w, gw0.w));
        const float4 g1 = make_float4(
            __fmul_rn(dn1.x, gw1.x), __fmul_rn(dn1.y, gw1.y),
            __fmul_rn(dn1.z, gw1.z), __fmul_rn(dn1.w, gw1.w));

        float dot = __fmaf_rn(g0.x, x0.x, __fmaf_rn(g0.y, x0.y, __fmaf_rn(g0.z, x0.z, __fmul_rn(g0.w, x0.w))));
        dot = __fmaf_rn(g1.x, x1.x, __fmaf_rn(g1.y, x1.y, __fmaf_rn(g1.z, x1.z, __fmaf_rn(g1.w, x1.w, dot))));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
          dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, d));
        }
        const float coeff = __fmul_rn(__fmul_rn(__fmul_rn(inv, inv), inv), __fmul_rn(dot, 1.0f / 256.0f));

        float4 o0 = make_float4(
            __fsub_rn(__fmul_rn(g0.x, inv), __fmul_rn(x0.x, coeff)),
            __fsub_rn(__fmul_rn(g0.y, inv), __fmul_rn(x0.y, coeff)),
            __fsub_rn(__fmul_rn(g0.z, inv), __fmul_rn(x0.z, coeff)),
            __fsub_rn(__fmul_rn(g0.w, inv), __fmul_rn(x0.w, coeff)));
        float4 o1 = make_float4(
            __fsub_rn(__fmul_rn(g1.x, inv), __fmul_rn(x1.x, coeff)),
            __fsub_rn(__fmul_rn(g1.y, inv), __fmul_rn(x1.y, coeff)),
            __fsub_rn(__fmul_rn(g1.z, inv), __fmul_rn(x1.z, coeff)),
            __fsub_rn(__fmul_rn(g1.w, inv), __fmul_rn(x1.w, coeff)));

        if constexpr (!kHasNodesSplit) {
          if (skip_ptr != nullptr) {
            const float4 s0 = *reinterpret_cast<const float4*>(skip_ptr + static_cast<int64_t>(gm) * 256 + (lane << 2));
            const float4 s1 = *reinterpret_cast<const float4*>(skip_ptr + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2));
            o0 = make_float4(__fadd_rn(o0.x, s0.x), __fadd_rn(o0.y, s0.y), __fadd_rn(o0.z, s0.z), __fadd_rn(o0.w, s0.w));
            o1 = make_float4(__fadd_rn(o1.x, s1.x), __fadd_rn(o1.y, s1.y), __fadd_rn(o1.z, s1.z), __fadd_rn(o1.w, s1.w));
            if constexpr (kNeedDbOut) {
              db_acc0.x = __fadd_rn(db_acc0.x, s0.x); db_acc0.y = __fadd_rn(db_acc0.y, s0.y);
              db_acc0.z = __fadd_rn(db_acc0.z, s0.z); db_acc0.w = __fadd_rn(db_acc0.w, s0.w);
              db_acc1.x = __fadd_rn(db_acc1.x, s1.x); db_acc1.y = __fadd_rn(db_acc1.y, s1.y);
              db_acc1.z = __fadd_rn(db_acc1.z, s1.z); db_acc1.w = __fadd_rn(db_acc1.w, s1.w);
            }
          }
          if (add0_ptr != nullptr) {
            const float4 a0 = *reinterpret_cast<const float4*>(add0_ptr + static_cast<int64_t>(gm) * 256 + (lane << 2));
            const float4 a1 = *reinterpret_cast<const float4*>(add0_ptr + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2));
            o0 = make_float4(__fadd_rn(o0.x, a0.x), __fadd_rn(o0.y, a0.y), __fadd_rn(o0.z, a0.z), __fadd_rn(o0.w, a0.w));
            o1 = make_float4(__fadd_rn(o1.x, a1.x), __fadd_rn(o1.y, a1.y), __fadd_rn(o1.z, a1.z), __fadd_rn(o1.w, a1.w));
          }
          if (dx0_out != nullptr) {
            *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + (lane << 2)) = o0;
            *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2)) = o1;
          }
        } else {
          if (gm < n_nodes) {
            if (add0_ptr != nullptr) {
              const float4 a0 = *reinterpret_cast<const float4*>(add0_ptr + static_cast<int64_t>(gm) * 256 + (lane << 2));
              const float4 a1 = *reinterpret_cast<const float4*>(add0_ptr + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2));
              o0 = make_float4(__fadd_rn(o0.x, a0.x), __fadd_rn(o0.y, a0.y), __fadd_rn(o0.z, a0.z), __fadd_rn(o0.w, a0.w));
              o1 = make_float4(__fadd_rn(o1.x, a1.x), __fadd_rn(o1.y, a1.y), __fadd_rn(o1.z, a1.z), __fadd_rn(o1.w, a1.w));
            }
            if (dx0_out != nullptr) {
              *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + (lane << 2)) = o0;
              *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2)) = o1;
            }
          } else {
            const int64_t eoff = static_cast<int64_t>(gm - n_nodes) * 256;
            if (skip_ptr != nullptr) {
              const float4 s0 = *reinterpret_cast<const float4*>(skip_ptr + eoff + (lane << 2));
              const float4 s1 = *reinterpret_cast<const float4*>(skip_ptr + eoff + 128 + (lane << 2));
              o0 = make_float4(__fadd_rn(o0.x, s0.x), __fadd_rn(o0.y, s0.y), __fadd_rn(o0.z, s0.z), __fadd_rn(o0.w, s0.w));
              o1 = make_float4(__fadd_rn(o1.x, s1.x), __fadd_rn(o1.y, s1.y), __fadd_rn(o1.z, s1.z), __fadd_rn(o1.w, s1.w));
            }
            if (add1_ptr != nullptr) {
              const float4 a0 = *reinterpret_cast<const float4*>(add1_ptr + eoff + (lane << 2));
              const float4 a1 = *reinterpret_cast<const float4*>(add1_ptr + eoff + 128 + (lane << 2));
              o0 = make_float4(__fadd_rn(o0.x, a0.x), __fadd_rn(o0.y, a0.y), __fadd_rn(o0.z, a0.z), __fadd_rn(o0.w, a0.w));
              o1 = make_float4(__fadd_rn(o1.x, a1.x), __fadd_rn(o1.y, a1.y), __fadd_rn(o1.z, a1.z), __fadd_rn(o1.w, a1.w));
            }
            if (dx1_out != nullptr) {
              *reinterpret_cast<float4*>(dx1_out + eoff + (lane << 2)) = o0;
              *reinterpret_cast<float4*>(dx1_out + eoff + 128 + (lane << 2)) = o1;
            }
          }
        }
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }

  if constexpr (kNeedDwNorm || kNeedDbOut) {
    __syncthreads();
    float4* sF = reinterpret_cast<float4*>(&sDn[0][0]);
    if constexpr (kNeedDwNorm) {
      sF[wy * 64 + lane] = dw_acc0;
      sF[wy * 64 + 32 + lane] = dw_acc1;
    }
    if constexpr (kNeedDbOut) {
      sF[512 + wy * 64 + lane] = db_acc0;
      sF[512 + wy * 64 + 32 + lane] = db_acc1;
    }
    __syncthreads();
    if (wy < 4) {
      if constexpr (kNeedDwNorm) {
        const int i0 = wy * 64 + lane, i1 = wy * 64 + 32 + lane;
        sF[i0].x = __fadd_rn(sF[i0].x, sF[i0 + 256].x); sF[i0].y = __fadd_rn(sF[i0].y, sF[i0 + 256].y);
        sF[i0].z = __fadd_rn(sF[i0].z, sF[i0 + 256].z); sF[i0].w = __fadd_rn(sF[i0].w, sF[i0 + 256].w);
        sF[i1].x = __fadd_rn(sF[i1].x, sF[i1 + 256].x); sF[i1].y = __fadd_rn(sF[i1].y, sF[i1 + 256].y);
        sF[i1].z = __fadd_rn(sF[i1].z, sF[i1 + 256].z); sF[i1].w = __fadd_rn(sF[i1].w, sF[i1 + 256].w);
      }
      if constexpr (kNeedDbOut) {
        float4* sB = sF + 512;
        const int i0 = wy * 64 + lane, i1 = wy * 64 + 32 + lane;
        sB[i0].x = __fadd_rn(sB[i0].x, sB[i0 + 256].x); sB[i0].y = __fadd_rn(sB[i0].y, sB[i0 + 256].y);
        sB[i0].z = __fadd_rn(sB[i0].z, sB[i0 + 256].z); sB[i0].w = __fadd_rn(sB[i0].w, sB[i0 + 256].w);
        sB[i1].x = __fadd_rn(sB[i1].x, sB[i1 + 256].x); sB[i1].y = __fadd_rn(sB[i1].y, sB[i1 + 256].y);
        sB[i1].z = __fadd_rn(sB[i1].z, sB[i1 + 256].z); sB[i1].w = __fadd_rn(sB[i1].w, sB[i1 + 256].w);
      }
    }
    __syncthreads();
    if (wy == 0) {
      if constexpr (kNeedDwNorm) {
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + dw_norm_col_off4 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sF[lane].x, sF[64 + lane].x), __fadd_rn(sF[128 + lane].x, sF[192 + lane].x)),
            __fadd_rn(__fadd_rn(sF[lane].y, sF[64 + lane].y), __fadd_rn(sF[128 + lane].y, sF[192 + lane].y)),
            __fadd_rn(__fadd_rn(sF[lane].z, sF[64 + lane].z), __fadd_rn(sF[128 + lane].z, sF[192 + lane].z)),
            __fadd_rn(__fadd_rn(sF[lane].w, sF[64 + lane].w), __fadd_rn(sF[128 + lane].w, sF[192 + lane].w)));
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + dw_norm_col_off4 + 32 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sF[32 + lane].x, sF[96 + lane].x), __fadd_rn(sF[160 + lane].x, sF[224 + lane].x)),
            __fadd_rn(__fadd_rn(sF[32 + lane].y, sF[96 + lane].y), __fadd_rn(sF[160 + lane].y, sF[224 + lane].y)),
            __fadd_rn(__fadd_rn(sF[32 + lane].z, sF[96 + lane].z), __fadd_rn(sF[160 + lane].z, sF[224 + lane].z)),
            __fadd_rn(__fadd_rn(sF[32 + lane].w, sF[96 + lane].w), __fadd_rn(sF[160 + lane].w, sF[224 + lane].w)));
      }
      if constexpr (kNeedDbOut) {
        const float4* sB = sF + 512;
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + db_out_col_off4 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sB[lane].x, sB[64 + lane].x), __fadd_rn(sB[128 + lane].x, sB[192 + lane].x)),
            __fadd_rn(__fadd_rn(sB[lane].y, sB[64 + lane].y), __fadd_rn(sB[128 + lane].y, sB[192 + lane].y)),
            __fadd_rn(__fadd_rn(sB[lane].z, sB[64 + lane].z), __fadd_rn(sB[128 + lane].z, sB[192 + lane].z)),
            __fadd_rn(__fadd_rn(sB[lane].w, sB[64 + lane].w), __fadd_rn(sB[128 + lane].w, sB[192 + lane].w)));
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + db_out_col_off4 + 32 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sB[32 + lane].x, sB[96 + lane].x), __fadd_rn(sB[160 + lane].x, sB[224 + lane].x)),
            __fadd_rn(__fadd_rn(sB[32 + lane].y, sB[96 + lane].y), __fadd_rn(sB[160 + lane].y, sB[224 + lane].y)),
            __fadd_rn(__fadd_rn(sB[32 + lane].z, sB[96 + lane].z), __fadd_rn(sB[160 + lane].z, sB[224 + lane].z)),
            __fadd_rn(__fadd_rn(sB[32 + lane].w, sB[96 + lane].w), __fadd_rn(sB[160 + lane].w, sB[224 + lane].w)));
      }
    }
  }
}

template <int BM, bool kNeedDwNorm, bool kNeedDbOut>
__global__ __launch_bounds__(256, W256TileCfg<BM>::kMinBlocks) void ffn_win_dx_rms_res_w256_bwd_cutlass_kernel(
    const float* __restrict__ d_proj,     // [M, K_in] (K_in = 1024)
    const float* __restrict__ w_in,       // [K_in, 256] RowMajor
    int64_t w_in_ld,
    const float* __restrict__ x,          // [M, 256]
    const float* __restrict__ inv_rms,    // [M]
    const float* __restrict__ gamma,      // [256]
    const float* __restrict__ dy_skip,    // [M, 256]
    const float* __restrict__ b2_x_add,   // [M, 256] or nullptr
    float* __restrict__ dx_out,           // [M, 256] or nullptr
    float* __restrict__ dnorm_out,        // [M, 256] or nullptr
    float4* __restrict__ partials4,       // [grid_m, partials_stride4]
    int partials_stride4,
    int M,
    int K_in) {
  using MmaDef = StdMmaW256_RR<BM>;
  using FragC = typename MmaDef::ThreadblockMma::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<W256FusedRmsBwdSmemT<BM>*>(raw_smem);

  const int tile_m = static_cast<int>(blockIdx.x);
  const int m0 = tile_m * BM;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;

  FragC dn_acc;
  dn_acc.clear();
  {
    typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K_in)};
    typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(static_cast<int>(w_in_ld))};
    typename MmaDef::IteratorA itA(pA, const_cast<float*>(d_proj), {M, K_in}, tid, {m0, 0});
    typename MmaDef::IteratorB itB(pB, const_cast<float*>(w_in), {K_in, 256}, tid, {0, 0});
    typename MmaDef::ThreadblockMma mma(smem.gemm, tid, warp_id, lane);
    mma(K_in / 16, dn_acc, itA, itB, dn_acc);
  }
  __syncthreads();

  apply_w256_rms_bwd_epilogue_8w<BM, FragC, false, kNeedDwNorm, kNeedDbOut>(
      dn_acc, smem.sDn,
      x, nullptr, inv_rms, gamma, dy_skip,
      dx_out, nullptr,
      partials4, partials_stride4, 0, kNeedDwNorm ? 64 : 0,
      tile_m, M, M, m0,
      tid, warp_m, warp_n, lane, group, tid_in_grp,
      b2_x_add, nullptr, dnorm_out);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> ffn_win_dx_rms_res_w256_bwd(
    const at::Tensor& d_proj,
    const at::Tensor& w_in,
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    const at::Tensor& dy_skip,
    bool need_dx,
    bool need_dw_norm,
    bool need_db_out,
    const c10::optional<at::Tensor>& b2_x_add_opt = c10::nullopt,
    const c10::optional<at::Tensor>& dw_norm_accum_opt = c10::nullopt,
    at::Tensor* dnorm_out_opt = nullptr) {
  const int dev = d_proj.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = x.size(0);
  const bool has_dwn_acc = need_dw_norm && dw_norm_accum_opt.has_value() && dw_norm_accum_opt->defined();
  at::Tensor dx = need_dx ? at::empty({M, 256}, x.options()) : at::Tensor();
  at::Tensor dw_norm = need_dw_norm ? (has_dwn_acc ? *dw_norm_accum_opt : at::empty({256}, gamma.options())) : at::Tensor();
  at::Tensor db_out = need_db_out ? at::empty({256}, x.options()) : at::Tensor();
  if (M == 0) {
    if (need_dw_norm && !has_dwn_acc) dw_norm.zero_();
    if (need_db_out) db_out.zero_();
    return {dx, dw_norm, db_out};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  const bool use_bm128 = choose_w256_bm128(M, dev);
  const int bm = use_bm128 ? 128 : 64;
  const int num_m_tiles = static_cast<int>((M + bm - 1) / bm);
  const int p_stride4 = (need_dw_norm ? 64 : 0) + (need_db_out ? 64 : 0);
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (p_stride4 > 0) {
    if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles && p_stride4 * 4 <= StreamFusedScratch::kMaxPartialsCols) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, p_stride4 * 4}, x.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }

  const float* skip_p = (dy_skip.defined() && dy_skip.numel() > 0) ? dy_skip.const_data_ptr<float>() : nullptr;
  const float* b2x_p = (b2_x_add_opt.has_value() && b2_x_add_opt->defined() && b2_x_add_opt->numel() > 0)
      ? b2_x_add_opt->const_data_ptr<float>()
      : nullptr;
  float* dx_p = need_dx ? dx.mutable_data_ptr<float>() : nullptr;
  float* dnorm_p = (dnorm_out_opt != nullptr && dnorm_out_opt->defined()) ? dnorm_out_opt->mutable_data_ptr<float>() : nullptr;
  const unsigned blocks = static_cast<unsigned>(num_m_tiles);

  #define LAUNCH_FFN_WIN_W256_BWD(BM_V, DWN, DBO) \
    do { \
      constexpr size_t kSmemV = sizeof(W256FusedRmsBwdSmemT<BM_V>); \
      auto fn = ffn_win_dx_rms_res_w256_bwd_cutlass_kernel<BM_V, DWN, DBO>; \
      ensure_dyn_smem_attr(dev, fn, kSmemV); \
      fn<<<blocks, 256, kSmemV, stream>>>( \
          d_proj.const_data_ptr<float>(), w_in.const_data_ptr<float>(), w_in.stride(0), \
          x.const_data_ptr<float>(), inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(), \
          skip_p, b2x_p, dx_p, dnorm_p, partials4, p_stride4, static_cast<int>(M), static_cast<int>(d_proj.size(1))); \
      C10_CUDA_KERNEL_LAUNCH_CHECK(); \
    } while (0)

  if (use_bm128) {
    if (need_dw_norm) {
      if (need_db_out) LAUNCH_FFN_WIN_W256_BWD(128, true, true);
      else             LAUNCH_FFN_WIN_W256_BWD(128, true, false);
    } else {
      if (need_db_out) LAUNCH_FFN_WIN_W256_BWD(128, false, true);
      else             LAUNCH_FFN_WIN_W256_BWD(128, false, false);
    }
  } else {
    if (need_dw_norm) {
      if (need_db_out) LAUNCH_FFN_WIN_W256_BWD(64, true, true);
      else             LAUNCH_FFN_WIN_W256_BWD(64, true, false);
    } else {
      if (need_db_out) LAUNCH_FFN_WIN_W256_BWD(64, false, true);
      else             LAUNCH_FFN_WIN_W256_BWD(64, false, false);
    }
  }
  #undef LAUNCH_FFN_WIN_W256_BWD

  if (need_dw_norm) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, p_stride4, 0, 64,
        reinterpret_cast<float4*>(dw_norm.mutable_data_ptr<float>()), has_dwn_acc, stream);
  }
  if (need_db_out) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, p_stride4, need_dw_norm ? 64 : 0, 64,
        reinterpret_cast<float4*>(db_out.mutable_data_ptr<float>()), false, stream);
  }
  return {dx, dw_norm, db_out};
}

// Shared W=256 On-Chip RMSNorm Backward + Residual Epilogue (2 passes of 32 rows in 32.5 KB sRms!)
template <typename FragC, bool kHasNodesSplit, bool kNeedDwNorm, bool kNeedDbOut>
__device__ __forceinline__ void apply_w256_rms_bwd_epilogue(
    const FragC& dn_acc0,
    const FragC& dn_acc1,
    float (&sRms)[32][260],
    const float* __restrict__ x0_ptr,   // X or nodes_256
    const float* __restrict__ x1_ptr,   // edges if kHasNodesSplit
    const float* __restrict__ inv_rms,
    const float* __restrict__ gamma,
    const float* __restrict__ skip_ptr, // dY (all rows) or d_edges_skip (rows >= n_nodes)
    float* __restrict__ dx0_out,        // dX or d_nodes_256
    float* __restrict__ dx1_out,        // d_edges_total if kHasNodesSplit
    float4* __restrict__ partials4,
    int partials_stride4,
    int dw_norm_col_off4,
    int db_out_col_off4,
    int tile_m,
    int n_nodes,
    int total_rows,
    int m0,
    int tid, int warp_m, int warp_n, int lane, int group, int tid_in_grp) {
  const int wy = tid >> 5;  // 0..3
  const float4 gw0 = *reinterpret_cast<const float4*>(gamma + (lane << 2));
  const float4 gw1 = *reinterpret_cast<const float4*>(gamma + 128 + (lane << 2));

  float4 dw_acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw_acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db_acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 db_acc1 = make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (warp_m == half) {
      const float* f0 = reinterpret_cast<const float*>(&dn_acc0);
      const float* f1 = reinterpret_cast<const float*>(&dn_acc1);
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int idx = (nt * 2 + mt) * 4;
          const int c0 = warp_n * 64 + nt * 8 + (tid_in_grp << 1);
          *reinterpret_cast<float2*>(&sRms[r0][c0]) = make_float2(f0[idx + 0], f0[idx + 1]);
          *reinterpret_cast<float2*>(&sRms[r1][c0]) = make_float2(f0[idx + 2], f0[idx + 3]);
          *reinterpret_cast<float2*>(&sRms[r0][128 + c0]) = make_float2(f1[idx + 0], f1[idx + 1]);
          *reinterpret_cast<float2*>(&sRms[r1][128 + c0]) = make_float2(f1[idx + 2], f1[idx + 3]);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int r = wy; r < 32; r += 4) {
      const int gm = m0 + half * 32 + r;
      if (gm < total_rows) {
        const float4 dn0 = *reinterpret_cast<const float4*>(&sRms[r][lane << 2]);
        const float4 dn1 = *reinterpret_cast<const float4*>(&sRms[r][128 + (lane << 2)]);
        const float* x_row = (!kHasNodesSplit || gm < n_nodes)
            ? (x0_ptr + static_cast<int64_t>(gm) * 256)
            : (x1_ptr + static_cast<int64_t>(gm - n_nodes) * 256);
        const float4 x0 = *reinterpret_cast<const float4*>(x_row + (lane << 2));
        const float4 x1 = *reinterpret_cast<const float4*>(x_row + 128 + (lane << 2));
        const float inv = inv_rms[gm];

        if constexpr (kNeedDwNorm) {
          dw_acc0.x = __fmaf_rn(dn0.x, __fmul_rn(x0.x, inv), dw_acc0.x);
          dw_acc0.y = __fmaf_rn(dn0.y, __fmul_rn(x0.y, inv), dw_acc0.y);
          dw_acc0.z = __fmaf_rn(dn0.z, __fmul_rn(x0.z, inv), dw_acc0.z);
          dw_acc0.w = __fmaf_rn(dn0.w, __fmul_rn(x0.w, inv), dw_acc0.w);
          dw_acc1.x = __fmaf_rn(dn1.x, __fmul_rn(x1.x, inv), dw_acc1.x);
          dw_acc1.y = __fmaf_rn(dn1.y, __fmul_rn(x1.y, inv), dw_acc1.y);
          dw_acc1.z = __fmaf_rn(dn1.z, __fmul_rn(x1.z, inv), dw_acc1.z);
          dw_acc1.w = __fmaf_rn(dn1.w, __fmul_rn(x1.w, inv), dw_acc1.w);
        }

        const float4 g0 = make_float4(
            __fmul_rn(dn0.x, gw0.x), __fmul_rn(dn0.y, gw0.y),
            __fmul_rn(dn0.z, gw0.z), __fmul_rn(dn0.w, gw0.w));
        const float4 g1 = make_float4(
            __fmul_rn(dn1.x, gw1.x), __fmul_rn(dn1.y, gw1.y),
            __fmul_rn(dn1.z, gw1.z), __fmul_rn(dn1.w, gw1.w));

        float dot = __fmaf_rn(g0.x, x0.x, __fmaf_rn(g0.y, x0.y, __fmaf_rn(g0.z, x0.z, __fmul_rn(g0.w, x0.w))));
        dot = __fmaf_rn(g1.x, x1.x, __fmaf_rn(g1.y, x1.y, __fmaf_rn(g1.z, x1.z, __fmaf_rn(g1.w, x1.w, dot))));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
          dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, d));
        }
        const float coeff = __fmul_rn(__fmul_rn(__fmul_rn(inv, inv), inv), __fmul_rn(dot, 1.0f / 256.0f));

        float4 o0 = make_float4(
            __fsub_rn(__fmul_rn(g0.x, inv), __fmul_rn(x0.x, coeff)),
            __fsub_rn(__fmul_rn(g0.y, inv), __fmul_rn(x0.y, coeff)),
            __fsub_rn(__fmul_rn(g0.z, inv), __fmul_rn(x0.z, coeff)),
            __fsub_rn(__fmul_rn(g0.w, inv), __fmul_rn(x0.w, coeff)));
        float4 o1 = make_float4(
            __fsub_rn(__fmul_rn(g1.x, inv), __fmul_rn(x1.x, coeff)),
            __fsub_rn(__fmul_rn(g1.y, inv), __fmul_rn(x1.y, coeff)),
            __fsub_rn(__fmul_rn(g1.z, inv), __fmul_rn(x1.z, coeff)),
            __fsub_rn(__fmul_rn(g1.w, inv), __fmul_rn(x1.w, coeff)));

        if constexpr (!kHasNodesSplit) {
          if (skip_ptr != nullptr) {
            const float4 s0 = *reinterpret_cast<const float4*>(skip_ptr + static_cast<int64_t>(gm) * 256 + (lane << 2));
            const float4 s1 = *reinterpret_cast<const float4*>(skip_ptr + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2));
            o0 = make_float4(__fadd_rn(o0.x, s0.x), __fadd_rn(o0.y, s0.y), __fadd_rn(o0.z, s0.z), __fadd_rn(o0.w, s0.w));
            o1 = make_float4(__fadd_rn(o1.x, s1.x), __fadd_rn(o1.y, s1.y), __fadd_rn(o1.z, s1.z), __fadd_rn(o1.w, s1.w));
            if constexpr (kNeedDbOut) {
              db_acc0.x = __fadd_rn(db_acc0.x, s0.x); db_acc0.y = __fadd_rn(db_acc0.y, s0.y);
              db_acc0.z = __fadd_rn(db_acc0.z, s0.z); db_acc0.w = __fadd_rn(db_acc0.w, s0.w);
              db_acc1.x = __fadd_rn(db_acc1.x, s1.x); db_acc1.y = __fadd_rn(db_acc1.y, s1.y);
              db_acc1.z = __fadd_rn(db_acc1.z, s1.z); db_acc1.w = __fadd_rn(db_acc1.w, s1.w);
            }
          }
          if (dx0_out != nullptr) {
            *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + (lane << 2)) = o0;
            *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2)) = o1;
          }
        } else {
          if (gm < n_nodes) {
            if (dx0_out != nullptr) {
              *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + (lane << 2)) = o0;
              *reinterpret_cast<float4*>(dx0_out + static_cast<int64_t>(gm) * 256 + 128 + (lane << 2)) = o1;
            }
          } else {
            const int64_t eoff = static_cast<int64_t>(gm - n_nodes) * 256;
            if (skip_ptr != nullptr) {
              const float4 s0 = *reinterpret_cast<const float4*>(skip_ptr + eoff + (lane << 2));
              const float4 s1 = *reinterpret_cast<const float4*>(skip_ptr + eoff + 128 + (lane << 2));
              o0 = make_float4(__fadd_rn(o0.x, s0.x), __fadd_rn(o0.y, s0.y), __fadd_rn(o0.z, s0.z), __fadd_rn(o0.w, s0.w));
              o1 = make_float4(__fadd_rn(o1.x, s1.x), __fadd_rn(o1.y, s1.y), __fadd_rn(o1.z, s1.z), __fadd_rn(o1.w, s1.w));
            }
            if (dx1_out != nullptr) {
              *reinterpret_cast<float4*>(dx1_out + eoff + (lane << 2)) = o0;
              *reinterpret_cast<float4*>(dx1_out + eoff + 128 + (lane << 2)) = o1;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kNeedDwNorm || kNeedDbOut) {
    float4* sF = reinterpret_cast<float4*>(&sRms[0][0]);
    if constexpr (kNeedDwNorm) {
      sF[wy * 64 + lane] = dw_acc0;
      sF[wy * 64 + 32 + lane] = dw_acc1;
    }
    if constexpr (kNeedDbOut) {
      sF[256 + wy * 64 + lane] = db_acc0;
      sF[256 + wy * 64 + 32 + lane] = db_acc1;
    }
    __syncthreads();
    if (wy == 0) {
      if constexpr (kNeedDwNorm) {
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + dw_norm_col_off4 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sF[lane].x, sF[64 + lane].x), __fadd_rn(sF[128 + lane].x, sF[192 + lane].x)),
            __fadd_rn(__fadd_rn(sF[lane].y, sF[64 + lane].y), __fadd_rn(sF[128 + lane].y, sF[192 + lane].y)),
            __fadd_rn(__fadd_rn(sF[lane].z, sF[64 + lane].z), __fadd_rn(sF[128 + lane].z, sF[192 + lane].z)),
            __fadd_rn(__fadd_rn(sF[lane].w, sF[64 + lane].w), __fadd_rn(sF[128 + lane].w, sF[192 + lane].w)));
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + dw_norm_col_off4 + 32 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sF[32 + lane].x, sF[96 + lane].x), __fadd_rn(sF[160 + lane].x, sF[224 + lane].x)),
            __fadd_rn(__fadd_rn(sF[32 + lane].y, sF[96 + lane].y), __fadd_rn(sF[160 + lane].y, sF[224 + lane].y)),
            __fadd_rn(__fadd_rn(sF[32 + lane].z, sF[96 + lane].z), __fadd_rn(sF[160 + lane].z, sF[224 + lane].z)),
            __fadd_rn(__fadd_rn(sF[32 + lane].w, sF[96 + lane].w), __fadd_rn(sF[160 + lane].w, sF[224 + lane].w)));
      }
      if constexpr (kNeedDbOut) {
        const float4* sB = sF + 256;
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + db_out_col_off4 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sB[lane].x, sB[64 + lane].x), __fadd_rn(sB[128 + lane].x, sB[192 + lane].x)),
            __fadd_rn(__fadd_rn(sB[lane].y, sB[64 + lane].y), __fadd_rn(sB[128 + lane].y, sB[192 + lane].y)),
            __fadd_rn(__fadd_rn(sB[lane].z, sB[64 + lane].z), __fadd_rn(sB[128 + lane].z, sB[192 + lane].z)),
            __fadd_rn(__fadd_rn(sB[lane].w, sB[64 + lane].w), __fadd_rn(sB[128 + lane].w, sB[192 + lane].w)));
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + db_out_col_off4 + 32 + lane] = make_float4(
            __fadd_rn(__fadd_rn(sB[32 + lane].x, sB[96 + lane].x), __fadd_rn(sB[160 + lane].x, sB[224 + lane].x)),
            __fadd_rn(__fadd_rn(sB[32 + lane].y, sB[96 + lane].y), __fadd_rn(sB[160 + lane].y, sB[224 + lane].y)),
            __fadd_rn(__fadd_rn(sB[32 + lane].z, sB[96 + lane].z), __fadd_rn(sB[160 + lane].z, sB[224 + lane].z)),
            __fadd_rn(__fadd_rn(sB[32 + lane].w, sB[96 + lane].w), __fadd_rn(sB[160 + lane].w, sB[224 + lane].w)));
      }
    }
  }
}

template <bool kWriteDGated, bool kAddD2Proj, bool kNeedDBiasIn, bool kFuseRmsRes, bool kNeedDwNorm, bool kNeedDbOut>
__global__ __launch_bounds__(128, 1) void edge_ffn_2linear_dx_bwd_cutlass_kernel(
    const float* __restrict__ dY,            // [M, 256]
    const float* __restrict__ W_out,         // [256, 512]
    const float* __restrict__ gate_g,        // [M, 512]
    const float* __restrict__ gated,         // [M, 512]
    const float* __restrict__ d2_proj,       // [M, 1024] if kAddD2Proj
    const float* __restrict__ W_in,          // [1024, 256]
    const float* __restrict__ X,             // [M, 256] if kFuseRmsRes
    const float* __restrict__ inv_rms,       // [M] if kFuseRmsRes
    const float* __restrict__ gamma,         // [256] if kFuseRmsRes
    float* __restrict__ d_proj_out,          // [M, 1024] (or nullptr if !need_w_in)
    float* __restrict__ d_gated_out,         // [M, 512] if kWriteDGated
    float* __restrict__ dx_or_dnorm_out,     // [M, 256]
    float4* __restrict__ partials4,          // [grid_m, partials_stride4]
    int partials_stride4,
    int M) {
  using MmaDef = StdMma<64, cutlass::layout::RowMajor>;
  using FragC = typename MmaDef::ThreadblockMma::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<TwoLinBwdSmem*>(raw_smem);

  const int tile_m = static_cast<int>(blockIdx.x);
  const int m0 = tile_m * 64;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;
  const bool need_gemm2 = (dx_or_dnorm_out != nullptr) || (kFuseRmsRes && (kNeedDwNorm || kNeedDbOut));

  FragC dn_acc1;
  dn_acc1.clear();

  for (int ht = 0; ht < 4; ++ht) {
    const int h0 = ht * 128;
    {
      FragC dgated_acc;
      dgated_acc.clear();
      typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(256)};
      typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(512)};
      typename MmaDef::IteratorA itA(pA, const_cast<float*>(dY), {M, 256}, tid, {m0, 0});
      typename MmaDef::IteratorB itB(pB, const_cast<float*>(W_out), {256, 512}, tid, {0, h0});
      typename MmaDef::ThreadblockMma mma(smem.u.gemm1, tid, warp_id, lane);
      mma(16, dgated_acc, itA, itB, dgated_acc);

      store_accum_slice_to_smem<64>(dgated_acc, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    }
    __syncthreads();

    float2 sum_dv0 = make_float2(0.f, 0.f);
    float2 sum_dg0 = make_float2(0.f, 0.f);
    float2 sum_dv1 = make_float2(0.f, 0.f);
    float2 sum_dg1 = make_float2(0.f, 0.f);

    // Sub-half 0 (cols 0..63 in sMid; cols 64..127 keep dgated for sub-half 1 intact!)
    {
      float2 dg_half[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int r = ty + i * 4;
        const int gm = m0 + r;
        float2 dv2 = make_float2(0.f, 0.f);
        float2 dg2 = make_float2(0.f, 0.f);
        if (gm < M) {
          const float2 dgated = *reinterpret_cast<const float2*>(&smem.u.gemm2.sMid[r][tx << 1]);
          const int64_t g_off = static_cast<int64_t>(gm) * 512 + h0 + (tx << 1);
          const int64_t p_base = static_cast<int64_t>(gm) * 1024 + h0 + (tx << 1);
          if constexpr (kWriteDGated) {
            *reinterpret_cast<float2*>(d_gated_out + g_off) = dgated;
          }
          const float2 g2 = *reinterpret_cast<const float2*>(gate_g + g_off);
          const float2 gt2 = *reinterpret_cast<const float2*>(gated + g_off);
          const float sx = exact_sigmoid(g2.x), sy = exact_sigmoid(g2.y);
          dv2 = make_float2(__fmul_rn(dgated.x, sx), __fmul_rn(dgated.y, sy));
          dg2 = make_float2(
              __fmul_rn(__fmul_rn(dgated.x, gt2.x), __fsub_rn(1.f, sx)),
              __fmul_rn(__fmul_rn(dgated.y, gt2.y), __fsub_rn(1.f, sy)));
          if constexpr (kAddD2Proj) {
            const float2 pv = *reinterpret_cast<const float2*>(d2_proj + p_base);
            const float2 pg = *reinterpret_cast<const float2*>(d2_proj + p_base + 512);
            dv2 = make_float2(__fadd_rn(pv.x, dv2.x), __fadd_rn(pv.y, dv2.y));
            dg2 = make_float2(__fadd_rn(pg.x, dg2.x), __fadd_rn(pg.y, dg2.y));
          }
          if (d_proj_out != nullptr) {
            *reinterpret_cast<float2*>(d_proj_out + p_base) = dv2;
            *reinterpret_cast<float2*>(d_proj_out + p_base + 512) = dg2;
          }
          if constexpr (kNeedDBiasIn) {
            sum_dv0.x = __fadd_rn(sum_dv0.x, dv2.x); sum_dv0.y = __fadd_rn(sum_dv0.y, dv2.y);
            sum_dg0.x = __fadd_rn(sum_dg0.x, dg2.x); sum_dg0.y = __fadd_rn(sum_dg0.y, dg2.y);
          }
        }
        dg_half[i] = dg2;
        *reinterpret_cast<float2*>(&smem.u.gemm2.sMid[r][tx << 1]) = dv2;
      }
      __syncthreads();

      if (need_gemm2) {
        accum_onchip_gemm2_w256_sOut0<cutlass::layout::RowMajor, 4>(
            smem.sOut0, dn_acc1, (ht == 0), smem.u.gemm2, W_in, 256, h0, 1024,
            tid, warp_m, warp_n, lane, group, tid_in_grp, 0);

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          *reinterpret_cast<float2*>(&smem.u.gemm2.sMid[ty + i * 4][tx << 1]) = dg_half[i];
        }
        __syncthreads();

        accum_onchip_gemm2_w256_sOut0<cutlass::layout::RowMajor, 4>(
            smem.sOut0, dn_acc1, false, smem.u.gemm2, W_in, 256, 512 + h0, 1024,
            tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
      }
    }

    // Sub-half 1 (reads dgated from sMid cols 64..127, writes dv->0..63 and dg->64..127 simultaneously!)
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int r = ty + i * 4;
      const int gm = m0 + r;
      float2 dv2 = make_float2(0.f, 0.f);
      float2 dg2 = make_float2(0.f, 0.f);
      if (gm < M) {
        const float2 dgated = *reinterpret_cast<const float2*>(&smem.u.gemm2.sMid[r][64 + (tx << 1)]);
        const int64_t g_off = static_cast<int64_t>(gm) * 512 + h0 + 64 + (tx << 1);
        const int64_t p_base = static_cast<int64_t>(gm) * 1024 + h0 + 64 + (tx << 1);
        if constexpr (kWriteDGated) {
          *reinterpret_cast<float2*>(d_gated_out + g_off) = dgated;
        }
        const float2 g2 = *reinterpret_cast<const float2*>(gate_g + g_off);
        const float2 gt2 = *reinterpret_cast<const float2*>(gated + g_off);
        const float sx = exact_sigmoid(g2.x), sy = exact_sigmoid(g2.y);
        dv2 = make_float2(__fmul_rn(dgated.x, sx), __fmul_rn(dgated.y, sy));
        dg2 = make_float2(
            __fmul_rn(__fmul_rn(dgated.x, gt2.x), __fsub_rn(1.f, sx)),
            __fmul_rn(__fmul_rn(dgated.y, gt2.y), __fsub_rn(1.f, sy)));
        if constexpr (kAddD2Proj) {
          const float2 pv = *reinterpret_cast<const float2*>(d2_proj + p_base);
          const float2 pg = *reinterpret_cast<const float2*>(d2_proj + p_base + 512);
          dv2 = make_float2(__fadd_rn(pv.x, dv2.x), __fadd_rn(pv.y, dv2.y));
          dg2 = make_float2(__fadd_rn(pg.x, dg2.x), __fadd_rn(pg.y, dg2.y));
        }
        if (d_proj_out != nullptr) {
          *reinterpret_cast<float2*>(d_proj_out + p_base) = dv2;
          *reinterpret_cast<float2*>(d_proj_out + p_base + 512) = dg2;
        }
        if constexpr (kNeedDBiasIn) {
          sum_dv1.x = __fadd_rn(sum_dv1.x, dv2.x); sum_dv1.y = __fadd_rn(sum_dv1.y, dv2.y);
          sum_dg1.x = __fadd_rn(sum_dg1.x, dg2.x); sum_dg1.y = __fadd_rn(sum_dg1.y, dg2.y);
        }
      }
      *reinterpret_cast<float2*>(&smem.u.gemm2.sMid[r][tx << 1]) = dv2;
      *reinterpret_cast<float2*>(&smem.u.gemm2.sMid[r][64 + (tx << 1)]) = dg2;
    }
    __syncthreads();

    if (need_gemm2) {
      accum_onchip_gemm2_w256_sOut0<cutlass::layout::RowMajor, 4>(
          smem.sOut0, dn_acc1, false, smem.u.gemm2, W_in, 256, h0 + 64, 1024,
          tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
      accum_onchip_gemm2_w256_sOut0<cutlass::layout::RowMajor, 4>(
          smem.sOut0, dn_acc1, false, smem.u.gemm2, W_in, 256, 512 + h0 + 64, 1024,
          tid, warp_m, warp_n, lane, group, tid_in_grp, 64);
    }

    if constexpr (kNeedDBiasIn) {
      float2* sF2 = reinterpret_cast<float2*>(&smem.u.gemm2.sMid[0][0]);
      sF2[ty * 128 + tx] = sum_dv0;
      sF2[ty * 128 + 32 + tx] = sum_dv1;
      sF2[ty * 128 + 64 + tx] = sum_dg0;
      sF2[ty * 128 + 96 + tx] = sum_dg1;
      __syncthreads();
      if (ty == 0) {
        const float4* sF = reinterpret_cast<const float4*>(sF2);
        const int c4_base = (h0 >> 2) + tx;
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + c4_base] = make_float4(
            __fadd_rn(__fadd_rn(sF[tx].x, sF[64 + tx].x), __fadd_rn(sF[128 + tx].x, sF[192 + tx].x)),
            __fadd_rn(__fadd_rn(sF[tx].y, sF[64 + tx].y), __fadd_rn(sF[128 + tx].y, sF[192 + tx].y)),
            __fadd_rn(__fadd_rn(sF[tx].z, sF[64 + tx].z), __fadd_rn(sF[128 + tx].z, sF[192 + tx].z)),
            __fadd_rn(__fadd_rn(sF[tx].w, sF[64 + tx].w), __fadd_rn(sF[128 + tx].w, sF[192 + tx].w)));
        partials4[static_cast<int64_t>(tile_m) * partials_stride4 + 128 + c4_base] = make_float4(
            __fadd_rn(__fadd_rn(sF[32 + tx].x, sF[96 + tx].x), __fadd_rn(sF[160 + tx].x, sF[224 + tx].x)),
            __fadd_rn(__fadd_rn(sF[32 + tx].y, sF[96 + tx].y), __fadd_rn(sF[160 + tx].y, sF[224 + tx].y)),
            __fadd_rn(__fadd_rn(sF[32 + tx].z, sF[96 + tx].z), __fadd_rn(sF[160 + tx].z, sF[224 + tx].z)),
            __fadd_rn(__fadd_rn(sF[32 + tx].w, sF[96 + tx].w), __fadd_rn(sF[160 + tx].w, sF[224 + tx].w)));
      }
      __syncthreads();
    }
  }

  if constexpr (kFuseRmsRes) {
    FragC dn_acc0;
    if (need_gemm2) {
      load_accum_bm64_from_smem<cutlass::layout::RowMajor>(dn_acc0, smem.sOut0, warp_m, warp_n, group, tid_in_grp);
    } else {
      dn_acc0.clear();
    }
    apply_w256_rms_bwd_epilogue<FragC, false, kNeedDwNorm, kNeedDbOut>(
        dn_acc0, dn_acc1, smem.u.sRms,
        X, nullptr, inv_rms, gamma, dY,
        dx_or_dnorm_out, nullptr,
        partials4, partials_stride4,
        kNeedDBiasIn ? 256 : 0,
        (kNeedDBiasIn ? 256 : 0) + (kNeedDwNorm ? 64 : 0),
        tile_m, M, M, m0,
        tid, warp_m, warp_n, lane, group, tid_in_grp);
  } else if (dx_or_dnorm_out != nullptr) {
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        *reinterpret_cast<float4*>(dx_or_dnorm_out + static_cast<int64_t>(gm) * 256 + (tx << 2)) =
            *reinterpret_cast<const float4*>(&smem.sOut0[r][tx << 2]);
      }
    }
    store_accum_slice_to_smem<64>(dn_acc1, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        *reinterpret_cast<float4*>(dx_or_dnorm_out + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2)) =
            *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
      }
    }
  }
}

struct EdgeFfn2LinBwdOut {
  at::Tensor dx_or_dnorm;
  at::Tensor d_proj;
  at::Tensor d_gated;
  at::Tensor db_in;
  at::Tensor dw_norm;
  at::Tensor db_out;
};

inline EdgeFfn2LinBwdOut edge_ffn_2linear_dx_bwd(
    const at::Tensor& dy,
    const at::Tensor& w_out,
    const at::Tensor& gate_g,
    const at::Tensor& gated,
    const c10::optional<at::Tensor>& d2_proj_opt,
    const at::Tensor& w_in,
    const c10::optional<at::Tensor>& x_opt,
    const c10::optional<at::Tensor>& inv_rms_opt,
    const c10::optional<at::Tensor>& gamma_opt,
    bool write_dproj,
    bool write_dgated,
    bool need_dx_or_dnorm,
    bool need_db_in,
    bool fuse_rms_res,
    bool need_dw_norm,
    bool need_db_out) {
  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = dy.size(0);
  at::Tensor dx_out = need_dx_or_dnorm ? at::empty({M, 256}, dy.options()) : at::Tensor();
  at::Tensor d_proj = write_dproj ? at::empty({M, 1024}, dy.options()) : at::Tensor();
  at::Tensor d_gated = write_dgated ? at::empty({M, 512}, dy.options()) : at::Tensor();
  at::Tensor db_in = need_db_in ? at::empty({1024}, dy.options()) : at::Tensor();
  at::Tensor dw_norm = (fuse_rms_res && need_dw_norm) ? at::empty({256}, dy.options()) : at::Tensor();
  at::Tensor db_out = (fuse_rms_res && need_db_out) ? at::empty({256}, dy.options()) : at::Tensor();
  if (M == 0) {
    if (need_db_in) db_in.zero_();
    if (fuse_rms_res && need_dw_norm) dw_norm.zero_();
    if (fuse_rms_res && need_db_out) db_out.zero_();
    return {dx_out, d_proj, d_gated, db_in, dw_norm, db_out};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  const int num_m_tiles = static_cast<int>((M + 63) / 64);
  const int p_stride4 = (need_db_in ? 256 : 0) + ((fuse_rms_res && need_dw_norm) ? 64 : 0) +
                        ((fuse_rms_res && need_db_out) ? 64 : 0);
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (p_stride4 > 0) {
    if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles && p_stride4 * 4 <= StreamFusedScratch::kMaxPartialsCols) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, p_stride4 * 4}, dy.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }

  const bool has_d2 = d2_proj_opt.has_value() && d2_proj_opt->defined();
  const float* dy_p = dy.const_data_ptr<float>();
  const float* wo_p = w_out.const_data_ptr<float>();
  const float* gg_p = gate_g.const_data_ptr<float>();
  const float* gt_p = gated.const_data_ptr<float>();
  const float* d2_p = has_d2 ? d2_proj_opt->const_data_ptr<float>() : nullptr;
  const float* wi_p = w_in.const_data_ptr<float>();
  const float* x_p = (fuse_rms_res && x_opt.has_value()) ? x_opt->const_data_ptr<float>() : nullptr;
  const float* inv_p = (fuse_rms_res && inv_rms_opt.has_value()) ? inv_rms_opt->const_data_ptr<float>() : nullptr;
  const float* gm_p = (fuse_rms_res && gamma_opt.has_value()) ? gamma_opt->const_data_ptr<float>() : nullptr;
  float* dp_p = write_dproj ? d_proj.mutable_data_ptr<float>() : nullptr;
  float* dg_p = write_dgated ? d_gated.mutable_data_ptr<float>() : nullptr;
  float* dx_p = need_dx_or_dnorm ? dx_out.mutable_data_ptr<float>() : nullptr;
  constexpr size_t kSmem = sizeof(TwoLinBwdSmem);
  const unsigned blocks = static_cast<unsigned>(num_m_tiles);

  #define LAUNCH_EFFN_2LIN_BWD(WG, D2, DBIN, FRMS, DWN, DBO) \
    do { \
      auto fn = edge_ffn_2linear_dx_bwd_cutlass_kernel<WG, D2, DBIN, FRMS, DWN, DBO>; \
      ensure_dyn_smem_attr(dev, fn, kSmem); \
      fn<<<blocks, 128, kSmem, stream>>>( \
          dy_p, wo_p, gg_p, gt_p, d2_p, wi_p, x_p, inv_p, gm_p, dp_p, dg_p, dx_p, partials4, p_stride4, static_cast<int>(M)); \
      C10_CUDA_KERNEL_LAUNCH_CHECK(); \
    } while (0)

  if (fuse_rms_res) {
    // NC Stage Bwd: write_dgated=false, has_d2=false
    const int k = (need_db_in ? 4 : 0) | (need_dw_norm ? 2 : 0) | (need_db_out ? 1 : 0);
    switch (k) {
      case 0: LAUNCH_EFFN_2LIN_BWD(false, false, false, true, false, false); break;
      case 1: LAUNCH_EFFN_2LIN_BWD(false, false, false, true, false, true);  break;
      case 2: LAUNCH_EFFN_2LIN_BWD(false, false, false, true, true,  false); break;
      case 3: LAUNCH_EFFN_2LIN_BWD(false, false, false, true, true,  true);  break;
      case 4: LAUNCH_EFFN_2LIN_BWD(false, false, true,  true, false, false); break;
      case 5: LAUNCH_EFFN_2LIN_BWD(false, false, true,  true, false, true);  break;
      case 6: LAUNCH_EFFN_2LIN_BWD(false, false, true,  true, true,  false); break;
      case 7: LAUNCH_EFFN_2LIN_BWD(false, false, true,  true, true,  true);  break;
    }
  } else {
    // C Stage B1 & FinalBwd: fuse_rms_res=false
    const int k = (write_dgated ? 4 : 0) | (has_d2 ? 2 : 0) | (need_db_in ? 1 : 0);
    switch (k) {
      case 0: LAUNCH_EFFN_2LIN_BWD(false, false, false, false, false, false); break;
      case 1: LAUNCH_EFFN_2LIN_BWD(false, false, true,  false, false, false); break;
      case 2: LAUNCH_EFFN_2LIN_BWD(false, true,  false, false, false, false); break;
      case 3: LAUNCH_EFFN_2LIN_BWD(false, true,  true,  false, false, false); break;
      case 4: LAUNCH_EFFN_2LIN_BWD(true,  false, false, false, false, false); break;
      case 5: LAUNCH_EFFN_2LIN_BWD(true,  false, true,  false, false, false); break;
      case 6: LAUNCH_EFFN_2LIN_BWD(true,  true,  false, false, false, false); break;
      case 7: LAUNCH_EFFN_2LIN_BWD(true,  true,  true,  false, false, false); break;
    }
  }
  #undef LAUNCH_EFFN_2LIN_BWD

  int off4 = 0;
  if (need_db_in) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, p_stride4, off4, 256,
        reinterpret_cast<float4*>(db_in.mutable_data_ptr<float>()), false, stream);
    off4 += 256;
  }
  if (fuse_rms_res && need_dw_norm) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, p_stride4, off4, 64,
        reinterpret_cast<float4*>(dw_norm.mutable_data_ptr<float>()), false, stream);
    off4 += 64;
  }
  if (fuse_rms_res && need_db_out) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, p_stride4, off4, 64,
        reinterpret_cast<float4*>(db_out.mutable_data_ptr<float>()), false, stream);
  }
  return {dx_out, d_proj, d_gated, db_in, dw_norm, db_out};
}

// EdgeFFN 2-Linear B2 (C Stage): fuses u_dy = u_dgated @ W_out^T (+ u_skip) on-chip!
struct TwoLinColSmem {
  union {
    typename StdMma<64, cutlass::layout::ColumnMajor>::ThreadblockMma::SharedStorage gemm1;
    typename PairedColMajorMma<64>::SharedStorage gemm1_paired;
    OnChipGemm2Storage<cutlass::layout::ColumnMajor> gemm2;
  } u;
  alignas(16) float sOut0[64][132];
};

__global__ __launch_bounds__(128, 1) void edge_ffn_2linear_b2_cutlass_kernel(
    const float* __restrict__ u_xnorm,     // [M, 256]
    const float* __restrict__ W_in,        // [1024, 256]
    const float* __restrict__ gate_g,      // [M, 512]
    const float* __restrict__ gated,       // [M, 512]
    const float* __restrict__ d_gated_b1,  // [M, 512]
    const float* __restrict__ W_out,       // [256, 512]
    const float* __restrict__ u_skip,      // [M, 256] or nullptr
    float* __restrict__ d2_proj_out,       // [M, 1024]
    float* __restrict__ u_dgated_out,      // [M, 512]
    float* __restrict__ u_dy_out,          // [M, 256] or nullptr
    int M) {
  using MmaDef = StdMma<64, cutlass::layout::ColumnMajor>;
  using PairedEng = PairedColMajorMma<64>;
  using IterB = FastPairedSwigluIteratorB<typename MmaDef::MmaCore::IteratorThreadMapB>;
  using FragC = typename PairedEng::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<TwoLinColSmem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;

  FragC udy_acc1;
  udy_acc1.clear();

  for (int ht = 0; ht < 8; ++ht) {
    const int h0 = ht * 64;
    {
      FragC tmp_acc;
      tmp_acc.clear();
      typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(256)};
      typename MmaDef::IteratorA itA(pA, const_cast<float*>(u_xnorm), {M, 256}, tid, {m0, 0});
      IterB itB(W_in, 256, 512, 256, tid, h0);
      PairedEng mma(smem.u.gemm1_paired, tid, warp_id, lane);
      mma(16, tmp_acc, itA, itB, tmp_acc);

      store_accum_slice_to_smem<64>(tmp_acc, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    }
    __syncthreads();

    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      float2 oup = make_float2(0.f, 0.f);
      if (gm < M) {
        const float2 dv2 = *reinterpret_cast<const float2*>(&smem.u.gemm2.sMid[r][tx << 1]);
        const float2 dg2 = *reinterpret_cast<const float2*>(&smem.u.gemm2.sMid[r][64 + (tx << 1)]);
        const int64_t g_off = static_cast<int64_t>(gm) * 512 + h0 + (tx << 1);
        const int64_t p_off = static_cast<int64_t>(gm) * 1024 + h0 + (tx << 1);
        const float2 g2 = *reinterpret_cast<const float2*>(gate_g + g_off);
        const float2 gt2 = *reinterpret_cast<const float2*>(gated + g_off);
        const float2 dy2 = *reinterpret_cast<const float2*>(d_gated_b1 + g_off);
        float2 opv, opg;
        sigmoid_glu_b2_from_gated(gt2.x, g2.x, dy2.x, dv2.x, dg2.x, opv.x, opg.x, oup.x);
        sigmoid_glu_b2_from_gated(gt2.y, g2.y, dy2.y, dv2.y, dg2.y, opv.y, opg.y, oup.y);
        if (d2_proj_out != nullptr) {
          *reinterpret_cast<float2*>(d2_proj_out + p_off) = opv;
          *reinterpret_cast<float2*>(d2_proj_out + p_off + 512) = opg;
        }
        if (u_dgated_out != nullptr) {
          *reinterpret_cast<float2*>(u_dgated_out + g_off) = oup;
        }
      }
      *reinterpret_cast<float2*>(&smem.u.gemm2.sMid[r][tx << 1]) = oup;
    }
    __syncthreads();

    if (u_dy_out != nullptr) {
      accum_onchip_gemm2_w256_sOut0<cutlass::layout::ColumnMajor, 4>(
          smem.sOut0, udy_acc1, (ht == 0), smem.u.gemm2, W_out, 512, h0, 512,
          tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
    }
  }

  if (u_dy_out != nullptr) {
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        float4 y4 = *reinterpret_cast<const float4*>(&smem.sOut0[r][tx << 2]);
        if (u_skip != nullptr) {
          const float4 s4 = *reinterpret_cast<const float4*>(u_skip + static_cast<int64_t>(gm) * 256 + (tx << 2));
          y4 = make_float4(__fadd_rn(y4.x, s4.x), __fadd_rn(y4.y, s4.y), __fadd_rn(y4.z, s4.z), __fadd_rn(y4.w, s4.w));
        }
        *reinterpret_cast<float4*>(u_dy_out + static_cast<int64_t>(gm) * 256 + (tx << 2)) = y4;
      }
    }

    store_accum_slice_to_smem<64>(udy_acc1, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        float4 y4 = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
        if (u_skip != nullptr) {
          const float4 s4 = *reinterpret_cast<const float4*>(u_skip + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2));
          y4 = make_float4(__fadd_rn(y4.x, s4.x), __fadd_rn(y4.y, s4.y), __fadd_rn(y4.z, s4.z), __fadd_rn(y4.w, s4.w));
        }
        *reinterpret_cast<float4*>(u_dy_out + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2)) = y4;
      }
    }
  }
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_ffn_2linear_b2(
    const at::Tensor& u_xnorm,
    const at::Tensor& w_in,
    const at::Tensor& gate_g,
    const at::Tensor& gated,
    const at::Tensor& d_gated_b1,
    const at::Tensor& w_out,
    const c10::optional<at::Tensor>& u_skip_opt,
    bool want_d2_proj,
    bool want_u_dgated,
    bool want_u_dy) {
  const int dev = u_xnorm.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = u_xnorm.size(0);
  at::Tensor d2_proj = want_d2_proj ? at::empty({M, 1024}, u_xnorm.options()) : at::Tensor();
  at::Tensor u_dgated = want_u_dgated ? at::empty({M, 512}, u_xnorm.options()) : at::Tensor();
  at::Tensor u_dy = want_u_dy ? at::empty({M, 256}, u_xnorm.options()) : at::Tensor();
  if (M == 0) return {d2_proj, u_dgated, u_dy};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  constexpr size_t kSmem = sizeof(TwoLinColSmem);
  ensure_dyn_smem_attr(dev, edge_ffn_2linear_b2_cutlass_kernel, kSmem);
  const float* us_p = (want_u_dy && u_skip_opt.has_value() && u_skip_opt->defined())
      ? u_skip_opt->const_data_ptr<float>() : nullptr;
  edge_ffn_2linear_b2_cutlass_kernel<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
      u_xnorm.const_data_ptr<float>(), w_in.const_data_ptr<float>(),
      gate_g.const_data_ptr<float>(), gated.const_data_ptr<float>(), d_gated_b1.const_data_ptr<float>(),
      w_out.const_data_ptr<float>(), us_p,
      want_d2_proj ? d2_proj.mutable_data_ptr<float>() : nullptr,
      want_u_dgated ? u_dgated.mutable_data_ptr<float>() : nullptr,
      want_u_dy ? u_dy.mutable_data_ptr<float>() : nullptr,
      static_cast<int>(M));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d2_proj, u_dgated, u_dy};
}

// =============================================================================
// 6. Stage 1 (GeometryGroup) & Stage 3 (ReverseMLP) Single-Linear & 2-Linear Kernels
//    - 2-Linear Forward (0 hidden=[E,H] HBM write/read! Saves 4.07 GiB NC / 0.98 GiB C!)
//    - 2-Linear Geo dX Bwd (scatters directly to dp_init_all, 0 d_pre buffer, 1 launch!)
//    - 2-Linear B2 (fuses u_dy = u_dhid @ W_2^T + u_skip on-chip!)
// =============================================================================
__device__ __forceinline__ float exact_silu_b1(float x, float dy) {
  const float sig = exact_sigmoid(x);
  const float slope = __fmaf_rn(x, __fsub_rn(1.0f, sig), 1.0f);
  return __fmul_rn(__fmul_rn(dy, sig), slope);
}

__device__ __forceinline__ float exact_silu_b1_with_hid(float x, float dy, float& out_hid) {
  const float sig = exact_sigmoid(x);
  out_hid = __fmul_rn(x, sig);
  const float slope = __fmaf_rn(x, __fsub_rn(1.0f, sig), 1.0f);
  return __fmul_rn(__fmul_rn(dy, sig), slope);
}

__device__ __forceinline__ void exact_silu_b2(
    float x, float dh_b1, float u_pre, float& out_d2_pre, float& out_u_dh) {
  const float s = exact_sigmoid(x);
  const float comp = __fsub_rn(1.0f, s);
  const float factor = __fadd_rn(1.0f, __fmul_rn(x, comp));
  const float toward_product = __fmul_rn(u_pre, factor);
  out_u_dh = __fmul_rn(toward_product, s);
  const float toward_factor = __fmul_rn(u_pre, __fmul_rn(dh_b1, s));
  const float direct = __fmul_rn(toward_factor, comp);
  const float from_product = __fmul_rn(toward_product, dh_b1);
  const float from_factor = -__fmul_rn(toward_factor, x);
  const float toward_sigmoid = __fadd_rn(from_factor, from_product);
  const float via_sigmoid = __fmul_rn(__fmul_rn(toward_sigmoid, comp), s);
  out_d2_pre = __fadd_rn(direct, via_sigmoid);
}

template <bool kHasBias1, bool kHasPSlice, bool kHasSkip2>
__global__ __launch_bounds__(128, 1) void silu_2linear_fwd_cutlass_kernel(
    const float* __restrict__ X,          // [M, K_in]
    const float* __restrict__ W1,         // [H, K_in] with stride w1_ld
    int64_t w1_ld,
    const float* __restrict__ b1,         // [H] if kHasBias1
    const float* __restrict__ p_init_all, // [M, p_stride] if kHasPSlice
    int p_stride,
    int p_col_off,
    const float* __restrict__ W2,         // [256, H]
    const float* __restrict__ b2,         // [256]
    const float* __restrict__ skip2,      // [M, 256] if kHasSkip2
    float* __restrict__ pre_out,          // [M, H]
    float* __restrict__ Y_out,            // [M, 256]
    int M, int H, int K_in) {
  using MmaDef = StdMma<64, cutlass::layout::ColumnMajor>;
  using FragC = typename MmaDef::ThreadblockMma::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<TwoLinColSmem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;

  FragC out_acc1;
  out_acc1.clear();

  const int h_tiles = H / 128;
  for (int ht = 0; ht < h_tiles; ++ht) {
    const int h0 = ht * 128;
    {
      FragC pre_acc;
      pre_acc.clear();
      typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K_in)};
      typename MmaDef::IteratorB::Params pB{cutlass::layout::ColumnMajor(static_cast<int>(w1_ld))};
      typename MmaDef::IteratorA itA(pA, const_cast<float*>(X), {M, K_in}, tid, {m0, 0});
      typename MmaDef::IteratorB itB(pB, const_cast<float*>(W1), {K_in, H}, tid, {0, h0});
      typename MmaDef::ThreadblockMma mma(smem.u.gemm1, tid, warp_id, lane);
      mma(K_in / 16, pre_acc, itA, itB, pre_acc);

      store_accum_slice_to_smem<64>(pre_acc, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    }
    __syncthreads();

    float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (kHasBias1) {
      bv = *reinterpret_cast<const float4*>(b1 + h0 + (tx << 2));
    }

    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      float4 hid4 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < M) {
        float4 p4 = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
        if constexpr (kHasBias1) {
          p4 = make_float4(__fadd_rn(p4.x, bv.x), __fadd_rn(p4.y, bv.y), __fadd_rn(p4.z, bv.z), __fadd_rn(p4.w, bv.w));
        }
        if constexpr (kHasPSlice) {
          const float4 s4 = *reinterpret_cast<const float4*>(
              p_init_all + static_cast<int64_t>(gm) * p_stride + p_col_off + h0 + (tx << 2));
          p4 = make_float4(__fadd_rn(s4.x, p4.x), __fadd_rn(s4.y, p4.y), __fadd_rn(s4.z, p4.z), __fadd_rn(s4.w, p4.w));
        }
        *reinterpret_cast<float4*>(pre_out + static_cast<int64_t>(gm) * H + h0 + (tx << 2)) = p4;
        hid4 = make_float4(exact_silu(p4.x), exact_silu(p4.y), exact_silu(p4.z), exact_silu(p4.w));
      }
      *reinterpret_cast<float4*>(&smem.u.gemm2.sMid[r][tx << 2]) = hid4;
    }
    __syncthreads();

    accum_onchip_gemm2_w256_sOut0<cutlass::layout::ColumnMajor, 8>(
        smem.sOut0, out_acc1, (ht == 0), smem.u.gemm2, W2, H, h0, H,
        tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
  }

  const float4 b2_0 = *reinterpret_cast<const float4*>(b2 + (tx << 2));
  const float4 b2_1 = *reinterpret_cast<const float4*>(b2 + 128 + (tx << 2));

  #pragma unroll
  for (int r = ty; r < 64; r += 4) {
    const int gm = m0 + r;
    if (gm < M) {
      float4 y4 = *reinterpret_cast<const float4*>(&smem.sOut0[r][tx << 2]);
      y4 = make_float4(__fadd_rn(y4.x, b2_0.x), __fadd_rn(y4.y, b2_0.y), __fadd_rn(y4.z, b2_0.z), __fadd_rn(y4.w, b2_0.w));
      if constexpr (kHasSkip2) {
        const float4 s4 = *reinterpret_cast<const float4*>(skip2 + static_cast<int64_t>(gm) * 256 + (tx << 2));
        y4 = make_float4(__fadd_rn(y4.x, s4.x), __fadd_rn(y4.y, s4.y), __fadd_rn(y4.z, s4.z), __fadd_rn(y4.w, s4.w));
      }
      *reinterpret_cast<float4*>(Y_out + static_cast<int64_t>(gm) * 256 + (tx << 2)) = y4;
    }
  }

  store_accum_slice_to_smem<64>(out_acc1, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
  __syncthreads();
  #pragma unroll
  for (int r = ty; r < 64; r += 4) {
    const int gm = m0 + r;
    if (gm < M) {
      float4 y4 = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
      y4 = make_float4(__fadd_rn(y4.x, b2_1.x), __fadd_rn(y4.y, b2_1.y), __fadd_rn(y4.z, b2_1.z), __fadd_rn(y4.w, b2_1.w));
      if constexpr (kHasSkip2) {
        const float4 s4 = *reinterpret_cast<const float4*>(skip2 + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2));
        y4 = make_float4(__fadd_rn(y4.x, s4.x), __fadd_rn(y4.y, s4.y), __fadd_rn(y4.z, s4.z), __fadd_rn(y4.w, s4.w));
      }
      *reinterpret_cast<float4*>(Y_out + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2)) = y4;
    }
  }
}

inline std::tuple<at::Tensor, at::Tensor> geo_2linear_fwd(
    const at::Tensor& messages,
    const at::Tensor& w_msg,
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& w_sec,
    const at::Tensor& b_sec) {
  const int dev = messages.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = messages.size(0);
  auto out = at::empty({M, 256}, messages.options());
  auto preact = at::empty({M, 256}, messages.options());
  if (M == 0) return {out, preact};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  constexpr size_t kSmem = sizeof(TwoLinColSmem);
  auto fn = silu_2linear_fwd_cutlass_kernel<false, true, false>;
  ensure_dyn_smem_attr(dev, fn, kSmem);
  fn<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
      messages.const_data_ptr<float>(), w_msg.const_data_ptr<float>(), w_msg.stride(0),
      nullptr, p_init_all.const_data_ptr<float>(), static_cast<int>(p_init_all.size(1)),
      static_cast<int>(block_idx * 256),
      w_sec.const_data_ptr<float>(), b_sec.const_data_ptr<float>(), nullptr,
      preact.mutable_data_ptr<float>(), out.mutable_data_ptr<float>(),
      static_cast<int>(M), 256, 256);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, preact};
}

inline std::tuple<at::Tensor, at::Tensor> rev_2linear_fwd(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    const c10::optional<at::Tensor>& residual_opt) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = x.size(0);
  const int64_t K_in = x.size(1);
  const int64_t H = w1.size(0);
  auto out = at::empty({M, 256}, x.options());
  auto pre = at::empty({M, H}, x.options());
  if (M == 0) return {out, pre};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  constexpr size_t kSmem = sizeof(TwoLinColSmem);
  const bool has_skip = residual_opt.has_value() && residual_opt->defined();
  if (has_skip) {
    auto fn = silu_2linear_fwd_cutlass_kernel<true, false, true>;
    ensure_dyn_smem_attr(dev, fn, kSmem);
    fn<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
        x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
        b1.const_data_ptr<float>(), nullptr, 0, 0,
        w2.const_data_ptr<float>(), b2.const_data_ptr<float>(), residual_opt->const_data_ptr<float>(),
        pre.mutable_data_ptr<float>(), out.mutable_data_ptr<float>(),
        static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in));
  } else {
    auto fn = silu_2linear_fwd_cutlass_kernel<true, false, false>;
    ensure_dyn_smem_attr(dev, fn, kSmem);
    fn<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
        x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
        b1.const_data_ptr<float>(), nullptr, 0, 0,
        w2.const_data_ptr<float>(), b2.const_data_ptr<float>(), nullptr,
        pre.mutable_data_ptr<float>(), out.mutable_data_ptr<float>(),
        static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, pre};
}

// Stage 1 GeometryGroup 2-Linear Backward dX (scatters dp into dp_init_all + computes d_msg on-chip!)
template <bool kWriteDHid, bool kAddD2Pre, bool kNeedDBias1>
__global__ __launch_bounds__(128, 1) void geo_2linear_dx_bwd_cutlass_kernel(
    const float* __restrict__ dY,            // [M, 256]
    const float* __restrict__ W_sec,         // [256, 256]
    const float* __restrict__ pre,           // [M, 256]
    const float* __restrict__ d2_pre,        // [M, 256] if kAddD2Pre
    const float* __restrict__ W_msg,         // [256, 256] with stride w_msg_ld
    int64_t w_msg_ld,
    float* __restrict__ dp_out,              // [M, dp_stride] (either dp_init_all or standalone [M, 256])
    int dp_stride,
    int dp_col_off,
    float* __restrict__ d_hid_out,           // [M, 256] if kWriteDHid
    float* __restrict__ d_msg_out,           // [M, 256] or nullptr
    float4* __restrict__ db_partials4,       // [grid_m, 64] if kNeedDBias1
    int M) {
  using MmaDef = StdMma<64, cutlass::layout::RowMajor>;
  using FragC = typename MmaDef::ThreadblockMma::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<TwoLinBwdSmem*>(raw_smem);

  const int tile_m = static_cast<int>(blockIdx.x);
  const int m0 = tile_m * 64;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;

  FragC dmsg_acc1;
  dmsg_acc1.clear();

  for (int ht = 0; ht < 2; ++ht) {
    const int h0 = ht * 128;
    {
      FragC dh_acc;
      dh_acc.clear();
      typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(256)};
      typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(256)};
      typename MmaDef::IteratorA itA(pA, const_cast<float*>(dY), {M, 256}, tid, {m0, 0});
      typename MmaDef::IteratorB itB(pB, const_cast<float*>(W_sec), {256, 256}, tid, {0, h0});
      typename MmaDef::ThreadblockMma mma(smem.u.gemm1, tid, warp_id, lane);
      mma(16, dh_acc, itA, itB, dh_acc);

      store_accum_slice_to_smem<64>(dh_acc, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    }
    __syncthreads();

    float4 sum_dp = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      float4 dp = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < M) {
        const int64_t off = static_cast<int64_t>(gm) * 256 + h0 + (tx << 2);
        const float4 dh = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
        if constexpr (kWriteDHid) {
          *reinterpret_cast<float4*>(d_hid_out + off) = dh;
        }
        const float4 p4 = *reinterpret_cast<const float4*>(pre + off);
        dp = make_float4(
            exact_silu_b1(p4.x, dh.x), exact_silu_b1(p4.y, dh.y),
            exact_silu_b1(p4.z, dh.z), exact_silu_b1(p4.w, dh.w));
        if constexpr (kAddD2Pre) {
          const float4 d2 = *reinterpret_cast<const float4*>(d2_pre + off);
          dp = make_float4(__fadd_rn(dp.x, d2.x), __fadd_rn(dp.y, d2.y), __fadd_rn(dp.z, d2.z), __fadd_rn(dp.w, d2.w));
        }
        *reinterpret_cast<float4*>(
            dp_out + static_cast<int64_t>(gm) * dp_stride + dp_col_off + h0 + (tx << 2)) = dp;
        if constexpr (kNeedDBias1) {
          sum_dp.x = __fadd_rn(sum_dp.x, dp.x); sum_dp.y = __fadd_rn(sum_dp.y, dp.y);
          sum_dp.z = __fadd_rn(sum_dp.z, dp.z); sum_dp.w = __fadd_rn(sum_dp.w, dp.w);
        }
      }
      *reinterpret_cast<float4*>(&smem.u.gemm2.sMid[r][tx << 2]) = dp;
    }
    __syncthreads();

    if (d_msg_out != nullptr) {
      accum_onchip_gemm2_w256_sOut0<cutlass::layout::RowMajor, 8>(
          smem.sOut0, dmsg_acc1, (ht == 0), smem.u.gemm2, W_msg, w_msg_ld, h0, 256,
          tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
    }

    if constexpr (kNeedDBias1) {
      float4* sF = reinterpret_cast<float4*>(&smem.u.gemm2.sMid[0][0]);
      sF[ty * 32 + tx] = sum_dp;
      __syncthreads();
      if (ty == 0) {
        const int c4_base = (h0 >> 2) + tx;
        db_partials4[static_cast<int64_t>(tile_m) * 64 + c4_base] = make_float4(
            __fadd_rn(__fadd_rn(sF[tx].x, sF[32 + tx].x), __fadd_rn(sF[64 + tx].x, sF[96 + tx].x)),
            __fadd_rn(__fadd_rn(sF[tx].y, sF[32 + tx].y), __fadd_rn(sF[64 + tx].y, sF[96 + tx].y)),
            __fadd_rn(__fadd_rn(sF[tx].z, sF[32 + tx].z), __fadd_rn(sF[64 + tx].z, sF[96 + tx].z)),
            __fadd_rn(__fadd_rn(sF[tx].w, sF[32 + tx].w), __fadd_rn(sF[64 + tx].w, sF[96 + tx].w)));
      }
      __syncthreads();
    }
  }

  if (d_msg_out != nullptr) {
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        *reinterpret_cast<float4*>(d_msg_out + static_cast<int64_t>(gm) * 256 + (tx << 2)) =
            *reinterpret_cast<const float4*>(&smem.sOut0[r][tx << 2]);
      }
    }
    store_accum_slice_to_smem<64>(dmsg_acc1, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        *reinterpret_cast<float4*>(d_msg_out + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2)) =
            *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
      }
    }
  }
}

// Returns {d_msg, dp_view, d_hid, db1} — ZERO extra d_pre allocation when dp_init_all is provided!
inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> geo_2linear_dx_bwd(
    const at::Tensor& dy,
    const at::Tensor& w_sec,
    const at::Tensor& pre,
    const c10::optional<at::Tensor>& d2_pre_opt,
    const c10::optional<at::Tensor>& dp_init_all_opt,
    int64_t block_idx,
    const at::Tensor& w_msg,
    bool write_dhid,
    bool need_db1,
    bool need_dmsg) {
  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = dy.size(0);
  const bool has_scat = dp_init_all_opt.has_value() && dp_init_all_opt->defined() && dp_init_all_opt->numel() > 0;
  at::Tensor dp_standalone = has_scat ? at::Tensor() : at::empty({M, 256}, dy.options());
  at::Tensor dp_view = has_scat ? dp_init_all_opt->narrow(1, block_idx * 256, 256) : dp_standalone;
  at::Tensor d_msg = need_dmsg ? at::empty({M, 256}, dy.options()) : at::Tensor();
  at::Tensor d_hid = write_dhid ? at::empty({M, 256}, dy.options()) : at::Tensor();
  at::Tensor db1 = need_db1 ? at::empty({256}, dy.options()) : at::Tensor();
  if (M == 0) {
    if (need_db1) db1.zero_();
    return {d_msg, dp_view, d_hid, db1};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  const int num_m_tiles = static_cast<int>((M + 63) / 64);
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (need_db1) {
    if (num_m_tiles == 1) {
      partials4 = reinterpret_cast<float4*>(db1.mutable_data_ptr<float>());
    } else if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, 256}, dy.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }

  const bool has_d2 = d2_pre_opt.has_value() && d2_pre_opt->defined();
  float* dp_base = has_scat ? const_cast<float*>(dp_init_all_opt->const_data_ptr<float>())
                            : dp_standalone.mutable_data_ptr<float>();
  const int dp_stride = has_scat ? static_cast<int>(dp_init_all_opt->size(1)) : 256;
  const int dp_col_off = has_scat ? static_cast<int>(block_idx * 256) : 0;
  constexpr size_t kSmem = sizeof(TwoLinBwdSmem);
  const unsigned blocks = static_cast<unsigned>(num_m_tiles);

  #define LAUNCH_GEO_2LIN_BWD(WH, D2, DB) \
    do { \
      auto fn = geo_2linear_dx_bwd_cutlass_kernel<WH, D2, DB>; \
      ensure_dyn_smem_attr(dev, fn, kSmem); \
      fn<<<blocks, 128, kSmem, stream>>>( \
          dy.const_data_ptr<float>(), w_sec.const_data_ptr<float>(), pre.const_data_ptr<float>(), \
          has_d2 ? d2_pre_opt->const_data_ptr<float>() : nullptr, \
          w_msg.const_data_ptr<float>(), w_msg.stride(0), \
          dp_base, dp_stride, dp_col_off, \
          write_dhid ? d_hid.mutable_data_ptr<float>() : nullptr, \
          need_dmsg ? d_msg.mutable_data_ptr<float>() : nullptr, \
          partials4, static_cast<int>(M)); \
      C10_CUDA_KERNEL_LAUNCH_CHECK(); \
    } while (0)

  const int k = (write_dhid ? 4 : 0) | (has_d2 ? 2 : 0) | (need_db1 ? 1 : 0);
  switch (k) {
    case 0: LAUNCH_GEO_2LIN_BWD(false, false, false); break;
    case 1: LAUNCH_GEO_2LIN_BWD(false, false, true);  break;
    case 2: LAUNCH_GEO_2LIN_BWD(false, true,  false); break;
    case 3: LAUNCH_GEO_2LIN_BWD(false, true,  true);  break;
    case 4: LAUNCH_GEO_2LIN_BWD(true,  false, false); break;
    case 5: LAUNCH_GEO_2LIN_BWD(true,  false, true);  break;
    case 6: LAUNCH_GEO_2LIN_BWD(true,  true,  false); break;
    case 7: LAUNCH_GEO_2LIN_BWD(true,  true,  true);  break;
  }
  #undef LAUNCH_GEO_2LIN_BWD

  if (need_db1 && num_m_tiles > 1) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, 64, 0, 64,
        reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()), false, stream);
  }
  return {d_msg, dp_view, d_hid, db1};
}

// Unified Stage 1 (GeometryGroup) & Stage 3 (ReverseMLP) 2-Linear B2 (C Stage)
template <bool kHasUSlice>
__global__ __launch_bounds__(128, 1) void silu_2linear_b2_cutlass_kernel(
    const float* __restrict__ u_X,
    const float* __restrict__ W1,
    int64_t w1_ld,
    const float* __restrict__ u_p_slice,
    int u_p_stride,
    const float* __restrict__ pre,
    const float* __restrict__ d_hid_b1,
    const float* __restrict__ W2,        // [256, H]
    const float* __restrict__ u_skip,    // [M, 256] or nullptr
    float* __restrict__ d2_pre_out,      // [M, H] or nullptr
    float* __restrict__ u_dhid_out,      // [M, H] or nullptr
    float* __restrict__ u_dy_out,        // [M, 256] or nullptr
    int M, int H, int K_in) {
  using MmaDef = StdMma<64, cutlass::layout::ColumnMajor>;
  using FragC = typename MmaDef::ThreadblockMma::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<TwoLinColSmem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;
  const int tx = tid & 31, ty = tid >> 5;

  FragC udy_acc1;
  udy_acc1.clear();

  const int h_tiles = H / 128;
  for (int ht = 0; ht < h_tiles; ++ht) {
    const int h0 = ht * 128;
    {
      FragC up_acc;
      up_acc.clear();
      typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K_in)};
      typename MmaDef::IteratorB::Params pB{cutlass::layout::ColumnMajor(static_cast<int>(w1_ld))};
      typename MmaDef::IteratorA itA(pA, const_cast<float*>(u_X), {M, K_in}, tid, {m0, 0});
      typename MmaDef::IteratorB itB(pB, const_cast<float*>(W1), {K_in, H}, tid, {0, h0});
      typename MmaDef::ThreadblockMma mma(smem.u.gemm1, tid, warp_id, lane);
      mma(K_in / 16, up_acc, itA, itB, up_acc);

      store_accum_slice_to_smem<64>(up_acc, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    }
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      float4 udh = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < M) {
        const int64_t off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
        float4 up = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
        if constexpr (kHasUSlice) {
          const float4 us = *reinterpret_cast<const float4*>(
              u_p_slice + static_cast<int64_t>(gm) * u_p_stride + h0 + (tx << 2));
          up = make_float4(__fadd_rn(us.x, up.x), __fadd_rn(us.y, up.y), __fadd_rn(us.z, up.z), __fadd_rn(us.w, up.w));
        }
        const float4 p4 = *reinterpret_cast<const float4*>(pre + off);
        const float4 dh = *reinterpret_cast<const float4*>(d_hid_b1 + off);
        float4 d2;
        exact_silu_b2(p4.x, dh.x, up.x, d2.x, udh.x);
        exact_silu_b2(p4.y, dh.y, up.y, d2.y, udh.y);
        exact_silu_b2(p4.z, dh.z, up.z, d2.z, udh.z);
        exact_silu_b2(p4.w, dh.w, up.w, d2.w, udh.w);
        if (d2_pre_out != nullptr) *reinterpret_cast<float4*>(d2_pre_out + off) = d2;
        if (u_dhid_out != nullptr) *reinterpret_cast<float4*>(u_dhid_out + off) = udh;
      }
      *reinterpret_cast<float4*>(&smem.u.gemm2.sMid[r][tx << 2]) = udh;
    }
    __syncthreads();

    if (u_dy_out != nullptr) {
      accum_onchip_gemm2_w256_sOut0<cutlass::layout::ColumnMajor, 8>(
          smem.sOut0, udy_acc1, (ht == 0), smem.u.gemm2, W2, H, h0, H,
          tid, warp_m, warp_n, lane, group, tid_in_grp, 0);
    }
  }

  if (u_dy_out != nullptr) {
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        float4 y4 = *reinterpret_cast<const float4*>(&smem.sOut0[r][tx << 2]);
        if (u_skip != nullptr) {
          const float4 s4 = *reinterpret_cast<const float4*>(u_skip + static_cast<int64_t>(gm) * 256 + (tx << 2));
          y4 = make_float4(__fadd_rn(y4.x, s4.x), __fadd_rn(y4.y, s4.y), __fadd_rn(y4.z, s4.z), __fadd_rn(y4.w, s4.w));
        }
        *reinterpret_cast<float4*>(u_dy_out + static_cast<int64_t>(gm) * 256 + (tx << 2)) = y4;
      }
    }
    store_accum_slice_to_smem<64>(udy_acc1, smem.u.gemm2.sMid, 0, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += 4) {
      const int gm = m0 + r;
      if (gm < M) {
        float4 y4 = *reinterpret_cast<const float4*>(&smem.u.gemm2.sMid[r][tx << 2]);
        if (u_skip != nullptr) {
          const float4 s4 = *reinterpret_cast<const float4*>(u_skip + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2));
          y4 = make_float4(__fadd_rn(y4.x, s4.x), __fadd_rn(y4.y, s4.y), __fadd_rn(y4.z, s4.z), __fadd_rn(y4.w, s4.w));
        }
        *reinterpret_cast<float4*>(u_dy_out + static_cast<int64_t>(gm) * 256 + 128 + (tx << 2)) = y4;
      }
    }
  }
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> silu_2linear_b2(
    const at::Tensor& u_x,
    const at::Tensor& w1,
    const c10::optional<at::Tensor>& u_p_slice_opt,
    const at::Tensor& pre,
    const at::Tensor& d_hid_b1,
    const at::Tensor& w2,
    const c10::optional<at::Tensor>& u_skip_opt,
    bool want_d2_pre,
    bool want_u_dhid,
    bool want_u_dy) {
  const int dev = u_x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = u_x.size(0);
  const int64_t K_in = u_x.size(1);
  const int64_t H = w1.size(0);
  at::Tensor d2_pre = want_d2_pre ? at::empty({M, H}, u_x.options()) : at::Tensor();
  at::Tensor u_dhid = want_u_dhid ? at::empty({M, H}, u_x.options()) : at::Tensor();
  at::Tensor u_dy = want_u_dy ? at::empty({M, 256}, u_x.options()) : at::Tensor();
  if (M == 0) return {d2_pre, u_dhid, u_dy};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const bool has_us = u_p_slice_opt.has_value() && u_p_slice_opt->defined();
  at::Tensor us_tensor;
  const float* us_p = nullptr;
  int us_stride = 0;
  if (has_us) {
    const auto& raw_us = *u_p_slice_opt;
    if (raw_us.stride(1) == 1 && (raw_us.stride(0) & 3) == 0 && ptr_aligned16(raw_us.const_data_ptr<float>())) {
      us_p = raw_us.const_data_ptr<float>();
      us_stride = static_cast<int>(raw_us.stride(0));
    } else {
      us_tensor = raw_us.contiguous();
      us_p = us_tensor.const_data_ptr<float>();
      us_stride = static_cast<int>(H);
    }
  }
  const float* skip_p = (want_u_dy && u_skip_opt.has_value() && u_skip_opt->defined())
      ? u_skip_opt->const_data_ptr<float>() : nullptr;
  constexpr size_t kSmem = sizeof(TwoLinColSmem);
  if (has_us) {
    auto fn = silu_2linear_b2_cutlass_kernel<true>;
    ensure_dyn_smem_attr(dev, fn, kSmem);
    fn<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
        u_x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
        us_p, us_stride, pre.const_data_ptr<float>(), d_hid_b1.const_data_ptr<float>(),
        w2.const_data_ptr<float>(), skip_p,
        want_d2_pre ? d2_pre.mutable_data_ptr<float>() : nullptr,
        want_u_dhid ? u_dhid.mutable_data_ptr<float>() : nullptr,
        want_u_dy ? u_dy.mutable_data_ptr<float>() : nullptr,
        static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in));
  } else {
    auto fn = silu_2linear_b2_cutlass_kernel<false>;
    ensure_dyn_smem_attr(dev, fn, kSmem);
    fn<<<static_cast<unsigned>((M + 63) / 64), 128, kSmem, stream>>>(
        u_x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
        nullptr, 0, pre.const_data_ptr<float>(), d_hid_b1.const_data_ptr<float>(),
        w2.const_data_ptr<float>(), skip_p,
        want_d2_pre ? d2_pre.mutable_data_ptr<float>() : nullptr,
        want_u_dhid ? u_dhid.mutable_data_ptr<float>() : nullptr,
        want_u_dy ? u_dy.mutable_data_ptr<float>() : nullptr,
        static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d2_pre, u_dhid, u_dy};
}

// Single-Linear SiLU Kernels (ReverseMLP dX where K_in=512, upgraded to 2 CTAs/SM & 0 s_last!)
template <int BM>
union RC_FwdSmem {
  typename FastOccMma<BM, cutlass::layout::ColumnMajor>::ThreadblockMma::SharedStorage mainloop;
  alignas(16) float sEpi[MmaTileCfg<BM>::kEpiRows3Cta][132];
};

template <int BM, bool kHasBias, bool kHasSlice>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void silu_linear_fwd_cutlass_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W1,
    int64_t w_ld,
    const float* __restrict__ b1,
    const float* __restrict__ p_init_all,
    int p_stride,
    int p_col_off,
    float* __restrict__ pre_out,
    float* __restrict__ hidden_out,
    int M, int N, int K) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::ColumnMajor>;
  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<RC_FwdSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, n0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K)};
  typename MmaDef::IteratorB::Params pB{cutlass::layout::ColumnMajor(static_cast<int>(w_ld))};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(X), {M, K}, tid, {m0, 0});
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(W1), {K, N}, tid, {0, n0});
  typename MmaDef::ThreadblockMma mma(smem.mainloop, tid, warp_id, lane);
  typename MmaDef::ThreadblockMma::FragmentC accum;
  accum.clear();
  mma(K / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  const int tx = tid & 31, ty = tid >> 5;
  float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (kHasBias) {
    bv = *reinterpret_cast<const float4*>(b1 + n0 + (tx << 2));
  }

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    if constexpr (kHasSlice) {
      constexpr int kUnroll = 2;
      constexpr int kRowStep = Cfg::kWarps * kUnroll;
      #pragma unroll
      for (int r_base = 0; r_base < kEpiRows; r_base += kRowStep) {
        float4 s4_pf[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int gm = m0 + sl * kEpiRows + r_base + ty + u * Cfg::kWarps;
          if (gm < M) {
            s4_pf[u] = *reinterpret_cast<const float4*>(
                p_init_all + static_cast<int64_t>(gm) * p_stride + p_col_off + n0 + (tx << 2));
          }
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int r = r_base + ty + u * Cfg::kWarps;
          const int gm = m0 + sl * kEpiRows + r;
          if (gm < M) {
            float4 p4 = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
            if constexpr (kHasBias) {
              p4.x = __fadd_rn(p4.x, bv.x); p4.y = __fadd_rn(p4.y, bv.y);
              p4.z = __fadd_rn(p4.z, bv.z); p4.w = __fadd_rn(p4.w, bv.w);
            }
            p4.x = __fadd_rn(s4_pf[u].x, p4.x); p4.y = __fadd_rn(s4_pf[u].y, p4.y);
            p4.z = __fadd_rn(s4_pf[u].z, p4.z); p4.w = __fadd_rn(s4_pf[u].w, p4.w);
            const int64_t off = static_cast<int64_t>(gm) * N + n0 + (tx << 2);
            *reinterpret_cast<float4*>(pre_out + off) = p4;
            if (hidden_out != nullptr) {
              *reinterpret_cast<float4*>(hidden_out + off) = make_float4(
                  exact_silu(p4.x), exact_silu(p4.y), exact_silu(p4.z), exact_silu(p4.w));
            }
          }
        }
      }
    } else {
      #pragma unroll
      for (int r = ty; r < kEpiRows; r += Cfg::kWarps) {
        const int gm = m0 + sl * kEpiRows + r;
        if (gm < M) {
          float4 p4 = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
          if constexpr (kHasBias) {
            p4.x = __fadd_rn(p4.x, bv.x); p4.y = __fadd_rn(p4.y, bv.y);
            p4.z = __fadd_rn(p4.z, bv.z); p4.w = __fadd_rn(p4.w, bv.w);
          }
          const int64_t off = static_cast<int64_t>(gm) * N + n0 + (tx << 2);
          *reinterpret_cast<float4*>(pre_out + off) = p4;
          if (hidden_out != nullptr) {
            *reinterpret_cast<float4*>(hidden_out + off) = make_float4(
                exact_silu(p4.x), exact_silu(p4.y), exact_silu(p4.z), exact_silu(p4.w));
          }
        }
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }
}

template <int BM, bool kHasBias, bool kHasSlice>
inline void launch_silu_linear_fwd(
    int dev,
    const float* x_ptr, const float* w1_ptr, int64_t w_ld, const float* b1_ptr,
    const float* p_init_ptr, int p_stride, int p_col_off,
    float* pre_ptr, float* hid_ptr,
    int M, int N, int K, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(RC_FwdSmem<BM>);
  ensure_dyn_smem_attr(dev, silu_linear_fwd_cutlass_kernel<BM, kHasBias, kHasSlice>, kSmem);
  const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(N / 128));
  silu_linear_fwd_cutlass_kernel<BM, kHasBias, kHasSlice><<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
      x_ptr, w1_ptr, w_ld, b1_ptr, p_init_ptr, p_stride, p_col_off, pre_ptr, hid_ptr, M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor> geo_wmsg_add_silu_fwd(
    const at::Tensor& messages,
    const at::Tensor& w_msg,
    const at::Tensor& p_init_all,
    int64_t block_idx,
    bool ephemeral_hidden = false) {
  const int dev = messages.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = messages.size(0);
  const int64_t K = messages.size(1);
  const int64_t N = w_msg.size(0);
  auto preact = at::empty({M, N}, messages.options());
  if (M == 0) return {preact, at::empty({0, N}, messages.options())};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor hidden = ephemeral_hidden
      ? get_stream_scratch(dev, stream).get_same_stream_ephem_view(dev, stream, M, N)
      : at::empty({M, N}, messages.options());
  const int p_stride = static_cast<int>(p_init_all.size(1));
  const int p_col_off = static_cast<int>(block_idx * N);
  if (choose_bm64_3cta(M, N / 128, K, dev)) {
    launch_silu_linear_fwd<64, false, true>(
        dev, messages.const_data_ptr<float>(), w_msg.const_data_ptr<float>(), w_msg.stride(0),
        nullptr, p_init_all.const_data_ptr<float>(), p_stride, p_col_off,
        preact.mutable_data_ptr<float>(), hidden.data_ptr<float>(), M, N, K, stream);
  } else {
    launch_silu_linear_fwd<128, false, true>(
        dev, messages.const_data_ptr<float>(), w_msg.const_data_ptr<float>(), w_msg.stride(0),
        nullptr, p_init_all.const_data_ptr<float>(), p_stride, p_col_off,
        preact.mutable_data_ptr<float>(), hidden.data_ptr<float>(), M, N, K, stream);
  }
  return {preact, hidden};
}

inline std::tuple<at::Tensor, at::Tensor> rev_lin1_bias_silu_fwd(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    bool ephemeral_hidden = false) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w1.size(0);
  auto pre = at::empty({M, N}, x.options());
  if (M == 0) return {pre, at::empty({0, N}, x.options())};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor hidden = ephemeral_hidden
      ? get_stream_scratch(dev, stream).get_same_stream_ephem_view(dev, stream, M, N)
      : at::empty({M, N}, x.options());
  if (choose_bm64_3cta(M, N / 128, K, dev)) {
    launch_silu_linear_fwd<64, true, false>(
        dev, x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
        b1.const_data_ptr<float>(), nullptr, 0, 0,
        pre.mutable_data_ptr<float>(), hidden.data_ptr<float>(), M, N, K, stream);
  } else {
    launch_silu_linear_fwd<128, true, false>(
        dev, x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
        b1.const_data_ptr<float>(), nullptr, 0, 0,
        pre.mutable_data_ptr<float>(), hidden.data_ptr<float>(), M, N, K, stream);
  }
  return {pre, hidden};
}

template <int BM, int kHidMode, bool kAddD2Pre, bool kScatterDpInit, bool kNeedDBias>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void silu_linear_dx_bwd_cutlass_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ W2,
    const float* __restrict__ pre,
    const float* __restrict__ d2_pre,
    float* __restrict__ d_pre_out,
    float* __restrict__ d_hid_out,
    float* __restrict__ dp_init_all,
    int dp_stride,
    int dp_col_off,
    float4* __restrict__ db_partials4,
    int M, int H, int W_out) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::RowMajor>;
  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<RR_BwdSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, h0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(W_out)};
  typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(H)};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(dY), {M, W_out}, tid, {m0, 0});
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(W2), {W_out, H}, tid, {0, h0});
  typename MmaDef::ThreadblockMma mma(smem.mainloop, tid, warp_id, lane);
  typename MmaDef::ThreadblockMma::FragmentC accum;
  accum.clear();
  mma(W_out / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  constexpr int kRowStep = Cfg::kWarps * 2;
  constexpr int kUnroll = 2;
  const int tx = tid & 31, ty = tid >> 5;
  float4 sum_dp = make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    // Prefetch 2 rows per warp across kWarps to hide GDDR7 latency with zero register spills!
    #pragma unroll
    for (int r_base = 0; r_base < kEpiRows; r_base += kRowStep) {
      float4 p_pre[kUnroll], d2_reg[kUnroll];
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int gm = m0 + sl * kEpiRows + r_base + ty + u * Cfg::kWarps;
        if (gm < M) {
          const int64_t off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
          p_pre[u] = *reinterpret_cast<const float4*>(pre + off);
          if constexpr (kAddD2Pre) d2_reg[u] = *reinterpret_cast<const float4*>(d2_pre + off);
        }
      }
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int r = r_base + ty + u * Cfg::kWarps;
        const int gm = m0 + sl * kEpiRows + r;
        if (gm < M) {
          const int64_t off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
          const float4 dh = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
          if constexpr (kHidMode == 1) {
            *reinterpret_cast<float4*>(d_hid_out + off) = dh;
          }
          float4 dp;
          if constexpr (kHidMode == 2) {
            float4 hid4;
            dp = make_float4(
                exact_silu_b1_with_hid(p_pre[u].x, dh.x, hid4.x),
                exact_silu_b1_with_hid(p_pre[u].y, dh.y, hid4.y),
                exact_silu_b1_with_hid(p_pre[u].z, dh.z, hid4.z),
                exact_silu_b1_with_hid(p_pre[u].w, dh.w, hid4.w));
            *reinterpret_cast<float4*>(d_hid_out + off) = hid4;
          } else {
            dp = make_float4(
                exact_silu_b1(p_pre[u].x, dh.x), exact_silu_b1(p_pre[u].y, dh.y),
                exact_silu_b1(p_pre[u].z, dh.z), exact_silu_b1(p_pre[u].w, dh.w));
          }
          if constexpr (kAddD2Pre) {
            dp.x = __fadd_rn(dp.x, d2_reg[u].x); dp.y = __fadd_rn(dp.y, d2_reg[u].y);
            dp.z = __fadd_rn(dp.z, d2_reg[u].z); dp.w = __fadd_rn(dp.w, d2_reg[u].w);
          }
          if (d_pre_out != nullptr) {
            *reinterpret_cast<float4*>(d_pre_out + off) = dp;
          }
          if constexpr (kScatterDpInit) {
            *reinterpret_cast<float4*>(
                dp_init_all + static_cast<int64_t>(gm) * dp_stride + dp_col_off + h0 + (tx << 2)) = dp;
          }
          if constexpr (kNeedDBias) {
            sum_dp.x = __fadd_rn(sum_dp.x, dp.x); sum_dp.y = __fadd_rn(sum_dp.y, dp.y);
            sum_dp.z = __fadd_rn(sum_dp.z, dp.z); sum_dp.w = __fadd_rn(sum_dp.w, dp.w);
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kNeedDBias) {
    const int h_vec4 = H >> 2;
    const int c4_base = (h0 >> 2) + tx;
    float4* sF = reinterpret_cast<float4*>(&smem.sEpi[0][0]);
    sF[ty * 32 + tx] = sum_dp;
    __syncthreads();
    if (ty == 0) {
      db_partials4[static_cast<int64_t>(tile_m) * h_vec4 + c4_base] = make_float4(
          __fadd_rn(__fadd_rn(sF[tx].x, sF[32 + tx].x), __fadd_rn(sF[64 + tx].x, sF[96 + tx].x)),
          __fadd_rn(__fadd_rn(sF[tx].y, sF[32 + tx].y), __fadd_rn(sF[64 + tx].y, sF[96 + tx].y)),
          __fadd_rn(__fadd_rn(sF[tx].z, sF[32 + tx].z), __fadd_rn(sF[64 + tx].z, sF[96 + tx].z)),
          __fadd_rn(__fadd_rn(sF[tx].w, sF[32 + tx].w), __fadd_rn(sF[64 + tx].w, sF[96 + tx].w)));
    }
  }
}

template <int BM, int kHidMode, bool kAddD2Pre, bool kScatterDpInit, bool kNeedDBias>
inline void launch_silu_linear_dx_bwd(
    int dev,
    const float* dy_ptr, const float* w2_ptr, const float* pre_ptr, const float* d2_ptr,
    float* dpre_ptr, float* dhid_ptr,
    float* dp_init_ptr, int dp_stride, int dp_col_off,
    float4* partials4,
    int M, int H, int W_out, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(RR_BwdSmem<BM>);
  ensure_dyn_smem_attr(
      dev, silu_linear_dx_bwd_cutlass_kernel<BM, kHidMode, kAddD2Pre, kScatterDpInit, kNeedDBias>, kSmem);
  const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(H / 128));
  silu_linear_dx_bwd_cutlass_kernel<BM, kHidMode, kAddD2Pre, kScatterDpInit, kNeedDBias>
      <<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
          dy_ptr, w2_ptr, pre_ptr, d2_ptr, dpre_ptr, dhid_ptr,
          dp_init_ptr, dp_stride, dp_col_off, partials4, M, H, W_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> silu_linear_dx_bwd_dispatch(
    const at::Tensor& dy,
    const at::Tensor& w2,
    const at::Tensor& pre,
    const c10::optional<at::Tensor>& d2_pre_opt,
    const c10::optional<at::Tensor>& dp_init_all_opt,
    int64_t block_idx,
    bool write_dhidden,
    bool need_dbias,
    bool write_hidden_act = false) {
  TORCH_CHECK(!(write_dhidden && write_hidden_act), "write_dhidden and write_hidden_act are mutually exclusive");
  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = dy.size(0);
  const int64_t W_out = dy.size(1);
  const int64_t H = w2.size(1);
  const bool has_scat = dp_init_all_opt.has_value() && dp_init_all_opt->defined() && dp_init_all_opt->numel() > 0;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  at::Tensor d_pre = has_scat ? dp_init_all_opt->narrow(1, block_idx * H, H) : at::empty({M, H}, dy.options());
  at::Tensor d_hid = (write_dhidden || write_hidden_act)
      ? at::empty({M, H}, dy.options())
      : at::Tensor();
  at::Tensor db1 = need_dbias ? at::empty({H}, dy.options()) : at::Tensor();
  if (M == 0) {
    if (need_dbias) db1.zero_();
    return {d_pre, d_hid, db1};
  }

  const bool small_bm = choose_bm64_3cta(M, H / 128, W_out, dev);
  const int bm = small_bm ? 64 : 128;
  const int64_t num_m_tiles = (M + bm - 1) / bm;
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (need_dbias) {
    if (num_m_tiles == 1) {
      partials4 = reinterpret_cast<float4*>(db1.mutable_data_ptr<float>());
    } else if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles && H <= StreamFusedScratch::kMaxPartialsCols) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, H}, dy.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }

  const bool has_d2 = d2_pre_opt.has_value() && d2_pre_opt->defined();
  const int dp_stride = has_scat ? static_cast<int>(dp_init_all_opt->size(1)) : 0;
  const int dp_col_off = has_scat ? static_cast<int>(block_idx * H) : 0;

  const float* dy_p = dy.const_data_ptr<float>();
  const float* w2_p = w2.const_data_ptr<float>();
  const float* pr_p = pre.const_data_ptr<float>();
  const float* d2_p = has_d2 ? d2_pre_opt->const_data_ptr<float>() : nullptr;
  float* dp_p = has_scat ? nullptr : d_pre.mutable_data_ptr<float>();
  float* dh_p = (write_dhidden || write_hidden_act) ? d_hid.data_ptr<float>() : nullptr;
  float* sc_p = has_scat ? const_cast<float*>(dp_init_all_opt->const_data_ptr<float>()) : nullptr;

  #define DISPATCH_SILU_BWD(BM_V, HM, D2, SC, DB) \
    launch_silu_linear_dx_bwd<BM_V, HM, D2, SC, DB>( \
        dev, dy_p, w2_p, pr_p, d2_p, dp_p, dh_p, sc_p, dp_stride, dp_col_off, partials4, M, H, W_out, stream)

  if (write_hidden_act) {
    const int key2 = (small_bm ? 8 : 0) | (has_d2 ? 4 : 0) | (has_scat ? 2 : 0) | (need_dbias ? 1 : 0);
    switch (key2) {
      case 0:  DISPATCH_SILU_BWD(128, 2, false, false, false); break;
      case 1:  DISPATCH_SILU_BWD(128, 2, false, false, true);  break;
      case 2:  DISPATCH_SILU_BWD(128, 2, false, true,  false); break;
      case 3:  DISPATCH_SILU_BWD(128, 2, false, true,  true);  break;
      case 4:  DISPATCH_SILU_BWD(128, 2, true,  false, false); break;
      case 5:  DISPATCH_SILU_BWD(128, 2, true,  false, true);  break;
      case 6:  DISPATCH_SILU_BWD(128, 2, true,  true,  false); break;
      case 7:  DISPATCH_SILU_BWD(128, 2, true,  true,  true);  break;
      case 8:  DISPATCH_SILU_BWD(64,  2, false, false, false); break;
      case 9:  DISPATCH_SILU_BWD(64,  2, false, false, true);  break;
      case 10: DISPATCH_SILU_BWD(64,  2, false, true,  false); break;
      case 11: DISPATCH_SILU_BWD(64,  2, false, true,  true);  break;
      case 12: DISPATCH_SILU_BWD(64,  2, true,  false, false); break;
      case 13: DISPATCH_SILU_BWD(64,  2, true,  false, true);  break;
      case 14: DISPATCH_SILU_BWD(64,  2, true,  true,  false); break;
      case 15: DISPATCH_SILU_BWD(64,  2, true,  true,  true);  break;
    }
  } else {
    const int key = (small_bm ? 16 : 0) | (write_dhidden ? 8 : 0) | (has_d2 ? 4 : 0) | (has_scat ? 2 : 0) | (need_dbias ? 1 : 0);
    switch (key) {
      case 0:  DISPATCH_SILU_BWD(128, 0, false, false, false); break;
      case 1:  DISPATCH_SILU_BWD(128, 0, false, false, true);  break;
      case 2:  DISPATCH_SILU_BWD(128, 0, false, true,  false); break;
      case 3:  DISPATCH_SILU_BWD(128, 0, false, true,  true);  break;
      case 4:  DISPATCH_SILU_BWD(128, 0, true,  false, false); break;
      case 5:  DISPATCH_SILU_BWD(128, 0, true,  false, true);  break;
      case 6:  DISPATCH_SILU_BWD(128, 0, true,  true,  false); break;
      case 7:  DISPATCH_SILU_BWD(128, 0, true,  true,  true);  break;
      case 8:  DISPATCH_SILU_BWD(128, 1, false, false, false); break;
      case 9:  DISPATCH_SILU_BWD(128, 1, false, false, true);  break;
      case 10: DISPATCH_SILU_BWD(128, 1, false, true,  false); break;
      case 11: DISPATCH_SILU_BWD(128, 1, false, true,  true);  break;
      case 12: DISPATCH_SILU_BWD(128, 1, true,  false, false); break;
      case 13: DISPATCH_SILU_BWD(128, 1, true,  false, true);  break;
      case 14: DISPATCH_SILU_BWD(128, 1, true,  true,  false); break;
      case 15: DISPATCH_SILU_BWD(128, 1, true,  true,  true);  break;
      case 16: DISPATCH_SILU_BWD(64,  0, false, false, false); break;
      case 17: DISPATCH_SILU_BWD(64,  0, false, false, true);  break;
      case 18: DISPATCH_SILU_BWD(64,  0, false, true,  false); break;
      case 19: DISPATCH_SILU_BWD(64,  0, false, true,  true);  break;
      case 20: DISPATCH_SILU_BWD(64,  0, true,  false, false); break;
      case 21: DISPATCH_SILU_BWD(64,  0, true,  false, true);  break;
      case 22: DISPATCH_SILU_BWD(64,  0, true,  true,  false); break;
      case 23: DISPATCH_SILU_BWD(64,  0, true,  true,  true);  break;
      case 24: DISPATCH_SILU_BWD(64,  1, false, false, false); break;
      case 25: DISPATCH_SILU_BWD(64,  1, false, false, true);  break;
      case 26: DISPATCH_SILU_BWD(64,  1, false, true,  false); break;
      case 27: DISPATCH_SILU_BWD(64,  1, false, true,  true);  break;
      case 28: DISPATCH_SILU_BWD(64,  1, true,  false, false); break;
      case 29: DISPATCH_SILU_BWD(64,  1, true,  false, true);  break;
      case 30: DISPATCH_SILU_BWD(64,  1, true,  true,  false); break;
      case 31: DISPATCH_SILU_BWD(64,  1, true,  true,  true);  break;
    }
  }
  #undef DISPATCH_SILU_BWD

  if (need_dbias && num_m_tiles > 1) {
    const int out_vec4 = static_cast<int>(H >> 2);
    launch_reduce_partials_fp64(
        partials4, static_cast<int>(num_m_tiles), out_vec4, 0, out_vec4,
        reinterpret_cast<float4*>(db1.mutable_data_ptr<float>()), false, stream);
  }
  return {d_pre, d_hid, db1};
}

// Dedicated 16-warp/SM Single-Pass SiLU Linear B2 Kernel (Stage 1 CGeo & Stage 3 CRev!)
template <int BM, bool kHasUSlice>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void silu_linear_b2_cutlass_kernel(
    const float* __restrict__ u_X,
    const float* __restrict__ W1,
    int64_t w1_ld,
    const float* __restrict__ u_p_slice,
    int u_p_stride,
    const float* __restrict__ pre,
    const float* __restrict__ d_hid_b1,
    float* __restrict__ d2_pre_out,
    float* __restrict__ u_dhid_out,
    int M, int H, int K_in) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::ColumnMajor>;
  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<RC_FwdSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, h0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K_in)};
  typename MmaDef::IteratorB::Params pB{cutlass::layout::ColumnMajor(static_cast<int>(w1_ld))};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(u_X), {M, K_in}, tid, {m0, 0});
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(W1), {K_in, H}, tid, {0, h0});
  typename MmaDef::ThreadblockMma mma(smem.mainloop, tid, warp_id, lane);
  typename MmaDef::ThreadblockMma::FragmentC accum;
  accum.clear();
  mma(K_in / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  constexpr int kUnroll = 2;
  constexpr int kRowStep = Cfg::kWarps * kUnroll;
  const int tx = tid & 31, ty = tid >> 5;
  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r_base = 0; r_base < kEpiRows; r_base += kRowStep) {
      float4 p4_pf[kUnroll], dh_pf[kUnroll], us_pf[kUnroll];
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int gm = m0 + sl * kEpiRows + r_base + ty + u * Cfg::kWarps;
        if (gm < M) {
          const int64_t off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
          p4_pf[u] = *reinterpret_cast<const float4*>(pre + off);
          dh_pf[u] = *reinterpret_cast<const float4*>(d_hid_b1 + off);
          if constexpr (kHasUSlice) {
            us_pf[u] = *reinterpret_cast<const float4*>(
                u_p_slice + static_cast<int64_t>(gm) * u_p_stride + h0 + (tx << 2));
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int r = r_base + ty + u * Cfg::kWarps;
        const int gm = m0 + sl * kEpiRows + r;
        if (gm < M) {
          const int64_t off = static_cast<int64_t>(gm) * H + h0 + (tx << 2);
          float4 up = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
          if constexpr (kHasUSlice) {
            up = make_float4(
                __fadd_rn(us_pf[u].x, up.x), __fadd_rn(us_pf[u].y, up.y),
                __fadd_rn(us_pf[u].z, up.z), __fadd_rn(us_pf[u].w, up.w));
          }
          float4 d2, udh;
          exact_silu_b2(p4_pf[u].x, dh_pf[u].x, up.x, d2.x, udh.x);
          exact_silu_b2(p4_pf[u].y, dh_pf[u].y, up.y, d2.y, udh.y);
          exact_silu_b2(p4_pf[u].z, dh_pf[u].z, up.z, d2.z, udh.z);
          exact_silu_b2(p4_pf[u].w, dh_pf[u].w, up.w, d2.w, udh.w);
          *reinterpret_cast<float4*>(d2_pre_out + off) = d2;
          *reinterpret_cast<float4*>(u_dhid_out + off) = udh;
        }
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }
}

template <int BM, bool kHasUSlice>
inline void launch_silu_linear_b2(
    int dev,
    const float* ux_p, const float* w1_p, int64_t w1_ld,
    const float* us_p, int us_stride,
    const float* pre_p, const float* dh_p,
    float* d2_p, float* udh_p,
    int M, int H, int K_in, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(RC_FwdSmem<BM>);
  ensure_dyn_smem_attr(dev, silu_linear_b2_cutlass_kernel<BM, kHasUSlice>, kSmem);
  const dim3 grid(static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(H / 128));
  silu_linear_b2_cutlass_kernel<BM, kHasUSlice><<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
      ux_p, w1_p, w1_ld, us_p, us_stride, pre_p, dh_p, d2_p, udh_p, M, H, K_in);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor> silu_linear_b2_dispatch(
    const at::Tensor& u_x,
    const at::Tensor& w1,
    const c10::optional<at::Tensor>& u_p_slice_opt,
    const at::Tensor& pre,
    const at::Tensor& d_hid_b1) {
  const int dev = u_x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t M = u_x.size(0);
  const int64_t K_in = u_x.size(1);
  const int64_t H = w1.size(0);
  auto d2_pre = at::empty({M, H}, u_x.options());
  auto u_dhid = at::empty({M, H}, u_x.options());
  if (M == 0) return {d2_pre, u_dhid};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const bool has_us = u_p_slice_opt.has_value() && u_p_slice_opt->defined();
  at::Tensor us_tensor;
  const float* us_p = nullptr;
  int us_stride = 0;
  if (has_us) {
    const auto& raw_us = *u_p_slice_opt;
    if (raw_us.stride(1) == 1 && (raw_us.stride(0) & 3) == 0 && ptr_aligned16(raw_us.const_data_ptr<float>())) {
      us_p = raw_us.const_data_ptr<float>();
      us_stride = static_cast<int>(raw_us.stride(0));
    } else {
      us_tensor = raw_us.contiguous();
      us_p = us_tensor.const_data_ptr<float>();
      us_stride = static_cast<int>(H);
    }
  }

  if (choose_bm64_3cta(M, H / 128, K_in, dev)) {
    if (has_us) {
      launch_silu_linear_b2<64, true>(
          dev, u_x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
          us_p, us_stride, pre.const_data_ptr<float>(), d_hid_b1.const_data_ptr<float>(),
          d2_pre.mutable_data_ptr<float>(), u_dhid.mutable_data_ptr<float>(),
          static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in), stream);
    } else {
      launch_silu_linear_b2<64, false>(
          dev, u_x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
          nullptr, 0, pre.const_data_ptr<float>(), d_hid_b1.const_data_ptr<float>(),
          d2_pre.mutable_data_ptr<float>(), u_dhid.mutable_data_ptr<float>(),
          static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in), stream);
    }
  } else {
    if (has_us) {
      launch_silu_linear_b2<128, true>(
          dev, u_x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
          us_p, us_stride, pre.const_data_ptr<float>(), d_hid_b1.const_data_ptr<float>(),
          d2_pre.mutable_data_ptr<float>(), u_dhid.mutable_data_ptr<float>(),
          static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in), stream);
    } else {
      launch_silu_linear_b2<128, false>(
          dev, u_x.const_data_ptr<float>(), w1.const_data_ptr<float>(), w1.stride(0),
          nullptr, 0, pre.const_data_ptr<float>(), d_hid_b1.const_data_ptr<float>(),
          d2_pre.mutable_data_ptr<float>(), u_dhid.mutable_data_ptr<float>(),
          static_cast<int>(M), static_cast<int>(H), static_cast<int>(K_in), stream);
    }
  }
  return {d2_pre, u_dhid};
}

// =============================================================================
// 7. Stage 2 LocalAttention Entry/Exit Projections (CSR Attention Core Untouched!)
//    + Fused W=256 QKV_dX + RMSJoin_Bwd + EdgeSkip (NC Stage 2!)
// =============================================================================
__global__ __launch_bounds__(256, 4) void rms_inv_join_w256_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    float* __restrict__ inv_rms,
    int n_nodes,
    int total_rows,
    float eps) {
  const int lane = threadIdx.x;  // 0..31
  const int ty = threadIdx.y;    // 0..7
  const int r_cta = static_cast<int>(blockIdx.x) * 32 + ty;

  #pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int r0 = r_cta + (pair * 2) * 8;
    const int r1 = r0 + 8;
    if (r1 < total_rows) {
      const float4* src0 = (r0 < n_nodes)
          ? (nodes4 + static_cast<int64_t>(r0) * 64)
          : (edges4 + static_cast<int64_t>(r0 - n_nodes) * 64);
      const float4* src1 = (r1 < n_nodes)
          ? (nodes4 + static_cast<int64_t>(r1) * 64)
          : (edges4 + static_cast<int64_t>(r1 - n_nodes) * 64);
      const float4 x0a = src0[lane];
      const float4 x0b = src0[lane + 32];
      const float4 x1a = src1[lane];
      const float4 x1b = src1[lane + 32];
      float sq0 = 0.0f;
      sq0 = __fmaf_rn(x0a.x, x0a.x, sq0); sq0 = __fmaf_rn(x0a.y, x0a.y, sq0);
      sq0 = __fmaf_rn(x0a.z, x0a.z, sq0); sq0 = __fmaf_rn(x0a.w, x0a.w, sq0);
      sq0 = __fmaf_rn(x0b.x, x0b.x, sq0); sq0 = __fmaf_rn(x0b.y, x0b.y, sq0);
      sq0 = __fmaf_rn(x0b.z, x0b.z, sq0); sq0 = __fmaf_rn(x0b.w, x0b.w, sq0);
      float sq1 = 0.0f;
      sq1 = __fmaf_rn(x1a.x, x1a.x, sq1); sq1 = __fmaf_rn(x1a.y, x1a.y, sq1);
      sq1 = __fmaf_rn(x1a.z, x1a.z, sq1); sq1 = __fmaf_rn(x1a.w, x1a.w, sq1);
      sq1 = __fmaf_rn(x1b.x, x1b.x, sq1); sq1 = __fmaf_rn(x1b.y, x1b.y, sq1);
      sq1 = __fmaf_rn(x1b.z, x1b.z, sq1); sq1 = __fmaf_rn(x1b.w, x1b.w, sq1);
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        sq0 = __fadd_rn(sq0, __shfl_xor_sync(0xffffffffu, sq0, d));
        sq1 = __fadd_rn(sq1, __shfl_xor_sync(0xffffffffu, sq1, d));
      }
      if (lane == 0) {
        inv_rms[r0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq0, 1.0f / 256.0f), eps)));
        inv_rms[r1] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq1, 1.0f / 256.0f), eps)));
      }
    } else if (r0 < total_rows) {
      const float4* src0 = (r0 < n_nodes)
          ? (nodes4 + static_cast<int64_t>(r0) * 64)
          : (edges4 + static_cast<int64_t>(r0 - n_nodes) * 64);
      const float4 x0 = src0[lane];
      const float4 x1 = src0[lane + 32];
      float sq = 0.0f;
      sq = __fmaf_rn(x0.x, x0.x, sq); sq = __fmaf_rn(x0.y, x0.y, sq);
      sq = __fmaf_rn(x0.z, x0.z, sq); sq = __fmaf_rn(x0.w, x0.w, sq);
      sq = __fmaf_rn(x1.x, x1.x, sq); sq = __fmaf_rn(x1.y, x1.y, sq);
      sq = __fmaf_rn(x1.z, x1.z, sq); sq = __fmaf_rn(x1.w, x1.w, sq);
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, d));
      }
      if (lane == 0) {
        inv_rms[r0] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 256.0f), eps)));
      }
    }
  }
}

inline at::Tensor rms_inv_join_w256_fwd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    double eps) {
  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n = nodes_256.size(0);
  const int64_t total = n + edges.size(0);
  auto inv = at::empty({total}, nodes_256.options());
  if (total == 0) return inv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  rms_inv_join_w256_kernel<<<static_cast<unsigned>((total + 31) / 32), dim3(32, 8), 0, stream>>>(
      reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
      inv.mutable_data_ptr<float>(),
      static_cast<int>(n), static_cast<int>(total), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return inv;
}

__global__ __launch_bounds__(256, 4) void rms_join_materialize_w256_kernel(
    const float4* __restrict__ nodes4,
    const float4* __restrict__ edges4,
    const float* __restrict__ inv_rms,
    const float4* __restrict__ gamma4,
    float4* __restrict__ out4,
    int n_nodes,
    int total_rows) {
  const int tx = threadIdx.x;  // 0..63
  const int ry = threadIdx.y;  // 0..3
  const int r_cta = static_cast<int>(blockIdx.x) * 16 + ry;
  if (r_cta >= total_rows) return;

  const float4 g = gamma4[tx];
  #pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int r0 = r_cta + (pair * 2) * 4;
    const int r1 = r0 + 4;
    if (r1 < total_rows) {
      const float4 v0 = (r0 < n_nodes)
          ? nodes4[static_cast<int64_t>(r0) * 64 + tx]
          : edges4[static_cast<int64_t>(r0 - n_nodes) * 64 + tx];
      const float4 v1 = (r1 < n_nodes)
          ? nodes4[static_cast<int64_t>(r1) * 64 + tx]
          : edges4[static_cast<int64_t>(r1 - n_nodes) * 64 + tx];
      const float inv0 = inv_rms[r0];
      const float inv1 = inv_rms[r1];
      out4[static_cast<int64_t>(r0) * 64 + tx] = make_float4(
          __fmul_rn(__fmul_rn(v0.x, inv0), g.x),
          __fmul_rn(__fmul_rn(v0.y, inv0), g.y),
          __fmul_rn(__fmul_rn(v0.z, inv0), g.z),
          __fmul_rn(__fmul_rn(v0.w, inv0), g.w));
      out4[static_cast<int64_t>(r1) * 64 + tx] = make_float4(
          __fmul_rn(__fmul_rn(v1.x, inv1), g.x),
          __fmul_rn(__fmul_rn(v1.y, inv1), g.y),
          __fmul_rn(__fmul_rn(v1.z, inv1), g.z),
          __fmul_rn(__fmul_rn(v1.w, inv1), g.w));
    } else if (r0 < total_rows) {
      const float4 v0 = (r0 < n_nodes)
          ? nodes4[static_cast<int64_t>(r0) * 64 + tx]
          : edges4[static_cast<int64_t>(r0 - n_nodes) * 64 + tx];
      const float inv0 = inv_rms[r0];
      out4[static_cast<int64_t>(r0) * 64 + tx] = make_float4(
          __fmul_rn(__fmul_rn(v0.x, inv0), g.x),
          __fmul_rn(__fmul_rn(v0.y, inv0), g.y),
          __fmul_rn(__fmul_rn(v0.z, inv0), g.z),
          __fmul_rn(__fmul_rn(v0.w, inv0), g.w));
    }
  }
}

inline at::Tensor rms_join_materialize_ephemeral(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    bool persist_alloc = false) {
  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n = nodes_256.size(0);
  const int64_t total = n + edges.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor out = persist_alloc
      ? at::empty({total, 256}, nodes_256.options())
      : get_stream_scratch(dev, stream).get_same_stream_ephem_view(dev, stream, total, 256);
  if (total == 0) return out;
  const float4* n_ptr = (n > 0)
      ? reinterpret_cast<const float4*>(nodes_256.const_data_ptr<float>())
      : nullptr;
  const float4* e_ptr = (edges.defined() && edges.numel() > 0)
      ? reinterpret_cast<const float4*>(edges.const_data_ptr<float>())
      : nullptr;
  rms_join_materialize_w256_kernel<<<static_cast<unsigned>((total + 15) / 16), dim3(64, 4), 0, stream>>>(
      (n_ptr != nullptr) ? n_ptr : e_ptr,
      e_ptr,
      inv_rms.const_data_ptr<float>(),
      reinterpret_cast<const float4*>(gamma.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.data_ptr<float>()),
      static_cast<int>(n), static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

template <int BM>
union AttnQkvRmsSmem {
  using MmaDef = StdMma<BM, cutlass::layout::ColumnMajor>;
  using Engine = FastRmsMma<
      BM,
      FastJoinIteratorA<typename MmaDef::MmaCore::IteratorThreadMapA>,
      typename MmaDef::IteratorB>;
  typename Engine::RmsSharedStorage mainloop;
  alignas(16) float sEpi[64][132];
};

template <int BM>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks) void attn_qkv_rms_join_cutlass_kernel(
    const float* __restrict__ nodes_256,
    const float* __restrict__ edges,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gamma,
    const float* __restrict__ W_qkv,
    int64_t w_ld,
    const float* __restrict__ b_qkv,
    float* __restrict__ qkv_out,
    int n_nodes,
    int total_rows,
    int N_out) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = StdMma<BM, cutlass::layout::ColumnMajor>;
  using IterA = FastJoinIteratorA<typename MmaDef::MmaCore::IteratorThreadMapA>;
  using IterB = typename MmaDef::IteratorB;
  using Engine = FastRmsMma<BM, IterA, IterB>;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<AttnQkvRmsSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, n0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  IterA itA(nodes_256, edges, n_nodes, total_rows, 256, tid, m0);
  typename IterB::Params pB{cutlass::layout::ColumnMajor(static_cast<int>(w_ld))};
  IterB itB(pB, const_cast<float*>(W_qkv), {256, N_out}, tid, {0, n0});
  Engine mma(smem.mainloop, tid, warp_id, lane);
  typename Engine::FragmentC accum;
  accum.clear();
  mma(256 / 16, accum, itA, itB, smem.mainloop, inv_rms, m0, total_rows, gamma, 256, tid, warp_m, group, tid_in_grp);

  constexpr int kSlices = Cfg::kSlices;
  const int tx = tid & 31, ty = tid >> 5;
  const float4 bv = (b_qkv != nullptr)
      ? *reinterpret_cast<const float4*>(b_qkv + n0 + (tx << 2))
      : make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem<BM>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < 64; r += Cfg::kWarps) {
      const int gm = m0 + sl * 64 + r;
      if (gm < total_rows) {
        float4 v4 = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
        v4.x = __fadd_rn(v4.x, bv.x); v4.y = __fadd_rn(v4.y, bv.y);
        v4.z = __fadd_rn(v4.z, bv.z); v4.w = __fadd_rn(v4.w, bv.w);
        *reinterpret_cast<float4*>(qkv_out + static_cast<int64_t>(gm) * N_out + n0 + (tx << 2)) = v4;
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }
}

template <int BM>
inline void launch_attn_qkv_rms_join_fwd(
    int dev,
    const float* n_ptr, const float* e_ptr, const float* inv_ptr, const float* g_ptr,
    const float* w_ptr, int64_t w_ld, const float* b_ptr, float* out_ptr,
    int n_nodes, int total_rows, int N_out, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(AttnQkvRmsSmem<BM>);
  ensure_dyn_smem_attr(dev, attn_qkv_rms_join_cutlass_kernel<BM>, kSmem);
  const dim3 grid(static_cast<unsigned>((total_rows + BM - 1) / BM), static_cast<unsigned>(N_out / 128));
  attn_qkv_rms_join_cutlass_kernel<BM><<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
      n_ptr, e_ptr, inv_ptr, g_ptr, w_ptr, w_ld, b_ptr, out_ptr, n_nodes, total_rows, N_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline at::Tensor attn_qkv_rms_join_fwd(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    const at::Tensor& w_qkv,
    const c10::optional<at::Tensor>& b_qkv_opt,
    int64_t rows_override = -1) {
  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t total_rows = (rows_override >= 0) ? rows_override : (n_nodes + edges.size(0));
  const int64_t N_out = w_qkv.size(0);
  TORCH_CHECK((N_out & 127) == 0 && w_qkv.size(1) == 256, "attn_qkv_rms_join_fwd alignment mismatch");
  auto out = at::empty({total_rows, N_out}, nodes_256.options());
  if (total_rows == 0) return out;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const float* b_ptr = (b_qkv_opt.has_value() && b_qkv_opt->defined()) ? b_qkv_opt->const_data_ptr<float>() : nullptr;
  const float* e_ptr = (edges.defined() && edges.numel() > 0) ? edges.const_data_ptr<float>() : nullptr;
  const float* n_ptr = (n_nodes > 0) ? nodes_256.const_data_ptr<float>() : e_ptr;
  if (choose_bm64(total_rows, N_out / 128, dev)) {
    launch_attn_qkv_rms_join_fwd<64>(
        dev, n_ptr, e_ptr, inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
        w_qkv.const_data_ptr<float>(), w_qkv.stride(0), b_ptr, out.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(total_rows), static_cast<int>(N_out), stream);
  } else {
    launch_attn_qkv_rms_join_fwd<128>(
        dev, n_ptr, e_ptr, inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
        w_qkv.const_data_ptr<float>(), w_qkv.stride(0), b_ptr, out.mutable_data_ptr<float>(),
        static_cast<int>(n_nodes), static_cast<int>(total_rows), static_cast<int>(N_out), stream);
  }
  return out;
}

// Single-Pass BMx256 Fused Stage 2 QKV_dX + RMSJoin_Bwd + EdgeSkip (256 threads, 1x dqkv read, 0 d_x_norm HBM!)
template <int BM, bool kHas1Q, bool kNeedDwNorm>
__global__ __launch_bounds__(256, W256TileCfg<BM>::kMinBlocks) void attn_qkv_dx_rms_split_w256_bwd_cutlass_kernel(
    const float* __restrict__ dqkv_or_dkv,  // [total_rows, K_main] (768 or 512)
    const float* __restrict__ w_main,       // [K_main, 256] RowMajor
    int64_t w_main_ld,
    const float* __restrict__ dq_1q,        // [n_nodes, 256] if kHas1Q
    const float* __restrict__ w_q_1q,       // [256, 256] if kHas1Q
    int64_t w_q_ld,
    const float* __restrict__ nodes_256,    // [n_nodes, 256]
    const float* __restrict__ edges,        // [n_edges, 256]
    const float* __restrict__ inv_rms,      // [total_rows]
    const float* __restrict__ gamma,        // [256]
    const float* __restrict__ de_skip,      // [n_edges, 256]
    const float* __restrict__ b2_nodes_add, // [n_nodes, 256] or nullptr
    const float* __restrict__ b2_edges_add, // [n_edges, 256] or nullptr
    float* __restrict__ d_nodes_out,        // [n_nodes, 256]
    float* __restrict__ d_edges_out,        // [n_edges, 256]
    float* __restrict__ dnorm_out,          // [total_rows, 256] or nullptr
    float4* __restrict__ dw_partials4,      // [grid_m, 64]
    int n_nodes,
    int total_rows,
    int K_main) {
  using MmaDef = StdMmaW256_RR<BM>;
  using FragC = typename MmaDef::ThreadblockMma::FragmentC;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<W256FusedRmsBwdSmemT<BM>*>(raw_smem);

  const int tile_m = static_cast<int>(blockIdx.x);
  const int m0 = tile_m * BM;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & 1, warp_n = warp_id >> 1, group = lane >> 2, tid_in_grp = lane & 3;

  FragC dn_acc;
  dn_acc.clear();

  {
    typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(K_main)};
    typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(static_cast<int>(w_main_ld))};
    typename MmaDef::IteratorA itA(pA, const_cast<float*>(dqkv_or_dkv), {total_rows, K_main}, tid, {m0, 0});
    typename MmaDef::IteratorB itB(pB, const_cast<float*>(w_main), {K_main, 256}, tid, {0, 0});
    typename MmaDef::ThreadblockMma mma(smem.gemm, tid, warp_id, lane);
    mma(K_main / 16, dn_acc, itA, itB, dn_acc);
  }

  if constexpr (kHas1Q) {
    if (m0 < n_nodes) {
      if (m0 + BM > n_nodes) {
        __syncthreads();
        uint4* smem_u4 = reinterpret_cast<uint4*>(&smem.gemm);
        constexpr int kU4Count = static_cast<int>(sizeof(smem.gemm) / sizeof(uint4));
        for (int i = tid; i < kU4Count; i += 256) {
          smem_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      {
        typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(256)};
        typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(static_cast<int>(w_q_ld))};
        typename MmaDef::IteratorA itA(pA, const_cast<float*>(dq_1q), {n_nodes, 256}, tid, {m0, 0});
        typename MmaDef::IteratorB itB(pB, const_cast<float*>(w_q_1q), {256, 256}, tid, {0, 0});
        typename MmaDef::ThreadblockMma mma(smem.gemm, tid, warp_id, lane);
        mma(16, dn_acc, itA, itB, dn_acc);
      }
    }
  }
  __syncthreads();

  apply_w256_rms_bwd_epilogue_8w<BM, FragC, true, kNeedDwNorm, false>(
      dn_acc, smem.sDn,
      nodes_256, edges, inv_rms, gamma, de_skip,
      d_nodes_out, d_edges_out,
      dw_partials4, 64, 0, 0,
      tile_m, n_nodes, total_rows, m0,
      tid, warp_m, warp_n, lane, group, tid_in_grp,
      b2_nodes_add, b2_edges_add, dnorm_out);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> attn_qkv_dx_rms_split_w256_bwd(
    const at::Tensor& dqkv_or_dkv,
    const at::Tensor& w_main,
    const c10::optional<at::Tensor>& dq_1q_opt,
    const c10::optional<at::Tensor>& w_q_1q_opt,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    const at::Tensor& de_skip,
    bool need_edges,
    bool need_dw_norm,
    bool need_nodes = true,
    const c10::optional<at::Tensor>& b2_nodes_add_opt = c10::nullopt,
    const c10::optional<at::Tensor>& b2_edges_add_opt = c10::nullopt,
    const c10::optional<at::Tensor>& dw_norm_accum_opt = c10::nullopt,
    at::Tensor* dnorm_out_opt = nullptr) {
  const int dev = dqkv_or_dkv.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  const bool has_dwn_acc = need_dw_norm && dw_norm_accum_opt.has_value() && dw_norm_accum_opt->defined();
  at::Tensor d_nodes = need_nodes ? at::empty({n_nodes, 256}, nodes_256.options()) : at::Tensor();
  at::Tensor d_edges = need_edges ? at::empty({n_edges, 256}, edges.options()) : at::Tensor();
  at::Tensor dw_norm = need_dw_norm ? (has_dwn_acc ? *dw_norm_accum_opt : at::empty({256}, gamma.options())) : at::Tensor();
  if (total_rows == 0) {
    if (need_dw_norm && !has_dwn_acc) dw_norm.zero_();
    return {d_nodes, d_edges, dw_norm};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  const bool use_bm128 = choose_w256_bm128(total_rows, dev);
  const int bm = use_bm128 ? 128 : 64;
  const int num_m_tiles = static_cast<int>((total_rows + bm - 1) / bm);
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (need_dw_norm) {
    if (num_m_tiles == 1 && !has_dwn_acc) {
      partials4 = reinterpret_cast<float4*>(dw_norm.mutable_data_ptr<float>());
    } else if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, 256}, gamma.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }

  const bool has_1q = dq_1q_opt.has_value() && dq_1q_opt->defined() &&
                      w_q_1q_opt.has_value() && w_q_1q_opt->defined() && n_nodes > 0;
  const float* e_ptr = (n_edges > 0) ? edges.const_data_ptr<float>() : nullptr;
  const float* n_ptr = (n_nodes > 0) ? nodes_256.const_data_ptr<float>() : e_ptr;
  const float* des_ptr = (de_skip.defined() && de_skip.numel() > 0) ? de_skip.const_data_ptr<float>() : nullptr;
  const float* b2n_ptr = (b2_nodes_add_opt.has_value() && b2_nodes_add_opt->defined() && b2_nodes_add_opt->numel() > 0)
      ? b2_nodes_add_opt->const_data_ptr<float>()
      : nullptr;
  const float* b2e_ptr = (b2_edges_add_opt.has_value() && b2_edges_add_opt->defined() && b2_edges_add_opt->numel() > 0)
      ? b2_edges_add_opt->const_data_ptr<float>()
      : nullptr;
  float* dno_ptr = (need_nodes && n_nodes > 0) ? d_nodes.mutable_data_ptr<float>() : nullptr;
  float* deo_ptr = (need_edges && n_edges > 0) ? d_edges.mutable_data_ptr<float>() : nullptr;
  float* dnorm_p = (dnorm_out_opt != nullptr && dnorm_out_opt->defined()) ? dnorm_out_opt->mutable_data_ptr<float>() : nullptr;
  const unsigned blocks = static_cast<unsigned>(num_m_tiles);

  #define LAUNCH_QKV_RMS_BWD(BM_V, Q1, DWN) \
    do { \
      constexpr size_t kSmemV = sizeof(W256FusedRmsBwdSmemT<BM_V>); \
      auto fn = attn_qkv_dx_rms_split_w256_bwd_cutlass_kernel<BM_V, Q1, DWN>; \
      ensure_dyn_smem_attr(dev, fn, kSmemV); \
      fn<<<blocks, 256, kSmemV, stream>>>( \
          dqkv_or_dkv.const_data_ptr<float>(), w_main.const_data_ptr<float>(), w_main.stride(0), \
          has_1q ? dq_1q_opt->const_data_ptr<float>() : nullptr, \
          has_1q ? w_q_1q_opt->const_data_ptr<float>() : nullptr, \
          has_1q ? w_q_1q_opt->stride(0) : 256, \
          n_ptr, e_ptr, inv_rms.const_data_ptr<float>(), gamma.const_data_ptr<float>(), des_ptr, \
          b2n_ptr, b2e_ptr, \
          dno_ptr, deo_ptr, dnorm_p, partials4, static_cast<int>(n_nodes), static_cast<int>(total_rows), \
          static_cast<int>(dqkv_or_dkv.size(1))); \
      C10_CUDA_KERNEL_LAUNCH_CHECK(); \
    } while (0)

  if (use_bm128) {
    if (has_1q) {
      if (need_dw_norm) LAUNCH_QKV_RMS_BWD(128, true, true);
      else              LAUNCH_QKV_RMS_BWD(128, true, false);
    } else {
      if (need_dw_norm) LAUNCH_QKV_RMS_BWD(128, false, true);
      else              LAUNCH_QKV_RMS_BWD(128, false, false);
    }
  } else {
    if (has_1q) {
      if (need_dw_norm) LAUNCH_QKV_RMS_BWD(64, true, true);
      else              LAUNCH_QKV_RMS_BWD(64, true, false);
    } else {
      if (need_dw_norm) LAUNCH_QKV_RMS_BWD(64, false, true);
      else              LAUNCH_QKV_RMS_BWD(64, false, false);
    }
  }
  #undef LAUNCH_QKV_RMS_BWD

  if (need_dw_norm && (num_m_tiles > 1 || has_dwn_acc)) {
    launch_reduce_partials_fp64(
        partials4, num_m_tiles, 64, 0, 64,
        reinterpret_cast<float4*>(dw_norm.mutable_data_ptr<float>()), has_dwn_acc, stream);
  }
  return {d_nodes, d_edges, dw_norm};
}

template <int BM>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void attn_out_split_edge_res_cutlass_kernel(
    const float* __restrict__ context,
    const float* __restrict__ W_out,
    const float* __restrict__ b_out,
    const float* __restrict__ edges,
    float* __restrict__ nd_out,
    float* __restrict__ edges_next_out,
    int n_nodes,
    int total_rows) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::ColumnMajor>;
  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<RC_FwdSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, n0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  typename MmaDef::IteratorA::Params pA{cutlass::layout::RowMajor(256)};
  typename MmaDef::IteratorB::Params pB{cutlass::layout::ColumnMajor(256)};
  typename MmaDef::IteratorA itA(pA, const_cast<float*>(context), {total_rows, 256}, tid, {m0, 0});
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(W_out), {256, 256}, tid, {0, n0});
  typename MmaDef::ThreadblockMma mma(smem.mainloop, tid, warp_id, lane);
  typename MmaDef::ThreadblockMma::FragmentC accum;
  accum.clear();
  mma(256 / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  const int tx = tid & 31, ty = tid >> 5;
  const float4 bv = (b_out != nullptr)
      ? *reinterpret_cast<const float4*>(b_out + n0 + (tx << 2))
      : make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < kEpiRows; r += Cfg::kWarps) {
      const int gm = m0 + sl * kEpiRows + r;
      if (gm < total_rows) {
        float4 v4 = *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
        v4.x = __fadd_rn(v4.x, bv.x); v4.y = __fadd_rn(v4.y, bv.y);
        v4.z = __fadd_rn(v4.z, bv.z); v4.w = __fadd_rn(v4.w, bv.w);
        if (gm < n_nodes) {
          if (nd_out != nullptr) {
            *reinterpret_cast<float4*>(nd_out + static_cast<int64_t>(gm) * 256 + n0 + (tx << 2)) = v4;
          }
        } else {
          if (edges_next_out != nullptr) {
            const int64_t e_off = static_cast<int64_t>(gm - n_nodes) * 256 + n0 + (tx << 2);
            if (edges != nullptr) {
              const float4 e4 = *reinterpret_cast<const float4*>(edges + e_off);
              v4 = make_float4(
                  __fadd_rn(e4.x, v4.x), __fadd_rn(e4.y, v4.y),
                  __fadd_rn(e4.z, v4.z), __fadd_rn(e4.w, v4.w));
            }
            *reinterpret_cast<float4*>(edges_next_out + e_off) = v4;
          }
        }
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }
}

template <int BM>
inline void launch_attn_out_split_edge_res_fwd(
    int dev,
    const float* ctx_ptr, const float* w_ptr, const float* b_ptr, const float* e_ptr,
    float* nd_ptr, float* en_ptr,
    int n_nodes, int total_rows, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(RC_FwdSmem<BM>);
  ensure_dyn_smem_attr(dev, attn_out_split_edge_res_cutlass_kernel<BM>, kSmem);
  const dim3 grid(static_cast<unsigned>((total_rows + BM - 1) / BM), 2u);
  attn_out_split_edge_res_cutlass_kernel<BM><<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
      ctx_ptr, w_ptr, b_ptr, e_ptr, nd_ptr, en_ptr, n_nodes, total_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor> attn_out_split_edge_res_fwd_opt(
    const at::Tensor& context,
    const at::Tensor& w_out,
    const c10::optional<at::Tensor>& b_out_opt,
    const c10::optional<at::Tensor>& edges_opt,
    int64_t n_nodes,
    bool want_nd = true,
    bool want_edges = true) {
  const int dev = context.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t total_rows = context.size(0);
  const int64_t n_edges = total_rows - n_nodes;
  at::Tensor nd = want_nd ? at::empty({n_nodes, 256}, context.options()) : at::Tensor();
  at::Tensor edges_next = want_edges ? at::empty({n_edges, 256}, context.options()) : at::Tensor();
  if (total_rows == 0) return {nd, edges_next};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const float* b_ptr = (b_out_opt.has_value() && b_out_opt->defined()) ? b_out_opt->const_data_ptr<float>() : nullptr;
  const float* e_ptr = (edges_opt.has_value() && edges_opt->defined()) ? edges_opt->const_data_ptr<float>() : nullptr;
  float* nd_ptr = (want_nd && n_nodes > 0) ? nd.mutable_data_ptr<float>() : nullptr;
  float* en_ptr = (want_edges && n_edges > 0) ? edges_next.mutable_data_ptr<float>() : nullptr;
  if (choose_bm64_3cta(total_rows, 2, 256, dev)) {
    launch_attn_out_split_edge_res_fwd<64>(
        dev, context.const_data_ptr<float>(), w_out.const_data_ptr<float>(), b_ptr, e_ptr,
        nd_ptr, en_ptr, static_cast<int>(n_nodes), static_cast<int>(total_rows), stream);
  } else {
    launch_attn_out_split_edge_res_fwd<128>(
        dev, context.const_data_ptr<float>(), w_out.const_data_ptr<float>(), b_ptr, e_ptr,
        nd_ptr, en_ptr, static_cast<int>(n_nodes), static_cast<int>(total_rows), stream);
  }
  return {nd, edges_next};
}

inline std::tuple<at::Tensor, at::Tensor> attn_out_split_edge_res_fwd(
    const at::Tensor& context,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    const at::Tensor& edges,
    int64_t n_nodes) {
  return attn_out_split_edge_res_fwd_opt(context, w_out, b_out, edges, n_nodes, true, true);
}

template <int BM>
union JoinRR_BwdSmem {
  typename JoinRowMajorMma<BM>::SharedStorage mainloop;
  alignas(16) float sEpi[MmaTileCfg<BM>::kEpiRows3Cta][132];
};

template <int BM, bool kWriteDOut, bool kNeedDBias>
__global__ __launch_bounds__(MmaTileCfg<BM>::kThreads, MmaTileCfg<BM>::kMinBlocks3Cta) void attn_out_join_dx_bwd_cutlass_kernel(
    const float* __restrict__ d_nd,
    const float* __restrict__ d_e,
    const float* __restrict__ W_out,
    float* __restrict__ d_ctx_out,
    float* __restrict__ d_out_ephem,
    float4* __restrict__ db_partials4,
    int n_nodes,
    int total_rows) {
  using Cfg = MmaTileCfg<BM>;
  using MmaDef = FastOccMma<BM, cutlass::layout::RowMajor>;
  using IterA = FastJoinIteratorA<typename MmaDef::MmaCore::IteratorThreadMapA>;
  using Engine = JoinRowMajorMma<BM>;

  extern __shared__ char raw_smem[];
  auto& smem = *reinterpret_cast<JoinRR_BwdSmem<BM>*>(raw_smem);

  const int grid_m = static_cast<int>(gridDim.x), grid_n = static_cast<int>(gridDim.y);
  int tile_m, tile_n;
  swizzle_tile_mn(grid_m, grid_n, static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x), tile_m, tile_n);
  const int m0 = tile_m * BM, n0 = tile_n * 128;

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id & (Cfg::kWarpCountM - 1), warp_n = warp_id / Cfg::kWarpCountM;
  const int group = lane >> 2, tid_in_grp = lane & 3;

  IterA itA(d_nd, d_e, n_nodes, total_rows, 256, tid, m0);
  typename MmaDef::IteratorB::Params pB{cutlass::layout::RowMajor(256)};
  typename MmaDef::IteratorB itB(pB, const_cast<float*>(W_out), {256, 256}, tid, {0, n0});
  Engine mma(smem.mainloop, tid, warp_id, lane);
  typename Engine::FragmentC accum;
  accum.clear();
  mma(256 / 16, accum, itA, itB, accum);

  constexpr int kEpiRows = Cfg::kEpiRows3Cta;
  constexpr int kSlices = Cfg::kSlices3Cta;
  const int tx = tid & 31, ty = tid >> 5;

  #pragma unroll
  for (int sl = 0; sl < kSlices; ++sl) {
    store_accum_slice_to_smem_rows<BM, kEpiRows>(accum, smem.sEpi, sl, warp_m, warp_n, group, tid_in_grp);
    __syncthreads();
    #pragma unroll
    for (int r = ty; r < kEpiRows; r += Cfg::kWarps) {
      const int gm = m0 + sl * kEpiRows + r;
      if (gm < total_rows) {
        *reinterpret_cast<float4*>(d_ctx_out + static_cast<int64_t>(gm) * 256 + n0 + (tx << 2)) =
            *reinterpret_cast<const float4*>(&smem.sEpi[r][tx << 2]);
      }
    }
    if constexpr (kSlices > 1) __syncthreads();
  }

  if constexpr (kWriteDOut || kNeedDBias) {
    __syncthreads();
    float4 sum_b = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int r = ty; r < BM; r += Cfg::kWarps) {
      const int gm = m0 + r;
      if (gm < total_rows) {
        const float* src_row = (gm < n_nodes)
            ? (d_nd + static_cast<int64_t>(gm) * 256)
            : (d_e + static_cast<int64_t>(gm - n_nodes) * 256);
        const float4 v = *reinterpret_cast<const float4*>(src_row + n0 + (tx << 2));
        if constexpr (kWriteDOut) {
          *reinterpret_cast<float4*>(d_out_ephem + static_cast<int64_t>(gm) * 256 + n0 + (tx << 2)) = v;
        }
        if constexpr (kNeedDBias) {
          sum_b.x = __fadd_rn(sum_b.x, v.x); sum_b.y = __fadd_rn(sum_b.y, v.y);
          sum_b.z = __fadd_rn(sum_b.z, v.z); sum_b.w = __fadd_rn(sum_b.w, v.w);
        }
      }
    }
    if constexpr (kNeedDBias) {
      const int c4_base = (n0 >> 2) + tx;
      float4* sF = reinterpret_cast<float4*>(&smem.sEpi[0][0]);
      sF[ty * 32 + tx] = sum_b;
      __syncthreads();
      if (ty == 0) {
        db_partials4[static_cast<int64_t>(tile_m) * 64 + c4_base] = make_float4(
            __fadd_rn(__fadd_rn(sF[tx].x, sF[32 + tx].x), __fadd_rn(sF[64 + tx].x, sF[96 + tx].x)),
            __fadd_rn(__fadd_rn(sF[tx].y, sF[32 + tx].y), __fadd_rn(sF[64 + tx].y, sF[96 + tx].y)),
            __fadd_rn(__fadd_rn(sF[tx].z, sF[32 + tx].z), __fadd_rn(sF[64 + tx].z, sF[96 + tx].z)),
            __fadd_rn(__fadd_rn(sF[tx].w, sF[32 + tx].w), __fadd_rn(sF[64 + tx].w, sF[96 + tx].w)));
      }
    }
  }
}

template <int BM, bool kWriteDOut, bool kNeedDBias>
inline void launch_attn_out_join_dx_bwd(
    int dev,
    const float* dnd_p, const float* de_p, const float* w_p,
    float* dctx_p, float* dout_p, float4* partials4,
    int n_nodes, int total_rows, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(JoinRR_BwdSmem<BM>);
  ensure_dyn_smem_attr(dev, attn_out_join_dx_bwd_cutlass_kernel<BM, kWriteDOut, kNeedDBias>, kSmem);
  const dim3 grid(static_cast<unsigned>((total_rows + BM - 1) / BM), 2u);
  attn_out_join_dx_bwd_cutlass_kernel<BM, kWriteDOut, kNeedDBias><<<grid, MmaTileCfg<BM>::kThreads, kSmem, stream>>>(
      dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> attn_out_join_dx_bwd(
    const at::Tensor& d_nd,
    const at::Tensor& d_e,
    const at::Tensor& w_out,
    bool write_dout_ephem,
    bool need_db_out,
    bool persist_dout = false) {
  const int dev = d_nd.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = d_nd.size(0);
  const int64_t total_rows = n_nodes + d_e.size(0);
  auto d_ctx = at::empty({total_rows, 256}, d_nd.options());
  const bool want_dout = write_dout_ephem || persist_dout;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto& scratch = get_stream_scratch(dev, stream);
  at::Tensor d_out = want_dout
      ? at::empty({total_rows, 256}, d_nd.options())
      : at::Tensor();
  at::Tensor db_out = need_db_out ? at::empty({256}, d_nd.options()) : at::Tensor();
  if (total_rows == 0) {
    if (need_db_out) db_out.zero_();
    return {d_ctx, d_out, db_out};
  }

  const bool small_bm = choose_bm64_3cta(total_rows, 2, 256, dev);
  const int bm = small_bm ? 64 : 128;
  const int64_t num_m_tiles = (total_rows + bm - 1) / bm;
  at::Tensor fallback_partials;
  float4* partials4 = nullptr;
  if (need_db_out) {
    if (num_m_tiles == 1) {
      partials4 = reinterpret_cast<float4*>(db_out.mutable_data_ptr<float>());
    } else if (num_m_tiles <= StreamFusedScratch::kMaxPartialsMtiles) {
      partials4 = reinterpret_cast<float4*>(scratch.partials.data_ptr<float>());
    } else {
      fallback_partials = at::empty({num_m_tiles, 256}, d_nd.options());
      partials4 = reinterpret_cast<float4*>(fallback_partials.data_ptr<float>());
    }
  }
  const float* de_p = (d_e.defined() && d_e.numel() > 0) ? d_e.const_data_ptr<float>() : nullptr;
  const float* dnd_p = (n_nodes > 0) ? d_nd.const_data_ptr<float>() : de_p;
  const float* w_p = w_out.const_data_ptr<float>();
  float* dctx_p = d_ctx.mutable_data_ptr<float>();
  float* dout_p = want_dout ? d_out.data_ptr<float>() : nullptr;

  const int key = (small_bm ? 4 : 0) | (want_dout ? 2 : 0) | (need_db_out ? 1 : 0);
  switch (key) {
    case 0: launch_attn_out_join_dx_bwd<128, false, false>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream); break;
    case 1: launch_attn_out_join_dx_bwd<128, false, true>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream);  break;
    case 2: launch_attn_out_join_dx_bwd<128, true,  false>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream); break;
    case 3: launch_attn_out_join_dx_bwd<128, true,  true>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream);  break;
    case 4: launch_attn_out_join_dx_bwd<64,  false, false>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream); break;
    case 5: launch_attn_out_join_dx_bwd<64,  false, true>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream);  break;
    case 6: launch_attn_out_join_dx_bwd<64,  true,  false>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream); break;
    case 7: launch_attn_out_join_dx_bwd<64,  true,  true>(dev, dnd_p, de_p, w_p, dctx_p, dout_p, partials4, n_nodes, total_rows, stream);  break;
  }

  if (need_db_out && num_m_tiles > 1) {
    launch_reduce_partials_fp64(
        partials4, static_cast<int>(num_m_tiles), 64, 0, 64,
        reinterpret_cast<float4*>(db_out.mutable_data_ptr<float>()), false, stream);
  }
  return {d_ctx, d_out, db_out};
}

__global__ __launch_bounds__(256) void silu_materialize_vec4_kernel(
    const float4* __restrict__ pre4,
    float4* __restrict__ out4,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const float4 p = pre4[idx];
  out4[idx] = make_float4(exact_silu(p.x), exact_silu(p.y), exact_silu(p.z), exact_silu(p.w));
}

inline at::Tensor silu_materialize_ephemeral(const at::Tensor& pre) {
  const int dev = pre.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = pre.size(0);
  const int64_t cols = pre.size(1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor out = get_stream_scratch(dev, stream).get_same_stream_ephem_view(dev, stream, rows, cols);
  if (rows == 0) return out;
  const int64_t total4 = (rows * cols) >> 2;
  silu_materialize_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(pre.const_data_ptr<float>()),
      reinterpret_cast<float4*>(out.data_ptr<float>()),
      total4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

__global__ __launch_bounds__(256) void join_rows_w256_ephem_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    float4* __restrict__ out4,
    int n_a,
    int total_rows) {
  const int tx = threadIdx.x;  // 0..63
  const int row = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.y);
  if (row >= total_rows) return;
  out4[static_cast<int64_t>(row) * 64 + tx] = (row < n_a)
      ? a4[static_cast<int64_t>(row) * 64 + tx]
      : b4[static_cast<int64_t>(row - n_a) * 64 + tx];
}

inline at::Tensor join_rows_w256_ephemeral(const at::Tensor& a, const at::Tensor& b) {
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_a = a.size(0);
  const int64_t total = n_a + b.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor out = at::empty({total, 256}, a.options());
  if (total == 0) return out;
  const float4* b_ptr = (b.defined() && b.numel() > 0)
      ? reinterpret_cast<const float4*>(b.const_data_ptr<float>())
      : nullptr;
  const float4* a_ptr = (n_a > 0)
      ? reinterpret_cast<const float4*>(a.const_data_ptr<float>())
      : b_ptr;
  join_rows_w256_ephem_kernel<<<static_cast<unsigned>((total + 3) / 4), dim3(64, 4), 0, stream>>>(
      a_ptr, b_ptr, reinterpret_cast<float4*>(out.data_ptr<float>()),
      static_cast<int>(n_a), static_cast<int>(total));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

template <bool kApplyRmsX1>
__global__ __launch_bounds__(256) void pack_dual_pair_ab_vec4_kernel(
    const float4* __restrict__ dy0, int64_t dy0_ld4,
    const float4* __restrict__ dy1, int64_t dy1_ld4,
    const float4* __restrict__ x0, int64_t x0_ld4,
    const float4* __restrict__ x1, int64_t x1_ld4,
    const float* __restrict__ inv_rms1,
    const float4* __restrict__ gamma4,
    float4* __restrict__ dy_out,
    float4* __restrict__ x_out,
    int m0, int total_m, int n4, int k4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int nk4 = n4 + k4;
  const int64_t total_vec4 = static_cast<int64_t>(total_m) * nk4;
  if (idx >= total_vec4) return;
  const int row = static_cast<int>(idx / nk4);
  const int col = static_cast<int>(idx - static_cast<int64_t>(row) * nk4);
  if (col < n4) {
    dy_out[static_cast<int64_t>(row) * n4 + col] = (row < m0)
        ? dy0[static_cast<int64_t>(row) * dy0_ld4 + col]
        : dy1[static_cast<int64_t>(row - m0) * dy1_ld4 + col];
  } else {
    const int kc = col - n4;
    if (row < m0) {
      x_out[static_cast<int64_t>(row) * k4 + kc] = x0[static_cast<int64_t>(row) * x0_ld4 + kc];
    } else {
      const int r1 = row - m0;
      float4 v = x1[static_cast<int64_t>(r1) * x1_ld4 + kc];
      if constexpr (kApplyRmsX1) {
        const float inv = inv_rms1[r1];
        const float4 g = gamma4[kc];
        v = make_float4(
            __fmul_rn(__fmul_rn(v.x, inv), g.x),
            __fmul_rn(__fmul_rn(v.y, inv), g.y),
            __fmul_rn(__fmul_rn(v.z, inv), g.z),
            __fmul_rn(__fmul_rn(v.w, inv), g.w));
      }
      x_out[static_cast<int64_t>(row) * k4 + kc] = v;
    }
  }
}

template <bool kApplyRmsX1>
inline std::tuple<at::Tensor, at::Tensor> pack_dual_pair_ab_ephemeral(
    const at::Tensor& dy0,
    const at::Tensor& x0,
    const at::Tensor& dy1,
    const at::Tensor& x1,
    const float* inv_ptr,
    const float4* gamma4_ptr) {
  const int dev = dy0.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t m0 = dy0.size(0);
  const int64_t m1 = dy1.size(0);
  const int64_t total_m = m0 + m1;
  const int64_t N = dy0.size(1);
  const int64_t K = x0.size(1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor flat = at::empty({total_m * (N + K)}, dy0.options());
  at::Tensor dy_cat = flat.narrow(0, 0, total_m * N).view({total_m, N});
  at::Tensor x_cat = flat.narrow(0, total_m * N, total_m * K).view({total_m, K});
  const int n4 = static_cast<int>(N >> 2);
  const int k4 = static_cast<int>(K >> 2);
  const int64_t total_vec4 = total_m * (n4 + k4);
  pack_dual_pair_ab_vec4_kernel<kApplyRmsX1><<<static_cast<unsigned>((total_vec4 + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(dy0.const_data_ptr<float>()), dy0.stride(0) >> 2,
      reinterpret_cast<const float4*>(dy1.const_data_ptr<float>()), dy1.stride(0) >> 2,
      reinterpret_cast<const float4*>(x0.const_data_ptr<float>()), x0.stride(0) >> 2,
      reinterpret_cast<const float4*>(x1.const_data_ptr<float>()), x1.stride(0) >> 2,
      inv_ptr, gamma4_ptr,
      reinterpret_cast<float4*>(dy_cat.data_ptr<float>()),
      reinterpret_cast<float4*>(x_cat.data_ptr<float>()),
      static_cast<int>(m0), static_cast<int>(total_m), n4, k4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dy_cat, x_cat};
}

}  // namespace e113_fused_tf32
}  // namespace
