#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <cooperative_groups.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <tuple>

#include "../unpadded_attention/cublaslt_tf32.cuh"

namespace {

namespace cg = cooperative_groups;

std::atomic<int> g_geo_mk2_mode{0};

struct GeoDualStreamState {
  std::mutex mtx;
  std::atomic<bool> initialized{false};
  at::cuda::CUDAStream node_stream = at::cuda::getDefaultCUDAStream();
  cudaEvent_t fork_ev = nullptr;
  cudaEvent_t join_ev = nullptr;
  cudaEvent_t ev_a = nullptr;

  void ensure_init(int dev) {
    if (initialized.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mtx);
    if (initialized.load(std::memory_order_relaxed)) return;
    const c10::cuda::CUDAGuard guard(dev);
    node_stream = at::cuda::getStreamFromPool(/*isHighPriority=*/true, dev);
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_a, cudaEventDisableTiming));
    initialized.store(true, std::memory_order_release);
  }
};

inline GeoDualStreamState& get_geo_dual_stream_state(int dev) {
  static GeoDualStreamState states[16];
  TORCH_CHECK(dev >= 0 && dev < 16, "Invalid CUDA device index");
  states[dev].ensure_init(dev);
  return states[dev];
}

void set_megakernel2_mode(int64_t mode) {
  g_geo_mk2_mode.store(static_cast<int>(mode), std::memory_order_relaxed);
}

int64_t get_megakernel2_mode() {
  return static_cast<int64_t>(g_geo_mk2_mode.load(std::memory_order_relaxed));
}

void bump_weight_cache_epoch() {
  if (g_geo_mk2_mode.load(std::memory_order_relaxed) == 2) {
    e113_lt::bump_fp16_weight_cache_epoch();
  }
}

constexpr int kWidth = 256;
constexpr int kBlocks = 15;
constexpr int kStackedWidth = kBlocks * kWidth;  // 3840
constexpr int kVec = 4;
constexpr int kVecPerRow = kWidth / kVec;        // 64
constexpr int kStackedVecPerRow = kStackedWidth / kVec;  // 960
constexpr int kLanes = 32;
constexpr int kWarps = 4;
constexpr int kGridX = kVecPerRow / kLanes;      // 2
constexpr int kGridY = 165;
constexpr int kRowStride = kWarps * kGridY;      // 660

__device__ __forceinline__ float silu_fwd(float x) {
  const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, c10::cuda::compat::exp(-x)));
  return __fmul_rn(x, sig);
}

__device__ __forceinline__ float silu_bwd(float g, float x) {
  const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, c10::cuda::compat::exp(-x)));
  const float slope = __fmaf_rn(x, __fsub_rn(1.0f, sig), 1.0f);
  return __fmul_rn(__fmul_rn(g, sig), slope);
}

__device__ __forceinline__ float4 sum_pair(float4 a, float4 b) {
  return make_float4(
      __fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
      __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float f4_amax(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ float4 warp_row_tree(float4 value, float4* shared) {
  const int index = threadIdx.y * kLanes + threadIdx.x;
  shared[index] = value;
  for (int offset = kWarps / 2; offset > 0; offset /= 2) {
    __syncthreads();
    if (threadIdx.y < offset) {
      value = sum_pair(value, shared[index + offset * kLanes]);
      shared[index] = value;
    }
  }
  return value;
}

__global__ void geometry_add_silu_forward_kernel(
    const float4* __restrict__ p_init_all,
    int block_idx,
    const float4* __restrict__ p_msg,
    int rows,
    float4* __restrict__ hidden,
    float4* __restrict__ preact) {
  const int total_vecs = rows * kVecPerRow;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int row = idx / kVecPerRow;
  const int vec = idx % kVecPerRow;
  const float4 a = p_init_all[static_cast<int64_t>(row) * kStackedVecPerRow + block_idx * kVecPerRow + vec];
  const float4 b = p_msg[idx];
  const float4 pre = sum_pair(a, b);
  preact[idx] = pre;
  hidden[idx] = make_float4(
      silu_fwd(pre.x), silu_fwd(pre.y), silu_fwd(pre.z), silu_fwd(pre.w));
}

__global__ void geometry_silu_bwd_scatter_partials_kernel(
    const float4* __restrict__ grad_hidden,
    const float4* __restrict__ preact,
    int block_idx,
    int rows,
    float4* __restrict__ dp_msg,
    float4* __restrict__ dp_init_all,
    float4* __restrict__ partials) {
  const int col = blockIdx.x * kLanes + threadIdx.x;  // 0..63
  const int first_row = blockIdx.y * kWarps + threadIdx.y;
  float4 acc[4]{};
  for (int base = first_row; base < rows; base += 4 * kRowStride) {
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
      const int row = base + group * kRowStride;
      if (row < rows) {
        const int64_t addr = static_cast<int64_t>(row) * kVecPerRow + col;
        const float4 g = grad_hidden[addr];
        const float4 x = preact[addr];
        const float4 dp = make_float4(
            silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
        dp_msg[addr] = dp;
        if (dp_init_all != nullptr) {
          dp_init_all[static_cast<int64_t>(row) * kStackedVecPerRow + block_idx * kVecPerRow + col] = dp;
        }
        acc[group] = sum_pair(acc[group], dp);
      }
    }
  }
  const float4 combined = sum_pair(sum_pair(sum_pair(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(combined, shared);
  if (threadIdx.y == 0) {
    partials[blockIdx.y * kVecPerRow + col] = reduced;
  }
}

__global__ void geometry_finish_dbias_kernel(
    const float4* __restrict__ partials,
    float4* __restrict__ dbias) {
  const int col = blockIdx.x * kLanes + threadIdx.x;  // 0..63
  float4 sum{};
  for (int part = threadIdx.y; part < kGridY; part += kWarps) {
    sum = sum_pair(sum, partials[part * kVecPerRow + col]);
  }
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(sum, shared);
  if (threadIdx.y == 0) {
    dbias[col] = reduced;
  }
}

bool aligned_fp32_2d(const at::Tensor& t, int64_t cols) {
  return t.is_cuda() && t.scalar_type() == at::kFloat && t.dim() == 2 &&
      t.size(1) == cols && t.is_contiguous() && !t.is_conj() && !t.is_neg() &&
      reinterpret_cast<uintptr_t>(t.const_data_ptr<float>()) % alignof(float4) == 0;
}

std::tuple<at::Tensor, at::Tensor> add_silu_forward(
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& p_msg) {
  TORCH_CHECK(0 <= block_idx && block_idx < kBlocks, "invalid geometry block_idx");
  TORCH_CHECK(aligned_fp32_2d(p_init_all, kStackedWidth) && aligned_fp32_2d(p_msg, kWidth) &&
              p_init_all.size(0) == p_msg.size(0) && p_init_all.device() == p_msg.device(),
              "invalid geometry forward operands");
  const c10::cuda::CUDAGuard guard(p_msg.device());
  const int64_t rows = p_msg.size(0);
  auto hidden = at::empty_like(p_msg);
  auto preact = at::empty_like(p_msg);
  if (rows == 0) {
    return {hidden, preact};
  }
  const int total_vecs = static_cast<int>(rows * kVecPerRow);
  constexpr int kThreads = 256;
  const int blocks = (total_vecs + kThreads - 1) / kThreads;
  const auto stream = at::cuda::getCurrentCUDAStream(p_msg.get_device());
  geometry_add_silu_forward_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const float4*>(p_init_all.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      reinterpret_cast<const float4*>(p_msg.const_data_ptr<float>()),
      static_cast<int>(rows),
      reinterpret_cast<float4*>(hidden.data_ptr<float>()),
      reinterpret_cast<float4*>(preact.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {hidden, preact};
}

__global__ __launch_bounds__(256) void geometry_silu_bwd_scatter_singlepass_kernel(
    const float4* __restrict__ grad_hidden,
    const float4* __restrict__ preact,
    int block_idx,
    int rows,
    float4* __restrict__ dp_msg,
    float4* __restrict__ dp_init_all,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
    uint32_t* __restrict__ retire_cnt) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 4) {
    const int64_t addr = static_cast<int64_t>(r) * kVecPerRow + tx;
    const float4 g = grad_hidden[addr];
    const float4 x = preact[addr];
    const float4 dp = make_float4(
        silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
    dp_msg[addr] = dp;
    if (dp_init_all != nullptr) {
      dp_init_all[static_cast<int64_t>(r) * kStackedVecPerRow + block_idx * kVecPerRow + tx] = dp;
    }
    acc = sum_pair(acc, dp);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(bid) * 64 + tx] =
        sum_pair(sum_pair(smem[0][tx], smem[1][tx]), sum_pair(smem[2][tx], smem[3][tx]));
    __threadfence();
  }
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dbias4, retire_cnt);
}

__global__ __launch_bounds__(256) void geometry_col_sum_w256_singlepass_kernel(
    const float4* __restrict__ src4,
    int rows,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
    uint32_t* __restrict__ retire_cnt) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int tid = ty * 64 + tx;
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 4) {
    acc = sum_pair(acc, src4[static_cast<int64_t>(r) * 64 + tx]);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    partials4[static_cast<int64_t>(bid) * 64 + tx] =
        sum_pair(sum_pair(smem[0][tx], smem[1][tx]), sum_pair(smem[2][tx], smem[3][tx]));
    __threadfence();
  }
  e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dbias4, retire_cnt);
}

__global__ __launch_bounds__(256) void geometry_silu_bwd_scatter_atomic_kernel(
    const float4* __restrict__ grad_hidden,
    const float4* __restrict__ preact,
    int block_idx,
    int rows,
    float4* __restrict__ dp_msg,
    float4* __restrict__ dp_init_all,
    float* __restrict__ dbias_out) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 4) {
    const int64_t addr = static_cast<int64_t>(r) * kVecPerRow + tx;
    const float4 g = grad_hidden[addr];
    const float4 x = preact[addr];
    const float4 dp = make_float4(
        silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
    dp_msg[addr] = dp;
    if (dp_init_all != nullptr) {
      dp_init_all[static_cast<int64_t>(r) * kStackedVecPerRow + block_idx * kVecPerRow + tx] = dp;
    }
    acc = sum_pair(acc, dp);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && r_begin < r_end) {
    const float4 s = sum_pair(sum_pair(smem[0][tx], smem[1][tx]), sum_pair(smem[2][tx], smem[3][tx]));
    e113_lt::f4_atomic_add(dbias_out, tx, s);
  }
}

__global__ __launch_bounds__(256) void geometry_col_sum_w256_atomic_kernel(
    const float4* __restrict__ src4,
    int rows,
    float* __restrict__ dbias_out) {
  const int tx = threadIdx.x;  // 0..63
  const int ty = threadIdx.y;  // 0..3
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = min(rows, bid * rows_per_cta);
  const int r_end = min(rows, r_begin + rows_per_cta);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = r_begin + ty; r < r_end; r += 4) {
    acc = sum_pair(acc, src4[static_cast<int64_t>(r) * 64 + tx]);
  }
  __shared__ float4 smem[4][64];
  smem[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && r_begin < r_end) {
    const float4 s = sum_pair(sum_pair(smem[0][tx], smem[1][tx]), sum_pair(smem[2][tx], smem[3][tx]));
    e113_lt::f4_atomic_add(dbias_out, tx, s);
  }
}

at::Tensor geo_col_sum_w256(const at::Tensor& g) {
  const int64_t rows = g.size(0);
  if (rows == 0) return at::zeros({kWidth}, g.options());
  const int mk2 = g_geo_mk2_mode.load(std::memory_order_relaxed);
  if (!aligned_fp32_2d(g, kWidth) || mk2 < 1) {
    return g.sum(0);
  }
  if (mk2 == 1) {
    return e113_fused_tf32::col_sum_fp64_singlepass(g);
  }
  const int dev = g.get_device();
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  auto out = at::empty({kWidth}, g.options());
  auto& arena = e113_lt::get_dev_arena(dev);
  const int num_ctas = std::min<int>(
      static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
      std::max<int>(1, static_cast<int>((rows + 15) / 16)));
  geometry_col_sum_w256_singlepass_kernel<<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
      reinterpret_cast<const float4*>(g.const_data_ptr<float>()),
      static_cast<int>(rows),
      arena.get_stream_partials_ptr(dev, stream.stream()),
      reinterpret_cast<float4*>(out.mutable_data_ptr<float>()),
      arena.alloc_retire_slot());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<at::Tensor, at::Tensor> silu_backward_scatter_dbias(
    const at::Tensor& grad_hidden,
    const at::Tensor& preact,
    const at::Tensor& dp_init_all,
    int64_t block_idx) {
  TORCH_CHECK(0 <= block_idx && block_idx < kBlocks, "invalid geometry block_idx");
  TORCH_CHECK(aligned_fp32_2d(preact, kWidth), "invalid geometry preact");
  const int dev = preact.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto grad_contig = grad_hidden.contiguous();
  const int64_t rows = preact.size(0);
  TORCH_CHECK(aligned_fp32_2d(grad_contig, kWidth) && grad_contig.size(0) == rows,
              "invalid geometry grad_hidden");
  float4* dp_init_ptr = nullptr;
  if (dp_init_all.defined() && dp_init_all.numel() > 0) {
    TORCH_CHECK(aligned_fp32_2d(dp_init_all, kStackedWidth) && dp_init_all.size(0) == rows &&
                dp_init_all.device() == preact.device(),
                "invalid dp_init_all buffer");
    dp_init_ptr = reinterpret_cast<float4*>(dp_init_all.data_ptr<float>());
  }
  auto dp_msg = at::empty_like(preact);
  if (rows == 0) {
    return {dp_msg, at::zeros({kWidth}, preact.options())};
  }
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  const int mk2 = g_geo_mk2_mode.load(std::memory_order_relaxed);
  if (mk2 >= 2 && e113_lt::tf32_enabled()) {
    auto dbias = at::empty({kWidth}, preact.options());
    auto& arena = e113_lt::get_dev_arena(dev);
    const int num_ctas = std::min<int>(
        static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas),
        std::max<int>(1, static_cast<int>((rows + 15) / 16)));
    geometry_silu_bwd_scatter_singlepass_kernel<<<static_cast<unsigned>(num_ctas), dim3(64, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(grad_contig.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(preact.const_data_ptr<float>()),
        static_cast<int>(block_idx),
        static_cast<int>(rows),
        reinterpret_cast<float4*>(dp_msg.data_ptr<float>()),
        dp_init_ptr,
        arena.get_stream_partials_ptr(dev, stream.stream()),
        reinterpret_cast<float4*>(dbias.data_ptr<float>()),
        arena.alloc_retire_slot());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dp_msg, dbias};
  }
  auto partials = at::empty({kGridY, kWidth}, preact.options());
  auto dbias = at::empty({kWidth}, preact.options());
  const dim3 block(kLanes, kWarps);
  geometry_silu_bwd_scatter_partials_kernel<<<dim3(kGridX, kGridY), block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_contig.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(preact.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      static_cast<int>(rows),
      reinterpret_cast<float4*>(dp_msg.data_ptr<float>()),
      dp_init_ptr,
      reinterpret_cast<float4*>(partials.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  geometry_finish_dbias_kernel<<<kGridX, block, 0, stream>>>(
      reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
      reinterpret_cast<float4*>(dbias.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dp_msg, dbias};
}

__global__ void geometry_silu_bwd_scatter_only_kernel(
    const float4* __restrict__ grad_hidden,
    const float4* __restrict__ preact,
    int block_idx,
    int total_vecs,
    float4* __restrict__ dp_msg,
    float4* __restrict__ dp_init_all) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const float4 g = grad_hidden[idx];
  const float4 x = preact[idx];
  const float4 dp = make_float4(
      silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
  dp_msg[idx] = dp;
  if (dp_init_all != nullptr) {
    const int row = idx / kVecPerRow;
    const int col = idx % kVecPerRow;
    dp_init_all[static_cast<int64_t>(row) * kStackedVecPerRow + block_idx * kVecPerRow + col] = dp;
  }
}

at::Tensor silu_backward_scatter_only(
    const at::Tensor& grad_hidden,
    const at::Tensor& preact,
    const at::Tensor& dp_init_all,
    int64_t block_idx) {
  TORCH_CHECK(0 <= block_idx && block_idx < kBlocks, "invalid geometry block_idx");
  TORCH_CHECK(aligned_fp32_2d(preact, kWidth), "invalid geometry preact");
  const c10::cuda::CUDAGuard guard(preact.device());
  auto grad_contig = grad_hidden.contiguous();
  const int64_t rows = preact.size(0);
  TORCH_CHECK(aligned_fp32_2d(grad_contig, kWidth) && grad_contig.size(0) == rows,
              "invalid geometry grad_hidden");
  float4* dp_init_ptr = nullptr;
  if (dp_init_all.defined() && dp_init_all.numel() > 0) {
    TORCH_CHECK(aligned_fp32_2d(dp_init_all, kStackedWidth) && dp_init_all.size(0) == rows &&
                dp_init_all.device() == preact.device(),
                "invalid dp_init_all buffer");
    dp_init_ptr = reinterpret_cast<float4*>(dp_init_all.data_ptr<float>());
  }
  auto dp_msg = at::empty_like(preact);
  if (rows == 0) return dp_msg;
  const int total_vecs = static_cast<int>(rows * kVecPerRow);
  constexpr int kThreads = 256;
  const int blocks = (total_vecs + kThreads - 1) / kThreads;
  const auto stream = at::cuda::getCurrentCUDAStream(preact.get_device());
  geometry_silu_bwd_scatter_only_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_contig.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(preact.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      total_vecs,
      reinterpret_cast<float4*>(dp_msg.data_ptr<float>()),
      dp_init_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dp_msg;
}

void lt_fwd_out(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias_opt,
    at::Tensor out) {
  if (e113_lt::tf32_enabled()) {
    if (e113_lt::lt_linear_fwd_out_impl(x, w, bias_opt, c10::nullopt, out)) {
      return;
    }
  }
  if (bias_opt.has_value() && bias_opt->defined()) {
    at::addmm_out(out, *bias_opt, x, w.t());
  } else {
    at::mm_out(out, x, w.t());
  }
}

at::Tensor lt_bwd_dx(const at::Tensor& dy, const at::Tensor& w) {
  return e113_lt::lt_linear_bwd_dx(dy, w);
}

void lt_bwd_dw_out(const at::Tensor& dy, const at::Tensor& x, at::Tensor dw_out) {
  if (e113_lt::tf32_enabled()) {
    if (e113_lt::lt_linear_bwd_dw_db_out_impl(dy, x, dw_out, nullptr)) {
      return;
    }
  }
  at::mm_out(dw_out, dy.t(), x);
}

std::tuple<at::Tensor, at::Tensor> lt_bwd_dw_db(const at::Tensor& dy, const at::Tensor& x) {
  return e113_lt::lt_linear_bwd_dw_db(
      dy, x, true, true, [](const at::Tensor& g) { return g.sum(0); });
}

// =============================================================================
// Megakernel #2 Single-Pass Delayed-Scale + Direct-FP16-GEMM Geometry Operators
// =============================================================================
const void* const kGeoInitAnchor = reinterpret_cast<const void*>(0xE1136E01ULL);
constexpr uint32_t kRoleGeoWInit = 0u;
constexpr uint32_t kRoleGeoInitial = 1u;
constexpr uint32_t kRoleGeoDpInitAll = 10u;

constexpr uint32_t kRoleGeoMsg = 1u;
constexpr uint32_t kRoleGeoPMsg = 2u;
constexpr uint32_t kRoleGeoPre = 3u;
constexpr uint32_t kRoleGeoHid = 4u;
constexpr uint32_t kRoleGeoDy = 10u;
constexpr uint32_t kRoleGeoGHid = 11u;
constexpr uint32_t kRoleGeoDpMsg = 12u;

inline e113_lt::ScaledFp16Ref pack_geo_w_init_stacked(const at::Tensor& w_init_stacked, bool repack) {
  static std::mutex mtx;
  static at::Tensor cached_w_fp16[16];
  const int dev = w_init_stacked.get_device();
  const int64_t N = w_init_stacked.size(0);
  const int64_t K = w_init_stacked.size(1);
  auto slot = e113_lt::get_delayed_slot(dev, kGeoInitAnchor, kRoleGeoWInit);
  at::Tensor w_fp16;
  {
    std::lock_guard<std::mutex> lk(mtx);
    if (!cached_w_fp16[dev].defined() || cached_w_fp16[dev].size(0) != N || cached_w_fp16[dev].size(1) != K) {
      const c10::cuda::CUDAGuard guard(dev);
      cached_w_fp16[dev] = at::empty({N, K}, w_init_stacked.options().dtype(at::kHalf));
      repack = true;
    }
    w_fp16 = cached_w_fp16[dev];
  }
  if (repack) {
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    const int vec_cols = static_cast<int>(K >> 2);
    e113_lt::ensure_delayed_slot_init_fp32(
        dev, slot, w_init_stacked.const_data_ptr<float>(), static_cast<int>(N), vec_cols, vec_cols, stream);
    const int64_t total4 = N * vec_cols;
    const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total4 + 511) / 512)));
    e113_lt::pack_weight_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(w_init_stacked.const_data_ptr<float>()),
        reinterpret_cast<uint2*>(w_fp16.data_ptr()),
        slot.d_slot,
        static_cast<int>(N),
        vec_cols,
        vec_cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return e113_lt::ScaledFp16Ref{w_fp16.const_data_ptr(), N, K, K, slot.d_inv_s()};
}

__global__ __launch_bounds__(256) void init_geo_add_silu_fwd_slots_kernel(
    const float4* __restrict__ p_init_all4,
    int block_idx,
    const uint2* __restrict__ p_msg_fp16x4,
    const float* __restrict__ d_inv_s_pmsg,
    int rows,
    uint32_t* __restrict__ g_max_pre,
    uint32_t* __restrict__ g_max_hid,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pre,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_hid) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_pmsg = *d_inv_s_pmsg;
  float max_pre = 0.0f;
  float max_hid = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < rows; r += static_cast<int>(gridDim.x) * 4) {
    const int64_t off = static_cast<int64_t>(r) * 64 + tx;
    const float4 a = p_init_all4[static_cast<int64_t>(r) * kStackedVecPerRow + block_idx * 64 + tx];
    const float4 b = e113_lt::unpack_fp16x4_to_f4_scaled(p_msg_fp16x4[off], inv_pmsg);
    const float4 pre = sum_pair(a, b);
    const float4 hid = make_float4(silu_fwd(pre.x), silu_fwd(pre.y), silu_fwd(pre.z), silu_fwd(pre.w));
    max_pre = fmaxf(max_pre, f4_amax(pre));
    max_hid = fmaxf(max_hid, f4_amax(hid));
  }
  for (int d = 16; d > 0; d >>= 1) {
    max_pre = fmaxf(max_pre, __shfl_xor_sync(0xffffffffu, max_pre, d));
    max_hid = fmaxf(max_hid, __shfl_xor_sync(0xffffffffu, max_hid, d));
  }
  __shared__ float sPre[8], sHid[8];
  if ((tid & 31) == 0) {
    sPre[tid >> 5] = max_pre;
    sHid[tid >> 5] = max_hid;
  }
  __syncthreads();
  if (tid < 8) {
    float mp = sPre[tid], mh = sHid[tid];
    for (int d = 4; d > 0; d >>= 1) {
      mp = fmaxf(mp, __shfl_xor_sync(0xffu, mp, d));
      mh = fmaxf(mh, __shfl_xor_sync(0xffu, mh, d));
    }
    if (tid == 0) {
      if (mp > 0.0f && isfinite(mp)) atomicMax(g_max_pre, __float_as_uint(mp));
      if (mh > 0.0f && isfinite(mh)) atomicMax(g_max_hid, __float_as_uint(mh));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bp = *g_max_pre;
        const uint32_t bh = *g_max_hid;
        float sc_p = 1.0f, inv_p = 1.0f, sc_h = 1.0f, inv_h = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bp), sc_p, inv_p);
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bh), sc_h, inv_h);
        slot_pre->scale = sc_p; slot_pre->inv_scale = inv_p; slot_pre->next_amax_bits = bp; slot_pre->initialized = 1u;
        slot_hid->scale = sc_h; slot_hid->inv_scale = inv_h; slot_hid->next_amax_bits = bh; slot_hid->initialized = 1u;
        *g_max_pre = 0u;
        *g_max_hid = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

// Single-pass non-cooperative Geometry Add + SiLU Forward (reads 2-byte p_msg_fp16 ONCE, 0 grid.sync()!)
__global__ __launch_bounds__(256) void geo_add_silu_fwd_delayed_fp16_kernel(
    const float4* __restrict__ p_init_all4,
    int block_idx,
    const uint2* __restrict__ p_msg_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pmsg,
    uint2* __restrict__ preact_fp16x4,
    uint2* __restrict__ hidden_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_pre,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_hid,
    const float* __restrict__ w2_inv_s,
    float* __restrict__ out_alpha_w2,
    int rows) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_pmsg = slot_pmsg->inv_scale;
  const float sc_pre = slot_pre->scale;
  const float sc_hid = slot_hid->scale;

  if (blockIdx.x == 0 && tid == 0 && out_alpha_w2 != nullptr && w2_inv_s != nullptr) {
    *out_alpha_w2 = slot_hid->inv_scale * (*w2_inv_s);
  }

  float max_pm = 0.0f;
  float max_pre = 0.0f;
  float max_hid = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < rows; r += static_cast<int>(gridDim.x) * 4) {
    const int64_t off = static_cast<int64_t>(r) * 64 + tx;
    const float4 a = p_init_all4[static_cast<int64_t>(r) * kStackedVecPerRow + block_idx * 64 + tx];
    const float4 b = e113_lt::unpack_fp16x4_to_f4_scaled(p_msg_fp16x4[off], inv_pmsg);
    const float4 pre = sum_pair(a, b);
    const float4 hid = make_float4(silu_fwd(pre.x), silu_fwd(pre.y), silu_fwd(pre.z), silu_fwd(pre.w));
    max_pm = fmaxf(max_pm, f4_amax(b));
    max_pre = fmaxf(max_pre, f4_amax(pre));
    max_hid = fmaxf(max_hid, f4_amax(hid));
    preact_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(pre, sc_pre);
    hidden_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(hid, sc_hid);
  }
  e113_lt::reduce_cta_amax_256(tid, max_pm, &slot_pmsg->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_pre, &slot_pre->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_hid, &slot_hid->next_amax_bits);
}

__global__ __launch_bounds__(256) void init_geo_silu_bwd_slot_kernel(
    const uint2* __restrict__ grad_hidden_fp16x4,
    const float* __restrict__ d_inv_s_ghid,
    const uint2* __restrict__ preact_fp16x4,
    const float* __restrict__ d_inv_s_pre,
    int rows,
    uint32_t* __restrict__ g_max_dp,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp) {
  const int tid = threadIdx.x;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_gh = *d_inv_s_ghid;
  const float inv_pre = *d_inv_s_pre;
  float local_max = 0.0f;
  for (int r = static_cast<int>(blockIdx.x) * 4 + ty; r < rows; r += static_cast<int>(gridDim.x) * 4) {
    const int64_t off = static_cast<int64_t>(r) * 64 + tx;
    const float4 g = e113_lt::unpack_fp16x4_to_f4_scaled(grad_hidden_fp16x4[off], inv_gh);
    const float4 x = e113_lt::unpack_fp16x4_to_f4_scaled(preact_fp16x4[off], inv_pre);
    const float4 dp = make_float4(silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
    local_max = fmaxf(local_max, f4_amax(dp));
  }
  for (int d = 16; d > 0; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_dp, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_dp;
        float sc = 1.0f, inv_sc = 1.0f;
        e113_lt::compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot_dp->scale = sc; slot_dp->inv_scale = inv_sc; slot_dp->next_amax_bits = bits; slot_dp->initialized = 1u;
        *g_max_dp = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

// Single-pass non-cooperative Geometry SiLU Backward + Scatter + FP32 dBias1 (reads 2-byte grad_hidden_fp16 ONCE!)
__global__ __launch_bounds__(256) void geo_silu_bwd_scatter_delayed_fp16_kernel(
    const uint2* __restrict__ grad_hidden_fp16x4,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_ghid,
    const uint2* __restrict__ preact_fp16x4,
    const float* __restrict__ d_inv_s_pre,
    int block_idx,
    int rows,
    uint2* __restrict__ dp_msg_fp16x4,
    float4* __restrict__ dp_init_all4,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
    uint32_t* __restrict__ retire_cnt,
    e113_lt::DeviceDelayedSlot* __restrict__ slot_dp,
    const float* __restrict__ partner_inv_s0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;
  const int tx = tid & 63;
  const int ty = tid >> 6;
  const float inv_gh = slot_ghid->inv_scale;
  const float inv_pre = *d_inv_s_pre;
  const float sc_dp = slot_dp->scale;
  const float inv_dp = slot_dp->inv_scale;

  if (bid == 0 && tid == 0) {
    if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) *out_alpha0 = inv_dp * (*partner_inv_s0);
    if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) *out_alpha1 = inv_dp * (*partner_inv_s1);
  }

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float max_gh = 0.0f;
  float max_dp = 0.0f;
  for (int r = r_begin + ty; r < r_end; r += 4) {
    const int64_t off = static_cast<int64_t>(r) * 64 + tx;
    const float4 g = e113_lt::unpack_fp16x4_to_f4_scaled(grad_hidden_fp16x4[off], inv_gh);
    const float4 x = e113_lt::unpack_fp16x4_to_f4_scaled(preact_fp16x4[off], inv_pre);
    const float4 dp = make_float4(
        silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
    if (dp_init_all4 != nullptr) {
      dp_init_all4[static_cast<int64_t>(r) * kStackedVecPerRow + block_idx * 64 + tx] = dp;
    }
    dp_msg_fp16x4[off] = e113_lt::pack_f4_to_fp16x4_scaled(dp, sc_dp);
    max_gh = fmaxf(max_gh, f4_amax(g));
    max_dp = fmaxf(max_dp, f4_amax(dp));
    if (dbias4 != nullptr) {
      acc = sum_pair(acc, dp);
    }
  }

  if (dbias4 != nullptr) {
    __shared__ float4 smem[4][64];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(bid) * 64 + tx] =
          sum_pair(sum_pair(smem[0][tx], smem[1][tx]), sum_pair(smem[2][tx], smem[3][tx]));
      __threadfence();
    }
  }

  e113_lt::reduce_cta_amax_256(tid, max_gh, &slot_ghid->next_amax_bits);
  __syncthreads();
  e113_lt::reduce_cta_amax_256(tid, max_dp, &slot_dp->next_amax_bits);
  if (dbias4 != nullptr) {
    e113_lt::finish_colsum_partials_if_last_cta(tid, gridDim.x, 64, partials4, dbias4, retire_cnt);
  }
}

std::tuple<at::Tensor, at::Tensor> mk2_init_fwd_out(
    const at::Tensor& initial,
    const at::Tensor& w_init_stacked,
    const at::Tensor& b_stacked,
    at::Tensor p_out) {
  const int mk2 = g_geo_mk2_mode.load(std::memory_order_relaxed);
  if (mk2 == 2 && e113_lt::tf32_enabled()) {
    const int dev = initial.get_device();
    auto w_ref = pack_geo_w_init_stacked(w_init_stacked, /*repack=*/true);
    const float* d_alpha = nullptr;
    auto [init_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
        initial, /*need_dbias=*/false, kGeoInitAnchor, kRoleGeoInitial, w_ref.d_inv_s, &d_alpha);
    (void)unused_db;
    TORCH_CHECK(
        e113_lt::lt_fp16_gemm_fwd_fp32_out_impl(dev, init_fp16.ref(), w_ref, b_stacked, c10::nullopt, p_out, d_alpha),
        "mk2_init_fwd_out fp16 failed");
    return {init_fp16.data, init_fp16.inv_s};
  }
  lt_fwd_out(initial, w_init_stacked, b_stacked, p_out);
  return {initial, at::Tensor()};
}

at::Tensor mk2_init_bwd(
    const at::Tensor& dp_init_all,
    const at::Tensor& initial_saved,
    const c10::optional<at::Tensor>& initial_inv_s_opt,
    const at::Tensor& w_init_stacked,
    bool need_grad_initial,
    at::Tensor dw_init_out) {
  if (initial_inv_s_opt.has_value() && initial_inv_s_opt->defined() && e113_lt::tf32_enabled()) {
    const int dev = dp_init_all.get_device();
    auto w_ref = pack_geo_w_init_stacked(w_init_stacked, /*repack=*/false);
    e113_lt::ScaledFp16Ref init_ref{
        initial_saved.const_data_ptr(),
        initial_saved.size(0),
        initial_saved.size(1),
        initial_saved.stride(0),
        initial_inv_s_opt->const_data_ptr<float>()};
    const float* d_alpha_dx = nullptr;
    const float* d_alpha_dw = nullptr;
    auto [dp_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
        dp_init_all, /*need_dbias=*/false, kGeoInitAnchor, kRoleGeoDpInitAll,
        w_ref.d_inv_s, &d_alpha_dx, init_ref.d_inv_s, &d_alpha_dw);
    (void)unused_db;
    at::Tensor grad_initial = need_grad_initial
        ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_fp16.ref(), w_ref, c10::nullopt, d_alpha_dx)
        : at::Tensor();
    TORCH_CHECK(
        e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, dp_fp16.ref(), init_ref, dw_init_out, false, d_alpha_dw),
        "mk2_init_bwd fp16 dW failed");
    return grad_initial;
  }
  if (g_geo_mk2_mode.load(std::memory_order_relaxed) == 1 && e113_lt::tf32_enabled()) {
    const int dev = dp_init_all.get_device();
    const c10::cuda::CUDAGuard guard(dev);
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_geo_dual_stream_state(dev);
    if (need_grad_initial) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      {
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
        e113_fused_tf32::record_stream_safe(dp_init_all, ds.node_stream);
        e113_fused_tf32::record_stream_safe(initial_saved, ds.node_stream);
        e113_fused_tf32::record_stream_safe(dw_init_out, ds.node_stream);
        lt_bwd_dw_out(dp_init_all, initial_saved, dw_init_out);
      }
      at::Tensor grad_initial = lt_bwd_dx(dp_init_all, w_init_stacked);
      C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_current_stream_safe(dw_init_out);
      return grad_initial;
    }
    C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
    C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
    lt_bwd_dw_out(dp_init_all, initial_saved, dw_init_out);
    return at::Tensor();
  }
  at::Tensor grad_initial = need_grad_initial ? lt_bwd_dx(dp_init_all, w_init_stacked) : at::Tensor();
  lt_bwd_dw_out(dp_init_all, initial_saved, dw_init_out);
  return grad_initial;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> mk2_block_fwd(
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& messages,
    const at::Tensor& w_first,
    const at::Tensor& w_second,
    const at::Tensor& b_second) {
  const int dev = messages.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int mk2 = g_geo_mk2_mode.load(std::memory_order_relaxed);
  auto w_msg = w_first.narrow(1, kWidth, kWidth);

  if (mk2 == 2 && e113_lt::tf32_enabled()) {
    const int64_t rows = messages.size(0);
    const void* anchor = w_second.const_data_ptr<float>();
    auto w_msg_ref = e113_lt::get_cached_fp16_weight(w_msg);
    auto w_sec_ref = e113_lt::get_cached_fp16_weight(w_second);
    auto slot_pmsg = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoPMsg);
    auto slot_pre = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoPre);
    auto slot_hid = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoHid);

    const float* d_alpha_msg = nullptr;
    auto [msg_fp16, unused_db] = e113_lt::pack_fp32_to_scaled_fp16(
        messages, /*need_dbias=*/false, anchor, kRoleGeoMsg,
        w_msg_ref.d_inv_s, &d_alpha_msg, nullptr, nullptr, slot_pmsg.scale_if_warm());
    (void)unused_db;
    auto p_msg_fp16 = e113_lt::lt_fp16_gemm_fwd_scaled_fp16(
        dev, msg_fp16.ref(), w_msg_ref, anchor, kRoleGeoPMsg, d_alpha_msg);

    auto preact_fp16 = at::empty({rows, kWidth}, messages.options().dtype(at::kHalf));
    auto hidden_fp16 = at::empty({rows, kWidth}, messages.options().dtype(at::kHalf));
    auto& arena = e113_lt::get_dev_arena(dev);
    float* d_alpha_w2 = arena.alloc_scalar();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    if (rows > 0) {
      const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      if (!slot_pre.is_warm() || !slot_hid.is_warm()) {
        init_geo_add_silu_fwd_slots_kernel<<<static_cast<unsigned>(std::min<int>(blocks, 256)), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(p_init_all.const_data_ptr<float>()),
            static_cast<int>(block_idx),
            reinterpret_cast<const uint2*>(p_msg_fp16.data.const_data_ptr()),
            slot_pmsg.d_inv_s(),
            static_cast<int>(rows),
            arena.alloc_amax_slot(),
            arena.alloc_amax_slot(),
            arena.alloc_retire_slot(),
            slot_pre.d_slot,
            slot_hid.d_slot);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        *slot_pre.host_init_ptr = true;
        *slot_hid.host_init_ptr = true;
      }
      geo_add_silu_fwd_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const float4*>(p_init_all.const_data_ptr<float>()),
          static_cast<int>(block_idx),
          reinterpret_cast<const uint2*>(p_msg_fp16.data.const_data_ptr()),
          slot_pmsg.d_slot,
          reinterpret_cast<uint2*>(preact_fp16.data_ptr()),
          reinterpret_cast<uint2*>(hidden_fp16.data_ptr()),
          slot_pre.d_slot,
          slot_hid.d_slot,
          w_sec_ref.d_inv_s,
          d_alpha_w2,
          static_cast<int>(rows));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      e113_lt::ensure_delayed_slot_init_fp32(dev, slot_pre, nullptr, 0, 64, 64, stream);
      e113_lt::ensure_delayed_slot_init_fp32(dev, slot_hid, nullptr, 0, 64, 64, stream);
    }
    p_msg_fp16 = e113_lt::ScaledFp16Buf{};
    e113_lt::ScaledFp16Ref hid_ref{hidden_fp16.const_data_ptr(), rows, kWidth, kWidth, slot_hid.d_inv_s()};
    auto out = e113_lt::lt_fp16_gemm_fwd_fp32(dev, hid_ref, w_sec_ref, b_second, c10::nullopt, d_alpha_w2);
    return {out, msg_fp16.data, msg_fp16.inv_s, preact_fp16, hidden_fp16, slot_pre.inv_s_view};
  }

  if (mk2 == 1 && e113_lt::tf32_enabled()) {
    auto [preact, hidden] = e113_fused_tf32::geo_wmsg_add_silu_fwd(
        messages, w_msg, p_init_all, block_idx, /*ephemeral_hidden=*/false);
    auto out = e113_lt::lt_linear_fwd(hidden, w_second, b_second);
    return {out, messages, at::Tensor(), preact, hidden, at::Tensor()};
  }

  auto p_msg = at::empty_like(messages);
  lt_fwd_out(messages, w_msg, c10::nullopt, p_msg);
  auto [hidden, preact] = add_silu_forward(p_init_all, block_idx, p_msg);
  p_msg = at::Tensor();
  auto out = e113_lt::lt_linear_fwd(hidden, w_second, b_second);
  return {out, messages, at::Tensor(), preact, hidden, at::Tensor()};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mk2_block_bwd(
    const at::Tensor& grad_out,
    const at::Tensor& msg_saved,
    const c10::optional<at::Tensor>& msg_inv_s_opt,
    const at::Tensor& preact_saved,
    const at::Tensor& hidden_saved,
    const c10::optional<at::Tensor>& scales_opt,
    const at::Tensor& w_first,
    const at::Tensor& w_second,
    const at::Tensor& dp_init_all,
    at::Tensor dw_msg_out,
    int64_t block_idx,
    bool need_grad_msg,
    bool need_db1,
    bool need_dw2,
    bool need_db2) {
  const int dev = grad_out.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto dy_c = grad_out.contiguous();
  auto w_msg = w_first.narrow(1, kWidth, kWidth);

  if (msg_inv_s_opt.has_value() && msg_inv_s_opt->defined() &&
      scales_opt.has_value() && scales_opt->defined() && e113_lt::tf32_enabled()) {
    const int64_t rows = dy_c.size(0);
    const void* anchor = w_second.const_data_ptr<float>();
    auto w_sec_ref = e113_lt::get_cached_fp16_weight(w_second);
    auto w_msg_ref = e113_lt::get_cached_fp16_weight(w_msg);
    auto slot_pre = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoPre);
    auto slot_hid = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoHid);
    auto slot_ghid = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoGHid);
    auto slot_dp = e113_lt::get_delayed_slot(dev, anchor, kRoleGeoDpMsg);

    e113_lt::ScaledFp16Ref hid_ref{hidden_saved.const_data_ptr(), rows, kWidth, kWidth, slot_hid.d_inv_s()};
    const float* d_alpha_dx2 = nullptr;
    const float* d_alpha_dw2 = nullptr;
    auto [dy_fp16, db2] = e113_lt::pack_fp32_to_scaled_fp16(
        dy_c, need_db2, anchor, kRoleGeoDy,
        w_sec_ref.d_inv_s, &d_alpha_dx2, hid_ref.d_inv_s, &d_alpha_dw2, slot_ghid.scale_if_warm());
    auto grad_hidden_fp16 = e113_lt::lt_fp16_gemm_bwd_dx_scaled_fp16(
        dev, dy_fp16.ref(), w_sec_ref, anchor, kRoleGeoGHid, d_alpha_dx2);
    at::Tensor dw2 = need_dw2
        ? e113_lt::lt_fp16_gemm_bwd_dw_fp32(dev, dy_fp16.ref(), hid_ref, d_alpha_dw2)
        : at::Tensor();
    dy_fp16 = e113_lt::ScaledFp16Buf{};

    auto dp_msg_fp16 = at::empty({rows, kWidth}, dy_c.options().dtype(at::kHalf));
    at::Tensor db1 = need_db1 ? at::zeros({kWidth}, dy_c.options()) : at::Tensor();
    auto& arena = e113_lt::get_dev_arena(dev);
    float* d_alpha_dx1 = arena.alloc_scalar();
    float* d_alpha_dw1 = arena.alloc_scalar();
    e113_lt::ScaledFp16Ref msg_ref{
        msg_saved.const_data_ptr(), rows, kWidth, kWidth, msg_inv_s_opt->const_data_ptr<float>()};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    if (rows > 0) {
      const int max_blocks = need_db1 ? static_cast<int>(e113_lt::DevFp16Arena::kMaxColSumCtas) : 512;
      const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((rows + 15) / 16)));
      if (!slot_dp.is_warm()) {
        init_geo_silu_bwd_slot_kernel<<<static_cast<unsigned>(std::min<int>(blocks, 256)), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(grad_hidden_fp16.data.const_data_ptr()),
            slot_ghid.d_inv_s(),
            reinterpret_cast<const uint2*>(preact_saved.const_data_ptr()),
            slot_pre.d_inv_s(),
            static_cast<int>(rows),
            arena.alloc_amax_slot(),
            arena.alloc_retire_slot(),
            slot_dp.d_slot);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        *slot_dp.host_init_ptr = true;
      }
      geo_silu_bwd_scatter_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
          reinterpret_cast<const uint2*>(grad_hidden_fp16.data.const_data_ptr()),
          slot_ghid.d_slot,
          reinterpret_cast<const uint2*>(preact_saved.const_data_ptr()),
          slot_pre.d_inv_s(),
          static_cast<int>(block_idx),
          static_cast<int>(rows),
          reinterpret_cast<uint2*>(dp_msg_fp16.data_ptr()),
          (dp_init_all.defined() && dp_init_all.numel() > 0)
              ? reinterpret_cast<float4*>(dp_init_all.data_ptr<float>())
              : nullptr,
          need_db1 ? arena.partials_ptr() : nullptr,
          need_db1 ? reinterpret_cast<float4*>(db1.data_ptr<float>()) : nullptr,
          need_db1 ? arena.alloc_retire_slot() : nullptr,
          slot_dp.d_slot,
          w_msg_ref.d_inv_s,
          d_alpha_dx1,
          msg_ref.d_inv_s,
          d_alpha_dw1);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      e113_lt::ensure_delayed_slot_init_fp32(dev, slot_dp, nullptr, 0, 64, 64, stream);
    }
    grad_hidden_fp16 = e113_lt::ScaledFp16Buf{};

    e113_lt::ScaledFp16Ref dp_ref{dp_msg_fp16.const_data_ptr(), rows, kWidth, kWidth, slot_dp.d_inv_s()};
    TORCH_CHECK(
        e113_lt::lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, dp_ref, msg_ref, dw_msg_out, false, d_alpha_dw1),
        "mk2_block_bwd fp16 dW_msg failed");
    at::Tensor grad_msg = need_grad_msg
        ? e113_lt::lt_fp16_gemm_bwd_dx_fp32(dev, dp_ref, w_msg_ref, c10::nullopt, d_alpha_dx1)
        : at::Tensor();
    return {grad_msg, db1, dw2, db2};
  }

  const int mk2 = g_geo_mk2_mode.load(std::memory_order_relaxed);
  if (mk2 == 1 && e113_lt::tf32_enabled()) {
    auto main_stream = at::cuda::getCurrentCUDAStream(dev);
    auto& ds = get_geo_dual_stream_state(dev);
    const bool has_saved_hid = hidden_saved.defined() && hidden_saved.numel() > 0;
    c10::optional<at::Tensor> dp_init_opt =
        (dp_init_all.defined() && dp_init_all.numel() > 0)
            ? c10::optional<at::Tensor>(dp_init_all)
            : c10::nullopt;
    auto [dp_view, hid_ephem, db1] = e113_fused_tf32::silu_linear_dx_bwd_dispatch(
        dy_c, w_second, preact_saved, c10::nullopt, dp_init_opt, block_idx,
        /*write_dhidden=*/false, need_db1,
        /*write_hidden_act=*/(need_dw2 && !has_saved_hid));
    at::Tensor dw2, db2;
    if (need_grad_msg) {
      C10_CUDA_CHECK(cudaEventRecord(ds.fork_ev, main_stream.stream()));
      {
        at::cuda::CUDAStreamGuard g(ds.node_stream);
        C10_CUDA_CHECK(cudaStreamWaitEvent(ds.node_stream.stream(), ds.fork_ev, 0));
        if (need_dw2 || need_db2) {
          e113_fused_tf32::record_stream_safe(dy_c, ds.node_stream);
        }
        if (need_dw2) {
          at::Tensor hid_for_dw2 = has_saved_hid ? hidden_saved : hid_ephem;
          e113_fused_tf32::record_stream_safe(hid_for_dw2, ds.node_stream);
          dw2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, hid_for_dw2, true, false, geo_col_sum_w256));
        }
        if (need_db2) db2 = geo_col_sum_w256(dy_c);
        e113_fused_tf32::record_stream_safe(dp_view, ds.node_stream);
        e113_fused_tf32::record_stream_safe(msg_saved, ds.node_stream);
        e113_fused_tf32::record_stream_safe(dw_msg_out, ds.node_stream);
        lt_bwd_dw_out(dp_view, msg_saved, dw_msg_out);
        C10_CUDA_CHECK(cudaEventRecord(ds.join_ev, ds.node_stream.stream()));
      }
      at::Tensor grad_msg = e113_lt::lt_linear_bwd_dx(dp_view, w_msg);
      C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ds.join_ev, 0));
      e113_fused_tf32::record_current_stream_safe(dw2);
      e113_fused_tf32::record_current_stream_safe(db2);
      e113_fused_tf32::record_current_stream_safe(dw_msg_out);
      return {grad_msg, db1, dw2, db2};
    }
    if (need_dw2) {
      at::Tensor hid_for_dw2 = has_saved_hid ? hidden_saved : hid_ephem;
      dw2 = std::get<0>(e113_lt::lt_linear_bwd_dw_db(dy_c, hid_for_dw2, true, false, geo_col_sum_w256));
    }
    if (need_db2) db2 = geo_col_sum_w256(dy_c);
    lt_bwd_dw_out(dp_view, msg_saved, dw_msg_out);
    return {at::Tensor(), db1, dw2, db2};
  }

  auto grad_hidden = e113_lt::lt_linear_bwd_dx(dy_c, w_second);
  auto [dw2, db2] = e113_lt::lt_linear_bwd_dw_db(
      dy_c, hidden_saved, need_dw2, need_db2, geo_col_sum_w256);
  auto [dp_msg, db1] = need_db1
      ? silu_backward_scatter_dbias(grad_hidden, preact_saved, dp_init_all, block_idx)
      : std::make_tuple(silu_backward_scatter_only(grad_hidden, preact_saved, dp_init_all, block_idx), at::Tensor());
  grad_hidden = at::Tensor();
  lt_bwd_dw_out(dp_msg, msg_saved, dw_msg_out);
  at::Tensor grad_msg = need_grad_msg ? lt_bwd_dx(dp_msg, w_msg) : at::Tensor();
  return {grad_msg, db1, dw2, db2};
}

}  // namespace

TORCH_LIBRARY(e113_geometry_group, m) {
  m.def("set_megakernel2_mode(int mode) -> ()");
  m.def("get_megakernel2_mode() -> int");
  m.def("bump_weight_cache_epoch() -> ()");
  m.def("add_silu_forward(Tensor p_init_all, int block_idx, Tensor p_msg) -> (Tensor, Tensor)");
  m.def("silu_backward_scatter_dbias(Tensor grad_hidden, Tensor preact, Tensor dp_init_all, int block_idx) -> (Tensor, Tensor)");
  m.def("silu_backward_scatter_only(Tensor grad_hidden, Tensor preact, Tensor dp_init_all, int block_idx) -> Tensor");
  m.def("lt_fwd_out(Tensor x, Tensor w, Tensor? bias, Tensor(a!) out) -> ()");
  m.def("lt_bwd_dx(Tensor dy, Tensor w) -> Tensor");
  m.def("lt_bwd_dw_out(Tensor dy, Tensor x, Tensor(a!) dw_out) -> ()");
  m.def("lt_bwd_dw_db(Tensor dy, Tensor x) -> (Tensor, Tensor)");
  m.def("mk2_init_fwd_out(Tensor initial, Tensor w_init_stacked, Tensor b_stacked, Tensor(a!) p_out) -> (Tensor, Tensor)");
  m.def("mk2_init_bwd(Tensor dp_init_all, Tensor initial_saved, Tensor? initial_inv_s, Tensor w_init_stacked, bool need_grad_initial, Tensor(a!) dw_init_out) -> Tensor");
  m.def("mk2_block_fwd(Tensor p_init_all, int block_idx, Tensor messages, Tensor w_first, Tensor w_second, Tensor b_second) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("mk2_block_bwd(Tensor grad_out, Tensor msg_saved, Tensor? msg_inv_s, Tensor preact_saved, Tensor hidden_saved, Tensor? scales, Tensor w_first, Tensor w_second, Tensor dp_init_all, Tensor(a!) dw_msg_out, int block_idx, bool need_grad_msg, bool need_db1, bool need_dw2, bool need_db2) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_geometry_group, CUDA, m) {
  m.impl("add_silu_forward", TORCH_FN(add_silu_forward));
  m.impl("silu_backward_scatter_dbias", TORCH_FN(silu_backward_scatter_dbias));
  m.impl("silu_backward_scatter_only", TORCH_FN(silu_backward_scatter_only));
  m.impl("lt_fwd_out", TORCH_FN(lt_fwd_out));
  m.impl("lt_bwd_dx", TORCH_FN(lt_bwd_dx));
  m.impl("lt_bwd_dw_out", TORCH_FN(lt_bwd_dw_out));
  m.impl("lt_bwd_dw_db", TORCH_FN(lt_bwd_dw_db));
  m.impl("mk2_init_fwd_out", TORCH_FN(mk2_init_fwd_out));
  m.impl("mk2_init_bwd", TORCH_FN(mk2_init_bwd));
  m.impl("mk2_block_fwd", TORCH_FN(mk2_block_fwd));
  m.impl("mk2_block_bwd", TORCH_FN(mk2_block_bwd));
}

TORCH_LIBRARY_IMPL(e113_geometry_group, CompositeImplicitAutograd, m) {
  m.impl("set_megakernel2_mode", TORCH_FN(set_megakernel2_mode));
  m.impl("get_megakernel2_mode", TORCH_FN(get_megakernel2_mode));
  m.impl("bump_weight_cache_epoch", TORCH_FN(bump_weight_cache_epoch));
}
