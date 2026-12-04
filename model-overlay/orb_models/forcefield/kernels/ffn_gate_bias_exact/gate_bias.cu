#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <torch/library.h>

#include "layout.h"

namespace {
using namespace e113_ffn_gate_bias_exact;
constexpr int kHalf = 512;
constexpr int kLanes = 32;
constexpr int kWarps = 4;
constexpr int kVector = 4;
constexpr int kHalfVectors = kHalf / kVector;
constexpr int kVectors = kWidth / kVector;
constexpr int kHalfGrid = kHalfVectors / kLanes;
constexpr int kBiasGrid = 2 * kHalfGrid;
constexpr int kRowStride = kWarps * kParts;
constexpr int kChains = 4;

// Compile libdevice exp with FTZ like the incumbent Triton kernel. The
// operations outside exp deliberately preserve subnormal operands and results.
__device__ __forceinline__ float add_rn(float a, float b) {
  float result;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float sub_rn(float a, float b) {
  float result;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
  float result;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float div_rn(float a, float b) {
  float result;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float sigmoid(float logit) {
  const float exponential = c10::cuda::compat::exp(sub_rn(0.f, logit));
  return div_rn(1.f, add_rn(1.f, exponential));
}

__device__ __forceinline__ float4 sum_pair(float4 lower, float4 higher) {
  return make_float4(add_rn(lower.x, higher.x), add_rn(lower.y, higher.y),
                     add_rn(lower.z, higher.z), add_rn(lower.w, higher.w));
}

__device__ __forceinline__ float4 mul_pair(float4 left, float4 right) {
  return make_float4(mul_rn(left.x, right.x), mul_rn(left.y, right.y),
                     mul_rn(left.z, right.z), mul_rn(left.w, right.w));
}

__device__ __forceinline__ float4 sigmoid_pair(float4 logit) {
  return make_float4(sigmoid(logit.x), sigmoid(logit.y), sigmoid(logit.z), sigmoid(logit.w));
}

__device__ __forceinline__ float4 complement(float4 value) {
  return make_float4(sub_rn(1.f, value.x), sub_rn(1.f, value.y),
                     sub_rn(1.f, value.z), sub_rn(1.f, value.w));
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

__global__ void historical_gate(const float4* projected, float4* output, int vectors) {
  constexpr int threads = kLanes * kWarps;
  const int start = blockIdx.x * (2 * threads) + threadIdx.x;
  #pragma unroll
  for (int item = 0; item < 2; ++item) {
    const int index = start + item * threads;
    if (index < vectors) {
      const int packed = index + (index / kHalfVectors) * kHalfVectors;
      output[index] = mul_pair(projected[packed], sigmoid_pair(projected[packed + kHalfVectors]));
    }
  }
}

template <int Split>
__global__ void historical_gate_vjp(
    const float4* projected, const float4* upstream, float4* dp, float4* partials, int rows) {
  const int column = blockIdx.x * kLanes + threadIdx.x;
  const int first_row = blockIdx.y * kWarps + threadIdx.y;
  const int shard = blockIdx.z;
  float4 acc_value[kChains / Split]{}, acc_logit[kChains / Split]{};
  for (int base = first_row; base < rows; base += kChains * kRowStride) {
    #pragma unroll
    for (int group = 0; group < kChains / Split; ++group) {
      const int row = base + (shard + group * Split) * kRowStride;
      if (row < rows) {
        const int address = row * kVectors + column;
        const float4 g = upstream[row * kHalfVectors + column];
        const float4 value = projected[address];
        const float4 sigma = sigmoid_pair(projected[address + kHalfVectors]);
        const float4 dv = mul_pair(g, sigma);
        const float4 dg = mul_pair(mul_pair(mul_pair(g, value), complement(sigma)), sigma);
        dp[address] = dv;
        dp[address + kHalfVectors] = dg;
        acc_value[group] = sum_pair(acc_value[group], dv);
        acc_logit[group] = sum_pair(acc_logit[group], dg);
      }
    }
  }
  if constexpr (Split == 1) {
    const float4 v = sum_pair(sum_pair(sum_pair(acc_value[0], acc_value[1]), acc_value[2]), acc_value[3]);
    const float4 g = sum_pair(sum_pair(sum_pair(acc_logit[0], acc_logit[1]), acc_logit[2]), acc_logit[3]);
    __shared__ float4 shared_v[kWarps * kLanes], shared_g[kWarps * kLanes];
    const float4 partial_v = warp_row_tree(v, shared_v);
    const float4 partial_g = warp_row_tree(g, shared_g);
    if (threadIdx.y == 0) {
      const int target = blockIdx.y * kVectors + column;
      partials[target] = partial_v;
      partials[target + kHalfVectors] = partial_g;
    }
  } else {
    // Accumulation chains must be joined before joining CUDA warps, as in ATen.
    #pragma unroll
    for (int group = 0; group < kChains / Split; ++group) {
      const int chain = shard + group * Split;
      const int row = (blockIdx.y * kChains + chain) * kWarps + threadIdx.y;
      const int target = row * kVectors + column;
      partials[target] = acc_value[group];
      partials[target + kHalfVectors] = acc_logit[group];
    }
  }
}

__global__ void join_chains(const float4* chains, float4* partials) {
  const int column = blockIdx.x * kLanes + threadIdx.x;
  const int first = (blockIdx.y * kChains * kWarps + threadIdx.y) * kVectors + column;
  float4 value = chains[first];
  #pragma unroll
  for (int chain = 1; chain < kChains; ++chain) {
    value = sum_pair(value, chains[first + chain * kWarps * kVectors]);
  }
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(value, shared);
  if (threadIdx.y == 0) {
    partials[blockIdx.y * kVectors + column] = reduced;
  }
}

__global__ void finish_bias(const float4* partials, float4* db) {
  const int column = blockIdx.x * kLanes + threadIdx.x;
  float4 sum{};
  for (int part = threadIdx.y; part < kParts; part += kWarps) {
    sum = sum_pair(sum, partials[part * kVectors + column]);
  }
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(sum, shared);
  if (threadIdx.y == 0) {
    db[column] = reduced;
  }
}

bool aligned_fp32(const at::Tensor& value, const at::Device& device) {
  return value.device() == device && value.scalar_type() == at::kFloat &&
      value.layout() == at::kStrided && value.is_contiguous() && !value.is_conj() &&
      !value.is_neg() && !value._is_zerotensor() &&
      reinterpret_cast<uintptr_t>(value.const_data_ptr<float>()) % alignof(float4) == 0;
}

bool eligible_projected(const at::Tensor& projected) {
  if (!projected.is_cuda() || projected.dim() != 2 || projected.size(1) != kWidth ||
      projected.size(0) < 65536 || projected.size(0) > 131072 ||
      !aligned_fp32(projected, projected.device())) {
    return false;
  }
  const auto* props = at::cuda::getDeviceProperties(projected.get_device());
  const int target_grid = props->multiProcessorCount *
      (props->maxThreadsPerMultiProcessor / (kWarps * kLanes));
  return props->major == 12 && props->minor == 0 && (target_grid + kBiasGrid - 1) / kBiasGrid == kParts;
}

bool eligible(const at::Tensor& projected, const at::Tensor& upstream) {
  return eligible_projected(projected) && aligned_fp32(upstream, projected.device()) &&
      upstream.dim() == 2 && upstream.size(0) == projected.size(0) && upstream.size(1) == kHalf;
}

at::Tensor forward(const at::Tensor& projected) {
  TORCH_CHECK(eligible_projected(projected), "expected the large NC width-1024 SM120 gate");
  const c10::cuda::CUDAGuard guard(projected.device());
  auto output = at::empty({projected.size(0), kHalf}, projected.options());
  const int vectors = output.numel() / kVector;
  constexpr int threads = kLanes * kWarps;
  const auto stream = at::cuda::getCurrentCUDAStream(projected.get_device());
  historical_gate<<<(vectors + 2 * threads - 1) / (2 * threads), threads, 0, stream>>>(
      reinterpret_cast<const float4*>(projected.const_data_ptr<float>()),
      reinterpret_cast<float4*>(output.data_ptr<float>()), vectors);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

template <int Split>
void launch(const at::Tensor& projected, const at::Tensor& upstream, at::Tensor& dp,
            at::Tensor& parts, cudaStream_t stream) {
  auto chains = Split == 1 ? parts : at::empty({kParts, kChains, kWarps, kWidth}, projected.options());
  const dim3 block(kLanes, kWarps);
  auto* partials = reinterpret_cast<float4*>(parts.data_ptr<float>());
  auto* scratch = reinterpret_cast<float4*>(chains.data_ptr<float>());
  historical_gate_vjp<Split><<<dim3(kHalfGrid, kParts, Split), block, 0, stream>>>(
      reinterpret_cast<const float4*>(projected.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()),
      reinterpret_cast<float4*>(dp.data_ptr<float>()), scratch, projected.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if constexpr (Split != 1) {
    join_chains<<<dim3(kBiasGrid, kParts), block, 0, stream>>>(scratch, partials);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

at::Tensor stage(
    const at::Tensor& projected, const at::Tensor& upstream, int64_t split) {
  TORCH_CHECK(eligible(projected, upstream), "expected matching dense NC FP32 gate operands");
  TORCH_CHECK(split == 1 || split == 2 || split == 4, "expected one, two, or four producer CTAs per part");
  const c10::cuda::CUDAGuard guard(projected.device());
  // The bias node reads our reserved native partials. Its final kernel writes
  // directly to an owned bias, so neither a clone nor a device-memory copy is required.
  auto storage = at::empty({projected.size(0) + kParts, kWidth}, projected.options());
  auto dp = storage.narrow(0, kParts, projected.size(0));
  auto parts = storage.narrow(0, 0, kParts);
  const auto stream = at::cuda::getCurrentCUDAStream(projected.get_device());
  if (split == 1) {
    launch<1>(projected, upstream, dp, parts, stream);
  } else if (split == 2) {
    launch<2>(projected, upstream, dp, parts, stream);
  } else {
    launch<4>(projected, upstream, dp, parts, stream);
  }
  return dp;
}

at::Tensor finish(const at::Tensor& dp) {
  TORCH_CHECK(dp.dim() == 2 && dp.size(1) == kWidth && dp.storage_offset() == kPackedOffset &&
              dp.storage().nbytes() == static_cast<size_t>((dp.numel() + kPackedOffset) * sizeof(float)) &&
              aligned_fp32(dp, dp.device()), "expected the exclusive gate's native partial storage");
  const c10::cuda::CUDAGuard guard(dp.device());
  const auto parts = dp.as_strided({kParts, kWidth}, {kWidth, 1}, 0);
  auto db = at::empty({kWidth}, dp.options());
  const dim3 block(kLanes, kWarps);
  const auto stream = at::cuda::getCurrentCUDAStream(dp.get_device());
  finish_bias<<<kBiasGrid, block, 0, stream>>>(reinterpret_cast<const float4*>(parts.const_data_ptr<float>()),
                                             reinterpret_cast<float4*>(db.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return db;
}

std::tuple<at::Tensor, at::Tensor> backward(
    const at::Tensor& projected, const at::Tensor& upstream, int64_t split) {
  auto dp = stage(projected, upstream, split);
  auto db = finish(dp);
  return {dp, db};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(e113_ffn_gate_bias_exact, library) {
  library.def("eligible_projected(Tensor projected) -> bool");
  library.def("eligible(Tensor projected, Tensor upstream) -> bool");
  library.def("forward(Tensor projected) -> Tensor");
  library.def("stage(Tensor projected, Tensor upstream, int split=1) -> Tensor");
  library.def("finish(Tensor dp) -> Tensor");
  library.def("backward(Tensor projected, Tensor upstream, int split=1) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_ffn_gate_bias_exact, CUDA, library) {
  library.impl("eligible_projected", TORCH_FN(eligible_projected));
  library.impl("eligible", TORCH_FN(eligible));
  library.impl("forward", TORCH_FN(forward));
  library.impl("stage", TORCH_FN(stage));
  library.impl("finish", TORCH_FN(finish));
  library.impl("backward", TORCH_FN(backward));
}
