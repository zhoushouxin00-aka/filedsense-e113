#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <torch/library.h>

#include "layout.h"

namespace {
using namespace e113_reverse_silu_bias_layout;
constexpr int kLanes = 32;
constexpr int kWarps = 4;
constexpr int kVector = 4;
constexpr int kColumnsCta = kLanes * kVector;
constexpr int kGridX = kWidth / kColumnsCta;
constexpr int kGridY = kParts;
constexpr int kVectorsPerRow = kWidth / kVector;
constexpr int kRowStride = kWarps * kGridY;

__device__ __forceinline__ float silu_grad(float upstream, float x) {
  // Matches the pinned CUDA ATen expression and the previously checked NC/C SiLU arithmetic.
  const float sigmoid = 1.0f / (1.0f + c10::cuda::compat::exp(-x));
  const float slope = __fmaf_rn(x, __fsub_rn(1.0f, sigmoid), 1.0f);
  return __fmul_rn(__fmul_rn(upstream, sigmoid), slope);
}

__device__ __forceinline__ float4 sum_pair(float4 lower, float4 higher) {
  return make_float4(__fadd_rn(lower.x, higher.x), __fadd_rn(lower.y, higher.y),
                     __fadd_rn(lower.z, higher.z), __fadd_rn(lower.w, higher.w));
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

__global__ void silu_grad_partials(
    const float4* upstream, const float4* input, float4* dy, float4* partials, int rows) {
  const int column = blockIdx.x * kLanes + threadIdx.x;
  const int first_row = blockIdx.y * kWarps + threadIdx.y;
  float4 acc[4]{};
  for (int base = first_row; base < rows; base += 4 * kRowStride) {
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
      const int row = base + group * kRowStride;
      if (row < rows) {
        const int address = row * kVectorsPerRow + column;
        const float4 x = input[address];
        const float4 g = upstream[address];
        const float4 grad = make_float4(
            silu_grad(g.x, x.x), silu_grad(g.y, x.y), silu_grad(g.z, x.z), silu_grad(g.w, x.w));
        dy[address] = grad;
        acc[group] = sum_pair(acc[group], grad);
      }
    }
  }
  const float4 combined = sum_pair(sum_pair(sum_pair(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(combined, shared);
  if (threadIdx.y == 0) {
    partials[blockIdx.y * kVectorsPerRow + column] = reduced;
  }
}

__global__ void finish_bias(const float4* partials, float4* db) {
  const int column = blockIdx.x * kLanes + threadIdx.x;
  float4 sum{};
  for (int part = threadIdx.y; part < kGridY; part += kWarps) {
    sum = sum_pair(sum, partials[part * kVectorsPerRow + column]);
  }
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(sum, shared);
  if (threadIdx.y == 0) {
    db[column] = reduced;
  }
}

bool dense_aligned(const at::Tensor& value, const at::Tensor& input) {
  return value.device() == input.device() && value.scalar_type() == at::kFloat &&
      value.layout() == at::kStrided && value.sizes() == input.sizes() &&
      value.is_contiguous() && !value.is_conj() && !value.is_neg() && !value._is_zerotensor() &&
      reinterpret_cast<uintptr_t>(value.const_data_ptr<float>()) % alignof(float4) == 0;
}

bool eligible(const at::Tensor& grad, const at::Tensor& input) {
  if (!input.is_cuda() || input.dim() != 2 || input.size(1) != kWidth ||
      input.size(0) < 1024 || input.size(0) > 524288 ||
      !dense_aligned(input, input) || !dense_aligned(grad, input)) {
    return false;
  }
  const auto* props = at::cuda::getDeviceProperties(input.get_device());
  const int target_grid = props->multiProcessorCount *
      (props->maxThreadsPerMultiProcessor / (kWarps * kLanes));
  return props->major == 12 && props->minor == 0 && (target_grid + kGridX - 1) / kGridX == kGridY;
}

void launch_partials(const at::Tensor& grad, const at::Tensor& input,
                     const at::Tensor& dy, const at::Tensor& partials) {
  const dim3 block(kLanes, kWarps);
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  silu_grad_partials<<<dim3(kGridX, kGridY), block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
      reinterpret_cast<float4*>(dy.data_ptr<float>()),
      reinterpret_cast<float4*>(partials.data_ptr<float>()), input.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_finish(const at::Tensor& partials, const at::Tensor& db) {
  const dim3 block(kLanes, kWarps);
  const auto stream = at::cuda::getCurrentCUDAStream(partials.get_device());
  finish_bias<<<kGridX, block, 0, stream>>>(reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
                                            reinterpret_cast<float4*>(db.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef E113_REVERSE_SILU_BIAS_OWNED
bool has_partials(const at::Tensor& dy) {
  return dy.is_cuda() && dy.dim() == 2 && dy.size(1) == kWidth && dense_aligned(dy, dy) &&
      dy.storage_offset() == kOffset &&
      dy.storage().nbytes() == static_cast<size_t>((dy.numel() + kOffset) * sizeof(float));
}

at::Tensor stage(const at::Tensor& grad, const at::Tensor& input) {
  TORCH_CHECK(input.dim() == 2, "expected a rank-two SiLU activation");
  if (at::GradMode::is_enabled() || !eligible(grad, input)) {
    return at::silu_backward(grad, input);
  }
  const c10::cuda::CUDAGuard guard(input.device());
  const auto storage = at::empty({input.size(0) + kPrefixRows, kWidth}, input.options());
  auto dy = storage.narrow(0, kPrefixRows, input.size(0));
  const auto partials = storage.narrow(0, 0, kPrefixRows);
  launch_partials(grad, input, dy, partials);
  return dy;
}

at::Tensor finish(const at::Tensor& dy) {
  TORCH_CHECK(has_partials(dy), "expected dP backed by the reserved SiLU bias partials");
  const c10::cuda::CUDAGuard guard(dy.device());
  const auto partials = dy.as_strided({kParts, kWidth}, {kWidth, 1}, 0);
  auto db = at::empty({kWidth}, dy.options());
  launch_finish(partials, db);
  return db;
}

std::tuple<at::Tensor, at::Tensor> backward(const at::Tensor& grad, const at::Tensor& input) {
  auto dy = stage(grad, input);
  auto db = has_partials(dy) ? finish(dy) : dy.sum_to_size({input.size(-1)});
  return {dy, db};
}
#else
std::tuple<at::Tensor, at::Tensor> backward(const at::Tensor& grad, const at::Tensor& input) {
  TORCH_CHECK(input.dim() == 2, "expected a rank-two SiLU activation");
  if (at::GradMode::is_enabled() || !eligible(grad, input)) {
    const auto dy = at::silu_backward(grad, input);
    return {dy, dy.sum_to_size({input.size(-1)})};
  }
  const c10::cuda::CUDAGuard guard(input.device());
  // Keep dy's normal dense strides and >=512-byte alignment. The reserved
  // first row carries the completed bias through the existing autograd edge.
  auto storage = at::empty({input.size(0) + 1, kWidth}, input.options());
  auto dy = storage.narrow(0, 1, input.size(0));
  auto db = storage.select(0, 0);
  auto partials = at::empty({kGridY, kWidth}, input.options());
  launch_partials(grad, input, dy, partials);
  launch_finish(partials, db);
  return {dy, db};
}
#endif
}  // namespace

#ifdef E113_REVERSE_SILU_BIAS_OWNED
TORCH_LIBRARY_FRAGMENT(e113_reverse_silu_bias_owned, library) {
  library.def("eligible(Tensor grad, Tensor input) -> bool");
  library.def("stage(Tensor grad, Tensor input) -> Tensor");
  library.def("finish(Tensor dy) -> Tensor");
  library.def("backward(Tensor grad, Tensor input) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_reverse_silu_bias_owned, CUDA, library) {
  library.impl("eligible", eligible);
  library.impl("stage", TORCH_FN(stage));
  library.impl("finish", TORCH_FN(finish));
  library.impl("backward", TORCH_FN(backward));
}
#else
TORCH_LIBRARY_FRAGMENT(e113_reverse_silu_bias, library) {
  library.def("eligible(Tensor grad, Tensor input) -> bool");
  library.def("backward(Tensor grad, Tensor input) -> (Tensor(a), Tensor(a))");
}

TORCH_LIBRARY_IMPL(e113_reverse_silu_bias, CUDA, library) {
  library.impl("eligible", eligible);
  library.impl("backward", TORCH_FN(backward));
}
#endif
