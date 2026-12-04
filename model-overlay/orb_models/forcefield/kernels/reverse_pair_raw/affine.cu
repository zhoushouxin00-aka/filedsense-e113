#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>

namespace {
constexpr int kLanes = 32;
constexpr int kWarps = 4;
constexpr int kPartitions = 2048;
constexpr int kWidth = 512;
constexpr int kRawWidth = 256;
constexpr unsigned kMask = 0xffffffff;

template <bool Tail>
__device__ __forceinline__ void accumulate(
    const float2* dy, const float2* edges, const float* cutoff, const int64_t* reverse, const bool* valid,
    const float* mean, const float* inverse, int rows, int start, int column, float2& gamma, float2& beta) {
  const int local_row = start + threadIdx.x;
  const bool read_row = !Tail || local_row < rows;
  const float local_inverse = read_row ? inverse[local_row] : 0.0f;
  const float local_mean = read_row ? mean[local_row] : 0.0f;
  const bool reflected = blockIdx.x >= kRawWidth / (2 * kLanes);
  int local_source = -1;
  if (read_row) {
    if (!reflected) {
      local_source = local_row;
    } else if (valid[local_row]) {
      local_source = static_cast<int>(reverse[local_row]);
    }
    if (local_source >= 0 && !(cutoff[local_source] > 0.0f)) {
      local_source = -1;
    }
  }
  const int raw_column = column % (kRawWidth / 2);

  // The packed R81 implementation visits these same logical rows in order.
  // A single warp-uniform source index replaces each packed row load.
  #pragma unroll 4
  for (int position = 0; position < kLanes; ++position) {
    const int row = start + position;
    const bool read = !Tail || row < rows;
    const int source = __shfl_sync(kMask, local_source, position);
    const float2 x = source >= 0 ? edges[source * (kRawWidth / 2) + raw_column] : make_float2(0, 0);
    const float2 d = read ? dy[row * (kWidth / 2) + column] : make_float2(0, 0);
    const float inv = __shfl_sync(kMask, local_inverse, position);
    const float avg = __shfl_sync(kMask, local_mean, position);
    gamma.x = __fmaf_rn(__fmul_rn(d.x, __fsub_rn(x.x, avg)), inv, gamma.x);
    gamma.y = __fmaf_rn(__fmul_rn(d.y, __fsub_rn(x.y, avg)), inv, gamma.y);
    beta.x = __fadd_rn(beta.x, d.x);
    beta.y = __fadd_rn(beta.y, d.y);
  }
}

__global__ void raw_affine_partials(
    const float2* dy, const float2* edges, const float* cutoff, const int64_t* reverse, const bool* valid,
    const float* mean, const float* inverse, int rows, float2* dgamma, float2* dbeta) {
  const int partition = blockIdx.y * kWarps + threadIdx.y;
  const int column = blockIdx.x * kLanes + threadIdx.x;
  const int first = partition * kLanes;
  const int second = first + kLanes * kPartitions;
  float2 gamma{}, beta{};
  accumulate<false>(dy, edges, cutoff, reverse, valid, mean, inverse, rows, first, column, gamma, beta);
  if (second + kLanes <= rows) {
    accumulate<false>(dy, edges, cutoff, reverse, valid, mean, inverse, rows, second, column, gamma, beta);
  } else if (second < rows) {
    accumulate<true>(dy, edges, cutoff, reverse, valid, mean, inverse, rows, second, column, gamma, beta);
  }
  const int out = partition * (kWidth / 2) + column;
  dgamma[out] = gamma;
  dbeta[out] = beta;
}

bool dense(const at::Tensor& tensor, const at::Device& device, at::ScalarType dtype) {
  return tensor.device() == device && tensor.layout() == at::kStrided && tensor.scalar_type() == dtype
      && tensor.is_contiguous() && !tensor.is_neg() && !tensor.is_conj() && !tensor._is_zerotensor();
}

std::tuple<at::Tensor, at::Tensor> partials(
    const at::Tensor& dy, const at::Tensor& edges, const at::Tensor& cutoff, const at::Tensor& reverse,
    const at::Tensor& valid, const at::Tensor& mean, const at::Tensor& inverse) {
  const auto device = edges.device();
  TORCH_CHECK(device.is_cuda() && dense(edges, device, at::kFloat) && dense(dy, device, at::kFloat)
              && dense(cutoff, device, at::kFloat) && dense(reverse, device, at::kLong)
              && dense(valid, device, at::kBool) && dense(mean, device, at::kFloat)
              && dense(inverse, device, at::kFloat), "Expected the verified FP32 reverse layout");
  TORCH_CHECK(edges.dim() == 2 && dy.dim() == 2 && edges.size(1) == kRawWidth && dy.size(1) == kWidth
              && cutoff.dim() == 1 && reverse.dim() == 1 && valid.dim() == 1,
              "Expected width-256 edges and width-512 LayerNorm upstream");
  const int64_t count = edges.size(0);
  TORCH_CHECK(count > 65536 && count <= 131072 && dy.size(0) == count && cutoff.numel() == count
              && reverse.numel() == count && valid.numel() == count && mean.numel() == count
              && inverse.numel() == count, "Expected the native 2,048 split-row partitions");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(edges.const_data_ptr<float>()) % 8 == 0
              && reinterpret_cast<uintptr_t>(dy.const_data_ptr<float>()) % 8 == 0, "Expected float2 alignment");
  const c10::cuda::CUDAGuard guard(device);
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 12 && properties->minor == 0 && kWidth / kLanes < properties->multiProcessorCount / 2,
              "Expected the SM120 native split-row branch");
  auto gamma = at::empty({kPartitions, kWidth}, edges.options());
  auto beta = at::empty_like(gamma);
  raw_affine_partials<<<dim3(kWidth / (2 * kLanes), kPartitions / kWarps), dim3(kLanes, kWarps), 0,
                         at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float2*>(dy.const_data_ptr<float>()),
      reinterpret_cast<const float2*>(edges.const_data_ptr<float>()),
      cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
      mean.const_data_ptr<float>(), inverse.const_data_ptr<float>(), static_cast<int>(count),
      reinterpret_cast<float2*>(gamma.data_ptr<float>()), reinterpret_cast<float2*>(beta.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gamma, beta};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(e113_reverse_pair_raw, library) {
  library.def("affine_partials(Tensor dy, Tensor edges, Tensor cutoff, Tensor reverse, Tensor valid, "
              "Tensor mean, Tensor inverse) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_reverse_pair_raw, CUDA, library) {
  library.impl("affine_partials", TORCH_FN(partials));
}
