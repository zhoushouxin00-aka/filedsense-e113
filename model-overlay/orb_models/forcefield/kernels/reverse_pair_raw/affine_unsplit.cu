#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {
constexpr int kWidth = 512;
constexpr int kEdgeWidth = 256;
constexpr int kRowsPerLane = 8;
constexpr int kRowLanes = 32;
constexpr int kRowsPerTile = kRowsPerLane * kRowLanes;
constexpr int kColumns = 8;
constexpr unsigned kWarpMask = 0xffffffff;

template <bool Tail>
__device__ void accumulate(const float* dy, const float* edge, const float* cutoff, const int64_t* reverse,
                           const bool* valid, const float* mean, const float* inverse, int rows, int start,
                           int column, float& gamma, float& beta) {
  const int local_row = start + threadIdx.x;
  const bool reflected = column >= kEdgeWidth;
  const int edge_column = column % kEdgeWidth;
  int source = -1;
  float local_mean = 0.0f;
  float local_inverse = 0.0f;
  if (!Tail || local_row < rows) {
    local_mean = mean[local_row];
    local_inverse = inverse[local_row];
    if (!reflected || valid[local_row]) {
      const int candidate = reflected ? static_cast<int>(reverse[local_row]) : local_row;
      if (cutoff[candidate] > 0.0f) {
        source = candidate;
      }
    }
  }
  #pragma unroll
  for (int position = 0; position < kRowsPerLane; ++position) {
    const int row = start + position;
    const int selected = __shfl_sync(kWarpMask, source, position, kColumns);
    const float avg = __shfl_sync(kWarpMask, local_mean, position, kColumns);
    const float inv = __shfl_sync(kWarpMask, local_inverse, position, kColumns);
    const float x = selected >= 0 ? edge[selected * kEdgeWidth + edge_column] : 0.0f;
    const float grad = (!Tail || row < rows) ? dy[row * kWidth + column] : 0.0f;
    gamma = __fmaf_rn(__fmul_rn(grad, __fsub_rn(x, avg)), inv, gamma);
    beta = __fadd_rn(beta, grad);
  }
}

__global__ void raw_affine_unsplit(const float* dy, const float* edge, const float* cutoff, const int64_t* reverse,
                                   const bool* valid, const float* mean, const float* inverse, int rows,
                                   float* dgamma, float* dbeta) {
  const int column = blockIdx.x * kColumns + threadIdx.x;
  const int row_lane = threadIdx.y;
  float gamma = 0.0f, beta = 0.0f;
  int tile = 0;
  // Preserve the stock order within each of the 32 row accumulators.
  for (; tile + kRowsPerTile <= rows; tile += kRowsPerTile) {
    accumulate<false>(dy, edge, cutoff, reverse, valid, mean, inverse, rows, tile + row_lane * kRowsPerLane,
                      column, gamma, beta);
  }
  if (tile < rows) {
    accumulate<true>(dy, edge, cutoff, reverse, valid, mean, inverse, rows, tile + row_lane * kRowsPerLane,
                     column, gamma, beta);
  }

  __shared__ float gamma_lanes[kRowLanes][kColumns + 1];
  __shared__ float beta_lanes[kRowLanes][kColumns + 1];
  gamma_lanes[row_lane][threadIdx.x] = gamma;
  beta_lanes[row_lane][threadIdx.x] = beta;
  __syncthreads();
  const int thread = row_lane * kColumns + threadIdx.x;
  const int lane = thread % kRowLanes;
  const int channel = thread / kRowLanes;
  gamma = gamma_lanes[lane][channel];
  beta = beta_lanes[lane][channel];
  #pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    gamma = __fadd_rn(gamma, __shfl_xor_sync(kWarpMask, gamma, distance));
    beta = __fadd_rn(beta, __shfl_xor_sync(kWarpMask, beta, distance));
  }
  if (lane == 0) {
    dgamma[blockIdx.x * kColumns + channel] = gamma;
    dbeta[blockIdx.x * kColumns + channel] = beta;
  }
}

std::tuple<at::Tensor, at::Tensor> affine(const at::Tensor& dy, const at::Tensor& edge, const at::Tensor& cutoff,
                                         const at::Tensor& reverse, const at::Tensor& valid, const at::Tensor& mean,
                                         const at::Tensor& inverse) {
  const auto device = edge.device();
  const auto dense = [device](const at::Tensor& tensor, at::ScalarType dtype) {
    return tensor.device() == device && tensor.layout() == at::kStrided && tensor.scalar_type() == dtype &&
        tensor.is_contiguous() && !tensor.is_neg() && !tensor.is_conj() && !tensor._is_zerotensor();
  };
  TORCH_CHECK(device.is_cuda() && dense(edge, at::kFloat) && dense(dy, at::kFloat) && dense(cutoff, at::kFloat) &&
              dense(reverse, at::kLong) && dense(valid, at::kBool) && dense(mean, at::kFloat) &&
              dense(inverse, at::kFloat), "expected verified contiguous CUDA inputs");
  TORCH_CHECK(edge.dim() == 2 && dy.dim() == 2 && edge.size(1) == kEdgeWidth && dy.size(1) == kWidth &&
              cutoff.dim() == 1 && reverse.dim() == 1 && valid.dim() == 1, "expected the raw reverse pair shape");
  const auto rows = edge.size(0);
  TORCH_CHECK(256 <= rows && rows <= 65536 && dy.size(0) == rows && cutoff.numel() == rows &&
              reverse.numel() == rows && valid.numel() == rows && mean.numel() == rows && inverse.numel() == rows,
              "expected the native 32-row-lane LayerNorm affine geometry");
  const c10::cuda::CUDAGuard guard(device);
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 12 && properties->minor == 0, "expected SM120");
  auto gamma = at::empty({kWidth}, edge.options());
  auto beta = at::empty_like(gamma);
  raw_affine_unsplit<<<kWidth / kColumns, dim3(kColumns, kRowLanes), 0, at::cuda::getCurrentCUDAStream()>>>(
      dy.const_data_ptr<float>(), edge.const_data_ptr<float>(), cutoff.const_data_ptr<float>(),
      reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(), mean.const_data_ptr<float>(),
      inverse.const_data_ptr<float>(), static_cast<int>(rows), gamma.data_ptr<float>(), beta.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gamma, beta};
}
}  // namespace

TORCH_LIBRARY(e113_reverse_pair_raw_unsplit, library) {
  library.def("affine(Tensor dy, Tensor edges, Tensor cutoff, Tensor reverse, Tensor valid, "
              "Tensor mean, Tensor inverse) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_reverse_pair_raw_unsplit, CUDA, library) {
  library.impl("affine", TORCH_FN(affine));
}
