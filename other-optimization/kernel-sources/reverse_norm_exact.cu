#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int kWidth = 512;
constexpr int kBlockSize = 256;
constexpr float kReciprocalWidth = 1.0f / kWidth;

__global__ void finish_reverse_layer_norm(
    const float* __restrict__ centered,
    const float* __restrict__ original_gradient,
    const float* __restrict__ weight,
    const float* __restrict__ weighted_gradient,
    const float* __restrict__ incoming,
    const float* __restrict__ reciprocal_std,
    const float* __restrict__ squared_reciprocal_std,
    const float* __restrict__ cubed_reciprocal_std,
    const float* __restrict__ sum_weighted,
    const float* __restrict__ sum_centered_weighted,
    const float* __restrict__ sum_incoming,
    const float* __restrict__ sum_centered_incoming,
    const float* __restrict__ row_correction,
    float* __restrict__ input_result,
    float* __restrict__ grad_result,
    float* __restrict__ weight_terms,
    int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const int row = i / kWidth;
  const int col = i % kWidth;
  const float cube = cubed_reciprocal_std[row];
  const float x = centered[i];
  const float incoming_value = incoming[i];
  const float weighted_value = weighted_gradient[i];
  const float first = __fmul_rn(__fmul_rn(__fmul_rn(x, cube), row_correction[row]), kReciprocalWidth);
  const float second = __fmul_rn(
      __fmul_rn(__fmul_rn(sum_centered_incoming[row], cube), kReciprocalWidth),
      __fsub_rn(__fmul_rn(sum_weighted[row], kReciprocalWidth), weighted_value));
  const float third = __fmul_rn(
      __fmul_rn(__fmul_rn(sum_centered_weighted[row], cube), kReciprocalWidth),
      __fsub_rn(__fmul_rn(sum_incoming[row], kReciprocalWidth), incoming_value));
  input_result[i] = __fadd_rn(__fadd_rn(first, second), third);

  const float centered_term = __fmul_rn(
      __fmul_rn(x, squared_reciprocal_std[row]), sum_centered_incoming[row]);
  const float projected = __fsub_rn(
      __fsub_rn(__fmul_rn(incoming_value, kWidth), sum_incoming[row]), centered_term);
  const float rstd = reciprocal_std[row];
  grad_result[i] = __fmul_rn(__fmul_rn(__fmul_rn(weight[col], rstd), kReciprocalWidth), projected);
  const float unweighted_grad = __fmul_rn(__fmul_rn(rstd, kReciprocalWidth), projected);
  weight_terms[i] = __fmul_rn(original_gradient[i], unweighted_grad);
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> finish_reverse_layer_norm_cuda(
    const at::Tensor& centered,
    const at::Tensor& grad,
    const at::Tensor& weight,
    const at::Tensor& weighted_grad,
    const at::Tensor& incoming,
    const at::Tensor& rstd,
    const at::Tensor& inverse_square,
    const at::Tensor& inverse_cube,
    const at::Tensor& sum_weighted,
    const at::Tensor& sum_centered_weighted,
    const at::Tensor& sum_incoming,
    const at::Tensor& sum_centered_incoming,
    const at::Tensor& row_correction) {
  const c10::cuda::CUDAGuard guard(centered.device());
  auto input_result = at::empty_like(centered);
  auto grad_result = at::empty_like(centered);
  auto weight_terms = at::empty_like(centered);
  const int size = centered.numel();
  const auto stream = at::cuda::getCurrentCUDAStream(centered.get_device());
  finish_reverse_layer_norm<<<(size - 1) / kBlockSize + 1, kBlockSize, 0, stream>>>(
      centered.const_data_ptr<float>(), grad.const_data_ptr<float>(),
      weight.const_data_ptr<float>(), weighted_grad.const_data_ptr<float>(),
      incoming.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
      inverse_square.const_data_ptr<float>(), inverse_cube.const_data_ptr<float>(),
      sum_weighted.const_data_ptr<float>(), sum_centered_weighted.const_data_ptr<float>(),
      sum_incoming.const_data_ptr<float>(), sum_centered_incoming.const_data_ptr<float>(),
      row_correction.const_data_ptr<float>(), input_result.data_ptr<float>(),
      grad_result.data_ptr<float>(), weight_terms.data_ptr<float>(), size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {input_result, grad_result, weight_terms.sum(0)};
}
