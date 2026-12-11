#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

cudaError_t launch_ffn_rms_residual(
    const float* upstream, const float* input, const float* weight,
    const float* rstd, const float* residual, int rows, int rows_at_once, bool contract_dx,
    float* result, float* gamma_partial, cudaStream_t stream);

namespace {
bool dense_fp32(const at::Tensor& value, at::Device device) {
  return value.device() == device && value.scalar_type() == at::kFloat &&
      value.layout() == at::kStrided && value.is_contiguous() &&
      !value.is_neg() && !value.is_conj() && !value._is_zerotensor() &&
      reinterpret_cast<uintptr_t>(value.const_data_ptr<float>()) % 16 == 0;
}

std::tuple<at::Tensor, at::Tensor> first(
    const at::Tensor& upstream, const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& rstd, const at::Tensor& residual, int64_t rows_at_once, bool contract_dx) {
  TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(1) == 256,
              "expected CUDA FFN edge rows of width 256");
  const int64_t rows = input.size(0);
  TORCH_CHECK(rows >= 256 && rows <= 524288, "expected valid FFN edge row count");
  TORCH_CHECK(rows_at_once == 4 || rows_at_once == 8, "expected four or eight simultaneous rows");
  TORCH_CHECK(upstream.sizes() == input.sizes() && residual.sizes() == input.sizes() &&
              weight.dim() == 1 && weight.size(0) == 256 && rstd.numel() == rows,
              "unexpected residual adjoint shape");
  const auto device = input.device();
  TORCH_CHECK(dense_fp32(upstream, device) && dense_fp32(input, device) &&
              dense_fp32(weight, device) && dense_fp32(rstd, device) && dense_fp32(residual, device),
              "expected aligned dense FP32 operands");
  const c10::cuda::CUDAGuard guard(device);
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->multiProcessorCount / 2 > 8,
              "device must use the native large-M affine branch");
  auto result = at::empty_like(input);
  auto partial = at::empty({(rows + 31) / 32, 256}, input.options());
  C10_CUDA_CHECK(launch_ffn_rms_residual(
      upstream.const_data_ptr<float>(), input.const_data_ptr<float>(), weight.const_data_ptr<float>(),
      rstd.const_data_ptr<float>(), residual.const_data_ptr<float>(), rows, rows_at_once, contract_dx,
      result.mutable_data_ptr<float>(), partial.mutable_data_ptr<float>(), at::cuda::getCurrentCUDAStream()));
  return {result, partial.sum({0})};
}
}  // namespace

TORCH_LIBRARY(e113_ffn_rms_residual, m) {
  m.def("first(Tensor upstream, Tensor input, Tensor weight, Tensor inv, Tensor residual, "
        "int rows_at_once, bool contract_dx) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_ffn_rms_residual, CUDA, m) {
  m.impl("first", TORCH_FN(first));
}
