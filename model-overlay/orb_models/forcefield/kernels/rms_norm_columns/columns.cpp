#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

cudaError_t launch_rms_dgamma_columns(
    const float* grad, const float* input, const float* inv, int rows, int width,
    int columns, float* output, cudaStream_t stream);

namespace {
bool dense_fp32(const at::Tensor& x) {
  return x.is_cuda() && x.layout() == at::kStrided && x.scalar_type() == at::kFloat &&
      x.is_contiguous() && !x.is_neg() && !x.is_conj() && !x._is_zerotensor();
}

at::Tensor scale_gradient(
    const at::Tensor& upstream, const at::Tensor& input,
    const at::Tensor& inv_rms, int64_t columns) {
  TORCH_CHECK(columns == 4 || columns == 8, "expected 4 or 8 columns per block");
  TORCH_CHECK(dense_fp32(upstream) && dense_fp32(input) && dense_fp32(inv_rms),
              "expected dense FP32 CUDA tensors");
  TORCH_CHECK(upstream.device() == input.device() && inv_rms.device() == input.device(),
              "all tensors must be on the same CUDA device");
  TORCH_CHECK((input.dim() == 2 || input.dim() == 3) && upstream.sizes() == input.sizes(),
              "expected matching rank-2 or rank-3 activation shapes");
  const int64_t width = input.size(-1);
  TORCH_CHECK(width == 256 || width == 1024, "expected normalized width 256 or 1024");
  const int64_t rows = input.numel() / width;
  TORCH_CHECK(rows >= 256 && rows <= 65536 && inv_rms.numel() == rows,
              "row count must use the native 32-lane scale reduction");

  const c10::cuda::CUDAGuard device_guard(input.device());
  auto result = at::empty({width}, input.options());
  C10_CUDA_CHECK(launch_rms_dgamma_columns(
      upstream.const_data_ptr<float>(), input.const_data_ptr<float>(),
      inv_rms.const_data_ptr<float>(), rows, width, columns, result.mutable_data_ptr<float>(),
      c10::cuda::getCurrentCUDAStream().stream()));
  return result;
}
}  // namespace

TORCH_LIBRARY(e113_rms_norm_columns, m) {
  m.def("scale_gradient(Tensor upstream, Tensor input, Tensor inv_rms, int columns) -> Tensor");
}

TORCH_LIBRARY_IMPL(e113_rms_norm_columns, CUDA, m) {
  m.impl("scale_gradient", scale_gradient);
}
