#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {
constexpr int kLanes = 32;
constexpr int kMaxNativeGrid = 32768;

template <int Size>
struct alignas(Size * sizeof(float)) FloatVec {
  float values[Size];
};

template <int Vec, bool RMS, bool Tail>
__device__ __forceinline__ void accumulate(
    const FloatVec<Vec>* dy, const FloatVec<Vec>* x, const float* mean, const float* inverse,
    int rows, int start, int column, FloatVec<Vec>& gamma, FloatVec<Vec>& beta) {
  constexpr int width = RMS ? 256 : 512;
  const int lane = threadIdx.x;
  const bool valid = !Tail || start + lane < rows;
  const float local_inverse = valid ? inverse[start + lane] : 0.0f;
  float local_mean = 0.0f;
  if constexpr (!RMS) {
    local_mean = valid ? mean[start + lane] : 0.0f;
  }
  // Limit unrolling so the operands of one partition need few live registers.
  #pragma unroll 4
  for (int position = 0; position < kLanes; ++position) {
    const int row = start + position;
    const int address = row * (width / Vec) + column;
    const bool read = !Tail || row < rows;
    const FloatVec<Vec> input = read ? x[address] : FloatVec<Vec>{};
    const FloatVec<Vec> upstream = read ? dy[address] : FloatVec<Vec>{};
    const float inv = __shfl_sync(0xffffffff, local_inverse, position);
    float avg = 0.0f;
    if constexpr (!RMS) {
      avg = __shfl_sync(0xffffffff, local_mean, position);
    }
    #pragma unroll
    for (int c = 0; c < Vec; ++c) {
      const float value = RMS ? input.values[c] : __fsub_rn(input.values[c], avg);
      const float product = __fmul_rn(upstream.values[c], value);
      gamma.values[c] = __fmaf_rn(product, inv, gamma.values[c]);
      if constexpr (!RMS) {
        beta.values[c] = __fadd_rn(beta.values[c], upstream.values[c]);
      }
    }
  }
}

template <int Vec, bool RMS>
__global__ void norm_affine_partials(
    const FloatVec<Vec>* dy, const FloatVec<Vec>* x, const float* mean, const float* inverse,
    int rows, int partitions, FloatVec<Vec>* gamma_partial, FloatVec<Vec>* beta_partial) {
  constexpr int width = RMS ? 256 : 512;
  const int partition = blockIdx.y * blockDim.y + threadIdx.y;
  if (partition >= partitions) {
    return;
  }
  const int column = blockIdx.x * kLanes + threadIdx.x;
  FloatVec<Vec> gamma{}, beta{};
  const int first = partition * kLanes;
  if constexpr (RMS) {
    if (first + kLanes <= rows) {
      accumulate<Vec, RMS, false>(dy, x, mean, inverse, rows, first, column, gamma, beta);
    } else {
      accumulate<Vec, RMS, true>(dy, x, mean, inverse, rows, first, column, gamma, beta);
    }
  } else {
    // With 65,536 < M <= 131,072 and width 512, every partition has a full
    // first tile. The original capped grid visits at most one subsequent tile.
    accumulate<Vec, RMS, false>(dy, x, mean, inverse, rows, first, column, gamma, beta);
    const int second = first + kLanes * partitions;
    if (second + kLanes <= rows) {
      accumulate<Vec, RMS, false>(dy, x, mean, inverse, rows, second, column, gamma, beta);
    } else if (second < rows) {
      accumulate<Vec, RMS, true>(dy, x, mean, inverse, rows, second, column, gamma, beta);
    }
  }
  const int target = partition * (width / Vec) + column;
  gamma_partial[target] = gamma;
  if constexpr (!RMS) {
    beta_partial[target] = beta;
  }
}

bool dense_fp32_cuda(const at::Tensor& value, const at::Device& device) {
  return value.device() == device && value.is_cuda() && value.layout() == at::kStrided &&
      value.scalar_type() == at::kFloat && value.is_contiguous() && !value.is_neg() &&
      !value.is_conj() && !value._is_zerotensor();
}

template <int Vec, bool RMS>
void launch(const at::Tensor& dy, const at::Tensor& input, const std::optional<at::Tensor>& mean,
            const at::Tensor& inverse, int rows, int partitions, int warps, cudaStream_t stream,
            at::Tensor& gamma_partial, std::optional<at::Tensor>& beta_partial) {
  using Packed = FloatVec<Vec>;
  const dim3 block(kLanes, warps);
  const dim3 grid(input.size(-1) / (kLanes * Vec), (partitions + warps - 1) / warps);
  norm_affine_partials<Vec, RMS><<<grid, block, 0, stream>>>(
      reinterpret_cast<const Packed*>(dy.const_data_ptr<float>()),
      reinterpret_cast<const Packed*>(input.const_data_ptr<float>()),
      mean.has_value() ? mean->const_data_ptr<float>() : nullptr, inverse.const_data_ptr<float>(), rows, partitions,
      reinterpret_cast<Packed*>(gamma_partial.data_ptr<float>()),
      beta_partial.has_value() ? reinterpret_cast<Packed*>(beta_partial->data_ptr<float>()) : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool RMS>
void dispatch(const at::Tensor& dy, const at::Tensor& input, const std::optional<at::Tensor>& mean,
              const at::Tensor& inverse, int rows, int partitions, int warps, int vec, cudaStream_t stream,
              at::Tensor& gamma_partial, std::optional<at::Tensor>& beta_partial) {
  if (vec == 1) {
    launch<1, RMS>(dy, input, mean, inverse, rows, partitions, warps, stream, gamma_partial, beta_partial);
  } else if (vec == 2) {
    launch<2, RMS>(dy, input, mean, inverse, rows, partitions, warps, stream, gamma_partial, beta_partial);
  } else {
    launch<4, RMS>(dy, input, mean, inverse, rows, partitions, warps, stream, gamma_partial, beta_partial);
  }
}

using Affine = std::tuple<at::Tensor, std::optional<at::Tensor>>;

Affine partials(const at::Tensor& dy, const at::Tensor& input, const std::optional<at::Tensor>& mean,
                const at::Tensor& inverse, int64_t vec, int64_t warps) {
  const bool rms = !mean.has_value();
  const auto device = input.device();
  TORCH_CHECK((vec == 1 || vec == 2 || vec == 4) && (warps == 1 || warps == 2 || warps == 4 || warps == 8),
              "expected a supported vector length and warps per block");
  TORCH_CHECK(dense_fp32_cuda(input, device) && dense_fp32_cuda(dy, device) && dense_fp32_cuda(inverse, device) &&
              (rms || dense_fp32_cuda(*mean, device)), "expected contiguous FP32 operands on one CUDA device");
  TORCH_CHECK((input.dim() == 2 || input.dim() == 3) && dy.sizes() == input.sizes(),
              "expected matching NC rank-2 or rank-3 inputs");
  const int width = input.size(-1);
  TORCH_CHECK(width == (rms ? 256 : 512), "expected RMS width 256 or LayerNorm width 512");
  const auto input_rows = input.numel() / width;
  TORCH_CHECK(input_rows > 65536 && input_rows <= 131072 && inverse.numel() == input_rows &&
              (rms || mean->numel() == input_rows),
              "expected the native large split-row reduction");
  const int rows = static_cast<int>(input_rows);
  const auto align = vec * sizeof(float);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.const_data_ptr<float>()) % align == 0 &&
              reinterpret_cast<uintptr_t>(dy.const_data_ptr<float>()) % align == 0, "unaligned vector operands");

  const c10::cuda::CUDAGuard guard(device);
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  const int native_columns = width / kLanes;
  TORCH_CHECK(properties->major == 12 && properties->minor == 0 && native_columns < properties->multiProcessorCount / 2,
              "expected the SM120 native large split-row branch");
  const int partitions = std::min(kMaxNativeGrid / native_columns, (rows + kLanes - 1) / kLanes);
  auto gamma_partial = at::empty({partitions, width}, input.options());
  std::optional<at::Tensor> beta_partial;
  if (!rms) {
    beta_partial = at::empty_like(gamma_partial);
  }
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  if (rms) {
    dispatch<true>(dy, input, mean, inverse, rows, partitions, warps, vec, stream, gamma_partial, beta_partial);
  } else {
    dispatch<false>(dy, input, mean, inverse, rows, partitions, warps, vec, stream, gamma_partial, beta_partial);
  }
  return {gamma_partial, beta_partial};
}
}  // namespace

TORCH_LIBRARY(e113_norm_affine_large, library) {
  library.def("partials(Tensor dy, Tensor input, Tensor? mean, Tensor inverse, int vec, int warps) -> (Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(e113_norm_affine_large, CUDA, library) {
  library.impl("partials", TORCH_FN(partials));
}
