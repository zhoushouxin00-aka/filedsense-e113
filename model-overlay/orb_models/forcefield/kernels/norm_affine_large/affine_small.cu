#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {
constexpr int kWidth = 512;
constexpr int kRowsPerLane = 8;
constexpr int kRowLanes = 32;
constexpr int kRowsPerTile = kRowsPerLane * kRowLanes;

template <int Vec>
struct alignas(Vec * sizeof(float)) FeatureVec {
  float value[Vec];
};

template <int Columns, int Vec, bool Tail>
__device__ __forceinline__ void update(
    const FeatureVec<Vec>* grad, const FeatureVec<Vec>* input, const float* mean, const float* inverse,
    int rows, int row_start, int column, FeatureVec<Vec>& gamma, FeatureVec<Vec>& beta) {
  float local_mean[(kRowsPerLane + Columns - 1) / Columns]{};
  float local_inverse[(kRowsPerLane + Columns - 1) / Columns]{};
  #pragma unroll
  for (int piece = 0; piece < (kRowsPerLane + Columns - 1) / Columns; ++piece) {
    const int row = row_start + piece * Columns + threadIdx.x;
    if (piece * Columns + threadIdx.x < kRowsPerLane && (!Tail || row < rows)) {
      local_mean[piece] = mean[row];
      local_inverse[piece] = inverse[row];
    }
  }
  #pragma unroll
  for (int position = 0; position < kRowsPerLane; ++position) {
    const int row = row_start + position;
    const bool read = !Tail || row < rows;
    const int address = row * (kWidth / Vec) + column;
    const auto upstream = read ? grad[address] : FeatureVec<Vec>{};
    const auto x = read ? input[address] : FeatureVec<Vec>{};
    const float avg = __shfl_sync(0xffffffff, local_mean[position / Columns], position % Columns, Columns);
    const float inv = __shfl_sync(0xffffffff, local_inverse[position / Columns], position % Columns, Columns);
    #pragma unroll
    for (int c = 0; c < Vec; ++c) {
      const float product = __fmul_rn(upstream.value[c], __fsub_rn(x.value[c], avg));
      gamma.value[c] = __fmaf_rn(product, inv, gamma.value[c]);
      beta.value[c] = __fadd_rn(beta.value[c], upstream.value[c]);
    }
  }
}

template <int Columns, int Vec>
__global__ void reverse_affine_columns(
    const FeatureVec<Vec>* grad, const FeatureVec<Vec>* input, const float* mean, const float* inverse,
    int rows, float* gamma, float* beta) {
  const int column = blockIdx.x * Columns + threadIdx.x;
  const int row_lane = threadIdx.y;
  FeatureVec<Vec> g{}, b{};
  int tile = 0;
  for (; tile + kRowsPerTile <= rows; tile += kRowsPerTile) {
    update<Columns, Vec, false>(grad, input, mean, inverse, rows,
                                 tile + row_lane * kRowsPerLane, column, g, b);
  }
  if (tile < rows) {
    update<Columns, Vec, true>(grad, input, mean, inverse, rows,
                                tile + row_lane * kRowsPerLane, column, g, b);
  }

  constexpr int channels = Columns * Vec;
  __shared__ float g_lanes[kRowLanes][channels + 1];
  __shared__ float b_lanes[kRowLanes][channels + 1];
  #pragma unroll
  for (int c = 0; c < Vec; ++c) {
    g_lanes[row_lane][threadIdx.x * Vec + c] = g.value[c];
    b_lanes[row_lane][threadIdx.x * Vec + c] = b.value[c];
  }
  __syncthreads();
  const int thread = row_lane * Columns + threadIdx.x;
  const int lane = thread & 31;
  #pragma unroll
  for (int channel = thread >> 5; channel < channels; channel += Columns) {
    float dg = g_lanes[lane][channel];
    float db = b_lanes[lane][channel];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dg = __fadd_rn(dg, __shfl_xor_sync(0xffffffff, dg, offset));
      db = __fadd_rn(db, __shfl_xor_sync(0xffffffff, db, offset));
    }
    if (lane == 0) {
      gamma[blockIdx.x * channels + channel] = dg;
      beta[blockIdx.x * channels + channel] = db;
    }
  }
}

template <int Columns, int Vec>
void launch(const at::Tensor& grad, const at::Tensor& input, const at::Tensor& mean, const at::Tensor& inverse,
            cudaStream_t stream, at::Tensor& gamma, at::Tensor& beta) {
  using V = FeatureVec<Vec>;
  reverse_affine_columns<Columns, Vec><<<kWidth / (Columns * Vec), dim3(Columns, kRowLanes), 0, stream>>>(
      reinterpret_cast<const V*>(grad.const_data_ptr<float>()),
      reinterpret_cast<const V*>(input.const_data_ptr<float>()), mean.const_data_ptr<float>(),
      inverse.const_data_ptr<float>(), input.size(0), gamma.data_ptr<float>(), beta.data_ptr<float>());
}

std::tuple<at::Tensor, at::Tensor> affine(
    const at::Tensor& grad, const at::Tensor& input, const at::Tensor& mean, const at::Tensor& inverse,
    int64_t columns, int64_t vec) {
  const auto device = input.device();
  const auto dense = [device](const at::Tensor& t) {
    return t.is_cuda() && t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous() &&
        !t.is_neg() && !t.is_conj() && !t._is_zerotensor();
  };
  TORCH_CHECK(dense(grad) && dense(input) && dense(mean) && dense(inverse), "expected dense CUDA FP32");
  TORCH_CHECK(input.dim() == 2 && grad.sizes() == input.sizes() && input.size(1) == kWidth &&
              input.size(0) >= 256 && input.size(0) <= 65536 && mean.numel() == input.size(0) &&
              inverse.numel() == input.size(0), "expected native unsplit width-512 LayerNorm geometry");
  TORCH_CHECK((columns == 4 || columns == 8 || columns == 16) &&
              (vec == 1 || (vec == 2 && columns <= 8)), "unsupported column geometry");
  const int align = vec * sizeof(float);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.const_data_ptr<float>()) % align == 0 &&
              reinterpret_cast<uintptr_t>(grad.const_data_ptr<float>()) % align == 0, "unaligned vector loads");
  const c10::cuda::CUDAGuard guard(device);
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 12 && properties->minor == 0, "expected SM120");
  auto gamma = at::empty({kWidth}, input.options());
  auto beta = at::empty_like(gamma);
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  if (columns == 4 && vec == 1) {
    launch<4, 1>(grad, input, mean, inverse, stream, gamma, beta);
  } else if (columns == 4) {
    launch<4, 2>(grad, input, mean, inverse, stream, gamma, beta);
  } else if (columns == 8 && vec == 1) {
    launch<8, 1>(grad, input, mean, inverse, stream, gamma, beta);
  } else if (columns == 8) {
    launch<8, 2>(grad, input, mean, inverse, stream, gamma, beta);
  } else {
    launch<16, 1>(grad, input, mean, inverse, stream, gamma, beta);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gamma, beta};
}
}  // namespace

TORCH_LIBRARY(e113_norm_affine_small, library) {
  library.def("reverse(Tensor grad, Tensor input, Tensor mean, Tensor inverse, int columns, int vec) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_norm_affine_small, CUDA, library) {
  library.impl("reverse", TORCH_FN(affine));
}
