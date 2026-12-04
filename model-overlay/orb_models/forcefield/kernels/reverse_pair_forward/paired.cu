#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

namespace {
struct Moments {
  float mean;
  float sum;
};

__device__ __forceinline__ void update(Moments& value, float x, float inverse_count) {
  const float delta = __fsub_rn(x, value.mean);
  value.mean = __fmaf_rn(delta, inverse_count, value.mean);
  value.sum = __fmaf_rn(delta, __fsub_rn(x, value.mean), value.sum);
}

__device__ __forceinline__ Moments combine(Moments first, Moments second, float count) {
  // Width 512 uses the same power-of-two counts on both sides of every level.
  const float delta = __fsub_rn(first.mean, second.mean);
  const float square = __fmul_rn(__fmul_rn(delta, delta), count);
  return {__fmaf_rn(second.mean, 0.5f, __fmul_rn(first.mean, 0.5f)),
          __fmaf_rn(square, 0.5f, __fadd_rn(first.sum, second.sum))};
}

__device__ __forceinline__ Moments warp_moments(float4 x) {
  Moments value{0.0f, 0.0f};
  update(value, x.x, 1.0f);
  update(value, x.y, 0.5f);
  update(value, x.z, 1.0f / 3.0f);
  update(value, x.w, 0.25f);
  #pragma unroll
  for (int offset = 16, count = 4; offset > 0; offset >>= 1, count *= 2) {
    const Moments other{__shfl_down_sync(0xffffffff, value.mean, offset),
                        __shfl_down_sync(0xffffffff, value.sum, offset)};
    value = combine(value, other, static_cast<float>(count));
  }
  return value;
}

__device__ __forceinline__ float affine(float x, float mean, float inverse, float weight, float bias) {
  return __fmaf_rn(weight, __fmul_rn(inverse, __fsub_rn(x, mean)), bias);
}

__device__ __forceinline__ void write_row(
    float4* packed, float4* normalized, int row, int column, float4 value, float2 stats,
    const float4* weight, const float4* bias) {
  const auto gamma = weight[column];
  const auto beta = bias[column];
  packed[row * 128 + column] = value;
  normalized[row * 128 + column] = make_float4(
      affine(value.x, stats.x, stats.y, gamma.x, beta.x),
      affine(value.y, stats.x, stats.y, gamma.y, beta.y),
      affine(value.z, stats.x, stats.y, gamma.z, beta.z),
      affine(value.w, stats.x, stats.y, gamma.w, beta.w));
}

template <bool Compact>
__global__ void paired_reverse_forward(
    const float4* edges, const float4* baseline, const float4* weight, const float4* bias,
    const float* cutoff, const int64_t* reverse, const bool* valid, const int32_t* owners,
    float4* packed, float4* residual, float4* normalized, float* mean, float* inverse, float eps) {
  const int owner = Compact ? owners[blockIdx.x] : static_cast<int>(blockIdx.x);
  const bool exists = valid[owner];
  const int mate = exists ? static_cast<int>(reverse[owner]) : owner;
  if (!Compact && exists && mate < owner) {
    return;
  }
  const bool distinct = exists && mate != owner;
  const int thread = threadIdx.x;
  const int half = thread >> 6;
  const int column = thread & 63;
  const int row = half == 0 ? owner : mate;
  const bool read = (half == 0 || exists) && cutoff[row] > 0.0f;
  const float4 value = read ? edges[row * 64 + column] : make_float4(0, 0, 0, 0);

  __shared__ Moments warp[4];
  __shared__ float2 stats[2];
  const Moments local = warp_moments(value);
  if ((thread & 31) == 0) {
    warp[thread >> 5] = local;
  }
  __syncthreads();
  if (thread == 0 || (thread == 64 && distinct)) {
    const int left = half * 2;
    const int right = left ^ 2;
    // Preserve the join orientation separately for each output row.
    const Moments even = combine(warp[left], warp[right], 128.0f);
    const Moments odd = combine(warp[left + 1], warp[right + 1], 128.0f);
    const Moments all = combine(even, odd, 256.0f);
    const float rstd = rsqrtf(__fadd_rn(__fmul_rn(all.sum, 0.001953125f), eps));
    stats[half] = make_float2(all.mean, rstd);
    mean[row] = all.mean;
    inverse[row] = rstd;
  }
  __syncthreads();

  write_row(packed, normalized, owner, thread, value, stats[0], weight, bias);
  if (distinct) {
    write_row(packed, normalized, mate, thread ^ 64, value, stats[1], weight, bias);
  }
  if (half == 0 || distinct) {
    const auto prior = baseline[row * 64 + column];
    residual[row * 64 + column] = make_float4(
        __fadd_rn(prior.x, value.x), __fadd_rn(prior.y, value.y),
        __fadd_rn(prior.z, value.z), __fadd_rn(prior.w, value.w));
  }
}

using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

Outputs forward(const at::Tensor& edges, const at::Tensor& baseline,
                const at::Tensor& weight, const at::Tensor& bias, const at::Tensor& cutoff,
                const at::Tensor& reverse, const at::Tensor& valid,
                const std::optional<at::Tensor>& owners, double eps) {
  const c10::cuda::CUDAGuard guard(edges.device());
  const auto rows = edges.size(0);
  auto packed = at::empty({rows, 512}, edges.options());
  auto normalized = at::empty_like(packed);
  auto residual = at::empty_like(edges);
  auto mean = at::empty({rows, 1}, edges.options());
  auto inverse = at::empty_like(mean);
  const auto float4_read = [](const at::Tensor& tensor) {
    return reinterpret_cast<const float4*>(tensor.const_data_ptr<float>());
  };
  const auto float4_write = [](at::Tensor& tensor) {
    return reinterpret_cast<float4*>(tensor.data_ptr<float>());
  };
  const auto stream = at::cuda::getCurrentCUDAStream(edges.get_device());
  auto kernel = owners.has_value() ? paired_reverse_forward<true> : paired_reverse_forward<false>;
  const auto grid = owners.has_value() ? owners->numel() : rows;
  kernel<<<grid, 128, 0, stream>>>(
      float4_read(edges), float4_read(baseline), float4_read(weight), float4_read(bias),
      cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
      owners.has_value() ? owners->const_data_ptr<int32_t>() : nullptr, float4_write(packed),
      float4_write(residual), float4_write(normalized), mean.data_ptr<float>(), inverse.data_ptr<float>(), eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, residual, normalized, mean, inverse};
}
}  // namespace

TORCH_LIBRARY(e113_reverse_pair_forward, library) {
  library.def("launch(Tensor edges, Tensor baseline, Tensor weight, Tensor bias, Tensor cutoff, "
              "Tensor reverse, Tensor valid, Tensor? owners, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_reverse_pair_forward, CUDA, library) {
  library.impl("launch", TORCH_FN(forward));
}
