#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int kWidth = 512;
constexpr int kWarp = 32;
constexpr int kVector = 4;
constexpr int kVectorTurns = kWidth / (kWarp * kVector);
constexpr int kWarps = 8;
constexpr float kInvWidth = 1.0f / kWidth;
constexpr unsigned kWarpMask = 0xffffffff;

// The frozen ATen contiguous row reduction keeps one accumulator per
// float4 component, combines them in component order, and then shuffles
// offsets 16, 8, 4, 2 and 1. Keep that sequence for each of the five sums.
struct Float4Sum {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 0.0f;

  __device__ void add(float4 term) {
    x = __fadd_rn(x, term.x);
    y = __fadd_rn(y, term.y);
    z = __fadd_rn(z, term.z);
    w = __fadd_rn(w, term.w);
  }

  __device__ float finish() const {
    float value = __fadd_rn(__fadd_rn(__fadd_rn(x, y), z), w);
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
      value = __fadd_rn(value, __shfl_down_sync(kWarpMask, value, offset));
    }
    return __shfl_sync(kWarpMask, value, 0);
  }
};

__device__ float4 multiply(float4 a, float4 b) {
  return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y),
                     __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}

__device__ float4 subtract(float4 value, float mean) {
  return make_float4(__fsub_rn(value.x, mean), __fsub_rn(value.y, mean),
                     __fsub_rn(value.z, mean), __fsub_rn(value.w, mean));
}

struct RowSums {
  float weighted;
  float centered_weighted;
  float incoming;
  float centered_incoming;
  float correction;
};

__device__ void finish_element(float x, float grad, float weight, float weighted, float incoming,
                               float rstd, float squared, float cubed, RowSums sum,
                               float& dx, float& dg, float& dw) {
  const float first = __fmul_rn(__fmul_rn(__fmul_rn(x, cubed), sum.correction), kInvWidth);
  const float second = __fmul_rn(
      __fmul_rn(__fmul_rn(sum.centered_incoming, cubed), kInvWidth),
      __fsub_rn(__fmul_rn(sum.weighted, kInvWidth), weighted));
  const float third = __fmul_rn(
      __fmul_rn(__fmul_rn(sum.centered_weighted, cubed), kInvWidth),
      __fsub_rn(__fmul_rn(sum.incoming, kInvWidth), incoming));
  dx = __fadd_rn(__fadd_rn(first, second), third);

  const float centered_term = __fmul_rn(__fmul_rn(x, squared), sum.centered_incoming);
  const float projected = __fsub_rn(
      __fsub_rn(__fmul_rn(incoming, kWidth), sum.incoming), centered_term);
  dg = __fmul_rn(__fmul_rn(__fmul_rn(weight, rstd), kInvWidth), projected);
  dw = __fmul_rn(grad, __fmul_rn(__fmul_rn(rstd, kInvWidth), projected));
}

__global__ void reduce_and_finish_reverse_layer_norm(
    const float4* __restrict__ input,
    const float4* __restrict__ gradient,
    const float4* __restrict__ weight,
    const float4* __restrict__ incoming,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    const float* __restrict__ squared,
    const float* __restrict__ cubed,
    float4* __restrict__ input_result,
    float4* __restrict__ grad_result,
    float4* __restrict__ weight_terms,
    int rows) {
  const int row = blockIdx.x * kWarps + threadIdx.y;
  if (row >= rows) return;
  const int row_base = row * (kWidth / kVector);
  const int lane = threadIdx.x;
  const float center = mean[row];
  const float r_squared = squared[row];
  const float r_cubed = cubed[row];
  const float inv = rstd[row];
  Float4Sum weighted_sum, centered_weighted_sum, incoming_sum, centered_incoming_sum, product_sum;

  #pragma unroll
  for (int turn = 0; turn < kVectorTurns; ++turn) {
    const int group = lane + turn * kWarp;
    const int i = row_base + group;
    const float4 x = subtract(input[i], center);
    const float4 weighted = multiply(gradient[i], weight[group]);
    const float4 u = incoming[i];
    weighted_sum.add(weighted);
    centered_weighted_sum.add(multiply(weighted, x));
    incoming_sum.add(u);
    centered_incoming_sum.add(multiply(u, x));
    product_sum.add(multiply(u, weighted));
  }

  RowSums sum{weighted_sum.finish(), centered_weighted_sum.finish(),
              incoming_sum.finish(), centered_incoming_sum.finish(), 0.0f};
  const float pre = __fsub_rn(__fmul_rn(__fmul_rn(sum.incoming, sum.weighted), kInvWidth),
                            product_sum.finish());
  const float post = __fmul_rn(
      __fmul_rn(__fmul_rn(r_squared, sum.centered_weighted), sum.centered_incoming),
      3.0f * kInvWidth);
  sum.correction = __fadd_rn(pre, post);

  #pragma unroll
  for (int turn = 0; turn < kVectorTurns; ++turn) {
    const int group = lane + turn * kWarp;
    const int i = row_base + group;
    const float4 x = subtract(input[i], center);
    const float4 raw = gradient[i];
    const float4 w = weight[group];
    const float4 weighted = multiply(raw, w);
    const float4 u = incoming[i];
    float4 dx, dg, dw;
    finish_element(x.x, raw.x, w.x, weighted.x, u.x, inv, r_squared, r_cubed, sum, dx.x, dg.x, dw.x);
    finish_element(x.y, raw.y, w.y, weighted.y, u.y, inv, r_squared, r_cubed, sum, dx.y, dg.y, dw.y);
    finish_element(x.z, raw.z, w.z, weighted.z, u.z, inv, r_squared, r_cubed, sum, dx.z, dg.z, dw.z);
    finish_element(x.w, raw.w, w.w, weighted.w, u.w, inv, r_squared, r_cubed, sum, dx.w, dg.w, dw.w);
    input_result[i] = dx;
    grad_result[i] = dg;
    weight_terms[i] = dw;
  }
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> reduce_reverse_layer_norm_rows_cuda(
    const at::Tensor& input,
    const at::Tensor& grad,
    const at::Tensor& weight,
    const at::Tensor& incoming,
    const at::Tensor& mean,
    const at::Tensor& rstd,
    const at::Tensor& squared,
    const at::Tensor& cubed) {
  const c10::cuda::CUDAGuard guard(input.device());
  auto dx = at::empty_like(input);
  auto dg = at::empty_like(grad);
  auto weight_terms = at::empty_like(input);
  const int rows = input.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  reduce_and_finish_reverse_layer_norm<<<(rows + kWarps - 1) / kWarps, dim3(kWarp, kWarps), 0, stream>>>(
      reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(grad.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(incoming.const_data_ptr<float>()),
      mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(), squared.const_data_ptr<float>(),
      cubed.const_data_ptr<float>(), reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
      reinterpret_cast<float4*>(dg.mutable_data_ptr<float>()),
      reinterpret_cast<float4*>(weight_terms.mutable_data_ptr<float>()), rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dg, weight_terms.sum(0)};
}
