#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#ifdef E113_REVERSE_NORM_ROW_EXPERIMENT
#include <cstdint>
#include <limits>
#include <torch/library.h>
#endif

namespace {
constexpr int kWidth = 512;
constexpr int kWarp = 32;
constexpr int kVector = 4;
constexpr int kVectorTurns = kWidth / (kWarp * kVector);
#ifdef E113_REVERSE_NORM_ROW_EXPERIMENT
constexpr int kIncumbentWarps = 8;
#endif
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

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                     __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__global__ void reduce_reverse_partials_w512_kernel(
    const float4* __restrict__ partials,
    int num_partials,
    float4* __restrict__ out) {
  // 128 float4 columns (512 floats): 4 CTAs x dim3(32, 8)
  __shared__ float4 sdata[8][32];
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int col4 = blockIdx.x * 32 + lane;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < 128) {
    for (int r = wy; r < num_partials; r += 8) {
      acc = add4(acc, partials[static_cast<int64_t>(r) * 128 + col4]);
    }
  }
  sdata[wy][lane] = acc;
  __syncthreads();
  if (wy == 0 && col4 < 128) {
    float4 s = sdata[0][lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = add4(s, sdata[w][lane]);
    }
    out[col4] = s;
  }
}

template <int Warps, bool InlinePowers>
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
    float4* __restrict__ weight_partials,
    int rows) {
  __shared__ float4 sW[Warps][kWidth / kVector];
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  float4 rw[kVectorTurns];
  float4 dw_acc[kVectorTurns];
  #pragma unroll
  for (int turn = 0; turn < kVectorTurns; ++turn) {
    rw[turn] = weight[lane + turn * kWarp];
    dw_acc[turn] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  const int row_stride = gridDim.x * Warps;
  for (int row = blockIdx.x * Warps + wy; row < rows; row += row_stride) {
    const int64_t row_base = static_cast<int64_t>(row) * (kWidth / kVector);
    const float center = mean[row];
    const float inv = rstd[row];
    // Pinned ATen uses r*r and (r*r)*r for these two float32 powers.
    const float r_squared = InlinePowers ? __fmul_rn(inv, inv) : squared[row];
    const float r_cubed = InlinePowers ? __fmul_rn(r_squared, inv) : cubed[row];
    Float4Sum weighted_sum, centered_weighted_sum, incoming_sum, centered_incoming_sum, product_sum;

    float4 rx[kVectorTurns];
    float4 rg[kVectorTurns];
    float4 ru[kVectorTurns];

    #pragma unroll
    for (int turn = 0; turn < kVectorTurns; ++turn) {
      const int64_t i = row_base + lane + turn * kWarp;
      rx[turn] = subtract(input[i], center);
      rg[turn] = gradient[i];
      ru[turn] = incoming[i];
      const float4 weighted = multiply(rg[turn], rw[turn]);
      weighted_sum.add(weighted);
      centered_weighted_sum.add(multiply(weighted, rx[turn]));
      incoming_sum.add(ru[turn]);
      centered_incoming_sum.add(multiply(ru[turn], rx[turn]));
      product_sum.add(multiply(ru[turn], weighted));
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
      const int64_t i = row_base + lane + turn * kWarp;
      const float4 x = rx[turn];
      const float4 raw = rg[turn];
      const float4 w = rw[turn];
      const float4 weighted = multiply(raw, w);
      const float4 u = ru[turn];
      float4 dx, dg, dw;
      finish_element(x.x, raw.x, w.x, weighted.x, u.x, inv, r_squared, r_cubed, sum, dx.x, dg.x, dw.x);
      finish_element(x.y, raw.y, w.y, weighted.y, u.y, inv, r_squared, r_cubed, sum, dx.y, dg.y, dw.y);
      finish_element(x.z, raw.z, w.z, weighted.z, u.z, inv, r_squared, r_cubed, sum, dx.z, dg.z, dw.z);
      finish_element(x.w, raw.w, w.w, weighted.w, u.w, inv, r_squared, r_cubed, sum, dx.w, dg.w, dw.w);
      input_result[i] = dx;
      grad_result[i] = dg;
      dw_acc[turn] = add4(dw_acc[turn], dw);
    }
  }

  #pragma unroll
  for (int turn = 0; turn < kVectorTurns; ++turn) {
    sW[wy][lane + turn * kWarp] = dw_acc[turn];
  }
  __syncthreads();

  if (wy == 0) {
    const int64_t cta_base = static_cast<int64_t>(blockIdx.x) * (kWidth / kVector);
    #pragma unroll
    for (int turn = 0; turn < kVectorTurns; ++turn) {
      const int col = lane + turn * kWarp;
      float4 s = sW[0][col];
      #pragma unroll
      for (int w = 1; w < Warps; ++w) {
        s = add4(s, sW[w][col]);
      }
      weight_partials[cta_base + col] = s;
    }
  }
}

template <int Warps, bool InlinePowers = false>
std::tuple<at::Tensor, at::Tensor, at::Tensor> launch_rows(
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
  const int rows = input.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  const int num_ctas = std::min<int>(std::max<int>(1, (rows + Warps * 4 - 1) / (Warps * 4)), 560);
  if (num_ctas == 1) {
    auto dweight = at::empty_like(weight);
    reduce_and_finish_reverse_layer_norm<Warps, InlinePowers><<<1, dim3(kWarp, Warps), 0, stream>>>(
        reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(grad.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(incoming.const_data_ptr<float>()),
        mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
        InlinePowers ? nullptr : squared.const_data_ptr<float>(),
        InlinePowers ? nullptr : cubed.const_data_ptr<float>(),
        reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(dg.mutable_data_ptr<float>()),
        reinterpret_cast<float4*>(dweight.mutable_data_ptr<float>()), rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dg, dweight};
  }
  auto partials = at::empty({num_ctas, kWidth}, weight.options());
  auto dweight = at::empty_like(weight);
  reduce_and_finish_reverse_layer_norm<Warps, InlinePowers><<<num_ctas, dim3(kWarp, Warps), 0, stream>>>(
      reinterpret_cast<const float4*>(input.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(grad.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(incoming.const_data_ptr<float>()),
      mean.const_data_ptr<float>(), rstd.const_data_ptr<float>(),
      InlinePowers ? nullptr : squared.const_data_ptr<float>(),
      InlinePowers ? nullptr : cubed.const_data_ptr<float>(),
      reinterpret_cast<float4*>(dx.mutable_data_ptr<float>()),
      reinterpret_cast<float4*>(dg.mutable_data_ptr<float>()),
      reinterpret_cast<float4*>(partials.mutable_data_ptr<float>()), rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  reduce_reverse_partials_w512_kernel<<<4, dim3(32, 8), 0, stream>>>(
      reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
      num_ctas,
      reinterpret_cast<float4*>(dweight.mutable_data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dg, dweight};
}

#ifdef E113_REVERSE_NORM_ROW_EXPERIMENT
template <int Warps>
std::tuple<at::Tensor, at::Tensor, at::Tensor> trial_geometry(
    const at::Tensor& input, const at::Tensor& grad, const at::Tensor& weight, const at::Tensor& incoming,
    const at::Tensor& mean, const at::Tensor& rstd, bool inline_powers) {
  if (inline_powers) {
    return launch_rows<Warps, true>(input, grad, weight, incoming, mean, rstd, {}, {});
  }
  const auto squared = rstd.pow(2);
  const auto cubed = rstd.pow(3);
  return launch_rows<Warps>(input, grad, weight, incoming, mean, rstd, squared, cubed);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> trial(
    const at::Tensor& input, const at::Tensor& grad, const at::Tensor& weight, const at::Tensor& incoming,
    const at::Tensor& mean, const at::Tensor& rstd, int64_t warps, bool inline_powers) {
  const auto dense = [&input](const at::Tensor& t) {
    return t.is_cuda() && t.device() == input.device() && t.scalar_type() == at::kFloat &&
        t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg() && !t.is_conj() &&
        !t._is_zerotensor() && reinterpret_cast<std::uintptr_t>(t.const_data_ptr<float>()) % 16 == 0;
  };
  TORCH_CHECK(dense(input) && dense(grad) && dense(weight) && dense(incoming) && dense(mean) && dense(rstd),
              "Expected contiguous aligned CUDA FP32 operands");
  TORCH_CHECK(input.dim() == 2 && input.size(1) == kWidth && input.size(0) >= 32 &&
              input.numel() <= std::numeric_limits<int32_t>::max() &&
              grad.sizes() == input.sizes() && incoming.sizes() == input.sizes() &&
              weight.dim() == 1 && weight.size(0) == kWidth &&
              mean.numel() == input.size(0) && rstd.numel() == input.size(0),
              "Expected the fused reverse LayerNorm row geometry");
  switch (warps) {
    case 4:
      return trial_geometry<4>(input, grad, weight, incoming, mean, rstd, inline_powers);
    case kIncumbentWarps:
      return trial_geometry<kIncumbentWarps>(input, grad, weight, incoming, mean, rstd, inline_powers);
    case 12:
      return trial_geometry<12>(input, grad, weight, incoming, mean, rstd, inline_powers);
  }
  TORCH_CHECK(false, "Expected four, eight or twelve warps per CTA");
}
#endif
} // namespace

#ifndef E113_REVERSE_NORM_ROW_EXPERIMENT
std::tuple<at::Tensor, at::Tensor, at::Tensor> reduce_reverse_layer_norm_rows_cuda(
    const at::Tensor& input, const at::Tensor& grad, const at::Tensor& weight, const at::Tensor& incoming,
    const at::Tensor& mean, const at::Tensor& rstd, const at::Tensor& squared, const at::Tensor& cubed) {
  if (!squared.defined() || !cubed.defined()) {
    return launch_rows<4, true>(input, grad, weight, incoming, mean, rstd, squared, cubed);
  }
  return launch_rows<4, false>(input, grad, weight, incoming, mean, rstd, squared, cubed);
}
#else
TORCH_LIBRARY(e113_reverse_norm_row_experiment, library) {
  library.def("rows(Tensor input, Tensor grad, Tensor weight, Tensor incoming, Tensor mean, Tensor rstd, "
              "int warps, bool inline_powers) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(e113_reverse_norm_row_experiment, CUDA, library) {
  library.impl("rows", TORCH_FN(trial));
}
#endif
