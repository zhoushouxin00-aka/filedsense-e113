#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace {

constexpr int kWarp = 32;
constexpr int kVec = 4;
constexpr int kWarps = 4;
constexpr unsigned kFullMask = 0xffffffffu;

struct Float4Sum {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 0.0f;

  __device__ __forceinline__ void add(float4 v) {
    x = __fadd_rn(x, v.x);
    y = __fadd_rn(y, v.y);
    z = __fadd_rn(z, v.z);
    w = __fadd_rn(w, v.w);
  }

  __device__ __forceinline__ float finish() const {
    float val = __fadd_rn(__fadd_rn(__fadd_rn(x, y), z), w);
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
      val = __fadd_rn(val, __shfl_down_sync(kFullMask, val, offset));
    }
    return __shfl_sync(kFullMask, val, 0);
  }
};

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                     __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_sub(float4 a, float4 b) {
  return make_float4(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y),
                     __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
  return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y),
                     __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_scale(float4 a, float s) {
  return make_float4(__fmul_rn(a.x, s), __fmul_rn(a.y, s),
                     __fmul_rn(a.z, s), __fmul_rn(a.w, s));
}

__device__ __forceinline__ float4 f4_neg(float4 a) {
  return make_float4(-a.x, -a.y, -a.z, -a.w);
}

template <int Width, int Warps>
__global__ void rms_input_first_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ Weight,
    const float4* __restrict__ Upstream,
    const float* __restrict__ Inv,
    float4* __restrict__ Output,
    float* __restrict__ Cross,
    float* __restrict__ InvCubed,
    int rows) {
  constexpr int kTurns = Width / (kWarp * kVec);
  constexpr float kInvWidth = 1.0f / static_cast<float>(Width);
  const int row = blockIdx.x * Warps + threadIdx.y;
  if (row >= rows) return;

  const int lane = threadIdx.x;
  const int row_base = row * (Width / kVec);
  const float inv_r = Inv[row];
  const float inv_sq = __fmul_rn(inv_r, inv_r);
  const float cubed_r = __fmul_rn(inv_sq, inv_r);

  float4 rx[kTurns];
  float4 ru[kTurns];
  float4 rw[kTurns];
  Float4Sum cross_sum;

  #pragma unroll
  for (int t = 0; t < kTurns; ++t) {
    const int col = lane + t * kWarp;
    rx[t] = X[row_base + col];
    ru[t] = Upstream[row_base + col];
    rw[t] = Weight[col];
    cross_sum.add(f4_mul(rx[t], f4_mul(ru[t], rw[t])));
  }

  const float cross_r = cross_sum.finish();
  if (lane == 0) {
    Cross[row] = cross_r;
    InvCubed[row] = cubed_r;
  }

  #pragma unroll
  for (int t = 0; t < kTurns; ++t) {
    const int col = lane + t * kWarp;
    const float4 direct = f4_scale(f4_mul(ru[t], rw[t]), inv_r);
    const float4 corr = f4_scale(f4_scale(f4_scale(rx[t], cubed_r), kInvWidth), cross_r);
    Output[row_base + col] = f4_sub(direct, corr);
  }
}

template <int Width, int Warps, bool NeedsX, bool NeedsWeight, bool NeedsUpstream, bool NeedsInv>
__global__ void rms_input_second_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ Weight,
    const float4* __restrict__ Upstream,
    const float* __restrict__ Inv,
    const float4* __restrict__ Direction,
    const float* __restrict__ Cross,
    const float* __restrict__ InvCubed,
    float4* __restrict__ GradX,
    float4* __restrict__ WeightTerms,
    float4* __restrict__ GradUpstream,
    float* __restrict__ GradInv,
    int rows) {
  constexpr int kTurns = Width / (kWarp * kVec);
  constexpr float kInvWidth = 1.0f / static_cast<float>(Width);
  const int row = blockIdx.x * Warps + threadIdx.y;
  if (row >= rows) return;

  const int lane = threadIdx.x;
  const int row_base = row * (Width / kVec);
  const float inv_r = (NeedsUpstream || NeedsWeight || NeedsInv) ? Inv[row] : 0.0f;
  const float cubed_r = InvCubed[row];
  const float cross_r = (NeedsInv || NeedsX) ? Cross[row] : 0.0f;

  float4 rx[kTurns];
  float4 rdir[kTurns];
  float4 ru[kTurns];
  float4 rw[kTurns];
  Float4Sum cross_bar_sum, direct_inv_sum, cubed_inv_sum;

  #pragma unroll
  for (int t = 0; t < kTurns; ++t) {
    const int col = lane + t * kWarp;
    rx[t] = X[row_base + col];
    rdir[t] = Direction[row_base + col];
    if constexpr (NeedsInv || NeedsX || NeedsWeight) {
      ru[t] = Upstream[row_base + col];
    }
    if constexpr (NeedsInv || NeedsX || NeedsUpstream) {
      rw[t] = Weight[col];
    }

    const float4 coeff = f4_scale(f4_scale(rx[t], cubed_r), kInvWidth);
    const float4 neg_dir = f4_neg(rdir[t]);
    cross_bar_sum.add(f4_mul(neg_dir, coeff));
    if constexpr (NeedsInv) {
      const float4 scaled = f4_mul(ru[t], rw[t]);
      const float4 pre_coeff_bar = f4_scale(f4_scale(neg_dir, cross_r), kInvWidth);
      direct_inv_sum.add(f4_mul(rdir[t], scaled));
      cubed_inv_sum.add(f4_mul(pre_coeff_bar, rx[t]));
    }
  }

  const float cross_bar_r = cross_bar_sum.finish();
  if constexpr (NeedsInv) {
    const float direct_bar = direct_inv_sum.finish();
    const float cubed_bar = cubed_inv_sum.finish();
    if (lane == 0) {
      const float three_inv2 = __fmul_rn(3.0f, __fmul_rn(inv_r, inv_r));
      GradInv[row] = __fadd_rn(direct_bar, __fmul_rn(cubed_bar, three_inv2));
    }
  }

  if constexpr (NeedsX || NeedsUpstream || NeedsWeight) {
    #pragma unroll
    for (int t = 0; t < kTurns; ++t) {
      const int col = lane + t * kWarp;
      if constexpr (NeedsX) {
        const float4 scaled = f4_mul(ru[t], rw[t]);
        const float4 pre_coeff_bar = f4_scale(f4_scale(f4_neg(rdir[t]), cross_r), kInvWidth);
        GradX[row_base + col] = f4_add(f4_scale(scaled, cross_bar_r), f4_scale(pre_coeff_bar, cubed_r));
      }
      if constexpr (NeedsUpstream || NeedsWeight) {
        const float4 scaled_bar = f4_add(f4_scale(rdir[t], inv_r), f4_scale(rx[t], cross_bar_r));
        if constexpr (NeedsUpstream) {
          GradUpstream[row_base + col] = f4_mul(scaled_bar, rw[t]);
        }
        if constexpr (NeedsWeight) {
          WeightTerms[row_base + col] = f4_mul(scaled_bar, ru[t]);
        }
      }
    }
  }
}

template <int Width, int Warps, bool HasUpstream, bool NeedsX, bool NeedsWeight>
__global__ void rms_terminal_vjp_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ Weight,
    const float* __restrict__ Inv,
    const float4* __restrict__ Upstream,
    const float* __restrict__ StatDir,
    float4* __restrict__ InputGrad,
    float4* __restrict__ WeightTerms,
    int rows) {
  constexpr int kTurns = Width / (kWarp * kVec);
  constexpr float kInvWidth = 1.0f / static_cast<float>(Width);
  constexpr bool kRowNeeded = NeedsX && HasUpstream;
  constexpr bool kWeightNeeded = NeedsWeight && HasUpstream;
  const int row = blockIdx.x * Warps + threadIdx.y;
  if (row >= rows) return;

  const int lane = threadIdx.x;
  const int row_base = row * (Width / kVec);
  const float inv_r = Inv[row];
  const float cubed_r = NeedsX ? __fmul_rn(__fmul_rn(inv_r, inv_r), inv_r) : 0.0f;
  const float stat_dir_r = NeedsX ? StatDir[row] : 0.0f;

  float4 rx[kTurns];
  float4 ru[kTurns];
  float4 rw[kTurns];
  Float4Sum cross_sum;

  #pragma unroll
  for (int t = 0; t < kTurns; ++t) {
    const int col = lane + t * kWarp;
    rx[t] = X[row_base + col];
    if constexpr (HasUpstream) {
      ru[t] = Upstream[row_base + col];
    }
    if constexpr (kRowNeeded) {
      rw[t] = Weight[col];
      cross_sum.add(f4_mul(rx[t], f4_mul(ru[t], rw[t])));
    }
    if constexpr (kWeightNeeded) {
      const float4 norm_x = f4_scale(rx[t], inv_r);
      WeightTerms[row_base + col] = f4_mul(ru[t], norm_x);
    }
  }

  if constexpr (NeedsX) {
    const float cross_r = kRowNeeded ? cross_sum.finish() : 0.0f;
    #pragma unroll
    for (int t = 0; t < kTurns; ++t) {
      const int col = lane + t * kWarp;
      const float4 coeff = f4_scale(f4_scale(rx[t], cubed_r), kInvWidth);
      const float4 from_stat = f4_scale(f4_neg(coeff), stat_dir_r);
      if constexpr (kRowNeeded) {
        const float4 scaled = f4_mul(ru[t], rw[t]);
        const float4 direct = f4_sub(f4_scale(scaled, inv_r), f4_scale(coeff, cross_r));
        InputGrad[row_base + col] = f4_add(direct, from_stat);
      } else {
        InputGrad[row_base + col] = from_stat;
      }
    }
  }
}

bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<std::uintptr_t>(t.const_data_ptr<float>()) % 16 == 0;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> input_first_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& upstream,
    const at::Tensor& inv) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = x.size(-1);
  const int64_t rows64 = x.numel() / width;
  TORCH_CHECK((width == 256 || width == 1024) && rows64 > 0 && rows64 <= std::numeric_limits<int>::max(),
              "Unsupported RMSNorm geometry");
  TORCH_CHECK(aligned16(x) && aligned16(weight) && aligned16(upstream),
              "Expected 16-byte aligned FP32 tensors");

  auto output = at::empty_like(x);
  auto cross = at::empty_like(inv);
  auto inv_cubed = at::empty_like(inv);
  const int rows = static_cast<int>(rows64);
  const int blocks = (rows + kWarps - 1) / kWarps;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  if (width == 256) {
    rms_input_first_kernel<256, kWarps><<<blocks, dim3(kWarp, kWarps), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()),
        inv.const_data_ptr<float>(),
        reinterpret_cast<float4*>(output.mutable_data_ptr<float>()),
        cross.mutable_data_ptr<float>(),
        inv_cubed.mutable_data_ptr<float>(),
        rows);
  } else {
    rms_input_first_kernel<1024, kWarps><<<blocks, dim3(kWarp, kWarps), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()),
        inv.const_data_ptr<float>(),
        reinterpret_cast<float4*>(output.mutable_data_ptr<float>()),
        cross.mutable_data_ptr<float>(),
        inv_cubed.mutable_data_ptr<float>(),
        rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, cross, inv_cubed};
}

template <int Width>
void launch_second_width(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& upstream,
    const at::Tensor& inv, const at::Tensor& direction, const at::Tensor& cross,
    const at::Tensor& inv_cubed, at::Tensor& grad_x, at::Tensor& weight_terms,
    at::Tensor& grad_upstream, at::Tensor& grad_inv,
    bool nx, bool nw, bool nu, bool ni, int rows, cudaStream_t stream) {
  const int blocks = (rows + kWarps - 1) / kWarps;
  const auto* xp = reinterpret_cast<const float4*>(x.const_data_ptr<float>());
  const auto* wp = reinterpret_cast<const float4*>(weight.const_data_ptr<float>());
  const auto* up = reinterpret_cast<const float4*>(upstream.const_data_ptr<float>());
  const auto* ip = inv.const_data_ptr<float>();
  const auto* dp = reinterpret_cast<const float4*>(direction.const_data_ptr<float>());
  const auto* cp = cross.const_data_ptr<float>();
  const auto* icp = inv_cubed.const_data_ptr<float>();
  auto* gxp = nx ? reinterpret_cast<float4*>(grad_x.mutable_data_ptr<float>()) : nullptr;
  auto* wtp = nw ? reinterpret_cast<float4*>(weight_terms.mutable_data_ptr<float>()) : nullptr;
  auto* gup = nu ? reinterpret_cast<float4*>(grad_upstream.mutable_data_ptr<float>()) : nullptr;
  auto* gip = ni ? grad_inv.mutable_data_ptr<float>() : nullptr;

  const int mask = (nx ? 8 : 0) | (nw ? 4 : 0) | (nu ? 2 : 0) | (ni ? 1 : 0);
  #define CASE_SECOND(M, NX, NW, NU, NI) \
    case M: \
      rms_input_second_kernel<Width, kWarps, NX, NW, NU, NI><<<blocks, dim3(kWarp, kWarps), 0, stream>>>( \
          xp, wp, up, ip, dp, cp, icp, gxp, wtp, gup, gip, rows); \
      break;
  switch (mask) {
    CASE_SECOND(0,  false, false, false, false)
    CASE_SECOND(1,  false, false, false, true)
    CASE_SECOND(2,  false, false, true,  false)
    CASE_SECOND(3,  false, false, true,  true)
    CASE_SECOND(4,  false, true,  false, false)
    CASE_SECOND(5,  false, true,  false, true)
    CASE_SECOND(6,  false, true,  true,  false)
    CASE_SECOND(7,  false, true,  true,  true)
    CASE_SECOND(8,  true,  false, false, false)
    CASE_SECOND(9,  true,  false, false, true)
    CASE_SECOND(10, true,  false, true,  false)
    CASE_SECOND(11, true,  false, true,  true)
    CASE_SECOND(12, true,  true,  false, false)
    CASE_SECOND(13, true,  true,  false, true)
    CASE_SECOND(14, true,  true,  true,  false)
    CASE_SECOND(15, true,  true,  true,  true)
  }
  #undef CASE_SECOND
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> input_second_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& upstream,
    const at::Tensor& inv,
    const at::Tensor& direction,
    const at::Tensor& cross,
    const at::Tensor& inv_cubed,
    bool needs_x,
    bool needs_weight,
    bool needs_upstream,
    bool needs_inv) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = x.size(-1);
  const int64_t rows64 = x.numel() / width;
  TORCH_CHECK((width == 256 || width == 1024) && rows64 > 0 && rows64 <= std::numeric_limits<int>::max(),
              "Unsupported RMSNorm geometry");
  TORCH_CHECK(aligned16(x) && aligned16(weight) && aligned16(upstream) && aligned16(direction),
              "Expected 16-byte aligned FP32 tensors");

  auto grad_x = needs_x ? at::empty_like(x) : at::Tensor();
  auto weight_terms = needs_weight ? at::empty({rows64, width}, x.options()) : at::Tensor();
  auto grad_upstream = needs_upstream ? at::empty_like(x) : at::Tensor();
  auto grad_inv = needs_inv ? at::empty_like(inv) : at::Tensor();
  const int rows = static_cast<int>(rows64);
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  if (width == 256) {
    launch_second_width<256>(x, weight, upstream, inv, direction, cross, inv_cubed,
                             grad_x, weight_terms, grad_upstream, grad_inv,
                             needs_x, needs_weight, needs_upstream, needs_inv, rows, stream.stream());
  } else {
    launch_second_width<1024>(x, weight, upstream, inv, direction, cross, inv_cubed,
                              grad_x, weight_terms, grad_upstream, grad_inv,
                              needs_x, needs_weight, needs_upstream, needs_inv, rows, stream.stream());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto grad_weight = needs_weight ? weight_terms.sum(0) : at::Tensor();
  return {grad_x, grad_weight, grad_upstream, grad_inv};
}

template <int Width>
void launch_terminal_width(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& inv_rms,
    const at::Tensor& upstream, bool has_upstream, const at::Tensor& inv_rms_grad,
    at::Tensor& input_grad, at::Tensor& weight_terms, bool nx, bool nw, int rows, cudaStream_t stream) {
  const int blocks = (rows + kWarps - 1) / kWarps;
  const auto* xp = reinterpret_cast<const float4*>(x.const_data_ptr<float>());
  const auto* wp = reinterpret_cast<const float4*>(weight.const_data_ptr<float>());
  const auto* ip = inv_rms.const_data_ptr<float>();
  const auto* up = has_upstream ? reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()) : nullptr;
  const auto* sp = inv_rms_grad.const_data_ptr<float>();
  auto* igp = nx ? reinterpret_cast<float4*>(input_grad.mutable_data_ptr<float>()) : nullptr;
  auto* wtp = (nw && has_upstream) ? reinterpret_cast<float4*>(weight_terms.mutable_data_ptr<float>()) : nullptr;

  const int mask = (has_upstream ? 4 : 0) | (nx ? 2 : 0) | (nw ? 1 : 0);
  #define CASE_TERM(M, HU, NX, NW) \
    case M: \
      rms_terminal_vjp_kernel<Width, kWarps, HU, NX, NW><<<blocks, dim3(kWarp, kWarps), 0, stream>>>( \
          xp, wp, ip, up, sp, igp, wtp, rows); \
      break;
  switch (mask) {
    CASE_TERM(0, false, false, false)
    CASE_TERM(1, false, false, true)
    CASE_TERM(2, false, true,  false)
    CASE_TERM(3, false, true,  true)
    CASE_TERM(4, true,  false, false)
    CASE_TERM(5, true,  false, true)
    CASE_TERM(6, true,  true,  false)
    CASE_TERM(7, true,  true,  true)
  }
  #undef CASE_TERM
}

std::tuple<at::Tensor, at::Tensor> terminal_vjp_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    const at::Tensor& upstream,
    bool has_upstream,
    const at::Tensor& inv_rms_grad,
    bool needs_x,
    bool needs_weight) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = x.size(-1);
  const int64_t rows64 = x.numel() / width;
  TORCH_CHECK((width == 256 || width == 1024) && rows64 > 0 && rows64 <= std::numeric_limits<int>::max(),
              "Unsupported RMSNorm geometry");
  TORCH_CHECK(aligned16(x) && aligned16(weight) && (!has_upstream || aligned16(upstream)),
              "Expected 16-byte aligned FP32 tensors");

  const bool weight_needed = needs_weight && has_upstream;
  auto input_grad = needs_x ? at::empty_like(x) : at::Tensor();
  auto weight_terms = weight_needed ? at::empty({rows64, width}, x.options()) : at::Tensor();
  const int rows = static_cast<int>(rows64);
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  if (width == 256) {
    launch_terminal_width<256>(x, weight, inv_rms, upstream, has_upstream, inv_rms_grad,
                               input_grad, weight_terms, needs_x, needs_weight, rows, stream.stream());
  } else {
    launch_terminal_width<1024>(x, weight, inv_rms, upstream, has_upstream, inv_rms_grad,
                                input_grad, weight_terms, needs_x, needs_weight, rows, stream.stream());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto weight_grad = weight_needed ? weight_terms.sum(0) : at::Tensor();
  return {input_grad, weight_grad};
}

}  // namespace

TORCH_LIBRARY(e113_c_rms_input_exact, m) {
  m.def("input_first(Tensor x, Tensor weight, Tensor upstream, Tensor inv) -> (Tensor, Tensor, Tensor)");
  m.def("input_second(Tensor x, Tensor weight, Tensor upstream, Tensor inv, Tensor direction, Tensor cross, Tensor inv_cubed, bool needs_x, bool needs_weight, bool needs_upstream, bool needs_inv) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("terminal_vjp(Tensor x, Tensor weight, Tensor inv_rms, Tensor upstream, bool has_upstream, Tensor inv_rms_grad, bool needs_x, bool needs_weight) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_c_rms_input_exact, CUDA, m) {
  m.impl("input_first", TORCH_FN(input_first_cuda));
  m.impl("input_second", TORCH_FN(input_second_cuda));
  m.impl("terminal_vjp", TORCH_FN(terminal_vjp_cuda));
}
