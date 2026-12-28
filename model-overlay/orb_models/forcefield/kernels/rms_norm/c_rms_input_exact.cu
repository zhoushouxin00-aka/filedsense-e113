#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <tuple>

namespace {

std::atomic<bool> g_c_rms_in_force_grad_b1{false};

void set_in_force_grad_b1(bool active) {
  g_c_rms_in_force_grad_b1.store(active, std::memory_order_relaxed);
}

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
    const float4* __restrict__ SkipGrad,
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
    float4 out = f4_sub(direct, corr);
    if (SkipGrad != nullptr) {
      out = f4_add(out, SkipGrad[row_base + col]);
    }
    Output[row_base + col] = out;
  }
}

__global__ void reduce_rms_weight_partials_kernel(
    const float4* __restrict__ partials,
    int num_partials,
    int vec_cols,
    float4* __restrict__ out) {
  __shared__ float4 sdata[8][32];
  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int col4 = blockIdx.x * 32 + lane;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (col4 < vec_cols) {
    for (int r = wy; r < num_partials; r += 8) {
      acc = f4_add(acc, partials[static_cast<int64_t>(r) * vec_cols + col4]);
    }
  }
  sdata[wy][lane] = acc;
  __syncthreads();
  if (wy == 0 && col4 < vec_cols) {
    float4 s = sdata[0][lane];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      s = f4_add(s, sdata[w][lane]);
    }
    out[col4] = s;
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
    float4* __restrict__ WeightPartials,
    float4* __restrict__ GradUpstream,
    float* __restrict__ GradInv,
    int rows) {
  constexpr int kTurns = Width / (kWarp * kVec);
  constexpr int kVecCols = Width / kVec;
  constexpr float kInvWidth = 1.0f / static_cast<float>(Width);
  __shared__ float4 sW[NeedsWeight ? Warps : 1][NeedsWeight ? kVecCols : 1];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  float4 rw[kTurns];
  float4 w_acc[kTurns];
  #pragma unroll
  for (int t = 0; t < kTurns; ++t) {
    if constexpr (NeedsInv || NeedsX || NeedsUpstream) {
      rw[t] = Weight[lane + t * kWarp];
    }
    if constexpr (NeedsWeight) {
      w_acc[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  const int row_stride = gridDim.x * Warps;
  for (int row = blockIdx.x * Warps + wy; row < rows; row += row_stride) {
    const int64_t row_base = static_cast<int64_t>(row) * kVecCols;
    const float inv_r = (NeedsUpstream || NeedsWeight || NeedsInv) ? Inv[row] : 0.0f;
    const float cubed_r = InvCubed[row];
    const float cross_r = (NeedsInv || NeedsX) ? Cross[row] : 0.0f;

    float4 rx[kTurns];
    float4 rdir[kTurns];
    float4 ru[kTurns];
    Float4Sum cross_bar_sum, direct_inv_sum, cubed_inv_sum;

    #pragma unroll
    for (int t = 0; t < kTurns; ++t) {
      const int col = lane + t * kWarp;
      rx[t] = X[row_base + col];
      rdir[t] = Direction[row_base + col];
      if constexpr (NeedsInv || NeedsX || NeedsWeight) {
        ru[t] = Upstream[row_base + col];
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
            w_acc[t] = f4_add(w_acc[t], f4_mul(scaled_bar, ru[t]));
          }
        }
      }
    }
  }

  if constexpr (NeedsWeight) {
    #pragma unroll
    for (int t = 0; t < kTurns; ++t) {
      sW[wy][lane + t * kWarp] = w_acc[t];
    }
    __syncthreads();
    if (wy == 0) {
      const int64_t cta_base = static_cast<int64_t>(blockIdx.x) * kVecCols;
      #pragma unroll
      for (int t = 0; t < kTurns; ++t) {
        const int col = lane + t * kWarp;
        float4 s = sW[0][col];
        #pragma unroll
        for (int w = 1; w < Warps; ++w) {
          s = f4_add(s, sW[w][col]);
        }
        WeightPartials[cta_base + col] = s;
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
    const float4* __restrict__ Skip1,
    const float4* __restrict__ Skip2,
    float4* __restrict__ InputGrad,
    float4* __restrict__ WeightPartials,
    int rows) {
  constexpr int kTurns = Width / (kWarp * kVec);
  constexpr int kVecCols = Width / kVec;
  constexpr float kInvWidth = 1.0f / static_cast<float>(Width);
  constexpr bool kRowNeeded = NeedsX && HasUpstream;
  constexpr bool kWeightNeeded = NeedsWeight && HasUpstream;
  __shared__ float4 sW[kWeightNeeded ? Warps : 1][kWeightNeeded ? kVecCols : 1];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;

  float4 rw[kTurns];
  float4 w_acc[kTurns];
  #pragma unroll
  for (int t = 0; t < kTurns; ++t) {
    if constexpr (kRowNeeded) {
      rw[t] = Weight[lane + t * kWarp];
    }
    if constexpr (kWeightNeeded) {
      w_acc[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  const int row_stride = gridDim.x * Warps;
  for (int row = blockIdx.x * Warps + wy; row < rows; row += row_stride) {
    const int64_t row_base = static_cast<int64_t>(row) * kVecCols;
    const float inv_r = Inv[row];
    const float cubed_r = NeedsX ? __fmul_rn(__fmul_rn(inv_r, inv_r), inv_r) : 0.0f;
    const float stat_dir_r = (NeedsX && StatDir != nullptr) ? StatDir[row] : 0.0f;

    float4 rx[kTurns];
    float4 ru[kTurns];
    Float4Sum cross_sum;

    #pragma unroll
    for (int t = 0; t < kTurns; ++t) {
      const int col = lane + t * kWarp;
      rx[t] = X[row_base + col];
      if constexpr (HasUpstream) {
        ru[t] = Upstream[row_base + col];
      }
      if constexpr (kRowNeeded) {
        cross_sum.add(f4_mul(rx[t], f4_mul(ru[t], rw[t])));
      }
      if constexpr (kWeightNeeded) {
        const float4 norm_x = f4_scale(rx[t], inv_r);
        w_acc[t] = f4_add(w_acc[t], f4_mul(ru[t], norm_x));
      }
    }

    if constexpr (NeedsX) {
      const float cross_r = kRowNeeded ? cross_sum.finish() : 0.0f;
      #pragma unroll
      for (int t = 0; t < kTurns; ++t) {
        const int col = lane + t * kWarp;
        const float4 coeff = f4_scale(f4_scale(rx[t], cubed_r), kInvWidth);
        const float4 from_stat = (StatDir != nullptr)
            ? f4_scale(f4_neg(coeff), stat_dir_r)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 ig;
        if constexpr (kRowNeeded) {
          const float4 scaled = f4_mul(ru[t], rw[t]);
          const float4 direct = f4_sub(f4_scale(scaled, inv_r), f4_scale(coeff, cross_r));
          ig = (StatDir != nullptr) ? f4_add(direct, from_stat) : direct;
        } else {
          ig = from_stat;
        }
        if (Skip1 != nullptr) {
          ig = f4_add(ig, Skip1[row_base + col]);
        }
        if (Skip2 != nullptr) {
          ig = f4_add(ig, Skip2[row_base + col]);
        }
        InputGrad[row_base + col] = ig;
      }
    }
  }

  if constexpr (kWeightNeeded) {
    #pragma unroll
    for (int t = 0; t < kTurns; ++t) {
      sW[wy][lane + t * kWarp] = w_acc[t];
    }
    __syncthreads();
    if (wy == 0) {
      const int64_t cta_base = static_cast<int64_t>(blockIdx.x) * kVecCols;
      #pragma unroll
      for (int t = 0; t < kTurns; ++t) {
        const int col = lane + t * kWarp;
        float4 s = sW[0][col];
        #pragma unroll
        for (int w = 1; w < Warps; ++w) {
          s = f4_add(s, sW[w][col]);
        }
        WeightPartials[cta_base + col] = s;
      }
    }
  }
}

bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<std::uintptr_t>(t.const_data_ptr<float>()) % 16 == 0;
}

at::Tensor prep_aligned16(const at::Tensor& t) {
  auto c = t.contiguous();
  if (!aligned16(c)) c = c.clone();
  return c;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> input_first_impl(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& upstream,
    const at::Tensor& inv,
    const at::Tensor& skip_grad,
    bool has_skip) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = x.size(-1);
  const int64_t rows64 = x.numel() / width;
  TORCH_CHECK((width == 256 || width == 1024) && rows64 > 0 && rows64 <= std::numeric_limits<int>::max(),
              "Unsupported RMSNorm geometry");
  TORCH_CHECK(aligned16(x) && aligned16(weight) && aligned16(upstream) && (!has_skip || aligned16(skip_grad)),
              "Expected 16-byte aligned FP32 tensors");

  auto output = at::empty_like(x);
  auto cross = at::empty_like(inv);
  auto inv_cubed = at::empty_like(inv);
  const int rows = static_cast<int>(rows64);
  const int blocks = (rows + kWarps - 1) / kWarps;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  const float4* sp = has_skip ? reinterpret_cast<const float4*>(skip_grad.const_data_ptr<float>()) : nullptr;

  if (width == 256) {
    rms_input_first_kernel<256, kWarps><<<blocks, dim3(kWarp, kWarps), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
        reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()),
        inv.const_data_ptr<float>(),
        sp,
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
        sp,
        reinterpret_cast<float4*>(output.mutable_data_ptr<float>()),
        cross.mutable_data_ptr<float>(),
        inv_cubed.mutable_data_ptr<float>(),
        rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, cross, inv_cubed};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> input_first_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& upstream,
    const at::Tensor& inv) {
  return input_first_impl(x, weight, upstream, inv, at::Tensor(), false);
}

template <int Width>
void launch_second_width(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& upstream,
    const at::Tensor& inv, const at::Tensor& direction, const at::Tensor& cross,
    const at::Tensor& inv_cubed, at::Tensor& grad_x, at::Tensor& weight_partials,
    at::Tensor& grad_upstream, at::Tensor& grad_inv,
    bool nx, bool nw, bool nu, bool ni, int rows, int blocks, cudaStream_t stream) {
  const auto* xp = reinterpret_cast<const float4*>(x.const_data_ptr<float>());
  const auto* wp = reinterpret_cast<const float4*>(weight.const_data_ptr<float>());
  const auto* up = reinterpret_cast<const float4*>(upstream.const_data_ptr<float>());
  const auto* ip = inv.const_data_ptr<float>();
  const auto* dp = reinterpret_cast<const float4*>(direction.const_data_ptr<float>());
  const auto* cp = cross.const_data_ptr<float>();
  const auto* icp = inv_cubed.const_data_ptr<float>();
  auto* gxp = nx ? reinterpret_cast<float4*>(grad_x.mutable_data_ptr<float>()) : nullptr;
  auto* wtp = nw ? reinterpret_cast<float4*>(weight_partials.mutable_data_ptr<float>()) : nullptr;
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

  const int rows = static_cast<int>(rows64);
  const int blocks = needs_weight
      ? std::min<int>(std::max<int>(1, (rows + kWarps * 4 - 1) / (kWarps * 4)), 560)
      : (rows + kWarps - 1) / kWarps;
  auto grad_x = needs_x ? at::empty_like(x) : at::Tensor();
  auto grad_weight = needs_weight ? at::empty_like(weight) : at::Tensor();
  auto weight_partials = (needs_weight && blocks > 1) ? at::empty({blocks, width}, x.options()) : grad_weight;
  auto grad_upstream = needs_upstream ? at::empty_like(x) : at::Tensor();
  auto grad_inv = needs_inv ? at::empty_like(inv) : at::Tensor();
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  if (width == 256) {
    launch_second_width<256>(x, weight, upstream, inv, direction, cross, inv_cubed,
                             grad_x, weight_partials, grad_upstream, grad_inv,
                             needs_x, needs_weight, needs_upstream, needs_inv, rows, blocks, stream.stream());
  } else {
    launch_second_width<1024>(x, weight, upstream, inv, direction, cross, inv_cubed,
                              grad_x, weight_partials, grad_upstream, grad_inv,
                              needs_x, needs_weight, needs_upstream, needs_inv, rows, blocks, stream.stream());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (needs_weight && blocks > 1) {
    const int vec_cols = static_cast<int>(width / kVec);
    reduce_rms_weight_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(weight_partials.const_data_ptr<float>()),
        blocks, vec_cols, reinterpret_cast<float4*>(grad_weight.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_x, grad_weight, grad_upstream, grad_inv};
}

template <int Width>
void launch_terminal_width(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& inv_rms,
    const at::Tensor& upstream, bool has_upstream,
    const at::Tensor& inv_rms_grad, bool has_stat,
    const at::Tensor& skip1, bool has_s1,
    const at::Tensor& skip2, bool has_s2,
    at::Tensor& input_grad, at::Tensor& weight_partials, bool nx, bool nw, int rows, int blocks, cudaStream_t stream) {
  const auto* xp = reinterpret_cast<const float4*>(x.const_data_ptr<float>());
  const auto* wp = reinterpret_cast<const float4*>(weight.const_data_ptr<float>());
  const auto* ip = inv_rms.const_data_ptr<float>();
  const auto* up = has_upstream ? reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()) : nullptr;
  const auto* sp = has_stat ? inv_rms_grad.const_data_ptr<float>() : nullptr;
  const auto* s1p = has_s1 ? reinterpret_cast<const float4*>(skip1.const_data_ptr<float>()) : nullptr;
  const auto* s2p = has_s2 ? reinterpret_cast<const float4*>(skip2.const_data_ptr<float>()) : nullptr;
  auto* igp = nx ? reinterpret_cast<float4*>(input_grad.mutable_data_ptr<float>()) : nullptr;
  auto* wtp = (nw && has_upstream) ? reinterpret_cast<float4*>(weight_partials.mutable_data_ptr<float>()) : nullptr;

  const int mask = (has_upstream ? 4 : 0) | (nx ? 2 : 0) | (nw ? 1 : 0);
  #define CASE_TERM(M, HU, NX, NW) \
    case M: \
      rms_terminal_vjp_kernel<Width, kWarps, HU, NX, NW><<<blocks, dim3(kWarp, kWarps), 0, stream>>>( \
          xp, wp, ip, up, sp, s1p, s2p, igp, wtp, rows); \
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

std::tuple<at::Tensor, at::Tensor> terminal_vjp_impl(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    const at::Tensor& upstream,
    bool has_upstream,
    const at::Tensor& inv_rms_grad,
    bool has_stat,
    const at::Tensor& skip1,
    bool has_s1,
    const at::Tensor& skip2,
    bool has_s2,
    bool needs_x,
    bool needs_weight) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = x.size(-1);
  const int64_t rows64 = x.numel() / width;
  TORCH_CHECK((width == 256 || width == 1024) && rows64 > 0 && rows64 <= std::numeric_limits<int>::max(),
              "Unsupported RMSNorm geometry");
  TORCH_CHECK(aligned16(x) && aligned16(weight) && (!has_upstream || aligned16(upstream)) &&
              (!has_s1 || aligned16(skip1)) && (!has_s2 || aligned16(skip2)),
              "Expected 16-byte aligned FP32 tensors");

  const bool weight_needed = needs_weight && has_upstream;
  const int rows = static_cast<int>(rows64);
  const int blocks = weight_needed
      ? std::min<int>(std::max<int>(1, (rows + kWarps * 4 - 1) / (kWarps * 4)), 560)
      : (rows + kWarps - 1) / kWarps;
  auto input_grad = needs_x ? at::empty_like(x) : at::Tensor();
  auto weight_grad = weight_needed ? at::empty_like(weight) : at::Tensor();
  auto weight_partials = (weight_needed && blocks > 1) ? at::empty({blocks, width}, x.options()) : weight_grad;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  if (width == 256) {
    launch_terminal_width<256>(x, weight, inv_rms, upstream, has_upstream, inv_rms_grad, has_stat,
                               skip1, has_s1, skip2, has_s2,
                               input_grad, weight_partials, needs_x, needs_weight, rows, blocks, stream.stream());
  } else {
    launch_terminal_width<1024>(x, weight, inv_rms, upstream, has_upstream, inv_rms_grad, has_stat,
                                skip1, has_s1, skip2, has_s2,
                                input_grad, weight_partials, needs_x, needs_weight, rows, blocks, stream.stream());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (weight_needed && blocks > 1) {
    const int vec_cols = static_cast<int>(width / kVec);
    reduce_rms_weight_partials_kernel<<<static_cast<unsigned>((vec_cols + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const float4*>(weight_partials.const_data_ptr<float>()),
        blocks, vec_cols, reinterpret_cast<float4*>(weight_grad.mutable_data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {input_grad, weight_grad};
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
  return terminal_vjp_impl(
      x, weight, inv_rms, upstream, has_upstream, inv_rms_grad, true,
      at::Tensor(), false, at::Tensor(), false, needs_x, needs_weight);
}

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

class CRmsInputB1Node : public torch::autograd::Function<CRmsInputB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& weight,
      const at::Tensor& upstream,
      const at::Tensor& inv_rms) {
    ctx->set_materialize_grads(false);
    auto [grad_x, cross, inv_cubed] = input_first_impl(x, weight, upstream, inv_rms, at::Tensor(), false);
    ctx->save_for_backward({x, weight, upstream, inv_rms, cross, inv_cubed});
    return grad_x;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dir_in = grads[0];
    if (!dir_in.defined()) return variable_list(4);
    const auto s = ctx->get_saved_variables();
    auto dir_c = prep_aligned16(dir_in);
    const bool nx = ctx->needs_input_grad(0);
    const bool nw = ctx->needs_input_grad(1);
    const bool nu = ctx->needs_input_grad(2);
    const bool ni = ctx->needs_input_grad(3);
    auto [gx, gw, gu, gi] = input_second_cuda(
        s[0], s[1], s[2], s[3], dir_c, s[4], s[5], nx, nw, nu, ni);
    return {gx, gw, gu, gi};
  }
};

class CRmsInputSkipB1Node : public torch::autograd::Function<CRmsInputSkipB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& weight,
      const at::Tensor& upstream,
      const at::Tensor& inv_rms,
      const at::Tensor& d_skip) {
    ctx->set_materialize_grads(false);
    auto [grad_x, cross, inv_cubed] = input_first_impl(x, weight, upstream, inv_rms, d_skip, true);
    ctx->save_for_backward({x, weight, upstream, inv_rms, cross, inv_cubed});
    return grad_x;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& dir_in = grads[0];
    if (!dir_in.defined()) return variable_list(5);
    const auto s = ctx->get_saved_variables();
    auto dir_c = prep_aligned16(dir_in);
    const bool nx = ctx->needs_input_grad(0);
    const bool nw = ctx->needs_input_grad(1);
    const bool nu = ctx->needs_input_grad(2);
    const bool ni = ctx->needs_input_grad(3);
    const bool ns = ctx->needs_input_grad(4);
    at::Tensor gx, gw, gu, gi;
    if (nx || nw || nu || ni) {
      std::tie(gx, gw, gu, gi) = input_second_cuda(
          s[0], s[1], s[2], s[3], dir_c, s[4], s[5], nx, nw, nu, ni);
    }
    return {gx, gw, gu, gi, ns ? dir_c : at::Tensor()};
  }
};

class CRmsInputFwdNode : public torch::autograd::Function<CRmsInputFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& weight,
      double eps) {
    ctx->set_materialize_grads(false);
    auto [result, inv_rms] = at::_fused_rms_norm(x, {x.size(-1)}, weight, eps);
    ctx->save_for_backward({x, weight, inv_rms});
    return {result, inv_rms};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& upstream = grads[0];
    const auto& inv_rms_grad = grads[1];
    if (!upstream.defined() && !inv_rms_grad.defined()) {
      return variable_list(3);
    }
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& weight = s[1];
    const auto& inv_rms = s[2];
    const bool nx = ctx->needs_input_grad(0);
    const bool nw = ctx->needs_input_grad(1);

    if (!at::GradMode::is_enabled()) {
      if (inv_rms_grad.defined()) {
        const bool has_up = upstream.defined();
        at::Tensor up_c = has_up ? prep_aligned16(upstream) : at::Tensor();
        auto inv_g_c = inv_rms_grad.contiguous();
        auto [gx, gw] = terminal_vjp_impl(
            x, weight, inv_rms, up_c, has_up, inv_g_c, true,
            at::Tensor(), false, at::Tensor(), false, nx, nw);
        return {gx, gw, at::Tensor()};
      }
      auto [gx, gw] = at::_fused_rms_norm_backward(
          upstream.contiguous(), x, {x.size(-1)}, inv_rms, weight, {nx, nw});
      return {nx ? gx : at::Tensor(), nw ? gw : at::Tensor(), at::Tensor()};
    }

    at::Tensor gx, gw;
    if (upstream.defined()) {
      auto up_c = prep_aligned16(upstream);
      if (nx) {
        gx = CRmsInputB1Node::apply(x, weight, up_c, inv_rms);
      }
      if (nw && !g_c_rms_in_force_grad_b1.load(std::memory_order_relaxed)) {
        const int64_t width = x.size(-1);
        gw = (up_c.reshape({-1, width}) * (x.reshape({-1, width}) * inv_rms.reshape({-1, 1}))).sum(0);
      }
    }
    if (nx && inv_rms_grad.defined()) {
      const int64_t width = x.size(-1);
      auto scale = inv_rms.reshape({-1, 1});
      auto sd = inv_rms_grad.reshape({-1, 1});
      auto fs = (-((x.reshape({-1, width}) * scale.pow(3)) / static_cast<double>(width)) * sd).reshape_as(x);
      gx = gx.defined() ? (gx + fs) : fs;
    }
    return {gx, gw, at::Tensor()};
  }
};

class CRmsInputSkipFwdNode : public torch::autograd::Function<CRmsInputSkipFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& weight,
      double eps) {
    ctx->set_materialize_grads(false);
    auto [result, inv_rms] = at::_fused_rms_norm(x, {x.size(-1)}, weight, eps);
    auto x_skip = x.view_as(x);
    auto x_b1 = x.view_as(x);
    ctx->save_for_backward({x_b1, weight, inv_rms});
    return {result, inv_rms, x_skip, x_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& upstream = grads[0];
    const auto& inv_rms_grad = grads[1];
    const auto& d_skip = grads[2];
    const auto& gx_b2 = grads[3];
    if (!upstream.defined() && !inv_rms_grad.defined() && !d_skip.defined() && !gx_b2.defined()) {
      return variable_list(3);
    }
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& weight = s[1];
    const auto& inv_rms = s[2];
    const bool nx = ctx->needs_input_grad(0);
    const bool nw = ctx->needs_input_grad(1);

    if (!at::GradMode::is_enabled()) {
      if (!upstream.defined() && !inv_rms_grad.defined()) {
        at::Tensor gx;
        if (nx) {
          if (d_skip.defined() && gx_b2.defined()) gx = d_skip + gx_b2;
          else if (d_skip.defined()) gx = d_skip;
          else gx = gx_b2;
        }
        return {gx, at::Tensor(), at::Tensor()};
      }
      const bool has_up = upstream.defined();
      const bool has_stat = inv_rms_grad.defined();
      const bool has_s1 = d_skip.defined();
      const bool has_s2 = gx_b2.defined();
      at::Tensor up_c = has_up ? prep_aligned16(upstream) : at::Tensor();
      at::Tensor inv_g_c = has_stat ? inv_rms_grad.contiguous() : at::Tensor();
      at::Tensor s1_c = has_s1 ? prep_aligned16(d_skip) : at::Tensor();
      at::Tensor s2_c = has_s2 ? prep_aligned16(gx_b2) : at::Tensor();
      auto [gx, gw] = terminal_vjp_impl(
          x, weight, inv_rms, up_c, has_up, inv_g_c, has_stat,
          s1_c, has_s1, s2_c, has_s2, nx, nw);
      return {gx, gw, at::Tensor()};
    }

    at::Tensor gx, gw;
    if (upstream.defined()) {
      auto up_c = prep_aligned16(upstream);
      if (nx) {
        if (d_skip.defined()) {
          gx = CRmsInputSkipB1Node::apply(x, weight, up_c, inv_rms, prep_aligned16(d_skip));
        } else {
          gx = CRmsInputB1Node::apply(x, weight, up_c, inv_rms);
        }
      }
      if (nw && !g_c_rms_in_force_grad_b1.load(std::memory_order_relaxed)) {
        const int64_t width = x.size(-1);
        gw = (up_c.reshape({-1, width}) * (x.reshape({-1, width}) * inv_rms.reshape({-1, 1}))).sum(0);
      }
    } else if (nx && d_skip.defined()) {
      gx = d_skip;
    }
    if (nx && inv_rms_grad.defined()) {
      const int64_t width = x.size(-1);
      auto scale = inv_rms.reshape({-1, 1});
      auto sd = inv_rms_grad.reshape({-1, 1});
      auto fs = (-((x.reshape({-1, width}) * scale.pow(3)) / static_cast<double>(width)) * sd).reshape_as(x);
      gx = gx.defined() ? (gx + fs) : fs;
    }
    if (nx && gx_b2.defined()) {
      gx = gx.defined() ? (gx + gx_b2) : gx_b2;
    }
    return {gx, gw, at::Tensor()};
  }
};

inline void record_cur_stream(const at::Tensor& t) {
  if (t.defined() && t.is_cuda() && t.storage().data_ptr().get() != nullptr) {
    c10::cuda::CUDACachingAllocator::recordStream(
        t.storage().data_ptr(), at::cuda::getCurrentCUDAStream(t.get_device()));
  }
}

__global__ __launch_bounds__(128) void c_rms_inv_only_w256_kernel(
    const float4* __restrict__ x4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int r = blockIdx.x * 4 + ty;
  if (r >= rows) return;
  const int64_t base = static_cast<int64_t>(r) * 64;
  const float4 a = x4[base + tx];
  const float4 b = x4[base + 32 + tx];
  float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
  sq = __fmaf_rn(b.x, b.x, __fmaf_rn(b.y, b.y, __fmaf_rn(b.z, b.z, __fmaf_rn(b.w, b.w, sq))));
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sq = __fadd_rn(sq, __shfl_xor_sync(kFullMask, sq, d));
  }
  if (tx == 0) {
    inv_rms[r] = rsqrtf(__fmaf_rn(sq, 1.0f / 256.0f, eps));
  }
}

__global__ __launch_bounds__(256) void c_rms_inv_only_w1024_kernel(
    const float4* __restrict__ x4,
    float* __restrict__ inv_rms,
    int rows,
    float eps) {
  __shared__ float sWarp[8];
  const int tx = threadIdx.x;
  const int r = blockIdx.x;
  if (r >= rows) return;
  const float4 a = x4[static_cast<int64_t>(r) * 256 + tx];
  float sq = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w))));
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sq = __fadd_rn(sq, __shfl_xor_sync(kFullMask, sq, d));
  }
  if ((tx & 31) == 0) sWarp[tx >> 5] = sq;
  __syncthreads();
  if (tx < 32) {
    float v = (tx < 8) ? sWarp[tx] : 0.0f;
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, d));
    }
    if (tx == 0) {
      inv_rms[r] = rsqrtf(__fmaf_rn(v, 1.0f / 1024.0f, eps));
    }
  }
}

at::Tensor c_rms_inv_only_fwd(const at::Tensor& x, double eps) {
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(-1);
  auto inv = at::empty({rows}, x.options());
  if (rows == 0) return inv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  if (cols == 256) {
    c_rms_inv_only_w256_kernel<<<static_cast<unsigned>((rows + 3) / 4), dim3(32, 4), 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        inv.mutable_data_ptr<float>(),
        static_cast<int>(rows),
        static_cast<float>(eps));
  } else {
    TORCH_CHECK(cols == 1024, "c_rms_inv_only_fwd supports cols 256 or 1024");
    c_rms_inv_only_w1024_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x.const_data_ptr<float>()),
        inv.mutable_data_ptr<float>(),
        static_cast<int>(rows),
        static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return inv;
}

class CRmsInvOnlySkipFwdNode : public torch::autograd::Function<CRmsInvOnlySkipFwdNode> {
 public:
  static variable_list forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& weight,
      double eps) {
    ctx->set_materialize_grads(false);
    auto inv_rms = c_rms_inv_only_fwd(x, eps);
    auto normed_token = x.view_as(x);
    auto x_skip = x.view_as(x);
    auto x_b1 = x.view_as(x);
    ctx->save_for_backward({x_b1, weight, inv_rms});
    return {normed_token, inv_rms, x_skip, x_b1};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& upstream = grads[0];
    const auto& inv_rms_grad = grads[1];
    const auto& d_skip = grads[2];
    const auto& gx_b2 = grads[3];
    if (!upstream.defined() && !inv_rms_grad.defined() && !d_skip.defined() && !gx_b2.defined()) {
      return variable_list(3);
    }
    record_cur_stream(upstream);
    record_cur_stream(inv_rms_grad);
    record_cur_stream(d_skip);
    record_cur_stream(gx_b2);
    const auto s = ctx->get_saved_variables();
    const auto& x = s[0];
    const auto& weight = s[1];
    const auto& inv_rms = s[2];
    record_cur_stream(x);
    record_cur_stream(weight);
    record_cur_stream(inv_rms);
    const bool nx = ctx->needs_input_grad(0);
    const bool nw = ctx->needs_input_grad(1);

    if (!at::GradMode::is_enabled()) {
      if (!upstream.defined() && !inv_rms_grad.defined()) {
        at::Tensor gx;
        if (nx) {
          if (d_skip.defined() && gx_b2.defined()) gx = d_skip + gx_b2;
          else if (d_skip.defined()) gx = d_skip;
          else gx = gx_b2;
        }
        return {gx, at::Tensor(), at::Tensor()};
      }
      const bool has_up = upstream.defined();
      const bool has_stat = inv_rms_grad.defined();
      const bool has_s1 = d_skip.defined();
      const bool has_s2 = gx_b2.defined();
      at::Tensor up_c = has_up ? prep_aligned16(upstream) : at::Tensor();
      at::Tensor inv_g_c = has_stat ? inv_rms_grad.contiguous() : at::Tensor();
      at::Tensor s1_c = has_s1 ? prep_aligned16(d_skip) : at::Tensor();
      at::Tensor s2_c = has_s2 ? prep_aligned16(gx_b2) : at::Tensor();
      auto [gx, gw] = terminal_vjp_impl(
          x, weight, inv_rms, up_c, has_up, inv_g_c, has_stat,
          s1_c, has_s1, s2_c, has_s2, nx, nw);
      return {gx, gw, at::Tensor()};
    }

    at::Tensor gx, gw;
    if (upstream.defined()) {
      auto up_c = prep_aligned16(upstream);
      if (nx) {
        if (d_skip.defined()) {
          gx = CRmsInputSkipB1Node::apply(x, weight, up_c, inv_rms, prep_aligned16(d_skip));
        } else {
          gx = CRmsInputB1Node::apply(x, weight, up_c, inv_rms);
        }
      }
      if (nw && !g_c_rms_in_force_grad_b1.load(std::memory_order_relaxed)) {
        const int64_t width = x.size(-1);
        gw = (up_c.reshape({-1, width}) * (x.reshape({-1, width}) * inv_rms.reshape({-1, 1}))).sum(0);
      }
    } else if (nx && d_skip.defined()) {
      gx = d_skip;
    }
    if (nx && inv_rms_grad.defined()) {
      const int64_t width = x.size(-1);
      auto scale = inv_rms.reshape({-1, 1});
      auto sd = inv_rms_grad.reshape({-1, 1});
      auto fs = (-((x.reshape({-1, width}) * scale.pow(3)) / static_cast<double>(width)) * sd).reshape_as(x);
      gx = gx.defined() ? (gx + fs) : fs;
    }
    if (nx && gx_b2.defined()) {
      gx = gx.defined() ? (gx + gx_b2) : gx_b2;
    }
    return {gx, gw, at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_inv_only_skip_autograd_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps) {
  auto outs = CRmsInvOnlySkipFwdNode::apply(x, weight, eps);
  return {outs[0], outs[1].detach(), outs[2]};
}

at::Tensor rms_input_autograd_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps) {
  return CRmsInputFwdNode::apply(x, weight, eps)[0];
}

std::tuple<at::Tensor, at::Tensor> rms_input_skip_autograd_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps) {
  auto outs = CRmsInputSkipFwdNode::apply(x, weight, eps);
  return {outs[0], outs[2]};
}

}  // namespace

TORCH_LIBRARY(e113_c_rms_input_exact, m) {
  m.def("input_first(Tensor x, Tensor weight, Tensor upstream, Tensor inv) -> (Tensor, Tensor, Tensor)");
  m.def("input_second(Tensor x, Tensor weight, Tensor upstream, Tensor inv, Tensor direction, Tensor cross, Tensor inv_cubed, bool needs_x, bool needs_weight, bool needs_upstream, bool needs_inv) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("terminal_vjp(Tensor x, Tensor weight, Tensor inv_rms, Tensor upstream, bool has_upstream, Tensor inv_rms_grad, bool needs_x, bool needs_weight) -> (Tensor, Tensor)");
  m.def("rms_input_autograd(Tensor x, Tensor weight, float eps) -> Tensor");
  m.def("rms_input_skip_autograd(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("rms_inv_only_skip_autograd(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("set_in_force_grad_b1(bool active) -> ()");
}

TORCH_LIBRARY_IMPL(e113_c_rms_input_exact, CUDA, m) {
  m.impl("input_first", TORCH_FN(input_first_cuda));
  m.impl("input_second", TORCH_FN(input_second_cuda));
  m.impl("terminal_vjp", TORCH_FN(terminal_vjp_cuda));
}

TORCH_LIBRARY_IMPL(e113_c_rms_input_exact, CompositeImplicitAutograd, m) {
  m.impl("rms_input_autograd", TORCH_FN(rms_input_autograd_cuda));
  m.impl("rms_input_skip_autograd", TORCH_FN(rms_input_skip_autograd_cuda));
  m.impl("rms_inv_only_skip_autograd", TORCH_FN(rms_inv_only_skip_autograd_cuda));
  m.impl("set_in_force_grad_b1", TORCH_FN(set_in_force_grad_b1));
}
