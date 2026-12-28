#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <tuple>

namespace {

__device__ __forceinline__ float exact_sigmoid(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ void divmod_width(int64_t idx, int64_t width, int64_t& r, int64_t& c) {
  if ((width & (width - 1)) == 0) {
    int shift = __ffsll(static_cast<long long>(width)) - 1;
    r = idx >> shift;
    c = idx & (width - 1);
  } else {
    r = idx / width;
    c = idx - r * width;
  }
}

// -----------------------------------------------------------------------------
// 1. FFN Sigmoid Gate Forward: projected [rows, 2*W] -> out [rows, W]
// -----------------------------------------------------------------------------
__global__ void gate_forward_vec4_kernel(
    const float* __restrict__ projected,
    float* __restrict__ out,
    int64_t rows,
    int64_t width_vec4) {
  int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total4 = rows * width_vec4;
  if (idx4 >= total4) return;

  int64_t r, c4;
  divmod_width(idx4, width_vec4, r, c4);
  const float4* proj4 = reinterpret_cast<const float4*>(projected);
  float4* out4 = reinterpret_cast<float4*>(out);

  int64_t base4 = r * (2 * width_vec4) + c4;
  float4 v = proj4[base4];
  float4 g = proj4[base4 + width_vec4];

  float4 res;
  res.x = __fmul_rn(v.x, exact_sigmoid(g.x));
  res.y = __fmul_rn(v.y, exact_sigmoid(g.y));
  res.z = __fmul_rn(v.z, exact_sigmoid(g.z));
  res.w = __fmul_rn(v.w, exact_sigmoid(g.w));
  out4[idx4] = res;
}

// -----------------------------------------------------------------------------
// 2. FFN Sigmoid Gate B1 Backward (+ optional accumulate prior projected_adjoint)
// -----------------------------------------------------------------------------
template <bool kAccum>
__global__ void gate_backward_vec4_kernel(
    const float* __restrict__ projected,
    const float* __restrict__ upstream,
    const float* __restrict__ prior,
    float* __restrict__ grad_out,
    int64_t rows,
    int64_t width_vec4) {
  int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total4 = rows * width_vec4;
  if (idx4 >= total4) return;

  int64_t r, c4;
  divmod_width(idx4, width_vec4, r, c4);
  const float4* proj4 = reinterpret_cast<const float4*>(projected);
  const float4* up4 = reinterpret_cast<const float4*>(upstream);
  const float4* pri4 = kAccum ? reinterpret_cast<const float4*>(prior) : nullptr;
  float4* out4 = reinterpret_cast<float4*>(grad_out);

  int64_t base4 = r * (2 * width_vec4) + c4;
  float4 v = proj4[base4];
  float4 g = proj4[base4 + width_vec4];
  float4 dy = up4[idx4];

  float sx = exact_sigmoid(g.x);
  float sy = exact_sigmoid(g.y);
  float sz = exact_sigmoid(g.z);
  float sw = exact_sigmoid(g.w);

  float4 dv, dg;
  dv.x = __fmul_rn(dy.x, sx);
  dv.y = __fmul_rn(dy.y, sy);
  dv.z = __fmul_rn(dy.z, sz);
  dv.w = __fmul_rn(dy.w, sw);

  dg.x = __fmul_rn(__fmul_rn(__fmul_rn(dy.x, v.x), __fsub_rn(1.0f, sx)), sx);
  dg.y = __fmul_rn(__fmul_rn(__fmul_rn(dy.y, v.y), __fsub_rn(1.0f, sy)), sy);
  dg.z = __fmul_rn(__fmul_rn(__fmul_rn(dy.z, v.z), __fsub_rn(1.0f, sz)), sz);
  dg.w = __fmul_rn(__fmul_rn(__fmul_rn(dy.w, v.w), __fsub_rn(1.0f, sw)), sw);

  if constexpr (kAccum) {
    float4 pv = pri4[base4];
    float4 pg = pri4[base4 + width_vec4];
    dv.x = __fadd_rn(pv.x, dv.x);
    dv.y = __fadd_rn(pv.y, dv.y);
    dv.z = __fadd_rn(pv.z, dv.z);
    dv.w = __fadd_rn(pv.w, dv.w);
    dg.x = __fadd_rn(pg.x, dg.x);
    dg.y = __fadd_rn(pg.y, dg.y);
    dg.z = __fadd_rn(pg.z, dg.z);
    dg.w = __fadd_rn(pg.w, dg.w);
  }

  out4[base4] = dv;
  out4[base4 + width_vec4] = dg;
}

template <bool kAccum>
__global__ void gate_backward_strided_kernel(
    const float* __restrict__ projected,
    const float* __restrict__ upstream,
    const float* __restrict__ prior,
    float* __restrict__ grad_out,
    int64_t total,
    int64_t width,
    int64_t up_s0,
    int64_t up_s1) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int64_t r = idx / width;
  int64_t c = idx - r * width;
  int64_t start = idx + r * width;

  float v = projected[start];
  float g = projected[start + width];
  float dy = upstream[r * up_s0 + c * up_s1];
  float s = exact_sigmoid(g);
  float dv = __fmul_rn(dy, s);
  float dg = __fmul_rn(__fmul_rn(__fmul_rn(dy, v), __fsub_rn(1.0f, s)), s);

  if constexpr (kAccum) {
    dv = __fadd_rn(prior[start], dv);
    dg = __fadd_rn(prior[start + width], dg);
  }
  grad_out[start] = dv;
  grad_out[start + width] = dg;
}

// -----------------------------------------------------------------------------
// 3. FFN Sigmoid Gate B2 Double Backward
// -----------------------------------------------------------------------------
__device__ __forceinline__ void gate_b2_scalar(
    float v, float g, float dy, float d_val, float d_gate,
    float& out_pv, float& out_pg, float& out_up) {
  float s = exact_sigmoid(g);
  float comp = __fsub_rn(1.0f, s);
  float d_prod = __fmul_rn(__fmul_rn(d_gate, comp), s);
  float two_s = __fmul_rn(2.0f, s);
  float d_sig = __fadd_rn(
      __fmul_rn(d_val, dy),
      __fmul_rn(__fmul_rn(d_gate, __fmul_rn(dy, v)), __fsub_rn(1.0f, two_s)));
  out_pv = __fmul_rn(d_prod, dy);
  out_pg = __fmul_rn(__fmul_rn(d_sig, comp), s);
  out_up = __fadd_rn(__fmul_rn(d_prod, v), __fmul_rn(d_val, s));
}

__global__ void gate_double_backward_vec4_kernel(
    const float* __restrict__ projected,
    const float* __restrict__ upstream,
    const float* __restrict__ direction,
    float* __restrict__ grad_projected,
    float* __restrict__ grad_upstream,
    int64_t rows,
    int64_t width_vec4) {
  int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total4 = rows * width_vec4;
  if (idx4 >= total4) return;

  int64_t r, c4;
  divmod_width(idx4, width_vec4, r, c4);
  const float4* proj4 = reinterpret_cast<const float4*>(projected);
  const float4* up4 = reinterpret_cast<const float4*>(upstream);
  const float4* dir4 = reinterpret_cast<const float4*>(direction);
  float4* gproj4 = reinterpret_cast<float4*>(grad_projected);
  float4* gup4 = reinterpret_cast<float4*>(grad_upstream);

  int64_t base4 = r * (2 * width_vec4) + c4;
  float4 v = proj4[base4];
  float4 g = proj4[base4 + width_vec4];
  float4 dy = up4[idx4];
  float4 dv = dir4[base4];
  float4 dg = dir4[base4 + width_vec4];

  float4 opv, opg, oup;
  gate_b2_scalar(v.x, g.x, dy.x, dv.x, dg.x, opv.x, opg.x, oup.x);
  gate_b2_scalar(v.y, g.y, dy.y, dv.y, dg.y, opv.y, opg.y, oup.y);
  gate_b2_scalar(v.z, g.z, dy.z, dv.z, dg.z, opv.z, opg.z, oup.z);
  gate_b2_scalar(v.w, g.w, dy.w, dv.w, dg.w, opv.w, opg.w, oup.w);

  gproj4[base4] = opv;
  gproj4[base4 + width_vec4] = opg;
  gup4[idx4] = oup;
}

__global__ void gate_double_backward_strided_kernel(
    const float* __restrict__ projected,
    const float* __restrict__ upstream,
    const float* __restrict__ direction,
    float* __restrict__ grad_projected,
    float* __restrict__ grad_upstream,
    int64_t total,
    int64_t width,
    int64_t up_s0,
    int64_t up_s1,
    int64_t dir_s0,
    int64_t dir_s1) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int64_t r = idx / width;
  int64_t c = idx - r * width;
  int64_t start = idx + r * width;
  int64_t dir_off = r * dir_s0 + c * dir_s1;

  float v = projected[start];
  float g = projected[start + width];
  float dy = upstream[r * up_s0 + c * up_s1];
  float dv = direction[dir_off];
  float dg = direction[dir_off + width * dir_s1];

  float opv, opg, oup;
  gate_b2_scalar(v, g, dy, dv, dg, opv, opg, oup);
  grad_projected[start] = opv;
  grad_projected[start + width] = opg;
  grad_upstream[idx] = oup;
}

// -----------------------------------------------------------------------------
// 4. SiLU B1 First & B2 Second Backward (d256, d512 contiguous FP32)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float silu_b1_scalar(float x, float g) {
  float s = exact_sigmoid(x);
  float comp = __fsub_rn(1.0f, s);
  float factor = __fadd_rn(1.0f, __fmul_rn(x, comp));
  return __fmul_rn(__fmul_rn(g, s), factor);
}

__global__ void silu_first_vec4_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ G,
    float4* __restrict__ DX,
    int64_t n4) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  float4 x = X[i];
  float4 g = G[i];
  float4 dx;
  dx.x = silu_b1_scalar(x.x, g.x);
  dx.y = silu_b1_scalar(x.y, g.y);
  dx.z = silu_b1_scalar(x.z, g.z);
  dx.w = silu_b1_scalar(x.w, g.w);
  DX[i] = dx;
}

template <bool kNeedsX, bool kNeedsUp>
__device__ __forceinline__ void silu_b2_scalar(
    float x, float g, float v, float& dx, float& dg) {
  float s = exact_sigmoid(x);
  float comp = __fsub_rn(1.0f, s);
  float factor = __fadd_rn(1.0f, __fmul_rn(x, comp));
  float toward_product = __fmul_rn(v, factor);
  if constexpr (kNeedsUp) {
    dg = __fmul_rn(toward_product, s);
  }
  if constexpr (kNeedsX) {
    float toward_factor = __fmul_rn(v, __fmul_rn(g, s));
    float direct = __fmul_rn(toward_factor, comp);
    float from_product = __fmul_rn(toward_product, g);
    float from_factor = -__fmul_rn(toward_factor, x);
    float toward_sigmoid = __fadd_rn(from_factor, from_product);
    float via_sigmoid = __fmul_rn(__fmul_rn(toward_sigmoid, comp), s);
    dx = __fadd_rn(direct, via_sigmoid);
  }
}

template <bool kNeedsX, bool kNeedsUp>
__global__ void silu_second_vec4_kernel(
    const float4* __restrict__ X,
    const float4* __restrict__ G,
    const float4* __restrict__ V,
    float4* __restrict__ DX,
    float4* __restrict__ DG,
    int64_t n4) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  float4 x = X[i];
  float4 v = V[i];
  float4 g = kNeedsX ? G[i] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dx, dg;
  silu_b2_scalar<kNeedsX, kNeedsUp>(x.x, g.x, v.x, dx.x, dg.x);
  silu_b2_scalar<kNeedsX, kNeedsUp>(x.y, g.y, v.y, dx.y, dg.y);
  silu_b2_scalar<kNeedsX, kNeedsUp>(x.z, g.z, v.z, dx.z, dg.z);
  silu_b2_scalar<kNeedsX, kNeedsUp>(x.w, g.w, v.w, dx.w, dg.w);
  if constexpr (kNeedsX) DX[i] = dx;
  if constexpr (kNeedsUp) DG[i] = dg;
}

// -----------------------------------------------------------------------------
// 5. Single-Pass Bucket Pack (F & B2) and Unpack (B1) for D=256 (64 x float4)
// -----------------------------------------------------------------------------
template <bool kAddPositiveZero>
__global__ void bucket_pack_d256_vec4_kernel(
    const float4* __restrict__ center4,
    const float* __restrict__ center_strided,
    int64_t center_s0,
    int64_t center_s1,
    bool center_contiguous,
    const float4* __restrict__ compact4,
    const float* __restrict__ compact_strided,
    int64_t compact_s0,
    int64_t compact_s1,
    bool compact_contiguous,
    const int32_t* __restrict__ inverse,
    float4* __restrict__ out4,
    int64_t total_slots,
    int64_t width) {
  // 64 threads (2 warps) per slot -> 64 * float4 = 256 floats per slot; 4 slots per 256-thread CTA
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t slot = tid >> 6;
  int64_t c4 = tid & 63;
  if (slot >= total_slots) return;

  int64_t row = slot / width;
  int64_t col = slot - row * width;
  float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if (col == 0) {
    if (center_contiguous) {
      if (center4 != nullptr) val = center4[(row << 6) + c4];
    } else if (center_strided != nullptr) {
      int64_t base = row * center_s0 + (c4 << 2) * center_s1;
      val.x = center_strided[base];
      val.y = center_strided[base + center_s1];
      val.z = center_strided[base + 2 * center_s1];
      val.w = center_strided[base + 3 * center_s1];
    }
    if constexpr (kAddPositiveZero) {
      if ((center4 != nullptr || center_strided != nullptr) &&
          (compact4 != nullptr || compact_strided != nullptr)) {
        val.x = __fadd_rn(val.x, 0.0f);
        val.y = __fadd_rn(val.y, 0.0f);
        val.z = __fadd_rn(val.z, 0.0f);
        val.w = __fadd_rn(val.w, 0.0f);
      }
    }
  } else {
    int32_t edge_idx = inverse[slot];
    if (edge_idx >= 0) {
      if (compact_contiguous) {
        if (compact4 != nullptr) val = compact4[(static_cast<int64_t>(edge_idx) << 6) + c4];
      } else if (compact_strided != nullptr) {
        int64_t base = static_cast<int64_t>(edge_idx) * compact_s0 + (c4 << 2) * compact_s1;
        val.x = compact_strided[base];
        val.y = compact_strided[base + compact_s1];
        val.z = compact_strided[base + 2 * compact_s1];
        val.w = compact_strided[base + 3 * compact_s1];
      }
      if constexpr (kAddPositiveZero) {
        if (compact4 != nullptr || compact_strided != nullptr) {
          val.x = __fadd_rn(val.x, 0.0f);
          val.y = __fadd_rn(val.y, 0.0f);
          val.z = __fadd_rn(val.z, 0.0f);
          val.w = __fadd_rn(val.w, 0.0f);
        }
      }
    }
  }
  out4[(slot << 6) + c4] = val;
}

__global__ void bucket_unpack_edges_d256_vec4_kernel(
    const float4* __restrict__ tokens4,
    const int64_t* __restrict__ positions,
    float4* __restrict__ compact_out4,
    int64_t num_edges) {
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t e = tid >> 6;
  int64_t c4 = tid & 63;
  if (e >= num_edges) return;
  int64_t slot = positions[e];
  compact_out4[(e << 6) + c4] = tokens4[(slot << 6) + c4];
}

at::Tensor gate_forward_op(const at::Tensor& projected) {
  c10::cuda::CUDAGuard guard(projected.device());
  int64_t rows = projected.size(0);
  int64_t width = projected.size(1) / 2;
  auto out = at::empty({rows, width}, projected.options());
  int64_t total4 = rows * (width / 4);
  if (total4 > 0) {
    constexpr int threads = 256;
    int blocks = static_cast<int>((total4 + threads - 1) / threads);
    gate_forward_vec4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        projected.data_ptr<float>(), out.data_ptr<float>(), rows, width / 4);
  }
  return out;
}

at::Tensor gate_backward_op(const at::Tensor& projected, const at::Tensor& upstream) {
  c10::cuda::CUDAGuard guard(projected.device());
  auto out = at::empty_like(projected);
  int64_t rows = upstream.size(0);
  int64_t width = upstream.size(1);
  int64_t total = rows * width;
  if (total == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  if (upstream.is_contiguous() && (width % 4 == 0)) {
    int64_t total4 = total / 4;
    int blocks = static_cast<int>((total4 + threads - 1) / threads);
    gate_backward_vec4_kernel<false><<<blocks, threads, 0, stream>>>(
        projected.data_ptr<float>(), upstream.data_ptr<float>(), nullptr,
        out.data_ptr<float>(), rows, width / 4);
  } else {
    int blocks = static_cast<int>((total + threads - 1) / threads);
    gate_backward_strided_kernel<false><<<blocks, threads, 0, stream>>>(
        projected.data_ptr<float>(), upstream.data_ptr<float>(), nullptr,
        out.data_ptr<float>(), total, width, upstream.stride(0), upstream.stride(1));
  }
  return out;
}

at::Tensor gate_accum_first_op(
    const at::Tensor& projected,
    const at::Tensor& upstream,
    const at::Tensor& prior) {
  c10::cuda::CUDAGuard guard(projected.device());
  auto out = at::empty_like(projected);
  int64_t rows = upstream.size(0);
  int64_t width = upstream.size(1);
  int64_t total = rows * width;
  if (total == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  if (upstream.is_contiguous() && prior.is_contiguous() && (width % 4 == 0)) {
    int64_t total4 = total / 4;
    int blocks = static_cast<int>((total4 + threads - 1) / threads);
    gate_backward_vec4_kernel<true><<<blocks, threads, 0, stream>>>(
        projected.data_ptr<float>(), upstream.data_ptr<float>(), prior.data_ptr<float>(),
        out.data_ptr<float>(), rows, width / 4);
  } else {
    int blocks = static_cast<int>((total + threads - 1) / threads);
    gate_backward_strided_kernel<true><<<blocks, threads, 0, stream>>>(
        projected.data_ptr<float>(), upstream.data_ptr<float>(), prior.data_ptr<float>(),
        out.data_ptr<float>(), total, width, upstream.stride(0), upstream.stride(1));
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor> gate_double_backward_op(
    const at::Tensor& projected,
    const at::Tensor& upstream,
    const at::Tensor& direction) {
  c10::cuda::CUDAGuard guard(projected.device());
  auto grad_proj = at::empty_like(projected);
  auto grad_up = at::empty(upstream.sizes(), projected.options());
  int64_t rows = upstream.size(0);
  int64_t width = upstream.size(1);
  int64_t total = rows * width;
  if (total == 0) return {grad_proj, grad_up};
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  if (upstream.is_contiguous() && direction.is_contiguous() && (width % 4 == 0)) {
    int64_t total4 = total / 4;
    int blocks = static_cast<int>((total4 + threads - 1) / threads);
    gate_double_backward_vec4_kernel<<<blocks, threads, 0, stream>>>(
        projected.data_ptr<float>(), upstream.data_ptr<float>(), direction.data_ptr<float>(),
        grad_proj.data_ptr<float>(), grad_up.data_ptr<float>(), rows, width / 4);
  } else {
    int blocks = static_cast<int>((total + threads - 1) / threads);
    gate_double_backward_strided_kernel<<<blocks, threads, 0, stream>>>(
        projected.data_ptr<float>(), upstream.data_ptr<float>(), direction.data_ptr<float>(),
        grad_proj.data_ptr<float>(), grad_up.data_ptr<float>(), total, width,
        upstream.stride(0), upstream.stride(1), direction.stride(0), direction.stride(1));
  }
  return {grad_proj, grad_up};
}

at::Tensor silu_first_op(const at::Tensor& x, const at::Tensor& upstream) {
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty_like(x);
  int64_t n4 = x.numel() / 4;
  if (n4 > 0) {
    constexpr int threads = 256;
    int blocks = static_cast<int>((n4 + threads - 1) / threads);
    silu_first_vec4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(x.data_ptr<float>()),
        reinterpret_cast<const float4*>(upstream.data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        n4);
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor> silu_second_op(
    const at::Tensor& x,
    const at::Tensor& upstream,
    const at::Tensor& direction,
    bool needs_x,
    bool needs_upstream) {
  c10::cuda::CUDAGuard guard(x.device());
  at::Tensor dx = needs_x ? at::empty_like(x) : at::Tensor();
  at::Tensor dg = needs_upstream ? at::empty_like(upstream) : at::Tensor();
  int64_t n4 = x.numel() / 4;
  if (n4 > 0 && (needs_x || needs_upstream)) {
    constexpr int threads = 256;
    int blocks = static_cast<int>((n4 + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const float4*>(x.data_ptr<float>());
    const auto* gp = needs_x ? reinterpret_cast<const float4*>(upstream.data_ptr<float>()) : nullptr;
    const auto* vp = reinterpret_cast<const float4*>(direction.data_ptr<float>());
    auto* dxp = needs_x ? reinterpret_cast<float4*>(dx.data_ptr<float>()) : nullptr;
    auto* dgp = needs_upstream ? reinterpret_cast<float4*>(dg.data_ptr<float>()) : nullptr;
    if (needs_x && needs_upstream) {
      silu_second_vec4_kernel<true, true><<<blocks, threads, 0, stream>>>(xp, gp, vp, dxp, dgp, n4);
    } else if (needs_x) {
      silu_second_vec4_kernel<true, false><<<blocks, threads, 0, stream>>>(xp, gp, vp, dxp, dgp, n4);
    } else {
      silu_second_vec4_kernel<false, true><<<blocks, threads, 0, stream>>>(xp, gp, vp, dxp, dgp, n4);
    }
  }
  return {dx, dg};
}

at::Tensor bucket_pack_d256_op(
    const c10::optional<at::Tensor>& center_opt,
    const c10::optional<at::Tensor>& compact_opt,
    const at::Tensor& inverse,
    int64_t rows,
    int64_t width,
    bool add_positive_zero) {
  c10::cuda::CUDAGuard guard(inverse.device());
  auto opts = inverse.options().dtype(at::kFloat);
  auto out = at::empty({rows, width, 256}, opts);
  int64_t total_slots = rows * width;
  if (total_slots == 0) return out;

  bool c_has = center_opt.has_value() && center_opt->defined();
  bool e_has = compact_opt.has_value() && compact_opt->defined();
  bool c_contig = !c_has || center_opt->is_contiguous();
  bool e_contig = !e_has || compact_opt->is_contiguous();
  const float4* c4 = (c_has && c_contig) ? reinterpret_cast<const float4*>(center_opt->data_ptr<float>()) : nullptr;
  const float* cs = (c_has && !c_contig) ? center_opt->data_ptr<float>() : nullptr;
  int64_t cs0 = c_has ? center_opt->stride(0) : 0;
  int64_t cs1 = c_has ? center_opt->stride(1) : 0;

  const float4* e4 = (e_has && e_contig) ? reinterpret_cast<const float4*>(compact_opt->data_ptr<float>()) : nullptr;
  const float* es = (e_has && !e_contig) ? compact_opt->data_ptr<float>() : nullptr;
  int64_t es0 = e_has ? compact_opt->stride(0) : 0;
  int64_t es1 = e_has ? compact_opt->stride(1) : 0;

  int64_t total_threads = total_slots * 64;
  constexpr int threads = 256;
  int blocks = static_cast<int>((total_threads + threads - 1) / threads);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (add_positive_zero) {
    bucket_pack_d256_vec4_kernel<true><<<blocks, threads, 0, stream>>>(
        c4, cs, cs0, cs1, c_contig, e4, es, es0, es1, e_contig,
        inverse.data_ptr<int32_t>(), reinterpret_cast<float4*>(out.data_ptr<float>()),
        total_slots, width);
  } else {
    bucket_pack_d256_vec4_kernel<false><<<blocks, threads, 0, stream>>>(
        c4, cs, cs0, cs1, c_contig, e4, es, es0, es1, e_contig,
        inverse.data_ptr<int32_t>(), reinterpret_cast<float4*>(out.data_ptr<float>()),
        total_slots, width);
  }
  return out;
}

at::Tensor bucket_unpack_edges_d256_op(
    const at::Tensor& tokens,
    const at::Tensor& positions) {
  c10::cuda::CUDAGuard guard(tokens.device());
  int64_t num_edges = positions.numel();
  auto out = at::empty({num_edges, 256}, tokens.options());
  if (num_edges > 0) {
    int64_t total_threads = num_edges * 64;
    constexpr int threads = 256;
    int blocks = static_cast<int>((total_threads + threads - 1) / threads);
    bucket_unpack_edges_d256_vec4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(tokens.data_ptr<float>()),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        num_edges);
  }
  return out;
}

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

class CGateB1Node : public torch::autograd::Function<CGateB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& projected,
      const at::Tensor& upstream) {
    ctx->set_materialize_grads(false);
    auto out = gate_backward_op(projected, upstream);
    ctx->save_for_backward({projected, upstream});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& direction = grads[0];
    if (!direction.defined()) return {at::Tensor(), at::Tensor()};
    const auto s = ctx->get_saved_variables();
    auto [g_proj, g_up] = gate_double_backward_op(s[0], s[1], direction);
    return {
        ctx->needs_input_grad(0) ? g_proj : at::Tensor(),
        ctx->needs_input_grad(1) ? g_up : at::Tensor()};
  }
};

class CGateFwdNode : public torch::autograd::Function<CGateFwdNode> {
 public:
  static at::Tensor forward(AutogradContext* ctx, const at::Tensor& projected) {
    ctx->set_materialize_grads(false);
    auto out = gate_forward_op(projected);
    ctx->save_for_backward({projected});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& upstream = grads[0];
    if (!upstream.defined() || !ctx->needs_input_grad(0)) return {at::Tensor()};
    const auto s = ctx->get_saved_variables();
    if (!at::GradMode::is_enabled()) {
      return {gate_backward_op(s[0], upstream)};
    }
    return {CGateB1Node::apply(s[0], upstream)};
  }
};

at::Tensor gate_autograd_op(const at::Tensor& projected) {
  return CGateFwdNode::apply(projected);
}

class CGateAccumFwdNode : public torch::autograd::Function<CGateAccumFwdNode> {
 public:
  static variable_list forward(AutogradContext* ctx, const at::Tensor& projected) {
    ctx->set_materialize_grads(false);
    auto output = gate_forward_op(projected);
    auto projected_output = projected.view_as(projected);
    ctx->save_for_backward({projected_output});
    return {output, projected_output};
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& upstream = grads[0];
    const auto& projected_adjoint = grads[1];
    if (!ctx->needs_input_grad(0) || (!upstream.defined() && !projected_adjoint.defined())) {
      return {at::Tensor()};
    }
    if (!upstream.defined()) {
      return {projected_adjoint};
    }
    const auto s = ctx->get_saved_variables();
    const auto& projected = s[0];
    if (!at::GradMode::is_enabled() && projected_adjoint.defined() && projected_adjoint.is_contiguous()) {
      return {gate_accum_first_op(projected, upstream, projected_adjoint)};
    }
    at::Tensor direct = at::GradMode::is_enabled()
        ? CGateB1Node::apply(projected, upstream)
        : gate_backward_op(projected, upstream);
    return {projected_adjoint.defined() ? (direct + projected_adjoint) : direct};
  }
};

at::Tensor gate_accum_autograd_op(const at::Tensor& projected) {
  return CGateAccumFwdNode::apply(projected)[0];
}

class CSiluB1Node : public torch::autograd::Function<CSiluB1Node> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx,
      const at::Tensor& x,
      const at::Tensor& upstream) {
    ctx->set_materialize_grads(false);
    auto up_c = upstream.contiguous();
    auto out = silu_first_op(x, up_c);
    ctx->save_for_backward({x, up_c});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& direction = grads[0];
    if (!direction.defined()) return {at::Tensor(), at::Tensor()};
    const auto s = ctx->get_saved_variables();
    const bool nx = ctx->needs_input_grad(0);
    const bool ng = ctx->needs_input_grad(1);
    auto [dx, dg] = silu_second_op(s[0], s[1], direction.contiguous(), nx, ng);
    return {dx, dg};
  }
};

class CSiluFwdNode : public torch::autograd::Function<CSiluFwdNode> {
 public:
  static at::Tensor forward(AutogradContext* ctx, const at::Tensor& x) {
    ctx->set_materialize_grads(false);
    auto out = at::silu(x);
    ctx->save_for_backward({x});
    return out;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto& upstream = grads[0];
    if (!upstream.defined() || !ctx->needs_input_grad(0)) return {at::Tensor()};
    const auto s = ctx->get_saved_variables();
    if (!at::GradMode::is_enabled()) {
      return {silu_first_op(s[0], upstream.contiguous())};
    }
    return {CSiluB1Node::apply(s[0], upstream)};
  }
};

at::Tensor silu_autograd_op(const at::Tensor& x) {
  return CSiluFwdNode::apply(x);
}

}  // namespace

TORCH_LIBRARY(e113_c_pointwise_exact, m) {
  m.def("gate_forward(Tensor projected) -> Tensor");
  m.def("gate_backward(Tensor projected, Tensor upstream) -> Tensor");
  m.def("gate_accum_first(Tensor projected, Tensor upstream, Tensor prior) -> Tensor");
  m.def("gate_double_backward(Tensor projected, Tensor upstream, Tensor direction) -> (Tensor, Tensor)");
  m.def("gate_autograd(Tensor projected) -> Tensor");
  m.def("gate_accum_autograd(Tensor projected) -> Tensor");
  m.def("silu_first(Tensor x, Tensor upstream) -> Tensor");
  m.def("silu_second(Tensor x, Tensor upstream, Tensor direction, bool needs_x, bool needs_upstream) -> (Tensor, Tensor)");
  m.def("silu_autograd(Tensor x) -> Tensor");
  m.def("bucket_pack_d256(Tensor? center, Tensor? compact, Tensor inverse, int rows, int width, bool add_positive_zero) -> Tensor");
  m.def("bucket_unpack_edges_d256(Tensor tokens, Tensor positions) -> Tensor");
}

TORCH_LIBRARY_IMPL(e113_c_pointwise_exact, CUDA, m) {
  m.impl("gate_forward", &gate_forward_op);
  m.impl("gate_backward", &gate_backward_op);
  m.impl("gate_accum_first", &gate_accum_first_op);
  m.impl("gate_double_backward", &gate_double_backward_op);
  m.impl("silu_first", &silu_first_op);
  m.impl("silu_second", &silu_second_op);
  m.impl("bucket_pack_d256", &bucket_pack_d256_op);
  m.impl("bucket_unpack_edges_d256", &bucket_unpack_edges_d256_op);
}

TORCH_LIBRARY_IMPL(e113_c_pointwise_exact, CompositeImplicitAutograd, m) {
  m.impl("gate_autograd", &gate_autograd_op);
  m.impl("gate_accum_autograd", &gate_accum_autograd_op);
  m.impl("silu_autograd", &silu_autograd_op);
}
