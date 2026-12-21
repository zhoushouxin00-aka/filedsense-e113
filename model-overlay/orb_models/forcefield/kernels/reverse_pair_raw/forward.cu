#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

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

__device__ __forceinline__ void write_row_regs(
    float4* normalized, int row, int column, float4 value, float2 stats,
    float4 gamma, float4 beta) {
  normalized[static_cast<int64_t>(row) * 128 + column] = make_float4(
      affine(value.x, stats.x, stats.y, gamma.x, beta.x),
      affine(value.y, stats.x, stats.y, gamma.y, beta.y),
      affine(value.z, stats.x, stats.y, gamma.z, beta.z),
      affine(value.w, stats.x, stats.y, gamma.w, beta.w));
}

template <bool Compact>
__global__ __launch_bounds__(128, 8) void paired_reverse_forward(
    const float4* __restrict__ edges, const float4* __restrict__ baseline,
    const float4* __restrict__ weight, const float4* __restrict__ bias,
    const float* __restrict__ cutoff, const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid, const int32_t* __restrict__ owners,
    int total_items,
    float4* __restrict__ residual, float4* __restrict__ normalized,
    float* __restrict__ mean, float* __restrict__ inverse, float eps) {
  const int thread = threadIdx.x;
  const int half = thread >> 6;
  const int column = thread & 63;
  const float4 w_self = weight[thread];
  const float4 b_self = bias[thread];
  const float4 w_swap = weight[thread ^ 64];
  const float4 b_swap = bias[thread ^ 64];

  __shared__ Moments warp[4];
  __shared__ float2 stats[2];

  for (int idx = static_cast<int>(blockIdx.x); idx < total_items; idx += static_cast<int>(gridDim.x)) {
    const int owner = Compact ? owners[idx] : idx;
    const bool exists = valid[owner];
    const int mate = exists ? static_cast<int>(reverse[owner]) : owner;
    if (!Compact && exists && mate < owner) {
      continue;
    }
    const bool distinct = exists && mate != owner;
    const int row = half == 0 ? owner : mate;
    const bool read = (half == 0 || exists) && cutoff[row] > 0.0f;
    const float4 value = read ? edges[static_cast<int64_t>(row) * 64 + column] : make_float4(0, 0, 0, 0);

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

    write_row_regs(normalized, owner, thread, value, stats[0], w_self, b_self);
    if (distinct) {
      write_row_regs(normalized, mate, thread ^ 64, value, stats[1], w_swap, b_swap);
    }
    if (half == 0 || distinct) {
      const auto prior = baseline[static_cast<int64_t>(row) * 64 + column];
      residual[static_cast<int64_t>(row) * 64 + column] = make_float4(
          __fadd_rn(prior.x, value.x), __fadd_rn(prior.y, value.y),
          __fadd_rn(prior.z, value.z), __fadd_rn(prior.w, value.w));
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float4 native_dx_128(
    float4 x, float4 dy, float4 gamma, float m, float inv, float smem_red[2][4]) {
  float sum_a = 0.0f;
  float sum_b = 0.0f;
  auto accum = [&](float xi, float gi, float wi) {
    const float prod = __fmul_rn(gi, wi);
    sum_a = __fadd_rn(sum_a, prod);
    sum_b = __fmaf_rn(__fmul_rn(prod, __fsub_rn(xi, m)), inv, sum_b);
  };
  accum(x.x, dy.x, gamma.x);
  accum(x.y, dy.y, gamma.y);
  accum(x.z, dy.z, gamma.z);
  accum(x.w, dy.w, gamma.w);

  #pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum_a = __fadd_rn(sum_a, __shfl_down_sync(0xffffffff, sum_a, delta));
    sum_b = __fadd_rn(sum_b, __shfl_down_sync(0xffffffff, sum_b, delta));
  }
  if ((threadIdx.x & 31) == 0) {
    smem_red[0][threadIdx.x >> 5] = sum_a;
    smem_red[1][threadIdx.x >> 5] = sum_b;
  }
  __syncthreads();
  const float a = __fadd_rn(__fadd_rn(smem_red[0][0], smem_red[0][2]),
                            __fadd_rn(smem_red[0][1], smem_red[0][3]));
  const float b = __fadd_rn(__fadd_rn(smem_red[1][0], smem_red[1][2]),
                            __fadd_rn(smem_red[1][1], smem_red[1][3]));
  __syncthreads();

  const float scale_inv = __fmul_rn(0.001953125f, inv);
  auto finish = [&](float xi, float gi, float wi) {
    const float corr = __fmul_rn(__fmul_rn(__fsub_rn(xi, m), inv), b);
    const float dxi = __fmaf_rn(__fmul_rn(512.0f, wi), gi, -corr);
    return __fmul_rn(__fsub_rn(dxi, a), scale_inv);
  };
  return make_float4(
      finish(x.x, dy.x, gamma.x),
      finish(x.y, dy.y, gamma.y),
      finish(x.z, dy.z, gamma.z),
      finish(x.w, dy.w, gamma.w));
}

template <bool ExactOrder>
__device__ __forceinline__ void write_edge_vjp(
    float4* __restrict__ output,
    const float4* __restrict__ residual,
    int64_t residual_vec_stride,
    int row,
    int column,
    float4 direct,
    float4 reflected,
    bool active) {
  auto pos_zero = [](float v) { return v == 0.0f ? 0.0f : v; };
  reflected = make_float4(pos_zero(reflected.x), pos_zero(reflected.y),
                          pos_zero(reflected.z), pos_zero(reflected.w));
  if (active) {
    const float4 skip = residual[static_cast<int64_t>(row) * residual_vec_stride + column];
    float4 out;
    if constexpr (ExactOrder) {
      out.x = __fadd_rn(__fadd_rn(direct.x, skip.x), reflected.x);
      out.y = __fadd_rn(__fadd_rn(direct.y, skip.y), reflected.y);
      out.z = __fadd_rn(__fadd_rn(direct.z, skip.z), reflected.z);
      out.w = __fadd_rn(__fadd_rn(direct.w, skip.w), reflected.w);
    } else {
      out.x = __fadd_rn(__fadd_rn(direct.x, reflected.x), skip.x);
      out.y = __fadd_rn(__fadd_rn(direct.y, reflected.y), skip.y);
      out.z = __fadd_rn(__fadd_rn(direct.z, reflected.z), skip.z);
      out.w = __fadd_rn(__fadd_rn(direct.w, reflected.w), skip.w);
    }
    output[static_cast<int64_t>(row) * 64 + column] = out;
  } else {
    output[static_cast<int64_t>(row) * 64 + column] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

template <bool Compact, bool ExactOrder>
__global__ __launch_bounds__(128) void paired_reverse_backward_partials_kernel(
    const float4* __restrict__ edges,
    const float4* __restrict__ upstream,
    const float4* __restrict__ weight,
    const float* __restrict__ mean,
    const float* __restrict__ inverse,
    const float4* __restrict__ residual,
    int64_t residual_vec_stride,
    const float* __restrict__ cutoff,
    const int64_t* __restrict__ reverse,
    const bool* __restrict__ valid,
    const int32_t* __restrict__ owners,
    int total_items,
    float4* __restrict__ output,
    float4* __restrict__ partials_dg,
    float4* __restrict__ partials_db) {
  const int thread = threadIdx.x;  // 0..127
  const int half = thread >> 6;    // 0 or 1
  const int column = thread & 63;  // 0..63

  const float4 gamma = weight[thread];
  float4 acc_dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc_db = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __shared__ float4 smem_vec[2][64];
  __shared__ float smem_red[2][4];

  auto accum_affine = [&](float4 x, float4 dy, float m, float inv) {
    acc_dg.x = __fmaf_rn(__fmul_rn(dy.x, __fsub_rn(x.x, m)), inv, acc_dg.x);
    acc_dg.y = __fmaf_rn(__fmul_rn(dy.y, __fsub_rn(x.y, m)), inv, acc_dg.y);
    acc_dg.z = __fmaf_rn(__fmul_rn(dy.z, __fsub_rn(x.z, m)), inv, acc_dg.z);
    acc_dg.w = __fmaf_rn(__fmul_rn(dy.w, __fsub_rn(x.w, m)), inv, acc_dg.w);
    acc_db.x = __fadd_rn(acc_db.x, dy.x);
    acc_db.y = __fadd_rn(acc_db.y, dy.y);
    acc_db.z = __fadd_rn(acc_db.z, dy.z);
    acc_db.w = __fadd_rn(acc_db.w, dy.w);
  };

  for (int idx = blockIdx.x; idx < total_items; idx += gridDim.x) {
    const int owner = Compact ? owners[idx] : idx;
    const bool exists = valid[owner];
    const int mate = exists ? static_cast<int>(reverse[owner]) : owner;
    if (!Compact && exists && mate < owner) {
      continue;
    }
    const bool distinct = exists && mate != owner;
    const bool active_owner = cutoff[owner] > 0.0f;
    const bool active_mate = exists && (cutoff[mate] > 0.0f);

    const int load_row = (half == 0) ? owner : mate;
    const bool do_load = (half == 0) ? active_owner : active_mate;
    smem_vec[half][column] = do_load
        ? edges[static_cast<int64_t>(load_row) * 64 + column]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();

    const float4 x_owner = smem_vec[half][column];
    const float4 dy_owner = upstream[static_cast<int64_t>(owner) * 128 + thread];
    const float m_owner = mean[owner];
    const float inv_owner = inverse[owner];
    accum_affine(x_owner, dy_owner, m_owner, inv_owner);
    const float4 dx_owner = native_dx_128(x_owner, dy_owner, gamma, m_owner, inv_owner, smem_red);

    if (distinct) {
      const float4 x_mate = smem_vec[1 ^ half][column];
      __syncthreads();
      const float4 dy_mate = upstream[static_cast<int64_t>(mate) * 128 + thread];
      const float m_mate = mean[mate];
      const float inv_mate = inverse[mate];
      accum_affine(x_mate, dy_mate, m_mate, inv_mate);
      const float4 dx_mate = native_dx_128(x_mate, dy_mate, gamma, m_mate, inv_mate, smem_red);

      if (half == 0) {
        smem_vec[1][column] = dx_mate;  // mate_direct (from half 0) -> half 1
      } else {
        smem_vec[0][column] = dx_mate;  // mate_reflected (from half 1) -> half 0
      }
      __syncthreads();

      const int out_row = (half == 0) ? owner : mate;
      const bool out_active = (half == 0) ? active_owner : active_mate;
      const float4 out_direct = (half == 0) ? dx_owner : smem_vec[1][column];
      const float4 out_refl = (half == 0) ? smem_vec[0][column] : dx_owner;
      write_edge_vjp<ExactOrder>(output, residual, residual_vec_stride, out_row, column, out_direct, out_refl, out_active);
    } else {
      if (half == 1) {
        smem_vec[0][column] = exists ? dx_owner : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      __syncthreads();
      if (half == 0) {
        write_edge_vjp<ExactOrder>(output, residual, residual_vec_stride, owner, column, dx_owner, smem_vec[0][column], active_owner);
      }
    }
    __syncthreads();
  }

  partials_dg[static_cast<int64_t>(blockIdx.x) * 128 + thread] = acc_dg;
  partials_db[static_cast<int64_t>(blockIdx.x) * 128 + thread] = acc_db;
}

__global__ __launch_bounds__(256) void reduce_pair_affine_partials_kernel(
    const float4* __restrict__ partials_dg,
    const float4* __restrict__ partials_db,
    int num_ctas,
    float4* __restrict__ out_dg,
    float4* __restrict__ out_db) {
  const int vcol = blockIdx.x * 32 + threadIdx.x;  // 0..127 (128 * float4 = 512 cols across 4 blocks)
  const int wy = threadIdx.y;                      // 0..7
  float4 dg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 db = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (vcol < 128) {
    for (int s = wy; s < num_ctas; s += 8) {
      const float4 vg = partials_dg[static_cast<int64_t>(s) * 128 + vcol];
      const float4 vb = partials_db[static_cast<int64_t>(s) * 128 + vcol];
      dg.x = __fadd_rn(dg.x, vg.x);
      dg.y = __fadd_rn(dg.y, vg.y);
      dg.z = __fadd_rn(dg.z, vg.z);
      dg.w = __fadd_rn(dg.w, vg.w);
      db.x = __fadd_rn(db.x, vb.x);
      db.y = __fadd_rn(db.y, vb.y);
      db.z = __fadd_rn(db.z, vb.z);
      db.w = __fadd_rn(db.w, vb.w);
    }
  }
  __shared__ float4 smem_g[8][32];
  __shared__ float4 smem_b[8][32];
  smem_g[wy][threadIdx.x] = dg;
  smem_b[wy][threadIdx.x] = db;
  for (int offset = 4; offset > 0; offset >>= 1) {
    __syncthreads();
    if (wy < offset) {
      const float4 og = smem_g[wy + offset][threadIdx.x];
      const float4 ob = smem_b[wy + offset][threadIdx.x];
      dg = make_float4(__fadd_rn(dg.x, og.x), __fadd_rn(dg.y, og.y), __fadd_rn(dg.z, og.z), __fadd_rn(dg.w, og.w));
      db = make_float4(__fadd_rn(db.x, ob.x), __fadd_rn(db.y, ob.y), __fadd_rn(db.z, ob.z), __fadd_rn(db.w, ob.w));
      smem_g[wy][threadIdx.x] = dg;
      smem_b[wy][threadIdx.x] = db;
    }
  }
  if (wy == 0 && vcol < 128) {
    out_dg[vcol] = dg;
    out_db[vcol] = db;
  }
}

using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

Outputs forward(const at::Tensor& edges, const at::Tensor& baseline,
                const at::Tensor& weight, const at::Tensor& bias, const at::Tensor& cutoff,
                const at::Tensor& reverse, const at::Tensor& valid,
                const std::optional<at::Tensor>& owners, double eps) {
  const c10::cuda::CUDAGuard guard(edges.device());
  const auto rows = edges.size(0);
  auto normalized = at::empty({rows, 512}, edges.options());
  auto residual = at::empty_like(edges);
  auto mean = at::empty({rows, 1}, edges.options());
  auto inverse = at::empty_like(mean);
  if (rows == 0) {
    return {residual, normalized, mean, inverse};
  }
  const auto float4_read = [](const at::Tensor& tensor) {
    return reinterpret_cast<const float4*>(tensor.const_data_ptr<float>());
  };
  const auto float4_write = [](at::Tensor& tensor) {
    return reinterpret_cast<float4*>(tensor.data_ptr<float>());
  };
  const auto stream = at::cuda::getCurrentCUDAStream(edges.get_device());
  const bool compact = owners.has_value() && owners->defined();
  const int64_t total_items = compact ? owners->numel() : rows;
  if (total_items == 0) {
    return {residual, normalized, mean, inverse};
  }
  const int num_fwd_ctas = static_cast<int>(std::min<int64_t>(total_items, 880));
  auto kernel = compact ? paired_reverse_forward<true> : paired_reverse_forward<false>;
  kernel<<<static_cast<unsigned>(num_fwd_ctas), 128, 0, stream>>>(
      float4_read(edges), float4_read(baseline), float4_read(weight), float4_read(bias),
      cutoff.const_data_ptr<float>(), reverse.const_data_ptr<int64_t>(), valid.const_data_ptr<bool>(),
      compact ? owners->const_data_ptr<int32_t>() : nullptr,
      static_cast<int>(total_items),
      float4_write(residual), float4_write(normalized), mean.data_ptr<float>(), inverse.data_ptr<float>(),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {residual, normalized, mean, inverse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> paired_backward(
    const at::Tensor& edges,
    const at::Tensor& upstream,
    const at::Tensor& weight,
    const at::Tensor& mean,
    const at::Tensor& inverse,
    const at::Tensor& residual,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    const std::optional<at::Tensor>& owners,
    bool exact_order) {
  const c10::cuda::CUDAGuard guard(edges.device());
  const int64_t rows = edges.size(0);
  auto output = at::empty({rows, 256}, edges.options());
  auto dgamma = at::empty({512}, edges.options());
  auto dbeta = at::empty({512}, edges.options());
  if (rows == 0) {
    dgamma.zero_();
    dbeta.zero_();
    return {output, dgamma, dbeta};
  }
  const bool compact = owners.has_value() && owners->defined();
  const int64_t total_items = compact ? owners->numel() : rows;
  if (total_items == 0) {
    output.zero_();
    dgamma.zero_();
    dbeta.zero_();
    return {output, dgamma, dbeta};
  }
  const int num_ctas = static_cast<int>(std::min<int64_t>(total_items, 880));
  thread_local at::Tensor tls_partials[16];
  const int dev_idx = edges.get_device();
  if (dev_idx >= 0 && dev_idx < 16 && (!tls_partials[dev_idx].defined() || tls_partials[dev_idx].size(0) < 1760)) {
    tls_partials[dev_idx] = at::empty({1760, 512}, edges.options());
  }
  at::Tensor partials_pair = (dev_idx >= 0 && dev_idx < 16)
      ? tls_partials[dev_idx]
      : at::empty({num_ctas * 2, 512}, edges.options());
  auto partials_dg = partials_pair.narrow(0, 0, num_ctas);
  auto partials_db = partials_pair.narrow(0, num_ctas, num_ctas);
  const int64_t residual_vec_stride = exact_order ? (residual.stride(0) / 4) : 64;
  const auto stream = at::cuda::getCurrentCUDAStream(edges.get_device());

  auto launch_bwd = [&](auto compact_tag, auto exact_tag) {
    paired_reverse_backward_partials_kernel<decltype(compact_tag)::value, decltype(exact_tag)::value>
        <<<static_cast<unsigned>(num_ctas), 128, 0, stream>>>(
            reinterpret_cast<const float4*>(edges.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(upstream.const_data_ptr<float>()),
            reinterpret_cast<const float4*>(weight.const_data_ptr<float>()),
            mean.const_data_ptr<float>(),
            inverse.const_data_ptr<float>(),
            reinterpret_cast<const float4*>(residual.const_data_ptr<float>()),
            residual_vec_stride,
            cutoff.const_data_ptr<float>(),
            reverse.const_data_ptr<int64_t>(),
            valid.const_data_ptr<bool>(),
            compact ? owners->const_data_ptr<int32_t>() : nullptr,
            static_cast<int>(total_items),
            reinterpret_cast<float4*>(output.data_ptr<float>()),
            reinterpret_cast<float4*>(partials_dg.data_ptr<float>()),
            reinterpret_cast<float4*>(partials_db.data_ptr<float>()));
  };
  if (compact) {
    if (exact_order) {
      launch_bwd(std::true_type{}, std::true_type{});
    } else {
      launch_bwd(std::true_type{}, std::false_type{});
    }
  } else {
    if (exact_order) {
      launch_bwd(std::false_type{}, std::true_type{});
    } else {
      launch_bwd(std::false_type{}, std::false_type{});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  reduce_pair_affine_partials_kernel<<<4, dim3(32, 8), 0, stream>>>(
      reinterpret_cast<const float4*>(partials_dg.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(partials_db.const_data_ptr<float>()),
      num_ctas,
      reinterpret_cast<float4*>(dgamma.data_ptr<float>()),
      reinterpret_cast<float4*>(dbeta.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, dgamma, dbeta};
}

}  // namespace

TORCH_LIBRARY(e113_reverse_pair_raw, library) {
  library.def("forward(Tensor edges, Tensor baseline, Tensor weight, Tensor bias, Tensor cutoff, "
              "Tensor reverse, Tensor valid, Tensor? owners, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
  library.def("paired_backward(Tensor edges, Tensor upstream, Tensor weight, Tensor mean, Tensor inverse, "
              "Tensor residual, Tensor cutoff, Tensor reverse, Tensor valid, Tensor? owners, "
              "bool exact_order) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_reverse_pair_raw, CUDA, library) {
  library.impl("forward", TORCH_FN(forward));
  library.impl("paired_backward", TORCH_FN(paired_backward));
}
