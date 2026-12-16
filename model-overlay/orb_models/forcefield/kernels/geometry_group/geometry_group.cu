#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <torch/library.h>

#include <cstdint>
#include <tuple>

#include "../unpadded_attention/cublaslt_tf32.cuh"

namespace {

constexpr int kWidth = 256;
constexpr int kBlocks = 15;
constexpr int kStackedWidth = kBlocks * kWidth;  // 3840
constexpr int kVec = 4;
constexpr int kVecPerRow = kWidth / kVec;        // 64
constexpr int kStackedVecPerRow = kStackedWidth / kVec;  // 960
constexpr int kLanes = 32;
constexpr int kWarps = 4;
constexpr int kGridX = kVecPerRow / kLanes;      // 2
constexpr int kGridY = 165;
constexpr int kRowStride = kWarps * kGridY;      // 660

__device__ __forceinline__ float silu_fwd(float x) {
  const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, c10::cuda::compat::exp(-x)));
  return __fmul_rn(x, sig);
}

__device__ __forceinline__ float silu_bwd(float g, float x) {
  const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, c10::cuda::compat::exp(-x)));
  const float slope = __fmaf_rn(x, __fsub_rn(1.0f, sig), 1.0f);
  return __fmul_rn(__fmul_rn(g, sig), slope);
}

__device__ __forceinline__ float4 sum_pair(float4 a, float4 b) {
  return make_float4(
      __fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
      __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float4 warp_row_tree(float4 value, float4* shared) {
  const int index = threadIdx.y * kLanes + threadIdx.x;
  shared[index] = value;
  for (int offset = kWarps / 2; offset > 0; offset /= 2) {
    __syncthreads();
    if (threadIdx.y < offset) {
      value = sum_pair(value, shared[index + offset * kLanes]);
      shared[index] = value;
    }
  }
  return value;
}

__global__ void geometry_add_silu_forward_kernel(
    const float4* __restrict__ p_init_all,
    int block_idx,
    const float4* __restrict__ p_msg,
    int rows,
    float4* __restrict__ hidden,
    float4* __restrict__ preact) {
  const int total_vecs = rows * kVecPerRow;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int row = idx / kVecPerRow;
  const int vec = idx % kVecPerRow;
  const float4 a = p_init_all[static_cast<int64_t>(row) * kStackedVecPerRow + block_idx * kVecPerRow + vec];
  const float4 b = p_msg[idx];
  const float4 pre = sum_pair(a, b);
  preact[idx] = pre;
  hidden[idx] = make_float4(
      silu_fwd(pre.x), silu_fwd(pre.y), silu_fwd(pre.z), silu_fwd(pre.w));
}

__global__ void geometry_silu_bwd_scatter_partials_kernel(
    const float4* __restrict__ grad_hidden,
    const float4* __restrict__ preact,
    int block_idx,
    int rows,
    float4* __restrict__ dp_msg,
    float4* __restrict__ dp_init_all,
    float4* __restrict__ partials) {
  const int col = blockIdx.x * kLanes + threadIdx.x;  // 0..63
  const int first_row = blockIdx.y * kWarps + threadIdx.y;
  float4 acc[4]{};
  for (int base = first_row; base < rows; base += 4 * kRowStride) {
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
      const int row = base + group * kRowStride;
      if (row < rows) {
        const int64_t addr = static_cast<int64_t>(row) * kVecPerRow + col;
        const float4 g = grad_hidden[addr];
        const float4 x = preact[addr];
        const float4 dp = make_float4(
            silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
        dp_msg[addr] = dp;
        if (dp_init_all != nullptr) {
          dp_init_all[static_cast<int64_t>(row) * kStackedVecPerRow + block_idx * kVecPerRow + col] = dp;
        }
        acc[group] = sum_pair(acc[group], dp);
      }
    }
  }
  const float4 combined = sum_pair(sum_pair(sum_pair(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(combined, shared);
  if (threadIdx.y == 0) {
    partials[blockIdx.y * kVecPerRow + col] = reduced;
  }
}

__global__ void geometry_finish_dbias_kernel(
    const float4* __restrict__ partials,
    float4* __restrict__ dbias) {
  const int col = blockIdx.x * kLanes + threadIdx.x;  // 0..63
  float4 sum{};
  for (int part = threadIdx.y; part < kGridY; part += kWarps) {
    sum = sum_pair(sum, partials[part * kVecPerRow + col]);
  }
  __shared__ float4 shared[kWarps * kLanes];
  const float4 reduced = warp_row_tree(sum, shared);
  if (threadIdx.y == 0) {
    dbias[col] = reduced;
  }
}

bool aligned_fp32_2d(const at::Tensor& t, int64_t cols) {
  return t.is_cuda() && t.scalar_type() == at::kFloat && t.dim() == 2 &&
      t.size(1) == cols && t.is_contiguous() && !t.is_conj() && !t.is_neg() &&
      reinterpret_cast<uintptr_t>(t.const_data_ptr<float>()) % alignof(float4) == 0;
}

std::tuple<at::Tensor, at::Tensor> add_silu_forward(
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& p_msg) {
  TORCH_CHECK(0 <= block_idx && block_idx < kBlocks, "invalid geometry block_idx");
  TORCH_CHECK(aligned_fp32_2d(p_init_all, kStackedWidth) && aligned_fp32_2d(p_msg, kWidth) &&
              p_init_all.size(0) == p_msg.size(0) && p_init_all.device() == p_msg.device(),
              "invalid geometry forward operands");
  const c10::cuda::CUDAGuard guard(p_msg.device());
  const int64_t rows = p_msg.size(0);
  auto hidden = at::empty_like(p_msg);
  auto preact = at::empty_like(p_msg);
  if (rows == 0) {
    return {hidden, preact};
  }
  const int total_vecs = static_cast<int>(rows * kVecPerRow);
  constexpr int kThreads = 256;
  const int blocks = (total_vecs + kThreads - 1) / kThreads;
  const auto stream = at::cuda::getCurrentCUDAStream(p_msg.get_device());
  geometry_add_silu_forward_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const float4*>(p_init_all.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      reinterpret_cast<const float4*>(p_msg.const_data_ptr<float>()),
      static_cast<int>(rows),
      reinterpret_cast<float4*>(hidden.data_ptr<float>()),
      reinterpret_cast<float4*>(preact.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {hidden, preact};
}

std::tuple<at::Tensor, at::Tensor> silu_backward_scatter_dbias(
    const at::Tensor& grad_hidden,
    const at::Tensor& preact,
    const at::Tensor& dp_init_all,
    int64_t block_idx) {
  TORCH_CHECK(0 <= block_idx && block_idx < kBlocks, "invalid geometry block_idx");
  TORCH_CHECK(aligned_fp32_2d(preact, kWidth), "invalid geometry preact");
  const c10::cuda::CUDAGuard guard(preact.device());
  auto grad_contig = grad_hidden.contiguous();
  const int64_t rows = preact.size(0);
  TORCH_CHECK(aligned_fp32_2d(grad_contig, kWidth) && grad_contig.size(0) == rows,
              "invalid geometry grad_hidden");
  float4* dp_init_ptr = nullptr;
  if (dp_init_all.defined() && dp_init_all.numel() > 0) {
    TORCH_CHECK(aligned_fp32_2d(dp_init_all, kStackedWidth) && dp_init_all.size(0) == rows &&
                dp_init_all.device() == preact.device(),
                "invalid dp_init_all buffer");
    dp_init_ptr = reinterpret_cast<float4*>(dp_init_all.data_ptr<float>());
  }
  auto dp_msg = at::empty_like(preact);
  if (rows == 0) {
    return {dp_msg, at::zeros({kWidth}, preact.options())};
  }
  auto partials = at::empty({kGridY, kWidth}, preact.options());
  auto dbias = at::empty({kWidth}, preact.options());
  const dim3 block(kLanes, kWarps);
  const auto stream = at::cuda::getCurrentCUDAStream(preact.get_device());
  geometry_silu_bwd_scatter_partials_kernel<<<dim3(kGridX, kGridY), block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_contig.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(preact.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      static_cast<int>(rows),
      reinterpret_cast<float4*>(dp_msg.data_ptr<float>()),
      dp_init_ptr,
      reinterpret_cast<float4*>(partials.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  geometry_finish_dbias_kernel<<<kGridX, block, 0, stream>>>(
      reinterpret_cast<const float4*>(partials.const_data_ptr<float>()),
      reinterpret_cast<float4*>(dbias.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dp_msg, dbias};
}

__global__ void geometry_silu_bwd_scatter_only_kernel(
    const float4* __restrict__ grad_hidden,
    const float4* __restrict__ preact,
    int block_idx,
    int total_vecs,
    float4* __restrict__ dp_msg,
    float4* __restrict__ dp_init_all) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const float4 g = grad_hidden[idx];
  const float4 x = preact[idx];
  const float4 dp = make_float4(
      silu_bwd(g.x, x.x), silu_bwd(g.y, x.y), silu_bwd(g.z, x.z), silu_bwd(g.w, x.w));
  dp_msg[idx] = dp;
  if (dp_init_all != nullptr) {
    const int row = idx / kVecPerRow;
    const int col = idx % kVecPerRow;
    dp_init_all[static_cast<int64_t>(row) * kStackedVecPerRow + block_idx * kVecPerRow + col] = dp;
  }
}

at::Tensor silu_backward_scatter_only(
    const at::Tensor& grad_hidden,
    const at::Tensor& preact,
    const at::Tensor& dp_init_all,
    int64_t block_idx) {
  TORCH_CHECK(0 <= block_idx && block_idx < kBlocks, "invalid geometry block_idx");
  TORCH_CHECK(aligned_fp32_2d(preact, kWidth), "invalid geometry preact");
  const c10::cuda::CUDAGuard guard(preact.device());
  auto grad_contig = grad_hidden.contiguous();
  const int64_t rows = preact.size(0);
  TORCH_CHECK(aligned_fp32_2d(grad_contig, kWidth) && grad_contig.size(0) == rows,
              "invalid geometry grad_hidden");
  float4* dp_init_ptr = nullptr;
  if (dp_init_all.defined() && dp_init_all.numel() > 0) {
    TORCH_CHECK(aligned_fp32_2d(dp_init_all, kStackedWidth) && dp_init_all.size(0) == rows &&
                dp_init_all.device() == preact.device(),
                "invalid dp_init_all buffer");
    dp_init_ptr = reinterpret_cast<float4*>(dp_init_all.data_ptr<float>());
  }
  auto dp_msg = at::empty_like(preact);
  if (rows == 0) return dp_msg;
  const int total_vecs = static_cast<int>(rows * kVecPerRow);
  constexpr int kThreads = 256;
  const int blocks = (total_vecs + kThreads - 1) / kThreads;
  const auto stream = at::cuda::getCurrentCUDAStream(preact.get_device());
  geometry_silu_bwd_scatter_only_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_contig.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(preact.const_data_ptr<float>()),
      static_cast<int>(block_idx),
      total_vecs,
      reinterpret_cast<float4*>(dp_msg.data_ptr<float>()),
      dp_init_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dp_msg;
}

void lt_fwd_out(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias_opt,
    at::Tensor out) {
  if (e113_lt::tf32_enabled() && e113_lt::lt_linear_fwd_out_impl(x, w, bias_opt, c10::nullopt, out)) {
    return;
  }
  if (bias_opt.has_value() && bias_opt->defined()) {
    at::addmm_out(out, *bias_opt, x, w.t());
  } else {
    at::mm_out(out, x, w.t());
  }
}

at::Tensor lt_bwd_dx(const at::Tensor& dy, const at::Tensor& w) {
  return e113_lt::lt_linear_bwd_dx(dy, w);
}

void lt_bwd_dw_out(const at::Tensor& dy, const at::Tensor& x, at::Tensor dw_out) {
  if (e113_lt::tf32_enabled() && e113_lt::lt_linear_bwd_dw_db_out_impl(dy, x, dw_out, nullptr)) {
    return;
  }
  at::mm_out(dw_out, dy.t(), x);
}

std::tuple<at::Tensor, at::Tensor> lt_bwd_dw_db(const at::Tensor& dy, const at::Tensor& x) {
  return e113_lt::lt_linear_bwd_dw_db(
      dy, x, true, true, [](const at::Tensor& g) { return g.sum(0); });
}

}  // namespace

TORCH_LIBRARY(e113_geometry_group, m) {
  m.def("add_silu_forward(Tensor p_init_all, int block_idx, Tensor p_msg) -> (Tensor, Tensor)");
  m.def("silu_backward_scatter_dbias(Tensor grad_hidden, Tensor preact, Tensor dp_init_all, int block_idx) -> (Tensor, Tensor)");
  m.def("silu_backward_scatter_only(Tensor grad_hidden, Tensor preact, Tensor dp_init_all, int block_idx) -> Tensor");
  m.def("lt_fwd_out(Tensor x, Tensor w, Tensor? bias, Tensor(a!) out) -> ()");
  m.def("lt_bwd_dx(Tensor dy, Tensor w) -> Tensor");
  m.def("lt_bwd_dw_out(Tensor dy, Tensor x, Tensor(a!) dw_out) -> ()");
  m.def("lt_bwd_dw_db(Tensor dy, Tensor x) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(e113_geometry_group, CUDA, m) {
  m.impl("add_silu_forward", TORCH_FN(add_silu_forward));
  m.impl("silu_backward_scatter_dbias", TORCH_FN(silu_backward_scatter_dbias));
  m.impl("silu_backward_scatter_only", TORCH_FN(silu_backward_scatter_only));
  m.impl("lt_fwd_out", TORCH_FN(lt_fwd_out));
  m.impl("lt_bwd_dx", TORCH_FN(lt_bwd_dx));
  m.impl("lt_bwd_dw_out", TORCH_FN(lt_bwd_dw_out));
  m.impl("lt_bwd_dw_db", TORCH_FN(lt_bwd_dw_db));
}
