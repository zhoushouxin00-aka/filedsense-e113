// C++17 TORCH_LIBRARY bindings for Stage-3 Fusion #1: Fused Reverse-Edge LayerNorm(W=512).
// Loaded via CUDA Driver API (sm_120 NVRTC CUBIN) with zero GPU build dependency.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <tuple>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts = 440;  // 4 CTAs/SM on 110-SM sm_120

#define CU_CHECK(expr)                                                          \
  do {                                                                          \
    CUresult _res = (expr);                                                     \
    if (_res != CUDA_SUCCESS) {                                                 \
      const char* _err = nullptr;                                               \
      cuGetErrorString(_res, &_err);                                            \
      TORCH_CHECK(false, "CUDA Driver error in ", #expr, ": ",                  \
                  (_err ? _err : "unknown"), " (code ", (int)_res, ")");        \
    }                                                                           \
  } while (0)

struct RevLnKernels {
  std::atomic<bool> loaded{false};
  CUmodule mod = nullptr;
  CUfunction ln_fwd = nullptr;
  CUfunction silu_fwd_h = nullptr;
  CUfunction ln_b1 = nullptr;
  CUfunction ln_b2_dual = nullptr;
  CUfunction ln_bwd_accum_affine = nullptr;
  CUfunction reduce_w512 = nullptr;
  CUfunction rev_ln_fwd = nullptr;
  CUfunction rev_ln_b1 = nullptr;
  CUfunction rev_transpose = nullptr;
  CUfunction rev_transpose_sfp16 = nullptr;
  CUfunction rev_ln_b2_dual_q2 = nullptr;
  CUfunction rev_ln_bwd_accum_q2 = nullptr;
  CUfunction rev_ln_b1_pair = nullptr;
  CUfunction rev_ln_bwd_accum_pair_q2 = nullptr;
  CUfunction rev_ln_fwd_mxfp8 = nullptr;
  CUfunction rev_ln_b2_dual_q2_mxfp8 = nullptr;
  CUfunction rev_ln_fwd_sfp16_mxfp8 = nullptr;
  CUfunction rev_ln_b2_dual_q2_sfp16_mxfp8 = nullptr;
  CUfunction reduce_generic = nullptr;
  CUfunction rev_check_inv_flag = nullptr;
  CUfunction rev_zero_if_non_inv = nullptr;
  CUfunction rev_ln_fwd_generic = nullptr;
  CUfunction rev_ln_fwd_generic_sfp16_mxfp8 = nullptr;
  CUfunction rev_ln_fwd_generic_f32_mxfp8 = nullptr;
  CUfunction rev_ln_b1_pair_generic = nullptr;
  CUfunction rev_ln_b2_generic_dual_q2 = nullptr;
  CUfunction rev_ln_b2_generic_dual_q2_sfp16_mxfp8 = nullptr;
  CUfunction rev_ln_b2_generic_dual_q2_mxfp8 = nullptr;
  CUfunction rev_ln_bwd_accum_pair_generic_q2 = nullptr;
  CUfunction rev_transpose_sfp16_generic = nullptr;
  CUfunction ln_fwd_generic = nullptr;
  CUfunction ln_b1_generic = nullptr;
  CUfunction ln_b2_generic_dual = nullptr;
  CUfunction ln_bwd_accum_affine_generic = nullptr;
  CUfunction rev_add_bias_residual_generic = nullptr;
  CUfunction rev_silu_b1_generic = nullptr;
  CUfunction rev_silu_b2_generic = nullptr;
  CUfunction rev_silu_bwd_accum_generic_db1 = nullptr;
  CUfunction rev_cast_colsum_generic = nullptr;
};

std::mutex g_mutex;
std::array<RevLnKernels, kMaxDevices> g_kernels;

inline void ensure_cuda_ctx(int dev) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, dev) == CUDA_SUCCESS) {
      CUcontext pctx = nullptr;
      if (cuDevicePrimaryCtxRetain(&pctx, cu_dev) == CUDA_SUCCESS && pctx != nullptr) {
        cuCtxSetCurrent(pctx);
        cuDevicePrimaryCtxRelease(cu_dev);
      }
    }
  }
}

const RevLnKernels& get_kernels(int dev) {
  ensure_cuda_ctx(dev);
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels[dev].loaded.load(std::memory_order_acquire)) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_kernels[dev].loaded.load(std::memory_order_relaxed)) return g_kernels[dev];
  (void)at::cuda::getCurrentCUDAStream(dev);

  RevLnKernels& dk = g_kernels[dev];
  CUmodule mod = nullptr;
  CU_CHECK(cuModuleLoadData(&mod, kKernelsSm120Cubin));
  auto unload_on_err = [&](CUresult r, const char* sym) {
    if (r != CUDA_SUCCESS) {
      cuModuleUnload(mod);
      const char* err = nullptr;
      cuGetErrorString(r, &err);
      TORCH_CHECK(false, "CUDA Driver error loading ", sym, ": ", (err ? err : "unknown"), " (code ", (int)r, ")");
    }
  };
  auto load_sym = [&](CUfunction& fn, const char* sym) {
    unload_on_err(cuModuleGetFunction(&fn, mod, sym), sym);
  };
  load_sym(dk.ln_fwd, "ln_fwd_w512_f32_and_bf16");
  load_sym(dk.silu_fwd_h, "silu_fwd_f32_and_h_bf16");
  load_sym(dk.ln_b1, "ln_b1_w512_f32");
  load_sym(dk.ln_b2_dual, "ln_b2_w512_f32_dual");
  load_sym(dk.ln_bwd_accum_affine, "ln_bwd_accum_affine_w512_f32");
  load_sym(dk.reduce_w512, "reduce_partials_w512_add");
  load_sym(dk.rev_ln_fwd, "rev_ln_fwd_w512_f32_and_bf16");
  load_sym(dk.rev_ln_b1, "rev_ln_b1_w512_f32");
  load_sym(dk.rev_transpose, "rev_transpose_w256_f32");
  load_sym(dk.rev_transpose_sfp16, "rev_transpose_sfp16_w256");
  load_sym(dk.rev_ln_b2_dual_q2, "rev_ln_b2_w512_dual_q2");
  load_sym(dk.rev_ln_bwd_accum_q2, "rev_ln_bwd_accum_affine_w512_q2");
  load_sym(dk.rev_ln_b1_pair, "rev_ln_b1_pair_w512_f32");
  load_sym(dk.rev_ln_bwd_accum_pair_q2, "rev_ln_bwd_accum_pair_w512_q2");
  load_sym(dk.rev_ln_fwd_mxfp8, "rev_ln_fwd_w512_f32_and_mxfp8");
  load_sym(dk.rev_ln_b2_dual_q2_mxfp8, "rev_ln_b2_w512_dual_q2_mxfp8");
  load_sym(dk.rev_ln_fwd_sfp16_mxfp8, "rev_ln_fwd_w512_sfp16_and_mxfp8");
  load_sym(dk.rev_ln_b2_dual_q2_sfp16_mxfp8, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8");
  load_sym(dk.reduce_generic, "reduce_partials_generic_add");
  load_sym(dk.rev_check_inv_flag, "rev_check_involution_flag");
  load_sym(dk.rev_zero_if_non_inv, "rev_zero_if_non_inv");
  load_sym(dk.rev_ln_fwd_generic, "rev_ln_fwd_generic_f32_bf16");
  load_sym(dk.rev_ln_fwd_generic_sfp16_mxfp8, "rev_ln_fwd_generic_sfp16_mxfp8");
  load_sym(dk.rev_ln_fwd_generic_f32_mxfp8, "rev_ln_fwd_generic_f32_mxfp8");
  load_sym(dk.rev_ln_b1_pair_generic, "rev_ln_b1_pair_generic_f32");
  load_sym(dk.rev_ln_b2_generic_dual_q2, "rev_ln_b2_generic_dual_q2");
  load_sym(dk.rev_ln_b2_generic_dual_q2_sfp16_mxfp8, "rev_ln_b2_generic_dual_q2_sfp16_mxfp8");
  load_sym(dk.rev_ln_b2_generic_dual_q2_mxfp8, "rev_ln_b2_generic_dual_q2_mxfp8");
  load_sym(dk.rev_ln_bwd_accum_pair_generic_q2, "rev_ln_bwd_accum_pair_generic_q2");
  load_sym(dk.rev_transpose_sfp16_generic, "rev_transpose_sfp16_generic");
  load_sym(dk.ln_fwd_generic, "ln_fwd_generic_f32_and_bf16");
  load_sym(dk.ln_b1_generic, "ln_b1_generic_f32");
  load_sym(dk.ln_b2_generic_dual, "ln_b2_generic_f32_dual");
  load_sym(dk.ln_bwd_accum_affine_generic, "ln_bwd_accum_affine_generic_f32");
  load_sym(dk.rev_add_bias_residual_generic, "rev_add_bias_residual_generic_inplace");
  load_sym(dk.rev_silu_b1_generic, "rev_silu_b1_generic_save_dp_dy_bf16");
  load_sym(dk.rev_silu_b2_generic, "rev_silu_b2_generic_dual");
  load_sym(dk.rev_silu_bwd_accum_generic_db1, "rev_silu_bwd_accum_generic_db1");
  load_sym(dk.rev_cast_colsum_generic, "rev_cast_colsum_generic");
  dk.mod = mod;
  dk.loaded.store(true, std::memory_order_release);
  return dk;
}

inline bool rev_tensors_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (a.device() != b.device()) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
  const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.nbytes());
  const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.nbytes());
  return (a0 < b1) && (b0 < a1);
}

at::Tensor launch_check_inv_and_cond_zero(
    const RevLnKernels& dk,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    const at::Tensor& d_edges,
    int64_t rows,
    int64_t D,
    CUstream stream) {
  auto flag = at::zeros({1}, d_edges.options().dtype(at::kInt));
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pflag = flag.data_ptr();
  int rows_i = static_cast<int>(rows);
  unsigned gx_chk = static_cast<unsigned>((rows + 255) / 256);
  void* args_chk[] = {&prv, &pv, &rows_i, &pflag};
  CU_CHECK(cuLaunchKernel(dk.rev_check_inv_flag, gx_chk, 1, 1, 256, 1, 1, 0, stream, args_chk, nullptr));
  void* pde = d_edges.data_ptr();
  int64_t n4 = rows * (D / 4);
  unsigned gx_z = static_cast<unsigned>(std::min<int64_t>(440, (n4 + 255) / 256));
  if (gx_z == 0) gx_z = 1;
  void* args_z[] = {&pde, &n4, &pflag};
  CU_CHECK(cuLaunchKernel(dk.rev_zero_if_non_inv, gx_z, 1, 1, 256, 1, 1, 0, stream, args_z, nullptr));
  return flag;
}

at::Tensor reduce_w512_impl(
    const RevLnKernels& dk,
    const at::Tensor& partials,
    const c10::optional<at::Tensor>& prior_opt,
    CUstream stream) {
  auto out = at::empty({512}, partials.options());
  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  if (has_prior) {
    TORCH_CHECK(prior_opt->is_cuda() && prior_opt->scalar_type() == at::kFloat
                && prior_opt->dim() == 1 && prior_opt->size(0) == 512 && prior_opt->is_contiguous());
  }
  void* pp = partials.data_ptr();
  void* pr = has_prior ? prior_opt->data_ptr() : pp;
  void* po = out.data_ptr();
  int nparts = static_cast<int>(partials.size(0));
  int hp = has_prior ? 1 : 0;
  void* args[] = {&pp, &pr, &po, &nparts, &hp};
  CU_CHECK(cuLaunchKernel(dk.reduce_w512, 4, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> ln_fwd_w512_f32_and_bf16_op(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& beta,
    double eps) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 512 && x.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.dim() == 1 && gamma.size(0) == 512 && gamma.is_contiguous());
  TORCH_CHECK(beta.is_cuda() && beta.scalar_type() == at::kFloat && beta.dim() == 1 && beta.size(0) == 512 && beta.is_contiguous());
  const int64_t rows = x.size(0);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto y_f32 = at::empty({rows, 512}, x.options());
  auto y_bf16 = at::empty({rows, 512}, x.options().dtype(at::kBFloat16));
  auto mean = at::empty({rows}, x.options());
  auto rstd = at::empty({rows}, x.options());
  if (rows == 0) return {y_f32, y_bf16, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pb = beta.data_ptr();
  void* pyf = y_f32.data_ptr();
  void* pyb = y_bf16.data_ptr();
  void* pm = mean.data_ptr();
  void* pr = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pg, &pb, &pyf, &pyb, &pm, &pr, &eps_f, &rows_i};
  CU_CHECK(cuLaunchKernel(
      dk.ln_fwd, static_cast<unsigned>((rows + 3) / 4), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {y_f32, y_bf16, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor> silu_fwd_f32_and_h_bf16_op(const at::Tensor& p_f32) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.is_contiguous() && (p_f32.numel() % 4 == 0));
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto h_f32 = at::empty_like(p_f32);
  auto h_bf16 = at::empty(p_f32.sizes(), p_f32.options().dtype(at::kBFloat16));
  const int total_vec4 = static_cast<int>(p_f32.numel() / 4);
  if (total_vec4 == 0) return {h_f32, h_bf16};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pp = p_f32.data_ptr();
  void* phf = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  int nv = total_vec4;
  void* args[] = {&pp, &phf, &phb, &nv};
  CU_CHECK(cuLaunchKernel(
      dk.silu_fwd_h, static_cast<unsigned>((total_vec4 + 255) / 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {h_f32, h_bf16};
}

at::Tensor ln_b1_w512_f32_op(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& gamma,
    const at::Tensor& mean,
    const at::Tensor& rstd) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 512 && x.is_contiguous());
  TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.sizes() == x.sizes() && dy.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.dim() == 1 && gamma.size(0) == 512 && gamma.is_contiguous());
  TORCH_CHECK(mean.is_cuda() && mean.scalar_type() == at::kFloat && mean.numel() == x.size(0) && mean.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.scalar_type() == at::kFloat && rstd.numel() == x.size(0) && rstd.is_contiguous());
  const int64_t rows = x.size(0);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dx = at::empty_like(x);
  if (rows == 0) return dx;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr();
  void* pdy = dy.data_ptr();
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdx = dx.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pdy, &pg, &pm, &pr, &pdx, &rows_i};
  CU_CHECK(cuLaunchKernel(
      dk.ln_b1, static_cast<unsigned>((rows + 3) / 4), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return dx;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> ln_b2_w512_f32_dual_op(
    const at::Tensor& x,
    const at::Tensor& grad_y,
    const at::Tensor& gamma,
    const at::Tensor& u_in,
    const at::Tensor& mean,
    const at::Tensor& rstd) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 512 && x.is_contiguous());
  TORCH_CHECK(grad_y.is_cuda() && grad_y.scalar_type() == at::kFloat && grad_y.sizes() == x.sizes() && grad_y.is_contiguous());
  TORCH_CHECK(u_in.is_cuda() && u_in.scalar_type() == at::kFloat && u_in.sizes() == x.sizes() && u_in.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.dim() == 1 && gamma.size(0) == 512 && gamma.is_contiguous());
  TORCH_CHECK(mean.is_cuda() && mean.scalar_type() == at::kFloat && mean.numel() == x.size(0) && mean.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.scalar_type() == at::kFloat && rstd.numel() == x.size(0) && rstd.is_contiguous());
  const int64_t rows = x.size(0);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto d_packed_b1 = at::empty_like(x);
  auto u_y_f32 = at::empty_like(x);
  auto u_y_bf16 = at::empty({rows, 512}, x.options().dtype(at::kBFloat16));
  if (rows == 0) return {d_packed_b1, u_y_f32, u_y_bf16, at::zeros({512}, x.options())};

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  auto dg_parts = at::empty({parts, 512}, x.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr();
  void* pgy = grad_y.data_ptr();
  void* pg = gamma.data_ptr();
  void* pu = u_in.data_ptr();
  void* pm = mean.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdp = d_packed_b1.data_ptr();
  void* puyf = u_y_f32.data_ptr();
  void* puyb = u_y_bf16.data_ptr();
  void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pgy, &pg, &pu, &pm, &pr, &pdp, &puyf, &puyb, &pdgp, &rows_i};
  CU_CHECK(cuLaunchKernel(
      dk.ln_b2_dual, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_w512_impl(dk, dg_parts, c10::nullopt, stream);
  return {d_packed_b1, u_y_f32, u_y_bf16, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> ln_bwd_accum_affine_w512_f32_op(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& gamma,
    const at::Tensor& mean,
    const at::Tensor& rstd,
    const c10::optional<at::Tensor>& prior_dx_b1,
    const c10::optional<at::Tensor>& prior_dgamma_b1) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 512 && x.is_contiguous());
  TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.sizes() == x.sizes() && dy.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.dim() == 1 && gamma.size(0) == 512 && gamma.is_contiguous());
  TORCH_CHECK(mean.is_cuda() && mean.scalar_type() == at::kFloat && mean.numel() == x.size(0) && mean.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.scalar_type() == at::kFloat && rstd.numel() == x.size(0) && rstd.is_contiguous());
  const bool has_prior = prior_dx_b1.has_value() && prior_dx_b1->defined();
  if (has_prior) {
    TORCH_CHECK(prior_dx_b1->is_cuda() && prior_dx_b1->scalar_type() == at::kFloat
                && prior_dx_b1->sizes() == x.sizes() && prior_dx_b1->is_contiguous());
  }
  const int64_t rows = x.size(0);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dx_total = at::empty_like(x);
  if (rows == 0) {
    auto dg = (prior_dgamma_b1.has_value() && prior_dgamma_b1->defined())
        ? prior_dgamma_b1->clone() : at::zeros({512}, x.options());
    return {dx_total, dg, at::zeros({512}, x.options())};
  }

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  auto dg_parts = at::empty({parts, 512}, x.options());
  auto db_parts = at::empty({parts, 512}, x.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr();
  void* pdy = dy.data_ptr();
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* pr = rstd.data_ptr();
  void* ppr = has_prior ? prior_dx_b1->data_ptr() : px;
  void* pdx = dx_total.data_ptr();
  void* pdgp = dg_parts.data_ptr();
  void* pdbp = db_parts.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hp_i = has_prior ? 1 : 0;
  void* args[] = {&px, &pdy, &pg, &pm, &pr, &ppr, &pdx, &pdgp, &pdbp, &rows_i, &hp_i};
  CU_CHECK(cuLaunchKernel(
      dk.ln_bwd_accum_affine, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));

  auto d_gamma = reduce_w512_impl(dk, dg_parts, prior_dgamma_b1, stream);
  auto d_beta = reduce_w512_impl(dk, db_parts, c10::nullopt, stream);
  return {dx_total, d_gamma, d_beta};
}


inline at::Tensor check_rev_f32_2d(const at::Tensor& t, int64_t rows, int64_t cols, c10::Device dev, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kFloat &&
              t.dim() == 2 && t.size(0) == rows && t.size(1) == cols && t.is_contiguous(),
              name, ": expected contiguous CUDA float32 [", rows, ", ", cols, "] on device ", dev);
  return ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0) ? t : t.clone();
}

inline at::Tensor check_rev_f32_1d(const at::Tensor& t, int64_t n, c10::Device dev, bool align16, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kFloat &&
              t.dim() == 1 && t.size(0) == n && t.is_contiguous(),
              name, ": expected contiguous CUDA float32 [", n, "] on device ", dev);
  if (align16 && ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) != 0)) {
    return t.clone();
  }
  return t;
}

inline void check_rev_index_tensors(
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    int64_t rows, c10::Device dev, const char* op_name) {
  TORCH_CHECK(cutoff.is_cuda() && cutoff.device() == dev && cutoff.scalar_type() == at::kFloat &&
              cutoff.dim() == 1 && cutoff.size(0) == rows && cutoff.is_contiguous(),
              op_name, ": cutoff must be contiguous CUDA float32 [", rows, "] on same device");
  TORCH_CHECK(reverse.is_cuda() && reverse.device() == dev && reverse.scalar_type() == at::kLong &&
              reverse.dim() == 1 && reverse.size(0) == rows && reverse.is_contiguous(),
              op_name, ": reverse must be contiguous CUDA int64 [", rows, "] on same device");
  TORCH_CHECK(valid.is_cuda() && valid.device() == dev && valid.scalar_type() == at::kBool &&
              valid.dim() == 1 && valid.size(0) == rows && valid.is_contiguous(),
              op_name, ": valid must be contiguous CUDA bool [", rows, "] on same device");
}

inline at::Tensor check_rev_f16_2d(const at::Tensor& t, int64_t rows, int64_t cols, c10::Device dev, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kHalf &&
              t.dim() == 2 && t.size(0) == rows && t.size(1) == cols && t.is_contiguous(),
              name, ": expected contiguous CUDA float16 [", rows, ", ", cols, "] on device ", dev);
  return ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0) ? t : t.clone();
}

inline void check_rev_u8_2d(const at::Tensor& t, int64_t rows, int64_t cols, c10::Device dev, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kByte &&
              t.dim() == 2 && t.size(0) == rows && t.size(1) == cols && t.is_contiguous(),
              name, ": expected contiguous CUDA uint8 [", rows, ", ", cols, "] on device ", dev);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_fwd_w512_op(
    const at::Tensor& edges_in, const at::Tensor& baseline_in,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& gamma_in, const at::Tensor& beta_in, double eps) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_fwd_w512: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_fwd_w512.edges");
  auto baseline = check_rev_f32_2d(baseline_in, rows, 256, dev_obj, "rev_ln_fwd_w512.baseline");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_fwd_w512");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_fwd_w512.gamma");
  auto beta = check_rev_f32_1d(beta_in, 512, dev_obj, true, "rev_ln_fwd_w512.beta");
  auto res = at::empty({rows, 256}, edges.options());
  auto y_f32 = at::empty({rows, 512}, edges.options());
  auto y_bf16 = at::empty({rows, 512}, edges.options().dtype(at::kBFloat16));
  auto mean = at::empty({rows}, edges.options());
  auto rstd = at::empty({rows}, edges.options());
  if (rows == 0) return {res, y_f32, y_bf16, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr();
  void* pb = baseline.data_ptr();
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pg = gamma.data_ptr();
  void* pbt = beta.data_ptr();
  void* pr = res.data_ptr();
  void* py = y_f32.data_ptr();
  void* pyb = y_bf16.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pe, &pb, &pc, &prv, &pv, &pg, &pbt, &pr, &py, &pyb, &pm, &prs, &eps_f, &rows_i};
  unsigned gx = static_cast<unsigned>((rows + 3) / 4);
  CU_CHECK(cuLaunchKernel(dk.rev_ln_fwd, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {res, y_f32, y_bf16, mean, rstd};
}

at::Tensor rev_ln_b1_w512_edges_op(
    const at::Tensor& edges_in, const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& dy_norm_in, const c10::optional<at::Tensor>& dy_res_opt,
    const at::Tensor& gamma_in, const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_b1_w512_edges: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_b1_w512_edges.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b1_w512_edges");
  auto dy_norm = check_rev_f32_2d(dy_norm_in, rows, 512, dev_obj, "rev_ln_b1_w512_edges.dy_norm");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_b1_w512_edges.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b1_w512_edges.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b1_w512_edges.rstd");
  const bool has_res = dy_res_opt.has_value() && dy_res_opt->defined();
  at::Tensor dy_res_al;
  if (has_res) {
    dy_res_al = check_rev_f32_2d(*dy_res_opt, rows, 256, dev_obj, "rev_ln_b1_w512_edges.dy_res");
  }
  auto d_edges = at::empty({rows, 256}, edges.options());
  if (rows == 0) return d_edges;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr();
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pdy = dy_norm.data_ptr();
  void* pdr = has_res ? dy_res_al.data_ptr() : nullptr;
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  void* pde = d_edges.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hr_i = has_res ? 1 : 0;
  void* args1[] = {&pe, &pc, &prv, &pv, &pdy, &pdr, &pg, &pm, &prs, &pde, &rows_i, &hr_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b1_pair, static_cast<unsigned>(rows), 1, 1, 64, 1, 1, 0, stream, args1, nullptr));
  return d_edges;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_b2_w512_dual_q2_op(
    const at::Tensor& edges_in,
    const c10::optional<at::Tensor>& u_edges_opt,
    const c10::optional<at::Tensor>& u_base_opt,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& grad_y_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_b2_w512_dual_q2: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b2_w512_dual_q2");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, 512, dev_obj, "rev_ln_b2_w512_dual_q2.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_b2_w512_dual_q2.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b2_w512_dual_q2.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b2_w512_dual_q2.rstd");
  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  const bool has_ub = u_base_opt.has_value() && u_base_opt->defined();
  at::Tensor u_edges_al, u_base_al;
  if (has_ue) u_edges_al = check_rev_f32_2d(*u_edges_opt, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2.u_edges");
  if (has_ub) u_base_al = check_rev_f32_2d(*u_base_opt, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2.u_base");

  auto u_res = at::empty({rows, 256}, edges.options());
  auto dp_f16 = at::empty({rows, 512}, edges.options().dtype(at::kHalf));
  auto dp_scale = at::empty({rows, 16}, edges.options().dtype(at::kByte));
  auto uy_f32 = at::empty({rows, 512}, edges.options());
  auto uy_bf16 = at::empty({rows, 512}, edges.options().dtype(at::kBFloat16));
  if (rows == 0) return {u_res, dp_f16, dp_scale, uy_f32, uy_bf16, at::zeros({512}, edges.options())};
  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  auto dg_parts = at::empty({parts, 512}, edges.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr();
  void* pue = has_ue ? u_edges_al.data_ptr() : nullptr;
  void* pub = has_ub ? u_base_al.data_ptr() : nullptr;
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pgy = grad_y.data_ptr();
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  void* pur = u_res.data_ptr();
  void* pdp = dp_f16.data_ptr();
  void* pdps = dp_scale.data_ptr();
  void* puy = uy_f32.data_ptr();
  void* puyb = uy_bf16.data_ptr();
  void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hue = has_ue ? 1 : 0;
  int hub = has_ub ? 1 : 0;
  void* args[] = {&pe, &pue, &pub, &pc, &prv, &pv, &pgy, &pg, &pm, &prs, &pur, &pdp, &pdps, &puy, &puyb, &pdgp, &rows_i, &hue, &hub};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b2_dual_q2, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_w512_impl(dk, dg_parts, c10::nullopt, stream);
  return {u_res, dp_f16, dp_scale, uy_f32, uy_bf16, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rev_ln_bwd_accum_edges_q2_op(
    const at::Tensor& edges_in, const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& dy_in, const c10::optional<at::Tensor>& dy_res_opt,
    const at::Tensor& gamma_in, const at::Tensor& mean_in, const at::Tensor& rstd_in,
    const c10::optional<at::Tensor>& prior_f16_opt,
    const c10::optional<at::Tensor>& prior_scale_opt,
    const c10::optional<at::Tensor>& prior_dgamma_b1) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_bwd_accum_edges_q2: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_bwd_accum_edges_q2.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_bwd_accum_edges_q2");
  auto dy = check_rev_f32_2d(dy_in, rows, 512, dev_obj, "rev_ln_bwd_accum_edges_q2.dy");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_bwd_accum_edges_q2.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_bwd_accum_edges_q2.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_bwd_accum_edges_q2.rstd");
  const bool has_res = dy_res_opt.has_value() && dy_res_opt->defined();
  at::Tensor dy_res_al;
  if (has_res) dy_res_al = check_rev_f32_2d(*dy_res_opt, rows, 256, dev_obj, "rev_ln_bwd_accum_edges_q2.dy_res");

  const bool has_prior = prior_f16_opt.has_value() && prior_f16_opt->defined();
  const bool has_prior_scale = prior_scale_opt.has_value() && prior_scale_opt->defined();
  TORCH_CHECK(has_prior == has_prior_scale,
              "rev_ln_bwd_accum_edges_q2: prior_f16 and prior_scale must both be provided or both None");
  at::Tensor prior_f16_al;
  if (has_prior) {
    prior_f16_al = check_rev_f16_2d(*prior_f16_opt, rows, 512, dev_obj, "rev_ln_bwd_accum_edges_q2.prior_f16");
    check_rev_u8_2d(*prior_scale_opt, rows, 16, dev_obj, "rev_ln_bwd_accum_edges_q2.prior_scale");
  }
  c10::optional<at::Tensor> prior_dg_al = c10::nullopt;
  if (prior_dgamma_b1.has_value() && prior_dgamma_b1->defined()) {
    prior_dg_al = check_rev_f32_1d(*prior_dgamma_b1, 512, dev_obj, true, "rev_ln_bwd_accum_edges_q2.prior_dgamma_b1");
  }
  auto d_edges = at::empty({rows, 256}, edges.options());
  if (rows == 0) {
    auto dg = prior_dg_al.has_value() ? prior_dg_al->clone() : at::zeros({512}, edges.options());
    return {d_edges, dg, at::zeros({512}, edges.options())};
  }
  int parts = std::max(1, std::min(1759, static_cast<int>(rows)));
  if (parts > 1 && (parts & 1) == 0) --parts;
  auto dg_parts = at::empty({parts, 512}, edges.options());
  auto db_parts = at::empty({parts, 512}, edges.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr();
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pdy = dy.data_ptr();
  void* pdr = has_res ? dy_res_al.data_ptr() : nullptr;
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  void* ppf = has_prior ? prior_f16_al.data_ptr() : nullptr;
  void* pps = has_prior ? prior_scale_opt->data_ptr() : nullptr;
  void* pde = d_edges.data_ptr();
  void* pdgp = dg_parts.data_ptr();
  void* pdbp = db_parts.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hp_i = has_prior ? 1 : 0;
  int hr_i = has_res ? 1 : 0;
  void* args1[] = {&pe, &pc, &prv, &pv, &pdy, &pdr, &pg, &pm, &prs, &ppf, &pps, &pde, &pdgp, &pdbp, &rows_i, &hp_i, &hr_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_bwd_accum_pair_q2, static_cast<unsigned>(parts), 1, 1, 64, 1, 1, 0, stream, args1, nullptr));

  auto d_gamma = reduce_w512_impl(dk, dg_parts, prior_dg_al, stream);
  auto d_beta = reduce_w512_impl(dk, db_parts, c10::nullopt, stream);
  return {d_edges, d_gamma, d_beta};
}

at::Tensor rev_transpose_sfp16_w256_op(
    const at::Tensor& packed_f16_in, const at::Tensor& packed_scale,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid) {
  TORCH_CHECK(packed_f16_in.is_cuda() && packed_f16_in.scalar_type() == at::kHalf &&
              packed_f16_in.dim() == 2 && packed_f16_in.size(1) == 512 && packed_f16_in.is_contiguous(),
              "rev_transpose_sfp16_w256: packed_f16 must be contiguous CUDA float16 [E, 512]");
  const int64_t rows = packed_f16_in.size(0);
  const auto dev_obj = packed_f16_in.device();
  const int dev = packed_f16_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto packed_f16 = check_rev_f16_2d(packed_f16_in, rows, 512, dev_obj, "rev_transpose_sfp16_w256.packed_f16");
  check_rev_u8_2d(packed_scale, rows, 16, dev_obj, "rev_transpose_sfp16_w256.packed_scale");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_transpose_sfp16_w256");
  auto d_edges = at::empty({rows, 256}, cutoff.options().dtype(at::kFloat));
  if (rows == 0) return d_edges;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* ppf = packed_f16.data_ptr();
  void* pps = packed_scale.data_ptr();
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pde = d_edges.data_ptr();
  int rows_i = static_cast<int>(rows);
  unsigned gx = static_cast<unsigned>((rows + 3) / 4);
  void* args[] = {&ppf, &pps, &pc, &prv, &pv, &pde, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.rev_transpose_sfp16, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return d_edges;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_fwd_w512_mxfp8_op(
    const at::Tensor& edges_in, const at::Tensor& baseline_in,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& gamma_in, const at::Tensor& beta_in, double eps) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_fwd_w512_mxfp8: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_fwd_w512_mxfp8.edges");
  auto baseline = check_rev_f32_2d(baseline_in, rows, 256, dev_obj, "rev_ln_fwd_w512_mxfp8.baseline");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_fwd_w512_mxfp8");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_fwd_w512_mxfp8.gamma");
  auto beta = check_rev_f32_1d(beta_in, 512, dev_obj, true, "rev_ln_fwd_w512_mxfp8.beta");
  const int64_t Mp = (rows + 63) & ~63LL;
  auto res = at::empty({rows, 256}, edges.options());
  auto y_f32 = at::empty({rows, 512}, edges.options());
  auto y_fp8 = at::empty({Mp / 64, 512, 64}, edges.options().dtype(at::kByte));
  auto y_sf  = at::empty({Mp / 32, 512}, edges.options().dtype(at::kByte));
  auto mean = at::empty({rows}, edges.options());
  auto rstd = at::empty({rows}, edges.options());
  if (rows == 0) return {res, y_f32, y_fp8, y_sf, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr();
  void* pb = baseline.data_ptr();
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pg = gamma.data_ptr();
  void* pbt = beta.data_ptr();
  void* pr = res.data_ptr();
  void* py = y_f32.data_ptr();
  void* pyf = y_fp8.data_ptr();
  void* pys = y_sf.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pe, &pb, &pc, &prv, &pv, &pg, &pbt, &pr, &py, &pyf, &pys, &pm, &prs, &eps_f, &rows_i};
  unsigned gx = static_cast<unsigned>(Mp / 64);
  CU_CHECK(cuLaunchKernel(dk.rev_ln_fwd_mxfp8, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {res, y_f32, y_fp8, y_sf, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_b2_w512_dual_q2_mxfp8_op(
    const at::Tensor& edges_in,
    const c10::optional<at::Tensor>& u_edges_opt,
    const c10::optional<at::Tensor>& u_base_opt,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& grad_y_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_b2_w512_dual_q2_mxfp8: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2_mxfp8.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b2_w512_dual_q2_mxfp8");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, 512, dev_obj, "rev_ln_b2_w512_dual_q2_mxfp8.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_b2_w512_dual_q2_mxfp8.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b2_w512_dual_q2_mxfp8.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b2_w512_dual_q2_mxfp8.rstd");

  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  const bool has_ub = u_base_opt.has_value() && u_base_opt->defined();
  at::Tensor ue_al, ub_al;
  if (has_ue) ue_al = check_rev_f32_2d(*u_edges_opt, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2_mxfp8.u_edges");
  if (has_ub) ub_al = check_rev_f32_2d(*u_base_opt, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2_mxfp8.u_base");

  const int64_t Mp = (rows + 63) & ~63LL;
  const int64_t k_tiles = Mp / 64;
  auto u_res = at::empty({rows, 256}, edges.options());
  auto d_packed_f16 = at::empty({rows, 512}, edges.options().dtype(at::kHalf));
  auto d_packed_scale = at::empty({rows, 16}, edges.options().dtype(at::kByte));
  auto u_y_f32 = at::empty({rows, 512}, edges.options());
  auto u_y_fp8 = at::empty({k_tiles, 512, 64}, edges.options().dtype(at::kByte));
  auto u_y_sf  = at::empty({k_tiles * 2, 512}, edges.options().dtype(at::kByte));
  if (rows == 0) {
    return {u_res, d_packed_f16, d_packed_scale, u_y_f32, u_y_fp8, u_y_sf, at::zeros({512}, edges.options())};
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int64_t parts = std::min<int64_t>(k_tiles, 220);
  auto dg_parts = at::empty({parts, 512}, edges.options());

  void* pe = edges.data_ptr();
  void* pue = has_ue ? ue_al.data_ptr() : nullptr;
  void* pub = has_ub ? ub_al.data_ptr() : nullptr;
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pgy = grad_y.data_ptr();
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  void* pur = u_res.data_ptr();
  void* pdpf = d_packed_f16.data_ptr();
  void* pdps = d_packed_scale.data_ptr();
  void* puy = u_y_f32.data_ptr();
  void* puyf = u_y_fp8.data_ptr();
  void* puys = u_y_sf.data_ptr();
  void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows);
  int kt_i = static_cast<int>(k_tiles);
  int hue_i = has_ue ? 1 : 0;
  int hub_i = has_ub ? 1 : 0;
  void* args[] = {&pe, &pue, &pub, &pc, &prv, &pv, &pgy, &pg, &pm, &prs, &pur, &pdpf, &pdps, &puy, &puyf, &puys, &pdgp, &rows_i, &kt_i, &hue_i, &hub_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b2_dual_q2_mxfp8, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_w512_impl(dk, dg_parts, c10::nullopt, stream);
  return {u_res, d_packed_f16, d_packed_scale, u_y_f32, u_y_fp8, u_y_sf, d_gamma};
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_fwd_w512_sfp16_mxfp8_op(
    const at::Tensor& edges_in, const at::Tensor& baseline_in,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& gamma_in, const at::Tensor& beta_in, double eps) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_fwd_w512_sfp16_mxfp8: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_fwd_w512_sfp16_mxfp8.edges");
  auto baseline = check_rev_f32_2d(baseline_in, rows, 256, dev_obj, "rev_ln_fwd_w512_sfp16_mxfp8.baseline");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_fwd_w512_sfp16_mxfp8");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_fwd_w512_sfp16_mxfp8.gamma");
  auto beta = check_rev_f32_1d(beta_in, 512, dev_obj, true, "rev_ln_fwd_w512_sfp16_mxfp8.beta");

  const int64_t k_tiles = (rows + 63) / 64;
  auto residual = at::empty({rows, 256}, edges.options());
  auto y_f16 = at::empty({rows, 512}, edges.options().dtype(at::kHalf));
  auto y_scale = at::empty({rows, 16}, edges.options().dtype(at::kByte));
  auto y_fp8 = at::empty({k_tiles, 512, 64}, edges.options().dtype(at::kByte));
  auto y_sf = at::empty({k_tiles * 2, 512}, edges.options().dtype(at::kByte));
  auto mean = at::empty({rows}, edges.options());
  auto rstd = at::empty({rows}, edges.options());
  if (rows == 0) return {residual, y_f16, y_scale, y_fp8, y_sf, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr();
  void* pb = baseline.data_ptr();
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pg = gamma.data_ptr();
  void* pbt = beta.data_ptr();
  void* pres = residual.data_ptr();
  void* pyf16 = y_f16.data_ptr();
  void* pysc = y_scale.data_ptr();
  void* pyfp8 = y_fp8.data_ptr();
  void* pysf = y_sf.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pe, &pb, &pc, &prv, &pv, &pg, &pbt, &pres, &pyf16, &pysc, &pyfp8, &pysf, &pm, &prs, &eps_f, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_fwd_sfp16_mxfp8, static_cast<unsigned>(k_tiles), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {residual, y_f16, y_scale, y_fp8, y_sf, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_b2_w512_dual_q2_sfp16_mxfp8_op(
    const at::Tensor& edges_in,
    const c10::optional<at::Tensor>& u_edges_opt,
    const c10::optional<at::Tensor>& u_base_opt,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& grad_y_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.size(1) == 256 && edges_in.is_contiguous(),
              "rev_ln_b2_w512_dual_q2_sfp16_mxfp8: edges must be contiguous CUDA float32 [E, 256]");
  const int64_t rows = edges_in.size(0);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, 512, dev_obj, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, 512, dev_obj, true, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.rstd");
  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  const bool has_ub = u_base_opt.has_value() && u_base_opt->defined();
  at::Tensor ue_al, ub_al;
  if (has_ue) ue_al = check_rev_f32_2d(*u_edges_opt, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.u_edges");
  if (has_ub) ub_al = check_rev_f32_2d(*u_base_opt, rows, 256, dev_obj, "rev_ln_b2_w512_dual_q2_sfp16_mxfp8.u_base");

  const int64_t k_tiles = (rows + 63) / 64;
  auto u_res = at::empty({rows, 256}, edges.options());
  auto d_packed_f16 = at::empty({rows, 512}, edges.options().dtype(at::kHalf));
  auto d_packed_scale = at::empty({rows, 16}, edges.options().dtype(at::kByte));
  auto u_y_f16 = at::empty({rows, 512}, edges.options().dtype(at::kHalf));
  auto u_y_scale = at::empty({rows, 16}, edges.options().dtype(at::kByte));
  auto u_y_fp8 = at::empty({k_tiles, 512, 64}, edges.options().dtype(at::kByte));
  auto u_y_sf = at::empty({k_tiles * 2, 512}, edges.options().dtype(at::kByte));
  if (rows == 0) {
    return {u_res, d_packed_f16, d_packed_scale, u_y_f16, u_y_scale, u_y_fp8, u_y_sf, at::zeros({512}, edges.options())};
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int64_t parts = std::min<int64_t>(k_tiles, 220);
  auto dg_parts = at::empty({parts, 512}, edges.options());

  void* pe = edges.data_ptr();
  void* pue = has_ue ? ue_al.data_ptr() : nullptr;
  void* pub = has_ub ? ub_al.data_ptr() : nullptr;
  void* pc = cutoff.data_ptr();
  void* prv = reverse.data_ptr();
  void* pv = valid.data_ptr();
  void* pgy = grad_y.data_ptr();
  void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr();
  void* prs = rstd.data_ptr();
  void* pur = u_res.data_ptr();
  void* pdpf = d_packed_f16.data_ptr();
  void* pdps = d_packed_scale.data_ptr();
  void* puyf16 = u_y_f16.data_ptr();
  void* puysc = u_y_scale.data_ptr();
  void* puyf = u_y_fp8.data_ptr();
  void* puys = u_y_sf.data_ptr();
  void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows);
  int kt_i = static_cast<int>(k_tiles);
  int hue_i = has_ue ? 1 : 0;
  int hub_i = has_ub ? 1 : 0;
  void* args[] = {&pe, &pue, &pub, &pc, &prv, &pv, &pgy, &pg, &pm, &prs, &pur, &pdpf, &pdps, &puyf16, &puysc, &puyf, &puys, &pdgp, &rows_i, &kt_i, &hue_i, &hub_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b2_dual_q2_sfp16_mxfp8, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_w512_impl(dk, dg_parts, c10::nullopt, stream);
  return {u_res, d_packed_f16, d_packed_scale, u_y_f16, u_y_scale, u_y_fp8, u_y_sf, d_gamma};
}

// =============================================================================
//  Arbitrary-Width Reverse-Edge Fusion & LayerNorm Ops
// =============================================================================
at::Tensor reduce_generic_impl(
    const RevLnKernels& dk,
    const at::Tensor& partials,
    const c10::optional<at::Tensor>& prior_opt,
    int64_t width,
    CUstream stream) {
  if (width == 512) return reduce_w512_impl(dk, partials, prior_opt, stream);
  TORCH_CHECK(width > 0 && (width % 4 == 0));
  auto out = at::empty({width}, partials.options());
  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  if (has_prior) {
    TORCH_CHECK(prior_opt->is_cuda() && prior_opt->scalar_type() == at::kFloat &&
                prior_opt->dim() == 1 && prior_opt->size(0) == width && prior_opt->is_contiguous());
  }
  void* pp = partials.data_ptr();
  void* pr = has_prior ? prior_opt->data_ptr() : pp;
  void* po = out.data_ptr();
  int nparts = static_cast<int>(partials.size(0));
  int w4 = static_cast<int>(width / 4);
  int hp = has_prior ? 1 : 0;
  unsigned gx = static_cast<unsigned>((w4 + 31) / 32);
  void* args[] = {&pp, &pr, &po, &nparts, &w4, &hp};
  CU_CHECK(cuLaunchKernel(dk.reduce_generic, gx, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_fwd_generic_op(
    const at::Tensor& edges_in, const at::Tensor& baseline_in,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& gamma_in, const at::Tensor& beta_in, double eps) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 64 && (D % 16 == 0) && rows <= kMaxI32 - 64 && W <= kMaxI32,
              "rev_ln_fwd_generic: D must be >= 64, multiple of 16, and int32-safe, got D=", D);
  if (D == 256) return rev_ln_fwd_w512_op(edges_in, baseline_in, cutoff, reverse, valid, gamma_in, beta_in, eps);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_fwd_generic.edges");
  auto baseline = check_rev_f32_2d(baseline_in, rows, D, dev_obj, "rev_ln_fwd_generic.baseline");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_fwd_generic");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_fwd_generic.gamma");
  auto beta = check_rev_f32_1d(beta_in, W, dev_obj, true, "rev_ln_fwd_generic.beta");
  auto res = at::empty({rows, D}, edges.options());
  auto y_f32 = at::empty({rows, W}, edges.options());
  auto y_bf16 = at::empty({rows, W}, edges.options().dtype(at::kBFloat16));
  auto mean = at::empty({rows}, edges.options());
  auto rstd = at::empty({rows}, edges.options());
  if (rows == 0) return {res, y_f32, y_bf16, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr(); void* pb = baseline.data_ptr();
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pg = gamma.data_ptr(); void* pbt = beta.data_ptr();
  void* pr = res.data_ptr(); void* py = y_f32.data_ptr(); void* pyb = y_bf16.data_ptr();
  void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows), d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pb, &pc, &prv, &pv, &pg, &pbt, &pr, &py, &pyb, &pm, &prs, &eps_f, &rows_i, &d4_i};
  unsigned gx = static_cast<unsigned>((rows + 3) / 4);
  CU_CHECK(cuLaunchKernel(dk.rev_ln_fwd_generic, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {res, y_f32, y_bf16, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_fwd_generic_mxfp8_op(
    const at::Tensor& edges_in, const at::Tensor& baseline_in,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& gamma_in, const at::Tensor& beta_in, double eps) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 128 && (W % 256 == 0) && rows <= kMaxI32 - 64 && W <= kMaxI32,
              "rev_ln_fwd_generic_mxfp8: requires W=2*D multiple of 256 and int32-safe, got D=", D);
  if (D == 256) return rev_ln_fwd_w512_mxfp8_op(edges_in, baseline_in, cutoff, reverse, valid, gamma_in, beta_in, eps);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_fwd_generic_mxfp8.edges");
  auto baseline = check_rev_f32_2d(baseline_in, rows, D, dev_obj, "rev_ln_fwd_generic_mxfp8.baseline");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_fwd_generic_mxfp8");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_fwd_generic_mxfp8.gamma");
  auto beta = check_rev_f32_1d(beta_in, W, dev_obj, true, "rev_ln_fwd_generic_mxfp8.beta");
  const int64_t k_tiles = (rows + 63) / 64;
  auto res = at::empty({rows, D}, edges.options());
  auto y_f32 = at::empty({rows, W}, edges.options());
  auto y_fp8 = at::empty({k_tiles, W, 64}, edges.options().dtype(at::kByte));
  auto y_sf  = at::empty({k_tiles * 2, W}, edges.options().dtype(at::kByte));
  auto mean = at::empty({rows}, edges.options());
  auto rstd = at::empty({rows}, edges.options());
  if (rows == 0) return {res, y_f32, y_fp8, y_sf, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr(); void* pb = baseline.data_ptr();
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pg = gamma.data_ptr(); void* pbt = beta.data_ptr();
  void* pr = res.data_ptr(); void* py = y_f32.data_ptr();
  void* pyf = y_fp8.data_ptr(); void* pys = y_sf.data_ptr();
  void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows), d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pb, &pc, &prv, &pv, &pg, &pbt, &pr, &py, &pyf, &pys, &pm, &prs, &eps_f, &rows_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_fwd_generic_f32_mxfp8, static_cast<unsigned>(k_tiles), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {res, y_f32, y_fp8, y_sf, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_fwd_generic_sfp16_mxfp8_op(
    const at::Tensor& edges_in, const at::Tensor& baseline_in,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& gamma_in, const at::Tensor& beta_in, double eps) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 128 && (W % 256 == 0) && rows <= kMaxI32 - 64 && W <= kMaxI32,
              "rev_ln_fwd_generic_sfp16_mxfp8: requires W=2*D multiple of 256 and int32-safe, got D=", D);
  if (D == 256) return rev_ln_fwd_w512_sfp16_mxfp8_op(edges_in, baseline_in, cutoff, reverse, valid, gamma_in, beta_in, eps);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_fwd_generic_sfp16_mxfp8.edges");
  auto baseline = check_rev_f32_2d(baseline_in, rows, D, dev_obj, "rev_ln_fwd_generic_sfp16_mxfp8.baseline");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_fwd_generic_sfp16_mxfp8");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_fwd_generic_sfp16_mxfp8.gamma");
  auto beta = check_rev_f32_1d(beta_in, W, dev_obj, true, "rev_ln_fwd_generic_sfp16_mxfp8.beta");
  const int64_t k_tiles = (rows + 63) / 64;
  auto res = at::empty({rows, D}, edges.options());
  auto y_f16 = at::empty({rows, W}, edges.options().dtype(at::kHalf));
  auto y_sc  = at::empty({rows, W / 32}, edges.options().dtype(at::kByte));
  auto y_fp8 = at::empty({k_tiles, W, 64}, edges.options().dtype(at::kByte));
  auto y_sf  = at::empty({k_tiles * 2, W}, edges.options().dtype(at::kByte));
  auto mean = at::empty({rows}, edges.options());
  auto rstd = at::empty({rows}, edges.options());
  if (rows == 0) return {res, y_f16, y_sc, y_fp8, y_sf, mean, rstd};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr(); void* pb = baseline.data_ptr();
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pg = gamma.data_ptr(); void* pbt = beta.data_ptr();
  void* pr = res.data_ptr(); void* pyf16 = y_f16.data_ptr(); void* pysc = y_sc.data_ptr();
  void* pyf = y_fp8.data_ptr(); void* pys = y_sf.data_ptr();
  void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows), d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pb, &pc, &prv, &pv, &pg, &pbt, &pr, &pyf16, &pysc, &pyf, &pys, &pm, &prs, &eps_f, &rows_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_fwd_generic_sfp16_mxfp8, static_cast<unsigned>(k_tiles), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {res, y_f16, y_sc, y_fp8, y_sf, mean, rstd};
}

at::Tensor rev_ln_b1_generic_edges_op(
    const at::Tensor& edges_in, const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& dy_norm_in, const c10::optional<at::Tensor>& dy_res_opt,
    const at::Tensor& gamma_in, const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 64 && (D % 16 == 0) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_b1_generic.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b1_generic");
  auto dy_norm = check_rev_f32_2d(dy_norm_in, rows, W, dev_obj, "rev_ln_b1_generic.dy_norm");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_b1_generic.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b1_generic.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b1_generic.rstd");
  const bool has_res = dy_res_opt.has_value() && dy_res_opt->defined();
  at::Tensor dy_res_al;
  if (has_res) dy_res_al = check_rev_f32_2d(*dy_res_opt, rows, D, dev_obj, "rev_ln_b1_generic.dy_res");
  auto d_edges = at::empty({rows, D}, edges.options());
  if (rows == 0) return d_edges;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  auto flag = launch_check_inv_and_cond_zero(dk, reverse, valid, d_edges, rows, D, stream);
  void* pe = edges.data_ptr(); void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pdy = dy_norm.data_ptr(); void* pdr = has_res ? dy_res_al.data_ptr() : nullptr;
  void* pg = gamma.data_ptr(); void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  void* pde = d_edges.data_ptr(); void* pflag = flag.data_ptr();
  int rows_i = static_cast<int>(rows), hr_i = has_res ? 1 : 0, d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pc, &prv, &pv, &pdy, &pdr, &pg, &pm, &prs, &pde, &pflag, &rows_i, &hr_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b1_pair_generic, static_cast<unsigned>(rows), 1, 1, 64, 1, 1, 0, stream, args, nullptr));
  return d_edges;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_b2_generic_dual_q2_op(
    const at::Tensor& edges_in,
    const c10::optional<at::Tensor>& u_edges_opt,
    const c10::optional<at::Tensor>& u_base_opt,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& grad_y_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 64 && (D % 16 == 0) && rows <= kMaxI32 - 64 && W <= kMaxI32);
  if (D == 256) return rev_ln_b2_w512_dual_q2_op(edges_in, u_edges_opt, u_base_opt, cutoff, reverse, valid, grad_y_in, gamma_in, mean_in, rstd_in);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_b2_generic.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b2_generic");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, W, dev_obj, "rev_ln_b2_generic.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_b2_generic.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b2_generic.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b2_generic.rstd");
  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  const bool has_ub = u_base_opt.has_value() && u_base_opt->defined();
  at::Tensor ue_al, ub_al;
  if (has_ue) ue_al = check_rev_f32_2d(*u_edges_opt, rows, D, dev_obj, "rev_ln_b2_generic.u_edges");
  if (has_ub) ub_al = check_rev_f32_2d(*u_base_opt, rows, D, dev_obj, "rev_ln_b2_generic.u_base");

  auto u_res = at::empty({rows, D}, edges.options());
  auto dp_f16 = at::empty({rows, W}, edges.options().dtype(at::kHalf));
  auto dp_sc = at::empty({rows, W / 32}, edges.options().dtype(at::kByte));
  auto uy_f32 = at::empty({rows, W}, edges.options());
  auto uy_bf16 = at::empty({rows, W}, edges.options().dtype(at::kBFloat16));
  if (rows == 0) return {u_res, dp_f16, dp_sc, uy_f32, uy_bf16, at::zeros({W}, edges.options())};
  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  auto dg_parts = at::empty({parts, W}, edges.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pe = edges.data_ptr(); void* pue = has_ue ? ue_al.data_ptr() : nullptr; void* pub = has_ub ? ub_al.data_ptr() : nullptr;
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pgy = grad_y.data_ptr(); void* pg = gamma.data_ptr(); void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  void* pur = u_res.data_ptr(); void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* puy = uy_f32.data_ptr(); void* puyb = uy_bf16.data_ptr(); void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows), hue = has_ue ? 1 : 0, hub = has_ub ? 1 : 0, d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pue, &pub, &pc, &prv, &pv, &pgy, &pg, &pm, &prs, &pur, &pdp, &pdps, &puy, &puyb, &pdgp, &rows_i, &hue, &hub, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b2_generic_dual_q2, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_generic_impl(dk, dg_parts, c10::nullopt, W, stream);
  return {u_res, dp_f16, dp_sc, uy_f32, uy_bf16, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_b2_generic_dual_q2_mxfp8_op(
    const at::Tensor& edges_in,
    const c10::optional<at::Tensor>& u_edges_opt,
    const c10::optional<at::Tensor>& u_base_opt,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& grad_y_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 128 && (W % 256 == 0) && rows <= kMaxI32 - 64 && W <= kMaxI32);
  if (D == 256) return rev_ln_b2_w512_dual_q2_mxfp8_op(edges_in, u_edges_opt, u_base_opt, cutoff, reverse, valid, grad_y_in, gamma_in, mean_in, rstd_in);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_b2_generic_mxfp8.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b2_generic_mxfp8");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, W, dev_obj, "rev_ln_b2_generic_mxfp8.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_b2_generic_mxfp8.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b2_generic_mxfp8.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b2_generic_mxfp8.rstd");
  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  const bool has_ub = u_base_opt.has_value() && u_base_opt->defined();
  at::Tensor ue_al, ub_al;
  if (has_ue) ue_al = check_rev_f32_2d(*u_edges_opt, rows, D, dev_obj, "rev_ln_b2_generic_mxfp8.u_edges");
  if (has_ub) ub_al = check_rev_f32_2d(*u_base_opt, rows, D, dev_obj, "rev_ln_b2_generic_mxfp8.u_base");

  const int64_t k_tiles = (rows + 63) / 64;
  auto u_res = at::empty({rows, D}, edges.options());
  auto dp_f16 = at::empty({rows, W}, edges.options().dtype(at::kHalf));
  auto dp_sc = at::empty({rows, W / 32}, edges.options().dtype(at::kByte));
  auto uy_f32 = at::empty({rows, W}, edges.options());
  auto uy_fp8 = at::empty({k_tiles, W, 64}, edges.options().dtype(at::kByte));
  auto uy_sf = at::empty({k_tiles * 2, W}, edges.options().dtype(at::kByte));
  if (rows == 0) return {u_res, dp_f16, dp_sc, uy_f32, uy_fp8, uy_sf, at::zeros({W}, edges.options())};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int64_t parts = std::min<int64_t>(k_tiles, 220);
  auto dg_parts = at::empty({parts, W}, edges.options());
  void* pe = edges.data_ptr(); void* pue = has_ue ? ue_al.data_ptr() : nullptr; void* pub = has_ub ? ub_al.data_ptr() : nullptr;
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pgy = grad_y.data_ptr(); void* pg = gamma.data_ptr(); void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  void* pur = u_res.data_ptr(); void* pdpf = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* puy = uy_f32.data_ptr(); void* puyf = uy_fp8.data_ptr(); void* puys = uy_sf.data_ptr(); void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows), kt_i = static_cast<int>(k_tiles), hue = has_ue ? 1 : 0, hub = has_ub ? 1 : 0, d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pue, &pub, &pc, &prv, &pv, &pgy, &pg, &pm, &prs, &pur, &pdpf, &pdps, &puy, &puyf, &puys, &pdgp, &rows_i, &kt_i, &hue, &hub, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b2_generic_dual_q2_mxfp8, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_generic_impl(dk, dg_parts, c10::nullopt, W, stream);
  return {u_res, dp_f16, dp_sc, uy_f32, uy_fp8, uy_sf, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rev_ln_b2_generic_dual_q2_sfp16_mxfp8_op(
    const at::Tensor& edges_in,
    const c10::optional<at::Tensor>& u_edges_opt,
    const c10::optional<at::Tensor>& u_base_opt,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& grad_y_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 128 && (W % 256 == 0) && rows <= kMaxI32 - 64 && W <= kMaxI32);
  if (D == 256) return rev_ln_b2_w512_dual_q2_sfp16_mxfp8_op(edges_in, u_edges_opt, u_base_opt, cutoff, reverse, valid, grad_y_in, gamma_in, mean_in, rstd_in);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_b2_generic_sfp16_mxfp8.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_b2_generic_sfp16_mxfp8");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, W, dev_obj, "rev_ln_b2_generic_sfp16_mxfp8.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_b2_generic_sfp16_mxfp8.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_b2_generic_sfp16_mxfp8.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_b2_generic_sfp16_mxfp8.rstd");
  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  const bool has_ub = u_base_opt.has_value() && u_base_opt->defined();
  at::Tensor ue_al, ub_al;
  if (has_ue) ue_al = check_rev_f32_2d(*u_edges_opt, rows, D, dev_obj, "rev_ln_b2_generic_sfp16_mxfp8.u_edges");
  if (has_ub) ub_al = check_rev_f32_2d(*u_base_opt, rows, D, dev_obj, "rev_ln_b2_generic_sfp16_mxfp8.u_base");

  const int64_t k_tiles = (rows + 63) / 64;
  auto u_res = at::empty({rows, D}, edges.options());
  auto dp_f16 = at::empty({rows, W}, edges.options().dtype(at::kHalf));
  auto dp_sc = at::empty({rows, W / 32}, edges.options().dtype(at::kByte));
  auto uy_f16 = at::empty({rows, W}, edges.options().dtype(at::kHalf));
  auto uy_sc = at::empty({rows, W / 32}, edges.options().dtype(at::kByte));
  auto uy_fp8 = at::empty({k_tiles, W, 64}, edges.options().dtype(at::kByte));
  auto uy_sf = at::empty({k_tiles * 2, W}, edges.options().dtype(at::kByte));
  if (rows == 0) return {u_res, dp_f16, dp_sc, uy_f16, uy_sc, uy_fp8, uy_sf, at::zeros({W}, edges.options())};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int64_t parts = std::min<int64_t>(k_tiles, 220);
  auto dg_parts = at::empty({parts, W}, edges.options());
  void* pe = edges.data_ptr(); void* pue = has_ue ? ue_al.data_ptr() : nullptr; void* pub = has_ub ? ub_al.data_ptr() : nullptr;
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pgy = grad_y.data_ptr(); void* pg = gamma.data_ptr(); void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  void* pur = u_res.data_ptr(); void* pdpf = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* puyf16 = uy_f16.data_ptr(); void* puysc = uy_sc.data_ptr();
  void* puyf = uy_fp8.data_ptr(); void* puys = uy_sf.data_ptr(); void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows), kt_i = static_cast<int>(k_tiles), hue = has_ue ? 1 : 0, hub = has_ub ? 1 : 0, d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pue, &pub, &pc, &prv, &pv, &pgy, &pg, &pm, &prs, &pur, &pdpf, &pdps, &puyf16, &puysc, &puyf, &puys, &pdgp, &rows_i, &kt_i, &hue, &hub, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_b2_generic_dual_q2_sfp16_mxfp8, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_generic_impl(dk, dg_parts, c10::nullopt, W, stream);
  return {u_res, dp_f16, dp_sc, uy_f16, uy_sc, uy_fp8, uy_sf, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rev_ln_bwd_accum_generic_edges_q2_op(
    const at::Tensor& edges_in, const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid,
    const at::Tensor& dy_in, const c10::optional<at::Tensor>& dy_res_opt,
    const at::Tensor& gamma_in, const at::Tensor& mean_in, const at::Tensor& rstd_in,
    const c10::optional<at::Tensor>& prior_f16_opt,
    const c10::optional<at::Tensor>& prior_scale_opt,
    const c10::optional<at::Tensor>& prior_dgamma_b1) {
  TORCH_CHECK(edges_in.is_cuda() && edges_in.scalar_type() == at::kFloat && edges_in.dim() == 2 && edges_in.is_contiguous());
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t rows = edges_in.size(0), D = edges_in.size(1);
  TORCH_CHECK(D <= kMaxI32 / 2, "rev_ln_generic: D exceeds int32/2 range, got ", D);
  const int64_t W = 2 * D;
  TORCH_CHECK(D >= 64 && (D % 16 == 0) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = edges_in.device();
  const int dev = edges_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto edges = check_rev_f32_2d(edges_in, rows, D, dev_obj, "rev_ln_bwd_accum_generic.edges");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_ln_bwd_accum_generic");
  auto dy = check_rev_f32_2d(dy_in, rows, W, dev_obj, "rev_ln_bwd_accum_generic.dy");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "rev_ln_bwd_accum_generic.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "rev_ln_bwd_accum_generic.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "rev_ln_bwd_accum_generic.rstd");
  const bool has_res = dy_res_opt.has_value() && dy_res_opt->defined();
  at::Tensor dy_res_al;
  if (has_res) dy_res_al = check_rev_f32_2d(*dy_res_opt, rows, D, dev_obj, "rev_ln_bwd_accum_generic.dy_res");
  const bool has_prior = prior_f16_opt.has_value() && prior_f16_opt->defined();
  const bool has_prior_scale = prior_scale_opt.has_value() && prior_scale_opt->defined();
  TORCH_CHECK(has_prior == has_prior_scale);
  at::Tensor prior_f16_al;
  if (has_prior) {
    prior_f16_al = check_rev_f16_2d(*prior_f16_opt, rows, W, dev_obj, "rev_ln_bwd_accum_generic.prior_f16");
    check_rev_u8_2d(*prior_scale_opt, rows, W / 32, dev_obj, "rev_ln_bwd_accum_generic.prior_scale");
  }
  c10::optional<at::Tensor> prior_dg_al = c10::nullopt;
  if (prior_dgamma_b1.has_value() && prior_dgamma_b1->defined()) {
    prior_dg_al = check_rev_f32_1d(*prior_dgamma_b1, W, dev_obj, true, "rev_ln_bwd_accum_generic.prior_dgamma_b1");
  }
  auto d_edges = at::empty({rows, D}, edges.options());
  if (rows == 0) {
    auto dg = prior_dg_al.has_value() ? prior_dg_al->clone() : at::zeros({W}, edges.options());
    return {d_edges, dg, at::zeros({W}, edges.options())};
  }
  int parts = std::max(1, std::min(439, static_cast<int>(rows)));
  if (parts > 1 && (parts & 1) == 0) --parts;
  auto dg_parts = at::empty({parts, W}, edges.options());
  auto db_parts = at::empty({parts, W}, edges.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  auto flag = launch_check_inv_and_cond_zero(dk, reverse, valid, d_edges, rows, D, stream);
  void* pe = edges.data_ptr(); void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pdy = dy.data_ptr(); void* pdr = has_res ? dy_res_al.data_ptr() : nullptr;
  void* pg = gamma.data_ptr(); void* pm = mean.data_ptr(); void* prs = rstd.data_ptr();
  void* ppf = has_prior ? prior_f16_al.data_ptr() : nullptr; void* pps = has_prior ? prior_scale_opt->data_ptr() : nullptr;
  void* pde = d_edges.data_ptr(); void* pdgp = dg_parts.data_ptr(); void* pdbp = db_parts.data_ptr();
  void* pflag = flag.data_ptr();
  int rows_i = static_cast<int>(rows), hp_i = has_prior ? 1 : 0, hr_i = has_res ? 1 : 0, d4_i = static_cast<int>(D / 4);
  void* args[] = {&pe, &pc, &prv, &pv, &pdy, &pdr, &pg, &pm, &prs, &ppf, &pps, &pde, &pdgp, &pdbp, &pflag, &rows_i, &hp_i, &hr_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_ln_bwd_accum_pair_generic_q2, static_cast<unsigned>(parts), 1, 1, 64, 1, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_generic_impl(dk, dg_parts, prior_dg_al, W, stream);
  auto d_beta = reduce_generic_impl(dk, db_parts, c10::nullopt, W, stream);
  return {d_edges, d_gamma, d_beta};
}

at::Tensor rev_transpose_sfp16_generic_op(
    const at::Tensor& packed_f16_in, const at::Tensor& packed_scale,
    const at::Tensor& cutoff, const at::Tensor& reverse, const at::Tensor& valid) {
  TORCH_CHECK(packed_f16_in.is_cuda() && packed_f16_in.scalar_type() == at::kHalf && packed_f16_in.dim() == 2 && packed_f16_in.is_contiguous());
  const int64_t rows = packed_f16_in.size(0), W = packed_f16_in.size(1), D = W / 2;
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(D >= 64 && (D % 16 == 0) && (W == 2 * D) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = packed_f16_in.device();
  const int dev = packed_f16_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto packed_f16 = check_rev_f16_2d(packed_f16_in, rows, W, dev_obj, "rev_transpose_sfp16_generic.packed_f16");
  check_rev_u8_2d(packed_scale, rows, W / 32, dev_obj, "rev_transpose_sfp16_generic.packed_scale");
  check_rev_index_tensors(cutoff, reverse, valid, rows, dev_obj, "rev_transpose_sfp16_generic");
  auto d_edges = at::empty({rows, D}, cutoff.options().dtype(at::kFloat));
  if (rows == 0) return d_edges;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  auto flag = launch_check_inv_and_cond_zero(dk, reverse, valid, d_edges, rows, D, stream);
  void* ppf = packed_f16.data_ptr(); void* pps = packed_scale.data_ptr();
  void* pc = cutoff.data_ptr(); void* prv = reverse.data_ptr(); void* pv = valid.data_ptr();
  void* pde = d_edges.data_ptr(); void* pflag = flag.data_ptr();
  int rows_i = static_cast<int>(rows), d4_i = static_cast<int>(D / 4);
  unsigned gx = static_cast<unsigned>((rows + 3) / 4);
  void* args[] = {&ppf, &pps, &pc, &prv, &pv, &pde, &pflag, &rows_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_transpose_sfp16_generic, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return d_edges;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> ln_fwd_generic_f32_and_bf16_op(
    const at::Tensor& x_in, const at::Tensor& gamma, const at::Tensor& beta, double eps) {
  TORCH_CHECK(x_in.is_cuda() && x_in.scalar_type() == at::kFloat && x_in.dim() == 2 && x_in.is_contiguous());
  const int64_t rows = x_in.size(0), W = x_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W >= 64 && (W % 32 == 0) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = x_in.device();
  const int dev = x_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto x = check_rev_f32_2d(x_in, rows, W, dev_obj, "ln_fwd_generic.x");
  auto g = check_rev_f32_1d(gamma, W, dev_obj, true, "ln_fwd_generic.gamma");
  auto b = check_rev_f32_1d(beta, W, dev_obj, true, "ln_fwd_generic.beta");
  if (W == 512) return ln_fwd_w512_f32_and_bf16_op(x, g, b, eps);
  auto y_f32 = at::empty({rows, W}, x.options());
  auto y_bf16 = at::empty({rows, W}, x.options().dtype(at::kBFloat16));
  auto mean = at::empty({rows}, x.options());
  auto rstd = at::empty({rows}, x.options());
  if (rows == 0) return {y_f32, y_bf16, mean, rstd};
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr(); void* pg = g.data_ptr(); void* pb = b.data_ptr();
  void* pyf = y_f32.data_ptr(); void* pyb = y_bf16.data_ptr(); void* pm = mean.data_ptr(); void* pr = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows), w4_i = static_cast<int>(W / 4);
  void* args[] = {&px, &pg, &pb, &pyf, &pyb, &pm, &pr, &eps_f, &rows_i, &w4_i};
  CU_CHECK(cuLaunchKernel(dk.ln_fwd_generic, static_cast<unsigned>((rows + 3) / 4), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {y_f32, y_bf16, mean, rstd};
}

at::Tensor ln_b1_generic_f32_op(
    const at::Tensor& x_in, const at::Tensor& dy_in, const at::Tensor& gamma_in, const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(x_in.is_cuda() && x_in.scalar_type() == at::kFloat && x_in.dim() == 2 && x_in.is_contiguous());
  const int64_t rows = x_in.size(0), W = x_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W >= 64 && (W % 32 == 0) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = x_in.device();
  const int dev = x_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto x = check_rev_f32_2d(x_in, rows, W, dev_obj, "ln_b1_generic.x");
  auto dy = check_rev_f32_2d(dy_in, rows, W, dev_obj, "ln_b1_generic.dy");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "ln_b1_generic.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "ln_b1_generic.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "ln_b1_generic.rstd");
  if (W == 512) return ln_b1_w512_f32_op(x, dy, gamma, mean, rstd);
  auto dx = at::empty({rows, W}, x.options());
  if (rows == 0) return dx;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr(); void* pdy = dy.data_ptr(); void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr(); void* pr = rstd.data_ptr(); void* pdx = dx.data_ptr();
  int rows_i = static_cast<int>(rows), w4_i = static_cast<int>(W / 4);
  void* args[] = {&px, &pdy, &pg, &pm, &pr, &pdx, &rows_i, &w4_i};
  CU_CHECK(cuLaunchKernel(dk.ln_b1_generic, static_cast<unsigned>((rows + 3) / 4), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return dx;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> ln_b2_generic_f32_dual_op(
    const at::Tensor& x_in, const at::Tensor& grad_y_in, const at::Tensor& gamma_in, const at::Tensor& u_in_raw,
    const at::Tensor& mean_in, const at::Tensor& rstd_in) {
  TORCH_CHECK(x_in.is_cuda() && x_in.scalar_type() == at::kFloat && x_in.dim() == 2 && x_in.is_contiguous());
  const int64_t rows = x_in.size(0), W = x_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W >= 64 && (W % 32 == 0) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = x_in.device();
  const int dev = x_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto x = check_rev_f32_2d(x_in, rows, W, dev_obj, "ln_b2_generic.x");
  auto grad_y = check_rev_f32_2d(grad_y_in, rows, W, dev_obj, "ln_b2_generic.grad_y");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "ln_b2_generic.gamma");
  auto u_in = check_rev_f32_2d(u_in_raw, rows, W, dev_obj, "ln_b2_generic.u_in");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "ln_b2_generic.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "ln_b2_generic.rstd");
  if (W == 512) return ln_b2_w512_f32_dual_op(x, grad_y, gamma, u_in, mean, rstd);
  auto dx_out = at::empty({rows, W}, x.options());
  auto uy_f32 = at::empty({rows, W}, x.options());
  auto uy_bf16 = at::empty({rows, W}, x.options().dtype(at::kBFloat16));
  if (rows == 0) return {dx_out, uy_f32, uy_bf16, at::zeros({W}, x.options())};
  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  auto dg_parts = at::empty({parts, W}, x.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr(); void* pgy = grad_y.data_ptr(); void* pg = gamma.data_ptr(); void* pu = u_in.data_ptr();
  void* pm = mean.data_ptr(); void* pr = rstd.data_ptr();
  void* pdx = dx_out.data_ptr(); void* puy = uy_f32.data_ptr(); void* puyb = uy_bf16.data_ptr(); void* pdgp = dg_parts.data_ptr();
  int rows_i = static_cast<int>(rows), w4_i = static_cast<int>(W / 4);
  void* args[] = {&px, &pgy, &pg, &pu, &pm, &pr, &pdx, &puy, &puyb, &pdgp, &rows_i, &w4_i};
  CU_CHECK(cuLaunchKernel(dk.ln_b2_generic_dual, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_generic_impl(dk, dg_parts, c10::nullopt, W, stream);
  return {dx_out, uy_f32, uy_bf16, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> ln_bwd_accum_affine_generic_f32_op(
    const at::Tensor& x_in, const at::Tensor& dy_in, const at::Tensor& gamma_in,
    const at::Tensor& mean_in, const at::Tensor& rstd_in,
    const c10::optional<at::Tensor>& prior_dx_b1, const c10::optional<at::Tensor>& prior_dgamma_b1) {
  TORCH_CHECK(x_in.is_cuda() && x_in.scalar_type() == at::kFloat && x_in.dim() == 2 && x_in.is_contiguous());
  const int64_t rows = x_in.size(0), W = x_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W >= 64 && (W % 32 == 0) && rows <= kMaxI32 && W <= kMaxI32);
  const auto dev_obj = x_in.device();
  const int dev = x_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto x = check_rev_f32_2d(x_in, rows, W, dev_obj, "ln_bwd_accum_generic.x");
  auto dy = check_rev_f32_2d(dy_in, rows, W, dev_obj, "ln_bwd_accum_generic.dy");
  auto gamma = check_rev_f32_1d(gamma_in, W, dev_obj, true, "ln_bwd_accum_generic.gamma");
  auto mean = check_rev_f32_1d(mean_in, rows, dev_obj, false, "ln_bwd_accum_generic.mean");
  auto rstd = check_rev_f32_1d(rstd_in, rows, dev_obj, false, "ln_bwd_accum_generic.rstd");
  const bool has_prior = prior_dx_b1.has_value() && prior_dx_b1->defined();
  at::Tensor prior_dx_al;
  if (has_prior) prior_dx_al = check_rev_f32_2d(*prior_dx_b1, rows, W, dev_obj, "ln_bwd_accum_generic.prior_dx_b1");
  c10::optional<at::Tensor> prior_dg_al = c10::nullopt;
  if (prior_dgamma_b1.has_value() && prior_dgamma_b1->defined()) {
    prior_dg_al = check_rev_f32_1d(*prior_dgamma_b1, W, dev_obj, true, "ln_bwd_accum_generic.prior_dgamma_b1");
  }
  if (W == 512) return ln_bwd_accum_affine_w512_f32_op(x, dy, gamma, mean, rstd, has_prior ? c10::optional<at::Tensor>(prior_dx_al) : c10::nullopt, prior_dg_al);
  auto dx_total = at::empty({rows, W}, x.options());
  if (rows == 0) {
    auto dg = prior_dg_al.has_value() ? prior_dg_al->clone() : at::zeros({W}, x.options());
    return {dx_total, dg, at::zeros({W}, x.options())};
  }
  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  auto dg_parts = at::empty({parts, W}, x.options());
  auto db_parts = at::empty({parts, W}, x.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* px = x.data_ptr(); void* pdy = dy.data_ptr(); void* pg = gamma.data_ptr();
  void* pm = mean.data_ptr(); void* pr = rstd.data_ptr();
  void* ppr = has_prior ? prior_dx_al.data_ptr() : px;
  void* pdx = dx_total.data_ptr(); void* pdgp = dg_parts.data_ptr(); void* pdbp = db_parts.data_ptr();
  int rows_i = static_cast<int>(rows), hp = has_prior ? 1 : 0, w4_i = static_cast<int>(W / 4);
  void* args[] = {&px, &pdy, &pg, &pm, &pr, &ppr, &pdx, &pdgp, &pdbp, &rows_i, &hp, &w4_i};
  CU_CHECK(cuLaunchKernel(dk.ln_bwd_accum_affine_generic, static_cast<unsigned>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  auto d_gamma = reduce_generic_impl(dk, dg_parts, prior_dg_al, W, stream);
  auto d_beta = reduce_generic_impl(dk, db_parts, c10::nullopt, W, stream);
  return {dx_total, d_gamma, d_beta};
}

void rev_add_bias_residual_generic_inplace_op(at::Tensor y, const at::Tensor& bias_in, const at::Tensor& res_in) {
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kFloat && y.dim() == 2 && y.is_contiguous(),
              "rev_add_bias_residual_generic_inplace: y must be contiguous CUDA float32 2D");
  TORCH_CHECK(y.numel() == 0 || (reinterpret_cast<uintptr_t>(y.data_ptr()) & 15u) == 0,
              "rev_add_bias_residual_generic_inplace: y must be 16-byte aligned");
  const int64_t rows = y.size(0), D = y.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(D > 0 && (D % 16 == 0) && rows <= kMaxI32 && D <= kMaxI32,
              "rev_add_bias_residual_generic_inplace: invalid shape");
  const auto dev_obj = y.device();
  const int dev = y.get_device();
  c10::cuda::CUDAGuard guard(dev);
  TORCH_CHECK(!rev_tensors_overlap(y, bias_in) && !rev_tensors_overlap(y, res_in),
              "rev_add_bias_residual_generic_inplace: y must not alias/overlap bias or res");
  auto bias = check_rev_f32_1d(bias_in, D, dev_obj, true, "rev_add_bias_residual_generic.bias");
  auto res = check_rev_f32_2d(res_in, rows, D, dev_obj, "rev_add_bias_residual_generic.res");
  if (rows == 0) return;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* py = y.data_ptr(); void* pb = bias.data_ptr(); void* pr = res.data_ptr();
  int rows_i = static_cast<int>(rows), d4_i = static_cast<int>(D / 4);
  int64_t total_f4 = rows * (D / 4);
  int64_t gx64 = (total_f4 + 255) / 256;
  TORCH_CHECK(gx64 <= kMaxI32, "rev_add_bias_residual_generic_inplace: gridDim.x overflow");
  void* args[] = {&py, &pb, &pr, &rows_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_add_bias_residual_generic, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rev_silu_b1_generic_op(
    const at::Tensor& p_in, const at::Tensor& dh_in, const at::Tensor& dy_in) {
  TORCH_CHECK(p_in.is_cuda() && p_in.scalar_type() == at::kFloat && p_in.dim() == 2 && p_in.is_contiguous(),
              "rev_silu_b1_generic: p_f32 must be contiguous CUDA float32 2D");
  const int64_t rows = p_in.size(0), W = p_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W > 0 && (W % 16 == 0) && rows <= kMaxI32 && W <= kMaxI32,
              "rev_silu_b1_generic: requires W > 0, W % 16 == 0");
  const auto dev_obj = p_in.device();
  const int dev = p_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f32 = check_rev_f32_2d(p_in, rows, W, dev_obj, "rev_silu_b1_generic.p");
  auto dh_f32 = check_rev_f32_2d(dh_in, rows, W, dev_obj, "rev_silu_b1_generic.dh");
  TORCH_CHECK(dy_in.is_cuda() && dy_in.device() == dev_obj && dy_in.scalar_type() == at::kFloat
              && dy_in.dim() == 2 && dy_in.size(0) == rows && dy_in.size(1) == (W / 2) && dy_in.is_contiguous(),
              "rev_silu_b1_generic: dy_f32 must be contiguous CUDA float32 [rows, W/2] on same device");
  auto dp_f32 = at::empty_like(p_f32);
  auto dp_bf16 = at::empty(p_f32.sizes(), p_f32.options().dtype(at::kBFloat16));
  auto dy_bf16 = dy_in.to(at::kBFloat16);
  if (rows == 0) return {dp_f32, dp_bf16, dy_bf16};
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pp = p_f32.data_ptr(); void* pdh = dh_f32.data_ptr(); void* pdp = dp_f32.data_ptr(); void* pdpb = dp_bf16.data_ptr();
  int64_t total_f4 = p_f32.numel() / 4;
  int64_t gx64 = (total_f4 + 255) / 256;
  TORCH_CHECK(gx64 <= kMaxI32, "rev_silu_b1_generic: gridDim.x overflow");
  void* args[] = {&pp, &pdh, &pdp, &pdpb, &total_f4};
  CU_CHECK(cuLaunchKernel(dk.rev_silu_b1_generic, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dp_f32, dp_bf16, dy_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rev_silu_b2_generic_op(
    const at::Tensor& p_in, const at::Tensor& dh_in, const at::Tensor& up_in) {
  TORCH_CHECK(p_in.is_cuda() && p_in.scalar_type() == at::kFloat && p_in.dim() == 2 && p_in.is_contiguous(),
              "rev_silu_b2_generic: p_f32 must be contiguous CUDA float32 2D");
  const int64_t rows = p_in.size(0), W = p_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W > 0 && (W % 16 == 0) && rows <= kMaxI32 && W <= kMaxI32,
              "rev_silu_b2_generic: requires W > 0, W % 16 == 0");
  const auto dev_obj = p_in.device();
  const int dev = p_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f32 = check_rev_f32_2d(p_in, rows, W, dev_obj, "rev_silu_b2_generic.p");
  auto dh_f32 = check_rev_f32_2d(dh_in, rows, W, dev_obj, "rev_silu_b2_generic.dh");
  auto up_f32 = check_rev_f32_2d(up_in, rows, W, dev_obj, "rev_silu_b2_generic.up");
  auto uh_f32 = at::empty_like(p_f32);
  auto uh_bf16 = at::empty(p_f32.sizes(), p_f32.options().dtype(at::kBFloat16));
  auto dp_b1 = at::empty_like(p_f32);
  if (rows == 0) return {uh_f32, uh_bf16, dp_b1};
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pp = p_f32.data_ptr(); void* pdh = dh_f32.data_ptr(); void* pup = up_f32.data_ptr();
  void* puh = uh_f32.data_ptr(); void* puhb = uh_bf16.data_ptr(); void* pdp = dp_b1.data_ptr();
  int64_t total_f4 = p_f32.numel() / 4;
  int64_t gx64 = (total_f4 + 255) / 256;
  TORCH_CHECK(gx64 <= kMaxI32, "rev_silu_b2_generic: gridDim.x overflow");
  void* args[] = {&pp, &pdh, &pup, &puh, &puhb, &pdp, &total_f4};
  CU_CHECK(cuLaunchKernel(dk.rev_silu_b2_generic, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {uh_f32, uh_bf16, dp_b1};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rev_silu_bwd_accum_generic_db1_op(
    const at::Tensor& p_in, const at::Tensor& dh_in, const c10::optional<at::Tensor>& prior_opt) {
  TORCH_CHECK(p_in.is_cuda() && p_in.scalar_type() == at::kFloat && p_in.dim() == 2 && p_in.is_contiguous(),
              "rev_silu_bwd_accum_generic_db1: p_f32 must be contiguous CUDA float32 2D");
  const int64_t rows = p_in.size(0), W = p_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(W > 0 && (W % 16 == 0) && rows <= kMaxI32 && W <= kMaxI32 && ((W / 4 + 63) / 64) <= 65535);
  const auto dev_obj = p_in.device();
  const int dev = p_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f32 = check_rev_f32_2d(p_in, rows, W, dev_obj, "rev_silu_bwd_accum_generic.p");
  auto dh_f32 = check_rev_f32_2d(dh_in, rows, W, dev_obj, "rev_silu_bwd_accum_generic.dh");
  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  at::Tensor prior_al;
  if (has_prior) prior_al = check_rev_f32_2d(*prior_opt, rows, W, dev_obj, "rev_silu_bwd_accum_generic.prior");
  auto dp_f32 = at::empty_like(p_f32);
  auto dp_bf16 = at::empty(p_f32.sizes(), p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {dp_f32, dp_bf16, at::zeros({W}, p_f32.options())};
  const int parts = std::max(1, std::min(128, static_cast<int>(rows)));
  auto db_parts = at::empty({parts, W}, p_f32.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* pp = p_f32.data_ptr(); void* pdh = dh_f32.data_ptr();
  void* ppr = has_prior ? prior_al.data_ptr() : pp;
  void* pdp = dp_f32.data_ptr(); void* pdpb = dp_bf16.data_ptr(); void* pdbp = db_parts.data_ptr();
  int rows_i = static_cast<int>(rows), hp = has_prior ? 1 : 0, w4_i = static_cast<int>(W / 4);
  unsigned gy = static_cast<unsigned>((w4_i + 63) / 64);
  void* args[] = {&pp, &pdh, &ppr, &pdp, &pdpb, &pdbp, &rows_i, &hp, &w4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_silu_bwd_accum_generic_db1, static_cast<unsigned>(parts), gy, 1, 64, 1, 1, 0, stream, args, nullptr));
  auto db1 = reduce_generic_impl(dk, db_parts, c10::nullopt, W, stream);
  return {dp_f32, dp_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor> rev_cast_colsum_generic_op(const at::Tensor& src_in) {
  TORCH_CHECK(src_in.is_cuda() && src_in.scalar_type() == at::kFloat && src_in.dim() == 2 && src_in.is_contiguous(),
              "rev_cast_colsum_generic: src must be contiguous CUDA float32 2D");
  const int64_t rows = src_in.size(0), D = src_in.size(1);
  constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(D > 0 && (D % 16 == 0) && rows <= kMaxI32 && D <= kMaxI32 && ((D / 4 + 63) / 64) <= 65535);
  const auto dev_obj = src_in.device();
  const int dev = src_in.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto src = check_rev_f32_2d(src_in, rows, D, dev_obj, "rev_cast_colsum_generic.src");
  auto dst_bf16 = at::empty(src.sizes(), src.options().dtype(at::kBFloat16));
  if (rows == 0) return {dst_bf16, at::zeros({D}, src.options())};
  const int parts = std::max(1, std::min(128, static_cast<int>(rows)));
  auto partials = at::empty({parts, D}, src.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* ps = src.data_ptr(); void* pd = dst_bf16.data_ptr(); void* pp = partials.data_ptr();
  int rows_i = static_cast<int>(rows), d4_i = static_cast<int>(D / 4);
  unsigned gy = static_cast<unsigned>((d4_i + 63) / 64);
  void* args[] = {&ps, &pd, &pp, &rows_i, &d4_i};
  CU_CHECK(cuLaunchKernel(dk.rev_cast_colsum_generic, static_cast<unsigned>(parts), gy, 1, 64, 1, 1, 0, stream, args, nullptr));
  auto colsum = reduce_generic_impl(dk, partials, c10::nullopt, D, stream);
  return {dst_bf16, colsum};
}

TORCH_LIBRARY(c_rev_fusion, m) {
  m.def("ln_fwd_w512_f32_and_bf16(Tensor x, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("silu_fwd_f32_and_h_bf16(Tensor p_f32) -> (Tensor, Tensor)");
  m.def("ln_b1_w512_f32(Tensor x, Tensor dy, Tensor gamma, Tensor mean, Tensor rstd) -> Tensor");
  m.def("ln_b2_w512_f32_dual(Tensor x, Tensor grad_y, Tensor gamma, Tensor u_in, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("ln_bwd_accum_affine_w512_f32(Tensor x, Tensor dy, Tensor gamma, Tensor mean, Tensor rstd, Tensor? prior_dx_b1, Tensor? prior_dgamma_b1) -> (Tensor, Tensor, Tensor)");
  m.def("rev_ln_fwd_w512(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_b1_w512_edges(Tensor edges, Tensor cutoff, Tensor reverse, Tensor valid, Tensor dy_norm, Tensor? dy_res, Tensor gamma, Tensor mean, Tensor rstd) -> Tensor");
  m.def("rev_ln_b2_w512_dual_q2(Tensor edges, Tensor? u_edges, Tensor? u_base, Tensor cutoff, Tensor reverse, Tensor valid, Tensor grad_y, Tensor gamma, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_bwd_accum_edges_q2(Tensor edges, Tensor cutoff, Tensor reverse, Tensor valid, Tensor dy, Tensor? dy_res, Tensor gamma, Tensor mean, Tensor rstd, Tensor? prior_f16, Tensor? prior_scale, Tensor? prior_dgamma_b1) -> (Tensor, Tensor, Tensor)");
  m.def("rev_transpose_sfp16_w256(Tensor packed_f16, Tensor packed_scale, Tensor cutoff, Tensor reverse, Tensor valid) -> Tensor");
  m.def("rev_ln_fwd_w512_mxfp8(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_b2_w512_dual_q2_mxfp8(Tensor edges, Tensor? u_edges, Tensor? u_base, Tensor cutoff, Tensor reverse, Tensor valid, Tensor grad_y, Tensor gamma, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_fwd_w512_sfp16_mxfp8(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_b2_w512_dual_q2_sfp16_mxfp8(Tensor edges, Tensor? u_edges, Tensor? u_base, Tensor cutoff, Tensor reverse, Tensor valid, Tensor grad_y, Tensor gamma, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_fwd_generic(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_fwd_generic_mxfp8(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_fwd_generic_sfp16_mxfp8(Tensor edges, Tensor baseline, Tensor cutoff, Tensor reverse, Tensor valid, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_b1_generic_edges(Tensor edges, Tensor cutoff, Tensor reverse, Tensor valid, Tensor dy_norm, Tensor? dy_res, Tensor gamma, Tensor mean, Tensor rstd) -> Tensor");
  m.def("rev_ln_b2_generic_dual_q2(Tensor edges, Tensor? u_edges, Tensor? u_base, Tensor cutoff, Tensor reverse, Tensor valid, Tensor grad_y, Tensor gamma, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_b2_generic_dual_q2_mxfp8(Tensor edges, Tensor? u_edges, Tensor? u_base, Tensor cutoff, Tensor reverse, Tensor valid, Tensor grad_y, Tensor gamma, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_b2_generic_dual_q2_sfp16_mxfp8(Tensor edges, Tensor? u_edges, Tensor? u_base, Tensor cutoff, Tensor reverse, Tensor valid, Tensor grad_y, Tensor gamma, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rev_ln_bwd_accum_generic_edges_q2(Tensor edges, Tensor cutoff, Tensor reverse, Tensor valid, Tensor dy, Tensor? dy_res, Tensor gamma, Tensor mean, Tensor rstd, Tensor? prior_f16, Tensor? prior_scale, Tensor? prior_dgamma_b1) -> (Tensor, Tensor, Tensor)");
  m.def("rev_transpose_sfp16_generic(Tensor packed_f16, Tensor packed_scale, Tensor cutoff, Tensor reverse, Tensor valid) -> Tensor");
  m.def("ln_fwd_generic_f32_and_bf16(Tensor x, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("ln_b1_generic_f32(Tensor x, Tensor dy, Tensor gamma, Tensor mean, Tensor rstd) -> Tensor");
  m.def("ln_b2_generic_f32_dual(Tensor x, Tensor grad_y, Tensor gamma, Tensor u_in, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("ln_bwd_accum_affine_generic_f32(Tensor x, Tensor dy, Tensor gamma, Tensor mean, Tensor rstd, Tensor? prior_dx_b1, Tensor? prior_dgamma_b1) -> (Tensor, Tensor, Tensor)");
  m.def("rev_add_bias_residual_generic_inplace(Tensor(a!) y, Tensor bias, Tensor res) -> ()");
  m.def("rev_silu_b1_generic(Tensor p_f32, Tensor dh_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor)");
  m.def("rev_silu_b2_generic(Tensor p_f32, Tensor dh_f32, Tensor up_f32) -> (Tensor, Tensor, Tensor)");
  m.def("rev_silu_bwd_accum_generic_db1(Tensor p_f32, Tensor dh_f32, Tensor? prior) -> (Tensor, Tensor, Tensor)");
  m.def("rev_cast_colsum_generic(Tensor src) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(c_rev_fusion, CUDA, m) {
  m.impl("ln_fwd_w512_f32_and_bf16", ln_fwd_w512_f32_and_bf16_op);
  m.impl("silu_fwd_f32_and_h_bf16", silu_fwd_f32_and_h_bf16_op);
  m.impl("ln_b1_w512_f32", ln_b1_w512_f32_op);
  m.impl("ln_b2_w512_f32_dual", ln_b2_w512_f32_dual_op);
  m.impl("ln_bwd_accum_affine_w512_f32", ln_bwd_accum_affine_w512_f32_op);
  m.impl("rev_ln_fwd_w512", rev_ln_fwd_w512_op);
  m.impl("rev_ln_b1_w512_edges", rev_ln_b1_w512_edges_op);
  m.impl("rev_ln_b2_w512_dual_q2", rev_ln_b2_w512_dual_q2_op);
  m.impl("rev_ln_bwd_accum_edges_q2", rev_ln_bwd_accum_edges_q2_op);
  m.impl("rev_transpose_sfp16_w256", rev_transpose_sfp16_w256_op);
  m.impl("rev_ln_fwd_w512_mxfp8", rev_ln_fwd_w512_mxfp8_op);
  m.impl("rev_ln_b2_w512_dual_q2_mxfp8", rev_ln_b2_w512_dual_q2_mxfp8_op);
  m.impl("rev_ln_fwd_w512_sfp16_mxfp8", rev_ln_fwd_w512_sfp16_mxfp8_op);
  m.impl("rev_ln_b2_w512_dual_q2_sfp16_mxfp8", rev_ln_b2_w512_dual_q2_sfp16_mxfp8_op);
  m.impl("rev_ln_fwd_generic", rev_ln_fwd_generic_op);
  m.impl("rev_ln_fwd_generic_mxfp8", rev_ln_fwd_generic_mxfp8_op);
  m.impl("rev_ln_fwd_generic_sfp16_mxfp8", rev_ln_fwd_generic_sfp16_mxfp8_op);
  m.impl("rev_ln_b1_generic_edges", rev_ln_b1_generic_edges_op);
  m.impl("rev_ln_b2_generic_dual_q2", rev_ln_b2_generic_dual_q2_op);
  m.impl("rev_ln_b2_generic_dual_q2_mxfp8", rev_ln_b2_generic_dual_q2_mxfp8_op);
  m.impl("rev_ln_b2_generic_dual_q2_sfp16_mxfp8", rev_ln_b2_generic_dual_q2_sfp16_mxfp8_op);
  m.impl("rev_ln_bwd_accum_generic_edges_q2", rev_ln_bwd_accum_generic_edges_q2_op);
  m.impl("rev_transpose_sfp16_generic", rev_transpose_sfp16_generic_op);
  m.impl("ln_fwd_generic_f32_and_bf16", ln_fwd_generic_f32_and_bf16_op);
  m.impl("ln_b1_generic_f32", ln_b1_generic_f32_op);
  m.impl("ln_b2_generic_f32_dual", ln_b2_generic_f32_dual_op);
  m.impl("ln_bwd_accum_affine_generic_f32", ln_bwd_accum_affine_generic_f32_op);
  m.impl("rev_add_bias_residual_generic_inplace", rev_add_bias_residual_generic_inplace_op);
  m.impl("rev_silu_b1_generic", rev_silu_b1_generic_op);
  m.impl("rev_silu_b2_generic", rev_silu_b2_generic_op);
  m.impl("rev_silu_bwd_accum_generic_db1", rev_silu_bwd_accum_generic_db1_op);
  m.impl("rev_cast_colsum_generic", rev_cast_colsum_generic_op);
}

}  // namespace
