#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts128 = 880;  // 8 CTAs/SM on 110-SM sm_120 (1024 threads/SM)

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

struct DeviceKernels {
  bool loaded = false;
  CUmodule mod = nullptr;

  CUfunction rms_res_b1_proj_G = nullptr;
  CUfunction rms_res_b1_proj_xbar = nullptr;

  // Indexed by [saved_is_xbar][quantize_u_bf16][output_f32_uxhat]
  CUfunction rms_b2_proj[2][2][2] = {};

  CUfunction c_rms_split_b1_proj_G = nullptr;
  CUfunction c_rms_split_b1_proj_xbar = nullptr;

  // Indexed by [edges_is_xbar][quantize_u_bf16][output_f32_uxnorm]
  CUfunction c_rms_split_b2_proj[2][2][2] = {};

  CUfunction reduce_dgamma_div_gamma = nullptr;
  CUfunction gate_b2_bf16_up_dual = nullptr;
};

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;

const DeviceKernels& get_kernels(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels[dev].loaded) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels[dev].loaded) return g_kernels[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));

  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_proj_G, dk.mod, "rms_res_b1_proj_bf16_G_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_proj_xbar, dk.mod, "rms_res_b1_proj_bf16_xbar_kernel"));

  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[0][0][1], dk.mod, "rms_b2_proj_bf16_G_uF32_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[0][0][0], dk.mod, "rms_b2_proj_bf16_G_uF32_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[0][1][1], dk.mod, "rms_b2_proj_bf16_G_uBF16_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[0][1][0], dk.mod, "rms_b2_proj_bf16_G_uBF16_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[1][0][1], dk.mod, "rms_b2_proj_bf16_xbar_uF32_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[1][0][0], dk.mod, "rms_b2_proj_bf16_xbar_uF32_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[1][1][1], dk.mod, "rms_b2_proj_bf16_xbar_uBF16_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj[1][1][0], dk.mod, "rms_b2_proj_bf16_xbar_uBF16_bf16out_kernel"));

  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b1_proj_G, dk.mod, "c_rms_split_b1_proj_bf16_G_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b1_proj_xbar, dk.mod, "c_rms_split_b1_proj_bf16_xbar_kernel"));

  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[0][0][1], dk.mod, "c_rms_split_b2_proj_bf16_eG_uF32_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[0][0][0], dk.mod, "c_rms_split_b2_proj_bf16_eG_uF32_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[0][1][1], dk.mod, "c_rms_split_b2_proj_bf16_eG_uBF16_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[0][1][0], dk.mod, "c_rms_split_b2_proj_bf16_eG_uBF16_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[1][0][1], dk.mod, "c_rms_split_b2_proj_bf16_exbar_uF32_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[1][0][0], dk.mod, "c_rms_split_b2_proj_bf16_exbar_uF32_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[1][1][1], dk.mod, "c_rms_split_b2_proj_bf16_exbar_uBF16_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.c_rms_split_b2_proj[1][1][0], dk.mod, "c_rms_split_b2_proj_bf16_exbar_uBF16_bf16out_kernel"));

  CU_CHECK(cuModuleGetFunction(&dk.reduce_dgamma_div_gamma, dk.mod, "reduce_partials_dgamma_div_gamma_f32_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b2_bf16_up_dual, dk.mod, "gate_b2_bf16_up_dual_kernel"));

  dk.loaded = true;
  g_kernels[dev] = dk;
  return g_kernels[dev];
}

// Persistent per-(device, stream) partials scratch buffer (zero per-call mallocs).
std::mutex g_scratch_mutex;
std::map<std::pair<int, CUstream>, at::Tensor> g_scratch;

void* get_partials_scratch(int dev, CUstream stream, int parts, int width) {
  const int64_t need = static_cast<int64_t>(parts) * width;
  const int64_t default_cap = static_cast<int64_t>(kMaxParts128) * 256;
  std::lock_guard<std::mutex> lock(g_scratch_mutex);
  auto key = std::make_pair(dev, stream);
  auto it = g_scratch.find(key);
  if (it != g_scratch.end() && it->second.numel() >= need) {
    return it->second.data_ptr();
  }
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  at::Tensor buf = at::empty({std::max(need, default_cap)}, opts);
  void* ptr = buf.data_ptr();
  g_scratch[key] = std::move(buf);
  return ptr;
}

at::Tensor reduce_dgamma_div_gamma_impl(
    const DeviceKernels& dk, void* partials_ptr, const at::Tensor& gamma,
    int parts, const at::TensorOptions& opts, CUstream stream) {
  constexpr int width = 256;
  constexpr int vec_cols = width / 4;
  at::Tensor out = at::empty({width}, opts);
  void* pp = partials_ptr;
  void* pg = gamma.data_ptr();
  void* po = out.data_ptr();
  int pi = parts;
  int vci = vec_cols;
  void* args[] = {&pp, &pg, &po, &pi, &vci};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 7) / 8);
  CU_CHECK(cuLaunchKernel(dk.reduce_dgamma_div_gamma, gx, 1, 1, 8, 32, 1, 0, stream, args, nullptr));
  return out;
}

// -----------------------------------------------------------------------------
// 1. Edge-FFN RMSNorm B1: rms_res_b1_proj_bf16
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_res_b1_proj_bf16_op(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const at::Tensor& dx_hat_f32,
    const at::Tensor& dy_f32,
    bool save_xbar) {
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && dx_hat_f32.is_cuda() && dy_f32.is_cuda());
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat &&
              rstd.scalar_type() == at::kFloat && dx_hat_f32.scalar_type() == at::kFloat &&
              dy_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 256 && x.is_contiguous() &&
              gamma.dim() == 1 && gamma.size(0) == 256 && gamma.is_contiguous() &&
              rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous() &&
              dx_hat_f32.sizes() == x.sizes() && dx_hat_f32.is_contiguous() &&
              dy_f32.sizes() == x.sizes() && dy_f32.is_contiguous());

  const int64_t rows = x.size(0);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dx_f32 = at::empty({rows, 256}, x.options());
  at::Tensor alpha_f32 = at::empty({rows}, x.options());
  at::Tensor dy_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  at::Tensor proj_saved_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  if (rows == 0) {
    return {dx_f32, alpha_f32, dy_bf16, proj_saved_bf16};
  }

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdh = dx_hat_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdx = dx_f32.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  void* pproj = proj_saved_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pal, &pdyb, &pproj, &rows_i};
  CUfunction fn = save_xbar ? dk.rms_res_b1_proj_xbar : dk.rms_res_b1_proj_G;
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  return {dx_f32, alpha_f32, dy_bf16, proj_saved_bf16};
}

// -----------------------------------------------------------------------------
// 2. Edge-FFN RMSNorm B2: rms_b2_proj_bf16 (+ pure-BF16-out variant)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_b2_proj_bf16_op(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const at::Tensor& alpha_f32,
    const at::Tensor& proj_saved_bf16,
    const at::Tensor& u_x,
    double eps,
    bool saved_is_xbar,
    bool quantize_u_bf16,
    bool output_f32_uxhat) {
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() &&
              alpha_f32.is_cuda() && proj_saved_bf16.is_cuda() && u_x.is_cuda());
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat &&
              rstd.scalar_type() == at::kFloat && alpha_f32.scalar_type() == at::kFloat &&
              proj_saved_bf16.scalar_type() == at::kBFloat16 && u_x.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 256 && x.is_contiguous() &&
              gamma.dim() == 1 && gamma.size(0) == 256 && gamma.is_contiguous() &&
              rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous() &&
              alpha_f32.dim() == 1 && alpha_f32.size(0) == x.size(0) && alpha_f32.is_contiguous() &&
              proj_saved_bf16.sizes() == x.sizes() && proj_saved_bf16.is_contiguous() &&
              u_x.sizes() == x.sizes() && u_x.is_contiguous());

  const int64_t rows = x.size(0);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_xhat_f32 = output_f32_uxhat
      ? at::empty({rows, 256}, x.options())
      : at::empty({0, 256}, x.options());
  at::Tensor u_xhat_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  at::Tensor d_x_rms2 = at::empty({rows, 256}, x.options());
  if (rows == 0) {
    return {u_xhat_f32, u_xhat_bf16, d_x_rms2, at::zeros({256}, x.options())};
  }

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((rows + 3) / 4)));
  void* pdgp = get_partials_scratch(dev, stream, parts, 256);

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pproj = proj_saved_bf16.data_ptr();
  void* pux = u_x.data_ptr();
  void* puxhf = output_f32_uxhat ? u_xhat_f32.data_ptr() : nullptr;
  void* puxhb = u_xhat_bf16.data_ptr();
  void* pdxr = d_x_rms2.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pg, &pr, &pal, &pproj, &pux, &puxhf, &puxhb, &pdxr, &pdgp, &eps_f, &rows_i};
  CUfunction fn = dk.rms_b2_proj[saved_is_xbar ? 1 : 0][quantize_u_bf16 ? 1 : 0][output_f32_uxhat ? 1 : 0];
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));

  at::Tensor dgamma = reduce_dgamma_div_gamma_impl(dk, pdgp, gamma, parts, x.options(), stream);
  return {u_xhat_f32, u_xhat_bf16, d_x_rms2, dgamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_b2_proj_bf16_only_op(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const at::Tensor& alpha_f32,
    const at::Tensor& proj_saved_bf16,
    const at::Tensor& u_x,
    double eps,
    bool saved_is_xbar,
    bool quantize_u_bf16) {
  auto [unused_f32, u_xhat_bf16, d_x_rms2, dgamma] = rms_b2_proj_bf16_op(
      x, gamma, rstd, alpha_f32, proj_saved_bf16, u_x, eps, saved_is_xbar, quantize_u_bf16, false);
  return {u_xhat_bf16, d_x_rms2, dgamma};
}

// -----------------------------------------------------------------------------
// 3. Attention Split-RMSNorm B1: c_rms_split_b1_proj_bf16
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_proj_bf16_op(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& edges_skip_opt,
    bool save_edges_xbar) {
  TORCH_CHECK(grad_x_norm.is_cuda() && nodes_256.is_cuda() && edges.is_cuda() &&
              weight.is_cuda() && inv_rms.is_cuda());
  TORCH_CHECK(grad_x_norm.scalar_type() == at::kFloat && nodes_256.scalar_type() == at::kFloat &&
              edges.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
              inv_rms.scalar_type() == at::kFloat);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  TORCH_CHECK(grad_x_norm.dim() == 2 && grad_x_norm.size(0) == total_rows && grad_x_norm.size(1) == 256 && grad_x_norm.is_contiguous() &&
              nodes_256.dim() == 2 && nodes_256.size(1) == 256 && nodes_256.is_contiguous() &&
              edges.dim() == 2 && edges.size(1) == 256 && edges.is_contiguous() &&
              weight.dim() == 1 && weight.size(0) == 256 && weight.is_contiguous() &&
              inv_rms.dim() == 1 && inv_rms.size(0) == total_rows && inv_rms.is_contiguous());

  const bool has_skip = edges_skip_opt.has_value() && edges_skip_opt->defined();
  if (has_skip) {
    TORCH_CHECK(edges_skip_opt->is_cuda() && edges_skip_opt->scalar_type() == at::kFloat &&
                edges_skip_opt->sizes() == edges.sizes() && edges_skip_opt->is_contiguous());
  }

  const int dev = grad_x_norm.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor d_nodes = at::empty({n_nodes, 256}, nodes_256.options());
  at::Tensor d_nodes_bf16 = at::empty({n_nodes, 256}, nodes_256.options().dtype(at::kBFloat16));
  at::Tensor d_edges = at::empty({n_edges, 256}, edges.options());
  at::Tensor edges_proj_bf16 = at::empty({n_edges, 256}, edges.options().dtype(at::kBFloat16));
  at::Tensor alpha_f32 = at::empty({total_rows}, grad_x_norm.options());
  if (total_rows == 0) {
    return {d_nodes, d_nodes_bf16, d_edges, edges_proj_bf16, alpha_f32};
  }

  void* pg = grad_x_norm.data_ptr();
  void* pn = nodes_256.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  void* pskip = has_skip ? edges_skip_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* pdn = d_nodes.data_ptr();
  void* pdnb = d_nodes_bf16.data_ptr();
  void* pde = d_edges.data_ptr();
  void* pep = edges_proj_bf16.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pskip, &nn, &tr, &pdn, &pdnb, &pde, &pep, &pal};
  CUfunction fn = save_edges_xbar ? dk.c_rms_split_b1_proj_xbar : dk.c_rms_split_b1_proj_G;
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>((total_rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  return {d_nodes, d_nodes_bf16, d_edges, edges_proj_bf16, alpha_f32};
}

// -----------------------------------------------------------------------------
// 4. Attention Split-RMSNorm B2: c_rms_split_b2_proj_bf16 (+ pure-BF16-out variant)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2_proj_bf16_op(
    const c10::optional<at::Tensor>& dir_nodes_opt,
    const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& nodes_xbar_bf16,
    const at::Tensor& edges_proj_bf16,
    const at::Tensor& alpha_f32,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    double eps,
    bool edges_is_xbar,
    bool quantize_u_bf16,
    bool output_f32_uxnorm) {
  TORCH_CHECK(nodes_xbar_bf16.is_cuda() && edges_proj_bf16.is_cuda() && alpha_f32.is_cuda() &&
              nodes_256.is_cuda() && edges.is_cuda() && weight.is_cuda() && inv_rms.is_cuda());
  TORCH_CHECK(nodes_xbar_bf16.scalar_type() == at::kBFloat16 && edges_proj_bf16.scalar_type() == at::kBFloat16 &&
              alpha_f32.scalar_type() == at::kFloat && nodes_256.scalar_type() == at::kFloat &&
              edges.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
              inv_rms.scalar_type() == at::kFloat);

  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  TORCH_CHECK(nodes_256.dim() == 2 && nodes_256.size(1) == 256 && nodes_256.is_contiguous() &&
              edges.dim() == 2 && edges.size(1) == 256 && edges.is_contiguous() &&
              nodes_xbar_bf16.sizes() == nodes_256.sizes() && nodes_xbar_bf16.is_contiguous() &&
              edges_proj_bf16.sizes() == edges.sizes() && edges_proj_bf16.is_contiguous() &&
              alpha_f32.dim() == 1 && alpha_f32.size(0) == total_rows && alpha_f32.is_contiguous() &&
              weight.dim() == 1 && weight.size(0) == 256 && weight.is_contiguous() &&
              inv_rms.dim() == 1 && inv_rms.size(0) == total_rows && inv_rms.is_contiguous());

  const bool has_dn = dir_nodes_opt.has_value() && dir_nodes_opt->defined();
  const bool has_de = dir_edges_opt.has_value() && dir_edges_opt->defined();
  if (has_dn) {
    TORCH_CHECK(dir_nodes_opt->is_cuda() && dir_nodes_opt->scalar_type() == at::kFloat &&
                dir_nodes_opt->sizes() == nodes_256.sizes() && dir_nodes_opt->is_contiguous());
  }
  if (has_de) {
    TORCH_CHECK(dir_edges_opt->is_cuda() && dir_edges_opt->scalar_type() == at::kFloat &&
                dir_edges_opt->sizes() == edges.sizes() && dir_edges_opt->is_contiguous());
  }

  const int dev = nodes_256.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  if (total_rows == 0 || (!has_dn && !has_de)) {
    at::Tensor u_xnorm_f32 = output_f32_uxnorm
        ? at::zeros({total_rows, 256}, nodes_256.options())
        : at::empty({0, 256}, nodes_256.options());
    at::Tensor u_xnorm_bf16 = at::zeros({total_rows, 256}, nodes_256.options().dtype(at::kBFloat16));
    at::Tensor d_nodes = at::zeros({n_nodes, 256}, nodes_256.options());
    at::Tensor d_edges = at::zeros({n_edges, 256}, edges.options());
    at::Tensor d_gamma = at::zeros({256}, weight.options());
    return {u_xnorm_f32, u_xnorm_bf16, d_nodes, d_edges, d_gamma};
  }

  at::Tensor u_xnorm_f32 = output_f32_uxnorm
      ? at::empty({total_rows, 256}, nodes_256.options())
      : at::empty({0, 256}, nodes_256.options());
  at::Tensor u_xnorm_bf16 = at::empty({total_rows, 256}, nodes_256.options().dtype(at::kBFloat16));
  at::Tensor d_nodes = at::empty({n_nodes, 256}, nodes_256.options());
  at::Tensor d_edges = at::empty({n_edges, 256}, edges.options());

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((total_rows + 3) / 4)));
  void* pdgp = get_partials_scratch(dev, stream, parts, 256);

  void* pdn_in = has_dn ? dir_nodes_opt->data_ptr() : nullptr;
  void* pde_in = has_de ? dir_edges_opt->data_ptr() : nullptr;
  void* pnxbar = nodes_xbar_bf16.data_ptr();
  void* peproj = edges_proj_bf16.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pn = nodes_256.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  float eps_f = static_cast<float>(eps);
  void* puxf = output_f32_uxnorm ? u_xnorm_f32.data_ptr() : nullptr;
  void* puxb = u_xnorm_bf16.data_ptr();
  void* pdn = d_nodes.data_ptr();
  void* pde = d_edges.data_ptr();
  void* args[] = {&pdn_in, &pde_in, &pnxbar, &peproj, &pal, &pn, &pe, &pw, &pinv,
                  &nn, &tr, &eps_f, &puxf, &puxb, &pdn, &pde, &pdgp};
  CUfunction fn = dk.c_rms_split_b2_proj[edges_is_xbar ? 1 : 0][quantize_u_bf16 ? 1 : 0][output_f32_uxnorm ? 1 : 0];
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));

  at::Tensor d_gamma = reduce_dgamma_div_gamma_impl(dk, pdgp, weight, parts, nodes_256.options(), stream);
  return {u_xnorm_f32, u_xnorm_bf16, d_nodes, d_edges, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2_proj_bf16_only_op(
    const c10::optional<at::Tensor>& dir_nodes_opt,
    const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& nodes_xbar_bf16,
    const at::Tensor& edges_proj_bf16,
    const at::Tensor& alpha_f32,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    double eps,
    bool edges_is_xbar,
    bool quantize_u_bf16) {
  auto [unused_f32, u_xnorm_bf16, d_nodes, d_edges, d_gamma] = c_rms_split_b2_proj_bf16_op(
      dir_nodes_opt, dir_edges_opt, nodes_xbar_bf16, edges_proj_bf16, alpha_f32,
      nodes_256, edges, weight, inv_rms, eps, edges_is_xbar, quantize_u_bf16, false);
  return {u_xnorm_bf16, d_nodes, d_edges, d_gamma};
}


std::tuple<at::Tensor, at::Tensor, at::Tensor> gate_b2_bf16_up_dual_op(
    const at::Tensor& p_f32,
    const at::Tensor& dh_f32,
    const at::Tensor& u_p_bf16) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.dim() == 2
              && p_f32.size(1) == 1024 && p_f32.is_contiguous(), "p_f32 must be contiguous CUDA FP32 [R,1024]");
  TORCH_CHECK(dh_f32.is_cuda() && dh_f32.scalar_type() == at::kFloat && dh_f32.dim() == 2
              && dh_f32.size(0) == p_f32.size(0) && dh_f32.size(1) == 512 && dh_f32.is_contiguous(),
              "dh_f32 must be contiguous CUDA FP32 [R,512]");
  TORCH_CHECK(u_p_bf16.is_cuda() && u_p_bf16.scalar_type() == at::kBFloat16 && u_p_bf16.dim() == 2
              && u_p_bf16.sizes() == p_f32.sizes() && u_p_bf16.is_contiguous(),
              "u_p_bf16 must be contiguous CUDA BF16 [R,1024]");

  const int64_t rows = p_f32.size(0);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);

  at::Tensor u_h_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor u_h_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor d_p_b1_f32 = at::empty({rows, 1024}, p_f32.options());
  if (rows == 0) {
    return {u_h_f32, u_h_bf16, d_p_b1_f32};
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pup = u_p_bf16.data_ptr();
  void* puhf = u_h_f32.data_ptr();
  void* puhb = u_h_bf16.data_ptr();
  void* pdp = d_p_b1_f32.data_ptr();
  int r = static_cast<int>(rows);
  void* args[] = {&pp, &pdh, &pup, &puhf, &puhb, &pdp, &r};
  const unsigned int gx = static_cast<unsigned int>((rows + 3) / 4);
  CU_CHECK(cuLaunchKernel(dk.gate_b2_bf16_up_dual, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

TORCH_LIBRARY(rmsnorm_proj, m) {
  m.def("rms_res_b1_proj_bf16(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat_f32, Tensor dy_f32, bool save_xbar=False) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_b2_proj_bf16(Tensor x, Tensor gamma, Tensor rstd, Tensor alpha_f32, Tensor proj_saved_bf16, Tensor u_x, float eps=1e-6, bool saved_is_xbar=False, bool quantize_u_bf16=False, bool output_f32_uxhat=True) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_b2_proj_bf16_only(Tensor x, Tensor gamma, Tensor rstd, Tensor alpha_f32, Tensor proj_saved_bf16, Tensor u_x, float eps=1e-6, bool saved_is_xbar=False, bool quantize_u_bf16=False) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_proj_bf16(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? edges_skip, bool save_edges_xbar=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b2_proj_bf16(Tensor? dir_nodes, Tensor? dir_edges, Tensor nodes_xbar_bf16, Tensor edges_proj_bf16, Tensor alpha_f32, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, float eps=1e-6, bool edges_is_xbar=False, bool quantize_u_bf16=False, bool output_f32_uxnorm=True) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b2_proj_bf16_only(Tensor? dir_nodes, Tensor? dir_edges, Tensor nodes_xbar_bf16, Tensor edges_proj_bf16, Tensor alpha_f32, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, float eps=1e-6, bool edges_is_xbar=False, bool quantize_u_bf16=False) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("gate_b2_bf16_up_dual(Tensor p_f32, Tensor dh_f32, Tensor u_p_bf16) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(rmsnorm_proj, CUDA, m) {
  m.impl("rms_res_b1_proj_bf16", rms_res_b1_proj_bf16_op);
  m.impl("rms_b2_proj_bf16", rms_b2_proj_bf16_op);
  m.impl("rms_b2_proj_bf16_only", rms_b2_proj_bf16_only_op);
  m.impl("c_rms_split_b1_proj_bf16", c_rms_split_b1_proj_bf16_op);
  m.impl("c_rms_split_b2_proj_bf16", c_rms_split_b2_proj_bf16_op);
  m.impl("c_rms_split_b2_proj_bf16_only", c_rms_split_b2_proj_bf16_only_op);
  m.impl("gate_b2_bf16_up_dual", gate_b2_bf16_up_dual_op);
}

}  // namespace
