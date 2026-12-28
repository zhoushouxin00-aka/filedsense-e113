#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <utility>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts256 = 660;
constexpr int kMaxParts128 = 880;
constexpr int kMaxPartsMxfp8 = 440;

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

static inline bool pr25_ranges_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (a.device() != b.device()) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
  const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.numel()) * a.element_size();
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
  const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.numel()) * b.element_size();
  return (a0 < b1) && (b0 < a1);
}

static inline void check_f32_2d(
    const at::Tensor& t, int dev, int64_t exp_rows, int64_t exp_cols,
    const char* op_name, const char* arg_name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.scalar_type() == at::kFloat
              && t.dim() == 2 && t.is_contiguous()
              && (exp_rows < 0 || t.size(0) == exp_rows) && t.size(1) == exp_cols,
              op_name, ": ", arg_name, " must be contiguous CUDA float32 [",
              exp_rows, ", ", exp_cols, "] on device ", dev);
  TORCH_CHECK(t.numel() == 0 || ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0),
              op_name, ": ", arg_name, " must be 16-byte aligned for float4 access");
}

static inline void check_bf16_2d(
    const at::Tensor& t, int dev, int64_t exp_rows, int64_t exp_cols,
    const char* op_name, const char* arg_name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.scalar_type() == at::kBFloat16
              && t.dim() == 2 && t.is_contiguous()
              && (exp_rows < 0 || t.size(0) == exp_rows) && t.size(1) == exp_cols,
              op_name, ": ", arg_name, " must be contiguous CUDA bfloat16 [",
              exp_rows, ", ", exp_cols, "] on device ", dev);
  TORCH_CHECK(t.numel() == 0 || ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 7u) == 0),
              op_name, ": ", arg_name, " must be 8-byte aligned for uint2 access");
}

static inline void check_f32_1d(
    const at::Tensor& t, int dev, int64_t exp_len, bool align16,
    const char* op_name, const char* arg_name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.scalar_type() == at::kFloat
              && t.dim() == 1 && t.is_contiguous() && t.size(0) == exp_len,
              op_name, ": ", arg_name, " must be contiguous CUDA float32 [",
              exp_len, "] on device ", dev);
  if (align16) {
    TORCH_CHECK(t.numel() == 0 || ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0),
                op_name, ": ", arg_name, " must be 16-byte aligned for float4 access");
  }
}

struct DeviceKernels {
  std::atomic<bool> loaded{false};
  CUmodule mod = nullptr;
  // Exact w256 fast-path kernels (100% untouched)
  CUfunction rms_join_fwd = nullptr;
  CUfunction rms_split_b1_dual = nullptr;
  CUfunction rms_split_b1_save_all = nullptr;
  CUfunction rms_split_b1_dgamma_dual = nullptr;
  CUfunction rms_split_b1_dgamma_dual_eprior = nullptr;
  CUfunction rms_split_b2_dual = nullptr;
  CUfunction join_rows_colsum = nullptr;
  CUfunction cast_colsum = nullptr;
  CUfunction split_raw_out_b2 = nullptr;
  CUfunction reduce_partials = nullptr;
  // Generalized width-D kernels (any D % 4 == 0; MXFP8 for D % 128 == 0)
  CUfunction rms_join_fwd_gen = nullptr;
  CUfunction rms_split_b1_dual_gen = nullptr;
  CUfunction rms_split_b1_save_all_gen = nullptr;
  CUfunction rms_split_b1_dgamma_dual_gen = nullptr;
  CUfunction rms_split_b1_dgamma_dual_eprior_gen = nullptr;
  CUfunction rms_split_b2_dual_gen = nullptr;
  CUfunction join_rows_colsum_gen = nullptr;
  CUfunction split_raw_out_b2_gen = nullptr;
  CUfunction join_rows_gen = nullptr;
  CUfunction bias_split_edge_res_gen = nullptr;
  CUfunction rms_split_b1_proj_gen = nullptr;
  CUfunction rms_split_b2_proj_gen_uF32_dual = nullptr;
  CUfunction rms_split_b2_proj_gen_uF32_bf16 = nullptr;
  CUfunction rms_split_b2_proj_gen_uBF16_dual = nullptr;
  CUfunction rms_split_b2_proj_gen_uBF16_bf16 = nullptr;
  CUfunction rms_split_fwd_mxfp8_gen = nullptr;
  CUfunction rms_split_b2_proj_mxfp8_gen_uF32 = nullptr;
  CUfunction rms_split_b2_proj_mxfp8_gen_uBF16 = nullptr;
};

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;

const DeviceKernels& get_kernels(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels[dev].loaded.load(std::memory_order_acquire)) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels[dev].loaded.load(std::memory_order_relaxed)) return g_kernels[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels& dk = g_kernels[dev];
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  CU_CHECK(cuModuleGetFunction(&dk.rms_join_fwd, dk.mod, "c_rms_join_fwd_f32_and_bf16_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_dual, dk.mod, "c_rms_split_b1_f32_dual_nodes_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_save_all, dk.mod, "c_rms_split_b1_f32_save_all_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_dgamma_dual, dk.mod, "c_rms_split_b1_with_dgamma_dual_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_dgamma_dual_eprior, dk.mod, "c_rms_split_b1_with_dgamma_dual_opt_eprior_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_dual, dk.mod, "c_rms_split_b2_f32_dual_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.join_rows_colsum, dk.mod, "c_join_rows_w256_f32_bf16_colsum_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_colsum, dk.mod, "c_cast_colsum_f32_bf16_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.split_raw_out_b2, dk.mod, "c_split_raw_out_b2_w256_opt_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_partials, dk.mod, "reduce_partials_f32_opt_kernel"));

  CU_CHECK(cuModuleGetFunction(&dk.rms_join_fwd_gen, dk.mod, "c_rms_join_fwd_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_dual_gen, dk.mod, "c_rms_split_b1_f32_dual_nodes_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_save_all_gen, dk.mod, "c_rms_split_b1_f32_save_all_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_dgamma_dual_gen, dk.mod, "c_rms_split_b1_with_dgamma_dual_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_dgamma_dual_eprior_gen, dk.mod, "c_rms_split_b1_with_dgamma_dual_eprior_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_dual_gen, dk.mod, "c_rms_split_b2_f32_dual_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.join_rows_colsum_gen, dk.mod, "c_join_rows_f32_bf16_colsum_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.split_raw_out_b2_gen, dk.mod, "c_split_raw_out_b2_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.join_rows_gen, dk.mod, "c_join_rows_f32_and_bf16_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.bias_split_edge_res_gen, dk.mod, "c_bias_split_edge_residual_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b1_proj_gen, dk.mod, "c_rms_split_b1_proj_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_proj_gen_uF32_dual, dk.mod, "c_rms_split_b2_proj_gen_uF32_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_proj_gen_uF32_bf16, dk.mod, "c_rms_split_b2_proj_gen_uF32_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_proj_gen_uBF16_dual, dk.mod, "c_rms_split_b2_proj_gen_uBF16_dual_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_proj_gen_uBF16_bf16, dk.mod, "c_rms_split_b2_proj_gen_uBF16_bf16out_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_fwd_mxfp8_gen, dk.mod, "c_rms_split_fwd_mxfp8_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_proj_mxfp8_gen_uF32, dk.mod, "c_rms_split_b2_proj_mxfp8_gen_uF32_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_split_b2_proj_mxfp8_gen_uBF16, dk.mod, "c_rms_split_b2_proj_mxfp8_gen_uBF16_kernel"));

  for (CUfunction fn : {
           dk.rms_split_b1_dgamma_dual_gen, dk.rms_split_b1_dgamma_dual_eprior_gen,
           dk.rms_split_b2_dual_gen, dk.rms_split_b2_proj_gen_uF32_dual,
           dk.rms_split_b2_proj_gen_uF32_bf16, dk.rms_split_b2_proj_gen_uBF16_dual,
           dk.rms_split_b2_proj_gen_uBF16_bf16, dk.rms_split_b2_proj_mxfp8_gen_uF32,
           dk.rms_split_b2_proj_mxfp8_gen_uBF16}) {
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
  }

  dk.loaded.store(true, std::memory_order_release);
  return dk;
}

// P0-4 & P1-4: Owning per-call CUDA-caching-allocator scratch tensor.
// 100% CUDA Graph capture-safe (graph owns its pool allocation) & concurrent-call-safe!
at::Tensor alloc_scratch_f32(int dev, int64_t num_floats) {
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  return at::empty({std::max<int64_t>(num_floats, 1)}, opts);
}

at::Tensor reduce_partials(
    const DeviceKernels& dk, void* partials_ptr, int parts, int width,
    const at::TensorOptions& opts, CUstream stream) {
  const int vec_cols = width / 4;
  at::Tensor out = at::empty({width}, opts.dtype(at::kFloat));
  void* pp = partials_ptr;
  void* po = out.data_ptr();
  int pi = parts, vci = vec_cols;
  void* args[] = {&pp, &po, &pi, &vci};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 7) / 8);
  CU_CHECK(cuLaunchKernel(dk.reduce_partials, gx, 1, 1, 8, 32, 1, 0, stream, args, nullptr));
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_join_fwd_f32_and_bf16_opt_op(
    const at::Tensor& nodes_d, const at::Tensor& edges, const at::Tensor& weight, double eps) {
  constexpr const char* kOp = "c_rms_join_fwd_f32_and_bf16_opt";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  check_f32_2d(nodes_d, dev, -1, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  const int64_t n_nodes = nodes_d.size(0);
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor out_f32 = at::empty({total_rows, width}, f32_opt);
  at::Tensor out_bf16 = at::empty({total_rows, width}, f32_opt.dtype(at::kBFloat16));
  at::Tensor inv_rms = at::empty({total_rows}, f32_opt);
  if (total_rows == 0) return {out_f32, out_bf16, inv_rms};

  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pof = out_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  void* pinv = inv_rms.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  float eps_f = static_cast<float>(eps);
  const unsigned int gx = static_cast<unsigned int>((total_rows + 3) / 4);
  if (width == 256) {
    void* args[] = {&pn, &pe, &pw, &pof, &pob, &pinv, &nn, &tr, &eps_f};
    CU_CHECK(cuLaunchKernel(dk.rms_join_fwd, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    int vc = static_cast<int>(width / 4);
    void* args[] = {&pn, &pe, &pw, &pof, &pob, &pinv, &nn, &tr, &vc, &eps_f};
    CU_CHECK(cuLaunchKernel(dk.rms_join_fwd_gen, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  }
  return {out_f32, out_bf16, inv_rms};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_f32_dual_nodes_opt_op(
    const at::Tensor& grad_x_norm, const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& edges_skip_opt, bool save_dxnorm_bf16) {
  constexpr const char* kOp = "c_rms_split_b1_f32_dual_nodes_opt";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_f32_2d(grad_x_norm, dev, total_rows, width, kOp, "grad_x_norm");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");
  const bool has_skip = edges_skip_opt.has_value() && edges_skip_opt->defined();
  if (has_skip) check_f32_2d(*edges_skip_opt, dev, n_edges, width, kOp, "edges_skip");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor d_nodes = at::empty({n_nodes, width}, f32_opt);
  at::Tensor d_nodes_bf16 = at::empty({n_nodes, width}, f32_opt.dtype(at::kBFloat16));
  at::Tensor d_edges = at::empty({n_edges, width}, f32_opt);
  at::Tensor grad_bf16 = save_dxnorm_bf16
      ? at::empty({total_rows, width}, f32_opt.dtype(at::kBFloat16))
      : at::empty({0, width}, f32_opt.dtype(at::kBFloat16));
  if (total_rows == 0) return {d_nodes, d_nodes_bf16, d_edges, grad_bf16};

  void* pg = grad_x_norm.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  void* pskip = has_skip ? edges_skip_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* pdn = d_nodes.data_ptr();
  void* pdnb = d_nodes_bf16.data_ptr();
  void* pde = d_edges.data_ptr();
  const unsigned int gx = static_cast<unsigned int>((total_rows + 3) / 4);
  if (width == 256) {
    if (save_dxnorm_bf16) {
      void* pgb = grad_bf16.data_ptr();
      void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pskip, &nn, &tr, &pdn, &pdnb, &pde, &pgb};
      CU_CHECK(cuLaunchKernel(dk.rms_split_b1_save_all, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pskip, &nn, &tr, &pdn, &pdnb, &pde};
      CU_CHECK(cuLaunchKernel(dk.rms_split_b1_dual, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    }
  } else {
    int vc = static_cast<int>(width / 4);
    if (save_dxnorm_bf16) {
      void* pgb = grad_bf16.data_ptr();
      void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pskip, &nn, &tr, &vc, &pdn, &pdnb, &pde, &pgb};
      CU_CHECK(cuLaunchKernel(dk.rms_split_b1_save_all_gen, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pskip, &nn, &tr, &vc, &pdn, &pdnb, &pde};
      CU_CHECK(cuLaunchKernel(dk.rms_split_b1_dual_gen, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    }
  }
  return {d_nodes, d_nodes_bf16, d_edges, grad_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_with_dgamma_dual_opt_op(
    const at::Tensor& grad_x_norm, const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& nodes_add_opt, const c10::optional<at::Tensor>& edges_add_opt) {
  constexpr const char* kOp = "c_rms_split_b1_with_dgamma_dual_opt";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 2048, kOp, ": invalid width ", width);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_f32_2d(grad_x_norm, dev, total_rows, width, kOp, "grad_x_norm");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");
  const bool has_na = nodes_add_opt.has_value() && nodes_add_opt->defined();
  const bool has_ea = edges_add_opt.has_value() && edges_add_opt->defined();
  if (has_na) check_f32_2d(*nodes_add_opt, dev, n_nodes, width, kOp, "nodes_add");
  if (has_ea) check_f32_2d(*edges_add_opt, dev, n_edges, width, kOp, "edges_add");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor d_nodes = at::empty({n_nodes, width}, f32_opt);
  at::Tensor d_nodes_bf16 = at::empty({n_nodes, width}, f32_opt.dtype(at::kBFloat16));
  at::Tensor d_edges = at::empty({n_edges, width}, f32_opt);
  if (total_rows == 0) {
    return {d_nodes, d_nodes_bf16, d_edges, at::zeros({width}, f32_opt), at::zeros({width}, f32_opt)};
  }

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((total_rows + 3) / 4)));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * width * 2);
  float* scratch = scratch_buf.data_ptr<float>();
  void* pdgp = scratch;
  void* pdbp = scratch + static_cast<int64_t>(parts) * width;

  void* pg = grad_x_norm.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  void* pna = has_na ? nodes_add_opt->data_ptr() : nullptr;
  void* pea = has_ea ? edges_add_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* pdn = d_nodes.data_ptr();
  void* pdnb = d_nodes_bf16.data_ptr();
  void* pde = d_edges.data_ptr();
  if (width == 256) {
    void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pna, &pea, &nn, &tr, &pdn, &pdnb, &pde, &pdgp, &pdbp};
    CU_CHECK(cuLaunchKernel(dk.rms_split_b1_dgamma_dual, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    int vc = static_cast<int>(width / 4);
    unsigned int smem = static_cast<unsigned int>(8 * vc * sizeof(float) * 4);
    void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pna, &pea, &nn, &tr, &vc, &pdn, &pdnb, &pde, &pdgp, &pdbp};
    CU_CHECK(cuLaunchKernel(dk.rms_split_b1_dgamma_dual_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem, stream, args, nullptr));
  }
  at::Tensor d_gamma = reduce_partials(dk, pdgp, parts, static_cast<int>(width), f32_opt, stream);
  at::Tensor db_con = reduce_partials(dk, pdbp, parts, static_cast<int>(width), f32_opt, stream);
  return {d_nodes, d_nodes_bf16, d_edges, d_gamma, db_con};
}

// P0-1: Full hardening preserved across BOTH width==256 AND generalized widths!
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_with_dgamma_dual_opt_eprior_op(
    const at::Tensor& grad_x_norm, const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& nodes_add_opt, const c10::optional<at::Tensor>& edges_add_opt,
    at::Tensor d_edges_prior) {
  constexpr const char* kOp = "c_rms_split_b1_with_dgamma_dual_opt_eprior";
  TORCH_CHECK(grad_x_norm.is_cuda() && nodes_d.is_cuda() && edges.is_cuda()
              && weight.is_cuda() && inv_rms.is_cuda() && d_edges_prior.is_cuda(),
              kOp, ": all operands must be CUDA tensors");
  TORCH_CHECK(nodes_d.dim() == 2, kOp, ": nodes must be 2D");
  const int dev = grad_x_norm.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 2048, kOp, ": invalid width ", width);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_f32_2d(grad_x_norm, dev, total_rows, width, kOp, "grad_x_norm");
  check_f32_2d(d_edges_prior, dev, n_edges, width, kOp, "d_edges_prior");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");

  const bool has_na = nodes_add_opt.has_value() && nodes_add_opt->defined();
  const bool has_ea = edges_add_opt.has_value() && edges_add_opt->defined();
  if (has_na) check_f32_2d(*nodes_add_opt, dev, n_nodes, width, kOp, "nodes_add");
  if (has_ea) check_f32_2d(*edges_add_opt, dev, n_edges, width, kOp, "edges_add");

  if (total_rows > 0) {
    TORCH_CHECK(!pr25_ranges_overlap(d_edges_prior, grad_x_norm)
                && !pr25_ranges_overlap(d_edges_prior, nodes_d)
                && !pr25_ranges_overlap(d_edges_prior, edges)
                && !pr25_ranges_overlap(d_edges_prior, weight)
                && !pr25_ranges_overlap(d_edges_prior, inv_rms)
                && (!has_na || !pr25_ranges_overlap(d_edges_prior, *nodes_add_opt))
                && (!has_ea || !pr25_ranges_overlap(d_edges_prior, *edges_add_opt)),
                kOp, ": d_edges_prior must not overlap input operands");
  }

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor d_nodes = at::empty({n_nodes, width}, f32_opt);
  at::Tensor d_nodes_bf16 = at::empty({n_nodes, width}, f32_opt.dtype(at::kBFloat16));
  if (total_rows == 0) {
    return {d_nodes, d_nodes_bf16, d_edges_prior, at::zeros({width}, f32_opt), at::zeros({width}, f32_opt)};
  }

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((total_rows + 3) / 4)));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * width * 2);
  float* scratch = scratch_buf.data_ptr<float>();
  void* pdgp = scratch;
  void* pdbp = scratch + static_cast<int64_t>(parts) * width;

  void* pg = grad_x_norm.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  void* pna = has_na ? nodes_add_opt->data_ptr() : nullptr;
  void* pea = has_ea ? edges_add_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* pdn = d_nodes.data_ptr();
  void* pdnb = d_nodes_bf16.data_ptr();
  void* pde = d_edges_prior.data_ptr();
  if (width == 256) {
    void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pna, &pea, &nn, &tr, &pdn, &pdnb, &pde, &pdgp, &pdbp};
    CU_CHECK(cuLaunchKernel(dk.rms_split_b1_dgamma_dual_eprior, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    int vc = static_cast<int>(width / 4);
    unsigned int smem = static_cast<unsigned int>(8 * vc * sizeof(float) * 4);
    void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pna, &pea, &nn, &tr, &vc, &pdn, &pdnb, &pde, &pdgp, &pdbp};
    CU_CHECK(cuLaunchKernel(dk.rms_split_b1_dgamma_dual_eprior_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem, stream, args, nullptr));
  }
  at::Tensor d_gamma = reduce_partials(dk, pdgp, parts, static_cast<int>(width), f32_opt, stream);
  at::Tensor db_con = reduce_partials(dk, pdbp, parts, static_cast<int>(width), f32_opt, stream);
  return {d_nodes, d_nodes_bf16, d_edges_prior, d_gamma, db_con};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2_f32_dual_opt_op(
    const c10::optional<at::Tensor>& dir_nodes_opt, const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& dx_norm, const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms) {
  constexpr const char* kOp = "c_rms_split_b2_f32_dual_opt";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_f32_2d(dx_norm, dev, total_rows, width, kOp, "dx_norm");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");
  const bool has_dn = dir_nodes_opt.has_value() && dir_nodes_opt->defined();
  const bool has_de = dir_edges_opt.has_value() && dir_edges_opt->defined();
  if (has_dn) check_f32_2d(*dir_nodes_opt, dev, n_nodes, width, kOp, "dir_nodes");
  if (has_de) check_f32_2d(*dir_edges_opt, dev, n_edges, width, kOp, "dir_edges");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor u_xnorm_f32 = at::empty({total_rows, width}, f32_opt);
  at::Tensor u_xnorm_bf16 = at::empty({total_rows, width}, f32_opt.dtype(at::kBFloat16));
  at::Tensor d_nodes = at::empty({n_nodes, width}, f32_opt);
  at::Tensor d_edges = at::empty({n_edges, width}, f32_opt);
  if (total_rows == 0) {
    return {u_xnorm_f32, u_xnorm_bf16, d_nodes, d_edges, at::zeros({width}, f32_opt)};
  }

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((total_rows + 3) / 4)));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * width);
  void* pdgp = scratch_buf.data_ptr();

  void* pdn_in = has_dn ? dir_nodes_opt->data_ptr() : nullptr;
  void* pde_in = has_de ? dir_edges_opt->data_ptr() : nullptr;
  void* pdxn = dx_norm.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* puxf = u_xnorm_f32.data_ptr();
  void* puxb = u_xnorm_bf16.data_ptr();
  void* pdn = d_nodes.data_ptr();
  void* pde = d_edges.data_ptr();
  if (width == 256) {
    void* args[] = {&pdn_in, &pde_in, &pdxn, &pn, &pe, &pw, &pinv, &nn, &tr, &puxf, &puxb, &pdn, &pde, &pdgp};
    CU_CHECK(cuLaunchKernel(dk.rms_split_b2_dual, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    int vc = static_cast<int>(width / 4);
    unsigned int smem = static_cast<unsigned int>(4 * vc * sizeof(float) * 4);
    void* args[] = {&pdn_in, &pde_in, &pdxn, &pn, &pe, &pw, &pinv, &nn, &tr, &vc, &puxf, &puxb, &pdn, &pde, &pdgp};
    CU_CHECK(cuLaunchKernel(dk.rms_split_b2_dual_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem, stream, args, nullptr));
  }
  at::Tensor d_gamma = reduce_partials(dk, pdgp, parts, static_cast<int>(width), f32_opt, stream);
  return {u_xnorm_f32, u_xnorm_bf16, d_nodes, d_edges, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_join_rows_w256_f32_bf16_colsum_opt_op(
    const c10::optional<at::Tensor>& nodes_opt, const c10::optional<at::Tensor>& edges_opt,
    int64_t n_nodes, int64_t n_edges) {
  constexpr const char* kOp = "c_join_rows_w256_f32_bf16_colsum_opt";
  const bool has_n = nodes_opt.has_value() && nodes_opt->defined();
  const bool has_e = edges_opt.has_value() && edges_opt->defined();
  TORCH_CHECK(has_n || has_e, kOp, ": at least one of nodes or edges must be defined");
  TORCH_CHECK(n_nodes >= 0 && n_edges >= 0 && n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes,
              kOp, ": invalid n_nodes/n_edges");
  const at::Tensor& ref = has_n ? *nodes_opt : *edges_opt;
  TORCH_CHECK(ref.is_cuda() && ref.dim() == 2, kOp, ": operand must be 2D CUDA tensor");
  const int dev = ref.get_device();
  const int64_t width = ref.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  if (has_n) check_f32_2d(*nodes_opt, dev, n_nodes, width, kOp, "nodes");
  if (has_e) check_f32_2d(*edges_opt, dev, n_edges, width, kOp, "edges");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  const int64_t total_rows = n_nodes + n_edges;
  at::Tensor out_f32 = at::empty({total_rows, width}, f32_opt);
  at::Tensor out_bf16 = at::empty({total_rows, width}, f32_opt.dtype(at::kBFloat16));
  if (total_rows == 0) return {out_f32, out_bf16, at::zeros({width}, f32_opt)};

  const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((total_rows + 3) / 4)));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * width);
  void* pcp = scratch_buf.data_ptr();

  void* pn = has_n ? nodes_opt->data_ptr() : nullptr;
  void* pe = has_e ? edges_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* pof = out_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  if (width == 256) {
    void* args[] = {&pn, &pe, &nn, &tr, &pof, &pob, &pcp};
    CU_CHECK(cuLaunchKernel(dk.join_rows_colsum, static_cast<unsigned int>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  } else {
    int vc = static_cast<int>(width / 4);
    void* args[] = {&pn, &pe, &nn, &tr, &vc, &pof, &pob, &pcp};
    CU_CHECK(cuLaunchKernel(dk.join_rows_colsum_gen, static_cast<unsigned int>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  }
  at::Tensor colsum = reduce_partials(dk, pcp, parts, static_cast<int>(width), f32_opt, stream);
  return {out_f32, out_bf16, colsum};
}

std::tuple<at::Tensor, at::Tensor> c_cast_colsum_f32_bf16_opt_op(const at::Tensor& src) {
  constexpr const char* kOp = "c_cast_colsum_f32_bf16_opt";
  TORCH_CHECK(src.is_cuda() && src.dim() == 2, kOp, ": src must be 2D CUDA tensor");
  const int dev = src.get_device();
  const int64_t rows = src.size(0);
  const int64_t width = src.size(1);
  TORCH_CHECK(rows <= INT_MAX && width > 0 && (width % 4) == 0 && width <= 65536, kOp, ": invalid shape");
  check_f32_2d(src, dev, rows, width, kOp, "src");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor out_bf16 = at::empty({rows, width}, f32_opt.dtype(at::kBFloat16));
  if (rows == 0) return {out_bf16, at::zeros({width}, f32_opt)};

  const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * width);
  void* pp = scratch_buf.data_ptr();

  void* pin = src.data_ptr();
  void* pob = out_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  int vec_cols = static_cast<int>(width / 4);
  void* args[] = {&pin, &pob, &pp, &rows_i, &vec_cols};
  CU_CHECK(cuLaunchKernel(dk.cast_colsum, static_cast<unsigned int>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));

  at::Tensor colsum = reduce_partials(dk, pp, parts, static_cast<int>(width), f32_opt, stream);
  return {out_bf16, colsum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_split_raw_out_b2_w256_opt_op(
    const at::Tensor& u_raw_out, const c10::optional<at::Tensor>& u_edges_opt,
    int64_t n_nodes, bool needs_de) {
  constexpr const char* kOp = "c_split_raw_out_b2_w256_opt";
  TORCH_CHECK(u_raw_out.is_cuda() && u_raw_out.dim() == 2, kOp, ": u_raw_out must be 2D CUDA tensor");
  const int dev = u_raw_out.get_device();
  const int64_t total_rows = u_raw_out.size(0);
  const int64_t width = u_raw_out.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  TORCH_CHECK(n_nodes >= 0 && n_nodes <= total_rows && total_rows <= INT_MAX, kOp, ": invalid n_nodes/total_rows");
  check_f32_2d(u_raw_out, dev, total_rows, width, kOp, "u_raw_out");
  const int64_t n_edges = total_rows - n_nodes;
  const bool has_ue = u_edges_opt.has_value() && u_edges_opt->defined();
  if (has_ue) check_f32_2d(*u_edges_opt, dev, n_edges, width, kOp, "u_edges");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor u_nd_f32 = at::empty({n_nodes, width}, f32_opt);
  at::Tensor u_nd_bf16 = at::empty({n_nodes, width}, f32_opt.dtype(at::kBFloat16));
  at::Tensor d_de = needs_de ? at::empty({n_edges, width}, f32_opt) : at::empty({0, width}, f32_opt);
  if (total_rows == 0) return {u_nd_f32, u_nd_bf16, d_de};

  void* pur = u_raw_out.data_ptr();
  void* pue = has_ue ? u_edges_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* punf = u_nd_f32.data_ptr();
  void* punb = u_nd_bf16.data_ptr();
  void* pdde = needs_de ? d_de.data_ptr() : nullptr;
  const unsigned int gx = static_cast<unsigned int>((total_rows + 3) / 4);
  if (width == 256) {
    void* args[] = {&pur, &pue, &nn, &tr, &punf, &punb, &pdde};
    CU_CHECK(cuLaunchKernel(dk.split_raw_out_b2, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int vc = static_cast<int>(width / 4);
    void* args[] = {&pur, &pue, &nn, &tr, &vc, &punf, &punb, &pdde};
    CU_CHECK(cuLaunchKernel(dk.split_raw_out_b2_gen, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {u_nd_f32, u_nd_bf16, d_de};
}

// =============================================================================
// New Generalized Multi-Scale Attention Epilogue Ops (Full P0-2 Validation)
// =============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_fwd_mxfp8_gen_op(
    const at::Tensor& nodes_d, const at::Tensor& edges, const at::Tensor& weight, double eps) {
  constexpr const char* kOp = "c_rms_split_fwd_mxfp8_gen";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t D = nodes_d.size(1);
  TORCH_CHECK(D > 0 && (D % 128) == 0 && D <= 4096, kOp, ": requires D % 128 == 0 and D <= 4096, got ", D);
  check_f32_2d(nodes_d, dev, -1, D, kOp, "nodes");
  check_f32_2d(edges, dev, -1, D, kOp, "edges");
  check_f32_1d(weight, dev, D, true, kOp, "weight");
  const int64_t n_nodes = nodes_d.size(0);
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX - 64 && n_edges <= (INT_MAX - 64) - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  const int64_t Kp = (total_rows + 63) & ~63LL;

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto opts_u8 = opts_f32.dtype(at::kByte);

  at::Tensor out_f32 = at::empty({total_rows, D}, opts_f32);
  at::Tensor out_fp8 = at::empty({Kp / 64, D, 64}, opts_u8);
  at::Tensor out_sf  = at::empty({Kp / 32, D}, opts_u8);
  at::Tensor inv_rms = at::empty({total_rows}, opts_f32);
  if (total_rows == 0) return {out_f32, out_fp8, out_sf, inv_rms};

  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pof = out_f32.data_ptr();
  void* pfp8 = out_fp8.data_ptr();
  void* psf = out_sf.data_ptr();
  void* pinv = inv_rms.data_ptr();
  float eps_f = static_cast<float>(eps);
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  int Di = static_cast<int>(D);
  const unsigned int gx = static_cast<unsigned int>(Kp / 64);
  void* args[] = {&pn, &pe, &pw, &pof, &pfp8, &psf, &pinv, &eps_f, &nn, &tr, &Di};
  CU_CHECK(cuLaunchKernel(dk.rms_split_fwd_mxfp8_gen, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {out_f32, out_fp8, out_sf, inv_rms};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_proj_gen_op(
    const at::Tensor& grad_x_norm, const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& edges_skip_opt) {
  constexpr const char* kOp = "c_rms_split_b1_proj_gen";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_f32_2d(grad_x_norm, dev, total_rows, width, kOp, "grad_x_norm");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");
  const bool has_skip = edges_skip_opt.has_value() && edges_skip_opt->defined();
  if (has_skip) check_f32_2d(*edges_skip_opt, dev, n_edges, width, kOp, "edges_skip");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);

  at::Tensor d_nodes = at::empty({n_nodes, width}, opts_f32);
  at::Tensor d_nodes_bf16 = at::empty({n_nodes, width}, opts_bf16);
  at::Tensor d_edges = at::empty({n_edges, width}, opts_f32);
  at::Tensor dx_norm_bf16 = at::empty({total_rows, width}, opts_bf16);
  at::Tensor alpha_f32 = at::empty({total_rows}, opts_f32);
  if (total_rows == 0) return {d_nodes, d_nodes_bf16, d_edges, dx_norm_bf16, alpha_f32};

  void* pg = grad_x_norm.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  void* pskip = has_skip ? edges_skip_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  int vc = static_cast<int>(width / 4);
  void* pdn = d_nodes.data_ptr();
  void* pdnb = d_nodes_bf16.data_ptr();
  void* pde = d_edges.data_ptr();
  void* pdxb = dx_norm_bf16.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* args[] = {&pg, &pn, &pe, &pw, &pinv, &pskip, &nn, &tr, &vc, &pdn, &pdnb, &pde, &pdxb, &pal};
  CU_CHECK(cuLaunchKernel(dk.rms_split_b1_proj_gen, static_cast<unsigned int>((total_rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  return {d_nodes, d_nodes_bf16, d_edges, dx_norm_bf16, alpha_f32};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2_proj_gen_op(
    const c10::optional<at::Tensor>& dir_nodes_opt, const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& dx_norm_bf16, const at::Tensor& alpha_f32,
    const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms,
    double eps, bool quantize_u_bf16, bool output_f32_uxnorm) {
  constexpr const char* kOp = "c_rms_split_b2_proj_gen";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t width = nodes_d.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, width, kOp, "nodes");
  check_f32_2d(edges, dev, -1, width, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_bf16_2d(dx_norm_bf16, dev, total_rows, width, kOp, "dx_norm_bf16");
  check_f32_1d(alpha_f32, dev, total_rows, false, kOp, "alpha_f32");
  check_f32_1d(weight, dev, width, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");
  const bool has_dn = dir_nodes_opt.has_value() && dir_nodes_opt->defined();
  const bool has_de = dir_edges_opt.has_value() && dir_edges_opt->defined();
  if (has_dn) check_f32_2d(*dir_nodes_opt, dev, n_nodes, width, kOp, "dir_nodes");
  if (has_de) check_f32_2d(*dir_edges_opt, dev, n_edges, width, kOp, "dir_edges");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);

  at::Tensor u_xnorm_f32 = output_f32_uxnorm ? at::empty({total_rows, width}, opts_f32) : at::empty({0, width}, opts_f32);
  at::Tensor u_xnorm_bf16 = at::empty({total_rows, width}, opts_bf16);
  at::Tensor d_nodes = at::empty({n_nodes, width}, opts_f32);
  at::Tensor d_edges = at::empty({n_edges, width}, opts_f32);
  if (total_rows == 0) return {u_xnorm_f32, u_xnorm_bf16, d_nodes, d_edges, at::zeros({width}, opts_f32)};

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((total_rows + 3) / 4)));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * width);
  void* pdgp = scratch_buf.data_ptr();

  void* pdn_in = has_dn ? dir_nodes_opt->data_ptr() : nullptr;
  void* pde_in = has_de ? dir_edges_opt->data_ptr() : nullptr;
  void* pdxb = dx_norm_bf16.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  int vc = static_cast<int>(width / 4);
  float eps_f = static_cast<float>(eps);
  void* puxf = output_f32_uxnorm ? u_xnorm_f32.data_ptr() : nullptr;
  void* puxb = u_xnorm_bf16.data_ptr();
  void* pdn = d_nodes.data_ptr();
  void* pde = d_edges.data_ptr();
  unsigned int smem = static_cast<unsigned int>(4 * vc * sizeof(float) * 4);
  CUfunction fn = quantize_u_bf16
      ? (output_f32_uxnorm ? dk.rms_split_b2_proj_gen_uBF16_dual : dk.rms_split_b2_proj_gen_uBF16_bf16)
      : (output_f32_uxnorm ? dk.rms_split_b2_proj_gen_uF32_dual : dk.rms_split_b2_proj_gen_uF32_bf16);
  void* args[] = {&pdn_in, &pde_in, &pdxb, &pal, &pn, &pe, &pw, &pinv, &nn, &tr, &vc, &eps_f, &puxf, &puxb, &pdn, &pde, &pdgp};
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem, stream, args, nullptr));
  at::Tensor d_gamma = reduce_partials(dk, pdgp, parts, static_cast<int>(width), opts_f32, stream);
  return {u_xnorm_f32, u_xnorm_bf16, d_nodes, d_edges, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2_proj_mxfp8_gen_op(
    const c10::optional<at::Tensor>& dir_nodes_opt, const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& dx_norm_bf16, const at::Tensor& alpha_f32,
    const at::Tensor& nodes_d, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms,
    double eps, bool quantize_u_bf16) {
  constexpr const char* kOp = "c_rms_split_b2_proj_mxfp8_gen";
  TORCH_CHECK(nodes_d.is_cuda() && nodes_d.dim() == 2, kOp, ": nodes must be 2D CUDA tensor");
  const int dev = nodes_d.get_device();
  const int64_t D = nodes_d.size(1);
  TORCH_CHECK(D > 0 && (D % 128) == 0 && D <= 2048, kOp, ": requires D % 128 == 0 and D <= 2048, got ", D);
  const int64_t n_nodes = nodes_d.size(0);
  check_f32_2d(nodes_d, dev, n_nodes, D, kOp, "nodes");
  check_f32_2d(edges, dev, -1, D, kOp, "edges");
  const int64_t n_edges = edges.size(0);
  TORCH_CHECK(n_nodes <= INT_MAX - 64 && n_edges <= (INT_MAX - 64) - n_nodes, kOp, ": total_rows overflow");
  const int64_t total_rows = n_nodes + n_edges;
  check_bf16_2d(dx_norm_bf16, dev, total_rows, D, kOp, "dx_norm_bf16");
  check_f32_1d(alpha_f32, dev, total_rows, false, kOp, "alpha_f32");
  check_f32_1d(weight, dev, D, true, kOp, "weight");
  check_f32_1d(inv_rms, dev, total_rows, false, kOp, "inv_rms");
  const bool has_dn = dir_nodes_opt.has_value() && dir_nodes_opt->defined();
  const bool has_de = dir_edges_opt.has_value() && dir_edges_opt->defined();
  if (has_dn) check_f32_2d(*dir_nodes_opt, dev, n_nodes, D, kOp, "dir_nodes");
  if (has_de) check_f32_2d(*dir_edges_opt, dev, n_edges, D, kOp, "dir_edges");

  const int64_t Kp = (total_rows + 63) & ~63LL;
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);
  auto opts_u8 = opts_f32.dtype(at::kByte);

  at::Tensor u_xnorm_bf16 = at::empty({total_rows, D}, opts_bf16);
  at::Tensor u_xnorm_fp8 = at::empty({Kp / 64, D, 64}, opts_u8);
  at::Tensor u_xnorm_sf  = at::empty({Kp / 32, D}, opts_u8);
  at::Tensor d_nodes = at::empty({n_nodes, D}, opts_f32);
  at::Tensor d_edges = at::empty({n_edges, D}, opts_f32);
  if (total_rows == 0) return {u_xnorm_bf16, u_xnorm_fp8, u_xnorm_sf, d_nodes, d_edges, at::zeros({D}, opts_f32)};

  const int k_tiles = static_cast<int>(Kp / 64);
  const int parts = std::max(1, std::min(kMaxPartsMxfp8, k_tiles));
  at::Tensor scratch_buf = alloc_scratch_f32(dev, static_cast<int64_t>(parts) * D);
  void* pdgp = scratch_buf.data_ptr();

  void* pdn_in = has_dn ? dir_nodes_opt->data_ptr() : nullptr;
  void* pde_in = has_de ? dir_edges_opt->data_ptr() : nullptr;
  void* pdxb = dx_norm_bf16.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pn = nodes_d.data_ptr();
  void* pe = edges.data_ptr();
  void* pw = weight.data_ptr();
  void* pinv = inv_rms.data_ptr();
  void* puxb = u_xnorm_bf16.data_ptr();
  void* pfp8 = u_xnorm_fp8.data_ptr();
  void* psf = u_xnorm_sf.data_ptr();
  void* pdn = d_nodes.data_ptr();
  void* pde = d_edges.data_ptr();
  float eps_f = static_cast<float>(eps);
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  int Di = static_cast<int>(D);
  int kti = k_tiles;
  unsigned int smem = static_cast<unsigned int>(4 * (D / 4) * sizeof(float) * 4);
  CUfunction fn = quantize_u_bf16 ? dk.rms_split_b2_proj_mxfp8_gen_uBF16 : dk.rms_split_b2_proj_mxfp8_gen_uF32;
  void* args[] = {&pdn_in, &pde_in, &pdxb, &pal, &pn, &pe, &pw, &pinv, &puxb, &pfp8, &psf, &pdn, &pde, &pdgp, &eps_f, &nn, &tr, &Di, &kti};
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>(parts), 1, 1, 128, 1, 1, smem, stream, args, nullptr));
  at::Tensor d_gamma = reduce_partials(dk, pdgp, parts, static_cast<int>(D), opts_f32, stream);
  return {u_xnorm_bf16, u_xnorm_fp8, u_xnorm_sf, d_nodes, d_edges, d_gamma};
}

std::tuple<at::Tensor, at::Tensor> c_join_rows_f32_and_bf16_gen_op(
    const c10::optional<at::Tensor>& nodes_opt, const c10::optional<at::Tensor>& edges_opt,
    int64_t n_nodes, int64_t n_edges) {
  constexpr const char* kOp = "c_join_rows_f32_and_bf16_gen";
  const bool has_n = nodes_opt.has_value() && nodes_opt->defined();
  const bool has_e = edges_opt.has_value() && edges_opt->defined();
  TORCH_CHECK(has_n || has_e, kOp, ": at least one of nodes or edges must be defined");
  TORCH_CHECK(n_nodes >= 0 && n_edges >= 0 && n_nodes <= INT_MAX && n_edges <= INT_MAX - n_nodes,
              kOp, ": invalid n_nodes/n_edges");
  const at::Tensor& ref = has_n ? *nodes_opt : *edges_opt;
  TORCH_CHECK(ref.is_cuda() && ref.dim() == 2, kOp, ": operand must be 2D CUDA tensor");
  const int dev = ref.get_device();
  const int64_t width = ref.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  if (has_n) check_f32_2d(*nodes_opt, dev, n_nodes, width, kOp, "nodes");
  if (has_e) check_f32_2d(*edges_opt, dev, n_edges, width, kOp, "edges");

  const int64_t total_rows = n_nodes + n_edges;
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor out_f32 = at::empty({total_rows, width}, f32_opt);
  at::Tensor out_bf16 = at::empty({total_rows, width}, f32_opt.dtype(at::kBFloat16));
  if (total_rows == 0) return {out_f32, out_bf16};

  void* pn = has_n ? nodes_opt->data_ptr() : nullptr;
  void* pe = has_e ? edges_opt->data_ptr() : nullptr;
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  int vc = static_cast<int>(width / 4);
  void* pof = out_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  void* args[] = {&pn, &pe, &nn, &tr, &vc, &pof, &pob};
  CU_CHECK(cuLaunchKernel(dk.join_rows_gen, static_cast<unsigned int>((total_rows + 3) / 4), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {out_f32, out_bf16};
}

std::tuple<at::Tensor, at::Tensor> c_bias_split_edge_residual_gen_op(
    const at::Tensor& raw_out, const c10::optional<at::Tensor>& bias_opt,
    const at::Tensor& edges, int64_t n_nodes) {
  constexpr const char* kOp = "c_bias_split_edge_residual_gen";
  TORCH_CHECK(raw_out.is_cuda() && raw_out.dim() == 2, kOp, ": raw_out must be 2D CUDA tensor");
  const int dev = raw_out.get_device();
  const int64_t total_rows = raw_out.size(0);
  const int64_t width = raw_out.size(1);
  TORCH_CHECK(width > 0 && (width % 4) == 0 && width <= 4096, kOp, ": invalid width ", width);
  TORCH_CHECK(n_nodes >= 0 && n_nodes <= total_rows && total_rows <= INT_MAX, kOp, ": invalid n_nodes/total_rows");
  const int64_t n_edges = total_rows - n_nodes;
  check_f32_2d(raw_out, dev, total_rows, width, kOp, "raw_out");
  check_f32_2d(edges, dev, n_edges, width, kOp, "edges");
  const bool has_b = bias_opt.has_value() && bias_opt->defined();
  if (has_b) check_f32_1d(*bias_opt, dev, width, true, kOp, "bias");

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

  at::Tensor nd_f32 = at::empty({n_nodes, width}, f32_opt);
  at::Tensor edges_next = at::empty({n_edges, width}, f32_opt);
  if (total_rows == 0) return {nd_f32, edges_next};

  void* pro = raw_out.data_ptr();
  void* pb = has_b ? bias_opt->data_ptr() : nullptr;
  void* pe = edges.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  int vc = static_cast<int>(width / 4);
  void* pnd = nd_f32.data_ptr();
  void* pen = edges_next.data_ptr();
  void* args[] = {&pro, &pb, &pe, &nn, &tr, &vc, &pnd, &pen};
  CU_CHECK(cuLaunchKernel(dk.bias_split_edge_res_gen, static_cast<unsigned int>((total_rows + 3) / 4), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {nd_f32, edges_next};
}

TORCH_LIBRARY(attn_rms_cast_opt, m) {
  m.def("c_rms_join_fwd_f32_and_bf16_opt(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_f32_dual_nodes_opt(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? edges_skip, bool save_dxnorm_bf16) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_with_dgamma_dual_opt(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? nodes_add, Tensor? edges_add) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_with_dgamma_dual_opt_eprior(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? nodes_add, Tensor? edges_add, Tensor(a!) d_edges_prior) -> (Tensor, Tensor, Tensor(a!), Tensor, Tensor)");
  m.def("c_rms_split_b2_f32_dual_opt(Tensor? dir_nodes, Tensor? dir_edges, Tensor dx_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_join_rows_w256_f32_bf16_colsum_opt(Tensor? nodes, Tensor? edges, int n_nodes, int n_edges) -> (Tensor, Tensor, Tensor)");
  m.def("c_cast_colsum_f32_bf16_opt(Tensor src) -> (Tensor, Tensor)");
  m.def("c_split_raw_out_b2_w256_opt(Tensor u_raw_out, Tensor? u_edges, int n_nodes, bool needs_de) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_fwd_mxfp8_gen(Tensor nodes, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_proj_gen(Tensor grad_x_norm, Tensor nodes, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? edges_skip) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b2_proj_gen(Tensor? dir_nodes, Tensor? dir_edges, Tensor dx_norm_bf16, Tensor alpha_f32, Tensor nodes, Tensor edges, Tensor weight, Tensor inv_rms, float eps, bool quantize_u_bf16, bool output_f32_uxnorm) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b2_proj_mxfp8_gen(Tensor? dir_nodes, Tensor? dir_edges, Tensor dx_norm_bf16, Tensor alpha_f32, Tensor nodes, Tensor edges, Tensor weight, Tensor inv_rms, float eps, bool quantize_u_bf16) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("c_join_rows_f32_and_bf16_gen(Tensor? nodes, Tensor? edges, int n_nodes, int n_edges) -> (Tensor, Tensor)");
  m.def("c_bias_split_edge_residual_gen(Tensor raw_out, Tensor? bias, Tensor edges, int n_nodes) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(attn_rms_cast_opt, CUDA, m) {
  m.impl("c_rms_join_fwd_f32_and_bf16_opt", c_rms_join_fwd_f32_and_bf16_opt_op);
  m.impl("c_rms_split_b1_f32_dual_nodes_opt", c_rms_split_b1_f32_dual_nodes_opt_op);
  m.impl("c_rms_split_b1_with_dgamma_dual_opt", c_rms_split_b1_with_dgamma_dual_opt_op);
  m.impl("c_rms_split_b1_with_dgamma_dual_opt_eprior", c_rms_split_b1_with_dgamma_dual_opt_eprior_op);
  m.impl("c_rms_split_b2_f32_dual_opt", c_rms_split_b2_f32_dual_opt_op);
  m.impl("c_join_rows_w256_f32_bf16_colsum_opt", c_join_rows_w256_f32_bf16_colsum_opt_op);
  m.impl("c_cast_colsum_f32_bf16_opt", c_cast_colsum_f32_bf16_opt_op);
  m.impl("c_split_raw_out_b2_w256_opt", c_split_raw_out_b2_w256_opt_op);
  m.impl("c_rms_split_fwd_mxfp8_gen", c_rms_split_fwd_mxfp8_gen_op);
  m.impl("c_rms_split_b1_proj_gen", c_rms_split_b1_proj_gen_op);
  m.impl("c_rms_split_b2_proj_gen", c_rms_split_b2_proj_gen_op);
  m.impl("c_rms_split_b2_proj_mxfp8_gen", c_rms_split_b2_proj_mxfp8_gen_op);
  m.impl("c_join_rows_f32_and_bf16_gen", c_join_rows_f32_and_bf16_gen_op);
  m.impl("c_bias_split_edge_residual_gen", c_bias_split_edge_residual_gen_op);
}

}  // namespace
