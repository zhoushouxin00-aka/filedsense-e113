// C++17 ATen extension for C-phase centred-BF16 LocalAttention core (sm_120).
// Loads the embedded sm_120 CUBIN via the CUDA Driver API.
//   c_attn_b2_bf16c     : core B2      (w32/w64/w128 centred BF16 TC, L>128 exact FP32 streaming)
//   c_attn_b1_b2_bf16c  : B1-in-B2     (same split, fused FP32 + prior_dqkv_f32)
// cmode: 0 = no centring, 1 = reference token (window token 0 = centre node), 2 = FP32 window mean.
// qside: also centre Q/UQ/G with exact FP32 column terms + rank-1 query-dim corrections.

#include <ATen/ATen.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

#include "build/kernels_sm120_cubin.h"

namespace {

#define CU_CHECK(expr)                                                              \
  do {                                                                              \
    CUresult _res = (expr);                                                         \
    if (_res != CUDA_SUCCESS) {                                                     \
      const char* _err_str = nullptr;                                               \
      cuGetErrorString(_res, &_err_str);                                            \
      TORCH_CHECK(false, "CUDA Driver API error in ", #expr, ": ",                  \
                  (_err_str ? _err_str : "unknown"), " (code ", int(_res), ")");    \
    }                                                                               \
  } while (0)

constexpr unsigned int kB2CW128SmemBytes = 50176;  // sizeof(B2CSmem<128>) (static_assert in kernels.cu)

struct DeviceKernels {
  CUmodule mod = nullptr;
  CUfunction b2_w32_f32g = nullptr;
  CUfunction b2_w64_f32g = nullptr;
  CUfunction b2_w128_f32g = nullptr;
  CUfunction b2_w32_bf16g = nullptr;
  CUfunction b2_w64_bf16g = nullptr;
  CUfunction b2_w128_bf16g = nullptr;
  CUfunction b2_stream_s1_f32g = nullptr;
  CUfunction b2_stream_s1_bf16g = nullptr;
  CUfunction b2_stream_s2 = nullptr;

  CUfunction b1_b2_w32_f32out = nullptr;
  CUfunction b1_b2_w64_f32out = nullptr;
  CUfunction b1_b2_w128_f32out = nullptr;
  CUfunction b1_b2_w32_bf16out = nullptr;
  CUfunction b1_b2_w64_bf16out = nullptr;
  CUfunction b1_b2_w128_bf16out = nullptr;
  CUfunction b1_b2_stream_p1_f32out = nullptr;
  CUfunction b1_b2_stream_p1_bf16out = nullptr;
  CUfunction b1_b2_stream_p2_f32out = nullptr;
  CUfunction b1_b2_stream_p2_bf16out = nullptr;

  CUfunction sum_heads8 = nullptr;
};

std::mutex g_mod_mutex;
std::map<int, DeviceKernels> g_dev_kernels;

const DeviceKernels& get_kernels(int dev) {
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  auto it = g_dev_kernels.find(dev);
  if (it != g_dev_kernels.end()) return it->second;

  cudaFree(0);  // ensure primary CUDA context is active
  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));

  auto load_fn = [&](const char* name) -> CUfunction {
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, dk.mod, name));
    return fn;
  };

  dk.b2_w32_f32g = load_fn("c_attn_b2_bf16c_w32_f32g_kernel");
  dk.b2_w64_f32g = load_fn("c_attn_b2_bf16c_w64_f32g_kernel");
  dk.b2_w128_f32g = load_fn("c_attn_b2_bf16c_w128_f32g_kernel");
  dk.b2_w32_bf16g = load_fn("c_attn_b2_bf16c_w32_bf16g_kernel");
  dk.b2_w64_bf16g = load_fn("c_attn_b2_bf16c_w64_bf16g_kernel");
  dk.b2_w128_bf16g = load_fn("c_attn_b2_bf16c_w128_bf16g_kernel");
  dk.b2_stream_s1_f32g = load_fn("c_attn_b2_stream_stage1_f32g_kernel");
  dk.b2_stream_s1_bf16g = load_fn("c_attn_b2_stream_stage1_bf16g_kernel");
  dk.b2_stream_s2 = load_fn("c_attn_b2_stream_stage2_f32_kernel");

  dk.b1_b2_w32_f32out = load_fn("c_attn_b1_b2_bf16c_w32_f32out_kernel");
  dk.b1_b2_w64_f32out = load_fn("c_attn_b1_b2_bf16c_w64_f32out_kernel");
  dk.b1_b2_w128_f32out = load_fn("c_attn_b1_b2_bf16c_w128_f32out_kernel");
  dk.b1_b2_w32_bf16out = load_fn("c_attn_b1_b2_bf16c_w32_bf16out_kernel");
  dk.b1_b2_w64_bf16out = load_fn("c_attn_b1_b2_bf16c_w64_bf16out_kernel");
  dk.b1_b2_w128_bf16out = load_fn("c_attn_b1_b2_bf16c_w128_bf16out_kernel");
  dk.b1_b2_stream_p1_f32out = load_fn("c_attn_b1_b2_stream_pass1_f32out_kernel");
  dk.b1_b2_stream_p1_bf16out = load_fn("c_attn_b1_b2_stream_pass1_bf16out_kernel");
  dk.b1_b2_stream_p2_f32out = load_fn("c_attn_b1_b2_stream_pass2_f32out_kernel");
  dk.b1_b2_stream_p2_bf16out = load_fn("c_attn_b1_b2_stream_pass2_bf16out_kernel");

  dk.sum_heads8 = load_fn("sum_heads8_kernel");

  for (CUfunction fn : {dk.b2_w128_f32g, dk.b2_w128_bf16g}) {
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                static_cast<int>(kB2CW128SmemBytes)));
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));
  }

  auto [ins, _] = g_dev_kernels.emplace(dev, dk);
  return ins->second;
}

void check_f32(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat,
              name, " must be contiguous CUDA FP32");
}

// -----------------------------------------------------------------------------
// Attention Core B2 (centred BF16 TC + FP32 streaming)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor> c_attn_b2_bf16c(
    const at::Tensor& qkv_f32,
    const at::Tensor& grad_out_f32,
    const at::Tensor& P,
    const at::Tensor& dP,
    const at::Tensor& dL,
    const at::Tensor& u_qkv_f32,
    const c10::optional<at::Tensor>& u_log_cutoff_opt,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t quad_total,
    bool out_g_bf16,
    int64_t cmode,
    bool qside) {
  check_f32(qkv_f32, "qkv_f32");
  check_f32(grad_out_f32, "grad_out_f32");
  check_f32(u_qkv_f32, "u_qkv_f32");
  check_f32(P, "P");
  check_f32(dP, "dP");
  check_f32(dL, "dL");
  TORCH_CHECK(cmode >= 0 && cmode <= 3, "cmode must be 0 (none), 1 (ref), 2 (mean)");

  const int dev = qkv_f32.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const auto f32_opts = P.options();
  auto grad_qkv_f32 = at::empty_like(qkv_f32);
  auto grad_g = at::empty(grad_out_f32.sizes(),
                          f32_opts.dtype(out_g_bf16 ? at::kBFloat16 : at::kFloat));
  if (n_nodes == 0) {
    return {grad_qkv_f32, at::zeros({n_edges}, f32_opts), grad_g};
  }
  auto grad_bias = (n_edges > 0) ? at::empty({n_edges}, f32_opts) : at::zeros({n_edges}, f32_opts);
  auto grad_bias8 = at::zeros({n_edges, 8}, f32_opts);

  const bool has_ub = u_log_cutoff_opt.has_value() && u_log_cutoff_opt->defined();
  at::Tensor ub_c = has_ub ? u_log_cutoff_opt->contiguous() : at::Tensor();
  const void* ub_p = has_ub ? ub_c.data_ptr() : nullptr;
  int has_ub_i = has_ub ? 1 : 0;
  int cmode_i = static_cast<int>(cmode);
  int qside_i = qside ? 1 : 0;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const void* qkv_p = qkv_f32.data_ptr();
  const void* g_p = grad_out_f32.data_ptr();
  const void* P_p = P.data_ptr();
  const void* dP_p = dP.data_ptr();
  const void* dL_p = dL.data_ptr();
  const void* uqkv_p = u_qkv_f32.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  const void* qp_p = quad_ptr.data_ptr();
  void* gqkv_p = grad_qkv_f32.data_ptr();
  void* gg_p = grad_g.data_ptr();
  void* gb8_p = grad_bias8.data_ptr();
  int n_nodes_i = static_cast<int>(n_nodes);

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    auto JA_buf = at::empty({quad_total * 8}, f32_opts);
    auto Zv_buf = at::empty({quad_total * 8}, f32_opts);
    void* ja_p = JA_buf.data_ptr();
    void* zv_p = Zv_buf.data_ptr();
    int start0 = 0;
    unsigned q_blocks = static_cast<unsigned>((max_len + 15) / 16);
    unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    void* args1[] = {
        &qkv_p, &g_p, &P_p, &dP_p, &dL_p, &uqkv_p, &ub_p, &has_ub_i,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gg_p, &ja_p, &zv_p, &n_nodes_i, &start0};
    CU_CHECK(cuLaunchKernel(
        out_g_bf16 ? dk.b2_stream_s1_bf16g : dk.b2_stream_s1_f32g,
        q_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args1, nullptr));
    void* args2[] = {
        &qkv_p, &g_p, &dL_p, &uqkv_p, &ja_p, &zv_p,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gb8_p, &n_nodes_i, &start0};
    CU_CHECK(cuLaunchKernel(
        dk.b2_stream_s2, k_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args2, nullptr));
  }
  auto launch_tc = [&](CUfunction fn, int64_t count, int start, unsigned threads, unsigned smem) {
    int start_ord = start;
    void* args[] = {
        &qkv_p, &g_p, &P_p, &dP_p, &dL_p, &uqkv_p, &ub_p, &has_ub_i,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gg_p, &gb8_p, &n_nodes_i, &start_ord,
        &cmode_i, &qside_i};
    CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * 8), 1, 1,
                            threads, 1, 1, smem, stream, args, nullptr));
  };
  if (count_w128 > 0) {
    launch_tc(out_g_bf16 ? dk.b2_w128_bf16g : dk.b2_w128_f32g, count_w128,
              static_cast<int>(n_gt128), 256, kB2CW128SmemBytes);
  }
  if (count_w64 > 0) {
    launch_tc(out_g_bf16 ? dk.b2_w64_bf16g : dk.b2_w64_f32g, count_w64,
              static_cast<int>(n_gt64), 256, 0);
  }
  if (count_w32 > 0) {
    launch_tc(out_g_bf16 ? dk.b2_w32_bf16g : dk.b2_w32_f32g, count_w32,
              static_cast<int>(n_gt32), 128, 0);
  }
  if (n_edges > 0) {
    void* gb_p = grad_bias.data_ptr();
    int n_edges_i = static_cast<int>(n_edges);
    void* sargs[] = {&gb8_p, &gb_p, &n_edges_i};
    CU_CHECK(cuLaunchKernel(
        dk.sum_heads8, static_cast<unsigned>((n_edges + 255) / 256), 1, 1,
        256, 1, 1, 0, stream, sargs, nullptr));
  }
  return {grad_qkv_f32, grad_bias, grad_g};
}

// -----------------------------------------------------------------------------
// Attention Core B1-in-B2 (centred BF16 TC + FP32 streaming, fused FP32 + prior)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> c_attn_b1_b2_bf16c(
    const at::Tensor& grad_out_f32,
    const at::Tensor& qkv_f32,
    const at::Tensor& P,
    const c10::optional<at::Tensor>& prior_dqkv_opt,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_edges,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len,
    int64_t quad_total,
    bool out_bf16,
    int64_t cmode,
    bool qside) {
  check_f32(grad_out_f32, "grad_out_f32");
  check_f32(qkv_f32, "qkv_f32");
  check_f32(P, "P");
  TORCH_CHECK(cmode >= 0 && cmode <= 3, "cmode must be 0 (none), 1 (ref), 2 (mean)");

  const int dev = qkv_f32.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const auto f32_opts = P.options();
  auto dqkv_out = at::empty(qkv_f32.sizes(),
                            f32_opts.dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  if (n_nodes == 0) {
    return {dqkv_out, at::zeros({n_edges}, f32_opts)};
  }
  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, f32_opts) : at::zeros({n_edges}, f32_opts);
  auto d_bias8 = at::zeros({n_edges, 8}, f32_opts);

  const bool has_prior = prior_dqkv_opt.has_value() && prior_dqkv_opt->defined();
  at::Tensor prior_c;
  const void* prior_p = nullptr;
  if (has_prior) {
    prior_c = prior_dqkv_opt->contiguous();
    TORCH_CHECK(prior_c.is_cuda() && prior_c.scalar_type() == at::kFloat,
                "prior_dqkv_f32 must be CUDA FP32");
    prior_p = prior_c.data_ptr();
  }
  int cmode_i = static_cast<int>(cmode);
  int qside_i = qside ? 1 : 0;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const void* g_p = grad_out_f32.data_ptr();
  const void* qkv_p = qkv_f32.data_ptr();
  const void* P_p = P.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  const void* qp_p = quad_ptr.data_ptr();
  void* dqkv_p = dqkv_out.data_ptr();
  void* db8_p = d_bias8.data_ptr();
  int n_nodes_i = static_cast<int>(n_nodes);

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    auto dL_buf = at::empty({quad_total * 8}, f32_opts);
    void* dl_p = dL_buf.data_ptr();
    int start0 = 0;
    unsigned q_blocks = static_cast<unsigned>((max_len + 15) / 16);
    unsigned k_blocks = static_cast<unsigned>((max_len + 31) / 32);
    void* args1[] = {
        &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &dl_p, &n_nodes_i, &start0};
    CU_CHECK(cuLaunchKernel(
        out_bf16 ? dk.b1_b2_stream_p1_bf16out : dk.b1_b2_stream_p1_f32out,
        q_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args1, nullptr));
    void* args2[] = {
        &g_p, &qkv_p, &P_p, &dl_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &db8_p, &n_nodes_i, &start0};
    CU_CHECK(cuLaunchKernel(
        out_bf16 ? dk.b1_b2_stream_p2_bf16out : dk.b1_b2_stream_p2_f32out,
        k_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args2, nullptr));
  }
  auto launch_tc = [&](CUfunction fn, int64_t count, int start, unsigned threads) {
    int start_ord = start;
    void* args[] = {
        &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &db8_p, &n_nodes_i, &start_ord, &cmode_i, &qside_i};
    CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * 8), 1, 1,
                            threads, 1, 1, 0, stream, args, nullptr));
  };
  if (count_w128 > 0) {
    launch_tc(out_bf16 ? dk.b1_b2_w128_bf16out : dk.b1_b2_w128_f32out, count_w128,
              static_cast<int>(n_gt128), 256);
  }
  if (count_w64 > 0) {
    launch_tc(out_bf16 ? dk.b1_b2_w64_bf16out : dk.b1_b2_w64_f32out, count_w64,
              static_cast<int>(n_gt64), 256);
  }
  if (count_w32 > 0) {
    launch_tc(out_bf16 ? dk.b1_b2_w32_bf16out : dk.b1_b2_w32_f32out, count_w32,
              static_cast<int>(n_gt32), 128);
  }
  if (n_edges > 0) {
    void* db_p = d_bias.data_ptr();
    int n_edges_i = static_cast<int>(n_edges);
    void* sargs[] = {&db8_p, &db_p, &n_edges_i};
    CU_CHECK(cuLaunchKernel(
        dk.sum_heads8, static_cast<unsigned>((n_edges + 255) / 256), 1, 1,
        256, 1, 1, 0, stream, sargs, nullptr));
  }
  return {dqkv_out, d_bias};
}

}  // namespace

TORCH_LIBRARY(c_bf16c_attn, m) {
  m.def("c_attn_b2_bf16c(Tensor qkv_f32, Tensor grad_out_f32, Tensor P, Tensor dP, Tensor dL, Tensor u_qkv_f32, Tensor? u_log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total, bool out_g_bf16, int cmode, bool qside) -> (Tensor, Tensor, Tensor)");
  m.def("c_attn_b1_b2_bf16c(Tensor grad_out_f32, Tensor qkv_f32, Tensor P, Tensor? prior_dqkv_f32, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total, bool out_bf16, int cmode, bool qside) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(c_bf16c_attn, CUDA, m) {
  m.impl("c_attn_b2_bf16c", TORCH_FN(c_attn_b2_bf16c));
  m.impl("c_attn_b1_b2_bf16c", TORCH_FN(c_attn_b1_b2_bf16c));
}
