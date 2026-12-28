// C++17 ATen extension for SM120a Mean-KV Attention Core B2 + B1-in-B2 (V5 + Multi-Scale Dh=1..64).
// Loads embedded sm_120a CUBIN via CUDA Driver API.
// Preserves exact (H=8, Dh=32) fast path + adds generalized multi-head & multi-Dh (gen32, dh64, gen64, gt128).

#include <ATen/ATen.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>

#include "build/kernels_sm120a_cubin.h"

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

constexpr unsigned int kB2W128Smem         = 49152;
constexpr unsigned int kB1B2W128Smem       = 27648;
constexpr unsigned int kB2W64Gen32Smem     = 32768;
constexpr unsigned int kB2W64Gen64Smem     = 57344;
constexpr unsigned int kB2W128Gen64Smem    = 86016;
constexpr unsigned int kB1B2W32Gen32Smem   = 16384;
constexpr unsigned int kB1B2W64Gen32Smem   = 24576;
constexpr unsigned int kB1B2W128Gen32Smem  = 32768;
constexpr unsigned int kB1B2W32Gen64Smem   = 24576;
constexpr unsigned int kB1B2W64Gen64Smem   = 32768;
constexpr unsigned int kB1B2W128Gen64Smem  = 57344;

struct DeviceKernels {
  CUmodule mod = nullptr;
  CUfunction b2_w32_f32g[4]{};
  CUfunction b2_w64_f32g[4]{};
  CUfunction b2_w128_f32g[4]{};
  CUfunction b2_w32_bf16g[4]{};
  CUfunction b2_w64_bf16g[4]{};
  CUfunction b2_w128_bf16g[4]{};

  CUfunction b1_b2_w32_f32out[2]{};
  CUfunction b1_b2_w64_f32out[2]{};
  CUfunction b1_b2_w128_f32out[2]{};
  CUfunction b1_b2_w32_bf16out[2]{};
  CUfunction b1_b2_w64_bf16out[2]{};
  CUfunction b1_b2_w128_bf16out[2]{};

  CUfunction sum_heads8 = nullptr;
  std::unordered_map<std::string, CUfunction> gen_funcs;

  CUstream aux_s1 = nullptr;
  CUstream aux_s2 = nullptr;
  CUevent ev_start = nullptr;
  CUevent ev_done1 = nullptr;
  CUevent ev_done2 = nullptr;
  bool overlap_ready = false;
};

std::mutex g_mod_mutex;
std::map<int, DeviceKernels> g_dev_kernels;
std::map<int, std::unique_ptr<std::mutex>> g_dev_launch_mutex;

bool is_stream_capturing(CUstream stream) {
  CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
  CUresult res = cuStreamIsCapturing(stream, &cap);
  if (res != CUDA_SUCCESS) return true;
  return cap != CU_STREAM_CAPTURE_STATUS_NONE;
}

std::mutex& get_launch_mutex(int dev) {
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  auto& up = g_dev_launch_mutex[dev];
  if (!up) up = std::make_unique<std::mutex>();
  return *up;
}

DeviceKernels& get_kernels(int dev, bool capturing) {
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  auto it = g_dev_kernels.find(dev);
  if (it != g_dev_kernels.end()) return it->second;

  if (!capturing) {
    cudaError_t cerr = cudaFree(0);
    TORCH_CHECK(cerr == cudaSuccess, "c_sm120_attn_b2: cudaFree(0) failed: ", cudaGetErrorString(cerr));
  }
  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120aCubin));

  auto load_fn = [&](const char* name) -> CUfunction {
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, dk.mod, name));
    return fn;
  };

  try {
    dk.b2_w32_f32g[0]   = load_fn("c_attn_b2_sm120_w32_f32g_ldg_kernel");
    dk.b2_w64_f32g[0]   = load_fn("c_attn_b2_sm120_w64_f32g_ldg_kernel");
    dk.b2_w128_f32g[0]  = load_fn("c_attn_b2_sm120_w128_f32g_ldg_kernel");
    dk.b2_w32_f32g[1]   = load_fn("c_attn_b2_sm120_w32_f32g_tma_kernel");
    dk.b2_w64_f32g[1]   = load_fn("c_attn_b2_sm120_w64_f32g_tma_kernel");
    dk.b2_w128_f32g[1]  = load_fn("c_attn_b2_sm120_w128_f32g_tma_kernel");
    dk.b2_w32_f32g[2]   = load_fn("c_attn_b2_sm120_w32_f32g_rdp_ldg_kernel");
    dk.b2_w64_f32g[2]   = load_fn("c_attn_b2_sm120_w64_f32g_rdp_ldg_kernel");
    dk.b2_w128_f32g[2]  = load_fn("c_attn_b2_sm120_w128_f32g_rdp_ldg_kernel");
    dk.b2_w32_f32g[3]   = load_fn("c_attn_b2_sm120_w32_f32g_rdp_kernel");
    dk.b2_w64_f32g[3]   = load_fn("c_attn_b2_sm120_w64_f32g_rdp_kernel");
    dk.b2_w128_f32g[3]  = load_fn("c_attn_b2_sm120_w128_f32g_rdp_kernel");

    dk.b2_w32_bf16g[0]  = load_fn("c_attn_b2_sm120_w32_bf16g_ldg_kernel");
    dk.b2_w64_bf16g[0]  = load_fn("c_attn_b2_sm120_w64_bf16g_ldg_kernel");
    dk.b2_w128_bf16g[0] = load_fn("c_attn_b2_sm120_w128_bf16g_ldg_kernel");
    dk.b2_w32_bf16g[1]  = load_fn("c_attn_b2_sm120_w32_bf16g_tma_kernel");
    dk.b2_w64_bf16g[1]  = load_fn("c_attn_b2_sm120_w64_bf16g_tma_kernel");
    dk.b2_w128_bf16g[1] = load_fn("c_attn_b2_sm120_w128_bf16g_tma_kernel");
    dk.b2_w32_bf16g[2]  = load_fn("c_attn_b2_sm120_w32_bf16g_rdp_ldg_kernel");
    dk.b2_w64_bf16g[2]  = load_fn("c_attn_b2_sm120_w64_bf16g_rdp_ldg_kernel");
    dk.b2_w128_bf16g[2] = load_fn("c_attn_b2_sm120_w128_bf16g_rdp_ldg_kernel");
    dk.b2_w32_bf16g[3]  = load_fn("c_attn_b2_sm120_w32_bf16g_rdp_kernel");
    dk.b2_w64_bf16g[3]  = load_fn("c_attn_b2_sm120_w64_bf16g_rdp_kernel");
    dk.b2_w128_bf16g[3] = load_fn("c_attn_b2_sm120_w128_bf16g_rdp_kernel");

    dk.b1_b2_w32_f32out[0]   = load_fn("c_attn_b1_b2_sm120_w32_f32out_ldg_kernel");
    dk.b1_b2_w64_f32out[0]   = load_fn("c_attn_b1_b2_sm120_w64_f32out_ldg_kernel");
    dk.b1_b2_w128_f32out[0]  = load_fn("c_attn_b1_b2_sm120_w128_f32out_ldg_kernel");
    dk.b1_b2_w32_f32out[1]   = load_fn("c_attn_b1_b2_sm120_w32_f32out_tma_kernel");
    dk.b1_b2_w64_f32out[1]   = load_fn("c_attn_b1_b2_sm120_w64_f32out_tma_kernel");
    dk.b1_b2_w128_f32out[1]  = load_fn("c_attn_b1_b2_sm120_w128_f32out_tma_kernel");

    dk.b1_b2_w32_bf16out[0]  = load_fn("c_attn_b1_b2_sm120_w32_bf16out_ldg_kernel");
    dk.b1_b2_w64_bf16out[0]  = load_fn("c_attn_b1_b2_sm120_w64_bf16out_ldg_kernel");
    dk.b1_b2_w128_bf16out[0] = load_fn("c_attn_b1_b2_sm120_w128_bf16out_ldg_kernel");
    dk.b1_b2_w32_bf16out[1]  = load_fn("c_attn_b1_b2_sm120_w32_bf16out_tma_kernel");
    dk.b1_b2_w64_bf16out[1]  = load_fn("c_attn_b1_b2_sm120_w64_bf16out_tma_kernel");
    dk.b1_b2_w128_bf16out[1] = load_fn("c_attn_b1_b2_sm120_w128_bf16out_tma_kernel");

    dk.sum_heads8 = load_fn("sum_heads8_sm120_kernel");

    auto set_dyn = [](CUfunction fn, unsigned int bytes) {
      CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(bytes)));
      CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));
    };
    for (int i = 0; i < 4; ++i) {
      set_dyn(dk.b2_w128_f32g[i], kB2W128Smem);
      set_dyn(dk.b2_w128_bf16g[i], kB2W128Smem);
    }
    for (int i = 0; i < 2; ++i) {
      set_dyn(dk.b1_b2_w128_f32out[i], kB1B2W128Smem);
      set_dyn(dk.b1_b2_w128_bf16out[i], kB1B2W128Smem);
    }
    auto res = g_dev_kernels.emplace(dev, std::move(dk));
    return res.first->second;
  } catch (...) {
    if (dk.mod) cuModuleUnload(dk.mod);
    throw;
  }
}

CUfunction get_gen_func(DeviceKernels& dk, const std::string& name, unsigned int dyn_smem = 0) {
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  auto it = dk.gen_funcs.find(name);
  if (it != dk.gen_funcs.end()) return it->second;
  CUfunction fn = nullptr;
  CU_CHECK(cuModuleGetFunction(&fn, dk.mod, name.c_str()));
  if (dyn_smem > 0) {
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(dyn_smem)));
    if (dyn_smem > 49152) {
      CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));
    }
  }
  dk.gen_funcs.emplace(name, fn);
  return fn;
}

void ensure_overlap_streams(DeviceKernels& dk) {
  if (dk.overlap_ready) return;
  CUstream s1 = nullptr, s2 = nullptr;
  CUevent e0 = nullptr, e1 = nullptr, e2 = nullptr;
  auto cleanup = [&]() {
    if (e2) cuEventDestroy(e2);
    if (e1) cuEventDestroy(e1);
    if (e0) cuEventDestroy(e0);
    if (s2) cuStreamDestroy(s2);
    if (s1) cuStreamDestroy(s1);
  };
  try {
    CU_CHECK(cuStreamCreate(&s1, CU_STREAM_NON_BLOCKING));
    CU_CHECK(cuStreamCreate(&s2, CU_STREAM_NON_BLOCKING));
    CU_CHECK(cuEventCreate(&e0, CU_EVENT_DISABLE_TIMING));
    CU_CHECK(cuEventCreate(&e1, CU_EVENT_DISABLE_TIMING));
    CU_CHECK(cuEventCreate(&e2, CU_EVENT_DISABLE_TIMING));
  } catch (...) {
    cleanup();
    throw;
  }
  dk.aux_s1 = s1;
  dk.aux_s2 = s2;
  dk.ev_start = e0;
  dk.ev_done1 = e1;
  dk.ev_done2 = e2;
  dk.overlap_ready = true;
}

struct StreamJoinGuard {
  CUstream main_s = nullptr;
  CUstream aux_s1 = nullptr;
  CUstream aux_s2 = nullptr;
  CUevent ev_done1 = nullptr;
  CUevent ev_done2 = nullptr;
  bool launched1 = false;
  bool launched2 = false;
  bool active = false;

  void join_checked() {
    if (!active) return;
    active = false;
    bool l1 = launched1, l2 = launched2;
    launched1 = false;
    launched2 = false;
    try {
      if (l1) { CU_CHECK(cuEventRecord(ev_done1, aux_s1)); CU_CHECK(cuStreamWaitEvent(main_s, ev_done1, 0)); }
      if (l2) { CU_CHECK(cuEventRecord(ev_done2, aux_s2)); CU_CHECK(cuStreamWaitEvent(main_s, ev_done2, 0)); }
    } catch (...) {
      if (l1) cuStreamSynchronize(aux_s1);
      if (l2) cuStreamSynchronize(aux_s2);
      throw;
    }
  }

  ~StreamJoinGuard() {
    if (!active) return;
    if (launched1) {
      if (cuEventRecord(ev_done1, aux_s1) != CUDA_SUCCESS || cuStreamWaitEvent(main_s, ev_done1, 0) != CUDA_SUCCESS)
        cuStreamSynchronize(aux_s1);
    }
    if (launched2) {
      if (cuEventRecord(ev_done2, aux_s2) != CUDA_SUCCESS || cuStreamWaitEvent(main_s, ev_done2, 0) != CUDA_SUCCESS)
        cuStreamSynchronize(aux_s2);
    }
  }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_attn_b2_sm120(
    const at::Tensor& qkv_f32,
    const at::Tensor& grad_out_f32,
    const at::Tensor& P,
    const c10::optional<at::Tensor>& dP_opt,
    const c10::optional<at::Tensor>& dL_opt,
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
    bool use_tma,
    bool overlap_buckets,
    int64_t num_heads,
    int64_t head_dim) {
  TORCH_CHECK(num_heads >= 1 && num_heads <= 64 && head_dim >= 8 && head_dim <= 64,
              "c_attn_b2_sm120: num_heads in [1,64], head_dim in [1,64] required");
  const int64_t D_e = num_heads * head_dim;
  TORCH_CHECK(qkv_f32.is_cuda() && qkv_f32.is_contiguous() && qkv_f32.scalar_type() == at::kFloat
              && qkv_f32.dim() == 2 && qkv_f32.size(1) == 3 * D_e,
              "c_attn_b2_sm120: qkv_f32 must be contiguous CUDA FP32 [N, ", 3 * D_e, "]");
  TORCH_CHECK(grad_out_f32.is_cuda() && grad_out_f32.is_contiguous() && grad_out_f32.scalar_type() == at::kFloat
              && grad_out_f32.dim() == 2 && grad_out_f32.size(1) == D_e && grad_out_f32.size(0) == qkv_f32.size(0),
              "c_attn_b2_sm120: grad_out_f32 must be contiguous CUDA FP32 [N, ", D_e, "]");
  TORCH_CHECK(u_qkv_f32.is_cuda() && u_qkv_f32.is_contiguous() && u_qkv_f32.scalar_type() == at::kFloat
              && u_qkv_f32.sizes() == qkv_f32.sizes(),
              "c_attn_b2_sm120: u_qkv_f32 must match qkv_f32 shape/dtype");
  TORCH_CHECK(qkv_f32.size(0) == 0 || ((reinterpret_cast<uintptr_t>(qkv_f32.data_ptr()) & 15u) == 0
              && (reinterpret_cast<uintptr_t>(grad_out_f32.data_ptr()) & 15u) == 0
              && (reinterpret_cast<uintptr_t>(u_qkv_f32.data_ptr()) & 15u) == 0),
              "c_attn_b2_sm120: qkv/grad_out/u_qkv must be 16-byte aligned");
  TORCH_CHECK(0 <= n_gt128 && n_gt128 <= n_gt64 && n_gt64 <= n_gt32 && n_gt32 <= n_nodes,
              "c_attn_b2_sm120: invalid bucket bounds");
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges >= 0 && n_edges <= INT_MAX
              && quad_total >= 0 && quad_total <= (LLONG_MAX / num_heads),
              "c_attn_b2_sm120: invalid n_nodes, n_edges, or quad_total");
  TORCH_CHECK(qkv_f32.size(0) == n_nodes + n_edges && qkv_f32.size(0) <= INT_MAX,
              "c_attn_b2_sm120: qkv_f32.size(0) must equal n_nodes + n_edges");
  TORCH_CHECK(n_nodes > 0 || n_edges == 0,
              "c_attn_b2_sm120: n_edges must be 0 when n_nodes == 0");
  if (n_nodes > 0) {
    TORCH_CHECK(max_len >= 1 && max_len <= INT_MAX - 15, "c_attn_b2_sm120: invalid max_len");
    TORCH_CHECK(n_gt128 > 0 || max_len <= 128, "c_attn_b2_sm120: max_len > 128 with n_gt128 == 0");
    TORCH_CHECK(n_gt128 == 0 || (max_len > 128 && n_gt128 <= 65535 / num_heads),
                "c_attn_b2_sm120: invalid streaming bucket parameters");
    TORCH_CHECK(n_gt64 > 0 || max_len <= 64, "c_attn_b2_sm120: max_len > 64 with n_gt64 == 0");
    TORCH_CHECK(n_gt32 > 0 || max_len <= 32, "c_attn_b2_sm120: max_len > 32 with n_gt32 == 0");
    TORCH_CHECK(n_edges <= (LLONG_MAX - n_nodes) / 3, "c_attn_b2_sm120: n_nodes + 3*n_edges overflow");
    const int64_t min_quad_total = n_nodes + 3 * n_edges;
    TORCH_CHECK(quad_total >= min_quad_total,
                "c_attn_b2_sm120: quad_total (", quad_total, ") must be >= n_nodes + 3*n_edges (", min_quad_total, ")");
  }
  const int dev = qkv_f32.get_device();
  const bool has_dP = dP_opt.has_value() && dP_opt->defined() && dP_opt->numel() > 0;
  const bool has_dL = dL_opt.has_value() && dL_opt->defined() && dL_opt->numel() > 0;
  TORCH_CHECK(n_nodes == 0 || (has_dP == has_dL),
              "c_attn_b2_sm120: dP and dL must either both be provided or both be omitted (rdp)");
  const bool has_ub = u_log_cutoff_opt.has_value() && u_log_cutoff_opt->defined();
  TORCH_CHECK(grad_out_f32.get_device() == dev && u_qkv_f32.get_device() == dev,
              "c_attn_b2_sm120: grad_out_f32 and u_qkv_f32 must be on same CUDA device as qkv_f32");
  TORCH_CHECK(P.is_cuda() && P.is_contiguous() && P.scalar_type() == at::kFloat
              && P.get_device() == dev && P.numel() >= quad_total * num_heads,
              "c_attn_b2_sm120: P must be contiguous CUDA FP32 on same device with numel >= quad_total*H");
  if (has_dP) {
    TORCH_CHECK(dP_opt->is_cuda() && dP_opt->is_contiguous() && dP_opt->scalar_type() == at::kFloat
                && dP_opt->get_device() == dev && dP_opt->numel() >= quad_total * num_heads,
                "c_attn_b2_sm120: dP must be contiguous CUDA FP32 on same device with numel >= quad_total*H");
  }
  if (has_dL) {
    TORCH_CHECK(dL_opt->is_cuda() && dL_opt->is_contiguous() && dL_opt->scalar_type() == at::kFloat
                && dL_opt->get_device() == dev && dL_opt->numel() >= quad_total * num_heads,
                "c_attn_b2_sm120: dL must be contiguous CUDA FP32 on same device with numel >= quad_total*H");
  }
  if (has_ub) {
    TORCH_CHECK(u_log_cutoff_opt->is_cuda() && u_log_cutoff_opt->is_contiguous()
                && u_log_cutoff_opt->scalar_type() == at::kFloat
                && u_log_cutoff_opt->get_device() == dev
                && u_log_cutoff_opt->numel() >= n_edges,
                "c_attn_b2_sm120: u_log_cutoff must be contiguous CUDA FP32 on same device with numel >= n_edges");
  }
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.is_contiguous() && row_ptr.scalar_type() == at::kInt && row_ptr.get_device() == dev
              && csr_edges.is_cuda() && csr_edges.is_contiguous() && csr_edges.scalar_type() == at::kInt && csr_edges.get_device() == dev
              && center_order.is_cuda() && center_order.is_contiguous() && center_order.scalar_type() == at::kInt && center_order.get_device() == dev
              && quad_ptr.is_cuda() && quad_ptr.is_contiguous() && quad_ptr.scalar_type() == at::kInt && quad_ptr.get_device() == dev
              && row_ptr.numel() >= n_nodes + 1 && csr_edges.numel() >= n_edges
              && center_order.numel() >= n_nodes && quad_ptr.numel() >= n_nodes,
              "c_attn_b2_sm120: CSR tensors must be contiguous CUDA int32 on same device with sufficient capacity");

  const c10::cuda::CUDAGuard guard(dev);
  const auto f32_opts = qkv_f32.options().dtype(at::kFloat);
  auto grad_qkv = at::empty_like(qkv_f32);
  auto grad_g = at::empty(grad_out_f32.sizes(),
                          f32_opts.dtype(out_g_bf16 ? at::kBFloat16 : at::kFloat));
  if (n_nodes == 0) {
    return {grad_qkv, at::zeros({n_edges}, f32_opts), grad_g};
  }
  auto grad_bias = (n_edges > 0) ? at::empty({n_edges}, f32_opts) : at::zeros({n_edges}, f32_opts);
  auto grad_biasH = (n_edges > 0) ? at::empty({n_edges, num_heads}, f32_opts) : at::empty({0, num_heads}, f32_opts);

  const void* ub_p = has_ub ? u_log_cutoff_opt->data_ptr() : nullptr;
  int has_ub_i = has_ub ? 1 : 0;

  CUstream main_s = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const bool capturing = is_stream_capturing(main_s);
  auto& dk = get_kernels(dev, capturing);

  const void* qkv_p = qkv_f32.data_ptr();
  const void* go_p = grad_out_f32.data_ptr();
  const void* P_p = P.data_ptr();
  const void* dP_p = has_dP ? dP_opt->data_ptr() : nullptr;
  const void* dL_p = has_dL ? dL_opt->data_ptr() : nullptr;
  const void* uq_p = u_qkv_f32.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  const void* qp_p = quad_ptr.data_ptr();
  void* gq_p = grad_qkv.data_ptr();
  void* gg_p = grad_g.data_ptr();
  void* gbH_p = (n_edges > 0) ? grad_biasH.data_ptr() : nullptr;
  int n_nodes_i = static_cast<int>(n_nodes);
  int64_t total_p_elems = quad_total * num_heads;

  const bool fast_h8_d32 = (num_heads == 8 && head_dim == 32);
  int H_i = static_cast<int>(num_heads);
  int Dh_i = static_cast<int>(head_dim);
  float inv_sqrt_dh = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

  if (n_gt128 > 0) {
    auto sJA = at::empty({total_p_elems}, f32_opts);
    auto sZ  = at::empty({total_p_elems}, f32_opts);
    auto sDL = at::empty({total_p_elems}, f32_opts);
    void* ja_p = sJA.data_ptr();
    void* z_p  = sZ.data_ptr();
    void* dl_p = sDL.data_ptr();
    unsigned gx = static_cast<unsigned>((max_len + 3) / 4);
    unsigned gy = static_cast<unsigned>(n_gt128 * num_heads);
    CUfunction fn1 = get_gen_func(dk, out_g_bf16 ? "c_attn_b2_stream_stage1_bf16g_gen_kernel"
                                                 : "c_attn_b2_stream_stage1_f32g_gen_kernel");
    void* args1[] = {&qkv_p, &go_p, &P_p, &dP_p, &uq_p, &ub_p, &has_ub_i,
                     &rp_p, &ce_p, &co_p, &qp_p, &ja_p, &z_p, &dl_p, &gq_p, &gg_p,
                     &n_nodes_i, &total_p_elems, &H_i, &Dh_i, &inv_sqrt_dh};
    CU_CHECK(cuLaunchKernel(fn1, gx, gy, 1, 128, 1, 1, 0, main_s, args1, nullptr));

    CUfunction fn2 = get_gen_func(dk, "c_attn_b2_stream_stage2_gen_kernel");
    void* args2[] = {&qkv_p, &go_p, &uq_p, &ja_p, &z_p, &dl_p,
                     &rp_p, &ce_p, &co_p, &qp_p, &gq_p, &gbH_p,
                     &n_nodes_i, &total_p_elems, &H_i, &Dh_i, &inv_sqrt_dh};
    CU_CHECK(cuLaunchKernel(fn2, gx, gy, 1, 128, 1, 1, 0, main_s, args2, nullptr));
  }

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64  = n_gt32 - n_gt64;
  const int64_t count_w32  = n_nodes - n_gt32;
  TORCH_CHECK(count_w128 <= (INT_MAX / num_heads) && count_w64 <= (INT_MAX / num_heads) && count_w32 <= (INT_MAX / num_heads),
              "c_attn_b2_sm120: grid.x overflow");

  const int active_buckets = (count_w128 > 0) + (count_w64 > 0) + (count_w32 > 0);
  const bool do_overlap = overlap_buckets && (!capturing) && (active_buckets >= 2);
  std::unique_lock<std::mutex> overlap_lock(get_launch_mutex(dev), std::defer_lock);
  StreamJoinGuard join_guard;
  if (do_overlap) {
    overlap_lock.lock();
    ensure_overlap_streams(dk);
    join_guard = StreamJoinGuard{main_s, dk.aux_s1, dk.aux_s2, dk.ev_done1, dk.ev_done2, false, false, true};
    CU_CHECK(cuEventRecord(dk.ev_start, main_s));
    if (count_w64 > 0) CU_CHECK(cuStreamWaitEvent(dk.aux_s1, dk.ev_start, 0));
    if (count_w32 > 0) CU_CHECK(cuStreamWaitEvent(dk.aux_s2, dk.ev_start, 0));
  }

  if (fast_h8_d32) {
    const int ti = (!has_dP) ? (use_tma ? 3 : 2) : (use_tma ? 1 : 0);
    auto launch = [&](CUfunction fn, int64_t count, int start, unsigned threads, unsigned smem, CUstream s) {
      int start_ord = start;
      void* args[] = {
          &qkv_p, &go_p, &P_p, &dP_p, &dL_p, &uq_p, &ub_p, &has_ub_i,
          &rp_p, &ce_p, &co_p, &qp_p, &gq_p, &gg_p, &gbH_p,
          &n_nodes_i, &start_ord, &total_p_elems};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * 8), 1, 1,
                              threads, 1, 1, smem, s, args, nullptr));
    };
    if (count_w128 > 0) launch(out_g_bf16 ? dk.b2_w128_bf16g[ti] : dk.b2_w128_f32g[ti], count_w128, static_cast<int>(n_gt128), 256, kB2W128Smem, main_s);
    if (count_w64 > 0) {
      launch(out_g_bf16 ? dk.b2_w64_bf16g[ti] : dk.b2_w64_f32g[ti], count_w64, static_cast<int>(n_gt64), 256, 0, do_overlap ? dk.aux_s1 : main_s);
      if (do_overlap) join_guard.launched1 = true;
    }
    if (count_w32 > 0) {
      launch(out_g_bf16 ? dk.b2_w32_bf16g[ti] : dk.b2_w32_f32g[ti], count_w32, static_cast<int>(n_gt32), 256, 0, do_overlap ? dk.aux_s2 : main_s);
      if (do_overlap) join_guard.launched2 = true;
    }
  } else {
    const char* suf = (head_dim <= 32) ? "_gen32" : (head_dim == 64 ? "_dh64" : "_gen64");
    const unsigned int sm_w64  = (head_dim <= 32) ? kB2W64Gen32Smem : kB2W64Gen64Smem;
    const unsigned int sm_w128 = (head_dim <= 32) ? kB2W128Smem     : kB2W128Gen64Smem;
    auto mk_name = [&](const char* w) -> std::string {
      std::string s = "c_attn_b2_sm120_";
      s += w;
      s += out_g_bf16 ? "_bf16g" : "_f32g";
      if (!has_dP) s += "_rdp";
      s += suf;
      return s;
    };
    CUfunction fn128 = (count_w128 > 0) ? get_gen_func(dk, mk_name("w128"), sm_w128) : nullptr;
    CUfunction fn64  = (count_w64  > 0) ? get_gen_func(dk, mk_name("w64"),  sm_w64)  : nullptr;
    CUfunction fn32  = (count_w32  > 0) ? get_gen_func(dk, mk_name("w32"))           : nullptr;

    auto launch_g = [&](CUfunction fn, int64_t count, int start, unsigned smem, CUstream s) {
      int start_ord = start;
      void* args[] = {
          &qkv_p, &go_p, &P_p, &dP_p, &uq_p, &ub_p, &has_ub_i,
          &rp_p, &ce_p, &co_p, &qp_p, &gq_p, &gg_p, &gbH_p,
          &n_nodes_i, &start_ord, &total_p_elems, &H_i, &Dh_i, &inv_sqrt_dh};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * num_heads), 1, 1,
                              256, 1, 1, smem, s, args, nullptr));
    };
    if (count_w128 > 0) launch_g(fn128, count_w128, static_cast<int>(n_gt128), sm_w128, main_s);
    if (count_w64 > 0) {
      launch_g(fn64, count_w64, static_cast<int>(n_gt64), sm_w64, do_overlap ? dk.aux_s1 : main_s);
      if (do_overlap) join_guard.launched1 = true;
    }
    if (count_w32 > 0) {
      launch_g(fn32, count_w32, static_cast<int>(n_gt32), 0, do_overlap ? dk.aux_s2 : main_s);
      if (do_overlap) join_guard.launched2 = true;
    }
  }

  if (do_overlap) join_guard.join_checked();

  if (n_edges > 0) {
    void* gb_p = grad_bias.data_ptr();
    int n_edges_i = static_cast<int>(n_edges);
    if (fast_h8_d32) {
      void* sargs[] = {&gbH_p, &gb_p, &n_edges_i};
      CU_CHECK(cuLaunchKernel(dk.sum_heads8, static_cast<unsigned>((n_edges + 255) / 256), 1, 1, 256, 1, 1, 0, main_s, sargs, nullptr));
    } else {
      CUfunction fn_sum = get_gen_func(dk, "sum_heads_gen_sm120_kernel");
      void* sargs[] = {&gbH_p, &gb_p, &n_edges_i, &H_i};
      CU_CHECK(cuLaunchKernel(fn_sum, static_cast<unsigned>((n_edges + 255) / 256), 1, 1, 256, 1, 1, 0, main_s, sargs, nullptr));
    }
  }
  return {grad_qkv, grad_bias, grad_g};
}

std::tuple<at::Tensor, at::Tensor> c_attn_b1_b2_sm120(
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
    bool use_tma,
    bool overlap_buckets,
    int64_t num_heads,
    int64_t head_dim) {
  TORCH_CHECK(num_heads >= 1 && num_heads <= 64 && head_dim >= 8 && head_dim <= 64,
              "c_attn_b1_b2_sm120: num_heads in [1,64], head_dim in [1,64] required");
  const int64_t D_e = num_heads * head_dim;
  TORCH_CHECK(qkv_f32.is_cuda() && qkv_f32.is_contiguous() && qkv_f32.scalar_type() == at::kFloat
              && qkv_f32.dim() == 2 && qkv_f32.size(1) == 3 * D_e,
              "c_attn_b1_b2_sm120: qkv_f32 must be contiguous CUDA FP32 [N, ", 3 * D_e, "]");
  TORCH_CHECK(grad_out_f32.is_cuda() && grad_out_f32.is_contiguous() && grad_out_f32.scalar_type() == at::kFloat
              && grad_out_f32.dim() == 2 && grad_out_f32.size(1) == D_e && grad_out_f32.size(0) == qkv_f32.size(0),
              "c_attn_b1_b2_sm120: grad_out_f32 must be contiguous CUDA FP32 [N, ", D_e, "]");
  TORCH_CHECK(qkv_f32.size(0) == 0 || ((reinterpret_cast<uintptr_t>(qkv_f32.data_ptr()) & 15u) == 0
              && (reinterpret_cast<uintptr_t>(grad_out_f32.data_ptr()) & 15u) == 0),
              "c_attn_b1_b2_sm120: qkv_f32 and grad_out_f32 must be 16-byte aligned");
  TORCH_CHECK(0 <= n_gt128 && n_gt128 <= n_gt64 && n_gt64 <= n_gt32 && n_gt32 <= n_nodes,
              "c_attn_b1_b2_sm120: invalid bucket bounds");
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges >= 0 && n_edges <= INT_MAX
              && quad_total >= 0 && quad_total <= (LLONG_MAX / num_heads),
              "c_attn_b1_b2_sm120: invalid n_nodes, n_edges, or quad_total");
  TORCH_CHECK(qkv_f32.size(0) == n_nodes + n_edges && qkv_f32.size(0) <= INT_MAX,
              "c_attn_b1_b2_sm120: qkv_f32.size(0) must equal n_nodes + n_edges");
  TORCH_CHECK(n_nodes > 0 || n_edges == 0,
              "c_attn_b1_b2_sm120: n_edges must be 0 when n_nodes == 0");
  if (n_nodes > 0) {
    TORCH_CHECK(max_len >= 1 && max_len <= INT_MAX - 15, "c_attn_b1_b2_sm120: invalid max_len");
    TORCH_CHECK(n_gt128 > 0 || max_len <= 128, "c_attn_b1_b2_sm120: max_len > 128 with n_gt128 == 0");
    TORCH_CHECK(n_gt128 == 0 || (max_len > 128 && n_gt128 <= 65535 / num_heads),
                "c_attn_b1_b2_sm120: invalid streaming bucket parameters");
    TORCH_CHECK(n_gt64 > 0 || max_len <= 64, "c_attn_b1_b2_sm120: max_len > 64 with n_gt64 == 0");
    TORCH_CHECK(n_gt32 > 0 || max_len <= 32, "c_attn_b1_b2_sm120: max_len > 32 with n_gt32 == 0");
    TORCH_CHECK(n_edges <= (LLONG_MAX - n_nodes) / 3, "c_attn_b1_b2_sm120: n_nodes + 3*n_edges overflow");
    const int64_t min_quad_total = n_nodes + 3 * n_edges;
    TORCH_CHECK(quad_total >= min_quad_total,
                "c_attn_b1_b2_sm120: quad_total (", quad_total, ") must be >= n_nodes + 3*n_edges (", min_quad_total, ")");
  }
  const int dev = qkv_f32.get_device();
  const bool has_prior = prior_dqkv_opt.has_value() && prior_dqkv_opt->defined();
  TORCH_CHECK(grad_out_f32.get_device() == dev, "c_attn_b1_b2_sm120: grad_out_f32 device mismatch");
  TORCH_CHECK(P.is_cuda() && P.is_contiguous() && P.scalar_type() == at::kFloat
              && P.get_device() == dev && P.numel() >= quad_total * num_heads,
              "c_attn_b1_b2_sm120: P must be contiguous CUDA FP32 on same device with numel >= quad_total*H");
  if (has_prior) {
    TORCH_CHECK(prior_dqkv_opt->is_cuda() && prior_dqkv_opt->is_contiguous()
                && prior_dqkv_opt->scalar_type() == at::kFloat
                && prior_dqkv_opt->get_device() == dev
                && prior_dqkv_opt->sizes() == qkv_f32.sizes()
                && (qkv_f32.size(0) == 0 || (reinterpret_cast<uintptr_t>(prior_dqkv_opt->data_ptr()) & 15u) == 0),
                "c_attn_b1_b2_sm120: prior_dqkv must be 16B-aligned contiguous CUDA FP32 matching qkv_f32");
  }
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.is_contiguous() && row_ptr.scalar_type() == at::kInt && row_ptr.get_device() == dev
              && csr_edges.is_cuda() && csr_edges.is_contiguous() && csr_edges.scalar_type() == at::kInt && csr_edges.get_device() == dev
              && center_order.is_cuda() && center_order.is_contiguous() && center_order.scalar_type() == at::kInt && center_order.get_device() == dev
              && quad_ptr.is_cuda() && quad_ptr.is_contiguous() && quad_ptr.scalar_type() == at::kInt && quad_ptr.get_device() == dev
              && row_ptr.numel() >= n_nodes + 1 && csr_edges.numel() >= n_edges
              && center_order.numel() >= n_nodes && quad_ptr.numel() >= n_nodes,
              "c_attn_b1_b2_sm120: CSR tensors must be contiguous CUDA int32 on same device");

  const c10::cuda::CUDAGuard guard(dev);
  const auto f32_opts = qkv_f32.options().dtype(at::kFloat);
  auto dqkv_out = at::empty(qkv_f32.sizes(),
                            f32_opts.dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  if (n_nodes == 0) {
    return {dqkv_out, at::zeros({n_edges}, f32_opts)};
  }
  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, f32_opts) : at::zeros({n_edges}, f32_opts);
  auto d_biasH = (n_edges > 0) ? at::empty({n_edges, num_heads}, f32_opts) : at::empty({0, num_heads}, f32_opts);

  const void* prior_p = has_prior ? prior_dqkv_opt->data_ptr() : nullptr;

  CUstream main_s = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const bool capturing = is_stream_capturing(main_s);
  auto& dk = get_kernels(dev, capturing);

  const void* g_p = grad_out_f32.data_ptr();
  const void* qkv_p = qkv_f32.data_ptr();
  const void* P_p = P.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  const void* qp_p = quad_ptr.data_ptr();
  void* dqkv_p = dqkv_out.data_ptr();
  void* dbH_p = (n_edges > 0) ? d_biasH.data_ptr() : nullptr;
  int n_nodes_i = static_cast<int>(n_nodes);
  int64_t total_p_elems = quad_total * num_heads;

  const bool fast_h8_d32 = (num_heads == 8 && head_dim == 32);
  int H_i = static_cast<int>(num_heads);
  int Dh_i = static_cast<int>(head_dim);
  float inv_sqrt_dh = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

  if (n_gt128 > 0) {
    auto sDL = at::empty({total_p_elems}, f32_opts);
    void* dl_p = sDL.data_ptr();
    unsigned gx = static_cast<unsigned>((max_len + 3) / 4);
    unsigned gy = static_cast<unsigned>(n_gt128 * num_heads);
    CUfunction fn1 = get_gen_func(dk, out_bf16 ? "c_attn_b1_b2_stream_pass1_bf16out_gen_kernel"
                                               : "c_attn_b1_b2_stream_pass1_f32out_gen_kernel");
    void* args1[] = {&g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p, &dl_p, &dqkv_p,
                     &n_nodes_i, &total_p_elems, &H_i, &Dh_i, &inv_sqrt_dh};
    CU_CHECK(cuLaunchKernel(fn1, gx, gy, 1, 128, 1, 1, 0, main_s, args1, nullptr));

    CUfunction fn2 = get_gen_func(dk, out_bf16 ? "c_attn_b1_b2_stream_pass2_bf16out_gen_kernel"
                                               : "c_attn_b1_b2_stream_pass2_f32out_gen_kernel");
    void* args2[] = {&g_p, &qkv_p, &P_p, &dl_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dbH_p,
                     &n_nodes_i, &total_p_elems, &H_i, &Dh_i, &inv_sqrt_dh};
    CU_CHECK(cuLaunchKernel(fn2, gx, gy, 1, 128, 1, 1, 0, main_s, args2, nullptr));
  }

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64  = n_gt32 - n_gt64;
  const int64_t count_w32  = n_nodes - n_gt32;
  TORCH_CHECK(count_w128 <= (INT_MAX / num_heads) && count_w64 <= (INT_MAX / num_heads) && count_w32 <= (INT_MAX / num_heads),
              "c_attn_b1_b2_sm120: grid.x overflow");

  const int active_buckets = (count_w128 > 0) + (count_w64 > 0) + (count_w32 > 0);
  const bool do_overlap = overlap_buckets && (!capturing) && (active_buckets >= 2);
  std::unique_lock<std::mutex> overlap_lock(get_launch_mutex(dev), std::defer_lock);
  StreamJoinGuard join_guard;
  if (do_overlap) {
    overlap_lock.lock();
    ensure_overlap_streams(dk);
    join_guard = StreamJoinGuard{main_s, dk.aux_s1, dk.aux_s2, dk.ev_done1, dk.ev_done2, false, false, true};
    CU_CHECK(cuEventRecord(dk.ev_start, main_s));
    if (count_w64 > 0) CU_CHECK(cuStreamWaitEvent(dk.aux_s1, dk.ev_start, 0));
    if (count_w32 > 0) CU_CHECK(cuStreamWaitEvent(dk.aux_s2, dk.ev_start, 0));
  }

  if (fast_h8_d32) {
    const int ti = use_tma ? 1 : 0;
    auto launch = [&](CUfunction fn, int64_t count, int start, unsigned threads, unsigned smem, CUstream s) {
      int start_ord = start;
      void* args[] = {
          &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
          &dqkv_p, &dbH_p, &n_nodes_i, &start_ord, &total_p_elems};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * 8), 1, 1,
                              threads, 1, 1, smem, s, args, nullptr));
    };
    if (count_w128 > 0) launch(out_bf16 ? dk.b1_b2_w128_bf16out[ti] : dk.b1_b2_w128_f32out[ti], count_w128, static_cast<int>(n_gt128), 256, kB1B2W128Smem, main_s);
    if (count_w64 > 0) {
      launch(out_bf16 ? dk.b1_b2_w64_bf16out[ti] : dk.b1_b2_w64_f32out[ti], count_w64, static_cast<int>(n_gt64), 256, 0, do_overlap ? dk.aux_s1 : main_s);
      if (do_overlap) join_guard.launched1 = true;
    }
    if (count_w32 > 0) {
      launch(out_bf16 ? dk.b1_b2_w32_bf16out[ti] : dk.b1_b2_w32_f32out[ti], count_w32, static_cast<int>(n_gt32), 128, 0, do_overlap ? dk.aux_s2 : main_s);
      if (do_overlap) join_guard.launched2 = true;
    }
  } else {
    const char* suf = (head_dim <= 32) ? "_gen32" : (head_dim == 64 ? "_dh64" : "_gen64");
    const unsigned int sm_w32  = (head_dim <= 32) ? kB1B2W32Gen32Smem  : kB1B2W32Gen64Smem;
    const unsigned int sm_w64  = (head_dim <= 32) ? kB1B2W64Gen32Smem  : kB1B2W64Gen64Smem;
    const unsigned int sm_w128 = (head_dim <= 32) ? kB1B2W128Gen32Smem : kB1B2W128Gen64Smem;
    auto mk_name = [&](const char* w) -> std::string {
      std::string s = "c_attn_b1_b2_sm120_";
      s += w;
      s += out_bf16 ? "_bf16out" : "_f32out";
      s += suf;
      return s;
    };
    CUfunction fn128 = (count_w128 > 0) ? get_gen_func(dk, mk_name("w128"), sm_w128) : nullptr;
    CUfunction fn64  = (count_w64  > 0) ? get_gen_func(dk, mk_name("w64"),  sm_w64)  : nullptr;
    CUfunction fn32  = (count_w32  > 0) ? get_gen_func(dk, mk_name("w32"),  sm_w32)  : nullptr;

    auto launch_g = [&](CUfunction fn, int64_t count, int start, unsigned smem, CUstream s) {
      int start_ord = start;
      void* args[] = {
          &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
          &dqkv_p, &dbH_p, &n_nodes_i, &start_ord, &total_p_elems, &H_i, &Dh_i, &inv_sqrt_dh};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * num_heads), 1, 1,
                              256, 1, 1, smem, s, args, nullptr));
    };
    if (count_w128 > 0) launch_g(fn128, count_w128, static_cast<int>(n_gt128), sm_w128, main_s);
    if (count_w64 > 0) {
      launch_g(fn64, count_w64, static_cast<int>(n_gt64), sm_w64, do_overlap ? dk.aux_s1 : main_s);
      if (do_overlap) join_guard.launched1 = true;
    }
    if (count_w32 > 0) {
      launch_g(fn32, count_w32, static_cast<int>(n_gt32), sm_w32, do_overlap ? dk.aux_s2 : main_s);
      if (do_overlap) join_guard.launched2 = true;
    }
  }

  if (do_overlap) join_guard.join_checked();

  if (n_edges > 0) {
    void* db_p = d_bias.data_ptr();
    int n_edges_i = static_cast<int>(n_edges);
    if (fast_h8_d32) {
      void* sargs[] = {&dbH_p, &db_p, &n_edges_i};
      CU_CHECK(cuLaunchKernel(dk.sum_heads8, static_cast<unsigned>((n_edges + 255) / 256), 1, 1, 256, 1, 1, 0, main_s, sargs, nullptr));
    } else {
      CUfunction fn_sum = get_gen_func(dk, "sum_heads_gen_sm120_kernel");
      void* sargs[] = {&dbH_p, &db_p, &n_edges_i, &H_i};
      CU_CHECK(cuLaunchKernel(fn_sum, static_cast<unsigned>((n_edges + 255) / 256), 1, 1, 256, 1, 1, 0, main_s, sargs, nullptr));
    }
  }
  return {dqkv_out, d_bias};
}

}  // namespace

TORCH_LIBRARY(c_sm120_attn_b2, m) {
  m.def("c_attn_b2_sm120(Tensor qkv_f32, Tensor grad_out_f32, Tensor P, Tensor? dP, Tensor? dL, Tensor u_qkv_f32, Tensor? u_log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total, bool out_g_bf16, bool use_tma, bool overlap_buckets, int num_heads=8, int head_dim=32) -> (Tensor, Tensor, Tensor)");
  m.def("c_attn_b1_b2_sm120(Tensor grad_out_f32, Tensor qkv_f32, Tensor P, Tensor? prior_dqkv_f32, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total, bool out_bf16, bool use_tma, bool overlap_buckets, int num_heads=8, int head_dim=32) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(c_sm120_attn_b2, CUDA, m) {
  m.impl("c_attn_b2_sm120", TORCH_FN(c_attn_b2_sm120));
  m.impl("c_attn_b1_b2_sm120", TORCH_FN(c_attn_b1_b2_sm120));
}
