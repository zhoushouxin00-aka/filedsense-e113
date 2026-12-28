#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

#include "kernels_sm120_cubin.h"

namespace {

#define CU_CHECK(expr)                                                           \
  do {                                                                           \
    CUresult _res = (expr);                                                      \
    if (_res != CUDA_SUCCESS) {                                                  \
      const char* _err = nullptr;                                                \
      cuGetErrorString(_res, &_err);                                             \
      throw std::runtime_error(std::string("CUDA Driver error: ") +              \
                               (_err ? _err : "unknown") + " at " + __FILE__ +   \
                               ":" + std::to_string(__LINE__));                  \
    }                                                                            \
  } while (0)

constexpr unsigned int kFwdW128Gen64Smem = 67584;
constexpr unsigned int kB1W64Gen64Smem   = 50176;
constexpr unsigned int kB1W128Gen64Smem  = 84000;

struct ModuleCache {
  CUmodule mod = nullptr;
  std::unordered_map<std::string, CUfunction> funcs;
  CUstream aux_s1 = nullptr;
  CUstream aux_s2 = nullptr;
  CUevent ev_start = nullptr;
  CUevent ev_done1 = nullptr;
  CUevent ev_done2 = nullptr;
  bool overlap_ready = false;
  std::mutex launch_mu;
};

std::mutex g_mod_mu;
std::unordered_map<int, ModuleCache> g_mods;

bool is_stream_capturing(CUstream stream) {
  CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
  CUresult res = cuStreamIsCapturing(stream, &cap);
  if (res != CUDA_SUCCESS) return true;
  return cap != CU_STREAM_CAPTURE_STATUS_NONE;
}

bool use_bucket_overlap(CUstream stream) {
  const char* env = std::getenv("SM120_ATTN_FWD_B1_OVERLAP");
  if (env) {
    std::string v(env);
    v.erase(v.begin(), std::find_if(v.begin(), v.end(), [](unsigned char ch) { return !std::isspace(ch); }));
    v.erase(std::find_if(v.rbegin(), v.rend(), [](unsigned char ch) { return !std::isspace(ch); }).base(), v.end());
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
  }
  if (is_stream_capturing(stream)) return false;
  return true;
}

ModuleCache& get_module_cache(int dev) {
  std::lock_guard<std::mutex> lk(g_mod_mu);
  auto& cache = g_mods[dev];
  if (cache.mod == nullptr) {
    CUmodule tmp_mod = nullptr;
    CU_CHECK(cuModuleLoadDataEx(&tmp_mod, kKernelsSm120Cubin, 0, nullptr, nullptr));
    cache.mod = tmp_mod;
  }
  return cache;
}

void ensure_overlap_streams(ModuleCache& cache) {
  if (cache.overlap_ready) return;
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
  cache.aux_s1 = s1;
  cache.aux_s2 = s2;
  cache.ev_start = e0;
  cache.ev_done1 = e1;
  cache.ev_done2 = e2;
  cache.overlap_ready = true;
}

CUfunction get_func(int dev, const char* name, unsigned int max_dyn_smem = 0) {
  std::lock_guard<std::mutex> lk(g_mod_mu);
  auto& cache = g_mods[dev];
  if (cache.mod == nullptr) {
    CUmodule tmp_mod = nullptr;
    CU_CHECK(cuModuleLoadDataEx(&tmp_mod, kKernelsSm120Cubin, 0, nullptr, nullptr));
    cache.mod = tmp_mod;
  }
  auto it = cache.funcs.find(name);
  if (it != cache.funcs.end()) return it->second;
  CUfunction fn = nullptr;
  CU_CHECK(cuModuleGetFunction(&fn, cache.mod, name));
  if (max_dyn_smem > 49152) {
    CU_CHECK(cuFuncSetAttribute(
        fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(max_dyn_smem)));
  }
  cache.funcs.emplace(name, fn);
  return fn;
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
      if (l1) {
        CU_CHECK(cuEventRecord(ev_done1, aux_s1));
        CU_CHECK(cuStreamWaitEvent(main_s, ev_done1, 0));
      }
      if (l2) {
        CU_CHECK(cuEventRecord(ev_done2, aux_s2));
        CU_CHECK(cuStreamWaitEvent(main_s, ev_done2, 0));
      }
    } catch (...) {
      if (l1) cuStreamSynchronize(aux_s1);
      if (l2) cuStreamSynchronize(aux_s2);
      throw;
    }
  }

  ~StreamJoinGuard() {
    if (!active) return;
    if (launched1) {
      if (cuEventRecord(ev_done1, aux_s1) != CUDA_SUCCESS ||
          cuStreamWaitEvent(main_s, ev_done1, 0) != CUDA_SUCCESS) {
        cuStreamSynchronize(aux_s1);
      }
    }
    if (launched2) {
      if (cuEventRecord(ev_done2, aux_s2) != CUDA_SUCCESS ||
          cuStreamWaitEvent(main_s, ev_done2, 0) != CUDA_SUCCESS) {
        cuStreamSynchronize(aux_s2);
      }
    }
  }
};

std::tuple<at::Tensor, at::Tensor> c_attn_fwd_impl(
    const at::Tensor& qkv,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    const at::Tensor& quad_ptr,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len_gt64,
    int64_t quad_total,
    int64_t prec_mode,
    int64_t num_heads,
    int64_t head_dim) {
  TORCH_CHECK(num_heads >= 1 && num_heads <= 64 && head_dim >= 8 && head_dim <= 64,
              "c_attn_fwd: num_heads must be in [1,64] and head_dim in [1,64], got H=",
              num_heads, " Dh=", head_dim);
  const int64_t D_e = num_heads * head_dim;
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == at::kFloat
              && qkv.dim() == 2 && qkv.size(1) == 3 * D_e,
              "c_attn_fwd: qkv must be contiguous CUDA FP32 [N, ", 3 * D_e, "]");
  TORCH_CHECK(prec_mode == 0 || prec_mode == 1, "c_attn_fwd: prec_mode must be 0 or 1, got ", prec_mode);
  TORCH_CHECK(qkv.size(0) == 0 || (reinterpret_cast<std::uintptr_t>(qkv.const_data_ptr<float>()) % 16 == 0),
              "c_attn_fwd: qkv must be 16-byte aligned");
  TORCH_CHECK(0 <= n_gt128 && n_gt128 <= n_gt64 && n_gt64 <= n_gt32 && n_gt32 <= n_nodes,
              "c_attn_fwd: invalid bucket bounds");
  TORCH_CHECK(n_nodes <= INT_MAX && quad_total >= 0 && quad_total <= (LLONG_MAX / num_heads),
              "c_attn_fwd: invalid n_nodes or quad_total");
  TORCH_CHECK(qkv.size(0) >= n_nodes && qkv.size(0) <= INT_MAX, "c_attn_fwd: invalid qkv.size(0)");
  const int64_t inferred_edges = qkv.size(0) - n_nodes;
  TORCH_CHECK(n_nodes > 0 || inferred_edges == 0,
              "c_attn_fwd: n_edges (qkv.size(0) - n_nodes) must be 0 when n_nodes == 0");
  if (n_nodes > 0) {
    TORCH_CHECK(inferred_edges <= (LLONG_MAX - n_nodes) / 3,
                "c_attn_fwd: n_nodes + 3*n_edges overflow");
    const int64_t min_quad_total = n_nodes + 3 * inferred_edges;
    TORCH_CHECK(quad_total >= min_quad_total,
                "c_attn_fwd: quad_total (", quad_total, ") must be >= n_nodes + 3*n_edges (", min_quad_total, ")");
  }
  TORCH_CHECK(n_gt128 == 0 || (max_len_gt64 > 128 && max_len_gt64 <= INT_MAX - 15 && n_gt128 <= 65535 / num_heads),
              "c_attn_fwd: invalid streaming bucket parameters");
  const int dev = qkv.get_device();
  TORCH_CHECK(log_cutoff.is_cuda() && log_cutoff.is_contiguous() && log_cutoff.scalar_type() == at::kFloat
              && log_cutoff.get_device() == dev && log_cutoff.numel() >= inferred_edges,
              "c_attn_fwd: log_cutoff must be contiguous CUDA FP32 on same device with numel >= n_edges");
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.is_contiguous() && row_ptr.scalar_type() == at::kInt && row_ptr.get_device() == dev
              && csr_edges.is_cuda() && csr_edges.is_contiguous() && csr_edges.scalar_type() == at::kInt && csr_edges.get_device() == dev
              && center_order.is_cuda() && center_order.is_contiguous() && center_order.scalar_type() == at::kInt && center_order.get_device() == dev
              && quad_ptr.is_cuda() && quad_ptr.is_contiguous() && quad_ptr.scalar_type() == at::kInt && quad_ptr.get_device() == dev,
              "c_attn_fwd: CSR tensors must be contiguous CUDA int32 on same device");
  TORCH_CHECK(row_ptr.numel() >= n_nodes + 1
              && csr_edges.numel() >= inferred_edges
              && center_order.numel() >= n_nodes
              && quad_ptr.numel() >= n_nodes,
              "c_attn_fwd: CSR tensor capacities too small for n_nodes/n_edges");
  const c10::cuda::CUDAGuard guard(dev);
  auto stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const int64_t total_tokens = qkv.size(0);
  auto out = at::empty({total_tokens, D_e}, qkv.options());
  auto P = at::empty({quad_total * num_heads}, qkv.options());
  if (n_nodes == 0) return {out, P};

  const float* qkv_p = qkv.const_data_ptr<float>();
  const float* lc_p = log_cutoff.const_data_ptr<float>();
  const int32_t* rp_p = row_ptr.const_data_ptr<int32_t>();
  const int32_t* ce_p = csr_edges.const_data_ptr<int32_t>();
  const int32_t* co_p = center_order.const_data_ptr<int32_t>();
  const int32_t* qp_p = quad_ptr.const_data_ptr<int32_t>();
  float* out_p = out.mutable_data_ptr<float>();
  float* P_p = P.mutable_data_ptr<float>();
  int n_nodes_i = static_cast<int>(n_nodes);
  int64_t total_p_elems = quad_total * num_heads;

  const bool fast_h8_d32 = (num_heads == 8 && head_dim == 32);
  int H_i = static_cast<int>(num_heads);
  int Dh_i = static_cast<int>(head_dim);
  float inv_sqrt_dh = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
  float scale_log2e = static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(head_dim)));

  if (n_gt128 > 0) {
    unsigned gx = static_cast<unsigned>((max_len_gt64 + 15) / 16);
    unsigned gy = static_cast<unsigned>(n_gt128 * num_heads);
    if (fast_h8_d32) {
      void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &qp_p, &out_p, &P_p, &n_nodes_i, &total_p_elems};
      CUfunction fn = get_func(dev, "sm120_attn_fwd_streaming");
      CU_CHECK(cuLaunchKernel(fn, gx, gy, 1, 128, 1, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &qp_p, &out_p, &P_p, &n_nodes_i, &total_p_elems,
                      &H_i, &Dh_i, &inv_sqrt_dh};
      CUfunction fn = get_func(dev, "sm120_attn_fwd_streaming_gen");
      CU_CHECK(cuLaunchKernel(fn, gx, gy, 1, 128, 1, 1, 0, stream, args, nullptr));
    }
  }

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;
  TORCH_CHECK(count_w128 <= (INT_MAX / num_heads) && count_w64 <= (INT_MAX / num_heads) && count_w32 <= (INT_MAX / num_heads),
              "c_attn_fwd: grid.x overflow");
  const int active_buckets = (count_w128 > 0) + (count_w64 > 0) + (count_w32 > 0);
  const bool do_overlap = use_bucket_overlap(stream) && (active_buckets >= 2);

  const char* suffix = fast_h8_d32 ? "" : (head_dim <= 32 ? "_gen32" : (head_dim == 64 ? "_dh64" : "_gen64"));
  const unsigned int smem_w128 = (!fast_h8_d32 && head_dim > 32) ? kFwdW128Gen64Smem : 0u;
  auto pick_fwd_name = [&](const char* w) -> std::string {
    std::string s = "sm120_attn_fwd_";
    s += w;
    s += (prec_mode == 0) ? "_tf32" : "_3xtf32";
    s += suffix;
    return s;
  };

  CUfunction fn_w128 = (count_w128 > 0) ? get_func(dev, pick_fwd_name("w128").c_str(), smem_w128) : nullptr;
  CUfunction fn_w64  = (count_w64  > 0) ? get_func(dev, pick_fwd_name("w64").c_str())  : nullptr;
  CUfunction fn_w32  = (count_w32  > 0) ? get_func(dev, pick_fwd_name("w32").c_str())  : nullptr;

  auto launch_fwd = [&](CUfunction fn, int64_t count, int start, unsigned threads, unsigned smem, CUstream s) {
    int start_ord = start;
    if (fast_h8_d32) {
      void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &qp_p, &out_p, &P_p, &n_nodes_i, &start_ord, &total_p_elems};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * 8), 1, 1, threads, 1, 1, 0, s, args, nullptr));
    } else {
      void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &qp_p, &out_p, &P_p, &n_nodes_i, &start_ord, &total_p_elems,
                      &H_i, &Dh_i, &scale_log2e};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * num_heads), 1, 1, threads, 1, 1, smem, s, args, nullptr));
    }
  };

  if (do_overlap) {
    auto& cache = get_module_cache(dev);
    std::lock_guard<std::mutex> lk(cache.launch_mu);
    ensure_overlap_streams(cache);
    StreamJoinGuard join_guard{stream, cache.aux_s1, cache.aux_s2, cache.ev_done1, cache.ev_done2, false, false, true};
    CU_CHECK(cuEventRecord(cache.ev_start, stream));
    if (count_w128 > 0) launch_fwd(fn_w128, count_w128, static_cast<int>(n_gt128), 256, smem_w128, stream);
    if (count_w64 > 0) {
      CU_CHECK(cuStreamWaitEvent(cache.aux_s1, cache.ev_start, 0));
      launch_fwd(fn_w64, count_w64, static_cast<int>(n_gt64), 128, 0, cache.aux_s1);
      join_guard.launched1 = true;
    }
    if (count_w32 > 0) {
      CU_CHECK(cuStreamWaitEvent(cache.aux_s2, cache.ev_start, 0));
      launch_fwd(fn_w32, count_w32, static_cast<int>(n_gt32), 64, 0, cache.aux_s2);
      join_guard.launched2 = true;
    }
    join_guard.join_checked();
  } else {
    if (count_w128 > 0) launch_fwd(fn_w128, count_w128, static_cast<int>(n_gt128), 256, smem_w128, stream);
    if (count_w64 > 0)  launch_fwd(fn_w64,  count_w64,  static_cast<int>(n_gt64),  128, 0,         stream);
    if (count_w32 > 0)  launch_fwd(fn_w32,  count_w32,  static_cast<int>(n_gt32),  64,  0,         stream);
  }

  return {out, P};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_attn_b1_impl(
    const at::Tensor& grad_out,
    const at::Tensor& qkv,
    const at::Tensor& P,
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
    bool save_for_b2,
    int64_t prec_mode,
    int64_t num_heads,
    int64_t head_dim) {
  TORCH_CHECK(num_heads >= 1 && num_heads <= 64 && head_dim >= 8 && head_dim <= 64,
              "c_attn_b1: num_heads must be in [1,64] and head_dim in [1,64], got H=",
              num_heads, " Dh=", head_dim);
  const int64_t D_e = num_heads * head_dim;
  TORCH_CHECK(grad_out.is_cuda() && grad_out.is_contiguous() && grad_out.scalar_type() == at::kFloat
              && grad_out.dim() == 2 && grad_out.size(1) == D_e,
              "c_attn_b1: grad_out must be contiguous CUDA FP32 [N, ", D_e, "]");
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == at::kFloat
              && qkv.dim() == 2 && qkv.size(1) == 3 * D_e && qkv.size(0) == grad_out.size(0),
              "c_attn_b1: qkv must be contiguous CUDA FP32 [N, ", 3 * D_e, "] matching grad_out.size(0)");
  TORCH_CHECK(prec_mode == 0 || prec_mode == 1 || prec_mode == 2,
              "c_attn_b1: prec_mode must be 0 (1xTF32), 1 (3xTF32), or 2 (2xTF32), got ", prec_mode);
  TORCH_CHECK(qkv.size(0) == 0 || ((reinterpret_cast<std::uintptr_t>(qkv.const_data_ptr<float>()) & 15u) == 0
              && (reinterpret_cast<std::uintptr_t>(grad_out.const_data_ptr<float>()) & 15u) == 0),
              "c_attn_b1: qkv and grad_out must be 16-byte aligned");
  TORCH_CHECK(0 <= n_gt128 && n_gt128 <= n_gt64 && n_gt64 <= n_gt32 && n_gt32 <= n_nodes,
              "c_attn_b1: invalid bucket bounds");
  TORCH_CHECK(n_nodes <= INT_MAX && n_edges >= 0 && n_edges <= INT_MAX
              && quad_total >= 0 && quad_total <= (LLONG_MAX / num_heads),
              "c_attn_b1: invalid n_nodes, n_edges, or quad_total");
  TORCH_CHECK(qkv.size(0) == n_nodes + n_edges && qkv.size(0) <= INT_MAX,
              "c_attn_b1: invalid qkv.size(0)");
  TORCH_CHECK(n_nodes > 0 || n_edges == 0,
              "c_attn_b1: n_edges must be 0 when n_nodes == 0");
  if (n_nodes > 0) {
    TORCH_CHECK(max_len >= 1 && max_len <= INT_MAX - 15,
                "c_attn_b1: max_len must be in [1, INT_MAX-15] for non-empty graph");
    TORCH_CHECK(n_gt128 > 0 || max_len <= 128, "c_attn_b1: max_len > 128 with n_gt128 == 0");
    TORCH_CHECK(n_gt128 == 0 || (max_len > 128 && n_gt128 <= 65535 / num_heads),
                "c_attn_b1: invalid streaming bucket parameters");
    TORCH_CHECK(n_gt64 > 0 || max_len <= 64, "c_attn_b1: max_len > 64 with n_gt64 == 0");
    TORCH_CHECK(n_gt32 > 0 || max_len <= 32, "c_attn_b1: max_len > 32 with n_gt32 == 0");
    TORCH_CHECK(n_edges <= (LLONG_MAX - n_nodes) / 3,
                "c_attn_b1: n_nodes + 3*n_edges overflow");
    const int64_t min_quad_total = n_nodes + 3 * n_edges;
    TORCH_CHECK(quad_total >= min_quad_total,
                "c_attn_b1: quad_total (", quad_total, ") must be >= n_nodes + 3*n_edges (", min_quad_total, ")");
  }
  const int dev = qkv.get_device();
  TORCH_CHECK(grad_out.get_device() == dev, "c_attn_b1: grad_out device mismatch");
  TORCH_CHECK(P.is_cuda() && P.is_contiguous() && P.scalar_type() == at::kFloat
              && P.get_device() == dev && P.numel() >= quad_total * num_heads,
              "c_attn_b1: P must be contiguous CUDA FP32 on same device with numel >= quad_total * H");
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.is_contiguous() && row_ptr.scalar_type() == at::kInt && row_ptr.get_device() == dev
              && csr_edges.is_cuda() && csr_edges.is_contiguous() && csr_edges.scalar_type() == at::kInt && csr_edges.get_device() == dev
              && center_order.is_cuda() && center_order.is_contiguous() && center_order.scalar_type() == at::kInt && center_order.get_device() == dev
              && quad_ptr.is_cuda() && quad_ptr.is_contiguous() && quad_ptr.scalar_type() == at::kInt && quad_ptr.get_device() == dev,
              "c_attn_b1: CSR tensors must be contiguous CUDA int32 on same device");
  TORCH_CHECK(row_ptr.numel() >= n_nodes + 1
              && csr_edges.numel() >= n_edges
              && center_order.numel() >= n_nodes
              && quad_ptr.numel() >= n_nodes,
              "c_attn_b1: CSR tensor capacities too small for n_nodes/n_edges");
  const c10::cuda::CUDAGuard guard(dev);
  auto stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  auto dqkv = at::empty_like(qkv);
  if (n_nodes == 0) {
    auto d_bias = at::zeros({n_edges}, qkv.options());
    auto dP = at::empty({save_for_b2 ? quad_total * num_heads : 0}, qkv.options());
    auto dL = at::empty({save_for_b2 ? quad_total * num_heads : 0}, qkv.options());
    return {dqkv, d_bias, dP, dL};
  }

  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, qkv.options()) : at::zeros({n_edges}, qkv.options());
  auto d_biasH = (n_edges > 0) ? at::empty({n_edges, num_heads}, qkv.options()) : at::empty({0, num_heads}, qkv.options());
  const bool fast_h8_d32_alloc = (num_heads == 8 && head_dim == 32);
  const bool need_stream_buf = (n_gt128 > 0);
  const bool need_dp_buf = save_for_b2 || (need_stream_buf && fast_h8_d32_alloc);
  auto dP = at::empty({need_dp_buf ? quad_total * num_heads : 0}, qkv.options());
  auto dL = at::empty({(save_for_b2 || need_stream_buf) ? quad_total * num_heads : 0}, qkv.options());

  const float* go_p = grad_out.const_data_ptr<float>();
  const float* qkv_p = qkv.const_data_ptr<float>();
  const float* P_p = P.const_data_ptr<float>();
  const int32_t* rp_p = row_ptr.const_data_ptr<int32_t>();
  const int32_t* ce_p = csr_edges.const_data_ptr<int32_t>();
  const int32_t* co_p = center_order.const_data_ptr<int32_t>();
  const int32_t* qp_p = quad_ptr.const_data_ptr<int32_t>();
  float* dqkv_p = dqkv.mutable_data_ptr<float>();
  float* dbH_p = (n_edges > 0) ? d_biasH.mutable_data_ptr<float>() : nullptr;
  float* dP_p = (dP.numel() > 0) ? dP.mutable_data_ptr<float>() : nullptr;
  float* dL_p = (dL.numel() > 0) ? dL.mutable_data_ptr<float>() : nullptr;
  int n_nodes_i = static_cast<int>(n_nodes);
  int64_t total_p_elems = quad_total * num_heads;

  const bool fast_h8_d32 = (num_heads == 8 && head_dim == 32);
  int H_i = static_cast<int>(num_heads);
  int Dh_i = static_cast<int>(head_dim);
  float inv_sqrt_dh = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

  if (n_gt128 > 0) {
    unsigned gx = static_cast<unsigned>((max_len + 15) / 16);
    unsigned gy = static_cast<unsigned>(n_gt128 * num_heads);
    if (fast_h8_d32) {
      void* args1[] = {&go_p, &qkv_p, &P_p, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dP_p, &dL_p, &n_nodes_i, &total_p_elems};
      CUfunction fn1 = get_func(dev, save_for_b2 ? "sm120_attn_b1_stream_pass1_s1" : "sm120_attn_b1_stream_pass1_s0");
      CU_CHECK(cuLaunchKernel(fn1, gx, gy, 1, 128, 1, 1, 0, stream, args1, nullptr));
      const float* dL_cp = dL.const_data_ptr<float>();
      void* args2[] = {&go_p, &qkv_p, &P_p, &dL_cp, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dbH_p, &n_nodes_i, &total_p_elems};
      CUfunction fn2 = get_func(dev, "sm120_attn_b1_stream_pass2");
      CU_CHECK(cuLaunchKernel(fn2, gx, gy, 1, 128, 1, 1, 0, stream, args2, nullptr));
    } else {
      void* args1[] = {&go_p, &qkv_p, &P_p, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dP_p, &dL_p, &n_nodes_i, &total_p_elems,
                       &H_i, &Dh_i, &inv_sqrt_dh};
      CUfunction fn1 = get_func(dev, save_for_b2 ? "sm120_attn_b1_stream_pass1_s1_gen" : "sm120_attn_b1_stream_pass1_s0_gen");
      CU_CHECK(cuLaunchKernel(fn1, gx, gy, 1, 128, 1, 1, 0, stream, args1, nullptr));
      const float* dL_cp = dL.const_data_ptr<float>();
      void* args2[] = {&go_p, &qkv_p, &P_p, &dL_cp, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dbH_p, &n_nodes_i, &total_p_elems,
                       &H_i, &Dh_i, &inv_sqrt_dh};
      CUfunction fn2 = get_func(dev, "sm120_attn_b1_stream_pass2_gen");
      CU_CHECK(cuLaunchKernel(fn2, gx, gy, 1, 128, 1, 1, 0, stream, args2, nullptr));
    }
  }

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;
  TORCH_CHECK(count_w128 <= (INT_MAX / num_heads) && count_w64 <= (INT_MAX / num_heads) && count_w32 <= (INT_MAX / num_heads),
              "c_attn_b1: grid.x overflow");

  const char* suffix = fast_h8_d32 ? "" : (head_dim <= 32 ? "_gen32" : (head_dim == 64 ? "_dh64" : "_gen64"));
  const unsigned int smem_w64  = (!fast_h8_d32 && head_dim > 32) ? kB1W64Gen64Smem  : 0u;
  const unsigned int smem_w128 = (!fast_h8_d32 && head_dim > 32) ? kB1W128Gen64Smem : 0u;
  auto pick_b1_name = [&](const char* w) -> std::string {
    std::string s = "sm120_attn_b1_";
    s += w;
    s += save_for_b2 ? "_s1_" : "_s0_";
    if (prec_mode == 0) s += "tf32";
    else if (prec_mode == 2) s += "2xtf32";
    else s += "3xtf32";
    s += suffix;
    return s;
  };

  const int active_buckets = (count_w128 > 0) + (count_w64 > 0) + (count_w32 > 0);
  const bool do_overlap = use_bucket_overlap(stream) && (active_buckets >= 2);

  CUfunction fn_w128 = (count_w128 > 0) ? get_func(dev, pick_b1_name("w128").c_str(), smem_w128) : nullptr;
  CUfunction fn_w64  = (count_w64  > 0) ? get_func(dev, pick_b1_name("w64").c_str(),  smem_w64)  : nullptr;
  CUfunction fn_w32  = (count_w32  > 0) ? get_func(dev, pick_b1_name("w32").c_str())             : nullptr;

  auto launch_b1 = [&](CUfunction fn, int64_t count, int start, unsigned threads, unsigned smem, CUstream s) {
    int start_ord = start;
    if (fast_h8_d32) {
      void* args[] = {&go_p, &qkv_p, &P_p, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dbH_p, &dP_p, &dL_p, &n_nodes_i, &start_ord, &total_p_elems};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * 8), 1, 1, threads, 1, 1, 0, s, args, nullptr));
    } else {
      void* args[] = {&go_p, &qkv_p, &P_p, &rp_p, &ce_p, &co_p, &qp_p, &dqkv_p, &dbH_p, &dP_p, &dL_p, &n_nodes_i, &start_ord, &total_p_elems,
                      &H_i, &Dh_i, &inv_sqrt_dh};
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>(count * num_heads), 1, 1, threads, 1, 1, smem, s, args, nullptr));
    }
  };

  if (do_overlap) {
    auto& cache = get_module_cache(dev);
    std::lock_guard<std::mutex> lk(cache.launch_mu);
    ensure_overlap_streams(cache);
    StreamJoinGuard join_guard{stream, cache.aux_s1, cache.aux_s2, cache.ev_done1, cache.ev_done2, false, false, true};
    CU_CHECK(cuEventRecord(cache.ev_start, stream));
    if (count_w128 > 0) launch_b1(fn_w128, count_w128, static_cast<int>(n_gt128), 256, smem_w128, stream);
    if (count_w64 > 0) {
      CU_CHECK(cuStreamWaitEvent(cache.aux_s1, cache.ev_start, 0));
      launch_b1(fn_w64, count_w64, static_cast<int>(n_gt64), 256, smem_w64, cache.aux_s1);
      join_guard.launched1 = true;
    }
    if (count_w32 > 0) {
      CU_CHECK(cuStreamWaitEvent(cache.aux_s2, cache.ev_start, 0));
      launch_b1(fn_w32, count_w32, static_cast<int>(n_gt32), 64, 0, cache.aux_s2);
      join_guard.launched2 = true;
    }
    join_guard.join_checked();
  } else {
    if (count_w128 > 0) launch_b1(fn_w128, count_w128, static_cast<int>(n_gt128), 256, smem_w128, stream);
    if (count_w64 > 0)  launch_b1(fn_w64,  count_w64,  static_cast<int>(n_gt64),  256, smem_w64,  stream);
    if (count_w32 > 0)  launch_b1(fn_w32,  count_w32,  static_cast<int>(n_gt32),  64,  0,         stream);
  }

  if (n_edges > 0) {
    const float* dbH_cp = d_biasH.const_data_ptr<float>();
    float* db_p = d_bias.mutable_data_ptr<float>();
    int ne = static_cast<int>(n_edges);
    if (fast_h8_d32) {
      void* args[] = {&dbH_cp, &db_p, &ne};
      CUfunction fn = get_func(dev, "sm120_sum_heads8");
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>((n_edges + 255) / 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&dbH_cp, &db_p, &ne, &H_i};
      CUfunction fn = get_func(dev, "sm120_sum_heads_gen");
      CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned>((n_edges + 255) / 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    }
  }

  if (!save_for_b2 && need_stream_buf) {
    dP = at::empty({0}, qkv.options());
    dL = at::empty({0}, qkv.options());
  }
  return {dqkv, d_bias, dP, dL};
}

}  // namespace

TORCH_LIBRARY(sm120_attn_fwd_b1, m) {
  m.def(
      "c_attn_fwd(Tensor qkv, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, "
      "Tensor center_order, Tensor quad_ptr, int n_nodes, int n_gt128, int n_gt64, "
      "int n_gt32, int max_len_gt64, int quad_total, int prec_mode=0, "
      "int num_heads=8, int head_dim=32) -> (Tensor, Tensor)");
  m.def(
      "c_attn_b1(Tensor grad_out, Tensor qkv, Tensor P, Tensor row_ptr, Tensor csr_edges, "
      "Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, "
      "int n_gt64, int n_gt32, int max_len, int quad_total, bool save_for_b2, "
      "int prec_mode=0, int num_heads=8, int head_dim=32) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(sm120_attn_fwd_b1, CUDA, m) {
  m.impl("c_attn_fwd", &c_attn_fwd_impl);
  m.impl("c_attn_b1", &c_attn_b1_impl);
}
