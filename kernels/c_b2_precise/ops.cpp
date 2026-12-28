#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda.h>
#include <torch/library.h>
#include <torch/version.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <atomic>
#include <climits>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts256 = 660;  // 6 CTAs/SM on 110-SM sm_120 (100% occupancy for 256-thread CTAs)
constexpr int kMaxParts128 = 880;  // 8 CTAs/SM on 110-SM sm_120 (1024 threads/SM for 128-thread CTAs)
constexpr size_t kMinWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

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

#define CUBLASLT_CHECK(expr)                                                    \
  do {                                                                          \
    cublasStatus_t _st = (expr);                                                \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, "cuBLASLt error in ", #expr,      \
                ": status=", (int)_st);                                         \
  } while (0)

struct DeviceKernels {
  bool loaded = false;
  CUmodule mod = nullptr;
  CUfunction gemm_3xtf32_nt_f32 = nullptr;
  CUfunction gemm_3xtf32_nn_f32 = nullptr;
  CUfunction rms_norm_fwd_f32_and_bf16 = nullptr;
  CUfunction gate_fwd_f32_and_h_bf16 = nullptr;
  CUfunction add_bias_residual_w256_inplace = nullptr;
  CUfunction gate_b1_f32_save_dp_bf16 = nullptr;
  CUfunction rms_res_b1_f32_save_dy_bf16 = nullptr;
  CUfunction rms_b2_f32_dual = nullptr;
  CUfunction gate_b2_f32_dual = nullptr;
  CUfunction cast_dy_colsum_db2 = nullptr;
  CUfunction gate_bwd_accum_f32_dual_db1_prior = nullptr;
  CUfunction gate_bwd_accum_f32_dual_db1_noprior = nullptr;
  CUfunction col_sum_f32_cast_bf16_w1024 = nullptr;
  CUfunction rms_res_bwd_f32_skip = nullptr;
  CUfunction rms_res_bwd_f32_noskip = nullptr;
  CUfunction rms_res_bwd_f32_skip_prior = nullptr;
  CUfunction rms_res_bwd_f32_noskip_prior = nullptr;
  CUfunction reduce_partials_f32 = nullptr;
  CUfunction silu_fwd_f32_and_hx_bf16 = nullptr;
  CUfunction silu_b1_f32_save_dp_dy_bf16 = nullptr;
  CUfunction cast_f32_to_bf16_vec4 = nullptr;
  CUfunction silu_b2_f32_dual = nullptr;
  CUfunction silu_bwd_accum_f32_dual_db1_prior = nullptr;
  CUfunction silu_bwd_accum_f32_dual_db1_noprior = nullptr;
  CUfunction col_sum_f32_cast_bf16_w512 = nullptr;
  //  Arbitrary-width Edge-FFN + Proj-RMSNorm + MXFP8 kernels
  CUfunction rms_norm_fwd_f32_and_bf16_gen = nullptr;
  CUfunction gate_fwd_f32_and_h_bf16_gen = nullptr;
  CUfunction add_bias_residual_gen_inplace = nullptr;
  CUfunction gate_b1_f32_save_dp_bf16_gen = nullptr;
  CUfunction rms_res_b1_f32_save_dy_bf16_gen = nullptr;
  CUfunction rms_b2_f32_dual_gen = nullptr;
  CUfunction gate_b2_f32_dual_gen = nullptr;
  CUfunction gate_b2_bf16_up_dual_gen = nullptr;
  CUfunction cast_dy_colsum_db2_gen = nullptr;
  CUfunction gate_bwd_accum_f32_dual_db1_prior_gen = nullptr;
  CUfunction gate_bwd_accum_f32_dual_db1_noprior_gen = nullptr;
  CUfunction rms_res_bwd_f32_skip_gen = nullptr;
  CUfunction rms_res_bwd_f32_noskip_gen = nullptr;
  CUfunction rms_res_bwd_f32_skip_prior_gen = nullptr;
  CUfunction rms_res_bwd_f32_noskip_prior_gen = nullptr;
  CUfunction rms_res_b1_proj_bf16_gen = nullptr;
  CUfunction rms_b2_proj_bf16_only_gen = nullptr;
  CUfunction rms_b2_proj_bf16_f32_gen = nullptr;
  CUfunction rms_fwd_mxfp8_gen = nullptr;
  CUfunction rms_res_b1_proj_mxfp8_gen = nullptr;
  CUfunction rms_b2_proj_mxfp8_gen = nullptr;
  CUfunction cast_dy_colsum_mxfp8_gen = nullptr;
  CUfunction rms_fwd_w512_mxfp8 = nullptr;
  CUfunction rms_res_b1_proj_w512_mxfp8 = nullptr;
  CUfunction rms_b2_proj_w512_mxfp8 = nullptr;
  CUfunction rms_res_bwd_w512_skip = nullptr;
  CUfunction rms_res_bwd_w512_noskip = nullptr;
  CUfunction rms_res_bwd_w512_skip_prior = nullptr;
  CUfunction rms_res_bwd_w512_noskip_prior = nullptr;
  // Exact per-kernel max dynamic SMEM (device max_optin - static_smem), configured once under lock.
  int max_dyn_rms_b2_f32_dual_gen = 0;
  int max_dyn_rms_res_bwd_skip_gen = 0;
  int max_dyn_rms_res_bwd_noskip_gen = 0;
  int max_dyn_rms_res_bwd_skip_prior_gen = 0;
  int max_dyn_rms_res_bwd_noskip_prior_gen = 0;
  int max_dyn_rms_b2_proj_bf16_only_gen = 0;
  int max_dyn_rms_b2_proj_bf16_f32_gen = 0;
  int max_dyn_rms_b2_proj_mxfp8_gen = 0;
};

static int configure_dyn_smem_once(CUfunction fn, int max_optin) {
  int static_smem = 0;
  CU_CHECK(cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
  int max_dyn = std::max(0, max_optin - static_smem);
  if (max_optin > 49152 && max_dyn > 0) {
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_dyn));
  }
  return max_dyn;
}

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;
std::array<std::atomic<bool>, kMaxDevices> g_kernels_loaded{};

const DeviceKernels& get_kernels(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels_loaded[dev].load(std::memory_order_acquire)) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels_loaded[dev].load(std::memory_order_relaxed)) return g_kernels[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  CU_CHECK(cuModuleGetFunction(&dk.gemm_3xtf32_nt_f32, dk.mod, "gemm_3xtf32_nt_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.gemm_3xtf32_nn_f32, dk.mod, "gemm_3xtf32_nn_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_norm_fwd_f32_and_bf16, dk.mod, "rms_norm_fwd_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_fwd_f32_and_h_bf16, dk.mod, "gate_fwd_f32_and_h_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.add_bias_residual_w256_inplace, dk.mod, "add_bias_residual_w256_inplace"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b1_f32_save_dp_bf16, dk.mod, "gate_b1_f32_save_dp_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_f32_save_dy_bf16, dk.mod, "rms_res_b1_f32_save_dy_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_f32_dual, dk.mod, "rms_b2_f32_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b2_f32_dual, dk.mod, "gate_b2_f32_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_db2, dk.mod, "cast_dy_colsum_db2"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bwd_accum_f32_dual_db1_prior, dk.mod, "gate_bwd_accum_f32_dual_db1_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bwd_accum_f32_dual_db1_noprior, dk.mod, "gate_bwd_accum_f32_dual_db1_noprior"));
  CU_CHECK(cuModuleGetFunction(&dk.col_sum_f32_cast_bf16_w1024, dk.mod, "col_sum_f32_cast_bf16_w1024"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_skip, dk.mod, "rms_res_bwd_f32_skip"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_noskip, dk.mod, "rms_res_bwd_f32_noskip"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_skip_prior, dk.mod, "rms_res_bwd_f32_skip_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_noskip_prior, dk.mod, "rms_res_bwd_f32_noskip_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_partials_f32, dk.mod, "reduce_partials_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_fwd_f32_and_hx_bf16, dk.mod, "silu_fwd_f32_and_hx_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_b1_f32_save_dp_dy_bf16, dk.mod, "silu_b1_f32_save_dp_dy_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_f32_to_bf16_vec4, dk.mod, "cast_f32_to_bf16_vec4"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_b2_f32_dual, dk.mod, "silu_b2_f32_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_bwd_accum_f32_dual_db1_prior, dk.mod, "silu_bwd_accum_f32_dual_db1_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_bwd_accum_f32_dual_db1_noprior, dk.mod, "silu_bwd_accum_f32_dual_db1_noprior"));
  CU_CHECK(cuModuleGetFunction(&dk.col_sum_f32_cast_bf16_w512, dk.mod, "col_sum_f32_cast_bf16_w512"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_norm_fwd_f32_and_bf16_gen, dk.mod, "rms_norm_fwd_f32_and_bf16_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_fwd_f32_and_h_bf16_gen, dk.mod, "gate_fwd_f32_and_h_bf16_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.add_bias_residual_gen_inplace, dk.mod, "add_bias_residual_gen_inplace"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b1_f32_save_dp_bf16_gen, dk.mod, "gate_b1_f32_save_dp_bf16_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_f32_save_dy_bf16_gen, dk.mod, "rms_res_b1_f32_save_dy_bf16_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_f32_dual_gen, dk.mod, "rms_b2_f32_dual_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b2_f32_dual_gen, dk.mod, "gate_b2_f32_dual_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b2_bf16_up_dual_gen, dk.mod, "gate_b2_bf16_up_dual_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_db2_gen, dk.mod, "cast_dy_colsum_db2_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bwd_accum_f32_dual_db1_prior_gen, dk.mod, "gate_bwd_accum_f32_dual_db1_prior_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bwd_accum_f32_dual_db1_noprior_gen, dk.mod, "gate_bwd_accum_f32_dual_db1_noprior_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_skip_gen, dk.mod, "rms_res_bwd_f32_skip_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_noskip_gen, dk.mod, "rms_res_bwd_f32_noskip_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_skip_prior_gen, dk.mod, "rms_res_bwd_f32_skip_prior_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32_noskip_prior_gen, dk.mod, "rms_res_bwd_f32_noskip_prior_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_proj_bf16_gen, dk.mod, "rms_res_b1_proj_bf16_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj_bf16_only_gen, dk.mod, "rms_b2_proj_bf16_only_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj_bf16_f32_gen, dk.mod, "rms_b2_proj_bf16_f32_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_fwd_mxfp8_gen, dk.mod, "rms_fwd_mxfp8_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_proj_mxfp8_gen, dk.mod, "rms_res_b1_proj_mxfp8_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj_mxfp8_gen, dk.mod, "rms_b2_proj_mxfp8_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_mxfp8_gen, dk.mod, "cast_dy_colsum_mxfp8_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_fwd_w512_mxfp8, dk.mod, "rms_fwd_w512_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_proj_w512_mxfp8, dk.mod, "rms_res_b1_proj_w512_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_proj_w512_mxfp8, dk.mod, "rms_b2_proj_w512_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_w512_skip, dk.mod, "rms_res_bwd_w512_skip"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_w512_noskip, dk.mod, "rms_res_bwd_w512_noskip"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_w512_skip_prior, dk.mod, "rms_res_bwd_w512_skip_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_w512_noskip_prior, dk.mod, "rms_res_bwd_w512_noskip_prior"));
  CUdevice cu_dev = 0;
  int max_optin = 49152;
  CU_CHECK(cuDeviceGet(&cu_dev, dev));
  CU_CHECK(cuDeviceGetAttribute(&max_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cu_dev));
  dk.max_dyn_rms_b2_f32_dual_gen = configure_dyn_smem_once(dk.rms_b2_f32_dual_gen, max_optin);
  dk.max_dyn_rms_res_bwd_skip_gen = configure_dyn_smem_once(dk.rms_res_bwd_f32_skip_gen, max_optin);
  dk.max_dyn_rms_res_bwd_noskip_gen = configure_dyn_smem_once(dk.rms_res_bwd_f32_noskip_gen, max_optin);
  dk.max_dyn_rms_res_bwd_skip_prior_gen = configure_dyn_smem_once(dk.rms_res_bwd_f32_skip_prior_gen, max_optin);
  dk.max_dyn_rms_res_bwd_noskip_prior_gen = configure_dyn_smem_once(dk.rms_res_bwd_f32_noskip_prior_gen, max_optin);
  dk.max_dyn_rms_b2_proj_bf16_only_gen = configure_dyn_smem_once(dk.rms_b2_proj_bf16_only_gen, max_optin);
  dk.max_dyn_rms_b2_proj_bf16_f32_gen = configure_dyn_smem_once(dk.rms_b2_proj_bf16_f32_gen, max_optin);
  dk.max_dyn_rms_b2_proj_mxfp8_gen = configure_dyn_smem_once(dk.rms_b2_proj_mxfp8_gen, max_optin);
  dk.loaded = true;
  g_kernels[dev] = dk;
  g_kernels_loaded[dev].store(true, std::memory_order_release);
  return g_kernels[dev];
}

// -----------------------------------------------------------------------------
// Per-(device, stream) static scratch buffer for reduction partials
// Eliminates 180+ at::empty allocations/step while staying stream- & CUDA-graph-safe.
// -----------------------------------------------------------------------------
std::mutex g_partials_mutex;
std::map<std::pair<int, CUstream>, at::Tensor> g_partials_scratch;

at::Tensor get_partials_scratch_tensor(int dev, CUstream stream, int parts, int width) {
  const int64_t needed = static_cast<int64_t>(parts) * static_cast<int64_t>(width);
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
  CU_CHECK(cuStreamIsCapturing(stream, &cap));
  if (cap != CU_STREAM_CAPTURE_STATUS_NONE) {
    // Capture-private allocation owned by the CUDA Graph memory pool; never aliases or frees shared scratch.
    return at::empty({needed}, opts);
  }
  const int64_t default_cap = static_cast<int64_t>(kMaxParts128) * 1024;
  std::lock_guard<std::mutex> lock(g_partials_mutex);
  auto key = std::make_pair(dev, stream);
  auto it = g_partials_scratch.find(key);
  if (it != g_partials_scratch.end() && it->second.numel() >= needed) {
    return it->second;
  }
  at::Tensor buf = at::empty({std::max(needed, default_cap)}, opts);
  g_partials_scratch[key] = buf;
  return buf;
}

// -----------------------------------------------------------------------------
// Workspace + Cached cuBLASLt BF16 Wgrad Matmul Plans (FP32 accum, FP32 output)
// -----------------------------------------------------------------------------
struct LtWorkspace {
  void* ptr = nullptr;
  size_t size = 0;
  at::Tensor owner;
};

std::mutex g_ws_mutex;
std::map<std::pair<int, cudaStream_t>, at::Tensor> g_fallback_ws;

LtWorkspace get_workspace(int dev, cudaStream_t stream) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
  void* ptr = at::cuda::getCUDABlasLtWorkspace();
  size_t ws_size = at::cuda::getCUDABlasLtWorkspaceSize();
  if (ptr != nullptr && ws_size >= kMinWorkspaceBytes) {
    return {ptr, ws_size, {}};
  }
#endif

  auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev);
  CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
  CU_CHECK(cuStreamIsCapturing(reinterpret_cast<CUstream>(stream), &cap));
  if (cap != CU_STREAM_CAPTURE_STATUS_NONE) {
    at::Tensor cap_ws = at::empty({static_cast<int64_t>(kMinWorkspaceBytes)}, opts);
    return {cap_ws.data_ptr(), kMinWorkspaceBytes, std::move(cap_ws)};
  }

  std::lock_guard<std::mutex> lock(g_ws_mutex);
  auto& buf = g_fallback_ws[std::make_pair(dev, stream)];
  if (!buf.defined()) {
    buf = at::empty({static_cast<int64_t>(kMinWorkspaceBytes)}, opts);
  }
  return {buf.data_ptr(), kMinWorkspaceBytes, buf};
}

struct LtPlanKey {
  int dev;
  int64_t m, n, k;
  int transa, transb;

  bool operator<(const LtPlanKey& o) const {
    return std::tie(dev, m, n, k, transa, transb) <
           std::tie(o.dev, o.m, o.n, o.k, o.transa, o.transb);
  }
};

struct LtPlan {
  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t aDesc = nullptr;
  cublasLtMatrixLayout_t bDesc = nullptr;
  cublasLtMatrixLayout_t cDesc = nullptr;
  cublasLtMatrixLayout_t dDesc = nullptr;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
  std::unique_ptr<std::atomic<int>> chosen = std::make_unique<std::atomic<int>>(-1);
};

std::mutex g_plan_mutex;
std::map<LtPlanKey, LtPlan> g_plans;

LtPlan& get_or_create_plan(const LtPlanKey& key, cublasLtHandle_t handle, size_t ws_size) {
  std::lock_guard<std::mutex> lock(g_plan_mutex);
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return it->second;

  LtPlan plan;
  CUBLASLT_CHECK(cublasLtMatmulDescCreate(&plan.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t opA = key.transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = key.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
  CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));

  const uint64_t a_rows = key.transa ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.m);
  const uint64_t a_cols = key.transa ? static_cast<uint64_t>(key.m) : static_cast<uint64_t>(key.k);
  const uint64_t b_rows = key.transb ? static_cast<uint64_t>(key.n) : static_cast<uint64_t>(key.k);
  const uint64_t b_cols = key.transb ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.n);

  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_16BF, a_rows, a_cols, static_cast<int64_t>(a_rows)));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_16BF, b_rows, b_cols, static_cast<int64_t>(b_rows)));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.cDesc, CUDA_R_32F, static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n), key.m));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.dDesc, CUDA_R_32F, static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n), key.m));

  cublasLtMatmulPreference_t pref = nullptr;
  CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));

  constexpr int kMaxAlgos = 16;
  plan.algos.resize(kMaxAlgos);
  int returned = 0;
  CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
      handle, plan.opDesc, plan.aDesc, plan.bDesc, plan.cDesc, plan.dDesc,
      pref, kMaxAlgos, plan.algos.data(), &returned));
  plan.algos.resize(returned);
  cublasLtMatmulPreferenceDestroy(pref);
  TORCH_CHECK(!plan.algos.empty(), "cuBLASLt found 0 heuristic algorithms for BF16 wgrad GEMM");

  auto [ins_it, _] = g_plans.emplace(key, std::move(plan));
  return ins_it->second;
}

at::Tensor bf16_wgrad_f32_op(const at::Tensor& A, const at::Tensor& B, bool transA, bool transB) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.scalar_type() == at::kBFloat16 && B.scalar_type() == at::kBFloat16);
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.is_contiguous() && B.is_contiguous());

  const int64_t M = transA ? A.size(1) : A.size(0);
  const int64_t K = transA ? A.size(0) : A.size(1);
  const int64_t K2 = transB ? B.size(1) : B.size(0);
  const int64_t N = transB ? B.size(0) : B.size(1);
  TORCH_CHECK(K == K2, "BF16 wgrad GEMM K mismatch: ", K, " vs ", K2);

  const int dev = A.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto stream = at::cuda::getCurrentCUDAStream(dev);
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  LtWorkspace ws_buf = get_workspace(dev, stream.stream());
  void* ws_ptr = ws_buf.ptr;
  size_t ws_size = ws_buf.size;

  at::Tensor D = at::empty({M, N}, A.options().dtype(at::kFloat));
  if (M == 0 || N == 0 || K == 0) {
    D.zero_();
    return D;
  }

  LtPlanKey key{dev, N, M, K, transB ? 1 : 0, transA ? 1 : 0};
  LtPlan& plan = get_or_create_plan(key, handle, ws_size);

  const float alpha = 1.0f;
  const float beta = 0.0f;

  const int chosen_idx = plan.chosen->load(std::memory_order_acquire);
  if (chosen_idx >= 0) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha,
        B.data_ptr(), plan.aDesc,
        A.data_ptr(), plan.bDesc,
        &beta, D.data_ptr(), plan.cDesc,
        D.data_ptr(), plan.dDesc,
        &plan.algos[chosen_idx].algo,
        ws_ptr, ws_size, stream.stream());
    if (st == CUBLAS_STATUS_SUCCESS) return D;
  }
  for (size_t i = 0; i < plan.algos.size(); ++i) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha,
        B.data_ptr(), plan.aDesc,
        A.data_ptr(), plan.bDesc,
        &beta, D.data_ptr(), plan.cDesc,
        D.data_ptr(), plan.dDesc,
        &plan.algos[i].algo,
        ws_ptr, ws_size, stream.stream());
    if (st == CUBLAS_STATUS_SUCCESS) {
      plan.chosen->store(static_cast<int>(i), std::memory_order_release);
      return D;
    }
  }
  TORCH_CHECK(false, "All cuBLASLt BF16 wgrad GEMM heuristic algorithms failed");
}

// -----------------------------------------------------------------------------
// 3xTF32 Tensor-Core GEMM ops (FP32 I/O, ~22-23 bit accuracy, optional skip add)
// -----------------------------------------------------------------------------
at::Tensor gemm_3xtf32_f32_impl(
    const at::Tensor& A,
    const at::Tensor& B,
    bool transB,
    const c10::optional<at::Tensor>& skip) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.scalar_type() == at::kFloat && B.scalar_type() == at::kFloat);
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.is_contiguous() && B.is_contiguous());
  TORCH_CHECK((reinterpret_cast<uintptr_t>(A.data_ptr()) & 15) == 0, "A must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(B.data_ptr()) & 15) == 0, "B must be 16-byte aligned");

  const int64_t M = A.size(0);
  const int64_t K = A.size(1);
  const int64_t N = transB ? B.size(0) : B.size(1);
  const int64_t K2 = transB ? B.size(1) : B.size(0);
  TORCH_CHECK(K == K2, "3xTF32 GEMM K mismatch: ", K, " vs ", K2);
  TORCH_CHECK(K > 0 && (K % 16) == 0, "3xTF32 GEMM requires K % 16 == 0, got ", K);
  TORCH_CHECK(N > 0 && (N % 128) == 0, "3xTF32 GEMM requires N % 128 == 0, got ", N);

  const bool has_skip = skip.has_value() && skip->defined();
  if (has_skip) {
    TORCH_CHECK(skip->is_cuda() && skip->scalar_type() == at::kFloat && skip->is_contiguous()
                && skip->dim() == 2 && skip->size(0) == M && skip->size(1) == N);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(skip->data_ptr()) & 15) == 0, "skip must be 16-byte aligned");
  }

  at::Tensor D = at::empty({M, N}, A.options());
  if (M == 0) return D;

  const int dev = A.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  void* pA = A.data_ptr();
  void* pB = B.data_ptr();
  void* pS = has_skip ? skip->data_ptr() : pA;
  void* pD = D.data_ptr();
  int Mi = static_cast<int>(M);
  int Ni = static_cast<int>(N);
  int Ki = static_cast<int>(K);
  int hs = has_skip ? 1 : 0;

  void* args[] = {&pA, &pB, &pS, &pD, &Mi, &Ni, &Ki, &hs};
  const unsigned int gx = static_cast<unsigned int>((N + 127) / 128);
  const unsigned int gy = static_cast<unsigned int>((M + 63) / 64);
  CUfunction fn = transB ? dk.gemm_3xtf32_nt_f32 : dk.gemm_3xtf32_nn_f32;
  CU_CHECK(cuLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, stream, args, nullptr));
  return D;
}

at::Tensor gemm_3xtf32_f32_op(const at::Tensor& A, const at::Tensor& B, bool transB) {
  return gemm_3xtf32_f32_impl(A, B, transB, c10::nullopt);
}

at::Tensor gemm_3xtf32_add_f32_op(const at::Tensor& A, const at::Tensor& B, const at::Tensor& skip, bool transB) {
  return gemm_3xtf32_f32_impl(A, B, transB, skip);
}

// -----------------------------------------------------------------------------
// High-parallelism coalesced reduction helper (blk=(8, 32, 1), 8/16/32 CTAs)
// -----------------------------------------------------------------------------
at::Tensor reduce_partials_impl(
    const DeviceKernels& dk, void* partials_ptr, int parts, int width,
    const at::TensorOptions& opts, CUstream stream) {
  const int vec_cols = width / 4;
  at::Tensor out = at::empty({width}, opts);

  void* pp = partials_ptr;
  void* po = out.data_ptr();
  int parts_i = parts;
  int vc_i = vec_cols;
  void* args[] = {&pp, &po, &parts_i, &vc_i};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 7) / 8);
  CU_CHECK(cuLaunchKernel(dk.reduce_partials_f32, gx, 1, 1, 8, 32, 1, 0, stream, args, nullptr));
  return out;
}

// -----------------------------------------------------------------------------
// Edge FFN Precise B2 ops (D=256 exact fast path untouched; arbitrary D % 16 == 0 generalized)
// -----------------------------------------------------------------------------
static inline unsigned int checked_dyn_smem_bytes(int64_t smem64, int max_dyn, const char* op_name) {
  TORCH_CHECK(smem64 >= 0 && smem64 <= static_cast<int64_t>(max_dyn),
              op_name, ": requested dynamic shared memory (", smem64,
              " B) exceeds device opt-in limit (", max_dyn, " B after static SMEM)");
  return static_cast<unsigned int>(smem64);
}

static inline void check_a16(const at::Tensor& t, const char* name) {
  if (t.numel() > 0) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0,
                name, ": fp32 vector operand must be 16-byte aligned");
  }
}

static inline void check_a8(const at::Tensor& t, const char* name) {
  if (t.numel() > 0) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 7u) == 0,
                name, ": bf16 vector operand must be 8-byte aligned");
  }
}

static inline void check_rows_width_i32(int64_t rows, int64_t width, const char* name) {
  TORCH_CHECK(rows >= 0 && rows <= static_cast<int64_t>(INT_MAX) - 64,
              name, ": rows out of int32 range");
  TORCH_CHECK(width > 0 && width <= static_cast<int64_t>(INT_MAX) / 16,
              name, ": width out of int32 range");
}

static inline bool pr25_ranges_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (a.device() != b.device()) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
  const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.numel()) * a.element_size();
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
  const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.numel()) * b.element_size();
  return (a0 < b1) && (b0 < a1);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_norm_fwd_f32_and_bf16_op(
    const at::Tensor& x, const at::Tensor& gamma, double eps) {
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && gamma.get_device() == x.get_device()
              && x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous());
  check_rows_width_i32(x.size(0), x.size(1), "rms_norm_fwd_f32_and_bf16");
  check_a16(x, "rms_norm_fwd_f32_and_bf16(x)");
  check_a16(gamma, "rms_norm_fwd_f32_and_bf16(gamma)");

  const int64_t rows = x.size(0);
  const int64_t D = x.size(1);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out_f32 = at::empty({rows, D}, x.options());
  at::Tensor out_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor rstd = at::empty({rows}, x.options());
  if (rows == 0) return {out_f32, out_bf16, rstd};

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pof = out_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  void* pr = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  if (D == 256) {
    void* args[] = {&px, &pg, &pof, &pob, &pr, &eps_f, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.rms_norm_fwd_f32_and_bf16, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    void* args[] = {&px, &pg, &pof, &pob, &pr, &eps_f, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.rms_norm_fwd_f32_and_bf16_gen, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  }
  return {out_f32, out_bf16, rstd};
}

std::tuple<at::Tensor, at::Tensor> gate_fwd_f32_and_h_bf16_op(const at::Tensor& p_f32) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.dim() == 2
              && p_f32.size(1) >= 8 && (p_f32.size(1) % 8 == 0) && p_f32.is_contiguous());
  check_rows_width_i32(p_f32.size(0), p_f32.size(1), "gate_fwd_f32_and_h_bf16");
  check_a16(p_f32, "gate_fwd_f32_and_h_bf16(p)");

  const int64_t rows = p_f32.size(0);
  const int64_t P = p_f32.size(1);
  const int64_t H = P / 2;
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor h_f32 = at::empty({rows, H}, p_f32.options());
  at::Tensor h_bf16 = at::empty({rows, H}, p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {h_f32, h_bf16};

  int rows_i = static_cast<int>(rows);
  void* pp = p_f32.data_ptr();
  void* phf = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  if (P == 1024) {
    void* args[] = {&pp, &phf, &phb, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.gate_fwd_f32_and_h_bf16, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int h4 = static_cast<int>(H / 4);
    void* args[] = {&pp, &phf, &phb, &rows_i, &h4};
    CU_CHECK(cuLaunchKernel(dk.gate_fwd_f32_and_h_bf16_gen,
                            static_cast<unsigned int>((rows + 3) / 4),
                            static_cast<unsigned int>((h4 + 63) / 64),
                            1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {h_f32, h_bf16};
}

at::Tensor add_bias_residual_w256_inplace_op(at::Tensor y, const at::Tensor& bias, const at::Tensor& skip) {
  TORCH_CHECK(y.is_cuda() && bias.is_cuda() && skip.is_cuda()
              && bias.get_device() == y.get_device() && skip.get_device() == y.get_device()
              && y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat && skip.scalar_type() == at::kFloat);
  TORCH_CHECK(y.dim() == 2 && y.size(1) >= 16 && (y.size(1) % 16 == 0) && y.is_contiguous()
              && bias.dim() == 1 && bias.size(0) == y.size(1) && bias.is_contiguous()
              && skip.sizes() == y.sizes() && skip.is_contiguous());
  check_rows_width_i32(y.size(0), y.size(1), "add_bias_residual_w256_inplace");
  check_a16(y, "add_bias_residual_w256_inplace(y)");
  check_a16(bias, "add_bias_residual_w256_inplace(bias)");
  check_a16(skip, "add_bias_residual_w256_inplace(skip)");
  TORCH_CHECK(!pr25_ranges_overlap(y, bias) && !pr25_ranges_overlap(y, skip),
              "add_bias_residual_w256_inplace: y must not overlap bias or skip");

  const int64_t rows = y.size(0);
  const int64_t D = y.size(1);
  if (rows == 0) return y;
  const int dev = y.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  int rows_i = static_cast<int>(rows);
  void* py = y.data_ptr();
  void* pb = bias.data_ptr();
  void* ps = skip.data_ptr();
  if (D == 256) {
    void* args[] = {&py, &pb, &ps, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.add_bias_residual_w256_inplace, static_cast<unsigned int>((rows + 7) / 8), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    void* args[] = {&py, &pb, &ps, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.add_bias_residual_gen_inplace,
                            static_cast<unsigned int>((rows + 3) / 4),
                            static_cast<unsigned int>((d4 + 63) / 64),
                            1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return y;
}

std::tuple<at::Tensor, at::Tensor> gate_b1_f32_save_dp_bf16_op(const at::Tensor& p_f32, const at::Tensor& dh_f32) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && dh_f32.get_device() == p_f32.get_device()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) >= 8 && (p_f32.size(1) % 8 == 0) && p_f32.is_contiguous()
              && dh_f32.dim() == 2 && dh_f32.size(0) == p_f32.size(0) && dh_f32.size(1) == p_f32.size(1) / 2 && dh_f32.is_contiguous());
  check_rows_width_i32(p_f32.size(0), p_f32.size(1), "gate_b1_f32_save_dp_bf16");
  check_a16(p_f32, "gate_b1_f32_save_dp_bf16(p)");
  check_a16(dh_f32, "gate_b1_f32_save_dp_bf16(dh)");

  const int64_t rows = p_f32.size(0);
  const int64_t P = p_f32.size(1);
  const int64_t H = P / 2;
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dp_f32 = at::empty({rows, P}, p_f32.options());
  at::Tensor dp_bf16 = at::empty({rows, P}, p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {dp_f32, dp_bf16};

  int rows_i = static_cast<int>(rows);
  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pdpf = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  if (P == 1024) {
    void* args[] = {&pp, &pdh, &pdpf, &pdpb, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.gate_b1_f32_save_dp_bf16, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int h4 = static_cast<int>(H / 4);
    void* args[] = {&pp, &pdh, &pdpf, &pdpb, &rows_i, &h4};
    CU_CHECK(cuLaunchKernel(dk.gate_b1_f32_save_dp_bf16_gen,
                            static_cast<unsigned int>((rows + 3) / 4),
                            static_cast<unsigned int>((h4 + 63) / 64),
                            1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {dp_f32, dp_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_res_b1_f32_save_dy_bf16_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& dx_hat_f32, const at::Tensor& dy_f32) {
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && dx_hat_f32.is_cuda() && dy_f32.is_cuda());
  TORCH_CHECK(gamma.get_device() == x.get_device() && rstd.get_device() == x.get_device()
              && dx_hat_f32.get_device() == x.get_device() && dy_f32.get_device() == x.get_device());
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat
              && dx_hat_f32.scalar_type() == at::kFloat && dy_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous()
              && dx_hat_f32.sizes() == x.sizes() && dx_hat_f32.is_contiguous()
              && dy_f32.sizes() == x.sizes() && dy_f32.is_contiguous());
  check_rows_width_i32(x.size(0), x.size(1), "rms_res_b1_f32_save_dy_bf16");
  check_a16(x, "rms_res_b1_f32_save_dy_bf16(x)");
  check_a16(gamma, "rms_res_b1_f32_save_dy_bf16(gamma)");
  check_a16(dx_hat_f32, "rms_res_b1_f32_save_dy_bf16(dx_hat)");
  check_a16(dy_f32, "rms_res_b1_f32_save_dy_bf16(dy)");

  const int64_t rows = x.size(0);
  const int64_t D = x.size(1);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dx_f32 = at::empty({rows, D}, x.options());
  at::Tensor cross_f32 = at::empty({rows}, x.options());
  at::Tensor dy_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  if (rows == 0) return {dx_f32, cross_f32, dy_bf16};

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdh = dx_hat_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdx = dx_f32.data_ptr();
  void* pcr = cross_f32.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (D == 256) {
    void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pcr, &pdyb, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.rms_res_b1_f32_save_dy_bf16, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pcr, &pdyb, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.rms_res_b1_f32_save_dy_bf16_gen, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  }
  return {dx_f32, cross_f32, dy_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_b2_f32_dual_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& cross, const at::Tensor& dx_hat_f32, const at::Tensor& u_x) {
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && cross.is_cuda() && dx_hat_f32.is_cuda() && u_x.is_cuda());
  TORCH_CHECK(gamma.get_device() == x.get_device() && rstd.get_device() == x.get_device()
              && cross.get_device() == x.get_device() && dx_hat_f32.get_device() == x.get_device()
              && u_x.get_device() == x.get_device());
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat
              && rstd.scalar_type() == at::kFloat && cross.scalar_type() == at::kFloat
              && dx_hat_f32.scalar_type() == at::kFloat && u_x.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous()
              && cross.dim() == 1 && cross.size(0) == x.size(0) && cross.is_contiguous()
              && dx_hat_f32.sizes() == x.sizes() && dx_hat_f32.is_contiguous()
              && u_x.sizes() == x.sizes() && u_x.is_contiguous());
  check_rows_width_i32(x.size(0), x.size(1), "rms_b2_f32_dual");
  check_a16(x, "rms_b2_f32_dual(x)");
  check_a16(gamma, "rms_b2_f32_dual(gamma)");
  check_a16(dx_hat_f32, "rms_b2_f32_dual(dx_hat)");
  check_a16(u_x, "rms_b2_f32_dual(u_x)");

  const int64_t rows = x.size(0);
  const int64_t D = x.size(1);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_xhat_f32 = at::empty({rows, D}, x.options());
  at::Tensor u_xhat_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor d_x_rms2 = at::empty({rows, D}, x.options());
  if (rows == 0) {
    return {u_xhat_f32, u_xhat_bf16, d_x_rms2, at::zeros({D}, x.options())};
  }

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* pdgp = scratch.data_ptr();

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pcr = cross.data_ptr();
  void* pdh = dx_hat_f32.data_ptr();
  void* pux = u_x.data_ptr();
  void* puxhf = u_xhat_f32.data_ptr();
  void* puxhb = u_xhat_bf16.data_ptr();
  void* pdxr = d_x_rms2.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (D == 256) {
    void* args[] = {&px, &pg, &pr, &pcr, &pdh, &pux, &puxhf, &puxhb, &pdxr, &pdgp, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.rms_b2_f32_dual, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  } else {
    const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_b2_f32_dual_gen, "rms_b2_f32_dual_gen");
    int d4 = static_cast<int>(D / 4);
    void* args[] = {&px, &pg, &pr, &pcr, &pdh, &pux, &puxhf, &puxhb, &pdxr, &pdgp, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.rms_b2_f32_dual_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
  }

  at::Tensor dgamma = reduce_partials_impl(dk, pdgp, parts, static_cast<int>(D), x.options(), stream);
  return {u_xhat_f32, u_xhat_bf16, d_x_rms2, dgamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gate_b2_f32_dual_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& u_p_f32) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && u_p_f32.is_cuda()
              && dh_f32.get_device() == p_f32.get_device() && u_p_f32.get_device() == p_f32.get_device()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat && u_p_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) >= 8 && (p_f32.size(1) % 8 == 0) && p_f32.is_contiguous()
              && dh_f32.dim() == 2 && dh_f32.size(0) == p_f32.size(0) && dh_f32.size(1) == p_f32.size(1) / 2 && dh_f32.is_contiguous()
              && u_p_f32.sizes() == p_f32.sizes() && u_p_f32.is_contiguous());
  check_rows_width_i32(p_f32.size(0), p_f32.size(1), "gate_b2_f32_dual");
  check_a16(p_f32, "gate_b2_f32_dual(p)");
  check_a16(dh_f32, "gate_b2_f32_dual(dh)");
  check_a16(u_p_f32, "gate_b2_f32_dual(u_p)");

  const int64_t rows = p_f32.size(0);
  const int64_t P = p_f32.size(1);
  const int64_t H = P / 2;
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_h_f32 = at::empty({rows, H}, p_f32.options());
  at::Tensor u_h_bf16 = at::empty({rows, H}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor d_p_b1_f32 = at::empty({rows, P}, p_f32.options());
  if (rows == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  int rows_i = static_cast<int>(rows);
  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pup = u_p_f32.data_ptr();
  void* puhf = u_h_f32.data_ptr();
  void* puhb = u_h_bf16.data_ptr();
  void* pdp = d_p_b1_f32.data_ptr();
  if (P == 1024) {
    void* args[] = {&pp, &pdh, &pup, &puhf, &puhb, &pdp, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.gate_b2_f32_dual, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int h4 = static_cast<int>(H / 4);
    void* args[] = {&pp, &pdh, &pup, &puhf, &puhb, &pdp, &rows_i, &h4};
    CU_CHECK(cuLaunchKernel(dk.gate_b2_f32_dual_gen,
                            static_cast<unsigned int>((rows + 3) / 4),
                            static_cast<unsigned int>((h4 + 63) / 64),
                            1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gate_b2_bf16_up_dual_gen_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& u_p_bf16) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && u_p_bf16.is_cuda()
              && dh_f32.get_device() == p_f32.get_device() && u_p_bf16.get_device() == p_f32.get_device()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat && u_p_bf16.scalar_type() == at::kBFloat16);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) >= 8 && (p_f32.size(1) % 8 == 0) && p_f32.is_contiguous()
              && dh_f32.dim() == 2 && dh_f32.size(0) == p_f32.size(0) && dh_f32.size(1) == p_f32.size(1) / 2 && dh_f32.is_contiguous()
              && u_p_bf16.sizes() == p_f32.sizes() && u_p_bf16.is_contiguous());
  if (p_f32.size(0) > 0) {
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(p_f32.data_ptr()) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(dh_f32.data_ptr()) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(u_p_bf16.data_ptr()) & 7u) == 0),
                "gate_b2_bf16_up_dual_gen: tensors must be 16B/8B aligned");
  }

  const int64_t rows = p_f32.size(0);
  const int64_t P = p_f32.size(1);
  const int64_t H = P / 2;
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_h_f32 = at::empty({rows, H}, p_f32.options());
  at::Tensor u_h_bf16 = at::empty({rows, H}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor d_p_b1_f32 = at::empty({rows, P}, p_f32.options());
  if (rows == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  int rows_i = static_cast<int>(rows);
  int h4 = static_cast<int>(H / 4);
  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pup = u_p_bf16.data_ptr();
  void* puhf = u_h_f32.data_ptr();
  void* puhb = u_h_bf16.data_ptr();
  void* pdp = d_p_b1_f32.data_ptr();
  void* args[] = {&pp, &pdh, &pup, &puhf, &puhb, &pdp, &rows_i, &h4};
  CU_CHECK(cuLaunchKernel(dk.gate_b2_bf16_up_dual_gen,
                          static_cast<unsigned int>((rows + 3) / 4),
                          static_cast<unsigned int>((h4 + 63) / 64),
                          1, 64, 4, 1, 0, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

std::tuple<at::Tensor, at::Tensor> cast_dy_colsum_db2_op(const at::Tensor& dy_f32) {
  TORCH_CHECK(dy_f32.is_cuda() && dy_f32.scalar_type() == at::kFloat && dy_f32.dim() == 2
              && dy_f32.size(1) >= 16 && (dy_f32.size(1) % 16 == 0) && dy_f32.is_contiguous());
  check_rows_width_i32(dy_f32.size(0), dy_f32.size(1), "cast_dy_colsum_db2");
  check_a16(dy_f32, "cast_dy_colsum_db2(dy)");

  const int64_t rows = dy_f32.size(0);
  const int64_t D = dy_f32.size(1);
  const int dev = dy_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dy_bf16 = at::empty({rows, D}, dy_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {dy_bf16, at::zeros({D}, dy_f32.options())};

  const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* pdbp = scratch.data_ptr();

  void* pdy = dy_f32.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (D == 256) {
    void* args[] = {&pdy, &pdyb, &pdbp, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_db2, static_cast<unsigned int>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    void* args[] = {&pdy, &pdyb, &pdbp, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_db2_gen,
                            static_cast<unsigned int>(parts),
                            static_cast<unsigned int>((d4 + 63) / 64),
                            1, 64, 4, 1, 0, stream, args, nullptr));
  }

  at::Tensor db2 = reduce_partials_impl(dk, pdbp, parts, static_cast<int>(D), dy_f32.options(), stream);
  return {dy_bf16, db2};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gate_bwd_accum_f32_dual_db1_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const c10::optional<at::Tensor>& prior_dp_f32) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && dh_f32.get_device() == p_f32.get_device()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) >= 8 && (p_f32.size(1) % 8 == 0) && p_f32.is_contiguous()
              && dh_f32.dim() == 2 && dh_f32.size(0) == p_f32.size(0) && dh_f32.size(1) == p_f32.size(1) / 2 && dh_f32.is_contiguous());
  check_rows_width_i32(p_f32.size(0), p_f32.size(1), "gate_bwd_accum_f32_dual_db1");
  check_a16(p_f32, "gate_bwd_accum_f32_dual_db1(p)");
  check_a16(dh_f32, "gate_bwd_accum_f32_dual_db1(dh)");

  const bool has_prior = prior_dp_f32.has_value() && prior_dp_f32->defined();
  if (has_prior) {
    TORCH_CHECK(prior_dp_f32->is_cuda() && prior_dp_f32->get_device() == p_f32.get_device()
                && prior_dp_f32->scalar_type() == at::kFloat
                && prior_dp_f32->sizes() == p_f32.sizes() && prior_dp_f32->is_contiguous());
    check_a16(*prior_dp_f32, "gate_bwd_accum_f32_dual_db1(prior)");
  }

  const int64_t rows = p_f32.size(0);
  const int64_t P = p_f32.size(1);
  const int64_t H = P / 2;
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dp_total_f32 = at::empty({rows, P}, p_f32.options());
  at::Tensor dp_total_bf16 = at::empty({rows, P}, p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {dp_total_f32, dp_total_bf16, at::zeros({P}, p_f32.options())};

  const int parts = std::max(1, std::min(550, static_cast<int>((rows + 1) / 2)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(P));
  void* pdbp = scratch.data_ptr();

  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pdpf = dp_total_f32.data_ptr();
  void* pdpb = dp_total_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (P == 1024) {
    if (has_prior) {
      void* ppr = prior_dp_f32->data_ptr();
      void* args[] = {&pp, &pdh, &ppr, &pdpf, &pdpb, &pdbp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.gate_bwd_accum_f32_dual_db1_prior, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pp, &pdh, &pdpf, &pdpb, &pdbp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.gate_bwd_accum_f32_dual_db1_noprior, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
    }
  } else {
    int h4 = static_cast<int>(H / 4);
    unsigned int gy = static_cast<unsigned int>((h4 + 127) / 128);
    if (has_prior) {
      void* ppr = prior_dp_f32->data_ptr();
      void* args[] = {&pp, &pdh, &ppr, &pdpf, &pdpb, &pdbp, &rows_i, &h4};
      CU_CHECK(cuLaunchKernel(dk.gate_bwd_accum_f32_dual_db1_prior_gen, static_cast<unsigned int>(parts), gy, 1, 128, 2, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pp, &pdh, &pdpf, &pdpb, &pdbp, &rows_i, &h4};
      CU_CHECK(cuLaunchKernel(dk.gate_bwd_accum_f32_dual_db1_noprior_gen, static_cast<unsigned int>(parts), gy, 1, 128, 2, 1, 0, stream, args, nullptr));
    }
  }

  at::Tensor db1 = reduce_partials_impl(dk, pdbp, parts, static_cast<int>(P), p_f32.options(), stream);
  return {dp_total_f32, dp_total_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor> col_sum_f32_cast_bf16_w1024_op(const at::Tensor& in_f32) {
  TORCH_CHECK(in_f32.is_cuda() && in_f32.scalar_type() == at::kFloat && in_f32.dim() == 2
              && in_f32.size(1) >= 16 && (in_f32.size(1) % 16 == 0) && in_f32.is_contiguous());
  check_rows_width_i32(in_f32.size(0), in_f32.size(1), "col_sum_f32_cast_bf16_w1024");
  check_a16(in_f32, "col_sum_f32_cast_bf16_w1024(in)");

  const int64_t rows = in_f32.size(0);
  const int64_t W = in_f32.size(1);
  const int dev = in_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out_bf16 = at::empty({rows, W}, in_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {out_bf16, at::zeros({W}, in_f32.options())};

  void* pin = in_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (W == 1024) {
    const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((rows + 1) / 2)));
    at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, 1024);
    void* pp = scratch.data_ptr();
    void* args[] = {&pin, &pob, &pp, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.col_sum_f32_cast_bf16_w1024, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
    at::Tensor db1 = reduce_partials_impl(dk, pp, parts, 1024, in_f32.options(), stream);
    return {out_bf16, db1};
  }
  const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(W));
  void* pp = scratch.data_ptr();
  int w4 = static_cast<int>(W / 4);
  void* args[] = {&pin, &pob, &pp, &rows_i, &w4};
  CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_db2_gen,
                          static_cast<unsigned int>(parts),
                          static_cast<unsigned int>((w4 + 63) / 64),
                          1, 64, 4, 1, 0, stream, args, nullptr));
  at::Tensor db1 = reduce_partials_impl(dk, pp, parts, static_cast<int>(W), in_f32.options(), stream);
  return {out_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor> rms_res_bwd_f32_op(
    const at::Tensor& dx_hat, const at::Tensor& x, const at::Tensor& gamma,
    const at::Tensor& rstd, const c10::optional<at::Tensor>& dy_skip) {
  TORCH_CHECK(dx_hat.is_cuda() && x.is_cuda() && gamma.is_cuda() && rstd.is_cuda());
  TORCH_CHECK(dx_hat.get_device() == x.get_device() && gamma.get_device() == x.get_device()
              && rstd.get_device() == x.get_device());
  TORCH_CHECK(dx_hat.scalar_type() == at::kFloat && x.scalar_type() == at::kFloat
              && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && dx_hat.sizes() == x.sizes() && dx_hat.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous());
  check_rows_width_i32(x.size(0), x.size(1), "rms_res_bwd_f32");
  check_a16(dx_hat, "rms_res_bwd_f32(dx_hat)");
  check_a16(x, "rms_res_bwd_f32(x)");
  check_a16(gamma, "rms_res_bwd_f32(gamma)");

  const bool has_dy = dy_skip.has_value() && dy_skip->defined();
  if (has_dy) {
    TORCH_CHECK(dy_skip->is_cuda() && dy_skip->get_device() == x.get_device()
                && dy_skip->scalar_type() == at::kFloat
                && dy_skip->sizes() == x.sizes() && dy_skip->is_contiguous());
    check_a16(*dy_skip, "rms_res_bwd_f32(dy_skip)");
  }

  const int64_t rows = x.size(0);
  const int64_t D = x.size(1);
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dx_out = at::empty({rows, D}, x.options());
  if (rows == 0) return {dx_out, at::zeros({D}, x.options())};

  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* pdgp = scratch.data_ptr();

  void* pdh = dx_hat.data_ptr();
  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdx = dx_out.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (D == 256) {
    if (has_dy) {
      void* pdy = dy_skip->data_ptr();
      void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_skip, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pdh, &px, &pg, &pr, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_noskip, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    }
  } else if (D == 512) {
    if (has_dy) {
      void* pdy = dy_skip->data_ptr();
      void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_w512_skip, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pdh, &px, &pg, &pr, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_w512_noskip, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    }
  } else {
    int d4 = static_cast<int>(D / 4);
    if (has_dy) {
      const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_res_bwd_skip_gen, "rms_res_bwd_f32_skip_gen");
      void* pdy = dy_skip->data_ptr();
      void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i, &d4};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_skip_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
    } else {
      const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_res_bwd_noskip_gen, "rms_res_bwd_f32_noskip_gen");
      void* args[] = {&pdh, &px, &pg, &pr, &pdx, &pdgp, &rows_i, &d4};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_noskip_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
    }
  }

  at::Tensor dgamma = reduce_partials_impl(dk, pdgp, parts, static_cast<int>(D), x.options(), stream);
  return {dx_out, dgamma};
}

std::tuple<at::Tensor, at::Tensor> rms_res_bwd_f32_inplace_op(
    const at::Tensor& dx_hat, const at::Tensor& x, const at::Tensor& gamma,
    const at::Tensor& rstd, const c10::optional<at::Tensor>& dy_skip,
    at::Tensor dx_prior) {
  TORCH_CHECK(dx_hat.is_cuda() && x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && dx_prior.is_cuda(),
              "rms_res_bwd_f32_inplace: all operands must be CUDA tensors");
  const int dev = x.get_device();
  TORCH_CHECK(dx_hat.get_device() == dev && gamma.get_device() == dev
              && rstd.get_device() == dev && dx_prior.get_device() == dev,
              "rms_res_bwd_f32_inplace: all operands must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kFloat && dx_hat.scalar_type() == at::kFloat
              && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat
              && dx_prior.scalar_type() == at::kFloat,
              "rms_res_bwd_f32_inplace: all operands must be float32");
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && dx_hat.sizes() == x.sizes() && dx_hat.is_contiguous()
              && dx_prior.sizes() == x.sizes() && dx_prior.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous(),
              "rms_res_bwd_f32_inplace: invalid shapes or non-contiguous inputs");

  const bool has_dy = dy_skip.has_value() && dy_skip->defined();
  if (has_dy) {
    TORCH_CHECK(dy_skip->is_cuda() && dy_skip->get_device() == dev
                && dy_skip->scalar_type() == at::kFloat
                && dy_skip->sizes() == x.sizes() && dy_skip->is_contiguous(),
                "rms_res_bwd_f32_inplace: dy_skip must be contiguous float32 [M, D] on same device");
  }

  const int64_t rows = x.size(0);
  const int64_t D = x.size(1);
  if (rows > 0) {
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(dx_hat.data_ptr()) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(gamma.data_ptr()) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(dx_prior.data_ptr()) & 15u) == 0)
                && (!has_dy || ((reinterpret_cast<uintptr_t>(dy_skip->data_ptr()) & 15u) == 0)),
                "rms_res_bwd_f32_inplace: float4 operands must be 16-byte aligned");
    TORCH_CHECK(!pr25_ranges_overlap(dx_prior, dx_hat)
                && !pr25_ranges_overlap(dx_prior, x)
                && !pr25_ranges_overlap(dx_prior, gamma)
                && !pr25_ranges_overlap(dx_prior, rstd)
                && (!has_dy || !pr25_ranges_overlap(dx_prior, *dy_skip)),
                "rms_res_bwd_f32_inplace: dx_prior must not overlap input operands");
  }

  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  auto f32_opt = x.options().dtype(at::kFloat);

  if (rows == 0) return {dx_prior, at::zeros({D}, f32_opt)};

  check_rows_width_i32(rows, D, "rms_res_bwd_f32_inplace");
  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* pdgp = scratch.data_ptr();

  void* pdh = dx_hat.data_ptr();
  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdx = dx_prior.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (D == 256) {
    if (has_dy) {
      void* pdy = dy_skip->data_ptr();
      void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_skip_prior, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pdh, &px, &pg, &pr, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_noskip_prior, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    }
  } else if (D == 512) {
    if (has_dy) {
      void* pdy = dy_skip->data_ptr();
      void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_w512_skip_prior, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pdh, &px, &pg, &pr, &pdx, &pdgp, &rows_i};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_w512_noskip_prior, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
    }
  } else {
    int d4 = static_cast<int>(D / 4);
    if (has_dy) {
      const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_res_bwd_skip_prior_gen, "rms_res_bwd_f32_skip_prior_gen");
      void* pdy = dy_skip->data_ptr();
      void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i, &d4};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_skip_prior_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
    } else {
      const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_res_bwd_noskip_prior_gen, "rms_res_bwd_f32_noskip_prior_gen");
      void* args[] = {&pdh, &px, &pg, &pr, &pdx, &pdgp, &rows_i, &d4};
      CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32_noskip_prior_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
    }
  }

  at::Tensor dgamma = reduce_partials_impl(dk, pdgp, parts, static_cast<int>(D), f32_opt, stream);
  return {dx_prior, dgamma};
}

//  Generalized Projection-Residual RMSNorm (any D % 16 == 0) + MXFP8 Producers (any D % 32 == 0)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_res_b1_proj_bf16_gen_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& dx_hat_f32, const at::Tensor& dy_f32, bool save_xbar) {
  TORCH_CHECK(save_xbar, "rms_res_b1_proj_bf16_gen only supports save_xbar=true (gamma-free xbar)");
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && dx_hat_f32.is_cuda() && dy_f32.is_cuda());
  const int dev = x.get_device();
  TORCH_CHECK(gamma.get_device() == dev && rstd.get_device() == dev && dx_hat_f32.get_device() == dev && dy_f32.get_device() == dev);
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat
              && dx_hat_f32.scalar_type() == at::kFloat && dy_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous()
              && dx_hat_f32.sizes() == x.sizes() && dx_hat_f32.is_contiguous()
              && dy_f32.sizes() == x.sizes() && dy_f32.is_contiguous());

  const int64_t rows = x.size(0), D = x.size(1);
  check_rows_width_i32(rows, D, "rms_res_b1_proj_bf16_gen");
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dx_f32 = at::empty({rows, D}, x.options());
  at::Tensor alpha_f32 = at::empty({rows}, x.options());
  at::Tensor dy_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor proj_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  if (rows == 0) return {dx_f32, alpha_f32, dy_bf16, proj_bf16};
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(gamma.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(dx_hat_f32.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(dy_f32.data_ptr()) & 15u) == 0),
              "rms_res_b1_proj_bf16_gen: fp32 inputs must be 16B aligned");

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdh = dx_hat_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdx = dx_f32.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  void* ppr = proj_bf16.data_ptr();
  int rows_i = static_cast<int>(rows), d4 = static_cast<int>(D / 4);
  void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pal, &pdyb, &ppr, &rows_i, &d4};
  CU_CHECK(cuLaunchKernel(dk.rms_res_b1_proj_bf16_gen, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  return {dx_f32, alpha_f32, dy_bf16, proj_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_b2_proj_bf16_gen_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& alpha, const at::Tensor& proj_saved_bf16, const at::Tensor& u_x,
    double eps, bool saved_is_xbar, bool quantize_u_bf16, bool output_f32_uxhat) {
  TORCH_CHECK(saved_is_xbar, "rms_b2_proj_bf16_gen only supports saved_is_xbar=true (gamma-free xbar)");
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && alpha.is_cuda() && proj_saved_bf16.is_cuda() && u_x.is_cuda());
  const int dev = x.get_device();
  TORCH_CHECK(gamma.get_device() == dev && rstd.get_device() == dev && alpha.get_device() == dev
              && proj_saved_bf16.get_device() == dev && u_x.get_device() == dev);
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat
              && alpha.scalar_type() == at::kFloat && proj_saved_bf16.scalar_type() == at::kBFloat16 && u_x.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 16 && (x.size(1) % 16 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous()
              && alpha.dim() == 1 && alpha.size(0) == x.size(0) && alpha.is_contiguous()
              && proj_saved_bf16.sizes() == x.sizes() && proj_saved_bf16.is_contiguous()
              && u_x.sizes() == x.sizes() && u_x.is_contiguous());

  const int64_t rows = x.size(0), D = x.size(1);
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_xhat_f32 = output_f32_uxhat ? at::empty({rows, D}, x.options()) : at::empty({0}, x.options());
  at::Tensor u_xhat_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor d_x_rms2 = at::empty({rows, D}, x.options());
  if (rows == 0) return {u_xhat_f32, u_xhat_bf16, d_x_rms2, at::zeros({D}, x.options())};
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(gamma.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(u_x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(proj_saved_bf16.data_ptr()) & 7u) == 0),
              "rms_b2_proj_bf16_gen: inputs must be 16B/8B aligned");

  check_rows_width_i32(rows, D, "rms_b2_proj_bf16_gen");
  const int parts = std::max(1, std::min(kMaxParts128, static_cast<int>((rows + 3) / 4)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* pdgp = scratch.data_ptr();
  int d4 = static_cast<int>(D / 4);
  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pal = alpha.data_ptr();
  void* ppr = proj_saved_bf16.data_ptr();
  void* pux = u_x.data_ptr();
  void* puxhb = u_xhat_bf16.data_ptr();
  void* pdxr = d_x_rms2.data_ptr();
  float eps_f = static_cast<float>(eps);
  int q_u = quantize_u_bf16 ? 1 : 0;
  int rows_i = static_cast<int>(rows);
  if (output_f32_uxhat) {
    const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_b2_proj_bf16_f32_gen, "rms_b2_proj_bf16_f32_gen");
    void* puxhf = u_xhat_f32.data_ptr();
    void* args[] = {&px, &pg, &pr, &pal, &ppr, &pux, &puxhf, &puxhb, &pdxr, &pdgp, &eps_f, &q_u, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.rms_b2_proj_bf16_f32_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
  } else {
    const unsigned int smem_bytes = checked_dyn_smem_bytes(16LL * D, dk.max_dyn_rms_b2_proj_bf16_only_gen, "rms_b2_proj_bf16_only_gen");
    void* args[] = {&px, &pg, &pr, &pal, &ppr, &pux, &puxhb, &pdxr, &pdgp, &eps_f, &q_u, &rows_i, &d4};
    CU_CHECK(cuLaunchKernel(dk.rms_b2_proj_bf16_only_gen, static_cast<unsigned int>(parts), 1, 1, 32, 4, 1, smem_bytes, stream, args, nullptr));
  }
  at::Tensor dgamma = reduce_partials_impl(dk, pdgp, parts, static_cast<int>(D), x.options(), stream);
  return {u_xhat_f32, u_xhat_bf16, d_x_rms2, dgamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_fwd_mxfp8_gen_op(
    const at::Tensor& x, const at::Tensor& gamma, double eps) {
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && x.get_device() == gamma.get_device());
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 32 && (x.size(1) % 32 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous());

  const int64_t rows = x.size(0), D = x.size(1);
  check_rows_width_i32(rows, D, "rms_fwd_mxfp8_gen");
  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int64_t k_pad64 = (rows + 63) & ~63LL;
  const int64_t k_tiles = k_pad64 / 64;
  at::Tensor out_f32 = at::empty({rows, D}, x.options());
  at::Tensor out_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor out_fp8 = at::empty({k_tiles, D, 64}, x.options().dtype(at::kByte));
  at::Tensor out_sf = at::empty({k_tiles * 2, D}, x.options().dtype(at::kByte));
  at::Tensor rstd = at::empty({rows}, x.options());
  if (rows == 0) return {out_f32, out_bf16, out_fp8, out_sf, rstd};
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(gamma.data_ptr()) & 15u) == 0),
              "rms_fwd_mxfp8_gen: inputs must be 16B aligned");

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pof = out_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  void* pfp8 = out_fp8.data_ptr();
  void* psf = out_sf.data_ptr();
  void* pr = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows), D_i = static_cast<int>(D);
  if (D == 512) {
    void* args[] = {&px, &pg, &pof, &pob, &pfp8, &psf, &pr, &eps_f, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.rms_fwd_w512_mxfp8, static_cast<unsigned int>(k_tiles), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&px, &pg, &pof, &pob, &pfp8, &psf, &pr, &eps_f, &rows_i, &D_i};
    CU_CHECK(cuLaunchKernel(dk.rms_fwd_mxfp8_gen, static_cast<unsigned int>(k_tiles), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  }
  return {out_f32, out_bf16, out_fp8, out_sf, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_res_b1_proj_mxfp8_gen_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& dx_hat_f32, const at::Tensor& dy_f32, bool save_xbar) {
  TORCH_CHECK(save_xbar, "rms_res_b1_proj_mxfp8_gen only supports save_xbar=true (gamma-free xbar)");
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && dx_hat_f32.is_cuda() && dy_f32.is_cuda());
  const int dev = x.get_device();
  TORCH_CHECK(gamma.get_device() == dev && rstd.get_device() == dev && dx_hat_f32.get_device() == dev && dy_f32.get_device() == dev);
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat
              && dx_hat_f32.scalar_type() == at::kFloat && dy_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 32 && (x.size(1) % 32 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous()
              && dx_hat_f32.sizes() == x.sizes() && dx_hat_f32.is_contiguous()
              && dy_f32.sizes() == x.sizes() && dy_f32.is_contiguous());

  const int64_t rows = x.size(0), D = x.size(1);
  check_rows_width_i32(rows, D, "rms_res_b1_proj_mxfp8_gen");
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int64_t k_pad64 = (rows + 63) & ~63LL;
  const int64_t k_tiles = k_pad64 / 64;
  at::Tensor dx_f32 = at::empty({rows, D}, x.options());
  at::Tensor alpha_f32 = at::empty({rows}, x.options());
  at::Tensor dy_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor dy_fp8 = at::empty({k_tiles, D, 64}, x.options().dtype(at::kByte));
  at::Tensor dy_sf = at::empty({k_tiles * 2, D}, x.options().dtype(at::kByte));
  at::Tensor proj_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  if (rows == 0) return {dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, proj_bf16};
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(gamma.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(dx_hat_f32.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(dy_f32.data_ptr()) & 15u) == 0),
              "rms_res_b1_proj_mxfp8_gen: fp32 inputs must be 16B aligned");

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdh = dx_hat_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdx = dx_f32.data_ptr();
  void* pal = alpha_f32.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  void* pfp8 = dy_fp8.data_ptr();
  void* psf = dy_sf.data_ptr();
  void* ppr = proj_bf16.data_ptr();
  int rows_i = static_cast<int>(rows), D_i = static_cast<int>(D);
  if (D == 512) {
    void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pal, &pdyb, &pfp8, &psf, &ppr, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.rms_res_b1_proj_w512_mxfp8, static_cast<unsigned int>(k_tiles), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pal, &pdyb, &pfp8, &psf, &ppr, &rows_i, &D_i};
    CU_CHECK(cuLaunchKernel(dk.rms_res_b1_proj_mxfp8_gen, static_cast<unsigned int>(k_tiles), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  }
  return {dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, proj_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_b2_proj_mxfp8_gen_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& alpha, const at::Tensor& proj_saved_bf16, const at::Tensor& u_x,
    double eps, bool saved_is_xbar, bool quantize_u_bf16) {
  TORCH_CHECK(saved_is_xbar, "rms_b2_proj_mxfp8_gen only supports saved_is_xbar=true (gamma-free xbar)");
  TORCH_CHECK(x.is_cuda() && gamma.is_cuda() && rstd.is_cuda() && alpha.is_cuda() && proj_saved_bf16.is_cuda() && u_x.is_cuda());
  const int dev = x.get_device();
  TORCH_CHECK(gamma.get_device() == dev && rstd.get_device() == dev && alpha.get_device() == dev
              && proj_saved_bf16.get_device() == dev && u_x.get_device() == dev);
  TORCH_CHECK(x.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat && rstd.scalar_type() == at::kFloat
              && alpha.scalar_type() == at::kFloat && proj_saved_bf16.scalar_type() == at::kBFloat16 && u_x.scalar_type() == at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.size(1) >= 32 && (x.size(1) % 32 == 0) && x.is_contiguous()
              && gamma.dim() == 1 && gamma.size(0) == x.size(1) && gamma.is_contiguous()
              && rstd.dim() == 1 && rstd.size(0) == x.size(0) && rstd.is_contiguous()
              && alpha.dim() == 1 && alpha.size(0) == x.size(0) && alpha.is_contiguous()
              && proj_saved_bf16.sizes() == x.sizes() && proj_saved_bf16.is_contiguous()
              && u_x.sizes() == x.sizes() && u_x.is_contiguous());

  const int64_t rows = x.size(0), D = x.size(1);
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int64_t k_pad64 = (rows + 63) & ~63LL;
  const int64_t k_tiles = k_pad64 / 64;
  at::Tensor u_xhat_bf16 = at::empty({rows, D}, x.options().dtype(at::kBFloat16));
  at::Tensor u_xhat_fp8 = at::empty({k_tiles, D, 64}, x.options().dtype(at::kByte));
  at::Tensor u_xhat_sf = at::empty({k_tiles * 2, D}, x.options().dtype(at::kByte));
  at::Tensor d_x_rms2 = at::empty({rows, D}, x.options());
  if (rows == 0) return {u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, at::zeros({D}, x.options())};
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(gamma.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(u_x.data_ptr()) & 15u) == 0)
              && ((reinterpret_cast<uintptr_t>(proj_saved_bf16.data_ptr()) & 7u) == 0),
              "rms_b2_proj_mxfp8_gen: inputs must be 16B/8B aligned");

  check_rows_width_i32(rows, D, "rms_b2_proj_mxfp8_gen");
  const int parts = std::max(1, std::min(256, static_cast<int>(k_tiles)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* pdgp = scratch.data_ptr();

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pal = alpha.data_ptr();
  void* ppr = proj_saved_bf16.data_ptr();
  void* pux = u_x.data_ptr();
  void* puxhb = u_xhat_bf16.data_ptr();
  void* pfp8 = u_xhat_fp8.data_ptr();
  void* psf = u_xhat_sf.data_ptr();
  void* pdxr = d_x_rms2.data_ptr();
  float eps_f = static_cast<float>(eps);
  int q_u = quantize_u_bf16 ? 1 : 0;
  int rows_i = static_cast<int>(rows), kt_i = static_cast<int>(k_tiles), D_i = static_cast<int>(D);
  if (D == 512) {
    void* args[] = {&px, &pg, &pr, &pal, &ppr, &pux, &puxhb, &pfp8, &psf, &pdxr, &pdgp, &eps_f, &q_u, &rows_i, &kt_i};
    CU_CHECK(cuLaunchKernel(dk.rms_b2_proj_w512_mxfp8, static_cast<unsigned int>(parts), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  } else {
    const unsigned int smem_bytes = checked_dyn_smem_bytes(4LL * D, dk.max_dyn_rms_b2_proj_mxfp8_gen, "rms_b2_proj_mxfp8_gen");
    void* args[] = {&px, &pg, &pr, &pal, &ppr, &pux, &puxhb, &pfp8, &psf, &pdxr, &pdgp, &eps_f, &q_u, &rows_i, &kt_i, &D_i};
    CU_CHECK(cuLaunchKernel(dk.rms_b2_proj_mxfp8_gen, static_cast<unsigned int>(parts), 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  }
  at::Tensor dgamma = reduce_partials_impl(dk, pdgp, parts, static_cast<int>(D), x.options(), stream);
  return {u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, dgamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_mxfp8_gen_op(const at::Tensor& dy) {
  TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.dim() == 2
              && dy.size(1) >= 32 && (dy.size(1) % 32 == 0) && dy.is_contiguous(),
              "cast_dy_colsum_mxfp8_gen requires contiguous CUDA fp32 [rows, D] with D%32==0");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(dy.data_ptr()) & 15u) == 0,
              "cast_dy_colsum_mxfp8_gen: dy must be 16B aligned");

  const int64_t rows = dy.size(0), D = dy.size(1);
  check_rows_width_i32(rows, D, "cast_dy_colsum_mxfp8_gen");
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int64_t k_pad64 = (rows + 63) & ~63LL;
  const int64_t k_tiles = k_pad64 / 64;
  at::Tensor dy_fp8 = at::empty({k_tiles, D, 64}, dy.options().dtype(at::kByte));
  at::Tensor dy_sf = at::empty({k_tiles * 2, D}, dy.options().dtype(at::kByte));
  at::Tensor db = at::zeros({D}, dy.options());
  if (rows == 0) return {dy_fp8, dy_sf, db};

  const unsigned int gx = static_cast<unsigned int>(std::max<int64_t>(1, std::min<int64_t>(k_tiles, 440)));
  const unsigned int gy = static_cast<unsigned int>((D + 63) / 64);
  void* pdy = dy.data_ptr();
  void* pfp8 = dy_fp8.data_ptr();
  void* psf = dy_sf.data_ptr();
  void* pdb = db.data_ptr();
  int rows_i = static_cast<int>(rows), kp_i = static_cast<int>(k_pad64), D_i = static_cast<int>(D);
  void* args[] = {&pdy, &pfp8, &psf, &pdb, &rows_i, &kp_i, &D_i};
  CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_mxfp8_gen, gx, gy, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {dy_fp8, dy_sf, db};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_mxfp8_beta1_gen_op(
    const at::Tensor& dy, at::Tensor db_out) {
  TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.dim() == 2
              && dy.size(1) >= 32 && (dy.size(1) % 32 == 0) && dy.is_contiguous(),
              "cast_dy_colsum_mxfp8_beta1_gen requires contiguous CUDA fp32 [rows, D] with D%32==0");
  TORCH_CHECK(db_out.is_cuda() && db_out.device() == dy.device() && db_out.scalar_type() == at::kFloat
              && db_out.dim() == 1 && db_out.size(0) == dy.size(1) && db_out.is_contiguous(),
              "cast_dy_colsum_mxfp8_beta1_gen requires contiguous CUDA fp32 [D] db_out on same device");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(dy.data_ptr()) & 15u) == 0,
              "cast_dy_colsum_mxfp8_beta1_gen: dy must be 16B aligned");
  TORCH_CHECK(!pr25_ranges_overlap(dy, db_out),
              "cast_dy_colsum_mxfp8_beta1_gen: db_out must not overlap dy");

  const int64_t rows = dy.size(0), D = dy.size(1);
  check_rows_width_i32(rows, D, "cast_dy_colsum_mxfp8_beta1_gen");
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int64_t k_pad64 = (rows + 63) & ~63LL;
  const int64_t k_tiles = k_pad64 / 64;
  at::Tensor dy_fp8 = at::empty({k_tiles, D, 64}, dy.options().dtype(at::kByte));
  at::Tensor dy_sf = at::empty({k_tiles * 2, D}, dy.options().dtype(at::kByte));
  if (rows == 0) return {dy_fp8, dy_sf, db_out};

  const unsigned int gx = static_cast<unsigned int>(std::max<int64_t>(1, std::min<int64_t>(k_tiles, 440)));
  const unsigned int gy = static_cast<unsigned int>((D + 63) / 64);
  void* pdy = dy.data_ptr();
  void* pfp8 = dy_fp8.data_ptr();
  void* psf = dy_sf.data_ptr();
  void* pdb = db_out.data_ptr();
  int rows_i = static_cast<int>(rows), kp_i = static_cast<int>(k_pad64), D_i = static_cast<int>(D);
  void* args[] = {&pdy, &pfp8, &psf, &pdb, &rows_i, &kp_i, &D_i};
  CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_mxfp8_gen, gx, gy, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {dy_fp8, dy_sf, db_out};
}

// -----------------------------------------------------------------------------
// Reverse-Edge R Precise B2 ops
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor> silu_fwd_f32_and_hx_bf16_op(
    const at::Tensor& p_f32, const at::Tensor& x_f32) {
  TORCH_CHECK(p_f32.is_cuda() && x_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && x_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) == 512 && p_f32.is_contiguous()
              && x_f32.sizes() == p_f32.sizes() && x_f32.is_contiguous());

  const int64_t rows = p_f32.size(0);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor h_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor h_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor x_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {h_f32, h_bf16, x_bf16};

  int rows_i = static_cast<int>(rows);
  void* pp = p_f32.data_ptr();
  void* px = x_f32.data_ptr();
  void* phf = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  void* pxb = x_bf16.data_ptr();
  void* args[] = {&pp, &px, &phf, &phb, &pxb, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.silu_fwd_f32_and_hx_bf16, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {h_f32, h_bf16, x_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> silu_b1_f32_save_dp_dy_bf16_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& dy_f32) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && dy_f32.is_cuda()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat && dy_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) == 512 && p_f32.is_contiguous()
              && dh_f32.sizes() == p_f32.sizes() && dh_f32.is_contiguous()
              && dy_f32.dim() == 2 && dy_f32.size(0) == p_f32.size(0) && dy_f32.size(1) == 256 && dy_f32.is_contiguous());

  const int64_t rows = p_f32.size(0);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dp_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor dp_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor dy_bf16 = at::empty({rows, 256}, p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {dp_f32, dp_bf16, dy_bf16};

  int rows_i = static_cast<int>(rows);
  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdpf = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  void* args[] = {&pp, &pdh, &pdy, &pdpf, &pdpb, &pdyb, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.silu_b1_f32_save_dp_dy_bf16, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dp_f32, dp_bf16, dy_bf16};
}

at::Tensor cast_f32_to_bf16_vec4_op(const at::Tensor& in_f32) {
  TORCH_CHECK(in_f32.is_cuda() && in_f32.scalar_type() == at::kFloat && in_f32.is_contiguous() && (in_f32.numel() % 4) == 0);
  at::Tensor out_bf16 = at::empty(in_f32.sizes(), in_f32.options().dtype(at::kBFloat16));
  if (in_f32.numel() == 0) return out_bf16;

  const int dev = in_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  int total_vec4 = static_cast<int>(in_f32.numel() / 4);
  void* pin = in_f32.data_ptr();
  void* pout = out_bf16.data_ptr();
  void* args[] = {&pin, &pout, &total_vec4};
  CU_CHECK(cuLaunchKernel(dk.cast_f32_to_bf16_vec4, static_cast<unsigned int>((total_vec4 + 255) / 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out_bf16;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> silu_b2_f32_dual_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& u_p_f32) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && u_p_f32.is_cuda()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat && u_p_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) == 512 && p_f32.is_contiguous()
              && dh_f32.sizes() == p_f32.sizes() && dh_f32.is_contiguous()
              && u_p_f32.sizes() == p_f32.sizes() && u_p_f32.is_contiguous());

  const int64_t rows = p_f32.size(0);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_h_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor u_h_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor d_p_b1_f32 = at::empty({rows, 512}, p_f32.options());
  if (rows == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  int rows_i = static_cast<int>(rows);
  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pup = u_p_f32.data_ptr();
  void* puhf = u_h_f32.data_ptr();
  void* puhb = u_h_bf16.data_ptr();
  void* pdp = d_p_b1_f32.data_ptr();
  void* args[] = {&pp, &pdh, &pup, &puhf, &puhb, &pdp, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.silu_b2_f32_dual, static_cast<unsigned int>((rows + 3) / 4), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> silu_bwd_accum_f32_dual_db1_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const c10::optional<at::Tensor>& prior_dp_f32) {
  TORCH_CHECK(p_f32.is_cuda() && dh_f32.is_cuda() && dh_f32.get_device() == p_f32.get_device()
              && p_f32.scalar_type() == at::kFloat && dh_f32.scalar_type() == at::kFloat);
  TORCH_CHECK(p_f32.dim() == 2 && p_f32.size(1) == 512 && p_f32.is_contiguous()
              && dh_f32.sizes() == p_f32.sizes() && dh_f32.is_contiguous());
  check_rows_width_i32(p_f32.size(0), 512, "silu_bwd_accum_f32_dual_db1");
  check_a16(p_f32, "silu_bwd_accum_f32_dual_db1(p)");
  check_a16(dh_f32, "silu_bwd_accum_f32_dual_db1(dh)");

  const bool has_prior = prior_dp_f32.has_value() && prior_dp_f32->defined();
  if (has_prior) {
    TORCH_CHECK(prior_dp_f32->is_cuda() && prior_dp_f32->get_device() == p_f32.get_device()
                && prior_dp_f32->scalar_type() == at::kFloat
                && prior_dp_f32->sizes() == p_f32.sizes() && prior_dp_f32->is_contiguous());
    check_a16(*prior_dp_f32, "silu_bwd_accum_f32_dual_db1(prior)");
  }

  const int64_t rows = p_f32.size(0);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dp_total_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor dp_total_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {dp_total_f32, dp_total_bf16, at::zeros({512}, p_f32.options())};

  const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((rows + 1) / 2)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, 512);
  void* pdbp = scratch.data_ptr();

  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pdpf = dp_total_f32.data_ptr();
  void* pdpb = dp_total_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  if (has_prior) {
    void* ppr = prior_dp_f32->data_ptr();
    void* args[] = {&pp, &pdh, &ppr, &pdpf, &pdpb, &pdbp, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.silu_bwd_accum_f32_dual_db1_prior, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&pp, &pdh, &pdpf, &pdpb, &pdbp, &rows_i};
    CU_CHECK(cuLaunchKernel(dk.silu_bwd_accum_f32_dual_db1_noprior, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
  }

  at::Tensor db1 = reduce_partials_impl(dk, pdbp, parts, 512, p_f32.options(), stream);
  return {dp_total_f32, dp_total_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor> col_sum_f32_cast_bf16_w512_op(const at::Tensor& in_f32) {
  TORCH_CHECK(in_f32.is_cuda() && in_f32.scalar_type() == at::kFloat && in_f32.dim() == 2 && in_f32.size(1) == 512 && in_f32.is_contiguous());
  check_rows_width_i32(in_f32.size(0), 512, "col_sum_f32_cast_bf16_w512");
  check_a16(in_f32, "col_sum_f32_cast_bf16_w512(in)");

  const int64_t rows = in_f32.size(0);
  const int dev = in_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out_bf16 = at::empty({rows, 512}, in_f32.options().dtype(at::kBFloat16));
  if (rows == 0) return {out_bf16, at::zeros({512}, in_f32.options())};

  const int parts = std::max(1, std::min(kMaxParts256, static_cast<int>((rows + 1) / 2)));
  at::Tensor scratch = get_partials_scratch_tensor(dev, stream, parts, 512);
  void* pp = scratch.data_ptr();

  void* pin = in_f32.data_ptr();
  void* pob = out_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pin, &pob, &pp, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.col_sum_f32_cast_bf16_w512, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));

  at::Tensor db1 = reduce_partials_impl(dk, pp, parts, 512, in_f32.options(), stream);
  return {out_bf16, db1};
}

TORCH_LIBRARY(c_b2_precise, m) {
  m.def("gemm_3xtf32_f32(Tensor A, Tensor B, bool transB) -> Tensor");
  m.def("gemm_3xtf32_add_f32(Tensor A, Tensor B, Tensor skip, bool transB) -> Tensor");
  m.def("bf16_wgrad_f32(Tensor A, Tensor B, bool transA, bool transB) -> Tensor");
  m.def("rms_norm_fwd_f32_and_bf16(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("gate_fwd_f32_and_h_bf16(Tensor p_f32) -> (Tensor, Tensor)");
  m.def("add_bias_residual_w256_inplace(Tensor(a!) y, Tensor bias, Tensor skip) -> Tensor(a!)");
  m.def("gate_b1_f32_save_dp_bf16(Tensor p_f32, Tensor dh_f32) -> (Tensor, Tensor)");
  m.def("rms_res_b1_f32_save_dy_bf16(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor)");
  m.def("rms_b2_f32_dual(Tensor x, Tensor gamma, Tensor rstd, Tensor cross, Tensor dx_hat_f32, Tensor u_x) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("gate_b2_f32_dual(Tensor p_f32, Tensor dh_f32, Tensor u_p_f32) -> (Tensor, Tensor, Tensor)");
  m.def("cast_dy_colsum_db2(Tensor dy_f32) -> (Tensor, Tensor)");
  m.def("gate_bwd_accum_f32_dual_db1(Tensor p_f32, Tensor dh_f32, Tensor? prior_dp_f32) -> (Tensor, Tensor, Tensor)");
  m.def("col_sum_f32_cast_bf16_w1024(Tensor in_f32) -> (Tensor, Tensor)");
  m.def("rms_res_bwd_f32(Tensor dx_hat, Tensor x, Tensor gamma, Tensor rstd, Tensor? dy_skip) -> (Tensor, Tensor)");
  m.def("rms_res_bwd_f32_inplace(Tensor dx_hat, Tensor x, Tensor gamma, Tensor rstd, Tensor? dy_skip, Tensor(a!) dx_prior) -> (Tensor(a!), Tensor)");
  m.def("silu_fwd_f32_and_hx_bf16(Tensor p_f32, Tensor x_f32) -> (Tensor, Tensor, Tensor)");
  m.def("silu_b1_f32_save_dp_dy_bf16(Tensor p_f32, Tensor dh_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor)");
  m.def("cast_f32_to_bf16_vec4(Tensor in_f32) -> Tensor");
  m.def("silu_b2_f32_dual(Tensor p_f32, Tensor dh_f32, Tensor u_p_f32) -> (Tensor, Tensor, Tensor)");
  m.def("silu_bwd_accum_f32_dual_db1(Tensor p_f32, Tensor dh_f32, Tensor? prior_dp_f32) -> (Tensor, Tensor, Tensor)");
  m.def("col_sum_f32_cast_bf16_w512(Tensor in_f32) -> (Tensor, Tensor)");
  m.def("gate_b2_bf16_up_dual_gen(Tensor p_f32, Tensor dh_f32, Tensor u_p_bf16) -> (Tensor, Tensor, Tensor)");
  m.def("rms_res_b1_proj_bf16_gen(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat_f32, Tensor dy_f32, bool save_xbar=True) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_b2_proj_bf16_gen(Tensor x, Tensor gamma, Tensor rstd, Tensor alpha, Tensor proj_saved_bf16, Tensor u_x, float eps=1e-6, bool saved_is_xbar=True, bool quantize_u_bf16=False, bool output_f32_uxhat=False) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_fwd_mxfp8_gen(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_res_b1_proj_mxfp8_gen(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat_f32, Tensor dy_f32, bool save_xbar=True) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_b2_proj_mxfp8_gen(Tensor x, Tensor gamma, Tensor rstd, Tensor alpha, Tensor proj_saved_bf16, Tensor u_x, float eps=1e-6, bool saved_is_xbar=True, bool quantize_u_bf16=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("cast_dy_colsum_mxfp8_gen(Tensor dy) -> (Tensor, Tensor, Tensor)");
  m.def("cast_dy_colsum_mxfp8_beta1_gen(Tensor dy, Tensor(a!) db_out) -> (Tensor, Tensor, Tensor(a!))");
}

TORCH_LIBRARY_IMPL(c_b2_precise, CUDA, m) {
  m.impl("gemm_3xtf32_f32", gemm_3xtf32_f32_op);
  m.impl("gemm_3xtf32_add_f32", gemm_3xtf32_add_f32_op);
  m.impl("bf16_wgrad_f32", bf16_wgrad_f32_op);
  m.impl("rms_norm_fwd_f32_and_bf16", rms_norm_fwd_f32_and_bf16_op);
  m.impl("gate_fwd_f32_and_h_bf16", gate_fwd_f32_and_h_bf16_op);
  m.impl("add_bias_residual_w256_inplace", add_bias_residual_w256_inplace_op);
  m.impl("gate_b1_f32_save_dp_bf16", gate_b1_f32_save_dp_bf16_op);
  m.impl("rms_res_b1_f32_save_dy_bf16", rms_res_b1_f32_save_dy_bf16_op);
  m.impl("rms_b2_f32_dual", rms_b2_f32_dual_op);
  m.impl("gate_b2_f32_dual", gate_b2_f32_dual_op);
  m.impl("cast_dy_colsum_db2", cast_dy_colsum_db2_op);
  m.impl("gate_bwd_accum_f32_dual_db1", gate_bwd_accum_f32_dual_db1_op);
  m.impl("col_sum_f32_cast_bf16_w1024", col_sum_f32_cast_bf16_w1024_op);
  m.impl("rms_res_bwd_f32", rms_res_bwd_f32_op);
  m.impl("rms_res_bwd_f32_inplace", rms_res_bwd_f32_inplace_op);
  m.impl("silu_fwd_f32_and_hx_bf16", silu_fwd_f32_and_hx_bf16_op);
  m.impl("silu_b1_f32_save_dp_dy_bf16", silu_b1_f32_save_dp_dy_bf16_op);
  m.impl("cast_f32_to_bf16_vec4", cast_f32_to_bf16_vec4_op);
  m.impl("silu_b2_f32_dual", silu_b2_f32_dual_op);
  m.impl("silu_bwd_accum_f32_dual_db1", silu_bwd_accum_f32_dual_db1_op);
  m.impl("col_sum_f32_cast_bf16_w512", col_sum_f32_cast_bf16_w512_op);
  m.impl("gate_b2_bf16_up_dual_gen", gate_b2_bf16_up_dual_gen_op);
  m.impl("rms_res_b1_proj_bf16_gen", rms_res_b1_proj_bf16_gen_op);
  m.impl("rms_b2_proj_bf16_gen", rms_b2_proj_bf16_gen_op);
  m.impl("rms_fwd_mxfp8_gen", rms_fwd_mxfp8_gen_op);
  m.impl("rms_res_b1_proj_mxfp8_gen", rms_res_b1_proj_mxfp8_gen_op);
  m.impl("rms_b2_proj_mxfp8_gen", rms_b2_proj_mxfp8_gen_op);
  m.impl("cast_dy_colsum_mxfp8_gen", cast_dy_colsum_mxfp8_gen_op);
  m.impl("cast_dy_colsum_mxfp8_beta1_gen", cast_dy_colsum_mxfp8_beta1_gen_op);
}

}  // namespace
