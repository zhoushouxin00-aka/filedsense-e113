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
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts = 440;  // 4 CTAs/SM on 110-SM sm_120 -> 1024 threads/SM
constexpr size_t kMinWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB for wgrad split-K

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

// -----------------------------------------------------------------------------
// Embedded CUBIN Driver-API loader (per-device cached CUmodule & CUfunctions)
// -----------------------------------------------------------------------------
struct DeviceKernels {
  bool loaded = false;
  CUmodule mod = nullptr;
  CUfunction rms_norm_f32_to_bf16 = nullptr;
  CUfunction gate_bf16_bias_to_bf16 = nullptr;
  CUfunction cast_dy_colsum_db2 = nullptr;
  CUfunction gate_bwd_bf16_db1 = nullptr;
  CUfunction rms_norm_residual_bwd_f32 = nullptr;
  CUfunction reduce_partials_f32 = nullptr;
  CUfunction add_bias_w256_f32_inplace = nullptr;
};

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;

const DeviceKernels& get_kernels(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels[dev].loaded) {
    return g_kernels[dev];
  }
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels[dev].loaded) {
    return g_kernels[dev];
  }
  // Ensure primary CUDA context is active via ATen before calling Driver API.
  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  CU_CHECK(cuModuleGetFunction(&dk.rms_norm_f32_to_bf16, dk.mod, "rms_norm_f32_to_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bf16_bias_to_bf16, dk.mod, "gate_bf16_bias_to_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_db2, dk.mod, "cast_dy_colsum_db2"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bwd_bf16_db1, dk.mod, "gate_bwd_bf16_db1"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_norm_residual_bwd_f32, dk.mod, "rms_norm_residual_bwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_partials_f32, dk.mod, "reduce_partials_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.add_bias_w256_f32_inplace, dk.mod, "add_bias_w256_f32_inplace"));
  dk.loaded = true;
  g_kernels[dev] = dk;
  return g_kernels[dev];
}

// -----------------------------------------------------------------------------
// Workspace helper (at least 32 MiB per device)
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

// -----------------------------------------------------------------------------
// Cached cuBLASLt Matmul Plans
// -----------------------------------------------------------------------------
struct LtPlanKey {
  int dev;
  int64_t m;      // col-major D rows
  int64_t n;      // col-major D cols
  int64_t k;      // reduction dim
  int transa;     // 0=N, 1=T
  int transb;     // 0=N, 1=T
  int cd_f32;     // 0=BF16, 1=FP32
  int has_bias;   // 0=DEFAULT, 1=EPILOGUE_BIAS (fp32)

  bool operator<(const LtPlanKey& o) const {
    return std::tie(dev, m, n, k, transa, transb, cd_f32, has_bias) <
           std::tie(o.dev, o.m, o.n, o.k, o.transa, o.transb, o.cd_f32, o.has_bias);
  }
};

struct LtPlan {
  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t aDesc = nullptr;
  cublasLtMatrixLayout_t bDesc = nullptr;
  cublasLtMatrixLayout_t cDesc = nullptr;
  cublasLtMatrixLayout_t dDesc = nullptr;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
  std::unique_ptr<std::mutex> mu = std::make_unique<std::mutex>();
  int chosen = -1;
};

std::mutex g_plan_mutex;
std::map<LtPlanKey, LtPlan> g_plans;
std::atomic<int64_t> g_wout_fused_calls{0};
std::atomic<int64_t> g_wout_fallback_calls{0};

LtPlan& get_or_create_plan(const LtPlanKey& key, cublasLtHandle_t handle, size_t ws_size,
                           const void* sample_bias_ptr) {
  std::lock_guard<std::mutex> lock(g_plan_mutex);
  auto it = g_plans.find(key);
  if (it != g_plans.end()) {
    return it->second;
  }

  LtPlan plan;
  CUBLASLT_CHECK(cublasLtMatmulDescCreate(&plan.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t opA = key.transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = key.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
  CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));

  if (key.has_bias) {
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
        plan.opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    if (sample_bias_ptr != nullptr) {
      CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
          plan.opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &sample_bias_ptr, sizeof(sample_bias_ptr)));
    }
  }

  const uint64_t a_rows = key.transa ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.m);
  const uint64_t a_cols = key.transa ? static_cast<uint64_t>(key.m) : static_cast<uint64_t>(key.k);
  const uint64_t b_rows = key.transb ? static_cast<uint64_t>(key.n) : static_cast<uint64_t>(key.k);
  const uint64_t b_cols = key.transb ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.n);
  const cudaDataType_t cd_type = key.cd_f32 ? CUDA_R_32F : CUDA_R_16BF;

  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_16BF, a_rows, a_cols, static_cast<int64_t>(a_rows)));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_16BF, b_rows, b_cols, static_cast<int64_t>(b_rows)));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.cDesc, cd_type, static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n), key.m));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.dDesc, cd_type, static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n), key.m));

  cublasLtMatmulPreference_t pref = nullptr;
  CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));

  constexpr int kMaxAlgos = 8;
  plan.algos.resize(kMaxAlgos);
  int returned = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      handle, plan.opDesc, plan.aDesc, plan.bDesc, plan.cDesc, plan.dDesc,
      pref, kMaxAlgos, plan.algos.data(), &returned);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
    plan.algos.clear();
  } else {
    plan.algos.resize(returned);
  }

  auto [inserted, _] = g_plans.emplace(key, std::move(plan));
  return inserted->second;
}

bool run_lt_plan(LtPlan& plan, cublasLtHandle_t handle,
                 const void* A, const void* B, const void* C, void* D,
                 const void* bias_ptr, float alpha, float beta,
                 void* ws, size_t ws_size, cudaStream_t stream) {
  if (plan.algos.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(*plan.mu);
  if (bias_ptr != nullptr) {
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
        plan.opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)));
  }
  if (plan.chosen >= 0) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha, A, plan.aDesc, B, plan.bDesc,
        &beta, C, plan.cDesc, D, plan.dDesc,
        &plan.algos[plan.chosen].algo, ws, ws_size, stream);
    return st == CUBLAS_STATUS_SUCCESS;
  }
  for (int i = 0; i < static_cast<int>(plan.algos.size()); ++i) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha, A, plan.aDesc, B, plan.bDesc,
        &beta, C, plan.cDesc, D, plan.dDesc,
        &plan.algos[i].algo, ws, ws_size, stream);
    if (st == CUBLAS_STATUS_SUCCESS) {
      plan.chosen = i;
      return true;
    }
  }
  return false;
}

inline void check_cuda_contig_aligned(const at::Tensor& t, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has wrong dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
}

void launch_reduce_partials(const DeviceKernels& dk, const at::Tensor& partials,
                            at::Tensor& out, int num_parts, int cols, CUstream stream) {
  const void* p_ptr = partials.data_ptr();
  void* o_ptr = out.data_ptr();
  void* args[] = {&p_ptr, &o_ptr, &num_parts, &cols};
  const unsigned int grid_x = static_cast<unsigned int>((cols + 255) / 256);
  CU_CHECK(cuLaunchKernel(
      dk.reduce_partials_f32, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
}

// -----------------------------------------------------------------------------
// Op 1: rms_norm_f32_to_bf16(x, gamma, eps) -> (x_hat_bf16, rstd_f32)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> rms_norm_f32_to_bf16_op(
    const at::Tensor& x, const at::Tensor& gamma, double eps_d) {
  check_cuda_contig_aligned(x, at::kFloat, "x");
  check_cuda_contig_aligned(gamma, at::kFloat, "gamma");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 256, "x must be [E, 256]");
  TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == 256, "gamma must be [256]");

  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(x.device());
  const int rows = static_cast<int>(x.size(0));
  auto out_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  auto rstd = at::empty({rows}, x.options().dtype(at::kFloat));
  if (rows == 0) {
    return {out_bf16, rstd};
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* x_ptr = x.data_ptr();
  const void* g_ptr = gamma.data_ptr();
  void* o_ptr = out_bf16.data_ptr();
  void* r_ptr = rstd.data_ptr();
  float eps = static_cast<float>(eps_d);
  int r_arg = rows;
  void* args[] = {&x_ptr, &g_ptr, &o_ptr, &r_ptr, &eps, &r_arg};
  const unsigned int grid_x = static_cast<unsigned int>((rows + 7) / 8);
  CU_CHECK(cuLaunchKernel(
      dk.rms_norm_f32_to_bf16, grid_x, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  return {out_bf16, rstd};
}

// -----------------------------------------------------------------------------
// Op 2: gate_bf16_bias_fwd(p_bf16, b1_f32) -> h_bf16
// -----------------------------------------------------------------------------
at::Tensor gate_bf16_bias_fwd_op(const at::Tensor& p_bf16, const at::Tensor& b1) {
  check_cuda_contig_aligned(p_bf16, at::kBFloat16, "p_bf16");
  check_cuda_contig_aligned(b1, at::kFloat, "b1");
  TORCH_CHECK(p_bf16.dim() == 2 && p_bf16.size(1) == 1024, "p_bf16 must be [E, 1024]");
  TORCH_CHECK(b1.dim() == 1 && b1.size(0) == 1024, "b1 must be [1024]");

  const int dev = p_bf16.get_device();
  const c10::cuda::CUDAGuard guard(p_bf16.device());
  const int rows = static_cast<int>(p_bf16.size(0));
  auto h_bf16 = at::empty({rows, 512}, p_bf16.options());
  if (rows == 0) {
    return h_bf16;
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* p_ptr = p_bf16.data_ptr();
  const void* b_ptr = b1.data_ptr();
  void* h_ptr = h_bf16.data_ptr();
  int total_vecs = rows * 64;  // 512 / 8 = 64 uint4 vectors per row
  void* args[] = {&p_ptr, &b_ptr, &h_ptr, &total_vecs};
  const unsigned int grid_x = static_cast<unsigned int>((total_vecs + 511) / 512);
  CU_CHECK(cuLaunchKernel(
      dk.gate_bf16_bias_to_bf16, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return h_bf16;
}

// -----------------------------------------------------------------------------
// Op 3: cast_dy_colsum_db2(dy_f32) -> (dy_bf16, db2_f32)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> cast_dy_colsum_db2_op(const at::Tensor& dy) {
  check_cuda_contig_aligned(dy, at::kFloat, "dy");
  TORCH_CHECK(dy.dim() == 2 && dy.size(1) == 256, "dy must be [E, 256]");

  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dy.device());
  const int rows = static_cast<int>(dy.size(0));
  auto dy_bf16 = at::empty({rows, 256}, dy.options().dtype(at::kBFloat16));
  auto db2 = at::zeros({256}, dy.options().dtype(at::kFloat));
  if (rows == 0) {
    return {dy_bf16, db2};
  }

  const int num_parts = std::max(1, std::min(kMaxParts, (rows + 15) / 16));
  auto partials = at::empty({num_parts, 256}, dy.options().dtype(at::kFloat));

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* dy_ptr = dy.data_ptr();
  void* bf_ptr = dy_bf16.data_ptr();
  void* part_ptr = partials.data_ptr();
  int r_arg = rows;
  void* args[] = {&dy_ptr, &bf_ptr, &part_ptr, &r_arg};
  CU_CHECK(cuLaunchKernel(
      dk.cast_dy_colsum_db2, static_cast<unsigned int>(num_parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, db2, num_parts, 256, stream);
  return {dy_bf16, db2};
}

// -----------------------------------------------------------------------------
// Op 4: gate_bwd_bf16_db1(p_bf16, b1_f32, dh_bf16) -> (dp_bf16, db1_f32)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> gate_bwd_bf16_db1_op(
    const at::Tensor& p_bf16, const at::Tensor& b1, const at::Tensor& dh_bf16) {
  check_cuda_contig_aligned(p_bf16, at::kBFloat16, "p_bf16");
  check_cuda_contig_aligned(b1, at::kFloat, "b1");
  check_cuda_contig_aligned(dh_bf16, at::kBFloat16, "dh_bf16");
  TORCH_CHECK(p_bf16.dim() == 2 && p_bf16.size(1) == 1024, "p_bf16 must be [E, 1024]");
  TORCH_CHECK(b1.dim() == 1 && b1.size(0) == 1024, "b1 must be [1024]");
  TORCH_CHECK(dh_bf16.dim() == 2 && dh_bf16.size(0) == p_bf16.size(0) && dh_bf16.size(1) == 512,
              "dh_bf16 must be [E, 512]");

  const int dev = p_bf16.get_device();
  const c10::cuda::CUDAGuard guard(p_bf16.device());
  const int rows = static_cast<int>(p_bf16.size(0));
  auto dp_bf16 = at::empty({rows, 1024}, p_bf16.options());
  auto db1 = at::zeros({1024}, b1.options());
  if (rows == 0) {
    return {dp_bf16, db1};
  }

  const int num_parts = std::max(1, std::min(kMaxParts, (rows + 15) / 16));
  auto partials = at::empty({num_parts, 1024}, b1.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* p_ptr = p_bf16.data_ptr();
  const void* b_ptr = b1.data_ptr();
  const void* dh_ptr = dh_bf16.data_ptr();
  void* dp_ptr = dp_bf16.data_ptr();
  void* part_ptr = partials.data_ptr();
  int r_arg = rows;
  void* args[] = {&p_ptr, &b_ptr, &dh_ptr, &dp_ptr, &part_ptr, &r_arg};
  CU_CHECK(cuLaunchKernel(
      dk.gate_bwd_bf16_db1, static_cast<unsigned int>(num_parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, db1, num_parts, 1024, stream);
  return {dp_bf16, db1};
}

// -----------------------------------------------------------------------------
// Op 5: rms_norm_residual_bwd_f32(dx_hat, x, gamma, rstd, dy) -> (dx, dgamma)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> rms_norm_residual_bwd_f32_op(
    const at::Tensor& dx_hat, const at::Tensor& x, const at::Tensor& gamma,
    const at::Tensor& rstd, const at::Tensor& dy) {
  check_cuda_contig_aligned(dx_hat, at::kFloat, "dx_hat");
  check_cuda_contig_aligned(x, at::kFloat, "x");
  check_cuda_contig_aligned(gamma, at::kFloat, "gamma");
  check_cuda_contig_aligned(rstd, at::kFloat, "rstd");
  check_cuda_contig_aligned(dy, at::kFloat, "dy");
  const int rows = static_cast<int>(x.size(0));
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 256, "x must be [E, 256]");
  TORCH_CHECK(dx_hat.sizes() == x.sizes(), "dx_hat shape mismatch");
  TORCH_CHECK(dy.sizes() == x.sizes(), "dy shape mismatch");
  TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == 256, "gamma must be [256]");
  TORCH_CHECK(rstd.dim() == 1 && rstd.size(0) == rows, "rstd must be [E]");

  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(x.device());
  auto dx = at::empty_like(x);
  auto dgamma = at::zeros({256}, x.options());
  if (rows == 0) {
    return {dx, dgamma};
  }

  const int num_parts = std::max(1, std::min(kMaxParts, (rows + 15) / 16));
  auto partials = at::empty({num_parts, 256}, x.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* dxh_ptr = dx_hat.data_ptr();
  const void* x_ptr = x.data_ptr();
  const void* g_ptr = gamma.data_ptr();
  const void* r_ptr = rstd.data_ptr();
  const void* dy_ptr = dy.data_ptr();
  void* dx_ptr = dx.data_ptr();
  void* part_ptr = partials.data_ptr();
  int r_arg = rows;
  void* args[] = {&dxh_ptr, &x_ptr, &g_ptr, &r_ptr, &dy_ptr, &dx_ptr, &part_ptr, &r_arg};
  CU_CHECK(cuLaunchKernel(
      dk.rms_norm_residual_bwd_f32, static_cast<unsigned int>(num_parts), 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, dgamma, num_parts, 256, stream);
  return {dx, dgamma};
}

// -----------------------------------------------------------------------------
// Op 6: reduce_partials_f32(partials) -> out
// -----------------------------------------------------------------------------
at::Tensor reduce_partials_f32_op(const at::Tensor& partials) {
  check_cuda_contig_aligned(partials, at::kFloat, "partials");
  TORCH_CHECK(partials.dim() == 2, "partials must be 2D");
  const int dev = partials.get_device();
  const c10::cuda::CUDAGuard guard(partials.device());
  const int num_parts = static_cast<int>(partials.size(0));
  const int cols = static_cast<int>(partials.size(1));
  auto out = at::empty({cols}, partials.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  launch_reduce_partials(dk, partials, out, num_parts, cols, stream);
  return out;
}

// -----------------------------------------------------------------------------
// Op 7 & 8: cuBLASLt BF16xBF16 -> BF16 or FP32 (row-major C = op(X) @ op(Y))
//   X is row-major [M_row, K] (if !transX) or [K, M_row] (if transX)
//   Y is row-major [K, N_row] (if !transY) or [N_row, K] (if transY)
//   Output C is row-major [M_row, N_row]
//   In col-major cuBLASLt: C^T[N_row, M_row] = op(Y^T) @ op(X^T)
//   -> A = Y^T (transa = transY), B = X^T (transb = transX), m = N_row, n = M_row, k = K
// -----------------------------------------------------------------------------
at::Tensor bf16_gemm_impl(const at::Tensor& X, const at::Tensor& Y,
                          bool transX, bool transY, bool out_f32) {
  check_cuda_contig_aligned(X, at::kBFloat16, "X");
  check_cuda_contig_aligned(Y, at::kBFloat16, "Y");
  TORCH_CHECK(X.dim() == 2 && Y.dim() == 2, "X and Y must be 2D");

  const int64_t M_row = transX ? X.size(1) : X.size(0);
  const int64_t K_x   = transX ? X.size(0) : X.size(1);
  const int64_t K_y   = transY ? Y.size(1) : Y.size(0);
  const int64_t N_row = transY ? Y.size(0) : Y.size(1);
  TORCH_CHECK(K_x == K_y, "Inner dimension mismatch: ", K_x, " vs ", K_y);

  const int dev = X.get_device();
  const c10::cuda::CUDAGuard guard(X.device());
  auto out = at::empty({M_row, N_row}, X.options().dtype(out_f32 ? at::kFloat : at::kBFloat16));
  if (M_row == 0 || N_row == 0 || K_x == 0) {
    out.zero_();
    return out;
  }

  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  LtWorkspace ws_buf = get_workspace(dev, stream);
  void* ws = ws_buf.ptr;
  size_t ws_size = ws_buf.size;

  // Col-major: D[N_row, M_row] = op(Y^T) @ op(X^T)
  // Row-major X[r, c] == col-major X^T[c, r].
  // If !transX: want X^T[K, M_row] -> col-major N (rows=K, cols=M_row, ld=K).
  // If  transX: X is [K, M_row], so X^T is [M_row, K]; want (X^T)^T = X[K, M_row] -> col-major T.
  // If !transY: Y is [K, N_row], so Y^T is [N_row, K]; want Y^T[N_row, K] -> col-major N.
  // If  transY: Y is [N_row, K], so Y^T is [K, N_row]; want (Y^T)^T = Y[N_row, K] -> col-major T.
  LtPlanKey key{dev, N_row, M_row, K_x, transY ? 1 : 0, transX ? 1 : 0, out_f32 ? 1 : 0, 0};
  LtPlan& plan = get_or_create_plan(key, handle, ws_size, nullptr);

  const bool ok = run_lt_plan(
      plan, handle, Y.data_ptr(), X.data_ptr(), out.data_ptr(), out.data_ptr(),
      nullptr, 1.0f, 0.0f, ws, ws_size, stream);
  TORCH_CHECK(ok, "cuBLASLt bf16_gemm failed for shape (", M_row, ", ", N_row, ", ", K_x,
              ") transX=", transX, " transY=", transY, " out_f32=", out_f32);
  return out;
}

at::Tensor bf16_gemm_bf16_op(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY) {
  return bf16_gemm_impl(X, Y, transX, transY, false);
}

at::Tensor bf16_gemm_f32_op(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY) {
  return bf16_gemm_impl(X, Y, transX, transY, true);
}

// -----------------------------------------------------------------------------
// Op 9: bf16_gemm_bias_res_f32(H_bf16[E,512], W2_bf16[256,512], X_f32[E,256], b2_f32[256]) -> Y_f32[E,256]
// Computes Y = H @ W2^T + X + b2 in a SINGLE cuBLASLt call (BF16xBF16 + FP32 C + FP32 bias -> FP32 D).
// -----------------------------------------------------------------------------
at::Tensor bf16_gemm_bias_res_f32_op(
    const at::Tensor& H, const at::Tensor& W2, const at::Tensor& X, const at::Tensor& b2) {
  check_cuda_contig_aligned(H, at::kBFloat16, "H");
  check_cuda_contig_aligned(W2, at::kBFloat16, "W2");
  check_cuda_contig_aligned(X, at::kFloat, "X");
  check_cuda_contig_aligned(b2, at::kFloat, "b2");
  const int64_t E = H.size(0);
  const int64_t K = H.size(1);
  const int64_t N = W2.size(0);
  TORCH_CHECK(W2.size(1) == K, "W2 K mismatch");
  TORCH_CHECK(X.dim() == 2 && X.size(0) == E && X.size(1) == N, "X shape mismatch");
  TORCH_CHECK(b2.dim() == 1 && b2.size(0) == N, "b2 shape mismatch");

  const int dev = H.get_device();
  const c10::cuda::CUDAGuard guard(H.device());
  auto Y = at::empty({E, N}, X.options());
  if (E == 0) {
    return Y;
  }

  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  LtWorkspace ws_buf = get_workspace(dev, stream);
  void* ws = ws_buf.ptr;
  size_t ws_size = ws_buf.size;

  // Col-major: Y^T[N, E] = (W2^T)^T @ H^T + 1.0 * X^T + b2[N]
  LtPlanKey key_fused{dev, N, E, K, 1, 0, 1, 1};
  LtPlan& plan_fused = get_or_create_plan(key_fused, handle, ws_size, b2.data_ptr());
  if (run_lt_plan(plan_fused, handle, W2.data_ptr(), H.data_ptr(), X.data_ptr(), Y.data_ptr(),
                  b2.data_ptr(), 1.0f, 1.0f, ws, ws_size, stream)) {
    g_wout_fused_calls.fetch_add(1, std::memory_order_relaxed);
    return Y;
  }

  // Fallback: beta=1.0 residual fused without bias, plus tiny in-place bias add kernel.
  g_wout_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  LtPlanKey key_fb{dev, N, E, K, 1, 0, 1, 0};
  LtPlan& plan_fb = get_or_create_plan(key_fb, handle, ws_size, nullptr);
  const bool ok = run_lt_plan(
      plan_fb, handle, W2.data_ptr(), H.data_ptr(), X.data_ptr(), Y.data_ptr(),
      nullptr, 1.0f, 1.0f, ws, ws_size, stream);
  TORCH_CHECK(ok, "cuBLASLt fallback bf16_gemm_bias_res_f32 failed");
  TORCH_CHECK(N == 256, "Fallback bias kernel expects N == 256");

  const auto& dk = get_kernels(dev);
  CUstream cu_stream = reinterpret_cast<CUstream>(stream);
  void* y_ptr = Y.data_ptr();
  const void* b_ptr = b2.data_ptr();
  int rows = static_cast<int>(E);
  void* args[] = {&y_ptr, &b_ptr, &rows};
  const unsigned int grid_x = static_cast<unsigned int>((rows * 64 + 255) / 256);
  CU_CHECK(cuLaunchKernel(
      dk.add_bias_w256_f32_inplace, grid_x, 1, 1, 256, 1, 1, 0, cu_stream, args, nullptr));
  return Y;
}

std::vector<int64_t> w_out_epilogue_stats_op() {
  return {g_wout_fused_calls.load(std::memory_order_relaxed),
          g_wout_fallback_calls.load(std::memory_order_relaxed)};
}

}  // namespace

TORCH_LIBRARY(bf16_resident, m) {
  m.def("rms_norm_f32_to_bf16(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor)",
        TORCH_FN(rms_norm_f32_to_bf16_op));
  m.def("gate_bf16_bias_fwd(Tensor p_bf16, Tensor b1) -> Tensor",
        TORCH_FN(gate_bf16_bias_fwd_op));
  m.def("cast_dy_colsum_db2(Tensor dy) -> (Tensor, Tensor)",
        TORCH_FN(cast_dy_colsum_db2_op));
  m.def("gate_bwd_bf16_db1(Tensor p_bf16, Tensor b1, Tensor dh_bf16) -> (Tensor, Tensor)",
        TORCH_FN(gate_bwd_bf16_db1_op));
  m.def("rms_norm_residual_bwd_f32(Tensor dx_hat, Tensor x, Tensor gamma, Tensor rstd, Tensor dy) -> (Tensor, Tensor)",
        TORCH_FN(rms_norm_residual_bwd_f32_op));
  m.def("reduce_partials_f32(Tensor partials) -> Tensor",
        TORCH_FN(reduce_partials_f32_op));
  m.def("bf16_gemm_bf16(Tensor X, Tensor Y, bool transX, bool transY) -> Tensor",
        TORCH_FN(bf16_gemm_bf16_op));
  m.def("bf16_gemm_f32(Tensor X, Tensor Y, bool transX, bool transY) -> Tensor",
        TORCH_FN(bf16_gemm_f32_op));
  m.def("bf16_gemm_bias_res_f32(Tensor H, Tensor W2, Tensor X, Tensor b2) -> Tensor",
        TORCH_FN(bf16_gemm_bias_res_f32_op));
  m.def("w_out_epilogue_stats() -> int[]",
        TORCH_FN(w_out_epilogue_stats_op));
}
