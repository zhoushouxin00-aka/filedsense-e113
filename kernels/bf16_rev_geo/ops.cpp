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
#include <optional>
#include <tuple>
#include <vector>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts = 440;  // 4 CTAs/SM on 110-SM sm_120
constexpr size_t kMinWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB for split-K wgrad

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
// Embedded CUBIN Driver-API loader
// -----------------------------------------------------------------------------
struct DeviceKernels {
  bool loaded = false;
  CUmodule mod = nullptr;
  CUfunction cast_f32_to_bf16_vec4 = nullptr;
  CUfunction add_bias_w256_f32_inplace = nullptr;
  CUfunction add_bias_residual_w256_f32 = nullptr;
  CUfunction cast_dy_colsum_w256 = nullptr;
  CUfunction reduce_partials_f32 = nullptr;
  CUfunction paired_rev_fwd_f32_to_bf16 = nullptr;
  CUfunction silu_bias_fwd_bf16_w512 = nullptr;
  CUfunction silu_bwd_bf16_db0_w512 = nullptr;
  CUfunction paired_rev_bwd_bf16_to_f32 = nullptr;
  CUfunction geo_add_silu_bias_fwd_bf16 = nullptr;
  CUfunction geo_silu_bwd_scatter_db0_bf16 = nullptr;
  CUfunction geo_silu_bwd_scatter_f32_db0 = nullptr;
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
  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  CU_CHECK(cuModuleGetFunction(&dk.cast_f32_to_bf16_vec4, dk.mod, "cast_f32_to_bf16_vec4"));
  CU_CHECK(cuModuleGetFunction(&dk.add_bias_w256_f32_inplace, dk.mod, "add_bias_w256_f32_inplace"));
  CU_CHECK(cuModuleGetFunction(&dk.add_bias_residual_w256_f32, dk.mod, "add_bias_residual_w256_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_w256, dk.mod, "cast_dy_colsum_w256"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_partials_f32, dk.mod, "reduce_partials_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.paired_rev_fwd_f32_to_bf16, dk.mod, "paired_rev_fwd_f32_to_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_bias_fwd_bf16_w512, dk.mod, "silu_bias_fwd_bf16_w512"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_bwd_bf16_db0_w512, dk.mod, "silu_bwd_bf16_db0_w512"));
  CU_CHECK(cuModuleGetFunction(&dk.paired_rev_bwd_bf16_to_f32, dk.mod, "paired_rev_bwd_bf16_to_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_add_silu_bias_fwd_bf16, dk.mod, "geo_add_silu_bias_fwd_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_bwd_scatter_db0_bf16, dk.mod, "geo_silu_bwd_scatter_db0_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_bwd_scatter_f32_db0, dk.mod, "geo_silu_bwd_scatter_f32_db0"));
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
// Cached cuBLASLt Matmul Plans (with explicit ld_a, ld_b for strided slices!)
// -----------------------------------------------------------------------------
struct LtPlanKey {
  int dev;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t ld_a;
  int64_t ld_b;
  int transa;
  int transb;
  int cd_f32;
  int has_bias;

  bool operator<(const LtPlanKey& o) const {
    return std::tie(dev, m, n, k, ld_a, ld_b, transa, transb, cd_f32, has_bias) <
           std::tie(o.dev, o.m, o.n, o.k, o.ld_a, o.ld_b, o.transa, o.transb, o.cd_f32, o.has_bias);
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
std::atomic<int64_t> g_bias_fused_calls{0};
std::atomic<int64_t> g_bias_fallback_calls{0};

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

  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_16BF, a_rows, a_cols, key.ld_a));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_16BF, b_rows, b_cols, key.ld_b));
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

inline void check_cuda_rowmajor_bf16_aligned(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == 2, name, " must be 2D");
  TORCH_CHECK(t.stride(1) == 1, name, " must have stride(1) == 1");
  TORCH_CHECK(t.stride(0) >= t.size(1), name, " must have stride(0) >= size(1)");
  TORCH_CHECK(t.stride(0) % 8 == 0, name, " stride(0) must be multiple of 8 (16-byte aligned)");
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
// Shared Ops
// -----------------------------------------------------------------------------
at::Tensor cast_f32_to_bf16_op(const at::Tensor& x) {
  check_cuda_contig_aligned(x, at::kFloat, "x");
  TORCH_CHECK(x.numel() % 4 == 0, "x numel must be multiple of 4");
  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options().dtype(at::kBFloat16));
  if (x.numel() == 0) return out;
  const int total_vec4 = static_cast<int>(x.numel() / 4);
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* s_ptr = x.data_ptr();
  void* d_ptr = out.data_ptr();
  int n_arg = total_vec4;
  void* args[] = {&s_ptr, &d_ptr, &n_arg};
  const unsigned int grid_x = static_cast<unsigned int>(std::min<int>((total_vec4 + 255) / 256, 8192));
  CU_CHECK(cuLaunchKernel(
      dk.cast_f32_to_bf16_vec4, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out;
}

std::tuple<at::Tensor, at::Tensor> cast_dy_colsum_w256_op(const at::Tensor& dy) {
  check_cuda_contig_aligned(dy, at::kFloat, "dy");
  TORCH_CHECK(dy.dim() == 2 && dy.size(1) == 256, "dy must be [E, 256]");
  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dy.device());
  const int rows = static_cast<int>(dy.size(0));
  auto dy_bf16 = at::empty({rows, 256}, dy.options().dtype(at::kBFloat16));
  auto db = at::empty({256}, dy.options().dtype(at::kFloat));
  if (rows == 0) {
    db.zero_();
    return {dy_bf16, db};
  }
  const int num_parts = std::max(1, std::min((rows + 3) / 4, kMaxParts));
  auto partials = at::empty({num_parts, 256}, dy.options().dtype(at::kFloat));
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* dy_ptr = dy.data_ptr();
  void* dy_b_ptr = dy_bf16.data_ptr();
  void* p_ptr = partials.data_ptr();
  int r_arg = rows;
  void* args[] = {&dy_ptr, &dy_b_ptr, &p_ptr, &r_arg};
  CU_CHECK(cuLaunchKernel(
      dk.cast_dy_colsum_w256, static_cast<unsigned int>(num_parts), 1, 1,
      64, 4, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, db, num_parts, 256, stream);
  return {dy_bf16, db};
}

at::Tensor add_bias_w256_f32_inplace_op(at::Tensor y, const at::Tensor& bias) {
  check_cuda_contig_aligned(y, at::kFloat, "y");
  check_cuda_contig_aligned(bias, at::kFloat, "bias");
  TORCH_CHECK(y.dim() == 2 && y.size(1) == 256, "y must be [E, 256]");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == 256, "bias must be [256]");
  const int dev = y.get_device();
  const c10::cuda::CUDAGuard guard(y.device());
  const int rows = static_cast<int>(y.size(0));
  if (rows == 0) return y;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* y_ptr = y.data_ptr();
  const void* b_ptr = bias.data_ptr();
  int r_arg = rows;
  void* args[] = {&y_ptr, &b_ptr, &r_arg};
  const unsigned int grid_x = static_cast<unsigned int>((rows * 64 + 255) / 256);
  CU_CHECK(cuLaunchKernel(
      dk.add_bias_w256_f32_inplace, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return y;
}

at::Tensor add_bias_residual_w256_f32_op(
    const at::Tensor& update, const at::Tensor& residual, const at::Tensor& bias) {
  check_cuda_contig_aligned(update, at::kFloat, "update");
  check_cuda_contig_aligned(residual, at::kFloat, "residual");
  check_cuda_contig_aligned(bias, at::kFloat, "bias");
  TORCH_CHECK(update.dim() == 2 && update.size(1) == 256, "update must be [E, 256]");
  TORCH_CHECK(residual.sizes() == update.sizes(), "residual shape mismatch");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == 256, "bias must be [256]");
  const int dev = update.get_device();
  const c10::cuda::CUDAGuard guard(update.device());
  const int rows = static_cast<int>(update.size(0));
  auto out = at::empty_like(update);
  if (rows == 0) return out;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* u_ptr = update.data_ptr();
  const void* r_ptr = residual.data_ptr();
  const void* b_ptr = bias.data_ptr();
  void* o_ptr = out.data_ptr();
  int r_arg = rows;
  void* args[] = {&u_ptr, &r_ptr, &b_ptr, &o_ptr, &r_arg};
  const unsigned int grid_x = static_cast<unsigned int>((rows * 64 + 255) / 256);
  CU_CHECK(cuLaunchKernel(
      dk.add_bias_residual_w256_f32, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out;
}

at::Tensor reduce_partials_f32_op(const at::Tensor& partials) {
  check_cuda_contig_aligned(partials, at::kFloat, "partials");
  TORCH_CHECK(partials.dim() == 2, "partials must be 2D [P, C]");
  const int dev = partials.get_device();
  const c10::cuda::CUDAGuard guard(partials.device());
  const int num_parts = static_cast<int>(partials.size(0));
  const int cols = static_cast<int>(partials.size(1));
  auto out = at::empty({cols}, partials.options());
  if (num_parts == 0 || cols == 0) {
    out.zero_();
    return out;
  }
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  launch_reduce_partials(dk, partials, out, num_parts, cols, stream);
  return out;
}

// -----------------------------------------------------------------------------
// Reverse-Edge R Ops
// -----------------------------------------------------------------------------
std::tuple<std::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor>
paired_rev_fwd_f32_to_bf16_op(
    const at::Tensor& edges,
    const std::optional<at::Tensor>& baseline,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid,
    double eps_d) {
  check_cuda_contig_aligned(edges, at::kFloat, "edges");
  check_cuda_contig_aligned(weight, at::kFloat, "weight");
  check_cuda_contig_aligned(bias, at::kFloat, "bias");
  TORCH_CHECK(edges.dim() == 2 && edges.size(1) == 256, "edges must be [E, 256]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 512, "weight must be [512]");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == 512, "bias must be [512]");
  const int64_t rows = edges.size(0);
  TORCH_CHECK(cutoff.is_cuda() && cutoff.scalar_type() == at::kFloat && cutoff.is_contiguous() && cutoff.size(0) == rows, "invalid cutoff");
  TORCH_CHECK(reverse.is_cuda() && reverse.scalar_type() == at::kLong && reverse.is_contiguous() && reverse.size(0) == rows, "invalid reverse");
  TORCH_CHECK(valid.is_cuda() && valid.scalar_type() == at::kBool && valid.is_contiguous() && valid.size(0) == rows, "invalid valid");

  const bool has_res = baseline.has_value() && baseline->defined();
  if (has_res) {
    check_cuda_contig_aligned(*baseline, at::kFloat, "baseline");
    TORCH_CHECK(baseline->sizes() == edges.sizes(), "baseline shape mismatch");
  }

  const int dev = edges.get_device();
  const c10::cuda::CUDAGuard guard(edges.device());
  auto normed_bf16 = at::empty({rows, 512}, edges.options().dtype(at::kBFloat16));
  auto mean = at::empty({rows}, edges.options().dtype(at::kFloat));
  auto inv = at::empty({rows}, edges.options().dtype(at::kFloat));
  std::optional<at::Tensor> residual;
  if (has_res) {
    residual = at::empty_like(edges);
  }
  if (rows == 0) {
    return {residual, normed_bf16, mean, inv};
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* e_ptr = edges.data_ptr();
  const void* b_base_ptr = has_res ? baseline->data_ptr() : nullptr;
  const void* w_ptr = weight.data_ptr();
  const void* b_ptr = bias.data_ptr();
  const void* c_ptr = cutoff.data_ptr();
  const void* rev_ptr = reverse.data_ptr();
  const void* val_ptr = valid.data_ptr();
  void* res_ptr = has_res ? residual->data_ptr() : nullptr;
  void* norm_ptr = normed_bf16.data_ptr();
  void* m_ptr = mean.data_ptr();
  void* i_ptr = inv.data_ptr();
  float eps = static_cast<float>(eps_d);
  int r_arg = static_cast<int>(rows);
  void* args[] = {&e_ptr, &b_base_ptr, &w_ptr, &b_ptr, &c_ptr, &rev_ptr, &val_ptr,
                  &res_ptr, &norm_ptr, &m_ptr, &i_ptr, &eps, &r_arg};
  CU_CHECK(cuLaunchKernel(
      dk.paired_rev_fwd_f32_to_bf16, static_cast<unsigned int>(rows), 1, 1,
      128, 1, 1, 0, stream, args, nullptr));
  return {residual, normed_bf16, mean, inv};
}

at::Tensor silu_bias_fwd_bf16_w512_op(const at::Tensor& p_bf16, const at::Tensor& b0) {
  check_cuda_contig_aligned(p_bf16, at::kBFloat16, "p_bf16");
  check_cuda_contig_aligned(b0, at::kFloat, "b0");
  TORCH_CHECK(p_bf16.dim() == 2 && p_bf16.size(1) == 512, "p_bf16 must be [E, 512]");
  TORCH_CHECK(b0.dim() == 1 && b0.size(0) == 512, "b0 must be [512]");
  const int dev = p_bf16.get_device();
  const c10::cuda::CUDAGuard guard(p_bf16.device());
  const int rows = static_cast<int>(p_bf16.size(0));
  auto h_bf16 = at::empty_like(p_bf16);
  if (rows == 0) return h_bf16;
  const int total_vecs = rows * 64;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* p_ptr = p_bf16.data_ptr();
  const void* b_ptr = b0.data_ptr();
  void* h_ptr = h_bf16.data_ptr();
  int tv_arg = total_vecs;
  void* args[] = {&p_ptr, &b_ptr, &h_ptr, &tv_arg};
  const unsigned int grid_x = static_cast<unsigned int>(std::min<int>((total_vecs + 255) / 256, 8192));
  CU_CHECK(cuLaunchKernel(
      dk.silu_bias_fwd_bf16_w512, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return h_bf16;
}

std::tuple<at::Tensor, at::Tensor> silu_bwd_bf16_db0_w512_op(
    const at::Tensor& dh_bf16, const at::Tensor& p_bf16, const at::Tensor& b0) {
  check_cuda_contig_aligned(dh_bf16, at::kBFloat16, "dh_bf16");
  check_cuda_contig_aligned(p_bf16, at::kBFloat16, "p_bf16");
  check_cuda_contig_aligned(b0, at::kFloat, "b0");
  TORCH_CHECK(dh_bf16.dim() == 2 && dh_bf16.size(1) == 512, "dh_bf16 must be [E, 512]");
  TORCH_CHECK(p_bf16.sizes() == dh_bf16.sizes(), "p_bf16 shape mismatch");
  TORCH_CHECK(b0.dim() == 1 && b0.size(0) == 512, "b0 must be [512]");
  const int dev = dh_bf16.get_device();
  const c10::cuda::CUDAGuard guard(dh_bf16.device());
  const int rows = static_cast<int>(dh_bf16.size(0));
  auto dp_bf16 = at::empty_like(dh_bf16);
  auto db0 = at::empty({512}, b0.options());
  if (rows == 0) {
    db0.zero_();
    return {dp_bf16, db0};
  }
  const int num_parts = std::max(1, std::min((rows + 3) / 4, kMaxParts));
  auto partials = at::empty({num_parts, 512}, b0.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* dh_ptr = dh_bf16.data_ptr();
  const void* p_ptr = p_bf16.data_ptr();
  const void* b_ptr = b0.data_ptr();
  void* dp_ptr = dp_bf16.data_ptr();
  void* pt_ptr = partials.data_ptr();
  int r_arg = rows;
  void* args[] = {&dh_ptr, &p_ptr, &b_ptr, &dp_ptr, &pt_ptr, &r_arg};
  CU_CHECK(cuLaunchKernel(
      dk.silu_bwd_bf16_db0_w512, 2, static_cast<unsigned int>(num_parts), 1,
      32, 4, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, db0, num_parts, 512, stream);
  return {dp_bf16, db0};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> paired_rev_bwd_bf16_to_f32_op(
    const at::Tensor& edges,
    const at::Tensor& upstream_bf16,
    const at::Tensor& weight,
    const at::Tensor& mean,
    const at::Tensor& inverse,
    const at::Tensor& residual_grad,
    const at::Tensor& cutoff,
    const at::Tensor& reverse,
    const at::Tensor& valid) {
  check_cuda_contig_aligned(edges, at::kFloat, "edges");
  check_cuda_contig_aligned(upstream_bf16, at::kBFloat16, "upstream_bf16");
  check_cuda_contig_aligned(weight, at::kFloat, "weight");
  check_cuda_contig_aligned(residual_grad, at::kFloat, "residual_grad");
  const int64_t rows = edges.size(0);
  TORCH_CHECK(edges.dim() == 2 && edges.size(1) == 256, "edges must be [E, 256]");
  TORCH_CHECK(upstream_bf16.dim() == 2 && upstream_bf16.size(0) == rows && upstream_bf16.size(1) == 512, "upstream_bf16 shape");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 512, "weight shape");
  TORCH_CHECK(residual_grad.sizes() == edges.sizes(), "residual_grad shape");
  TORCH_CHECK(mean.is_cuda() && mean.scalar_type() == at::kFloat && mean.is_contiguous() && mean.numel() == rows, "mean");
  TORCH_CHECK(inverse.is_cuda() && inverse.scalar_type() == at::kFloat && inverse.is_contiguous() && inverse.numel() == rows, "inverse");
  TORCH_CHECK(cutoff.is_cuda() && cutoff.scalar_type() == at::kFloat && cutoff.is_contiguous() && cutoff.size(0) == rows, "cutoff");
  TORCH_CHECK(reverse.is_cuda() && reverse.scalar_type() == at::kLong && reverse.is_contiguous() && reverse.size(0) == rows, "reverse");
  TORCH_CHECK(valid.is_cuda() && valid.scalar_type() == at::kBool && valid.is_contiguous() && valid.size(0) == rows, "valid");

  const int dev = edges.get_device();
  const c10::cuda::CUDAGuard guard(edges.device());
  auto d_edges = at::empty_like(edges);
  auto d_weight = at::empty({512}, weight.options());
  auto d_bias = at::empty({512}, weight.options());
  if (rows == 0) {
    d_weight.zero_();
    d_bias.zero_();
    return {d_edges, d_weight, d_bias};
  }
  const int num_ctas = static_cast<int>(std::min<int64_t>(rows, 560));
  auto partials_dg = at::empty({num_ctas, 512}, weight.options());
  auto partials_db = at::empty({num_ctas, 512}, weight.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* e_ptr = edges.data_ptr();
  const void* u_ptr = upstream_bf16.data_ptr();
  const void* w_ptr = weight.data_ptr();
  const void* m_ptr = mean.data_ptr();
  const void* i_ptr = inverse.data_ptr();
  const void* rg_ptr = residual_grad.data_ptr();
  const void* c_ptr = cutoff.data_ptr();
  const void* rev_ptr = reverse.data_ptr();
  const void* val_ptr = valid.data_ptr();
  int r_arg = static_cast<int>(rows);
  void* de_ptr = d_edges.data_ptr();
  void* pdg_ptr = partials_dg.data_ptr();
  void* pdb_ptr = partials_db.data_ptr();
  void* args[] = {&e_ptr, &u_ptr, &w_ptr, &m_ptr, &i_ptr, &rg_ptr,
                  &c_ptr, &rev_ptr, &val_ptr, &r_arg, &de_ptr, &pdg_ptr, &pdb_ptr};
  CU_CHECK(cuLaunchKernel(
      dk.paired_rev_bwd_bf16_to_f32, static_cast<unsigned int>(num_ctas), 1, 1,
      128, 1, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials_dg, d_weight, num_ctas, 512, stream);
  launch_reduce_partials(dk, partials_db, d_bias, num_ctas, 512, stream);
  return {d_edges, d_weight, d_bias};
}

// -----------------------------------------------------------------------------
// Geometry G Ops
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> geo_add_silu_bias_fwd_bf16_op(
    const at::Tensor& p_init_all_bf16, int64_t block_idx,
    const at::Tensor& p_msg_bf16, const at::Tensor& b0_f32) {
  TORCH_CHECK(0 <= block_idx && block_idx < 15, "invalid block_idx");
  check_cuda_contig_aligned(p_init_all_bf16, at::kBFloat16, "p_init_all_bf16");
  check_cuda_contig_aligned(p_msg_bf16, at::kBFloat16, "p_msg_bf16");
  check_cuda_contig_aligned(b0_f32, at::kFloat, "b0_f32");
  const int64_t rows = p_msg_bf16.size(0);
  TORCH_CHECK(p_init_all_bf16.dim() == 2 && p_init_all_bf16.size(0) == rows && p_init_all_bf16.size(1) == 3840, "p_init_all_bf16 shape");
  TORCH_CHECK(p_msg_bf16.dim() == 2 && p_msg_bf16.size(1) == 256, "p_msg_bf16 shape");
  TORCH_CHECK(b0_f32.dim() == 1 && b0_f32.size(0) == 256, "b0_f32 shape");

  const int dev = p_msg_bf16.get_device();
  const c10::cuda::CUDAGuard guard(p_msg_bf16.device());
  auto hidden = at::empty_like(p_msg_bf16);
  auto preact = at::empty_like(p_msg_bf16);
  if (rows == 0) return {hidden, preact};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* pi_ptr = p_init_all_bf16.data_ptr();
  int bi_arg = static_cast<int>(block_idx);
  const void* pm_ptr = p_msg_bf16.data_ptr();
  const void* b_ptr = b0_f32.data_ptr();
  void* h_ptr = hidden.data_ptr();
  void* pr_ptr = preact.data_ptr();
  int r_arg = static_cast<int>(rows);
  void* args[] = {&pi_ptr, &bi_arg, &pm_ptr, &b_ptr, &h_ptr, &pr_ptr, &r_arg};
  const int total_vecs = static_cast<int>(rows * 32);
  const unsigned int grid_x = static_cast<unsigned int>(std::min<int>((total_vecs + 255) / 256, 8192));
  CU_CHECK(cuLaunchKernel(
      dk.geo_add_silu_bias_fwd_bf16, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {hidden, preact};
}

std::tuple<std::optional<at::Tensor>, at::Tensor> geo_silu_bwd_scatter_db0_bf16_op(
    const at::Tensor& dh_bf16, const at::Tensor& preact_bf16,
    at::Tensor dp_init_all_bf16, int64_t block_idx, bool write_dp_msg) {
  TORCH_CHECK(0 <= block_idx && block_idx < 15, "invalid block_idx");
  check_cuda_contig_aligned(dh_bf16, at::kBFloat16, "dh_bf16");
  check_cuda_contig_aligned(preact_bf16, at::kBFloat16, "preact_bf16");
  check_cuda_contig_aligned(dp_init_all_bf16, at::kBFloat16, "dp_init_all_bf16");
  const int64_t rows = preact_bf16.size(0);
  TORCH_CHECK(dh_bf16.sizes() == preact_bf16.sizes() && preact_bf16.dim() == 2 && preact_bf16.size(1) == 256, "dh/preact shape");
  TORCH_CHECK(dp_init_all_bf16.dim() == 2 && dp_init_all_bf16.size(0) == rows && dp_init_all_bf16.size(1) == 3840, "dp_init_all_bf16 shape");

  const int dev = preact_bf16.get_device();
  const c10::cuda::CUDAGuard guard(preact_bf16.device());
  std::optional<at::Tensor> dp_msg;
  if (write_dp_msg) {
    dp_msg = at::empty_like(preact_bf16);
  }
  auto db0 = at::empty({256}, preact_bf16.options().dtype(at::kFloat));
  if (rows == 0) {
    db0.zero_();
    return {dp_msg, db0};
  }
  const int num_parts = std::max(1, std::min(static_cast<int>((rows + 3) / 4), kMaxParts));
  auto partials = at::empty({num_parts, 256}, db0.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* dh_ptr = dh_bf16.data_ptr();
  const void* pr_ptr = preact_bf16.data_ptr();
  int bi_arg = static_cast<int>(block_idx);
  int r_arg = static_cast<int>(rows);
  void* dpm_ptr = write_dp_msg ? dp_msg->data_ptr() : nullptr;
  void* dpi_ptr = dp_init_all_bf16.data_ptr();
  void* pt_ptr = partials.data_ptr();
  void* args[] = {&dh_ptr, &pr_ptr, &bi_arg, &r_arg, &dpm_ptr, &dpi_ptr, &pt_ptr};
  CU_CHECK(cuLaunchKernel(
      dk.geo_silu_bwd_scatter_db0_bf16, 1, static_cast<unsigned int>(num_parts), 1,
      32, 4, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, db0, num_parts, 256, stream);
  return {dp_msg, db0};
}

at::Tensor geo_silu_bwd_scatter_f32_db0_op(
    const at::Tensor& dh_bf16, const at::Tensor& preact_bf16,
    at::Tensor dp_init_all_f32, int64_t block_idx) {
  TORCH_CHECK(0 <= block_idx && block_idx < 15, "invalid block_idx");
  check_cuda_contig_aligned(dh_bf16, at::kBFloat16, "dh_bf16");
  check_cuda_contig_aligned(preact_bf16, at::kBFloat16, "preact_bf16");
  check_cuda_contig_aligned(dp_init_all_f32, at::kFloat, "dp_init_all_f32");
  const int64_t rows = preact_bf16.size(0);
  TORCH_CHECK(dh_bf16.sizes() == preact_bf16.sizes() && preact_bf16.dim() == 2 && preact_bf16.size(1) == 256, "dh/preact shape");
  TORCH_CHECK(dp_init_all_f32.dim() == 2 && dp_init_all_f32.size(0) == rows && dp_init_all_f32.size(1) == 3840, "dp_init_all_f32 shape");

  const int dev = preact_bf16.get_device();
  const c10::cuda::CUDAGuard guard(preact_bf16.device());
  auto db0 = at::empty({256}, dp_init_all_f32.options());
  if (rows == 0) {
    db0.zero_();
    return db0;
  }
  const int num_parts = std::max(1, std::min(static_cast<int>((rows + 3) / 4), kMaxParts));
  auto partials = at::empty({num_parts, 256}, db0.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* dh_ptr = dh_bf16.data_ptr();
  const void* pr_ptr = preact_bf16.data_ptr();
  int bi_arg = static_cast<int>(block_idx);
  int r_arg = static_cast<int>(rows);
  void* dpi_ptr = dp_init_all_f32.data_ptr();
  void* pt_ptr = partials.data_ptr();
  void* args[] = {&dh_ptr, &pr_ptr, &bi_arg, &r_arg, &dpi_ptr, &pt_ptr};
  CU_CHECK(cuLaunchKernel(
      dk.geo_silu_bwd_scatter_f32_db0, 1, static_cast<unsigned int>(num_parts), 1,
      32, 4, 1, 0, stream, args, nullptr));
  launch_reduce_partials(dk, partials, db0, num_parts, 256, stream);
  return db0;
}

// -----------------------------------------------------------------------------
// Cached cuBLASLt BF16 GEMMs (supports strided row-major inputs with stride(1)==1)
// -----------------------------------------------------------------------------
at::Tensor bf16_gemm_impl(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY, bool out_f32) {
  check_cuda_rowmajor_bf16_aligned(X, "X");
  check_cuda_rowmajor_bf16_aligned(Y, "Y");
  const int64_t M_row = transX ? X.size(1) : X.size(0);
  const int64_t K_x = transX ? X.size(0) : X.size(1);
  const int64_t K_y = transY ? Y.size(1) : Y.size(0);
  const int64_t N_row = transY ? Y.size(0) : Y.size(1);
  TORCH_CHECK(K_x == K_y, "K mismatch: ", K_x, " vs ", K_y);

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

  // Col-major: D^T[N_row, M_row] = op(Y^T) @ op(X^T)
  // A_cm = Y^T (ld_a = Y.stride(0)), B_cm = X^T (ld_b = X.stride(0))
  LtPlanKey key{dev, N_row, M_row, K_x, Y.stride(0), X.stride(0),
                transY ? 1 : 0, transX ? 1 : 0, out_f32 ? 1 : 0, 0};
  LtPlan& plan = get_or_create_plan(key, handle, ws_size, nullptr);
  const bool ok = run_lt_plan(
      plan, handle, Y.data_ptr(), X.data_ptr(), out.data_ptr(), out.data_ptr(),
      nullptr, 1.0f, 0.0f, ws, ws_size, stream);
  TORCH_CHECK(ok, "cuBLASLt bf16_gemm failed for shape (", M_row, ", ", N_row, ", ", K_x,
              ") ldX=", X.stride(0), " ldY=", Y.stride(0),
              " transX=", transX, " transY=", transY, " out_f32=", out_f32);
  return out;
}

at::Tensor bf16_gemm_bf16_op(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY) {
  return bf16_gemm_impl(X, Y, transX, transY, false);
}

at::Tensor bf16_gemm_f32_op(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY) {
  return bf16_gemm_impl(X, Y, transX, transY, true);
}

at::Tensor bf16_gemm_bias_f32_op(const at::Tensor& X, const at::Tensor& W, const at::Tensor& bias) {
  check_cuda_rowmajor_bf16_aligned(X, "X");
  check_cuda_rowmajor_bf16_aligned(W, "W");
  check_cuda_contig_aligned(bias, at::kFloat, "bias");
  const int64_t M_row = X.size(0);
  const int64_t K = X.size(1);
  const int64_t N_row = W.size(0);
  TORCH_CHECK(W.size(1) == K, "W K mismatch");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N_row, "bias shape mismatch");

  const int dev = X.get_device();
  const c10::cuda::CUDAGuard guard(X.device());
  auto Y = at::empty({M_row, N_row}, bias.options());
  if (M_row == 0) return Y;

  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  LtWorkspace ws_buf = get_workspace(dev, stream);
  void* ws = ws_buf.ptr;
  size_t ws_size = ws_buf.size;

  // Col-major: Y^T[N_row, M_row] = (W^T)^T @ X^T + bias[N_row]
  LtPlanKey key_fused{dev, N_row, M_row, K, W.stride(0), X.stride(0), 1, 0, 1, 1};
  LtPlan& plan_fused = get_or_create_plan(key_fused, handle, ws_size, bias.data_ptr());
  if (run_lt_plan(plan_fused, handle, W.data_ptr(), X.data_ptr(), Y.data_ptr(), Y.data_ptr(),
                  bias.data_ptr(), 1.0f, 0.0f, ws, ws_size, stream)) {
    g_bias_fused_calls.fetch_add(1, std::memory_order_relaxed);
    return Y;
  }

  g_bias_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  LtPlanKey key_fb{dev, N_row, M_row, K, W.stride(0), X.stride(0), 1, 0, 1, 0};
  LtPlan& plan_fb = get_or_create_plan(key_fb, handle, ws_size, nullptr);
  const bool ok = run_lt_plan(
      plan_fb, handle, W.data_ptr(), X.data_ptr(), Y.data_ptr(), Y.data_ptr(),
      nullptr, 1.0f, 0.0f, ws, ws_size, stream);
  TORCH_CHECK(ok, "cuBLASLt fallback bf16_gemm_bias_f32 failed");
  TORCH_CHECK(N_row == 256, "Fallback bias add expects N == 256");
  return add_bias_w256_f32_inplace_op(Y, bias);
}

std::vector<int64_t> bias_epilogue_stats_op() {
  return {g_bias_fused_calls.load(std::memory_order_relaxed),
          g_bias_fallback_calls.load(std::memory_order_relaxed)};
}

}  // namespace

TORCH_LIBRARY(bf16_rev_geo, m) {
  m.def("cast_f32_to_bf16(Tensor x) -> Tensor", TORCH_FN(cast_f32_to_bf16_op));
  m.def("cast_dy_colsum_w256(Tensor dy) -> (Tensor, Tensor)", TORCH_FN(cast_dy_colsum_w256_op));
  m.def("add_bias_w256_f32_inplace(Tensor y, Tensor bias) -> Tensor", TORCH_FN(add_bias_w256_f32_inplace_op));
  m.def("add_bias_residual_w256_f32(Tensor update, Tensor residual, Tensor bias) -> Tensor", TORCH_FN(add_bias_residual_w256_f32_op));
  m.def("reduce_partials_f32(Tensor partials) -> Tensor", TORCH_FN(reduce_partials_f32_op));
  m.def("paired_rev_fwd_f32_to_bf16(Tensor edges, Tensor? baseline, Tensor weight, Tensor bias, Tensor cutoff, Tensor reverse, Tensor valid, float eps) -> (Tensor?, Tensor, Tensor, Tensor)",
        TORCH_FN(paired_rev_fwd_f32_to_bf16_op));
  m.def("silu_bias_fwd_bf16_w512(Tensor p_bf16, Tensor b0) -> Tensor", TORCH_FN(silu_bias_fwd_bf16_w512_op));
  m.def("silu_bwd_bf16_db0_w512(Tensor dh_bf16, Tensor p_bf16, Tensor b0) -> (Tensor, Tensor)", TORCH_FN(silu_bwd_bf16_db0_w512_op));
  m.def("paired_rev_bwd_bf16_to_f32(Tensor edges, Tensor upstream_bf16, Tensor weight, Tensor mean, Tensor inverse, Tensor residual_grad, Tensor cutoff, Tensor reverse, Tensor valid) -> (Tensor, Tensor, Tensor)",
        TORCH_FN(paired_rev_bwd_bf16_to_f32_op));
  m.def("geo_add_silu_bias_fwd_bf16(Tensor p_init_all_bf16, int block_idx, Tensor p_msg_bf16, Tensor b0_f32) -> (Tensor, Tensor)",
        TORCH_FN(geo_add_silu_bias_fwd_bf16_op));
  m.def("geo_silu_bwd_scatter_db0_bf16(Tensor dh_bf16, Tensor preact_bf16, Tensor dp_init_all_bf16, int block_idx, bool write_dp_msg) -> (Tensor?, Tensor)",
        TORCH_FN(geo_silu_bwd_scatter_db0_bf16_op));
  m.def("geo_silu_bwd_scatter_f32_db0(Tensor dh_bf16, Tensor preact_bf16, Tensor dp_init_all_f32, int block_idx) -> Tensor",
        TORCH_FN(geo_silu_bwd_scatter_f32_db0_op));
  m.def("bf16_gemm_bf16(Tensor X, Tensor Y, bool transX, bool transY) -> Tensor", TORCH_FN(bf16_gemm_bf16_op));
  m.def("bf16_gemm_f32(Tensor X, Tensor Y, bool transX, bool transY) -> Tensor", TORCH_FN(bf16_gemm_f32_op));
  m.def("bf16_gemm_bias_f32(Tensor X, Tensor W, Tensor bias) -> Tensor", TORCH_FN(bf16_gemm_bias_f32_op));
  m.def("bias_epilogue_stats() -> int[]", TORCH_FN(bias_epilogue_stats_op));
}
