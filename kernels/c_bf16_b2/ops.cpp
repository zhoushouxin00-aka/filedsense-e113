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
constexpr int kMaxParts = 440;  // 4 CTAs/SM on 110-SM sm_120
constexpr size_t kMinWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB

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
  CUfunction rms_norm_fwd_f32_and_bf16 = nullptr;
  CUfunction gate_fwd_f32_and_bf16 = nullptr;
  CUfunction add_bias_residual_w256_inplace = nullptr;
  CUfunction gate_b1_f32_save_bf16 = nullptr;
  CUfunction rms_res_b1_f32_save_bf16 = nullptr;
  CUfunction rms_b2_f32_to_bf16 = nullptr;
  CUfunction gate_b2_bf16_io = nullptr;
  CUfunction cast_dy_colsum_db2 = nullptr;
  CUfunction gate_bwd_accum_bf16_db1 = nullptr;
  CUfunction col_sum_bf16_w1024 = nullptr;
  CUfunction rms_res_bwd_f32 = nullptr;
  CUfunction reduce_partials_f32 = nullptr;
  CUfunction silu_fwd_f32_and_bf16_with_x = nullptr;
  CUfunction silu_b1_f32_save_bf16_and_dy = nullptr;
  CUfunction cast_f32_to_bf16_vec4 = nullptr;
  CUfunction silu_b2_bf16_io = nullptr;
  CUfunction silu_bwd_accum_bf16_db1 = nullptr;
  CUfunction col_sum_bf16_w512 = nullptr;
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
  CU_CHECK(cuModuleGetFunction(&dk.rms_norm_fwd_f32_and_bf16, dk.mod, "rms_norm_fwd_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_fwd_f32_and_bf16, dk.mod, "gate_fwd_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.add_bias_residual_w256_inplace, dk.mod, "add_bias_residual_w256_inplace"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b1_f32_save_bf16, dk.mod, "gate_b1_f32_save_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_b1_f32_save_bf16, dk.mod, "rms_res_b1_f32_save_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_b2_f32_to_bf16, dk.mod, "rms_b2_f32_to_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_b2_bf16_io, dk.mod, "gate_b2_bf16_io"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_db2, dk.mod, "cast_dy_colsum_db2"));
  CU_CHECK(cuModuleGetFunction(&dk.gate_bwd_accum_bf16_db1, dk.mod, "gate_bwd_accum_bf16_db1"));
  CU_CHECK(cuModuleGetFunction(&dk.col_sum_bf16_w1024, dk.mod, "col_sum_bf16_w1024"));
  CU_CHECK(cuModuleGetFunction(&dk.rms_res_bwd_f32, dk.mod, "rms_res_bwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_partials_f32, dk.mod, "reduce_partials_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_fwd_f32_and_bf16_with_x, dk.mod, "silu_fwd_f32_and_bf16_with_x"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_b1_f32_save_bf16_and_dy, dk.mod, "silu_b1_f32_save_bf16_and_dy"));
  CU_CHECK(cuModuleGetFunction(&dk.cast_f32_to_bf16_vec4, dk.mod, "cast_f32_to_bf16_vec4"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_b2_bf16_io, dk.mod, "silu_b2_bf16_io"));
  CU_CHECK(cuModuleGetFunction(&dk.silu_bwd_accum_bf16_db1, dk.mod, "silu_bwd_accum_bf16_db1"));
  CU_CHECK(cuModuleGetFunction(&dk.col_sum_bf16_w512, dk.mod, "col_sum_bf16_w512"));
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
// Cached cuBLASLt BF16 Matmul Plans (FP32 compute, BF16 or FP32 output)
// -----------------------------------------------------------------------------
struct LtPlanKey {
  int dev;
  int64_t m;      // col-major D rows
  int64_t n;      // col-major D cols
  int64_t k;      // reduction dim
  int transa;     // 0=N, 1=T
  int transb;     // 0=N, 1=T
  int cd_f32;     // 0=BF16, 1=FP32

  bool operator<(const LtPlanKey& o) const {
    return std::tie(dev, m, n, k, transa, transb, cd_f32) <
           std::tie(o.dev, o.m, o.n, o.k, o.transa, o.transb, o.cd_f32);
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
  const cudaDataType_t cd_type = key.cd_f32 ? CUDA_R_32F : CUDA_R_16BF;

  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_16BF, a_rows, a_cols, static_cast<int64_t>(a_rows)));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_16BF, b_rows, b_cols, static_cast<int64_t>(b_rows)));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.cDesc, cd_type, static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n), key.m));
  CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&plan.dDesc, cd_type, static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n), key.m));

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
  TORCH_CHECK(!plan.algos.empty(), "cuBLASLt found 0 heuristic algorithms for BF16 GEMM");

  auto [ins_it, _] = g_plans.emplace(key, std::move(plan));
  return ins_it->second;
}

at::Tensor run_bf16_gemm_impl(
    const at::Tensor& A,
    const at::Tensor& B,
    bool transA,
    bool transB,
    bool out_f32,
    const at::Tensor* C_add) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda(), "BF16 GEMM inputs must be CUDA tensors");
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 && B.scalar_type() == at::kBFloat16,
              "BF16 GEMM inputs must be bfloat16");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.is_contiguous() && B.is_contiguous(),
              "BF16 GEMM inputs must be 2D contiguous");

  const int64_t M = transA ? A.size(1) : A.size(0);
  const int64_t K = transA ? A.size(0) : A.size(1);
  const int64_t K2 = transB ? B.size(1) : B.size(0);
  const int64_t N = transB ? B.size(0) : B.size(1);
  TORCH_CHECK(K == K2, "BF16 GEMM K mismatch: ", K, " vs ", K2);

  if (C_add != nullptr) {
    TORCH_CHECK(out_f32, "C_add requires out_f32=true");
    TORCH_CHECK(C_add->is_cuda() && C_add->scalar_type() == at::kFloat && C_add->is_contiguous()
                && C_add->size(0) == M && C_add->size(1) == N,
                "C_add must be contiguous FP32 [M, N]");
  }

  const int dev = A.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto stream = at::cuda::getCurrentCUDAStream(dev);
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  LtWorkspace ws_buf = get_workspace(dev, stream.stream());
  void* ws_ptr = ws_buf.ptr;
  size_t ws_size = ws_buf.size;

  auto out_opts = A.options().dtype(out_f32 ? at::kFloat : at::kBFloat16);
  at::Tensor D = at::empty({M, N}, out_opts);

  // Row-major D[M, N] = op(A) @ op(B)  <=>  Col-major D^T[N, M] = op(B)^T @ op(A)^T
  LtPlanKey key{dev, N, M, K, transB ? 1 : 0, transA ? 1 : 0, out_f32 ? 1 : 0};
  LtPlan& plan = get_or_create_plan(key, handle, ws_size);

  const float alpha = 1.0f;
  const float beta = (C_add != nullptr) ? 1.0f : 0.0f;
  const void* c_ptr = (C_add != nullptr) ? C_add->data_ptr() : D.data_ptr();

  const int chosen_idx = plan.chosen->load(std::memory_order_acquire);
  if (chosen_idx >= 0) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha,
        B.data_ptr(), plan.aDesc,
        A.data_ptr(), plan.bDesc,
        &beta, c_ptr, plan.cDesc,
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
        &beta, c_ptr, plan.cDesc,
        D.data_ptr(), plan.dDesc,
        &plan.algos[i].algo,
        ws_ptr, ws_size, stream.stream());
    if (st == CUBLAS_STATUS_SUCCESS) {
      plan.chosen->store(static_cast<int>(i), std::memory_order_release);
      return D;
    }
  }

  // Fallback for beta=1 if no algo accepts C != D: run beta=0 then add
  if (C_add != nullptr) {
    at::Tensor tmp = run_bf16_gemm_impl(A, B, transA, transB, true, nullptr);
    tmp.add_(*C_add);
    return tmp;
  }
  TORCH_CHECK(false, "All cuBLASLt heuristic algorithms failed for BF16 GEMM");
}

// -----------------------------------------------------------------------------
// Helper: reduce partials [parts, width] -> [width]
// -----------------------------------------------------------------------------
at::Tensor reduce_partials_impl(const DeviceKernels& dk, const at::Tensor& partials, CUstream stream) {
  const int parts = static_cast<int>(partials.size(0));
  const int width = static_cast<int>(partials.size(1));
  const int vec_cols = width / 4;
  at::Tensor out = at::empty({width}, partials.options());
  void* p_in = partials.data_ptr();
  void* p_out = out.data_ptr();
  int p_arg = parts;
  int vc_arg = vec_cols;
  void* args[] = {&p_in, &p_out, &p_arg, &vc_arg};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 31) / 32);
  CU_CHECK(cuLaunchKernel(dk.reduce_partials_f32, gx, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  return out;
}

// -----------------------------------------------------------------------------
// Torch ops
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_norm_fwd_f32_and_bf16_op(
    const at::Tensor& x, const at::Tensor& gamma, double eps) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 256 && x.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.numel() == 256 && gamma.is_contiguous());
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows > 0 && rows <= INT32_MAX);

  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor x_hat_f32 = at::empty({rows, 256}, x.options());
  at::Tensor x_hat_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  at::Tensor rstd = at::empty({rows}, x.options());

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pf = x_hat_f32.data_ptr();
  void* pb = x_hat_bf16.data_ptr();
  void* pr = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pg, &pf, &pb, &pr, &eps_f, &rows_i};
  const unsigned int gx = static_cast<unsigned int>((rows + 7) / 8);
  CU_CHECK(cuLaunchKernel(dk.rms_norm_fwd_f32_and_bf16, gx, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  return {x_hat_f32, x_hat_bf16, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gate_fwd_f32_and_bf16_op(const at::Tensor& p_f32) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.dim() == 2 && p_f32.size(1) == 1024 && p_f32.is_contiguous());
  const int64_t rows = p_f32.size(0);
  TORCH_CHECK(rows > 0 && rows * 128 <= INT32_MAX);

  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor h_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor h_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor p_bf16 = at::empty({rows, 1024}, p_f32.options().dtype(at::kBFloat16));

  void* pp = p_f32.data_ptr();
  void* phf = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  void* ppb = p_bf16.data_ptr();
  int total_vec4 = static_cast<int>(rows * 128);
  void* args[] = {&pp, &phf, &phb, &ppb, &total_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.gate_fwd_f32_and_bf16, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {h_f32, h_bf16, p_bf16};
}

at::Tensor add_bias_residual_w256_inplace_op(at::Tensor y, const at::Tensor& bias, const at::Tensor& skip) {
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kFloat && y.dim() == 2 && y.size(1) == 256 && y.is_contiguous());
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat && bias.numel() == 256 && bias.is_contiguous());
  TORCH_CHECK(skip.is_cuda() && skip.scalar_type() == at::kFloat && skip.sizes() == y.sizes() && skip.is_contiguous());
  const int64_t rows = y.size(0);
  TORCH_CHECK(rows > 0 && rows * 64 <= INT32_MAX);

  const int dev = y.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  void* py = y.data_ptr();
  void* pb = bias.data_ptr();
  void* ps = skip.data_ptr();
  int total_vec4 = static_cast<int>(rows * 64);
  void* args[] = {&py, &pb, &ps, &total_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.add_bias_residual_w256_inplace, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gate_b1_f32_save_bf16_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.dim() == 2 && p_f32.size(1) == 1024 && p_f32.is_contiguous());
  TORCH_CHECK(dh_f32.is_cuda() && dh_f32.scalar_type() == at::kFloat && dh_f32.dim() == 2 && dh_f32.size(0) == p_f32.size(0) && dh_f32.size(1) == 512 && dh_f32.is_contiguous());
  const int64_t rows = p_f32.size(0);
  TORCH_CHECK(rows > 0 && rows * 128 <= INT32_MAX);

  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dp_f32 = at::empty({rows, 1024}, p_f32.options());
  at::Tensor dp_bf16 = at::empty({rows, 1024}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor dh_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));

  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pdpf = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pdhb = dh_bf16.data_ptr();
  int total_vec4 = static_cast<int>(rows * 128);
  void* args[] = {&pp, &pdh, &pdpf, &pdpb, &pdhb, &total_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.gate_b1_f32_save_bf16, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dp_f32, dp_bf16, dh_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_res_b1_f32_save_bf16_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& dx_hat_f32, const at::Tensor& dy_f32) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 256 && x.is_contiguous());
  const int64_t rows = x.size(0);
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.numel() == 256 && gamma.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.scalar_type() == at::kFloat && rstd.numel() == rows && rstd.is_contiguous());
  TORCH_CHECK(dx_hat_f32.is_cuda() && dx_hat_f32.scalar_type() == at::kFloat && dx_hat_f32.sizes() == x.sizes() && dx_hat_f32.is_contiguous());
  TORCH_CHECK(dy_f32.is_cuda() && dy_f32.scalar_type() == at::kFloat && dy_f32.sizes() == x.sizes() && dy_f32.is_contiguous());

  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dx_f32 = at::empty({rows, 256}, x.options());
  at::Tensor cross_f32 = at::empty({rows}, x.options());
  at::Tensor dx_hat_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  at::Tensor dy_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdh = dx_hat_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdx = dx_f32.data_ptr();
  void* pcr = cross_f32.data_ptr();
  void* pdhb = dx_hat_bf16.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pg, &pr, &pdh, &pdy, &pdx, &pcr, &pdhb, &pdyb, &rows_i};
  const unsigned int gx = static_cast<unsigned int>((rows + 7) / 8);
  CU_CHECK(cuLaunchKernel(dk.rms_res_b1_f32_save_bf16, gx, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
  return {dx_f32, cross_f32, dx_hat_bf16, dy_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_b2_f32_to_bf16_op(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& cross, const at::Tensor& dx_hat_bf16, const at::Tensor& u_x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 256 && x.is_contiguous());
  const int64_t rows = x.size(0);
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.numel() == 256 && gamma.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.scalar_type() == at::kFloat && rstd.numel() == rows && rstd.is_contiguous());
  TORCH_CHECK(cross.is_cuda() && cross.scalar_type() == at::kFloat && cross.numel() == rows && cross.is_contiguous());
  TORCH_CHECK(dx_hat_bf16.is_cuda() && dx_hat_bf16.scalar_type() == at::kBFloat16 && dx_hat_bf16.sizes() == x.sizes() && dx_hat_bf16.is_contiguous());
  TORCH_CHECK(u_x.is_cuda() && u_x.scalar_type() == at::kFloat && u_x.sizes() == x.sizes() && u_x.is_contiguous());

  const int dev = x.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 7) / 8)));
  at::Tensor u_xhat_bf16 = at::empty({rows, 256}, x.options().dtype(at::kBFloat16));
  at::Tensor d_x_rms2 = at::empty({rows, 256}, x.options());
  at::Tensor dg_partials = at::empty({parts, 256}, x.options());

  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pcr = cross.data_ptr();
  void* pdhb = dx_hat_bf16.data_ptr();
  void* pux = u_x.data_ptr();
  void* puxh = u_xhat_bf16.data_ptr();
  void* pdxr = d_x_rms2.data_ptr();
  void* pdgp = dg_partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&px, &pg, &pr, &pcr, &pdhb, &pux, &puxh, &pdxr, &pdgp, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.rms_b2_f32_to_bf16, static_cast<unsigned int>(parts), 1, 1, 32, 8, 1, 0, stream, args, nullptr));

  at::Tensor dgamma_rms2 = reduce_partials_impl(dk, dg_partials, stream);
  return {u_xhat_bf16, d_x_rms2, dgamma_rms2};
}

std::tuple<at::Tensor, at::Tensor> gate_b2_bf16_io_op(
    const at::Tensor& p_bf16, const at::Tensor& dh_bf16, const at::Tensor& u_p_bf16) {
  TORCH_CHECK(p_bf16.is_cuda() && p_bf16.scalar_type() == at::kBFloat16 && p_bf16.dim() == 2 && p_bf16.size(1) == 1024 && p_bf16.is_contiguous());
  const int64_t rows = p_bf16.size(0);
  TORCH_CHECK(dh_bf16.is_cuda() && dh_bf16.scalar_type() == at::kBFloat16 && dh_bf16.size(0) == rows && dh_bf16.size(1) == 512 && dh_bf16.is_contiguous());
  TORCH_CHECK(u_p_bf16.is_cuda() && u_p_bf16.scalar_type() == at::kBFloat16 && u_p_bf16.sizes() == p_bf16.sizes() && u_p_bf16.is_contiguous());

  const int dev = p_bf16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_h_bf16 = at::empty({rows, 512}, p_bf16.options());
  at::Tensor d_p_b1_bf16 = at::empty({rows, 1024}, p_bf16.options());

  void* pp = p_bf16.data_ptr();
  void* pdh = dh_bf16.data_ptr();
  void* pup = u_p_bf16.data_ptr();
  void* puh = u_h_bf16.data_ptr();
  void* pdp = d_p_b1_bf16.data_ptr();
  int total_vec8 = static_cast<int>(rows * 64);
  void* args[] = {&pp, &pdh, &pup, &puh, &pdp, &total_vec8};
  const unsigned int gx = static_cast<unsigned int>((total_vec8 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.gate_b2_bf16_io, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {u_h_bf16, d_p_b1_bf16};
}

std::tuple<at::Tensor, at::Tensor> cast_dy_colsum_db2_op(const at::Tensor& dy_f32) {
  TORCH_CHECK(dy_f32.is_cuda() && dy_f32.scalar_type() == at::kFloat && dy_f32.dim() == 2 && dy_f32.size(1) == 256 && dy_f32.is_contiguous());
  const int64_t rows = dy_f32.size(0);

  const int dev = dy_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 3) / 4)));
  at::Tensor dy_bf16 = at::empty({rows, 256}, dy_f32.options().dtype(at::kBFloat16));
  at::Tensor db2_partials = at::empty({parts, 256}, dy_f32.options());

  void* pdy = dy_f32.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  void* ppart = db2_partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pdy, &pdyb, &ppart, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_db2, static_cast<unsigned int>(parts), 1, 1, 64, 4, 1, 0, stream, args, nullptr));

  at::Tensor db2 = reduce_partials_impl(dk, db2_partials, stream);
  return {dy_bf16, db2};
}

std::tuple<at::Tensor, at::Tensor> gate_bwd_accum_bf16_db1_op(
    const at::Tensor& p_bf16,
    const at::Tensor& dh_bf16,
    const c10::optional<at::Tensor>& prior_dp_bf16) {
  TORCH_CHECK(p_bf16.is_cuda() && p_bf16.scalar_type() == at::kBFloat16 && p_bf16.dim() == 2 && p_bf16.size(1) == 1024 && p_bf16.is_contiguous());
  const int64_t rows = p_bf16.size(0);
  TORCH_CHECK(dh_bf16.is_cuda() && dh_bf16.scalar_type() == at::kBFloat16 && dh_bf16.size(0) == rows && dh_bf16.size(1) == 512 && dh_bf16.is_contiguous());
  const bool has_prior = prior_dp_bf16.has_value() && prior_dp_bf16->defined();
  if (has_prior) {
    TORCH_CHECK(prior_dp_bf16->is_cuda() && prior_dp_bf16->scalar_type() == at::kBFloat16
                && prior_dp_bf16->sizes() == p_bf16.sizes() && prior_dp_bf16->is_contiguous());
  }

  const int dev = p_bf16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 1) / 2)));
  at::Tensor dp_total_bf16 = at::empty({rows, 1024}, p_bf16.options());
  at::Tensor db1_partials = at::empty({parts, 1024}, p_bf16.options().dtype(at::kFloat));

  void* pp = p_bf16.data_ptr();
  void* pdh = dh_bf16.data_ptr();
  void* ppri = has_prior ? prior_dp_bf16->data_ptr() : pp;
  void* pdp = dp_total_bf16.data_ptr();
  void* ppart = db1_partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hp_i = has_prior ? 1 : 0;
  void* args[] = {&pp, &pdh, &ppri, &pdp, &ppart, &rows_i, &hp_i};
  CU_CHECK(cuLaunchKernel(dk.gate_bwd_accum_bf16_db1, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));

  at::Tensor db1 = reduce_partials_impl(dk, db1_partials, stream);
  return {dp_total_bf16, db1};
}

at::Tensor col_sum_bf16_w1024_op(const at::Tensor& in_bf16) {
  TORCH_CHECK(in_bf16.is_cuda() && in_bf16.scalar_type() == at::kBFloat16 && in_bf16.dim() == 2 && in_bf16.size(1) == 1024 && in_bf16.is_contiguous());
  const int64_t rows = in_bf16.size(0);

  const int dev = in_bf16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 1) / 2)));
  at::Tensor partials = at::empty({parts, 1024}, in_bf16.options().dtype(at::kFloat));

  void* pin = in_bf16.data_ptr();
  void* ppart = partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pin, &ppart, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.col_sum_bf16_w1024, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
  return reduce_partials_impl(dk, partials, stream);
}

std::tuple<at::Tensor, at::Tensor> rms_res_bwd_f32_op(
    const at::Tensor& dx_hat,
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const c10::optional<at::Tensor>& dy_skip) {
  TORCH_CHECK(dx_hat.is_cuda() && dx_hat.scalar_type() == at::kFloat && dx_hat.dim() == 2 && dx_hat.size(1) == 256 && dx_hat.is_contiguous());
  const int64_t rows = dx_hat.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.sizes() == dx_hat.sizes() && x.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == at::kFloat && gamma.numel() == 256 && gamma.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.scalar_type() == at::kFloat && rstd.numel() == rows && rstd.is_contiguous());
  const bool has_dy = dy_skip.has_value() && dy_skip->defined();
  if (has_dy) {
    TORCH_CHECK(dy_skip->is_cuda() && dy_skip->scalar_type() == at::kFloat && dy_skip->sizes() == dx_hat.sizes() && dy_skip->is_contiguous());
  }

  const int dev = dx_hat.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 7) / 8)));
  at::Tensor dx_out = at::empty({rows, 256}, dx_hat.options());
  at::Tensor dg_partials = at::empty({parts, 256}, dx_hat.options());

  void* pdh = dx_hat.data_ptr();
  void* px = x.data_ptr();
  void* pg = gamma.data_ptr();
  void* pr = rstd.data_ptr();
  void* pdy = has_dy ? dy_skip->data_ptr() : px;
  void* pdx = dx_out.data_ptr();
  void* pdgp = dg_partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hdy_i = has_dy ? 1 : 0;
  void* args[] = {&pdh, &px, &pg, &pr, &pdy, &pdx, &pdgp, &rows_i, &hdy_i};
  CU_CHECK(cuLaunchKernel(dk.rms_res_bwd_f32, static_cast<unsigned int>(parts), 1, 1, 32, 8, 1, 0, stream, args, nullptr));

  at::Tensor dgamma = reduce_partials_impl(dk, dg_partials, stream);
  return {dx_out, dgamma};
}

at::Tensor bf16_gemm_bf16_op(const at::Tensor& A, const at::Tensor& B, bool transA, bool transB) {
  return run_bf16_gemm_impl(A, B, transA, transB, false, nullptr);
}

at::Tensor bf16_gemm_f32_op(const at::Tensor& A, const at::Tensor& B, bool transA, bool transB) {
  return run_bf16_gemm_impl(A, B, transA, transB, true, nullptr);
}

at::Tensor bf16_gemm_add_f32_op(
    const at::Tensor& A, const at::Tensor& B, const at::Tensor& C_add, bool transA, bool transB) {
  return run_bf16_gemm_impl(A, B, transA, transB, true, &C_add);
}


// -----------------------------------------------------------------------------
// Reverse-Edge R (MLP 512 -> SiLU -> 512 -> 256) ops
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> silu_fwd_f32_and_bf16_with_x_op(
    const at::Tensor& p_f32, const at::Tensor& x_f32) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.dim() == 2
              && p_f32.size(1) == 512 && p_f32.is_contiguous());
  TORCH_CHECK(x_f32.is_cuda() && x_f32.scalar_type() == at::kFloat && x_f32.sizes() == p_f32.sizes()
              && x_f32.is_contiguous());
  const int64_t rows = p_f32.size(0);
  TORCH_CHECK(rows > 0 && rows * 128 <= INT32_MAX);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor h_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor h_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor p_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor x_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));

  void* pp = p_f32.data_ptr();
  void* px = x_f32.data_ptr();
  void* phf = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  void* ppb = p_bf16.data_ptr();
  void* pxb = x_bf16.data_ptr();
  int total_vec4 = static_cast<int>(rows * 128);
  void* args[] = {&pp, &px, &phf, &phb, &ppb, &pxb, &total_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.silu_fwd_f32_and_bf16_with_x, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {h_f32, h_bf16, p_bf16, x_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> silu_b1_f32_save_bf16_and_dy_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& dy_f32) {
  TORCH_CHECK(p_f32.is_cuda() && p_f32.scalar_type() == at::kFloat && p_f32.dim() == 2
              && p_f32.size(1) == 512 && p_f32.is_contiguous());
  TORCH_CHECK(dh_f32.is_cuda() && dh_f32.scalar_type() == at::kFloat && dh_f32.sizes() == p_f32.sizes()
              && dh_f32.is_contiguous());
  const int64_t rows = p_f32.size(0);
  TORCH_CHECK(dy_f32.is_cuda() && dy_f32.scalar_type() == at::kFloat && dy_f32.dim() == 2
              && dy_f32.size(0) == rows && dy_f32.size(1) == 256 && dy_f32.is_contiguous());
  TORCH_CHECK(rows > 0 && rows * 128 <= INT32_MAX);
  const int dev = p_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor dp_f32 = at::empty({rows, 512}, p_f32.options());
  at::Tensor dp_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor dh_bf16 = at::empty({rows, 512}, p_f32.options().dtype(at::kBFloat16));
  at::Tensor dy_bf16 = at::empty({rows, 256}, p_f32.options().dtype(at::kBFloat16));

  void* pp = p_f32.data_ptr();
  void* pdh = dh_f32.data_ptr();
  void* pdy = dy_f32.data_ptr();
  void* pdpf = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pdhb = dh_bf16.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  int total_vec4 = static_cast<int>(rows * 128);
  int dy_vec4 = static_cast<int>(rows * 64);
  void* args[] = {&pp, &pdh, &pdy, &pdpf, &pdpb, &pdhb, &pdyb, &total_vec4, &dy_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.silu_b1_f32_save_bf16_and_dy, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dp_f32, dp_bf16, dh_bf16, dy_bf16};
}

at::Tensor cast_f32_to_bf16_vec4_op(const at::Tensor& in_f32) {
  TORCH_CHECK(in_f32.is_cuda() && in_f32.scalar_type() == at::kFloat && in_f32.is_contiguous());
  const int64_t numel = in_f32.numel();
  TORCH_CHECK(numel > 0 && (numel % 4 == 0) && (numel / 4) <= INT32_MAX);
  const int dev = in_f32.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out_bf16 = at::empty(in_f32.sizes(), in_f32.options().dtype(at::kBFloat16));
  void* pin = in_f32.data_ptr();
  void* pout = out_bf16.data_ptr();
  int total_vec4 = static_cast<int>(numel / 4);
  void* args[] = {&pin, &pout, &total_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.cast_f32_to_bf16_vec4, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out_bf16;
}

std::tuple<at::Tensor, at::Tensor> silu_b2_bf16_io_op(
    const at::Tensor& p_bf16, const at::Tensor& dh_bf16, const at::Tensor& u_p_bf16) {
  TORCH_CHECK(p_bf16.is_cuda() && p_bf16.scalar_type() == at::kBFloat16 && p_bf16.dim() == 2
              && p_bf16.size(1) == 512 && p_bf16.is_contiguous());
  TORCH_CHECK(dh_bf16.is_cuda() && dh_bf16.scalar_type() == at::kBFloat16
              && dh_bf16.sizes() == p_bf16.sizes() && dh_bf16.is_contiguous());
  TORCH_CHECK(u_p_bf16.is_cuda() && u_p_bf16.scalar_type() == at::kBFloat16
              && u_p_bf16.sizes() == p_bf16.sizes() && u_p_bf16.is_contiguous());
  const int64_t rows = p_bf16.size(0);
  TORCH_CHECK(rows > 0 && rows * 128 <= INT32_MAX);
  const int dev = p_bf16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor u_h_bf16 = at::empty({rows, 512}, p_bf16.options());
  at::Tensor d_p_b1_bf16 = at::empty({rows, 512}, p_bf16.options());
  void* pp = p_bf16.data_ptr();
  void* pdh = dh_bf16.data_ptr();
  void* pup = u_p_bf16.data_ptr();
  void* puh = u_h_bf16.data_ptr();
  void* pdp = d_p_b1_bf16.data_ptr();
  int total_vec4 = static_cast<int>(rows * 128);
  void* args[] = {&pp, &pdh, &pup, &puh, &pdp, &total_vec4};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(dk.silu_b2_bf16_io, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {u_h_bf16, d_p_b1_bf16};
}

std::tuple<at::Tensor, at::Tensor> silu_bwd_accum_bf16_db1_op(
    const at::Tensor& p_bf16,
    const at::Tensor& dh_bf16,
    const c10::optional<at::Tensor>& prior_dp_bf16) {
  TORCH_CHECK(p_bf16.is_cuda() && p_bf16.scalar_type() == at::kBFloat16 && p_bf16.dim() == 2
              && p_bf16.size(1) == 512 && p_bf16.is_contiguous());
  TORCH_CHECK(dh_bf16.is_cuda() && dh_bf16.scalar_type() == at::kBFloat16
              && dh_bf16.sizes() == p_bf16.sizes() && dh_bf16.is_contiguous());
  const int64_t rows = p_bf16.size(0);
  const bool has_prior = prior_dp_bf16.has_value() && prior_dp_bf16->defined();
  if (has_prior) {
    TORCH_CHECK(prior_dp_bf16->is_cuda() && prior_dp_bf16->scalar_type() == at::kBFloat16
                && prior_dp_bf16->sizes() == p_bf16.sizes() && prior_dp_bf16->is_contiguous());
  }
  const int dev = p_bf16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 1) / 2)));
  at::Tensor dp_total_bf16 = at::empty({rows, 512}, p_bf16.options());
  at::Tensor db1_partials = at::empty({parts, 512}, p_bf16.options().dtype(at::kFloat));

  void* pp = p_bf16.data_ptr();
  void* pdh = dh_bf16.data_ptr();
  void* ppr = has_prior ? prior_dp_bf16->data_ptr() : pp;
  void* pdpt = dp_total_bf16.data_ptr();
  void* pdbp = db1_partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  int hp_i = has_prior ? 1 : 0;
  void* args[] = {&pp, &pdh, &ppr, &pdpt, &pdbp, &rows_i, &hp_i};
  CU_CHECK(cuLaunchKernel(dk.silu_bwd_accum_bf16_db1, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));

  at::Tensor db1 = reduce_partials_impl(dk, db1_partials, stream);
  return {dp_total_bf16, db1};
}

at::Tensor col_sum_bf16_w512_op(const at::Tensor& in_bf16) {
  TORCH_CHECK(in_bf16.is_cuda() && in_bf16.scalar_type() == at::kBFloat16 && in_bf16.dim() == 2
              && in_bf16.size(1) == 512 && in_bf16.is_contiguous());
  const int64_t rows = in_bf16.size(0);
  const int dev = in_bf16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const int parts = std::max(1, std::min(kMaxParts, static_cast<int>((rows + 1) / 2)));
  at::Tensor partials = at::empty({parts, 512}, in_bf16.options().dtype(at::kFloat));
  void* pin = in_bf16.data_ptr();
  void* pp = partials.data_ptr();
  int rows_i = static_cast<int>(rows);
  void* args[] = {&pin, &pp, &rows_i};
  CU_CHECK(cuLaunchKernel(dk.col_sum_bf16_w512, static_cast<unsigned int>(parts), 1, 1, 128, 2, 1, 0, stream, args, nullptr));
  return reduce_partials_impl(dk, partials, stream);
}

TORCH_LIBRARY(c_bf16_b2, m) {
  m.def("rms_norm_fwd_f32_and_bf16(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("gate_fwd_f32_and_bf16(Tensor p_f32) -> (Tensor, Tensor, Tensor)");
  m.def("add_bias_residual_w256_inplace(Tensor(a!) y, Tensor bias, Tensor skip) -> Tensor(a!)");
  m.def("gate_b1_f32_save_bf16(Tensor p_f32, Tensor dh_f32) -> (Tensor, Tensor, Tensor)");
  m.def("rms_res_b1_f32_save_bf16(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_b2_f32_to_bf16(Tensor x, Tensor gamma, Tensor rstd, Tensor cross, Tensor dx_hat_bf16, Tensor u_x) -> (Tensor, Tensor, Tensor)");
  m.def("gate_b2_bf16_io(Tensor p_bf16, Tensor dh_bf16, Tensor u_p_bf16) -> (Tensor, Tensor)");
  m.def("cast_dy_colsum_db2(Tensor dy_f32) -> (Tensor, Tensor)");
  m.def("gate_bwd_accum_bf16_db1(Tensor p_bf16, Tensor dh_bf16, Tensor? prior_dp_bf16) -> (Tensor, Tensor)");
  m.def("col_sum_bf16_w1024(Tensor in_bf16) -> Tensor");
  m.def("rms_res_bwd_f32(Tensor dx_hat, Tensor x, Tensor gamma, Tensor rstd, Tensor? dy_skip) -> (Tensor, Tensor)");
  m.def("bf16_gemm_bf16(Tensor A, Tensor B, bool transA, bool transB) -> Tensor");
  m.def("bf16_gemm_f32(Tensor A, Tensor B, bool transA, bool transB) -> Tensor");
  m.def("bf16_gemm_add_f32(Tensor A, Tensor B, Tensor C_add, bool transA, bool transB) -> Tensor");
  m.def("silu_fwd_f32_and_bf16_with_x(Tensor p_f32, Tensor x_f32) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("silu_b1_f32_save_bf16_and_dy(Tensor p_f32, Tensor dh_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("cast_f32_to_bf16_vec4(Tensor in_f32) -> Tensor");
  m.def("silu_b2_bf16_io(Tensor p_bf16, Tensor dh_bf16, Tensor u_p_bf16) -> (Tensor, Tensor)");
  m.def("silu_bwd_accum_bf16_db1(Tensor p_bf16, Tensor dh_bf16, Tensor? prior_dp_bf16) -> (Tensor, Tensor)");
  m.def("col_sum_bf16_w512(Tensor in_bf16) -> Tensor");
}

TORCH_LIBRARY_IMPL(c_bf16_b2, CUDA, m) {
  m.impl("rms_norm_fwd_f32_and_bf16", rms_norm_fwd_f32_and_bf16_op);
  m.impl("gate_fwd_f32_and_bf16", gate_fwd_f32_and_bf16_op);
  m.impl("add_bias_residual_w256_inplace", add_bias_residual_w256_inplace_op);
  m.impl("gate_b1_f32_save_bf16", gate_b1_f32_save_bf16_op);
  m.impl("rms_res_b1_f32_save_bf16", rms_res_b1_f32_save_bf16_op);
  m.impl("rms_b2_f32_to_bf16", rms_b2_f32_to_bf16_op);
  m.impl("gate_b2_bf16_io", gate_b2_bf16_io_op);
  m.impl("cast_dy_colsum_db2", cast_dy_colsum_db2_op);
  m.impl("gate_bwd_accum_bf16_db1", gate_bwd_accum_bf16_db1_op);
  m.impl("col_sum_bf16_w1024", col_sum_bf16_w1024_op);
  m.impl("rms_res_bwd_f32", rms_res_bwd_f32_op);
  m.impl("bf16_gemm_bf16", bf16_gemm_bf16_op);
  m.impl("bf16_gemm_f32", bf16_gemm_f32_op);
  m.impl("bf16_gemm_add_f32", bf16_gemm_add_f32_op);
  m.impl("silu_fwd_f32_and_bf16_with_x", silu_fwd_f32_and_bf16_with_x_op);
  m.impl("silu_b1_f32_save_bf16_and_dy", silu_b1_f32_save_bf16_and_dy_op);
  m.impl("cast_f32_to_bf16_vec4", cast_f32_to_bf16_vec4_op);
  m.impl("silu_b2_bf16_io", silu_b2_bf16_io_op);
  m.impl("silu_bwd_accum_bf16_db1", silu_bwd_accum_bf16_db1_op);
  m.impl("col_sum_bf16_w512", col_sum_bf16_w512_op);
}

}  // namespace
