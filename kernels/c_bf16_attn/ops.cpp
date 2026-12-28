// C++17 ATen extension for C-phase BF16-B2 LocalAttention (sm_120).
// Loads embedded sm_120 CUBIN via CUDA Driver API + runs cached cuBLASLt BF16 GEMMs (FP32 accum).

#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch/version.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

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

#define CUBLASLT_CHECK(expr)                                                        \
  do {                                                                              \
    cublasStatus_t _st = (expr);                                                    \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                             \
      TORCH_CHECK(false, "cuBLASLt error in ", #expr, ": status=", int(_st));       \
    }                                                                               \
  } while (0)

constexpr unsigned int kB2W128SmemBytes = 49152; // sizeof(B2Smem<128>)

struct DeviceKernels {
  CUmodule mod = nullptr;
  CUfunction b2_tc_w32 = nullptr;
  CUfunction b2_tc_w64 = nullptr;
  CUfunction b2_tc_w128 = nullptr;
  CUfunction b2_stream_s1 = nullptr;
  CUfunction b2_stream_s2 = nullptr;
  CUfunction b1_b2_tc_w32 = nullptr;
  CUfunction b1_b2_tc_w64 = nullptr;
  CUfunction b1_b2_tc_w128 = nullptr;
  CUfunction b1_b2_stream_p1 = nullptr;
  CUfunction b1_b2_stream_p2 = nullptr;
  CUfunction sum_heads8 = nullptr;
  CUfunction reduce_f4 = nullptr;
  CUfunction rms_join_fwd = nullptr;
  CUfunction rms_split_b1_save = nullptr;
  CUfunction rms_split_b1_dg = nullptr;
  CUfunction rms_split_b2_bf16 = nullptr;
  CUfunction join_f32_bf16 = nullptr;
  CUfunction join_bf16_f32_colsum = nullptr;
  CUfunction bf16_add_f32 = nullptr;
  CUfunction cast_f32_bf16 = nullptr;
  CUfunction col_sum_bf16_w768 = nullptr;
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

  dk.b2_tc_w32 = load_fn("c_attn_b2_tc_w32_kernel");
  dk.b2_tc_w64 = load_fn("c_attn_b2_tc_w64_kernel");
  dk.b2_tc_w128 = load_fn("c_attn_b2_tc_w128_kernel");
  CU_CHECK(cuFuncSetAttribute(
      dk.b2_tc_w128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
      static_cast<int>(kB2W128SmemBytes)));
  dk.b2_stream_s1 = load_fn("c_attn_b2_stream_stage1_bf16_kernel");
  dk.b2_stream_s2 = load_fn("c_attn_b2_stream_stage2_bf16_kernel");
  dk.b1_b2_tc_w32 = load_fn("c_attn_b1_b2_tc_w32_kernel");
  dk.b1_b2_tc_w64 = load_fn("c_attn_b1_b2_tc_w64_kernel");
  dk.b1_b2_tc_w128 = load_fn("c_attn_b1_b2_tc_w128_kernel");
  dk.b1_b2_stream_p1 = load_fn("c_attn_b1_b2_stream_pass1_bf16_kernel");
  dk.b1_b2_stream_p2 = load_fn("c_attn_b1_b2_stream_pass2_bf16_kernel");
  dk.sum_heads8 = load_fn("sum_heads8_kernel");
  dk.reduce_f4 = load_fn("reduce_float4_partials_kernel");
  dk.rms_join_fwd = load_fn("c_rms_join_fwd_f32_and_bf16_kernel");
  dk.rms_split_b1_save = load_fn("c_rms_split_b1_f32_save_bf16_kernel");
  dk.rms_split_b1_dg = load_fn("c_rms_split_b1_with_dgamma_kernel");
  dk.rms_split_b2_bf16 = load_fn("c_rms_split_b2_bf16_io_kernel");
  dk.join_f32_bf16 = load_fn("c_join_rows_w256_f32_and_bf16_kernel");
  dk.join_bf16_f32_colsum = load_fn("c_join_bf16_f32_colsum_w256_kernel");
  dk.bf16_add_f32 = load_fn("c_bf16_add_f32_to_f32_kernel");
  dk.cast_f32_bf16 = load_fn("c_cast_f32_to_bf16_vec4_kernel");
  dk.col_sum_bf16_w768 = load_fn("c_col_sum_bf16_w768_partials_kernel");

  auto [ins, _] = g_dev_kernels.emplace(dev, dk);
  return ins->second;
}

// -----------------------------------------------------------------------------
// Cached cuBLASLt BF16 Matmul Plans (FP32 compute, BF16 or FP32 output)
// -----------------------------------------------------------------------------
struct LtWorkspace {
  void* ptr = nullptr;
  size_t size = 0;
  at::Tensor owner;
};

std::mutex g_ws_mutex;
std::map<std::pair<int, cudaStream_t>, at::Tensor> g_fallback_ws;

LtWorkspace get_lt_workspace(int dev, cudaStream_t stream) {
  TORCH_CHECK(dev >= 0, "Invalid CUDA device index: ", dev);
  constexpr size_t kMinWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
#if defined(TORCH_VERSION_MAJOR) && (TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
  void* ptr = at::cuda::getCUDABlasLtWorkspace();
  size_t sz = at::cuda::getCUDABlasLtWorkspaceSize();
  if (ptr != nullptr && sz >= kMinWorkspaceBytes) {
    return {ptr, sz, {}};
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
  int64_t m;
  int64_t n;
  int64_t k;
  int transa;
  int transb;
  int cd_f32;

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
  const c10::cuda::CUDAGuard guard(dev);
  auto out_opts = A.options().dtype(out_f32 ? at::kFloat : at::kBFloat16);
  auto D = at::empty({M, N}, out_opts);
  if (M == 0 || N == 0) return D;
  if (K == 0) {
    if (C_add != nullptr) D.copy_(*C_add);
    else D.zero_();
    return D;
  }

  // Row-major D[M, N] = op(A)[M, K] @ op(B)[K, N]  <=>  Col-major D^T[N, M] = op(B)^T[N, K] @ op(A)^T[K, M]
  const int lt_transa = transB ? 1 : 0;
  const int lt_transb = transA ? 1 : 0;
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  LtWorkspace ws_buf = get_lt_workspace(dev, stream);
  void* ws_ptr = ws_buf.ptr;
  size_t ws_size = ws_buf.size;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  LtPlanKey key{dev, N, M, K, lt_transa, lt_transb, out_f32 ? 1 : 0};
  LtPlan& plan = get_or_create_plan(key, handle, ws_size);

  const float alpha = 1.0f;
  const float beta = (C_add != nullptr) ? 1.0f : 0.0f;
  const void* C_ptr = (C_add != nullptr) ? C_add->data_ptr() : D.data_ptr();

  const int chosen_idx = plan.chosen->load(std::memory_order_acquire);
  if (chosen_idx >= 0) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha,
        B.data_ptr(), plan.aDesc,
        A.data_ptr(), plan.bDesc,
        &beta, C_ptr, plan.cDesc,
        D.data_ptr(), plan.dDesc,
        &plan.algos[chosen_idx].algo, ws_ptr, ws_size, stream);
    if (st == CUBLAS_STATUS_SUCCESS) return D;
    plan.chosen->store(-1, std::memory_order_release);
  }

  for (int i = 0; i < static_cast<int>(plan.algos.size()); ++i) {
    if (plan.algos[i].workspaceSize > ws_size) continue;
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha,
        B.data_ptr(), plan.aDesc,
        A.data_ptr(), plan.bDesc,
        &beta, C_ptr, plan.cDesc,
        D.data_ptr(), plan.dDesc,
        &plan.algos[i].algo, ws_ptr, ws_size, stream);
    if (st == CUBLAS_STATUS_SUCCESS) {
      plan.chosen->store(i, std::memory_order_release);
      return D;
    }
  }
  CUBLASLT_CHECK(cublasLtMatmul(
      handle, plan.opDesc, &alpha,
      B.data_ptr(), plan.aDesc,
      A.data_ptr(), plan.bDesc,
      &beta, C_ptr, plan.cDesc,
      D.data_ptr(), plan.dDesc,
      nullptr, ws_ptr, ws_size, stream));
  return D;
}

at::Tensor bf16_gemm_bf16(const at::Tensor& A, const at::Tensor& B, bool transA, bool transB) {
  return run_bf16_gemm_impl(A, B, transA, transB, false, nullptr);
}

at::Tensor bf16_gemm_f32(const at::Tensor& A, const at::Tensor& B, bool transA, bool transB) {
  return run_bf16_gemm_impl(A, B, transA, transB, true, nullptr);
}

at::Tensor bf16_gemm_add_f32(
    const at::Tensor& A, const at::Tensor& B, const at::Tensor& C_add, bool transA, bool transB) {
  return run_bf16_gemm_impl(A, B, transA, transB, true, &C_add);
}

// -----------------------------------------------------------------------------
// Attention Core B2 Tensor-Core Dispatcher
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor> c_attn_b2_tc(
    const at::Tensor& qkv_bf16,
    const at::Tensor& grad_out_bf16,
    const at::Tensor& P,
    const at::Tensor& dP,
    const at::Tensor& dL,
    const at::Tensor& u_qkv_bf16,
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
    int64_t quad_total) {
  TORCH_CHECK(qkv_bf16.is_cuda() && qkv_bf16.is_contiguous() && qkv_bf16.scalar_type() == at::kBFloat16,
              "qkv_bf16 must be contiguous CUDA BF16");
  TORCH_CHECK(grad_out_bf16.is_cuda() && grad_out_bf16.is_contiguous() && grad_out_bf16.scalar_type() == at::kBFloat16,
              "grad_out_bf16 must be contiguous CUDA BF16");
  TORCH_CHECK(u_qkv_bf16.is_cuda() && u_qkv_bf16.is_contiguous() && u_qkv_bf16.scalar_type() == at::kBFloat16,
              "u_qkv_bf16 must be contiguous CUDA BF16");
  TORCH_CHECK(P.is_cuda() && P.is_contiguous() && P.scalar_type() == at::kFloat, "P must be contiguous CUDA FP32");
  TORCH_CHECK(dP.is_cuda() && dP.is_contiguous() && dP.scalar_type() == at::kFloat, "dP must be contiguous CUDA FP32");
  TORCH_CHECK(dL.is_cuda() && dL.is_contiguous() && dL.scalar_type() == at::kFloat, "dL must be contiguous CUDA FP32");

  const int dev = qkv_bf16.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const auto f32_opts = P.options();
  auto grad_qkv_bf16 = at::empty_like(qkv_bf16);
  auto grad_g_bf16 = at::empty_like(grad_out_bf16);
  if (n_nodes == 0) {
    return {grad_qkv_bf16, at::zeros({n_edges}, f32_opts), grad_g_bf16};
  }
  auto grad_bias = (n_edges > 0) ? at::empty({n_edges}, f32_opts) : at::zeros({n_edges}, f32_opts);
  auto grad_bias8 = at::zeros({n_edges, 8}, f32_opts);

  const bool has_ub = u_log_cutoff_opt.has_value() && u_log_cutoff_opt->defined();
  at::Tensor ub_c = has_ub ? u_log_cutoff_opt->contiguous() : at::Tensor();
  const void* ub_p = has_ub ? ub_c.data_ptr() : nullptr;
  int has_ub_i = has_ub ? 1 : 0;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const void* qkv_p = qkv_bf16.data_ptr();
  const void* g_p = grad_out_bf16.data_ptr();
  const void* P_p = P.data_ptr();
  const void* dP_p = dP.data_ptr();
  const void* dL_p = dL.data_ptr();
  const void* uqkv_p = u_qkv_bf16.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  const void* qp_p = quad_ptr.data_ptr();
  void* gqkv_p = grad_qkv_bf16.data_ptr();
  void* gg_p = grad_g_bf16.data_ptr();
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
        dk.b2_stream_s1, q_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args1, nullptr));
    void* args2[] = {
        &qkv_p, &g_p, &dL_p, &uqkv_p, &ja_p, &zv_p,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gb8_p, &n_nodes_i, &start0};
    CU_CHECK(cuLaunchKernel(
        dk.b2_stream_s2, k_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args2, nullptr));
  }
  if (count_w128 > 0) {
    int start_ord = static_cast<int>(n_gt128);
    void* args[] = {
        &qkv_p, &g_p, &P_p, &dP_p, &dL_p, &uqkv_p, &ub_p, &has_ub_i,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gg_p, &gb8_p, &n_nodes_i, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.b2_tc_w128, static_cast<unsigned>(count_w128 * 8), 1, 1,
        256, 1, 1, kB2W128SmemBytes, stream, args, nullptr));
  }
  if (count_w64 > 0) {
    int start_ord = static_cast<int>(n_gt64);
    void* args[] = {
        &qkv_p, &g_p, &P_p, &dP_p, &dL_p, &uqkv_p, &ub_p, &has_ub_i,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gg_p, &gb8_p, &n_nodes_i, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.b2_tc_w64, static_cast<unsigned>(count_w64 * 8), 1, 1,
        256, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w32 > 0) {
    int start_ord = static_cast<int>(n_gt32);
    void* args[] = {
        &qkv_p, &g_p, &P_p, &dP_p, &dL_p, &uqkv_p, &ub_p, &has_ub_i,
        &rp_p, &ce_p, &co_p, &qp_p, &gqkv_p, &gg_p, &gb8_p, &n_nodes_i, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.b2_tc_w32, static_cast<unsigned>(count_w32 * 8), 1, 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  if (n_edges > 0) {
    void* gb_p = grad_bias.data_ptr();
    int n_edges_i = static_cast<int>(n_edges);
    void* sargs[] = {&gb8_p, &gb_p, &n_edges_i};
    CU_CHECK(cuLaunchKernel(
        dk.sum_heads8, static_cast<unsigned>((n_edges + 255) / 256), 1, 1,
        256, 1, 1, 0, stream, sargs, nullptr));
  }
  return {grad_qkv_bf16, grad_bias, grad_g_bf16};
}

// -----------------------------------------------------------------------------
// Attention Core B1-in-B2 Tensor-Core Dispatcher (with fused + prior_dqkv_bf16)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> c_attn_b1_b2_tc(
    const at::Tensor& grad_out_bf16,
    const at::Tensor& qkv_bf16,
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
    int64_t quad_total) {
  TORCH_CHECK(grad_out_bf16.is_cuda() && grad_out_bf16.is_contiguous() && grad_out_bf16.scalar_type() == at::kBFloat16,
              "grad_out_bf16 must be contiguous CUDA BF16");
  TORCH_CHECK(qkv_bf16.is_cuda() && qkv_bf16.is_contiguous() && qkv_bf16.scalar_type() == at::kBFloat16,
              "qkv_bf16 must be contiguous CUDA BF16");
  TORCH_CHECK(P.is_cuda() && P.is_contiguous() && P.scalar_type() == at::kFloat, "P must be contiguous CUDA FP32");

  const int dev = qkv_bf16.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const auto f32_opts = P.options();
  auto dqkv_out_bf16 = at::empty_like(qkv_bf16);
  if (n_nodes == 0) {
    return {dqkv_out_bf16, at::zeros({n_edges}, f32_opts)};
  }
  auto d_bias = (n_edges > 0) ? at::empty({n_edges}, f32_opts) : at::zeros({n_edges}, f32_opts);
  auto d_bias8 = at::zeros({n_edges, 8}, f32_opts);

  const bool has_prior = prior_dqkv_opt.has_value() && prior_dqkv_opt->defined();
  at::Tensor prior_c;
  const void* prior_p = nullptr;
  if (has_prior) {
    prior_c = prior_dqkv_opt->contiguous();
    TORCH_CHECK(prior_c.is_cuda() && prior_c.scalar_type() == at::kBFloat16,
                "prior_dqkv_bf16 must be CUDA BF16");
    prior_p = prior_c.data_ptr();
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const void* g_p = grad_out_bf16.data_ptr();
  const void* qkv_p = qkv_bf16.data_ptr();
  const void* P_p = P.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  const void* qp_p = quad_ptr.data_ptr();
  void* dqkv_p = dqkv_out_bf16.data_ptr();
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
        dk.b1_b2_stream_p1, q_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args1, nullptr));
    void* args2[] = {
        &g_p, &qkv_p, &P_p, &dl_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &db8_p, &n_nodes_i, &start0};
    CU_CHECK(cuLaunchKernel(
        dk.b1_b2_stream_p2, k_blocks, static_cast<unsigned>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args2, nullptr));
  }
  if (count_w128 > 0) {
    int start_ord = static_cast<int>(n_gt128);
    void* args[] = {
        &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &db8_p, &n_nodes_i, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.b1_b2_tc_w128, static_cast<unsigned>(count_w128 * 8), 1, 1,
        256, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w64 > 0) {
    int start_ord = static_cast<int>(n_gt64);
    void* args[] = {
        &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &db8_p, &n_nodes_i, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.b1_b2_tc_w64, static_cast<unsigned>(count_w64 * 8), 1, 1,
        256, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w32 > 0) {
    int start_ord = static_cast<int>(n_gt32);
    void* args[] = {
        &g_p, &qkv_p, &P_p, &prior_p, &rp_p, &ce_p, &co_p, &qp_p,
        &dqkv_p, &db8_p, &n_nodes_i, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.b1_b2_tc_w32, static_cast<unsigned>(count_w32 * 8), 1, 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  if (n_edges > 0) {
    void* db_p = d_bias.data_ptr();
    int n_edges_i = static_cast<int>(n_edges);
    void* sargs[] = {&db8_p, &db_p, &n_edges_i};
    CU_CHECK(cuLaunchKernel(
        dk.sum_heads8, static_cast<unsigned>((n_edges + 255) / 256), 1, 1,
        256, 1, 1, 0, stream, sargs, nullptr));
  }
  return {dqkv_out_bf16, d_bias};
}

// -----------------------------------------------------------------------------
// RMSNorm+Join / Split B1 / Split B2 & Helper Dispatchers
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_join_fwd_f32_and_bf16(
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    double eps) {
  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  auto out_f32 = at::empty({total_rows, 256}, nodes_256.options());
  auto out_bf16 = at::empty({total_rows, 256}, nodes_256.options().dtype(at::kBFloat16));
  auto inv_rms = at::empty({total_rows}, nodes_256.options());
  if (total_rows == 0) return {out_f32, out_bf16, inv_rms};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* n_p = nodes_256.data_ptr();
  const void* e_p = edges.data_ptr();
  const void* w_p = weight.data_ptr();
  void* of_p = out_f32.data_ptr();
  void* ob_p = out_bf16.data_ptr();
  void* ir_p = inv_rms.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  float eps_f = static_cast<float>(eps);
  void* args[] = {&n_p, &e_p, &w_p, &of_p, &ob_p, &ir_p, &nn, &tr, &eps_f};
  CU_CHECK(cuLaunchKernel(
      dk.rms_join_fwd, static_cast<unsigned>((total_rows + 3) / 4), 1, 1,
      32, 4, 1, 0, stream, args, nullptr));
  return {out_f32, out_bf16, inv_rms};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_f32_save_bf16(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& edges_skip_opt) {
  const int dev = grad_x_norm.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  auto d_nodes = at::empty_like(nodes_256);
  auto d_edges = at::empty_like(edges);
  auto grad_bf16 = at::empty({total_rows, 256}, grad_x_norm.options().dtype(at::kBFloat16));
  if (total_rows == 0) return {d_nodes, d_edges, grad_bf16};

  at::Tensor skip_c = (edges_skip_opt.has_value() && edges_skip_opt->defined())
      ? edges_skip_opt->contiguous() : at::Tensor();
  const void* skip_p = skip_c.defined() ? skip_c.data_ptr() : nullptr;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* g_p = grad_x_norm.data_ptr();
  const void* n_p = nodes_256.data_ptr();
  const void* e_p = edges.data_ptr();
  const void* w_p = weight.data_ptr();
  const void* ir_p = inv_rms.data_ptr();
  void* dn_p = d_nodes.data_ptr();
  void* de_p = d_edges.data_ptr();
  void* gb_p = grad_bf16.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  unsigned blocks = static_cast<unsigned>(std::min<int64_t>((total_rows + 3) / 4, 256));
  void* args[] = {&g_p, &n_p, &e_p, &w_p, &ir_p, &skip_p, &nn, &tr, &dn_p, &de_p, &gb_p};
  CU_CHECK(cuLaunchKernel(
      dk.rms_split_b1_save, blocks, 1, 1,
      64, 4, 1, 0, stream, args, nullptr));
  return {d_nodes, d_edges, grad_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c_rms_split_b1_with_dgamma(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms,
    const c10::optional<at::Tensor>& nodes_add_opt,
    const c10::optional<at::Tensor>& edges_add_opt) {
  const int dev = grad_x_norm.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  auto d_nodes = at::empty_like(nodes_256);
  auto d_edges = at::empty_like(edges);
  auto d_gamma = at::zeros_like(weight);
  if (total_rows == 0) return {d_nodes, d_edges, d_gamma};

  at::Tensor na_c = (nodes_add_opt.has_value() && nodes_add_opt->defined())
      ? nodes_add_opt->contiguous() : at::Tensor();
  at::Tensor ea_c = (edges_add_opt.has_value() && edges_add_opt->defined())
      ? edges_add_opt->contiguous() : at::Tensor();
  const void* na_p = na_c.defined() ? na_c.data_ptr() : nullptr;
  const void* ea_p = ea_c.defined() ? ea_c.data_ptr() : nullptr;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  unsigned blocks = static_cast<unsigned>(std::min<int64_t>((total_rows + 3) / 4, 256));
  auto partials = at::empty({static_cast<int64_t>(blocks), 256}, weight.options());

  const void* g_p = grad_x_norm.data_ptr();
  const void* n_p = nodes_256.data_ptr();
  const void* e_p = edges.data_ptr();
  const void* w_p = weight.data_ptr();
  const void* ir_p = inv_rms.data_ptr();
  void* dn_p = d_nodes.data_ptr();
  void* de_p = d_edges.data_ptr();
  void* pt_p = partials.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* args[] = {&g_p, &n_p, &e_p, &w_p, &ir_p, &na_p, &ea_p, &nn, &tr, &dn_p, &de_p, &pt_p};
  CU_CHECK(cuLaunchKernel(
      dk.rms_split_b1_dg, blocks, 1, 1,
      64, 4, 1, 0, stream, args, nullptr));

  void* dg_p = d_gamma.data_ptr();
  int nb = static_cast<int>(blocks);
  int vc = 64;
  void* rargs[] = {&pt_p, &dg_p, &nb, &vc};
  CU_CHECK(cuLaunchKernel(dk.reduce_f4, 1, 1, 1, 64, 1, 1, 0, stream, rargs, nullptr));
  return {d_nodes, d_edges, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> c_rms_split_b2_bf16_io(
    const c10::optional<at::Tensor>& dir_nodes_opt,
    const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& u_bf16,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& weight,
    const at::Tensor& inv_rms) {
  const int dev = u_bf16.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  auto grad_u_bf16 = at::empty_like(u_bf16);
  auto grad_nodes = at::empty_like(nodes_256);
  auto grad_edges = at::empty_like(edges);
  auto grad_weight = at::zeros_like(weight);
  if (total_rows == 0) return {grad_u_bf16, grad_nodes, grad_edges, grad_weight};

  at::Tensor dn_c = (dir_nodes_opt.has_value() && dir_nodes_opt->defined())
      ? dir_nodes_opt->contiguous() : at::Tensor();
  at::Tensor de_c = (dir_edges_opt.has_value() && dir_edges_opt->defined())
      ? dir_edges_opt->contiguous() : at::Tensor();
  const void* dn_p = dn_c.defined() ? dn_c.data_ptr() : nullptr;
  const void* de_p = de_c.defined() ? de_c.data_ptr() : nullptr;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  unsigned blocks = static_cast<unsigned>(std::min<int64_t>((total_rows + 3) / 4, 256));
  auto partials = at::empty({static_cast<int64_t>(blocks), 256}, weight.options());

  const void* u_p = u_bf16.data_ptr();
  const void* n_p = nodes_256.data_ptr();
  const void* e_p = edges.data_ptr();
  const void* w_p = weight.data_ptr();
  const void* ir_p = inv_rms.data_ptr();
  void* gu_p = grad_u_bf16.data_ptr();
  void* gn_p = grad_nodes.data_ptr();
  void* ge_p = grad_edges.data_ptr();
  void* pt_p = partials.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* args[] = {&dn_p, &de_p, &u_p, &n_p, &e_p, &w_p, &ir_p, &nn, &tr, &gu_p, &gn_p, &ge_p, &pt_p};
  CU_CHECK(cuLaunchKernel(
      dk.rms_split_b2_bf16, blocks, 1, 1,
      64, 4, 1, 0, stream, args, nullptr));

  void* gw_p = grad_weight.data_ptr();
  int nb = static_cast<int>(blocks);
  int vc = 64;
  void* rargs[] = {&pt_p, &gw_p, &nb, &vc};
  CU_CHECK(cuLaunchKernel(dk.reduce_f4, 1, 1, 1, 64, 1, 1, 0, stream, rargs, nullptr));
  return {grad_u_bf16, grad_nodes, grad_edges, grad_weight};
}

std::tuple<at::Tensor, at::Tensor> c_join_rows_w256_f32_and_bf16(
    const at::Tensor& nodes_256,
    const at::Tensor& edges) {
  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t total_rows = n_nodes + edges.size(0);
  auto out_f32 = at::empty({total_rows, 256}, nodes_256.options());
  auto out_bf16 = at::empty({total_rows, 256}, nodes_256.options().dtype(at::kBFloat16));
  if (total_rows == 0) return {out_f32, out_bf16};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* n_p = nodes_256.data_ptr();
  const void* e_p = edges.data_ptr();
  void* of_p = out_f32.data_ptr();
  void* ob_p = out_bf16.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  const int64_t total_vec = total_rows * 64;
  void* args[] = {&n_p, &e_p, &of_p, &ob_p, &nn, &tr};
  CU_CHECK(cuLaunchKernel(
      dk.join_f32_bf16, static_cast<unsigned>((total_vec + 255) / 256), 1, 1,
      256, 1, 1, 0, stream, args, nullptr));
  return {out_f32, out_bf16};
}

std::tuple<at::Tensor, at::Tensor> c_join_bf16_f32_colsum_w256(
    const c10::optional<at::Tensor>& nodes_bf16_opt,
    const c10::optional<at::Tensor>& edges_f32_opt,
    int64_t n_nodes,
    int64_t n_edges) {
  const bool has_n = nodes_bf16_opt.has_value() && nodes_bf16_opt->defined();
  const bool has_e = edges_f32_opt.has_value() && edges_f32_opt->defined();
  TORCH_CHECK(has_n || has_e, "At least one of nodes_bf16 or edges_f32 must be defined");
  const at::Tensor& ref = has_n ? *nodes_bf16_opt : *edges_f32_opt;
  const int dev = ref.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t total_rows = n_nodes + n_edges;
  auto out_bf16 = at::empty({total_rows, 256}, ref.options().dtype(at::kBFloat16));
  auto col_sum = at::zeros({256}, ref.options().dtype(at::kFloat));
  if (total_rows == 0) return {out_bf16, col_sum};

  at::Tensor n_c = has_n ? nodes_bf16_opt->contiguous() : at::Tensor();
  at::Tensor e_c = has_e ? edges_f32_opt->contiguous() : at::Tensor();
  const void* n_p = has_n ? n_c.data_ptr() : nullptr;
  const void* e_p = has_e ? e_c.data_ptr() : nullptr;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  unsigned blocks = static_cast<unsigned>(std::min<int64_t>((total_rows + 3) / 4, 256));
  auto partials = at::empty({static_cast<int64_t>(blocks), 256}, col_sum.options());
  void* ob_p = out_bf16.data_ptr();
  void* pt_p = partials.data_ptr();
  int nn = static_cast<int>(n_nodes);
  int tr = static_cast<int>(total_rows);
  void* args[] = {&n_p, &e_p, &ob_p, &pt_p, &nn, &tr};
  CU_CHECK(cuLaunchKernel(
      dk.join_bf16_f32_colsum, blocks, 1, 1,
      64, 4, 1, 0, stream, args, nullptr));

  void* cs_p = col_sum.data_ptr();
  int nb = static_cast<int>(blocks);
  int vc = 64;
  void* rargs[] = {&pt_p, &cs_p, &nb, &vc};
  CU_CHECK(cuLaunchKernel(dk.reduce_f4, 1, 1, 1, 64, 1, 1, 0, stream, rargs, nullptr));
  return {out_bf16, col_sum};
}

at::Tensor c_bf16_add_f32_to_f32(
    const at::Tensor& a_bf16,
    const c10::optional<at::Tensor>& b_f32_opt) {
  const int dev = a_bf16.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto a_c = a_bf16.contiguous();
  auto out = at::empty(a_c.sizes(), a_c.options().dtype(at::kFloat));
  const int64_t numel = a_c.numel();
  if (numel == 0) return out;
  TORCH_CHECK((numel & 3) == 0, "c_bf16_add_f32_to_f32 requires numel % 4 == 0");

  at::Tensor b_c = (b_f32_opt.has_value() && b_f32_opt->defined())
      ? b_f32_opt->contiguous() : at::Tensor();
  const void* a_p = a_c.data_ptr();
  const void* b_p = b_c.defined() ? b_c.data_ptr() : nullptr;
  void* o_p = out.data_ptr();
  int64_t n_vec4 = numel / 4;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* args[] = {&a_p, &b_p, &o_p, &n_vec4};
  CU_CHECK(cuLaunchKernel(
      dk.bf16_add_f32, static_cast<unsigned>((n_vec4 + 255) / 256), 1, 1,
      256, 1, 1, 0, stream, args, nullptr));
  return out;
}

at::Tensor c_cast_f32_to_bf16(const at::Tensor& x_f32) {
  const int dev = x_f32.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  auto x_c = x_f32.contiguous();
  auto out = at::empty(x_c.sizes(), x_c.options().dtype(at::kBFloat16));
  const int64_t numel = x_c.numel();
  if (numel == 0) return out;
  TORCH_CHECK((numel & 3) == 0, "c_cast_f32_to_bf16 requires numel % 4 == 0");

  const void* i_p = x_c.data_ptr();
  void* o_p = out.data_ptr();
  int64_t n_vec4 = numel / 4;
  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* args[] = {&i_p, &o_p, &n_vec4};
  CU_CHECK(cuLaunchKernel(
      dk.cast_f32_bf16, static_cast<unsigned>((n_vec4 + 255) / 256), 1, 1,
      256, 1, 1, 0, stream, args, nullptr));
  return out;
}

at::Tensor c_col_sum_bf16_w768(const at::Tensor& x_bf16) {
  TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == at::kBFloat16
              && x_bf16.dim() == 2 && x_bf16.size(1) == 768,
              "c_col_sum_bf16_w768 expects contiguous CUDA BF16 [T, 768]");
  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t total_rows = x_bf16.size(0);
  auto out = at::zeros({768}, x_bf16.options().dtype(at::kFloat));
  if (total_rows == 0) return out;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  unsigned blocks = static_cast<unsigned>(std::min<int64_t>(total_rows, 256));
  auto partials = at::empty({static_cast<int64_t>(blocks), 768}, out.options());
  const void* i_p = x_bf16.data_ptr();
  void* pt_p = partials.data_ptr();
  int tr = static_cast<int>(total_rows);
  void* args[] = {&i_p, &pt_p, &tr};
  CU_CHECK(cuLaunchKernel(
      dk.col_sum_bf16_w768, blocks, 1, 1,
      192, 1, 1, 0, stream, args, nullptr));

  void* o_p = out.data_ptr();
  int nb = static_cast<int>(blocks);
  int vc = 192;
  void* rargs[] = {&pt_p, &o_p, &nb, &vc};
  CU_CHECK(cuLaunchKernel(dk.reduce_f4, 1, 1, 1, 192, 1, 1, 0, stream, rargs, nullptr));
  return out;
}

}  // namespace

TORCH_LIBRARY(c_bf16_attn, m) {
  m.def("bf16_gemm_bf16(Tensor A, Tensor B, bool transA, bool transB) -> Tensor");
  m.def("bf16_gemm_f32(Tensor A, Tensor B, bool transA, bool transB) -> Tensor");
  m.def("bf16_gemm_add_f32(Tensor A, Tensor B, Tensor C_add, bool transA, bool transB) -> Tensor");
  m.def("c_attn_b2_tc(Tensor qkv_bf16, Tensor grad_out_bf16, Tensor P, Tensor dP, Tensor dL, Tensor u_qkv_bf16, Tensor? u_log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total) -> (Tensor, Tensor, Tensor)");
  m.def("c_attn_b1_b2_tc(Tensor grad_out_bf16, Tensor qkv_bf16, Tensor P, Tensor? prior_dqkv_bf16, Tensor row_ptr, Tensor csr_edges, Tensor center_order, Tensor quad_ptr, int n_nodes, int n_edges, int n_gt128, int n_gt64, int n_gt32, int max_len, int quad_total) -> (Tensor, Tensor)");
  m.def("c_rms_join_fwd_f32_and_bf16(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_f32_save_bf16(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? edges_skip) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b1_with_dgamma(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? nodes_add, Tensor? edges_add) -> (Tensor, Tensor, Tensor)");
  m.def("c_rms_split_b2_bf16_io(Tensor? dir_nodes, Tensor? dir_edges, Tensor u_bf16, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("c_join_rows_w256_f32_and_bf16(Tensor nodes_256, Tensor edges) -> (Tensor, Tensor)");
  m.def("c_join_bf16_f32_colsum_w256(Tensor? nodes_bf16, Tensor? edges_f32, int n_nodes, int n_edges) -> (Tensor, Tensor)");
  m.def("c_bf16_add_f32_to_f32(Tensor a_bf16, Tensor? b_f32) -> Tensor");
  m.def("c_cast_f32_to_bf16(Tensor x_f32) -> Tensor");
  m.def("c_col_sum_bf16_w768(Tensor x_bf16) -> Tensor");
}

TORCH_LIBRARY_IMPL(c_bf16_attn, CUDA, m) {
  m.impl("bf16_gemm_bf16", TORCH_FN(bf16_gemm_bf16));
  m.impl("bf16_gemm_f32", TORCH_FN(bf16_gemm_f32));
  m.impl("bf16_gemm_add_f32", TORCH_FN(bf16_gemm_add_f32));
  m.impl("c_attn_b2_tc", TORCH_FN(c_attn_b2_tc));
  m.impl("c_attn_b1_b2_tc", TORCH_FN(c_attn_b1_b2_tc));
  m.impl("c_rms_join_fwd_f32_and_bf16", TORCH_FN(c_rms_join_fwd_f32_and_bf16));
  m.impl("c_rms_split_b1_f32_save_bf16", TORCH_FN(c_rms_split_b1_f32_save_bf16));
  m.impl("c_rms_split_b1_with_dgamma", TORCH_FN(c_rms_split_b1_with_dgamma));
  m.impl("c_rms_split_b2_bf16_io", TORCH_FN(c_rms_split_b2_bf16_io));
  m.impl("c_join_rows_w256_f32_and_bf16", TORCH_FN(c_join_rows_w256_f32_and_bf16));
  m.impl("c_join_bf16_f32_colsum_w256", TORCH_FN(c_join_bf16_f32_colsum_w256));
  m.impl("c_bf16_add_f32_to_f32", TORCH_FN(c_bf16_add_f32_to_f32));
  m.impl("c_cast_f32_to_bf16", TORCH_FN(c_cast_f32_to_bf16));
  m.impl("c_col_sum_bf16_w768", TORCH_FN(c_col_sum_bf16_w768));
}
