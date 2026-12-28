// C++ ATen / CUDA Driver API / cuBLASLt bindings for BF16-resident NC LocalAttention (sm_120).
// Launches embedded CUDA 12.8 sm_120 CUBIN (built from kernels.cu via libnvrtc.so.12)
// and cached cuBLASLt BF16 GEMMs with FP32 accumulation.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/version.h>

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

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
constexpr size_t kMinWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

#define CU_CHECK(expr)                                                          \
  do {                                                                          \
    CUresult _r = (expr);                                                       \
    if (_r != CUDA_SUCCESS) {                                                   \
      const char* _err = nullptr;                                               \
      cuGetErrorString(_r, &_err);                                              \
      TORCH_CHECK(false, "CUDA Driver error in ", #expr, ": ",                  \
                  (_err ? _err : "unknown"), " (code ", static_cast<int>(_r),   \
                  ")");                                                         \
    }                                                                           \
  } while (0)

#define CUBLASLT_CHECK(expr)                                                    \
  do {                                                                          \
    cublasStatus_t _st = (expr);                                                \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, "cuBLASLt error in ", #expr,      \
                ": status=", static_cast<int>(_st));                            \
  } while (0)

// -----------------------------------------------------------------------------
// Embedded CUBIN loader (per CUDA device)
// -----------------------------------------------------------------------------
struct DeviceKernels {
  bool loaded = false;
  CUmodule mod = nullptr;
  CUfunction rms_join_w256_f32_to_bf16 = nullptr;
  CUfunction rms_split_w256_bwd_bf16in_skip = nullptr;
  CUfunction rms_split_w256_bwd_bf16in_noskip = nullptr;
  CUfunction reduce_float4_partials = nullptr;
  CUfunction join_rows_cast_colsum_w256_partials = nullptr;
  CUfunction cast_f32_to_bf16_colsum_partials = nullptr;
  CUfunction col_sum_bf16_to_fp32_partials = nullptr;
  CUfunction cast_f32_to_bf16_vec4 = nullptr;
  CUfunction nc_attn_fwd_small_bf16io_w32 = nullptr;
  CUfunction nc_attn_fwd_small_bf16io_w64 = nullptr;
  CUfunction nc_attn_fwd_small_bf16io_w128 = nullptr;
  CUfunction nc_attn_fwd_streaming_bf16io = nullptr;
  CUfunction nc_attn_b1_w32_bf16io = nullptr;
  CUfunction nc_attn_b1_w64_fused_bf16io = nullptr;
  CUfunction nc_attn_b1_w128_fused_bf16io = nullptr;
  CUfunction nc_attn_b1_stream_pass1_bf16io = nullptr;
  CUfunction nc_attn_b1_stream_pass2_bf16io = nullptr;
};

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;

const DeviceKernels& get_kernels(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device ", dev);
  if (g_kernels[dev].loaded) {
    return g_kernels[dev];
  }
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels[dev].loaded) {
    return g_kernels[dev];
  }
  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  auto load = [&](CUfunction& fn, const char* name) {
    CU_CHECK(cuModuleGetFunction(&fn, dk.mod, name));
  };
  load(dk.rms_join_w256_f32_to_bf16, "rms_join_w256_f32_to_bf16");
  load(dk.rms_split_w256_bwd_bf16in_skip, "rms_split_w256_bwd_bf16in_skip");
  load(dk.rms_split_w256_bwd_bf16in_noskip, "rms_split_w256_bwd_bf16in_noskip");
  load(dk.reduce_float4_partials, "reduce_float4_partials");
  load(dk.join_rows_cast_colsum_w256_partials, "join_rows_cast_colsum_w256_partials");
  load(dk.cast_f32_to_bf16_colsum_partials, "cast_f32_to_bf16_colsum_partials");
  load(dk.col_sum_bf16_to_fp32_partials, "col_sum_bf16_to_fp32_partials");
  load(dk.cast_f32_to_bf16_vec4, "cast_f32_to_bf16_vec4");
  load(dk.nc_attn_fwd_small_bf16io_w32, "nc_attn_fwd_small_bf16io_w32");
  load(dk.nc_attn_fwd_small_bf16io_w64, "nc_attn_fwd_small_bf16io_w64");
  load(dk.nc_attn_fwd_small_bf16io_w128, "nc_attn_fwd_small_bf16io_w128");
  load(dk.nc_attn_fwd_streaming_bf16io, "nc_attn_fwd_streaming_bf16io");
  load(dk.nc_attn_b1_w32_bf16io, "nc_attn_b1_w32_bf16io");
  load(dk.nc_attn_b1_w64_fused_bf16io, "nc_attn_b1_w64_fused_bf16io");
  load(dk.nc_attn_b1_w128_fused_bf16io, "nc_attn_b1_w128_fused_bf16io");
  load(dk.nc_attn_b1_stream_pass1_bf16io, "nc_attn_b1_stream_pass1_bf16io");
  load(dk.nc_attn_b1_stream_pass2_bf16io, "nc_attn_b1_stream_pass2_bf16io");
  dk.loaded = true;
  g_kernels[dev] = dk;
  return g_kernels[dev];
}

// -----------------------------------------------------------------------------
// Workspace & Cached cuBLASLt BF16 Matmul Plans (FP32 accumulate, beta=0)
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

void run_lt_gemm(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY,
                 at::Tensor& Out, bool out_f32) {
  const int dev = X.get_device();
  const int64_t M = transX ? X.size(1) : X.size(0);
  const int64_t K = transX ? X.size(0) : X.size(1);
  const int64_t N = transY ? Y.size(0) : Y.size(1);

  // Row-major Out[M, N] = op(X)[M, K] @ op(Y)[K, N]
  // <=> Col-major Out^T[N, M] = op(Y)^T[N, K] @ op(X)^T[K, M]
  const int lt_transA = transY ? 1 : 0;
  const int lt_transB = transX ? 1 : 0;
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  LtWorkspace ws_buf = get_workspace(dev, stream);
  void* ws = ws_buf.ptr;
  size_t ws_size = ws_buf.size;
  LtPlanKey key{dev, N, M, K, lt_transA, lt_transB, out_f32 ? 1 : 0};
  LtPlan& plan = get_or_create_plan(key, handle, ws_size);
  TORCH_CHECK(!plan.algos.empty(), "No cuBLASLt algo for (", M, ",", N, ",", K, ")");

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int chosen_idx = plan.chosen->load(std::memory_order_acquire);
  if (chosen_idx >= 0) {
    CUBLASLT_CHECK(cublasLtMatmul(
        handle, plan.opDesc, &alpha, Y.data_ptr(), plan.aDesc, X.data_ptr(), plan.bDesc,
        &beta, Out.data_ptr(), plan.cDesc, Out.data_ptr(), plan.dDesc,
        &plan.algos[chosen_idx].algo, ws, ws_size, stream));
    return;
  }
  for (int i = 0; i < static_cast<int>(plan.algos.size()); ++i) {
    cublasStatus_t st = cublasLtMatmul(
        handle, plan.opDesc, &alpha, Y.data_ptr(), plan.aDesc, X.data_ptr(), plan.bDesc,
        &beta, Out.data_ptr(), plan.cDesc, Out.data_ptr(), plan.dDesc,
        &plan.algos[i].algo, ws, ws_size, stream);
    if (st == CUBLAS_STATUS_SUCCESS) {
      plan.chosen->store(i, std::memory_order_release);
      return;
    }
  }
  TORCH_CHECK(false, "All cuBLASLt algos failed for (", M, ",", N, ",", K, ")");
}

inline void check_cuda_contig(const at::Tensor& t, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has wrong dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void launch_reduce_float4(const DeviceKernels& dk, const at::Tensor& partials,
                          int num_splits, int vec_cols, at::Tensor& out, CUstream stream) {
  const void* p_ptr = partials.data_ptr();
  void* o_ptr = out.data_ptr();
  void* args[] = {&p_ptr, &num_splits, &vec_cols, &o_ptr};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 31) / 32);
  CU_CHECK(cuLaunchKernel(
      dk.reduce_float4_partials, gx, 1, 1, 32, 8, 1, 0, stream, args, nullptr));
}

// -----------------------------------------------------------------------------
// Op 1: rms_join_fwd_bf16
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> rms_join_fwd_bf16_op(
    const at::Tensor& nodes_256, const at::Tensor& edges, const at::Tensor& weight, double eps_d) {
  check_cuda_contig(nodes_256, at::kFloat, "nodes_256");
  check_cuda_contig(edges, at::kFloat, "edges");
  check_cuda_contig(weight, at::kFloat, "weight");
  TORCH_CHECK(nodes_256.dim() == 2 && nodes_256.size(1) == 256);
  TORCH_CHECK(edges.dim() == 2 && edges.size(1) == 256);
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 256);

  const int dev = nodes_256.get_device();
  const c10::cuda::CUDAGuard guard(nodes_256.device());
  const int n_nodes = static_cast<int>(nodes_256.size(0));
  const int total_rows = n_nodes + static_cast<int>(edges.size(0));
  auto out_bf16 = at::empty({total_rows, 256}, nodes_256.options().dtype(at::kBFloat16));
  auto inv_rms = at::empty({total_rows}, nodes_256.options().dtype(at::kFloat));
  if (total_rows == 0) return {out_bf16, inv_rms};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* n_ptr = nodes_256.data_ptr();
  const void* e_ptr = edges.data_ptr();
  const void* w_ptr = weight.data_ptr();
  void* o_ptr = out_bf16.data_ptr();
  void* r_ptr = inv_rms.data_ptr();
  int nn = n_nodes;
  int tr = total_rows;
  float eps = static_cast<float>(eps_d);
  void* args[] = {&n_ptr, &e_ptr, &w_ptr, &o_ptr, &r_ptr, &nn, &tr, &eps};
  const unsigned int gx = static_cast<unsigned int>((total_rows + 3) / 4);
  CU_CHECK(cuLaunchKernel(
      dk.rms_join_w256_f32_to_bf16, gx, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
  return {out_bf16, inv_rms};
}

// -----------------------------------------------------------------------------
// Op 2: rms_split_bwd_bf16in
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_split_bwd_bf16in_op(
    const at::Tensor& grad_bf16, const at::Tensor& nodes_256, const at::Tensor& edges,
    const at::Tensor& weight, const at::Tensor& inv_rms, const c10::optional<at::Tensor>& edge_skip) {
  check_cuda_contig(grad_bf16, at::kBFloat16, "grad_bf16");
  check_cuda_contig(nodes_256, at::kFloat, "nodes_256");
  check_cuda_contig(edges, at::kFloat, "edges");
  check_cuda_contig(weight, at::kFloat, "weight");
  check_cuda_contig(inv_rms, at::kFloat, "inv_rms");

  const int dev = grad_bf16.get_device();
  const c10::cuda::CUDAGuard guard(grad_bf16.device());
  const int n_nodes = static_cast<int>(nodes_256.size(0));
  const int n_edges = static_cast<int>(edges.size(0));
  const int total_rows = n_nodes + n_edges;
  TORCH_CHECK(grad_bf16.size(0) == total_rows && grad_bf16.size(1) == 256);

  auto d_nodes = at::empty_like(nodes_256);
  auto d_edges = at::empty_like(edges);
  auto dw_norm = at::zeros_like(weight);
  if (total_rows == 0) return {d_nodes, d_edges, dw_norm};

  const int num_blocks = std::max(1, std::min(256, (total_rows + 3) / 4));
  auto partials = at::empty({num_blocks, 256}, nodes_256.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* g_ptr = grad_bf16.data_ptr();
  const void* n_ptr = nodes_256.data_ptr();
  const void* e_ptr = edges.data_ptr();
  const void* w_ptr = weight.data_ptr();
  const void* ir_ptr = inv_rms.data_ptr();
  void* dn_ptr = d_nodes.data_ptr();
  void* de_ptr = d_edges.data_ptr();
  void* p_ptr = partials.data_ptr();
  int nn = n_nodes;
  int tr = total_rows;

  if (edge_skip.has_value() && edge_skip.value().defined()) {
    check_cuda_contig(edge_skip.value(), at::kFloat, "edge_skip");
    const void* es_ptr = edge_skip.value().data_ptr();
    void* args[] = {&g_ptr, &n_ptr, &e_ptr, &w_ptr, &ir_ptr, &es_ptr, &nn, &tr, &dn_ptr, &de_ptr, &p_ptr};
    CU_CHECK(cuLaunchKernel(
        dk.rms_split_w256_bwd_bf16in_skip, static_cast<unsigned int>(num_blocks), 1, 1,
        64, 4, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&g_ptr, &n_ptr, &e_ptr, &w_ptr, &ir_ptr, &nn, &tr, &dn_ptr, &de_ptr, &p_ptr};
    CU_CHECK(cuLaunchKernel(
        dk.rms_split_w256_bwd_bf16in_noskip, static_cast<unsigned int>(num_blocks), 1, 1,
        64, 4, 1, 0, stream, args, nullptr));
  }
  launch_reduce_float4(dk, partials, num_blocks, 64, dw_norm, stream);
  return {d_nodes, d_edges, dw_norm};
}

// -----------------------------------------------------------------------------
// Op 3: join_rows_cast_colsum_w256 (FP32 a, b -> BF16 joined, FP32 colsum)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> join_rows_cast_colsum_w256_op(
    const at::Tensor& a, const at::Tensor& b) {
  check_cuda_contig(a, at::kFloat, "a");
  check_cuda_contig(b, at::kFloat, "b");
  TORCH_CHECK(a.dim() == 2 && a.size(1) == 256 && b.dim() == 2 && b.size(1) == 256);

  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(a.device());
  const int n_a = static_cast<int>(a.size(0));
  const int total_rows = n_a + static_cast<int>(b.size(0));
  auto out_bf16 = at::empty({total_rows, 256}, a.options().dtype(at::kBFloat16));
  auto colsum = at::zeros({256}, a.options());
  if (total_rows == 0) return {out_bf16, colsum};

  const int num_splits = std::max(1, std::min(256, (total_rows + 255) / 256));
  const int rows_per_split = (total_rows + num_splits - 1) / num_splits;
  auto partials = at::empty({num_splits, 256}, a.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* a_ptr = a.data_ptr();
  const void* b_ptr = b.data_ptr();
  void* o_ptr = out_bf16.data_ptr();
  void* p_ptr = partials.data_ptr();
  int na = n_a, tr = total_rows, rps = rows_per_split;
  void* args[] = {&a_ptr, &b_ptr, &o_ptr, &p_ptr, &na, &tr, &rps};
  CU_CHECK(cuLaunchKernel(
      dk.join_rows_cast_colsum_w256_partials, static_cast<unsigned int>(num_splits), 1, 1,
      64, 4, 1, 0, stream, args, nullptr));
  launch_reduce_float4(dk, partials, num_splits, 64, colsum, stream);
  return {out_bf16, colsum};
}

// -----------------------------------------------------------------------------
// Op 4: cast_f32_to_bf16_colsum (FP32 [T, C] -> BF16 [T, C], FP32 [C])
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> cast_f32_to_bf16_colsum_op(const at::Tensor& src) {
  check_cuda_contig(src, at::kFloat, "src");
  TORCH_CHECK(src.dim() == 2 && (src.size(1) % 4) == 0);
  const int dev = src.get_device();
  const c10::cuda::CUDAGuard guard(src.device());
  const int rows = static_cast<int>(src.size(0));
  const int cols = static_cast<int>(src.size(1));
  const int vec_cols = cols / 4;
  auto dst_bf16 = at::empty({rows, cols}, src.options().dtype(at::kBFloat16));
  auto colsum = at::zeros({cols}, src.options());
  if (rows == 0) return {dst_bf16, colsum};

  const int num_splits = std::max(1, std::min(128, (rows + 255) / 256));
  const int rows_per_split = (rows + num_splits - 1) / num_splits;
  auto partials = at::empty({num_splits, cols}, src.options());

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* s_ptr = src.data_ptr();
  void* d_ptr = dst_bf16.data_ptr();
  void* p_ptr = partials.data_ptr();
  int r_arg = rows, vc = vec_cols, rps = rows_per_split;
  void* args[] = {&s_ptr, &d_ptr, &p_ptr, &r_arg, &vc, &rps};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 63) / 64);
  CU_CHECK(cuLaunchKernel(
      dk.cast_f32_to_bf16_colsum_partials, gx, static_cast<unsigned int>(num_splits), 1,
      64, 4, 1, 0, stream, args, nullptr));
  launch_reduce_float4(dk, partials, num_splits, vec_cols, colsum, stream);
  return {dst_bf16, colsum};
}

// -----------------------------------------------------------------------------
// Op 5: col_sum_bf16_to_fp32 (BF16 [T, C] -> FP32 [C])
// -----------------------------------------------------------------------------
at::Tensor col_sum_bf16_to_fp32_op(const at::Tensor& src) {
  check_cuda_contig(src, at::kBFloat16, "src");
  TORCH_CHECK(src.dim() == 2 && (src.size(1) % 4) == 0);
  const int dev = src.get_device();
  const c10::cuda::CUDAGuard guard(src.device());
  const int rows = static_cast<int>(src.size(0));
  const int cols = static_cast<int>(src.size(1));
  const int vec_cols = cols / 4;
  auto colsum = at::zeros({cols}, src.options().dtype(at::kFloat));
  if (rows == 0) return colsum;

  const int num_splits = std::max(1, std::min(128, (rows + 255) / 256));
  const int rows_per_split = (rows + num_splits - 1) / num_splits;
  auto partials = at::empty({num_splits, cols}, src.options().dtype(at::kFloat));

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* s_ptr = src.data_ptr();
  void* p_ptr = partials.data_ptr();
  int r_arg = rows, vc = vec_cols, rps = rows_per_split;
  void* args[] = {&s_ptr, &p_ptr, &r_arg, &vc, &rps};
  const unsigned int gx = static_cast<unsigned int>((vec_cols + 63) / 64);
  CU_CHECK(cuLaunchKernel(
      dk.col_sum_bf16_to_fp32_partials, gx, static_cast<unsigned int>(num_splits), 1,
      64, 4, 1, 0, stream, args, nullptr));
  launch_reduce_float4(dk, partials, num_splits, vec_cols, colsum, stream);
  return colsum;
}

// -----------------------------------------------------------------------------
// Op 6: cast_f32_to_bf16 (vectorized vec4)
// -----------------------------------------------------------------------------
at::Tensor cast_f32_to_bf16_op(const at::Tensor& src) {
  check_cuda_contig(src, at::kFloat, "src");
  TORCH_CHECK((src.numel() % 4) == 0);
  const int dev = src.get_device();
  const c10::cuda::CUDAGuard guard(src.device());
  auto dst = at::empty(src.sizes(), src.options().dtype(at::kBFloat16));
  const int64_t total_vec4 = src.numel() / 4;
  if (total_vec4 == 0) return dst;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* s_ptr = src.data_ptr();
  void* d_ptr = dst.data_ptr();
  int64_t tv = total_vec4;
  void* args[] = {&s_ptr, &d_ptr, &tv};
  const unsigned int gx = static_cast<unsigned int>((total_vec4 + 255) / 256);
  CU_CHECK(cuLaunchKernel(
      dk.cast_f32_to_bf16_vec4, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return dst;
}

// -----------------------------------------------------------------------------
// Op 7 & 8: BF16-I/O Attention Forward & B1 Backward (100% FP32 internal math)
// -----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> attn_fwd_bf16io_op(
    const at::Tensor& qkv_bf16,
    const at::Tensor& log_cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len_gt64) {
  check_cuda_contig(qkv_bf16, at::kBFloat16, "qkv_bf16");
  check_cuda_contig(log_cutoff, at::kFloat, "log_cutoff");
  check_cuda_contig(row_ptr, at::kInt, "row_ptr");
  check_cuda_contig(csr_edges, at::kInt, "csr_edges");
  check_cuda_contig(center_order, at::kInt, "center_order");
  const int64_t total_tokens = qkv_bf16.size(0);
  TORCH_CHECK(qkv_bf16.dim() == 2 && qkv_bf16.size(1) == 768 && total_tokens == n_nodes + log_cutoff.size(0));

  const int dev = qkv_bf16.get_device();
  const c10::cuda::CUDAGuard guard(qkv_bf16.device());
  auto out_bf16 = at::empty({total_tokens, 256}, qkv_bf16.options());
  auto stats = at::empty({total_tokens, 8, 2}, qkv_bf16.options().dtype(at::kFloat));
  if (n_nodes == 0) return {out_bf16, stats};

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* qkv_p = qkv_bf16.data_ptr();
  const void* lc_p = log_cutoff.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  void* out_p = out_bf16.data_ptr();
  void* st_p = stats.data_ptr();
  int nn = static_cast<int>(n_nodes);

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    const unsigned int q_blocks = static_cast<unsigned int>((max_len_gt64 + 15) / 16);
    void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &out_p, &st_p, &nn};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_fwd_streaming_bf16io, q_blocks, static_cast<unsigned int>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w128 > 0) {
    int start_ord = static_cast<int>(n_gt128);
    void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &out_p, &st_p, &nn, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_fwd_small_bf16io_w128, static_cast<unsigned int>(count_w128 * 8), 1, 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w64 > 0) {
    int start_ord = static_cast<int>(n_gt64);
    void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &out_p, &st_p, &nn, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_fwd_small_bf16io_w64, static_cast<unsigned int>(count_w64 * 8), 1, 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w32 > 0) {
    int start_ord = static_cast<int>(n_gt32);
    void* args[] = {&qkv_p, &lc_p, &rp_p, &ce_p, &co_p, &out_p, &st_p, &nn, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_fwd_small_bf16io_w32, static_cast<unsigned int>(count_w32 * 8), 1, 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  return {out_bf16, stats};
}

at::Tensor attn_b1_bf16io_op(
    const at::Tensor& grad_out_bf16,
    const at::Tensor& qkv_bf16,
    const at::Tensor& log_cutoff,
    const at::Tensor& stats,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& center_order,
    int64_t n_nodes,
    int64_t n_gt128,
    int64_t n_gt64,
    int64_t n_gt32,
    int64_t max_len) {
  check_cuda_contig(grad_out_bf16, at::kBFloat16, "grad_out_bf16");
  check_cuda_contig(qkv_bf16, at::kBFloat16, "qkv_bf16");
  check_cuda_contig(log_cutoff, at::kFloat, "log_cutoff");
  check_cuda_contig(stats, at::kFloat, "stats");
  check_cuda_contig(row_ptr, at::kInt, "row_ptr");
  check_cuda_contig(csr_edges, at::kInt, "csr_edges");
  check_cuda_contig(center_order, at::kInt, "center_order");

  const int dev = qkv_bf16.get_device();
  const c10::cuda::CUDAGuard guard(qkv_bf16.device());
  auto dqkv_bf16 = at::empty_like(qkv_bf16);
  if (n_nodes == 0) return dqkv_bf16;

  const auto& dk = get_kernels(dev);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const void* go_p = grad_out_bf16.data_ptr();
  const void* qkv_p = qkv_bf16.data_ptr();
  const void* lc_p = log_cutoff.data_ptr();
  const void* st_p = stats.data_ptr();
  const void* rp_p = row_ptr.data_ptr();
  const void* ce_p = csr_edges.data_ptr();
  const void* co_p = center_order.data_ptr();
  void* dqkv_p = dqkv_bf16.data_ptr();
  int nn = static_cast<int>(n_nodes);

  const int64_t count_w128 = n_gt64 - n_gt128;
  const int64_t count_w64 = n_gt32 - n_gt64;
  const int64_t count_w32 = n_nodes - n_gt32;

  if (n_gt128 > 0) {
    auto rdot_gt128 = at::empty({n_gt128 * max_len * 8}, stats.options());
    void* rdot_p = rdot_gt128.data_ptr();
    const void* rdot_cp = rdot_gt128.data_ptr();
    int start_ord = 0;
    int stride_len = static_cast<int>(max_len);
    const unsigned int q_blocks = static_cast<unsigned int>((max_len + 15) / 16);
    const unsigned int k_blocks = static_cast<unsigned int>((max_len + 31) / 32);
    void* args1[] = {&go_p, &qkv_p, &lc_p, &st_p, &rp_p, &ce_p, &co_p, &dqkv_p, &rdot_p, &nn, &start_ord, &stride_len};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_b1_stream_pass1_bf16io, q_blocks, static_cast<unsigned int>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args1, nullptr));
    void* args2[] = {&go_p, &qkv_p, &lc_p, &st_p, &rdot_cp, &rp_p, &ce_p, &co_p, &dqkv_p, &nn, &start_ord, &stride_len};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_b1_stream_pass2_bf16io, k_blocks, static_cast<unsigned int>(n_gt128 * 8), 1,
        128, 1, 1, 0, stream, args2, nullptr));
  }
  if (count_w128 > 0) {
    int start_ord = static_cast<int>(n_gt128);
    void* args[] = {&go_p, &qkv_p, &lc_p, &st_p, &rp_p, &ce_p, &co_p, &dqkv_p, &nn, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_b1_w128_fused_bf16io, static_cast<unsigned int>(count_w128 * 8), 1, 1,
        256, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w64 > 0) {
    int start_ord = static_cast<int>(n_gt64);
    void* args[] = {&go_p, &qkv_p, &lc_p, &st_p, &rp_p, &ce_p, &co_p, &dqkv_p, &nn, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_b1_w64_fused_bf16io, static_cast<unsigned int>(count_w64 * 8), 1, 1,
        256, 1, 1, 0, stream, args, nullptr));
  }
  if (count_w32 > 0) {
    int start_ord = static_cast<int>(n_gt32);
    void* args[] = {&go_p, &qkv_p, &lc_p, &st_p, &rp_p, &ce_p, &co_p, &dqkv_p, &nn, &start_ord};
    CU_CHECK(cuLaunchKernel(
        dk.nc_attn_b1_w32_bf16io, static_cast<unsigned int>(count_w32 * 8), 1, 1,
        128, 1, 1, 0, stream, args, nullptr));
  }
  return dqkv_bf16;
}

// -----------------------------------------------------------------------------
// Op 9 & 10: cuBLASLt BF16 GEMM (FP32 accumulate, BF16 or FP32 output)
// -----------------------------------------------------------------------------
at::Tensor bf16_gemm_bf16_op(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY) {
  check_cuda_contig(X, at::kBFloat16, "X");
  check_cuda_contig(Y, at::kBFloat16, "Y");
  const c10::cuda::CUDAGuard guard(X.device());
  const int64_t M = transX ? X.size(1) : X.size(0);
  const int64_t N = transY ? Y.size(0) : Y.size(1);
  auto Out = at::empty({M, N}, X.options());
  if (M == 0 || N == 0) return Out;
  run_lt_gemm(X, Y, transX, transY, Out, false);
  return Out;
}

at::Tensor bf16_gemm_f32_op(const at::Tensor& X, const at::Tensor& Y, bool transX, bool transY) {
  check_cuda_contig(X, at::kBFloat16, "X");
  check_cuda_contig(Y, at::kBFloat16, "Y");
  const c10::cuda::CUDAGuard guard(X.device());
  const int64_t M = transX ? X.size(1) : X.size(0);
  const int64_t N = transY ? Y.size(0) : Y.size(1);
  auto Out = at::empty({M, N}, X.options().dtype(at::kFloat));
  if (M == 0 || N == 0) return Out;
  run_lt_gemm(X, Y, transX, transY, Out, true);
  return Out;
}

}  // namespace

TORCH_LIBRARY(bf16_attention, m) {
  m.def("rms_join_fwd_bf16(Tensor nodes_256, Tensor edges, Tensor weight, float eps) -> (Tensor, Tensor)",
        TORCH_FN(rms_join_fwd_bf16_op));
  m.def("rms_split_bwd_bf16in(Tensor grad_bf16, Tensor nodes_256, Tensor edges, Tensor weight, Tensor inv_rms, Tensor? edge_skip) -> (Tensor, Tensor, Tensor)",
        TORCH_FN(rms_split_bwd_bf16in_op));
  m.def("join_rows_cast_colsum_w256(Tensor a, Tensor b) -> (Tensor, Tensor)",
        TORCH_FN(join_rows_cast_colsum_w256_op));
  m.def("cast_f32_to_bf16_colsum(Tensor src) -> (Tensor, Tensor)",
        TORCH_FN(cast_f32_to_bf16_colsum_op));
  m.def("col_sum_bf16_to_fp32(Tensor src) -> Tensor",
        TORCH_FN(col_sum_bf16_to_fp32_op));
  m.def("cast_f32_to_bf16(Tensor src) -> Tensor",
        TORCH_FN(cast_f32_to_bf16_op));
  m.def("attn_fwd_bf16io(Tensor qkv_bf16, Tensor log_cutoff, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_gt128, int n_gt64, int n_gt32, int max_len_gt64) -> (Tensor, Tensor)",
        TORCH_FN(attn_fwd_bf16io_op));
  m.def("attn_b1_bf16io(Tensor grad_out_bf16, Tensor qkv_bf16, Tensor log_cutoff, Tensor stats, Tensor row_ptr, Tensor csr_edges, Tensor center_order, int n_nodes, int n_gt128, int n_gt64, int n_gt32, int max_len) -> Tensor",
        TORCH_FN(attn_b1_bf16io_op));
  m.def("bf16_gemm_bf16(Tensor X, Tensor Y, bool transX, bool transY) -> Tensor",
        TORCH_FN(bf16_gemm_bf16_op));
  m.def("bf16_gemm_f32(Tensor X, Tensor Y, bool transX, bool transY) -> Tensor",
        TORCH_FN(bf16_gemm_f32_op));
}
