#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <unordered_map>

namespace e113_lt {

inline bool tf32_enabled() {
  return at::globalContext().allowTF32CuBLAS();
}

inline bool ptr_aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__global__ __launch_bounds__(256) void lt_add_bias_1d_vec4_kernel(
    float4* __restrict__ out4,
    const float4* __restrict__ bias4,
    int vec_cols,
    int vec_mask,
    int64_t total4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total4) return;
  const int col = (vec_mask >= 0)
      ? static_cast<int>(idx & vec_mask)
      : static_cast<int>(idx % vec_cols);
  const float4 v = out4[idx];
  const float4 b = bias4[col];
  out4[idx] = make_float4(
      __fadd_rn(v.x, b.x), __fadd_rn(v.y, b.y),
      __fadd_rn(v.z, b.z), __fadd_rn(v.w, b.w));
}

enum class LtOpKind : uint8_t {
  kFwdPlain = 0,
  kFwdBias = 1,
  kBwdDx = 2,
  kBwdDwPlain = 3,
  kBwdDwBgradB = 4,
};

struct LtAlgoKey {
  int dev;
  uint8_t kind;
  uint8_t has_beta;
  int64_t m_bucket;
  int64_t n;
  int64_t k;
  int64_t ld_extra;

  bool operator==(const LtAlgoKey& o) const {
    return dev == o.dev && kind == o.kind && has_beta == o.has_beta &&
           m_bucket == o.m_bucket && n == o.n && k == o.k && ld_extra == o.ld_extra;
  }
};

struct LtAlgoKeyHash {
  size_t operator()(const LtAlgoKey& key) const noexcept {
    size_t h = static_cast<size_t>(key.dev) * 1315423911u;
    h ^= (static_cast<size_t>(key.kind) << 8) ^ (static_cast<size_t>(key.has_beta) << 16);
    h ^= static_cast<size_t>(key.m_bucket) * 2654435761u;
    h ^= (static_cast<size_t>(key.n) << 1) * 2246822519u;
    h ^= (static_cast<size_t>(key.k) << 2) * 3266489917u;
    h ^= static_cast<size_t>(key.ld_extra) * 668265263u;
    return h;
  }
};

struct CachedLtAlgo {
  cublasLtMatmulAlgo_t algo;
  size_t workspace_size;
  bool valid;
};

inline int64_t bucket_m(int64_t m) {
  if (m <= 4096) return (m + 255) & ~int64_t(255);
  return (m + 4095) & ~int64_t(4095);
}

inline std::unordered_map<LtAlgoKey, CachedLtAlgo, LtAlgoKeyHash>& thread_algo_cache() {
  thread_local std::unordered_map<LtAlgoKey, CachedLtAlgo, LtAlgoKeyHash> cache;
  return cache;
}

constexpr size_t kMaxLtWorkspaceBytes = 32 * 1024 * 1024;

inline bool resolve_lt_algo(
    cublasLtHandle_t ltHandle,
    const LtAlgoKey& key,
    cublasLtMatmulDesc_t opDesc,
    cublasLtMatrixLayout_t aDesc,
    cublasLtMatrixLayout_t bDesc,
    cublasLtMatrixLayout_t cDesc,
    cublasLtMatrixLayout_t dDesc,
    cublasLtMatmulAlgo_t& out_algo,
    size_t& out_ws_bytes) {
  auto& cache = thread_algo_cache();
  auto it = cache.find(key);
  if (it != cache.end() && it->second.valid) {
    cublasLtMatmulHeuristicResult_t checkRes = {};
    if (cublasLtMatmulAlgoCheck(
            ltHandle, opDesc, aDesc, bDesc, cDesc, dDesc,
            &it->second.algo, &checkRes) == CUBLAS_STATUS_SUCCESS &&
        checkRes.state == CUBLAS_STATUS_SUCCESS &&
        checkRes.workspaceSize <= kMaxLtWorkspaceBytes) {
      out_algo = it->second.algo;
      out_ws_bytes = checkRes.workspaceSize;
      return true;
    }
  }

  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  size_t max_ws = kMaxLtWorkspaceBytes;
  cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

  cublasLtMatmulHeuristicResult_t heuristic = {};
  int returned = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      ltHandle, opDesc, aDesc, bDesc, cDesc, dDesc, pref, 1, &heuristic, &returned);
  cublasLtMatmulPreferenceDestroy(pref);

  if (st != CUBLAS_STATUS_SUCCESS || returned <= 0 || heuristic.state != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cache[key] = CachedLtAlgo{heuristic.algo, heuristic.workspaceSize, true};
  out_algo = heuristic.algo;
  out_ws_bytes = heuristic.workspaceSize;
  return true;
}

// Forward: out[M, N] = tf32(x[M, K]) @ tf32(w[N, K])^T (+ bias[N]) (+ skip[M, N])
// Supports w with stride(1) == 1 and stride(0) == w_ld >= K (w_ld % 4 == 0).
inline bool lt_linear_fwd_out_impl(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& skip_opt,
    at::Tensor& out) {
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  const int64_t w_ld = w.stride(0);
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool has_skip = skip_opt.has_value() && skip_opt->defined();

  if (M <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0 || (w_ld & 3) != 0 || w.stride(1) != 1) {
    return false;
  }
  if (!x.is_contiguous() || !out.is_contiguous() || (has_bias && !bias_opt->is_contiguous()) ||
      (has_skip && !skip_opt->is_contiguous())) {
    return false;
  }
  const float* x_ptr = x.const_data_ptr<float>();
  const float* w_ptr = w.const_data_ptr<float>();
  float* out_ptr = out.data_ptr<float>();
  const float* b_ptr = has_bias ? bias_opt->const_data_ptr<float>() : nullptr;
  const float* s_ptr = has_skip ? skip_opt->const_data_ptr<float>() : out_ptr;

  if (!ptr_aligned16(x_ptr) || !ptr_aligned16(w_ptr) || !ptr_aligned16(out_ptr) ||
      (has_bias && !ptr_aligned16(b_ptr)) || (has_skip && !ptr_aligned16(s_ptr))) {
    return false;
  }

  // On SM120, cublasLt fuses beta=1.0f (C != D) inside CUTLASS Kernel2 when epilogue is DEFAULT,
  // and fuses EPILOGUE_BIAS inside Kernel2 when beta=0.0f, but falls back to a slow unvectorized
  // separate globalKernel when BOTH EPILOGUE_BIAS and beta=1.0f (C != D) are requested.
  if (has_bias && has_skip) {
    if (!lt_linear_fwd_out_impl(x, w, c10::nullopt, skip_opt, out)) {
      return false;
    }
    const int vec_cols = static_cast<int>(N >> 2);
    const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
    const int64_t total4 = M * vec_cols;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    lt_add_bias_1d_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<float4*>(out_ptr),
        reinterpret_cast<const float4*>(b_ptr),
        vec_cols, vec_mask, total4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }

  const c10::cuda::CUDAGuard guard(x.device());
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

  cublasLtMatmulDesc_t opDesc = nullptr;
  if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t transA = CUBLAS_OP_T;
  cublasOperation_t transB = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  if (has_bias) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const void* vp = b_ptr;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &vp, sizeof(vp));
  }

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_32F, K, N, w_ld);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_32F, K, M, K);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, N, M, N);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, N, M, N);

  LtAlgoKey key{
      x.get_device(),
      static_cast<uint8_t>(has_bias ? LtOpKind::kFwdBias : LtOpKind::kFwdPlain),
      static_cast<uint8_t>(has_skip ? 1 : 0),
      bucket_m(M), N, K, w_ld};
  cublasLtMatmulAlgo_t algo = {};
  size_t ws_bytes = 0;
  bool ok = resolve_lt_algo(ltHandle, key, opDesc, aDesc, bDesc, cDesc, dDesc, algo, ws_bytes);
  if (ok) {
    at::Tensor ws;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0) {
      ws = at::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
      ws_ptr = ws.data_ptr();
    }
    const float alpha = 1.0f;
    const float beta = has_skip ? 1.0f : 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        ltHandle, opDesc, &alpha,
        w_ptr, aDesc,
        x_ptr, bDesc,
        &beta,
        s_ptr, cDesc,
        out_ptr, dDesc,
        &algo, ws_ptr, ws_bytes, stream);
    ok = (st == CUBLAS_STATUS_SUCCESS);
  }

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  return ok;
}

inline at::Tensor lt_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias_opt = c10::nullopt,
    const c10::optional<at::Tensor>& skip_opt = c10::nullopt) {
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool has_skip = skip_opt.has_value() && skip_opt->defined();
  if (tf32_enabled()) {
    auto out = at::empty({x.size(0), w.size(0)}, x.options());
    if (lt_linear_fwd_out_impl(x, w, bias_opt, skip_opt, out)) {
      return out;
    }
  }
  at::Tensor y = has_bias ? at::addmm(*bias_opt, x, w.t()) : at::mm(x, w.t());
  if (has_skip) {
    y.add_(*skip_opt);
  }
  return y;
}

// Backward dX: dx[M, K] = tf32(dy[M, N]) @ tf32(w[N, K]) (+ dx_skip[M, K]), zero-copy C != D!
// Row-major dx[M, K] = dy[M, N] @ w[N, K] -> Col-major dx_col[K, M] = w_col[K, N] @ dy_col[N, M]
// (transA = OP_N on w_col[K, N] with ld = w_ld, transB = OP_N on dy_col[N, M] with ld = N)
inline at::Tensor lt_linear_bwd_dx(
    const at::Tensor& dy,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& dx_skip_opt = c10::nullopt) {
  const bool has_skip = dx_skip_opt.has_value() && dx_skip_opt->defined();
  if (tf32_enabled()) {
    const int64_t M = dy.size(0);
    const int64_t N = dy.size(1);
    const int64_t K = w.size(1);
    const int64_t w_ld = w.stride(0);
    if (M > 0 && N > 0 && K > 0 && (N & 3) == 0 && (K & 3) == 0 && (w_ld & 3) == 0 &&
        w.stride(1) == 1 && dy.is_contiguous() && (!has_skip || dx_skip_opt->is_contiguous())) {
      auto out = at::empty({M, K}, dy.options());
      const float* dy_ptr = dy.const_data_ptr<float>();
      const float* w_ptr = w.const_data_ptr<float>();
      float* out_ptr = out.data_ptr<float>();
      const float* s_ptr = has_skip ? dx_skip_opt->const_data_ptr<float>() : out_ptr;
      if (ptr_aligned16(dy_ptr) && ptr_aligned16(w_ptr) && ptr_aligned16(out_ptr) && ptr_aligned16(s_ptr)) {
        const c10::cuda::CUDAGuard guard(dy.device());
        cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dy.get_device()).stream();
        cublasLtMatmulDesc_t opDesc = nullptr;
        if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
          cublasOperation_t transA = CUBLAS_OP_N;
          cublasOperation_t transB = CUBLAS_OP_N;
          cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
          cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

          cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
          cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_32F, K, N, w_ld);
          cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_32F, N, M, N);
          cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, K, M, K);
          cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, K, M, K);

          LtAlgoKey key{
              dy.get_device(),
              static_cast<uint8_t>(LtOpKind::kBwdDx),
              static_cast<uint8_t>(has_skip ? 1 : 0),
              bucket_m(M), N, K, w_ld};
          cublasLtMatmulAlgo_t algo = {};
          size_t ws_bytes = 0;
          bool ok = resolve_lt_algo(ltHandle, key, opDesc, aDesc, bDesc, cDesc, dDesc, algo, ws_bytes);
          if (ok) {
            at::Tensor ws;
            void* ws_ptr = nullptr;
            if (ws_bytes > 0) {
              ws = at::empty({static_cast<int64_t>(ws_bytes)}, dy.options().dtype(at::kByte));
              ws_ptr = ws.data_ptr();
            }
            const float alpha = 1.0f;
            const float beta = has_skip ? 1.0f : 0.0f;
            ok = (cublasLtMatmul(
                      ltHandle, opDesc, &alpha,
                      w_ptr, aDesc,
                      dy_ptr, bDesc,
                      &beta,
                      s_ptr, cDesc,
                      out_ptr, dDesc,
                      &algo, ws_ptr, ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
          }
          cublasLtMatrixLayoutDestroy(dDesc);
          cublasLtMatrixLayoutDestroy(cDesc);
          cublasLtMatrixLayoutDestroy(bDesc);
          cublasLtMatrixLayoutDestroy(aDesc);
          cublasLtMatmulDescDestroy(opDesc);
          if (ok) return out;
        }
      }
    }
  }
  return has_skip ? at::addmm(*dx_skip_opt, dy, w) : at::mm(dy, w);
}

// Backward dW + optional fused BGRADB dbias:
// dw_out[N, K] = tf32(dy[M, N])^T @ tf32(x[M, K]), db_out[N] = sum_m dy[m, N]
// Supports dw_out with stride(1) == 1 and stride(0) == dw_ld >= K (dw_ld % 4 == 0).
inline bool lt_linear_bwd_dw_db_out_impl(
    const at::Tensor& dy,
    const at::Tensor& x,
    at::Tensor& dw_out,
    at::Tensor* db_out_ptr) {
  const int64_t M = dy.size(0);
  const int64_t N = dy.size(1);
  const int64_t K = x.size(1);
  const int64_t dw_ld = dw_out.stride(0);
  const bool fuse_db = (db_out_ptr != nullptr);

  if (M <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0 || (dw_ld & 3) != 0 || dw_out.stride(1) != 1) {
    return false;
  }
  if (!dy.is_contiguous() || !x.is_contiguous() || (fuse_db && !db_out_ptr->is_contiguous())) {
    return false;
  }
  const float* dy_ptr = dy.const_data_ptr<float>();
  const float* x_ptr = x.const_data_ptr<float>();
  float* dw_ptr = dw_out.data_ptr<float>();
  float* db_ptr = fuse_db ? db_out_ptr->data_ptr<float>() : nullptr;

  if (!ptr_aligned16(dy_ptr) || !ptr_aligned16(x_ptr) || !ptr_aligned16(dw_ptr) ||
      (fuse_db && !ptr_aligned16(db_ptr))) {
    return false;
  }

  const c10::cuda::CUDAGuard guard(dy.device());
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dy.get_device()).stream();

  cublasLtMatmulDesc_t opDesc = nullptr;
  if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t transA = CUBLAS_OP_N;  // x_col [K, M]
  cublasOperation_t transB = CUBLAS_OP_T;  // dy_col [N, M] -> op(B) [M, N]
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  if (fuse_db) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BGRADB;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    void* vp = db_ptr;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &vp, sizeof(vp));
  }

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_32F, K, M, K);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_32F, N, M, N);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, K, N, dw_ld);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, K, N, dw_ld);

  LtAlgoKey key{
      dy.get_device(),
      static_cast<uint8_t>(fuse_db ? LtOpKind::kBwdDwBgradB : LtOpKind::kBwdDwPlain),
      0, bucket_m(M), N, K, dw_ld};
  cublasLtMatmulAlgo_t algo = {};
  size_t ws_bytes = 0;
  bool ok = resolve_lt_algo(ltHandle, key, opDesc, aDesc, bDesc, cDesc, dDesc, algo, ws_bytes);
  if (ok) {
    at::Tensor ws;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0) {
      ws = at::empty({static_cast<int64_t>(ws_bytes)}, dy.options().dtype(at::kByte));
      ws_ptr = ws.data_ptr();
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    ok = (cublasLtMatmul(
              ltHandle, opDesc, &alpha,
              x_ptr, aDesc,
              dy_ptr, bDesc,
              &beta,
              dw_ptr, cDesc,
              dw_ptr, dDesc,
              &algo, ws_ptr, ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
  }

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  return ok;
}

template <typename ColSumFn>
inline std::tuple<at::Tensor, at::Tensor> lt_linear_bwd_dw_db(
    const at::Tensor& dy,
    const at::Tensor& x,
    bool need_w,
    bool need_b,
    ColSumFn&& fallback_col_sum) {
  if (!need_w && !need_b) {
    return {at::Tensor(), at::Tensor()};
  }
  // On SM120, CUBLASLT_EPILOGUE_BGRADB launches a slow separate globalKernelBgradAB_v2
  // and forces a slower GEMM tile. Always run pure CUTLASS Kernel2 (nullptr db) and use
  // our 1,790 GB/s float4 deterministic column-sum kernel for db!
  if (tf32_enabled() && need_w) {
    auto dw = at::empty({dy.size(1), x.size(1)}, dy.options());
    if (lt_linear_bwd_dw_db_out_impl(dy, x, dw, nullptr)) {
      at::Tensor db = need_b ? fallback_col_sum(dy) : at::Tensor();
      return {dw, db};
    }
  }
  at::Tensor dw = need_w ? at::mm(dy.t(), x) : at::Tensor();
  at::Tensor db = need_b ? fallback_col_sum(dy) : at::Tensor();
  return {dw, db};
}

}  // namespace e113_lt
