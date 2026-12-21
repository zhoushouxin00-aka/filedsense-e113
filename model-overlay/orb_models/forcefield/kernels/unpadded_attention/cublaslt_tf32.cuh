#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/functional.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"

#include "sm120_fused_linear_tf32.cuh"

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
  kFp32FwdPlain = 20,
  kFp32FwdBias = 21,
  kFp32BwdDx = 22,
  kFp32BwdDwPlain = 23,
  kFp32BwdDwBgradB = 24,
  kFp16FwdFp32DevPtr = 30,
  kFp16BwdDxFp32DevPtr = 31,
  kFp16BwdDwFp32DevPtr = 32,
  kFp16FwdFp16DevPtr = 33,
  kFp16BwdDxFp16DevPtr = 34,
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

inline std::mutex& global_algo_cache_mutex() {
  static std::mutex mtx;
  return mtx;
}

inline std::unordered_map<LtAlgoKey, CachedLtAlgo, LtAlgoKeyHash>& global_algo_cache() {
  static std::unordered_map<LtAlgoKey, CachedLtAlgo, LtAlgoKeyHash> cache;
  return cache;
}

inline bool lt_autotune_enabled() {
  static const int flag = []() {
    const char* env = std::getenv("E113_LT_AUTOTUNE");
    return (env != nullptr && env[0] == '1') ? 1 : 0;
  }();
  return flag != 0;
}

constexpr size_t kMaxLtWorkspaceBytes = 32 * 1024 * 1024;

// Forward declaration of persistent per-device, per-stream workspace helper
inline void* get_lt_workspace_ptr(int dev, size_t ws_bytes, cudaStream_t stream, at::Tensor& fallback_ws);
inline void* get_lt_workspace_ptr(int dev, size_t ws_bytes, at::Tensor& fallback_ws);

inline bool resolve_lt_algo(
    int dev,
    cublasLtHandle_t ltHandle,
    const LtAlgoKey& key,
    cublasLtMatmulDesc_t opDesc,
    const void* alpha,
    const void* A,
    cublasLtMatrixLayout_t aDesc,
    const void* B,
    cublasLtMatrixLayout_t bDesc,
    const void* beta,
    cublasLtMatrixLayout_t cDesc,
    cublasLtMatrixLayout_t dDesc,
    cudaStream_t stream,
    cublasLtMatmulAlgo_t& out_algo,
    size_t& out_ws_bytes,
    bool force_heuristic = false) {
  auto& tcache = thread_algo_cache();
  if (!force_heuristic) {
    auto it = tcache.find(key);
    if (it != tcache.end() && it->second.valid) {
      out_algo = it->second.algo;
      out_ws_bytes = it->second.workspace_size;
      return true;
    }
    std::lock_guard<std::mutex> lk(global_algo_cache_mutex());
    auto git = global_algo_cache().find(key);
    if (git != global_algo_cache().end() && git->second.valid) {
      tcache[key] = git->second;
      out_algo = git->second.algo;
      out_ws_bytes = git->second.workspace_size;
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

  constexpr int kReqHeuristics = 48;
  cublasLtMatmulHeuristicResult_t heuristics[kReqHeuristics];
  int returned = 0;
  const int req_cnt = (!force_heuristic && key.kind <= 3 && lt_autotune_enabled()) ? kReqHeuristics : 1;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
      ltHandle, opDesc, aDesc, bDesc, cDesc, dDesc, pref, req_cnt, heuristics, &returned);
  cublasLtMatmulPreferenceDestroy(pref);

  if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
    return false;
  }

  int first_valid = -1;
  for (int i = 0; i < returned; ++i) {
    if (heuristics[i].state == CUBLAS_STATUS_SUCCESS && heuristics[i].workspaceSize <= kMaxLtWorkspaceBytes) {
      first_valid = i;
      break;
    }
  }
  if (first_valid < 0) {
    return false;
  }

  cublasLtMatmulAlgo_t best_algo = heuristics[first_valid].algo;
  size_t best_ws = heuristics[first_valid].workspaceSize;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool can_tune = !force_heuristic && key.kind <= 3 && lt_autotune_enabled() &&
                        A != nullptr && B != nullptr &&
                        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                        (cap_status == cudaStreamCaptureStatusNone);

  if (can_tune) {
    struct CandEntry {
      cublasLtMatmulAlgo_t algo;
      size_t ws;
    };
    std::vector<CandEntry> cands;
    cands.reserve(80);
    auto push_unique = [&](const cublasLtMatmulAlgo_t& a, size_t ws) {
      for (const auto& e : cands) {
        if (std::memcmp(&e.algo, &a, sizeof(cublasLtMatmulAlgo_t)) == 0) return;
      }
      cands.push_back(CandEntry{a, ws});
    };

    for (int i = 0; i < returned; ++i) {
      if (heuristics[i].state == CUBLAS_STATUS_SUCCESS && heuristics[i].workspaceSize <= kMaxLtWorkspaceBytes) {
        push_unique(heuristics[i].algo, heuristics[i].workspaceSize);
      }
    }

    // Sweep SM120 (110-SM) wave-aligned Split-K counts across top base tiles
    constexpr int kSplitKs[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 14};
    const int base_limit = std::min<int>(returned, 8);
    for (int i = 0; i < base_limit; ++i) {
      if (heuristics[i].state != CUBLAS_STATUS_SUCCESS) continue;
      for (int sk : kSplitKs) {
        cublasLtMatmulAlgo_t cand = heuristics[i].algo;
        if (cublasLtMatmulAlgoConfigSetAttribute(
                &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) != CUBLAS_STATUS_SUCCESS) {
          continue;
        }
        cublasLtMatmulHeuristicResult_t chk = {};
        if (cublasLtMatmulAlgoCheck(
                ltHandle, opDesc, aDesc, bDesc, cDesc, dDesc, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= kMaxLtWorkspaceBytes) {
          push_unique(cand, chk.workspaceSize);
        }
      }
    }

    if (cands.size() > 1) {
      uint64_t rows_d = 0, cols_d = 0;
      int64_t ld_d = 0;
      size_t sz = 0;
      if (cublasLtMatrixLayoutGetAttribute(dDesc, CUBLASLT_MATRIX_LAYOUT_ROWS, &rows_d, sizeof(rows_d), &sz) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutGetAttribute(dDesc, CUBLASLT_MATRIX_LAYOUT_COLS, &cols_d, sizeof(cols_d), &sz) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutGetAttribute(dDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld_d, sizeof(ld_d), &sz) == CUBLAS_STATUS_SUCCESS &&
          rows_d > 0 && cols_d > 0 && ld_d >= static_cast<int64_t>(rows_d)) {
        const c10::cuda::CUDAGuard guard(dev);
        const int64_t scratch_elems = std::max<int64_t>(4096, static_cast<int64_t>(cols_d) * ld_d);
        at::Tensor tune_cd = at::zeros(
            {scratch_elems}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
        float* tune_ptr = tune_cd.data_ptr<float>();
        at::Tensor fallback_ws;
        void* ws_base = get_lt_workspace_ptr(dev, kMaxLtWorkspaceBytes, stream, fallback_ws);

        cudaEvent_t ev_s = nullptr, ev_e = nullptr;
        if (cudaEventCreate(&ev_s) == cudaSuccess && cudaEventCreate(&ev_e) == cudaSuccess) {
          float best_ms = 1.0e30f;
          constexpr int kTimedIters = 3;
          for (const auto& c : cands) {
            void* c_ws = (c.ws > 0) ? ws_base : nullptr;
            if (cublasLtMatmul(
                    ltHandle, opDesc, alpha, A, aDesc, B, bDesc, beta,
                    tune_ptr, cDesc, tune_ptr, dDesc, &c.algo, c_ws, c.ws, stream) != CUBLAS_STATUS_SUCCESS) {
              continue;
            }
            cudaEventRecord(ev_s, stream);
            bool ok = true;
            for (int it = 0; it < kTimedIters; ++it) {
              if (cublasLtMatmul(
                      ltHandle, opDesc, alpha, A, aDesc, B, bDesc, beta,
                      tune_ptr, cDesc, tune_ptr, dDesc, &c.algo, c_ws, c.ws, stream) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
              }
            }
            if (!ok) continue;
            cudaEventRecord(ev_e, stream);
            if (cudaEventSynchronize(ev_e) == cudaSuccess) {
              float ms = 0.0f;
              if (cudaEventElapsedTime(&ms, ev_s, ev_e) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                best_algo = c.algo;
                best_ws = c.ws;
              }
            }
          }
        }
        if (ev_s != nullptr) cudaEventDestroy(ev_s);
        if (ev_e != nullptr) cudaEventDestroy(ev_e);
      }
    }
  }

  const CachedLtAlgo entry{best_algo, best_ws, true};
  tcache[key] = entry;
  {
    std::lock_guard<std::mutex> lk(global_algo_cache_mutex());
    global_algo_cache()[key] = entry;
  }
  out_algo = best_algo;
  out_ws_bytes = best_ws;
  return true;
}

__device__ __forceinline__ void f4_atomic_add(float* __restrict__ dst, int c4, float4 v) {
  float* p = dst + (c4 << 2);
  atomicAdd(p + 0, v.x);
  atomicAdd(p + 1, v.y);
  atomicAdd(p + 2, v.z);
  atomicAdd(p + 3, v.w);
}

inline bool launch_lt_with_cached_algo(
    int dev,
    cublasLtHandle_t ltHandle,
    const LtAlgoKey& key,
    cublasLtMatmulDesc_t opDesc,
    const void* alpha,
    const void* A,
    cublasLtMatrixLayout_t aDesc,
    const void* B,
    cublasLtMatrixLayout_t bDesc,
    const void* beta,
    const void* C,
    cublasLtMatrixLayout_t cDesc,
    void* D,
    cublasLtMatrixLayout_t dDesc,
    cudaStream_t stream) {
  cublasLtMatmulAlgo_t algo = {};
  size_t ws_bytes = 0;
  if (!resolve_lt_algo(dev, ltHandle, key, opDesc, alpha, A, aDesc, B, bDesc, beta, cDesc, dDesc, stream, algo, ws_bytes, false)) {
    return false;
  }
  at::Tensor fallback_ws;
  void* ws_ptr = (ws_bytes > 0) ? get_lt_workspace_ptr(dev, ws_bytes, stream, fallback_ws) : nullptr;
  cublasStatus_t st = cublasLtMatmul(
      ltHandle, opDesc, alpha, A, aDesc, B, bDesc, beta, C, cDesc, D, dDesc,
      &algo, ws_ptr, ws_bytes, stream);
  if (st == CUBLAS_STATUS_SUCCESS) return true;
  if (!resolve_lt_algo(dev, ltHandle, key, opDesc, alpha, A, aDesc, B, bDesc, beta, cDesc, dDesc, stream, algo, ws_bytes, true)) {
    return false;
  }
  ws_ptr = (ws_bytes > 0) ? get_lt_workspace_ptr(dev, ws_bytes, stream, fallback_ws) : nullptr;
  return cublasLtMatmul(
             ltHandle, opDesc, alpha, A, aDesc, B, bDesc, beta, C, cDesc, D, dDesc,
             &algo, ws_ptr, ws_bytes, stream) == CUBLAS_STATUS_SUCCESS;
}

// =============================================================================
// 1. Preserved 4-Byte TF32 & Strict-FP32 cuBLASLt Primitives (MK1 & FP32)
// =============================================================================
inline bool lt_linear_fwd_out_impl(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& skip_opt,
    at::Tensor& out,
    bool strict_fp32 = false) {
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

  if (has_bias && has_skip) {
    if (!strict_fp32 && M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX && w_ld <= INT32_MAX) {
      const int dev = x.get_device();
      const c10::cuda::CUDAGuard guard(dev);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
      at::Tensor fallback_ws;
      void* ws_ptr = get_lt_workspace_ptr(dev, kMaxLtWorkspaceBytes, stream, fallback_ws);
      if (e113_fused_tf32::cutlass_tf32_bias_skip_fwd(
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              x_ptr, K, w_ptr, w_ld, b_ptr, s_ptr, out_ptr,
              ws_ptr, kMaxLtWorkspaceBytes, stream)) {
        return true;
      }
    }
    if (!lt_linear_fwd_out_impl(x, w, c10::nullopt, skip_opt, out, strict_fp32)) {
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

  const int dev = x.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  cublasLtMatmulDescOpaque_t opDescStorage = {};
  cublasLtMatmulDesc_t opDesc = &opDescStorage;
  const cublasComputeType_t ctype = strict_fp32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
  if (cublasLtMatmulDescInit(opDesc, ctype, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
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

  cublasLtMatrixLayoutOpaque_t aStorage = {}, bStorage = {}, cStorage = {}, dStorage = {};
  cublasLtMatrixLayout_t aDesc = &aStorage, bDesc = &bStorage, cDesc = &cStorage, dDesc = &dStorage;
  cublasLtMatrixLayoutInit(aDesc, CUDA_R_32F, K, N, w_ld);
  cublasLtMatrixLayoutInit(bDesc, CUDA_R_32F, K, M, K);
  cublasLtMatrixLayoutInit(cDesc, CUDA_R_32F, N, M, N);
  cublasLtMatrixLayoutInit(dDesc, CUDA_R_32F, N, M, N);

  const uint8_t kind = strict_fp32
      ? static_cast<uint8_t>(has_bias ? LtOpKind::kFp32FwdBias : LtOpKind::kFp32FwdPlain)
      : static_cast<uint8_t>(has_bias ? LtOpKind::kFwdBias : LtOpKind::kFwdPlain);
  LtAlgoKey key{dev, kind, static_cast<uint8_t>(has_skip ? 1 : 0), bucket_m(M), N, K, w_ld};
  const float alpha = 1.0f;
  const float beta = has_skip ? 1.0f : 0.0f;
  return launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, &alpha, w_ptr, aDesc, x_ptr, bDesc, &beta, s_ptr, cDesc, out_ptr, dDesc, stream);
}

inline at::Tensor lt_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias_opt = c10::nullopt,
    const c10::optional<at::Tensor>& skip_opt = c10::nullopt,
    bool strict_fp32 = false) {
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool has_skip = skip_opt.has_value() && skip_opt->defined();
  if (strict_fp32 || tf32_enabled()) {
    auto out = at::empty({x.size(0), w.size(0)}, x.options());
    if (lt_linear_fwd_out_impl(x, w, bias_opt, skip_opt, out, strict_fp32)) {
      return out;
    }
  }
  const bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(false);
  at::Tensor y = has_bias ? at::addmm(*bias_opt, x, w.t()) : at::mm(x, w.t());
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
  if (has_skip) {
    y.add_(*skip_opt);
  }
  return y;
}

inline at::Tensor lt_linear_bwd_dx(
    const at::Tensor& dy,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& dx_skip_opt = c10::nullopt,
    bool strict_fp32 = false) {
  const bool has_skip = dx_skip_opt.has_value() && dx_skip_opt->defined();
  if (strict_fp32 || tf32_enabled()) {
    const int64_t M = dy.size(0);
    const int64_t N = dy.size(1);
    const int64_t K = w.size(1);
    const int64_t w_ld = w.stride(0);
    const int64_t dy_ld = dy.stride(0);
    if (M > 0 && N > 0 && K > 0 && (N & 3) == 0 && (K & 3) == 0 && (w_ld & 3) == 0 &&
        w.stride(1) == 1 && dy.stride(1) == 1 && dy_ld >= N && (dy_ld & 3) == 0 &&
        (!has_skip || dx_skip_opt->is_contiguous())) {
      auto out = at::empty({M, K}, dy.options());
      const float* dy_ptr = dy.const_data_ptr<float>();
      const float* w_ptr = w.const_data_ptr<float>();
      float* out_ptr = out.data_ptr<float>();
      const float* s_ptr = has_skip ? dx_skip_opt->const_data_ptr<float>() : out_ptr;
      if (ptr_aligned16(dy_ptr) && ptr_aligned16(w_ptr) && ptr_aligned16(out_ptr) && ptr_aligned16(s_ptr)) {
        const int dev = dy.get_device();
        const c10::cuda::CUDAGuard guard(dev);
        cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
        cublasLtMatmulDescOpaque_t opDescStorage = {};
        cublasLtMatmulDesc_t opDesc = &opDescStorage;
        const cublasComputeType_t ctype = strict_fp32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
        if (cublasLtMatmulDescInit(opDesc, ctype, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
          cublasOperation_t transA = CUBLAS_OP_N;
          cublasOperation_t transB = CUBLAS_OP_N;
          cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
          cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

          cublasLtMatrixLayoutOpaque_t aStorage = {}, bStorage = {}, cStorage = {}, dStorage = {};
          cublasLtMatrixLayout_t aDesc = &aStorage, bDesc = &bStorage, cDesc = &cStorage, dDesc = &dStorage;
          cublasLtMatrixLayoutInit(aDesc, CUDA_R_32F, K, N, w_ld);
          cublasLtMatrixLayoutInit(bDesc, CUDA_R_32F, N, M, dy_ld);
          cublasLtMatrixLayoutInit(cDesc, CUDA_R_32F, K, M, K);
          cublasLtMatrixLayoutInit(dDesc, CUDA_R_32F, K, M, K);

          const int64_t ld_key = w_ld ^ ((dy_ld == N) ? 0 : (dy_ld << 20));
          LtAlgoKey key{
              dev,
              static_cast<uint8_t>(strict_fp32 ? LtOpKind::kFp32BwdDx : LtOpKind::kBwdDx),
              static_cast<uint8_t>(has_skip ? 1 : 0),
              bucket_m(M), N, K, ld_key};
          const float alpha = 1.0f;
          const float beta = has_skip ? 1.0f : 0.0f;
          if (launch_lt_with_cached_algo(
                  dev, ltHandle, key, opDesc, &alpha, w_ptr, aDesc, dy_ptr, bDesc, &beta, s_ptr, cDesc, out_ptr, dDesc, stream)) {
            return out;
          }
        }
      }
    }
  }
  const bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(false);
  at::Tensor res = has_skip ? at::addmm(*dx_skip_opt, dy, w) : at::mm(dy, w);
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
  return res;
}

inline bool lt_linear_bwd_dw_db_out_impl(
    const at::Tensor& dy,
    const at::Tensor& x,
    at::Tensor& dw_out,
    at::Tensor* db_out_ptr,
    bool accumulate = false,
    bool strict_fp32 = false) {
  const int64_t M = dy.size(0);
  const int64_t N = dy.size(1);
  const int64_t K = x.size(1);
  const int64_t dw_ld = dw_out.stride(0);
  const int64_t dy_ld = dy.stride(0);
  const int64_t x_ld = x.stride(0);
  const bool fuse_db = (db_out_ptr != nullptr);

  if (M <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0 || (dw_ld & 3) != 0 || dw_out.stride(1) != 1) {
    return false;
  }
  if (dy.stride(1) != 1 || dy_ld < N || (dy_ld & 3) != 0 ||
      x.stride(1) != 1 || x_ld < K || (x_ld & 3) != 0 ||
      (fuse_db && !db_out_ptr->is_contiguous())) {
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

  const int dev = dy.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  cublasLtMatmulDescOpaque_t opDescStorage = {};
  cublasLtMatmulDesc_t opDesc = &opDescStorage;
  const cublasComputeType_t ctype = strict_fp32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
  if (cublasLtMatmulDescInit(opDesc, ctype, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t transA = CUBLAS_OP_N;
  cublasOperation_t transB = CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  if (fuse_db) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BGRADB;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    void* vp = db_ptr;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &vp, sizeof(vp));
  }

  cublasLtMatrixLayoutOpaque_t aStorage = {}, bStorage = {}, cStorage = {}, dStorage = {};
  cublasLtMatrixLayout_t aDesc = &aStorage, bDesc = &bStorage, cDesc = &cStorage, dDesc = &dStorage;
  cublasLtMatrixLayoutInit(aDesc, CUDA_R_32F, K, M, x_ld);
  cublasLtMatrixLayoutInit(bDesc, CUDA_R_32F, N, M, dy_ld);
  cublasLtMatrixLayoutInit(cDesc, CUDA_R_32F, K, N, dw_ld);
  cublasLtMatrixLayoutInit(dDesc, CUDA_R_32F, K, N, dw_ld);

  const uint8_t dw_kind = strict_fp32
      ? static_cast<uint8_t>(fuse_db ? LtOpKind::kFp32BwdDwBgradB : LtOpKind::kFp32BwdDwPlain)
      : static_cast<uint8_t>(fuse_db ? LtOpKind::kBwdDwBgradB : LtOpKind::kBwdDwPlain);
  const int64_t ld_key = dw_ld ^ ((dy_ld == N) ? 0 : (dy_ld << 18)) ^ ((x_ld == K) ? 0 : (x_ld << 36));
  LtAlgoKey key{dev, dw_kind, static_cast<uint8_t>(accumulate ? 1 : 0), bucket_m(M), N, K, ld_key};
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  return launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, &alpha, x_ptr, aDesc, dy_ptr, bDesc, &beta, dw_ptr, cDesc, dw_ptr, dDesc, stream);
}

inline at::Tensor lt_linear_bwd_dw_accum(
    const at::Tensor& dy,
    const at::Tensor& x,
    at::Tensor dw_accum,
    bool strict_fp32 = false) {
  const bool has_acc = dw_accum.defined() && dw_accum.numel() > 0;
  at::Tensor out = has_acc ? dw_accum : at::empty({dy.size(1), x.size(1)}, dy.options());
  if (strict_fp32 || tf32_enabled()) {
    if (lt_linear_bwd_dw_db_out_impl(dy, x, out, nullptr, /*accumulate=*/has_acc, strict_fp32)) {
      return out;
    }
  }
  const bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(false);
  if (has_acc) {
    out.addmm_(dy.t(), x);
  } else {
    out = at::mm(dy.t(), x);
  }
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
  return out;
}

inline at::Tensor lt_rms_bwd_dw(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    at::Tensor dw_accum = at::Tensor()) {
  if (dy.size(0) == 0) {
    return (dw_accum.defined() && dw_accum.numel() > 0)
        ? dw_accum
        : at::zeros({dy.size(1), x.size(1)}, dy.options());
  }
  auto xn = e113_fused_tf32::rms_materialize_ephemeral(x, inv_rms, gamma);
  return lt_linear_bwd_dw_accum(dy, xn, dw_accum);
}

inline at::Tensor lt_rms_join_bwd_dw(
    const at::Tensor& dy,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    int64_t rows_override = -1,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t M = (rows_override >= 0) ? rows_override : (n_nodes + edges.size(0));
  if (M == 0) {
    return (dw_accum.defined() && dw_accum.numel() > 0)
        ? dw_accum
        : at::zeros({dy.size(1), 256}, dy.options());
  }
  if (rows_override > 0 && rows_override == n_nodes) {
    auto xn_n = e113_fused_tf32::rms_materialize_ephemeral(
        nodes_256, inv_rms.narrow(0, 0, n_nodes), gamma);
    return lt_linear_bwd_dw_accum(dy, xn_n, dw_accum);
  }
  auto xn = e113_fused_tf32::rms_join_materialize_ephemeral(nodes_256, edges, inv_rms, gamma);
  auto xn_view = (rows_override >= 0 && rows_override < xn.size(0)) ? xn.narrow(0, 0, rows_override) : xn;
  return lt_linear_bwd_dw_accum(dy, xn_view, dw_accum);
}

inline at::Tensor lt_silu_bwd_dw(
    const at::Tensor& dy,
    const at::Tensor& pre,
    at::Tensor dw_accum = at::Tensor()) {
  if (dy.size(0) == 0) {
    return (dw_accum.defined() && dw_accum.numel() > 0)
        ? dw_accum
        : at::zeros({dy.size(1), pre.size(1)}, dy.options());
  }
  auto hid = e113_fused_tf32::silu_materialize_ephemeral(pre);
  return lt_linear_bwd_dw_accum(dy, hid, dw_accum);
}

inline at::Tensor lt_dual_pair_bwd_dw(
    const at::Tensor& dy0,
    const at::Tensor& x0,
    const at::Tensor& dy1,
    const at::Tensor& x1,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t m0 = (dy0.defined() && x0.defined()) ? dy0.size(0) : 0;
  const int64_t m1 = (dy1.defined() && x1.defined()) ? dy1.size(0) : 0;
  if (m0 == 0 && m1 == 0) {
    const auto& ref = dy0.defined() ? dy0 : dy1;
    const auto& xref = x0.defined() ? x0 : x1;
    return (dw_accum.defined() && dw_accum.numel() > 0)
        ? dw_accum
        : at::zeros({ref.size(1), xref.size(1)}, ref.options());
  }
  if (m0 == 0) return lt_linear_bwd_dw_accum(dy1, x1, dw_accum);
  if (m1 == 0) return lt_linear_bwd_dw_accum(dy0, x0, dw_accum);
  auto out = lt_linear_bwd_dw_accum(dy0, x0, dw_accum);
  return lt_linear_bwd_dw_accum(dy1, x1, out);
}

inline at::Tensor lt_dual_pair_rms_bwd_dw(
    const at::Tensor& dy0_b1,
    const at::Tensor& u_normed,
    const at::Tensor& dy1_fin,
    const at::Tensor& x_raw,
    const at::Tensor& inv_rms,
    const at::Tensor& gamma,
    at::Tensor dw_accum = at::Tensor()) {
  const int64_t m0 = (dy0_b1.defined() && u_normed.defined()) ? dy0_b1.size(0) : 0;
  const int64_t m1 = dy1_fin.defined() ? dy1_fin.size(0) : 0;
  if (m0 == 0) return lt_rms_bwd_dw(dy1_fin, x_raw, inv_rms, gamma, dw_accum);
  if (m1 == 0) return lt_linear_bwd_dw_accum(dy0_b1, u_normed, dw_accum);
  auto out = lt_linear_bwd_dw_accum(dy0_b1, u_normed, dw_accum);
  return lt_rms_bwd_dw(dy1_fin, x_raw, inv_rms, gamma, out);
}

template <typename ColSumFn>
inline std::tuple<at::Tensor, at::Tensor> lt_linear_bwd_dw_db(
    const at::Tensor& dy,
    const at::Tensor& x,
    bool need_w,
    bool need_b,
    ColSumFn&& fallback_col_sum,
    bool strict_fp32 = false) {
  if (!need_w && !need_b) {
    return {at::Tensor(), at::Tensor()};
  }
  if ((strict_fp32 || tf32_enabled()) && need_w) {
    auto dw = at::empty({dy.size(1), x.size(1)}, dy.options());
    if (lt_linear_bwd_dw_db_out_impl(dy, x, dw, nullptr, /*accumulate=*/false, strict_fp32)) {
      at::Tensor db = need_b ? fallback_col_sum(dy) : at::Tensor();
      return {dw, db};
    }
  }
  const bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(false);
  at::Tensor dw = need_w ? at::mm(dy.t(), x) : at::Tensor();
  if (strict_fp32 && prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
  at::Tensor db = need_b ? fallback_col_sum(dy) : at::Tensor();
  return {dw, db};
}

// =============================================================================
// 2. Megakernel #2 Single-Pass Delayed Power-of-2 Scaled FP16 + Direct-FP16-GEMM
//    + CUTLASS Fused Bias/Skip SM120 Engine (Zero grid.sync(), 1x HBM Read!)
// =============================================================================

__device__ __forceinline__ float clamp_fp16_val(float x) {
  return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ float f4_amax_val(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ uint2 pack_f4_to_fp16x4_scaled(float4 v, float s) {
  __half2 lo = __floats2half2_rn(clamp_fp16_val(v.x * s), clamp_fp16_val(v.y * s));
  __half2 hi = __floats2half2_rn(clamp_fp16_val(v.z * s), clamp_fp16_val(v.w * s));
  uint2 res;
  res.x = *reinterpret_cast<const uint32_t*>(&lo);
  res.y = *reinterpret_cast<const uint32_t*>(&hi);
  return res;
}

__device__ __forceinline__ float4 unpack_fp16x4_to_f4_scaled(uint2 u, float inv_s) {
  const __half2 lo = *reinterpret_cast<const __half2*>(&u.x);
  const __half2 hi = *reinterpret_cast<const __half2*>(&u.y);
  const float2 f_lo = __half22float2(lo);
  const float2 f_hi = __half22float2(hi);
  return make_float4(
      clamp_fp16_val(f_lo.x) * inv_s,
      clamp_fp16_val(f_lo.y) * inv_s,
      clamp_fp16_val(f_hi.x) * inv_s,
      clamp_fp16_val(f_hi.y) * inv_s);
}

__device__ __forceinline__ float4 unpack_fp16x4_to_f4(uint2 u) {
  const __half2 lo = *reinterpret_cast<const __half2*>(&u.x);
  const __half2 hi = *reinterpret_cast<const __half2*>(&u.y);
  const float2 f_lo = __half22float2(lo);
  const float2 f_hi = __half22float2(hi);
  return make_float4(f_lo.x, f_lo.y, f_hi.x, f_hi.y);
}

__device__ __forceinline__ void compute_pow2_fp16_scale(float amax, float& scale, float& inv_scale) {
  if (amax > 0.0f && isfinite(amax)) {
    int exp_amax = 0;
    frexpf(amax, &exp_amax);
    // Map amax into [2048, 4096): 16x-32x upside headroom below 65504.0f,
    // 3.35e7 normal FP16 dynamic range before subnormal, exact 0-rounding-error power-of-2 shift!
    int shift = 12 - exp_amax;
    if (shift > 126) shift = 126;
    if (shift < -126) shift = -126;
    scale = ldexpf(1.0f, shift);
    inv_scale = ldexpf(1.0f, -shift);
  } else {
    scale = 1.0f;
    inv_scale = 1.0f;
  }
}

__device__ __forceinline__ void reduce_cta_amax_256(int tid, float local_max, uint32_t* __restrict__ d_next_amax) {
  for (int d = 16; d > 0; d >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  }
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0 && m > 0.0f && isfinite(m)) {
      atomicMax(d_next_amax, __float_as_uint(m));
    }
  }
}

struct alignas(16) DeviceDelayedSlot {
  float scale;
  float inv_scale;
  uint32_t next_amax_bits;
  uint32_t initialized;
};

struct DelayedSlotHandle {
  DeviceDelayedSlot* d_slot = nullptr;
  at::Tensor inv_s_view;
  bool* host_init_ptr = nullptr;

  const float* d_scale() const { return &d_slot->scale; }
  const float* d_inv_s() const { return &d_slot->inv_scale; }
  uint32_t* d_next_amax() const { return &d_slot->next_amax_bits; }
  bool is_warm() const { return host_init_ptr != nullptr && *host_init_ptr; }
  const float* scale_if_warm() const { return is_warm() ? &d_slot->scale : nullptr; }
};

struct DelayedSlotKey {
  const void* anchor_ptr;
  uint32_t role_id;
  bool operator==(const DelayedSlotKey& o) const {
    return anchor_ptr == o.anchor_ptr && role_id == o.role_id;
  }
};

struct DelayedSlotKeyHash {
  size_t operator()(const DelayedSlotKey& k) const noexcept {
    size_t h = (reinterpret_cast<std::uintptr_t>(k.anchor_ptr) >> 4) * 2654435761u;
    h ^= static_cast<size_t>(k.role_id) * 2246822519u;
    return h;
  }
};

struct ScaledFp16Ref {
  const void* ptr = nullptr;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t ld = 0;
  const float* d_inv_s = nullptr;
};

struct ScaledFp16Buf {
  at::Tensor data;   // kHalf [M, K]
  at::Tensor inv_s;  // kFloat [1] view into persistent DelayedSlot or NormScale

  ScaledFp16Ref ref() const {
    return ScaledFp16Ref{
        data.const_data_ptr(),
        data.size(0),
        data.size(1),
        data.stride(0),
        inv_s.const_data_ptr<float>()};
  }

  ScaledFp16Ref narrow_rows(int64_t start, int64_t len) const {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(data.const_data_ptr()) + start * data.stride(0);
    return ScaledFp16Ref{
        p,
        len,
        data.size(1),
        data.stride(0),
        inv_s.const_data_ptr<float>()};
  }
};

struct DevFp16Arena {
  static constexpr uint32_t kScalarRingSize = 65536;
  static constexpr uint32_t kAmaxRingSize = 4096;
  static constexpr uint32_t kRetireRingSize = 4096;
  static constexpr uint32_t kMaxDelayedSlots = 16384;
  static constexpr int64_t kMaxColSumCtas = 256;
  static constexpr int64_t kMaxColSumCols = 4096;

  static constexpr uint32_t kMaxLtStreams = 64;

  bool initialized = false;
  at::Tensor consts;           // [2] float: {0.0f, 1.0f}
  at::Tensor scalar_ring;      // [65536] float
  at::Tensor amax_ring;        // [4096] int32 (pre-zeroed)
  at::Tensor retire_ring;      // [4096] int32 (pre-zeroed)
  at::Tensor partials;         // [256 * 4096] float
  at::Tensor delayed_slots;    // [16384, 4] float (reinterpreted as DeviceDelayedSlot[16384])
  at::Tensor lt_workspace;     // [32 MB] byte (stream slot 0)
  cudaStream_t lt_streams[kMaxLtStreams] = {nullptr};
  void* lt_ws_ptrs[kMaxLtStreams] = {nullptr};
  float4* lt_partials_ptrs[kMaxLtStreams] = {nullptr};
  at::Tensor lt_stream_workspaces[kMaxLtStreams];
  at::Tensor lt_stream_partials[kMaxLtStreams];
  std::atomic<uint32_t> num_lt_streams{0};
  std::mutex ws_mtx;

  std::atomic<uint32_t> scalar_cursor{0};
  std::atomic<uint32_t> amax_cursor{0};
  std::atomic<uint32_t> retire_cursor{0};
  std::atomic<uint32_t> num_slots{0};

  std::mutex slot_mtx;
  std::unordered_map<DelayedSlotKey, uint32_t, DelayedSlotKeyHash> slot_map;
  at::Tensor slot_inv_views[kMaxDelayedSlots];
  bool slot_host_init[kMaxDelayedSlots] = {false};

  void ensure_init(int dev) {
    if (initialized) return;
    const c10::cuda::CUDAGuard guard(dev);
    auto opts_f32 = at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat);
    auto opts_i32 = at::TensorOptions().device(at::kCUDA, dev).dtype(at::kInt);
    auto opts_u8  = at::TensorOptions().device(at::kCUDA, dev).dtype(at::kByte);
    consts = at::tensor({0.0f, 1.0f}, opts_f32);
    scalar_ring = at::empty({static_cast<int64_t>(kScalarRingSize)}, opts_f32);
    amax_ring = at::zeros({static_cast<int64_t>(kAmaxRingSize)}, opts_i32);
    retire_ring = at::zeros({static_cast<int64_t>(kRetireRingSize)}, opts_i32);
    partials = at::empty({kMaxColSumCtas * kMaxColSumCols}, opts_f32);
    delayed_slots = at::zeros({static_cast<int64_t>(kMaxDelayedSlots), 4}, opts_f32);
    lt_workspace = at::empty({static_cast<int64_t>(kMaxLtWorkspaceBytes)}, opts_u8);
    lt_streams[0] = at::cuda::getDefaultCUDAStream(dev).stream();
    lt_stream_workspaces[0] = lt_workspace;
    lt_stream_partials[0] = partials;
    lt_ws_ptrs[0] = lt_workspace.data_ptr();
    lt_partials_ptrs[0] = reinterpret_cast<float4*>(partials.data_ptr<float>());
    num_lt_streams.store(1, std::memory_order_release);
    initialized = true;
  }

  uint32_t ensure_stream_slot(int dev, cudaStream_t stream) {
    const uint32_t n = num_lt_streams.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; ++i) {
      if (lt_streams[i] == stream) return i;
    }
    std::lock_guard<std::mutex> lk(ws_mtx);
    const uint32_t n2 = num_lt_streams.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < n2; ++i) {
      if (lt_streams[i] == stream) return i;
    }
    TORCH_CHECK(n2 < kMaxLtStreams, "Exceeded kMaxLtStreams in DevFp16Arena");
    const c10::cuda::CUDAGuard guard(dev);
    lt_stream_workspaces[n2] = at::empty(
        {static_cast<int64_t>(kMaxLtWorkspaceBytes)},
        at::TensorOptions().device(at::kCUDA, dev).dtype(at::kByte));
    lt_stream_partials[n2] = at::empty(
        {kMaxColSumCtas * kMaxColSumCols},
        at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
    lt_ws_ptrs[n2] = lt_stream_workspaces[n2].data_ptr();
    lt_partials_ptrs[n2] = reinterpret_cast<float4*>(lt_stream_partials[n2].data_ptr<float>());
    lt_streams[n2] = stream;
    num_lt_streams.store(n2 + 1, std::memory_order_release);
    return n2;
  }

  void* get_stream_ws_ptr(int dev, cudaStream_t stream) {
    return lt_ws_ptrs[ensure_stream_slot(dev, stream)];
  }

  float4* get_stream_partials_ptr(int dev, cudaStream_t stream) {
    return lt_partials_ptrs[ensure_stream_slot(dev, stream)];
  }

  const float* d_zero() const { return consts.const_data_ptr<float>(); }
  const float* d_one() const { return consts.const_data_ptr<float>() + 1; }

  float* alloc_scalar() {
    uint32_t idx = scalar_cursor.fetch_add(1, std::memory_order_relaxed) & (kScalarRingSize - 1);
    return scalar_ring.data_ptr<float>() + idx;
  }

  uint32_t* alloc_amax_slot() {
    uint32_t idx = amax_cursor.fetch_add(1, std::memory_order_relaxed) & (kAmaxRingSize - 1);
    return reinterpret_cast<uint32_t*>(amax_ring.data_ptr<int>()) + idx;
  }

  uint32_t* alloc_retire_slot() {
    uint32_t idx = retire_cursor.fetch_add(1, std::memory_order_relaxed) & (kRetireRingSize - 1);
    return reinterpret_cast<uint32_t*>(retire_ring.data_ptr<int>()) + idx;
  }

  float4* partials_ptr() {
    return reinterpret_cast<float4*>(partials.data_ptr<float>());
  }

  DeviceDelayedSlot* delayed_slots_ptr() {
    return reinterpret_cast<DeviceDelayedSlot*>(delayed_slots.data_ptr<float>());
  }

  DelayedSlotHandle get_slot(int dev, const void* anchor_ptr, uint32_t role_id) {
    DelayedSlotKey key{anchor_ptr, role_id};
    std::lock_guard<std::mutex> lk(slot_mtx);
    auto it = slot_map.find(key);
    uint32_t idx = 0;
    if (it != slot_map.end()) {
      idx = it->second;
    } else {
      idx = num_slots.fetch_add(1, std::memory_order_relaxed);
      TORCH_CHECK(idx < kMaxDelayedSlots, "Exceeded kMaxDelayedSlots in DevFp16Arena");
      const c10::cuda::CUDAGuard guard(dev);
      slot_inv_views[idx] = delayed_slots.select(0, static_cast<int64_t>(idx)).narrow(0, 1, 1);
      slot_host_init[idx] = false;
      slot_map.emplace(key, idx);
    }
    return DelayedSlotHandle{
        delayed_slots_ptr() + idx,
        slot_inv_views[idx],
        &slot_host_init[idx]};
  }
};

inline DevFp16Arena* raw_dev_arenas() {
  static DevFp16Arena arenas[16];
  return arenas;
}

inline DevFp16Arena& get_dev_arena(int dev) {
  static std::mutex mtx;
  DevFp16Arena* arenas = raw_dev_arenas();
  TORCH_CHECK(dev >= 0 && dev < 16, "device index out of range");
  if (!arenas[dev].initialized) {
    std::lock_guard<std::mutex> lk(mtx);
    arenas[dev].ensure_init(dev);
  }
  return arenas[dev];
}

inline DelayedSlotHandle get_delayed_slot(int dev, const void* anchor_ptr, uint32_t role_id) {
  return get_dev_arena(dev).get_slot(dev, anchor_ptr, role_id);
}

inline void* get_lt_workspace_ptr(int dev, size_t ws_bytes, cudaStream_t stream, at::Tensor& fallback_ws) {
  auto& arena = get_dev_arena(dev);
  if (ws_bytes <= kMaxLtWorkspaceBytes) {
    return arena.get_stream_ws_ptr(dev, stream);
  }
  fallback_ws = at::empty(
      {static_cast<int64_t>(ws_bytes)},
      at::TensorOptions().device(at::kCUDA, dev).dtype(at::kByte));
  return fallback_ws.data_ptr();
}

inline void* get_lt_workspace_ptr(int dev, size_t ws_bytes, at::Tensor& fallback_ws) {
  return get_lt_workspace_ptr(dev, ws_bytes, at::cuda::getCurrentCUDAStream(dev).stream(), fallback_ws);
}

__global__ __launch_bounds__(256) void rotate_delayed_scales_kernel(
    DeviceDelayedSlot* __restrict__ slots,
    int n) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= n) return;
  const DeviceDelayedSlot s = slots[idx];
  if (s.initialized != 0u && s.next_amax_bits != 0u) {
    const float amax = __uint_as_float(s.next_amax_bits);
    float sc = s.scale;
    float inv_sc = s.inv_scale;
    if (amax > 0.0f && isfinite(amax)) {
      compute_pow2_fp16_scale(amax, sc, inv_sc);
    }
    slots[idx].scale = sc;
    slots[idx].inv_scale = inv_sc;
    slots[idx].next_amax_bits = 0u;
  }
}

inline std::atomic<uint64_t>& global_fp16_weight_epoch() {
  static std::atomic<uint64_t> epoch{1};
  return epoch;
}

inline void bump_fp16_weight_cache_epoch() {
  global_fp16_weight_epoch().fetch_add(1, std::memory_order_relaxed);
  DevFp16Arena* arenas = raw_dev_arenas();
  for (int dev = 0; dev < 16; ++dev) {
    if (!arenas[dev].initialized) continue;
    const uint32_t n = arenas[dev].num_slots.load(std::memory_order_relaxed);
    if (n == 0) continue;
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    rotate_delayed_scales_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        arenas[dev].delayed_slots_ptr(), static_cast<int>(n));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Non-cooperative cold-start slot initializer (runs ONCE per slot on Step 1!)
__global__ __launch_bounds__(256) void init_empty_delayed_slot_kernel(DeviceDelayedSlot* __restrict__ slot) {
  if (threadIdx.x == 0) {
    slot->scale = 1.0f;
    slot->inv_scale = 1.0f;
    slot->next_amax_bits = 0u;
    slot->initialized = 1u;
  }
}

__global__ __launch_bounds__(256) void init_delayed_slot_fp32_kernel(
    const float4* __restrict__ src4,
    int rows,
    int vec_cols,
    int vec_ld,
    uint32_t* __restrict__ g_max_bits,
    uint32_t* __restrict__ retire_cnt,
    DeviceDelayedSlot* __restrict__ slot) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  float local_max = 0.0f;
  if (vec_ld == vec_cols) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
      local_max = fmaxf(local_max, f4_amax_val(src4[i]));
    }
  } else {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
      const int r = static_cast<int>(i / vec_cols);
      const int c = static_cast<int>(i - static_cast<int64_t>(r) * vec_cols);
      local_max = fmaxf(local_max, f4_amax_val(src4[static_cast<int64_t>(r) * vec_ld + c]));
    }
  }
  for (int d = 16; d > 0; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
  __shared__ float sMax[8];
  if ((tid & 31) == 0) sMax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 8) {
    float m = sMax[tid];
    for (int d = 4; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
    if (tid == 0) {
      if (m > 0.0f && isfinite(m)) atomicMax(g_max_bits, __float_as_uint(m));
      __threadfence();
      if (atomicAdd(retire_cnt, 1u) + 1u == gridDim.x) {
        const uint32_t bits = *g_max_bits;
        float sc = 1.0f, inv_sc = 1.0f;
        compute_pow2_fp16_scale(__uint_as_float(bits), sc, inv_sc);
        slot->scale = sc;
        slot->inv_scale = inv_sc;
        slot->next_amax_bits = bits;
        slot->initialized = 1u;
        *g_max_bits = 0u;
        *retire_cnt = 0u;
      }
    }
  }
}

inline void ensure_delayed_slot_init_fp32(
    int dev,
    const DelayedSlotHandle& slot,
    const float* src_ptr,
    int rows,
    int vec_cols,
    int vec_ld,
    cudaStream_t stream) {
  if (slot.is_warm()) return;
  const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
  if (total4 <= 0) {
    init_empty_delayed_slot_kernel<<<1, 32, 0, stream>>>(slot.d_slot);
  } else {
    auto& arena = get_dev_arena(dev);
    const int blocks = std::min<int>(256, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));
    init_delayed_slot_fp32_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(src_ptr),
        rows, vec_cols, vec_ld,
        arena.alloc_amax_slot(),
        arena.alloc_retire_slot(),
        slot.d_slot);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  *slot.host_init_ptr = true;
}

__global__ __launch_bounds__(256) void mul_two_scalars_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out) {
  if (threadIdx.x == 0) {
    *out = (*a) * (*b);
  }
}

__global__ __launch_bounds__(256) void mul_three_scalars_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ out) {
  if (threadIdx.x == 0) {
    *out = (*a) * (*b) * (*c);
  }
}

inline const float* mul_dev_scalars(int dev, const float* d_a, const float* d_b, cudaStream_t stream) {
  auto& arena = get_dev_arena(dev);
  float* d_out = arena.alloc_scalar();
  mul_two_scalars_kernel<<<1, 32, 0, stream>>>(d_a, d_b, d_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return d_out;
}

inline const float* mul_three_dev_scalars(
    int dev,
    const float* d_a,
    const float* d_b,
    const float* d_c,
    cudaStream_t stream) {
  auto& arena = get_dev_arena(dev);
  float* d_out = arena.alloc_scalar();
  mul_three_scalars_kernel<<<1, 32, 0, stream>>>(d_a, d_b, d_c, d_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return d_out;
}

// Single-pass non-cooperative delayed weight packer (1x HBM read, 1x HBM write, 0 grid.sync()!)
__global__ __launch_bounds__(256) void pack_weight_delayed_fp16_kernel(
    const float4* __restrict__ w_src4,
    uint2* __restrict__ w_dst16x4,
    DeviceDelayedSlot* __restrict__ slot,
    int rows,
    int vec_cols,
    int vec_ld) {
  const int tid = threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const float scale = slot->scale;

  float local_max = 0.0f;
  if (vec_ld == vec_cols) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
      const float4 v = w_src4[i];
      local_max = fmaxf(local_max, f4_amax_val(v));
      w_dst16x4[i] = pack_f4_to_fp16x4_scaled(v, scale);
    }
  } else {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total4; i += stride) {
      const int r = static_cast<int>(i / vec_cols);
      const int c = static_cast<int>(i - static_cast<int64_t>(r) * vec_cols);
      const float4 v = w_src4[static_cast<int64_t>(r) * vec_ld + c];
      local_max = fmaxf(local_max, f4_amax_val(v));
      w_dst16x4[i] = pack_f4_to_fp16x4_scaled(v, scale);
    }
  }
  reduce_cta_amax_256(tid, local_max, &slot->next_amax_bits);
}

struct WeightCacheKey {
  int dev;
  const float* ptr;
  int64_t n;
  int64_t k;
  int64_t ld;
  bool operator==(const WeightCacheKey& o) const {
    return dev == o.dev && ptr == o.ptr && n == o.n && k == o.k && ld == o.ld;
  }
};

struct WeightCacheKeyHash {
  size_t operator()(const WeightCacheKey& key) const noexcept {
    size_t h = reinterpret_cast<std::uintptr_t>(key.ptr) >> 4;
    h ^= static_cast<size_t>(key.dev) * 2654435761u;
    h ^= static_cast<size_t>(key.n) * 2246822519u;
    h ^= static_cast<size_t>(key.k) * 3266489917u;
    h ^= static_cast<size_t>(key.ld) * 668265263u;
    return h;
  }
};

struct CachedFp16Weight {
  at::Tensor w_fp16;   // contiguous kHalf [N, K]
  const float* d_inv_s = nullptr;
  uint64_t epoch = 0;
  uint32_t version = 0;
};

inline ScaledFp16Ref get_cached_fp16_weight(const at::Tensor& w) {
  const int dev = w.get_device();
  const int64_t N = w.size(0);
  const int64_t K = w.size(1);
  const int64_t ld = w.stride(0);
  const float* w_ptr = w.const_data_ptr<float>();
  const uint64_t cur_epoch = global_fp16_weight_epoch().load(std::memory_order_relaxed);
  const uint32_t cur_ver = w._version();

  static std::mutex mtx;
  static std::unordered_map<WeightCacheKey, CachedFp16Weight, WeightCacheKeyHash> cache;

  // Use (w_ptr ^ ld ^ N) hashed/offset only if different views share base ptr;
  // in E113 only w_qkv.narrow(0,0,256) and w_qkv.narrow(0,256,512) exist, and they have distinct w_ptr!
  // In GeometryGroup, w_first.narrow(1, 256, 256) ALSO has distinct w_ptr!
  auto slot = get_delayed_slot(dev, w_ptr, /*role_id=*/0u);

  WeightCacheKey key{dev, w_ptr, N, K, ld};
  at::Tensor w_fp16;
  bool need_pack = false;
  {
    std::lock_guard<std::mutex> lk(mtx);
    auto& entry = cache[key];
    if (!entry.w_fp16.defined()) {
      const c10::cuda::CUDAGuard guard(dev);
      entry.w_fp16 = at::empty({N, K}, w.options().dtype(at::kHalf));
      entry.d_inv_s = slot.d_inv_s();
      need_pack = true;
    } else if (entry.epoch != cur_epoch || entry.version != cur_ver) {
      need_pack = true;
    }
    if (need_pack) {
      entry.epoch = cur_epoch;
      entry.version = cur_ver;
    }
    w_fp16 = entry.w_fp16;
  }

  if (need_pack) {
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    const int vec_cols = static_cast<int>(K >> 2);
    const int vec_ld = static_cast<int>(ld >> 2);
    ensure_delayed_slot_init_fp32(dev, slot, w_ptr, static_cast<int>(N), vec_cols, vec_ld, stream);
    const int64_t total4 = N * vec_cols;
    const int blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((total4 + 511) / 512)));
    pack_weight_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(w_ptr),
        reinterpret_cast<uint2*>(w_fp16.data_ptr()),
        slot.d_slot,
        static_cast<int>(N),
        vec_cols,
        vec_ld);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return ScaledFp16Ref{w_fp16.const_data_ptr(), N, K, K, slot.d_inv_s()};
}

// Single-CTA kernel computing Cauchy-Schwarz mathematically guaranteed FP16 scale for RMSNorm/LayerNorm
__global__ __launch_bounds__(256) void compute_norm_bound_scale_kernel(
    const float4* __restrict__ w4,
    const float4* __restrict__ b4,
    int vec_cols,
    float sqrt_width,
    float* __restrict__ out_scales) {  // [0] = scale, [1] = inv_scale
  const int tid = threadIdx.x;
  float max_w = 0.0f;
  float max_b = 0.0f;
  for (int i = tid; i < vec_cols; i += 256) {
    max_w = fmaxf(max_w, f4_amax_val(w4[i]));
    if (b4 != nullptr) {
      max_b = fmaxf(max_b, f4_amax_val(b4[i]));
    }
  }
  for (int d = 16; d > 0; d >>= 1) {
    max_w = fmaxf(max_w, __shfl_xor_sync(0xffffffffu, max_w, d));
    max_b = fmaxf(max_b, __shfl_xor_sync(0xffffffffu, max_b, d));
  }
  __shared__ float sW[8], sB[8];
  if ((tid & 31) == 0) {
    sW[tid >> 5] = max_w;
    sB[tid >> 5] = max_b;
  }
  __syncthreads();
  if (tid < 8) {
    float mw = sW[tid];
    float mb = sB[tid];
    for (int d = 4; d > 0; d >>= 1) {
      mw = fmaxf(mw, __shfl_xor_sync(0xffu, mw, d));
      mb = fmaxf(mb, __shfl_xor_sync(0xffu, mb, d));
    }
    if (tid == 0) {
      const float bound = sqrt_width * mw + mb;
      float sc = 1.0f, inv_sc = 1.0f;
      compute_pow2_fp16_scale(bound, sc, inv_sc);
      out_scales[0] = sc;
      out_scales[1] = inv_sc;
    }
  }
}

struct NormCacheKey {
  int dev;
  const float* w_ptr;
  const float* b_ptr;
  int width;
  bool operator==(const NormCacheKey& o) const {
    return dev == o.dev && w_ptr == o.w_ptr && b_ptr == o.b_ptr && width == o.width;
  }
};

struct NormCacheKeyHash {
  size_t operator()(const NormCacheKey& k) const noexcept {
    size_t h = (reinterpret_cast<std::uintptr_t>(k.w_ptr) >> 4) * 2654435761u;
    h ^= (reinterpret_cast<std::uintptr_t>(k.b_ptr) >> 4) * 2246822519u;
    h ^= static_cast<size_t>(k.dev * 4099 + k.width);
    return h;
  }
};

struct CachedNormScale {
  at::Tensor scales;  // kFloat [2]: [0] = scale, [1] = inv_scale
  uint64_t epoch = 0;
  uint32_t ver_w = 0;
  uint32_t ver_b = 0;
};

inline at::Tensor get_cached_norm_fp16_scales(
    const at::Tensor& w_norm,
    const c10::optional<at::Tensor>& b_norm_opt = c10::nullopt) {
  const int dev = w_norm.get_device();
  const int width = static_cast<int>(w_norm.numel());
  const bool has_b = b_norm_opt.has_value() && b_norm_opt->defined();
  const float* w_ptr = w_norm.const_data_ptr<float>();
  const float* b_ptr = has_b ? b_norm_opt->const_data_ptr<float>() : nullptr;
  const uint64_t cur_epoch = global_fp16_weight_epoch().load(std::memory_order_relaxed);
  const uint32_t vw = w_norm._version();
  const uint32_t vb = has_b ? b_norm_opt->_version() : 0u;

  static std::mutex mtx;
  static std::unordered_map<NormCacheKey, CachedNormScale, NormCacheKeyHash> cache;

  NormCacheKey key{dev, w_ptr, b_ptr, width};
  at::Tensor scales;
  bool need_compute = false;
  {
    std::lock_guard<std::mutex> lk(mtx);
    auto& entry = cache[key];
    if (!entry.scales.defined()) {
      const c10::cuda::CUDAGuard guard(dev);
      entry.scales = at::empty({2}, w_norm.options().dtype(at::kFloat));
      need_compute = true;
    } else if (entry.epoch != cur_epoch || entry.ver_w != vw || entry.ver_b != vb) {
      need_compute = true;
    }
    if (need_compute) {
      entry.epoch = cur_epoch;
      entry.ver_w = vw;
      entry.ver_b = vb;
    }
    scales = entry.scales;
  }

  if (need_compute) {
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    compute_norm_bound_scale_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(w_ptr),
        has_b ? reinterpret_cast<const float4*>(b_ptr) : nullptr,
        width >> 2,
        std::sqrt(static_cast<float>(width)),
        scales.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return scales;
}

// Helper for lock-free last-CTA deterministic partials reduction
__device__ __forceinline__ void finish_colsum_partials_if_last_cta(
    int tid,
    int num_ctas,
    int vec_cols,
    float4* __restrict__ partials4,
    float4* __restrict__ dbias4,
    uint32_t* __restrict__ retire_cnt) {
  __syncthreads();
  __shared__ int s_is_last;
  if (tid == 0) {
    s_is_last = (atomicAdd(retire_cnt, 1u) + 1u == static_cast<uint32_t>(num_ctas)) ? 1 : 0;
  }
  __syncthreads();
  if (s_is_last != 0) {
    for (int c4 = tid; c4 < vec_cols; c4 += 256) {
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (int b = 0; b < num_ctas; ++b) {
        const float4 p = partials4[static_cast<int64_t>(b) * vec_cols + c4];
        s0 += p.x;
        s1 += p.y;
        s2 += p.z;
        s3 += p.w;
      }
      dbias4[c4] = make_float4(
          static_cast<float>(s0), static_cast<float>(s1),
          static_cast<float>(s2), static_cast<float>(s3));
    }
    if (tid == 0) *retire_cnt = 0u;
  }
}

// Single-Pass Non-Cooperative FP32 -> Scaled-FP16 Packer + Exact FP32 Column Sum (1x Read, 1x Write!)
__global__ __launch_bounds__(256) void pack_fp32_colsum_delayed_fp16_kernel(
    const float4* __restrict__ src4,
    uint2* __restrict__ dst16x4,
    float4* __restrict__ dbias4,
    float4* __restrict__ partials4,
    uint32_t* __restrict__ retire_cnt,
    DeviceDelayedSlot* __restrict__ slot,
    const float* __restrict__ partner_inv_s0,
    const float* __restrict__ next_out_scale0,
    float* __restrict__ out_alpha0,
    const float* __restrict__ partner_inv_s1,
    float* __restrict__ out_alpha1,
    int rows,
    int vec_cols) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const float scale = slot->scale;
  const float inv_scale = slot->inv_scale;

  if (bid == 0 && tid == 0) {
    if (out_alpha0 != nullptr && partner_inv_s0 != nullptr) {
      const float os = (next_out_scale0 != nullptr) ? (*next_out_scale0) : 1.0f;
      *out_alpha0 = os * inv_scale * (*partner_inv_s0);
    }
    if (out_alpha1 != nullptr && partner_inv_s1 != nullptr) {
      *out_alpha1 = inv_scale * (*partner_inv_s1);
    }
  }

  float local_max = 0.0f;
  if (dbias4 == nullptr) {
    const int64_t total4 = static_cast<int64_t>(rows) * vec_cols;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(bid) * 256 + tid; i < total4; i += stride) {
      const float4 v = src4[i];
      local_max = fmaxf(local_max, f4_amax_val(v));
      dst16x4[i] = pack_f4_to_fp16x4_scaled(v, scale);
    }
    reduce_cta_amax_256(tid, local_max, &slot->next_amax_bits);
    return;
  }

  const int rows_per_cta = (rows + gridDim.x - 1) / gridDim.x;
  const int r_begin = (bid * rows_per_cta < rows) ? (bid * rows_per_cta) : rows;
  const int r_end = (r_begin + rows_per_cta < rows) ? (r_begin + rows_per_cta) : rows;

  if (vec_cols == 64) {
    const int tx = tid & 63;
    const int ty = tid >> 6;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = r_begin + ty; r < r_end; r += 4) {
      const int64_t off = static_cast<int64_t>(r) * 64 + tx;
      const float4 v = src4[off];
      local_max = fmaxf(local_max, f4_amax_val(v));
      dst16x4[off] = pack_f4_to_fp16x4_scaled(v, scale);
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
      acc.z = __fadd_rn(acc.z, v.z);
      acc.w = __fadd_rn(acc.w, v.w);
    }
    __shared__ float4 smem64[4][64];
    smem64[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(bid) * 64 + tx] = make_float4(
          __fadd_rn(__fadd_rn(smem64[0][tx].x, smem64[1][tx].x), __fadd_rn(smem64[2][tx].x, smem64[3][tx].x)),
          __fadd_rn(__fadd_rn(smem64[0][tx].y, smem64[1][tx].y), __fadd_rn(smem64[2][tx].y, smem64[3][tx].y)),
          __fadd_rn(__fadd_rn(smem64[0][tx].z, smem64[1][tx].z), __fadd_rn(smem64[2][tx].z, smem64[3][tx].z)),
          __fadd_rn(__fadd_rn(smem64[0][tx].w, smem64[1][tx].w), __fadd_rn(smem64[2][tx].w, smem64[3][tx].w)));
      __threadfence();
    }
  } else if (vec_cols == 128) {
    const int tx = tid & 127;
    const int ty = tid >> 7;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = r_begin + ty; r < r_end; r += 2) {
      const int64_t off = static_cast<int64_t>(r) * 128 + tx;
      const float4 v = src4[off];
      local_max = fmaxf(local_max, f4_amax_val(v));
      dst16x4[off] = pack_f4_to_fp16x4_scaled(v, scale);
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
      acc.z = __fadd_rn(acc.z, v.z);
      acc.w = __fadd_rn(acc.w, v.w);
    }
    __shared__ float4 smem128[2][128];
    smem128[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
      partials4[static_cast<int64_t>(bid) * 128 + tx] = make_float4(
          __fadd_rn(smem128[0][tx].x, smem128[1][tx].x),
          __fadd_rn(smem128[0][tx].y, smem128[1][tx].y),
          __fadd_rn(smem128[0][tx].z, smem128[1][tx].z),
          __fadd_rn(smem128[0][tx].w, smem128[1][tx].w));
      __threadfence();
    }
  } else if ((vec_cols & 63) == 0) {
    // 100% coalesced 64x4 tile loop covering vec_cols = 192 (768 QKV), 256 (1024 Node), 512, 960, 1024!
    const int tx = tid & 63;
    const int ty = tid >> 6;
    __shared__ float4 smem_tile[4][64];
    for (int c_base = 0; c_base < vec_cols; c_base += 64) {
      const int c4 = c_base + tx;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r = r_begin + ty; r < r_end; r += 4) {
        const int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
        const float4 v = src4[off];
        local_max = fmaxf(local_max, f4_amax_val(v));
        dst16x4[off] = pack_f4_to_fp16x4_scaled(v, scale);
        acc.x = __fadd_rn(acc.x, v.x);
        acc.y = __fadd_rn(acc.y, v.y);
        acc.z = __fadd_rn(acc.z, v.z);
        acc.w = __fadd_rn(acc.w, v.w);
      }
      smem_tile[ty][tx] = acc;
      __syncthreads();
      if (ty == 0) {
        partials4[static_cast<int64_t>(bid) * vec_cols + c4] = make_float4(
            __fadd_rn(__fadd_rn(smem_tile[0][tx].x, smem_tile[1][tx].x), __fadd_rn(smem_tile[2][tx].x, smem_tile[3][tx].x)),
            __fadd_rn(__fadd_rn(smem_tile[0][tx].y, smem_tile[1][tx].y), __fadd_rn(smem_tile[2][tx].y, smem_tile[3][tx].y)),
            __fadd_rn(__fadd_rn(smem_tile[0][tx].z, smem_tile[1][tx].z), __fadd_rn(smem_tile[2][tx].z, smem_tile[3][tx].z)),
            __fadd_rn(__fadd_rn(smem_tile[0][tx].w, smem_tile[1][tx].w), __fadd_rn(smem_tile[2][tx].w, smem_tile[3][tx].w)));
        __threadfence();
      }
      __syncthreads();
    }
  } else {
    for (int c4 = tid; c4 < vec_cols; c4 += 256) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r = r_begin; r < r_end; ++r) {
        const int64_t off = static_cast<int64_t>(r) * vec_cols + c4;
        const float4 v = src4[off];
        local_max = fmaxf(local_max, f4_amax_val(v));
        dst16x4[off] = pack_f4_to_fp16x4_scaled(v, scale);
        acc.x = __fadd_rn(acc.x, v.x);
        acc.y = __fadd_rn(acc.y, v.y);
        acc.z = __fadd_rn(acc.z, v.z);
        acc.w = __fadd_rn(acc.w, v.w);
      }
      partials4[static_cast<int64_t>(bid) * vec_cols + c4] = acc;
      __threadfence();
    }
  }

  reduce_cta_amax_256(tid, local_max, &slot->next_amax_bits);
  finish_colsum_partials_if_last_cta(tid, gridDim.x, vec_cols, partials4, dbias4, retire_cnt);
}

inline std::tuple<ScaledFp16Buf, at::Tensor> pack_fp32_to_scaled_fp16(
    const at::Tensor& src,
    bool need_dbias,
    const void* anchor_ptr,
    uint32_t role_id,
    const float* partner_inv_s0 = nullptr,
    const float** out_d_alpha0 = nullptr,
    const float* partner_inv_s1 = nullptr,
    const float** out_d_alpha1 = nullptr,
    const float* next_out_scale0 = nullptr) {
  const int dev = src.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  const int64_t rows = src.size(0);
  const int64_t cols = src.size(1);
  auto dst = at::empty({rows, cols}, src.options().dtype(at::kHalf));
  at::Tensor dbias = need_dbias ? at::zeros({cols}, src.options().dtype(at::kFloat)) : at::Tensor();
  auto slot = get_delayed_slot(dev, anchor_ptr, role_id);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const int vec_cols = static_cast<int>(cols >> 2);
  ensure_delayed_slot_init_fp32(
      dev, slot, src.const_data_ptr<float>(), static_cast<int>(rows), vec_cols, vec_cols, stream);

  if (rows == 0) {
    return {ScaledFp16Buf{dst, slot.inv_s_view}, dbias};
  }

  auto& arena = get_dev_arena(dev);
  float* alpha0_p = nullptr;
  if (partner_inv_s0 != nullptr && out_d_alpha0 != nullptr) {
    alpha0_p = arena.alloc_scalar();
    *out_d_alpha0 = alpha0_p;
  }
  float* alpha1_p = nullptr;
  if (partner_inv_s1 != nullptr && out_d_alpha1 != nullptr) {
    alpha1_p = arena.alloc_scalar();
    *out_d_alpha1 = alpha1_p;
  }

  const bool fuse_colsum = need_dbias && (cols <= DevFp16Arena::kMaxColSumCols);
  const int64_t total4 = rows * vec_cols;
  const int max_blocks = fuse_colsum ? static_cast<int>(DevFp16Arena::kMaxColSumCtas) : 512;
  const int blocks = std::min<int>(max_blocks, std::max<int>(1, static_cast<int>((total4 + 1023) / 1024)));

  pack_fp32_colsum_delayed_fp16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const float4*>(src.const_data_ptr<float>()),
      reinterpret_cast<uint2*>(dst.data_ptr()),
      fuse_colsum ? reinterpret_cast<float4*>(dbias.data_ptr<float>()) : nullptr,
      fuse_colsum ? arena.partials_ptr() : nullptr,
      fuse_colsum ? arena.alloc_retire_slot() : nullptr,
      slot.d_slot,
      partner_inv_s0,
      next_out_scale0,
      alpha0_p,
      partner_inv_s1,
      alpha1_p,
      static_cast<int>(rows),
      vec_cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (need_dbias && !fuse_colsum) {
    dbias = src.sum(0);
  }
  return {ScaledFp16Buf{dst, slot.inv_s_view}, dbias};
}

// -----------------------------------------------------------------------------
// CUTLASS Fused Bias + Optional Skip Tensor-Core Epilogue (FP16 -> FP32)
// -----------------------------------------------------------------------------
struct CutlassFusedIdentityOp {
  template <typename T>
  CUTLASS_HOST_DEVICE T operator()(T const& v) const {
    return v;
  }
};

using CutlassEpilogueBiasSkipFp32 = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
    float, float, float, float, float, 4,
    CutlassFusedIdentityOp,
    cutlass::plus<float>,
    /*StoreT=*/false,
    /*ElementVector=*/float>;

using CutlassGemmFp16BiasSkip_128x128x64 = cutlass::gemm::device::GemmUniversalWithBroadcast<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    CutlassEpilogueBiasSkipFp32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3, 8, 8>;

using CutlassGemmFp16BiasSkip_64x128x32 = cutlass::gemm::device::GemmUniversalWithBroadcast<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    CutlassEpilogueBiasSkipFp32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3, 8, 8>;

template <typename GemmOp>
inline bool run_cutlass_fp16_bias_skip_op(
    int dev,
    int M,
    int N,
    int K,
    const void* a_ptr,
    int64_t lda,
    const void* b_ptr,
    int64_t ldb,
    const float* bias_ptr,
    const float* skip_ptr,
    float* out_ptr,
    const float* d_alpha,
    const float* d_beta,
    cudaStream_t stream) {
  typename GemmOp::Arguments args{};
  args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
  args.problem_size = {M, N, K};
  args.batch_count = 1;
  args.epilogue = typename CutlassEpilogueBiasSkipFp32::Params(d_alpha, d_beta);
  args.ptr_A = a_ptr;
  args.ptr_B = b_ptr;
  args.ptr_C = (skip_ptr != nullptr) ? skip_ptr : out_ptr;
  args.ptr_D = out_ptr;
  args.ptr_Vector = const_cast<float*>(bias_ptr);
  args.ptr_Tensor = nullptr;
  args.lda = lda;
  args.ldb = ldb;
  args.ldc = N;
  args.ldd = N;
  args.ldr = 0;
  args.ldt = 0;

  GemmOp op;
  size_t ws_sz = GemmOp::get_workspace_size(args);
  at::Tensor fallback_ws;
  void* ws_ptr = (ws_sz > 0) ? get_lt_workspace_ptr(dev, ws_sz, fallback_ws) : nullptr;
  if (op.initialize(args, ws_ptr, stream) != cutlass::Status::kSuccess) {
    return false;
  }
  return op(stream) == cutlass::Status::kSuccess;
}

// Pure cublasLt / CUTLASS FP16 Tensor-Core Forward -> FP32 output
inline bool lt_fp16_gemm_fwd_fp32_out_impl(
    int dev,
    const ScaledFp16Ref& x_ref,
    const ScaledFp16Ref& w_ref,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& skip_opt,
    at::Tensor& out_fp32,
    const float* precomputed_d_alpha = nullptr) {
  const int64_t M = x_ref.rows;
  const int64_t K = x_ref.cols;
  const int64_t N = w_ref.rows;
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool has_skip = skip_opt.has_value() && skip_opt->defined();
  if (M <= 0 || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 7) != 0 ||
      (x_ref.ld & 7) != 0 || (w_ref.ld & 7) != 0 || !out_fp32.is_contiguous() ||
      (has_bias && !bias_opt->is_contiguous()) || (has_skip && !skip_opt->is_contiguous())) {
    return false;
  }
  float* out_ptr = out_fp32.data_ptr<float>();
  const float* b_ptr = has_bias ? bias_opt->const_data_ptr<float>() : nullptr;
  const float* s_ptr = has_skip ? skip_opt->const_data_ptr<float>() : nullptr;
  if (!ptr_aligned16(x_ref.ptr) || !ptr_aligned16(w_ref.ptr) || !ptr_aligned16(out_ptr) ||
      (has_bias && !ptr_aligned16(b_ptr)) || (has_skip && !ptr_aligned16(s_ptr))) {
    return false;
  }

  const c10::cuda::CUDAGuard guard(dev);
  auto& arena = get_dev_arena(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const float* d_alpha = (precomputed_d_alpha != nullptr)
      ? precomputed_d_alpha
      : mul_dev_scalars(dev, x_ref.d_inv_s, w_ref.d_inv_s, stream);
  const float* d_beta = has_skip ? arena.d_one() : arena.d_zero();

  if (has_bias) {
    bool cutlass_ok = (M < 1536)
        ? run_cutlass_fp16_bias_skip_op<CutlassGemmFp16BiasSkip_64x128x32>(
              dev, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              x_ref.ptr, x_ref.ld, w_ref.ptr, w_ref.ld, b_ptr, s_ptr, out_ptr, d_alpha, d_beta, stream)
        : run_cutlass_fp16_bias_skip_op<CutlassGemmFp16BiasSkip_128x128x64>(
              dev, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              x_ref.ptr, x_ref.ld, w_ref.ptr, w_ref.ld, b_ptr, s_ptr, out_ptr, d_alpha, d_beta, stream);
    if (cutlass_ok) return true;
    if (!lt_fp16_gemm_fwd_fp32_out_impl(dev, x_ref, w_ref, c10::nullopt, skip_opt, out_fp32, d_alpha)) {
      return false;
    }
    const int vec_cols = static_cast<int>(N >> 2);
    const int vec_mask = ((vec_cols & (vec_cols - 1)) == 0) ? (vec_cols - 1) : -1;
    const int64_t total4 = M * vec_cols;
    lt_add_bias_1d_vec4_kernel<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<float4*>(out_ptr), reinterpret_cast<const float4*>(b_ptr), vec_cols, vec_mask, total4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }

  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulDesc_t opDesc = nullptr;
  if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t transA = CUBLAS_OP_T;
  cublasOperation_t transB = CUBLAS_OP_N;
  cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16F, K, N, w_ref.ld);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16F, K, M, x_ref.ld);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, N, M, N);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, N, M, N);

  LtAlgoKey key{
      dev,
      static_cast<uint8_t>(LtOpKind::kFp16FwdFp32DevPtr),
      static_cast<uint8_t>(has_skip ? 1 : 0),
      bucket_m(M), N, K, (w_ref.ld << 16) ^ x_ref.ld};
  const float* c_ptr = has_skip ? s_ptr : out_ptr;
  bool ok = launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, d_alpha, w_ref.ptr, aDesc, x_ref.ptr, bDesc, d_beta, c_ptr, cDesc, out_ptr, dDesc, stream);

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  return ok;
}

inline at::Tensor lt_fp16_gemm_fwd_fp32(
    int dev,
    const ScaledFp16Ref& x_ref,
    const ScaledFp16Ref& w_ref,
    const c10::optional<at::Tensor>& bias_opt = c10::nullopt,
    const c10::optional<at::Tensor>& skip_opt = c10::nullopt,
    const float* precomputed_d_alpha = nullptr) {
  auto out = at::empty({x_ref.rows, w_ref.rows}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
  if (x_ref.rows == 0) return out;
  TORCH_CHECK(
      lt_fp16_gemm_fwd_fp32_out_impl(dev, x_ref, w_ref, bias_opt, skip_opt, out, precomputed_d_alpha),
      "lt_fp16_gemm_fwd_fp32_out_impl failed");
  return out;
}

// Direct 2-Byte CUDA_R_16F Tensor-Core Forward Output (50% less GEMM write + 50% less downstream read!)
inline ScaledFp16Buf lt_fp16_gemm_fwd_scaled_fp16(
    int dev,
    const ScaledFp16Ref& x_ref,
    const ScaledFp16Ref& w_ref,
    const void* anchor_ptr,
    uint32_t out_role,
    const float* precomputed_d_alpha = nullptr) {
  const int64_t M = x_ref.rows;
  const int64_t K = x_ref.cols;
  const int64_t N = w_ref.rows;
  const c10::cuda::CUDAGuard guard(dev);
  auto out_slot = get_delayed_slot(dev, anchor_ptr, out_role);

  if (M <= 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    ensure_delayed_slot_init_fp32(dev, out_slot, nullptr, 0, static_cast<int>(N >> 2), static_cast<int>(N >> 2), stream);
    auto out_empty = at::empty({0, N}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kHalf));
    return ScaledFp16Buf{out_empty, out_slot.inv_s_view};
  }

  // Step 1 cold-start only (1 call out of 50,000): compute FP32 once to initialize out_slot!
  if (!out_slot.is_warm()) {
    auto tmp_fp32 = lt_fp16_gemm_fwd_fp32(dev, x_ref, w_ref, c10::nullopt, c10::nullopt, precomputed_d_alpha);
    auto [buf, unused_db] = pack_fp32_to_scaled_fp16(tmp_fp32, false, anchor_ptr, out_role);
    (void)unused_db;
    return buf;
  }

  auto out_fp16 = at::empty({M, N}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kHalf));
  void* out_ptr = out_fp16.data_ptr();
  TORCH_CHECK(
      (N & 7) == 0 && (K & 7) == 0 && (x_ref.ld & 7) == 0 && (w_ref.ld & 7) == 0 &&
      ptr_aligned16(x_ref.ptr) && ptr_aligned16(w_ref.ptr) && ptr_aligned16(out_ptr),
      "lt_fp16_gemm_fwd_scaled_fp16 alignment check failed");

  auto& arena = get_dev_arena(dev);
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const float* d_alpha = (precomputed_d_alpha != nullptr)
      ? precomputed_d_alpha
      : mul_three_dev_scalars(dev, out_slot.d_scale(), x_ref.d_inv_s, w_ref.d_inv_s, stream);
  const float* d_beta = arena.d_zero();

  cublasLtMatmulDesc_t opDesc = nullptr;
  TORCH_CHECK(
      cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS,
      "cublasLtMatmulDescCreate failed");
  cublasOperation_t transA = CUBLAS_OP_T;
  cublasOperation_t transB = CUBLAS_OP_N;
  cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16F, K, N, w_ref.ld);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16F, K, M, x_ref.ld);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16F, N, M, N);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_16F, N, M, N);

  LtAlgoKey key{
      dev,
      static_cast<uint8_t>(LtOpKind::kFp16FwdFp16DevPtr),
      0u,
      bucket_m(M), N, K, (w_ref.ld << 16) ^ x_ref.ld};
  bool ok = launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, d_alpha, w_ref.ptr, aDesc, x_ref.ptr, bDesc, d_beta, out_ptr, cDesc, out_ptr, dDesc, stream);

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  TORCH_CHECK(ok, "lt_fp16_gemm_fwd_scaled_fp16 failed");
  return ScaledFp16Buf{out_fp16, out_slot.inv_s_view};
}

// Pure cublasLt FP16 Tensor-Core Backward dX -> FP32 output
inline bool lt_fp16_gemm_bwd_dx_fp32_out_impl(
    int dev,
    const ScaledFp16Ref& dy_ref,
    const ScaledFp16Ref& w_ref,
    const c10::optional<at::Tensor>& dx_skip_opt,
    at::Tensor& dx_out,
    const float* precomputed_d_alpha = nullptr) {
  const int64_t M = dy_ref.rows;
  const int64_t N = dy_ref.cols;
  const int64_t K = w_ref.cols;
  const bool has_skip = dx_skip_opt.has_value() && dx_skip_opt->defined();
  if (M <= 0 || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 7) != 0 ||
      (dy_ref.ld & 7) != 0 || (w_ref.ld & 7) != 0 || !dx_out.is_contiguous() ||
      (has_skip && !dx_skip_opt->is_contiguous())) {
    return false;
  }
  float* out_ptr = dx_out.data_ptr<float>();
  const float* s_ptr = has_skip ? dx_skip_opt->const_data_ptr<float>() : out_ptr;
  if (!ptr_aligned16(dy_ref.ptr) || !ptr_aligned16(w_ref.ptr) || !ptr_aligned16(out_ptr) || !ptr_aligned16(s_ptr)) {
    return false;
  }

  const c10::cuda::CUDAGuard guard(dev);
  auto& arena = get_dev_arena(dev);
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const float* d_alpha = (precomputed_d_alpha != nullptr)
      ? precomputed_d_alpha
      : mul_dev_scalars(dev, dy_ref.d_inv_s, w_ref.d_inv_s, stream);
  const float* d_beta = has_skip ? arena.d_one() : arena.d_zero();

  cublasLtMatmulDesc_t opDesc = nullptr;
  if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t transA = CUBLAS_OP_N;
  cublasOperation_t transB = CUBLAS_OP_N;
  cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16F, K, N, w_ref.ld);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16F, N, M, dy_ref.ld);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, K, M, K);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, K, M, K);

  LtAlgoKey key{
      dev,
      static_cast<uint8_t>(LtOpKind::kFp16BwdDxFp32DevPtr),
      static_cast<uint8_t>(has_skip ? 1 : 0),
      bucket_m(M), N, K, (w_ref.ld << 16) ^ dy_ref.ld};
  bool ok = launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, d_alpha, w_ref.ptr, aDesc, dy_ref.ptr, bDesc, d_beta, s_ptr, cDesc, out_ptr, dDesc, stream);

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  return ok;
}

inline at::Tensor lt_fp16_gemm_bwd_dx_fp32(
    int dev,
    const ScaledFp16Ref& dy_ref,
    const ScaledFp16Ref& w_ref,
    const c10::optional<at::Tensor>& dx_skip_opt = c10::nullopt,
    const float* precomputed_d_alpha = nullptr) {
  auto out = at::empty({dy_ref.rows, w_ref.cols}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
  if (dy_ref.rows == 0) return out;
  TORCH_CHECK(
      lt_fp16_gemm_bwd_dx_fp32_out_impl(dev, dy_ref, w_ref, dx_skip_opt, out, precomputed_d_alpha),
      "lt_fp16_gemm_bwd_dx_fp32_out_impl failed");
  return out;
}

// Direct 2-Byte CUDA_R_16F Tensor-Core Backward dX Output
inline ScaledFp16Buf lt_fp16_gemm_bwd_dx_scaled_fp16(
    int dev,
    const ScaledFp16Ref& dy_ref,
    const ScaledFp16Ref& w_ref,
    const void* anchor_ptr,
    uint32_t out_role,
    const float* precomputed_d_alpha = nullptr) {
  const int64_t M = dy_ref.rows;
  const int64_t N = dy_ref.cols;
  const int64_t K = w_ref.cols;
  const c10::cuda::CUDAGuard guard(dev);
  auto out_slot = get_delayed_slot(dev, anchor_ptr, out_role);

  if (M <= 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    ensure_delayed_slot_init_fp32(dev, out_slot, nullptr, 0, static_cast<int>(K >> 2), static_cast<int>(K >> 2), stream);
    auto out_empty = at::empty({0, K}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kHalf));
    return ScaledFp16Buf{out_empty, out_slot.inv_s_view};
  }

  if (!out_slot.is_warm()) {
    auto tmp_fp32 = lt_fp16_gemm_bwd_dx_fp32(dev, dy_ref, w_ref, c10::nullopt, precomputed_d_alpha);
    auto [buf, unused_db] = pack_fp32_to_scaled_fp16(tmp_fp32, false, anchor_ptr, out_role);
    (void)unused_db;
    return buf;
  }

  auto dx_fp16 = at::empty({M, K}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kHalf));
  void* out_ptr = dx_fp16.data_ptr();
  TORCH_CHECK(
      (N & 7) == 0 && (K & 7) == 0 && (dy_ref.ld & 7) == 0 && (w_ref.ld & 7) == 0 &&
      ptr_aligned16(dy_ref.ptr) && ptr_aligned16(w_ref.ptr) && ptr_aligned16(out_ptr),
      "lt_fp16_gemm_bwd_dx_scaled_fp16 alignment check failed");

  auto& arena = get_dev_arena(dev);
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const float* d_alpha = (precomputed_d_alpha != nullptr)
      ? precomputed_d_alpha
      : mul_three_dev_scalars(dev, out_slot.d_scale(), dy_ref.d_inv_s, w_ref.d_inv_s, stream);
  const float* d_beta = arena.d_zero();

  cublasLtMatmulDesc_t opDesc = nullptr;
  TORCH_CHECK(
      cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS,
      "cublasLtMatmulDescCreate failed");
  cublasOperation_t transA = CUBLAS_OP_N;
  cublasOperation_t transB = CUBLAS_OP_N;
  cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16F, K, N, w_ref.ld);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16F, N, M, dy_ref.ld);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16F, K, M, K);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_16F, K, M, K);

  LtAlgoKey key{
      dev,
      static_cast<uint8_t>(LtOpKind::kFp16BwdDxFp16DevPtr),
      0u,
      bucket_m(M), N, K, (w_ref.ld << 16) ^ dy_ref.ld};
  bool ok = launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, d_alpha, w_ref.ptr, aDesc, dy_ref.ptr, bDesc, d_beta, out_ptr, cDesc, out_ptr, dDesc, stream);

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  TORCH_CHECK(ok, "lt_fp16_gemm_bwd_dx_scaled_fp16 failed");
  return ScaledFp16Buf{dx_fp16, out_slot.inv_s_view};
}

// Single-Launch Unsplit FP16 Tensor-Core Backward dW -> FP32 output (supports strided dw_out & beta=1.0f!)
inline bool lt_fp16_gemm_bwd_dw_fp32_out_impl(
    int dev,
    const ScaledFp16Ref& dy_ref,
    const ScaledFp16Ref& x_ref,
    at::Tensor& dw_fp32_out,
    bool accumulate = false,
    const float* precomputed_d_alpha = nullptr) {
  const int64_t M = dy_ref.rows;
  const int64_t N = dy_ref.cols;
  const int64_t K = x_ref.cols;
  const int64_t dw_ld = dw_fp32_out.stride(0);
  if (M <= 0) {
    if (!accumulate) dw_fp32_out.zero_();
    return true;
  }
  if (N <= 0 || K <= 0 || (N & 7) != 0 || (K & 7) != 0 ||
      (dy_ref.ld & 7) != 0 || (x_ref.ld & 7) != 0 || (dw_ld & 3) != 0 || dw_fp32_out.stride(1) != 1) {
    return false;
  }
  float* dw_ptr = dw_fp32_out.data_ptr<float>();
  if (!ptr_aligned16(dy_ref.ptr) || !ptr_aligned16(x_ref.ptr) || !ptr_aligned16(dw_ptr)) {
    return false;
  }

  const c10::cuda::CUDAGuard guard(dev);
  auto& arena = get_dev_arena(dev);
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const float* d_alpha = (precomputed_d_alpha != nullptr)
      ? precomputed_d_alpha
      : mul_dev_scalars(dev, dy_ref.d_inv_s, x_ref.d_inv_s, stream);
  const float* d_beta = accumulate ? arena.d_one() : arena.d_zero();

  cublasLtMatmulDesc_t opDesc = nullptr;
  if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t transA = CUBLAS_OP_N;
  cublasOperation_t transB = CUBLAS_OP_T;
  cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));

  cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
  cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16F, K, M, x_ref.ld);
  cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16F, N, M, dy_ref.ld);
  cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, K, N, dw_ld);
  cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, K, N, dw_ld);

  LtAlgoKey key{
      dev,
      static_cast<uint8_t>(LtOpKind::kFp16BwdDwFp32DevPtr),
      static_cast<uint8_t>(accumulate ? 1 : 0),
      bucket_m(M), N, K, dw_ld};
  bool ok = launch_lt_with_cached_algo(
      dev, ltHandle, key, opDesc, d_alpha, x_ref.ptr, aDesc, dy_ref.ptr, bDesc, d_beta, dw_ptr, cDesc, dw_ptr, dDesc, stream);

  cublasLtMatrixLayoutDestroy(dDesc);
  cublasLtMatrixLayoutDestroy(cDesc);
  cublasLtMatrixLayoutDestroy(bDesc);
  cublasLtMatrixLayoutDestroy(aDesc);
  cublasLtMatmulDescDestroy(opDesc);
  return ok;
}

inline at::Tensor lt_fp16_gemm_bwd_dw_fp32(
    int dev,
    const ScaledFp16Ref& dy_ref,
    const ScaledFp16Ref& x_ref,
    const float* precomputed_d_alpha = nullptr) {
  auto dw = at::empty({dy_ref.cols, x_ref.cols}, at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat));
  if (dy_ref.rows == 0) {
    dw.zero_();
    return dw;
  }
  TORCH_CHECK(
      lt_fp16_gemm_bwd_dw_fp32_out_impl(dev, dy_ref, x_ref, dw, /*accumulate=*/false, precomputed_d_alpha),
      "lt_fp16_gemm_bwd_dw_fp32_out_impl failed");
  return dw;
}

}  // namespace e113_lt
