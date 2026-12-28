#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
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



struct ModuleCache {
  CUmodule mod = nullptr;
  std::unordered_map<std::string, CUfunction> funcs;
  std::unordered_map<std::string, unsigned int> configured_smem;
  std::mutex fn_mu;
};

std::mutex g_mod_mu;
std::unordered_map<int, ModuleCache> g_mods;

ModuleCache& get_cache(int dev) {
  std::lock_guard<std::mutex> lk(g_mod_mu);
  auto& cache = g_mods[dev];
  if (cache.mod == nullptr) {
    CUmodule tmp = nullptr;
    CU_CHECK(cuModuleLoadDataEx(&tmp, kKernelsSm120Cubin, 0, nullptr, nullptr));
    cache.mod = tmp;
  }
  return cache;
}

CUfunction get_func(int dev, const char* name, unsigned int smem_bytes = 0) {
  auto& cache = get_cache(dev);
  std::lock_guard<std::mutex> lk(cache.fn_mu);
  auto it = cache.funcs.find(name);
  CUfunction fn = nullptr;
  if (it == cache.funcs.end()) {
    CU_CHECK(cuModuleGetFunction(&fn, cache.mod, name));
    cache.funcs.emplace(name, fn);
  } else {
    fn = it->second;
  }
  if (smem_bytes > 49152u) {
    auto sit = cache.configured_smem.find(name);
    if (sit == cache.configured_smem.end() || sit->second < smem_bytes) {
      CU_CHECK(cuFuncSetAttribute(
          fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          static_cast<int>(smem_bytes)));
      cache.configured_smem[name] = smem_bytes;
    }
  }
  return fn;
}

inline bool is_aligned_16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline int checked_i32(int64_t v, const char* name) {
  TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int>::max(),
              name, " out of non-negative int32 range: ", v);
  return static_cast<int>(v);
}

inline unsigned int checked_grid_x(int64_t g, const char* name) {
  TORCH_CHECK(g >= 1 && g <= std::numeric_limits<int>::max(),
              name, " grid.x out of [1, INT_MAX]: ", g);
  return static_cast<unsigned int>(g);
}

struct ByteSpan {
  uintptr_t lo = 0;
  uintptr_t hi = 0;
  bool empty = true;
};

inline ByteSpan tensor_byte_span(const at::Tensor& t) {
  if (!t.defined() || t.numel() == 0) return {};
  uintptr_t base = reinterpret_cast<uintptr_t>(t.data_ptr());
  int64_t min_off = 0;
  int64_t max_off = 0;
  for (int64_t d = 0; d < t.dim(); ++d) {
    int64_t sz = t.size(d);
    int64_t st = t.stride(d);
    if (sz > 1) {
      int64_t delta = (sz - 1) * st;
      if (delta >= 0) max_off += delta;
      else min_off += delta;
    }
  }
  int64_t es = static_cast<int64_t>(t.element_size());
  uintptr_t lo = static_cast<uintptr_t>(static_cast<int64_t>(base) + min_off * es);
  uintptr_t hi = static_cast<uintptr_t>(static_cast<int64_t>(base) + (max_off + 1) * es);
  return {lo, hi, false};
}

inline bool tensors_overlap(const at::Tensor& a, const at::Tensor& b) {
  auto sa = tensor_byte_span(a);
  auto sb = tensor_byte_span(b);
  if (sa.empty || sb.empty) return false;
  return (sa.lo < sb.hi) && (sb.lo < sa.hi);
}

inline void check_cuda_f32(const at::Tensor& t, int dev, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
  TORCH_CHECK(t.get_device() == dev, name, " device mismatch");
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

inline void check_cuda_f32_rowmajor(const at::Tensor& t, int dev, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
  TORCH_CHECK(t.get_device() == dev, name, " device mismatch");
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
  TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 && t.stride(0) >= 0,
              name, " must be 2D row-major (stride(1)==1, stride(0)>=0)");
}

inline void check_cuda_f16_rowmajor(const at::Tensor& t, int dev, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
  TORCH_CHECK(t.get_device() == dev, name, " device mismatch");
  TORCH_CHECK(t.scalar_type() == at::kHalf, name, " must be float16");
  TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 && t.stride(0) >= 0,
              name, " must be 2D row-major (stride(1)==1, stride(0)>=0)");
}

inline void check_cuda_i32(const at::Tensor& t, int dev, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
  TORCH_CHECK(t.get_device() == dev, name, " device mismatch");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

unsigned int fwd_tc_smem_bytes(int L_MAX, int DH_MAX, int NW) {
  int DH_H2_S = DH_MAX / 2 + 4;
  int L_H2_S = L_MAX / 2 + 4;
  constexpr int P_H2_S = 12;
  size_t u32s = 2ULL * L_MAX * DH_H2_S + 2ULL * DH_MAX * L_H2_S + 2ULL * (NW * 16) * P_H2_S + 2ULL * L_MAX;
  return static_cast<unsigned int>(u32s * sizeof(unsigned int));
}

unsigned int b1_tc_smem_bytes(int L_MAX, int DH_MAX, int NW) {
  int DH_H2_S = DH_MAX / 2 + 4;
  constexpr int P_H2_S = 12;
  // s_bias, s_m, s_invl, s_D, s_idx -> 5 * L_MAX
  size_t u32s = 4ULL * L_MAX * DH_H2_S + 2ULL * (NW * 16) * P_H2_S + 5ULL * L_MAX;
  return static_cast<unsigned int>(u32s * sizeof(unsigned int));
}

unsigned int gt128_fwd_smem_bytes(int BC, int DH_MAX, int NW) {
  int DH_S = DH_MAX + 1;
  size_t floats = 2ULL * BC * DH_S + (size_t)(NW * 4) * DH_S + (size_t)BC;
  return static_cast<unsigned int>(floats * sizeof(float));
}

unsigned int gt128_b1_smem_bytes(int BC, int DH_MAX, int NW) {
  int DH_S = DH_MAX + 1;
  // s_aux1 (m), s_aux2 (D), s_aux3 (inv_l) -> 3 * BC
  size_t floats = 2ULL * BC * DH_S + 2ULL * (NW * 4) * DH_S + 3ULL * BC + (size_t)(NW * 4);
  return static_cast<unsigned int>(floats * sizeof(float));
}

// ----------------------------------------------------------------------------
// 0. SM120 3xTF32 Exact-FP32 Tensor Core SGEMM
// ----------------------------------------------------------------------------

void launch_sgemm_3xtf32(
    const at::Tensor& A,
    const at::Tensor& B,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& D_opt,
    at::Tensor& C,
    bool trans_b,
    double scale,
    double beta) {
  TORCH_CHECK(A.is_cuda(), "A must be on CUDA");
  int dev = A.get_device();
  c10::cuda::CUDAGuard guard(A.device());
  check_cuda_f32_rowmajor(A, dev, "A");
  check_cuda_f32_rowmajor(B, dev, "B");
  check_cuda_f32_rowmajor(C, dev, "C");

  int64_t M = A.size(0);
  int64_t K = A.size(1);
  int64_t N = trans_b ? B.size(0) : B.size(1);
  int64_t Kb = trans_b ? B.size(1) : B.size(0);
  TORCH_CHECK(K == Kb, "SGEMM K mismatch");
  TORCH_CHECK(C.size(0) == M && C.size(1) == N, "SGEMM C shape mismatch");
  TORCH_CHECK(K > 0 && (K % 16) == 0 && N > 0 && (N % 16) == 0, "SGEMM requires K%16==0 and N%16==0");

  int64_t lda = A.stride(0);
  int64_t ldb = B.stride(0);
  int64_t ldc = C.stride(0);
  TORCH_CHECK(M <= 1 || ldc >= N, "SGEMM C rows must not overlap (require M<=1 or ldc>=N)");
  TORCH_CHECK(!tensors_overlap(C, A) && !tensors_overlap(C, B),
              "SGEMM C must not overlap with A or B");

  const float* bias_p = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    check_cuda_f32(*bias_opt, dev, "bias");
    TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == N, "bias shape mismatch");
    TORCH_CHECK(!tensors_overlap(C, *bias_opt), "SGEMM C must not overlap with bias");
    bias_p = bias_opt->data_ptr<float>();
  }
  const float* D_p = nullptr;
  int64_t ldd = 0;
  if (D_opt.has_value() && D_opt->defined()) {
    check_cuda_f32_rowmajor(*D_opt, dev, "D");
    TORCH_CHECK(D_opt->size(0) == M && D_opt->size(1) == N, "D shape mismatch");
    TORCH_CHECK(!tensors_overlap(C, *D_opt), "SGEMM C must not overlap with D");
    D_p = D_opt->data_ptr<float>();
    ldd = D_opt->stride(0);
  }

  int m_i = checked_i32(M, "M");
  int n_i = checked_i32(N, "N");
  int k_i = checked_i32(K, "K");
  int lda_i = checked_i32(lda, "lda");
  int ldb_i = checked_i32(ldb, "ldb");
  int ldc_i = checked_i32(ldc, "ldc");
  int ldd_i = checked_i32(ldd, "ldd");
  if (M == 0) return;

  TORCH_CHECK((lda % 4) == 0 && (ldb % 4) == 0, "lda/ldb must be multiples of 4");
  TORCH_CHECK(is_aligned_16(A.data_ptr<float>()) && is_aligned_16(B.data_ptr<float>()), "A/B must be 16B aligned");

  constexpr unsigned int smem = 2u * (2u * 128u * 12u + 2u * 64u * 12u) * 4u; // 36864 B
  CUfunction fn = get_func(dev, trans_b ? "eval_sgemm_3xfp16_nt" : "eval_sgemm_3xfp16_nn", smem);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  const float* Ap = A.data_ptr<float>();
  const float* Bp = B.data_ptr<float>();
  float* Cp = C.data_ptr<float>();
  float sc_f = static_cast<float>(scale), bt_f = static_cast<float>(beta);

  void* args[] = {&Ap, &Bp, &bias_p, &D_p, &Cp, &m_i, &n_i, &k_i,
                  &lda_i, &ldb_i, &ldc_i, &ldd_i, &sc_f, &bt_f};
  int64_t grid_m = (M + 127) / 128;
  int64_t grid_n = (N + 63) / 64;
  unsigned int gx = checked_grid_x(grid_m * grid_n, "sgemm_3xtf32");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, smem, stream, args, nullptr));
}

at::Tensor eval_sgemm_3xtf32_op(
    const at::Tensor& A,
    const at::Tensor& B,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& D_opt,
    bool trans_b,
    double scale,
    double beta) {
  TORCH_CHECK(A.is_cuda(), "A must be on CUDA");
  int dev = A.get_device();
  c10::cuda::CUDAGuard guard(A.device());
  check_cuda_f32_rowmajor(A, dev, "A");
  check_cuda_f32_rowmajor(B, dev, "B");
  int64_t M = A.size(0);
  int64_t N = trans_b ? B.size(0) : B.size(1);
  at::Tensor C = at::empty({M, N}, A.options().dtype(at::kFloat));
  launch_sgemm_3xtf32(A, B, bias_opt, D_opt, C, trans_b, scale, beta);
  return C;
}

at::Tensor eval_sgemm_3xtf32_out_op(
    const at::Tensor& A,
    const at::Tensor& B,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& D_opt,
    at::Tensor C_out,
    bool trans_b,
    double scale,
    double beta) {
  launch_sgemm_3xtf32(A, B, bias_opt, D_opt, C_out, trans_b, scale, beta);
  return C_out;
}

void launch_sgemm_3xfp16_presplit(
    const at::Tensor& A,
    const at::Tensor& B_hi,
    const at::Tensor& B_lo,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& D_opt,
    at::Tensor& C,
    double scale,
    double beta) {
  TORCH_CHECK(A.is_cuda(), "A must be on CUDA");
  int dev = A.get_device();
  c10::cuda::CUDAGuard guard(A.device());
  check_cuda_f32_rowmajor(A, dev, "A");
  check_cuda_f16_rowmajor(B_hi, dev, "B_hi");
  check_cuda_f16_rowmajor(B_lo, dev, "B_lo");
  check_cuda_f32_rowmajor(C, dev, "C");

  int64_t M = A.size(0);
  int64_t K = A.size(1);
  int64_t N = B_hi.size(0);
  TORCH_CHECK(B_hi.size(1) == K && B_lo.size(0) == N && B_lo.size(1) == K, "presplit B shape mismatch");
  TORCH_CHECK(C.size(0) == M && C.size(1) == N, "presplit C shape mismatch");
  TORCH_CHECK(K > 0 && (K % 32) == 0 && N > 0 && (N % 16) == 0,
              "presplit SGEMM requires K%32==0 and N%16==0");

  int64_t lda = A.stride(0);
  int64_t ldb = B_hi.stride(0);
  int64_t ldc = C.stride(0);
  TORCH_CHECK(B_lo.stride(0) == ldb, "B_hi and B_lo stride mismatch");
  TORCH_CHECK(M <= 1 || ldc >= N, "presplit SGEMM C rows must not overlap (require M<=1 or ldc>=N)");
  TORCH_CHECK(!tensors_overlap(C, A) && !tensors_overlap(C, B_hi) && !tensors_overlap(C, B_lo),
              "presplit SGEMM C must not overlap with A/B_hi/B_lo");

  const float* bias_p = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    check_cuda_f32(*bias_opt, dev, "bias");
    TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == N, "bias shape mismatch");
    TORCH_CHECK(!tensors_overlap(C, *bias_opt), "presplit SGEMM C must not overlap with bias");
    bias_p = bias_opt->data_ptr<float>();
    TORCH_CHECK((reinterpret_cast<uintptr_t>(bias_p) & 7u) == 0, "bias must be 8B aligned");
  }
  const float* D_p = nullptr;
  int64_t ldd = 0;
  if (D_opt.has_value() && D_opt->defined()) {
    check_cuda_f32_rowmajor(*D_opt, dev, "D");
    TORCH_CHECK(D_opt->size(0) == M && D_opt->size(1) == N, "D shape mismatch");
    TORCH_CHECK(!tensors_overlap(C, *D_opt), "presplit SGEMM C must not overlap with D");
    D_p = D_opt->data_ptr<float>();
    ldd = D_opt->stride(0);
    TORCH_CHECK((ldd % 2) == 0 && (reinterpret_cast<uintptr_t>(D_p) & 7u) == 0, "D must be 8B aligned");
  }

  int m_i = checked_i32(M, "M");
  int n_i = checked_i32(N, "N");
  int k_i = checked_i32(K, "K");
  int lda_i = checked_i32(lda, "lda");
  int ldb_i = checked_i32(ldb, "ldb");
  int ldc_i = checked_i32(ldc, "ldc");
  int ldd_i = checked_i32(ldd, "ldd");
  if (M == 0) return;

  TORCH_CHECK((lda % 4) == 0 && (ldb % 8) == 0 && (ldc % 2) == 0, "lda%4==0, ldb%8==0, ldc%2==0 required");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(C.data_ptr<float>()) & 7u) == 0, "C must be 8B aligned");
  TORCH_CHECK(is_aligned_16(A.data_ptr<float>()) &&
                  is_aligned_16(B_hi.data_ptr<at::Half>()) &&
                  is_aligned_16(B_lo.data_ptr<at::Half>()),
              "A/B_hi/B_lo must be 16B aligned");

  const bool use_128x128 = ((N % 128) == 0) && (N >= 256) && (M >= 512) && (((M + 127) / 128) * (N / 128) >= 256);
  const unsigned int smem = use_128x128
      ? (3u * (2u * 128u * 16u + 2u * 128u * 16u) * 4u)   // 98304 B (96 KB, 3 stages)
      : (2u * (2u * 128u * 16u + 2u * 64u * 16u) * 4u);   // 49152 B (48 KB, 2 stages)
  CUfunction fn = get_func(
      dev, use_128x128 ? "eval_sgemm_3xfp16_128x128_nt" : "eval_sgemm_3xfp16_presplit_nt", smem);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  const float* Ap = A.data_ptr<float>();
  const unsigned short* Bhp = reinterpret_cast<const unsigned short*>(B_hi.data_ptr<at::Half>());
  const unsigned short* Blp = reinterpret_cast<const unsigned short*>(B_lo.data_ptr<at::Half>());
  float* Cp = C.data_ptr<float>();
  float sc_f = static_cast<float>(scale), bt_f = static_cast<float>(beta);

  void* args[] = {&Ap, &Bhp, &Blp, &bias_p, &D_p, &Cp, &m_i, &n_i, &k_i,
                  &lda_i, &ldb_i, &ldc_i, &ldd_i, &sc_f, &bt_f};
  int64_t grid_m = (M + 127) / 128;
  int64_t grid_n = use_128x128 ? ((N + 127) / 128) : ((N + 63) / 64);
  unsigned int gx = checked_grid_x(grid_m * grid_n, "sgemm_presplit");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, smem, stream, args, nullptr));
}

at::Tensor eval_sgemm_3xfp16_presplit_op(
    const at::Tensor& A,
    const at::Tensor& B_hi,
    const at::Tensor& B_lo,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& D_opt,
    double scale,
    double beta) {
  TORCH_CHECK(A.is_cuda(), "A must be on CUDA");
  int dev = A.get_device();
  c10::cuda::CUDAGuard guard(A.device());
  check_cuda_f32_rowmajor(A, dev, "A");
  check_cuda_f16_rowmajor(B_hi, dev, "B_hi");
  int64_t M = A.size(0);
  int64_t N = B_hi.size(0);
  at::Tensor C = at::empty({M, N}, A.options().dtype(at::kFloat));
  launch_sgemm_3xfp16_presplit(A, B_hi, B_lo, bias_opt, D_opt, C, scale, beta);
  return C;
}

at::Tensor eval_sgemm_3xfp16_presplit_out_op(
    const at::Tensor& A,
    const at::Tensor& B_hi,
    const at::Tensor& B_lo,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& D_opt,
    at::Tensor C_out,
    double scale,
    double beta) {
  launch_sgemm_3xfp16_presplit(A, B_hi, B_lo, bias_opt, D_opt, C_out, scale, beta);
  return C_out;
}


// ----------------------------------------------------------------------------
// 1. Metadata: classify_csr_buckets & fast_reverse_edges
// ----------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
classify_csr_buckets_op(const at::Tensor& row_ptr, int64_t N) {
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.scalar_type() == at::kInt && row_ptr.is_contiguous(),
              "row_ptr must be contiguous CUDA int32");
  int n_i32 = checked_i32(N, "N");
  TORCH_CHECK(N <= std::numeric_limits<int>::max() - 1, "N+1 overflows int32");
  TORCH_CHECK(row_ptr.dim() == 1 && row_ptr.size(0) == N + 1, "row_ptr shape mismatch");
  c10::cuda::CUDAGuard guard(row_ptr.device());
  int dev = row_ptr.get_device();
  auto opts = row_ptr.options().dtype(at::kInt);

  at::Tensor c32 = at::empty({N}, opts);
  at::Tensor c64 = at::empty({N}, opts);
  at::Tensor c128 = at::empty({N}, opts);
  at::Tensor cgt = at::empty({N}, opts);
  at::Tensor counts = at::zeros({4}, opts);
  if (N == 0) return {c32, c64, c128, cgt, counts};

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "classify_csr_buckets_kernel");
  const int* rp_p = row_ptr.data_ptr<int>();
  int* p32 = c32.data_ptr<int>();
  int* p64 = c64.data_ptr<int>();
  int* p128 = c128.data_ptr<int>();
  int* pgt = cgt.data_ptr<int>();
  int* pcnt = counts.data_ptr<int>();
  void* args[] = {&rp_p, &n_i32, &p32, &p64, &p128, &pgt, &pcnt};
  unsigned int grid = checked_grid_x((N + 255) / 256, "classify_csr_buckets");
  CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {c32, c64, c128, cgt, counts};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
fast_reverse_edges_op(
    const at::Tensor& senders,
    const at::Tensor& receivers,
    const at::Tensor& shifts_i64,
    const at::Tensor& s_row_ptr,
    const at::Tensor& s_csr_edges) {
  TORCH_CHECK(senders.is_cuda() && senders.scalar_type() == at::kLong && senders.is_contiguous(),
              "senders must be contiguous CUDA int64");
  int dev = senders.get_device();
  c10::cuda::CUDAGuard guard(senders.device());
  TORCH_CHECK(receivers.is_cuda() && receivers.get_device() == dev &&
                  receivers.scalar_type() == at::kLong && receivers.is_contiguous(),
              "receivers must be contiguous CUDA int64");
  TORCH_CHECK(shifts_i64.is_cuda() && shifts_i64.get_device() == dev &&
                  shifts_i64.scalar_type() == at::kLong && shifts_i64.is_contiguous(),
              "shifts_i64 must be contiguous CUDA int64");
  check_cuda_i32(s_row_ptr, dev, "s_row_ptr");
  check_cuda_i32(s_csr_edges, dev, "s_csr_edges");

  TORCH_CHECK(senders.dim() == 1 && receivers.dim() == 1, "senders/receivers must be 1D");
  int64_t E = senders.size(0);
  int e_i32 = checked_i32(E, "E");
  TORCH_CHECK(receivers.size(0) == E, "edge shape mismatch");
  TORCH_CHECK(shifts_i64.dim() == 2 && shifts_i64.size(0) == E && shifts_i64.size(1) == 3, "shifts shape mismatch");
  TORCH_CHECK(s_row_ptr.dim() == 1 && s_row_ptr.size(0) >= (E > 0 ? 2 : 1),
              "s_row_ptr must be 1D with length >= 2 when E > 0 (or >= 1 when E == 0)");
  int n_i32 = checked_i32(s_row_ptr.size(0) - 1, "N_csr");
  TORCH_CHECK(s_csr_edges.dim() == 1 && s_csr_edges.size(0) == E, "s_csr_edges shape mismatch");

  auto i32_opts = s_row_ptr.options().dtype(at::kInt);
  auto u8_opts = senders.options().dtype(at::kByte);
  at::Tensor rev_out = at::empty({E}, i32_opts);
  at::Tensor valid_out = at::empty({E}, u8_opts);
  at::Tensor stats = at::zeros({2}, i32_opts);
  if (E == 0) return {rev_out, valid_out, stats};

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "fast_reverse_edges_i64_kernel");
  const long long* sp = reinterpret_cast<const long long*>(senders.data_ptr<int64_t>());
  const long long* rp = reinterpret_cast<const long long*>(receivers.data_ptr<int64_t>());
  const long long* sh = reinterpret_cast<const long long*>(shifts_i64.data_ptr<int64_t>());
  const int* srp = s_row_ptr.data_ptr<int>();
  const int* sce = s_csr_edges.data_ptr<int>();
  int* rvo = rev_out.data_ptr<int>();
  unsigned char* vo = valid_out.data_ptr<uint8_t>();
  int* st = stats.data_ptr<int>();
  void* args[] = {&sp, &rp, &sh, &srp, &sce, &n_i32, &e_i32, &rvo, &vo, &st};
  unsigned int grid = checked_grid_x((E + 255) / 256, "fast_reverse_edges");
  CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {rev_out, valid_out, stats};
}

// ----------------------------------------------------------------------------
// 2. SM120 3xTF32 Flash Unpadded CSR Attention FWD & B1
// ----------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor>
eval_attn_fwd_op(
    const at::Tensor& qkv,
    const at::Tensor& cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& c32, int64_t n32,
    const at::Tensor& c64, int64_t n64,
    const at::Tensor& c128, int64_t n128,
    const at::Tensor& cgt128, int64_t ngt128,
    int64_t N, int64_t H, int64_t Dh,
    double scale, double eps) {
  TORCH_CHECK(qkv.is_cuda(), "qkv must be on CUDA");
  int dev = qkv.get_device();
  c10::cuda::CUDAGuard guard(qkv.device());
  check_cuda_f32(qkv, dev, "qkv");
  check_cuda_f32(cutoff, dev, "cutoff");
  check_cuda_i32(row_ptr, dev, "row_ptr");
  check_cuda_i32(csr_edges, dev, "csr_edges");
  check_cuda_i32(c32, dev, "c32");
  check_cuda_i32(c64, dev, "c64");
  check_cuda_i32(c128, dev, "c128");
  check_cuda_i32(cgt128, dev, "cgt128");

  TORCH_CHECK(N >= 0, "N must be non-negative");
  TORCH_CHECK(H >= 1 && H <= 64, "H must be in [1, 64]");
  TORCH_CHECK(Dh >= 8 && Dh <= 64, "Dh must be in [8, 64]");
  TORCH_CHECK(cutoff.dim() == 1, "cutoff must be 1D");
  TORCH_CHECK(row_ptr.dim() == 1, "row_ptr must be 1D");
  TORCH_CHECK(csr_edges.dim() == 1, "csr_edges must be 1D");
  TORCH_CHECK(c32.dim() == 1 && c64.dim() == 1 && c128.dim() == 1 && cgt128.dim() == 1,
              "center buckets must be 1D");
  int64_t E = cutoff.size(0);
  int n_i = checked_i32(N, "N");
  checked_i32(E, "E");
  TORCH_CHECK(N > 0 || E == 0, "N == 0 requires E == 0");
  int64_t T = N + E;
  checked_i32(T, "N+E");
  TORCH_CHECK(N <= std::numeric_limits<int>::max() - 1, "N+1 overflows int32");
  int h_i = checked_i32(H, "H");
  int dh_i = checked_i32(Dh, "Dh");
  TORCH_CHECK(qkv.dim() == 2 && qkv.size(0) == T && qkv.size(1) == 3 * H * Dh, "qkv shape mismatch");
  TORCH_CHECK(row_ptr.size(0) == N + 1 && csr_edges.size(0) == E, "csr shape mismatch");
  TORCH_CHECK(n32 >= 0 && n32 <= N && n64 >= 0 && n64 <= N &&
                  n128 >= 0 && n128 <= N && ngt128 >= 0 && ngt128 <= N,
              "bucket counts must be in [0, N]");
  TORCH_CHECK(n32 + n64 + n128 + ngt128 == N, "bucket counts must sum to N");
  TORCH_CHECK(c32.size(0) >= n32 && c64.size(0) >= n64 &&
                  c128.size(0) >= n128 && cgt128.size(0) >= ngt128,
              "center bucket too small");

  auto f32_opts = qkv.options().dtype(at::kFloat);
  at::Tensor out = at::empty({T, H * Dh}, f32_opts);
  at::Tensor lse = at::empty({T, H, 2}, f32_opts);
  if (N == 0) return {out, lse};

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  const bool d64 = (Dh > 32);
  const int DH_MAX = d64 ? 64 : 32;

  const float* qkv_p = qkv.data_ptr<float>();
  const float* cut_p = cutoff.data_ptr<float>();
  const int* rp_p = row_ptr.data_ptr<int>();
  const int* ce_p = csr_edges.data_ptr<int>();
  float sc_f = static_cast<float>(scale), eps_f = static_cast<float>(eps);
  float* out_p = out.data_ptr<float>();
  float* lse_p = lse.data_ptr<float>();

  auto launch_bucket = [&](const char* kname, const at::Tensor& ctr, int64_t cnt,
                           unsigned int threads, unsigned int smem) {
    if (cnt == 0) return;
    unsigned int gx = checked_grid_x(cnt, kname);
    CUfunction fn = get_func(dev, kname, smem);
    const int* cp = ctr.data_ptr<int>();
    void* args[] = {&qkv_p, &cut_p, &rp_p, &ce_p, &cp, &n_i, &h_i, &dh_i, &sc_f, &eps_f, &out_p, &lse_p};
    CU_CHECK(cuLaunchKernel(fn, gx, static_cast<unsigned int>(H), 1,
                            threads, 1, 1, smem, stream, args, nullptr));
  };

  launch_bucket(d64 ? "eval_attn_fwd_w32_d64" : "eval_attn_fwd_w32_d32",
                c32, n32, 64, fwd_tc_smem_bytes(32, DH_MAX, 2));
  launch_bucket(d64 ? "eval_attn_fwd_w64_d64" : "eval_attn_fwd_w64_d32",
                c64, n64, 128, fwd_tc_smem_bytes(64, DH_MAX, 4));
  launch_bucket(d64 ? "eval_attn_fwd_w128_d64" : "eval_attn_fwd_w128_d32",
                c128, n128, 128, fwd_tc_smem_bytes(128, DH_MAX, 4));
  launch_bucket(d64 ? "eval_attn_gt128_fwd_d64" : "eval_attn_gt128_fwd_d32",
                cgt128, ngt128, 128, gt128_fwd_smem_bytes(32, DH_MAX, 4));

  return {out, lse};
}

std::tuple<at::Tensor, at::Tensor>
eval_attn_b1_op(
    const at::Tensor& qkv,
    const at::Tensor& cutoff,
    const at::Tensor& out,
    const at::Tensor& lse,
    const at::Tensor& d_out,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    const at::Tensor& c32, int64_t n32,
    const at::Tensor& c64, int64_t n64,
    const at::Tensor& c128, int64_t n128,
    const at::Tensor& cgt128, int64_t ngt128,
    int64_t N, int64_t H, int64_t Dh,
    double scale, double eps) {
  TORCH_CHECK(qkv.is_cuda(), "qkv must be on CUDA");
  int dev = qkv.get_device();
  c10::cuda::CUDAGuard guard(qkv.device());
  check_cuda_f32(qkv, dev, "qkv");
  check_cuda_f32(cutoff, dev, "cutoff");
  check_cuda_f32(out, dev, "out");
  check_cuda_f32(lse, dev, "lse");
  check_cuda_f32(d_out, dev, "d_out");
  check_cuda_i32(row_ptr, dev, "row_ptr");
  check_cuda_i32(csr_edges, dev, "csr_edges");
  check_cuda_i32(c32, dev, "c32");
  check_cuda_i32(c64, dev, "c64");
  check_cuda_i32(c128, dev, "c128");
  check_cuda_i32(cgt128, dev, "cgt128");

  TORCH_CHECK(N >= 0, "N must be non-negative");
  TORCH_CHECK(H >= 1 && H <= 64, "H must be in [1, 64]");
  TORCH_CHECK(Dh >= 8 && Dh <= 64, "Dh must be in [8, 64]");
  TORCH_CHECK(cutoff.dim() == 1, "cutoff must be 1D");
  TORCH_CHECK(row_ptr.dim() == 1, "row_ptr must be 1D");
  TORCH_CHECK(csr_edges.dim() == 1, "csr_edges must be 1D");
  TORCH_CHECK(c32.dim() == 1 && c64.dim() == 1 && c128.dim() == 1 && cgt128.dim() == 1,
              "center buckets must be 1D");
  int64_t E = cutoff.size(0);
  int n_i = checked_i32(N, "N");
  int e_i = checked_i32(E, "E");
  TORCH_CHECK(N > 0 || E == 0, "N == 0 requires E == 0");
  int64_t T = N + E;
  checked_i32(T, "N+E");
  TORCH_CHECK(N <= std::numeric_limits<int>::max() - 1, "N+1 overflows int32");
  int h_i = checked_i32(H, "H");
  int dh_i = checked_i32(Dh, "Dh");
  TORCH_CHECK(qkv.dim() == 2 && qkv.size(0) == T && qkv.size(1) == 3 * H * Dh, "qkv shape mismatch");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == T && out.size(1) == H * Dh, "out shape mismatch");
  TORCH_CHECK(d_out.dim() == 2 && d_out.size(0) == T && d_out.size(1) == H * Dh, "d_out shape mismatch");
  TORCH_CHECK(lse.dim() == 3 && lse.size(0) == T && lse.size(1) == H && lse.size(2) == 2,
              "lse must be [T, H, 2]");
  TORCH_CHECK(row_ptr.size(0) == N + 1 && csr_edges.size(0) == E, "csr shape mismatch");
  TORCH_CHECK(n32 >= 0 && n32 <= N && n64 >= 0 && n64 <= N &&
                  n128 >= 0 && n128 <= N && ngt128 >= 0 && ngt128 <= N,
              "bucket counts must be in [0, N]");
  TORCH_CHECK(n32 + n64 + n128 + ngt128 == N, "bucket counts must sum to N");
  TORCH_CHECK(c32.size(0) >= n32 && c64.size(0) >= n64 &&
                  c128.size(0) >= n128 && cgt128.size(0) >= ngt128,
              "center bucket too small");

  auto f32_opts = qkv.options().dtype(at::kFloat);
  at::Tensor d_qkv = at::empty_like(qkv);
  at::Tensor d_cutoff = at::zeros({E}, f32_opts);
  if (N == 0) return {d_qkv, d_cutoff};

  at::Tensor d_bias_buf = at::empty({E, H}, f32_opts);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  const bool d64 = (Dh > 32);
  const int DH_MAX = d64 ? 64 : 32;

  const float* qkv_p = qkv.data_ptr<float>();
  const float* cut_p = cutoff.data_ptr<float>();
  const float* out_p = out.data_ptr<float>();
  const float* lse_p = lse.data_ptr<float>();
  const float* do_p = d_out.data_ptr<float>();
  const int* rp_p = row_ptr.data_ptr<int>();
  const int* ce_p = csr_edges.data_ptr<int>();
  float sc_f = static_cast<float>(scale), eps_f = static_cast<float>(eps);
  float* dqkv_p = d_qkv.data_ptr<float>();
  float* db_p = d_bias_buf.data_ptr<float>();

  auto launch_bucket = [&](const char* kname, const at::Tensor& ctr, int64_t cnt,
                           unsigned int threads, unsigned int smem) {
    if (cnt == 0) return;
    unsigned int gx = checked_grid_x(cnt, kname);
    CUfunction fn = get_func(dev, kname, smem);
    const int* cp = ctr.data_ptr<int>();
    void* args[] = {&qkv_p, &cut_p, &out_p, &lse_p, &do_p, &rp_p, &ce_p, &cp,
                    &n_i, &h_i, &dh_i, &sc_f, &eps_f, &dqkv_p, &db_p};
    CU_CHECK(cuLaunchKernel(fn, gx, static_cast<unsigned int>(H), 1,
                            threads, 1, 1, smem, stream, args, nullptr));
  };

  launch_bucket(d64 ? "eval_attn_b1_w32_d64" : "eval_attn_b1_w32_d32",
                c32, n32, 64, b1_tc_smem_bytes(32, DH_MAX, 2));
  launch_bucket(d64 ? "eval_attn_b1_w64_d64" : "eval_attn_b1_w64_d32",
                c64, n64, 128, b1_tc_smem_bytes(64, DH_MAX, 4));
  launch_bucket(d64 ? "eval_attn_b1_w128_d64" : "eval_attn_b1_w128_d32",
                c128, n128, 128, b1_tc_smem_bytes(128, DH_MAX, 4));
  launch_bucket(d64 ? "eval_attn_gt128_b1_d64" : "eval_attn_gt128_b1_d32",
                cgt128, ngt128, 128, gt128_b1_smem_bytes(32, DH_MAX, 4));

  if (E > 0) {
    CUfunction rfn = get_func(dev, "sum_dbias_to_dcutoff_kernel");
    float* dc_p = d_cutoff.data_ptr<float>();
    void* rargs[] = {&db_p, &cut_p, &e_i, &h_i, &eps_f, &dc_p};
    unsigned int rgrid = checked_grid_x((E + 255) / 256, "sum_dbias_to_dcutoff");
    CU_CHECK(cuLaunchKernel(rfn, rgrid, 1, 1, 256, 1, 1, 0, stream, rargs, nullptr));
  }
  return {d_qkv, d_cutoff};
}

// ----------------------------------------------------------------------------
// 3. Terminal 1Q (center-only) CSR Attention FWD & B1
// ----------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor>
eval_attn_1q_fwd_op(
    const at::Tensor& q_nodes,
    const at::Tensor& kv,
    const at::Tensor& cutoff,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    int64_t N, int64_t H, int64_t Dh,
    double scale, double eps) {
  TORCH_CHECK(q_nodes.is_cuda(), "q_nodes must be on CUDA");
  int dev = q_nodes.get_device();
  c10::cuda::CUDAGuard guard(q_nodes.device());
  check_cuda_f32(q_nodes, dev, "q_nodes");
  check_cuda_f32(kv, dev, "kv");
  check_cuda_f32(cutoff, dev, "cutoff");
  check_cuda_i32(row_ptr, dev, "row_ptr");
  check_cuda_i32(csr_edges, dev, "csr_edges");

  TORCH_CHECK(N >= 0, "N must be non-negative");
  TORCH_CHECK(H >= 1 && H <= 64, "H must be in [1, 64]");
  TORCH_CHECK(Dh >= 8 && Dh <= 64, "Dh must be in [8, 64]");
  TORCH_CHECK(cutoff.dim() == 1 && row_ptr.dim() == 1 && csr_edges.dim() == 1,
              "cutoff/row_ptr/csr_edges must be 1D");
  int64_t E = cutoff.size(0);
  int n_i = checked_i32(N, "N");
  checked_i32(E, "E");
  TORCH_CHECK(N > 0 || E == 0, "N == 0 requires E == 0");
  checked_i32(N + E, "N+E");
  TORCH_CHECK(N <= std::numeric_limits<int>::max() - 1, "N+1 overflows int32");
  int h_i = checked_i32(H, "H");
  int dh_i = checked_i32(Dh, "Dh");
  TORCH_CHECK(q_nodes.dim() == 2 && q_nodes.size(0) == N && q_nodes.size(1) == H * Dh, "q_nodes shape mismatch");
  TORCH_CHECK(kv.dim() == 2 && kv.size(0) == N + E && kv.size(1) == 2 * H * Dh, "kv shape mismatch");
  TORCH_CHECK(row_ptr.size(0) == N + 1 && csr_edges.size(0) == E, "csr shape mismatch");

  auto f32_opts = q_nodes.options().dtype(at::kFloat);
  at::Tensor out = at::empty({N, H * Dh}, f32_opts);
  at::Tensor lse = at::empty({N, H, 2}, f32_opts);
  if (N == 0) return {out, lse};

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, (Dh > 32) ? "eval_attn_1q_fwd_d64" : "eval_attn_1q_fwd_d32");
  const float* qp = q_nodes.data_ptr<float>();
  const float* kvp = kv.data_ptr<float>();
  const float* cp = cutoff.data_ptr<float>();
  const int* rpp = row_ptr.data_ptr<int>();
  const int* cep = csr_edges.data_ptr<int>();
  float sc_f = static_cast<float>(scale), eps_f = static_cast<float>(eps);
  float* op = out.data_ptr<float>();
  float* lp = lse.data_ptr<float>();
  void* args[] = {&qp, &kvp, &cp, &rpp, &cep, &n_i, &h_i, &dh_i, &sc_f, &eps_f, &op, &lp};
  unsigned int gx = checked_grid_x((N + 3) / 4, "eval_attn_1q_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, static_cast<unsigned int>(H), 1, 128, 1, 1, 0, stream, args, nullptr));
  return {out, lse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
eval_attn_1q_b1_op(
    const at::Tensor& q_nodes,
    const at::Tensor& kv,
    const at::Tensor& cutoff,
    const at::Tensor& out_nodes,
    const at::Tensor& lse_nodes,
    const at::Tensor& d_out,
    const at::Tensor& row_ptr,
    const at::Tensor& csr_edges,
    int64_t N, int64_t H, int64_t Dh,
    double scale, double eps) {
  TORCH_CHECK(q_nodes.is_cuda(), "q_nodes must be on CUDA");
  int dev = q_nodes.get_device();
  c10::cuda::CUDAGuard guard(q_nodes.device());
  check_cuda_f32(q_nodes, dev, "q_nodes");
  check_cuda_f32(kv, dev, "kv");
  check_cuda_f32(cutoff, dev, "cutoff");
  check_cuda_f32(out_nodes, dev, "out_nodes");
  check_cuda_f32(lse_nodes, dev, "lse_nodes");
  check_cuda_f32(d_out, dev, "d_out");
  check_cuda_i32(row_ptr, dev, "row_ptr");
  check_cuda_i32(csr_edges, dev, "csr_edges");

  TORCH_CHECK(N >= 0, "N must be non-negative");
  TORCH_CHECK(H >= 1 && H <= 64, "H must be in [1, 64]");
  TORCH_CHECK(Dh >= 8 && Dh <= 64, "Dh must be in [8, 64]");
  TORCH_CHECK(cutoff.dim() == 1 && row_ptr.dim() == 1 && csr_edges.dim() == 1,
              "cutoff/row_ptr/csr_edges must be 1D");
  int64_t E = cutoff.size(0);
  int n_i = checked_i32(N, "N");
  int e_i = checked_i32(E, "E");
  TORCH_CHECK(N > 0 || E == 0, "N == 0 requires E == 0");
  checked_i32(N + E, "N+E");
  TORCH_CHECK(N <= std::numeric_limits<int>::max() - 1, "N+1 overflows int32");
  int h_i = checked_i32(H, "H");
  int dh_i = checked_i32(Dh, "Dh");
  TORCH_CHECK(q_nodes.dim() == 2 && q_nodes.size(0) == N && q_nodes.size(1) == H * Dh, "q_nodes shape mismatch");
  TORCH_CHECK(kv.dim() == 2 && kv.size(0) == N + E && kv.size(1) == 2 * H * Dh, "kv shape mismatch");
  TORCH_CHECK(out_nodes.dim() == 2 && out_nodes.size(0) == N && out_nodes.size(1) == H * Dh, "out_nodes shape mismatch");
  TORCH_CHECK(d_out.dim() == 2 && d_out.size(0) == N && d_out.size(1) == H * Dh, "d_out shape mismatch");
  TORCH_CHECK(lse_nodes.dim() == 3 && lse_nodes.size(0) == N && lse_nodes.size(1) == H && lse_nodes.size(2) == 2,
              "lse_nodes must be [N, H, 2]");
  TORCH_CHECK(row_ptr.size(0) == N + 1 && csr_edges.size(0) == E, "csr shape mismatch");

  auto f32_opts = q_nodes.options().dtype(at::kFloat);
  at::Tensor d_q = at::empty_like(q_nodes);
  at::Tensor d_kv = at::empty_like(kv);
  at::Tensor d_cutoff = at::zeros({E}, f32_opts);
  if (N == 0) return {d_q, d_kv, d_cutoff};

  at::Tensor d_bias_buf = at::empty({E, H}, f32_opts);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, (Dh > 32) ? "eval_attn_1q_b1_d64" : "eval_attn_1q_b1_d32");
  const float* qp = q_nodes.data_ptr<float>();
  const float* kvp = kv.data_ptr<float>();
  const float* cp = cutoff.data_ptr<float>();
  const float* op = out_nodes.data_ptr<float>();
  const float* lp = lse_nodes.data_ptr<float>();
  const float* dop = d_out.data_ptr<float>();
  const int* rpp = row_ptr.data_ptr<int>();
  const int* cep = csr_edges.data_ptr<int>();
  float sc_f = static_cast<float>(scale), eps_f = static_cast<float>(eps);
  float* dqp = d_q.data_ptr<float>();
  float* dkvp = d_kv.data_ptr<float>();
  float* dbp = d_bias_buf.data_ptr<float>();
  void* args[] = {&qp, &kvp, &cp, &op, &lp, &dop, &rpp, &cep,
                  &n_i, &h_i, &dh_i, &sc_f, &eps_f, &dqp, &dkvp, &dbp};
  unsigned int gx = checked_grid_x((N + 3) / 4, "eval_attn_1q_b1");
  CU_CHECK(cuLaunchKernel(fn, gx, static_cast<unsigned int>(H), 1, 128, 1, 1, 0, stream, args, nullptr));

  if (E > 0) {
    CUfunction rfn = get_func(dev, "sum_dbias_to_dcutoff_kernel");
    float* dc_p = d_cutoff.data_ptr<float>();
    void* rargs[] = {&dbp, &cp, &e_i, &h_i, &eps_f, &dc_p};
    unsigned int rgrid = checked_grid_x((E + 255) / 256, "sum_dbias_to_dcutoff");
    CU_CHECK(cuLaunchKernel(rfn, rgrid, 1, 1, 256, 1, 1, 0, stream, rargs, nullptr));
  }
  return {d_q, d_kv, d_cutoff};
}

// ----------------------------------------------------------------------------
// 4. Fused RMSNorm & Split-RMSNorm FWD + B1
// ----------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor>
rmsnorm_fwd_op(const at::Tensor& x, const c10::optional<at::Tensor>& weight_opt, double eps) {
  TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
  int dev = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  check_cuda_f32(x, dev, "x");
  TORCH_CHECK(x.dim() == 2, "x must be 2D");
  int64_t M = x.size(0), D = x.size(1);
  int m_i = checked_i32(M, "M");
  int d_i = checked_i32(D, "D");
  TORCH_CHECK(D > 0 && (D % 4) == 0, "D must be positive multiple of 4");
  const float* wp = nullptr;
  if (weight_opt.has_value() && weight_opt->defined()) {
    check_cuda_f32(*weight_opt, dev, "weight");
    TORCH_CHECK(weight_opt->dim() == 1 && weight_opt->size(0) == D, "weight shape mismatch");
    wp = weight_opt->data_ptr<float>();
    TORCH_CHECK(is_aligned_16(wp), "weight must be 16B aligned");
  }
  at::Tensor y = at::empty_like(x);
  at::Tensor rstd = at::empty({M}, x.options().dtype(at::kFloat));
  if (M == 0) return {y, rstd};
  TORCH_CHECK(is_aligned_16(x.data_ptr<float>()) && is_aligned_16(y.data_ptr<float>()), "16B alignment required");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "rmsnorm_fwd_kernel");
  const float* xp = x.data_ptr<float>();
  float eps_f = static_cast<float>(eps);
  float* yp = y.data_ptr<float>();
  float* rsp = rstd.data_ptr<float>();
  void* args[] = {&xp, &wp, &m_i, &d_i, &eps_f, &yp, &rsp};
  unsigned int gx = checked_grid_x((M + 3) / 4, "rmsnorm_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {y, rstd};
}

at::Tensor
rmsnorm_b1_op(
    const at::Tensor& dy,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight_opt,
    const at::Tensor& rstd,
    const c10::optional<at::Tensor>& dx_skip_opt) {
  TORCH_CHECK(dy.is_cuda(), "dy must be on CUDA");
  int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dy.device());
  check_cuda_f32(dy, dev, "dy");
  check_cuda_f32(x, dev, "x");
  check_cuda_f32(rstd, dev, "rstd");
  TORCH_CHECK(dy.dim() == 2 && x.dim() == 2 && x.sizes() == dy.sizes(), "shape mismatch");
  int64_t M = dy.size(0), D = dy.size(1);
  int m_i = checked_i32(M, "M");
  int d_i = checked_i32(D, "D");
  TORCH_CHECK(D > 0 && (D % 4) == 0 && rstd.dim() == 1 && rstd.size(0) == M, "rstd/D mismatch");

  const float* wp = nullptr;
  if (weight_opt.has_value() && weight_opt->defined()) {
    check_cuda_f32(*weight_opt, dev, "weight");
    TORCH_CHECK(weight_opt->dim() == 1 && weight_opt->size(0) == D, "weight size mismatch");
    wp = weight_opt->data_ptr<float>();
    TORCH_CHECK(is_aligned_16(wp), "weight alignment");
  }
  const float* skp = nullptr;
  if (dx_skip_opt.has_value() && dx_skip_opt->defined()) {
    check_cuda_f32(*dx_skip_opt, dev, "dx_skip");
    TORCH_CHECK(dx_skip_opt->dim() == 2 && dx_skip_opt->sizes() == dy.sizes(), "dx_skip shape mismatch");
    skp = dx_skip_opt->data_ptr<float>();
    TORCH_CHECK(M == 0 || is_aligned_16(skp), "dx_skip alignment");
  }
  at::Tensor dx = at::empty_like(x);
  if (M == 0) return dx;
  TORCH_CHECK(is_aligned_16(dy.data_ptr<float>()) && is_aligned_16(x.data_ptr<float>()) &&
                  is_aligned_16(dx.data_ptr<float>()), "16B alignment required");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "rmsnorm_b1_kernel");
  const float* dyp = dy.data_ptr<float>();
  const float* xp = x.data_ptr<float>();
  const float* rsp = rstd.data_ptr<float>();
  float* dxp = dx.data_ptr<float>();
  void* args[] = {&dyp, &xp, &wp, &rsp, &skp, &m_i, &d_i, &dxp};
  unsigned int gx = checked_grid_x((M + 3) / 4, "rmsnorm_b1");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return dx;
}

std::tuple<at::Tensor, at::Tensor>
split_rmsnorm_fwd_op(
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const c10::optional<at::Tensor>& weight_opt,
    double eps) {
  TORCH_CHECK(nodes.is_cuda(), "nodes must be on CUDA");
  int dev = nodes.get_device();
  c10::cuda::CUDAGuard guard(nodes.device());
  check_cuda_f32(nodes, dev, "nodes");
  check_cuda_f32(edges, dev, "edges");
  TORCH_CHECK(nodes.dim() == 2 && edges.dim() == 2 && nodes.size(1) == edges.size(1), "shape mismatch");
  int64_t N = nodes.size(0), E = edges.size(0), D = nodes.size(1);
  int n_i = checked_i32(N, "N");
  int e_i = checked_i32(E, "E");
  checked_i32(N + E, "N+E");
  int d_i = checked_i32(D, "D");
  TORCH_CHECK(D > 0 && (D % 4) == 0, "D % 4 == 0 required");
  const float* wp = nullptr;
  if (weight_opt.has_value() && weight_opt->defined()) {
    check_cuda_f32(*weight_opt, dev, "weight");
    TORCH_CHECK(weight_opt->dim() == 1 && weight_opt->size(0) == D, "weight size mismatch");
    wp = weight_opt->data_ptr<float>();
    TORCH_CHECK(is_aligned_16(wp), "weight alignment");
  }
  auto f32_opts = nodes.options().dtype(at::kFloat);
  at::Tensor y = at::empty({N + E, D}, f32_opts);
  at::Tensor rstd = at::empty({N + E}, f32_opts);
  if (N + E == 0) return {y, rstd};
  TORCH_CHECK((N == 0 || is_aligned_16(nodes.data_ptr<float>())) &&
                  (E == 0 || is_aligned_16(edges.data_ptr<float>())) &&
                  is_aligned_16(y.data_ptr<float>()), "16B alignment required");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "split_rmsnorm_fwd_kernel");
  const float* np = nodes.data_ptr<float>();
  const float* ep = edges.data_ptr<float>();
  float eps_f = static_cast<float>(eps);
  float* yp = y.data_ptr<float>();
  float* rsp = rstd.data_ptr<float>();
  void* args[] = {&np, &ep, &wp, &n_i, &e_i, &d_i, &eps_f, &yp, &rsp};
  unsigned int gx = checked_grid_x((N + E + 3) / 4, "split_rmsnorm_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {y, rstd};
}

std::tuple<at::Tensor, at::Tensor>
split_rmsnorm_b1_op(
    const at::Tensor& dy,
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const c10::optional<at::Tensor>& weight_opt,
    const at::Tensor& rstd,
    const c10::optional<at::Tensor>& d_edges_skip_opt) {
  TORCH_CHECK(dy.is_cuda(), "dy must be on CUDA");
  int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dy.device());
  check_cuda_f32(dy, dev, "dy");
  check_cuda_f32(nodes, dev, "nodes");
  check_cuda_f32(edges, dev, "edges");
  check_cuda_f32(rstd, dev, "rstd");
  TORCH_CHECK(dy.dim() == 2 && nodes.dim() == 2 && edges.dim() == 2, "dy/nodes/edges must be 2D");
  int64_t N = nodes.size(0), E = edges.size(0), D = nodes.size(1);
  int n_i = checked_i32(N, "N");
  int e_i = checked_i32(E, "E");
  checked_i32(N + E, "N+E");
  int d_i = checked_i32(D, "D");
  TORCH_CHECK(dy.size(0) == N + E && dy.size(1) == D && edges.size(1) == D, "shape mismatch");
  TORCH_CHECK(D > 0 && (D % 4) == 0 && rstd.dim() == 1 && rstd.size(0) == N + E, "rstd/D mismatch");

  const float* wp = nullptr;
  if (weight_opt.has_value() && weight_opt->defined()) {
    check_cuda_f32(*weight_opt, dev, "weight");
    TORCH_CHECK(weight_opt->dim() == 1 && weight_opt->size(0) == D, "weight size mismatch");
    wp = weight_opt->data_ptr<float>();
    TORCH_CHECK(is_aligned_16(wp), "weight alignment");
  }
  const float* skp = nullptr;
  if (d_edges_skip_opt.has_value() && d_edges_skip_opt->defined()) {
    check_cuda_f32(*d_edges_skip_opt, dev, "d_edges_skip");
    TORCH_CHECK(d_edges_skip_opt->dim() == 2 && d_edges_skip_opt->sizes() == edges.sizes(), "d_edges_skip shape mismatch");
    skp = d_edges_skip_opt->data_ptr<float>();
    TORCH_CHECK(E == 0 || is_aligned_16(skp), "d_edges_skip alignment");
  }
  at::Tensor d_nodes = at::empty_like(nodes);
  at::Tensor d_edges = at::empty_like(edges);
  if (N + E == 0) return {d_nodes, d_edges};
  TORCH_CHECK(is_aligned_16(dy.data_ptr<float>()) &&
                  (N == 0 || (is_aligned_16(nodes.data_ptr<float>()) && is_aligned_16(d_nodes.data_ptr<float>()))) &&
                  (E == 0 || (is_aligned_16(edges.data_ptr<float>()) && is_aligned_16(d_edges.data_ptr<float>()))),
              "16B alignment required");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "split_rmsnorm_b1_kernel");
  const float* dyp = dy.data_ptr<float>();
  const float* np = nodes.data_ptr<float>();
  const float* ep = edges.data_ptr<float>();
  const float* rsp = rstd.data_ptr<float>();
  float* dnp = d_nodes.data_ptr<float>();
  float* dep = d_edges.data_ptr<float>();
  void* args[] = {&dyp, &np, &ep, &wp, &rsp, &skp, &n_i, &e_i, &d_i, &dnp, &dep};
  unsigned int gx = checked_grid_x((N + E + 3) / 4, "split_rmsnorm_b1");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {d_nodes, d_edges};
}

// ----------------------------------------------------------------------------
// 5. Fused SwiGLU & SiLU FWD + B1
// ----------------------------------------------------------------------------

at::Tensor swiglu_fwd_op(const at::Tensor& vg, bool standard_swiglu) {
  TORCH_CHECK(vg.is_cuda(), "vg must be on CUDA");
  int dev = vg.get_device();
  c10::cuda::CUDAGuard guard(vg.device());
  check_cuda_f32(vg, dev, "vg");
  TORCH_CHECK(vg.dim() == 2 && (vg.size(1) % 8) == 0, "vg must be [M, 2*H] with H % 4 == 0");
  int64_t M = vg.size(0), H = vg.size(1) / 2;
  int m_i = checked_i32(M, "M");
  int h_i = checked_i32(H, "H");
  at::Tensor out = at::empty({M, H}, vg.options().dtype(at::kFloat));
  if (M == 0 || H == 0) return out;
  TORCH_CHECK(is_aligned_16(vg.data_ptr<float>()) && is_aligned_16(out.data_ptr<float>()), "16B alignment");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "swiglu_fwd_kernel");
  const float* vgp = vg.data_ptr<float>();
  int std_i = standard_swiglu ? 1 : 0;
  float* op = out.data_ptr<float>();
  void* args[] = {&vgp, &m_i, &h_i, &std_i, &op};
  int64_t total4 = (M * H) / 4;
  unsigned int gx = checked_grid_x((total4 + 255) / 256, "swiglu_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out;
}

at::Tensor swiglu_b1_op(const at::Tensor& dout, const at::Tensor& vg, bool standard_swiglu) {
  TORCH_CHECK(dout.is_cuda(), "dout must be on CUDA");
  int dev = dout.get_device();
  c10::cuda::CUDAGuard guard(dout.device());
  check_cuda_f32(dout, dev, "dout");
  check_cuda_f32(vg, dev, "vg");
  TORCH_CHECK(dout.dim() == 2 && vg.dim() == 2 && vg.size(0) == dout.size(0) &&
                  vg.size(1) == 2 * dout.size(1) && (dout.size(1) % 4) == 0,
              "swiglu_b1 shape mismatch");
  int64_t M = dout.size(0), H = dout.size(1);
  int m_i = checked_i32(M, "M");
  int h_i = checked_i32(H, "H");
  at::Tensor dvg = at::empty_like(vg);
  if (M == 0 || H == 0) return dvg;
  TORCH_CHECK(is_aligned_16(dout.data_ptr<float>()) && is_aligned_16(vg.data_ptr<float>()) &&
                  is_aligned_16(dvg.data_ptr<float>()), "16B alignment");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "swiglu_b1_kernel");
  const float* dop = dout.data_ptr<float>();
  const float* vgp = vg.data_ptr<float>();
  int std_i = standard_swiglu ? 1 : 0;
  float* dvgp = dvg.data_ptr<float>();
  void* args[] = {&dop, &vgp, &m_i, &h_i, &std_i, &dvgp};
  int64_t total4 = (M * H) / 4;
  unsigned int gx = checked_grid_x((total4 + 255) / 256, "swiglu_b1");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return dvg;
}

at::Tensor silu_fwd_op(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
  int dev = x.get_device();
  c10::cuda::CUDAGuard guard(x.device());
  check_cuda_f32(x, dev, "x");
  at::Tensor y = at::empty_like(x);
  int64_t n = x.numel();
  if (n == 0) return y;
  TORCH_CHECK((n % 4) == 0 && is_aligned_16(x.data_ptr<float>()) && is_aligned_16(y.data_ptr<float>()),
              "silu requires numel % 4 == 0 and 16B alignment");
  long long n4 = n / 4;
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "silu_fwd_kernel");
  const float* xp = x.data_ptr<float>();
  float* yp = y.data_ptr<float>();
  void* args[] = {&xp, &n4, &yp};
  unsigned int gx = checked_grid_x((n4 + 255) / 256, "silu_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return y;
}

at::Tensor silu_b1_op(const at::Tensor& dy, const at::Tensor& x) {
  TORCH_CHECK(dy.is_cuda(), "dy must be on CUDA");
  int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dy.device());
  check_cuda_f32(dy, dev, "dy");
  check_cuda_f32(x, dev, "x");
  TORCH_CHECK(dy.sizes() == x.sizes(), "shape mismatch");
  at::Tensor dx = at::empty_like(x);
  int64_t n = x.numel();
  if (n == 0) return dx;
  TORCH_CHECK((n % 4) == 0 && is_aligned_16(dy.data_ptr<float>()) &&
                  is_aligned_16(x.data_ptr<float>()) && is_aligned_16(dx.data_ptr<float>()),
              "16B alignment");
  long long n4 = n / 4;
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "silu_b1_kernel");
  const float* dyp = dy.data_ptr<float>();
  const float* xp = x.data_ptr<float>();
  float* dxp = dx.data_ptr<float>();
  void* args[] = {&dyp, &xp, &n4, &dxp};
  unsigned int gx = checked_grid_x((n4 + 255) / 256, "silu_b1");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return dx;
}

// ----------------------------------------------------------------------------
// 6. Fused ReverseFusion Pre-Norm, Involution B1, Post-Add, Add-Scaled
// ----------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor, at::Tensor>
reverse_prenorm_fwd_op(
    const at::Tensor& e,
    const at::Tensor& cutoff,
    const at::Tensor& rev,
    const at::Tensor& valid_u8,
    const at::Tensor& ln_w,
    const at::Tensor& ln_b,
    double eps) {
  TORCH_CHECK(e.is_cuda(), "e must be on CUDA");
  int dev = e.get_device();
  c10::cuda::CUDAGuard guard(e.device());
  check_cuda_f32(e, dev, "e");
  check_cuda_f32(cutoff, dev, "cutoff");
  check_cuda_i32(rev, dev, "rev");
  TORCH_CHECK(valid_u8.is_cuda() && valid_u8.get_device() == dev &&
                  valid_u8.scalar_type() == at::kByte && valid_u8.is_contiguous(),
              "valid_u8 must be contiguous CUDA uint8");
  check_cuda_f32(ln_w, dev, "ln_w");
  check_cuda_f32(ln_b, dev, "ln_b");
  TORCH_CHECK(e.dim() == 2, "e must be 2D");
  int64_t E = e.size(0), De = e.size(1);
  int e_i = checked_i32(E, "E");
  int de_i = checked_i32(De, "De");
  checked_i32(2 * De, "2*De");
  TORCH_CHECK(De > 0 && (De % 4) == 0 &&
                  cutoff.dim() == 1 && cutoff.size(0) == E &&
                  rev.dim() == 1 && rev.size(0) == E &&
                  valid_u8.dim() == 1 && valid_u8.size(0) == E &&
                  ln_w.dim() == 1 && ln_w.size(0) == 2 * De &&
                  ln_b.dim() == 1 && ln_b.size(0) == 2 * De,
              "reverse_prenorm shape mismatch");

  auto f32_opts = e.options().dtype(at::kFloat);
  at::Tensor norm_out = at::empty({E, 2 * De}, f32_opts);
  at::Tensor mean_out = at::empty({E}, f32_opts);
  at::Tensor rstd_out = at::empty({E}, f32_opts);
  if (E == 0) return {norm_out, mean_out, rstd_out};
  TORCH_CHECK(is_aligned_16(e.data_ptr<float>()) && is_aligned_16(norm_out.data_ptr<float>()) &&
                  is_aligned_16(ln_w.data_ptr<float>()) && is_aligned_16(ln_b.data_ptr<float>()),
              "16B alignment");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "reverse_prenorm_fwd_kernel");
  const float* ep = e.data_ptr<float>();
  const float* cp = cutoff.data_ptr<float>();
  const int* rp = rev.data_ptr<int>();
  const unsigned char* vp = valid_u8.data_ptr<uint8_t>();
  const float* wp = ln_w.data_ptr<float>();
  const float* bp = ln_b.data_ptr<float>();
  float eps_f = static_cast<float>(eps);
  float* nop = norm_out.data_ptr<float>();
  float* mp = mean_out.data_ptr<float>();
  float* rsp = rstd_out.data_ptr<float>();
  void* args[] = {&ep, &cp, &rp, &vp, &wp, &bp, &e_i, &de_i, &eps_f, &nop, &mp, &rsp};
  unsigned int gx = checked_grid_x((E + 3) / 4, "reverse_prenorm_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {norm_out, mean_out, rstd_out};
}

at::Tensor
reverse_prenorm_b1_op(
    const at::Tensor& d_norm,
    const at::Tensor& e,
    const at::Tensor& cutoff,
    const at::Tensor& rev,
    const at::Tensor& valid_u8,
    const at::Tensor& mean_in,
    const at::Tensor& rstd_in,
    const at::Tensor& ln_w,
    const at::Tensor& d_skip) {
  TORCH_CHECK(e.is_cuda(), "e must be on CUDA");
  int dev = e.get_device();
  c10::cuda::CUDAGuard guard(e.device());
  check_cuda_f32(d_norm, dev, "d_norm");
  check_cuda_f32(e, dev, "e");
  check_cuda_f32(cutoff, dev, "cutoff");
  check_cuda_i32(rev, dev, "rev");
  TORCH_CHECK(valid_u8.is_cuda() && valid_u8.get_device() == dev &&
                  valid_u8.scalar_type() == at::kByte && valid_u8.is_contiguous(),
              "valid_u8 must be contiguous CUDA uint8");
  check_cuda_f32(mean_in, dev, "mean_in");
  check_cuda_f32(rstd_in, dev, "rstd_in");
  check_cuda_f32(ln_w, dev, "ln_w");
  check_cuda_f32(d_skip, dev, "d_skip");

  TORCH_CHECK(e.dim() == 2 && d_norm.dim() == 2 && d_skip.dim() == 2,
              "e/d_norm/d_skip must be 2D");
  int64_t E = e.size(0), De = e.size(1);
  int e_i = checked_i32(E, "E");
  int de_i = checked_i32(De, "De");
  checked_i32(2 * De, "2*De");
  TORCH_CHECK(De > 0 && (De % 4) == 0 &&
                  d_norm.size(0) == E && d_norm.size(1) == 2 * De &&
                  d_skip.sizes() == e.sizes() &&
                  cutoff.dim() == 1 && cutoff.size(0) == E &&
                  rev.dim() == 1 && rev.size(0) == E &&
                  valid_u8.dim() == 1 && valid_u8.size(0) == E &&
                  mean_in.dim() == 1 && mean_in.size(0) == E &&
                  rstd_in.dim() == 1 && rstd_in.size(0) == E &&
                  ln_w.dim() == 1 && ln_w.size(0) == 2 * De,
              "reverse_prenorm_b1 shape mismatch");
  at::Tensor d_e = at::empty_like(e);
  if (E == 0) return d_e;
  TORCH_CHECK(is_aligned_16(d_norm.data_ptr<float>()) && is_aligned_16(e.data_ptr<float>()) &&
                  is_aligned_16(ln_w.data_ptr<float>()) && is_aligned_16(d_skip.data_ptr<float>()) &&
                  is_aligned_16(d_e.data_ptr<float>()), "16B alignment");

  auto f32_opts = e.options().dtype(at::kFloat);
  at::Tensor c1 = at::empty({E}, f32_opts);
  at::Tensor c2 = at::empty({E}, f32_opts);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  const float* dnp = d_norm.data_ptr<float>();
  const float* ep = e.data_ptr<float>();
  const float* cp = cutoff.data_ptr<float>();
  const int* rp = rev.data_ptr<int>();
  const unsigned char* vp = valid_u8.data_ptr<uint8_t>();
  const float* mp = mean_in.data_ptr<float>();
  const float* rsp = rstd_in.data_ptr<float>();
  const float* wp = ln_w.data_ptr<float>();
  float* c1p = c1.data_ptr<float>();
  float* c2p = c2.data_ptr<float>();

  {
    CUfunction fn1 = get_func(dev, "reverse_ln_stats_b1_kernel");
    void* args1[] = {&dnp, &ep, &cp, &rp, &vp, &mp, &rsp, &wp, &e_i, &de_i, &c1p, &c2p};
    unsigned int gx1 = checked_grid_x((E + 3) / 4, "reverse_ln_stats_b1");
    CU_CHECK(cuLaunchKernel(fn1, gx1, 1, 1, 128, 1, 1, 0, stream, args1, nullptr));
  }
  {
    CUfunction fn2 = get_func(dev, "reverse_prenorm_gather_b1_kernel");
    const float* c1c = c1p;
    const float* c2c = c2p;
    const float* skp = d_skip.data_ptr<float>();
    float* dep = d_e.data_ptr<float>();
    void* args2[] = {&dnp, &ep, &cp, &rp, &vp, &mp, &rsp, &c1c, &c2c, &wp, &skp, &e_i, &de_i, &dep};
    int64_t total4 = E * (De / 4);
    unsigned int gx2 = checked_grid_x((total4 + 255) / 256, "reverse_prenorm_gather_b1");
    CU_CHECK(cuLaunchKernel(fn2, gx2, 1, 1, 256, 1, 1, 0, stream, args2, nullptr));
  }
  return d_e;
}

at::Tensor
reverse_postadd_fwd_op(
    const at::Tensor& baseline,
    const at::Tensor& e,
    const at::Tensor& mlp_out,
    const at::Tensor& cutoff) {
  TORCH_CHECK(baseline.is_cuda(), "baseline must be on CUDA");
  int dev = baseline.get_device();
  c10::cuda::CUDAGuard guard(baseline.device());
  check_cuda_f32(baseline, dev, "baseline");
  check_cuda_f32(e, dev, "e");
  check_cuda_f32(mlp_out, dev, "mlp_out");
  check_cuda_f32(cutoff, dev, "cutoff");
  TORCH_CHECK(baseline.dim() == 2 && e.dim() == 2 && mlp_out.dim() == 2 &&
                  e.sizes() == baseline.sizes() && mlp_out.sizes() == baseline.sizes() &&
                  cutoff.dim() == 1 && cutoff.size(0) == baseline.size(0),
              "reverse_postadd shape mismatch");
  int64_t E = baseline.size(0), De = baseline.size(1);
  int e_i = checked_i32(E, "E");
  int de_i = checked_i32(De, "De");
  TORCH_CHECK(De > 0 && (De % 4) == 0, "De % 4 == 0 required");
  at::Tensor out = at::empty_like(baseline);
  if (E == 0) return out;
  TORCH_CHECK(is_aligned_16(baseline.data_ptr<float>()) && is_aligned_16(e.data_ptr<float>()) &&
                  is_aligned_16(mlp_out.data_ptr<float>()) && is_aligned_16(out.data_ptr<float>()),
              "16B alignment");

  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "reverse_postadd_fwd_kernel");
  const float* bp = baseline.data_ptr<float>();
  const float* ep = e.data_ptr<float>();
  const float* mop = mlp_out.data_ptr<float>();
  const float* cp = cutoff.data_ptr<float>();
  float* op = out.data_ptr<float>();
  void* args[] = {&bp, &ep, &mop, &cp, &e_i, &de_i, &op};
  int64_t total4 = E * (De / 4);
  unsigned int gx = checked_grid_x((total4 + 255) / 256, "reverse_postadd_fwd");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out;
}

at::Tensor
add_scaled_op(const at::Tensor& a, const at::Tensor& b, double scale) {
  TORCH_CHECK(a.is_cuda(), "a must be on CUDA");
  int dev = a.get_device();
  c10::cuda::CUDAGuard guard(a.device());
  check_cuda_f32(a, dev, "a");
  check_cuda_f32(b, dev, "b");
  TORCH_CHECK(a.sizes() == b.sizes(), "add_scaled shape mismatch");
  at::Tensor out = at::empty_like(a);
  int64_t n = a.numel();
  if (n == 0) return out;
  TORCH_CHECK((n % 4) == 0 && is_aligned_16(a.data_ptr<float>()) &&
                  is_aligned_16(b.data_ptr<float>()) && is_aligned_16(out.data_ptr<float>()),
              "16B alignment");
  long long n4 = n / 4;
  float sc_f = static_cast<float>(scale);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CUfunction fn = get_func(dev, "add_scaled_kernel");
  const float* ap = a.data_ptr<float>();
  const float* bp = b.data_ptr<float>();
  float* op = out.data_ptr<float>();
  void* args[] = {&ap, &bp, &sc_f, &n4, &op};
  unsigned int gx = checked_grid_x((n4 + 255) / 256, "add_scaled");
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return out;
}

}  // namespace

TORCH_LIBRARY(sm120_eval_fp32, m) {
  m.def("eval_sgemm_3xtf32(Tensor A, Tensor B, Tensor? bias, Tensor? D, bool trans_b, float scale, float beta) -> Tensor");
  m.def("eval_sgemm_3xtf32_out(Tensor A, Tensor B, Tensor? bias, Tensor? D, Tensor(a!) C_out, bool trans_b, float scale, float beta) -> Tensor(a!)");
  m.def("eval_sgemm_3xfp16_presplit(Tensor A, Tensor B_hi, Tensor B_lo, Tensor? bias, Tensor? D, float scale, float beta) -> Tensor");
  m.def("eval_sgemm_3xfp16_presplit_out(Tensor A, Tensor B_hi, Tensor B_lo, Tensor? bias, Tensor? D, Tensor(a!) C_out, float scale, float beta) -> Tensor(a!)");
  m.def("classify_csr_buckets(Tensor row_ptr, int N) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("fast_reverse_edges(Tensor senders, Tensor receivers, Tensor shifts_i64, Tensor s_row_ptr, Tensor s_csr_edges) -> (Tensor, Tensor, Tensor)");
  m.def("eval_attn_fwd(Tensor qkv, Tensor cutoff, Tensor row_ptr, Tensor csr_edges, Tensor c32, int n32, Tensor c64, int n64, Tensor c128, int n128, Tensor cgt128, int ngt128, int N, int H, int Dh, float scale, float eps) -> (Tensor, Tensor)");
  m.def("eval_attn_b1(Tensor qkv, Tensor cutoff, Tensor out, Tensor lse, Tensor d_out, Tensor row_ptr, Tensor csr_edges, Tensor c32, int n32, Tensor c64, int n64, Tensor c128, int n128, Tensor cgt128, int ngt128, int N, int H, int Dh, float scale, float eps) -> (Tensor, Tensor)");
  m.def("eval_attn_1q_fwd(Tensor q_nodes, Tensor kv, Tensor cutoff, Tensor row_ptr, Tensor csr_edges, int N, int H, int Dh, float scale, float eps) -> (Tensor, Tensor)");
  m.def("eval_attn_1q_b1(Tensor q_nodes, Tensor kv, Tensor cutoff, Tensor out_nodes, Tensor lse_nodes, Tensor d_out, Tensor row_ptr, Tensor csr_edges, int N, int H, int Dh, float scale, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("rmsnorm_fwd(Tensor x, Tensor? weight, float eps) -> (Tensor, Tensor)");
  m.def("rmsnorm_b1(Tensor dy, Tensor x, Tensor? weight, Tensor rstd, Tensor? dx_skip) -> Tensor");
  m.def("split_rmsnorm_fwd(Tensor nodes, Tensor edges, Tensor? weight, float eps) -> (Tensor, Tensor)");
  m.def("split_rmsnorm_b1(Tensor dy, Tensor nodes, Tensor edges, Tensor? weight, Tensor rstd, Tensor? d_edges_skip) -> (Tensor, Tensor)");
  m.def("swiglu_fwd(Tensor vg, bool standard_swiglu) -> Tensor");
  m.def("swiglu_b1(Tensor dout, Tensor vg, bool standard_swiglu) -> Tensor");
  m.def("silu_fwd(Tensor x) -> Tensor");
  m.def("silu_b1(Tensor dy, Tensor x) -> Tensor");
  m.def("reverse_prenorm_fwd(Tensor e, Tensor cutoff, Tensor rev, Tensor valid_u8, Tensor ln_w, Tensor ln_b, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("reverse_prenorm_b1(Tensor d_norm, Tensor e, Tensor cutoff, Tensor rev, Tensor valid_u8, Tensor mean_in, Tensor rstd_in, Tensor ln_w, Tensor d_skip) -> Tensor");
  m.def("reverse_postadd_fwd(Tensor baseline, Tensor e, Tensor mlp_out, Tensor cutoff) -> Tensor");
  m.def("add_scaled(Tensor a, Tensor b, float scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(sm120_eval_fp32, CUDA, m) {
  m.impl("eval_sgemm_3xtf32", &eval_sgemm_3xtf32_op);
  m.impl("eval_sgemm_3xtf32_out", &eval_sgemm_3xtf32_out_op);
  m.impl("eval_sgemm_3xfp16_presplit", &eval_sgemm_3xfp16_presplit_op);
  m.impl("eval_sgemm_3xfp16_presplit_out", &eval_sgemm_3xfp16_presplit_out_op);
  m.impl("classify_csr_buckets", &classify_csr_buckets_op);
  m.impl("fast_reverse_edges", &fast_reverse_edges_op);
  m.impl("eval_attn_fwd", &eval_attn_fwd_op);
  m.impl("eval_attn_b1", &eval_attn_b1_op);
  m.impl("eval_attn_1q_fwd", &eval_attn_1q_fwd_op);
  m.impl("eval_attn_1q_b1", &eval_attn_1q_b1_op);
  m.impl("rmsnorm_fwd", &rmsnorm_fwd_op);
  m.impl("rmsnorm_b1", &rmsnorm_b1_op);
  m.impl("split_rmsnorm_fwd", &split_rmsnorm_fwd_op);
  m.impl("split_rmsnorm_b1", &split_rmsnorm_b1_op);
  m.impl("swiglu_fwd", &swiglu_fwd_op);
  m.impl("swiglu_b1", &swiglu_b1_op);
  m.impl("silu_fwd", &silu_fwd_op);
  m.impl("silu_b1", &silu_b1_op);
  m.impl("reverse_prenorm_fwd", &reverse_prenorm_fwd_op);
  m.impl("reverse_prenorm_b1", &reverse_prenorm_b1_op);
  m.impl("reverse_postadd_fwd", &reverse_postadd_fwd_op);
  m.impl("add_scaled", &add_scaled_op);
}
