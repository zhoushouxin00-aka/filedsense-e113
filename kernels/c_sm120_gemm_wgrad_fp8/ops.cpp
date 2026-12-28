// C++17 ATen + CUDA Driver wrapper for SM120a Native MXFP8 / FP8-Tile Full-TMA Wgrad GEMM.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

#include "kernels_fp8_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr uint32_t kSmemWs16_128x256 = 3 * 24576 + 2 * 12288 + 2 * 384 + 256; // 99328 B
constexpr uint32_t kSmemWs8_128x128  = 2 * 16384 + 2 * 8192  + 2 * 256 + 256; // 49920 B
constexpr uint32_t kSmemPure_128x256 = 4 * 24576 + 128;                       // 98432 B
constexpr uint32_t kSmemPure_128x128 = 3 * 16384 + 128;                       // 49280 B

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

struct DeviceState {
  std::atomic<bool> loaded{false};
  int sm_count = 110;
  CUmodule mod = nullptr;
  // [mode: 0=mxfp8, 1=fp8_tile]
  CUfunction fn_ws16_single[2] = {};
  CUfunction fn_ws16_dual[2] = {};
  CUfunction fn_ws8_single[2] = {};
  CUfunction fn_ws8_dual[2] = {};
  int occ_ws8[2] = {2, 2};
  CUfunction fn_quant_pair = nullptr;
  CUfunction fn_quant_single_bf16 = nullptr;
  CUfunction fn_quant_single_f32 = nullptr;
  CUfunction fn_quant_quad_bf16 = nullptr;
  CUfunction fn_pure_mxfp8 = nullptr;
  CUfunction fn_pure_mxfp8_dual = nullptr;
  CUfunction fn_pure_mxfp8_128 = nullptr;
  CUfunction fn_pure_mxfp8_128_dual = nullptr;
  CUfunction fn_cast_dy_colsum_w256 = nullptr;
  CUfunction fn_rms_fwd_w256 = nullptr;
  CUfunction fn_rms_res_b1_w256 = nullptr;
  CUfunction fn_rms_b2_proj_w256 = nullptr;
  CUfunction fn_ln_fwd_w512 = nullptr;
  CUfunction fn_ln_b2_w512 = nullptr;
  CUfunction fn_rms_split_fwd_w256 = nullptr;
  CUfunction fn_rms_split_b1_w256 = nullptr;
  CUfunction fn_rms_split_b2_w256 = nullptr;
  int occ_pure128 = 2;
};

std::mutex g_mutex;
std::array<DeviceState, kMaxDevices> g_state;
// P0-9: Per-(device, stream) scratch cache for eager pre-quantized mode (capture allocates private tensor)
std::mutex g_pq_mutex;
std::map<std::pair<int, CUstream>, at::Tensor> g_pq_by_stream;

inline bool tensors_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (a.device() != b.device()) return false;
  const uintptr_t a_start = reinterpret_cast<uintptr_t>(a.data_ptr());
  const uintptr_t a_end   = a_start + static_cast<size_t>(a.numel()) * a.element_size();
  const uintptr_t b_start = reinterpret_cast<uintptr_t>(b.data_ptr());
  const uintptr_t b_end   = b_start + static_cast<size_t>(b.numel()) * b.element_size();
  return (a_start < b_end) && (b_start < a_end);
}

inline void check_out_f32_2d(const at::Tensor& C, int dev, int64_t M, int64_t N, const char* ctx) {
  TORCH_CHECK(C.is_cuda() && C.get_device() == dev && C.dtype() == at::kFloat &&
              C.dim() == 2 && C.is_contiguous() && C.size(0) == M && C.size(1) == N,
              ctx, ": invalid out tensor (expected contiguous CUDA fp32 [", M, ", ", N, "] on same device)");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(C.data_ptr()) & 15u) == 0,
              ctx, ": out tensor must be 16B aligned");
}

inline void check_2d_f32_aligned16(const at::Tensor& t, int dev, int64_t rows, int64_t cols, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.dtype() == at::kFloat &&
              t.dim() == 2 && t.is_contiguous() && t.size(0) == rows && t.size(1) == cols,
              name, ": expected contiguous CUDA fp32 [", rows, ", ", cols, "] on same device");
  TORCH_CHECK(rows == 0 || (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0,
              name, ": 16B alignment required");
}

inline void check_2d_bf16_aligned8(const at::Tensor& t, int dev, int64_t rows, int64_t cols, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.dtype() == at::kBFloat16 &&
              t.dim() == 2 && t.is_contiguous() && t.size(0) == rows && t.size(1) == cols,
              name, ": expected contiguous CUDA bf16 [", rows, ", ", cols, "] on same device");
  TORCH_CHECK(rows == 0 || (reinterpret_cast<uintptr_t>(t.data_ptr()) & 7u) == 0,
              name, ": 8B alignment required");
}

inline void check_1d_f32(const at::Tensor& t, int dev, int64_t len, bool align16, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.dtype() == at::kFloat &&
              t.dim() == 1 && t.is_contiguous() && t.size(0) == len,
              name, ": expected contiguous CUDA fp32 [", len, "] on same device");
  if (align16 && len > 0) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0, name, ": 16B alignment required");
  }
}

inline void ensure_cuda_ctx(int dev) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, dev) == CUDA_SUCCESS) {
      CUcontext pctx = nullptr;
      if (cuDevicePrimaryCtxRetain(&pctx, cu_dev) == CUDA_SUCCESS && pctx != nullptr) {
        cuCtxSetCurrent(pctx);
        cuDevicePrimaryCtxRelease(cu_dev);
      }
    }
  }
}

DeviceState& get_state(int dev) {
  ensure_cuda_ctx(dev);
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device: ", dev);
  if (g_state[dev].loaded.load(std::memory_order_acquire)) return g_state[dev];
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_state[dev].loaded.load(std::memory_order_relaxed)) return g_state[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceState& st = g_state[dev];
  CUdevice cu_dev = 0;
  CU_CHECK(cuCtxGetDevice(&cu_dev));
  CU_CHECK(cuDeviceGetAttribute(&st.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_dev));

  CU_CHECK(cuModuleLoadData(&st.mod, kKernelsFp8Sm120Cubin));

  const char* suf[2] = {"mxfp8", "fp8_tile"};
  for (int m = 0; m < 2; ++m) {
    std::string s16 = std::string("wgrad_ws16_128x256_single_") + suf[m];
    std::string d16 = std::string("wgrad_ws16_128x256_dual_") + suf[m];
    std::string s8  = std::string("wgrad_ws8_128x128_single_") + suf[m];
    std::string d8  = std::string("wgrad_ws8_128x128_dual_") + suf[m];
    CU_CHECK(cuModuleGetFunction(&st.fn_ws16_single[m], st.mod, s16.c_str()));
    CU_CHECK(cuModuleGetFunction(&st.fn_ws16_dual[m],   st.mod, d16.c_str()));
    CU_CHECK(cuModuleGetFunction(&st.fn_ws8_single[m],  st.mod, s8.c_str()));
    CU_CHECK(cuModuleGetFunction(&st.fn_ws8_dual[m],    st.mod, d8.c_str()));
    CU_CHECK(cuFuncSetAttribute(st.fn_ws16_single[m], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemWs16_128x256));
    CU_CHECK(cuFuncSetAttribute(st.fn_ws16_dual[m],   CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemWs16_128x256));
    CU_CHECK(cuFuncSetAttribute(st.fn_ws8_single[m],  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemWs8_128x128));
    CU_CHECK(cuFuncSetAttribute(st.fn_ws8_dual[m],    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemWs8_128x128));
    int occ = 1;
    cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, st.fn_ws8_single[m], 256, kSmemWs8_128x128);
    st.occ_ws8[m] = std::max(1, occ);
  }
  CU_CHECK(cuModuleGetFunction(&st.fn_quant_pair, st.mod, "quant_pair_bf16_to_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_quant_single_bf16, st.mod, "quant_single_bf16_to_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_quant_single_f32, st.mod, "quant_single_f32_to_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_quant_quad_bf16, st.mod, "quant_quad_bf16_to_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_pure_mxfp8, st.mod, "wgrad_pure_mxfp8_128x256_k64_s4"));
  CU_CHECK(cuModuleGetFunction(&st.fn_pure_mxfp8_dual, st.mod, "wgrad_pure_mxfp8_128x256_dual_k64_s4"));
  CU_CHECK(cuModuleGetFunction(&st.fn_pure_mxfp8_128, st.mod, "wgrad_pure_mxfp8_128x128_single_k64_s3"));
  CU_CHECK(cuModuleGetFunction(&st.fn_pure_mxfp8_128_dual, st.mod, "wgrad_pure_mxfp8_128x128_dual_k64_s3"));
  CU_CHECK(cuModuleGetFunction(&st.fn_cast_dy_colsum_w256, st.mod, "cast_dy_colsum_w256_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_rms_fwd_w256, st.mod, "rms_fwd_w256_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_rms_res_b1_w256, st.mod, "rms_res_b1_proj_w256_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_rms_b2_proj_w256, st.mod, "rms_b2_proj_w256_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_ln_fwd_w512, st.mod, "ln_fwd_w512_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_ln_b2_w512, st.mod, "ln_b2_w512_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_rms_split_fwd_w256, st.mod, "rms_split_fwd_w256_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_rms_split_b1_w256, st.mod, "rms_split_b1_proj_w256_mxfp8"));
  CU_CHECK(cuModuleGetFunction(&st.fn_rms_split_b2_w256, st.mod, "rms_split_b2_proj_w256_mxfp8"));
  CU_CHECK(cuFuncSetAttribute(st.fn_pure_mxfp8, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemPure_128x256));
  CU_CHECK(cuFuncSetAttribute(st.fn_pure_mxfp8_dual, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemPure_128x256));
  CU_CHECK(cuFuncSetAttribute(st.fn_pure_mxfp8_128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemPure_128x128));
  CU_CHECK(cuFuncSetAttribute(st.fn_pure_mxfp8_128_dual, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemPure_128x128));
  int occ128 = 1;
  cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ128, st.fn_pure_mxfp8_128, 256, kSmemPure_128x128);
  st.occ_pure128 = std::max(1, occ128);

  st.loaded.store(true, std::memory_order_release);
  return st;
}

at::Tensor get_pq_buf(int dev, CUstream stream, size_t need) {
  auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev);
  if (at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None) {
    return at::empty({static_cast<int64_t>(std::max<size_t>(need, 256))}, opts);
  }
  std::lock_guard<std::mutex> lock(g_pq_mutex);
  auto key = std::make_pair(dev, stream);
  auto it = g_pq_by_stream.find(key);
  if (it == g_pq_by_stream.end() || static_cast<size_t>(it->second.numel()) < need) {
    size_t alloc_sz = std::max(need, static_cast<size_t>(64ULL << 20));
    it = g_pq_by_stream.insert_or_assign(key, at::empty({static_cast<int64_t>(alloc_sz)}, opts)).first;
  }
  return it->second;
}

CUtensorMap make_tma_2d_bf16(const void* base_ptr, int rows_k, int cols_mn) {
  CUtensorMap map{};
  cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(cols_mn), static_cast<cuuint64_t>(rows_k)};
  cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols_mn) * 2ULL};
  cuuint32_t box_dim[2] = {64u, 32u};
  cuuint32_t elem_strides[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base_ptr),
      global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

CUtensorMap make_tma_2d_fp8_64b(const void* base_ptr, int total_rows) {
  CUtensorMap map{};
  cuuint64_t global_dim[2] = {64ULL, static_cast<cuuint64_t>(total_rows)};
  cuuint64_t global_strides[1] = {64ULL};
  cuuint32_t box_dim[2] = {64u, 128u};
  cuuint32_t elem_strides[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base_ptr),
      global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

CUtensorMap make_tma_2d_f32(void* base_ptr, int rows_m, int cols_n) {
  CUtensorMap map{};
  cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(cols_n), static_cast<cuuint64_t>(rows_m)};
  cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols_n) * 4ULL};
  cuuint32_t box_dim[2] = {32u, 64u};
  cuuint32_t elem_strides[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, base_ptr,
      global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

at::Tensor wgrad_fp8_single_launch(
    const at::Tensor& a,
    const at::Tensor& b,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one,
    int64_t mode,
    int64_t sm_limit) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.get_device() == b.get_device(), "Same CUDA device required");
  TORCH_CHECK(a.dtype() == at::kBFloat16 && b.dtype() == at::kBFloat16, "bf16 required");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.is_contiguous() && b.is_contiguous(), "2D contig");
  TORCH_CHECK(a.size(0) == b.size(0), "K mismatch");

  const int64_t K = a.size(0);
  const int64_t M = a.size(1);
  const int64_t N = b.size(1);
  TORCH_CHECK((M % 128 == 0) && (N % 128 == 0), "M and N must be multiples of 128");
  TORCH_CHECK((K == 0 || M == 0 || (reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0) &&
              (K == 0 || N == 0 || (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) == 0), "16B align required");

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(a.device());
  at::Tensor C;
  if (out_opt.has_value()) {
    C = out_opt.value();
    check_out_f32_2d(C, dev, M, N, "wgrad_single");
    TORCH_CHECK(!tensors_overlap(C, a) && !tensors_overlap(C, b), "wgrad_single: out must not alias inputs");
  } else {
    TORCH_CHECK(!beta_one, "beta_one=1 requires out");
    C = at::empty({M, N}, a.options().dtype(at::kFloat));
  }

  if (K == 0 || M == 0 || N == 0) {
    if (!beta_one) C.zero_();
    return C;
  }

  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int eff_sm = (sm_limit > 0) ? std::min<int>(static_cast<int>(sm_limit), st.sm_count) : st.sm_count;

  // Mode 2: Pre-Quantized MXFP8 (P0-7: cleanly route N%256!=0 to 128x128 pure kernel!)
  if (mode == 2) {
    const int64_t Kp = (K + 63) & ~63LL;
    const size_t sz_af = static_cast<size_t>(Kp) * M;
    const size_t sz_as = static_cast<size_t>(Kp / 32) * M;
    const size_t sz_bf = static_cast<size_t>(Kp) * N;
    const size_t sz_bs = static_cast<size_t>(Kp / 32) * N;
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    const size_t o_as = align256(sz_af);
    const size_t o_bf = align256(o_as + sz_as);
    const size_t o_bs = align256(o_bf + sz_bf);
    const size_t tot = align256(o_bs + sz_bs);
    at::Tensor pq_buf_t = get_pq_buf(dev, stream, tot);
    uint8_t* pq_ptr = pq_buf_t.data_ptr<uint8_t>();

    uint8_t* dAf = pq_ptr;
    uint8_t* dAs = pq_ptr + o_as;
    uint8_t* dBf = pq_ptr + o_bf;
    uint8_t* dBs = pq_ptr + o_bs;

    const void* ap = a.data_ptr();
    const void* bp = b.data_ptr();
    int m_i = static_cast<int>(M), n_i = static_cast<int>(N);
    int k_i = static_cast<int>(K), kp_i = static_cast<int>(Kp);
    void* q_args[] = {&ap, &m_i, &bp, &n_i, &k_i, &kp_i, &dAf, &dAs, &dBf, &dBs};
    CU_CHECK(cuLaunchKernel(st.fn_quant_pair, static_cast<unsigned int>(eff_sm * 4), 1, 1,
                            128, 1, 1, 0, stream, q_args, nullptr));

    const bool use_128 = (N % 256 != 0);
    const int64_t bn = use_128 ? 128 : 256;
    const int64_t num_tiles = (M / 128) * (N / bn);
    const int64_t k_tiles = Kp / 64;
    const int64_t total_work = num_tiles * k_tiles;
    TORCH_CHECK(total_work <= static_cast<int64_t>(UINT32_MAX), "total_work exceeds uint32_t range");
    const int64_t max_ctas = use_128 ? static_cast<int64_t>(eff_sm) * st.occ_pure128 : static_cast<int64_t>(eff_sm);
    const int64_t grid_ctas = std::max<int64_t>(1, std::min<int64_t>(max_ctas, total_work));
    const bool is_full_only = (grid_ctas <= num_tiles) && (num_tiles % grid_ctas == 0);
    if (!is_full_only && !beta_one) {
      TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                  reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                  "cudaMemsetAsync C failed");
    }
    CUtensorMap ta = make_tma_2d_fp8_64b(dAf, static_cast<int>((Kp / 64) * M));
    CUtensorMap tb = make_tma_2d_fp8_64b(dBf, static_cast<int>((Kp / 64) * N));
    CUtensorMap tc = make_tma_2d_f32(C.data_ptr(), m_i, n_i);
    int beta_i = static_cast<int>(beta_one != 0);
    void* g_args[] = {&ta, &tb, &tc, &dAs, &dBs, &m_i, &n_i, &kp_i, &beta_i};
    if (use_128) {
      CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8_128, static_cast<unsigned int>(grid_ctas), 1, 1,
                              256, 1, 1, kSmemPure_128x128, stream, g_args, nullptr));
    } else {
      CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8, static_cast<unsigned int>(grid_ctas), 1, 1,
                              256, 1, 1, kSmemPure_128x256, stream, g_args, nullptr));
    }
    return C;
  }

  const int m_idx = (mode == 1) ? 1 : 0;
  const bool use_ws16 = (N % 256 == 0);
  const int64_t bm = 128;
  const int64_t bn = use_ws16 ? 256 : 128;
  const int64_t num_tiles = (M / bm) * (N / bn);
  const int64_t k_tiles = (K + 31) / 32;
  const int64_t total_work = num_tiles * k_tiles;
    TORCH_CHECK(total_work <= static_cast<int64_t>(UINT32_MAX), "total_work exceeds uint32_t range");

  const int64_t ws_bytes = 2LL * K * (M + N);
  int64_t grid_ctas;
  int k_lockstep = 0;
  if (use_ws16) {
    if (ws_bytes > 96LL * 1024LL * 1024LL && num_tiles <= 16 && eff_sm >= num_tiles) {
      grid_ctas = (eff_sm / num_tiles) * num_tiles;
      k_lockstep = 1;
    } else {
      grid_ctas = std::min<int64_t>(eff_sm, total_work);
    }
  } else {
    int max_c = eff_sm * st.occ_ws8[m_idx];
    if (ws_bytes > 96LL * 1024LL * 1024LL && num_tiles <= 16 && max_c >= num_tiles) {
      grid_ctas = (max_c / num_tiles) * num_tiles;
      k_lockstep = 1;
    } else {
      grid_ctas = std::min<int64_t>(max_c, total_work);
    }
  }
  if (grid_ctas < 1) grid_ctas = 1;

  const bool is_full_only = (k_lockstep == 0) && (grid_ctas <= num_tiles) && (num_tiles % grid_ctas == 0);
  if (!is_full_only && !beta_one) {
    TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                "cudaMemsetAsync C failed");
  }

  CUtensorMap ta = make_tma_2d_bf16(a.data_ptr(), static_cast<int>(K), static_cast<int>(M));
  CUtensorMap tb = make_tma_2d_bf16(b.data_ptr(), static_cast<int>(K), static_cast<int>(N));
  CUtensorMap tc = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));

  int m_i = static_cast<int>(M), n_i = static_cast<int>(N), k_i = static_cast<int>(K);
  int beta_i = static_cast<int>(beta_one != 0);
  void* args[] = {&ta, &tb, &tc, &m_i, &n_i, &k_i, &beta_i, &k_lockstep};

  if (use_ws16) {
    CU_CHECK(cuLaunchKernel(st.fn_ws16_single[m_idx], static_cast<unsigned int>(grid_ctas), 1, 1,
                            512, 1, 1, kSmemWs16_128x256, stream, args, nullptr));
  } else {
    CU_CHECK(cuLaunchKernel(st.fn_ws8_single[m_idx], static_cast<unsigned int>(grid_ctas), 1, 1,
                            256, 1, 1, kSmemWs8_128x128, stream, args, nullptr));
  }
  return C;
}

at::Tensor wgrad_fp8_dual_launch(
    const at::Tensor& a1,
    const at::Tensor& b1,
    const at::Tensor& a2,
    const at::Tensor& b2,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one,
    int64_t mode,
    int64_t sm_limit) {
  TORCH_CHECK(a1.is_cuda() && b1.is_cuda() && a2.is_cuda() && b2.is_cuda(), "CUDA required");
  const int dev = a1.get_device();
  TORCH_CHECK(b1.get_device() == dev && a2.get_device() == dev && b2.get_device() == dev, "Same CUDA device required");
  TORCH_CHECK(a1.dtype() == at::kBFloat16 && b1.dtype() == at::kBFloat16 &&
              a2.dtype() == at::kBFloat16 && b2.dtype() == at::kBFloat16, "bf16 required");
  TORCH_CHECK(a1.dim() == 2 && b1.dim() == 2 && a2.dim() == 2 && b2.dim() == 2, "2D required");
  TORCH_CHECK(a1.is_contiguous() && b1.is_contiguous() && a2.is_contiguous() && b2.is_contiguous(), "contig");
  TORCH_CHECK(a1.size(0) == b1.size(0) && a2.size(0) == b2.size(0), "K mismatch");
  TORCH_CHECK(a1.size(1) == a2.size(1) && b1.size(1) == b2.size(1), "M/N mismatch");

  const int64_t K1 = a1.size(0), K2 = a2.size(0);
  const int64_t M = a1.size(1), N = b1.size(1);
  TORCH_CHECK((M % 128 == 0) && (N % 128 == 0), "M and N must be multiples of 128");
  TORCH_CHECK((K1 == 0 || M == 0 || (reinterpret_cast<uintptr_t>(a1.data_ptr()) & 15) == 0) &&
              (K1 == 0 || N == 0 || (reinterpret_cast<uintptr_t>(b1.data_ptr()) & 15) == 0) &&
              (K2 == 0 || M == 0 || (reinterpret_cast<uintptr_t>(a2.data_ptr()) & 15) == 0) &&
              (K2 == 0 || N == 0 || (reinterpret_cast<uintptr_t>(b2.data_ptr()) & 15) == 0), "16B align required");

  c10::cuda::CUDAGuard guard(a1.device());
  at::Tensor C;
  if (out_opt.has_value()) {
    C = out_opt.value();
    check_out_f32_2d(C, dev, M, N, "wgrad_dual");
    TORCH_CHECK(!tensors_overlap(C, a1) && !tensors_overlap(C, b1) &&
                !tensors_overlap(C, a2) && !tensors_overlap(C, b2), "wgrad_dual: out must not alias inputs");
  } else {
    TORCH_CHECK(!beta_one, "beta_one=1 requires out");
    C = at::empty({M, N}, a1.options().dtype(at::kFloat));
  }

  if ((K1 == 0 && K2 == 0) || M == 0 || N == 0) {
    if (!beta_one) C.zero_();
    return C;
  }
  if (K1 == 0) return wgrad_fp8_single_launch(a2, b2, C, beta_one, mode, sm_limit);
  if (K2 == 0) return wgrad_fp8_single_launch(a1, b1, C, beta_one, mode, sm_limit);

  // If combined working set exceeds L2 capacity, split into 2 sequential single launches
  const int64_t total_input_bytes = 2LL * ((K1 + K2) * (M + N));
  if (total_input_bytes > 112LL * 1024LL * 1024LL && M * N <= 262144) {
    wgrad_fp8_single_launch(a1, b1, C, beta_one, mode, sm_limit);
    return wgrad_fp8_single_launch(a2, b2, C, 1, mode, sm_limit);
  }

  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int eff_sm = (sm_limit > 0) ? std::min<int>(static_cast<int>(sm_limit), st.sm_count) : st.sm_count;
  if (mode == 2) {
    const int64_t K1p = (K1 + 63) & ~63LL;
    const int64_t K2p = (K2 + 63) & ~63LL;
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    const size_t sz_a1f = static_cast<size_t>(K1p) * M, sz_a1s = static_cast<size_t>(K1p / 32) * M;
    const size_t sz_b1f = static_cast<size_t>(K1p) * N, sz_b1s = static_cast<size_t>(K1p / 32) * N;
    const size_t sz_a2f = static_cast<size_t>(K2p) * M, sz_a2s = static_cast<size_t>(K2p / 32) * M;
    const size_t sz_b2f = static_cast<size_t>(K2p) * N, sz_b2s = static_cast<size_t>(K2p / 32) * N;
    const size_t o_a1s = align256(sz_a1f);
    const size_t o_b1f = align256(o_a1s + sz_a1s);
    const size_t o_b1s = align256(o_b1f + sz_b1f);
    const size_t o_a2f = align256(o_b1s + sz_b1s);
    const size_t o_a2s = align256(o_a2f + sz_a2f);
    const size_t o_b2f = align256(o_a2s + sz_a2s);
    const size_t o_b2s = align256(o_b2f + sz_b2f);
    const size_t tot = align256(o_b2s + sz_b2s);
    at::Tensor pq_buf_t = get_pq_buf(dev, stream, tot);
    uint8_t* pq_ptr = pq_buf_t.data_ptr<uint8_t>();

    uint8_t* dA1f = pq_ptr;
    uint8_t* dA1s = pq_ptr + o_a1s;
    uint8_t* dB1f = pq_ptr + o_b1f;
    uint8_t* dB1s = pq_ptr + o_b1s;
    uint8_t* dA2f = pq_ptr + o_a2f;
    uint8_t* dA2s = pq_ptr + o_a2s;
    uint8_t* dB2f = pq_ptr + o_b2f;
    uint8_t* dB2s = pq_ptr + o_b2s;

    const void* a1p = a1.data_ptr(); const void* b1p = b1.data_ptr();
    const void* a2p = a2.data_ptr(); const void* b2p = b2.data_ptr();
    int k1_i = static_cast<int>(K1), k1p_i = static_cast<int>(K1p);
    int k2_i = static_cast<int>(K2), k2p_i = static_cast<int>(K2p);
    int m_i = static_cast<int>(M), n_i = static_cast<int>(N);
    void* q_args[] = {&a1p, &b1p, &k1_i, &k1p_i, &a2p, &b2p, &k2_i, &k2p_i, &m_i, &n_i,
                      &dA1f, &dA1s, &dB1f, &dB1s, &dA2f, &dA2s, &dB2f, &dB2s};
    CU_CHECK(cuLaunchKernel(st.fn_quant_quad_bf16, static_cast<unsigned int>(eff_sm * 4), 1, 1,
                            128, 1, 1, 0, stream, q_args, nullptr));

    const bool use_128 = (N % 256 != 0) || ((M * N <= 8388608) && !(M >= 2048 && (K1p + K2p) >= 32768));
    const int64_t bn = use_128 ? 128 : 256;
    const int64_t num_tiles = (M / 128) * (N / bn);
    const int64_t k_tiles = (K1p / 64) + (K2p / 64);
    const int64_t total_work = num_tiles * k_tiles;
    TORCH_CHECK(total_work <= static_cast<int64_t>(UINT32_MAX), "total_work exceeds uint32_t range");
    const int64_t max_ctas = use_128 ? static_cast<int64_t>(eff_sm) * st.occ_pure128 : static_cast<int64_t>(eff_sm);
    const int64_t grid_ctas = std::max<int64_t>(1, std::min<int64_t>(max_ctas, total_work));
    const bool is_full_only = (grid_ctas <= num_tiles) && (num_tiles % grid_ctas == 0);
    if (!is_full_only && !beta_one) {
      TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                  reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                  "cudaMemsetAsync C failed");
    }
    CUtensorMap ta1 = make_tma_2d_fp8_64b(dA1f, static_cast<int>((K1p / 64) * M));
    CUtensorMap tb1 = make_tma_2d_fp8_64b(dB1f, static_cast<int>((K1p / 64) * N));
    CUtensorMap ta2 = make_tma_2d_fp8_64b(dA2f, static_cast<int>((K2p / 64) * M));
    CUtensorMap tb2 = make_tma_2d_fp8_64b(dB2f, static_cast<int>((K2p / 64) * N));
    CUtensorMap tc  = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));
    int beta_i = static_cast<int>(beta_one != 0);
    void* g_args[] = {&ta1, &tb1, &ta2, &tb2, &tc, &dA1s, &dB1s, &dA2s, &dB2s,
                      &m_i, &n_i, &k1p_i, &k2p_i, &beta_i};
    if (use_128) {
      CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8_128_dual, static_cast<unsigned int>(grid_ctas), 1, 1,
                              256, 1, 1, kSmemPure_128x128, stream, g_args, nullptr));
    } else {
      CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8_dual, static_cast<unsigned int>(grid_ctas), 1, 1,
                              256, 1, 1, kSmemPure_128x256, stream, g_args, nullptr));
    }
    return C;
  }
  const int m_idx = (mode == 1) ? 1 : 0;

  // Prefer WS16 128x256 when N % 256 == 0 (exception: 1024x2048 small-K has 64 tiles of 128x256 vs 128 tiles of 128x128!)
  const bool use_ws16 = (N % 256 == 0);
  const int64_t bm = 128, bn = use_ws16 ? 256 : 128;
  const int64_t num_tiles = (M / bm) * (N / bn);
  const int64_t k_tiles = (K1 + 31) / 32 + (K2 + 31) / 32;
  const int64_t total_work = num_tiles * k_tiles;
    TORCH_CHECK(total_work <= static_cast<int64_t>(UINT32_MAX), "total_work exceeds uint32_t range");

  const int64_t ws_bytes = 2LL * (K1 + K2) * (M + N);
  int64_t grid_ctas;
  int k_lockstep = 0;
  if (use_ws16) {
    if (ws_bytes > 96LL * 1024LL * 1024LL && num_tiles <= 16 && eff_sm >= num_tiles) {
      grid_ctas = (eff_sm / num_tiles) * num_tiles;
      k_lockstep = 1;
    } else {
      grid_ctas = std::min<int64_t>(eff_sm, total_work);
    }
  } else {
    int max_c = eff_sm * st.occ_ws8[m_idx];
    if (ws_bytes > 96LL * 1024LL * 1024LL && num_tiles <= 16 && max_c >= num_tiles) {
      grid_ctas = (max_c / num_tiles) * num_tiles;
      k_lockstep = 1;
    } else {
      grid_ctas = std::min<int64_t>(max_c, total_work);
    }
  }
  if (grid_ctas < 1) grid_ctas = 1;

  const bool is_full_only = (k_lockstep == 0) && (grid_ctas <= num_tiles) && (num_tiles % grid_ctas == 0);
  if (!is_full_only && !beta_one) {
    TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                "cudaMemsetAsync C failed");
  }

  CUtensorMap ta1 = make_tma_2d_bf16(a1.data_ptr(), static_cast<int>(K1), static_cast<int>(M));
  CUtensorMap tb1 = make_tma_2d_bf16(b1.data_ptr(), static_cast<int>(K1), static_cast<int>(N));
  CUtensorMap ta2 = make_tma_2d_bf16(a2.data_ptr(), static_cast<int>(K2), static_cast<int>(M));
  CUtensorMap tb2 = make_tma_2d_bf16(b2.data_ptr(), static_cast<int>(K2), static_cast<int>(N));
  CUtensorMap tc  = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));

  int m_i = static_cast<int>(M), n_i = static_cast<int>(N);
  int k1_i = static_cast<int>(K1), k2_i = static_cast<int>(K2);
  int beta_i = static_cast<int>(beta_one != 0);
  void* args[] = {&ta1, &tb1, &ta2, &tb2, &tc, &m_i, &n_i, &k1_i, &k2_i, &beta_i, &k_lockstep};

  if (use_ws16) {
    CU_CHECK(cuLaunchKernel(st.fn_ws16_dual[m_idx], static_cast<unsigned int>(grid_ctas), 1, 1,
                            512, 1, 1, kSmemWs16_128x256, stream, args, nullptr));
  } else {
    CU_CHECK(cuLaunchKernel(st.fn_ws8_dual[m_idx], static_cast<unsigned int>(grid_ctas), 1, 1,
                            256, 1, 1, kSmemWs8_128x128, stream, args, nullptr));
  }
  return C;
}

std::tuple<at::Tensor, at::Tensor> quant_bf16_to_mxfp8_launch(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "quant_bf16_to_mxfp8 requires contiguous 2D CUDA bf16 tensor");
  const int64_t K = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK((D % 64) == 0, "D must be a multiple of 64, got ", D);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "16B alignment required");

  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (K + 63) & ~63LL;
  auto u8_opt = x.options().dtype(at::kByte);
  at::Tensor x_fp8 = at::empty({Kp / 64, D, 64}, u8_opt);
  at::Tensor x_sf  = at::empty({Kp / 32, D}, u8_opt);
  if (K == 0 || D == 0) return {x_fp8, x_sf};

  const int dev = x.get_device();
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int64_t total_tiles = (Kp / 64) * (D / 64);
  const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(total_tiles, static_cast<int64_t>(st.sm_count) * 4));
  const void* xp = x.data_ptr();
  void* fp8_p = x_fp8.data_ptr();
  void* sf_p  = x_sf.data_ptr();
  int k_i = static_cast<int>(K), kp_i = static_cast<int>(Kp), d_i = static_cast<int>(D);
  void* args[] = {&xp, &k_i, &kp_i, &d_i, &fp8_p, &sf_p};
  CU_CHECK(cuLaunchKernel(st.fn_quant_single_bf16, grid, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {x_fp8, x_sf};
}

std::tuple<at::Tensor, at::Tensor> quant_f32_to_mxfp8_launch(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == at::kFloat && x.dim() == 2 && x.is_contiguous(),
              "quant_f32_to_mxfp8 requires contiguous 2D CUDA fp32 tensor");
  const int64_t K = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK((D % 64) == 0, "D must be a multiple of 64, got ", D);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "16B alignment required");

  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (K + 63) & ~63LL;
  auto u8_opt = x.options().dtype(at::kByte);
  at::Tensor x_fp8 = at::empty({Kp / 64, D, 64}, u8_opt);
  at::Tensor x_sf  = at::empty({Kp / 32, D}, u8_opt);
  if (K == 0 || D == 0) return {x_fp8, x_sf};

  const int dev = x.get_device();
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int64_t total_tiles = (Kp / 64) * (D / 64);
  const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(total_tiles, static_cast<int64_t>(st.sm_count) * 4));
  const void* xp = x.data_ptr();
  void* fp8_p = x_fp8.data_ptr();
  void* sf_p  = x_sf.data_ptr();
  int k_i = static_cast<int>(K), kp_i = static_cast<int>(Kp), d_i = static_cast<int>(D);
  void* args[] = {&xp, &k_i, &kp_i, &d_i, &fp8_p, &sf_p};
  CU_CHECK(cuLaunchKernel(st.fn_quant_single_f32, grid, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {x_fp8, x_sf};
}

at::Tensor wgrad_pure_single_launch(
    const at::Tensor& a_fp8,
    const at::Tensor& a_sf,
    const at::Tensor& b_fp8,
    const at::Tensor& b_sf,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one,
    int64_t sm_limit,
    int64_t tile_mode) {
  TORCH_CHECK(a_fp8.is_cuda() && a_sf.is_cuda() && b_fp8.is_cuda() && b_sf.is_cuda(), "CUDA required");
  TORCH_CHECK(a_sf.get_device() == a_fp8.get_device() && b_fp8.get_device() == a_fp8.get_device() &&
              b_sf.get_device() == a_fp8.get_device(), "All inputs must be on same CUDA device");
  TORCH_CHECK(a_fp8.dtype() == at::kByte && a_sf.dtype() == at::kByte &&
              b_fp8.dtype() == at::kByte && b_sf.dtype() == at::kByte, "uint8 MXFP8 tensors required");
  TORCH_CHECK(a_fp8.dim() == 3 && b_fp8.dim() == 3 && a_fp8.size(2) == 64 && b_fp8.size(2) == 64,
              "fp8 must be [K_pad64/64, MN, 64]");
  TORCH_CHECK(a_sf.dim() == 2 && b_sf.dim() == 2, "sf must be 2D");
  TORCH_CHECK(a_fp8.is_contiguous() && a_sf.is_contiguous() && b_fp8.is_contiguous() && b_sf.is_contiguous(), "contig");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a_fp8.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(b_fp8.data_ptr()) & 15) == 0, "16B alignment required");
  TORCH_CHECK(a_fp8.size(0) == b_fp8.size(0), "K_tiles mismatch");
  const int64_t k_tiles = a_fp8.size(0);
  const int64_t Kp = k_tiles * 64;
  const int64_t M = a_fp8.size(1);
  const int64_t N = b_fp8.size(1);
  TORCH_CHECK(a_sf.size(0) == k_tiles * 2 && a_sf.size(1) == M, "a_sf shape mismatch");
  TORCH_CHECK(b_sf.size(0) == k_tiles * 2 && b_sf.size(1) == N, "b_sf shape mismatch");
  TORCH_CHECK((M % 128 == 0) && (N % 128 == 0), "M and N must be multiples of 128");

  const int dev = a_fp8.get_device();
  c10::cuda::CUDAGuard guard(a_fp8.device());
  at::Tensor C;
  if (out_opt.has_value()) {
    C = out_opt.value();
    check_out_f32_2d(C, dev, M, N, "wgrad_pure_single");
    TORCH_CHECK(!tensors_overlap(C, a_fp8) && !tensors_overlap(C, a_sf) &&
                !tensors_overlap(C, b_fp8) && !tensors_overlap(C, b_sf),
                "wgrad_pure_single: out must not alias inputs or scales");
  } else {
    TORCH_CHECK(!beta_one, "beta_one=1 requires out");
    C = at::empty({M, N}, a_fp8.options().dtype(at::kFloat));
  }
  if (k_tiles == 0 || M == 0 || N == 0) {
    if (!beta_one) C.zero_();
    return C;
  }

  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int eff_sm = (sm_limit > 0) ? std::min<int>(static_cast<int>(sm_limit), st.sm_count) : st.sm_count;

  // tile_mode: 0=auto, 1=force 128x256, 2=force 128x128
  bool use_128 = (N % 256 != 0) || (tile_mode == 2);
  if (tile_mode == 0 && (N % 256 == 0)) {
    // Auto heuristic: small MN gets 2x tiles & 2x CTAs/SM on 128x128, while
    // large-M + large-K (working set > L2) benefits from 128x256's 2x A-tile reuse.
    use_128 = (M * N <= 8388608) && !(M >= 2048 && Kp >= 32768);
  }
  const int64_t bm = 128, bn = use_128 ? 128 : 256;
  const int64_t num_tiles = (M / bm) * (N / bn);
  const int64_t total_work = num_tiles * k_tiles;
    TORCH_CHECK(total_work <= static_cast<int64_t>(UINT32_MAX), "total_work exceeds uint32_t range");
  const int64_t max_ctas = use_128 ? static_cast<int64_t>(eff_sm) * st.occ_pure128 : static_cast<int64_t>(eff_sm);
  const int64_t grid_ctas = std::max<int64_t>(1, std::min<int64_t>(max_ctas, total_work));
  const bool is_full_only = (grid_ctas <= num_tiles) && (num_tiles % grid_ctas == 0);
  if (!is_full_only && !beta_one) {
    TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                "cudaMemsetAsync C failed");
  }

  CUtensorMap ta = make_tma_2d_fp8_64b(a_fp8.data_ptr(), static_cast<int>(k_tiles * M));
  CUtensorMap tb = make_tma_2d_fp8_64b(b_fp8.data_ptr(), static_cast<int>(k_tiles * N));
  CUtensorMap tc = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));
  const void* asf = a_sf.data_ptr();
  const void* bsf = b_sf.data_ptr();
  int m_i = static_cast<int>(M), n_i = static_cast<int>(N), kp_i = static_cast<int>(Kp);
  int beta_i = static_cast<int>(beta_one != 0);
  void* args[] = {&ta, &tb, &tc, &asf, &bsf, &m_i, &n_i, &kp_i, &beta_i};
  if (use_128) {
    CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8_128, static_cast<unsigned int>(grid_ctas), 1, 1,
                            256, 1, 1, kSmemPure_128x128, stream, args, nullptr));
  } else {
    CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8, static_cast<unsigned int>(grid_ctas), 1, 1,
                            256, 1, 1, kSmemPure_128x256, stream, args, nullptr));
  }
  return C;
}

at::Tensor wgrad_pure_dual_launch(
    const at::Tensor& a1_fp8, const at::Tensor& a1_sf,
    const at::Tensor& b1_fp8, const at::Tensor& b1_sf,
    const at::Tensor& a2_fp8, const at::Tensor& a2_sf,
    const at::Tensor& b2_fp8, const at::Tensor& b2_sf,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one,
    int64_t sm_limit,
    int64_t tile_mode) {
  TORCH_CHECK(a1_fp8.is_cuda() && a1_sf.is_cuda() && b1_fp8.is_cuda() && b1_sf.is_cuda() &&
              a2_fp8.is_cuda() && a2_sf.is_cuda() && b2_fp8.is_cuda() && b2_sf.is_cuda(), "CUDA required");
  const int d0 = a1_fp8.get_device();
  TORCH_CHECK(a1_sf.get_device() == d0 && b1_fp8.get_device() == d0 && b1_sf.get_device() == d0 &&
              a2_fp8.get_device() == d0 && a2_sf.get_device() == d0 && b2_fp8.get_device() == d0 &&
              b2_sf.get_device() == d0, "All inputs must be on same CUDA device");
  TORCH_CHECK(a1_fp8.dtype() == at::kByte && a1_sf.dtype() == at::kByte &&
              b1_fp8.dtype() == at::kByte && b1_sf.dtype() == at::kByte &&
              a2_fp8.dtype() == at::kByte && a2_sf.dtype() == at::kByte &&
              b2_fp8.dtype() == at::kByte && b2_sf.dtype() == at::kByte, "uint8 MXFP8 tensors required");
  TORCH_CHECK(a1_fp8.is_contiguous() && a1_sf.is_contiguous() && b1_fp8.is_contiguous() && b1_sf.is_contiguous() &&
              a2_fp8.is_contiguous() && a2_sf.is_contiguous() && b2_fp8.is_contiguous() && b2_sf.is_contiguous(), "contig");
  TORCH_CHECK(a1_fp8.dim() == 3 && b1_fp8.dim() == 3 && a2_fp8.dim() == 3 && b2_fp8.dim() == 3 &&
              a1_fp8.size(2) == 64 && b1_fp8.size(2) == 64 && a2_fp8.size(2) == 64 && b2_fp8.size(2) == 64,
              "3D fp8 [K_tiles, MN, 64] required");
  TORCH_CHECK(a1_sf.dim() == 2 && b1_sf.dim() == 2 && a2_sf.dim() == 2 && b2_sf.dim() == 2, "2D sf required");
  TORCH_CHECK(a1_fp8.size(0) == b1_fp8.size(0) && a2_fp8.size(0) == b2_fp8.size(0), "K_tiles mismatch");
  TORCH_CHECK(a1_fp8.size(1) == a2_fp8.size(1) && b1_fp8.size(1) == b2_fp8.size(1), "M/N mismatch");
  const int64_t k1t = a1_fp8.size(0), k2t = a2_fp8.size(0);
  const int64_t M = a1_fp8.size(1), N = b1_fp8.size(1);
  TORCH_CHECK(a1_sf.size(0) == k1t * 2 && a1_sf.size(1) == M && b1_sf.size(0) == k1t * 2 && b1_sf.size(1) == N &&
              a2_sf.size(0) == k2t * 2 && a2_sf.size(1) == M && b2_sf.size(0) == k2t * 2 && b2_sf.size(1) == N,
              "sf shape mismatch");
  TORCH_CHECK((M % 128 == 0) && (N % 128 == 0), "M and N must be multiples of 128");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a1_fp8.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(b1_fp8.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(a2_fp8.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(b2_fp8.data_ptr()) & 15) == 0, "16B alignment required");

  c10::cuda::CUDAGuard guard(a1_fp8.device());
  at::Tensor C;
  if (out_opt.has_value()) {
    C = out_opt.value();
    check_out_f32_2d(C, d0, M, N, "wgrad_pure_dual");
    TORCH_CHECK(!tensors_overlap(C, a1_fp8) && !tensors_overlap(C, a1_sf) &&
                !tensors_overlap(C, b1_fp8) && !tensors_overlap(C, b1_sf) &&
                !tensors_overlap(C, a2_fp8) && !tensors_overlap(C, a2_sf) &&
                !tensors_overlap(C, b2_fp8) && !tensors_overlap(C, b2_sf),
                "wgrad_pure_dual: out must not alias inputs or scales");
  } else {
    TORCH_CHECK(!beta_one, "beta_one=1 requires out");
    C = at::empty({M, N}, a1_fp8.options().dtype(at::kFloat));
  }
  if ((k1t == 0 && k2t == 0) || M == 0 || N == 0) {
    if (!beta_one) C.zero_();
    return C;
  }
  if (k1t == 0) return wgrad_pure_single_launch(a2_fp8, a2_sf, b2_fp8, b2_sf, C, beta_one, sm_limit, tile_mode);
  if (k2t == 0) return wgrad_pure_single_launch(a1_fp8, a1_sf, b1_fp8, b1_sf, C, beta_one, sm_limit, tile_mode);

  const int dev = d0;
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const int eff_sm = (sm_limit > 0) ? std::min<int>(static_cast<int>(sm_limit), st.sm_count) : st.sm_count;

  const int64_t k1p = k1t * 64;
  const int64_t k2p = k2t * 64;
  bool use_128 = (N % 256 != 0) || (tile_mode == 2);
  if (tile_mode == 0 && (N % 256 == 0)) {
    use_128 = (M * N <= 8388608) && !(M >= 2048 && (k1p + k2p) >= 32768);
  }
  const int64_t bm = 128, bn = use_128 ? 128 : 256;
  const int64_t num_tiles = (M / bm) * (N / bn);
  const int64_t k_tiles = k1t + k2t;
  const int64_t total_work = num_tiles * k_tiles;
    TORCH_CHECK(total_work <= static_cast<int64_t>(UINT32_MAX), "total_work exceeds uint32_t range");
  const int64_t max_ctas = use_128 ? static_cast<int64_t>(eff_sm) * st.occ_pure128 : static_cast<int64_t>(eff_sm);
  const int64_t grid_ctas = std::max<int64_t>(1, std::min<int64_t>(max_ctas, total_work));
  const bool is_full_only = (grid_ctas <= num_tiles) && (num_tiles % grid_ctas == 0);
  if (!is_full_only && !beta_one) {
    TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                "cudaMemsetAsync C failed");
  }

  CUtensorMap ta1 = make_tma_2d_fp8_64b(a1_fp8.data_ptr(), static_cast<int>(k1t * M));
  CUtensorMap tb1 = make_tma_2d_fp8_64b(b1_fp8.data_ptr(), static_cast<int>(k1t * N));
  CUtensorMap ta2 = make_tma_2d_fp8_64b(a2_fp8.data_ptr(), static_cast<int>(k2t * M));
  CUtensorMap tb2 = make_tma_2d_fp8_64b(b2_fp8.data_ptr(), static_cast<int>(k2t * N));
  CUtensorMap tc  = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));
  const void* a1sf = a1_sf.data_ptr(); const void* b1sf = b1_sf.data_ptr();
  const void* a2sf = a2_sf.data_ptr(); const void* b2sf = b2_sf.data_ptr();
  int m_i = static_cast<int>(M), n_i = static_cast<int>(N);
  int k1p_i = static_cast<int>(k1t * 64), k2p_i = static_cast<int>(k2t * 64);
  int beta_i = static_cast<int>(beta_one != 0);
  void* args[] = {&ta1, &tb1, &ta2, &tb2, &tc, &a1sf, &b1sf, &a2sf, &b2sf,
                  &m_i, &n_i, &k1p_i, &k2p_i, &beta_i};
  if (use_128) {
    CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8_128_dual, static_cast<unsigned int>(grid_ctas), 1, 1,
                            256, 1, 1, kSmemPure_128x128, stream, args, nullptr));
  } else {
    CU_CHECK(cuLaunchKernel(st.fn_pure_mxfp8_dual, static_cast<unsigned int>(grid_ctas), 1, 1,
                            256, 1, 1, kSmemPure_128x256, stream, args, nullptr));
  }
  return C;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_w256_mxfp8_launch(const at::Tensor& dy) {
  TORCH_CHECK(dy.is_cuda() && dy.dtype() == at::kFloat && dy.dim() == 2 && dy.size(1) == 256 && dy.is_contiguous(),
              "cast_dy_colsum_w256_mxfp8 requires contiguous CUDA fp32 [rows, 256]");
  TORCH_CHECK(dy.size(0) == 0 || (reinterpret_cast<uintptr_t>(dy.data_ptr()) & 15u) == 0,
              "cast_dy_colsum_w256_mxfp8: dy must be 16B aligned");
  c10::cuda::CUDAGuard guard(dy.device());
  const int64_t rows = dy.size(0);
  const int64_t Kp = (rows + 63) & ~63LL;
  auto u8_opt = dy.options().dtype(at::kByte);
  at::Tensor dy_fp8 = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor dy_sf  = at::empty({Kp / 32, 256}, u8_opt);
  at::Tensor db     = at::zeros({256}, dy.options());
  if (rows == 0) return {dy_fp8, dy_sf, db};

  const int dev = dy.get_device();
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  int k_tiles = static_cast<int>(Kp / 64);
  const unsigned int gx = static_cast<unsigned int>(std::min<int>(k_tiles, st.sm_count));
  void* dp = dy.data_ptr();
  void* fp8_p = dy_fp8.data_ptr();
  void* sf_p  = dy_sf.data_ptr();
  void* db_p  = db.data_ptr();
  int r_i = static_cast<int>(rows), kp_i = static_cast<int>(Kp);
  void* args[] = {&dp, &fp8_p, &sf_p, &db_p, &r_i, &kp_i};
  CU_CHECK(cuLaunchKernel(st.fn_cast_dy_colsum_w256, gx, 4, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {dy_fp8, dy_sf, db};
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

std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_w256_mxfp8_beta1_launch(
    const at::Tensor& dy, at::Tensor db_out) {
  TORCH_CHECK(dy.is_cuda() && dy.dtype() == at::kFloat && dy.dim() == 2 && dy.size(1) == 256 && dy.is_contiguous(),
              "cast_dy_colsum_w256_mxfp8_beta1 requires contiguous CUDA fp32 [rows, 256]");
  TORCH_CHECK(db_out.is_cuda() && db_out.dtype() == at::kFloat && db_out.dim() == 1 && db_out.size(0) == 256
              && db_out.is_contiguous() && db_out.get_device() == dy.get_device(),
              "cast_dy_colsum_w256_mxfp8_beta1 requires contiguous CUDA fp32 [256] db_out");
  TORCH_CHECK(dy.size(0) == 0 || (reinterpret_cast<uintptr_t>(dy.data_ptr()) & 15u) == 0,
              "cast_dy_colsum_w256_mxfp8_beta1: dy must be 16B aligned");
  TORCH_CHECK(!pr25_ranges_overlap(dy, db_out),
              "cast_dy_colsum_w256_mxfp8_beta1: db_out must not overlap dy");
  c10::cuda::CUDAGuard guard(dy.device());
  const int64_t rows = dy.size(0);
  const int64_t Kp = (rows + 63) & ~63LL;
  auto u8_opt = dy.options().dtype(at::kByte);
  at::Tensor dy_fp8 = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor dy_sf  = at::empty({Kp / 32, 256}, u8_opt);
  if (rows == 0) return {dy_fp8, dy_sf, db_out};

  const int dev = dy.get_device();
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  int k_tiles = static_cast<int>(Kp / 64);
  const unsigned int gx = static_cast<unsigned int>(std::min<int>(k_tiles, st.sm_count));
  void* dp = dy.data_ptr();
  void* fp8_p = dy_fp8.data_ptr();
  void* sf_p  = dy_sf.data_ptr();
  void* db_p  = db_out.data_ptr();
  int r_i = static_cast<int>(rows), kp_i = static_cast<int>(Kp);
  void* args[] = {&dp, &fp8_p, &sf_p, &db_p, &r_i, &kp_i};
  CU_CHECK(cuLaunchKernel(st.fn_cast_dy_colsum_w256, gx, 4, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {dy_fp8, dy_sf, db_out};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_fwd_w256_mxfp8_launch(
    const at::Tensor& x, const at::Tensor& gamma, double eps) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "rms_fwd_w256_mxfp8: x must be 2D CUDA");
  const int dev = x.get_device();
  const int64_t rows = x.size(0);
  check_2d_f32_aligned16(x, dev, rows, 256, "rms_fwd_w256_mxfp8: x");
  check_1d_f32(gamma, dev, 256, true, "rms_fwd_w256_mxfp8: gamma");
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (rows + 63) & ~63LL;
  auto f32_opt = x.options().dtype(at::kFloat);
  auto bf_opt  = f32_opt.dtype(at::kBFloat16);
  auto u8_opt  = f32_opt.dtype(at::kByte);
  at::Tensor out_f32  = at::empty({rows, 256}, f32_opt);
  at::Tensor out_bf16 = at::empty({rows, 256}, bf_opt);
  at::Tensor out_fp8  = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor out_sf   = at::empty({Kp / 32, 256}, u8_opt);
  at::Tensor rstd     = at::empty({rows}, f32_opt);
  if (rows == 0) return {out_f32, out_bf16, out_fp8, out_sf, rstd};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* xp = x.data_ptr(); void* gp = gamma.data_ptr();
  void* of32 = out_f32.data_ptr(); void* obf = out_bf16.data_ptr();
  void* ofp8 = out_fp8.data_ptr(); void* osf = out_sf.data_ptr(); void* rp = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int r_i = static_cast<int>(rows);
  void* args[] = {&xp, &gp, &of32, &obf, &ofp8, &osf, &rp, &eps_f, &r_i};
  CU_CHECK(cuLaunchKernel(st.fn_rms_fwd_w256, static_cast<unsigned int>(Kp / 64), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {out_f32, out_bf16, out_fp8, out_sf, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_res_b1_proj_w256_mxfp8_launch(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& dx_hat_f32, const at::Tensor& dy_f32, bool save_xbar) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "rms_res_b1_proj_w256_mxfp8: x must be 2D CUDA");
  const int dev = x.get_device();
  const int64_t rows = x.size(0);
  check_2d_f32_aligned16(x, dev, rows, 256, "rms_res_b1_proj_w256_mxfp8: x");
  check_1d_f32(gamma, dev, 256, true, "rms_res_b1_proj_w256_mxfp8: gamma");
  check_1d_f32(rstd, dev, rows, false, "rms_res_b1_proj_w256_mxfp8: rstd");
  check_2d_f32_aligned16(dx_hat_f32, dev, rows, 256, "rms_res_b1_proj_w256_mxfp8: dx_hat_f32");
  check_2d_f32_aligned16(dy_f32, dev, rows, 256, "rms_res_b1_proj_w256_mxfp8: dy_f32");
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (rows + 63) & ~63LL;
  auto f32_opt = x.options().dtype(at::kFloat);
  auto bf_opt  = f32_opt.dtype(at::kBFloat16);
  auto u8_opt  = f32_opt.dtype(at::kByte);
  at::Tensor dx      = at::empty({rows, 256}, f32_opt);
  at::Tensor alpha   = at::empty({rows}, f32_opt);
  at::Tensor dy_bf16 = at::empty({rows, 256}, bf_opt);
  at::Tensor dy_fp8  = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor dy_sf   = at::empty({Kp / 32, 256}, u8_opt);
  at::Tensor proj_bf = at::empty({rows, 256}, bf_opt);
  if (rows == 0) return {dx, alpha, dy_bf16, dy_fp8, dy_sf, proj_bf};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* xp = x.data_ptr(); void* gp = gamma.data_ptr(); void* rp = rstd.data_ptr();
  void* dhp = dx_hat_f32.data_ptr(); void* dyp = dy_f32.data_ptr();
  void* dxp = dx.data_ptr(); void* ap = alpha.data_ptr();
  void* dybp = dy_bf16.data_ptr(); void* dyfp8 = dy_fp8.data_ptr(); void* dysf = dy_sf.data_ptr();
  void* pp = proj_bf.data_ptr();
  int sx_i = save_xbar ? 1 : 0, r_i = static_cast<int>(rows);
  void* args[] = {&xp, &gp, &rp, &dhp, &dyp, &dxp, &ap, &dybp, &dyfp8, &dysf, &pp, &sx_i, &r_i};
  CU_CHECK(cuLaunchKernel(st.fn_rms_res_b1_w256, static_cast<unsigned int>(Kp / 64), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {dx, alpha, dy_bf16, dy_fp8, dy_sf, proj_bf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_b2_proj_w256_mxfp8_launch(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& rstd,
    const at::Tensor& alpha, const at::Tensor& proj_bf16, const at::Tensor& u_x,
    double eps, bool saved_is_xbar, bool quantize_u_bf16) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "rms_b2_proj_w256_mxfp8: x must be 2D CUDA");
  const int dev = x.get_device();
  const int64_t rows = x.size(0);
  check_2d_f32_aligned16(x, dev, rows, 256, "rms_b2_proj_w256_mxfp8: x");
  check_1d_f32(gamma, dev, 256, true, "rms_b2_proj_w256_mxfp8: gamma");
  check_1d_f32(rstd, dev, rows, false, "rms_b2_proj_w256_mxfp8: rstd");
  check_1d_f32(alpha, dev, rows, false, "rms_b2_proj_w256_mxfp8: alpha");
  check_2d_bf16_aligned8(proj_bf16, dev, rows, 256, "rms_b2_proj_w256_mxfp8: proj_bf16");
  check_2d_f32_aligned16(u_x, dev, rows, 256, "rms_b2_proj_w256_mxfp8: u_x");
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (rows + 63) & ~63LL;
  auto f32_opt = x.options().dtype(at::kFloat);
  auto bf_opt  = f32_opt.dtype(at::kBFloat16);
  auto u8_opt  = f32_opt.dtype(at::kByte);
  at::Tensor u_xhat_bf16 = at::empty({rows, 256}, bf_opt);
  at::Tensor u_xhat_fp8  = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor u_xhat_sf   = at::empty({Kp / 32, 256}, u8_opt);
  at::Tensor d_x_rms2    = at::empty({rows, 256}, f32_opt);
  at::Tensor d_gamma     = at::zeros({256}, f32_opt);
  if (rows == 0) return {u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, d_gamma};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  int k_tiles = static_cast<int>(Kp / 64);
  const unsigned int gx = static_cast<unsigned int>(std::min<int>(k_tiles, st.sm_count * 4));
  void* xp = x.data_ptr(); void* gp = gamma.data_ptr(); void* rp = rstd.data_ptr();
  void* ap = alpha.data_ptr(); void* pp = proj_bf16.data_ptr(); void* up = u_x.data_ptr();
  void* ubf = u_xhat_bf16.data_ptr(); void* ufp8 = u_xhat_fp8.data_ptr(); void* usf = u_xhat_sf.data_ptr();
  void* dxp = d_x_rms2.data_ptr(); void* dgp = d_gamma.data_ptr();
  float eps_f = static_cast<float>(eps);
  int sx_i = saved_is_xbar ? 1 : 0, qu_i = quantize_u_bf16 ? 1 : 0, r_i = static_cast<int>(rows);
  void* args[] = {&xp, &gp, &rp, &ap, &pp, &up, &ubf, &ufp8, &usf, &dxp, &dgp, &eps_f, &sx_i, &qu_i, &r_i, &k_tiles};
  CU_CHECK(cuLaunchKernel(st.fn_rms_b2_proj_w256, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, d_gamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> ln_fwd_w512_mxfp8_launch(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta, double eps) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "ln_fwd_w512_mxfp8: x must be 2D CUDA");
  const int dev = x.get_device();
  const int64_t rows = x.size(0);
  check_2d_f32_aligned16(x, dev, rows, 512, "ln_fwd_w512_mxfp8: x");
  check_1d_f32(gamma, dev, 512, true, "ln_fwd_w512_mxfp8: gamma");
  check_1d_f32(beta, dev, 512, true, "ln_fwd_w512_mxfp8: beta");
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (rows + 63) & ~63LL;
  auto f32_opt = x.options().dtype(at::kFloat);
  auto u8_opt  = f32_opt.dtype(at::kByte);
  at::Tensor y_f32 = at::empty({rows, 512}, f32_opt);
  at::Tensor y_fp8 = at::empty({Kp / 64, 512, 64}, u8_opt);
  at::Tensor y_sf  = at::empty({Kp / 32, 512}, u8_opt);
  at::Tensor mean  = at::empty({rows}, f32_opt);
  at::Tensor rstd  = at::empty({rows}, f32_opt);
  if (rows == 0) return {y_f32, y_fp8, y_sf, mean, rstd};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* xp = x.data_ptr(); void* gp = gamma.data_ptr(); void* bp = beta.data_ptr();
  void* yf32 = y_f32.data_ptr(); void* yfp8 = y_fp8.data_ptr(); void* ysf = y_sf.data_ptr();
  void* mp = mean.data_ptr(); void* rp = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int r_i = static_cast<int>(rows);
  void* args[] = {&xp, &gp, &bp, &yf32, &yfp8, &ysf, &mp, &rp, &eps_f, &r_i};
  CU_CHECK(cuLaunchKernel(st.fn_ln_fwd_w512, static_cast<unsigned int>(Kp / 64), 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {y_f32, y_fp8, y_sf, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> ln_b2_w512_mxfp8_launch(
    const at::Tensor& x, const at::Tensor& grad_y, const at::Tensor& gamma,
    const at::Tensor& u_in, const at::Tensor& mean, const at::Tensor& rstd) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "ln_b2_w512_mxfp8: x must be 2D CUDA");
  const int dev = x.get_device();
  const int64_t rows = x.size(0);
  check_2d_f32_aligned16(x, dev, rows, 512, "ln_b2_w512_mxfp8: x");
  check_2d_f32_aligned16(grad_y, dev, rows, 512, "ln_b2_w512_mxfp8: grad_y");
  check_1d_f32(gamma, dev, 512, true, "ln_b2_w512_mxfp8: gamma");
  check_2d_f32_aligned16(u_in, dev, rows, 512, "ln_b2_w512_mxfp8: u_in");
  check_1d_f32(mean, dev, rows, false, "ln_b2_w512_mxfp8: mean");
  check_1d_f32(rstd, dev, rows, false, "ln_b2_w512_mxfp8: rstd");
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t Kp = (rows + 63) & ~63LL;
  auto f32_opt = x.options().dtype(at::kFloat);
  auto u8_opt  = f32_opt.dtype(at::kByte);
  at::Tensor d_packed = at::empty({rows, 512}, f32_opt);
  at::Tensor u_y_f32  = at::empty({rows, 512}, f32_opt);
  at::Tensor u_y_fp8  = at::empty({Kp / 64, 512, 64}, u8_opt);
  at::Tensor u_y_sf   = at::empty({Kp / 32, 512}, u8_opt);
  at::Tensor d_gamma  = at::zeros({512}, f32_opt);
  if (rows == 0) return {d_packed, u_y_f32, u_y_fp8, u_y_sf, d_gamma};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  int k_tiles = static_cast<int>(Kp / 64);
  const unsigned int gx = static_cast<unsigned int>(std::min<int>(k_tiles, st.sm_count * 3));
  void* xp = x.data_ptr(); void* gyp = grad_y.data_ptr(); void* gp = gamma.data_ptr();
  void* up = u_in.data_ptr(); void* mp = mean.data_ptr(); void* rp = rstd.data_ptr();
  void* dpp = d_packed.data_ptr(); void* uyf = u_y_f32.data_ptr();
  void* uyfp8 = u_y_fp8.data_ptr(); void* uysf = u_y_sf.data_ptr(); void* dgp = d_gamma.data_ptr();
  int r_i = static_cast<int>(rows);
  void* args[] = {&xp, &gyp, &gp, &up, &mp, &rp, &dpp, &uyf, &uyfp8, &uysf, &dgp, &r_i, &k_tiles};
  CU_CHECK(cuLaunchKernel(st.fn_ln_b2_w512, gx, 1, 1, 64, 4, 1, 0, stream, args, nullptr));
  return {d_packed, u_y_f32, u_y_fp8, u_y_sf, d_gamma};
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_split_fwd_w256_mxfp8_launch(
    const at::Tensor& nodes_256, const at::Tensor& edges, const at::Tensor& gamma, double eps) {
  TORCH_CHECK(nodes_256.is_cuda() && nodes_256.dim() == 2 && edges.is_cuda() && edges.dim() == 2,
              "rms_split_fwd_w256_mxfp8: nodes_256 and edges must be 2D CUDA");
  const int dev = nodes_256.get_device();
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  check_2d_f32_aligned16(nodes_256, dev, n_nodes, 256, "rms_split_fwd_w256_mxfp8: nodes_256");
  check_2d_f32_aligned16(edges, dev, n_edges, 256, "rms_split_fwd_w256_mxfp8: edges");
  check_1d_f32(gamma, dev, 256, true, "rms_split_fwd_w256_mxfp8: gamma");
  c10::cuda::CUDAGuard guard(nodes_256.device());
  const int64_t total_rows = n_nodes + n_edges;
  const int64_t Kp = (total_rows + 63) & ~63LL;
  auto f32_opt = nodes_256.options().dtype(at::kFloat);
  auto u8_opt = f32_opt.dtype(at::kByte);
  at::Tensor out_f32 = at::empty({total_rows, 256}, f32_opt);
  at::Tensor out_fp8 = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor out_sf  = at::empty({Kp / 32, 256}, u8_opt);
  at::Tensor inv_rms = at::empty({total_rows}, f32_opt);
  if (total_rows == 0) return {out_f32, out_fp8, out_sf, inv_rms};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  void* np = nodes_256.data_ptr(); void* ep = edges.data_ptr(); void* gp = gamma.data_ptr();
  void* of32 = out_f32.data_ptr(); void* ofp8 = out_fp8.data_ptr(); void* osf = out_sf.data_ptr(); void* rp = inv_rms.data_ptr();
  float eps_f = static_cast<float>(eps);
  int nn_i = static_cast<int>(n_nodes), tr_i = static_cast<int>(total_rows);
  void* args[] = {&np, &ep, &gp, &of32, &ofp8, &osf, &rp, &eps_f, &nn_i, &tr_i};
  CU_CHECK(cuLaunchKernel(st.fn_rms_split_fwd_w256, static_cast<unsigned int>(Kp / 64), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {out_f32, out_fp8, out_sf, inv_rms};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_split_b1_proj_w256_mxfp8_launch(
    const at::Tensor& grad_x_norm,
    const at::Tensor& nodes_256,
    const at::Tensor& edges,
    const at::Tensor& gamma,
    const at::Tensor& inv_rms,
    const at::Tensor& edges_skip) {
  TORCH_CHECK(nodes_256.is_cuda() && nodes_256.dim() == 2 && edges.is_cuda() && edges.dim() == 2,
              "rms_split_b1_proj_w256_mxfp8: nodes_256 and edges must be 2D CUDA");
  const int dev = nodes_256.get_device();
  const int64_t n_nodes = nodes_256.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  check_2d_f32_aligned16(grad_x_norm, dev, total_rows, 256, "rms_split_b1_proj_w256_mxfp8: grad_x_norm");
  check_2d_f32_aligned16(nodes_256, dev, n_nodes, 256, "rms_split_b1_proj_w256_mxfp8: nodes_256");
  check_2d_f32_aligned16(edges, dev, n_edges, 256, "rms_split_b1_proj_w256_mxfp8: edges");
  check_1d_f32(gamma, dev, 256, true, "rms_split_b1_proj_w256_mxfp8: gamma");
  check_1d_f32(inv_rms, dev, total_rows, false, "rms_split_b1_proj_w256_mxfp8: inv_rms");
  check_2d_f32_aligned16(edges_skip, dev, n_edges, 256, "rms_split_b1_proj_w256_mxfp8: edges_skip");

  c10::cuda::CUDAGuard guard(nodes_256.device());
  auto f32_opt = nodes_256.options().dtype(at::kFloat);
  auto bf_opt  = f32_opt.dtype(at::kBFloat16);
  at::Tensor d_nodes      = at::empty({n_nodes, 256}, f32_opt);
  at::Tensor d_nodes_bf16 = at::empty({n_nodes, 256}, bf_opt);
  at::Tensor d_edges      = at::empty({n_edges, 256}, f32_opt);
  at::Tensor dx_norm_bf16 = at::empty({total_rows, 256}, bf_opt);
  at::Tensor alpha        = at::empty({total_rows}, f32_opt);
  if (total_rows == 0) return {d_nodes, d_nodes_bf16, d_edges, dx_norm_bf16, alpha};

  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  const unsigned int gx = static_cast<unsigned int>((total_rows + 3) / 4);
  void* gxp = grad_x_norm.data_ptr(); void* np = nodes_256.data_ptr(); void* ep = edges.data_ptr();
  void* gp = gamma.data_ptr(); void* rp = inv_rms.data_ptr(); void* skp = edges_skip.data_ptr();
  void* dno = d_nodes.data_ptr(); void* dnbo = d_nodes_bf16.data_ptr(); void* deo = d_edges.data_ptr();
  void* dxno = dx_norm_bf16.data_ptr(); void* alp = alpha.data_ptr();
  int nn_i = static_cast<int>(n_nodes), tr_i = static_cast<int>(total_rows);
  void* args[] = {&gxp, &np, &ep, &gp, &rp, &skp, &dno, &dnbo, &deo, &dxno, &alp, &nn_i, &tr_i};
  CU_CHECK(cuLaunchKernel(st.fn_rms_split_b1_w256, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {d_nodes, d_nodes_bf16, d_edges, dx_norm_bf16, alpha};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> rms_split_b2_proj_w256_mxfp8_launch(
    const c10::optional<at::Tensor>& dir_nodes_opt,
    const c10::optional<at::Tensor>& dir_edges_opt,
    const at::Tensor& nodes_xbar_bf16,
    const at::Tensor& edges_proj_bf16,
    const at::Tensor& alpha,
    const at::Tensor& nodes,
    const at::Tensor& edges,
    const at::Tensor& gamma,
    const at::Tensor& inv_rms,
    double eps,
    bool edges_is_xbar,
    bool quantize_u_bf16) {
  TORCH_CHECK(nodes.is_cuda() && nodes.dim() == 2 && edges.is_cuda() && edges.dim() == 2,
              "rms_split_b2_proj_w256_mxfp8: nodes and edges must be 2D CUDA");
  const int dev = nodes.get_device();
  const int64_t n_nodes = nodes.size(0);
  const int64_t n_edges = edges.size(0);
  const int64_t total_rows = n_nodes + n_edges;
  check_2d_f32_aligned16(nodes, dev, n_nodes, 256, "rms_split_b2_proj_w256_mxfp8: nodes");
  check_2d_f32_aligned16(edges, dev, n_edges, 256, "rms_split_b2_proj_w256_mxfp8: edges");
  check_1d_f32(gamma, dev, 256, true, "rms_split_b2_proj_w256_mxfp8: gamma");
  check_1d_f32(inv_rms, dev, total_rows, false, "rms_split_b2_proj_w256_mxfp8: inv_rms");
  check_1d_f32(alpha, dev, total_rows, false, "rms_split_b2_proj_w256_mxfp8: alpha");
  check_2d_bf16_aligned8(nodes_xbar_bf16, dev, n_nodes, 256, "rms_split_b2_proj_w256_mxfp8: nodes_xbar_bf16");
  check_2d_bf16_aligned8(edges_proj_bf16, dev, n_edges, 256, "rms_split_b2_proj_w256_mxfp8: edges_proj_bf16");
  if (dir_nodes_opt.has_value() && dir_nodes_opt->defined()) {
    check_2d_f32_aligned16(*dir_nodes_opt, dev, n_nodes, 256, "rms_split_b2_proj_w256_mxfp8: dir_nodes");
  }
  if (dir_edges_opt.has_value() && dir_edges_opt->defined()) {
    check_2d_f32_aligned16(*dir_edges_opt, dev, n_edges, 256, "rms_split_b2_proj_w256_mxfp8: dir_edges");
  }
  c10::cuda::CUDAGuard guard(nodes.device());
  const int64_t Kp = (total_rows + 63) & ~63LL;
  auto f32_opt = nodes.options().dtype(at::kFloat);
  auto bf_opt  = f32_opt.dtype(at::kBFloat16);
  auto u8_opt  = f32_opt.dtype(at::kByte);
  at::Tensor u_bf16  = at::empty({total_rows, 256}, bf_opt);
  at::Tensor u_fp8   = at::empty({Kp / 64, 256, 64}, u8_opt);
  at::Tensor u_sf    = at::empty({Kp / 32, 256}, u8_opt);
  at::Tensor d_nodes = at::empty({n_nodes, 256}, f32_opt);
  at::Tensor d_edges = at::empty({n_edges, 256}, f32_opt);
  at::Tensor d_gamma = at::zeros({256}, f32_opt);
  if (total_rows == 0) return {u_bf16, u_fp8, u_sf, d_nodes, d_edges, d_gamma};
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());
  int k_tiles = static_cast<int>(Kp / 64);
  const unsigned int gx = static_cast<unsigned int>(std::min<int>(k_tiles, st.sm_count * 5));
  void* dnp = (dir_nodes_opt.has_value() && dir_nodes_opt->defined()) ? dir_nodes_opt->data_ptr() : nullptr;
  void* dep = (dir_edges_opt.has_value() && dir_edges_opt->defined()) ? dir_edges_opt->data_ptr() : nullptr;
  void* nxbp = nodes_xbar_bf16.data_ptr(); void* epbp = edges_proj_bf16.data_ptr();
  void* ap = alpha.data_ptr(); void* np = nodes.data_ptr(); void* ep = edges.data_ptr();
  void* gp = gamma.data_ptr(); void* rp = inv_rms.data_ptr();
  void* ubf = u_bf16.data_ptr(); void* ufp8 = u_fp8.data_ptr(); void* usf = u_sf.data_ptr();
  void* dno = d_nodes.data_ptr(); void* deo = d_edges.data_ptr(); void* dgp = d_gamma.data_ptr();
  float eps_f = static_cast<float>(eps);
  int ex_i = edges_is_xbar ? 1 : 0, qu_i = quantize_u_bf16 ? 1 : 0;
  int nn_i = static_cast<int>(n_nodes), tr_i = static_cast<int>(total_rows);
  void* args[] = {&dnp, &dep, &nxbp, &epbp, &ap, &np, &ep, &gp, &rp, &ubf, &ufp8, &usf, &dno, &deo, &dgp, &eps_f, &ex_i, &qu_i, &nn_i, &tr_i, &k_tiles};
  CU_CHECK(cuLaunchKernel(st.fn_rms_split_b2_w256, gx, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
  return {u_bf16, u_fp8, u_sf, d_nodes, d_edges, d_gamma};
}

}  // namespace

TORCH_LIBRARY(c_sm120_gemm_wgrad_fp8, m) {
  m.def("wgrad_single(Tensor a, Tensor b, Tensor? out, int beta_one, int mode, int sm_limit) -> Tensor");
  m.def("wgrad_dual(Tensor a1, Tensor b1, Tensor a2, Tensor b2, Tensor? out, int beta_one, int mode, int sm_limit) -> Tensor");
  m.def("wgrad_pure_single(Tensor a_fp8, Tensor a_sf, Tensor b_fp8, Tensor b_sf, Tensor? out, int beta_one, int sm_limit, int tile_mode) -> Tensor");
  m.def("wgrad_pure_dual(Tensor a1_fp8, Tensor a1_sf, Tensor b1_fp8, Tensor b1_sf, Tensor a2_fp8, Tensor a2_sf, Tensor b2_fp8, Tensor b2_sf, Tensor? out, int beta_one, int sm_limit, int tile_mode) -> Tensor");
  m.def("quant_bf16_to_mxfp8(Tensor x) -> (Tensor, Tensor)");
  m.def("quant_f32_to_mxfp8(Tensor x) -> (Tensor, Tensor)");
  m.def("cast_dy_colsum_w256_mxfp8(Tensor dy) -> (Tensor, Tensor, Tensor)");
  m.def("cast_dy_colsum_w256_mxfp8_beta1(Tensor dy, Tensor(a!) db_out) -> (Tensor, Tensor, Tensor(a!))");
  m.def("rms_fwd_w256_mxfp8(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_res_b1_proj_w256_mxfp8(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat_f32, Tensor dy_f32, bool save_xbar) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_b2_proj_w256_mxfp8(Tensor x, Tensor gamma, Tensor rstd, Tensor alpha, Tensor proj_bf16, Tensor u_x, float eps, bool saved_is_xbar, bool quantize_u_bf16) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("ln_fwd_w512_mxfp8(Tensor x, Tensor gamma, Tensor beta, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("ln_b2_w512_mxfp8(Tensor x, Tensor grad_y, Tensor gamma, Tensor u_in, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_split_fwd_w256_mxfp8(Tensor nodes_256, Tensor edges, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_split_b1_proj_w256_mxfp8(Tensor grad_x_norm, Tensor nodes_256, Tensor edges, Tensor gamma, Tensor inv_rms, Tensor edges_skip) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("rms_split_b2_proj_w256_mxfp8(Tensor? dir_nodes, Tensor? dir_edges, Tensor nodes_xbar_bf16, Tensor edges_proj_bf16, Tensor alpha, Tensor nodes, Tensor edges, Tensor gamma, Tensor inv_rms, float eps, bool edges_is_xbar, bool quantize_u_bf16) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(c_sm120_gemm_wgrad_fp8, CUDA, m) {
  m.impl("wgrad_single", wgrad_fp8_single_launch);
  m.impl("wgrad_dual", wgrad_fp8_dual_launch);
  m.impl("wgrad_pure_single", wgrad_pure_single_launch);
  m.impl("wgrad_pure_dual", wgrad_pure_dual_launch);
  m.impl("quant_bf16_to_mxfp8", quant_bf16_to_mxfp8_launch);
  m.impl("quant_f32_to_mxfp8", quant_f32_to_mxfp8_launch);
  m.impl("cast_dy_colsum_w256_mxfp8", cast_dy_colsum_w256_mxfp8_launch);
  m.impl("cast_dy_colsum_w256_mxfp8_beta1", cast_dy_colsum_w256_mxfp8_beta1_launch);
  m.impl("rms_fwd_w256_mxfp8", rms_fwd_w256_mxfp8_launch);
  m.impl("rms_res_b1_proj_w256_mxfp8", rms_res_b1_proj_w256_mxfp8_launch);
  m.impl("rms_b2_proj_w256_mxfp8", rms_b2_proj_w256_mxfp8_launch);
  m.impl("ln_fwd_w512_mxfp8", ln_fwd_w512_mxfp8_launch);
  m.impl("ln_b2_w512_mxfp8", ln_b2_w512_mxfp8_launch);
  m.impl("rms_split_fwd_w256_mxfp8", rms_split_fwd_w256_mxfp8_launch);
  m.impl("rms_split_b1_proj_w256_mxfp8", rms_split_b1_proj_w256_mxfp8_launch);
  m.impl("rms_split_b2_proj_w256_mxfp8", rms_split_b2_proj_w256_mxfp8_launch);
}
