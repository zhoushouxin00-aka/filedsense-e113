#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <ATen/ATen.h>
#include <torch/types.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

#define CU_CHECK(expr)                                                          \
  do {                                                                          \
    CUresult _res = (expr);                                                     \
    if (_res != CUDA_SUCCESS) {                                                 \
      const char* _err = nullptr;                                               \
      cuGetErrorString(_res, &_err);                                            \
      TORCH_CHECK(false, #expr " failed: ", (_err ? _err : "unknown CUresult"), \
                  " (", static_cast<int>(_res), ")");                           \
    }                                                                           \
  } while (0)

struct ModuleCache {
  std::mutex mu;
  std::unordered_map<int, CUmodule> mods;
  std::unordered_map<int, std::unordered_map<std::string, CUfunction>> funcs;
  std::unordered_map<int, int> sm_counts;
  std::string cubin_path;
};

ModuleCache& get_cache() {
  static ModuleCache cache;
  return cache;
}

int get_sm_count(int device) {
  auto& cache = get_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.sm_counts.find(device);
  if (it != cache.sm_counts.end()) return it->second;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cache.sm_counts[device] = sms;
  return sms;
}

std::string resolve_cubin_path() {
  Dl_info info{};
  TORCH_CHECK(dladdr(reinterpret_cast<const void*>(&resolve_cubin_path), &info) != 0 && info.dli_fname != nullptr,
              "dladdr failed for lib_c_sm120_gemm_recompute.so");
  std::string so_path(info.dli_fname);
  auto pos = so_path.find_last_of('/');
  std::string dir = (pos == std::string::npos) ? "." : so_path.substr(0, pos);
  return dir + "/kernels_sm120a.cubin";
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

CUfunction get_kernel(int device, const char* name, int max_smem_bytes = 98304) {
  ensure_cuda_ctx(device);
  auto& cache = get_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  auto& fmap = cache.funcs[device];
  auto fit = fmap.find(name);
  if (fit != fmap.end()) return fit->second;

  auto mit = cache.mods.find(device);
  CUmodule mod = nullptr;
  if (mit == cache.mods.end()) {
    if (cache.cubin_path.empty()) cache.cubin_path = resolve_cubin_path();
    CU_CHECK(cuModuleLoad(&mod, cache.cubin_path.c_str()));
    cache.mods[device] = mod;
  } else {
    mod = mit->second;
  }

  CUfunction fn = nullptr;
  CU_CHECK(cuModuleGetFunction(&fn, mod, name));
  CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_smem_bytes));
  CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                              CU_SHAREDMEM_CARVEOUT_MAX_SHARED));
  fmap[name] = fn;
  return fn;
}

CUtensorMap make_tmap_2d(
    void* ptr, CUtensorMapDataType dtype, int elem_bytes,
    uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols,
    CUtensorMapSwizzle swizzle) {
  CUtensorMap tmap{};
  uint64_t gdim[2] = {cols, rows};
  uint64_t gstride[1] = {cols * static_cast<uint64_t>(elem_bytes)};
  uint32_t bdim[2] = {box_cols, box_rows};
  uint32_t estride[2] = {1, 1};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap, dtype, 2, ptr, gdim, gstride, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

// =============================================================================
// 1. Edge Fwd (NO p_f32 write): x_hat_f32 [E, K] @ W1 [2H, K]^T + b1 -> (h_f32, h_bf16)
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor> tf32_w1_swiglu_fwd_nop_op(
    const torch::Tensor& x_hat, const torch::Tensor& w1, const torch::Tensor& b1,
    int64_t variant) {
  TORCH_CHECK(x_hat.is_cuda() && x_hat.dtype() == torch::kFloat32 && x_hat.is_contiguous());
  TORCH_CHECK(w1.is_cuda() && w1.dtype() == torch::kFloat32 && w1.is_contiguous());
  TORCH_CHECK(b1.is_cuda() && b1.dtype() == torch::kFloat32 && b1.is_contiguous());
  const int64_t M = x_hat.size(0);
  const int64_t K = x_hat.size(1);
  const int64_t P = w1.size(0);
  const int64_t H = P / 2;
  TORCH_CHECK(w1.size(1) == K && b1.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(x_hat.device());
  auto opts_f32 = x_hat.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  auto h_f32 = torch::empty({M, H}, opts_f32);
  auto h_bf16 = torch::empty({M, H}, opts_bf16);
  if (M == 0) return {h_f32, h_bf16};

  const int64_t v = (variant < 0) ? 2 : variant;
  const int BM = (v >= 2) ? 128 : 64;
  const int BN_HALF = 64;
  const int BK = (v == 2) ? 16 : 32;
  const int STAGES = (v == 1 || v == 2) ? 3 : 2;
  const int THREADS = (v >= 2) ? 256 : ((v == 0) ? 128 : 160);
  const CUtensorMapSwizzle swz = (BK == 16) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const char* kname = (v == 0) ? "sm120_rec_tf32_w1_swiglu_fwd_nop_64x64_s2"
                    : (v == 1) ? "sm120_rec_tf32_w1_swiglu_fwd_nop_ws_64x64_s3"
                    : (v == 2) ? "sm120_rec_tf32_w1_swiglu_fwd_nop_128x64_bk16_s3"
                               : "sm120_rec_tf32_w1_swiglu_fwd_nop_128x64_bk32_s2";

  CUtensorMap tmap_a = make_tmap_2d(
      x_hat.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, swz);
  CUtensorMap tmap_b = make_tmap_2d(
      w1.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN_HALF, BK, swz);

  const int num_m = static_cast<int>((M + BM - 1) / BM);
  const int num_n = static_cast<int>(H / BN_HALF);
  const int dev = x_hat.device().index();
  const int grid_x = (v == 1) ? std::min(num_m * num_n, get_sm_count(dev)) : (num_m * num_n);
  const int stage_bytes = (BM * BK + 2 * BN_HALF * BK) * 4;
  const int smem_bytes = (v == 1)
      ? (STAGES * stage_bytes + BM * (BN_HALF + 4) * 4 + 128)
      : (STAGES * stage_bytes + 64);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  const float* b1_ptr = b1.data_ptr<float>();
  float* h_ptr = h_f32.data_ptr<float>();
  uint16_t* hb_ptr = reinterpret_cast<uint16_t*>(h_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_a, &tmap_b, &b1_ptr, &h_ptr, &hb_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {h_f32, h_bf16};
}

// =============================================================================
// 2A. Edge B2-from-B1 Dual-Input Weight-Reuse BF16 (keep dh_f32)
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bf16_w1_dual_gate_b2_op(
    const torch::Tensor& u_xhat_bf16, const torch::Tensor& x_hat_bf16,
    const torch::Tensor& w1_bf16_t, const torch::Tensor& b1,
    const torch::Tensor& dh_f32, int64_t variant) {
  TORCH_CHECK(u_xhat_bf16.is_cuda() && u_xhat_bf16.dtype() == torch::kBFloat16 && u_xhat_bf16.is_contiguous());
  TORCH_CHECK(x_hat_bf16.is_cuda() && x_hat_bf16.dtype() == torch::kBFloat16 && x_hat_bf16.is_contiguous());
  TORCH_CHECK(w1_bf16_t.is_cuda() && w1_bf16_t.dtype() == torch::kBFloat16 && w1_bf16_t.is_contiguous());
  TORCH_CHECK(b1.is_cuda() && b1.dtype() == torch::kFloat32 && b1.is_contiguous());
  TORCH_CHECK(dh_f32.is_cuda() && dh_f32.dtype() == torch::kFloat32 && dh_f32.is_contiguous());

  const int64_t M = u_xhat_bf16.size(0);
  const int64_t K = u_xhat_bf16.size(1);
  const int64_t P = w1_bf16_t.size(1);
  const int64_t H = P / 2;
  TORCH_CHECK(x_hat_bf16.size(0) == M && x_hat_bf16.size(1) == K);
  TORCH_CHECK(w1_bf16_t.size(0) == K && b1.size(0) == P && (K % 64 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  auto opts_f32 = dh_f32.options();
  auto opts_bf16 = u_xhat_bf16.options();
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_bf16 = torch::empty({M, H}, opts_bf16);
  auto d_p_b1_f32 = torch::empty({M, P}, opts_f32);
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  const int64_t v = (variant < 0) ? 0 : variant;
  const int BM = 64, BN_HALF = 64;
  const int BK = (v == 0) ? 32 : 64;
  const int STAGES = (v == 0) ? 3 : 2;
  const CUtensorMapSwizzle a_swiz = (v == 0) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const char* kname = (v == 0) ? "sm120_rec_bf16_w1_dual_gate_b2_64x64_bk32_s3"
                               : "sm120_rec_bf16_w1_dual_gate_b2_64x64_bk64_s2";

  CUtensorMap tmap_u = make_tmap_2d(
      u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, a_swiz);
  CUtensorMap tmap_x = make_tmap_2d(
      x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, a_swiz);
  CUtensorMap tmap_b = make_tmap_2d(
      w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int smem_bytes = STAGES * (2 * BM * BK + 2 * BK * BN_HALF) * 2 + 64;
  CUfunction fn = get_kernel(u_xhat_bf16.device().index(), kname, std::max(smem_bytes, 49152));

  const float* b1_ptr = b1.data_ptr<float>();
  const float* dh_ptr = dh_f32.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(u_h_bf16.data_ptr());
  float* dp_ptr = d_p_b1_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_b, &b1_ptr, &dh_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

// =============================================================================
// 2B. Edge B2-from-B1 TRIPLE-GEMM BF16 (Recompute BOTH p AND dh!)
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bf16_w1_dual_dh_gate_b2_op(
    const torch::Tensor& u_xhat_bf16, const torch::Tensor& x_hat_bf16,
    const torch::Tensor& w1_bf16_t, const torch::Tensor& dy_bf16,
    const torch::Tensor& w2_bf16, const torch::Tensor& b1) {
  TORCH_CHECK(u_xhat_bf16.is_cuda() && u_xhat_bf16.dtype() == torch::kBFloat16 && u_xhat_bf16.is_contiguous());
  TORCH_CHECK(x_hat_bf16.is_cuda() && x_hat_bf16.dtype() == torch::kBFloat16 && x_hat_bf16.is_contiguous());
  TORCH_CHECK(w1_bf16_t.is_cuda() && w1_bf16_t.dtype() == torch::kBFloat16 && w1_bf16_t.is_contiguous());
  TORCH_CHECK(dy_bf16.is_cuda() && dy_bf16.dtype() == torch::kBFloat16 && dy_bf16.is_contiguous());
  TORCH_CHECK(w2_bf16.is_cuda() && w2_bf16.dtype() == torch::kBFloat16 && w2_bf16.is_contiguous());
  TORCH_CHECK(b1.is_cuda() && b1.dtype() == torch::kFloat32 && b1.is_contiguous());

  const int64_t M = u_xhat_bf16.size(0);
  const int64_t K = u_xhat_bf16.size(1);
  const int64_t P = w1_bf16_t.size(1);
  const int64_t H = P / 2;
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  auto opts_f32 = b1.options();
  auto opts_bf16 = u_xhat_bf16.options();
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_bf16 = torch::empty({M, H}, opts_bf16);
  auto d_p_b1_f32 = torch::empty({M, P}, opts_f32);
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  const int BM = 64, BN_HALF = 64, BK = 32;
  CUtensorMap tmap_u = make_tmap_2d(
      u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_x = make_tmap_2d(
      x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(
      w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_dy = make_tmap_2d(
      dy_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(
      w2_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, H, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int smem_bytes = BM * BN_HALF * 4 + 2 * (2 * BM * BK + 2 * BK * BN_HALF) * 2 + 64; // 49216 B -> 2 CTAs/SM!
  CUfunction fn = get_kernel(u_xhat_bf16.device().index(), "sm120_rec_bf16_w1_dual_dh_gate_b2_64x64_bk32_s2", std::max(smem_bytes, 49152));

  const float* b1_ptr = b1.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(u_h_bf16.data_ptr());
  float* dp_ptr = d_p_b1_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &tmap_dy, &tmap_w2, &b1_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

// =============================================================================
// 2C. Edge B2-from-B1 ZERO-ERROR EXACT-TF32 p + BF16 u_p (Single W1_f32 load!)
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> tf32_bf16_w1_dual_gate_b2_op(
    const torch::Tensor& u_xhat_bf16, const torch::Tensor& x_f32,
    const torch::Tensor& w1_f32, const torch::Tensor& rstd,
    const torch::Tensor& gamma, const torch::Tensor& b1,
    const torch::Tensor& dh_f32) {
  TORCH_CHECK(u_xhat_bf16.is_cuda() && u_xhat_bf16.dtype() == torch::kBFloat16 && u_xhat_bf16.is_contiguous());
  TORCH_CHECK(x_f32.is_cuda() && x_f32.dtype() == torch::kFloat32 && x_f32.is_contiguous());
  TORCH_CHECK(w1_f32.is_cuda() && w1_f32.dtype() == torch::kFloat32 && w1_f32.is_contiguous());
  TORCH_CHECK(rstd.is_cuda() && rstd.dtype() == torch::kFloat32 && rstd.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.dtype() == torch::kFloat32 && gamma.is_contiguous());
  TORCH_CHECK(b1.is_cuda() && b1.dtype() == torch::kFloat32 && b1.is_contiguous());
  TORCH_CHECK(dh_f32.is_cuda() && dh_f32.dtype() == torch::kFloat32 && dh_f32.is_contiguous());

  const int64_t M = x_f32.size(0);
  const int64_t K = x_f32.size(1);
  const int64_t P = w1_f32.size(0);
  const int64_t H = P / 2;
  TORCH_CHECK(P % 2 == 0 && w1_f32.size(1) == K && b1.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(x_f32.device());
  auto opts_f32 = x_f32.options();
  auto opts_bf16 = u_xhat_bf16.options();
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_bf16 = torch::empty({M, H}, opts_bf16);
  auto d_p_b1_f32 = torch::empty({M, P}, opts_f32);
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  const int BM = 64, BN_HALF = 64, BK = 32;
  CUtensorMap tmap_u = make_tmap_2d(
      u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_x = make_tmap_2d(
      x_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w1 = make_tmap_2d(
      w1_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN_HALF, BK, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int stage_bytes = BM * BK * 4 + BM * BK * 2 + 2 * BN_HALF * BK * 4; // 28 KB
  const int smem_bytes = 2 * stage_bytes + 64; // 56 KB
  CUfunction fn = get_kernel(x_f32.device().index(), "sm120_rec_tf32_bf16_w1_dual_gate_b2_64x64_bk32_s2", std::max(smem_bytes, 65536));

  const float* rstd_ptr = rstd.data_ptr<float>();
  const float* gamma_ptr = gamma.data_ptr<float>();
  const float* b1_ptr = b1.data_ptr<float>();
  const float* dh_ptr = dh_f32.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(u_h_bf16.data_ptr());
  float* dp_ptr = d_p_b1_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &dh_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

// =============================================================================
// 3A. Edge B1 Dual-GEMM (TF32 dy@W2 + BF16 x_hat@W1^T) — save_dh=true|false
// =============================================================================
std::tuple<c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor> w2b_bf16p_gate_b1_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_hat_bf16, const torch::Tensor& w1_bf16_t,
    const torch::Tensor& b1, bool save_dh) {
  TORCH_CHECK(dy.is_cuda() && dy.dtype() == torch::kFloat32 && dy.is_contiguous());
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kFloat32 && w2.is_contiguous());
  TORCH_CHECK(x_hat_bf16.is_cuda() && x_hat_bf16.dtype() == torch::kBFloat16 && x_hat_bf16.is_contiguous());
  TORCH_CHECK(w1_bf16_t.is_cuda() && w1_bf16_t.dtype() == torch::kBFloat16 && w1_bf16_t.is_contiguous());
  TORCH_CHECK(b1.is_cuda() && b1.dtype() == torch::kFloat32 && b1.is_contiguous());

  const int64_t M = dy.size(0);
  const int64_t K = dy.size(1);
  const int64_t H = w2.size(1);
  const int64_t P = 2 * H;
  TORCH_CHECK(w2.size(0) == K && x_hat_bf16.size(0) == M && x_hat_bf16.size(1) == K && w1_bf16_t.size(0) == K && w1_bf16_t.size(1) == P && b1.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  c10::optional<torch::Tensor> dh_opt;
  if (save_dh) dh_opt = torch::empty({M, H}, opts_f32);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_bf16 = torch::empty({M, P}, opts_bf16);
  if (M == 0) return {dh_opt, dp_f32, dp_bf16};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64; // 49216 B -> 2 CTAs/SM!
  const float* b1_ptr = b1.data_ptr<float>();
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  if (save_dh) {
    CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_b1_savedh_64x64", std::max(smem_bytes, 49152));
    float* dh_ptr = dh_opt->data_ptr<float>();
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &dh_ptr, &dp_ptr, &dpb_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  } else {
    CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_b1_nodh_v2_64x64", std::max(smem_bytes, 49152));
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &dp_ptr, &dpb_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  }
  return {dh_opt, dp_f32, dp_bf16};
}

// =============================================================================
// 4A. Edge B2-from-Fwd Dual-GEMM (TF32 dy@W2 + BF16 x_hat@W1^T) + prior + db1
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_bwd_accum_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_hat_bf16, const torch::Tensor& w1_bf16_t,
    const torch::Tensor& b1, const c10::optional<torch::Tensor>& prior_opt) {
  TORCH_CHECK(dy.is_cuda() && dy.dtype() == torch::kFloat32 && dy.is_contiguous());
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kFloat32 && w2.is_contiguous());
  TORCH_CHECK(x_hat_bf16.is_cuda() && x_hat_bf16.dtype() == torch::kBFloat16 && x_hat_bf16.is_contiguous());
  TORCH_CHECK(w1_bf16_t.is_cuda() && w1_bf16_t.dtype() == torch::kBFloat16 && w1_bf16_t.is_contiguous());
  TORCH_CHECK(b1.is_cuda() && b1.dtype() == torch::kFloat32 && b1.is_contiguous());

  const int64_t M = dy.size(0);
  const int64_t K = dy.size(1);
  const int64_t H = w2.size(1);
  const int64_t P = 2 * H;
  TORCH_CHECK(w2.size(0) == K && x_hat_bf16.size(0) == M && x_hat_bf16.size(1) == K && w1_bf16_t.size(0) == K && w1_bf16_t.size(1) == P && b1.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_bf16 = torch::empty({M, P}, opts_bf16);
  auto db1 = torch::zeros({P}, opts_f32);
  if (M == 0) return {dp_f32, dp_bf16, db1};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_bwd_accum_v2_64x64", std::max(smem_bytes, 49152));

  const float* b1_ptr = b1.data_ptr<float>();
  const float* prior_ptr = (prior_opt.has_value() && prior_opt->defined()) ? prior_opt->data_ptr<float>() : nullptr;
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  float* db1_ptr = db1.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &prior_ptr, &dp_ptr, &dpb_ptr, &db1_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, db1};
}

// =============================================================================
// 3B & 4B. Edge B1 & B2-from-Fwd ZERO-ERROR EXACT-TF32 Dual-GEMM
// =============================================================================
std::tuple<c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor> w2b_tf32p_gate_b1_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_f32, const torch::Tensor& w1_f32,
    const torch::Tensor& rstd, const torch::Tensor& gamma,
    const torch::Tensor& b1, bool save_dh) {
  TORCH_CHECK(dy.is_cuda() && dy.is_contiguous() && dy.dtype() == torch::kFloat32 && dy.dim() == 2);
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == torch::kFloat32 && w2.dim() == 2);
  TORCH_CHECK(x_f32.is_cuda() && x_f32.is_contiguous() && x_f32.dtype() == torch::kFloat32 && x_f32.dim() == 2);
  TORCH_CHECK(w1_f32.is_cuda() && w1_f32.is_contiguous() && w1_f32.dtype() == torch::kFloat32 && w1_f32.dim() == 2);
  TORCH_CHECK(rstd.is_cuda() && rstd.is_contiguous() && rstd.dtype() == torch::kFloat32);
  TORCH_CHECK(gamma.is_cuda() && gamma.is_contiguous() && gamma.dtype() == torch::kFloat32);
  TORCH_CHECK(b1.is_cuda() && b1.is_contiguous() && b1.dtype() == torch::kFloat32);
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1), P = 2 * H;
  TORCH_CHECK(w2.size(0) == K && x_f32.size(0) == M && x_f32.size(1) == K && w1_f32.size(0) == P && w1_f32.size(1) == K && b1.size(0) == P);
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0), "w2b_tf32p_gate_b1 requires K%32==0 && H%64==0");
  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  c10::optional<torch::Tensor> dh_opt;
  if (save_dh) dh_opt = torch::empty({M, H}, opts_f32);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_bf16 = torch::empty({M, P}, opts_bf16);
  if (M == 0) return {dh_opt, dp_f32, dp_bf16};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN, BK, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BN * BK) * 4 + 64; // 64 KB
  const float* rstd_ptr = rstd.data_ptr<float>();
  const float* gamma_ptr = gamma.data_ptr<float>();
  const float* b1_ptr = b1.data_ptr<float>();
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  if (save_dh) {
    CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_tf32p_gate_b1_savedh_64x64", std::max(smem_bytes, 65536));
    float* dh_ptr = dh_opt->data_ptr<float>();
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &dh_ptr, &dp_ptr, &dpb_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  } else {
    CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_tf32p_gate_b1_nodh_64x64", std::max(smem_bytes, 65536));
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &dp_ptr, &dpb_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  }
  return {dh_opt, dp_f32, dp_bf16};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w2b_tf32p_gate_bwd_accum_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_f32, const torch::Tensor& w1_f32,
    const torch::Tensor& rstd, const torch::Tensor& gamma,
    const torch::Tensor& b1, const c10::optional<torch::Tensor>& prior_opt) {
  TORCH_CHECK(dy.is_cuda() && dy.is_contiguous() && dy.dtype() == torch::kFloat32 && dy.dim() == 2);
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == torch::kFloat32 && w2.dim() == 2);
  TORCH_CHECK(x_f32.is_cuda() && x_f32.is_contiguous() && x_f32.dtype() == torch::kFloat32 && x_f32.dim() == 2);
  TORCH_CHECK(w1_f32.is_cuda() && w1_f32.is_contiguous() && w1_f32.dtype() == torch::kFloat32 && w1_f32.dim() == 2);
  TORCH_CHECK(rstd.is_cuda() && rstd.is_contiguous() && rstd.dtype() == torch::kFloat32);
  TORCH_CHECK(gamma.is_cuda() && gamma.is_contiguous() && gamma.dtype() == torch::kFloat32);
  TORCH_CHECK(b1.is_cuda() && b1.is_contiguous() && b1.dtype() == torch::kFloat32);
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1), P = 2 * H;
  TORCH_CHECK(w2.size(0) == K && x_f32.size(0) == M && x_f32.size(1) == K && w1_f32.size(0) == P && w1_f32.size(1) == K && b1.size(0) == P);
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0), "w2b_tf32p_gate_bwd_accum requires K%32==0 && H%64==0");
  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_bf16 = torch::empty({M, P}, opts_bf16);
  auto db1 = torch::zeros({P}, opts_f32);
  if (M == 0) return {dp_f32, dp_bf16, db1};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN, BK, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BN * BK) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_tf32p_gate_bwd_accum_64x64", std::max(smem_bytes, 65536));

  const float* rstd_ptr = rstd.data_ptr<float>();
  const float* gamma_ptr = gamma.data_ptr<float>();
  const float* b1_ptr = b1.data_ptr<float>();
  const float* prior_ptr = (prior_opt.has_value() && prior_opt->defined()) ? prior_opt->data_ptr<float>() : nullptr;
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  float* db1_ptr = db1.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &prior_ptr, &dp_ptr, &dpb_ptr, &db1_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, db1};
}


std::tuple<c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor> w2b_tf32p_bk16_gate_b1_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_f32, const torch::Tensor& w1_f32,
    const torch::Tensor& rstd, const torch::Tensor& gamma,
    const torch::Tensor& b1) {
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1), P = 2 * H;
  TORCH_CHECK(w2.size(0) == K && x_f32.size(0) == M && x_f32.size(1) == K && w1_f32.size(0) == P && w1_f32.size(1) == K && b1.size(0) == P && (K % 32 == 0) && (H % 64 == 0));
  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  c10::optional<torch::Tensor> dh_opt = torch::empty({M, H}, opts_f32);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_bf16 = torch::empty({M, P}, opts_bf16);
  if (M == 0) return {dh_opt, dp_f32, dp_bf16};

  const int BM = 64, BN = 64, BK1 = 32, BK2 = 16;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK1, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK1, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK2, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN, BK2, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK1 + 2 * BK1 * 32) * 4 + 64; // 49216 B -> 2 CTAs/SM!
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_tf32p_bk16_gate_b1_savedh_64x64", std::max(smem_bytes, 49152));
  const float* rstd_ptr = rstd.data_ptr<float>();
  const float* gamma_ptr = gamma.data_ptr<float>();
  const float* b1_ptr = b1.data_ptr<float>();
  float* dh_ptr = dh_opt->data_ptr<float>();
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &dh_ptr, &dp_ptr, &dpb_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dh_opt, dp_f32, dp_bf16};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w2b_tf32p_bk16_gate_bwd_accum_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_f32, const torch::Tensor& w1_f32,
    const torch::Tensor& rstd, const torch::Tensor& gamma,
    const torch::Tensor& b1, const c10::optional<torch::Tensor>& prior_opt) {
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1), P = 2 * H;
  TORCH_CHECK(w2.size(0) == K && x_f32.size(0) == M && x_f32.size(1) == K && w1_f32.size(0) == P && w1_f32.size(1) == K && b1.size(0) == P && (K % 32 == 0) && (H % 64 == 0));
  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto opts_bf16 = opts_f32.dtype(torch::kBFloat16);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_bf16 = torch::empty({M, P}, opts_bf16);
  auto db1 = torch::zeros({P}, opts_f32);
  if (M == 0) return {dp_f32, dp_bf16, db1};

  const int BM = 64, BN = 64, BK1 = 32, BK2 = 16;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK1, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK1, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK2, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN, BK2, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK1 + 2 * BK1 * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_tf32p_bk16_gate_bwd_accum_64x64", std::max(smem_bytes, 49152));
  const float* rstd_ptr = rstd.data_ptr<float>();
  const float* gamma_ptr = gamma.data_ptr<float>();
  const float* b1_ptr = b1.data_ptr<float>();
  const float* prior_ptr = (prior_opt.has_value() && prior_opt->defined()) ? prior_opt->data_ptr<float>() : nullptr;
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  float* db1_ptr = db1.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &prior_ptr, &dp_ptr, &dpb_ptr, &db1_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, db1};
}


// 2C-v2: 2-CTA/SM Exact-TF32 p + BF16 u_p (BK=16, STAGES=3 = 42 KB!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> tf32_bf16_w1_dual_gate_b2_bk16_op(
    const torch::Tensor& u_xhat_bf16, const torch::Tensor& x_f32,
    const torch::Tensor& w1_f32, const torch::Tensor& rstd,
    const torch::Tensor& gamma, const torch::Tensor& b1,
    const torch::Tensor& dh_f32) {
  const int64_t M = x_f32.size(0), K = x_f32.size(1), P = w1_f32.size(0), H = P / 2;
  TORCH_CHECK(P % 2 == 0 && w1_f32.size(1) == K && b1.size(0) == P && (K % 16 == 0) && (H % 64 == 0));
  c10::cuda::CUDAGuard guard(x_f32.device());
  auto opts_f32 = x_f32.options();
  auto opts_bf16 = u_xhat_bf16.options();
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_bf16 = torch::empty({M, H}, opts_bf16);
  auto d_p_b1_f32 = torch::empty({M, P}, opts_f32);
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1_f32};

  const int BM = 64, BN_HALF = 64, BK = 16, STAGES = 3;
  CUtensorMap tmap_u = make_tmap_2d(u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_NONE);
  CUtensorMap tmap_x = make_tmap_2d(x_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_f32.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN_HALF, BK, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int stage_bytes = BM * BK * 4 + BM * BK * 2 + 2 * BN_HALF * BK * 4; // 14 KB
  const int smem_bytes = STAGES * stage_bytes + 64; // 42 KB -> 2 CTAs/SM!
  CUfunction fn = get_kernel(x_f32.device().index(), "sm120_rec_tf32_bf16_w1_dual_gate_b2_64x64_bk16_s3", std::max(smem_bytes, 49152));
  const float* rstd_ptr = rstd.data_ptr<float>();
  const float* gamma_ptr = gamma.data_ptr<float>();
  const float* b1_ptr = b1.data_ptr<float>();
  const float* dh_ptr = dh_f32.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(u_h_bf16.data_ptr());
  float* dp_ptr = d_p_b1_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &rstd_ptr, &gamma_ptr, &b1_ptr, &dh_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f32};
}

// 5A. Rev-MLP Fwd No-P (128x128_bk16_s3)
std::tuple<torch::Tensor, torch::Tensor> rev_fwd_silu_nop_op(
    const torch::Tensor& x_norm, const torch::Tensor& w1, const torch::Tensor& b1) {
  TORCH_CHECK(x_norm.is_cuda() && x_norm.is_contiguous() && x_norm.dtype() == torch::kFloat32 && x_norm.dim() == 2);
  TORCH_CHECK(w1.is_cuda() && w1.is_contiguous() && w1.dtype() == torch::kFloat32 && w1.dim() == 2);
  TORCH_CHECK(b1.is_cuda() && b1.is_contiguous() && b1.dtype() == torch::kFloat32);
  const int64_t M = x_norm.size(0), K = x_norm.size(1), N = w1.size(0);
  TORCH_CHECK(w1.size(1) == K && b1.size(0) == N && (K % 16 == 0) && (N % 128 == 0),
              "rev_fwd_silu_nop requires w1[N,K], b1[N], K%16==0, N%128==0");
  c10::cuda::CUDAGuard guard(x_norm.device());
  auto h_f32 = torch::empty({M, N}, x_norm.options());
  auto h_bf16 = torch::empty({M, N}, x_norm.options().dtype(torch::kBFloat16));
  if (M == 0) return {h_f32, h_bf16};

  const int BM = 128, BN = 128, BK = 16, STAGES = 3;
  CUtensorMap tmap_a = make_tmap_2d(x_norm.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_b = make_tmap_2d(w1.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, N, K, BN, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (N / BN));
  const int smem_bytes = STAGES * (BM * BK + BN * BK) * 4 + 64; // 48 KB -> 2 CTAs/SM!
  CUfunction fn = get_kernel(x_norm.device().index(), "sm120_rec_rev_fwd_nop_128x128_bk16_s3", std::max(smem_bytes, 49152));
  const float* b1_ptr = b1.data_ptr<float>();
  float* h_ptr = h_f32.data_ptr<float>();
  uint16_t* hb_ptr = reinterpret_cast<uint16_t*>(h_bf16.data_ptr());
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  void* args[] = {&tmap_a, &tmap_b, &b1_ptr, &h_ptr, &hb_ptr, &Mi, &Ni, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
  return {h_f32, h_bf16};
}

// 5B. Rev-MLP B1 (BF16 p + no dh_f32 + in-loop dy_bf16!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rev_b1_bf16p_nodh_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_norm_bf16, const torch::Tensor& w1_bf16_t,
    const torch::Tensor& b1) {
  TORCH_CHECK(dy.is_cuda() && dy.is_contiguous() && dy.dtype() == torch::kFloat32 && dy.dim() == 2);
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == torch::kFloat32 && w2.dim() == 2);
  TORCH_CHECK(x_norm_bf16.is_cuda() && x_norm_bf16.is_contiguous() && x_norm_bf16.dtype() == torch::kBFloat16 && x_norm_bf16.dim() == 2);
  TORCH_CHECK(w1_bf16_t.is_cuda() && w1_bf16_t.is_contiguous() && w1_bf16_t.dtype() == torch::kBFloat16 && w1_bf16_t.dim() == 2);
  TORCH_CHECK(b1.is_cuda() && b1.is_contiguous() && b1.dtype() == torch::kFloat32);
  const int64_t M = dy.size(0), K_dy = dy.size(1), H = w2.size(1), K_x = x_norm_bf16.size(1);
  TORCH_CHECK(w2.size(0) == K_dy && x_norm_bf16.size(0) == M && w1_bf16_t.size(0) == K_x && w1_bf16_t.size(1) == H && b1.size(0) == H);
  TORCH_CHECK((K_dy % 32 == 0) && (K_x % 32 == 0) && (H % 64 == 0), "rev_b1_bf16p_nodh requires K%32==0 && H%64==0");
  c10::cuda::CUDAGuard guard(dy.device());
  auto dp_f32 = torch::empty({M, H}, dy.options());
  auto dp_bf16 = torch::empty({M, H}, dy.options().dtype(torch::kBFloat16));
  auto dy_bf16 = torch::empty({M, K_dy}, dy.options().dtype(torch::kBFloat16));
  if (M == 0) return {dp_f32, dp_bf16, dy_bf16};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K_dy, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K_dy, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_norm_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_x, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K_x, H, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64; // 49216 B
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_rev_b1_bf16p_nodh_64x64", std::max(smem_bytes, 49152));
  const float* b1_ptr = b1.data_ptr<float>();
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  uint16_t* dyb_ptr = reinterpret_cast<uint16_t*>(dy_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Kdi = static_cast<int>(K_dy), Kxi = static_cast<int>(K_x);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &dp_ptr, &dpb_ptr, &dyb_ptr, &Mi, &Hi, &Kdi, &Kxi};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, dy_bf16};
}

// 5C. Rev-MLP B2-from-B1 Triple-GEMM (BF16 dh + BF16 dual [u_x, x_norm] @ W1^T)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rev_b2_b1_bf16_dual_dh_op(
    const torch::Tensor& u_x_bf16, const torch::Tensor& x_norm_bf16,
    const torch::Tensor& w1_bf16_t, const torch::Tensor& dy_bf16,
    const torch::Tensor& w2_bf16, const torch::Tensor& b1) {
  const int64_t M = u_x_bf16.size(0), K_x = u_x_bf16.size(1), H = w1_bf16_t.size(1), K_dy = dy_bf16.size(1);
  TORCH_CHECK(x_norm_bf16.size(0) == M && x_norm_bf16.size(1) == K_x && w1_bf16_t.size(0) == K_x && w2_bf16.size(0) == K_dy && w2_bf16.size(1) == H && b1.size(0) == H && (K_dy % 32 == 0) && (K_x % 32 == 0) && (H % 64 == 0));
  c10::cuda::CUDAGuard guard(u_x_bf16.device());
  auto uh_f32 = torch::empty({M, H}, b1.options());
  auto uh_bf16 = torch::empty({M, H}, u_x_bf16.options());
  auto dp_f32 = torch::empty({M, H}, b1.options());
  if (M == 0) return {uh_f32, uh_bf16, dp_f32};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_u = make_tmap_2d(u_x_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_x, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_x = make_tmap_2d(x_norm_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_x, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K_x, H, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_dy = make_tmap_2d(dy_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_dy, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K_dy, H, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (2 * BM * BK + BK * BN) * 2 + 64; // 40960+64 -> 2 CTAs/SM!
  CUfunction fn = get_kernel(u_x_bf16.device().index(), "sm120_rec_rev_b2_b1_bf16_dual_dh_64x64", std::max(smem_bytes, 49152));
  const float* b1_ptr = b1.data_ptr<float>();
  float* uh_ptr = uh_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(uh_bf16.data_ptr());
  float* dp_ptr = dp_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Kdi = static_cast<int>(K_dy), Kxi = static_cast<int>(K_x);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &tmap_dy, &tmap_w2, &b1_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &Mi, &Hi, &Kdi, &Kxi};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {uh_f32, uh_bf16, dp_f32};
}

// 5D. Rev-MLP B2-from-Fwd (BF16 p + prior + db1)
std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>> rev_b2_fwd_bf16p_op(
    const torch::Tensor& dy, const torch::Tensor& w2,
    const torch::Tensor& x_norm_bf16, const torch::Tensor& w1_bf16_t,
    const torch::Tensor& b1, const c10::optional<torch::Tensor>& prior_opt, bool compute_db) {
  const int64_t M = dy.size(0), K_dy = dy.size(1), H = w2.size(1), K_x = x_norm_bf16.size(1);
  TORCH_CHECK(w2.size(0) == K_dy && w1_bf16_t.size(0) == K_x && w1_bf16_t.size(1) == H && b1.size(0) == H && (K_dy % 32 == 0) && (K_x % 32 == 0) && (H % 64 == 0));
  c10::cuda::CUDAGuard guard(dy.device());
  auto dp_f32 = torch::empty({M, H}, dy.options());
  auto dp_bf16 = torch::empty({M, H}, dy.options().dtype(torch::kBFloat16));
  c10::optional<torch::Tensor> db_opt;
  if (compute_db) db_opt = torch::zeros({H}, dy.options());
  if (M == 0) return {dp_f32, dp_bf16, db_opt};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K_dy, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K_dy, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_norm_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_x, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K_x, H, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_rev_b2_fwd_bf16p_64x64", std::max(smem_bytes, 49152));
  const float* b1_ptr = b1.data_ptr<float>();
  const float* prior_ptr = (prior_opt.has_value() && prior_opt->defined()) ? prior_opt->data_ptr<float>() : nullptr;
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  float* db_ptr = compute_db ? db_opt->data_ptr<float>() : nullptr;
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Kdi = static_cast<int>(K_dy), Kxi = static_cast<int>(K_x);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &prior_ptr, &dp_ptr, &dpb_ptr, &db_ptr, &Mi, &Hi, &Kdi, &Kxi};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, db_opt};
}


// 6A. Rev-MLP B1 No-DH (128x128_bk16_s3, drops dh_f32 write = -48.1 MB/call!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rev_b1_nodh_op(
    const torch::Tensor& dy, const torch::Tensor& w2, const torch::Tensor& p_f32) {
  TORCH_CHECK(dy.is_cuda() && dy.is_contiguous() && dy.dtype() == torch::kFloat32 && dy.dim() == 2);
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == torch::kFloat32 && w2.dim() == 2);
  TORCH_CHECK(p_f32.is_cuda() && p_f32.is_contiguous() && p_f32.dtype() == torch::kFloat32 && p_f32.dim() == 2);
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f32.size(0) == M && p_f32.size(1) == H && (K % 16 == 0) && (H % 128 == 0),
              "rev_b1_nodh requires K%16==0 && H%128==0");
  c10::cuda::CUDAGuard guard(dy.device());
  auto dp_f32 = torch::empty({M, H}, dy.options());
  auto dp_bf16 = torch::empty({M, H}, dy.options().dtype(torch::kBFloat16));
  auto dy_bf16 = torch::empty({M, K}, dy.options().dtype(torch::kBFloat16));
  if (M == 0) return {dp_f32, dp_bf16, dy_bf16};

  const int BM = 128, BN = 128, BK = 16, STAGES = 3;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = STAGES * (BM * BK + 4 * BK * 32) * 4 + 64; // 48 KB -> 2 CTAs/SM!
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_rev_b1_nodh_128x128_bk16_s3", std::max(smem_bytes, 49152));
  const float* p_ptr = p_f32.data_ptr<float>();
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  uint16_t* dyb_ptr = reinterpret_cast<uint16_t*>(dy_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &p_ptr, &dp_ptr, &dpb_ptr, &dyb_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, dy_bf16};
}

// 6B. Rev-MLP B2-from-B1 dh-Recompute (BF16 dy@W2 + BF16 u_x@W1^T, reads p_f32)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rev_b2_b1_dh_bf16_op(
    const torch::Tensor& u_x_bf16, const torch::Tensor& w1_bf16_t,
    const torch::Tensor& dy_bf16, const torch::Tensor& w2_bf16,
    const torch::Tensor& p_f32) {
  TORCH_CHECK(u_x_bf16.is_cuda() && u_x_bf16.is_contiguous() && u_x_bf16.dtype() == torch::kBFloat16 && u_x_bf16.dim() == 2);
  TORCH_CHECK(w1_bf16_t.is_cuda() && w1_bf16_t.is_contiguous() && w1_bf16_t.dtype() == torch::kBFloat16 && w1_bf16_t.dim() == 2);
  TORCH_CHECK(dy_bf16.is_cuda() && dy_bf16.is_contiguous() && dy_bf16.dtype() == torch::kBFloat16 && dy_bf16.dim() == 2);
  TORCH_CHECK(w2_bf16.is_cuda() && w2_bf16.is_contiguous() && w2_bf16.dtype() == torch::kBFloat16 && w2_bf16.dim() == 2);
  TORCH_CHECK(p_f32.is_cuda() && p_f32.is_contiguous() && p_f32.dtype() == torch::kFloat32 && p_f32.dim() == 2);
  const int64_t M = u_x_bf16.size(0), K_x = u_x_bf16.size(1), H = w1_bf16_t.size(1), K_dy = dy_bf16.size(1);
  TORCH_CHECK(w1_bf16_t.size(0) == K_x && dy_bf16.size(0) == M && w2_bf16.size(0) == K_dy && w2_bf16.size(1) == H && p_f32.size(0) == M && p_f32.size(1) == H);
  TORCH_CHECK((K_x % 32 == 0) && (K_dy % 32 == 0) && (H % 64 == 0), "rev_b2_b1_dh_bf16 requires K%32==0 && H%64==0");
  c10::cuda::CUDAGuard guard(u_x_bf16.device());
  auto uh_f32 = torch::empty({M, H}, p_f32.options());
  auto uh_bf16 = torch::empty({M, H}, u_x_bf16.options());
  auto dp_f32 = torch::empty({M, H}, p_f32.options());
  if (M == 0) return {uh_f32, uh_bf16, dp_f32};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_u = make_tmap_2d(u_x_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_x, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K_x, H, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_dy = make_tmap_2d(dy_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K_dy, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K_dy, H, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 3 * (BM * BK + BK * BN) * 2 + 64; // 40960+64 -> 2 CTAs/SM!
  CUfunction fn = get_kernel(u_x_bf16.device().index(), "sm120_rec_rev_b2_b1_dh_bf16_64x64", std::max(smem_bytes, 49152));
  const float* p_ptr = p_f32.data_ptr<float>();
  float* uh_ptr = uh_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(uh_bf16.data_ptr());
  float* dp_ptr = dp_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Kdi = static_cast<int>(K_dy), Kxi = static_cast<int>(K_x);
  void* args[] = {&tmap_u, &tmap_w1, &tmap_dy, &tmap_w2, &p_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &Mi, &Hi, &Kdi, &Kxi};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {uh_f32, uh_bf16, dp_f32};
}


// =============================================================================
// Synergy Ops: Micro-Recompute + SFP16-E8M0-G32 dp16 / q2
// =============================================================================
inline torch::Tensor ensure_aligned(const torch::Tensor& t, uintptr_t align_bytes) {
  return ((reinterpret_cast<uintptr_t>(t.data_ptr()) & (align_bytes - 1u)) == 0) ? t : t.clone(at::MemoryFormat::Contiguous);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bf16_w1_dual_dh_gate_b2_q2_op(
    const torch::Tensor& u_xhat_bf16_in, const torch::Tensor& x_hat_bf16_in,
    const torch::Tensor& w1_bf16_t_in, const torch::Tensor& dy_bf16_in,
    const torch::Tensor& w2_bf16_in, const torch::Tensor& b1_in) {
  TORCH_CHECK(u_xhat_bf16_in.is_cuda() && u_xhat_bf16_in.dtype() == torch::kBFloat16 && u_xhat_bf16_in.dim() == 2 && u_xhat_bf16_in.is_contiguous());
  const auto dev_obj = u_xhat_bf16_in.device();
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(dy_bf16_in.is_cuda() && dy_bf16_in.device() == dev_obj && dy_bf16_in.dtype() == torch::kBFloat16 && dy_bf16_in.dim() == 2 && dy_bf16_in.is_contiguous());
  TORCH_CHECK(w2_bf16_in.is_cuda() && w2_bf16_in.device() == dev_obj && w2_bf16_in.dtype() == torch::kBFloat16 && w2_bf16_in.dim() == 2 && w2_bf16_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());

  const int64_t M = u_xhat_bf16_in.size(0);
  const int64_t K = u_xhat_bf16_in.size(1);
  const int64_t P = w1_bf16_t_in.size(1);
  const int64_t H = P / 2;
  TORCH_CHECK(x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K &&
              dy_bf16_in.size(0) == M && dy_bf16_in.size(1) == K,
              "bf16_w1_dual_dh_gate_b2_q2: x_hat_bf16 and dy_bf16 must match u_xhat_bf16 shape [M, K]");
  TORCH_CHECK(P % 2 == 0 && w1_bf16_t_in.size(0) == K && w2_bf16_in.size(0) == K && w2_bf16_in.size(1) == H && b1_in.size(0) == P && (K % 32 == 0) && (H % 64 == 0));
  auto u_xhat_bf16 = ensure_aligned(u_xhat_bf16_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto dy_bf16 = ensure_aligned(dy_bf16_in, 16);
  auto w2_bf16 = ensure_aligned(w2_bf16_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);

  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  auto opts_f32 = b1.options();
  auto opts_bf16 = u_xhat_bf16.options();
  auto opts_f16 = opts_f32.dtype(torch::kFloat16);
  auto opts_u8 = opts_f32.dtype(torch::kUInt8);
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_bf16 = torch::empty({M, H}, opts_bf16);
  auto d_p_b1_f16 = torch::empty({M, P}, opts_f16);
  auto d_p_b1_scale = torch::empty({M, P / 32}, opts_u8);
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1_f16, d_p_b1_scale};

  const int BM = 64, BN_HALF = 64, BK = 32;
  CUtensorMap tmap_u = make_tmap_2d(u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_dy = make_tmap_2d(dy_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, H, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int smem_bytes = BM * BN_HALF * 4 + 2 * (2 * BM * BK + 2 * BK * BN_HALF) * 2 + 64;
  CUfunction fn = get_kernel(u_xhat_bf16.device().index(), "sm120_rec_bf16_w1_dual_dh_gate_b2_q2_64x64_bk32_s2", std::max(smem_bytes, 49152));

  const float* b1_ptr = b1.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint16_t* uhb_ptr = reinterpret_cast<uint16_t*>(u_h_bf16.data_ptr());
  void* dp_ptr = d_p_b1_f16.data_ptr();
  uint8_t* dps_ptr = d_p_b1_scale.data_ptr<uint8_t>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &tmap_dy, &tmap_w2, &b1_ptr, &uh_ptr, &uhb_ptr, &dp_ptr, &dps_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1_f16, d_p_b1_scale};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_b1_dp16_op(
    const torch::Tensor& dy_in, const torch::Tensor& w2_in,
    const torch::Tensor& x_hat_bf16_in, const torch::Tensor& w1_bf16_t_in,
    const torch::Tensor& b1_in) {
  TORCH_CHECK(dy_in.is_cuda() && dy_in.dtype() == torch::kFloat32 && dy_in.dim() == 2 && dy_in.is_contiguous());
  const auto dev_obj = dy_in.device();
  TORCH_CHECK(w2_in.is_cuda() && w2_in.device() == dev_obj && w2_in.dtype() == torch::kFloat32 && w2_in.dim() == 2 && w2_in.is_contiguous());
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());

  const int64_t M = dy_in.size(0);
  const int64_t K = dy_in.size(1);
  const int64_t H = w2_in.size(1);
  const int64_t P = 2 * H;
  TORCH_CHECK(w2_in.size(0) == K && x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && w1_bf16_t_in.size(0) == K && w1_bf16_t_in.size(1) == P && b1_in.size(0) == P && (K % 32 == 0) && (H % 64 == 0));
  auto dy = ensure_aligned(dy_in, 16);
  auto w2 = ensure_aligned(w2_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);

  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto dp_f16 = torch::empty({M, P}, opts_f32.dtype(torch::kFloat16));
  auto dp_scale = torch::empty({M, P / 32}, opts_f32.dtype(torch::kUInt8));
  auto dp_bf16 = torch::empty({M, P}, opts_f32.dtype(torch::kBFloat16));
  if (M == 0) return {dp_f16, dp_scale, dp_bf16};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_b1_nodh_v2_dp16_64x64", std::max(smem_bytes, 49152));
  const float* b1_ptr = b1.data_ptr<float>();
  void* dp_ptr = dp_f16.data_ptr();
  uint8_t* dps_ptr = dp_scale.data_ptr<uint8_t>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &dp_ptr, &dps_ptr, &dpb_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f16, dp_scale, dp_bf16};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_bwd_accum_q2_dp16_op(
    const torch::Tensor& dy_in, const torch::Tensor& w2_in,
    const torch::Tensor& x_hat_bf16_in, const torch::Tensor& w1_bf16_t_in,
    const torch::Tensor& b1_in,
    const c10::optional<torch::Tensor>& prior_data_opt,
    const c10::optional<torch::Tensor>& prior_scale_opt) {
  TORCH_CHECK(dy_in.is_cuda() && dy_in.dtype() == torch::kFloat32 && dy_in.dim() == 2 && dy_in.is_contiguous());
  const auto dev_obj = dy_in.device();
  TORCH_CHECK(w2_in.is_cuda() && w2_in.device() == dev_obj && w2_in.dtype() == torch::kFloat32 && w2_in.dim() == 2 && w2_in.is_contiguous());
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());

  const int64_t M = dy_in.size(0);
  const int64_t K = dy_in.size(1);
  const int64_t H = w2_in.size(1);
  const int64_t P = 2 * H;
  TORCH_CHECK(w2_in.size(0) == K && x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && w1_bf16_t_in.size(0) == K && w1_bf16_t_in.size(1) == P && b1_in.size(0) == P && (K % 32 == 0) && (H % 64 == 0));
  auto dy = ensure_aligned(dy_in, 16);
  auto w2 = ensure_aligned(w2_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);

  const bool has_prior = prior_data_opt.has_value() && prior_data_opt->defined();
  const bool has_prior_sc = prior_scale_opt.has_value() && prior_scale_opt->defined();
  const bool prior_is_sfp16 = has_prior && prior_data_opt->dtype() == torch::kFloat16;
  torch::Tensor prior_data_al;
  if (has_prior) {
    TORCH_CHECK(prior_data_opt->is_cuda() && prior_data_opt->device() == dev_obj &&
                prior_data_opt->dim() == 2 && prior_data_opt->size(0) == M && prior_data_opt->size(1) == P &&
                prior_data_opt->is_contiguous(),
                "w2b_bf16p_gate_bwd_accum_q2_dp16: invalid prior_data shape/contiguity/device");
    prior_data_al = ensure_aligned(*prior_data_opt, 16);
    if (prior_is_sfp16) {
      TORCH_CHECK(has_prior_sc && prior_scale_opt->is_cuda() && prior_scale_opt->device() == dev_obj &&
                  prior_scale_opt->dtype() == torch::kUInt8 && prior_scale_opt->dim() == 2 &&
                  prior_scale_opt->size(0) == M && prior_scale_opt->size(1) == P / 32 &&
                  prior_scale_opt->is_contiguous(),
                  "w2b_bf16p_gate_bwd_accum_q2_dp16: SFP16 prior requires contiguous uint8 [M, P/32] prior_scale on same device");
    } else {
      TORCH_CHECK(prior_data_opt->dtype() == torch::kFloat32,
                  "w2b_bf16p_gate_bwd_accum_q2_dp16: prior_data must be float16 or float32");
      TORCH_CHECK(!has_prior_sc,
                  "w2b_bf16p_gate_bwd_accum_q2_dp16: FP32 prior must not provide prior_scale");
    }
  } else {
    TORCH_CHECK(!has_prior_sc, "w2b_bf16p_gate_bwd_accum_q2_dp16: prior_scale provided without prior_data");
  }

  c10::cuda::CUDAGuard guard(dy.device());
  auto opts_f32 = dy.options();
  auto dp_f16 = torch::empty({M, P}, opts_f32.dtype(torch::kFloat16));
  auto dp_scale = torch::empty({M, P / 32}, opts_f32.dtype(torch::kUInt8));
  auto dp_bf16 = torch::empty({M, P}, opts_f32.dtype(torch::kBFloat16));
  auto db1 = torch::zeros({P}, opts_f32);
  if (M == 0) return {dp_f16, dp_scale, dp_bf16, db1};

  const int BM = 64, BN = 64, BK = 32;
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);

  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  const float* b1_ptr = b1.data_ptr<float>();
  void* dp_ptr = dp_f16.data_ptr();
  uint8_t* dps_ptr = dp_scale.data_ptr<uint8_t>();
  uint16_t* dpb_ptr = reinterpret_cast<uint16_t*>(dp_bf16.data_ptr());
  float* db1_ptr = db1.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  if (prior_is_sfp16) {
    CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_bwd_accum_v2_q2_dp16_64x64", std::max(smem_bytes, 49152));
    const void* p_ptr = prior_data_al.data_ptr();
    const uint8_t* ps_ptr = prior_scale_opt->data_ptr<uint8_t>();
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &p_ptr, &ps_ptr, &dp_ptr, &dps_ptr, &dpb_ptr, &db1_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  } else {
    CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_bwd_accum_v2_dp16_64x64", std::max(smem_bytes, 49152));
    const float* p_ptr = has_prior ? prior_data_al.data_ptr<float>() : nullptr;
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &p_ptr, &dp_ptr, &dps_ptr, &dpb_ptr, &db1_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  }
  return {dp_f16, dp_scale, dp_bf16, db1};
}


// =============================================================================
// Fused MXFP8-Emitting Edge-FFN Recompute Ops (+ SFP16 Synergy!)
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> tf32_w1_swiglu_fwd_nop_mxfp8_op(
    const torch::Tensor& x_hat_in, const torch::Tensor& w1_in, const torch::Tensor& b1_in) {
  TORCH_CHECK(x_hat_in.is_cuda() && x_hat_in.dtype() == torch::kFloat32 && x_hat_in.dim() == 2 && x_hat_in.is_contiguous());
  const auto dev_obj = x_hat_in.device();
  TORCH_CHECK(w1_in.is_cuda() && w1_in.device() == dev_obj && w1_in.dtype() == torch::kFloat32 && w1_in.dim() == 2 && w1_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = x_hat_in.size(0);
  const int64_t K = x_hat_in.size(1);
  const int64_t P = w1_in.size(0);
  const int64_t H = P / 2;
  TORCH_CHECK(P % 2 == 0 && w1_in.size(1) == K && b1_in.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  auto x_hat = ensure_aligned(x_hat_in, 16);
  auto w1 = ensure_aligned(w1_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(x_hat.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = x_hat.options();
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto h_f32 = torch::empty({M, H}, opts_f32);
  auto h_fp8 = torch::empty({Mp / 64, H, 64}, opts_u8);
  auto h_sf  = torch::empty({Mp / 32, H}, opts_u8);
  if (M == 0) return {h_f32, h_fp8, h_sf};

  const int BM = 128, BN_HALF = 64, BK = 16, STAGES = 3, THREADS = 256;
  const int stage_bytes = (BM * BK + 2 * BN_HALF * BK) * 4;
  const int smem_bytes = STAGES * stage_bytes + 64;
  CUfunction fn = get_kernel(x_hat.device().index(), "sm120_rec_tf32_w1_swiglu_fwd_nop_128x64_bk16_s3_mxfp8", std::max(smem_bytes, 49152));
  CUtensorMap tmap_a = make_tmap_2d(x_hat.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_b = make_tmap_2d(w1.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, P, K, BN_HALF, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const float* b1_ptr = b1.data_ptr<float>();
  float* h_ptr = h_f32.data_ptr<float>();
  uint8_t* hfp8_ptr = h_fp8.data_ptr<uint8_t>();
  uint8_t* hsf_ptr = h_sf.data_ptr<uint8_t>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_a, &tmap_b, &b1_ptr, &h_ptr, &hfp8_ptr, &hsf_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {h_f32, h_fp8, h_sf};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bf16_w1_dual_dh_gate_b2_mxfp8_op(
    const torch::Tensor& u_xhat_bf16_in, const torch::Tensor& x_hat_bf16_in,
    const torch::Tensor& w1_bf16_t_in, const torch::Tensor& dy_bf16_in,
    const torch::Tensor& w2_bf16_in, const torch::Tensor& b1_in) {
  TORCH_CHECK(u_xhat_bf16_in.is_cuda() && u_xhat_bf16_in.dtype() == torch::kBFloat16 && u_xhat_bf16_in.dim() == 2 && u_xhat_bf16_in.is_contiguous());
  const auto dev_obj = u_xhat_bf16_in.device();
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(dy_bf16_in.is_cuda() && dy_bf16_in.device() == dev_obj && dy_bf16_in.dtype() == torch::kBFloat16 && dy_bf16_in.dim() == 2 && dy_bf16_in.is_contiguous());
  TORCH_CHECK(w2_bf16_in.is_cuda() && w2_bf16_in.device() == dev_obj && w2_bf16_in.dtype() == torch::kBFloat16 && w2_bf16_in.dim() == 2 && w2_bf16_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = u_xhat_bf16_in.size(0), K = u_xhat_bf16_in.size(1), P = w1_bf16_t_in.size(1), H = P / 2;
  TORCH_CHECK(x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && dy_bf16_in.size(0) == M && dy_bf16_in.size(1) == K);
  TORCH_CHECK(P % 2 == 0 && w1_bf16_t_in.size(0) == K && w2_bf16_in.size(0) == K && w2_bf16_in.size(1) == H && b1_in.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  auto u_xhat_bf16 = ensure_aligned(u_xhat_bf16_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto dy_bf16 = ensure_aligned(dy_bf16_in, 16);
  auto w2_bf16 = ensure_aligned(w2_bf16_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = b1.options();
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_fp8 = torch::empty({Mp / 64, H, 64}, opts_u8);
  auto u_h_sf  = torch::empty({Mp / 32, H}, opts_u8);
  auto d_p_b1_f32 = torch::empty({M, P}, opts_f32);
  if (M == 0) return {u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f32};

  const int BM = 64, BN_HALF = 64, BK = 32;
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int smem_bytes = BM * BN_HALF * 4 + 2 * (2 * BM * BK + 2 * BK * BN_HALF) * 2 + 64;
  CUfunction fn = get_kernel(u_xhat_bf16.device().index(), "sm120_rec_bf16_w1_dual_dh_gate_b2_64x64_bk32_s2_mxfp8", std::max(smem_bytes, 49152));
  CUtensorMap tmap_u = make_tmap_2d(u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_dy = make_tmap_2d(dy_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, H, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
  const float* b1_ptr = b1.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint8_t* uhfp8_ptr = u_h_fp8.data_ptr<uint8_t>();
  uint8_t* uhsf_ptr = u_h_sf.data_ptr<uint8_t>();
  float* dp_ptr = d_p_b1_f32.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &tmap_dy, &tmap_w2, &b1_ptr, &uh_ptr, &uhfp8_ptr, &uhsf_ptr, &dp_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f32};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bf16_w1_dual_dh_gate_b2_q2_mxfp8_op(
    const torch::Tensor& u_xhat_bf16_in, const torch::Tensor& x_hat_bf16_in,
    const torch::Tensor& w1_bf16_t_in, const torch::Tensor& dy_bf16_in,
    const torch::Tensor& w2_bf16_in, const torch::Tensor& b1_in) {
  TORCH_CHECK(u_xhat_bf16_in.is_cuda() && u_xhat_bf16_in.dtype() == torch::kBFloat16 && u_xhat_bf16_in.dim() == 2 && u_xhat_bf16_in.is_contiguous());
  const auto dev_obj = u_xhat_bf16_in.device();
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(dy_bf16_in.is_cuda() && dy_bf16_in.device() == dev_obj && dy_bf16_in.dtype() == torch::kBFloat16 && dy_bf16_in.dim() == 2 && dy_bf16_in.is_contiguous());
  TORCH_CHECK(w2_bf16_in.is_cuda() && w2_bf16_in.device() == dev_obj && w2_bf16_in.dtype() == torch::kBFloat16 && w2_bf16_in.dim() == 2 && w2_bf16_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = u_xhat_bf16_in.size(0), K = u_xhat_bf16_in.size(1), P = w1_bf16_t_in.size(1), H = P / 2;
  TORCH_CHECK(x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && dy_bf16_in.size(0) == M && dy_bf16_in.size(1) == K);
  TORCH_CHECK(P % 2 == 0 && w1_bf16_t_in.size(0) == K && w2_bf16_in.size(0) == K && w2_bf16_in.size(1) == H && b1_in.size(0) == P && (K % 32 == 0) && (H % 64 == 0));

  auto u_xhat_bf16 = ensure_aligned(u_xhat_bf16_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto dy_bf16 = ensure_aligned(dy_bf16_in, 16);
  auto w2_bf16 = ensure_aligned(w2_bf16_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = b1.options();
  auto opts_f16 = opts_f32.dtype(torch::kFloat16);
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto u_h_f32 = torch::empty({M, H}, opts_f32);
  auto u_h_fp8 = torch::empty({Mp / 64, H, 64}, opts_u8);
  auto u_h_sf  = torch::empty({Mp / 32, H}, opts_u8);
  auto d_p_b1_f16 = torch::empty({M, P}, opts_f16);
  auto d_p_b1_scale = torch::empty({M, P / 32}, opts_u8);
  if (M == 0) return {u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f16, d_p_b1_scale};

  const int BM = 64, BN_HALF = 64, BK = 32;
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  const int smem_bytes = BM * BN_HALF * 4 + 2 * (2 * BM * BK + 2 * BK * BN_HALF) * 2 + 64;
  CUfunction fn = get_kernel(u_xhat_bf16.device().index(), "sm120_rec_bf16_w1_dual_dh_gate_b2_q2_64x64_bk32_s2_mxfp8", std::max(smem_bytes, 49152));
  CUtensorMap tmap_u = make_tmap_2d(u_xhat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_x = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_dy = make_tmap_2d(dy_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, H, BK, BN_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
  const float* b1_ptr = b1.data_ptr<float>();
  float* uh_ptr = u_h_f32.data_ptr<float>();
  uint8_t* uhfp8_ptr = u_h_fp8.data_ptr<uint8_t>();
  uint8_t* uhsf_ptr = u_h_sf.data_ptr<uint8_t>();
  void* dp_ptr = d_p_b1_f16.data_ptr();
  uint8_t* dps_ptr = d_p_b1_scale.data_ptr<uint8_t>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_u, &tmap_x, &tmap_w1, &tmap_dy, &tmap_w2, &b1_ptr, &uh_ptr, &uhfp8_ptr, &uhsf_ptr, &dp_ptr, &dps_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f16, d_p_b1_scale};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_b1_mxfp8_op(
    const torch::Tensor& dy_in, const torch::Tensor& w2_in,
    const torch::Tensor& x_hat_bf16_in, const torch::Tensor& w1_bf16_t_in,
    const torch::Tensor& b1_in) {
  TORCH_CHECK(dy_in.is_cuda() && dy_in.dtype() == torch::kFloat32 && dy_in.dim() == 2 && dy_in.is_contiguous());
  const auto dev_obj = dy_in.device();
  TORCH_CHECK(w2_in.is_cuda() && w2_in.device() == dev_obj && w2_in.dtype() == torch::kFloat32 && w2_in.dim() == 2 && w2_in.is_contiguous());
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = dy_in.size(0), K = dy_in.size(1), H = w2_in.size(1), P = 2 * H;
  TORCH_CHECK(w2_in.size(0) == K && x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && w1_bf16_t_in.size(0) == K && w1_bf16_t_in.size(1) == P && b1_in.size(0) == P);
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0));

  auto dy = ensure_aligned(dy_in, 16);
  auto w2 = ensure_aligned(w2_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(dy.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = dy.options();
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_fp8 = torch::empty({Mp / 64, P, 64}, opts_u8);
  auto dp_sf  = torch::empty({Mp / 32, P}, opts_u8);
  if (M == 0) return {dp_f32, dp_fp8, dp_sf};

  const int BM = 64, BN = 64, BK = 32;
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_b1_nodh_v2_64x64_mxfp8", std::max(smem_bytes, 49152));
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x  = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const float* b1_ptr = b1.data_ptr<float>();
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint8_t* dpfp8_ptr = dp_fp8.data_ptr<uint8_t>();
  uint8_t* dpsf_ptr = dp_sf.data_ptr<uint8_t>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &dp_ptr, &dpfp8_ptr, &dpsf_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_fp8, dp_sf};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_b1_dp16_mxfp8_op(
    const torch::Tensor& dy_in, const torch::Tensor& w2_in,
    const torch::Tensor& x_hat_bf16_in, const torch::Tensor& w1_bf16_t_in,
    const torch::Tensor& b1_in) {
  TORCH_CHECK(dy_in.is_cuda() && dy_in.dtype() == torch::kFloat32 && dy_in.dim() == 2 && dy_in.is_contiguous());
  const auto dev_obj = dy_in.device();
  TORCH_CHECK(w2_in.is_cuda() && w2_in.device() == dev_obj && w2_in.dtype() == torch::kFloat32 && w2_in.dim() == 2 && w2_in.is_contiguous());
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = dy_in.size(0), K = dy_in.size(1), H = w2_in.size(1), P = 2 * H;
  TORCH_CHECK(w2_in.size(0) == K && x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && w1_bf16_t_in.size(0) == K && w1_bf16_t_in.size(1) == P && b1_in.size(0) == P);
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0));

  auto dy = ensure_aligned(dy_in, 16);
  auto w2 = ensure_aligned(w2_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(dy.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = dy.options();
  auto opts_f16 = opts_f32.dtype(torch::kFloat16);
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto dp_f16 = torch::empty({M, P}, opts_f16);
  auto dp_scale = torch::empty({M, P / 32}, opts_u8);
  auto dp_fp8 = torch::empty({Mp / 64, P, 64}, opts_u8);
  auto dp_sf  = torch::empty({Mp / 32, P}, opts_u8);
  if (M == 0) return {dp_f16, dp_scale, dp_fp8, dp_sf};

  const int BM = 64, BN = 64, BK = 32;
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_b1_nodh_v2_dp16_64x64_mxfp8", std::max(smem_bytes, 49152));
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x  = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const float* b1_ptr = b1.data_ptr<float>();
  void* dp_ptr = dp_f16.data_ptr();
  uint8_t* dps_ptr = dp_scale.data_ptr<uint8_t>();
  uint8_t* dpfp8_ptr = dp_fp8.data_ptr<uint8_t>();
  uint8_t* dpsf_ptr = dp_sf.data_ptr<uint8_t>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &dp_ptr, &dps_ptr, &dpfp8_ptr, &dpsf_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f16, dp_scale, dp_fp8, dp_sf};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_bwd_accum_mxfp8_op(
    const torch::Tensor& dy_in, const torch::Tensor& w2_in,
    const torch::Tensor& x_hat_bf16_in, const torch::Tensor& w1_bf16_t_in,
    const torch::Tensor& b1_in, const c10::optional<torch::Tensor>& prior_opt) {
  TORCH_CHECK(dy_in.is_cuda() && dy_in.dtype() == torch::kFloat32 && dy_in.dim() == 2 && dy_in.is_contiguous());
  const auto dev_obj = dy_in.device();
  TORCH_CHECK(w2_in.is_cuda() && w2_in.device() == dev_obj && w2_in.dtype() == torch::kFloat32 && w2_in.dim() == 2 && w2_in.is_contiguous());
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = dy_in.size(0), K = dy_in.size(1), H = w2_in.size(1), P = 2 * H;
  TORCH_CHECK(w2_in.size(0) == K && x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && w1_bf16_t_in.size(0) == K && w1_bf16_t_in.size(1) == P && b1_in.size(0) == P);
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0));

  bool has_prior = prior_opt.has_value() && prior_opt->defined();
  torch::Tensor prior_al;
  if (has_prior) {
    TORCH_CHECK(prior_opt->is_cuda() && prior_opt->device() == dev_obj && prior_opt->dtype() == torch::kFloat32 && prior_opt->dim() == 2 && prior_opt->is_contiguous());
    TORCH_CHECK(prior_opt->size(0) == M && prior_opt->size(1) == P);
    prior_al = ensure_aligned(*prior_opt, 16);
  }
  auto dy = ensure_aligned(dy_in, 16);
  auto w2 = ensure_aligned(w2_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(dy.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = dy.options();
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto dp_f32 = torch::empty({M, P}, opts_f32);
  auto dp_fp8 = torch::empty({Mp / 64, P, 64}, opts_u8);
  auto dp_sf  = torch::empty({Mp / 32, P}, opts_u8);
  auto db1 = torch::zeros({P}, opts_f32);
  if (M == 0) return {dp_f32, dp_fp8, dp_sf, db1};

  const int BM = 64, BN = 64, BK = 32;
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(dy.device().index(), "sm120_rec_w2b_bf16p_gate_bwd_accum_v2_64x64_mxfp8", std::max(smem_bytes, 49152));
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x  = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const float* b1_ptr = b1.data_ptr<float>();
  const float* prior_ptr = has_prior ? prior_al.data_ptr<float>() : nullptr;
  float* dp_ptr = dp_f32.data_ptr<float>();
  uint8_t* dpfp8_ptr = dp_fp8.data_ptr<uint8_t>();
  uint8_t* dpsf_ptr = dp_sf.data_ptr<uint8_t>();
  float* db1_ptr = db1.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &prior_ptr, &dp_ptr, &dpfp8_ptr, &dpsf_ptr, &db1_ptr, &Mi, &Hi, &Ki};
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_fp8, dp_sf, db1};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> w2b_bf16p_gate_bwd_accum_q2_dp16_mxfp8_op(
    const torch::Tensor& dy_in, const torch::Tensor& w2_in,
    const torch::Tensor& x_hat_bf16_in, const torch::Tensor& w1_bf16_t_in,
    const torch::Tensor& b1_in,
    const c10::optional<torch::Tensor>& prior_data_opt,
    const c10::optional<torch::Tensor>& prior_scale_opt) {
  TORCH_CHECK(dy_in.is_cuda() && dy_in.dtype() == torch::kFloat32 && dy_in.dim() == 2 && dy_in.is_contiguous());
  const auto dev_obj = dy_in.device();
  TORCH_CHECK(w2_in.is_cuda() && w2_in.device() == dev_obj && w2_in.dtype() == torch::kFloat32 && w2_in.dim() == 2 && w2_in.is_contiguous());
  TORCH_CHECK(x_hat_bf16_in.is_cuda() && x_hat_bf16_in.device() == dev_obj && x_hat_bf16_in.dtype() == torch::kBFloat16 && x_hat_bf16_in.dim() == 2 && x_hat_bf16_in.is_contiguous());
  TORCH_CHECK(w1_bf16_t_in.is_cuda() && w1_bf16_t_in.device() == dev_obj && w1_bf16_t_in.dtype() == torch::kBFloat16 && w1_bf16_t_in.dim() == 2 && w1_bf16_t_in.is_contiguous());
  TORCH_CHECK(b1_in.is_cuda() && b1_in.device() == dev_obj && b1_in.dtype() == torch::kFloat32 && b1_in.dim() == 1 && b1_in.is_contiguous());
  const int64_t M = dy_in.size(0), K = dy_in.size(1), H = w2_in.size(1), P = 2 * H;
  TORCH_CHECK(w2_in.size(0) == K && x_hat_bf16_in.size(0) == M && x_hat_bf16_in.size(1) == K && w1_bf16_t_in.size(0) == K && w1_bf16_t_in.size(1) == P && b1_in.size(0) == P);
  TORCH_CHECK((K % 32 == 0) && (H % 64 == 0));

  const bool has_prior = prior_data_opt.has_value() && prior_data_opt->defined();
  const bool has_prior_scale = prior_scale_opt.has_value() && prior_scale_opt->defined();
  TORCH_CHECK(!has_prior_scale || has_prior, "prior_scale passed without prior_data");
  bool prior_is_sfp16 = false;
  torch::Tensor prior_data_al;
  if (has_prior) {
    TORCH_CHECK(prior_data_opt->is_cuda() && prior_data_opt->device() == dev_obj && prior_data_opt->dim() == 2 && prior_data_opt->is_contiguous());
    TORCH_CHECK(prior_data_opt->size(0) == M && prior_data_opt->size(1) == P);
    if (prior_data_opt->dtype() == torch::kFloat16) {
      TORCH_CHECK(has_prior_scale, "SFP16 prior_data requires prior_scale");
      TORCH_CHECK(prior_scale_opt->is_cuda() && prior_scale_opt->device() == dev_obj && prior_scale_opt->dtype() == torch::kUInt8 && prior_scale_opt->dim() == 2 && prior_scale_opt->is_contiguous());
      TORCH_CHECK(prior_scale_opt->size(0) == M && prior_scale_opt->size(1) == P / 32);
      prior_is_sfp16 = true;
      prior_data_al = ensure_aligned(*prior_data_opt, 8);
    } else {
      TORCH_CHECK(prior_data_opt->dtype() == torch::kFloat32 && !has_prior_scale, "FP32 prior_data must not pass prior_scale");
      prior_data_al = ensure_aligned(*prior_data_opt, 16);
    }
  }
  auto dy = ensure_aligned(dy_in, 16);
  auto w2 = ensure_aligned(w2_in, 16);
  auto x_hat_bf16 = ensure_aligned(x_hat_bf16_in, 16);
  auto w1_bf16_t = ensure_aligned(w1_bf16_t_in, 16);
  auto b1 = ensure_aligned(b1_in, 8);
  c10::cuda::CUDAGuard guard(dy.device());
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f32 = dy.options();
  auto opts_f16 = opts_f32.dtype(torch::kFloat16);
  auto opts_u8 = opts_f32.dtype(torch::kByte);
  auto dp_f16 = torch::empty({M, P}, opts_f16);
  auto dp_scale = torch::empty({M, P / 32}, opts_u8);
  auto dp_fp8 = torch::empty({Mp / 64, P, 64}, opts_u8);
  auto dp_sf  = torch::empty({Mp / 32, P}, opts_u8);
  auto db1 = torch::zeros({P}, opts_f32);
  if (M == 0) return {dp_f16, dp_scale, dp_fp8, dp_sf, db1};

  const int BM = 64, BN = 64, BK = 32;
  const int grid_x = static_cast<int>(((M + BM - 1) / BM) * (H / BN));
  const int smem_bytes = BM * BN * 4 + 2 * (BM * BK + 2 * BK * 32) * 4 + 64;
  CUfunction fn = get_kernel(
      dy.device().index(),
      prior_is_sfp16 ? "sm120_rec_w2b_bf16p_gate_bwd_accum_v2_q2_dp16_64x64_mxfp8"
                     : "sm120_rec_w2b_bf16p_gate_bwd_accum_v2_dp16_64x64_mxfp8",
      std::max(smem_bytes, 49152));
  CUtensorMap tmap_dy = make_tmap_2d(dy.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_w2 = make_tmap_2d(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, K, H, BK, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_x  = make_tmap_2d(x_hat_bf16.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_w1 = make_tmap_2d(w1_bf16_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, P, BK, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const float* b1_ptr = b1.data_ptr<float>();
  void* dp_ptr = dp_f16.data_ptr();
  uint8_t* dps_ptr = dp_scale.data_ptr<uint8_t>();
  uint8_t* dpfp8_ptr = dp_fp8.data_ptr<uint8_t>();
  uint8_t* dpsf_ptr = dp_sf.data_ptr<uint8_t>();
  float* db1_ptr = db1.data_ptr<float>();
  int Mi = static_cast<int>(M), Hi = static_cast<int>(H), Ki = static_cast<int>(K);
  CUstream stream = at::cuda::getCurrentCUDAStream().stream();

  if (prior_is_sfp16) {
    const void* p_ptr = prior_data_al.data_ptr();
    const uint8_t* ps_ptr = prior_scale_opt->data_ptr<uint8_t>();
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &p_ptr, &ps_ptr, &dp_ptr, &dps_ptr, &dpfp8_ptr, &dpsf_ptr, &db1_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  } else {
    const float* p_ptr = has_prior ? prior_data_al.data_ptr<float>() : nullptr;
    void* args[] = {&tmap_dy, &tmap_w2, &tmap_x, &tmap_w1, &b1_ptr, &p_ptr, &dp_ptr, &dps_ptr, &dpfp8_ptr, &dpsf_ptr, &db1_ptr, &Mi, &Hi, &Ki};
    CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 128, 1, 1, smem_bytes, stream, args, nullptr));
  }
  return {dp_f16, dp_scale, dp_fp8, dp_sf, db1};
}

}  // namespace

TORCH_LIBRARY(c_sm120_gemm_recompute, m) {
  m.def("tf32_w1_swiglu_fwd_nop(Tensor x_hat, Tensor w1, Tensor b1, int variant=-1) -> (Tensor, Tensor)");
  m.def("bf16_w1_dual_gate_b2(Tensor u_xhat_bf16, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1, Tensor dh_f32, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("bf16_w1_dual_dh_gate_b2(Tensor u_xhat_bf16, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor dy_bf16, Tensor w2_bf16, Tensor b1) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_bf16_w1_dual_gate_b2(Tensor u_xhat_bf16, Tensor x_f32, Tensor w1_f32, Tensor rstd, Tensor gamma, Tensor b1, Tensor dh_f32) -> (Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_b1(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1, bool save_dh=True) -> (Tensor?, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_bwd_accum(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1, Tensor? prior) -> (Tensor, Tensor, Tensor)");
  m.def("w2b_tf32p_gate_b1(Tensor dy, Tensor w2, Tensor x_f32, Tensor w1_f32, Tensor rstd, Tensor gamma, Tensor b1, bool save_dh=True) -> (Tensor?, Tensor, Tensor)");
  m.def("w2b_tf32p_gate_bwd_accum(Tensor dy, Tensor w2, Tensor x_f32, Tensor w1_f32, Tensor rstd, Tensor gamma, Tensor b1, Tensor? prior) -> (Tensor, Tensor, Tensor)");
  m.def("w2b_tf32p_bk16_gate_b1(Tensor dy, Tensor w2, Tensor x_f32, Tensor w1_f32, Tensor rstd, Tensor gamma, Tensor b1) -> (Tensor?, Tensor, Tensor)");
  m.def("w2b_tf32p_bk16_gate_bwd_accum(Tensor dy, Tensor w2, Tensor x_f32, Tensor w1_f32, Tensor rstd, Tensor gamma, Tensor b1, Tensor? prior) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_bf16_w1_dual_gate_b2_bk16(Tensor u_xhat_bf16, Tensor x_f32, Tensor w1_f32, Tensor rstd, Tensor gamma, Tensor b1, Tensor dh_f32) -> (Tensor, Tensor, Tensor)");
  m.def("rev_fwd_silu_nop(Tensor x_norm, Tensor w1, Tensor b1) -> (Tensor, Tensor)");
  m.def("rev_b1_bf16p_nodh(Tensor dy, Tensor w2, Tensor x_norm_bf16, Tensor w1_bf16_t, Tensor b1) -> (Tensor, Tensor, Tensor)");
  m.def("rev_b2_b1_bf16_dual_dh(Tensor u_x_bf16, Tensor x_norm_bf16, Tensor w1_bf16_t, Tensor dy_bf16, Tensor w2_bf16, Tensor b1) -> (Tensor, Tensor, Tensor)");
  m.def("rev_b2_fwd_bf16p(Tensor dy, Tensor w2, Tensor x_norm_bf16, Tensor w1_bf16_t, Tensor b1, Tensor? prior, bool compute_db=True) -> (Tensor, Tensor, Tensor?)");
  m.def("rev_b1_nodh(Tensor dy, Tensor w2, Tensor p_f32) -> (Tensor, Tensor, Tensor)");
  m.def("rev_b2_b1_dh_bf16(Tensor u_x_bf16, Tensor w1_bf16_t, Tensor dy_bf16, Tensor w2_bf16, Tensor p_f32) -> (Tensor, Tensor, Tensor)");
  m.def("bf16_w1_dual_dh_gate_b2_q2(Tensor u_xhat_bf16, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor dy_bf16, Tensor w2_bf16, Tensor b1) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_b1_dp16(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1) -> (Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_bwd_accum_q2_dp16(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1, Tensor? prior_data, Tensor? prior_scale) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("tf32_w1_swiglu_fwd_nop_mxfp8(Tensor x_hat, Tensor w1, Tensor b1) -> (Tensor, Tensor, Tensor)");
  m.def("bf16_w1_dual_dh_gate_b2_mxfp8(Tensor u_xhat_bf16, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor dy_bf16, Tensor w2_bf16, Tensor b1) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("bf16_w1_dual_dh_gate_b2_q2_mxfp8(Tensor u_xhat_bf16, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor dy_bf16, Tensor w2_bf16, Tensor b1) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_b1_mxfp8(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1) -> (Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_b1_dp16_mxfp8(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_bwd_accum_mxfp8(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1, Tensor? prior) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("w2b_bf16p_gate_bwd_accum_q2_dp16_mxfp8(Tensor dy, Tensor w2, Tensor x_hat_bf16, Tensor w1_bf16_t, Tensor b1, Tensor? prior_data, Tensor? prior_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(c_sm120_gemm_recompute, CUDA, m) {
  m.impl("tf32_w1_swiglu_fwd_nop", tf32_w1_swiglu_fwd_nop_op);
  m.impl("bf16_w1_dual_gate_b2", bf16_w1_dual_gate_b2_op);
  m.impl("bf16_w1_dual_dh_gate_b2", bf16_w1_dual_dh_gate_b2_op);
  m.impl("tf32_bf16_w1_dual_gate_b2", tf32_bf16_w1_dual_gate_b2_op);
  m.impl("w2b_bf16p_gate_b1", w2b_bf16p_gate_b1_op);
  m.impl("w2b_bf16p_gate_bwd_accum", w2b_bf16p_gate_bwd_accum_op);
  m.impl("w2b_tf32p_gate_b1", w2b_tf32p_gate_b1_op);
  m.impl("w2b_tf32p_gate_bwd_accum", w2b_tf32p_gate_bwd_accum_op);
  m.impl("w2b_tf32p_bk16_gate_b1", w2b_tf32p_bk16_gate_b1_op);
  m.impl("w2b_tf32p_bk16_gate_bwd_accum", w2b_tf32p_bk16_gate_bwd_accum_op);
  m.impl("tf32_bf16_w1_dual_gate_b2_bk16", tf32_bf16_w1_dual_gate_b2_bk16_op);
  m.impl("rev_fwd_silu_nop", rev_fwd_silu_nop_op);
  m.impl("rev_b1_bf16p_nodh", rev_b1_bf16p_nodh_op);
  m.impl("rev_b2_b1_bf16_dual_dh", rev_b2_b1_bf16_dual_dh_op);
  m.impl("rev_b2_fwd_bf16p", rev_b2_fwd_bf16p_op);
  m.impl("rev_b1_nodh", rev_b1_nodh_op);
  m.impl("rev_b2_b1_dh_bf16", rev_b2_b1_dh_bf16_op);
  m.impl("bf16_w1_dual_dh_gate_b2_q2", bf16_w1_dual_dh_gate_b2_q2_op);
  m.impl("w2b_bf16p_gate_b1_dp16", w2b_bf16p_gate_b1_dp16_op);
  m.impl("w2b_bf16p_gate_bwd_accum_q2_dp16", w2b_bf16p_gate_bwd_accum_q2_dp16_op);
  m.impl("tf32_w1_swiglu_fwd_nop_mxfp8", tf32_w1_swiglu_fwd_nop_mxfp8_op);
  m.impl("bf16_w1_dual_dh_gate_b2_mxfp8", bf16_w1_dual_dh_gate_b2_mxfp8_op);
  m.impl("bf16_w1_dual_dh_gate_b2_q2_mxfp8", bf16_w1_dual_dh_gate_b2_q2_mxfp8_op);
  m.impl("w2b_bf16p_gate_b1_mxfp8", w2b_bf16p_gate_b1_mxfp8_op);
  m.impl("w2b_bf16p_gate_b1_dp16_mxfp8", w2b_bf16p_gate_b1_dp16_mxfp8_op);
  m.impl("w2b_bf16p_gate_bwd_accum_mxfp8", w2b_bf16p_gate_bwd_accum_mxfp8_op);
  m.impl("w2b_bf16p_gate_bwd_accum_q2_dp16_mxfp8", w2b_bf16p_gate_bwd_accum_q2_dp16_mxfp8_op);
}
