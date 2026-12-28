#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kNumSMs = 110;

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

struct DeviceKernels {
  std::atomic<bool> loaded{false};
  int sm_count = kNumSMs;
  CUmodule mod = nullptr;
  CUfunction smallm_nt_sk1 = nullptr;
  CUfunction smallm_nn_sk1 = nullptr;
  CUfunction smallm_nt_splitk = nullptr;
  CUfunction smallm_nn_splitk = nullptr;
  CUfunction splitk_reduce = nullptr;
  CUfunction attn_out_nt_fused_split = nullptr;
  CUfunction attn_out_nn_fused_join = nullptr;
  CUfunction attn_qkv_tf32_nt = nullptr;
  CUfunction attn_qkv_bf16_nn = nullptr;
  CUfunction qkv_bwd_nn_fused = nullptr;
  CUfunction reduce_colsum = nullptr;
  CUfunction attn_out_nt_fused_split_mxfp8 = nullptr;
  CUfunction attn_out_nn_fused_join_mxfp8 = nullptr;
  CUfunction qkv_bwd_nn_fused_mxfp8 = nullptr;
  CUfunction attn_out_nt_fused_split_gen = nullptr;
  CUfunction attn_out_nn_fused_join_gen = nullptr;
  CUfunction qkv_bwd_nn_fused_gen = nullptr;
  CUfunction attn_out_nt_fused_split_mxfp8_gen = nullptr;
  CUfunction attn_out_nn_fused_join_mxfp8_gen = nullptr;
  CUfunction qkv_bwd_nn_fused_mxfp8_gen = nullptr;
};

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;

void set_max_smem(CUfunction fn, int smem_bytes) {
  CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes));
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

const DeviceKernels& get_kernels(int dev) {
  ensure_cuda_ctx(dev);
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels[dev].loaded.load(std::memory_order_acquire)) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels[dev].loaded.load(std::memory_order_relaxed)) return g_kernels[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels& dk = g_kernels[dev];
  int sms = 0;
  if (cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS && sms > 0) {
    dk.sm_count = sms;
  }
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  CU_CHECK(cuModuleGetFunction(&dk.smallm_nt_sk1, dk.mod, "sm120_smallm_tf32_nt_sk1_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.smallm_nn_sk1, dk.mod, "sm120_smallm_tf32_nn_sk1_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.smallm_nt_splitk, dk.mod, "sm120_smallm_tf32_nt_splitk_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.smallm_nn_splitk, dk.mod, "sm120_smallm_tf32_nn_splitk_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.splitk_reduce, dk.mod, "sm120_splitk_reduce_f32_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nt_fused_split, dk.mod, "sm120_attn_out_nt_fused_split_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nn_fused_join, dk.mod, "sm120_attn_out_nn_fused_join_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_qkv_tf32_nt, dk.mod, "sm120_attn_qkv_tf32_nt_persistent_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_qkv_bf16_nn, dk.mod, "sm120_attn_qkv_bf16_nn_f32_persistent_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.qkv_bwd_nn_fused, dk.mod, "sm120_qkv_bwd_nn_fused_persistent_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_colsum, dk.mod, "sm120_reduce_colsum_f32_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nt_fused_split_mxfp8, dk.mod, "sm120_attn_out_nt_fused_split_mxfp8_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nn_fused_join_mxfp8, dk.mod, "sm120_attn_out_nn_fused_join_mxfp8_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.qkv_bwd_nn_fused_mxfp8, dk.mod, "sm120_qkv_bwd_nn_fused_mxfp8_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nt_fused_split_gen, dk.mod, "sm120_attn_out_nt_fused_split_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nn_fused_join_gen, dk.mod, "sm120_attn_out_nn_fused_join_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.qkv_bwd_nn_fused_gen, dk.mod, "sm120_qkv_bwd_nn_fused_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nt_fused_split_mxfp8_gen, dk.mod, "sm120_attn_out_nt_fused_split_mxfp8_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.attn_out_nn_fused_join_mxfp8_gen, dk.mod, "sm120_attn_out_nn_fused_join_mxfp8_gen_kernel"));
  CU_CHECK(cuModuleGetFunction(&dk.qkv_bwd_nn_fused_mxfp8_gen, dk.mod, "sm120_qkv_bwd_nn_fused_mxfp8_gen_kernel"));

  // Configure dynamic SMEM limits (>48KB) once at load time
  set_max_smem(dk.smallm_nt_sk1, 2 * (64 * 32 + 128 * 32) * 4 + 256);
  set_max_smem(dk.smallm_nn_sk1, 2 * (64 * 32 + 128 * 32) * 4 + 256);
  set_max_smem(dk.smallm_nt_splitk, 3 * (128 * 32 + 64 * 32) * 4 + 256);
  set_max_smem(dk.smallm_nn_splitk, 3 * (128 * 32 + 64 * 32) * 4 + 256);
  set_max_smem(dk.attn_out_nt_fused_split, 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 256);
  set_max_smem(dk.attn_out_nn_fused_join, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.attn_qkv_tf32_nt, 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 256);
  set_max_smem(dk.attn_qkv_bf16_nn, 3 * (128 * 64 + 64 * 128) * 2 + 256);
  set_max_smem(dk.qkv_bwd_nn_fused, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.attn_out_nt_fused_split_mxfp8, 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 256);
  set_max_smem(dk.attn_out_nn_fused_join_mxfp8, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.qkv_bwd_nn_fused_mxfp8, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.attn_out_nt_fused_split_gen, 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 256);
  set_max_smem(dk.attn_out_nn_fused_join_gen, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.qkv_bwd_nn_fused_gen, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.attn_out_nt_fused_split_mxfp8_gen, 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 256);
  set_max_smem(dk.attn_out_nn_fused_join_mxfp8_gen, 3 * (128 * 32 + 32 * 128) * 4 + 1024);
  set_max_smem(dk.qkv_bwd_nn_fused_mxfp8_gen, 3 * (128 * 32 + 32 * 128) * 4 + 1024);

  dk.loaded.store(true, std::memory_order_release);
  return dk;
}

std::mutex g_scratch_mutex;
std::map<std::pair<int, CUstream>, at::Tensor> g_scratch;

at::Tensor get_scratch_f32(int dev, CUstream /*stream*/, int64_t num_floats) {
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  return at::empty({std::max<int64_t>(num_floats, 1)}, opts);
}

CUtensorMap make_tmap_f32(void* ptr, int64_t rows, int64_t cols, uint32_t box_rows, uint32_t box_cols, CUtensorMapSwizzle swiz) {
  CUtensorMap tmap;
  cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols) * sizeof(float)};
  cuuint32_t bdim[2] = {box_cols, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, ptr, gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swiz,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

CUtensorMap make_tmap_bf16(void* ptr, int64_t rows, int64_t cols, uint32_t box_rows, uint32_t box_cols) {
  CUtensorMap tmap;
  cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols) * 2};
  cuuint32_t bdim[2] = {box_cols, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

// ============================================================================
// Op 1: smallm_tf32_gemm (Contract & Expand: [M, K] @ [K, N] + optional bias + optional residual)
// ============================================================================
at::Tensor smallm_tf32_gemm(
    const at::Tensor& A,
    const at::Tensor& B,
    bool b_nt,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& res_opt)
{
  TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA");
  TORCH_CHECK(A.scalar_type() == at::kFloat && B.scalar_type() == at::kFloat, "A and B must be float32");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be contiguous");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D");

  const int64_t M = A.size(0);
  TORCH_CHECK(M <= INT_MAX, "M overflow");
  const int64_t K = A.size(1);
  const int64_t N = b_nt ? B.size(0) : B.size(1);
  const int64_t Bk = b_nt ? B.size(1) : B.size(0);
  TORCH_CHECK(Bk == K, "K mismatch");
  TORCH_CHECK(K % 32 == 0 && N % 64 == 0, "K%32==0 and N%64==0 required");

  auto opts = A.options();
  if (M == 0) {
    return at::empty({0, N}, opts);
  }

  c10::cuda::CUDAGuard guard(A.device());
  const int dev = A.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out = at::empty({M, N}, opts);
  const float* bias_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
  const float* res_ptr  = (res_opt.has_value() && res_opt->defined()) ? res_opt->data_ptr<float>() : nullptr;
  float* out_ptr = out.data_ptr<float>();

  int M32 = static_cast<int>(M), N32 = static_cast<int>(N), K32 = static_cast<int>(K);

  // Adaptive Split-K selection for Small-M tall-K (e.g., [602, 1024] @ [1024, 256]):
  // Target grid = ceil(M/128) * (N/64) * split_k <= sm_count (110) for zero wave tail!
  int split_k = 1;
  if (K >= 512 && N <= 1024) {
    int tiles_mn = ((M32 + 127) / 128) * (N32 / 64);
    if (tiles_mn > 0 && tiles_mn < dk.sm_count) {
      int max_sk = std::min(K32 / 32, 8);
      int target_sk = std::max(1, dk.sm_count / tiles_mn);
      split_k = std::min(max_sk, target_sk);
    }
  }

  // BN=64 splitk path supports any N%64==0 (eliminates N%128 crash cliff on D=192/320 at large M!)
  if (split_k > 1 || (N % 128 != 0)) {
    at::Tensor ws_buf = get_scratch_f32(dev, stream, static_cast<int64_t>(split_k) * M * N);
    float* ws = ws_buf.data_ptr<float>();
    CUtensorMap tmap_a = make_tmap_f32(A.data_ptr(), M, K, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
    CUtensorMap tmap_b = b_nt
        ? make_tmap_f32(B.data_ptr(), N, K, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B)
        : make_tmap_f32(B.data_ptr(), K, N, 32, 32, CU_TENSOR_MAP_SWIZZLE_128B);
    CUfunction fn = b_nt ? dk.smallm_nt_splitk : dk.smallm_nn_splitk;
    unsigned int smem = 3 * (128 * 32 + 64 * 32) * 4 + 128;
    unsigned int gx = (M32 + 127) / 128;
    unsigned int gy = N32 / 64;
    void* params[] = {&tmap_a, &tmap_b, &ws, &M32, &N32, &K32, &split_k};
    CU_CHECK(cuLaunchKernel(fn, gx, gy, split_k, 288, 1, 1, smem, stream, params, nullptr));

    int64_t total_vec4 = (M * N) >> 2;
    unsigned int rgx = static_cast<unsigned int>(std::min<int64_t>((total_vec4 + 255) / 256, 256));
    void* rparams[] = {&ws, &bias_ptr, &res_ptr, &out_ptr, &M32, &N32, &split_k};
    CU_CHECK(cuLaunchKernel(dk.splitk_reduce, rgx, 1, 1, 256, 1, 1, 0, stream, rparams, nullptr));
  } else {
    TORCH_CHECK(N % 128 == 0, "N%128==0 required for sk=1");
    CUtensorMap tmap_a = make_tmap_f32(A.data_ptr(), M, K, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
    CUtensorMap tmap_b = b_nt
        ? make_tmap_f32(B.data_ptr(), N, K, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B)
        : make_tmap_f32(B.data_ptr(), K, N, 32, 32, CU_TENSOR_MAP_SWIZZLE_128B);
    CUfunction fn = b_nt ? dk.smallm_nt_sk1 : dk.smallm_nn_sk1;
    unsigned int smem = 2 * (64 * 32 + 128 * 32) * 4 + 128;
    unsigned int gx = (M32 + 63) / 64;
    unsigned int gy = N32 / 128;
    void* params[] = {&tmap_a, &tmap_b, &bias_ptr, &res_ptr, &out_ptr, &M32, &N32, &K32};
    CU_CHECK(cuLaunchKernel(fn, gx, gy, 1, 160, 1, 1, smem, stream, params, nullptr));
  }
  return out;
}

// ============================================================================
// Op 2A: attn_out_nt_fused_split (Fwd & B2-from-B1)
// ============================================================================
std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
attn_out_nt_fused_split(
    const at::Tensor& A,
    const at::Tensor& W_out,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& edge_res_opt,
    int64_t n_nodes,
    bool need_nd_bf16,
    bool need_edges_out,
    bool need_a_bf16)
{
  TORCH_CHECK(A.is_cuda() && W_out.is_cuda() && A.device() == W_out.device(), "A and W_out must be on same CUDA device");
  TORCH_CHECK(A.scalar_type() == at::kFloat && W_out.scalar_type() == at::kFloat);
  TORCH_CHECK(A.dim() == 2 && W_out.dim() == 2 && A.is_contiguous() && W_out.is_contiguous());
  const int64_t D = A.size(1);
  TORCH_CHECK(D > 0 && (D % 128) == 0 && W_out.size(0) == D && W_out.size(1) == D,
              "attn_out_nt_fused_split requires D % 128 == 0 and square W_out [D, D], got D=", D);
  TORCH_CHECK((A.size(0) == 0 || (reinterpret_cast<uintptr_t>(A.data_ptr()) & 15u) == 0) &&
              (reinterpret_cast<uintptr_t>(W_out.data_ptr()) & 15u) == 0, "16B alignment required");

  const int64_t NE = A.size(0);
  TORCH_CHECK(n_nodes >= 0 && NE >= n_nodes && NE <= INT_MAX - 64, "Invalid NE/n_nodes");
  const int64_t n_edges = NE - n_nodes;
  if (bias_opt.has_value() && bias_opt->defined()) {
    const auto& b = *bias_opt;
    TORCH_CHECK(b.is_cuda() && b.device() == A.device() && b.scalar_type() == at::kFloat &&
                b.dim() == 1 && b.is_contiguous() && b.size(0) == D &&
                (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15u) == 0,
                "attn_out_nt_fused_split: bias must be 16B-aligned contiguous CUDA fp32 [D]");
  }
  if (edge_res_opt.has_value() && edge_res_opt->defined()) {
    const auto& er = *edge_res_opt;
    TORCH_CHECK(er.is_cuda() && er.device() == A.device() && er.scalar_type() == at::kFloat &&
                er.dim() == 2 && er.is_contiguous() && er.size(0) == n_edges && er.size(1) == D &&
                (n_edges == 0 || (reinterpret_cast<uintptr_t>(er.data_ptr()) & 15u) == 0),
                "attn_out_nt_fused_split: edge_res must be 16B-aligned contiguous CUDA fp32 [n_edges, D]");
  }

  auto opts_f32 = A.options();
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);

  at::Tensor nd_f32 = at::empty({n_nodes, D}, opts_f32);
  c10::optional<at::Tensor> nd_bf16_opt = need_nd_bf16 ? c10::optional<at::Tensor>(at::empty({n_nodes, D}, opts_bf16)) : c10::nullopt;
  c10::optional<at::Tensor> edges_out_opt = need_edges_out ? c10::optional<at::Tensor>(at::empty({n_edges, D}, opts_f32)) : c10::nullopt;
  c10::optional<at::Tensor> a_bf16_opt = need_a_bf16 ? c10::optional<at::Tensor>(at::empty({NE, D}, opts_bf16)) : c10::nullopt;

  if (NE == 0) {
    return std::make_tuple(nd_f32, nd_bf16_opt, edges_out_opt, a_bf16_opt);
  }

  c10::cuda::CUDAGuard guard(A.device());
  const int dev = A.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  CUtensorMap tmap_a = make_tmap_f32(A.data_ptr(), NE, D, 128, 16, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_b = make_tmap_f32(W_out.data_ptr(), D, D, 128, 16, CU_TENSOR_MAP_SWIZZLE_64B);

  const float* bias_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
  const float* eres_ptr = (edge_res_opt.has_value() && edge_res_opt->defined() && n_edges > 0) ? edge_res_opt->data_ptr<float>() : nullptr;
  float* nd_f32_ptr = (n_nodes > 0) ? nd_f32.data_ptr<float>() : nullptr;
  void* nd_bf16_ptr = (nd_bf16_opt.has_value() && n_nodes > 0) ? nd_bf16_opt->data_ptr() : nullptr;
  float* eout_ptr   = (edges_out_opt.has_value() && n_edges > 0) ? edges_out_opt->data_ptr<float>() : nullptr;
  void* a_bf16_ptr  = a_bf16_opt.has_value() ? a_bf16_opt->data_ptr() : nullptr;

  int NE32 = static_cast<int>(NE), N32 = static_cast<int>(n_nodes), D32 = static_cast<int>(D);
  int total_tiles = ((NE32 + 127) / 128) * (D32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 128;

  if (D == 256) {
    void* params[] = {&tmap_a, &tmap_b, &bias_ptr, &eres_ptr, &nd_f32_ptr, &nd_bf16_ptr, &eout_ptr, &a_bf16_ptr, &NE32, &N32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nt_fused_split, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  } else {
    void* params[] = {&tmap_a, &tmap_b, &bias_ptr, &eres_ptr, &nd_f32_ptr, &nd_bf16_ptr, &eout_ptr, &a_bf16_ptr, &NE32, &N32, &D32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nt_fused_split_gen, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  }

  return std::make_tuple(nd_f32, nd_bf16_opt, edges_out_opt, a_bf16_opt);
}

// ============================================================================
// Op 2B: attn_out_nn_fused_join (B1 & B2-from-Fwd)
// ============================================================================
std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
attn_out_nn_fused_join(
    const c10::optional<at::Tensor>& A_nodes_opt,
    const c10::optional<at::Tensor>& A_edges_opt,
    const at::Tensor& W_out,
    int64_t n_nodes,
    int64_t n_edges,
    bool need_a_bf16,
    bool need_db_out)
{
  TORCH_CHECK(W_out.is_cuda() && W_out.scalar_type() == at::kFloat && W_out.dim() == 2 && W_out.is_contiguous());
  const int64_t D = W_out.size(0);
  TORCH_CHECK(D > 0 && (D % 128) == 0 && W_out.size(1) == D, "attn_out_nn_fused_join requires D % 128 == 0");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(W_out.data_ptr()) & 15u) == 0, "W_out must be 16B aligned");
  TORCH_CHECK(n_nodes >= 0 && n_edges >= 0 && n_nodes <= INT_MAX - 64 && n_edges <= (INT_MAX - 64) - n_nodes, "Invalid n_nodes/n_edges");
  if (A_nodes_opt.has_value() && A_nodes_opt->defined()) {
    const auto& an = *A_nodes_opt;
    TORCH_CHECK(an.is_cuda() && an.device() == W_out.device() && an.scalar_type() == at::kFloat &&
                an.dim() == 2 && an.is_contiguous() && an.size(0) == n_nodes && an.size(1) == D &&
                (n_nodes == 0 || (reinterpret_cast<uintptr_t>(an.data_ptr()) & 15u) == 0),
                "attn_out_nn_fused_join: A_nodes must be 16B-aligned contiguous CUDA fp32 [n_nodes, D]");
  }
  if (A_edges_opt.has_value() && A_edges_opt->defined()) {
    const auto& ae = *A_edges_opt;
    TORCH_CHECK(ae.is_cuda() && ae.device() == W_out.device() && ae.scalar_type() == at::kFloat &&
                ae.dim() == 2 && ae.is_contiguous() && ae.size(0) == n_edges && ae.size(1) == D &&
                (n_edges == 0 || (reinterpret_cast<uintptr_t>(ae.data_ptr()) & 15u) == 0),
                "attn_out_nn_fused_join: A_edges must be 16B-aligned contiguous CUDA fp32 [n_edges, D]");
  }
  const int64_t NE = n_nodes + n_edges;
  auto opts_f32 = W_out.options();
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);

  at::Tensor out = at::empty({NE, D}, opts_f32);
  c10::optional<at::Tensor> a_bf16_opt = need_a_bf16 ? c10::optional<at::Tensor>(at::empty({NE, D}, opts_bf16)) : c10::nullopt;
  c10::optional<at::Tensor> db_out_opt = need_db_out ? c10::optional<at::Tensor>(at::zeros({D}, opts_f32)) : c10::nullopt;

  if (NE == 0) {
    return std::make_tuple(out, a_bf16_opt, db_out_opt);
  }

  c10::cuda::CUDAGuard guard(W_out.device());
  const int dev = W_out.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const float* an_ptr = (A_nodes_opt.has_value() && A_nodes_opt->defined() && n_nodes > 0) ? A_nodes_opt->data_ptr<float>() : nullptr;
  const float* ae_ptr = (A_edges_opt.has_value() && A_edges_opt->defined() && n_edges > 0) ? A_edges_opt->data_ptr<float>() : nullptr;

  CUtensorMap tmap_an{}, tmap_ae{};
  if (an_ptr != nullptr) tmap_an = make_tmap_f32(const_cast<float*>(an_ptr), n_nodes, D, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  if (ae_ptr != nullptr) tmap_ae = make_tmap_f32(const_cast<float*>(ae_ptr), n_edges, D, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_b = make_tmap_f32(W_out.data_ptr(), D, D, 32, 32, CU_TENSOR_MAP_SWIZZLE_128B);

  int N32 = static_cast<int>(n_nodes), E32 = static_cast<int>(n_edges), D32 = static_cast<int>(D);
  int grid_m = static_cast<int>((NE + 127) / 128);
  int total_tiles = grid_m * (D32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 3 * (128 * 32 + 32 * 128) * 4 + 6 * 8 + 512 + 128;

  float* out_ptr = out.data_ptr<float>();
  void* a_bf16_ptr = a_bf16_opt.has_value() ? a_bf16_opt->data_ptr() : nullptr;
  int partial_rows = grid_m * 8;
  at::Tensor db_partials_buf = need_db_out ? get_scratch_f32(dev, stream, static_cast<int64_t>(partial_rows) * D) : at::Tensor();
  float* db_partials = need_db_out ? db_partials_buf.data_ptr<float>() : nullptr;

  if (D == 256) {
    void* params[] = {&tmap_an, &tmap_ae, &tmap_b, &an_ptr, &ae_ptr, &out_ptr, &a_bf16_ptr, &db_partials, &N32, &E32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nn_fused_join, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  } else {
    void* params[] = {&tmap_an, &tmap_ae, &tmap_b, &an_ptr, &ae_ptr, &out_ptr, &a_bf16_ptr, &db_partials, &N32, &E32, &D32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nn_fused_join_gen, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  }

  if (need_db_out) {
    int width = D32;
    float* db_ptr = db_out_opt->data_ptr<float>();
    void* rparams[] = {&db_partials, &db_ptr, &partial_rows, &width};
    CU_CHECK(cuLaunchKernel(dk.reduce_colsum, static_cast<unsigned int>((width + 63) / 64), 1, 1, 256, 1, 1, 0, stream, rparams, nullptr));
  }

  return std::make_tuple(out, a_bf16_opt, db_out_opt);
}

// ============================================================================
// Op 3A: attn_qkv_tf32_nt ([NE, 256] @ [256, 768] + optional bias)
// ============================================================================
at::Tensor attn_qkv_tf32_nt(
    const at::Tensor& A,
    const at::Tensor& W_qkv,
    const c10::optional<at::Tensor>& bias_opt)
{
  TORCH_CHECK(A.is_cuda() && W_qkv.is_cuda());
  TORCH_CHECK(A.scalar_type() == at::kFloat && W_qkv.scalar_type() == at::kFloat);
  TORCH_CHECK(A.is_contiguous() && W_qkv.is_contiguous());
  const int64_t M = A.size(0);
  TORCH_CHECK(M <= INT_MAX, "M overflow");
  const int64_t K = A.size(1);
  const int64_t N = W_qkv.size(0);
  TORCH_CHECK(W_qkv.size(1) == K && K % 16 == 0 && N % 128 == 0);

  at::Tensor out = at::empty({M, N}, A.options());
  if (M == 0) return out;

  c10::cuda::CUDAGuard guard(A.device());
  const int dev = A.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  CUtensorMap tmap_a = make_tmap_f32(A.data_ptr(), M, K, 128, 16, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_b = make_tmap_f32(W_qkv.data_ptr(), N, K, 128, 16, CU_TENSOR_MAP_SWIZZLE_64B);

  const float* bias_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
  float* out_ptr = out.data_ptr<float>();
  int M32 = static_cast<int>(M), N32 = static_cast<int>(N), K32 = static_cast<int>(K);
  int total_tiles = ((M32 + 127) / 128) * (N32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 4 * (128 * 16 + 128 * 16) * 4 + 64 + 64 * 132 * 4;

  void* params[] = {&tmap_a, &tmap_b, &bias_ptr, &out_ptr, &M32, &N32, &K32};
  CU_CHECK(cuLaunchKernel(dk.attn_qkv_tf32_nt, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  return out;
}

// ============================================================================
// Op 3B: attn_qkv_bf16_nn_f32 ([NE, 256] @ [256, 768] BF16-NN -> FP32)
// ============================================================================
at::Tensor attn_qkv_bf16_nn_f32(
    const at::Tensor& A_bf16,
    const at::Tensor& W_bf16_t)
{
  TORCH_CHECK(A_bf16.is_cuda() && W_bf16_t.is_cuda());
  TORCH_CHECK(A_bf16.scalar_type() == at::kBFloat16 && W_bf16_t.scalar_type() == at::kBFloat16);
  TORCH_CHECK(A_bf16.is_contiguous() && W_bf16_t.is_contiguous());
  const int64_t M = A_bf16.size(0);
  TORCH_CHECK(M <= INT_MAX, "M overflow");
  const int64_t K = A_bf16.size(1);
  const int64_t N = W_bf16_t.size(1);
  TORCH_CHECK(W_bf16_t.size(0) == K && K % 64 == 0 && N % 128 == 0);

  at::Tensor out = at::empty({M, N}, A_bf16.options().dtype(at::kFloat));
  if (M == 0) return out;

  c10::cuda::CUDAGuard guard(A_bf16.device());
  const int dev = A_bf16.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  CUtensorMap tmap_a = make_tmap_bf16(A_bf16.data_ptr(), M, K, 128, 64);
  CUtensorMap tmap_b = make_tmap_bf16(W_bf16_t.data_ptr(), K, N, 64, 64);

  float* out_ptr = out.data_ptr<float>();
  int M32 = static_cast<int>(M), N32 = static_cast<int>(N), K32 = static_cast<int>(K);
  int total_tiles = ((M32 + 127) / 128) * (N32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 3 * (128 * 64 + 64 * 128) * 2 + 128;

  void* params[] = {&tmap_a, &tmap_b, &out_ptr, &M32, &N32, &K32};
  CU_CHECK(cuLaunchKernel(dk.attn_qkv_bf16_nn, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  return out;
}

// ============================================================================
// Op 4: attn_qkv_bwd_nn_fused ([NE, 768] @ [768, 256] + dqkv_bf16 + db_qkv)
// ============================================================================
std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
attn_qkv_bwd_nn_fused(
    const at::Tensor& dqkv,
    const at::Tensor& W_qkv,
    bool need_dqkv_bf16,
    bool need_db_qkv)
{
  TORCH_CHECK(dqkv.is_cuda() && W_qkv.is_cuda() && dqkv.device() == W_qkv.device(), "dqkv and W_qkv must be on same CUDA device");
  TORCH_CHECK(dqkv.scalar_type() == at::kFloat && W_qkv.scalar_type() == at::kFloat);
  TORCH_CHECK(dqkv.dim() == 2 && W_qkv.dim() == 2 && dqkv.is_contiguous() && W_qkv.is_contiguous());
  const int64_t K = dqkv.size(1);
  const int64_t N = W_qkv.size(1);
  TORCH_CHECK(K > 0 && (K % 32) == 0 && N > 0 && (N % 128) == 0 && W_qkv.size(0) == K,
              "attn_qkv_bwd_nn_fused requires K%32==0 and N%128==0, got K=", K, " N=", N);
  TORCH_CHECK((dqkv.size(0) == 0 || (reinterpret_cast<uintptr_t>(dqkv.data_ptr()) & 15u) == 0) &&
              (reinterpret_cast<uintptr_t>(W_qkv.data_ptr()) & 15u) == 0, "16B alignment required");

  const int64_t NE = dqkv.size(0);
  TORCH_CHECK(NE <= INT_MAX - 64, "NE overflow");
  auto opts_f32 = dqkv.options();
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);

  at::Tensor out = at::empty({NE, N}, opts_f32);
  c10::optional<at::Tensor> dqkv_bf16_opt = need_dqkv_bf16 ? c10::optional<at::Tensor>(at::empty({NE, K}, opts_bf16)) : c10::nullopt;
  c10::optional<at::Tensor> db_qkv_opt = need_db_qkv ? c10::optional<at::Tensor>(at::zeros({K}, opts_f32)) : c10::nullopt;

  if (NE == 0) {
    return std::make_tuple(out, dqkv_bf16_opt, db_qkv_opt);
  }

  c10::cuda::CUDAGuard guard(dqkv.device());
  const int dev = dqkv.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  CUtensorMap tmap_a = make_tmap_f32(dqkv.data_ptr(), NE, K, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_b = make_tmap_f32(W_qkv.data_ptr(), K, N, 32, 32, CU_TENSOR_MAP_SWIZZLE_128B);

  int NE32 = static_cast<int>(NE), K32 = static_cast<int>(K), N32 = static_cast<int>(N);
  int grid_m = (NE32 + 127) / 128;
  int total_tiles = grid_m * (N32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 3 * (128 * 32 + 32 * 128) * 4 + 6 * 8 + 512 + 128;

  float* out_ptr = out.data_ptr<float>();
  void* dqkv_bf16_ptr = dqkv_bf16_opt.has_value() ? dqkv_bf16_opt->data_ptr() : nullptr;
  int partial_rows = grid_m * 8;
  at::Tensor db_partials_buf = need_db_qkv ? get_scratch_f32(dev, stream, static_cast<int64_t>(partial_rows) * K) : at::Tensor();
  float* db_partials = need_db_qkv ? db_partials_buf.data_ptr<float>() : nullptr;

  if (K == 768 && N == 256) {
    void* params[] = {&tmap_a, &tmap_b, &out_ptr, &dqkv_bf16_ptr, &db_partials, &NE32};
    CU_CHECK(cuLaunchKernel(dk.qkv_bwd_nn_fused, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  } else {
    void* params[] = {&tmap_a, &tmap_b, &out_ptr, &dqkv_bf16_ptr, &db_partials, &NE32, &K32, &N32};
    CU_CHECK(cuLaunchKernel(dk.qkv_bwd_nn_fused_gen, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  }

  if (need_db_qkv) {
    int width = K32;
    float* db_ptr = db_qkv_opt->data_ptr<float>();
    void* rparams[] = {&db_partials, &db_ptr, &partial_rows, &width};
    CU_CHECK(cuLaunchKernel(dk.reduce_colsum, static_cast<unsigned int>((width + 63) / 64), 1, 1, 256, 1, 1, 0, stream, rparams, nullptr));
  }

  return std::make_tuple(out, dqkv_bf16_opt, db_qkv_opt);
}


// ============================================================================
// MXFP8 Fused Attention Ops
// ============================================================================
std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
attn_out_nt_fused_split_mxfp8(
    const at::Tensor& A,
    const at::Tensor& W_out,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& edge_res_opt,
    int64_t n_nodes,
    bool need_nd_bf16,
    bool need_edges_out,
    bool need_a_mxfp8)
{
  TORCH_CHECK(A.is_cuda() && W_out.is_cuda() && A.device() == W_out.device(), "A and W_out must be on same CUDA device");
  TORCH_CHECK(A.scalar_type() == at::kFloat && W_out.scalar_type() == at::kFloat);
  TORCH_CHECK(A.dim() == 2 && W_out.dim() == 2 && A.is_contiguous() && W_out.is_contiguous());
  const int64_t D = A.size(1);
  TORCH_CHECK(D > 0 && (D % 128) == 0 && W_out.size(0) == D && W_out.size(1) == D,
              "attn_out_nt_fused_split_mxfp8 requires D % 128 == 0");
  TORCH_CHECK((A.size(0) == 0 || (reinterpret_cast<uintptr_t>(A.data_ptr()) & 15u) == 0) &&
              (reinterpret_cast<uintptr_t>(W_out.data_ptr()) & 15u) == 0, "16B alignment required");

  const int64_t NE = A.size(0);
  TORCH_CHECK(n_nodes >= 0 && NE >= n_nodes && NE <= INT_MAX - 64, "Invalid NE/n_nodes");
  const int64_t n_edges = NE - n_nodes;
  if (bias_opt.has_value() && bias_opt->defined()) {
    const auto& b = *bias_opt;
    TORCH_CHECK(b.is_cuda() && b.device() == A.device() && b.scalar_type() == at::kFloat &&
                b.dim() == 1 && b.is_contiguous() && b.size(0) == D &&
                (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15u) == 0,
                "attn_out_nt_fused_split_mxfp8: bias must be 16B-aligned contiguous CUDA fp32 [D]");
  }
  if (edge_res_opt.has_value() && edge_res_opt->defined()) {
    const auto& er = *edge_res_opt;
    TORCH_CHECK(er.is_cuda() && er.device() == A.device() && er.scalar_type() == at::kFloat &&
                er.dim() == 2 && er.is_contiguous() && er.size(0) == n_edges && er.size(1) == D &&
                (n_edges == 0 || (reinterpret_cast<uintptr_t>(er.data_ptr()) & 15u) == 0),
                "attn_out_nt_fused_split_mxfp8: edge_res must be 16B-aligned contiguous CUDA fp32 [n_edges, D]");
  }

  auto opts_f32 = A.options();
  auto opts_bf16 = opts_f32.dtype(at::kBFloat16);
  auto opts_u8 = opts_f32.dtype(at::kByte);
  const int64_t Kp = (NE + 63) & ~63LL;

  at::Tensor nd_f32 = at::empty({n_nodes, D}, opts_f32);
  c10::optional<at::Tensor> nd_bf16_opt = need_nd_bf16 ? c10::optional<at::Tensor>(at::empty({n_nodes, D}, opts_bf16)) : c10::nullopt;
  c10::optional<at::Tensor> edges_out_opt = need_edges_out ? c10::optional<at::Tensor>(at::empty({n_edges, D}, opts_f32)) : c10::nullopt;
  c10::optional<at::Tensor> a_fp8_opt = need_a_mxfp8 ? c10::optional<at::Tensor>(at::empty({Kp / 64, D, 64}, opts_u8)) : c10::nullopt;
  c10::optional<at::Tensor> a_sf_opt  = need_a_mxfp8 ? c10::optional<at::Tensor>(at::empty({Kp / 32, D}, opts_u8)) : c10::nullopt;

  if (NE == 0) {
    return std::make_tuple(nd_f32, nd_bf16_opt, edges_out_opt, a_fp8_opt, a_sf_opt);
  }

  c10::cuda::CUDAGuard guard(A.device());
  const int dev = A.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  CUtensorMap tmap_a = make_tmap_f32(A.data_ptr(), NE, D, 128, 16, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmap_b = make_tmap_f32(W_out.data_ptr(), D, D, 128, 16, CU_TENSOR_MAP_SWIZZLE_64B);

  const float* bias_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
  const float* eres_ptr = (edge_res_opt.has_value() && edge_res_opt->defined() && n_edges > 0) ? edge_res_opt->data_ptr<float>() : nullptr;
  float* nd_f32_ptr = (n_nodes > 0) ? nd_f32.data_ptr<float>() : nullptr;
  void* nd_bf16_ptr = (nd_bf16_opt.has_value() && n_nodes > 0) ? nd_bf16_opt->data_ptr() : nullptr;
  float* eout_ptr   = (edges_out_opt.has_value() && n_edges > 0) ? edges_out_opt->data_ptr<float>() : nullptr;
  void* a_fp8_ptr   = a_fp8_opt.has_value() ? a_fp8_opt->data_ptr() : nullptr;
  void* a_sf_ptr    = a_sf_opt.has_value() ? a_sf_opt->data_ptr() : nullptr;

  int NE32 = static_cast<int>(NE), N32 = static_cast<int>(n_nodes), D32 = static_cast<int>(D);
  int total_tiles = ((NE32 + 127) / 128) * (D32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 4 * (128 * 16 + 128 * 16) * 4 + 64 * 132 * 4 + 128;

  if (D == 256) {
    void* params[] = {&tmap_a, &tmap_b, &bias_ptr, &eres_ptr, &nd_f32_ptr, &nd_bf16_ptr, &eout_ptr, &a_fp8_ptr, &a_sf_ptr, &NE32, &N32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nt_fused_split_mxfp8, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  } else {
    void* params[] = {&tmap_a, &tmap_b, &bias_ptr, &eres_ptr, &nd_f32_ptr, &nd_bf16_ptr, &eout_ptr, &a_fp8_ptr, &a_sf_ptr, &NE32, &N32, &D32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nt_fused_split_mxfp8_gen, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  }

  return std::make_tuple(nd_f32, nd_bf16_opt, edges_out_opt, a_fp8_opt, a_sf_opt);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
attn_out_nn_fused_join_mxfp8(
    const c10::optional<at::Tensor>& A_nodes_opt,
    const c10::optional<at::Tensor>& A_edges_opt,
    const at::Tensor& W_out,
    int64_t n_nodes,
    int64_t n_edges,
    bool need_a_mxfp8,
    bool need_db_out)
{
  TORCH_CHECK(W_out.is_cuda() && W_out.scalar_type() == at::kFloat && W_out.dim() == 2 && W_out.is_contiguous());
  const int64_t D = W_out.size(0);
  TORCH_CHECK(D > 0 && (D % 128) == 0 && W_out.size(1) == D, "attn_out_nn_fused_join_mxfp8 requires D % 128 == 0");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(W_out.data_ptr()) & 15u) == 0, "W_out must be 16B aligned");
  TORCH_CHECK(n_nodes >= 0 && n_edges >= 0 && n_nodes <= INT_MAX - 64 && n_edges <= (INT_MAX - 64) - n_nodes, "Invalid n_nodes/n_edges");
  if (A_nodes_opt.has_value() && A_nodes_opt->defined()) {
    const auto& an = *A_nodes_opt;
    TORCH_CHECK(an.is_cuda() && an.device() == W_out.device() && an.scalar_type() == at::kFloat &&
                an.dim() == 2 && an.is_contiguous() && an.size(0) == n_nodes && an.size(1) == D &&
                (n_nodes == 0 || (reinterpret_cast<uintptr_t>(an.data_ptr()) & 15u) == 0),
                "attn_out_nn_fused_join_mxfp8: A_nodes must be 16B-aligned contiguous CUDA fp32 [n_nodes, D]");
  }
  if (A_edges_opt.has_value() && A_edges_opt->defined()) {
    const auto& ae = *A_edges_opt;
    TORCH_CHECK(ae.is_cuda() && ae.device() == W_out.device() && ae.scalar_type() == at::kFloat &&
                ae.dim() == 2 && ae.is_contiguous() && ae.size(0) == n_edges && ae.size(1) == D &&
                (n_edges == 0 || (reinterpret_cast<uintptr_t>(ae.data_ptr()) & 15u) == 0),
                "attn_out_nn_fused_join_mxfp8: A_edges must be 16B-aligned contiguous CUDA fp32 [n_edges, D]");
  }
  const int64_t NE = n_nodes + n_edges;
  auto opts_f32 = W_out.options();
  auto opts_u8 = opts_f32.dtype(at::kByte);
  const int64_t Kp = (NE + 63) & ~63LL;

  at::Tensor out = at::empty({NE, D}, opts_f32);
  c10::optional<at::Tensor> a_fp8_opt = need_a_mxfp8 ? c10::optional<at::Tensor>(at::empty({Kp / 64, D, 64}, opts_u8)) : c10::nullopt;
  c10::optional<at::Tensor> a_sf_opt  = need_a_mxfp8 ? c10::optional<at::Tensor>(at::empty({Kp / 32, D}, opts_u8)) : c10::nullopt;
  c10::optional<at::Tensor> db_out_opt = need_db_out ? c10::optional<at::Tensor>(at::zeros({D}, opts_f32)) : c10::nullopt;

  if (NE == 0) {
    return std::make_tuple(out, a_fp8_opt, a_sf_opt, db_out_opt);
  }

  c10::cuda::CUDAGuard guard(W_out.device());
  const int dev = W_out.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  const float* an_ptr = (A_nodes_opt.has_value() && A_nodes_opt->defined() && n_nodes > 0) ? A_nodes_opt->data_ptr<float>() : nullptr;
  const float* ae_ptr = (A_edges_opt.has_value() && A_edges_opt->defined() && n_edges > 0) ? A_edges_opt->data_ptr<float>() : nullptr;

  CUtensorMap tmap_an{}, tmap_ae{};
  if (an_ptr != nullptr) tmap_an = make_tmap_f32(const_cast<float*>(an_ptr), n_nodes, D, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  if (ae_ptr != nullptr) tmap_ae = make_tmap_f32(const_cast<float*>(ae_ptr), n_edges, D, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_b = make_tmap_f32(W_out.data_ptr(), D, D, 32, 32, CU_TENSOR_MAP_SWIZZLE_128B);

  int N32 = static_cast<int>(n_nodes), E32 = static_cast<int>(n_edges), D32 = static_cast<int>(D);
  int grid_m = static_cast<int>((NE + 127) / 128);
  int total_tiles = grid_m * (D32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 3 * (128 * 32 + 32 * 128) * 4 + 6 * 8 + 512 + 128;

  float* out_ptr = out.data_ptr<float>();
  void* a_fp8_ptr = a_fp8_opt.has_value() ? a_fp8_opt->data_ptr() : nullptr;
  void* a_sf_ptr  = a_sf_opt.has_value() ? a_sf_opt->data_ptr() : nullptr;
  int partial_rows = grid_m * 4;
  at::Tensor db_partials_buf = need_db_out ? get_scratch_f32(dev, stream, static_cast<int64_t>(partial_rows) * D) : at::Tensor();
  float* db_partials = need_db_out ? db_partials_buf.data_ptr<float>() : nullptr;

  if (D == 256) {
    void* params[] = {&tmap_an, &tmap_ae, &tmap_b, &an_ptr, &ae_ptr, &out_ptr, &a_fp8_ptr, &a_sf_ptr, &db_partials, &N32, &E32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nn_fused_join_mxfp8, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  } else {
    void* params[] = {&tmap_an, &tmap_ae, &tmap_b, &an_ptr, &ae_ptr, &out_ptr, &a_fp8_ptr, &a_sf_ptr, &db_partials, &N32, &E32, &D32};
    CU_CHECK(cuLaunchKernel(dk.attn_out_nn_fused_join_mxfp8_gen, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  }

  if (need_db_out) {
    int width = D32;
    float* db_ptr = db_out_opt->data_ptr<float>();
    void* rparams[] = {&db_partials, &db_ptr, &partial_rows, &width};
    CU_CHECK(cuLaunchKernel(dk.reduce_colsum, static_cast<unsigned int>((width + 63) / 64), 1, 1, 256, 1, 1, 0, stream, rparams, nullptr));
  }

  return std::make_tuple(out, a_fp8_opt, a_sf_opt, db_out_opt);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
attn_qkv_bwd_nn_fused_mxfp8(
    const at::Tensor& dqkv,
    const at::Tensor& W_qkv,
    bool need_dqkv_mxfp8,
    bool need_db_qkv)
{
  TORCH_CHECK(dqkv.is_cuda() && W_qkv.is_cuda() && dqkv.device() == W_qkv.device(), "dqkv and W_qkv must be on same CUDA device");
  TORCH_CHECK(dqkv.scalar_type() == at::kFloat && W_qkv.scalar_type() == at::kFloat);
  TORCH_CHECK(dqkv.dim() == 2 && W_qkv.dim() == 2 && dqkv.is_contiguous() && W_qkv.is_contiguous());
  const int64_t K = dqkv.size(1);
  const int64_t N = W_qkv.size(1);
  TORCH_CHECK(K > 0 && (K % 32) == 0 && N > 0 && (N % 128) == 0 && W_qkv.size(0) == K,
              "attn_qkv_bwd_nn_fused_mxfp8 requires K%32==0 and N%128==0, got K=", K, " N=", N);
  TORCH_CHECK((dqkv.size(0) == 0 || (reinterpret_cast<uintptr_t>(dqkv.data_ptr()) & 15u) == 0) &&
              (reinterpret_cast<uintptr_t>(W_qkv.data_ptr()) & 15u) == 0, "16B alignment required");

  const int64_t NE = dqkv.size(0);
  TORCH_CHECK(NE <= INT_MAX - 64, "NE overflow");
  auto opts_f32 = dqkv.options();
  auto opts_u8 = opts_f32.dtype(at::kByte);
  const int64_t Kp = (NE + 63) & ~63LL;

  at::Tensor out = at::empty({NE, N}, opts_f32);
  c10::optional<at::Tensor> dqkv_fp8_opt = need_dqkv_mxfp8 ? c10::optional<at::Tensor>(at::empty({Kp / 64, K, 64}, opts_u8)) : c10::nullopt;
  c10::optional<at::Tensor> dqkv_sf_opt  = need_dqkv_mxfp8 ? c10::optional<at::Tensor>(at::empty({Kp / 32, K}, opts_u8)) : c10::nullopt;
  c10::optional<at::Tensor> db_qkv_opt = need_db_qkv ? c10::optional<at::Tensor>(at::zeros({K}, opts_f32)) : c10::nullopt;

  if (NE == 0) {
    return std::make_tuple(out, dqkv_fp8_opt, dqkv_sf_opt, db_qkv_opt);
  }

  c10::cuda::CUDAGuard guard(dqkv.device());
  const int dev = dqkv.get_device();
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();

  CUtensorMap tmap_a = make_tmap_f32(dqkv.data_ptr(), NE, K, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmap_b = make_tmap_f32(W_qkv.data_ptr(), K, N, 32, 32, CU_TENSOR_MAP_SWIZZLE_128B);

  int NE32 = static_cast<int>(NE), K32 = static_cast<int>(K), N32 = static_cast<int>(N);
  int grid_m = (NE32 + 127) / 128;
  int total_tiles = grid_m * (N32 / 128);
  unsigned int gx = static_cast<unsigned int>(std::min(dk.sm_count, total_tiles));
  unsigned int smem = 3 * (128 * 32 + 32 * 128) * 4 + 6 * 8 + 512 + 128;

  float* out_ptr = out.data_ptr<float>();
  void* dqkv_fp8_ptr = dqkv_fp8_opt.has_value() ? dqkv_fp8_opt->data_ptr() : nullptr;
  void* dqkv_sf_ptr  = dqkv_sf_opt.has_value() ? dqkv_sf_opt->data_ptr() : nullptr;
  int partial_rows = grid_m * 4;
  at::Tensor db_partials_buf = need_db_qkv ? get_scratch_f32(dev, stream, static_cast<int64_t>(partial_rows) * K) : at::Tensor();
  float* db_partials = need_db_qkv ? db_partials_buf.data_ptr<float>() : nullptr;

  if (K == 768 && N == 256) {
    void* params[] = {&tmap_a, &tmap_b, &out_ptr, &dqkv_fp8_ptr, &dqkv_sf_ptr, &db_partials, &NE32};
    CU_CHECK(cuLaunchKernel(dk.qkv_bwd_nn_fused_mxfp8, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  } else {
    void* params[] = {&tmap_a, &tmap_b, &out_ptr, &dqkv_fp8_ptr, &dqkv_sf_ptr, &db_partials, &NE32, &K32, &N32};
    CU_CHECK(cuLaunchKernel(dk.qkv_bwd_nn_fused_mxfp8_gen, gx, 1, 1, 288, 1, 1, smem, stream, params, nullptr));
  }

  if (need_db_qkv) {
    int width = K32;
    float* db_ptr = db_qkv_opt->data_ptr<float>();
    void* rparams[] = {&db_partials, &db_ptr, &partial_rows, &width};
    CU_CHECK(cuLaunchKernel(dk.reduce_colsum, static_cast<unsigned int>((width + 63) / 64), 1, 1, 256, 1, 1, 0, stream, rparams, nullptr));
  }

  return std::make_tuple(out, dqkv_fp8_opt, dqkv_sf_opt, db_qkv_opt);
}

TORCH_LIBRARY(sm120_gemm_attn, m) {
  m.def("smallm_tf32_gemm(Tensor A, Tensor B, bool b_nt, Tensor? bias, Tensor? residual) -> Tensor");
  m.def("attn_out_nt_fused_split(Tensor A, Tensor W_out, Tensor? bias, Tensor? edge_res, int n_nodes, bool need_nd_bf16, bool need_edges_out, bool need_a_bf16) -> (Tensor, Tensor?, Tensor?, Tensor?)");
  m.def("attn_out_nn_fused_join(Tensor? A_nodes, Tensor? A_edges, Tensor W_out, int n_nodes, int n_edges, bool need_a_bf16, bool need_db_out) -> (Tensor, Tensor?, Tensor?)");
  m.def("attn_qkv_tf32_nt(Tensor A, Tensor W_qkv, Tensor? bias) -> Tensor");
  m.def("attn_qkv_bf16_nn_f32(Tensor A_bf16, Tensor W_bf16_t) -> Tensor");
  m.def("attn_qkv_bwd_nn_fused(Tensor dqkv, Tensor W_qkv, bool need_dqkv_bf16, bool need_db_qkv) -> (Tensor, Tensor?, Tensor?)");
  m.def("attn_out_nt_fused_split_mxfp8(Tensor A, Tensor W_out, Tensor? bias, Tensor? edge_res, int n_nodes, bool need_nd_bf16, bool need_edges_out, bool need_a_mxfp8) -> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?)");
  m.def("attn_out_nn_fused_join_mxfp8(Tensor? A_nodes, Tensor? A_edges, Tensor W_out, int n_nodes, int n_edges, bool need_a_mxfp8, bool need_db_out) -> (Tensor, Tensor?, Tensor?, Tensor?)");
  m.def("attn_qkv_bwd_nn_fused_mxfp8(Tensor dqkv, Tensor W_qkv, bool need_dqkv_mxfp8, bool need_db_qkv) -> (Tensor, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(sm120_gemm_attn, CUDA, m) {
  m.impl("smallm_tf32_gemm", smallm_tf32_gemm);
  m.impl("attn_out_nt_fused_split", attn_out_nt_fused_split);
  m.impl("attn_out_nn_fused_join", attn_out_nn_fused_join);
  m.impl("attn_qkv_tf32_nt", attn_qkv_tf32_nt);
  m.impl("attn_qkv_bf16_nn_f32", attn_qkv_bf16_nn_f32);
  m.impl("attn_qkv_bwd_nn_fused", attn_qkv_bwd_nn_fused);
  m.impl("attn_out_nt_fused_split_mxfp8", attn_out_nt_fused_split_mxfp8);
  m.impl("attn_out_nn_fused_join_mxfp8", attn_out_nn_fused_join_mxfp8);
  m.impl("attn_qkv_bwd_nn_fused_mxfp8", attn_qkv_bwd_nn_fused_mxfp8);
}

}  // namespace
