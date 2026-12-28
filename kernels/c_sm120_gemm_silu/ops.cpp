// C++17 TORCH_LIBRARY bindings for SM120 TMA 2D + PTX TF32 GEMM + Fused SiLU / Residual / Pack15 Kernels.
// Loaded via CUDA Driver API (nvcc -arch=sm_120a CUBIN) with zero runtime JIT overhead.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <tuple>
#include <vector>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;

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

struct GeoPtr15 {
  const float* p[15];
};

struct GeoSfp16Ptr15 {
  const void* data[15];
  const uint8_t* scale[15];
};

struct GeoPtr64 {
  const float* p[64];
};

struct GeoSfp16Ptr64 {
  const void* data[64];
  const uint8_t* scale[64];
};

struct Geo2GemmParams {
  void* s1_out;
  uint8_t* s1_scale;
  float* y_out;
  const float* b1_opt;
  uint8_t* h_fp8;
  uint8_t* h_sf;
  uint8_t* a_fp8_opt;
  uint8_t* a_sf_opt;
  const void* p_in;
  const uint8_t* p_scale;
  const void* dh_in;
  const uint8_t* dh_scale;
  const float* aux2;
  int aux2_row_stride_f4;
  int aux2_col_off_f4;
  int M;
};

struct Sfp16InitParams {
  const float* a_f32;
  float* y_out;
  const float* bias_opt;
  uint8_t* a_fp8_opt;
  uint8_t* a_sf_opt;
  int M, N, K;
};

constexpr int kSmem_128x128x32_s3   = 3 * (128 + 128) * 32 * 4 + 256;        // 98,560 B <= 101,376 B
constexpr int kSmem_128x128x16_s3   = 3 * (128 + 128) * 16 * 4 + 256;        // 49,408 B (2 CTAs/SM!)
constexpr int kSmem_64x256x16_s2    = 2 * (64 + 256) * 16 * 4 + 1024;        // 41,984 B (2 CTAs/SM!)
constexpr int kSmem_64x256x32_f16_s2 = 2 * ((64 + 256) * 32 * 2 + 64 * 4) + 1280; // 42,752 B (2 CTAs/SM!)
constexpr int kSmem_64x256_mxfp8     = 49152 + 256;                             // 49,408 B (2 CTAs/SM!, mbar past epilogue)
constexpr int kSmem_64x256_2gemm     = 49664 + 128;                             // 49,792 B <= 50,688 B (2 CTAs/SM, SMEM-resident SFP16-W2!)

struct Sm120Kernels {
  std::atomic<bool> loaded{false};
  CUmodule mod = nullptr;
  CUfunction tn_bias_silu_128x128x32 = nullptr;
  CUfunction tn_bias_res_64x256x16 = nullptr;
  CUfunction tn_silu_b2_128x128x16 = nullptr;
  CUfunction tn_geo_b2_64x256x16 = nullptr;
  CUfunction tn_geo_fwd_64x256x16 = nullptr;
  CUfunction nn_silu_b1_128x128x16 = nullptr;
  CUfunction nn_silu_b1_64x256x16 = nullptr;
  CUfunction nn_silu_bwdacc_128x128x16 = nullptr;
  CUfunction nn_silu_bwdacc_64x256x16 = nullptr;
  CUfunction nn_plain_128x128x16 = nullptr;
  CUfunction geo_init_pack15_gemm = nullptr;
  CUfunction tn_bias_silu_p16 = nullptr, tn_bias_silu_ps16 = nullptr;
  CUfunction tn_geo_fwd_p16 = nullptr, tn_geo_fwd_ps16 = nullptr;
  CUfunction nn_silu_b1_128_q1 = nullptr, nn_silu_b1_128_q2 = nullptr;
  CUfunction nn_silu_b1_64_q1 = nullptr, nn_silu_b1_64_q2 = nullptr;
  CUfunction tn_silu_b2_128_q1 = nullptr, tn_silu_b2_128_q2 = nullptr, tn_silu_b2_128_q3 = nullptr;
  CUfunction tn_geo_b2_64_q1 = nullptr, tn_geo_b2_64_q2 = nullptr, tn_geo_b2_64_q3 = nullptr;
  CUfunction nn_silu_acc_128_q1 = nullptr, nn_silu_acc_128_q2 = nullptr, nn_silu_acc_128_q3 = nullptr;
  CUfunction nn_silu_acc_64_q1 = nullptr, nn_silu_acc_64_q2 = nullptr, nn_silu_acc_64_q3 = nullptr;
  CUfunction nn_silu_b1_128_q2_dp16 = nullptr, nn_silu_b1_64_q2_dp16 = nullptr;
  CUfunction nn_silu_acc_128_q2_dp16 = nullptr, nn_silu_acc_128_q3_dp16 = nullptr;
  CUfunction nn_silu_acc_64_q2_dp16 = nullptr, nn_silu_acc_64_q3_dp16 = nullptr;
  CUfunction geo_init_pack15_sfp16_gemm = nullptr;
  CUfunction geo_init_pack15_sfp16_gemm_mx = nullptr;
  CUfunction tn_bias_silu_ps16_mx = nullptr;
  CUfunction tn_geo_fwd_ps16_mx = nullptr;
  CUfunction nn_silu_b1_128_q2_mx = nullptr, nn_silu_b1_64_q2_mx = nullptr;
  CUfunction tn_silu_b2_128_q3_mx = nullptr;
  CUfunction tn_geo_b2_64_q2_mx = nullptr, tn_geo_b2_64_q3_mx = nullptr;
  CUfunction nn_silu_acc_128_q3_mx = nullptr;
  CUfunction nn_silu_acc_64_q2_mx = nullptr, nn_silu_acc_64_q3_mx = nullptr;
  CUfunction geo_init_pack15_mx = nullptr;
  CUfunction nn_silu_b1_128_q2_dp16_mx = nullptr, nn_silu_b1_64_q2_dp16_mx = nullptr;
  CUfunction nn_silu_acc_128_q2_dp16_mx = nullptr, nn_silu_acc_128_q3_dp16_mx = nullptr;
  CUfunction nn_silu_acc_64_q2_dp16_mx = nullptr, nn_silu_acc_64_q3_dp16_mx = nullptr;
  CUfunction tn_geo_fwd_w2_ps16_mx = nullptr;
  CUfunction tn_geo_b2_w2_q3_mx = nullptr, tn_geo_b2_w2_s64_q3_mx = nullptr;
  CUfunction tn_64x256x32_sfp16_bias_a_mx = nullptr;
  CUfunction tn_64x256x32_sfp16_bias = nullptr;
  CUfunction sfp16_tn_bias_silu_ps16_mx = nullptr;
  CUfunction sfp16_tn_bias_silu_ps16_h16_mx = nullptr;
  CUfunction sfp16_tn_silu_b2_q3_mx = nullptr;
  CUfunction sfp16_tn_silu_b2_q3_uh16_mx = nullptr;
  CUfunction sfp16_nn_silu_b1_q2_dp16_mx = nullptr;
  CUfunction sfp16_nn_silu_acc_q3_dp16_mx = nullptr;
  CUfunction sfp16_tn_bias_res_64x256 = nullptr;
  CUfunction sfp16_tn_bias_res_128x128 = nullptr;
  CUfunction tn_geo_fwd_w2_nb3_ps16_mx = nullptr;
  CUfunction tn_geo_fwd_w2_nb7_ps16_mx = nullptr;
  CUfunction tn_geo_fwd_w2_nb9_ps16_mx = nullptr;
  CUfunction tn_geo_fwd_w2_nb11_ps16_mx = nullptr;
  CUfunction tn_geo_fwd_w2_nb23_ps16_mx = nullptr;
  CUfunction tn_geo_b2_w2_nb3_q3_mx = nullptr;
  CUfunction tn_geo_b2_w2_nb7_q3_mx = nullptr;
  CUfunction tn_geo_b2_w2_nb9_q3_mx = nullptr;
  CUfunction tn_geo_b2_w2_nb11_q3_mx = nullptr;
  CUfunction tn_geo_b2_w2_nb23_q3_mx = nullptr;
  CUfunction tn_geo_fwd_dyn_f32 = nullptr;
  CUfunction tn_geo_fwd_dyn_p16 = nullptr;
  CUfunction tn_geo_fwd_dyn_ps16 = nullptr;
  CUfunction tn_geo_fwd_dyn_ps16_mx = nullptr;
  CUfunction tn_geo_fwd_dyn_ps16_h16_mx = nullptr;
  CUfunction tn_geo_b2_q3_uh16_mx = nullptr;
  CUfunction geo_init_packN_sfp16_gemm = nullptr;
  CUfunction geo_init_packN_sfp16_gemm_mx = nullptr;
  CUfunction geo_init_packN_gemm = nullptr;
  CUfunction geo_init_packN_gemm_mx = nullptr;
  CUfunction cast_dy_colsum_mxfp8 = nullptr;
};

std::mutex g_mutex;
std::array<Sm120Kernels, kMaxDevices> g_kernels;

CUfunction load_fn(CUmodule mod, const char* name, int smem_bytes) {
  CUfunction fn = nullptr;
  CU_CHECK(cuModuleGetFunction(&fn, mod, name));
  CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes));
  return fn;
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

const Sm120Kernels& get_kernels(int dev) {
  ensure_cuda_ctx(dev);
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels[dev].loaded.load(std::memory_order_acquire)) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_kernels[dev].loaded.load(std::memory_order_relaxed)) return g_kernels[dev];
  (void)at::cuda::getCurrentCUDAStream(dev);

  Sm120Kernels& dk = g_kernels[dev];
  CU_CHECK(cuModuleLoadData(&dk.mod, kSm120GemmSiluCubin));
  dk.tn_bias_silu_128x128x32   = load_fn(dk.mod, "sm120_tn_128x128x32_s3_bias_silu", kSmem_128x128x32_s3);
  dk.tn_bias_res_64x256x16     = load_fn(dk.mod, "sm120_tn_64x256x16_s2_bias_res", kSmem_64x256x16_s2);
  dk.tn_silu_b2_128x128x16     = load_fn(dk.mod, "sm120_tn_128x128x16_s3_silu_b2", kSmem_128x128x16_s3);
  dk.tn_geo_b2_64x256x16       = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2", kSmem_64x256x16_s2);
  dk.tn_geo_fwd_64x256x16      = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd", kSmem_64x256x16_s2);
  dk.nn_silu_b1_128x128x16     = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_b1", kSmem_128x128x16_s3);
  dk.nn_silu_b1_64x256x16      = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_b1", kSmem_64x256x16_s2);
  dk.nn_silu_bwdacc_128x128x16 = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_bwdacc", kSmem_128x128x16_s3);
  dk.nn_silu_bwdacc_64x256x16  = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_bwdacc", kSmem_64x256x16_s2);
  dk.nn_plain_128x128x16       = load_fn(dk.mod, "sm120_nn_128x128x16_s3_plain", kSmem_128x128x16_s3);
  dk.geo_init_pack15_gemm      = load_fn(dk.mod, "sm120_geo_init_pack15_gemm", kSmem_64x256x16_s2);
  dk.tn_bias_silu_p16          = load_fn(dk.mod, "sm120_tn_128x128x32_s3_bias_silu_p16", kSmem_128x128x32_s3);
  dk.tn_bias_silu_ps16         = load_fn(dk.mod, "sm120_tn_128x128x32_s3_bias_silu_ps16", kSmem_128x128x32_s3);
  dk.tn_geo_fwd_p16            = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_p16", kSmem_64x256x16_s2);
  dk.tn_geo_fwd_ps16           = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_ps16", kSmem_64x256x16_s2);
  dk.nn_silu_b1_128_q1         = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_b1_q1", kSmem_128x128x16_s3);
  dk.nn_silu_b1_128_q2         = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_b1_q2", kSmem_128x128x16_s3);
  dk.nn_silu_b1_64_q1          = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_b1_q1", kSmem_64x256x16_s2);
  dk.nn_silu_b1_64_q2          = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_b1_q2", kSmem_64x256x16_s2);
  dk.tn_silu_b2_128_q1         = load_fn(dk.mod, "sm120_tn_128x128x16_s3_silu_b2_q1", kSmem_128x128x16_s3);
  dk.tn_silu_b2_128_q2         = load_fn(dk.mod, "sm120_tn_128x128x16_s3_silu_b2_q2", kSmem_128x128x16_s3);
  dk.tn_silu_b2_128_q3         = load_fn(dk.mod, "sm120_tn_128x128x16_s3_silu_b2_q3", kSmem_128x128x16_s3);
  dk.tn_geo_b2_64_q1           = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_q1", kSmem_64x256x16_s2);
  dk.tn_geo_b2_64_q2           = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_q2", kSmem_64x256x16_s2);
  dk.tn_geo_b2_64_q3           = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_q3", kSmem_64x256x16_s2);
  dk.nn_silu_acc_128_q1        = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_bwdacc_q1", kSmem_128x128x16_s3);
  dk.nn_silu_acc_128_q2        = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_bwdacc_q2", kSmem_128x128x16_s3);
  dk.nn_silu_acc_128_q3        = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_bwdacc_q3", kSmem_128x128x16_s3);
  dk.nn_silu_acc_64_q1         = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_bwdacc_q1", kSmem_64x256x16_s2);
  dk.nn_silu_acc_64_q2         = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_bwdacc_q2", kSmem_64x256x16_s2);
  dk.nn_silu_acc_64_q3         = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_bwdacc_q3", kSmem_64x256x16_s2);
  dk.nn_silu_b1_128_q2_dp16    = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_b1_q2_dp16", kSmem_128x128x16_s3);
  dk.nn_silu_b1_64_q2_dp16     = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_b1_q2_dp16", kSmem_64x256x16_s2);
  dk.nn_silu_acc_128_q2_dp16   = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_bwdacc_q2_dp16", kSmem_128x128x16_s3);
  dk.nn_silu_acc_128_q3_dp16   = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_bwdacc_q3_dp16", kSmem_128x128x16_s3);
  dk.nn_silu_acc_64_q2_dp16    = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_bwdacc_q2_dp16", kSmem_64x256x16_s2);
  dk.nn_silu_acc_64_q3_dp16    = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_bwdacc_q3_dp16", kSmem_64x256x16_s2);
  dk.geo_init_pack15_sfp16_gemm = load_fn(dk.mod, "sm120_geo_init_pack15_sfp16_gemm", kSmem_64x256x32_f16_s2);
  dk.geo_init_pack15_sfp16_gemm_mx = load_fn(dk.mod, "sm120_geo_init_pack15_sfp16_gemm_mxfp8", kSmem_64x256x32_f16_s2);
  dk.tn_bias_silu_ps16_mx      = load_fn(dk.mod, "sm120_tn_128x128x32_s3_bias_silu_ps16_mxfp8", kSmem_128x128x32_s3);
  dk.tn_geo_fwd_ps16_mx        = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_ps16_mxfp8", kSmem_64x256_mxfp8);
  dk.nn_silu_b1_128_q2_mx      = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_b1_q2_mxfp8", kSmem_128x128x16_s3);
  dk.nn_silu_b1_64_q2_mx       = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_b1_q2_mxfp8", kSmem_64x256_mxfp8);
  dk.tn_silu_b2_128_q3_mx      = load_fn(dk.mod, "sm120_tn_128x128x16_s3_silu_b2_q3_mxfp8", kSmem_128x128x16_s3);
  dk.tn_geo_b2_64_q2_mx        = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_q2_mxfp8", kSmem_64x256_mxfp8);
  dk.tn_geo_b2_64_q3_mx        = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_q3_mxfp8", kSmem_64x256_mxfp8);
  dk.nn_silu_acc_128_q3_mx     = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_acc_q3_mxfp8", kSmem_128x128x16_s3);
  dk.nn_silu_acc_64_q2_mx      = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_acc_q2_mxfp8", kSmem_64x256_mxfp8);
  dk.nn_silu_acc_64_q3_mx      = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_acc_q3_mxfp8", kSmem_64x256_mxfp8);
  dk.geo_init_pack15_mx        = load_fn(dk.mod, "sm120_geo_init_pack15_gemm_mxfp8", kSmem_64x256x16_s2);
  dk.nn_silu_b1_128_q2_dp16_mx = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_b1_q2_dp16_mxfp8", kSmem_128x128x16_s3);
  dk.nn_silu_b1_64_q2_dp16_mx  = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_b1_q2_dp16_mxfp8", kSmem_64x256_mxfp8);
  dk.nn_silu_acc_128_q2_dp16_mx = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_acc_q2_dp16_mxfp8", kSmem_128x128x16_s3);
  dk.nn_silu_acc_128_q3_dp16_mx = load_fn(dk.mod, "sm120_nn_128x128x16_s3_silu_acc_q3_dp16_mxfp8", kSmem_128x128x16_s3);
  dk.nn_silu_acc_64_q2_dp16_mx  = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_acc_q2_dp16_mxfp8", kSmem_64x256_mxfp8);
  dk.nn_silu_acc_64_q3_dp16_mx  = load_fn(dk.mod, "sm120_nn_64x256x16_s2_silu_acc_q3_dp16_mxfp8", kSmem_64x256_mxfp8);
  dk.tn_geo_fwd_w2_ps16_mx      = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_w2_ps16_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_q3_mx         = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_s64_q3_mx     = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_s64_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_64x256x32_sfp16_bias_a_mx = load_fn(dk.mod, "sm120_tn_64x256x32_s2_sfp16_bias_a_mxfp8", kSmem_64x256x32_f16_s2);
  dk.tn_64x256x32_sfp16_bias      = load_fn(dk.mod, "sm120_tn_64x256x32_s2_sfp16_bias", kSmem_64x256x32_f16_s2);
  dk.sfp16_tn_bias_silu_ps16_mx     = load_fn(dk.mod, "sm120_sfp16_tn_128x128x32_s3_bias_silu_ps16_mxfp8", kSmem_64x256_mxfp8);
  dk.sfp16_tn_bias_silu_ps16_h16_mx = load_fn(dk.mod, "sm120_sfp16_tn_128x128x32_s3_bias_silu_ps16_h16_mxfp8", kSmem_64x256_mxfp8);
  dk.sfp16_tn_silu_b2_q3_mx         = load_fn(dk.mod, "sm120_sfp16_tn_128x128x32_s3_silu_b2_q3_mxfp8", kSmem_64x256_mxfp8);
  dk.sfp16_tn_silu_b2_q3_uh16_mx    = load_fn(dk.mod, "sm120_sfp16_tn_128x128x32_s3_silu_b2_q3_uh16_mxfp8", kSmem_64x256_mxfp8);
  dk.sfp16_nn_silu_b1_q2_dp16_mx    = load_fn(dk.mod, "sm120_sfp16_nn_64x256x32_s2_silu_b1_q2_dp16_mxfp8", kSmem_64x256_mxfp8);
  dk.sfp16_nn_silu_acc_q3_dp16_mx   = load_fn(dk.mod, "sm120_sfp16_nn_64x256x32_s2_silu_acc_q3_dp16_mxfp8", kSmem_64x256_mxfp8);
  dk.sfp16_tn_bias_res_64x256       = load_fn(dk.mod, "sm120_sfp16_tn_64x256x32_s2_bias_res", 41216);
  dk.sfp16_tn_bias_res_128x128      = load_fn(dk.mod, "sm120_sfp16_tn_128x128x32_s2_bias_res", 33024);
  dk.tn_geo_fwd_w2_nb3_ps16_mx      = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_w2_nb3_ps16_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_fwd_w2_nb7_ps16_mx      = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_w2_nb7_ps16_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_fwd_w2_nb9_ps16_mx      = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_w2_nb9_ps16_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_fwd_w2_nb11_ps16_mx     = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_w2_nb11_ps16_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_fwd_w2_nb23_ps16_mx     = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_w2_nb23_ps16_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_nb3_q3_mx         = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_nb3_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_nb7_q3_mx         = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_nb7_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_nb9_q3_mx         = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_nb9_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_nb11_q3_mx        = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_nb11_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_b2_w2_nb23_q3_mx        = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_w2_nb23_q3_mxfp8", kSmem_64x256_2gemm);
  dk.tn_geo_fwd_dyn_f32             = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_dyn_f32", kSmem_64x256x16_s2);
  dk.tn_geo_fwd_dyn_p16             = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_dyn_p16", kSmem_64x256x16_s2);
  dk.tn_geo_fwd_dyn_ps16            = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_dyn_ps16", kSmem_64x256x16_s2);
  dk.tn_geo_fwd_dyn_ps16_mx         = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_dyn_ps16_mxfp8", kSmem_64x256_mxfp8);
  dk.tn_geo_fwd_dyn_ps16_h16_mx     = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_fwd_dyn_ps16_h16_mxfp8", kSmem_64x256_mxfp8);
  dk.tn_geo_b2_q3_uh16_mx           = load_fn(dk.mod, "sm120_tn_64x256x16_s2_geo_b2_q3_uh16_mxfp8", kSmem_64x256_mxfp8);
  dk.geo_init_packN_sfp16_gemm      = load_fn(dk.mod, "sm120_geo_init_packN_sfp16_gemm", kSmem_64x256x32_f16_s2);
  dk.geo_init_packN_sfp16_gemm_mx   = load_fn(dk.mod, "sm120_geo_init_packN_sfp16_gemm_mxfp8", kSmem_64x256x32_f16_s2);
  dk.geo_init_packN_gemm            = load_fn(dk.mod, "sm120_geo_init_packN_gemm", kSmem_64x256x16_s2);
  dk.geo_init_packN_gemm_mx         = load_fn(dk.mod, "sm120_geo_init_packN_gemm_mxfp8", kSmem_64x256x16_s2);
  CU_CHECK(cuModuleGetFunction(&dk.cast_dy_colsum_mxfp8, dk.mod, "sm120_cast_dy_colsum_mxfp8"));
  dk.loaded.store(true, std::memory_order_release);
  return dk;
}

inline at::Tensor ensure_tma_2d_f32(const at::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.dim() == 2,
              "Expected 2D CUDA float32 tensor");
  const int64_t row_elems = (t.size(0) == 1) ? t.size(1) : t.stride(0);
  const bool ok = (t.stride(1) == 1)
      && ((row_elems * 4) % 16 == 0)
      && ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0);
  if (ok) return t;
  auto c = t.contiguous();
  const int64_t c_row_elems = (c.size(0) == 1) ? c.size(1) : c.stride(0);
  if (((c_row_elems * 4) % 16 == 0) && ((reinterpret_cast<uintptr_t>(c.data_ptr()) & 15u) == 0)) return c;
  return c.clone(at::MemoryFormat::Contiguous);
}

inline at::Tensor ensure_contig_2d_f32(const at::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.dim() == 2,
              "Expected 2D CUDA float32 tensor");
  if (t.is_contiguous() && ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0)) return t;
  auto c = t.contiguous();
  return ((reinterpret_cast<uintptr_t>(c.data_ptr()) & 15u) == 0) ? c : c.clone(at::MemoryFormat::Contiguous);
}

inline bool silu_tensors_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (a.device() != b.device()) return false;
  const auto span_bytes = [](const at::Tensor& t) -> std::pair<uintptr_t, uintptr_t> {
    uintptr_t lo = reinterpret_cast<uintptr_t>(t.data_ptr());
    int64_t min_off = 0, max_off = 0;
    const int64_t es = static_cast<int64_t>(t.element_size());
    for (int64_t d = 0; d < t.dim(); ++d) {
      int64_t sz = t.size(d);
      int64_t st = t.stride(d);
      if (sz > 1) {
        int64_t ext = (sz - 1) * st;
        if (ext >= 0) max_off += ext;
        else min_off += ext;
      }
    }
    uintptr_t start = static_cast<uintptr_t>(static_cast<intptr_t>(lo) + min_off * es);
    uintptr_t end = static_cast<uintptr_t>(static_cast<intptr_t>(lo) + (max_off + 1) * es);
    return {start, end};
  };
  auto [a0, a1] = span_bytes(a);
  auto [b0, b1] = span_bytes(b);
  return (a0 < b1) && (b0 < a1);
}

inline CUtensorMap make_tmap_2d_f32(
    const at::Tensor& t, uint32_t box_c, uint32_t box_r, CUtensorMapSwizzle swizzle) {
  CUtensorMap tmap{};
  uint64_t gdim[2] = {static_cast<uint64_t>(t.size(1)), static_cast<uint64_t>(t.size(0))};
  uint64_t row_elems = (t.size(0) == 1) ? static_cast<uint64_t>(t.size(1)) : static_cast<uint64_t>(t.stride(0));
  uint64_t gstr[1] = {row_elems * sizeof(float)};
  uint32_t bdim[2] = {box_c, box_r};
  uint32_t estr[2] = {1, 1};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      2,
      t.data_ptr(),
      gdim,
      gstr,
      bdim,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

CUtensorMap make_tmap_2d_f16(const at::Tensor& t, uint32_t box_c, uint32_t box_r, CUtensorMapSwizzle swizzle) {
  CUtensorMap tmap{};
  const uint64_t row_elems = (t.size(0) == 1) ? static_cast<uint64_t>(t.size(1)) : static_cast<uint64_t>(t.stride(0));
  uint64_t gdim[2] = {static_cast<uint64_t>(t.size(1)), static_cast<uint64_t>(t.size(0))};
  uint64_t gstr[1] = {row_elems * sizeof(uint16_t)};
  uint32_t bdim[2] = {box_c, box_r};
  uint32_t estr[2] = {1, 1};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
      2,
      t.data_ptr(),
      gdim,
      gstr,
      bdim,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

// =============================================================================
// 1. REV Fwd-1: TN GEMM + Bias + Exact FP32 SiLU + Dual Output (p_f32, h_f32, h_bf16)
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor> tn_bias_silu_fwd_dual_op(
    const at::Tensor& a_in,
    const at::Tensor& b_in,
    const at::Tensor& bias_in) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  auto bias = bias_in.is_contiguous() ? bias_in : bias_in.contiguous();
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && bias.dim() == 1 && bias.size(0) == N);
  TORCH_CHECK(N % 128 == 0 && K % 32 == 0, "tn_bias_silu_fwd_dual requires N%128==0, K%32==0");

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_out = at::empty({M, N}, a.options());
  auto h_out = at::empty({M, N}, a.options());
  auto h_bf16 = at::empty({M, N}, a.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(p_out, h_out, h_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tb = make_tmap_2d_f32(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B);

  void* pp = p_out.data_ptr();
  void* ph = h_out.data_ptr();
  void* pb = h_bf16.data_ptr();
  void* pbias = bias.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &pp, &ph, &pb, &pbias, &Mi, &Ni, &Ki};
  uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
  CU_CHECK(cuLaunchKernel(dk.tn_bias_silu_128x128x32, gx, 1, 1, 256, 1, 1, kSmem_128x128x32_s3, stream, args, nullptr));
  return std::make_tuple(p_out, h_out, h_bf16);
}

// =============================================================================
// 2. REV Fwd-2 & B2-from-B1-2: TN GEMM + Optional Bias + Residual Add
// =============================================================================
at::Tensor tn_bias_residual_op(
    const at::Tensor& a_in,
    const at::Tensor& b_in,
    const c10::optional<at::Tensor>& bias_opt,
    const at::Tensor& res_in) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  auto res = ensure_contig_2d_f32(res_in);
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && res.size(0) == M && res.size(1) == N);
  TORCH_CHECK(N % 256 == 0 && K % 16 == 0, "tn_bias_residual requires N%256==0, K%16==0");

  at::Tensor bias;
  void* pbias = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    bias = bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous();
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N);
    pbias = bias.data_ptr();
  }

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto y_out = at::empty({M, N}, a.options());
  if (M == 0) return y_out;

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(a, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(b, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);

  void* py = y_out.data_ptr();
  void* pres = res.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &py, &pbias, &pres, &Mi, &Ni, &Ki};
  uint32_t gx = static_cast<uint32_t>(((M + 63) / 64) * (N / 256));
  CU_CHECK(cuLaunchKernel(dk.tn_bias_res_64x256x16, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  return y_out;
}

// =============================================================================
// 3. REV & GEO B2-from-B1: TN GEMM (+ opt strided u_p_init) + SiLU B2 Dual (+ opt in-loop a_bf16)
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> tn_silu_b2_dual_op(
    const at::Tensor& a_in,
    const at::Tensor& b_in,
    const at::Tensor& p_in,
    const at::Tensor& dh_in,
    const c10::optional<at::Tensor>& up_init_opt,
    bool save_a_bf16) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  auto p = ensure_contig_2d_f32(p_in);
  auto dh = ensure_contig_2d_f32(dh_in);
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && p.size(0) == M && p.size(1) == N && dh.size(0) == M && dh.size(1) == N);
  TORCH_CHECK(N % 128 == 0 && K % 16 == 0);

  at::Tensor up_init;
  void* pup_init = nullptr;
  int up_stride_f4 = 0;
  if (up_init_opt.has_value() && up_init_opt->defined()) {
    const auto& u = *up_init_opt;
    TORCH_CHECK(u.is_cuda() && u.scalar_type() == at::kFloat && u.dim() == 2 && u.size(0) == M && u.size(1) == N);
    bool strided_ok = (u.stride(1) == 1) && (u.stride(0) % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(u.data_ptr()) & 15u) == 0);
    up_init = strided_ok ? u : u.contiguous();
    pup_init = up_init.data_ptr();
    up_stride_f4 = static_cast<int>(up_init.stride(0) / 4);
  }

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto uh_f32 = at::empty({M, N}, a.options());
  auto uh_bf16 = at::empty({M, N}, a.options().dtype(at::kBFloat16));
  auto dp_b1 = at::empty({M, N}, a.options());
  c10::optional<at::Tensor> a_bf16_opt = c10::nullopt;
  void* pa_bf16 = nullptr;
  if (save_a_bf16) {
    a_bf16_opt = at::empty({M, K}, a.options().dtype(at::kBFloat16));
    pa_bf16 = a_bf16_opt->data_ptr();
  }
  if (M == 0) return std::make_tuple(uh_f32, uh_bf16, dp_b1, a_bf16_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* puh = uh_f32.data_ptr();
  void* pdp = dp_b1.data_ptr();
  void* puhb = uh_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pdh = dh.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);

  if (N == 256 || pup_init != nullptr || save_a_bf16) {
    TORCH_CHECK(N % 256 == 0);
    CUtensorMap ta = make_tmap_2d_f32(a, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(b, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &puh, &pdp, &puhb, &pp, &pdh, &pup_init, &up_stride_f4, &pa_bf16, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 63) / 64) * (N / 256));
    CU_CHECK(cuLaunchKernel(dk.tn_geo_b2_64x256x16, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(a, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(b, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &puh, &pdp, &puhb, &pp, &pdh, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.tn_silu_b2_128x128x16, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(uh_f32, uh_bf16, dp_b1, a_bf16_opt);
}

// =============================================================================
// 4. GEO Block Fwd: TN GEMM + Strided p_init_detached + SiLU + Dual + in-loop msg_bf16
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> tn_geo_add_silu_fwd_op(
    const at::Tensor& msg_in,
    const at::Tensor& w0_msg_in,
    const at::Tensor& p_init_detached_in,
    int64_t block_idx) {
  auto msg = ensure_tma_2d_f32(msg_in);
  auto w0 = ensure_tma_2d_f32(w0_msg_in);
  auto p_init = ensure_contig_2d_f32(p_init_detached_in);
  const auto dev_obj = msg.device();
  TORCH_CHECK(w0.device() == dev_obj && p_init.device() == dev_obj,
              "tn_geo_add_silu_fwd: all inputs must be on same CUDA device");
  const int64_t M = msg.size(0), K = msg.size(1), N = w0.size(0);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(M >= 0 && M <= kMaxInt - 64 && K > 0 && K <= kMaxInt && N > 0 && N <= kMaxInt,
              "tn_geo_add_silu_fwd: dimensions out of int32 range");
  TORCH_CHECK(w0.size(1) == K && (N % 256 == 0) && (K % 16 == 0));
  TORCH_CHECK(p_init.size(0) == M && p_init.size(1) > 0 && p_init.size(1) <= kMaxInt && (p_init.size(1) % N == 0));
  const int64_t n_blocks = p_init.size(1) / N;
  TORCH_CHECK(block_idx >= 0 && block_idx < n_blocks);
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= kMaxInt, "tn_geo_add_silu_fwd: grid.x exceeds int32 range");

  const int dev = msg.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f32 = at::empty({M, N}, msg.options());
  auto h_f32 = at::empty({M, N}, msg.options());
  auto h_bf16 = at::empty({M, N}, msg.options().dtype(at::kBFloat16));
  auto msg_bf16 = at::empty({M, K}, msg.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(p_f32, h_f32, h_bf16, msg_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(msg, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(w0, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);

  void* pp = p_f32.data_ptr();
  void* ph = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  void* pinit = p_init.data_ptr();
  void* pmb = msg_bf16.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  uint32_t gx = static_cast<uint32_t>(gx64);
  if (N == 256 && K == 256 && n_blocks == 15) {
    int bidx = static_cast<int>(block_idx);
    void* args[] = {&ta, &tb, &pp, &ph, &phb, &pinit, &bidx, &pmb, &Mi, &Ni, &Ki};
    CU_CHECK(cuLaunchKernel(dk.tn_geo_fwd_64x256x16, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    int stride_f4 = static_cast<int>(p_init.size(1) / 4);
    int col_off_f4 = static_cast<int>(block_idx * (N / 4));
    void* args[] = {&ta, &tb, &pp, &ph, &phb, &pinit, &stride_f4, &col_off_f4, &pmb, &Mi, &Ni, &Ki};
    CU_CHECK(cuLaunchKernel(dk.tn_geo_fwd_dyn_f32, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  }
  return std::make_tuple(p_f32, h_f32, h_bf16, msg_bf16);
}

// =============================================================================
// 5. REV & GEO B1: NN GEMM + SiLU B1 + in-loop dy_bf16 save
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> nn_silu_b1_save_op(
    const at::Tensor& dy_in,
    const at::Tensor& w_in,
    const at::Tensor& p_in) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w = ensure_tma_2d_f32(w_in);
  auto p = ensure_contig_2d_f32(p_in);
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N);
  TORCH_CHECK(N % 128 == 0 && K % 16 == 0);

  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dh_f32 = at::empty({M, N}, dy.options());
  auto dp_f32 = at::empty({M, N}, dy.options());
  auto dp_bf16 = at::empty({M, N}, dy.options().dtype(at::kBFloat16));
  auto dy_bf16 = at::empty({M, K}, dy.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(dh_f32, dp_f32, dp_bf16, dy_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdh = dh_f32.data_ptr();
  void* pdp = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);

  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdp, &pdpb, &pp, &pdyb, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_64x256x16, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdp, &pdpb, &pp, &pdyb, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_128x128x16, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dh_f32, dp_f32, dp_bf16, dy_bf16);
}

// =============================================================================
// 6. REV & GEO B2-from-Fwd: NN GEMM + SiLU B1 + Prior Accum + Dual + optional db1
// =============================================================================
std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>> nn_silu_bwd_accum_dual_op(
    const at::Tensor& dy_in,
    const at::Tensor& w_in,
    const at::Tensor& p_in,
    const c10::optional<at::Tensor>& prior_opt,
    bool compute_db) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w = ensure_tma_2d_f32(w_in);
  auto p = ensure_contig_2d_f32(p_in);
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N);
  TORCH_CHECK(N % 128 == 0 && K % 16 == 0);

  at::Tensor prior;
  void* pprior = nullptr;
  if (prior_opt.has_value() && prior_opt->defined()) {
    prior = ensure_contig_2d_f32(*prior_opt);
    TORCH_CHECK(prior.size(0) == M && prior.size(1) == N);
    pprior = prior.data_ptr();
  }

  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dp_f32 = at::empty({M, N}, dy.options());
  auto dp_bf16 = at::empty({M, N}, dy.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db_opt = c10::nullopt;
  void* pdb = nullptr;
  if (compute_db) {
    db_opt = at::zeros({N}, dy.options());
    pdb = db_opt->data_ptr();
  }
  if (M == 0) return std::make_tuple(dp_f32, dp_bf16, db_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdp = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pp = p.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);

  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdb, &pdpb, &pp, &pprior, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CU_CHECK(cuLaunchKernel(dk.nn_silu_bwdacc_64x256x16, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdb, &pdpb, &pp, &pprior, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.nn_silu_bwdacc_128x128x16, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dp_f32, dp_bf16, db_opt);
}

// =============================================================================
// 7. Plain NN TMA TF32 GEMM (beats cuBLAS on [E,512]@[512,512]!)
// =============================================================================
at::Tensor nn_gemm_f32_op(const at::Tensor& a_in, const at::Tensor& b_in) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  TORCH_CHECK(b.size(0) == K && N % 128 == 0 && K % 16 == 0);

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto out = at::empty({M, N}, a.options());
  if (M == 0) return out;

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(a, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(b, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
  void* po = out.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &po, &Mi, &Ni, &Ki};
  uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
  CU_CHECK(cuLaunchKernel(dk.nn_plain_128x128x16, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  return out;
}

// =============================================================================
// 8. GEO Init B1 & B2-from-Fwd: Fused 15-Slice Pack + BF16 + db0 + [E,3840]@[3840,256] GEMM
// =============================================================================
std::tuple<c10::optional<at::Tensor>, at::Tensor, c10::optional<at::Tensor>> geo_init_pack15_gemm_op(
    const c10::List<c10::optional<at::Tensor>>& dp_list,
    const at::Tensor& w_init_in,
    int64_t rows,
    bool needs_init,
    bool compute_db0) {
  TORCH_CHECK(dp_list.size() == 15, "Expected 15 dp tensors");
  auto w_init = ensure_tma_2d_f32(w_init_in);
  TORCH_CHECK(w_init.size(0) == 3840 && w_init.size(1) == 256);

  const int dev = w_init.get_device();
  c10::cuda::CUDAGuard guard(dev);
  TORCH_CHECK(rows >= 0 && rows <= static_cast<int64_t>(std::numeric_limits<int>::max()) - 64,
              "geo_init_pack15_gemm: rows out of int32 range");

  // Keep any materialized contiguous copies alive through launch; validate before rows == 0 return.
  std::vector<at::Tensor> keep_alive;
  keep_alive.reserve(15);
  GeoPtr15 ptrs{};
  for (int i = 0; i < 15; ++i) {
    c10::optional<at::Tensor> opt = dp_list[i];
    if (opt.has_value() && opt->defined()) {
      auto t = ensure_contig_2d_f32(*opt);
      TORCH_CHECK(t.device() == w_init.device() && t.size(0) == rows && t.size(1) == 256,
                  "geo_init_pack15_gemm: dp_list[", i, "] must be [", rows, ", 256] on same CUDA device");
      ptrs.p[i] = t.data_ptr<float>();
      keep_alive.push_back(std::move(t));
    } else {
      ptrs.p[i] = nullptr;
    }
  }

  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) {
    d_init_opt = at::empty({rows, 256}, w_init.options());
    pd_init = d_init_opt->data_ptr();
  }
  auto dp_all_bf16 = at::empty({rows, 3840}, w_init.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) {
    db0_opt = at::zeros({3840}, w_init.options());
    pdb0 = db0_opt->data_ptr();
  }
  if (rows == 0) return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f32(w_init, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pbf16 = dp_all_bf16.data_ptr();
  int Mi = static_cast<int>(rows);
  void* args[] = {&ptrs, &tw, &pd_init, &pbf16, &pdb0, &Mi};
  uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_pack15_gemm, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);
}


// =============================================================================
// QUANTIZED (FP16 / SFP16-E8M0-G32) REV & GEO OPS
// =============================================================================
std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor> tn_bias_silu_fwd_dual_q_op(
    const at::Tensor& a_in, const at::Tensor& b_in, const at::Tensor& bias_in, int64_t p_mode) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  auto bias = bias_in.is_contiguous() ? bias_in : bias_in.contiguous();
  TORCH_CHECK(p_mode == 1 || p_mode == 2);
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && bias.size(0) == N && N % 128 == 0 && K % 32 == 0);
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  c10::optional<at::Tensor> ps_opt = c10::nullopt;
  void* pps = nullptr;
  if (p_mode == 2) {
    auto ps = at::empty({M, N / 32}, a.options().dtype(at::kByte));
    pps = ps.data_ptr();
    ps_opt = std::move(ps);
  }
  auto h_f32 = at::empty({M, N}, a.options());
  auto h_bf16 = at::empty({M, N}, a.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(p_f16, ps_opt, h_f32, h_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tb = make_tmap_2d_f32(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pp = p_f16.data_ptr();
  void* ph = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  void* pbias = bias.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &pp, &pps, &ph, &phb, &pbias, &Mi, &Ni, &Ki};
  uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
  CUfunction fn = (p_mode == 1) ? dk.tn_bias_silu_p16 : dk.tn_bias_silu_ps16;
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_128x128x32_s3, stream, args, nullptr));
  return std::make_tuple(p_f16, ps_opt, h_f32, h_bf16);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor> tn_geo_add_silu_fwd_q_op(
    const at::Tensor& msg_in, const at::Tensor& w0_msg_in, const at::Tensor& p_init_detached_in,
    int64_t block_idx, int64_t p_mode) {
  auto msg = ensure_tma_2d_f32(msg_in);
  auto w0 = ensure_tma_2d_f32(w0_msg_in);
  auto p_init = ensure_contig_2d_f32(p_init_detached_in);
  const auto dev_obj = msg.device();
  TORCH_CHECK(w0.device() == dev_obj && p_init.device() == dev_obj,
              "tn_geo_add_silu_fwd_q: all inputs must be on same CUDA device");
  TORCH_CHECK(p_mode == 1 || p_mode == 2);
  const int64_t M = msg.size(0), K = msg.size(1), N = w0.size(0);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(M >= 0 && M <= kMaxInt - 64 && K > 0 && K <= kMaxInt && N > 0 && N <= kMaxInt,
              "tn_geo_add_silu_fwd_q: dimensions out of int32 range");
  TORCH_CHECK(w0.size(1) == K && (N % 256 == 0) && (K % 16 == 0));
  TORCH_CHECK(p_init.size(0) == M && p_init.size(1) > 0 && p_init.size(1) <= kMaxInt && (p_init.size(1) % N == 0));
  const int64_t n_blocks = p_init.size(1) / N;
  TORCH_CHECK(block_idx >= 0 && block_idx < n_blocks);
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= kMaxInt, "tn_geo_add_silu_fwd_q: grid.x exceeds int32 range");
  const int dev = msg.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f16 = at::empty({M, N}, msg.options().dtype(at::kHalf));
  c10::optional<at::Tensor> ps_opt = c10::nullopt;
  void* pps = nullptr;
  if (p_mode == 2) {
    auto ps = at::empty({M, N / 32}, msg.options().dtype(at::kByte));
    pps = ps.data_ptr();
    ps_opt = std::move(ps);
  }
  auto h_f32 = at::empty({M, N}, msg.options());
  auto h_bf16 = at::empty({M, N}, msg.options().dtype(at::kBFloat16));
  auto msg_bf16 = at::empty({M, K}, msg.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(p_f16, ps_opt, h_f32, h_bf16, msg_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(msg, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(w0, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  void* pp = p_f16.data_ptr();
  void* ph = h_f32.data_ptr();
  void* phb = h_bf16.data_ptr();
  void* pinit = p_init.data_ptr();
  void* pmb = msg_bf16.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  uint32_t gx = static_cast<uint32_t>(gx64);
  if (N == 256 && K == 256 && n_blocks == 15) {
    int bidx = static_cast<int>(block_idx);
    void* args[] = {&ta, &tb, &pp, &pps, &ph, &phb, &pinit, &bidx, &pmb, &Mi, &Ni, &Ki};
    CUfunction fn = (p_mode == 1) ? dk.tn_geo_fwd_p16 : dk.tn_geo_fwd_ps16;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    int stride_f4 = static_cast<int>(p_init.size(1) / 4);
    int col_off_f4 = static_cast<int>(block_idx * (N / 4));
    void* args[] = {&ta, &tb, &pp, &pps, &ph, &phb, &pinit, &stride_f4, &col_off_f4, &pmb, &Mi, &Ni, &Ki};
    CUfunction fn = (p_mode == 1) ? dk.tn_geo_fwd_dyn_p16 : dk.tn_geo_fwd_dyn_ps16;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  }
  return std::make_tuple(p_f16, ps_opt, h_f32, h_bf16, msg_bf16);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor> nn_silu_b1_save_q_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const c10::optional<at::Tensor>& p_scale,
    int64_t p_mode, int64_t dh_mode) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w = ensure_tma_2d_f32(w_in);
  auto p = p_in.is_contiguous() ? p_in : p_in.contiguous();
  TORCH_CHECK((p_mode == 1 && dh_mode == 0) || (p_mode == 2 && dh_mode == 2));
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && N % 128 == 0 && K % 16 == 0);
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dh_out = at::empty({M, N}, dy.options().dtype(dh_mode == 2 ? at::kHalf : at::kFloat));
  c10::optional<at::Tensor> dhs_opt = c10::nullopt;
  void* pdhs = nullptr;
  if (dh_mode == 2) {
    auto dhs = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
    pdhs = dhs.data_ptr();
    dhs_opt = std::move(dhs);
  }
  auto dp_f32 = at::empty({M, N}, dy.options());
  auto dp_bf16 = at::empty({M, N}, dy.options().dtype(at::kBFloat16));
  auto dy_bf16 = at::empty({M, K}, dy.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(dh_out, dhs_opt, dp_f32, dp_bf16, dy_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdh = dh_out.data_ptr();
  void* pdp = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pps = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  void* pdyb = dy_bf16.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdpb, &pp, &pps, &pdyb, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CUfunction fn = (p_mode == 1) ? dk.nn_silu_b1_64_q1 : dk.nn_silu_b1_64_q2;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdpb, &pp, &pps, &pdyb, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CUfunction fn = (p_mode == 1) ? dk.nn_silu_b1_128_q1 : dk.nn_silu_b1_128_q2;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dh_out, dhs_opt, dp_f32, dp_bf16, dy_bf16);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>> tn_silu_b2_dual_q_op(
    const at::Tensor& a_in, const at::Tensor& b_in,
    const at::Tensor& p_in, const c10::optional<at::Tensor>& p_scale,
    const at::Tensor& dh_in, const c10::optional<at::Tensor>& dh_scale,
    const c10::optional<at::Tensor>& up_init_opt, bool save_a_bf16,
    int64_t p_mode, int64_t dh_mode, int64_t dp_mode) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  auto p = p_in.is_contiguous() ? p_in : p_in.contiguous();
  auto dh = dh_in.is_contiguous() ? dh_in : dh_in.contiguous();
  int qid = (p_mode == 1 && dh_mode == 0 && dp_mode == 0) ? 1
          : ((p_mode == 2 && dh_mode == 2 && dp_mode == 0) ? 2
          : ((p_mode == 2 && dh_mode == 2 && dp_mode == 2) ? 3 : 0));
  TORCH_CHECK(qid > 0);
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && p.size(0) == M && p.size(1) == N && dh.size(0) == M && dh.size(1) == N);
  TORCH_CHECK(N % 128 == 0 && K % 16 == 0);

  at::Tensor up_init;
  void* pup_init = nullptr;
  int up_stride_f4 = 0;
  if (up_init_opt.has_value() && up_init_opt->defined()) {
    const auto& u = *up_init_opt;
    bool strided_ok = (u.stride(1) == 1) && (u.stride(0) % 4 == 0) && ((reinterpret_cast<uintptr_t>(u.data_ptr()) & 15u) == 0);
    up_init = strided_ok ? u : u.contiguous();
    pup_init = up_init.data_ptr();
    up_stride_f4 = static_cast<int>(up_init.stride(0) / 4);
  }
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto uh_f32 = at::empty({M, N}, a.options());
  auto uh_bf16 = at::empty({M, N}, a.options().dtype(at::kBFloat16));
  auto dp_b1 = at::empty({M, N}, a.options().dtype(dp_mode == 2 ? at::kHalf : at::kFloat));
  c10::optional<at::Tensor> dps_opt = c10::nullopt;
  void* pdps = nullptr;
  if (dp_mode == 2) {
    auto dps = at::empty({M, N / 32}, a.options().dtype(at::kByte));
    pdps = dps.data_ptr();
    dps_opt = std::move(dps);
  }
  c10::optional<at::Tensor> a_bf16_opt = c10::nullopt;
  void* pa_bf16 = nullptr;
  if (save_a_bf16) {
    a_bf16_opt = at::empty({M, K}, a.options().dtype(at::kBFloat16));
    pa_bf16 = a_bf16_opt->data_ptr();
  }
  if (M == 0) return std::make_tuple(uh_f32, uh_bf16, dp_b1, dps_opt, a_bf16_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* puh = uh_f32.data_ptr();
  void* pdp = dp_b1.data_ptr();
  void* puhb = uh_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pps = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  void* pdh = dh.data_ptr();
  void* pdhs = (dh_scale.has_value() && dh_scale->defined()) ? dh_scale->data_ptr() : nullptr;
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);

  if (p_mode == 2) {
    TORCH_CHECK(pps != nullptr && p_scale->is_cuda() && p_scale->is_contiguous() && p_scale->scalar_type() == at::kByte
                && p_scale->dim() == 2 && p_scale->size(0) == M && p_scale->size(1) == N / 32,
                "tn_silu_b2_dual_q: valid contiguous CUDA uint8 p_scale [M, N/32] required for p_mode==2");
  }
  if (dh_mode == 2) {
    TORCH_CHECK(pdhs != nullptr && dh_scale->is_cuda() && dh_scale->is_contiguous() && dh_scale->scalar_type() == at::kByte
                && dh_scale->dim() == 2 && dh_scale->size(0) == M && dh_scale->size(1) == N / 32,
                "tn_silu_b2_dual_q: valid contiguous CUDA uint8 dh_scale [M, N/32] required for dh_mode==2");
  }
  if (N == 256 || pup_init != nullptr || save_a_bf16) {
    TORCH_CHECK(N % 256 == 0, "tn_silu_b2_dual_q: 256-col kernel requires N % 256 == 0, got N=", N);
    CUtensorMap ta = make_tmap_2d_f32(a, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(b, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &puh, &pdp, &pdps, &puhb, &pp, &pps, &pdh, &pdhs, &pup_init, &up_stride_f4, &pa_bf16, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 63) / 64) * (N / 256));
    CUfunction fn = (qid == 1) ? dk.tn_geo_b2_64_q1 : ((qid == 2) ? dk.tn_geo_b2_64_q2 : dk.tn_geo_b2_64_q3);
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(a, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(b, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &puh, &pdp, &pdps, &puhb, &pp, &pps, &pdh, &pdhs, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CUfunction fn = (qid == 1) ? dk.tn_silu_b2_128_q1 : ((qid == 2) ? dk.tn_silu_b2_128_q2 : dk.tn_silu_b2_128_q3);
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(uh_f32, uh_bf16, dp_b1, dps_opt, a_bf16_opt);
}

std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>> nn_silu_bwd_accum_dual_q_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const c10::optional<at::Tensor>& p_scale,
    const c10::optional<at::Tensor>& prior_opt, const c10::optional<at::Tensor>& prior_scale,
    bool compute_db, int64_t p_mode, int64_t prior_mode) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w = ensure_tma_2d_f32(w_in);
  auto p = p_in.is_contiguous() ? p_in : p_in.contiguous();
  int qid = (p_mode == 1 && prior_mode == 0) ? 1
          : ((p_mode == 2 && prior_mode == 0) ? 2
          : ((p_mode == 2 && prior_mode == 2) ? 3 : 0));
  TORCH_CHECK(qid > 0);
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && N % 128 == 0 && K % 16 == 0);

  at::Tensor prior;
  void* pprior = nullptr;
  void* ppriors = nullptr;
  if (prior_opt.has_value() && prior_opt->defined()) {
    prior = prior_opt->is_contiguous() ? *prior_opt : prior_opt->contiguous();
    pprior = prior.data_ptr();
    if (prior_scale.has_value() && prior_scale->defined()) ppriors = prior_scale->data_ptr();
  }
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dp_f32 = at::empty({M, N}, dy.options());
  auto dp_bf16 = at::empty({M, N}, dy.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db_opt = c10::nullopt;
  void* pdb = nullptr;
  if (compute_db) {
    db_opt = at::zeros({N}, dy.options());
    pdb = db_opt->data_ptr();
  }
  if (M == 0) return std::make_tuple(dp_f32, dp_bf16, db_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdp = dp_f32.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pps = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdb, &pdpb, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CUfunction fn = (qid == 1) ? dk.nn_silu_acc_64_q1 : ((qid == 2) ? dk.nn_silu_acc_64_q2 : dk.nn_silu_acc_64_q3);
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdb, &pdpb, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CUfunction fn = (qid == 1) ? dk.nn_silu_acc_128_q1 : ((qid == 2) ? dk.nn_silu_acc_128_q2 : dk.nn_silu_acc_128_q3);
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dp_f32, dp_bf16, db_opt);
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> nn_silu_b1_save_q_dp16_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w = ensure_tma_2d_f32(w_in);
  auto p = p_in.is_contiguous() ? p_in : p_in.contiguous();
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  TORCH_CHECK(p.scalar_type() == at::kHalf && ps.scalar_type() == at::kByte);
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && ps.size(0) == M && ps.size(1) == N / 32);
  TORCH_CHECK(N % 128 == 0 && K % 16 == 0);

  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dh_f16 = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dh_scale = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_f16 = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dp_scale = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_bf16 = at::empty({M, N}, dy.options().dtype(at::kBFloat16));
  auto dy_bf16 = at::empty({M, K}, dy.options().dtype(at::kBFloat16));
  if (M == 0) return std::make_tuple(dh_f16, dh_scale, dp_f16, dp_scale, dp_bf16, dy_bf16);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdh = dh_f16.data_ptr();
  void* pdhs = dh_scale.data_ptr();
  void* pdp = dp_f16.data_ptr();
  void* pdps = dp_scale.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pps = ps.data_ptr();
  void* pdyb = dy_bf16.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdps, &pdpb, &pp, &pps, &pdyb, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_64_q2_dp16, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdps, &pdpb, &pp, &pps, &pdyb, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_128_q2_dp16, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dh_f16, dh_scale, dp_f16, dp_scale, dp_bf16, dy_bf16);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> nn_silu_bwd_accum_dual_q_dp16_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const c10::optional<at::Tensor>& prior_opt, const c10::optional<at::Tensor>& prior_scale_opt,
    bool compute_db, int64_t prior_mode) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w = ensure_tma_2d_f32(w_in);
  TORCH_CHECK(w.device() == dy.device() && p_in.is_cuda() && p_in.device() == dy.device() &&
              p_scale_in.is_cuda() && p_scale_in.device() == dy.device(),
              "nn_silu_bwd_accum_dual_q_dp16: all operands must be on the same CUDA device");
  auto p = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 15u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  TORCH_CHECK(p.scalar_type() == at::kHalf && ps.scalar_type() == at::kByte && p.dim() == 2 && ps.dim() == 2);
  TORCH_CHECK(prior_mode == 0 || prior_mode == 2);
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && ps.size(0) == M && ps.size(1) == N / 32);
  TORCH_CHECK(N % 128 == 0 && K % 16 == 0);

  at::Tensor prior, prior_sc;
  void* pprior = nullptr;
  void* ppriors = nullptr;
  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  const bool has_prior_sc = prior_scale_opt.has_value() && prior_scale_opt->defined();
  if (has_prior) {
    TORCH_CHECK(prior_opt->is_cuda() && prior_opt->device() == dy.device() &&
                prior_opt->dim() == 2 && prior_opt->size(0) == M && prior_opt->size(1) == N,
                "nn_silu_bwd_accum_dual_q_dp16: invalid prior shape/device");
    prior = prior_opt->is_contiguous() ? *prior_opt : prior_opt->contiguous();
    if ((reinterpret_cast<uintptr_t>(prior.data_ptr()) & 15u) != 0) prior = prior.clone(at::MemoryFormat::Contiguous);
    if (prior_mode == 2) {
      TORCH_CHECK(prior.scalar_type() == at::kHalf, "nn_silu_bwd_accum_dual_q_dp16: prior_mode=2 requires float16 prior");
      TORCH_CHECK(has_prior_sc, "nn_silu_bwd_accum_dual_q_dp16: prior_mode=2 requires prior_scale");
      TORCH_CHECK(prior_scale_opt->is_cuda() && prior_scale_opt->device() == dy.device() &&
                  prior_scale_opt->scalar_type() == at::kByte && prior_scale_opt->dim() == 2 &&
                  prior_scale_opt->size(0) == M && prior_scale_opt->size(1) == N / 32,
                  "nn_silu_bwd_accum_dual_q_dp16: invalid prior_scale");
      prior_sc = prior_scale_opt->is_contiguous() ? *prior_scale_opt : prior_scale_opt->contiguous();
      ppriors = prior_sc.data_ptr();
    } else {
      TORCH_CHECK(prior.scalar_type() == at::kFloat, "nn_silu_bwd_accum_dual_q_dp16: prior_mode=0 requires float32 prior");
      TORCH_CHECK(!has_prior_sc, "nn_silu_bwd_accum_dual_q_dp16: prior_mode=0 does not accept prior_scale");
    }
    pprior = prior.data_ptr();
  } else {
    TORCH_CHECK(!has_prior_sc, "nn_silu_bwd_accum_dual_q_dp16: prior_scale provided without prior");
  }
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dp_f16 = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dp_scale = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_bf16 = at::empty({M, N}, dy.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db_opt = c10::nullopt;
  void* pdb = nullptr;
  if (compute_db) {
    db_opt = at::zeros({N}, dy.options());
    pdb = db_opt->data_ptr();
  }
  if (M == 0) return std::make_tuple(dp_f16, dp_scale, dp_bf16, db_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdp = dp_f16.data_ptr();
  void* pdps = dp_scale.data_ptr();
  void* pdpb = dp_bf16.data_ptr();
  void* pp = p.data_ptr();
  void* pps = ps.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdps, &pdb, &pdpb, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CUfunction fn = (prior_mode == 2) ? dk.nn_silu_acc_64_q3_dp16 : dk.nn_silu_acc_64_q2_dp16;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdps, &pdb, &pdpb, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CUfunction fn = (prior_mode == 2) ? dk.nn_silu_acc_128_q3_dp16 : dk.nn_silu_acc_128_q2_dp16;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dp_f16, dp_scale, dp_bf16, db_opt);
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, c10::optional<at::Tensor>> geo_init_pack15_sfp16_gemm_op(
    const c10::List<c10::optional<at::Tensor>>& dp_f16_list,
    const c10::List<c10::optional<at::Tensor>>& dp_scale_list,
    const at::Tensor& w_init_f16_in,
    int64_t rows,
    bool needs_init,
    bool compute_db0) {
  TORCH_CHECK(dp_f16_list.size() == 15 && dp_scale_list.size() == 15, "Expected 15 dp_f16 & dp_scale tensors");
  TORCH_CHECK(w_init_f16_in.is_cuda() && w_init_f16_in.scalar_type() == at::kHalf && w_init_f16_in.dim() == 2);
  auto w_init_f16 = w_init_f16_in.is_contiguous() ? w_init_f16_in : w_init_f16_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w_init_f16.data_ptr()) & 15u) != 0) w_init_f16 = w_init_f16.clone(at::MemoryFormat::Contiguous);
  TORCH_CHECK(w_init_f16.size(0) == 3840 && w_init_f16.size(1) == 256);

  const int dev = w_init_f16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto f32_opts = w_init_f16.options().dtype(at::kFloat);

  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) {
    d_init_opt = at::empty({rows, 256}, f32_opts);
    pd_init = d_init_opt->data_ptr();
  }
  auto dp_all_bf16 = at::empty({rows, 3840}, w_init_f16.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) {
    db0_opt = at::zeros({3840}, f32_opts);
    pdb0 = db0_opt->data_ptr();
  }
  if (rows == 0) return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);

  std::vector<at::Tensor> keep_alive;
  keep_alive.reserve(30);
  GeoSfp16Ptr15 ptrs{};
  for (int i = 0; i < 15; ++i) {
    c10::optional<at::Tensor> dopt = dp_f16_list[i];
    c10::optional<at::Tensor> sopt = dp_scale_list[i];
    if (dopt.has_value() && dopt->defined()) {
      TORCH_CHECK(sopt.has_value() && sopt->defined(), "Missing dp_scale for block ", i);
      TORCH_CHECK(dopt->is_cuda() && dopt->device() == w_init_f16.device() &&
                  sopt->is_cuda() && sopt->device() == w_init_f16.device(),
                  "geo_init_pack15_sfp16_gemm: block ", i, " must be on same CUDA device as w_init_f16");
      auto d = dopt->is_contiguous() ? *dopt : dopt->contiguous();
      if ((reinterpret_cast<uintptr_t>(d.data_ptr()) & 15u) != 0) d = d.clone(at::MemoryFormat::Contiguous);
      auto s = sopt->is_contiguous() ? *sopt : sopt->contiguous();
      TORCH_CHECK(d.dim() == 2 && s.dim() == 2 && d.scalar_type() == at::kHalf && s.scalar_type() == at::kByte);
      TORCH_CHECK(d.size(0) == rows && d.size(1) == 256 && s.size(0) == rows && s.size(1) == 8);
      ptrs.data[i] = d.data_ptr();
      ptrs.scale[i] = s.data_ptr<uint8_t>();
      keep_alive.push_back(std::move(d));
      keep_alive.push_back(std::move(s));
    } else {
      ptrs.data[i] = nullptr;
      ptrs.scale[i] = nullptr;
    }
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f16(w_init_f16, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pbf16 = dp_all_bf16.data_ptr();
  int Mi = static_cast<int>(rows);
  void* args[] = {&ptrs, &tw, &pd_init, &pbf16, &pdb0, &Mi};
  uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_pack15_sfp16_gemm, gx, 1, 1, 256, 1, 1, kSmem_64x256x32_f16_s2, stream, args, nullptr));
  return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);
}

// =============================================================================
// MXFP8-Emitting Rev-MLP & Geo-G SiLU Ops
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> tn_bias_silu_fwd_dual_ps16_mxfp8_op(
    const at::Tensor& a_in, const at::Tensor& b_in, const at::Tensor& bias_in) {
  auto a = ensure_tma_2d_f32(a_in);
  auto b = ensure_tma_2d_f32(b_in);
  const auto dev_obj = a.device();
  TORCH_CHECK(b.device() == dev_obj && bias_in.is_cuda() && bias_in.device() == dev_obj,
              "tn_bias_silu_fwd_dual_ps16_mxfp8: all inputs must be on same CUDA device");
  TORCH_CHECK(bias_in.scalar_type() == at::kFloat && bias_in.dim() == 1,
              "tn_bias_silu_fwd_dual_ps16_mxfp8: bias must be 1D float32");
  auto bias = bias_in.is_contiguous() ? bias_in : bias_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(bias.data_ptr()) & 15u) != 0) bias = bias.clone(at::MemoryFormat::Contiguous);
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(N > 0 && K > 0 && b.size(1) == K && bias.size(0) == N && N % 128 == 0 && K % 32 == 0,
              "tn_bias_silu_fwd_dual_ps16_mxfp8: invalid shapes");
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto p_out = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto p_sc  = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  auto h_f32 = at::empty({M, N}, a.options());
  auto h_fp8 = at::empty({Mp / 64, N, 64}, a.options().dtype(at::kByte));
  auto h_sf  = at::empty({Mp / 32, N}, a.options().dtype(at::kByte));
  if (M == 0) return {p_out, p_sc, h_f32, h_fp8, h_sf};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tb = make_tmap_2d_f32(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pp = p_out.data_ptr(); void* pps = p_sc.data_ptr();
  void* ph = h_f32.data_ptr(); void* phf = h_fp8.data_ptr(); void* phs = h_sf.data_ptr();
  void* pb = bias.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &pp, &pps, &ph, &phf, &phs, &pb, &Mi, &Ni, &Ki};
  uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
  CU_CHECK(cuLaunchKernel(dk.tn_bias_silu_ps16_mx, gx, 1, 1, 256, 1, 1, kSmem_128x128x32_s3, stream, args, nullptr));
  return {p_out, p_sc, h_f32, h_fp8, h_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> tn_geo_add_silu_fwd_ps16_mxfp8_op(
    const at::Tensor& msg_in, const at::Tensor& w0_in, const at::Tensor& p_init_in, int64_t block_idx) {
  auto msg = ensure_tma_2d_f32(msg_in);
  auto w0  = ensure_tma_2d_f32(w0_in);
  auto p_init = ensure_contig_2d_f32(p_init_in);
  const auto dev_obj = msg.device();
  TORCH_CHECK(w0.device() == dev_obj && p_init.device() == dev_obj,
              "tn_geo_add_silu_fwd_ps16_mxfp8: all inputs must be on same CUDA device");
  const int64_t M = msg.size(0), K = msg.size(1), N = w0.size(0);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(M >= 0 && M <= kMaxInt - 64 && K > 0 && K <= kMaxInt && N > 0 && N <= kMaxInt,
              "tn_geo_add_silu_fwd_ps16_mxfp8: dimensions out of int32 range");
  TORCH_CHECK(w0.size(1) == K && (N % 256 == 0) && (K % 16 == 0),
              "tn_geo_add_silu_fwd_ps16_mxfp8: requires N%256==0, K%16==0");
  TORCH_CHECK(p_init.size(0) == M && p_init.size(1) > 0 && p_init.size(1) <= kMaxInt && (p_init.size(1) % N == 0),
              "tn_geo_add_silu_fwd_ps16_mxfp8: p_init must be [M, n_blocks*N] within int32 width");
  const int64_t n_blocks = p_init.size(1) / N;
  TORCH_CHECK(block_idx >= 0 && block_idx < n_blocks,
              "tn_geo_add_silu_fwd_ps16_mxfp8: block_idx out of range");
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= kMaxInt, "tn_geo_add_silu_fwd_ps16_mxfp8: grid.x exceeds int32 range");
  const int dev = msg.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto p_out   = at::empty({M, N}, msg.options().dtype(at::kHalf));
  auto p_sc    = at::empty({M, N / 32}, msg.options().dtype(at::kByte));
  auto h_f32   = at::empty({M, N}, msg.options());
  auto h_fp8   = at::empty({Mp / 64, N, 64}, msg.options().dtype(at::kByte));
  auto h_sf    = at::empty({Mp / 32, N}, msg.options().dtype(at::kByte));
  auto msg_fp8 = at::empty({Mp / 64, K, 64}, msg.options().dtype(at::kByte));
  auto msg_sf  = at::empty({Mp / 32, K}, msg.options().dtype(at::kByte));
  if (M == 0) return {p_out, p_sc, h_f32, h_fp8, h_sf, msg_fp8, msg_sf};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(msg, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(w0, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  void* pp = p_out.data_ptr(); void* pps = p_sc.data_ptr();
  void* ph = h_f32.data_ptr(); void* phf = h_fp8.data_ptr(); void* phs = h_sf.data_ptr();
  void* ppi = p_init.data_ptr();
  void* pmf = msg_fp8.data_ptr(); void* pms = msg_sf.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  uint32_t gx = static_cast<uint32_t>(((M + 63) / 64) * (N / 256));
  if (N == 256 && K == 256 && n_blocks == 15) {
    int bi = static_cast<int>(block_idx);
    void* args[] = {&ta, &tb, &pp, &pps, &ph, &phf, &phs, &ppi, &bi, &pmf, &pms, &Mi, &Ni, &Ki};
    CU_CHECK(cuLaunchKernel(dk.tn_geo_fwd_ps16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  } else {
    int stride_f4 = static_cast<int>(p_init.size(1) / 4);
    int col_off_f4 = static_cast<int>(block_idx * (N / 4));
    void* args[] = {&ta, &tb, &pp, &pps, &ph, &phf, &phs, &ppi, &stride_f4, &col_off_f4, &pmf, &pms, &Mi, &Ni, &Ki};
    CU_CHECK(cuLaunchKernel(dk.tn_geo_fwd_dyn_ps16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  }
  return {p_out, p_sc, h_f32, h_fp8, h_sf, msg_fp8, msg_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> nn_silu_b1_save_q2_mxfp8_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w  = ensure_tma_2d_f32(w_in);
  const auto dev_obj = dy.device();
  TORCH_CHECK(w.device() == dev_obj && p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj,
              "nn_silu_b1_save_q2_mxfp8: all inputs must be on same CUDA device");
  auto p  = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(p.scalar_type() == at::kHalf && p.dim() == 2 &&
              ps.scalar_type() == at::kByte && ps.dim() == 2,
              "nn_silu_b1_save_q2_mxfp8: expected fp16 p and uint8 p_scale");
  TORCH_CHECK(N > 0 && K > 0 && w.size(0) == K && p.size(0) == M && p.size(1) == N &&
              ps.size(0) == M && ps.size(1) == N / 32 && N % 128 == 0 && K % 16 == 0,
              "nn_silu_b1_save_q2_mxfp8: invalid shapes");
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto dh_out = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dh_sc  = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_f32 = at::empty({M, N}, dy.options());
  auto dp_fp8 = at::empty({Mp / 64, N, 64}, dy.options().dtype(at::kByte));
  auto dp_sf  = at::empty({Mp / 32, N}, dy.options().dtype(at::kByte));
  auto dy_fp8 = at::empty({Mp / 64, K, 64}, dy.options().dtype(at::kByte));
  auto dy_sf  = at::empty({Mp / 32, K}, dy.options().dtype(at::kByte));
  if (M == 0) return {dh_out, dh_sc, dp_f32, dp_fp8, dp_sf, dy_fp8, dy_sf};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdh = dh_out.data_ptr(); void* pdhs = dh_sc.data_ptr();
  void* pdp = dp_f32.data_ptr(); void* pdpf = dp_fp8.data_ptr(); void* pdps = dp_sf.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdyf = dy_fp8.data_ptr(); void* pdys = dy_sf.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdpf, &pdps, &pp, &pps, &pdyf, &pdys, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_64_q2_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdpf, &pdps, &pp, &pps, &pdyf, &pdys, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_128_q2_mx, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return {dh_out, dh_sc, dp_f32, dp_fp8, dp_sf, dy_fp8, dy_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
tn_silu_b2_dual_q_mxfp8_op(
    const at::Tensor& a_in, const at::Tensor& b_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const at::Tensor& dh_in, const at::Tensor& dh_scale_in,
    const c10::optional<at::Tensor>& up_init_opt, bool save_a_mx, int64_t dp_mode) {
  auto a  = ensure_tma_2d_f32(a_in);
  auto b  = ensure_tma_2d_f32(b_in);
  const auto dev_obj = a.device();
  TORCH_CHECK(b.device() == dev_obj && p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj &&
              dh_in.is_cuda() && dh_in.device() == dev_obj &&
              dh_scale_in.is_cuda() && dh_scale_in.device() == dev_obj,
              "tn_silu_b2_dual_q_mxfp8: all inputs must be on same CUDA device");
  auto p  = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  auto dh = dh_in.is_contiguous() ? dh_in : dh_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(dh.data_ptr()) & 7u) != 0) dh = dh.clone(at::MemoryFormat::Contiguous);
  auto dhs = dh_scale_in.is_contiguous() ? dh_scale_in : dh_scale_in.contiguous();
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(p.scalar_type() == at::kHalf && p.dim() == 2 &&
              ps.scalar_type() == at::kByte && ps.dim() == 2 &&
              dh.scalar_type() == at::kHalf && dh.dim() == 2 &&
              dhs.scalar_type() == at::kByte && dhs.dim() == 2,
              "tn_silu_b2_dual_q_mxfp8: expected fp16 p/dh and uint8 p_scale/dh_scale");
  TORCH_CHECK(N > 0 && K > 0 && b.size(1) == K && N % 128 == 0 && K % 16 == 0 &&
              p.size(0) == M && p.size(1) == N && ps.size(0) == M && ps.size(1) == N / 32 &&
              dh.size(0) == M && dh.size(1) == N && dhs.size(0) == M && dhs.size(1) == N / 32 &&
              (dp_mode == 0 || dp_mode == 2),
              "tn_silu_b2_dual_q_mxfp8: invalid shapes or dp_mode");
  const bool has_up_init = up_init_opt.has_value() && up_init_opt->defined();
  const bool use_64x256 = (N == 256 || has_up_init || save_a_mx);
  if (use_64x256) {
    TORCH_CHECK(N % 256 == 0,
                "tn_silu_b2_dual_q_mxfp8: 64x256 path (up_init or save_a_mx) requires N % 256 == 0, got N=", N);
  } else {
    TORCH_CHECK(dp_mode == 2, "128x128 mxfp8 silu_b2 requires dp_mode==2");
  }
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto uh_f32 = at::empty({M, N}, a.options());
  auto uh_fp8 = at::empty({Mp / 64, N, 64}, a.options().dtype(at::kByte));
  auto uh_sf  = at::empty({Mp / 32, N}, a.options().dtype(at::kByte));
  at::Tensor dp_b1;
  c10::optional<at::Tensor> dps_opt = c10::nullopt;
  void* pdps = nullptr;
  if (dp_mode == 2) {
    dp_b1 = at::empty({M, N}, a.options().dtype(at::kHalf));
    auto ds = at::empty({M, N / 32}, a.options().dtype(at::kByte));
    pdps = ds.data_ptr();
    dps_opt = ds;
  } else {
    dp_b1 = at::empty({M, N}, a.options());
  }
  c10::optional<at::Tensor> af_opt = c10::nullopt, as_opt = c10::nullopt;
  void* paf = nullptr; void* pas = nullptr;
  if (save_a_mx) {
    auto af = at::empty({Mp / 64, K, 64}, a.options().dtype(at::kByte));
    auto asf = at::empty({Mp / 32, K}, a.options().dtype(at::kByte));
    paf = af.data_ptr(); pas = asf.data_ptr();
    af_opt = af; as_opt = asf;
  }
  if (M == 0) return {uh_f32, uh_fp8, uh_sf, dp_b1, dps_opt, af_opt, as_opt};

  void* pup_init = nullptr;
  int up_stride_f4 = 0;
  at::Tensor up_hold;
  if (has_up_init) {
    TORCH_CHECK(up_init_opt->is_cuda() && up_init_opt->device() == dev_obj &&
                up_init_opt->scalar_type() == at::kFloat && up_init_opt->dim() == 2 &&
                up_init_opt->size(0) == M && up_init_opt->size(1) == N,
                "tn_silu_b2_dual_q_mxfp8: up_init must be CUDA fp32 [M, N] on same device");
    const bool up_ok = (up_init_opt->stride(1) == 1) && ((up_init_opt->stride(0) % 4) == 0) &&
                       ((reinterpret_cast<uintptr_t>(up_init_opt->data_ptr()) & 15u) == 0);
    up_hold = up_ok ? *up_init_opt : ensure_contig_2d_f32(*up_init_opt);
    pup_init = up_hold.data_ptr();
    up_stride_f4 = static_cast<int>(up_hold.stride(0) / 4);
  }
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* puh = uh_f32.data_ptr(); void* puhf = uh_fp8.data_ptr(); void* puhs = uh_sf.data_ptr();
  void* pdp = dp_b1.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdh = dh.data_ptr(); void* pdhs = dhs.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256 || pup_init != nullptr || save_a_mx) {
    CUtensorMap ta = make_tmap_2d_f32(a, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(b, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &puh, &pdp, &pdps, &puhf, &puhs, &pp, &pps, &pdh, &pdhs, &pup_init, &up_stride_f4, &paf, &pas, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 63) / 64) * (N / 256));
    CUfunction fn = (dp_mode == 2) ? dk.tn_geo_b2_64_q3_mx : dk.tn_geo_b2_64_q2_mx;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  } else {
    TORCH_CHECK(dp_mode == 2, "128x128 mxfp8 silu_b2 requires dp_mode==2");
    CUtensorMap ta = make_tmap_2d_f32(a, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(b, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &puh, &pdp, &pdps, &puhf, &puhs, &pp, &pps, &pdh, &pdhs, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.tn_silu_b2_128_q3_mx, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return {uh_f32, uh_fp8, uh_sf, dp_b1, dps_opt, af_opt, as_opt};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> nn_silu_bwd_accum_dual_q_mxfp8_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const c10::optional<at::Tensor>& prior_opt, const c10::optional<at::Tensor>& prior_scale,
    bool compute_db, int64_t prior_mode) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w  = ensure_tma_2d_f32(w_in);
  const auto dev_obj = dy.device();
  TORCH_CHECK(w.device() == dev_obj && p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj,
              "nn_silu_bwd_accum_dual_q_mxfp8: all inputs must be on same CUDA device");
  auto p  = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(p.scalar_type() == at::kHalf && p.dim() == 2 &&
              ps.scalar_type() == at::kByte && ps.dim() == 2,
              "nn_silu_bwd_accum_dual_q_mxfp8: expected fp16 p and uint8 p_scale");
  TORCH_CHECK(N > 0 && K > 0 && w.size(0) == K && p.size(0) == M && p.size(1) == N &&
              ps.size(0) == M && ps.size(1) == N / 32 && N % 128 == 0 && K % 16 == 0 &&
              (prior_mode == 0 || prior_mode == 2),
              "nn_silu_bwd_accum_dual_q_mxfp8: invalid shapes or prior_mode");
  at::Tensor prior, prior_s_hold;
  void* pprior = nullptr; void* ppriors = nullptr;
  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  const bool has_prior_s = prior_scale.has_value() && prior_scale->defined();
  TORCH_CHECK(!has_prior_s || has_prior, "nn_silu_bwd_accum_dual_q_mxfp8: prior_scale passed without prior");
  if (has_prior) {
    TORCH_CHECK(prior_opt->is_cuda() && prior_opt->device() == dev_obj && prior_opt->dim() == 2 &&
                prior_opt->size(0) == M && prior_opt->size(1) == N,
                "nn_silu_bwd_accum_dual_q_mxfp8: invalid prior shape/device");
    prior = prior_opt->is_contiguous() ? *prior_opt : prior_opt->contiguous();
    if (prior_mode == 2) {
      TORCH_CHECK(prior.scalar_type() == at::kHalf && has_prior_s &&
                  prior_scale->is_cuda() && prior_scale->device() == dev_obj &&
                  prior_scale->scalar_type() == at::kByte && prior_scale->dim() == 2 &&
                  prior_scale->size(0) == M && prior_scale->size(1) == N / 32,
                  "nn_silu_bwd_accum_dual_q_mxfp8: prior_mode=2 requires fp16 prior + uint8 [M, N/32] prior_scale");
      if ((reinterpret_cast<uintptr_t>(prior.data_ptr()) & 7u) != 0) prior = prior.clone(at::MemoryFormat::Contiguous);
      prior_s_hold = prior_scale->is_contiguous() ? *prior_scale : prior_scale->contiguous();
      ppriors = prior_s_hold.data_ptr();
    } else {
      TORCH_CHECK(prior.scalar_type() == at::kFloat && !has_prior_s,
                  "nn_silu_bwd_accum_dual_q_mxfp8: prior_mode=0 requires fp32 prior and no prior_scale");
      if ((reinterpret_cast<uintptr_t>(prior.data_ptr()) & 15u) != 0) prior = prior.clone(at::MemoryFormat::Contiguous);
    }
    pprior = prior.data_ptr();
  }
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto dp_f32 = at::empty({M, N}, dy.options());
  auto dp_fp8 = at::empty({Mp / 64, N, 64}, dy.options().dtype(at::kByte));
  auto dp_sf  = at::empty({Mp / 32, N}, dy.options().dtype(at::kByte));
  c10::optional<at::Tensor> db_opt = c10::nullopt;
  void* pdb = nullptr;
  if (compute_db) { db_opt = at::zeros({N}, dy.options()); pdb = db_opt->data_ptr(); }
  if (M == 0) return {dp_f32, dp_fp8, dp_sf, db_opt};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdp = dp_f32.data_ptr(); void* pdpf = dp_fp8.data_ptr(); void* pdps = dp_sf.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdb, &pdpf, &pdps, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CUfunction fn = (prior_mode == 2) ? dk.nn_silu_acc_64_q3_mx : dk.nn_silu_acc_64_q2_mx;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  } else {
    TORCH_CHECK(prior_mode == 2, "128x128 mxfp8 silu_acc requires prior_mode==2");
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdb, &pdpf, &pdps, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.nn_silu_acc_128_q3_mx, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return {dp_f32, dp_fp8, dp_sf, db_opt};
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, at::Tensor, c10::optional<at::Tensor>> geo_init_pack15_gemm_mxfp8_op(
    const c10::List<c10::optional<at::Tensor>>& dp_list,
    const at::Tensor& w_init_in, int64_t rows, bool needs_init, bool compute_db0) {
  TORCH_CHECK(dp_list.size() == 15);
  auto w_init = ensure_tma_2d_f32(w_init_in);
  TORCH_CHECK(w_init.size(0) == 3840 && w_init.size(1) == 256);
  const int dev = w_init.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (rows + 63) & ~63LL;
  std::vector<at::Tensor> holds;
  holds.reserve(15);
  GeoPtr15 ptrs{};
  TORCH_CHECK(rows >= 0, "geo_init_pack15_gemm_mxfp8: rows must be >= 0");
  for (int i = 0; i < 15; ++i) {
    c10::optional<at::Tensor> item = dp_list.get(i);
    if (item.has_value() && item->defined()) {
      auto c = ensure_contig_2d_f32(*item);
      TORCH_CHECK(c.get_device() == dev && c.size(0) == rows && c.size(1) == 256,
                  "geo_init_pack15_gemm_mxfp8: dp_list[", i, "] must be [", rows, ", 256] on same CUDA device");
      ptrs.p[i] = c.data_ptr<float>();
      holds.push_back(std::move(c));
    } else {
      ptrs.p[i] = nullptr;
    }
  }
  auto dp_all_fp8 = at::empty({Mp / 64, 3840, 64}, w_init.options().dtype(at::kByte));
  auto dp_all_sf  = at::empty({Mp / 32, 3840}, w_init.options().dtype(at::kByte));
  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) { auto di = at::empty({rows, 256}, w_init.options()); pd_init = di.data_ptr(); d_init_opt = di; }
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) { auto db0 = at::zeros({3840}, w_init.options()); pdb0 = db0.data_ptr(); db0_opt = db0; }
  if (rows == 0) return {d_init_opt, dp_all_fp8, dp_all_sf, db0_opt};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f32(w_init, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pdf = dp_all_fp8.data_ptr(); void* pds = dp_all_sf.data_ptr();
  int Mi = static_cast<int>(rows);
  void* args[] = {&ptrs, &tw, &pd_init, &pdf, &pds, &pdb0, &Mi};
  uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_pack15_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  return {d_init_opt, dp_all_fp8, dp_all_sf, db0_opt};
}


// =============================================================================
// Unified SFP16-dp16 + Direct-MXFP8 SiLU Ops
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> nn_silu_b1_save_q_dp16_mxfp8_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w  = ensure_tma_2d_f32(w_in);
  const auto dev_obj = dy.device();
  TORCH_CHECK(w.device() == dev_obj && p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj,
              "nn_silu_b1_save_q_dp16_mxfp8: all inputs must be on same CUDA device");
  auto p  = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(p.scalar_type() == at::kHalf && ps.scalar_type() == at::kByte);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && ps.size(0) == M && ps.size(1) == N / 32);
  TORCH_CHECK((N % 128 == 0) && (K % 16 == 0));

  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f16 = dy.options().dtype(at::kHalf);
  auto opts_u8  = dy.options().dtype(at::kByte);
  auto dh_out   = at::empty({M, N}, opts_f16);
  auto dh_sc    = at::empty({M, N / 32}, opts_u8);
  auto dp_f16   = at::empty({M, N}, opts_f16);
  auto dp_sc    = at::empty({M, N / 32}, opts_u8);
  auto dp_fp8   = at::empty({Mp / 64, N, 64}, opts_u8);
  auto dp_sf    = at::empty({Mp / 32, N}, opts_u8);
  auto dy_fp8   = at::empty({Mp / 64, K, 64}, opts_u8);
  auto dy_sf    = at::empty({Mp / 32, K}, opts_u8);
  if (M == 0) return std::make_tuple(dh_out, dh_sc, dp_f16, dp_sc, dp_fp8, dp_sf, dy_fp8, dy_sf);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdh = dh_out.data_ptr(); void* pdhs = dh_sc.data_ptr();
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* pdpf = dp_fp8.data_ptr(); void* pdpsf = dp_sf.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdyf = dy_fp8.data_ptr(); void* pdysf = dy_sf.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdps, &pdpf, &pdpsf, &pp, &pps, &pdyf, &pdysf, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_64_q2_dp16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdps, &pdpf, &pdpsf, &pp, &pps, &pdyf, &pdysf, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CU_CHECK(cuLaunchKernel(dk.nn_silu_b1_128_q2_dp16_mx, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dh_out, dh_sc, dp_f16, dp_sc, dp_fp8, dp_sf, dy_fp8, dy_sf);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> nn_silu_bwd_accum_dual_q_dp16_mxfp8_op(
    const at::Tensor& dy_in, const at::Tensor& w_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const c10::optional<at::Tensor>& prior_opt,
    const c10::optional<at::Tensor>& prior_scale_opt,
    bool compute_db, int64_t prior_mode) {
  auto dy = ensure_tma_2d_f32(dy_in);
  auto w  = ensure_tma_2d_f32(w_in);
  const auto dev_obj = dy.device();
  TORCH_CHECK(w.device() == dev_obj && p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj);
  auto p  = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(p.scalar_type() == at::kHalf && ps.scalar_type() == at::kByte);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && ps.size(0) == M && ps.size(1) == N / 32);
  TORCH_CHECK((N % 128 == 0) && (K % 16 == 0) && (prior_mode == 0 || prior_mode == 2));

  at::Tensor prior_t, prior_s_t;
  const void* pprior = nullptr;
  const uint8_t* ppriors = nullptr;
  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  const bool has_prior_s = prior_scale_opt.has_value() && prior_scale_opt->defined();
  TORCH_CHECK(!has_prior_s || has_prior, "prior_scale passed without prior");
  if (has_prior) {
    TORCH_CHECK(prior_opt->is_cuda() && prior_opt->device() == dev_obj && prior_opt->dim() == 2 &&
                prior_opt->size(0) == M && prior_opt->size(1) == N);
    prior_t = prior_opt->is_contiguous() ? *prior_opt : prior_opt->contiguous();
    if (prior_mode == 2) {
      TORCH_CHECK(prior_t.scalar_type() == at::kHalf && has_prior_s &&
                  prior_scale_opt->is_cuda() && prior_scale_opt->device() == dev_obj &&
                  prior_scale_opt->scalar_type() == at::kByte && prior_scale_opt->dim() == 2 &&
                  prior_scale_opt->size(0) == M && prior_scale_opt->size(1) == N / 32);
      if ((reinterpret_cast<uintptr_t>(prior_t.data_ptr()) & 7u) != 0) prior_t = prior_t.clone(at::MemoryFormat::Contiguous);
      prior_s_t = prior_scale_opt->is_contiguous() ? *prior_scale_opt : prior_scale_opt->contiguous();
      ppriors = prior_s_t.data_ptr<uint8_t>();
    } else {
      TORCH_CHECK(prior_t.scalar_type() == at::kFloat && !has_prior_s);
      if ((reinterpret_cast<uintptr_t>(prior_t.data_ptr()) & 15u) != 0) prior_t = prior_t.clone(at::MemoryFormat::Contiguous);
    }
    pprior = prior_t.data_ptr();
  }

  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto opts_f16 = dy.options().dtype(at::kHalf);
  auto opts_u8  = dy.options().dtype(at::kByte);
  auto dp_f16   = at::empty({M, N}, opts_f16);
  auto dp_sc    = at::empty({M, N / 32}, opts_u8);
  auto dp_fp8   = at::empty({Mp / 64, N, 64}, opts_u8);
  auto dp_sf    = at::empty({Mp / 32, N}, opts_u8);
  c10::optional<at::Tensor> db_opt = c10::nullopt;
  void* pdb = nullptr;
  if (compute_db) {
    db_opt = at::zeros({N}, dy.options());
    pdb = db_opt->data_ptr();
  }
  if (M == 0) return std::make_tuple(dp_f16, dp_sc, dp_fp8, dp_sf, db_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* pdpf = dp_fp8.data_ptr(); void* pdpsf = dp_sf.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  if (N == 256) {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdps, &pdb, &pdpf, &pdpsf, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
    CUfunction fn = (prior_mode == 2) ? dk.nn_silu_acc_64_q3_dp16_mx : dk.nn_silu_acc_64_q2_dp16_mx;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  } else {
    CUtensorMap ta = make_tmap_2d_f32(dy, 16, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f32(w, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
    void* args[] = {&ta, &tb, &pdp, &pdps, &pdb, &pdpf, &pdpsf, &pp, &pps, &pprior, &ppriors, &Mi, &Ni, &Ki};
    uint32_t gx = static_cast<uint32_t>(((M + 127) / 128) * (N / 128));
    CUfunction fn = (prior_mode == 2) ? dk.nn_silu_acc_128_q3_dp16_mx : dk.nn_silu_acc_128_q2_dp16_mx;
    CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_128x128x16_s3, stream, args, nullptr));
  }
  return std::make_tuple(dp_f16, dp_sc, dp_fp8, dp_sf, db_opt);
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, at::Tensor, c10::optional<at::Tensor>> geo_init_pack15_sfp16_gemm_mxfp8_op(
    const c10::List<c10::optional<at::Tensor>>& dp_f16_list,
    const c10::List<c10::optional<at::Tensor>>& dp_scale_list,
    const at::Tensor& w_init_f16_in,
    int64_t rows,
    bool needs_init,
    bool compute_db0) {
  TORCH_CHECK(dp_f16_list.size() == 15 && dp_scale_list.size() == 15, "Expected 15 dp_f16 & dp_scale tensors");
  TORCH_CHECK(w_init_f16_in.is_cuda() && w_init_f16_in.scalar_type() == at::kHalf && w_init_f16_in.dim() == 2);
  auto w_init_f16 = w_init_f16_in.is_contiguous() ? w_init_f16_in : w_init_f16_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w_init_f16.data_ptr()) & 15u) != 0) w_init_f16 = w_init_f16.clone(at::MemoryFormat::Contiguous);
  TORCH_CHECK(w_init_f16.size(0) == 3840 && w_init_f16.size(1) == 256);

  const int dev = w_init_f16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (rows + 63) & ~63LL;
  auto f32_opts = w_init_f16.options().dtype(at::kFloat);
  auto u8_opts  = w_init_f16.options().dtype(at::kByte);

  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) {
    d_init_opt = at::empty({rows, 256}, f32_opts);
    pd_init = d_init_opt->data_ptr();
  }
  auto dp_all_fp8 = at::empty({Mp / 64, 3840, 64}, u8_opts);
  auto dp_all_sf  = at::empty({Mp / 32, 3840}, u8_opts);
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) {
    db0_opt = at::zeros({3840}, f32_opts);
    pdb0 = db0_opt->data_ptr();
  }
  if (rows == 0) return std::make_tuple(d_init_opt, dp_all_fp8, dp_all_sf, db0_opt);

  std::vector<at::Tensor> keep_alive;
  keep_alive.reserve(30);
  GeoSfp16Ptr15 ptrs{};
  for (int i = 0; i < 15; ++i) {
    c10::optional<at::Tensor> dopt = dp_f16_list[i];
    c10::optional<at::Tensor> sopt = dp_scale_list[i];
    if (dopt.has_value() && dopt->defined()) {
      TORCH_CHECK(sopt.has_value() && sopt->defined(), "Missing dp_scale for block ", i);
      TORCH_CHECK(dopt->is_cuda() && dopt->device() == w_init_f16.device() &&
                  sopt->is_cuda() && sopt->device() == w_init_f16.device(),
                  "geo_init_pack15_sfp16_gemm_mxfp8: block ", i, " must be on same CUDA device as w_init_f16");
      auto d = dopt->is_contiguous() ? *dopt : dopt->contiguous();
      if ((reinterpret_cast<uintptr_t>(d.data_ptr()) & 15u) != 0) d = d.clone(at::MemoryFormat::Contiguous);
      auto s = sopt->is_contiguous() ? *sopt : sopt->contiguous();
      TORCH_CHECK(d.dim() == 2 && s.dim() == 2 && d.scalar_type() == at::kHalf && s.scalar_type() == at::kByte);
      TORCH_CHECK(d.size(0) == rows && d.size(1) == 256 && s.size(0) == rows && s.size(1) == 8);
      ptrs.data[i] = d.data_ptr();
      ptrs.scale[i] = s.data_ptr<uint8_t>();
      keep_alive.push_back(std::move(d));
      keep_alive.push_back(std::move(s));
    } else {
      ptrs.data[i] = nullptr;
      ptrs.scale[i] = nullptr;
    }
  }

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f16(w_init_f16, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pfp8 = dp_all_fp8.data_ptr();
  void* psf  = dp_all_sf.data_ptr();
  int Mi = static_cast<int>(rows);
  void* args[] = {&ptrs, &tw, &pd_init, &pfp8, &psf, &pdb0, &Mi};
  uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_pack15_sfp16_gemm_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256x32_f16_s2, stream, args, nullptr));
  return std::make_tuple(d_init_opt, dp_all_fp8, dp_all_sf, db0_opt);
}


//  Fused 2-GEMM Geo-G Fwd (msg@w0^T + p_init -> silu -> h@w1^T + b1) + MXFP8(h, msg)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
tn_geo_add_silu_w2_fwd_ps16_mxfp8_op(
    const at::Tensor& msg_in, const at::Tensor& w0_in,
    const at::Tensor& p_init_in, int64_t block_idx,
    const at::Tensor& w1_in, const c10::optional<at::Tensor>& b1_opt) {
  auto msg = ensure_tma_2d_f32(msg_in);
  auto w0  = ensure_tma_2d_f32(w0_in);
  TORCH_CHECK(w1_in.is_cuda() && w1_in.scalar_type() == at::kHalf && w1_in.dim() == 2,
              "tn_geo_add_silu_w2_fwd_ps16_mxfp8: w1 must be CUDA float16 [256, 256]");
  auto w1  = w1_in.is_contiguous() ? w1_in : w1_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w1.data_ptr()) & 15u) != 0) w1 = w1.clone(at::MemoryFormat::Contiguous);
  auto p_init = ensure_contig_2d_f32(p_init_in);
  const auto dev_obj = msg.device();
  TORCH_CHECK(w0.device() == dev_obj && w1.device() == dev_obj && p_init.device() == dev_obj,
              "tn_geo_add_silu_w2_fwd_ps16_mxfp8: all inputs must be on same CUDA device");
  const int64_t M = msg.size(0);
  TORCH_CHECK(M >= 0 && M <= static_cast<int64_t>(std::numeric_limits<int>::max()) - 64,
              "tn_geo_add_silu_w2_fwd_ps16_mxfp8: M exceeds int32 range, got ", M);
  TORCH_CHECK(msg.size(1) == 256 && w0.size(0) == 256 && w0.size(1) == 256 &&
              w1.size(0) == 256 && w1.size(1) == 256,
              "tn_geo_add_silu_w2_fwd_ps16_mxfp8: expected msg[M,256], w0[256,256], w1[256,256]");
  TORCH_CHECK(p_init.size(0) == M && p_init.size(1) > 0 &&
              p_init.size(1) <= static_cast<int64_t>(std::numeric_limits<int>::max()) &&
              (p_init.size(1) % 256 == 0),
              "tn_geo_add_silu_w2_fwd_ps16_mxfp8: p_init must be [M, n_blocks*256] within int32 width, got [", p_init.size(0), ", ", p_init.size(1), "]");
  const int64_t n_blocks = p_init.size(1) / 256;
  TORCH_CHECK(block_idx >= 0 && block_idx < n_blocks,
              "tn_geo_add_silu_w2_fwd_ps16_mxfp8: block_idx must be in [0, ", n_blocks, "), got ", block_idx);

  at::Tensor b1;
  void* pb1 = nullptr;
  if (b1_opt.has_value() && b1_opt->defined()) {
    TORCH_CHECK(b1_opt->is_cuda() && b1_opt->device() == dev_obj &&
                b1_opt->scalar_type() == at::kFloat && b1_opt->dim() == 1 && b1_opt->size(0) == 256,
                "tn_geo_add_silu_w2_fwd_ps16_mxfp8: b1 must be CUDA float32 [256]");
    b1 = b1_opt->is_contiguous() ? *b1_opt : b1_opt->contiguous();
    if ((reinterpret_cast<uintptr_t>(b1.data_ptr()) & 15u) != 0) b1 = b1.clone(at::MemoryFormat::Contiguous);
    pb1 = b1.data_ptr();
  }

  const int dev = msg.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto p_out   = at::empty({M, 256}, msg.options().dtype(at::kHalf));
  auto p_sc    = at::empty({M, 8}, msg.options().dtype(at::kByte));
  auto y_out   = at::empty({M, 256}, msg.options());
  auto h_fp8   = at::empty({Mp / 64, 256, 64}, msg.options().dtype(at::kByte));
  auto h_sf    = at::empty({Mp / 32, 256}, msg.options().dtype(at::kByte));
  auto msg_fp8 = at::empty({Mp / 64, 256, 64}, msg.options().dtype(at::kByte));
  auto msg_sf  = at::empty({Mp / 32, 256}, msg.options().dtype(at::kByte));
  if (M == 0) return {p_out, p_sc, y_out, h_fp8, h_sf, msg_fp8, msg_sf};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta  = make_tmap_2d_f32(msg, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tw0 = make_tmap_2d_f32(w0, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tw1 = make_tmap_2d_f16(w1, 16, 256, CU_TENSOR_MAP_SWIZZLE_NONE);
  Geo2GemmParams prm{};
  prm.s1_out = p_out.data_ptr();
  prm.s1_scale = p_sc.data_ptr<uint8_t>();
  prm.y_out = y_out.data_ptr<float>();
  prm.b1_opt = static_cast<const float*>(pb1);
  prm.h_fp8 = h_fp8.data_ptr<uint8_t>();
  prm.h_sf = h_sf.data_ptr<uint8_t>();
  prm.a_fp8_opt = msg_fp8.data_ptr<uint8_t>();
  prm.a_sf_opt = msg_sf.data_ptr<uint8_t>();
  prm.aux2 = p_init.data_ptr<float>() + static_cast<size_t>(block_idx) * 256ULL;
  prm.aux2_row_stride_f4 = static_cast<int>(n_blocks * 64);
  prm.aux2_col_off_f4 = 0;
  prm.M = static_cast<int>(M);
  void* args[] = {&ta, &tw0, &tw1, &prm};
  uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
  CUfunction fn_w2 = nullptr;
  if (n_blocks == 15) fn_w2 = dk.tn_geo_fwd_w2_ps16_mx;
  else if (n_blocks == 7) fn_w2 = dk.tn_geo_fwd_w2_nb7_ps16_mx;
  else if (n_blocks == 3) fn_w2 = dk.tn_geo_fwd_w2_nb3_ps16_mx;
  else if (n_blocks == 9) fn_w2 = dk.tn_geo_fwd_w2_nb9_ps16_mx;
  else if (n_blocks == 11) fn_w2 = dk.tn_geo_fwd_w2_nb11_ps16_mx;
  else if (n_blocks == 23) fn_w2 = dk.tn_geo_fwd_w2_nb23_ps16_mx;
  if (fn_w2 != nullptr) {
    CU_CHECK(cuLaunchKernel(fn_w2, gx, 1, 1, 256, 1, 1, kSmem_64x256_2gemm, stream, args, nullptr));
    return {p_out, p_sc, y_out, h_fp8, h_sf, msg_fp8, msg_sf};
  }
  // Arbitrary depth fallback (0-spill): Stage-1 fused -> SFP16 h + Stage-2 SFP16-FP16 TC GEMM
  auto h_f16 = at::empty({M, 256}, msg.options().dtype(at::kHalf));
  auto h_sc  = at::empty({M, 8}, msg.options().dtype(at::kByte));
  void* pp = p_out.data_ptr(); void* pps = p_sc.data_ptr();
  void* ph = h_f16.data_ptr(); void* phs = h_sc.data_ptr();
  void* phf = h_fp8.data_ptr(); void* phsf = h_sf.data_ptr();
  void* pmf = msg_fp8.data_ptr(); void* pmsf = msg_sf.data_ptr();
  void* ppi = const_cast<float*>(p_init.data_ptr<float>() + static_cast<size_t>(block_idx) * 256ULL);
  int mi = static_cast<int>(M), ni = 256, ki = 256;
  int stride_f4 = static_cast<int>(n_blocks * 64), col_off = 0;
  void* args1[] = {&ta, &tw0, &pp, &pps, &ph, &phs, &phf, &phsf,
                   &ppi, &stride_f4, &col_off, &pmf, &pmsf, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.tn_geo_fwd_dyn_ps16_h16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args1, nullptr));
  CUtensorMap th  = make_tmap_2d_f16(h_f16, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tw1_64 = make_tmap_2d_f16(w1, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  void* py = y_out.data_ptr(); void* pres = nullptr;
  void* args2[] = {&th, &tw1_64, &phs, &py, &pb1, &pres, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_tn_bias_res_64x256, gx, 1, 1, 256, 1, 1, 41216, stream, args2, nullptr));
  return {p_out, p_sc, y_out, h_fp8, h_sf, msg_fp8, msg_sf};
}

//  Fused 2-GEMM Geo-G B2 (u_msg@w0^T + up_init -> silu_b2 -> u_h@w1^T) + MXFP8(u_h, u_msg)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
tn_geo_silu_b2_w2_dual_q_mxfp8_op(
    const at::Tensor& umsg_in, const at::Tensor& w0_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const at::Tensor& dh_in, const at::Tensor& dh_scale_in,
    const c10::optional<at::Tensor>& up_init_opt,
    const at::Tensor& w1_in,
    bool save_a_mx) {
  auto a  = ensure_tma_2d_f32(umsg_in);
  auto w0 = ensure_tma_2d_f32(w0_in);
  TORCH_CHECK(w1_in.is_cuda() && w1_in.scalar_type() == at::kHalf && w1_in.dim() == 2,
              "tn_geo_silu_b2_w2_dual_q_mxfp8: w1 must be CUDA float16 [256, 256]");
  auto w1 = w1_in.is_contiguous() ? w1_in : w1_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w1.data_ptr()) & 15u) != 0) w1 = w1.clone(at::MemoryFormat::Contiguous);
  const auto dev_obj = a.device();
  TORCH_CHECK(w0.device() == dev_obj && w1.device() == dev_obj &&
              p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj &&
              dh_in.is_cuda() && dh_in.device() == dev_obj &&
              dh_scale_in.is_cuda() && dh_scale_in.device() == dev_obj,
              "tn_geo_silu_b2_w2_dual_q_mxfp8: all inputs must be on same CUDA device");
  auto p   = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps  = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  auto dh  = dh_in.is_contiguous() ? dh_in : dh_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(dh.data_ptr()) & 7u) != 0) dh = dh.clone(at::MemoryFormat::Contiguous);
  auto dhs = dh_scale_in.is_contiguous() ? dh_scale_in : dh_scale_in.contiguous();
  const int64_t M = a.size(0);
  TORCH_CHECK(M >= 0 && M <= static_cast<int64_t>(std::numeric_limits<int>::max()) - 64,
              "tn_geo_silu_b2_w2_dual_q_mxfp8: M exceeds int32 range, got ", M);
  TORCH_CHECK(a.size(1) == 256 && w0.size(0) == 256 && w0.size(1) == 256 &&
              w1.size(0) == 256 && w1.size(1) == 256 &&
              p.scalar_type() == at::kHalf && p.dim() == 2 && p.size(0) == M && p.size(1) == 256 &&
              ps.scalar_type() == at::kByte && ps.dim() == 2 && ps.size(0) == M && ps.size(1) == 8 &&
              dh.scalar_type() == at::kHalf && dh.dim() == 2 && dh.size(0) == M && dh.size(1) == 256 &&
              dhs.scalar_type() == at::kByte && dhs.dim() == 2 && dhs.size(0) == M && dhs.size(1) == 8,
              "tn_geo_silu_b2_w2_dual_q_mxfp8: invalid input shapes or dtypes");

  at::Tensor up_init;
  void* pup = nullptr;
  int up_stride_f4 = 0;
  if (up_init_opt.has_value() && up_init_opt->defined()) {
    TORCH_CHECK(up_init_opt->is_cuda() && up_init_opt->device() == dev_obj &&
                up_init_opt->scalar_type() == at::kFloat && up_init_opt->dim() == 2 &&
                up_init_opt->size(0) == M && up_init_opt->size(1) == 256,
                "tn_geo_silu_b2_w2_dual_q_mxfp8: up_init must be CUDA float32 [M, 256]");
    TORCH_CHECK(up_init_opt->stride(0) >= 0 &&
                (up_init_opt->stride(0) / 4) <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                "tn_geo_silu_b2_w2_dual_q_mxfp8: up_init stride(0)/4 exceeds int32 range, got ",
                up_init_opt->stride(0));
    const bool aligned_strided = (up_init_opt->stride(1) == 1) &&
                                 ((up_init_opt->stride(0) % 4) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(up_init_opt->data_ptr()) & 15u) == 0);
    up_init = aligned_strided ? *up_init_opt : ensure_contig_2d_f32(*up_init_opt);
    TORCH_CHECK(up_init.stride(0) >= 0 &&
                (up_init.stride(0) / 4) <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                "tn_geo_silu_b2_w2_dual_q_mxfp8: up_init stride(0)/4 exceeds int32 range");
    pup = up_init.data_ptr();
    up_stride_f4 = static_cast<int>(up_init.stride(0) / 4);
  }

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto udy_out = at::empty({M, 256}, a.options());
  auto uh_fp8  = at::empty({Mp / 64, 256, 64}, a.options().dtype(at::kByte));
  auto uh_sf   = at::empty({Mp / 32, 256}, a.options().dtype(at::kByte));
  auto dp_b1   = at::empty({M, 256}, a.options().dtype(at::kHalf));
  auto dp_sc   = at::empty({M, 8}, a.options().dtype(at::kByte));
  c10::optional<at::Tensor> af_opt = c10::nullopt, as_opt = c10::nullopt;
  void* paf = nullptr; void* pas = nullptr;
  if (save_a_mx) {
    auto af  = at::empty({Mp / 64, 256, 64}, a.options().dtype(at::kByte));
    auto asf = at::empty({Mp / 32, 256}, a.options().dtype(at::kByte));
    paf = af.data_ptr(); pas = asf.data_ptr();
    af_opt = af; as_opt = asf;
  }
  if (M == 0) return std::make_tuple(udy_out, uh_fp8, uh_sf, dp_b1, dp_sc, af_opt, as_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta  = make_tmap_2d_f32(a, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tw0 = make_tmap_2d_f32(w0, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tw1 = make_tmap_2d_f16(w1, 16, 256, CU_TENSOR_MAP_SWIZZLE_NONE);
  Geo2GemmParams prm{};
  prm.s1_out = dp_b1.data_ptr();
  prm.s1_scale = dp_sc.data_ptr<uint8_t>();
  prm.y_out = udy_out.data_ptr<float>();
  prm.h_fp8 = uh_fp8.data_ptr<uint8_t>();
  prm.h_sf = uh_sf.data_ptr<uint8_t>();
  prm.a_fp8_opt = static_cast<uint8_t*>(paf);
  prm.a_sf_opt = static_cast<uint8_t*>(pas);
  prm.p_in = p.data_ptr();
  prm.p_scale = ps.data_ptr<uint8_t>();
  prm.dh_in = dh.data_ptr();
  prm.dh_scale = dhs.data_ptr<uint8_t>();
  prm.aux2 = static_cast<const float*>(pup);
  prm.aux2_row_stride_f4 = up_stride_f4;
  prm.aux2_col_off_f4 = 0;
  prm.M = static_cast<int>(M);
  void* args[] = {&ta, &tw0, &tw1, &prm};
  uint32_t gx = static_cast<uint32_t>((M + 63) / 64);
  CUfunction fn_b2 = nullptr;
  if (pup == nullptr) fn_b2 = dk.tn_geo_b2_w2_s64_q3_mx;
  else if (up_stride_f4 == 960) fn_b2 = dk.tn_geo_b2_w2_q3_mx;
  else if (up_stride_f4 == 64) fn_b2 = dk.tn_geo_b2_w2_s64_q3_mx;
  else if (up_stride_f4 == 448) fn_b2 = dk.tn_geo_b2_w2_nb7_q3_mx;
  else if (up_stride_f4 == 192) fn_b2 = dk.tn_geo_b2_w2_nb3_q3_mx;
  else if (up_stride_f4 == 576) fn_b2 = dk.tn_geo_b2_w2_nb9_q3_mx;
  else if (up_stride_f4 == 704) fn_b2 = dk.tn_geo_b2_w2_nb11_q3_mx;
  else if (up_stride_f4 == 1472) fn_b2 = dk.tn_geo_b2_w2_nb23_q3_mx;
  if (fn_b2 != nullptr) {
    CU_CHECK(cuLaunchKernel(fn_b2, gx, 1, 1, 256, 1, 1, kSmem_64x256_2gemm, stream, args, nullptr));
    return std::make_tuple(udy_out, uh_fp8, uh_sf, dp_b1, dp_sc, af_opt, as_opt);
  }
  // Arbitrary depth fallback (0-spill): Stage-1 fused -> SFP16 u_h + Stage-2 SFP16-FP16 TC GEMM
  auto uh_f16 = at::empty({M, 256}, a.options().dtype(at::kHalf));
  auto uh_sc  = at::empty({M, 8}, a.options().dtype(at::kByte));
  void* puh = uh_f16.data_ptr(); void* puhs = uh_sc.data_ptr();
  void* puhf = uh_fp8.data_ptr(); void* puhsf = uh_sf.data_ptr();
  void* pdp = dp_b1.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdh = dh.data_ptr(); void* pdhs = dhs.data_ptr();
  int mi = static_cast<int>(M), ni = 256, ki = 256;
  int stride_f4 = up_stride_f4;
  void* args1[] = {&ta, &tw0, &puh, &puhs, &pdp, &pdps, &puhf, &puhsf,
                   &pp, &pps, &pdh, &pdhs, &pup, &stride_f4, &paf, &pas, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.tn_geo_b2_q3_uh16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args1, nullptr));
  CUtensorMap tuh = make_tmap_2d_f16(uh_f16, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tw1_64 = make_tmap_2d_f16(w1, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  void* pudy = udy_out.data_ptr(); void* pnull = nullptr;
  void* args2[] = {&tuh, &tw1_64, &puhs, &pudy, &pnull, &pnull, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_tn_bias_res_64x256, gx, 1, 1, 256, 1, 1, 41216, stream, args2, nullptr));
  return std::make_tuple(udy_out, uh_fp8, uh_sf, dp_b1, dp_sc, af_opt, as_opt);
}

//  2-CTA/SM SFP16-FP16 TN GEMM + opt bias + fused A->MXFP8 (st.cs streaming Y!)
std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
tn_sfp16_bias_a_mxfp8_op(
    const at::Tensor& a_in, const at::Tensor& w_f16_in,
    const c10::optional<at::Tensor>& bias_opt, bool emit_a_mx) {
  auto a = ensure_contig_2d_f32(a_in);
  const auto dev_obj = a.device();
  TORCH_CHECK(w_f16_in.is_cuda() && w_f16_in.device() == dev_obj &&
              w_f16_in.scalar_type() == at::kHalf && w_f16_in.dim() == 2,
              "tn_sfp16_bias_a_mxfp8: w_f16 must be CUDA float16 2D on same device");
  auto w = w_f16_in.is_contiguous() ? w_f16_in : w_f16_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) != 0) w = w.clone(at::MemoryFormat::Contiguous);
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(M >= 0 && M <= kMaxInt - 64 && K > 0 && K <= kMaxInt && N > 0 && N <= kMaxInt,
              "tn_sfp16_bias_a_mxfp8: M/N/K exceeds int32 range");
  TORCH_CHECK(w.size(1) == K && K % 32 == 0 && N % 256 == 0,
              "tn_sfp16_bias_a_mxfp8: requires K%32==0, N%256==0, w.size(1)==K");
  const int64_t gm = (M + 63) / 64, gn = N / 256;
  TORCH_CHECK(gm == 0 || gm <= kMaxInt / gn,
              "tn_sfp16_bias_a_mxfp8: gridDim.x exceeds int32 range");

  at::Tensor bias;
  void* pbias = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    TORCH_CHECK(bias_opt->is_cuda() && bias_opt->device() == dev_obj &&
                bias_opt->scalar_type() == at::kFloat && bias_opt->dim() == 1 && bias_opt->size(0) == N,
                "tn_sfp16_bias_a_mxfp8: bias must be CUDA float32 [N]");
    bias = bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous();
    if ((reinterpret_cast<uintptr_t>(bias.data_ptr()) & 15u) != 0) bias = bias.clone(at::MemoryFormat::Contiguous);
    pbias = bias.data_ptr();
  }

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto y_out = at::empty({M, N}, a.options());
  c10::optional<at::Tensor> af_opt = c10::nullopt, as_opt = c10::nullopt;
  void* paf = nullptr; void* pas = nullptr;
  if (emit_a_mx) {
    auto af  = at::empty({Mp / 64, K, 64}, a.options().dtype(at::kByte));
    auto asf = at::empty({Mp / 32, K}, a.options().dtype(at::kByte));
    paf = af.data_ptr(); pas = asf.data_ptr();
    af_opt = af; as_opt = asf;
  }
  if (M == 0) return std::make_tuple(y_out, af_opt, as_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f16(w, 32, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  Sfp16InitParams prm{};
  prm.a_f32 = a.data_ptr<float>();
  prm.y_out = y_out.data_ptr<float>();
  prm.bias_opt = static_cast<const float*>(pbias);
  prm.a_fp8_opt = static_cast<uint8_t*>(paf);
  prm.a_sf_opt = static_cast<uint8_t*>(pas);
  prm.M = static_cast<int>(M);
  prm.N = static_cast<int>(N);
  prm.K = static_cast<int>(K);
  void* args[] = {&tw, &prm};
  uint32_t gx = static_cast<uint32_t>(((M + 63) / 64) * (N / 256));
  CUfunction fn = emit_a_mx ? dk.tn_64x256x32_sfp16_bias_a_mx : dk.tn_64x256x32_sfp16_bias;
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, kSmem_64x256x32_f16_s2, stream, args, nullptr));
  return std::make_tuple(y_out, af_opt, as_opt);
}

}  // namespace


inline at::Tensor ensure_contig_2d_f16(const at::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kHalf && t.dim() == 2,
              "Expected 2D CUDA float16 tensor");
  if (t.is_contiguous() && ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0)) return t;
  auto c = t.contiguous();
  return ((reinterpret_cast<uintptr_t>(c.data_ptr()) & 15u) == 0) ? c : c.clone(at::MemoryFormat::Contiguous);
}

static at::Tensor ensure_scale_u8_2d(const at::Tensor& sc_in, int64_t rows, int64_t cols_div32, c10::Device dev, const char* name) {
  TORCH_CHECK(sc_in.is_cuda() && sc_in.device() == dev && sc_in.scalar_type() == at::kByte && sc_in.dim() == 2,
              name, ": expected 2D CUDA uint8 scale tensor on matching device");
  TORCH_CHECK(sc_in.size(0) == rows && sc_in.size(1) == cols_div32,
              name, ": expected shape [", rows, ", ", cols_div32, "], got [", sc_in.size(0), ", ", sc_in.size(1), "]");
  return sc_in.contiguous();
}

static at::Tensor ensure_bias_f32_1d_aligned(const at::Tensor& bias_in, int64_t N, c10::Device dev, const char* name) {
  TORCH_CHECK(bias_in.is_cuda() && bias_in.device() == dev && bias_in.scalar_type() == at::kFloat &&
              bias_in.dim() == 1 && bias_in.size(0) == N,
              name, ": expected 1D CUDA float32 bias [", N, "] on matching device");
  auto b = bias_in.contiguous();
  return ((reinterpret_cast<uintptr_t>(b.data_ptr()) & 15u) == 0) ? b : b.clone(at::MemoryFormat::Contiguous);
}

static void check_gemm_dims_i32(int64_t M, int64_t N, int64_t K, int64_t n_mult, int64_t k_mult, const char* name) {
  TORCH_CHECK(M >= 0 && N > 0 && K > 0 && M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX &&
              (N % n_mult == 0) && (K % k_mult == 0),
              name, ": invalid dims M=", M, " N=", N, " K=", K);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8_op(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in, const at::Tensor& bias_in) {
  auto a = ensure_contig_2d_f16(a_f16_in);
  auto b = ensure_contig_2d_f16(b_f16_in);
  TORCH_CHECK(a.device() == b.device(), "sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8: device mismatch");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8: K mismatch");
  check_gemm_dims_i32(M, N, K, 128, 32, "sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8");
  auto sc = ensure_scale_u8_2d(a_scale_in, M, K / 32, a.device(), "sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8.a_scale");
  auto bias = ensure_bias_f32_1d_aligned(bias_in, N, a.device(), "sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8.bias");
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  auto p_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto p_sc = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  auto h_f32 = at::empty({M, N}, a.options().dtype(at::kFloat));
  auto h_fp8 = at::empty({k_tiles, N, 64}, a.options().dtype(at::kByte));
  auto h_sf = at::empty({k_tiles * 2, N}, a.options().dtype(at::kByte));
  if (M == 0) return {p_f16, p_sc, h_f32, h_fp8, h_sf};
  const int64_t gx64 = ((M + 127) / 128) * (N / 128);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f16(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f16(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  void* psc_a = sc.data_ptr(); void* pp = p_f16.data_ptr(); void* pps = p_sc.data_ptr();
  void* ph = h_f32.data_ptr(); void* phf = h_fp8.data_ptr(); void* phs = h_sf.data_ptr(); void* pb = bias.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &psc_a, &pp, &pps, &ph, &phf, &phs, &pb, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_tn_bias_silu_ps16_mx, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {p_f16, p_sc, h_f32, h_fp8, h_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8_op(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in, const at::Tensor& bias_in) {
  auto a = ensure_contig_2d_f16(a_f16_in);
  auto b = ensure_contig_2d_f16(b_f16_in);
  TORCH_CHECK(a.device() == b.device(), "sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8: device mismatch");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8: K mismatch");
  check_gemm_dims_i32(M, N, K, 128, 32, "sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8");
  auto sc = ensure_scale_u8_2d(a_scale_in, M, K / 32, a.device(), "sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8.a_scale");
  auto bias = ensure_bias_f32_1d_aligned(bias_in, N, a.device(), "sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8.bias");
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  auto p_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto p_sc = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  auto h_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto h_sc = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  auto h_fp8 = at::empty({k_tiles, N, 64}, a.options().dtype(at::kByte));
  auto h_sf = at::empty({k_tiles * 2, N}, a.options().dtype(at::kByte));
  if (M == 0) return {p_f16, p_sc, h_f16, h_sc, h_fp8, h_sf};
  const int64_t gx64 = ((M + 127) / 128) * (N / 128);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f16(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f16(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  void* psc_a = sc.data_ptr(); void* pp = p_f16.data_ptr(); void* pps = p_sc.data_ptr();
  void* ph = h_f16.data_ptr(); void* phsc = h_sc.data_ptr(); void* phf = h_fp8.data_ptr(); void* phs = h_sf.data_ptr(); void* pb = bias.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &psc_a, &pp, &pps, &ph, &phsc, &phf, &phs, &pb, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_tn_bias_silu_ps16_h16_mx, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {p_f16, p_sc, h_f16, h_sc, h_fp8, h_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> sfp16_tn_silu_b2_dual_q_mxfp8_op(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const at::Tensor& dh_in, const at::Tensor& dh_scale_in) {
  auto a = ensure_contig_2d_f16(a_f16_in);
  auto b = ensure_contig_2d_f16(b_f16_in);
  auto p = ensure_contig_2d_f16(p_in);
  auto dh = ensure_contig_2d_f16(dh_in);
  TORCH_CHECK(a.device() == b.device() && a.device() == p.device() && a.device() == dh.device(),
              "sfp16_tn_silu_b2_dual_q_mxfp8: device mismatch");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && p.size(0) == M && p.size(1) == N && dh.size(0) == M && dh.size(1) == N);
  check_gemm_dims_i32(M, N, K, 128, 32, "sfp16_tn_silu_b2_dual_q_mxfp8");
  auto sc = ensure_scale_u8_2d(a_scale_in, M, K / 32, a.device(), "sfp16_tn_silu_b2_dual_q_mxfp8.a_scale");
  auto ps = ensure_scale_u8_2d(p_scale_in, M, N / 32, a.device(), "sfp16_tn_silu_b2_dual_q_mxfp8.p_scale");
  auto dhs = ensure_scale_u8_2d(dh_scale_in, M, N / 32, a.device(), "sfp16_tn_silu_b2_dual_q_mxfp8.dh_scale");
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  auto uh_f32 = at::empty({M, N}, a.options().dtype(at::kFloat));
  auto uh_fp8 = at::empty({k_tiles, N, 64}, a.options().dtype(at::kByte));
  auto uh_sf = at::empty({k_tiles * 2, N}, a.options().dtype(at::kByte));
  auto dp_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto dp_sc = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  if (M == 0) return {uh_f32, uh_fp8, uh_sf, dp_f16, dp_sc};
  const int64_t gx64 = ((M + 127) / 128) * (N / 128);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f16(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f16(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  void* psc_a = sc.data_ptr(); void* puh = uh_f32.data_ptr(); void* puhf = uh_fp8.data_ptr(); void* puhs = uh_sf.data_ptr();
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr(); void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdh = dh.data_ptr(); void* pdhs = dhs.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &psc_a, &puh, &puhf, &puhs, &pdp, &pdps, &pp, &pps, &pdh, &pdhs, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_tn_silu_b2_q3_mx, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {uh_f32, uh_fp8, uh_sf, dp_f16, dp_sc};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> sfp16_tn_silu_b2_dual_q_uh16_mxfp8_op(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const at::Tensor& dh_in, const at::Tensor& dh_scale_in) {
  auto a = ensure_contig_2d_f16(a_f16_in);
  auto b = ensure_contig_2d_f16(b_f16_in);
  auto p = ensure_contig_2d_f16(p_in);
  auto dh = ensure_contig_2d_f16(dh_in);
  TORCH_CHECK(a.device() == b.device() && a.device() == p.device() && a.device() == dh.device(),
              "sfp16_tn_silu_b2_dual_q_uh16_mxfp8: device mismatch");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && p.size(0) == M && p.size(1) == N && dh.size(0) == M && dh.size(1) == N);
  check_gemm_dims_i32(M, N, K, 128, 32, "sfp16_tn_silu_b2_dual_q_uh16_mxfp8");
  auto sc = ensure_scale_u8_2d(a_scale_in, M, K / 32, a.device(), "sfp16_tn_silu_b2_dual_q_uh16_mxfp8.a_scale");
  auto ps = ensure_scale_u8_2d(p_scale_in, M, N / 32, a.device(), "sfp16_tn_silu_b2_dual_q_uh16_mxfp8.p_scale");
  auto dhs = ensure_scale_u8_2d(dh_scale_in, M, N / 32, a.device(), "sfp16_tn_silu_b2_dual_q_uh16_mxfp8.dh_scale");
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  auto uh_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto uh_sc = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  auto uh_fp8 = at::empty({k_tiles, N, 64}, a.options().dtype(at::kByte));
  auto uh_sf = at::empty({k_tiles * 2, N}, a.options().dtype(at::kByte));
  auto dp_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto dp_sc = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  if (M == 0) return {uh_f16, uh_sc, uh_fp8, uh_sf, dp_f16, dp_sc};
  const int64_t gx64 = ((M + 127) / 128) * (N / 128);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f16(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f16(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  void* psc_a = sc.data_ptr(); void* puh = uh_f16.data_ptr(); void* puhsc = uh_sc.data_ptr();
  void* puhf = uh_fp8.data_ptr(); void* puhs = uh_sf.data_ptr();
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr(); void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdh = dh.data_ptr(); void* pdhs = dhs.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &psc_a, &puh, &puhsc, &puhf, &puhs, &pdp, &pdps, &pp, &pps, &pdh, &pdhs, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_tn_silu_b2_q3_uh16_mx, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {uh_f16, uh_sc, uh_fp8, uh_sf, dp_f16, dp_sc};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
sfp16_nn_silu_b1_save_q_dp16_mxfp8_op(
    const at::Tensor& dy_in, const at::Tensor& w_f16_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in) {
  auto dy = ensure_contig_2d_f32(dy_in);
  auto w = ensure_contig_2d_f16(w_f16_in);
  auto p = ensure_contig_2d_f16(p_in);
  TORCH_CHECK(dy.device() == w.device() && dy.device() == p.device(),
              "sfp16_nn_silu_b1_save_q_dp16_mxfp8: device mismatch");
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N);
  check_gemm_dims_i32(M, N, K, 256, 32, "sfp16_nn_silu_b1_save_q_dp16_mxfp8");
  auto ps = ensure_scale_u8_2d(p_scale_in, M, N / 32, dy.device(), "sfp16_nn_silu_b1_save_q_dp16_mxfp8.p_scale");
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  auto dh_f16 = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dh_sc = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_f16 = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dp_sc = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_fp8 = at::empty({k_tiles, N, 64}, dy.options().dtype(at::kByte));
  auto dp_sf = at::empty({k_tiles * 2, N}, dy.options().dtype(at::kByte));
  auto dy_fp8 = at::empty({k_tiles, K, 64}, dy.options().dtype(at::kByte));
  auto dy_sf = at::empty({k_tiles * 2, K}, dy.options().dtype(at::kByte));
  if (M == 0) return {dh_f16, dh_sc, dp_f16, dp_sc, dp_fp8, dp_sf, dy_fp8, dy_sf};
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(dy, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tb = make_tmap_2d_f16(w, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pdh = dh_f16.data_ptr(); void* pdhs = dh_sc.data_ptr();
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* pdpf = dp_fp8.data_ptr(); void* pdpsf = dp_sf.data_ptr();
  void* pdyf = dy_fp8.data_ptr(); void* pdysf = dy_sf.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &pdh, &pdhs, &pdp, &pdps, &pdpf, &pdpsf, &pdyf, &pdysf, &pp, &pps, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_nn_silu_b1_q2_dp16_mx, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {dh_f16, dh_sc, dp_f16, dp_sc, dp_fp8, dp_sf, dy_fp8, dy_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8_op(
    const at::Tensor& dy_in, const at::Tensor& w_f16_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const c10::optional<at::Tensor>& prior_opt, const c10::optional<at::Tensor>& prior_scale_opt,
    bool compute_db, int64_t prior_mode) {
  auto dy = ensure_contig_2d_f32(dy_in);
  auto w = ensure_contig_2d_f16(w_f16_in);
  auto p = ensure_contig_2d_f16(p_in);
  TORCH_CHECK(dy.device() == w.device() && dy.device() == p.device(),
              "sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8: device mismatch");
  const int64_t M = dy.size(0), K = dy.size(1), N = w.size(1);
  TORCH_CHECK(w.size(0) == K && p.size(0) == M && p.size(1) == N && (prior_mode == 2));
  check_gemm_dims_i32(M, N, K, 256, 32, "sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8");
  auto ps = ensure_scale_u8_2d(p_scale_in, M, N / 32, dy.device(), "sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8.p_scale");

  const bool has_prior = prior_opt.has_value() && prior_opt->defined();
  const bool has_prior_sc = prior_scale_opt.has_value() && prior_scale_opt->defined();
  TORCH_CHECK(has_prior == has_prior_sc,
              "sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8: prior and prior_scale must both be provided or both None");
  at::Tensor pr, prs;
  void* ppr = nullptr; void* pprs = nullptr;
  if (has_prior) {
    pr = ensure_contig_2d_f16(*prior_opt);
    TORCH_CHECK(pr.device() == dy.device() && pr.size(0) == M && pr.size(1) == N,
                "sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8: prior shape/device mismatch");
    prs = ensure_scale_u8_2d(*prior_scale_opt, M, N / 32, dy.device(), "sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8.prior_scale");
    ppr = pr.data_ptr();
    pprs = prs.data_ptr();
  }

  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  auto dp_f16 = at::empty({M, N}, dy.options().dtype(at::kHalf));
  auto dp_sc = at::empty({M, N / 32}, dy.options().dtype(at::kByte));
  auto dp_fp8 = at::empty({k_tiles, N, 64}, dy.options().dtype(at::kByte));
  auto dp_sf = at::empty({k_tiles * 2, N}, dy.options().dtype(at::kByte));
  c10::optional<at::Tensor> db_opt = c10::nullopt;
  if (compute_db) db_opt = at::zeros({N}, dy.options().dtype(at::kFloat));
  if (M == 0) return {dp_f16, dp_sc, dp_fp8, dp_sf, db_opt};
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(dy, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tb = make_tmap_2d_f16(w, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr(); void* pdpf = dp_fp8.data_ptr(); void* pdpsf = dp_sf.data_ptr();
  void* pdb = compute_db ? db_opt->data_ptr() : nullptr;
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  void* args[] = {&ta, &tb, &pdp, &pdps, &pdpf, &pdpsf, &pdb, &pp, &pps, &ppr, &pprs, &mi, &ni, &ki};
  CU_CHECK(cuLaunchKernel(dk.sfp16_nn_silu_acc_q3_dp16_mx, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {dp_f16, dp_sc, dp_fp8, dp_sf, db_opt};
}

at::Tensor sfp16_tn_bias_residual_op(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in,
    const c10::optional<at::Tensor>& bias_opt, const c10::optional<at::Tensor>& res_opt) {
  auto a = ensure_contig_2d_f16(a_f16_in);
  auto b = ensure_contig_2d_f16(b_f16_in);
  TORCH_CHECK(a.device() == b.device(), "sfp16_tn_bias_residual: device mismatch");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "sfp16_tn_bias_residual: K mismatch");
  check_gemm_dims_i32(M, N, K, 128, 32, "sfp16_tn_bias_residual");
  auto sc = ensure_scale_u8_2d(a_scale_in, M, K / 32, a.device(), "sfp16_tn_bias_residual.a_scale");
  at::Tensor bias_buf, res_buf;
  void* pb = nullptr; void* pr = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    bias_buf = ensure_bias_f32_1d_aligned(*bias_opt, N, a.device(), "sfp16_tn_bias_residual.bias");
    pb = bias_buf.data_ptr();
  }
  if (res_opt.has_value() && res_opt->defined()) {
    res_buf = ensure_contig_2d_f32(*res_opt);
    TORCH_CHECK(res_buf.device() == a.device() && res_buf.size(0) == M && res_buf.size(1) == N,
                "sfp16_tn_bias_residual: res shape/device mismatch");
    pr = res_buf.data_ptr();
  }
  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto out = at::empty({M, N}, a.options().dtype(at::kFloat));
  if (M == 0) return out;
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  void* psc = sc.data_ptr(); void* pout = out.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
  if (N % 256 == 0) {
    const int64_t gx64 = ((M + 63) / 64) * (N / 256);
    TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
    CUtensorMap ta = make_tmap_2d_f16(a, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f16(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &psc, &pout, &pb, &pr, &mi, &ni, &ki};
    CU_CHECK(cuLaunchKernel(dk.sfp16_tn_bias_res_64x256, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, 41216, stream, args, nullptr));
  } else {
    const int64_t gx64 = ((M + 127) / 128) * (N / 128);
    TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX));
    CUtensorMap ta = make_tmap_2d_f16(a, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    CUtensorMap tb = make_tmap_2d_f16(b, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    void* args[] = {&ta, &tb, &psc, &pout, &pb, &pr, &mi, &ni, &ki};
    CU_CHECK(cuLaunchKernel(dk.sfp16_tn_bias_res_128x128, static_cast<unsigned>(gx64), 1, 1, 256, 1, 1, 33024, stream, args, nullptr));
  }
  return out;
}

// =============================================================================
//  Multi-Scale Arbitrary-Depth & Arbitrary-Width Ops
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
tn_geo_add_silu_fwd_ps16_h16_mxfp8_op(
    const at::Tensor& msg_in, const at::Tensor& w0_in, const at::Tensor& p_init_in, int64_t block_idx) {
  auto msg = ensure_tma_2d_f32(msg_in);
  auto w0  = ensure_tma_2d_f32(w0_in);
  auto p_init = ensure_contig_2d_f32(p_init_in);
  const auto dev_obj = msg.device();
  TORCH_CHECK(w0.device() == dev_obj && p_init.device() == dev_obj,
              "tn_geo_add_silu_fwd_ps16_h16_mxfp8: all inputs must be on same CUDA device");
  const int64_t M = msg.size(0), K = msg.size(1), N = w0.size(0);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(M >= 0 && M <= kMaxInt - 64 && K > 0 && K <= kMaxInt && N > 0 && N <= kMaxInt,
              "tn_geo_add_silu_fwd_ps16_h16_mxfp8: dimensions out of int32 range");
  TORCH_CHECK(w0.size(1) == K && (N % 256 == 0) && (K % 16 == 0));
  TORCH_CHECK(p_init.size(0) == M && p_init.size(1) > 0 && p_init.size(1) <= kMaxInt && (p_init.size(1) % N == 0));
  const int64_t n_blocks = p_init.size(1) / N;
  TORCH_CHECK(block_idx >= 0 && block_idx < n_blocks);
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= kMaxInt, "tn_geo_add_silu_fwd_ps16_h16_mxfp8: grid.x exceeds int32 range");
  const int dev = msg.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto p_out   = at::empty({M, N}, msg.options().dtype(at::kHalf));
  auto p_sc    = at::empty({M, N / 32}, msg.options().dtype(at::kByte));
  auto h_f16   = at::empty({M, N}, msg.options().dtype(at::kHalf));
  auto h_sc    = at::empty({M, N / 32}, msg.options().dtype(at::kByte));
  auto h_fp8   = at::empty({Mp / 64, N, 64}, msg.options().dtype(at::kByte));
  auto h_sf    = at::empty({Mp / 32, N}, msg.options().dtype(at::kByte));
  auto msg_fp8 = at::empty({Mp / 64, K, 64}, msg.options().dtype(at::kByte));
  auto msg_sf  = at::empty({Mp / 32, K}, msg.options().dtype(at::kByte));
  if (M == 0) return {p_out, p_sc, h_f16, h_sc, h_fp8, h_sf, msg_fp8, msg_sf};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(msg, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(w0, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  void* pp = p_out.data_ptr(); void* pps = p_sc.data_ptr();
  void* ph = h_f16.data_ptr(); void* phs_act = h_sc.data_ptr();
  void* phf = h_fp8.data_ptr(); void* phs = h_sf.data_ptr();
  void* ppi = p_init.data_ptr();
  void* pmf = msg_fp8.data_ptr(); void* pms = msg_sf.data_ptr();
  int stride_f4 = static_cast<int>(p_init.size(1) / 4);
  int col_off_f4 = static_cast<int>(block_idx * (N / 4));
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  uint32_t gx = static_cast<uint32_t>(gx64);
  void* args[] = {&ta, &tb, &pp, &pps, &ph, &phs_act, &phf, &phs, &ppi, &stride_f4, &col_off_f4, &pmf, &pms, &Mi, &Ni, &Ki};
  CU_CHECK(cuLaunchKernel(dk.tn_geo_fwd_dyn_ps16_h16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {p_out, p_sc, h_f16, h_sc, h_fp8, h_sf, msg_fp8, msg_sf};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
tn_silu_b2_dual_q_uh16_mxfp8_op(
    const at::Tensor& a_in, const at::Tensor& b_in,
    const at::Tensor& p_in, const at::Tensor& p_scale_in,
    const at::Tensor& dh_in, const at::Tensor& dh_scale_in,
    const c10::optional<at::Tensor>& up_init_opt, bool save_a_mx) {
  auto a  = ensure_tma_2d_f32(a_in);
  auto b  = ensure_tma_2d_f32(b_in);
  const auto dev_obj = a.device();
  TORCH_CHECK(b.device() == dev_obj && p_in.is_cuda() && p_in.device() == dev_obj &&
              p_scale_in.is_cuda() && p_scale_in.device() == dev_obj &&
              dh_in.is_cuda() && dh_in.device() == dev_obj &&
              dh_scale_in.is_cuda() && dh_scale_in.device() == dev_obj);
  auto p  = p_in.is_contiguous() ? p_in : p_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(p.data_ptr()) & 7u) != 0) p = p.clone(at::MemoryFormat::Contiguous);
  auto ps = p_scale_in.is_contiguous() ? p_scale_in : p_scale_in.contiguous();
  auto dh = dh_in.is_contiguous() ? dh_in : dh_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(dh.data_ptr()) & 7u) != 0) dh = dh.clone(at::MemoryFormat::Contiguous);
  auto dhs = dh_scale_in.is_contiguous() ? dh_scale_in : dh_scale_in.contiguous();
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(M >= 0 && M <= kMaxInt - 64 && K > 0 && K <= kMaxInt && N > 0 && N <= kMaxInt,
              "tn_silu_b2_dual_q_uh16_mxfp8: dimensions out of int32 range");
  TORCH_CHECK(b.size(1) == K && (N % 256 == 0) && (K % 16 == 0));
  TORCH_CHECK(p.dim() == 2 && ps.dim() == 2 && dh.dim() == 2 && dhs.dim() == 2 &&
              p.scalar_type() == at::kHalf && ps.scalar_type() == at::kByte &&
              dh.scalar_type() == at::kHalf && dhs.scalar_type() == at::kByte &&
              p.size(0) == M && p.size(1) == N && ps.size(0) == M && ps.size(1) == N / 32 &&
              dh.size(0) == M && dh.size(1) == N && dhs.size(0) == M && dhs.size(1) == N / 32,
              "tn_silu_b2_dual_q_uh16_mxfp8: invalid p/p_scale/dh/dh_scale rank, dtype, or shape");
  const int64_t gx64 = ((M + 63) / 64) * (N / 256);
  TORCH_CHECK(gx64 <= kMaxInt, "tn_silu_b2_dual_q_uh16_mxfp8: grid.x exceeds int32 range");

  void* pup_init = nullptr;
  int up_stride_f4 = 0;
  at::Tensor up_hold;
  if (up_init_opt.has_value() && up_init_opt->defined()) {
    TORCH_CHECK(up_init_opt->is_cuda() && up_init_opt->device() == dev_obj &&
                up_init_opt->scalar_type() == at::kFloat && up_init_opt->dim() == 2 &&
                up_init_opt->size(0) == M && up_init_opt->size(1) == N,
                "tn_silu_b2_dual_q_uh16_mxfp8: up_init must be CUDA float32 [M, N] on same device");
    TORCH_CHECK(up_init_opt->stride(0) >= 0 && (up_init_opt->stride(0) / 4) <= kMaxInt,
                "tn_silu_b2_dual_q_uh16_mxfp8: up_init stride(0)/4 exceeds int32 range");
    const bool up_ok = (up_init_opt->stride(1) == 1) && ((up_init_opt->stride(0) % 4) == 0) &&
                       ((reinterpret_cast<uintptr_t>(up_init_opt->data_ptr()) & 15u) == 0);
    up_hold = up_ok ? *up_init_opt : ensure_contig_2d_f32(*up_init_opt);
    TORCH_CHECK(up_hold.stride(0) >= 0 && (up_hold.stride(0) / 4) <= kMaxInt,
                "tn_silu_b2_dual_q_uh16_mxfp8: up_init stride(0)/4 exceeds int32 range");
    pup_init = up_hold.data_ptr();
    up_stride_f4 = static_cast<int>(up_hold.stride(0) / 4);
  }

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t Mp = (M + 63) & ~63LL;
  auto uh_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto uh_sc  = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  auto uh_fp8 = at::empty({Mp / 64, N, 64}, a.options().dtype(at::kByte));
  auto uh_sf  = at::empty({Mp / 32, N}, a.options().dtype(at::kByte));
  auto dp_f16 = at::empty({M, N}, a.options().dtype(at::kHalf));
  auto dp_sc  = at::empty({M, N / 32}, a.options().dtype(at::kByte));
  c10::optional<at::Tensor> af_opt = c10::nullopt, as_opt = c10::nullopt;
  void* paf = nullptr; void* pas = nullptr;
  if (save_a_mx) {
    auto af  = at::empty({Mp / 64, K, 64}, a.options().dtype(at::kByte));
    auto asf = at::empty({Mp / 32, K}, a.options().dtype(at::kByte));
    paf = af.data_ptr(); pas = asf.data_ptr();
    af_opt = af; as_opt = asf;
  }
  if (M == 0) return {uh_f16, uh_sc, uh_fp8, uh_sf, dp_f16, dp_sc, af_opt, as_opt};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap ta = make_tmap_2d_f32(a, 16, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tb = make_tmap_2d_f32(b, 16, 256, CU_TENSOR_MAP_SWIZZLE_64B);
  void* puh = uh_f16.data_ptr(); void* puhs_act = uh_sc.data_ptr();
  void* pdp = dp_f16.data_ptr(); void* pdps = dp_sc.data_ptr();
  void* puhf = uh_fp8.data_ptr(); void* puhs = uh_sf.data_ptr();
  void* pp = p.data_ptr(); void* pps = ps.data_ptr();
  void* pdh = dh.data_ptr(); void* pdhs = dhs.data_ptr();
  int Mi = static_cast<int>(M), Ni = static_cast<int>(N), Ki = static_cast<int>(K);
  uint32_t gx = static_cast<uint32_t>(gx64);
  void* args[] = {&ta, &tb, &puh, &puhs_act, &pdp, &pdps, &puhf, &puhs, &pp, &pps, &pdh, &pdhs, &pup_init, &up_stride_f4, &paf, &pas, &Mi, &Ni, &Ki};
  CU_CHECK(cuLaunchKernel(dk.tn_geo_b2_q3_uh16_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256_mxfp8, stream, args, nullptr));
  return {uh_f16, uh_sc, uh_fp8, uh_sf, dp_f16, dp_sc, af_opt, as_opt};
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, at::Tensor, c10::optional<at::Tensor>> geo_init_packN_sfp16_gemm_mxfp8_op(
    const c10::List<c10::optional<at::Tensor>>& dp_f16_list,
    const c10::List<c10::optional<at::Tensor>>& dp_scale_list,
    const at::Tensor& w_init_f16_in,
    int64_t rows,
    bool needs_init,
    bool compute_db0) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t n_blocks = static_cast<int64_t>(dp_f16_list.size());
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= 64 && static_cast<int64_t>(dp_scale_list.size()) == n_blocks,
              "geo_init_packN_sfp16_gemm_mxfp8: n_blocks must be in [1, 64]");
  TORCH_CHECK(rows >= 0 && rows <= kMaxInt - 64,
              "geo_init_packN_sfp16_gemm_mxfp8: rows out of int32 range, got ", rows);
  TORCH_CHECK(w_init_f16_in.is_cuda() && w_init_f16_in.scalar_type() == at::kHalf && w_init_f16_in.dim() == 2);
  const int64_t D_e = w_init_f16_in.size(1);
  if (n_blocks == 15 && D_e == 256) {
    return geo_init_pack15_sfp16_gemm_mxfp8_op(dp_f16_list, dp_scale_list, w_init_f16_in, rows, needs_init, compute_db0);
  }
  TORCH_CHECK(D_e > 0 && D_e <= kMaxInt && (D_e % 256 == 0) &&
              n_blocks <= kMaxInt / D_e && w_init_f16_in.size(0) == n_blocks * D_e,
              "geo_init_packN_sfp16_gemm_mxfp8: requires D_e%256==0, n_blocks*D_e<=INT32_MAX, and w_init_f16[n_blocks*D_e, D_e]");
  const int64_t num_bn = needs_init ? (D_e / 256) : 1;
  const int64_t gx64 = ((rows + 63) / 64) * num_bn;
  TORCH_CHECK(gx64 <= kMaxInt, "geo_init_packN_sfp16_gemm_mxfp8: grid.x exceeds int32 range");
  auto w_init_f16 = w_init_f16_in.is_contiguous() ? w_init_f16_in : w_init_f16_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w_init_f16.data_ptr()) & 15u) != 0) w_init_f16 = w_init_f16.clone(at::MemoryFormat::Contiguous);

  const int dev = w_init_f16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t total_D = n_blocks * D_e;
  const int64_t Mp = (rows + 63) & ~63LL;
  auto f32_opts = w_init_f16.options().dtype(at::kFloat);
  auto u8_opts  = w_init_f16.options().dtype(at::kByte);

  std::vector<at::Tensor> keep_alive;
  keep_alive.reserve(static_cast<size_t>(n_blocks * 2));
  GeoSfp16Ptr64 ptrs{};
  for (int64_t i = 0; i < n_blocks; ++i) {
    c10::optional<at::Tensor> dopt = dp_f16_list[i];
    c10::optional<at::Tensor> sopt = dp_scale_list[i];
    const bool has_d = dopt.has_value() && dopt->defined();
    const bool has_s = sopt.has_value() && sopt->defined();
    TORCH_CHECK(has_d == has_s, "geo_init_packN_sfp16_gemm_mxfp8: mismatched dp_f16/dp_scale presence at block ", i);
    if (has_d) {
      TORCH_CHECK(dopt->is_cuda() && dopt->device() == w_init_f16.device() &&
                  sopt->is_cuda() && sopt->device() == w_init_f16.device(),
                  "geo_init_packN_sfp16_gemm_mxfp8: block ", i, " device mismatch");
      auto d = dopt->is_contiguous() ? *dopt : dopt->contiguous();
      if ((reinterpret_cast<uintptr_t>(d.data_ptr()) & 15u) != 0) d = d.clone(at::MemoryFormat::Contiguous);
      auto s = sopt->is_contiguous() ? *sopt : sopt->contiguous();
      TORCH_CHECK(d.dim() == 2 && s.dim() == 2 && d.scalar_type() == at::kHalf && s.scalar_type() == at::kByte);
      TORCH_CHECK(d.size(0) == rows && d.size(1) == D_e && s.size(0) == rows && s.size(1) == D_e / 32);
      ptrs.data[i] = d.data_ptr();
      ptrs.scale[i] = s.data_ptr<uint8_t>();
      keep_alive.push_back(std::move(d));
      keep_alive.push_back(std::move(s));
    } else {
      ptrs.data[i] = nullptr;
      ptrs.scale[i] = nullptr;
    }
  }

  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) {
    d_init_opt = at::empty({rows, D_e}, f32_opts);
    pd_init = d_init_opt->data_ptr();
  }
  auto dp_all_fp8 = at::empty({Mp / 64, total_D, 64}, u8_opts);
  auto dp_all_sf  = at::empty({Mp / 32, total_D}, u8_opts);
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) {
    db0_opt = at::zeros({total_D}, f32_opts);
    pdb0 = db0_opt->data_ptr();
  }
  if (rows == 0) return std::make_tuple(d_init_opt, dp_all_fp8, dp_all_sf, db0_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f16(w_init_f16, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pfp8 = dp_all_fp8.data_ptr();
  void* psf  = dp_all_sf.data_ptr();
  int Mi = static_cast<int>(rows), Di = static_cast<int>(D_e), nbi = static_cast<int>(n_blocks);
  void* args[] = {&ptrs, &tw, &pd_init, &pfp8, &psf, &pdb0, &Mi, &Di, &nbi};
  uint32_t gx = static_cast<uint32_t>(gx64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_packN_sfp16_gemm_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256x32_f16_s2, stream, args, nullptr));
  return std::make_tuple(d_init_opt, dp_all_fp8, dp_all_sf, db0_opt);
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, c10::optional<at::Tensor>> geo_init_packN_sfp16_gemm_op(
    const c10::List<c10::optional<at::Tensor>>& dp_f16_list,
    const c10::List<c10::optional<at::Tensor>>& dp_scale_list,
    const at::Tensor& w_init_f16_in,
    int64_t rows,
    bool needs_init,
    bool compute_db0) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t n_blocks = static_cast<int64_t>(dp_f16_list.size());
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= 64 && static_cast<int64_t>(dp_scale_list.size()) == n_blocks);
  TORCH_CHECK(rows >= 0 && rows <= kMaxInt - 64,
              "geo_init_packN_sfp16_gemm: rows out of int32 range, got ", rows);
  TORCH_CHECK(w_init_f16_in.is_cuda() && w_init_f16_in.scalar_type() == at::kHalf && w_init_f16_in.dim() == 2);
  const int64_t D_e = w_init_f16_in.size(1);
  if (n_blocks == 15 && D_e == 256) {
    return geo_init_pack15_sfp16_gemm_op(dp_f16_list, dp_scale_list, w_init_f16_in, rows, needs_init, compute_db0);
  }
  TORCH_CHECK(D_e > 0 && D_e <= kMaxInt && (D_e % 256 == 0) &&
              n_blocks <= kMaxInt / D_e && w_init_f16_in.size(0) == n_blocks * D_e);
  const int64_t num_bn = needs_init ? (D_e / 256) : 1;
  const int64_t gx64 = ((rows + 63) / 64) * num_bn;
  TORCH_CHECK(gx64 <= kMaxInt, "geo_init_packN_sfp16_gemm: grid.x exceeds int32 range");
  auto w_init_f16 = w_init_f16_in.is_contiguous() ? w_init_f16_in : w_init_f16_in.contiguous();
  if ((reinterpret_cast<uintptr_t>(w_init_f16.data_ptr()) & 15u) != 0) w_init_f16 = w_init_f16.clone(at::MemoryFormat::Contiguous);

  const int dev = w_init_f16.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t total_D = n_blocks * D_e;
  auto f32_opts = w_init_f16.options().dtype(at::kFloat);

  std::vector<at::Tensor> keep_alive;
  keep_alive.reserve(static_cast<size_t>(n_blocks * 2));
  GeoSfp16Ptr64 ptrs{};
  for (int64_t i = 0; i < n_blocks; ++i) {
    c10::optional<at::Tensor> dopt = dp_f16_list[i];
    c10::optional<at::Tensor> sopt = dp_scale_list[i];
    const bool has_d = dopt.has_value() && dopt->defined();
    const bool has_s = sopt.has_value() && sopt->defined();
    TORCH_CHECK(has_d == has_s, "geo_init_packN_sfp16_gemm: mismatched dp_f16/dp_scale presence at block ", i);
    if (has_d) {
      TORCH_CHECK(dopt->is_cuda() && dopt->device() == w_init_f16.device() &&
                  sopt->is_cuda() && sopt->device() == w_init_f16.device());
      auto d = dopt->is_contiguous() ? *dopt : dopt->contiguous();
      if ((reinterpret_cast<uintptr_t>(d.data_ptr()) & 15u) != 0) d = d.clone(at::MemoryFormat::Contiguous);
      auto s = sopt->is_contiguous() ? *sopt : sopt->contiguous();
      TORCH_CHECK(d.dim() == 2 && s.dim() == 2 && d.scalar_type() == at::kHalf && s.scalar_type() == at::kByte);
      TORCH_CHECK(d.size(0) == rows && d.size(1) == D_e && s.size(0) == rows && s.size(1) == D_e / 32);
      ptrs.data[i] = d.data_ptr();
      ptrs.scale[i] = s.data_ptr<uint8_t>();
      keep_alive.push_back(std::move(d));
      keep_alive.push_back(std::move(s));
    } else {
      ptrs.data[i] = nullptr;
      ptrs.scale[i] = nullptr;
    }
  }

  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) {
    d_init_opt = at::empty({rows, D_e}, f32_opts);
    pd_init = d_init_opt->data_ptr();
  }
  auto dp_all_bf16 = at::empty({rows, total_D}, w_init_f16.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) {
    db0_opt = at::zeros({total_D}, f32_opts);
    pdb0 = db0_opt->data_ptr();
  }
  if (rows == 0) return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f16(w_init_f16, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pbf16 = dp_all_bf16.data_ptr();
  int Mi = static_cast<int>(rows), Di = static_cast<int>(D_e), nbi = static_cast<int>(n_blocks);
  void* args[] = {&ptrs, &tw, &pd_init, &pbf16, &pdb0, &Mi, &Di, &nbi};
  uint32_t gx = static_cast<uint32_t>(gx64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_packN_sfp16_gemm, gx, 1, 1, 256, 1, 1, kSmem_64x256x32_f16_s2, stream, args, nullptr));
  return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, at::Tensor, c10::optional<at::Tensor>> geo_init_packN_gemm_mxfp8_op(
    const c10::List<c10::optional<at::Tensor>>& dp_list,
    const at::Tensor& w_init_in, int64_t rows, bool needs_init, bool compute_db0) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t n_blocks = static_cast<int64_t>(dp_list.size());
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= 64);
  TORCH_CHECK(rows >= 0 && rows <= kMaxInt - 64);
  auto w_init = ensure_tma_2d_f32(w_init_in);
  const int64_t D_e = w_init.size(1);
  if (n_blocks == 15 && D_e == 256) {
    return geo_init_pack15_gemm_mxfp8_op(dp_list, w_init_in, rows, needs_init, compute_db0);
  }
  TORCH_CHECK(D_e > 0 && D_e <= kMaxInt && (D_e % 256 == 0) &&
              n_blocks <= kMaxInt / D_e && w_init.size(0) == n_blocks * D_e);
  const int64_t num_bn = needs_init ? (D_e / 256) : 1;
  const int64_t gx64 = ((rows + 63) / 64) * num_bn;
  TORCH_CHECK(gx64 <= kMaxInt, "geo_init_packN_gemm_mxfp8: grid.x exceeds int32 range");
  const int dev = w_init.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t total_D = n_blocks * D_e;
  const int64_t Mp = (rows + 63) & ~63LL;
  std::vector<at::Tensor> holds;
  holds.reserve(static_cast<size_t>(n_blocks));
  GeoPtr64 ptrs{};
  for (int64_t i = 0; i < n_blocks; ++i) {
    c10::optional<at::Tensor> item = dp_list.get(i);
    if (item.has_value() && item->defined()) {
      auto c = ensure_contig_2d_f32(*item);
      TORCH_CHECK(c.device() == w_init.device() && c.size(0) == rows && c.size(1) == D_e);
      ptrs.p[i] = c.data_ptr<float>();
      holds.push_back(std::move(c));
    } else {
      ptrs.p[i] = nullptr;
    }
  }
  auto dp_all_fp8 = at::empty({Mp / 64, total_D, 64}, w_init.options().dtype(at::kByte));
  auto dp_all_sf  = at::empty({Mp / 32, total_D}, w_init.options().dtype(at::kByte));
  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) { auto di = at::empty({rows, D_e}, w_init.options()); pd_init = di.data_ptr(); d_init_opt = di; }
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) { auto db0 = at::zeros({total_D}, w_init.options()); pdb0 = db0.data_ptr(); db0_opt = db0; }
  if (rows == 0) return {d_init_opt, dp_all_fp8, dp_all_sf, db0_opt};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f32(w_init, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pdf = dp_all_fp8.data_ptr(); void* pds = dp_all_sf.data_ptr();
  int Mi = static_cast<int>(rows), Di = static_cast<int>(D_e), nbi = static_cast<int>(n_blocks);
  void* args[] = {&ptrs, &tw, &pd_init, &pdf, &pds, &pdb0, &Mi, &Di, &nbi};
  uint32_t gx = static_cast<uint32_t>(gx64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_packN_gemm_mx, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  return {d_init_opt, dp_all_fp8, dp_all_sf, db0_opt};
}

std::tuple<c10::optional<at::Tensor>, at::Tensor, c10::optional<at::Tensor>> geo_init_packN_gemm_op(
    const c10::List<c10::optional<at::Tensor>>& dp_list,
    const at::Tensor& w_init_in, int64_t rows, bool needs_init, bool compute_db0) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t n_blocks = static_cast<int64_t>(dp_list.size());
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= 64);
  TORCH_CHECK(rows >= 0 && rows <= kMaxInt - 64);
  auto w_init = ensure_tma_2d_f32(w_init_in);
  const int64_t D_e = w_init.size(1);
  TORCH_CHECK(D_e > 0 && D_e <= kMaxInt && (D_e % 256 == 0) &&
              n_blocks <= kMaxInt / D_e && w_init.size(0) == n_blocks * D_e);
  const int64_t num_bn = needs_init ? (D_e / 256) : 1;
  const int64_t gx64 = ((rows + 63) / 64) * num_bn;
  TORCH_CHECK(gx64 <= kMaxInt, "geo_init_packN_gemm: grid.x exceeds int32 range");
  const int dev = w_init.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t total_D = n_blocks * D_e;
  std::vector<at::Tensor> holds;
  holds.reserve(static_cast<size_t>(n_blocks));
  GeoPtr64 ptrs{};
  for (int64_t i = 0; i < n_blocks; ++i) {
    c10::optional<at::Tensor> item = dp_list.get(i);
    if (item.has_value() && item->defined()) {
      auto c = ensure_contig_2d_f32(*item);
      TORCH_CHECK(c.device() == w_init.device() && c.size(0) == rows && c.size(1) == D_e,
                  "geo_init_packN_gemm: dp_list[", i, "] must be [", rows, ", ", D_e, "] on same CUDA device");
      ptrs.p[i] = c.data_ptr<float>();
      holds.push_back(std::move(c));
    } else {
      ptrs.p[i] = nullptr;
    }
  }
  if (n_blocks == 15 && D_e == 256) {
    return geo_init_pack15_gemm_op(dp_list, w_init_in, rows, needs_init, compute_db0);
  }
  c10::optional<at::Tensor> d_init_opt = c10::nullopt;
  void* pd_init = nullptr;
  if (needs_init) { auto di = at::empty({rows, D_e}, w_init.options()); pd_init = di.data_ptr(); d_init_opt = di; }
  auto dp_all_bf16 = at::empty({rows, total_D}, w_init.options().dtype(at::kBFloat16));
  c10::optional<at::Tensor> db0_opt = c10::nullopt;
  void* pdb0 = nullptr;
  if (compute_db0) { auto db0 = at::zeros({total_D}, w_init.options()); pdb0 = db0.data_ptr(); db0_opt = db0; }
  if (rows == 0) return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  CUtensorMap tw = make_tmap_2d_f32(w_init, 32, 16, CU_TENSOR_MAP_SWIZZLE_128B);
  void* pbf16 = dp_all_bf16.data_ptr();
  int Mi = static_cast<int>(rows), Di = static_cast<int>(D_e), nbi = static_cast<int>(n_blocks);
  void* args[] = {&ptrs, &tw, &pd_init, &pbf16, &pdb0, &Mi, &Di, &nbi};
  uint32_t gx = static_cast<uint32_t>(gx64);
  CU_CHECK(cuLaunchKernel(dk.geo_init_packN_gemm, gx, 1, 1, 256, 1, 1, kSmem_64x256x16_s2, stream, args, nullptr));
  return std::make_tuple(d_init_opt, dp_all_bf16, db0_opt);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_mxfp8_impl(
    const at::Tensor& dy_in, const c10::optional<at::Tensor>& db_beta1_opt) {
  auto dy = ensure_contig_2d_f32(dy_in);
  const int64_t M = dy.size(0), D = dy.size(1);
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  TORCH_CHECK(D > 0 && (D % 64 == 0) && M >= 0 && M <= kMaxInt - 64 && D <= kMaxInt && (D / 64) <= 65535,
              "cast_dy_colsum_mxfp8: requires D%64==0, D/64<=65535, and int32-safe M/D, got M=", M, ", D=", D);
  const int dev = dy.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  TORCH_CHECK(k_tiles <= kMaxInt, "cast_dy_colsum_mxfp8: grid.x exceeds int32 range");
  at::Tensor db_out;
  if (db_beta1_opt.has_value() && db_beta1_opt->defined()) {
    TORCH_CHECK(db_beta1_opt->is_cuda() && db_beta1_opt->device() == dy.device() &&
                db_beta1_opt->scalar_type() == at::kFloat && db_beta1_opt->dim() == 1 &&
                db_beta1_opt->size(0) == D && db_beta1_opt->is_contiguous(),
                "cast_dy_colsum_mxfp8_beta1: invalid db_beta1");
    TORCH_CHECK(!silu_tensors_overlap(dy_in, *db_beta1_opt) && !silu_tensors_overlap(dy, *db_beta1_opt),
                "cast_dy_colsum_mxfp8_beta1: db_beta1 must not overlap dy");
    db_out = *db_beta1_opt;
  } else {
    db_out = at::zeros({D}, dy.options().dtype(at::kFloat));
  }
  auto dy_fp8 = at::empty({k_tiles, D, 64}, dy.options().dtype(at::kByte));
  auto dy_sf  = at::empty({k_tiles * 2, D}, dy.options().dtype(at::kByte));
  if (M == 0) return {dy_fp8, dy_sf, db_out};

  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const void* pdy = dy.data_ptr();
  void* pfp8 = dy_fp8.data_ptr();
  void* psf = dy_sf.data_ptr();
  void* pdb = db_out.data_ptr();
  int mi = static_cast<int>(M), di = static_cast<int>(D);
  void* args[] = {&pdy, &pfp8, &psf, &pdb, &mi, &di};
  CU_CHECK(cuLaunchKernel(dk.cast_dy_colsum_mxfp8, static_cast<unsigned>(k_tiles), static_cast<unsigned>(D / 64), 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dy_fp8, dy_sf, db_out};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_mxfp8_op(const at::Tensor& dy_in) {
  return cast_dy_colsum_mxfp8_impl(dy_in, c10::nullopt);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> cast_dy_colsum_mxfp8_beta1_op(
    const at::Tensor& dy_in, at::Tensor db_beta1) {
  return cast_dy_colsum_mxfp8_impl(dy_in, db_beta1);
}

TORCH_LIBRARY(c_sm120_gemm_silu, m) {
  m.def("tn_bias_silu_fwd_dual(Tensor a, Tensor b, Tensor bias) -> (Tensor, Tensor, Tensor)");
  m.def("tn_bias_residual(Tensor a, Tensor b, Tensor? bias, Tensor res) -> Tensor");
  m.def("tn_silu_b2_dual(Tensor a, Tensor b, Tensor p, Tensor dh, Tensor? up_init, bool save_a_bf16) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("tn_geo_add_silu_fwd(Tensor msg, Tensor w0_msg, Tensor p_init_detached, int block_idx) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("nn_silu_b1_save(Tensor dy, Tensor w, Tensor p) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("nn_silu_bwd_accum_dual(Tensor dy, Tensor w, Tensor p, Tensor? prior, bool compute_db) -> (Tensor, Tensor, Tensor?)");
  m.def("nn_gemm_f32(Tensor a, Tensor b) -> Tensor");
  m.def("geo_init_pack15_gemm(Tensor?[] dp_list, Tensor w_init, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor?)");
  m.def("tn_bias_silu_fwd_dual_q(Tensor a, Tensor b, Tensor bias, int p_mode) -> (Tensor, Tensor?, Tensor, Tensor)");
  m.def("tn_geo_add_silu_fwd_q(Tensor msg, Tensor w0_msg, Tensor p_init_detached, int block_idx, int p_mode) -> (Tensor, Tensor?, Tensor, Tensor, Tensor)");
  m.def("nn_silu_b1_save_q(Tensor dy, Tensor w, Tensor p, Tensor? p_scale, int p_mode, int dh_mode) -> (Tensor, Tensor?, Tensor, Tensor, Tensor)");
  m.def("tn_silu_b2_dual_q(Tensor a, Tensor b, Tensor p, Tensor? p_scale, Tensor dh, Tensor? dh_scale, Tensor? up_init, bool save_a_bf16, int p_mode, int dh_mode, int dp_mode) -> (Tensor, Tensor, Tensor, Tensor?, Tensor?)");
  m.def("nn_silu_bwd_accum_dual_q(Tensor dy, Tensor w, Tensor p, Tensor? p_scale, Tensor? prior, Tensor? prior_scale, bool compute_db, int p_mode, int prior_mode) -> (Tensor, Tensor, Tensor?)");
  m.def("nn_silu_b1_save_q_dp16(Tensor dy, Tensor w, Tensor p, Tensor p_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("nn_silu_bwd_accum_dual_q_dp16(Tensor dy, Tensor w, Tensor p, Tensor p_scale, Tensor? prior, Tensor? prior_scale, bool compute_db, int prior_mode) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("geo_init_pack15_sfp16_gemm(Tensor?[] dp_f16_list, Tensor?[] dp_scale_list, Tensor w_init_f16, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor?)");
  m.def("tn_bias_silu_fwd_dual_ps16_mxfp8(Tensor a, Tensor b, Tensor bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("tn_geo_add_silu_fwd_ps16_mxfp8(Tensor msg, Tensor w0_msg, Tensor p_init_detached, int block_idx) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("nn_silu_b1_save_q2_mxfp8(Tensor dy, Tensor w, Tensor p, Tensor p_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("nn_silu_b1_save_q_dp16_mxfp8(Tensor dy, Tensor w, Tensor p, Tensor p_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("tn_silu_b2_dual_q_mxfp8(Tensor a, Tensor b, Tensor p, Tensor p_scale, Tensor dh, Tensor dh_scale, Tensor? up_init, bool save_a_mx, int dp_mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor?)");
  m.def("nn_silu_bwd_accum_dual_q_mxfp8(Tensor dy, Tensor w, Tensor p, Tensor p_scale, Tensor? prior, Tensor? prior_scale, bool compute_db, int prior_mode) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("nn_silu_bwd_accum_dual_q_dp16_mxfp8(Tensor dy, Tensor w, Tensor p, Tensor p_scale, Tensor? prior, Tensor? prior_scale, bool compute_db, int prior_mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor?)");
  m.def("geo_init_pack15_gemm_mxfp8(Tensor?[] dp_list, Tensor w_init, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor, Tensor?)");
  m.def("geo_init_pack15_sfp16_gemm_mxfp8(Tensor?[] dp_f16_list, Tensor?[] dp_scale_list, Tensor w_init_f16, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor, Tensor?)");
  m.def("tn_geo_add_silu_w2_fwd_ps16_mxfp8(Tensor msg, Tensor w0_msg, Tensor p_init_detached, int block_idx, Tensor w1, Tensor? b1) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("tn_geo_silu_b2_w2_dual_q_mxfp8(Tensor u_msg, Tensor w0_msg, Tensor p, Tensor p_scale, Tensor dh, Tensor dh_scale, Tensor? up_init, Tensor w1, bool save_a_mx) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?)");
  m.def("tn_sfp16_bias_a_mxfp8(Tensor a, Tensor w_f16, Tensor? bias, bool emit_a_mx) -> (Tensor, Tensor?, Tensor?)");
  m.def("sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_tn_silu_b2_dual_q_mxfp8(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor p, Tensor p_scale, Tensor dh, Tensor dh_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_tn_silu_b2_dual_q_uh16_mxfp8(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor p, Tensor p_scale, Tensor dh, Tensor dh_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_nn_silu_b1_save_q_dp16_mxfp8(Tensor dy, Tensor w_f16, Tensor p, Tensor p_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8(Tensor dy, Tensor w_f16, Tensor p, Tensor p_scale, Tensor? prior, Tensor? prior_scale, bool compute_db, int prior_mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor?)");
  m.def("sfp16_tn_bias_residual(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor? bias, Tensor? res) -> Tensor");
  m.def("tn_geo_add_silu_fwd_ps16_h16_mxfp8(Tensor msg, Tensor w0_msg, Tensor p_init_detached, int block_idx) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("tn_silu_b2_dual_q_uh16_mxfp8(Tensor a, Tensor b, Tensor p, Tensor p_scale, Tensor dh, Tensor dh_scale, Tensor? up_init, bool save_a_mx) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?)");
  m.def("geo_init_packN_sfp16_gemm_mxfp8(Tensor?[] dp_f16_list, Tensor?[] dp_scale_list, Tensor w_init_f16, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor, Tensor?)");
  m.def("geo_init_packN_sfp16_gemm(Tensor?[] dp_f16_list, Tensor?[] dp_scale_list, Tensor w_init_f16, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor?)");
  m.def("geo_init_packN_gemm_mxfp8(Tensor?[] dp_list, Tensor w_init, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor, Tensor?)");
  m.def("geo_init_packN_gemm(Tensor?[] dp_list, Tensor w_init, int rows, bool needs_init, bool compute_db0) -> (Tensor?, Tensor, Tensor?)");
  m.def("cast_dy_colsum_mxfp8(Tensor dy) -> (Tensor, Tensor, Tensor)");
  m.def("cast_dy_colsum_mxfp8_beta1(Tensor dy, Tensor(a!) db_beta1) -> (Tensor, Tensor, Tensor(a!))");
}

TORCH_LIBRARY_IMPL(c_sm120_gemm_silu, CUDA, m) {
  m.impl("tn_bias_silu_fwd_dual", tn_bias_silu_fwd_dual_op);
  m.impl("tn_bias_residual", tn_bias_residual_op);
  m.impl("tn_silu_b2_dual", tn_silu_b2_dual_op);
  m.impl("tn_geo_add_silu_fwd", tn_geo_add_silu_fwd_op);
  m.impl("nn_silu_b1_save", nn_silu_b1_save_op);
  m.impl("nn_silu_bwd_accum_dual", nn_silu_bwd_accum_dual_op);
  m.impl("nn_gemm_f32", nn_gemm_f32_op);
  m.impl("geo_init_pack15_gemm", geo_init_pack15_gemm_op);
  m.impl("tn_bias_silu_fwd_dual_q", tn_bias_silu_fwd_dual_q_op);
  m.impl("tn_geo_add_silu_fwd_q", tn_geo_add_silu_fwd_q_op);
  m.impl("nn_silu_b1_save_q", nn_silu_b1_save_q_op);
  m.impl("tn_silu_b2_dual_q", tn_silu_b2_dual_q_op);
  m.impl("nn_silu_bwd_accum_dual_q", nn_silu_bwd_accum_dual_q_op);
  m.impl("nn_silu_b1_save_q_dp16", nn_silu_b1_save_q_dp16_op);
  m.impl("nn_silu_bwd_accum_dual_q_dp16", nn_silu_bwd_accum_dual_q_dp16_op);
  m.impl("geo_init_pack15_sfp16_gemm", geo_init_pack15_sfp16_gemm_op);
  m.impl("tn_bias_silu_fwd_dual_ps16_mxfp8", tn_bias_silu_fwd_dual_ps16_mxfp8_op);
  m.impl("tn_geo_add_silu_fwd_ps16_mxfp8", tn_geo_add_silu_fwd_ps16_mxfp8_op);
  m.impl("nn_silu_b1_save_q2_mxfp8", nn_silu_b1_save_q2_mxfp8_op);
  m.impl("nn_silu_b1_save_q_dp16_mxfp8", nn_silu_b1_save_q_dp16_mxfp8_op);
  m.impl("tn_silu_b2_dual_q_mxfp8", tn_silu_b2_dual_q_mxfp8_op);
  m.impl("nn_silu_bwd_accum_dual_q_mxfp8", nn_silu_bwd_accum_dual_q_mxfp8_op);
  m.impl("nn_silu_bwd_accum_dual_q_dp16_mxfp8", nn_silu_bwd_accum_dual_q_dp16_mxfp8_op);
  m.impl("geo_init_pack15_gemm_mxfp8", geo_init_pack15_gemm_mxfp8_op);
  m.impl("geo_init_pack15_sfp16_gemm_mxfp8", geo_init_pack15_sfp16_gemm_mxfp8_op);
  m.impl("tn_geo_add_silu_w2_fwd_ps16_mxfp8", tn_geo_add_silu_w2_fwd_ps16_mxfp8_op);
  m.impl("tn_geo_silu_b2_w2_dual_q_mxfp8", tn_geo_silu_b2_w2_dual_q_mxfp8_op);
  m.impl("tn_sfp16_bias_a_mxfp8", tn_sfp16_bias_a_mxfp8_op);
  m.impl("sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8", sfp16_tn_bias_silu_fwd_dual_ps16_mxfp8_op);
  m.impl("sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8", sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8_op);
  m.impl("sfp16_tn_silu_b2_dual_q_mxfp8", sfp16_tn_silu_b2_dual_q_mxfp8_op);
  m.impl("sfp16_tn_silu_b2_dual_q_uh16_mxfp8", sfp16_tn_silu_b2_dual_q_uh16_mxfp8_op);
  m.impl("sfp16_nn_silu_b1_save_q_dp16_mxfp8", sfp16_nn_silu_b1_save_q_dp16_mxfp8_op);
  m.impl("sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8", sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8_op);
  m.impl("sfp16_tn_bias_residual", sfp16_tn_bias_residual_op);
  m.impl("tn_geo_add_silu_fwd_ps16_h16_mxfp8", tn_geo_add_silu_fwd_ps16_h16_mxfp8_op);
  m.impl("tn_silu_b2_dual_q_uh16_mxfp8", tn_silu_b2_dual_q_uh16_mxfp8_op);
  m.impl("geo_init_packN_sfp16_gemm_mxfp8", geo_init_packN_sfp16_gemm_mxfp8_op);
  m.impl("geo_init_packN_sfp16_gemm", geo_init_packN_sfp16_gemm_op);
  m.impl("geo_init_packN_gemm_mxfp8", geo_init_packN_gemm_mxfp8_op);
  m.impl("geo_init_packN_gemm", geo_init_packN_gemm_op);
  m.impl("cast_dy_colsum_mxfp8", cast_dy_colsum_mxfp8_op);
  m.impl("cast_dy_colsum_mxfp8_beta1", cast_dy_colsum_mxfp8_beta1_op);
}
