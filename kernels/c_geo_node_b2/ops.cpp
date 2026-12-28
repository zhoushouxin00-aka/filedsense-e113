// C++17 ATen + CUDA Driver wrapper for C-Stage Geometry G & Node-FFN double-backward kernels.
// Loads embedded sm_120 CUBIN via CUDA Driver API (zero cuBLASLt/external runtime deps).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <map>
#include <atomic>
#include <climits>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxParts128 = 128;
constexpr int kMaxParts64 = 64;

struct Ptr15 {
  const void* p[15];
};

struct Ptr16 {
  const void* p[16];
};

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
  bool loaded = false;
  CUmodule mod = nullptr;

  CUfunction cast_f32_to_bf16_vec4 = nullptr;
  CUfunction reduce_partials_f32 = nullptr;

  CUfunction node_rms_fwd_w1024 = nullptr;
  CUfunction node_gate_fwd_w4096 = nullptr;
  CUfunction node_add_bias_residual_w1024 = nullptr;
  CUfunction node_gate_b1_w4096 = nullptr;
  CUfunction node_rms_res_b1_w1024 = nullptr;
  CUfunction node_rms_b2_w1024 = nullptr;
  CUfunction node_gate_b2_w4096 = nullptr;
  CUfunction node_cast_dy_colsum_w1024 = nullptr;
  CUfunction node_gate_bwd_accum_w4096_prior = nullptr;
  CUfunction node_gate_bwd_accum_w4096_noprior = nullptr;
  CUfunction node_colsum_cast_bf16_w4096 = nullptr;
  CUfunction node_rms_res_bwd_w1024_skip = nullptr;
  CUfunction node_rms_res_bwd_w1024_noskip = nullptr;
  CUfunction node_rms_fwd_gen = nullptr;
  CUfunction node_gate_fwd_gen = nullptr;
  CUfunction node_add_bias_residual_gen_inplace = nullptr;
  CUfunction node_gate_b1_gen = nullptr;
  CUfunction node_rms_res_b1_gen = nullptr;
  CUfunction node_rms_b2_gen = nullptr;
  CUfunction node_gate_b2_gen = nullptr;
  CUfunction node_cast_colsum_gen = nullptr;
  CUfunction node_gate_bwd_accum_gen_prior = nullptr;
  CUfunction node_gate_bwd_accum_gen_noprior = nullptr;
  CUfunction node_rms_res_bwd_gen_skip = nullptr;
  CUfunction node_rms_res_bwd_gen_noskip = nullptr;
  int max_dyn_node_rms_b2_gen = 0;
  int max_dyn_node_rms_res_bwd_gen_skip = 0;
  int max_dyn_node_rms_res_bwd_gen_noskip = 0;

  CUfunction geo_add_silu_fwd_w256 = nullptr;
  CUfunction geo_silu_b1_w256 = nullptr;
  CUfunction geo_pack15_w256 = nullptr;
  CUfunction geo_pack15_w256_colsum = nullptr;
  CUfunction geo_silu_b2_w256 = nullptr;
  CUfunction geo_silu_bwd_accum_w256_prior = nullptr;
  CUfunction geo_silu_bwd_accum_w256_noprior = nullptr;
  CUfunction geo_cast_dy_colsum_w256 = nullptr;

  CUfunction geo_add_silu_fwd_generic = nullptr;
  CUfunction geo_silu_b1_generic = nullptr;
  CUfunction geo_pack_chunk16_generic = nullptr;
  CUfunction geo_pack_chunk16_generic_colsum = nullptr;
  CUfunction geo_silu_b2_generic = nullptr;
  CUfunction geo_silu_bwd_accum_generic_prior = nullptr;
  CUfunction geo_silu_bwd_accum_generic_noprior = nullptr;
  CUfunction geo_cast_dy_colsum_generic = nullptr;
};

static int configure_node_dyn_smem_once(CUfunction fn, int max_optin) {
  int static_smem = 0;
  CU_CHECK(cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
  int max_dyn = std::max(0, max_optin - static_smem);
  if (max_optin > 49152 && max_dyn > 0) {
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_dyn));
  }
  return max_dyn;
}

std::mutex g_mod_mutex;
std::array<DeviceKernels, kMaxDevices> g_kernels;
std::array<std::atomic<bool>, kMaxDevices> g_kernels_loaded{};

const DeviceKernels& get_kernels(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device index: ", dev);
  if (g_kernels_loaded[dev].load(std::memory_order_acquire)) return g_kernels[dev];
  std::lock_guard<std::mutex> lock(g_mod_mutex);
  if (g_kernels_loaded[dev].load(std::memory_order_relaxed)) return g_kernels[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));

  CU_CHECK(cuModuleGetFunction(&dk.cast_f32_to_bf16_vec4, dk.mod, "cast_f32_to_bf16_vec4"));
  CU_CHECK(cuModuleGetFunction(&dk.reduce_partials_f32, dk.mod, "reduce_partials_f32"));

  CU_CHECK(cuModuleGetFunction(&dk.node_rms_fwd_w1024, dk.mod, "node_rms_fwd_w1024_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_fwd_w4096, dk.mod, "node_gate_fwd_w4096_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.node_add_bias_residual_w1024, dk.mod, "node_add_bias_residual_w1024_inplace"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_b1_w4096, dk.mod, "node_gate_b1_w4096_f32_save_dp_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_res_b1_w1024, dk.mod, "node_rms_res_b1_w1024_f32_save_dy_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_b2_w1024, dk.mod, "node_rms_b2_w1024_f32_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_b2_w4096, dk.mod, "node_gate_b2_w4096_f32_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.node_cast_dy_colsum_w1024, dk.mod, "node_cast_dy_colsum_w1024"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_bwd_accum_w4096_prior, dk.mod, "node_gate_bwd_accum_w4096_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_bwd_accum_w4096_noprior, dk.mod, "node_gate_bwd_accum_w4096_noprior"));
  CU_CHECK(cuModuleGetFunction(&dk.node_colsum_cast_bf16_w4096, dk.mod, "node_colsum_cast_bf16_w4096"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_res_bwd_w1024_skip, dk.mod, "node_rms_res_bwd_w1024_skip"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_res_bwd_w1024_noskip, dk.mod, "node_rms_res_bwd_w1024_noskip"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_fwd_gen, dk.mod, "node_rms_fwd_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_fwd_gen, dk.mod, "node_gate_fwd_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_add_bias_residual_gen_inplace, dk.mod, "node_add_bias_residual_gen_inplace"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_b1_gen, dk.mod, "node_gate_b1_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_res_b1_gen, dk.mod, "node_rms_res_b1_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_b2_gen, dk.mod, "node_rms_b2_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_b2_gen, dk.mod, "node_gate_b2_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_cast_colsum_gen, dk.mod, "node_cast_colsum_gen"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_bwd_accum_gen_prior, dk.mod, "node_gate_bwd_accum_gen_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.node_gate_bwd_accum_gen_noprior, dk.mod, "node_gate_bwd_accum_gen_noprior"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_res_bwd_gen_skip, dk.mod, "node_rms_res_bwd_gen_skip"));
  CU_CHECK(cuModuleGetFunction(&dk.node_rms_res_bwd_gen_noskip, dk.mod, "node_rms_res_bwd_gen_noskip"));

  CU_CHECK(cuModuleGetFunction(&dk.geo_add_silu_fwd_w256, dk.mod, "geo_add_silu_fwd_w256"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_b1_w256, dk.mod, "geo_silu_b1_w256_save_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_pack15_w256, dk.mod, "geo_pack15_w256_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_pack15_w256_colsum, dk.mod, "geo_pack15_w256_f32_bf16_colsum"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_b2_w256, dk.mod, "geo_silu_b2_w256_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_bwd_accum_w256_prior, dk.mod, "geo_silu_bwd_accum_w256_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_bwd_accum_w256_noprior, dk.mod, "geo_silu_bwd_accum_w256_noprior"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_cast_dy_colsum_w256, dk.mod, "geo_cast_dy_colsum_w256"));

  CU_CHECK(cuModuleGetFunction(&dk.geo_add_silu_fwd_generic, dk.mod, "geo_add_silu_fwd_generic"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_b1_generic, dk.mod, "geo_silu_b1_generic_save_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_pack_chunk16_generic, dk.mod, "geo_pack_chunk16_generic_f32_and_bf16"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_pack_chunk16_generic_colsum, dk.mod, "geo_pack_chunk16_generic_colsum"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_b2_generic, dk.mod, "geo_silu_b2_generic_dual"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_bwd_accum_generic_prior, dk.mod, "geo_silu_bwd_accum_generic_prior"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_silu_bwd_accum_generic_noprior, dk.mod, "geo_silu_bwd_accum_generic_noprior"));
  CU_CHECK(cuModuleGetFunction(&dk.geo_cast_dy_colsum_generic, dk.mod, "geo_cast_dy_colsum_generic"));

  CUdevice cu_dev = 0;
  int max_optin = 49152;
  CU_CHECK(cuDeviceGet(&cu_dev, dev));
  CU_CHECK(cuDeviceGetAttribute(&max_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cu_dev));
  dk.max_dyn_node_rms_b2_gen = configure_node_dyn_smem_once(dk.node_rms_b2_gen, max_optin);
  dk.max_dyn_node_rms_res_bwd_gen_skip = configure_node_dyn_smem_once(dk.node_rms_res_bwd_gen_skip, max_optin);
  dk.max_dyn_node_rms_res_bwd_gen_noskip = configure_node_dyn_smem_once(dk.node_rms_res_bwd_gen_noskip, max_optin);
  dk.loaded = true;
  g_kernels[dev] = dk;
  g_kernels_loaded[dev].store(true, std::memory_order_release);
  return g_kernels[dev];
}

// Persistent per-(device, stream) partials scratch buffer (zero per-call mallocs).
// Geo uses its own independent g_geo_scratch cache (never touching legacy Node g_scratch)
// and allocates capture-private tensors during CUDA Graph capture (P0-4 / P0-R2-3).
std::mutex g_scratch_mutex;
std::map<std::pair<int, CUstream>, at::Tensor> g_scratch;
std::mutex g_geo_scratch_mutex;
std::map<std::pair<int, CUstream>, at::Tensor> g_geo_scratch;

at::Tensor get_partials_scratch_tensor(int dev, CUstream stream, int64_t parts, int64_t width) {
  TORCH_CHECK(parts > 0 && width > 0, "get_partials_scratch_tensor: invalid parts/width");
  TORCH_CHECK(parts <= std::numeric_limits<int64_t>::max() / width,
              "get_partials_scratch_tensor: size overflow");
  const int64_t need = parts * width;
  const int64_t default_cap = static_cast<int64_t>(kMaxParts128) * 4096;
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  CUstreamCaptureStatus cap_status = CU_STREAM_CAPTURE_STATUS_NONE;
  if (cuStreamIsCapturing(stream, &cap_status) == CUDA_SUCCESS &&
      cap_status != CU_STREAM_CAPTURE_STATUS_NONE) {
    return at::empty({need}, opts);
  }
  std::lock_guard<std::mutex> lock(g_geo_scratch_mutex);
  auto key = std::make_pair(dev, stream);
  auto it = g_geo_scratch.find(key);
  if (it != g_geo_scratch.end() && it->second.numel() >= need) {
    return it->second;
  }
  at::Tensor buf = at::empty({std::max(need, default_cap)}, opts);
  g_geo_scratch[key] = buf;
  return buf;
}

void* get_partials_scratch(int dev, CUstream stream, int parts, int width) {
  const int64_t need = static_cast<int64_t>(parts) * width;
  const int64_t default_cap = static_cast<int64_t>(kMaxParts128) * 4096;
  std::lock_guard<std::mutex> lock(g_scratch_mutex);
  auto key = std::make_pair(dev, stream);
  auto it = g_scratch.find(key);
  if (it != g_scratch.end() && it->second.numel() >= need) {
    return it->second.data_ptr();
  }
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  at::Tensor buf = at::empty({std::max(need, default_cap)}, opts);
  void* ptr = buf.data_ptr();
  g_scratch[key] = std::move(buf);
  return ptr;
}

at::Tensor ensure_f32_contig_a16(const at::Tensor& t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat, "Expected CUDA float32 tensor");
  auto c = t.contiguous();
  if ((reinterpret_cast<uintptr_t>(c.data_ptr()) & 15u) != 0) {
    c = c.clone();
  }
  return c;
}

at::Tensor reduce_partials_impl(
    const DeviceKernels& dk,
    CUstream stream,
    void* partials_ptr,
    int parts,
    int width,
    int dev) {
  TORCH_CHECK(width >= 0 && (width % 4) == 0, "reduce_partials: width must be a non-negative multiple of 4");
  auto out = at::empty({width}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev));
  if (width == 0) return out;
  int width_f4 = width / 4;
  unsigned int grid_x = static_cast<unsigned int>((width_f4 + 7) / 8);
  void* out_ptr = out.data_ptr();
  void* args[] = {&partials_ptr, &out_ptr, &parts, &width_f4};
  CU_CHECK(cuLaunchKernel(
      dk.reduce_partials_f32, grid_x, 1, 1, 8, 32, 1, 0, stream, args, nullptr));
  return out;
}

// =============================================================================
// SHARED OP: cast_f32_to_bf16
// =============================================================================
at::Tensor cast_f32_to_bf16_op(const at::Tensor& src) {
  auto sc = ensure_f32_contig_a16(src);
  TORCH_CHECK(sc.numel() % 4 == 0, "cast_f32_to_bf16 expects numel multiple of 4");
  const int dev = sc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dst = at::empty(sc.sizes(), sc.options().dtype(at::kBFloat16));
  const int64_t n_vec4 = sc.numel() / 4;
  if (n_vec4 == 0) return dst;

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* sp = sc.data_ptr();
  void* dp = dst.data_ptr();
  int64_t nv = n_vec4;
  unsigned grid_x = static_cast<unsigned>((n_vec4 + 255) / 256);
  void* args[] = {&sp, &dp, &nv};
  CU_CHECK(cuLaunchKernel(
      dk.cast_f32_to_bf16_vec4, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return dst;
}

// =============================================================================
// PART 1: NODE-FFN OPS (D=1024 exact fast path untouched; arbitrary D % 16 == 0 generalized)
// =============================================================================
static inline unsigned int checked_node_dyn_smem_bytes(int64_t smem64, int max_dyn, const char* op_name) {
  TORCH_CHECK(smem64 >= 0 && smem64 <= static_cast<int64_t>(max_dyn),
              op_name, ": requested dynamic shared memory (", smem64,
              " B) exceeds device opt-in limit (", max_dyn, " B after static SMEM)");
  return static_cast<unsigned int>(smem64);
}

static inline void check_node_rows_width_i32(int64_t rows, int64_t width, const char* op_name) {
  TORCH_CHECK(rows >= 0 && rows <= static_cast<int64_t>(INT_MAX) - 64,
              op_name, ": rows out of int32 range");
  TORCH_CHECK(width > 0 && width <= static_cast<int64_t>(INT_MAX) / 16,
              op_name, ": width out of int32 range");
}

static inline bool node_ranges_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (a.device() != b.device()) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
  const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.numel()) * a.element_size();
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
  const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.numel()) * b.element_size();
  return (a0 < b1) && (b0 < a1);
}

static inline at::Tensor ensure_f32_1d_contig(const at::Tensor& t, int64_t expected_len, int dev, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.scalar_type() == at::kFloat,
              name, ": expected CUDA float32 tensor on matching device");
  TORCH_CHECK(t.dim() == 1 && t.size(0) == expected_len,
              name, ": expected 1D tensor of length ", expected_len);
  return t.contiguous();
}

static at::Tensor get_node_partials_scratch_tensor(int dev, CUstream stream, int parts, int width) {
  const int64_t need = static_cast<int64_t>(parts) * static_cast<int64_t>(width);
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
  CU_CHECK(cuStreamIsCapturing(stream, &cap));
  if (cap != CU_STREAM_CAPTURE_STATUS_NONE) {
    // Capture-private allocation owned by CUDA Graph pool; never touches or frees shared scratch.
    return at::empty({need}, opts);
  }
  const int64_t default_cap = static_cast<int64_t>(kMaxParts128) * 4096;
  static std::mutex g_node_scratch_mutex;
  static std::map<std::pair<int, CUstream>, at::Tensor> g_node_scratch;
  std::lock_guard<std::mutex> lock(g_node_scratch_mutex);
  auto key = std::make_pair(dev, stream);
  auto it = g_node_scratch.find(key);
  if (it != g_node_scratch.end() && it->second.numel() >= need) {
    return it->second;
  }
  at::Tensor buf = at::empty({std::max(need, default_cap)}, opts);
  g_node_scratch[key] = buf;
  return buf;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> node_rms_fwd_w1024_op(
    const at::Tensor& x, const at::Tensor& gamma, double eps) {
  auto xc = ensure_f32_contig_a16(x);
  auto gc = ensure_f32_contig_a16(gamma);
  const int dev = xc.get_device();
  TORCH_CHECK(gc.get_device() == dev, "node_rms_fwd: gamma must be on same device as x");
  TORCH_CHECK(xc.dim() == 2 && xc.size(1) >= 16 && (xc.size(1) % 16 == 0), "x must be [N, D] with D%16==0");
  TORCH_CHECK(gc.dim() == 1 && gc.size(0) == xc.size(1), "gamma must be [D]");
  const int64_t rows64 = xc.size(0);
  const int64_t D = xc.size(1);
  check_node_rows_width_i32(rows64, D, "node_rms_fwd");
  c10::cuda::CUDAGuard guard(dev);
  auto x_hat_f32 = at::empty_like(xc);
  auto x_hat_bf16 = at::empty(xc.sizes(), xc.options().dtype(at::kBFloat16));
  auto rstd = at::empty({rows64}, xc.options());
  if (rows64 == 0) return {x_hat_f32, x_hat_bf16, rstd};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* xp = xc.data_ptr();
  const void* gp = gc.data_ptr();
  void* yf = x_hat_f32.data_ptr();
  void* yb = x_hat_bf16.data_ptr();
  void* rp = rstd.data_ptr();
  float eps_f = static_cast<float>(eps);
  int rows = static_cast<int>(rows64);
  if (D == 1024) {
    void* args[] = {&xp, &gp, &yf, &yb, &rp, &eps_f, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_rms_fwd_w1024, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    float inv_d = 1.0f / static_cast<float>(D);
    void* args[] = {&xp, &gp, &yf, &yb, &rp, &eps_f, &rows, &d4, &inv_d};
    CU_CHECK(cuLaunchKernel(
        dk.node_rms_fwd_gen, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  return {x_hat_f32, x_hat_bf16, rstd};
}

std::tuple<at::Tensor, at::Tensor> node_gate_fwd_w4096_op(const at::Tensor& p) {
  auto pc = ensure_f32_contig_a16(p);
  TORCH_CHECK(pc.dim() == 2 && pc.size(1) >= 8 && (pc.size(1) % 8 == 0), "p must be [N, P] with P%8==0");
  const int dev = pc.get_device();
  const int64_t rows64 = pc.size(0);
  const int64_t P = pc.size(1);
  const int64_t H = P / 2;
  check_node_rows_width_i32(rows64, P, "node_gate_fwd");
  c10::cuda::CUDAGuard guard(dev);
  auto h_f32 = at::empty({rows64, H}, pc.options());
  auto h_bf16 = at::empty({rows64, H}, pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {h_f32, h_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  void* hf = h_f32.data_ptr();
  void* hb = h_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  if (P == 4096) {
    void* args[] = {&pp, &hf, &hb, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_gate_fwd_w4096, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int h4 = static_cast<int>(H / 4);
    void* args[] = {&pp, &hf, &hb, &rows, &h4};
    CU_CHECK(cuLaunchKernel(
        dk.node_gate_fwd_gen, static_cast<unsigned>((rows + 3) / 4), static_cast<unsigned>((h4 + 63) / 64), 1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {h_f32, h_bf16};
}

at::Tensor node_add_bias_residual_w1024_op(
    at::Tensor y, const at::Tensor& bias, const at::Tensor& skip) {
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kFloat && y.is_contiguous(),
              "node_add_bias_residual: y must be contiguous CUDA float32");
  TORCH_CHECK(y.dim() == 2 && y.size(1) >= 16 && (y.size(1) % 16 == 0), "y must be [N, D] with D%16==0");
  const int dev = y.get_device();
  const int64_t rows64 = y.size(0);
  const int64_t D = y.size(1);
  check_node_rows_width_i32(rows64, D, "node_add_bias_residual");
  if (y.numel() > 0) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(y.data_ptr()) & 15u) == 0,
                "node_add_bias_residual: y must be 16-byte aligned");
  }
  auto bc = ensure_f32_contig_a16(bias);
  auto sc = ensure_f32_contig_a16(skip);
  TORCH_CHECK(bc.get_device() == dev && sc.get_device() == dev,
              "node_add_bias_residual: bias and skip must be on same device as y");
  TORCH_CHECK(bc.dim() == 1 && bc.size(0) == D, "bias must be [D]");
  TORCH_CHECK(sc.sizes() == y.sizes(), "skip shape mismatch");
  TORCH_CHECK(!node_ranges_overlap(y, bc) && !node_ranges_overlap(y, sc),
              "node_add_bias_residual: y must not overlap bias or skip");
  c10::cuda::CUDAGuard guard(dev);
  if (rows64 == 0) return y;

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  void* yp = y.data_ptr();
  const void* bp = bc.data_ptr();
  const void* sp = sc.data_ptr();
  int rows = static_cast<int>(rows64);
  if (D == 1024) {
    void* args[] = {&yp, &bp, &sp, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_add_bias_residual_w1024, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    void* args[] = {&yp, &bp, &sp, &rows, &d4};
    CU_CHECK(cuLaunchKernel(
        dk.node_add_bias_residual_gen_inplace, static_cast<unsigned>((rows + 3) / 4), static_cast<unsigned>((d4 + 63) / 64), 1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return y;
}

std::tuple<at::Tensor, at::Tensor> node_gate_b1_w4096_op(
    const at::Tensor& p, const at::Tensor& dh) {
  auto pc = ensure_f32_contig_a16(p);
  auto dhc = ensure_f32_contig_a16(dh);
  const int dev = pc.get_device();
  TORCH_CHECK(dhc.get_device() == dev, "node_gate_b1: dh must be on same device as p");
  TORCH_CHECK(pc.dim() == 2 && pc.size(1) >= 8 && (pc.size(1) % 8 == 0), "p must be [N, P] with P%8==0");
  TORCH_CHECK(dhc.dim() == 2 && dhc.size(0) == pc.size(0) && dhc.size(1) == pc.size(1) / 2, "dh must be [N, P/2]");
  const int64_t rows64 = pc.size(0);
  const int64_t P = pc.size(1);
  const int64_t H = P / 2;
  check_node_rows_width_i32(rows64, P, "node_gate_b1");
  c10::cuda::CUDAGuard guard(dev);
  auto dp_f32 = at::empty_like(pc);
  auto dp_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dp_f32, dp_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  void* dpf = dp_f32.data_ptr();
  void* dpb = dp_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  if (P == 4096) {
    void* args[] = {&pp, &dhp, &dpf, &dpb, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_gate_b1_w4096, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int h4 = static_cast<int>(H / 4);
    void* args[] = {&pp, &dhp, &dpf, &dpb, &rows, &h4};
    CU_CHECK(cuLaunchKernel(
        dk.node_gate_b1_gen, static_cast<unsigned>((rows + 3) / 4), static_cast<unsigned>((h4 + 63) / 64), 1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {dp_f32, dp_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> node_rms_res_b1_w1024_op(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const at::Tensor& dx_hat,
    const at::Tensor& dy) {
  auto xc = ensure_f32_contig_a16(x);
  auto gc = ensure_f32_contig_a16(gamma);
  auto dxhc = ensure_f32_contig_a16(dx_hat);
  auto dyc = ensure_f32_contig_a16(dy);
  const int dev = xc.get_device();
  TORCH_CHECK(gc.get_device() == dev && dxhc.get_device() == dev && dyc.get_device() == dev,
              "node_rms_res_b1: all tensors must be on same device");
  TORCH_CHECK(xc.dim() == 2 && xc.size(1) >= 16 && (xc.size(1) % 16 == 0), "x must be [N, D] with D%16==0");
  TORCH_CHECK(gc.dim() == 1 && gc.size(0) == xc.size(1), "gamma shape mismatch");
  TORCH_CHECK(dxhc.sizes() == xc.sizes() && dyc.sizes() == xc.sizes(), "dx_hat/dy shape mismatch");
  const int64_t rows64 = xc.size(0);
  const int64_t D = xc.size(1);
  check_node_rows_width_i32(rows64, D, "node_rms_res_b1");
  auto rc = ensure_f32_1d_contig(rstd, rows64, dev, "node_rms_res_b1(rstd)");
  c10::cuda::CUDAGuard guard(dev);
  auto dx = at::empty_like(xc);
  auto cross = at::empty({rows64}, xc.options());
  auto dy_bf16 = at::empty(xc.sizes(), xc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dx, cross, dy_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* xp = xc.data_ptr();
  const void* gp = gc.data_ptr();
  const void* rp = rc.data_ptr();
  const void* dxhp = dxhc.data_ptr();
  const void* dyp = dyc.data_ptr();
  void* dxp = dx.data_ptr();
  void* cp = cross.data_ptr();
  void* dybp = dy_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  if (D == 1024) {
    void* args[] = {&xp, &gp, &rp, &dxhp, &dyp, &dxp, &cp, &dybp, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_rms_res_b1_w1024, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int d4 = static_cast<int>(D / 4);
    float inv_d = 1.0f / static_cast<float>(D);
    void* args[] = {&xp, &gp, &rp, &dxhp, &dyp, &dxp, &cp, &dybp, &rows, &d4, &inv_d};
    CU_CHECK(cuLaunchKernel(
        dk.node_rms_res_b1_gen, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  return {dx, cross, dy_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> node_rms_b2_w1024_op(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const at::Tensor& cross,
    const at::Tensor& dx_hat,
    const at::Tensor& u_x) {
  auto xc = ensure_f32_contig_a16(x);
  auto gc = ensure_f32_contig_a16(gamma);
  auto dxhc = ensure_f32_contig_a16(dx_hat);
  auto uc = ensure_f32_contig_a16(u_x);
  const int dev = xc.get_device();
  TORCH_CHECK(gc.get_device() == dev && dxhc.get_device() == dev && uc.get_device() == dev,
              "node_rms_b2: all tensors must be on same device");
  TORCH_CHECK(xc.dim() == 2 && xc.size(1) >= 16 && (xc.size(1) % 16 == 0), "x must be [N, D] with D%16==0");
  TORCH_CHECK(gc.dim() == 1 && gc.size(0) == xc.size(1), "gamma shape mismatch");
  TORCH_CHECK(dxhc.sizes() == xc.sizes() && uc.sizes() == xc.sizes(), "dx_hat/u_x shape mismatch");
  const int64_t rows64 = xc.size(0);
  const int64_t D = xc.size(1);
  check_node_rows_width_i32(rows64, D, "node_rms_b2");
  auto rc = ensure_f32_1d_contig(rstd, rows64, dev, "node_rms_b2(rstd)");
  auto cc = ensure_f32_1d_contig(cross, rows64, dev, "node_rms_b2(cross)");
  c10::cuda::CUDAGuard guard(dev);
  auto u_xhat_f32 = at::empty_like(xc);
  auto u_xhat_bf16 = at::empty(xc.sizes(), xc.options().dtype(at::kBFloat16));
  auto d_x_rms2 = at::empty_like(xc);
  if (rows64 == 0) {
    return {u_xhat_f32, u_xhat_bf16, d_x_rms2, at::zeros({D}, xc.options())};
  }

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch = get_node_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* partials_ptr = scratch.data_ptr();

  const void* xp = xc.data_ptr();
  const void* gp = gc.data_ptr();
  const void* rp = rc.data_ptr();
  const void* cp = cc.data_ptr();
  const void* dxhp = dxhc.data_ptr();
  const void* up = uc.data_ptr();
  void* uxf = u_xhat_f32.data_ptr();
  void* uxb = u_xhat_bf16.data_ptr();
  void* dxp = d_x_rms2.data_ptr();
  if (D == 1024) {
    void* args[] = {&xp, &gp, &rp, &cp, &dxhp, &up, &uxf, &uxb, &dxp, &partials_ptr, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_rms_b2_w1024, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    const unsigned int smem_bytes = checked_node_dyn_smem_bytes(4LL * D, dk.max_dyn_node_rms_b2_gen, "node_rms_b2_gen");
    int d4 = static_cast<int>(D / 4);
    float inv_d = 1.0f / static_cast<float>(D);
    void* args[] = {&xp, &gp, &rp, &cp, &dxhp, &up, &uxf, &uxb, &dxp, &partials_ptr, &rows, &d4, &inv_d};
    CU_CHECK(cuLaunchKernel(
        dk.node_rms_b2_gen, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
  }
  auto dgamma = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(D), dev);
  return {u_xhat_f32, u_xhat_bf16, d_x_rms2, dgamma};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> node_gate_b2_w4096_op(
    const at::Tensor& p, const at::Tensor& dh, const at::Tensor& u_p) {
  auto pc = ensure_f32_contig_a16(p);
  auto dhc = ensure_f32_contig_a16(dh);
  auto upc = ensure_f32_contig_a16(u_p);
  const int dev = pc.get_device();
  TORCH_CHECK(dhc.get_device() == dev && upc.get_device() == dev,
              "node_gate_b2: all tensors must be on same device");
  TORCH_CHECK(pc.dim() == 2 && pc.size(1) >= 8 && (pc.size(1) % 8 == 0), "p must be [N, P] with P%8==0");
  TORCH_CHECK(dhc.dim() == 2 && dhc.size(0) == pc.size(0) && dhc.size(1) == pc.size(1) / 2, "dh shape mismatch");
  TORCH_CHECK(upc.sizes() == pc.sizes(), "u_p shape mismatch");
  const int64_t rows64 = pc.size(0);
  const int64_t P = pc.size(1);
  const int64_t H = P / 2;
  check_node_rows_width_i32(rows64, P, "node_gate_b2");
  c10::cuda::CUDAGuard guard(dev);
  auto u_h_f32 = at::empty({rows64, H}, pc.options());
  auto u_h_bf16 = at::empty({rows64, H}, pc.options().dtype(at::kBFloat16));
  auto d_p_b1 = at::empty_like(pc);
  if (rows64 == 0) return {u_h_f32, u_h_bf16, d_p_b1};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  const void* upp = upc.data_ptr();
  void* uhf = u_h_f32.data_ptr();
  void* uhb = u_h_bf16.data_ptr();
  void* dpp = d_p_b1.data_ptr();
  int rows = static_cast<int>(rows64);
  if (P == 4096) {
    void* args[] = {&pp, &dhp, &upp, &uhf, &uhb, &dpp, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_gate_b2_w4096, static_cast<unsigned>(rows), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int h4 = static_cast<int>(H / 4);
    void* args[] = {&pp, &dhp, &upp, &uhf, &uhb, &dpp, &rows, &h4};
    CU_CHECK(cuLaunchKernel(
        dk.node_gate_b2_gen, static_cast<unsigned>((rows + 3) / 4), static_cast<unsigned>((h4 + 63) / 64), 1, 64, 4, 1, 0, stream, args, nullptr));
  }
  return {u_h_f32, u_h_bf16, d_p_b1};
}

std::tuple<at::Tensor, at::Tensor> node_cast_dy_colsum_w1024_op(const at::Tensor& dy) {
  auto dyc = ensure_f32_contig_a16(dy);
  TORCH_CHECK(dyc.dim() == 2 && dyc.size(1) >= 16 && (dyc.size(1) % 16 == 0), "dy must be [N, D] with D%16==0");
  const int dev = dyc.get_device();
  const int64_t rows64 = dyc.size(0);
  const int64_t D = dyc.size(1);
  check_node_rows_width_i32(rows64, D, "node_cast_dy_colsum");
  c10::cuda::CUDAGuard guard(dev);
  auto dy_bf16 = at::empty(dyc.sizes(), dyc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dy_bf16, at::zeros({D}, dyc.options())};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch = get_node_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* partials_ptr = scratch.data_ptr();

  const void* dyp = dyc.data_ptr();
  void* dybp = dy_bf16.data_ptr();
  if (D == 1024) {
    void* args[] = {&dyp, &dybp, &partials_ptr, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_cast_dy_colsum_w1024, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int w4 = static_cast<int>(D / 4);
    void* args[] = {&dyp, &dybp, &partials_ptr, &rows, &w4};
    CU_CHECK(cuLaunchKernel(
        dk.node_cast_colsum_gen, static_cast<unsigned>(parts), static_cast<unsigned>((w4 + 255) / 256), 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  auto db2 = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(D), dev);
  return {dy_bf16, db2};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> node_gate_bwd_accum_w4096_op(
    const at::Tensor& p,
    const at::Tensor& dh,
    const c10::optional<at::Tensor>& prior) {
  auto pc = ensure_f32_contig_a16(p);
  auto dhc = ensure_f32_contig_a16(dh);
  const int dev = pc.get_device();
  TORCH_CHECK(dhc.get_device() == dev, "node_gate_bwd_accum: dh must be on same device as p");
  TORCH_CHECK(pc.dim() == 2 && pc.size(1) >= 8 && (pc.size(1) % 8 == 0), "p must be [N, P] with P%8==0");
  TORCH_CHECK(dhc.dim() == 2 && dhc.size(0) == pc.size(0) && dhc.size(1) == pc.size(1) / 2, "dh must be [N, P/2]");
  const int64_t rows64 = pc.size(0);
  const int64_t P = pc.size(1);
  const int64_t H = P / 2;
  check_node_rows_width_i32(rows64, P, "node_gate_bwd_accum");
  const bool has_prior = prior.has_value() && prior.value().defined();
  at::Tensor prc;
  if (has_prior) {
    prc = ensure_f32_contig_a16(prior.value());
    TORCH_CHECK(prc.get_device() == dev, "node_gate_bwd_accum: prior must be on same device as p");
    TORCH_CHECK(prc.sizes() == pc.sizes(), "node_gate_bwd_accum: prior shape mismatch");
  }
  c10::cuda::CUDAGuard guard(dev);
  auto dp_f32 = at::empty_like(pc);
  auto dp_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dp_f32, dp_bf16, at::zeros({P}, pc.options())};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch = get_node_partials_scratch_tensor(dev, stream, parts, static_cast<int>(P));
  void* partials_ptr = scratch.data_ptr();

  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  void* dpf = dp_f32.data_ptr();
  void* dpb = dp_bf16.data_ptr();

  if (P == 4096) {
    if (has_prior) {
      const void* prp = prc.data_ptr();
      void* args[] = {&pp, &dhp, &prp, &dpf, &dpb, &partials_ptr, &rows};
      CU_CHECK(cuLaunchKernel(
          dk.node_gate_bwd_accum_w4096_prior, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pp, &dhp, &dpf, &dpb, &partials_ptr, &rows};
      CU_CHECK(cuLaunchKernel(
          dk.node_gate_bwd_accum_w4096_noprior, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    }
  } else {
    int h4 = static_cast<int>(H / 4);
    unsigned gy = static_cast<unsigned>((h4 + 255) / 256);
    if (has_prior) {
      const void* prp = prc.data_ptr();
      void* args[] = {&pp, &dhp, &prp, &dpf, &dpb, &partials_ptr, &rows, &h4};
      CU_CHECK(cuLaunchKernel(
          dk.node_gate_bwd_accum_gen_prior, static_cast<unsigned>(parts), gy, 1, 256, 1, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&pp, &dhp, &dpf, &dpb, &partials_ptr, &rows, &h4};
      CU_CHECK(cuLaunchKernel(
          dk.node_gate_bwd_accum_gen_noprior, static_cast<unsigned>(parts), gy, 1, 256, 1, 1, 0, stream, args, nullptr));
    }
  }
  auto db1 = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(P), dev);
  return {dp_f32, dp_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor> node_colsum_cast_bf16_w4096_op(const at::Tensor& src) {
  auto sc = ensure_f32_contig_a16(src);
  TORCH_CHECK(sc.dim() == 2 && sc.size(1) >= 16 && (sc.size(1) % 16 == 0), "src must be [N, P] with P%16==0");
  const int dev = sc.get_device();
  const int64_t rows64 = sc.size(0);
  const int64_t P = sc.size(1);
  check_node_rows_width_i32(rows64, P, "node_colsum_cast_bf16");
  c10::cuda::CUDAGuard guard(dev);
  auto dst_bf16 = at::empty(sc.sizes(), sc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dst_bf16, at::zeros({P}, sc.options())};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch = get_node_partials_scratch_tensor(dev, stream, parts, static_cast<int>(P));
  void* partials_ptr = scratch.data_ptr();

  const void* sp = sc.data_ptr();
  void* db = dst_bf16.data_ptr();
  if (P == 4096) {
    void* args[] = {&sp, &db, &partials_ptr, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.node_colsum_cast_bf16_w4096, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    int w4 = static_cast<int>(P / 4);
    void* args[] = {&sp, &db, &partials_ptr, &rows, &w4};
    CU_CHECK(cuLaunchKernel(
        dk.node_cast_colsum_gen, static_cast<unsigned>(parts), static_cast<unsigned>((w4 + 255) / 256), 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  auto db1 = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(P), dev);
  return {dst_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor> node_rms_res_bwd_w1024_op(
    const at::Tensor& dx_hat,
    const at::Tensor& x,
    const at::Tensor& gamma,
    const at::Tensor& rstd,
    const c10::optional<at::Tensor>& dy_skip) {
  auto dxhc = ensure_f32_contig_a16(dx_hat);
  auto xc = ensure_f32_contig_a16(x);
  auto gc = ensure_f32_contig_a16(gamma);
  const int dev = xc.get_device();
  TORCH_CHECK(dxhc.get_device() == dev && gc.get_device() == dev,
              "node_rms_res_bwd: all tensors must be on same device");
  TORCH_CHECK(xc.dim() == 2 && xc.size(1) >= 16 && (xc.size(1) % 16 == 0), "x must be [N, D] with D%16==0");
  TORCH_CHECK(gc.dim() == 1 && gc.size(0) == xc.size(1) && dxhc.sizes() == xc.sizes(), "shape mismatch");
  const int64_t rows64 = xc.size(0);
  const int64_t D = xc.size(1);
  check_node_rows_width_i32(rows64, D, "node_rms_res_bwd");
  auto rc = ensure_f32_1d_contig(rstd, rows64, dev, "node_rms_res_bwd(rstd)");
  const bool has_dy = dy_skip.has_value() && dy_skip.value().defined();
  at::Tensor dyc;
  if (has_dy) {
    dyc = ensure_f32_contig_a16(dy_skip.value());
    TORCH_CHECK(dyc.get_device() == dev, "node_rms_res_bwd: dy_skip must be on same device as x");
    TORCH_CHECK(dyc.sizes() == xc.sizes(), "node_rms_res_bwd: dy_skip shape mismatch");
  }
  c10::cuda::CUDAGuard guard(dev);
  auto dx_out = at::empty_like(xc);
  if (rows64 == 0) return {dx_out, at::zeros({D}, xc.options())};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch = get_node_partials_scratch_tensor(dev, stream, parts, static_cast<int>(D));
  void* partials_ptr = scratch.data_ptr();

  const void* dxhp = dxhc.data_ptr();
  const void* xp = xc.data_ptr();
  const void* gp = gc.data_ptr();
  const void* rp = rc.data_ptr();
  void* dxp = dx_out.data_ptr();

  if (D == 1024) {
    if (has_dy) {
      const void* dyp = dyc.data_ptr();
      void* args[] = {&dxhp, &xp, &gp, &rp, &dyp, &dxp, &partials_ptr, &rows};
      CU_CHECK(cuLaunchKernel(
          dk.node_rms_res_bwd_w1024_skip, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    } else {
      void* args[] = {&dxhp, &xp, &gp, &rp, &dxp, &partials_ptr, &rows};
      CU_CHECK(cuLaunchKernel(
          dk.node_rms_res_bwd_w1024_noskip, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    }
  } else {
    int d4 = static_cast<int>(D / 4);
    float inv_d = 1.0f / static_cast<float>(D);
    if (has_dy) {
      const unsigned int smem_bytes = checked_node_dyn_smem_bytes(4LL * D, dk.max_dyn_node_rms_res_bwd_gen_skip, "node_rms_res_bwd_gen_skip");
      const void* dyp = dyc.data_ptr();
      void* args[] = {&dxhp, &xp, &gp, &rp, &dyp, &dxp, &partials_ptr, &rows, &d4, &inv_d};
      CU_CHECK(cuLaunchKernel(
          dk.node_rms_res_bwd_gen_skip, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
    } else {
      const unsigned int smem_bytes = checked_node_dyn_smem_bytes(4LL * D, dk.max_dyn_node_rms_res_bwd_gen_noskip, "node_rms_res_bwd_gen_noskip");
      void* args[] = {&dxhp, &xp, &gp, &rp, &dxp, &partials_ptr, &rows, &d4, &inv_d};
      CU_CHECK(cuLaunchKernel(
          dk.node_rms_res_bwd_gen_noskip, static_cast<unsigned>(parts), 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
    }
  }
  auto dgamma = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(D), dev);
  return {dx_out, dgamma};
}

// =============================================================================
// PART 2: GEOMETRY G OPS (W=256, 15 grouped blocks, stacked W=3840)
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> geo_add_silu_fwd_w256_op(
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& p_msg,
    const at::Tensor& messages) {
  auto pic = ensure_f32_contig_a16(p_init_all);
  auto pmc = ensure_f32_contig_a16(p_msg);
  auto mc = ensure_f32_contig_a16(messages);
  TORCH_CHECK(pic.device() == pmc.device() && mc.device() == pmc.device(),
              "geo_add_silu_fwd_w256: all inputs must be on same CUDA device");
  TORCH_CHECK(pic.dim() == 2 && pic.size(1) == 3840, "p_init_all must be [E, 3840]");
  TORCH_CHECK(block_idx >= 0 && block_idx < 15, "block_idx must be in [0, 14]");
  TORCH_CHECK(pmc.dim() == 2 && pmc.size(0) == pic.size(0) && pmc.size(1) == 256, "p_msg must be [E, 256]");
  TORCH_CHECK(mc.sizes() == pmc.sizes(), "messages shape mismatch");

  const int dev = pmc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t rows64 = pmc.size(0);
  auto p_f32 = at::empty_like(pmc);
  auto h_f32 = at::empty_like(pmc);
  auto h_bf16 = at::empty(pmc.sizes(), pmc.options().dtype(at::kBFloat16));
  auto msg_bf16 = at::empty(pmc.sizes(), pmc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {p_f32, h_f32, h_bf16, msg_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pip = pic.data_ptr();
  int bidx = static_cast<int>(block_idx);
  const void* pmp = pmc.data_ptr();
  const void* mp = mc.data_ptr();
  void* pf = p_f32.data_ptr();
  void* hf = h_f32.data_ptr();
  void* hb = h_bf16.data_ptr();
  void* mb = msg_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);
  void* args[] = {&pip, &bidx, &pmp, &mp, &pf, &hf, &hb, &mb, &rows};
  CU_CHECK(cuLaunchKernel(
      dk.geo_add_silu_fwd_w256, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {p_f32, h_f32, h_bf16, msg_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> geo_silu_b1_w256_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& dy_f32) {
  auto pc = ensure_f32_contig_a16(p_f32);
  auto dhc = ensure_f32_contig_a16(dh_f32);
  auto dyc = ensure_f32_contig_a16(dy_f32);
  TORCH_CHECK(pc.dim() == 2 && pc.size(1) == 256, "p_f32 must be [E, 256]");
  const int dev = pc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t rows64 = pc.size(0);
  auto dp_f32 = at::empty_like(pc);
  auto dp_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  auto dy_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dp_f32, dp_bf16, dy_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  const void* dyp = dyc.data_ptr();
  void* dpf = dp_f32.data_ptr();
  void* dpb = dp_bf16.data_ptr();
  void* dyb = dy_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);
  void* args[] = {&pp, &dhp, &dyp, &dpf, &dpb, &dyb, &rows};
  CU_CHECK(cuLaunchKernel(
      dk.geo_silu_b1_w256, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dp_f32, dp_bf16, dy_bf16};
}

std::tuple<at::Tensor, at::Tensor> geo_pack15_w256_op(
    const c10::List<c10::optional<at::Tensor>>& parts_list, int64_t rows64, at::Device device) {
  TORCH_CHECK(parts_list.size() == 15, "geo_pack15_w256 requires exactly 15 tensors");
  const int dev = device.index();
  c10::cuda::CUDAGuard guard(dev);
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto dst_f32 = at::empty({rows64, 3840}, opts);
  auto dst_bf16 = at::empty({rows64, 3840}, opts.dtype(at::kBFloat16));
  if (rows64 == 0) return {dst_f32, dst_bf16};

  std::vector<at::Tensor> kept;
  kept.reserve(15);
  Ptr15 ptrs{};
  for (int i = 0; i < 15; ++i) {
    auto opt = parts_list.get(i);
    if (opt.has_value() && opt.value().defined()) {
      auto c = ensure_f32_contig_a16(opt.value());
      TORCH_CHECK(c.dim() == 2 && c.size(0) == rows64 && c.size(1) == 256, "part shape mismatch");
      ptrs.p[i] = c.data_ptr();
      kept.push_back(std::move(c));
    } else {
      ptrs.p[i] = nullptr;
    }
  }

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  void* df = dst_f32.data_ptr();
  void* db = dst_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);
  void* args[] = {&ptrs, &df, &db, &rows};
  CU_CHECK(cuLaunchKernel(
      dk.geo_pack15_w256, grid_x, 15, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dst_f32, dst_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> geo_pack15_w256_colsum_op(
    const c10::List<c10::optional<at::Tensor>>& parts_list, int64_t rows64, at::Device device) {
  TORCH_CHECK(parts_list.size() == 15, "geo_pack15_w256_colsum requires exactly 15 tensors");
  const int dev = device.index();
  c10::cuda::CUDAGuard guard(dev);
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto dst_f32 = at::empty({rows64, 3840}, opts);
  auto dst_bf16 = at::empty({rows64, 3840}, opts.dtype(at::kBFloat16));
  if (rows64 == 0) return {dst_f32, dst_bf16, at::zeros({3840}, opts)};

  std::vector<at::Tensor> kept;
  kept.reserve(15);
  Ptr15 ptrs{};
  for (int i = 0; i < 15; ++i) {
    auto opt = parts_list.get(i);
    if (opt.has_value() && opt.value().defined()) {
      auto c = ensure_f32_contig_a16(opt.value());
      TORCH_CHECK(c.dim() == 2 && c.size(0) == rows64 && c.size(1) == 256, "part shape mismatch");
      ptrs.p[i] = c.data_ptr();
      kept.push_back(std::move(c));
    } else {
      ptrs.p[i] = nullptr;
    }
  }

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts64);
  at::Tensor scratch_hold = get_partials_scratch_tensor(dev, stream, parts, 3840);
  void* partials_ptr = scratch_hold.data_ptr();

  void* df = dst_f32.data_ptr();
  void* db = dst_bf16.data_ptr();
  void* args[] = {&ptrs, &df, &db, &partials_ptr, &rows};
  CU_CHECK(cuLaunchKernel(
      dk.geo_pack15_w256_colsum, static_cast<unsigned>(parts), 15, 1, 64, 1, 1, 0, stream, args, nullptr));
  auto db0 = reduce_partials_impl(dk, stream, partials_ptr, parts, 3840, dev);
  return {dst_f32, dst_bf16, db0};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> geo_silu_b2_w256_op(
    const at::Tensor& p_f32,
    const at::Tensor& dh_f32,
    const c10::optional<at::Tensor>& u_init,
    const c10::optional<at::Tensor>& u_msg_p,
    const c10::optional<at::Tensor>& u_msg_f32) {
  auto pc = ensure_f32_contig_a16(p_f32);
  auto dhc = ensure_f32_contig_a16(dh_f32);
  const int dev = pc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t rows64 = pc.size(0);
  auto u_h_f32 = at::empty_like(pc);
  auto u_h_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  auto d_p_b1 = at::empty_like(pc);

  bool has_umsg = u_msg_f32.has_value() && u_msg_f32.value().defined();
  c10::optional<at::Tensor> u_msg_bf16_opt;
  if (has_umsg) {
    u_msg_bf16_opt = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  }
  if (rows64 == 0) return {u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16_opt};

  at::Tensor uic;
  const void* uip = nullptr;
  int64_t ui_stride_f4 = 64;
  if (u_init.has_value() && u_init.value().defined()) {
    const auto& ui = u_init.value();
    TORCH_CHECK(ui.is_cuda() && ui.scalar_type() == at::kFloat && ui.dim() == 2 && ui.size(1) == 256);
    if (ui.stride(1) == 1 && (ui.stride(0) % 4 == 0) &&
        ((reinterpret_cast<uintptr_t>(ui.data_ptr()) & 15u) == 0)) {
      uic = ui;
      ui_stride_f4 = ui.stride(0) / 4;
    } else {
      uic = ensure_f32_contig_a16(ui);
      ui_stride_f4 = 64;
    }
    uip = uic.data_ptr();
  }

  at::Tensor umpc;
  const void* umpp = nullptr;
  if (u_msg_p.has_value() && u_msg_p.value().defined()) {
    umpc = ensure_f32_contig_a16(u_msg_p.value());
    umpp = umpc.data_ptr();
  }

  at::Tensor umfc;
  const void* umfp = nullptr;
  void* umbp = nullptr;
  if (has_umsg) {
    umfc = ensure_f32_contig_a16(u_msg_f32.value());
    umfp = umfc.data_ptr();
    umbp = u_msg_bf16_opt.value().data_ptr();
  }

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  void* uhf = u_h_f32.data_ptr();
  void* uhb = u_h_bf16.data_ptr();
  void* dpb = d_p_b1.data_ptr();
  int rows = static_cast<int>(rows64);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);
  void* args[] = {&pp, &dhp, &uip, &ui_stride_f4, &umpp, &umfp, &uhf, &uhb, &dpb, &umbp, &rows};
  CU_CHECK(cuLaunchKernel(
      dk.geo_silu_b2_w256, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16_opt};
}

std::tuple<at::Tensor, at::Tensor> geo_silu_bwd_accum_w256_op(
    const at::Tensor& p_f32,
    const at::Tensor& dh_f32,
    const c10::optional<at::Tensor>& prior) {
  auto pc = ensure_f32_contig_a16(p_f32);
  auto dhc = ensure_f32_contig_a16(dh_f32);
  const int dev = pc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t rows64 = pc.size(0);
  auto dp_f32 = at::empty_like(pc);
  auto dp_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dp_f32, dp_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  void* dpf = dp_f32.data_ptr();
  void* dpb = dp_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);

  if (prior.has_value() && prior.value().defined()) {
    auto prc = ensure_f32_contig_a16(prior.value());
    const void* prp = prc.data_ptr();
    void* args[] = {&pp, &dhp, &prp, &dpf, &dpb, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.geo_silu_bwd_accum_w256_prior, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&pp, &dhp, &dpf, &dpb, &rows};
    CU_CHECK(cuLaunchKernel(
        dk.geo_silu_bwd_accum_w256_noprior, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  return {dp_f32, dp_bf16};
}

std::tuple<at::Tensor, at::Tensor> geo_cast_dy_colsum_w256_op(const at::Tensor& dy) {
  auto dyc = ensure_f32_contig_a16(dy);
  TORCH_CHECK(dyc.dim() == 2 && dyc.size(1) == 256, "dy must be [E, 256]");
  const int dev = dyc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t rows64 = dyc.size(0);
  auto dy_bf16 = at::empty(dyc.sizes(), dyc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dy_bf16, at::zeros({256}, dyc.options())};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch_hold = get_partials_scratch_tensor(dev, stream, parts, 256);
  void* partials_ptr = scratch_hold.data_ptr();

  const void* dyp = dyc.data_ptr();
  void* dybp = dy_bf16.data_ptr();
  void* args[] = {&dyp, &dybp, &partials_ptr, &rows};
  CU_CHECK(cuLaunchKernel(
      dk.geo_cast_dy_colsum_w256, static_cast<unsigned>(parts), 1, 1, 64, 1, 1, 0, stream, args, nullptr));
  auto db1 = reduce_partials_impl(dk, stream, partials_ptr, parts, 256, dev);
  return {dy_bf16, db1};
}

// =============================================================================
// PART 3: GENERALIZED GEOMETRY G OPS (Arbitrary D_e % 16 == 0, Arbitrary n_blocks >= 1)
// =============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> geo_add_silu_fwd_generic_op(
    const at::Tensor& p_init_all,
    int64_t block_idx,
    const at::Tensor& p_msg,
    const at::Tensor& messages) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  auto pic = ensure_f32_contig_a16(p_init_all);
  auto pmc = ensure_f32_contig_a16(p_msg);
  auto mc = ensure_f32_contig_a16(messages);
  TORCH_CHECK(pic.device() == pmc.device() && mc.device() == pmc.device(),
              "geo_add_silu_fwd_generic: all inputs must be on same CUDA device");
  TORCH_CHECK(pmc.dim() == 2 && pic.dim() == 2 && pic.size(0) == pmc.size(0));
  const int64_t rows64 = pmc.size(0);
  const int64_t D = pmc.size(1);
  TORCH_CHECK(rows64 >= 0 && rows64 <= kMaxInt - 8, "geo_add_silu_fwd_generic: rows out of int32 range");
  TORCH_CHECK(D > 0 && D <= kMaxInt && (D % 16 == 0), "geo_add_silu_fwd_generic: D must be positive multiple of 16, got ", D);
  TORCH_CHECK(pic.size(1) > 0 && pic.size(1) <= kMaxInt && (pic.size(1) % D == 0),
              "p_init_all width must be n_blocks * D within int32 range");
  const int64_t n_blocks = pic.size(1) / D;
  TORCH_CHECK(block_idx >= 0 && block_idx < n_blocks, "block_idx out of range");
  TORCH_CHECK(mc.sizes() == pmc.sizes(), "messages shape mismatch");
  if (D == 256 && n_blocks == 15) {
    return geo_add_silu_fwd_w256_op(pic, block_idx, pmc, mc);
  }

  const int dev = pmc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto p_f32 = at::empty_like(pmc);
  auto h_f32 = at::empty_like(pmc);
  auto h_bf16 = at::empty(pmc.sizes(), pmc.options().dtype(at::kBFloat16));
  auto msg_bf16 = at::empty(pmc.sizes(), pmc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {p_f32, h_f32, h_bf16, msg_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pip = pic.data_ptr();
  int p_stride_f4 = static_cast<int>(pic.size(1) / 4);
  int col_off_f4 = static_cast<int>(block_idx * (D / 4));
  const void* pmp = pmc.data_ptr();
  const void* mp = mc.data_ptr();
  void* pf = p_f32.data_ptr();
  void* hf = h_f32.data_ptr();
  void* hb = h_bf16.data_ptr();
  void* mb = msg_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  int d4 = static_cast<int>(D / 4);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);
  void* args[] = {&pip, &p_stride_f4, &col_off_f4, &pmp, &mp, &pf, &hf, &hb, &mb, &rows, &d4};
  CU_CHECK(cuLaunchKernel(
      dk.geo_add_silu_fwd_generic, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {p_f32, h_f32, h_bf16, msg_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> geo_silu_b1_generic_op(
    const at::Tensor& p_f32, const at::Tensor& dh_f32, const at::Tensor& dy_f32) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  auto pc = ensure_f32_contig_a16(p_f32);
  auto dhc = ensure_f32_contig_a16(dh_f32);
  auto dyc = ensure_f32_contig_a16(dy_f32);
  TORCH_CHECK(dhc.device() == pc.device() && dyc.device() == pc.device(),
              "geo_silu_b1_generic: all inputs must be on same CUDA device");
  TORCH_CHECK(pc.dim() == 2 && pc.size(0) >= 0 && pc.size(0) <= kMaxInt - 8 &&
              pc.size(1) > 0 && (pc.size(1) % 16 == 0) &&
              dhc.sizes() == pc.sizes() && dyc.sizes() == pc.sizes(),
              "geo_silu_b1_generic: invalid shape or width (must be >0 and %16==0)");
  if (pc.size(1) == 256) return geo_silu_b1_w256_op(pc, dhc, dyc);

  const int dev = pc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t rows64 = pc.size(0);
  auto dp_f32 = at::empty_like(pc);
  auto dp_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  auto dy_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dp_f32, dp_bf16, dy_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  const void* dyp = dyc.data_ptr();
  void* dpf = dp_f32.data_ptr();
  void* dpb = dp_bf16.data_ptr();
  void* dyb = dy_bf16.data_ptr();
  int64_t total_f4 = pc.numel() / 4;
  int64_t gx64 = (total_f4 + 255) / 256;
  TORCH_CHECK(gx64 <= kMaxInt, "geo_silu_b1_generic: grid.x exceeds int32 range");
  unsigned grid_x = static_cast<unsigned>(gx64);
  void* args[] = {&pp, &dhp, &dyp, &dpf, &dpb, &dyb, &total_f4};
  CU_CHECK(cuLaunchKernel(
      dk.geo_silu_b1_generic, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {dp_f32, dp_bf16, dy_bf16};
}

std::tuple<at::Tensor, at::Tensor> geo_packN_generic_op(
    const c10::List<c10::optional<at::Tensor>>& parts_list, int64_t rows64, int64_t width, at::Device device) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t n_blocks = static_cast<int64_t>(parts_list.size());
  TORCH_CHECK(device.is_cuda(), "geo_packN_generic: device must be CUDA");
  TORCH_CHECK(n_blocks >= 1 && width > 0 && width <= kMaxInt && (width % 16 == 0),
              "geo_packN_generic: invalid n_blocks/width");
  TORCH_CHECK(rows64 >= 0 && rows64 <= kMaxInt - 8, "geo_packN_generic: rows out of int32 range");
  TORCH_CHECK(n_blocks <= kMaxInt / width, "geo_packN_generic: n_blocks * width exceeds int32 range");
  const int dev = device.has_index() ? static_cast<int>(device.index()) : static_cast<int>(c10::cuda::current_device());
  const auto dev_obj = at::Device(at::kCUDA, dev);
  c10::cuda::CUDAGuard guard(dev);

  std::vector<at::Tensor> kept;
  kept.reserve(static_cast<size_t>(n_blocks));
  std::vector<const void*> raw_ptrs(static_cast<size_t>(n_blocks), nullptr);
  for (int64_t i = 0; i < n_blocks; ++i) {
    auto opt = parts_list.get(i);
    if (opt.has_value() && opt.value().defined()) {
      auto c = ensure_f32_contig_a16(opt.value());
      TORCH_CHECK(c.device() == dev_obj, "geo_packN_generic: part ", i, " device mismatch");
      TORCH_CHECK(c.dim() == 2 && c.size(0) == rows64 && c.size(1) == width, "geo_packN_generic: part shape mismatch");
      raw_ptrs[static_cast<size_t>(i)] = c.data_ptr();
      kept.push_back(std::move(c));
    }
  }
  if (n_blocks == 15 && width == 256) {
    return geo_pack15_w256_op(parts_list, rows64, dev_obj);
  }
  const int64_t total_w = n_blocks * width;
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto dst_f32 = at::empty({rows64, total_w}, opts);
  auto dst_bf16 = at::empty({rows64, total_w}, opts.dtype(at::kBFloat16));
  if (rows64 == 0) return {dst_f32, dst_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  void* df = dst_f32.data_ptr();
  void* db = dst_bf16.data_ptr();
  int rows = static_cast<int>(rows64);
  int d4 = static_cast<int>(width / 4);
  int total_d4 = static_cast<int>(total_w / 4);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);

  for (int64_t off = 0; off < n_blocks; off += 16) {
    int chunk = static_cast<int>(std::min<int64_t>(16, n_blocks - off));
    Ptr16 ptrs{};
    for (int j = 0; j < chunk; ++j) ptrs.p[j] = raw_ptrs[static_cast<size_t>(off + j)];
    int blk_off = static_cast<int>(off);
    void* args[] = {&ptrs, &df, &db, &rows, &d4, &total_d4, &blk_off};
    CU_CHECK(cuLaunchKernel(
        dk.geo_pack_chunk16_generic, grid_x, static_cast<unsigned>(chunk), 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  return {dst_f32, dst_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> geo_packN_generic_colsum_op(
    const c10::List<c10::optional<at::Tensor>>& parts_list, int64_t rows64, int64_t width, at::Device device) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  const int64_t n_blocks = static_cast<int64_t>(parts_list.size());
  TORCH_CHECK(device.is_cuda(), "geo_packN_generic_colsum: device must be CUDA");
  TORCH_CHECK(n_blocks >= 1 && width > 0 && width <= kMaxInt && (width % 16 == 0),
              "geo_packN_generic_colsum: invalid n_blocks/width");
  TORCH_CHECK(rows64 >= 0 && rows64 <= kMaxInt - 8, "geo_packN_generic_colsum: rows out of int32 range");
  TORCH_CHECK(n_blocks <= kMaxInt / width, "geo_packN_generic_colsum: n_blocks * width exceeds int32 range");
  const int dev = device.has_index() ? static_cast<int>(device.index()) : static_cast<int>(c10::cuda::current_device());
  const auto dev_obj = at::Device(at::kCUDA, dev);
  c10::cuda::CUDAGuard guard(dev);

  std::vector<at::Tensor> kept;
  kept.reserve(static_cast<size_t>(n_blocks));
  std::vector<const void*> raw_ptrs(static_cast<size_t>(n_blocks), nullptr);
  for (int64_t i = 0; i < n_blocks; ++i) {
    auto opt = parts_list.get(i);
    if (opt.has_value() && opt.value().defined()) {
      auto c = ensure_f32_contig_a16(opt.value());
      TORCH_CHECK(c.device() == dev_obj, "geo_packN_generic_colsum: part ", i, " device mismatch");
      TORCH_CHECK(c.dim() == 2 && c.size(0) == rows64 && c.size(1) == width, "geo_packN_generic_colsum: part shape mismatch");
      raw_ptrs[static_cast<size_t>(i)] = c.data_ptr();
      kept.push_back(std::move(c));
    }
  }
  if (n_blocks == 15 && width == 256) {
    return geo_pack15_w256_colsum_op(parts_list, rows64, dev_obj);
  }
  const int64_t total_w = n_blocks * width;
  auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto dst_f32 = at::empty({rows64, total_w}, opts);
  auto dst_bf16 = at::empty({rows64, total_w}, opts.dtype(at::kBFloat16));
  if (rows64 == 0) return {dst_f32, dst_bf16, at::zeros({total_w}, opts)};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts64);
  at::Tensor scratch_hold = get_partials_scratch_tensor(dev, stream, parts, total_w);
  void* partials_ptr = scratch_hold.data_ptr();
  void* df = dst_f32.data_ptr();
  void* db = dst_bf16.data_ptr();
  int d4 = static_cast<int>(width / 4);
  int total_d4 = static_cast<int>(total_w / 4);

  for (int64_t off = 0; off < n_blocks; off += 16) {
    int chunk = static_cast<int>(std::min<int64_t>(16, n_blocks - off));
    Ptr16 ptrs{};
    for (int j = 0; j < chunk; ++j) ptrs.p[j] = raw_ptrs[static_cast<size_t>(off + j)];
    int blk_off = static_cast<int>(off);
    void* args[] = {&ptrs, &df, &db, &partials_ptr, &rows, &d4, &total_d4, &blk_off};
    CU_CHECK(cuLaunchKernel(
        dk.geo_pack_chunk16_generic_colsum, static_cast<unsigned>(parts), static_cast<unsigned>(chunk), 1, 64, 1, 1, 0, stream, args, nullptr));
  }
  auto db0 = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(total_w), dev);
  return {dst_f32, dst_bf16, db0};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> geo_silu_b2_generic_op(
    const at::Tensor& p_f32,
    const at::Tensor& dh_f32,
    const c10::optional<at::Tensor>& u_init,
    const c10::optional<at::Tensor>& u_msg_p,
    const c10::optional<at::Tensor>& u_msg_f32) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  auto pc = ensure_f32_contig_a16(p_f32);
  auto dhc = ensure_f32_contig_a16(dh_f32);
  const auto dev_obj = pc.device();
  TORCH_CHECK(dhc.device() == dev_obj, "geo_silu_b2_generic: p and dh must be on same CUDA device");
  TORCH_CHECK(pc.dim() == 2 && pc.size(1) > 0 && pc.size(1) <= kMaxInt && (pc.size(1) % 16 == 0) &&
              dhc.sizes() == pc.sizes(),
              "geo_silu_b2_generic: invalid p/dh shape or width");
  const int64_t rows64 = pc.size(0);
  const int64_t D = pc.size(1);
  TORCH_CHECK(rows64 >= 0 && rows64 <= kMaxInt - 8, "geo_silu_b2_generic: rows out of int32 range");

  // Validate all defined optional tensors BEFORE D==256 delegation or rows==0 early return (P0-6)
  at::Tensor uic;
  const void* uip = nullptr;
  int64_t ui_stride_f4 = D / 4;
  if (u_init.has_value() && u_init.value().defined()) {
    const auto& ui = u_init.value();
    TORCH_CHECK(ui.is_cuda() && ui.device() == dev_obj && ui.scalar_type() == at::kFloat &&
                ui.dim() == 2 && ui.size(0) == rows64 && ui.size(1) == D,
                "geo_silu_b2_generic: u_init must be CUDA float32 [rows, D] on same device");
    if (ui.stride(1) == 1 && ui.stride(0) >= 0 && (ui.stride(0) % 4 == 0) &&
        ((reinterpret_cast<uintptr_t>(ui.data_ptr()) & 15u) == 0)) {
      uic = ui;
      ui_stride_f4 = ui.stride(0) / 4;
    } else {
      uic = ensure_f32_contig_a16(ui);
      ui_stride_f4 = D / 4;
    }
    uip = uic.data_ptr();
  }

  at::Tensor umpc;
  const void* umpp = nullptr;
  if (u_msg_p.has_value() && u_msg_p.value().defined()) {
    const auto& ump = u_msg_p.value();
    TORCH_CHECK(ump.is_cuda() && ump.device() == dev_obj && ump.scalar_type() == at::kFloat &&
                ump.dim() == 2 && ump.size(0) == rows64 && ump.size(1) == D,
                "geo_silu_b2_generic: u_msg_p must be CUDA float32 [rows, D] on same device");
    umpc = ensure_f32_contig_a16(ump);
    umpp = umpc.data_ptr();
  }

  bool has_umsg = u_msg_f32.has_value() && u_msg_f32.value().defined();
  at::Tensor umfc;
  const void* umfp = nullptr;
  if (has_umsg) {
    const auto& umf = u_msg_f32.value();
    TORCH_CHECK(umf.is_cuda() && umf.device() == dev_obj && umf.scalar_type() == at::kFloat &&
                umf.dim() == 2 && umf.size(0) == rows64 && umf.size(1) == D,
                "geo_silu_b2_generic: u_msg_f32 must be CUDA float32 [rows, D] on same device");
    umfc = ensure_f32_contig_a16(umf);
    umfp = umfc.data_ptr();
  }

  if (D == 256) return geo_silu_b2_w256_op(pc, dhc, u_init, u_msg_p, u_msg_f32);

  const int dev = pc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto u_h_f32 = at::empty_like(pc);
  auto u_h_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  auto d_p_b1 = at::empty_like(pc);

  c10::optional<at::Tensor> u_msg_bf16_opt;
  void* umbp = nullptr;
  if (has_umsg) {
    u_msg_bf16_opt = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
    umbp = u_msg_bf16_opt.value().data_ptr();
  }
  if (rows64 == 0) return {u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16_opt};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  void* uhf = u_h_f32.data_ptr();
  void* uhb = u_h_bf16.data_ptr();
  void* dpb = d_p_b1.data_ptr();
  int rows = static_cast<int>(rows64);
  int d4 = static_cast<int>(D / 4);
  unsigned grid_x = static_cast<unsigned>((rows + 7) / 8);
  void* args[] = {&pp, &dhp, &uip, &ui_stride_f4, &umpp, &umfp, &uhf, &uhb, &dpb, &umbp, &rows, &d4};
  CU_CHECK(cuLaunchKernel(
      dk.geo_silu_b2_generic, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1, u_msg_bf16_opt};
}

std::tuple<at::Tensor, at::Tensor> geo_silu_bwd_accum_generic_op(
    const at::Tensor& p_f32,
    const at::Tensor& dh_f32,
    const c10::optional<at::Tensor>& prior) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  auto pc = ensure_f32_contig_a16(p_f32);
  auto dhc = ensure_f32_contig_a16(dh_f32);
  const auto dev_obj = pc.device();
  TORCH_CHECK(dhc.device() == dev_obj, "geo_silu_bwd_accum_generic: p and dh must be on same CUDA device");
  TORCH_CHECK(pc.dim() == 2 && pc.size(0) >= 0 && pc.size(0) <= kMaxInt - 8 &&
              pc.size(1) > 0 && (pc.size(1) % 16 == 0) && dhc.sizes() == pc.sizes(),
              "geo_silu_bwd_accum_generic: invalid p/dh shape or width");
  const int64_t rows64 = pc.size(0);
  const int64_t D = pc.size(1);

  bool has_prior = prior.has_value() && prior.value().defined();
  at::Tensor prc;
  if (has_prior) {
    const auto& pr = prior.value();
    TORCH_CHECK(pr.is_cuda() && pr.device() == dev_obj && pr.scalar_type() == at::kFloat &&
                pr.dim() == 2 && pr.size(0) == rows64 && pr.size(1) == D,
                "geo_silu_bwd_accum_generic: prior must be CUDA float32 [rows, D] on same device");
    prc = ensure_f32_contig_a16(pr);
  }
  if (D == 256) return geo_silu_bwd_accum_w256_op(pc, dhc, prior);

  const int dev = pc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dp_f32 = at::empty_like(pc);
  auto dp_bf16 = at::empty(pc.sizes(), pc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dp_f32, dp_bf16};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  const void* pp = pc.data_ptr();
  const void* dhp = dhc.data_ptr();
  void* dpf = dp_f32.data_ptr();
  void* dpb = dp_bf16.data_ptr();
  int64_t total_f4 = pc.numel() / 4;
  int64_t gx64 = (total_f4 + 255) / 256;
  TORCH_CHECK(gx64 <= kMaxInt, "geo_silu_bwd_accum_generic: grid.x exceeds int32 range");
  unsigned grid_x = static_cast<unsigned>(gx64);

  if (has_prior) {
    const void* prp = prc.data_ptr();
    void* args[] = {&pp, &dhp, &prp, &dpf, &dpb, &total_f4};
    CU_CHECK(cuLaunchKernel(
        dk.geo_silu_bwd_accum_generic_prior, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&pp, &dhp, &dpf, &dpb, &total_f4};
    CU_CHECK(cuLaunchKernel(
        dk.geo_silu_bwd_accum_generic_noprior, grid_x, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  return {dp_f32, dp_bf16};
}

std::tuple<at::Tensor, at::Tensor> geo_cast_dy_colsum_generic_op(const at::Tensor& dy) {
  constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
  auto dyc = ensure_f32_contig_a16(dy);
  TORCH_CHECK(dyc.dim() == 2 && dyc.size(1) > 0 && dyc.size(1) <= kMaxInt && (dyc.size(1) % 16 == 0),
              "geo_cast_dy_colsum_generic: invalid dy shape or width");
  const int64_t rows64 = dyc.size(0);
  const int64_t D = dyc.size(1);
  TORCH_CHECK(rows64 >= 0 && rows64 <= kMaxInt, "geo_cast_dy_colsum_generic: rows out of int32 range");
  const int64_t gy64 = ((D / 4) + 63) / 64;
  TORCH_CHECK(gy64 <= 65535, "geo_cast_dy_colsum_generic: grid.y exceeds CUDA 65535 limit");
  if (D == 256) return geo_cast_dy_colsum_w256_op(dyc);

  const int dev = dyc.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto dy_bf16 = at::empty(dyc.sizes(), dyc.options().dtype(at::kBFloat16));
  if (rows64 == 0) return {dy_bf16, at::zeros({D}, dyc.options())};

  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const auto& dk = get_kernels(dev);
  int rows = static_cast<int>(rows64);
  int parts = std::min(rows, kMaxParts128);
  at::Tensor scratch_hold = get_partials_scratch_tensor(dev, stream, parts, D);
  void* partials_ptr = scratch_hold.data_ptr();

  const void* dyp = dyc.data_ptr();
  void* dybp = dy_bf16.data_ptr();
  int d4 = static_cast<int>(D / 4);
  unsigned grid_y = static_cast<unsigned>(gy64);
  void* args[] = {&dyp, &dybp, &partials_ptr, &rows, &d4};
  CU_CHECK(cuLaunchKernel(
      dk.geo_cast_dy_colsum_generic, static_cast<unsigned>(parts), grid_y, 1, 64, 1, 1, 0, stream, args, nullptr));
  auto db1 = reduce_partials_impl(dk, stream, partials_ptr, parts, static_cast<int>(D), dev);
  return {dy_bf16, db1};
}

}  // namespace

TORCH_LIBRARY(c_geo_node_b2, m) {
  m.def("cast_f32_to_bf16(Tensor src) -> Tensor");

  m.def("node_rms_fwd_w1024(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("node_gate_fwd_w4096(Tensor p) -> (Tensor, Tensor)");
  m.def("node_add_bias_residual_w1024(Tensor(a!) y, Tensor bias, Tensor skip) -> Tensor(a!)");
  m.def("node_gate_b1_w4096(Tensor p, Tensor dh) -> (Tensor, Tensor)");
  m.def("node_rms_res_b1_w1024(Tensor x, Tensor gamma, Tensor rstd, Tensor dx_hat, Tensor dy) -> (Tensor, Tensor, Tensor)");
  m.def("node_rms_b2_w1024(Tensor x, Tensor gamma, Tensor rstd, Tensor cross, Tensor dx_hat, Tensor u_x) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("node_gate_b2_w4096(Tensor p, Tensor dh, Tensor u_p) -> (Tensor, Tensor, Tensor)");
  m.def("node_cast_dy_colsum_w1024(Tensor dy) -> (Tensor, Tensor)");
  m.def("node_gate_bwd_accum_w4096(Tensor p, Tensor dh, Tensor? prior) -> (Tensor, Tensor, Tensor)");
  m.def("node_colsum_cast_bf16_w4096(Tensor src) -> (Tensor, Tensor)");
  m.def("node_rms_res_bwd_w1024(Tensor dx_hat, Tensor x, Tensor gamma, Tensor rstd, Tensor? dy_skip) -> (Tensor, Tensor)");

  m.def("geo_add_silu_fwd_w256(Tensor p_init_all, int block_idx, Tensor p_msg, Tensor messages) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("geo_silu_b1_w256(Tensor p_f32, Tensor dh_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor)");
  m.def("geo_pack15_w256(Tensor?[] parts, int rows, Device device) -> (Tensor, Tensor)");
  m.def("geo_pack15_w256_colsum(Tensor?[] parts, int rows, Device device) -> (Tensor, Tensor, Tensor)");
  m.def("geo_silu_b2_w256(Tensor p_f32, Tensor dh_f32, Tensor? u_init, Tensor? u_msg_p, Tensor? u_msg_f32) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("geo_silu_bwd_accum_w256(Tensor p_f32, Tensor dh_f32, Tensor? prior) -> (Tensor, Tensor)");
  m.def("geo_cast_dy_colsum_w256(Tensor dy) -> (Tensor, Tensor)");

  m.def("geo_add_silu_fwd_generic(Tensor p_init_all, int block_idx, Tensor p_msg, Tensor messages) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("geo_silu_b1_generic(Tensor p_f32, Tensor dh_f32, Tensor dy_f32) -> (Tensor, Tensor, Tensor)");
  m.def("geo_packN_generic(Tensor?[] parts, int rows, int width, Device device) -> (Tensor, Tensor)");
  m.def("geo_packN_generic_colsum(Tensor?[] parts, int rows, int width, Device device) -> (Tensor, Tensor, Tensor)");
  m.def("geo_silu_b2_generic(Tensor p_f32, Tensor dh_f32, Tensor? u_init, Tensor? u_msg_p, Tensor? u_msg_f32) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("geo_silu_bwd_accum_generic(Tensor p_f32, Tensor dh_f32, Tensor? prior) -> (Tensor, Tensor)");
  m.def("geo_cast_dy_colsum_generic(Tensor dy) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(c_geo_node_b2, CUDA, m) {
  m.impl("cast_f32_to_bf16", TORCH_FN(cast_f32_to_bf16_op));

  m.impl("node_rms_fwd_w1024", TORCH_FN(node_rms_fwd_w1024_op));
  m.impl("node_gate_fwd_w4096", TORCH_FN(node_gate_fwd_w4096_op));
  m.impl("node_add_bias_residual_w1024", TORCH_FN(node_add_bias_residual_w1024_op));
  m.impl("node_gate_b1_w4096", TORCH_FN(node_gate_b1_w4096_op));
  m.impl("node_rms_res_b1_w1024", TORCH_FN(node_rms_res_b1_w1024_op));
  m.impl("node_rms_b2_w1024", TORCH_FN(node_rms_b2_w1024_op));
  m.impl("node_gate_b2_w4096", TORCH_FN(node_gate_b2_w4096_op));
  m.impl("node_cast_dy_colsum_w1024", TORCH_FN(node_cast_dy_colsum_w1024_op));
  m.impl("node_gate_bwd_accum_w4096", TORCH_FN(node_gate_bwd_accum_w4096_op));
  m.impl("node_colsum_cast_bf16_w4096", TORCH_FN(node_colsum_cast_bf16_w4096_op));
  m.impl("node_rms_res_bwd_w1024", TORCH_FN(node_rms_res_bwd_w1024_op));

  m.impl("geo_add_silu_fwd_w256", TORCH_FN(geo_add_silu_fwd_w256_op));
  m.impl("geo_silu_b1_w256", TORCH_FN(geo_silu_b1_w256_op));
  m.impl("geo_pack15_w256", TORCH_FN(geo_pack15_w256_op));
  m.impl("geo_pack15_w256_colsum", TORCH_FN(geo_pack15_w256_colsum_op));
  m.impl("geo_silu_b2_w256", TORCH_FN(geo_silu_b2_w256_op));
  m.impl("geo_silu_bwd_accum_w256", TORCH_FN(geo_silu_bwd_accum_w256_op));
  m.impl("geo_cast_dy_colsum_w256", TORCH_FN(geo_cast_dy_colsum_w256_op));

  m.impl("geo_add_silu_fwd_generic", TORCH_FN(geo_add_silu_fwd_generic_op));
  m.impl("geo_silu_b1_generic", TORCH_FN(geo_silu_b1_generic_op));
  m.impl("geo_packN_generic", TORCH_FN(geo_packN_generic_op));
  m.impl("geo_packN_generic_colsum", TORCH_FN(geo_packN_generic_colsum_op));
  m.impl("geo_silu_b2_generic", TORCH_FN(geo_silu_b2_generic_op));
  m.impl("geo_silu_bwd_accum_generic", TORCH_FN(geo_silu_bwd_accum_generic_op));
  m.impl("geo_cast_dy_colsum_generic", TORCH_FN(geo_cast_dy_colsum_generic_op));
}
