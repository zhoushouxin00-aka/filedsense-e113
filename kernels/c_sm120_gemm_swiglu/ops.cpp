#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/library.h>

#include <algorithm>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define CU_CHECK(call)                                                        \
  do {                                                                        \
    CUresult _err = (call);                                                   \
    if (_err != CUDA_SUCCESS) {                                               \
      const char* _msg = nullptr;                                             \
      cuGetErrorString(_err, &_msg);                                          \
      TORCH_CHECK(false, "CUDA Driver error in ", #call, ": ",                \
                  (_msg ? _msg : "unknown"), " (code ", (int)_err, ")");      \
    }                                                                         \
  } while (0)

struct CubinState {
  std::mutex mu;
  std::unordered_map<int, CUmodule> modules;
  std::unordered_map<int, std::unordered_map<std::string, CUfunction>> funcs;
  std::unordered_map<int, int> sm_counts;
  std::vector<char> cubin_bytes;
};

CubinState& state() {
  static CubinState s;
  return s;
}

int get_sm_count(int device) {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mu);
  auto it = st.sm_counts.find(device);
  if (it != st.sm_counts.end()) return it->second;
  int sms = 110;
  CUdevice dev = 0;
  if (cuDeviceGet(&dev, device) == CUDA_SUCCESS) {
    cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
  }
  st.sm_counts[device] = sms;
  return sms;
}

std::string get_cubin_path() {
  Dl_info info;
  TORCH_CHECK(dladdr(reinterpret_cast<void*>(&get_cubin_path), &info) != 0 && info.dli_fname != nullptr,
              "dladdr failed for lib_c_sm120_gemm_swiglu.so");
  std::string path(info.dli_fname);
  auto pos = path.find_last_of("/");
  std::string dir = (pos == std::string::npos) ? "." : path.substr(0, pos);
  return dir + "/kernels_sm120a.cubin";
}

CUfunction get_kernel(int device, const char* name, int max_smem_bytes = 98304) {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mu);
  auto& dev_funcs = st.funcs[device];
  auto it = dev_funcs.find(name);
  if (it != dev_funcs.end()) return it->second;

  if (st.cubin_bytes.empty()) {
    std::string path = get_cubin_path();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    TORCH_CHECK(ifs.good(), "Failed to open cubin: ", path);
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    st.cubin_bytes.resize(static_cast<size_t>(sz));
    TORCH_CHECK(ifs.read(st.cubin_bytes.data(), sz).good(), "Failed to read cubin: ", path);
  }

  CUmodule mod = nullptr;
  auto mit = st.modules.find(device);
  if (mit == st.modules.end()) {
    CU_CHECK(cuModuleLoadData(&mod, st.cubin_bytes.data()));
    st.modules[device] = mod;
  } else {
    mod = mit->second;
  }

  CUfunction fn = nullptr;
  CU_CHECK(cuModuleGetFunction(&fn, mod, name));
  if (max_smem_bytes > 49152) {
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_smem_bytes));
  }
  dev_funcs[name] = fn;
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

CUtensorMap make_tmap_2d(
    const void* ptr, int64_t rows, int64_t cols, uint32_t box_rows, uint32_t box_cols,
    CUtensorMapDataType dtype, size_t elem_bytes,
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B) {
  { int _d = 0; cudaGetDevice(&_d); ensure_cuda_ctx(_d); }
  CUtensorMap tmap{};
  cuuint64_t globalDim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  cuuint64_t globalStrides[1] = {static_cast<cuuint64_t>(cols) * elem_bytes};
  cuuint32_t boxDim[2] = {box_cols, box_rows};
  cuuint32_t elementStrides[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap, dtype, 2, const_cast<void*>(ptr),
      globalDim, globalStrides, boxDim, elementStrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

// 1. Fwd W1 + Bias + SwiGLU: 0=64x64_s2 (2 blk/SM), 1=ws_64x64_s3 (Persistent Warp-Spec)
std::tuple<at::Tensor, at::Tensor, at::Tensor> tf32_w1_swiglu_fwd(
    const at::Tensor& x, const at::Tensor& w1, const at::Tensor& b1, int64_t variant) {
  TORCH_CHECK(x.is_cuda() && w1.is_cuda() && b1.is_cuda());
  TORCH_CHECK(x.is_contiguous() && w1.is_contiguous() && b1.is_contiguous());
  const int64_t M = x.size(0), K = x.size(1), twoH = w1.size(0), H = twoH / 2;
  TORCH_CHECK(w1.size(1) == K && b1.size(0) == twoH && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(x.device());
  auto p_f32 = at::empty({M, twoH}, x.options());
  auto h_f32 = at::empty({M, H}, x.options());
  auto h_bf16 = at::empty({M, H}, x.options().dtype(at::kBFloat16));
  if (M == 0) return {p_f32, h_f32, h_bf16};

  int v = (variant < 0) ? ((M <= 800) ? 1 : 0) : static_cast<int>(variant);
  int dev = x.device().index();
  int BM = 64, BN_HALF = 64, BK = 32;
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  int sms = get_sm_count(dev);

  const char* kname = (v == 0) ? "sm120_tf32_w1_swiglu_fwd_64x64_s2" : "sm120_tf32_w1_swiglu_fwd_ws_64x64_s3";
  int THREADS = (v == 0) ? 128 : 160;
  int stage_bytes = (BM * BK + 2 * BN_HALF * BK) * 4;
  int smem_bytes = (v == 0)
      ? std::max(2 * stage_bytes + 16, 2 * BM * (BN_HALF + 4) * 4)
      : (3 * stage_bytes + 2 * 32 * (BN_HALF + 4) * 4 + 6 * 8);
  unsigned int gx = (v == 0) ? static_cast<unsigned int>(total_tiles)
                             : static_cast<unsigned int>(std::min(total_tiles, sms));

  auto tmap_a = make_tmap_2d(x.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w1.data_ptr(), twoH, K, BN_HALF, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* b1_p = b1.data_ptr();
  void* p_p = p_f32.data_ptr();
  void* hf_p = h_f32.data_ptr();
  void* hb_p = h_bf16.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &b1_p, &p_p, &hf_p, &hb_p, &m_i, &h_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {p_f32, h_f32, h_bf16};
}

// 2A. Edge B2-b1 BF16 W1 + gate_b2: 0=64x64_s2_pf (2 blk/SM), 1=ws_64x64_s3 (Persistent Warp-Spec)
std::tuple<at::Tensor, at::Tensor, at::Tensor> bf16_w1_gate_b2(
    const at::Tensor& u_xhat_bf16, const at::Tensor& w1_bf16_t,
    const at::Tensor& p_f32, const at::Tensor& dh_f32, int64_t variant) {
  TORCH_CHECK(u_xhat_bf16.is_cuda() && w1_bf16_t.is_cuda() && p_f32.is_cuda() && dh_f32.is_cuda());
  TORCH_CHECK(u_xhat_bf16.is_contiguous() && w1_bf16_t.is_contiguous() && p_f32.is_contiguous() && dh_f32.is_contiguous());
  const int64_t M = u_xhat_bf16.size(0), K = u_xhat_bf16.size(1), twoH = w1_bf16_t.size(1), H = twoH / 2;
  TORCH_CHECK(w1_bf16_t.size(0) == K && (K % 64 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  auto u_h_f32 = at::empty({M, H}, p_f32.options());
  auto u_h_bf16 = at::empty({M, H}, u_xhat_bf16.options());
  auto d_p_b1 = at::empty({M, twoH}, p_f32.options());
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1};

  int v = (variant < 0) ? ((M <= 4096) ? 1 : 0) : static_cast<int>(variant);
  int dev = u_xhat_bf16.device().index();
  int BM = 64, BN_HALF = 64, BK = 64;
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  int sms = get_sm_count(dev);

  const char* kname = (v == 0) ? "sm120_bf16_w1_gate_b2_64x64_s2_pf" : "sm120_bf16_w1_gate_b2_ws_64x64_s3";
  int THREADS = (v == 0) ? 128 : 160;
  int stage_bytes = (BM * BK + 2 * BK * BN_HALF) * 2;
  int smem_bytes = (v == 0)
      ? std::max(2 * stage_bytes + 16, 2 * BM * (BN_HALF + 4) * 4)
      : (3 * stage_bytes + 2 * 32 * (BN_HALF + 4) * 4 + 6 * 8);
  unsigned int gx = (v == 0) ? static_cast<unsigned int>(total_tiles)
                             : static_cast<unsigned int>(std::min(total_tiles, sms));

  auto tmap_a = make_tmap_2d(u_xhat_bf16.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2);
  auto tmap_b = make_tmap_2d(w1_bf16_t.data_ptr(), K, twoH, BK, BN_HALF, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f32.data_ptr();
  const void* dh_p = dh_f32.data_ptr();
  void* uhf_p = u_h_f32.data_ptr();
  void* uhb_p = u_h_bf16.data_ptr();
  void* dp_p = d_p_b1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &dh_p, &uhf_p, &uhb_p, &dp_p, &m_i, &h_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1};
}

// 2B. Node B2-b1 TF32 W1 + gate_b2: 0=64x64_s2, 1=ws_64x64_s3
std::tuple<at::Tensor, at::Tensor, at::Tensor> tf32_w1_gate_b2(
    const at::Tensor& u_xhat, const at::Tensor& w1,
    const at::Tensor& p_f32, const at::Tensor& dh_f32, int64_t variant) {
  TORCH_CHECK(u_xhat.is_cuda() && w1.is_cuda() && p_f32.is_cuda() && dh_f32.is_cuda());
  TORCH_CHECK(u_xhat.is_contiguous() && w1.is_contiguous() && p_f32.is_contiguous() && dh_f32.is_contiguous());
  const int64_t M = u_xhat.size(0), K = u_xhat.size(1), twoH = w1.size(0), H = twoH / 2;
  TORCH_CHECK(w1.size(1) == K && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(u_xhat.device());
  auto u_h_f32 = at::empty({M, H}, u_xhat.options());
  auto u_h_bf16 = at::empty({M, H}, u_xhat.options().dtype(at::kBFloat16));
  auto d_p_b1 = at::empty({M, twoH}, u_xhat.options());
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1};

  int v = (variant < 0) ? ((M <= 800) ? 1 : 0) : static_cast<int>(variant);
  int dev = u_xhat.device().index();
  int BM = 64, BN_HALF = 64, BK = 32;
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  int sms = get_sm_count(dev);

  const char* kname = (v == 0) ? "sm120_tf32_w1_gate_b2_64x64_s2" : "sm120_tf32_w1_gate_b2_ws_64x64_s3";
  int THREADS = (v == 0) ? 128 : 160;
  int stage_bytes = (BM * BK + 2 * BN_HALF * BK) * 4;
  int smem_bytes = (v == 0)
      ? std::max(2 * stage_bytes + 16, 2 * BM * (BN_HALF + 4) * 4)
      : (3 * stage_bytes + 2 * 32 * (BN_HALF + 4) * 4 + 6 * 8);
  unsigned int gx = (v == 0) ? static_cast<unsigned int>(total_tiles)
                             : static_cast<unsigned int>(std::min(total_tiles, sms));

  auto tmap_a = make_tmap_2d(u_xhat.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w1.data_ptr(), twoH, K, BN_HALF, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f32.data_ptr();
  const void* dh_p = dh_f32.data_ptr();
  void* uhf_p = u_h_f32.data_ptr();
  void* uhb_p = u_h_bf16.data_ptr();
  void* dp_p = d_p_b1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &dh_p, &uhf_p, &uhb_p, &dp_p, &m_i, &h_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1};
}

// 3. Fused W2 + Bias + Res: 0=64x128_s2, 1=128x64_s2, 2=ws_64x128_s3, 3=ws_64x64_s4
at::Tensor tf32_w2_bias_res(
    const at::Tensor& h, const at::Tensor& w2,
    const c10::optional<at::Tensor>& bias, const c10::optional<at::Tensor>& skip, int64_t variant) {
  TORCH_CHECK(h.is_cuda() && w2.is_cuda() && h.is_contiguous() && w2.is_contiguous());
  const int64_t M = h.size(0), K = h.size(1), N = w2.size(0);
  TORCH_CHECK(w2.size(1) == K && (K % 32 == 0) && (N % 64 == 0));

  c10::cuda::CUDAGuard guard(h.device());
  auto y = at::empty({M, N}, h.options());
  if (M == 0) return y;

  int v = (variant < 0) ? ((M >= 32768) ? 0 : ((M > 2048) ? 1 : 2)) : static_cast<int>(variant);
  if (N % 128 != 0 && (v == 0 || v == 2)) v = 1;
  int dev = h.device().index();
  int sms = get_sm_count(dev);

  const char* kname = nullptr;
  int BM = 64, BN = 128, BK = 32, STAGES = 2, THREADS = 128;
  bool is_ws = false;
  if (v == 0) { kname = "sm120_tf32_w2_bias_res_64x128_s2"; BM = 64; BN = 128; STAGES = 2; THREADS = 128; }
  else if (v == 1) { kname = "sm120_tf32_w2_bias_res_128x64_s2"; BM = 128; BN = 64; STAGES = 2; THREADS = 128; }
  else if (v == 2) { kname = "sm120_tf32_w2_bias_res_ws_64x128_s3"; BM = 64; BN = 128; STAGES = 3; THREADS = 160; is_ws = true; }
  else { kname = "sm120_tf32_w2_bias_res_ws_64x64_s4"; BM = 64; BN = 64; STAGES = 4; THREADS = 160; is_ws = true; }

  int stage_bytes = (BM * BK + BN * BK) * 4;
  int smem_bytes = is_ws
      ? (STAGES * stage_bytes + (BM / 2) * (BN + 4) * 4 + 2 * STAGES * 8)
      : std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (N / BN));
  unsigned int gx = is_ws ? static_cast<unsigned int>(std::min(total_tiles, sms))
                          : static_cast<unsigned int>(total_tiles);

  auto tmap_a = make_tmap_2d(h.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), N, K, BN, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), n_i = static_cast<int>(N), k_i = static_cast<int>(K);
  const void* bias_p = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
  const void* skip_p = (skip.has_value() && skip->defined()) ? skip->data_ptr() : nullptr;
  void* y_p = y.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &bias_p, &skip_p, &y_p, &m_i, &n_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return y;
}

// 4. B1 dy @ W2 + gate_b1: 0=64x128_s2_pf, 1=128x64_s2_pf
std::tuple<at::Tensor, at::Tensor, at::Tensor> tf32_w2b_gate_b1(
    const at::Tensor& dy, const at::Tensor& w2, const at::Tensor& p_f32, int64_t variant) {
  TORCH_CHECK(dy.is_cuda() && w2.is_cuda() && p_f32.is_cuda());
  TORCH_CHECK(dy.is_contiguous() && w2.is_contiguous() && p_f32.is_contiguous());
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f32.size(0) == M && p_f32.size(1) == 2 * H && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto dh_f32 = at::empty({M, H}, dy.options());
  auto dp_f32 = at::empty({M, 2 * H}, dy.options());
  auto dp_bf16 = at::empty({M, 2 * H}, dy.options().dtype(at::kBFloat16));
  if (M == 0) return {dh_f32, dp_f32, dp_bf16};

  int v = (variant < 0) ? ((M <= 4096) ? 1 : 0) : static_cast<int>(variant);
  if (H % 128 != 0) v = 1;
  const char* kname = (v == 0) ? "sm120_tf32_w2b_gate_b1_64x128_s2_pf" : "sm120_tf32_w2b_gate_b1_128x64_s2_pf";
  int BM = (v == 0) ? 64 : 128, BN = (v == 0) ? 128 : 64, BK = 32, STAGES = 2, THREADS = 128;

  const int stage_bytes = (BM * BK + (BN / 32) * BK * 32) * 4;
  const int smem_bytes = std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  auto tmap_a = make_tmap_2d(dy.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), K, H, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dy.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f32.data_ptr();
  void* dh_p = dh_f32.data_ptr();
  void* dpf_p = dp_f32.data_ptr();
  void* dpb_p = dp_bf16.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &dh_p, &dpf_p, &dpb_p, &m_i, &h_i, &k_i};
  unsigned int gx = static_cast<unsigned int>(((M + BM - 1) / BM) * (H / BN));
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {dh_f32, dp_f32, dp_bf16};
}

// 5. B2-fwd dy @ W2 + gate_bwd_accum: 0=64x128_s2_pf, 1=128x64_s2_pf
std::tuple<at::Tensor, at::Tensor, at::Tensor> tf32_w2b_gate_bwd_accum(
    const at::Tensor& dy, const at::Tensor& w2, const at::Tensor& p_f32,
    const c10::optional<at::Tensor>& prior_dp, int64_t variant) {
  TORCH_CHECK(dy.is_cuda() && w2.is_cuda() && p_f32.is_cuda());
  TORCH_CHECK(dy.is_contiguous() && w2.is_contiguous() && p_f32.is_contiguous());
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f32.size(0) == M && p_f32.size(1) == 2 * H && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto dp_f32 = at::empty({M, 2 * H}, dy.options());
  auto dp_bf16 = at::empty({M, 2 * H}, dy.options().dtype(at::kBFloat16));
  auto db1 = at::zeros({2 * H}, dy.options());
  if (M == 0) return {dp_f32, dp_bf16, db1};

  int v = (variant < 0) ? ((M <= 4096) ? 1 : 0) : static_cast<int>(variant);
  if (H % 128 != 0) v = 1;
  const char* kname = (v == 0) ? "sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf" : "sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf";
  int BM = (v == 0) ? 64 : 128, BN = (v == 0) ? 128 : 64, BK = 32, STAGES = 2, THREADS = 128;

  const int stage_bytes = (BM * BK + (BN / 32) * BK * 32) * 4;
  const int smem_bytes = std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  auto tmap_a = make_tmap_2d(dy.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), K, H, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dy.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f32.data_ptr();
  const void* prior_p = (prior_dp.has_value() && prior_dp->defined()) ? prior_dp->data_ptr() : nullptr;
  void* dpf_p = dp_f32.data_ptr();
  void* dpb_p = dp_bf16.data_ptr();
  void* db1_p = db1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &prior_p, &dpf_p, &dpb_p, &db1_p, &m_i, &h_i, &k_i};
  unsigned int gx = static_cast<unsigned int>(((M + BM - 1) / BM) * (H / BN));
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, db1};
}


std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor> tf32_w1_swiglu_fwd_q(
    const at::Tensor& x, const at::Tensor& w1, const at::Tensor& b1, int64_t p_mode, int64_t variant) {
  TORCH_CHECK(x.is_cuda() && w1.is_cuda() && b1.is_cuda());
  TORCH_CHECK(x.is_contiguous() && w1.is_contiguous() && b1.is_contiguous());
  TORCH_CHECK(p_mode == 1 || p_mode == 2);
  const int64_t M = x.size(0), K = x.size(1), twoH = w1.size(0), H = twoH / 2;
  TORCH_CHECK(w1.size(1) == K && b1.size(0) == twoH && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(x.device());
  auto p_f16 = at::empty({M, twoH}, x.options().dtype(at::kHalf));
  c10::optional<at::Tensor> p_scale_opt = c10::nullopt;
  void* ps_p = nullptr;
  if (p_mode == 2) {
    auto ps = at::empty({M, twoH / 32}, x.options().dtype(at::kByte));
    ps_p = ps.data_ptr();
    p_scale_opt = std::move(ps);
  }
  auto h_f32 = at::empty({M, H}, x.options());
  auto h_bf16 = at::empty({M, H}, x.options().dtype(at::kBFloat16));
  if (M == 0) return {p_f16, p_scale_opt, h_f32, h_bf16};

  int v = (variant < 0) ? ((M <= 800) ? 1 : 0) : static_cast<int>(variant);
  int dev = x.device().index();
  int BM = 64, BN_HALF = 64, BK = 32;
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  int sms = get_sm_count(dev);

  const char* kname = (v == 0)
      ? ((p_mode == 1) ? "sm120_tf32_w1_swiglu_fwd_64x64_s2_p16" : "sm120_tf32_w1_swiglu_fwd_64x64_s2_ps16")
      : ((p_mode == 1) ? "sm120_tf32_w1_swiglu_fwd_ws_64x64_s3_p16" : "sm120_tf32_w1_swiglu_fwd_ws_64x64_s3_ps16");
  int THREADS = (v == 0) ? 128 : 160;
  int stage_bytes = (BM * BK + 2 * BN_HALF * BK) * 4;
  int smem_bytes = (v == 0)
      ? std::max(2 * stage_bytes + 16, 2 * BM * (BN_HALF + 4) * 4)
      : (3 * stage_bytes + 2 * 32 * (BN_HALF + 4) * 4 + 6 * 8);
  unsigned int gx = (v == 0) ? static_cast<unsigned int>(total_tiles)
                             : static_cast<unsigned int>(std::min(total_tiles, sms));

  auto tmap_a = make_tmap_2d(x.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w1.data_ptr(), twoH, K, BN_HALF, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* b1_p = b1.data_ptr();
  void* p_p = p_f16.data_ptr();
  void* hf_p = h_f32.data_ptr();
  void* hb_p = h_bf16.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &b1_p, &p_p, &ps_p, &hf_p, &hb_p, &m_i, &h_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {p_f16, p_scale_opt, h_f32, h_bf16};
}

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor> tf32_w2b_gate_b1_q(
    const at::Tensor& dy, const at::Tensor& w2,
    const at::Tensor& p_f16, const c10::optional<at::Tensor>& p_scale,
    int64_t p_mode, int64_t dh_mode, int64_t variant) {
  TORCH_CHECK(dy.is_cuda() && w2.is_cuda() && p_f16.is_cuda());
  TORCH_CHECK(dy.is_contiguous() && w2.is_contiguous() && p_f16.is_contiguous());
  TORCH_CHECK((p_mode == 1 && dh_mode == 0) || (p_mode == 2 && dh_mode == 2));
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f16.size(0) == M && p_f16.size(1) == 2 * H && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto dh_out = at::empty({M, H}, dy.options().dtype(dh_mode == 2 ? at::kHalf : at::kFloat));
  c10::optional<at::Tensor> dh_scale_opt = c10::nullopt;
  void* dhs_p = nullptr;
  if (dh_mode == 2) {
    auto dhs = at::empty({M, H / 32}, dy.options().dtype(at::kByte));
    dhs_p = dhs.data_ptr();
    dh_scale_opt = std::move(dhs);
  }
  auto dp_f32 = at::empty({M, 2 * H}, dy.options());
  auto dp_bf16 = at::empty({M, 2 * H}, dy.options().dtype(at::kBFloat16));
  if (M == 0) return {dh_out, dh_scale_opt, dp_f32, dp_bf16};

  int v = (variant < 0) ? ((M <= 4096) ? 1 : 0) : static_cast<int>(variant);
  if (H % 128 != 0) v = 1;
  const char* kname = (v == 0)
      ? ((p_mode == 1) ? "sm120_tf32_w2b_gate_b1_64x128_s2_pf_q1" : "sm120_tf32_w2b_gate_b1_64x128_s2_pf_q2")
      : ((p_mode == 1) ? "sm120_tf32_w2b_gate_b1_128x64_s2_pf_q1" : "sm120_tf32_w2b_gate_b1_128x64_s2_pf_q2");
  int BM = (v == 0) ? 64 : 128, BN = (v == 0) ? 128 : 64, BK = 32, STAGES = 2, THREADS = 128;

  const int stage_bytes = (BM * BK + (BN / 32) * BK * 32) * 4;
  const int smem_bytes = std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  auto tmap_a = make_tmap_2d(dy.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), K, H, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dy.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f16.data_ptr();
  const void* ps_p = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  void* dh_p = dh_out.data_ptr();
  void* dpf_p = dp_f32.data_ptr();
  void* dpb_p = dp_bf16.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &ps_p, &dh_p, &dhs_p, &dpf_p, &dpb_p, &m_i, &h_i, &k_i};
  unsigned int gx = static_cast<unsigned int>(((M + BM - 1) / BM) * (H / BN));
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {dh_out, dh_scale_opt, dp_f32, dp_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> bf16_w1_gate_b2_q(
    const at::Tensor& u_xhat_bf16, const at::Tensor& w1_bf16_t,
    const at::Tensor& p_f16, const c10::optional<at::Tensor>& p_scale,
    const at::Tensor& dh_in, const c10::optional<at::Tensor>& dh_scale,
    int64_t p_mode, int64_t dh_mode, int64_t dp_mode, int64_t variant) {
  TORCH_CHECK(u_xhat_bf16.is_cuda() && w1_bf16_t.is_cuda() && p_f16.is_cuda() && dh_in.is_cuda());
  TORCH_CHECK(u_xhat_bf16.is_contiguous() && w1_bf16_t.is_contiguous() && p_f16.is_contiguous() && dh_in.is_contiguous());
  int qid = (p_mode == 1 && dh_mode == 0 && dp_mode == 0) ? 1
          : ((p_mode == 2 && dh_mode == 2 && dp_mode == 0) ? 2
          : ((p_mode == 2 && dh_mode == 2 && dp_mode == 2) ? 3 : 0));
  TORCH_CHECK(qid > 0);
  const int64_t M = u_xhat_bf16.size(0), K = u_xhat_bf16.size(1), twoH = w1_bf16_t.size(1), H = twoH / 2;
  TORCH_CHECK(w1_bf16_t.size(0) == K && (K % 64 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(u_xhat_bf16.device());
  auto f32_opts = u_xhat_bf16.options().dtype(at::kFloat);
  auto u_h_f32 = at::empty({M, H}, f32_opts);
  auto u_h_bf16 = at::empty({M, H}, u_xhat_bf16.options());
  auto d_p_b1 = at::empty({M, twoH}, u_xhat_bf16.options().dtype(dp_mode == 2 ? at::kHalf : at::kFloat));
  c10::optional<at::Tensor> dp_scale_opt = c10::nullopt;
  void* dps_p = nullptr;
  if (dp_mode == 2) {
    auto dps = at::empty({M, twoH / 32}, u_xhat_bf16.options().dtype(at::kByte));
    dps_p = dps.data_ptr();
    dp_scale_opt = std::move(dps);
  }
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1, dp_scale_opt};

  int v = (variant < 0) ? ((M <= 4096) ? 1 : 0) : static_cast<int>(variant);
  int dev = u_xhat_bf16.device().index();
  int BM = 64, BN_HALF = 64, BK = 64;
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  int sms = get_sm_count(dev);

  static const char* k_s2[4] = {nullptr, "sm120_bf16_w1_gate_b2_64x64_s2_pf_q1", "sm120_bf16_w1_gate_b2_64x64_s2_pf_q2", "sm120_bf16_w1_gate_b2_64x64_s2_pf_q3"};
  static const char* k_ws[4] = {nullptr, "sm120_bf16_w1_gate_b2_ws_64x64_s3_q1", "sm120_bf16_w1_gate_b2_ws_64x64_s3_q2", "sm120_bf16_w1_gate_b2_ws_64x64_s3_q3"};
  const char* kname = (v == 0) ? k_s2[qid] : k_ws[qid];
  int THREADS = (v == 0) ? 128 : 160;
  int stage_bytes = (BM * BK + 2 * BK * BN_HALF) * 2;
  int smem_bytes = (v == 0)
      ? std::max(2 * stage_bytes + 16, 2 * BM * (BN_HALF + 4) * 4)
      : (3 * stage_bytes + 2 * 32 * (BN_HALF + 4) * 4 + 6 * 8);
  unsigned int gx = (v == 0) ? static_cast<unsigned int>(total_tiles)
                             : static_cast<unsigned int>(std::min(total_tiles, sms));

  auto tmap_a = make_tmap_2d(u_xhat_bf16.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2);
  auto tmap_b = make_tmap_2d(w1_bf16_t.data_ptr(), K, twoH, BK, BN_HALF, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f16.data_ptr();
  const void* ps_p = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  const void* dh_p = dh_in.data_ptr();
  const void* dhs_p = (dh_scale.has_value() && dh_scale->defined()) ? dh_scale->data_ptr() : nullptr;
  void* uhf_p = u_h_f32.data_ptr();
  void* uhb_p = u_h_bf16.data_ptr();
  void* dp_p = d_p_b1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &ps_p, &dh_p, &dhs_p, &uhf_p, &uhb_p, &dp_p, &dps_p, &m_i, &h_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1, dp_scale_opt};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>> tf32_w1_gate_b2_q(
    const at::Tensor& u_xhat, const at::Tensor& w1,
    const at::Tensor& p_f16, const c10::optional<at::Tensor>& p_scale,
    const at::Tensor& dh_in, const c10::optional<at::Tensor>& dh_scale,
    int64_t p_mode, int64_t dh_mode, int64_t dp_mode, int64_t variant) {
  TORCH_CHECK(u_xhat.is_cuda() && w1.is_cuda() && p_f16.is_cuda() && dh_in.is_cuda());
  TORCH_CHECK(u_xhat.is_contiguous() && w1.is_contiguous() && p_f16.is_contiguous() && dh_in.is_contiguous());
  int qid = (p_mode == 1 && dh_mode == 0 && dp_mode == 0) ? 1
          : ((p_mode == 2 && dh_mode == 2 && dp_mode == 0) ? 2
          : ((p_mode == 2 && dh_mode == 2 && dp_mode == 2) ? 3 : 0));
  TORCH_CHECK(qid > 0);
  const int64_t M = u_xhat.size(0), K = u_xhat.size(1), twoH = w1.size(0), H = twoH / 2;
  TORCH_CHECK(w1.size(1) == K && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(u_xhat.device());
  auto u_h_f32 = at::empty({M, H}, u_xhat.options());
  auto u_h_bf16 = at::empty({M, H}, u_xhat.options().dtype(at::kBFloat16));
  auto d_p_b1 = at::empty({M, twoH}, u_xhat.options().dtype(dp_mode == 2 ? at::kHalf : at::kFloat));
  c10::optional<at::Tensor> dp_scale_opt = c10::nullopt;
  void* dps_p = nullptr;
  if (dp_mode == 2) {
    auto dps = at::empty({M, twoH / 32}, u_xhat.options().dtype(at::kByte));
    dps_p = dps.data_ptr();
    dp_scale_opt = std::move(dps);
  }
  if (M == 0) return {u_h_f32, u_h_bf16, d_p_b1, dp_scale_opt};

  int v = (variant < 0) ? ((M <= 800) ? 1 : 0) : static_cast<int>(variant);
  int dev = u_xhat.device().index();
  int BM = 64, BN_HALF = 64, BK = 32;
  int total_tiles = static_cast<int>(((M + BM - 1) / BM) * (H / BN_HALF));
  int sms = get_sm_count(dev);

  static const char* k_s2[4] = {nullptr, "sm120_tf32_w1_gate_b2_64x64_s2_q1", "sm120_tf32_w1_gate_b2_64x64_s2_q2", "sm120_tf32_w1_gate_b2_64x64_s2_q3"};
  static const char* k_ws[4] = {nullptr, "sm120_tf32_w1_gate_b2_ws_64x64_s3_q1", "sm120_tf32_w1_gate_b2_ws_64x64_s3_q2", "sm120_tf32_w1_gate_b2_ws_64x64_s3_q3"};
  const char* kname = (v == 0) ? k_s2[qid] : k_ws[qid];
  int THREADS = (v == 0) ? 128 : 160;
  int stage_bytes = (BM * BK + 2 * BN_HALF * BK) * 4;
  int smem_bytes = (v == 0)
      ? std::max(2 * stage_bytes + 16, 2 * BM * (BN_HALF + 4) * 4)
      : (3 * stage_bytes + 2 * 32 * (BN_HALF + 4) * 4 + 6 * 8);
  unsigned int gx = (v == 0) ? static_cast<unsigned int>(total_tiles)
                             : static_cast<unsigned int>(std::min(total_tiles, sms));

  auto tmap_a = make_tmap_2d(u_xhat.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w1.data_ptr(), twoH, K, BN_HALF, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dev, kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f16.data_ptr();
  const void* ps_p = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  const void* dh_p = dh_in.data_ptr();
  const void* dhs_p = (dh_scale.has_value() && dh_scale->defined()) ? dh_scale->data_ptr() : nullptr;
  void* uhf_p = u_h_f32.data_ptr();
  void* uhb_p = u_h_bf16.data_ptr();
  void* dp_p = d_p_b1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &ps_p, &dh_p, &dhs_p, &uhf_p, &uhb_p, &dp_p, &dps_p, &m_i, &h_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {u_h_f32, u_h_bf16, d_p_b1, dp_scale_opt};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> tf32_w2b_gate_bwd_accum_q(
    const at::Tensor& dy, const at::Tensor& w2,
    const at::Tensor& p_f16, const c10::optional<at::Tensor>& p_scale,
    const c10::optional<at::Tensor>& prior_dp, const c10::optional<at::Tensor>& prior_scale,
    int64_t p_mode, int64_t prior_mode, int64_t variant) {
  TORCH_CHECK(dy.is_cuda() && w2.is_cuda() && p_f16.is_cuda());
  TORCH_CHECK(dy.is_contiguous() && w2.is_contiguous() && p_f16.is_contiguous());
  int qid = (p_mode == 1 && prior_mode == 0) ? 1
          : ((p_mode == 2 && prior_mode == 0) ? 2
          : ((p_mode == 2 && prior_mode == 2) ? 3 : 0));
  TORCH_CHECK(qid > 0);
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f16.size(0) == M && p_f16.size(1) == 2 * H && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto dp_f32 = at::empty({M, 2 * H}, dy.options());
  auto dp_bf16 = at::empty({M, 2 * H}, dy.options().dtype(at::kBFloat16));
  auto db1 = at::zeros({2 * H}, dy.options());
  if (M == 0) return {dp_f32, dp_bf16, db1};

  int v = (variant < 0) ? ((M <= 4096) ? 1 : 0) : static_cast<int>(variant);
  if (H % 128 != 0) v = 1;
  static const char* k_64[4]  = {nullptr, "sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q1", "sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q2", "sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q3"};
  static const char* k_128[4] = {nullptr, "sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q1", "sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q2", "sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q3"};
  const char* kname = (v == 0) ? k_64[qid] : k_128[qid];
  int BM = (v == 0) ? 64 : 128, BN = (v == 0) ? 128 : 64, BK = 32, STAGES = 2, THREADS = 128;

  const int stage_bytes = (BM * BK + (BN / 32) * BK * 32) * 4;
  const int smem_bytes = std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  auto tmap_a = make_tmap_2d(dy.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), K, H, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dy.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f16.data_ptr();
  const void* ps_p = (p_scale.has_value() && p_scale->defined()) ? p_scale->data_ptr() : nullptr;
  const void* prior_p = (prior_dp.has_value() && prior_dp->defined()) ? prior_dp->data_ptr() : nullptr;
  const void* priors_p = (prior_scale.has_value() && prior_scale->defined()) ? prior_scale->data_ptr() : nullptr;
  void* dpf_p = dp_f32.data_ptr();
  void* dpb_p = dp_bf16.data_ptr();
  void* db1_p = db1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &ps_p, &prior_p, &priors_p, &dpf_p, &dpb_p, &db1_p, &m_i, &h_i, &k_i};
  unsigned int gx = static_cast<unsigned int>(((M + BM - 1) / BM) * (H / BN));
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f32, dp_bf16, db1};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> dequant_sfp16_colsum_bf16(
    const at::Tensor& x_f16, const at::Tensor& x_scale) {
  TORCH_CHECK(x_f16.is_cuda() && x_scale.is_cuda() && x_f16.is_contiguous() && x_scale.is_contiguous());
  const int64_t M = x_f16.size(0), N = x_f16.size(1);
  TORCH_CHECK(N % 32 == 0 && x_scale.size(0) == M && x_scale.size(1) == N / 32);
  c10::cuda::CUDAGuard guard(x_f16.device());
  auto out_f32 = at::empty({M, N}, x_f16.options().dtype(at::kFloat));
  auto out_bf16 = at::empty({M, N}, x_f16.options().dtype(at::kBFloat16));
  auto colsum = at::zeros({N}, x_f16.options().dtype(at::kFloat));
  if (M == 0) return {out_f32, out_bf16, colsum};
  CUfunction fn = get_kernel(x_f16.device().index(), "sm120_dequant_sfp16_colsum_bf16", 0);
  const void* xp = x_f16.data_ptr();
  const void* xsp = x_scale.data_ptr();
  void* ofp = out_f32.data_ptr();
  void* obp = out_bf16.data_ptr();
  void* csp = colsum.data_ptr();
  int mi = static_cast<int>(M), ni = static_cast<int>(N);
  void* args[] = {&xp, &xsp, &ofp, &obp, &csp, &mi, &ni};
  unsigned int gx = static_cast<unsigned int>((N + 255) / 256);
  unsigned int gy = static_cast<unsigned int>((M + 255) / 256);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, stream, args, nullptr));
  return {out_f32, out_bf16, colsum};
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> tf32_w2b_gate_b1_q_dp16(
    const at::Tensor& dy, const at::Tensor& w2,
    const at::Tensor& p_f16, const at::Tensor& p_scale, int64_t variant) {
  TORCH_CHECK(dy.is_cuda() && w2.is_cuda() && p_f16.is_cuda() && p_scale.is_cuda());
  TORCH_CHECK(dy.is_contiguous() && w2.is_contiguous() && p_f16.is_contiguous() && p_scale.is_contiguous());
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f16.size(0) == M && p_f16.size(1) == 2 * H && (K % 32 == 0) && (H % 64 == 0));

  c10::cuda::CUDAGuard guard(dy.device());
  auto dh_f16 = at::empty({M, H}, dy.options().dtype(at::kHalf));
  auto dh_scale = at::empty({M, H / 32}, dy.options().dtype(at::kByte));
  auto dp_f16 = at::empty({M, 2 * H}, dy.options().dtype(at::kHalf));
  auto dp_scale = at::empty({M, (2 * H) / 32}, dy.options().dtype(at::kByte));
  auto dp_bf16 = at::empty({M, 2 * H}, dy.options().dtype(at::kBFloat16));
  if (M == 0) return {dh_f16, dh_scale, dp_f16, dp_scale, dp_bf16};

  int v = (variant < 0) ? (((M <= 768) || (H < 1024 && M <= 4096)) ? 1 : 0) : static_cast<int>(variant);
  if (H % 128 != 0) v = 1;
  const char* kname = (v == 0) ? "sm120_tf32_w2b_gate_b1_64x128_s2_pf_q2_dp16"
                               : "sm120_tf32_w2b_gate_b1_128x64_s2_pf_q2_dp16";
  int BM = (v == 0) ? 64 : 128, BN = (v == 0) ? 128 : 64, BK = 32, STAGES = 2, THREADS = 128;

  const int stage_bytes = (BM * BK + (BN / 32) * BK * 32) * 4;
  const int smem_bytes = std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  auto tmap_a = make_tmap_2d(dy.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), K, H, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dy.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f16.data_ptr();
  const void* ps_p = p_scale.data_ptr();
  void* dh_p = dh_f16.data_ptr();
  void* dhs_p = dh_scale.data_ptr();
  void* dp_p = dp_f16.data_ptr();
  void* dps_p = dp_scale.data_ptr();
  void* dpb_p = dp_bf16.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &ps_p, &dh_p, &dhs_p, &dp_p, &dps_p, &dpb_p, &m_i, &h_i, &k_i};
  unsigned int gx = static_cast<unsigned int>(((M + BM - 1) / BM) * (H / BN));
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {dh_f16, dh_scale, dp_f16, dp_scale, dp_bf16};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> tf32_w2b_gate_bwd_accum_q_dp16(
    const at::Tensor& dy, const at::Tensor& w2,
    const at::Tensor& p_f16, const at::Tensor& p_scale,
    const c10::optional<at::Tensor>& prior_dp, const c10::optional<at::Tensor>& prior_scale,
    int64_t variant) {
  TORCH_CHECK(dy.is_cuda() && w2.is_cuda() && p_f16.is_cuda() && p_scale.is_cuda());
  TORCH_CHECK(dy.device() == w2.device() && dy.device() == p_f16.device() && dy.device() == p_scale.device(),
              "tf32_w2b_gate_bwd_accum_q_dp16: all tensors must be on the same CUDA device");
  TORCH_CHECK(dy.scalar_type() == at::kFloat && w2.scalar_type() == at::kFloat &&
              p_f16.scalar_type() == at::kHalf && p_scale.scalar_type() == at::kByte);
  TORCH_CHECK(dy.dim() == 2 && w2.dim() == 2 && p_f16.dim() == 2 && p_scale.dim() == 2);
  TORCH_CHECK(dy.is_contiguous() && w2.is_contiguous() && p_f16.is_contiguous() && p_scale.is_contiguous());
  const int64_t M = dy.size(0), K = dy.size(1), H = w2.size(1);
  TORCH_CHECK(w2.size(0) == K && p_f16.size(0) == M && p_f16.size(1) == 2 * H &&
              p_scale.size(0) == M && p_scale.size(1) == (2 * H) / 32 && (K % 32 == 0) && (H % 64 == 0));
  const bool has_prior = prior_dp.has_value() && prior_dp->defined();
  const bool has_prior_scale = prior_scale.has_value() && prior_scale->defined();
  TORCH_CHECK(has_prior == has_prior_scale,
              "tf32_w2b_gate_bwd_accum_q_dp16: prior_dp and prior_scale must both be provided or both None");
  at::Tensor prior_dp_al, prior_sc_al;
  if (has_prior) {
    TORCH_CHECK(prior_dp->is_cuda() && prior_dp->device() == dy.device() &&
                prior_dp->scalar_type() == at::kHalf && prior_dp->dim() == 2 &&
                prior_dp->size(0) == M && prior_dp->size(1) == 2 * H && prior_dp->is_contiguous(),
                "tf32_w2b_gate_bwd_accum_q_dp16: invalid prior_dp");
    TORCH_CHECK(prior_scale->is_cuda() && prior_scale->device() == dy.device() &&
                prior_scale->scalar_type() == at::kByte && prior_scale->dim() == 2 &&
                prior_scale->size(0) == M && prior_scale->size(1) == (2 * H) / 32 && prior_scale->is_contiguous(),
                "tf32_w2b_gate_bwd_accum_q_dp16: invalid prior_scale");
    prior_dp_al = ((reinterpret_cast<uintptr_t>(prior_dp->data_ptr()) & 15u) == 0) ? *prior_dp : prior_dp->clone();
    prior_sc_al = *prior_scale;
  }

  c10::cuda::CUDAGuard guard(dy.device());
  auto dp_f16 = at::empty({M, 2 * H}, dy.options().dtype(at::kHalf));
  auto dp_scale = at::empty({M, (2 * H) / 32}, dy.options().dtype(at::kByte));
  auto dp_bf16 = at::empty({M, 2 * H}, dy.options().dtype(at::kBFloat16));
  auto db1 = at::zeros({2 * H}, dy.options());
  if (M == 0) return {dp_f16, dp_scale, dp_bf16, db1};

  int v = (variant < 0) ? (((M <= 768) || (H < 1024 && M <= 4096)) ? 1 : 0) : static_cast<int>(variant);
  if (H % 128 != 0) v = 1;
  const char* kname = (v == 0) ? "sm120_tf32_w2b_gate_bwd_accum_64x128_s2_pf_q3_dp16"
                               : "sm120_tf32_w2b_gate_bwd_accum_128x64_s2_pf_q3_dp16";
  int BM = (v == 0) ? 64 : 128, BN = (v == 0) ? 128 : 64, BK = 32, STAGES = 2, THREADS = 128;

  const int stage_bytes = (BM * BK + (BN / 32) * BK * 32) * 4;
  const int smem_bytes = std::max(STAGES * stage_bytes + STAGES * 8, BM * (BN + 4) * 4);
  auto tmap_a = make_tmap_2d(dy.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  auto tmap_b = make_tmap_2d(w2.data_ptr(), K, H, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  CUfunction fn = get_kernel(dy.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), h_i = static_cast<int>(H), k_i = static_cast<int>(K);
  const void* p_p = p_f16.data_ptr();
  const void* ps_p = p_scale.data_ptr();
  const void* prior_p = has_prior ? prior_dp_al.data_ptr() : nullptr;
  const void* priors_p = has_prior ? prior_sc_al.data_ptr() : nullptr;
  void* dp_p = dp_f16.data_ptr();
  void* dps_p = dp_scale.data_ptr();
  void* dpb_p = dp_bf16.data_ptr();
  void* db1_p = db1.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &p_p, &ps_p, &prior_p, &priors_p, &dp_p, &dps_p, &dpb_p, &db1_p, &m_i, &h_i, &k_i};
  unsigned int gx = static_cast<unsigned int>(((M + BM - 1) / BM) * (H / BN));
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return {dp_f16, dp_scale, dp_bf16, db1};
}

at::Tensor sfp16_f32_nn_gemm(
    const at::Tensor& a_f16, const at::Tensor& a_scale, const at::Tensor& b_f32, int64_t variant) {
  TORCH_CHECK(a_f16.is_cuda() && a_scale.is_cuda() && b_f32.is_cuda());
  TORCH_CHECK(a_f16.device() == a_scale.device() && a_f16.device() == b_f32.device(),
              "sfp16_f32_nn_gemm: all operands must be on the same CUDA device");
  TORCH_CHECK(a_f16.dim() == 2 && a_scale.dim() == 2 && b_f32.dim() == 2,
              "sfp16_f32_nn_gemm: expected 2D tensors");
  TORCH_CHECK(a_f16.is_contiguous() && a_scale.is_contiguous() && b_f32.is_contiguous());
  TORCH_CHECK(a_f16.scalar_type() == at::kHalf && a_scale.scalar_type() == at::kByte && b_f32.scalar_type() == at::kFloat);
  const int64_t M = a_f16.size(0), K = a_f16.size(1), N = b_f32.size(1);
  TORCH_CHECK(b_f32.size(0) == K && a_scale.size(0) == M && a_scale.size(1) == K / 32 && (K % 32 == 0) && (N % 64 == 0));

  c10::cuda::CUDAGuard guard(a_f16.device());
  auto c_out = at::empty({M, N}, b_f32.options());
  if (M == 0) return c_out;

  int v = static_cast<int>(variant);
  if (v < 0) {
    v = (N % 128 == 0) ? 0 : 2;
  }
  TORCH_CHECK(v >= 0 && v < 4, "sfp16_f32_nn_gemm: invalid variant=", v);
  if (v == 3 && (N % 256 != 0)) v = 0;
  if ((v == 0 || v == 1) && (N % 128 != 0)) v = 2;

  static const char* k_names[4] = {
    "sm120_sfp16_f32_nn_gemm_64x128_s2",
    "sm120_sfp16_f32_nn_gemm_64x128_s3",
    "sm120_sfp16_f32_nn_gemm_128x64_s2",
    "sm120_sfp16_f32_nn_gemm_64x256_s2",
  };
  static const int k_bm[4] = {64, 64, 128, 64};
  static const int k_bn[4] = {128, 128, 64, 256};
  static const int k_st[4] = {2, 3, 2, 2};
  static const int k_th[4] = {128, 128, 128, 256};

  const int BM = k_bm[v], BN = k_bn[v], STAGES = k_st[v], THREADS = k_th[v], BK = 32;
  const int stage_bytes = BM * BK * 2 + (BN / 32) * BK * 32 * 4;
  const int epilogue_bytes = BM * (BN + 4) * 4;
  const int mbar_offset = (std::max(STAGES * stage_bytes, epilogue_bytes) + 15) & ~15;
  const int smem_bytes = mbar_offset + STAGES * 8;
  auto tmap_a = make_tmap_2d(a_f16.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_64B);
  auto tmap_b = make_tmap_2d(b_f32.data_ptr(), K, N, BK, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, CU_TENSOR_MAP_SWIZZLE_128B);

  CUfunction fn = get_kernel(a_f16.device().index(), k_names[v], std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), n_i = static_cast<int>(N), k_i = static_cast<int>(K);
  const void* sc_p = a_scale.data_ptr();
  void* c_p = c_out.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &sc_p, &c_p, &m_i, &n_i, &k_i};
  const int64_t gx64 = ((M + BM - 1) / BM) * (N / BN);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX), "sfp16_f32_nn_gemm: grid overflow");
  unsigned int gx = static_cast<unsigned int>(gx64);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return c_out;
}


at::Tensor sfp16_f16_nn_gemm(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in, int64_t variant) {
  TORCH_CHECK(a_f16_in.is_cuda() && a_scale_in.is_cuda() && b_f16_in.is_cuda());
  TORCH_CHECK(a_f16_in.device() == a_scale_in.device() && a_f16_in.device() == b_f16_in.device(),
              "sfp16_f16_nn_gemm: all operands must be on the same CUDA device");
  TORCH_CHECK(a_f16_in.dim() == 2 && a_scale_in.dim() == 2 && b_f16_in.dim() == 2);
  TORCH_CHECK(a_f16_in.is_contiguous() && a_scale_in.is_contiguous() && b_f16_in.is_contiguous());
  TORCH_CHECK(a_f16_in.scalar_type() == at::kHalf && a_scale_in.scalar_type() == at::kByte && b_f16_in.scalar_type() == at::kHalf);
  const int64_t M = a_f16_in.size(0), K = a_f16_in.size(1), N = b_f16_in.size(1);
  TORCH_CHECK(K > 0 && N > 0 && M <= INT32_MAX && K <= INT32_MAX && N <= INT32_MAX,
              "sfp16_f16_nn_gemm: invalid dimensions M=", M, " K=", K, " N=", N);
  TORCH_CHECK(variant >= -1 && variant <= 7, "Unknown sfp16_f16_nn_gemm variant: ", variant);
  TORCH_CHECK(b_f16_in.size(0) == K && a_scale_in.size(0) == M && a_scale_in.size(1) == K / 32 && (K % 32 == 0) && (N % 64 == 0));
  c10::cuda::CUDAGuard guard(a_f16_in.device());
  auto c_out = at::empty({M, N}, a_f16_in.options().dtype(at::kFloat));
  if (M == 0) return c_out;

  at::Tensor a_f16 = ((reinterpret_cast<uintptr_t>(a_f16_in.data_ptr()) & 15u) == 0) ? a_f16_in : a_f16_in.clone();
  at::Tensor b_f16 = ((reinterpret_cast<uintptr_t>(b_f16_in.data_ptr()) & 15u) == 0) ? b_f16_in : b_f16_in.clone();
  at::Tensor a_scale = ((reinterpret_cast<uintptr_t>(a_scale_in.data_ptr()) & 1u) == 0) ? a_scale_in : a_scale_in.clone();

  int v = static_cast<int>(variant);
  if (v < 0) {
    if (N % 128 != 0) {
      TORCH_CHECK(K % 64 == 0, "sfp16_f16_nn_gemm: N%128!=0 requires K%64==0");
      v = 3;
    } else if (K % 64 != 0) {
      v = (M >= 4096) ? 6 : 0;
    } else if (M <= 448 && N >= 512) {
      v = 4;  // 32x128_bk64_s3 (124 regs, 0 spills)
    } else if (M <= 1024 && N >= 512) {
      v = 3;  // 64x64_bk64_s3 (120 regs, 0 spills)
    } else if (M >= 4096) {
      v = 6;  // 128x128_bk32_s3 (2 CTAs/SM, 16 warps/SM, 128 regs, 0 spills -> 151 TF on Edge!)
    } else {
      v = 2;  // 64x128_bk64_s2 (2 CTAs/SM, 168 regs, 0 spills, warp-local epilogue -> Rev/Geo!)
    }
  }
  const char* kname = nullptr;
  int BM = 64, BN = 128, BK = 32, STAGES = 3, THREADS = 128, WN_WARP = 64, NUM_W = 4;
  switch (v) {
    case 0: kname = "sm120_sfp16_f16_nn_gemm_64x128_s3";       BM = 64;  BN = 128; BK = 32; STAGES = 3; THREADS = 128; WN_WARP = 64; NUM_W = 4; break;
    case 1: kname = "sm120_sfp16_f16_nn_gemm_64x128_s4";       BM = 64;  BN = 128; BK = 32; STAGES = 4; THREADS = 128; WN_WARP = 64; NUM_W = 4; break;
    case 2: kname = "sm120_sfp16_f16_nn_gemm_64x128_bk64_s2";  BM = 64;  BN = 128; BK = 64; STAGES = 2; THREADS = 128; WN_WARP = 64; NUM_W = 4; break;
    case 3: kname = "sm120_sfp16_f16_nn_gemm_64x64_bk64_s3";   BM = 64;  BN = 64;  BK = 64; STAGES = 3; THREADS = 128; WN_WARP = 32; NUM_W = 4; break;
    case 4: kname = "sm120_sfp16_f16_nn_gemm_32x128_bk64_s3";  BM = 32;  BN = 128; BK = 64; STAGES = 3; THREADS = 128; WN_WARP = 32; NUM_W = 4; break;
    case 5: kname = "sm120_sfp16_f16_nn_gemm_64x128_bk64_s3";  BM = 64;  BN = 128; BK = 64; STAGES = 3; THREADS = 128; WN_WARP = 64; NUM_W = 4; break;
    case 6: kname = "sm120_sfp16_f16_nn_gemm_128x128_bk32_s3"; BM = 128; BN = 128; BK = 32; STAGES = 3; THREADS = 256; WN_WARP = 64; NUM_W = 8; break;
    case 7: kname = "sm120_sfp16_f16_nn_gemm_64x256_bk32_s2";  BM = 64;  BN = 256; BK = 32; STAGES = 2; THREADS = 256; WN_WARP = 64; NUM_W = 8; break;
    default: TORCH_CHECK(false, "Unknown sfp16_f16_nn_gemm variant");
  }
  TORCH_CHECK((K % BK == 0) && (N % BN == 0));
  const int stage_bytes = (BM * BK + (BN / 64) * BK * 64) * 2;
  const int epilogue_bytes = NUM_W * 8 * (WN_WARP + 4) * 4;
  const int mbar_offset = (std::max(STAGES * stage_bytes, epilogue_bytes) + 15) & ~15;
  const int smem_bytes = mbar_offset + STAGES * 8;
  CUtensorMapSwizzle swz_a = (BK == 64) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  auto tmap_a = make_tmap_2d(a_f16.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, swz_a);
  auto tmap_b = make_tmap_2d(b_f16.data_ptr(), K, N, BK, 64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_128B);

  CUfunction fn = get_kernel(a_f16.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), n_i = static_cast<int>(N), k_i = static_cast<int>(K);
  const void* sc_p = a_scale.data_ptr();
  void* c_p = c_out.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &sc_p, &c_p, &m_i, &n_i, &k_i};
  const int64_t gx64 = ((M + BM - 1) / BM) * (N / BN);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX), "sfp16_f16_nn_gemm: grid overflow");
  unsigned int gx = static_cast<unsigned int>(gx64);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return c_out;
}


static at::Tensor ensure_aligned16_cuda(const at::Tensor& t) {
  return ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0) ? t : t.clone();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
sfp16_f16_nn_gemm_rms_res_b1_mxfp8(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in,
    const at::Tensor& x_in, const at::Tensor& gamma_in, const at::Tensor& rstd_in,
    const at::Tensor& dy_f32_in) {
  TORCH_CHECK(a_f16_in.is_cuda() && a_f16_in.dtype() == at::kHalf && a_f16_in.is_contiguous() && a_f16_in.dim() == 2);
  TORCH_CHECK(a_scale_in.is_cuda() && a_scale_in.dtype() == at::kByte && a_scale_in.is_contiguous() && a_scale_in.dim() == 2);
  TORCH_CHECK(b_f16_in.is_cuda() && b_f16_in.dtype() == at::kHalf && b_f16_in.is_contiguous() && b_f16_in.dim() == 2);
  TORCH_CHECK(x_in.is_cuda() && x_in.dtype() == at::kFloat && x_in.is_contiguous() && x_in.dim() == 2);
  TORCH_CHECK(gamma_in.is_cuda() && gamma_in.dtype() == at::kFloat && gamma_in.is_contiguous() && gamma_in.dim() == 1);
  TORCH_CHECK(rstd_in.is_cuda() && rstd_in.dtype() == at::kFloat && rstd_in.is_contiguous() && rstd_in.dim() == 1);
  TORCH_CHECK(dy_f32_in.is_cuda() && dy_f32_in.dtype() == at::kFloat && dy_f32_in.is_contiguous() && dy_f32_in.dim() == 2);
  const auto dev = a_f16_in.device();
  TORCH_CHECK(a_scale_in.device() == dev && b_f16_in.device() == dev && x_in.device() == dev &&
              gamma_in.device() == dev && rstd_in.device() == dev && dy_f32_in.device() == dev,
              "sfp16_f16_nn_gemm_rms_res_b1_mxfp8: all inputs must reside on the same CUDA device");
  const int64_t M = a_f16_in.size(0), K = a_f16_in.size(1), N = b_f16_in.size(1);
  TORCH_CHECK(K > 0 && N == 256 && b_f16_in.size(0) == K && (K % 32 == 0) &&
              M <= INT32_MAX && K <= INT32_MAX &&
              a_scale_in.size(0) == M && a_scale_in.size(1) == K / 32 &&
              x_in.size(0) == M && x_in.size(1) == 256 && gamma_in.size(0) == 256 &&
              rstd_in.size(0) == M && dy_f32_in.size(0) == M && dy_f32_in.size(1) == 256);

  c10::cuda::CUDAGuard guard(dev);
  const int64_t k_tiles = (M + 63) / 64;
  TORCH_CHECK(k_tiles * 2 <= static_cast<int64_t>(INT32_MAX), "sfp16_f16_nn_gemm_rms_res_b1_mxfp8: grid overflow");
  auto dx_f32 = at::empty({M, 256}, x_in.options());
  auto alpha_f32 = at::empty({M}, x_in.options());
  auto dy_bf16 = at::empty({M, 256}, x_in.options().dtype(at::kBFloat16));
  auto dy_fp8 = at::empty({k_tiles, 256, 64}, x_in.options().dtype(at::kByte));
  auto dy_sf = at::empty({k_tiles * 2, 256}, x_in.options().dtype(at::kByte));
  auto proj_saved_bf16 = at::empty({M, 256}, x_in.options().dtype(at::kBFloat16));
  if (M == 0) return {dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, proj_saved_bf16};

  at::Tensor a_f16 = ensure_aligned16_cuda(a_f16_in);
  at::Tensor b_f16 = ensure_aligned16_cuda(b_f16_in);
  at::Tensor x = ensure_aligned16_cuda(x_in);
  at::Tensor gamma = ensure_aligned16_cuda(gamma_in);
  at::Tensor dy_f32 = ensure_aligned16_cuda(dy_f32_in);

  auto tmap_a = make_tmap_2d(a_f16.data_ptr(), M, K, 32, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_64B);
  auto tmap_b = make_tmap_2d(b_f16.data_ptr(), K, 256, 32, 64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_128B);
  // P0-1: 49152 B epilogue + 16 B mbar (2 stages) = 49168 B (2 CTAs/SM: 2*49168=98336 <= 101376 B)
  constexpr int smem_bytes = 49152 + 16;
  CUfunction fn = get_kernel(dev.index(), "sm120_sfp16_f16_nn_gemm_32x256_bk32_s2_rms_res_b1_mxfp8", smem_bytes);
  const void* p_sc = a_scale_in.data_ptr();
  const void* p_x = x.data_ptr();
  const void* p_g = gamma.data_ptr();
  const void* p_r = rstd_in.data_ptr();
  const void* p_dy = dy_f32.data_ptr();
  void* p_dx = dx_f32.data_ptr();
  void* p_al = alpha_f32.data_ptr();
  void* p_dyb = dy_bf16.data_ptr();
  void* p_dyf = dy_fp8.data_ptr();
  void* p_dys = dy_sf.data_ptr();
  void* p_proj = proj_saved_bf16.data_ptr();
  int m_i = static_cast<int>(M), k_i = static_cast<int>(K);
  void* args[] = {&tmap_a, &tmap_b, &p_sc, &p_x, &p_g, &p_r, &p_dy, &p_dx, &p_al, &p_dyb, &p_dyf, &p_dys, &p_proj, &m_i, &k_i};
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>(k_tiles * 2), 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
  return {dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, proj_saved_bf16};
}

std::tuple<at::Tensor, at::Tensor>
sfp16_f16_nn_gemm_rms_res_bwd(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in,
    const at::Tensor& x_in, const at::Tensor& gamma_in, const at::Tensor& rstd_in,
    const c10::optional<at::Tensor>& dy_skip_opt) {
  TORCH_CHECK(a_f16_in.is_cuda() && a_f16_in.dtype() == at::kHalf && a_f16_in.is_contiguous() && a_f16_in.dim() == 2);
  TORCH_CHECK(a_scale_in.is_cuda() && a_scale_in.dtype() == at::kByte && a_scale_in.is_contiguous() && a_scale_in.dim() == 2);
  TORCH_CHECK(b_f16_in.is_cuda() && b_f16_in.dtype() == at::kHalf && b_f16_in.is_contiguous() && b_f16_in.dim() == 2);
  TORCH_CHECK(x_in.is_cuda() && x_in.dtype() == at::kFloat && x_in.is_contiguous() && x_in.dim() == 2);
  TORCH_CHECK(gamma_in.is_cuda() && gamma_in.dtype() == at::kFloat && gamma_in.is_contiguous() && gamma_in.dim() == 1);
  TORCH_CHECK(rstd_in.is_cuda() && rstd_in.dtype() == at::kFloat && rstd_in.is_contiguous() && rstd_in.dim() == 1);
  const auto dev = a_f16_in.device();
  TORCH_CHECK(a_scale_in.device() == dev && b_f16_in.device() == dev && x_in.device() == dev &&
              gamma_in.device() == dev && rstd_in.device() == dev,
              "sfp16_f16_nn_gemm_rms_res_bwd: all inputs must reside on the same CUDA device");
  const int64_t M = a_f16_in.size(0), K = a_f16_in.size(1), N = b_f16_in.size(1);
  TORCH_CHECK(K > 0 && N == 256 && b_f16_in.size(0) == K && (K % 32 == 0) &&
              M <= INT32_MAX && K <= INT32_MAX &&
              a_scale_in.size(0) == M && a_scale_in.size(1) == K / 32 &&
              x_in.size(0) == M && x_in.size(1) == 256 && gamma_in.size(0) == 256 && rstd_in.size(0) == M);
  int has_dy = 0;
  const void* p_dy = nullptr;
  at::Tensor dy_c;
  if (dy_skip_opt.has_value() && dy_skip_opt->defined()) {
    TORCH_CHECK(dy_skip_opt->is_cuda() && dy_skip_opt->device() == dev &&
                dy_skip_opt->dtype() == at::kFloat && dy_skip_opt->dim() == 2 &&
                dy_skip_opt->size(0) == M && dy_skip_opt->size(1) == 256,
                "sfp16_f16_nn_gemm_rms_res_bwd: invalid dy_skip");
    has_dy = 1;
  }

  c10::cuda::CUDAGuard guard(dev);
  auto dx_out = at::empty({M, 256}, x_in.options());
  auto dgamma_out = at::zeros({256}, x_in.options());
  if (M == 0) return {dx_out, dgamma_out};

  at::Tensor a_f16 = ensure_aligned16_cuda(a_f16_in);
  at::Tensor b_f16 = ensure_aligned16_cuda(b_f16_in);
  at::Tensor x = ensure_aligned16_cuda(x_in);
  at::Tensor gamma = ensure_aligned16_cuda(gamma_in);
  if (has_dy) {
    dy_c = ensure_aligned16_cuda(dy_skip_opt->contiguous());
    p_dy = dy_c.data_ptr();
  }

  auto tmap_a = make_tmap_2d(a_f16.data_ptr(), M, K, 32, 32, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_64B);
  auto tmap_b = make_tmap_2d(b_f16.data_ptr(), K, 256, 32, 64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_128B);
  constexpr int smem_bytes = 36880;
  CUfunction fn = get_kernel(dev.index(), "sm120_sfp16_f16_nn_gemm_32x256_bk32_s2_rms_res_bwd", std::max(smem_bytes, 49152));
  const void* p_sc = a_scale_in.data_ptr();
  const void* p_x = x.data_ptr();
  const void* p_g = gamma.data_ptr();
  const void* p_r = rstd_in.data_ptr();
  void* p_dx = dx_out.data_ptr();
  void* p_dg = dgamma_out.data_ptr();
  int m_i = static_cast<int>(M), k_i = static_cast<int>(K);
  void* args[] = {&tmap_a, &tmap_b, &p_sc, &p_x, &p_g, &p_r, &p_dy, &p_dx, &p_dg, &m_i, &k_i, &has_dy};
  const int64_t gx64 = (M + 31) / 32;
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX), "sfp16_f16_nn_gemm_rms_res_bwd: grid overflow");
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, static_cast<unsigned int>(gx64), 1, 1, 256, 1, 1, smem_bytes, stream, args, nullptr));
  return {dx_out, dgamma_out};
}

at::Tensor sfp16_f16_nn_gemm_add(
    const at::Tensor& a_f16_in, const at::Tensor& a_scale_in, const at::Tensor& b_f16_in,
    const at::Tensor& res_in, bool inplace_res, int64_t variant) {
  TORCH_CHECK(!inplace_res,
              "sfp16_f16_nn_gemm_add is functional (out-of-place only); pass inplace_res=False");
  TORCH_CHECK(a_f16_in.is_cuda() && a_scale_in.is_cuda() && b_f16_in.is_cuda() && res_in.is_cuda());
  TORCH_CHECK(a_f16_in.device() == a_scale_in.device() && a_f16_in.device() == b_f16_in.device()
              && a_f16_in.device() == res_in.device(),
              "sfp16_f16_nn_gemm_add: all operands must be on the same CUDA device");
  TORCH_CHECK(a_f16_in.dim() == 2 && a_scale_in.dim() == 2 && b_f16_in.dim() == 2 && res_in.dim() == 2);
  TORCH_CHECK(a_f16_in.is_contiguous() && a_scale_in.is_contiguous() && b_f16_in.is_contiguous() && res_in.is_contiguous());
  TORCH_CHECK(a_f16_in.scalar_type() == at::kHalf && a_scale_in.scalar_type() == at::kByte
              && b_f16_in.scalar_type() == at::kHalf && res_in.scalar_type() == at::kFloat);
  const int64_t M = a_f16_in.size(0), K = a_f16_in.size(1), N = b_f16_in.size(1);
  TORCH_CHECK(b_f16_in.size(0) == K && a_scale_in.size(0) == M && a_scale_in.size(1) == K / 32
              && res_in.size(0) == M && res_in.size(1) == N && (K % 32 == 0) && (N % 64 == 0));
  TORCH_CHECK(M <= static_cast<int64_t>(INT32_MAX) && N <= static_cast<int64_t>(INT32_MAX)
              && K <= static_cast<int64_t>(INT32_MAX), "sfp16_f16_nn_gemm_add: dimensions exceed INT32_MAX");
  TORCH_CHECK(variant >= -1 && variant <= 7, "sfp16_f16_nn_gemm_add: invalid variant=", variant);
  if (M == 0 || N == 0 || K == 0) return res_in.clone();
  if ((K % 64 != 0) || ((reinterpret_cast<uintptr_t>(res_in.data_ptr()) & 15u) != 0)) {
    auto out = sfp16_f16_nn_gemm(a_f16_in, a_scale_in, b_f16_in, variant);
    return out.add_(res_in);
  }
  at::Tensor a_f16 = ((reinterpret_cast<uintptr_t>(a_f16_in.data_ptr()) & 15u) == 0) ? a_f16_in : a_f16_in.clone();
  at::Tensor b_f16 = ((reinterpret_cast<uintptr_t>(b_f16_in.data_ptr()) & 15u) == 0) ? b_f16_in : b_f16_in.clone();
  at::Tensor a_scale = ((reinterpret_cast<uintptr_t>(a_scale_in.data_ptr()) & 1u) == 0) ? a_scale_in : a_scale_in.clone();

  c10::cuda::CUDAGuard guard(a_f16.device());
  auto c_out = at::empty({M, N}, a_f16.options().dtype(at::kFloat));

  // variant & INT32_MAX dimensions validated before empty-tensor early return above.
  int v = static_cast<int>(variant);
  if (v < 0) {
    if (N % 128 != 0) v = 3;
    else if (M <= 448 && N >= 512) v = 4;
    else if (M <= 1024 && N >= 512) v = 3;
    else v = 2;
  }
  const char* kname = nullptr;
  int BM = 64, BN = 128, BK = 64, STAGES = 2, THREADS = 128;
  switch (v) {
    case 2: kname = "sm120_sfp16_f16_nn_gemm_64x128_bk64_s2_add"; BM = 64; BN = 128; BK = 64; STAGES = 2; THREADS = 128; break;
    case 3: kname = "sm120_sfp16_f16_nn_gemm_64x64_bk64_s3_add";  BM = 64; BN = 64;  BK = 64; STAGES = 3; THREADS = 128; break;
    case 4: kname = "sm120_sfp16_f16_nn_gemm_32x128_bk64_s3_add"; BM = 32; BN = 128; BK = 64; STAGES = 3; THREADS = 128; break;
    default: {
      auto out = sfp16_f16_nn_gemm(a_f16_in, a_scale_in, b_f16_in, variant);
      return out.add_(res_in);
    }
  }
  TORCH_CHECK((K % BK == 0) && (N % BN == 0));
  const int stage_bytes = (BM * BK + (BN / 64) * BK * 64) * 2;
  const int epilogue_bytes = BM * (BN + 4) * 4;
  const int mbar_offset = (std::max(STAGES * stage_bytes, epilogue_bytes) + 15) & ~15;
  const int smem_bytes = mbar_offset + STAGES * 8;
  auto tmap_a = make_tmap_2d(a_f16.data_ptr(), M, K, BM, BK, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_128B);
  auto tmap_b = make_tmap_2d(b_f16.data_ptr(), K, N, BK, 64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, CU_TENSOR_MAP_SWIZZLE_128B);

  CUfunction fn = get_kernel(a_f16.device().index(), kname, std::max(smem_bytes, 49152));
  int m_i = static_cast<int>(M), n_i = static_cast<int>(N), k_i = static_cast<int>(K);
  const void* sc_p = a_scale.data_ptr();
  const void* res_p = res_in.data_ptr();
  void* c_p = c_out.data_ptr();
  void* args[] = {&tmap_a, &tmap_b, &sc_p, &res_p, &c_p, &m_i, &n_i, &k_i};
  const int64_t gx64 = ((M + BM - 1) / BM) * (N / BN);
  TORCH_CHECK(gx64 <= static_cast<int64_t>(INT32_MAX), "sfp16_f16_nn_gemm_add: grid overflow");
  unsigned int gx = static_cast<unsigned int>(gx64);
  CUstream stream = reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream());
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, THREADS, 1, 1, smem_bytes, stream, args, nullptr));
  return c_out;
}

}  // namespace

TORCH_LIBRARY(c_sm120_gemm_swiglu, m) {
  m.def("tf32_w1_swiglu_fwd(Tensor x, Tensor w1, Tensor b1, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("bf16_w1_gate_b2(Tensor u_xhat_bf16, Tensor w1_bf16_t, Tensor p_f32, Tensor dh_f32, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_w1_gate_b2(Tensor u_xhat, Tensor w1, Tensor p_f32, Tensor dh_f32, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_w2_bias_res(Tensor h, Tensor w2, Tensor? bias, Tensor? skip, int variant=-1) -> Tensor");
  m.def("tf32_w2b_gate_b1(Tensor dy, Tensor w2, Tensor p_f32, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_w2b_gate_bwd_accum(Tensor dy, Tensor w2, Tensor p_f32, Tensor? prior_dp, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_w1_swiglu_fwd_q(Tensor x, Tensor w1, Tensor b1, int p_mode, int variant=-1) -> (Tensor, Tensor?, Tensor, Tensor)");
  m.def("tf32_w2b_gate_b1_q(Tensor dy, Tensor w2, Tensor p_f16, Tensor? p_scale, int p_mode, int dh_mode, int variant=-1) -> (Tensor, Tensor?, Tensor, Tensor)");
  m.def("bf16_w1_gate_b2_q(Tensor u_xhat_bf16, Tensor w1_bf16_t, Tensor p_f16, Tensor? p_scale, Tensor dh, Tensor? dh_scale, int p_mode, int dh_mode, int dp_mode, int variant=-1) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("tf32_w1_gate_b2_q(Tensor u_xhat, Tensor w1, Tensor p_f16, Tensor? p_scale, Tensor dh, Tensor? dh_scale, int p_mode, int dh_mode, int dp_mode, int variant=-1) -> (Tensor, Tensor, Tensor, Tensor?)");
  m.def("tf32_w2b_gate_bwd_accum_q(Tensor dy, Tensor w2, Tensor p_f16, Tensor? p_scale, Tensor? prior_dp, Tensor? prior_scale, int p_mode, int prior_mode, int variant=-1) -> (Tensor, Tensor, Tensor)");
  m.def("dequant_sfp16_colsum_bf16(Tensor x_f16, Tensor x_scale) -> (Tensor, Tensor, Tensor)");
  m.def("tf32_w2b_gate_b1_q_dp16(Tensor dy, Tensor w2, Tensor p_f16, Tensor p_scale, int variant=-1) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("tf32_w2b_gate_bwd_accum_q_dp16(Tensor dy, Tensor w2, Tensor p_f16, Tensor p_scale, Tensor? prior_dp, Tensor? prior_scale, int variant=-1) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_f32_nn_gemm(Tensor a_f16, Tensor a_scale, Tensor b_f32, int variant=-1) -> Tensor");
  m.def("sfp16_f16_nn_gemm(Tensor a_f16, Tensor a_scale, Tensor b_f16, int variant=-1) -> Tensor");
  m.def("sfp16_f16_nn_gemm_rms_res_b1_mxfp8(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor x, Tensor gamma, Tensor rstd, Tensor dy_f32) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("sfp16_f16_nn_gemm_rms_res_bwd(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor x, Tensor gamma, Tensor rstd, Tensor? dy_skip) -> (Tensor, Tensor)");
  m.def("sfp16_f16_nn_gemm_add(Tensor a_f16, Tensor a_scale, Tensor b_f16, Tensor res, bool inplace_res=False, int variant=-1) -> Tensor");
}

TORCH_LIBRARY_IMPL(c_sm120_gemm_swiglu, CUDA, m) {
  m.impl("tf32_w1_swiglu_fwd", tf32_w1_swiglu_fwd);
  m.impl("bf16_w1_gate_b2", bf16_w1_gate_b2);
  m.impl("tf32_w1_gate_b2", tf32_w1_gate_b2);
  m.impl("tf32_w2_bias_res", tf32_w2_bias_res);
  m.impl("tf32_w2b_gate_b1", tf32_w2b_gate_b1);
  m.impl("tf32_w2b_gate_bwd_accum", tf32_w2b_gate_bwd_accum);
  m.impl("tf32_w1_swiglu_fwd_q", tf32_w1_swiglu_fwd_q);
  m.impl("tf32_w2b_gate_b1_q", tf32_w2b_gate_b1_q);
  m.impl("bf16_w1_gate_b2_q", bf16_w1_gate_b2_q);
  m.impl("tf32_w1_gate_b2_q", tf32_w1_gate_b2_q);
  m.impl("tf32_w2b_gate_bwd_accum_q", tf32_w2b_gate_bwd_accum_q);
  m.impl("dequant_sfp16_colsum_bf16", dequant_sfp16_colsum_bf16);
  m.impl("tf32_w2b_gate_b1_q_dp16", tf32_w2b_gate_b1_q_dp16);
  m.impl("tf32_w2b_gate_bwd_accum_q_dp16", tf32_w2b_gate_bwd_accum_q_dp16);
  m.impl("sfp16_f32_nn_gemm", sfp16_f32_nn_gemm);
  m.impl("sfp16_f16_nn_gemm", sfp16_f16_nn_gemm);
  m.impl("sfp16_f16_nn_gemm_rms_res_b1_mxfp8", sfp16_f16_nn_gemm_rms_res_b1_mxfp8);
  m.impl("sfp16_f16_nn_gemm_rms_res_bwd", sfp16_f16_nn_gemm_rms_res_bwd);
  m.impl("sfp16_f16_nn_gemm_add", sfp16_f16_nn_gemm_add);
}
