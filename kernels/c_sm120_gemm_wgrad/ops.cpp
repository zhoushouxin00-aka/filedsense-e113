// C++17 ATen + CUDA Driver wrapper for SM120 TMA + PTX Persistent Stream-K BF16->FP32 Wgrad GEMM.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "kernels_sm120_cubin.h"

namespace {

constexpr int kMaxDevices = 16;
constexpr int kNumConfigs = 9;

struct ConfigMeta {
  const char* name;
  const char* single_sym;
  const char* dual_sym;
  int bm;
  int bn;
  int bk;
  int threads;
  int stages;
  uint32_t smem_bytes;
};

constexpr ConfigMeta kConfigs[kNumConfigs] = {
    {"64x64_k32_s3",   "wgrad_sk_single_64x64_k32_s3",   "wgrad_sk_dual_64x64_k32_s3",    64,  64, 32, 128, 3, 3 * (64 + 64) * 32 * 2 + 128},
    {"64x128_k32_s3",  "wgrad_sk_single_64x128_k32_s3",  "wgrad_sk_dual_64x128_k32_s3",   64, 128, 32, 128, 3, 3 * (64 + 128) * 32 * 2 + 128},
    {"128x64_k32_s3",  "wgrad_sk_single_128x64_k32_s3",  "wgrad_sk_dual_128x64_k32_s3",  128,  64, 32, 128, 3, 3 * (128 + 64) * 32 * 2 + 128},
    {"64x128_k64_s3",  "wgrad_sk_single_64x128_k64_s3",  "wgrad_sk_dual_64x128_k64_s3",   64, 128, 64, 128, 3, 3 * (64 + 128) * 64 * 2 + 128},
    {"128x64_k64_s3",  "wgrad_sk_single_128x64_k64_s3",  "wgrad_sk_dual_128x64_k64_s3",  128,  64, 64, 128, 3, 3 * (128 + 64) * 64 * 2 + 128},
    {"128x128_k64_s3", "wgrad_sk_single_128x128_k64_s3", "wgrad_sk_dual_128x128_k64_s3", 128, 128, 64, 256, 3, 3 * (128 + 128) * 64 * 2 + 128},
    {"128x128_k32_s5", "wgrad_sk_single_128x128_k32_s5", "wgrad_sk_dual_128x128_k32_s5", 128, 128, 32, 256, 5, 5 * (128 + 128) * 32 * 2 + 128},
    {"128x256_k32_s4", "wgrad_sk_single_128x256_k32_s4", "wgrad_sk_dual_128x256_k32_s4", 128, 256, 32, 256, 4, 4 * (128 + 256) * 32 * 2 + 128},
    {"256x128_k32_s4", "wgrad_sk_single_256x128_k32_s4", "wgrad_sk_dual_256x128_k32_s4", 256, 128, 32, 256, 4, 4 * (256 + 128) * 32 * 2 + 128},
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

struct DeviceState {
  bool loaded = false;
  int sm_count = 110;
  CUmodule mod = nullptr;
  CUfunction fn_single[kNumConfigs] = {};
  CUfunction fn_dual[kNumConfigs] = {};
  int occ_single[kNumConfigs] = {};
  int occ_dual[kNumConfigs] = {};
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  int* sem_arrived = nullptr;
  int* sem_done = nullptr;
  size_t sem_count = 0;
};

std::mutex g_mutex;
std::array<DeviceState, kMaxDevices> g_state;

DeviceState& get_state(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "Invalid CUDA device: ", dev);
  if (g_state[dev].loaded) return g_state[dev];
  TORCH_CHECK(at::cuda::currentStreamCaptureStatus() == at::cuda::CaptureStatus::None,
              "c_sm120_gemm_wgrad: cannot cold-initialize device state during CUDA Graph capture (run eager warmup first)");
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_state[dev].loaded) return g_state[dev];

  (void)at::cuda::getCurrentCUDAStream(dev);

  DeviceState st;
  CUdevice cu_dev = 0;
  CU_CHECK(cuCtxGetDevice(&cu_dev));
  CU_CHECK(cuDeviceGetAttribute(&st.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_dev));

  CU_CHECK(cuModuleLoadData(&st.mod, kKernelsSm120Cubin));
  for (int i = 0; i < kNumConfigs; ++i) {
    CU_CHECK(cuModuleGetFunction(&st.fn_single[i], st.mod, kConfigs[i].single_sym));
    CU_CHECK(cuModuleGetFunction(&st.fn_dual[i], st.mod, kConfigs[i].dual_sym));
    if (kConfigs[i].smem_bytes > 48 * 1024) {
      CU_CHECK(cuFuncSetAttribute(
          st.fn_single[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          static_cast<int>(kConfigs[i].smem_bytes)));
      CU_CHECK(cuFuncSetAttribute(
          st.fn_dual[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          static_cast<int>(kConfigs[i].smem_bytes)));
    }
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &st.occ_single[i], st.fn_single[i], kConfigs[i].threads, kConfigs[i].smem_bytes));
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &st.occ_dual[i], st.fn_dual[i], kConfigs[i].threads, kConfigs[i].smem_bytes));
  }

  // Preallocate 48 MB workspace + 65536 zeroed semaphores
  st.workspace_bytes = 48ULL * 1024ULL * 1024ULL;
  TORCH_CHECK(cudaMalloc(&st.workspace, st.workspace_bytes) == cudaSuccess, "cudaMalloc ws failed");
  st.sem_count = 65536;
  TORCH_CHECK(cudaMalloc(&st.sem_arrived, st.sem_count * sizeof(int)) == cudaSuccess, "cudaMalloc sem_a failed");
  TORCH_CHECK(cudaMalloc(&st.sem_done, st.sem_count * sizeof(int)) == cudaSuccess, "cudaMalloc sem_d failed");
  TORCH_CHECK(cudaMemset(st.sem_arrived, 0, st.sem_count * sizeof(int)) == cudaSuccess, "memset sem_a failed");
  TORCH_CHECK(cudaMemset(st.sem_done, 0, st.sem_count * sizeof(int)) == cudaSuccess, "memset sem_d failed");
  // P0-10a: synchronize legacy stream once on init so nonblocking streams (e.g. green_ctx) never race semaphore zeroing!
  TORCH_CHECK(cudaStreamSynchronize(0) == cudaSuccess, "sync sem init failed");

  st.loaded = true;
  g_state[dev] = st;
  return g_state[dev];
}

void ensure_workspace(DeviceState& st, size_t need_ws_bytes, size_t need_sems, CUstream stream) {
  if (need_ws_bytes <= st.workspace_bytes && need_sems <= st.sem_count) return;
  TORCH_CHECK(at::cuda::currentStreamCaptureStatus() == at::cuda::CaptureStatus::None,
              "c_sm120_gemm_wgrad: cannot grow persistent workspace during CUDA Graph capture");
  std::lock_guard<std::mutex> lock(g_mutex);
  if (need_ws_bytes <= st.workspace_bytes && need_sems <= st.sem_count) return;
  // Rare one-time growth: drain in-flight kernels on all streams before replacing buffers,
  // and zero semaphores on the target non-blocking stream via cudaMemsetAsync!
  if (st.workspace || st.sem_arrived || st.sem_done) {
    TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize before grow ws failed");
  }
  if (need_ws_bytes > st.workspace_bytes) {
    size_t new_bytes = std::max(need_ws_bytes, st.workspace_bytes * 2);
    void* new_ptr = nullptr;
    TORCH_CHECK(cudaMalloc(&new_ptr, new_bytes) == cudaSuccess, "cudaMalloc grow ws failed");
    if (st.workspace) cudaFree(st.workspace);
    st.workspace = new_ptr;
    st.workspace_bytes = new_bytes;
  }
  if (need_sems > st.sem_count) {
    size_t new_cnt = std::max(need_sems, st.sem_count * 2);
    int* n1 = nullptr;
    int* n2 = nullptr;
    TORCH_CHECK(cudaMalloc(&n1, new_cnt * sizeof(int)) == cudaSuccess, "grow sem_a");
    TORCH_CHECK(cudaMalloc(&n2, new_cnt * sizeof(int)) == cudaSuccess, "grow sem_d");
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    TORCH_CHECK(cudaMemsetAsync(n1, 0, new_cnt * sizeof(int), cs) == cudaSuccess, "memset sem_a");
    TORCH_CHECK(cudaMemsetAsync(n2, 0, new_cnt * sizeof(int), cs) == cudaSuccess, "memset sem_d");
    TORCH_CHECK(cudaStreamSynchronize(cs) == cudaSuccess, "sync grow sem failed");
    if (st.sem_arrived) cudaFree(st.sem_arrived);
    if (st.sem_done) cudaFree(st.sem_done);
    st.sem_arrived = n1;
    st.sem_done = n2;
    st.sem_count = new_cnt;
  }
}

CUtensorMap make_tma_2d_bf16(const void* base_ptr, int rows_k, int cols_mn, int bk) {
  CUtensorMap map{};
  cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(cols_mn), static_cast<cuuint64_t>(rows_k)};
  cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols_mn) * 2ULL};
  cuuint32_t box_dim[2] = {64u, static_cast<cuuint32_t>(bk)};
  cuuint32_t elem_strides[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base_ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

CUtensorMap make_tma_2d_f32(void* base_ptr, int rows_m, int cols_n) {
  CUtensorMap map{};
  cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(cols_n), static_cast<cuuint64_t>(rows_m)};
  cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols_n) * 4ULL};
  cuuint32_t box_dim[2] = {32u, 64u};
  cuuint32_t elem_strides[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      2,
      base_ptr,
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

std::vector<int64_t> query_occupancy() {
  int dev = 0;
  cudaGetDevice(&dev);
  DeviceState& st = get_state(dev);
  std::vector<int64_t> out;
  out.push_back(st.sm_count);
  for (int i = 0; i < kNumConfigs; ++i) {
    out.push_back(st.occ_single[i]);
    out.push_back(st.occ_dual[i]);
  }
  return out;
}

at::Tensor wgrad_single_sk_launch(
    const at::Tensor& a,
    const at::Tensor& b,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one,
    int64_t config_id,
    int64_t grid_ctas_req,
    int64_t use_atomic,
    int64_t coop_reduce_req) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "CUDA required");
  TORCH_CHECK(a.dtype() == at::kBFloat16 && b.dtype() == at::kBFloat16, "bf16 required");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.is_contiguous() && b.is_contiguous(), "2D contig");
  TORCH_CHECK(a.size(0) == b.size(0), "K mismatch");
  TORCH_CHECK(config_id >= 0 && config_id < kNumConfigs, "Invalid config_id");

  const int64_t K = a.size(0);
  const int64_t M = a.size(1);
  const int64_t N = b.size(1);
  const auto& cfg = kConfigs[config_id];
  TORCH_CHECK(M % cfg.bm == 0 && N % cfg.bn == 0, "M/N alignment error");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) == 0, "16B align required");

  c10::cuda::CUDAGuard guard(a.device());
  at::Tensor C;
  if (out_opt.has_value()) {
    C = out_opt.value();
    TORCH_CHECK(C.is_cuda() && C.dtype() == at::kFloat && C.is_contiguous() &&
                C.size(0) == M && C.size(1) == N, "Invalid out tensor");
  } else {
    TORCH_CHECK(!beta_one, "beta_one=1 requires out");
    C = at::empty({M, N}, a.options().dtype(at::kFloat));
  }

  if (K == 0 || M == 0 || N == 0) {
    if (!beta_one) C.zero_();
    return C;
  }

  const int dev = a.get_device();
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const int64_t tiles_m = M / cfg.bm;
  const int64_t tiles_n = N / cfg.bn;
  const int64_t num_tiles = tiles_m * tiles_n;
  const int64_t k_tiles = (K + cfg.bk - 1) / cfg.bk;
  const int64_t total_work = num_tiles * k_tiles;

  const int max_resident = st.sm_count * std::max(1, st.occ_single[config_id]);
  int64_t grid_ctas = (grid_ctas_req > 0) ? grid_ctas_req : max_resident;
  if (grid_ctas > total_work) grid_ctas = total_work;
  if (grid_ctas < 1) grid_ctas = 1;

  // Cooperative reduction requires all CTAs to be co-resident!
  int coop_i = (coop_reduce_req == 2 && use_atomic != 0) ? 2 : ((coop_reduce_req != 0 && grid_ctas <= max_resident) ? 1 : 0);
  int atom_i = (use_atomic != 0) ? 1 : 0;

  // If grid_ctas == num_tiles, every tile is a FULL tile -> zero splits, zero memset/ws!
  const bool has_splits = (grid_ctas != num_tiles) && ((total_work % grid_ctas != 0) || (num_tiles % grid_ctas != 0) || (grid_ctas > num_tiles));
  const bool is_capturing = (at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None);
  at::Tensor cg_ws_buf, cg_sema_buf, cg_semd_buf;
  float* ws_ptr = nullptr;
  int* sem_a = nullptr;
  int* sem_d = nullptr;
  if (has_splits) {
    if (atom_i) {
      if (!beta_one) {
        TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                    reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                    "cudaMemsetAsync C failed");
      }
    } else {
      size_t need_ws = static_cast<size_t>(grid_ctas) * 2ULL * cfg.bm * cfg.bn * sizeof(float);
      if (is_capturing) {
        auto dev_opts = at::TensorOptions().device(a.device());
        cg_ws_buf = at::empty({static_cast<int64_t>(need_ws / sizeof(float))}, dev_opts.dtype(at::kFloat));
        cg_sema_buf = at::zeros({std::max<int64_t>(num_tiles, 1)}, dev_opts.dtype(at::kInt));
        cg_semd_buf = at::zeros({std::max<int64_t>(num_tiles, 1)}, dev_opts.dtype(at::kInt));
        ws_ptr = cg_ws_buf.data_ptr<float>();
        sem_a = cg_sema_buf.data_ptr<int>();
        sem_d = cg_semd_buf.data_ptr<int>();
      } else {
        ensure_workspace(st, need_ws, static_cast<size_t>(num_tiles), stream);
        ws_ptr = static_cast<float*>(st.workspace);
        sem_a = st.sem_arrived;
        sem_d = st.sem_done;
      }
    }
  } else if (!is_capturing) {
    ws_ptr = static_cast<float*>(st.workspace);
    sem_a = st.sem_arrived;
    sem_d = st.sem_done;
  }

  CUtensorMap tma_a = make_tma_2d_bf16(a.data_ptr(), static_cast<int>(K), static_cast<int>(M), cfg.bk);
  CUtensorMap tma_b = make_tma_2d_bf16(b.data_ptr(), static_cast<int>(K), static_cast<int>(N), cfg.bk);
  CUtensorMap tma_c = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));

  float* c_ptr = C.data_ptr<float>();
  int m_i = static_cast<int>(M);
  int n_i = static_cast<int>(N);
  int k_i = static_cast<int>(K);
  int beta_i = static_cast<int>(beta_one != 0);

  void* args[] = {
      &tma_a, &tma_b, &tma_c, &c_ptr, &ws_ptr, &sem_a, &sem_d,
      &m_i, &n_i, &k_i, &beta_i, &atom_i, &coop_i
  };

  CU_CHECK(cuLaunchKernel(
      st.fn_single[config_id],
      static_cast<unsigned int>(grid_ctas), 1, 1,
      static_cast<unsigned int>(cfg.threads), 1, 1,
      cfg.smem_bytes, stream, args, nullptr));
  return C;
}

at::Tensor wgrad_dual_sk_launch(
    const at::Tensor& a1,
    const at::Tensor& b1,
    const at::Tensor& a2,
    const at::Tensor& b2,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one,
    int64_t config_id,
    int64_t grid_ctas_req,
    int64_t use_atomic,
    int64_t coop_reduce_req) {
  TORCH_CHECK(a1.is_cuda() && b1.is_cuda() && a2.is_cuda() && b2.is_cuda(), "CUDA required");
  TORCH_CHECK(a1.dtype() == at::kBFloat16 && b1.dtype() == at::kBFloat16 &&
              a2.dtype() == at::kBFloat16 && b2.dtype() == at::kBFloat16, "bf16 required");
  TORCH_CHECK(a1.is_contiguous() && b1.is_contiguous() && a2.is_contiguous() && b2.is_contiguous(), "contig");
  TORCH_CHECK(a1.size(0) == b1.size(0) && a2.size(0) == b2.size(0), "K mismatch");
  TORCH_CHECK(a1.size(1) == a2.size(1) && b1.size(1) == b2.size(1), "M/N mismatch");
  TORCH_CHECK(config_id >= 0 && config_id < kNumConfigs, "Invalid config_id");

  const int64_t K1 = a1.size(0);
  const int64_t K2 = a2.size(0);
  const int64_t M = a1.size(1);
  const int64_t N = b1.size(1);
  const auto& cfg = kConfigs[config_id];
  TORCH_CHECK(M % cfg.bm == 0 && N % cfg.bn == 0, "M/N align");

  c10::cuda::CUDAGuard guard(a1.device());
  at::Tensor C;
  if (out_opt.has_value()) {
    C = out_opt.value();
    TORCH_CHECK(C.is_cuda() && C.dtype() == at::kFloat && C.is_contiguous() &&
                C.size(0) == M && C.size(1) == N, "Invalid out");
  } else {
    TORCH_CHECK(!beta_one, "beta_one=1 requires out");
    C = at::empty({M, N}, a1.options().dtype(at::kFloat));
  }

  if ((K1 == 0 && K2 == 0) || M == 0 || N == 0) {
    if (!beta_one) C.zero_();
    return C;
  }
  if (K1 == 0) {
    return wgrad_single_sk_launch(a2, b2, C, beta_one, config_id, grid_ctas_req, use_atomic, coop_reduce_req);
  }
  if (K2 == 0) {
    return wgrad_single_sk_launch(a1, b1, C, beta_one, config_id, grid_ctas_req, use_atomic, coop_reduce_req);
  }

  const int dev = a1.get_device();
  DeviceState& st = get_state(dev);
  CUstream stream = static_cast<CUstream>(at::cuda::getCurrentCUDAStream(dev).stream());

  const int64_t tiles_m = M / cfg.bm;
  const int64_t tiles_n = N / cfg.bn;
  const int64_t num_tiles = tiles_m * tiles_n;
  const int64_t k_tiles = (K1 + cfg.bk - 1) / cfg.bk + (K2 + cfg.bk - 1) / cfg.bk;
  const int64_t total_work = num_tiles * k_tiles;

  const int max_resident = st.sm_count * std::max(1, st.occ_dual[config_id]);
  int64_t grid_ctas = (grid_ctas_req > 0) ? grid_ctas_req : max_resident;
  if (grid_ctas > total_work) grid_ctas = total_work;
  if (grid_ctas < 1) grid_ctas = 1;

  int coop_i = (coop_reduce_req == 2 && use_atomic != 0) ? 2 : ((coop_reduce_req != 0 && grid_ctas <= max_resident) ? 1 : 0);
  int atom_i = (use_atomic != 0) ? 1 : 0;

  const bool has_splits = (grid_ctas != num_tiles);
  const bool is_capturing = (at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None);
  at::Tensor cg_ws_buf, cg_sema_buf, cg_semd_buf;
  float* ws_ptr = nullptr;
  int* sem_a = nullptr;
  int* sem_d = nullptr;
  if (has_splits) {
    if (atom_i) {
      if (!beta_one) {
        TORCH_CHECK(cudaMemsetAsync(C.data_ptr(), 0, static_cast<size_t>(M) * N * sizeof(float),
                                    reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
                    "cudaMemsetAsync C failed");
      }
    } else {
      size_t need_ws = static_cast<size_t>(grid_ctas) * 2ULL * cfg.bm * cfg.bn * sizeof(float);
      if (is_capturing) {
        auto dev_opts = at::TensorOptions().device(a1.device());
        cg_ws_buf = at::empty({static_cast<int64_t>(need_ws / sizeof(float))}, dev_opts.dtype(at::kFloat));
        cg_sema_buf = at::zeros({std::max<int64_t>(num_tiles, 1)}, dev_opts.dtype(at::kInt));
        cg_semd_buf = at::zeros({std::max<int64_t>(num_tiles, 1)}, dev_opts.dtype(at::kInt));
        ws_ptr = cg_ws_buf.data_ptr<float>();
        sem_a = cg_sema_buf.data_ptr<int>();
        sem_d = cg_semd_buf.data_ptr<int>();
      } else {
        ensure_workspace(st, need_ws, static_cast<size_t>(num_tiles), stream);
        ws_ptr = static_cast<float*>(st.workspace);
        sem_a = st.sem_arrived;
        sem_d = st.sem_done;
      }
    }
  } else if (!is_capturing) {
    ws_ptr = static_cast<float*>(st.workspace);
    sem_a = st.sem_arrived;
    sem_d = st.sem_done;
  }

  CUtensorMap tma_a1 = make_tma_2d_bf16(a1.data_ptr(), static_cast<int>(K1), static_cast<int>(M), cfg.bk);
  CUtensorMap tma_b1 = make_tma_2d_bf16(b1.data_ptr(), static_cast<int>(K1), static_cast<int>(N), cfg.bk);
  CUtensorMap tma_a2 = make_tma_2d_bf16(a2.data_ptr(), static_cast<int>(K2), static_cast<int>(M), cfg.bk);
  CUtensorMap tma_b2 = make_tma_2d_bf16(b2.data_ptr(), static_cast<int>(K2), static_cast<int>(N), cfg.bk);
  CUtensorMap tma_c = make_tma_2d_f32(C.data_ptr(), static_cast<int>(M), static_cast<int>(N));

  float* c_ptr = C.data_ptr<float>();
  int m_i = static_cast<int>(M);
  int n_i = static_cast<int>(N);
  int k1_i = static_cast<int>(K1);
  int k2_i = static_cast<int>(K2);
  int beta_i = static_cast<int>(beta_one != 0);

  void* args[] = {
      &tma_a1, &tma_b1, &tma_a2, &tma_b2, &tma_c, &c_ptr, &ws_ptr, &sem_a, &sem_d,
      &m_i, &n_i, &k1_i, &k2_i, &beta_i, &atom_i, &coop_i
  };

  CU_CHECK(cuLaunchKernel(
      st.fn_dual[config_id],
      static_cast<unsigned int>(grid_ctas), 1, 1,
      static_cast<unsigned int>(cfg.threads), 1, 1,
      cfg.smem_bytes, stream, args, nullptr));
  return C;
}


struct DispatchPlan {
  int cfg;
  int64_t grid_ctas;
  int use_atomic;
  int coop_reduce;
};

DispatchPlan select_plan(int64_t M, int64_t N, int64_t K_total, bool is_dual, bool beta_one, int sm) {
  const bool div128 = (M % 128 == 0) && (N % 128 == 0);
  const bool div128x256 = (M % 128 == 0) && (N % 256 == 0);
  const bool div256x128 = (M % 256 == 0) && (N % 128 == 0);
  const int64_t out_elems = M * N;

  if (K_total <= 4096) {
    if (out_elems <= 393216) {
      // Small output + short K (e.g. attn_con 256x1024x602, attn_exp 1024x256x602)
      if (is_dual || beta_one) {
        return {0, static_cast<int64_t>(sm) * 3, 1, 0};
      }
      int64_t tiles = (M / 64) * (N / 64);
      if (tiles < sm && K_total >= 512) {
        return {0, static_cast<int64_t>(sm) * 2, 1, 0};
      }
      return {0, tiles, 0, 0};
    }
    // Large output + short K (e.g. node_ffn_w1 4096x1024x602, node_ffn_w2 1024x2048x602)
    if (is_dual && div128) {
      return {6, static_cast<int64_t>(sm), 0, (out_elems > 2500000) ? 1 : 0};
    }
    if (beta_one) {
      if (M >= N && (M % 128 == 0) && (N % 64 == 0)) {
        return {2, static_cast<int64_t>(sm) * 2, 1, 0};
      }
      return {0, static_cast<int64_t>(sm) * 3, 1, 0};
    }
    // Single beta=0
    if (M >= N && (M % 128 == 0) && (N % 64 == 0)) {
      int64_t tiles = (M / 128) * (N / 64);
      if (tiles < sm / 2 && K_total >= 512) {
        return {2, static_cast<int64_t>(sm) * 2, 1, 0};
      }
      return {2, tiles, 0, 0};
    }
    int64_t tiles = (M / 64) * (N / 64);
    if (tiles < sm / 2 && K_total >= 512) {
      return {0, static_cast<int64_t>(sm) * 2, 1, 0};
    }
    return {0, tiles, 0, 0};
  }

  // Large-K regime (edge_ffn, rev_mlp, attn_qkv, attn_out, geo_init, geo_blk)
  if (!div128) {
    // Enable compiled cfg=4 (128x64_k64_s3) for Base (384, 192) -> +1.30x over cfg=0!
    if ((M % 128 == 0) && (N % 64 == 0)) {
      return {4, static_cast<int64_t>(sm) * 2, 1, 0};
    }
    return {0, static_cast<int64_t>(sm) * 3, 1, 0};
  }
  const int64_t ws_bytes = 2LL * K_total * (M + N);
  if (M <= 256 && N <= 256) {
    if (ws_bytes > 96LL * 1024LL * 1024LL) {
      int64_t nt = (M / 128) * (N / 128);
      int64_t slices = std::max<int64_t>(1, sm / nt);
      return {5, slices * nt, 1, 2};
    }
    return {5, static_cast<int64_t>(sm), 1, 0};
  }
  if (ws_bytes > 96LL * 1024LL * 1024LL) {
    // Huge HBM-bound K (e.g. E >= 48k..93k): K-major lockstep keeps ALL M/N tiles in L2!
    if (div128x256) {
      int64_t nt = (M / 128) * (N / 256);
      if (nt <= 36) {
        int64_t slices = std::max<int64_t>(1, sm / nt);
        return {7, slices * nt, 1, 2};
      }
      // XL shapes (nt > 36, e.g. 2048x768 nt=48): non-split 128x128_k64_s3 avoids atomic/L2 thrash!
      int64_t nt128 = (M / 128) * (N / 128);
      return {5, nt128, 0, 0};
    }
    // Transpose symmetry: enable compiled cfg=8 (256x128_k32_s4) for e.g. Medium (768, 384)!
    if (div256x128) {
      int64_t nt = (M / 256) * (N / 128);
      if (nt <= 36) {
        int64_t slices = std::max<int64_t>(1, sm / nt);
        return {8, slices * nt, 1, 2};
      }
      int64_t nt128 = (M / 128) * (N / 128);
      return {5, nt128, 0, 0};
    }
    int64_t nt = (M / 128) * (N / 128);
    if (nt <= 36) {
      int64_t slices = std::max<int64_t>(1, sm / nt);
      return {5, slices * nt, 1, 2};
    }
    return {5, nt, 0, 0};
  }
  if (div128x256 && (is_dual || out_elems >= 262144)) {
    return {7, static_cast<int64_t>(sm), 1, 0};
  }
  if (div256x128 && (is_dual || out_elems >= 262144)) {
    return {8, static_cast<int64_t>(sm), 1, 0};
  }
  return {5, static_cast<int64_t>(sm), 1, 0};
}

at::Tensor wgrad_single_auto(
    const at::Tensor& a,
    const at::Tensor& b,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one) {
  const int64_t M = a.size(1), N = b.size(1), K = a.size(0);
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  if (M == 0 || N == 0 || K == 0) {
    if (out_opt.has_value() && out_opt->defined()) {
      if (!beta_one) out_opt->zero_();
      return *out_opt;
    }
    return at::zeros({M, N}, a.options().dtype(at::kFloat));
  }
  DeviceState& st = get_state(dev);
  auto plan = select_plan(M, N, K, false, beta_one != 0, st.sm_count);
  return wgrad_single_sk_launch(a, b, out_opt, beta_one, plan.cfg, plan.grid_ctas, plan.use_atomic, plan.coop_reduce);
}

at::Tensor wgrad_dual_auto(
    const at::Tensor& a1,
    const at::Tensor& b1,
    const at::Tensor& a2,
    const at::Tensor& b2,
    c10::optional<at::Tensor> out_opt,
    int64_t beta_one) {
  const int64_t M = a1.size(1);
  const int64_t N = b1.size(1);
  const int64_t K1 = a1.size(0);
  const int64_t K2 = a2.size(0);
  const int dev = a1.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  if (M == 0 || N == 0 || (K1 == 0 && K2 == 0)) {
    if (out_opt.has_value() && out_opt->defined()) {
      if (!beta_one) out_opt->zero_();
      return *out_opt;
    }
    return at::zeros({M, N}, a1.options().dtype(at::kFloat));
  }
  // If combined working set exceeds L2 capacity (~112 MB), execute pair1 then beta=1 TMA-reduce pair2
  // so each pair stays L2-friendly with zero extra allocation and zero aten::add!
  const int64_t total_input_bytes = 2LL * ((K1 + K2) * (M + N));
  if (total_input_bytes > 112LL * 1024LL * 1024LL && M * N <= 262144) {
    at::Tensor C = wgrad_single_auto(a1, b1, out_opt, beta_one);
    return wgrad_single_auto(a2, b2, C, 1);
  }
  DeviceState& st = get_state(dev);
  auto plan = select_plan(M, N, K1 + K2, true, beta_one != 0, st.sm_count);
  return wgrad_dual_sk_launch(a1, b1, a2, b2, out_opt, beta_one, plan.cfg, plan.grid_ctas, plan.use_atomic, plan.coop_reduce);
}

}  // namespace

TORCH_LIBRARY(c_sm120_gemm_wgrad, m) {
  m.def("query_occupancy() -> int[]");
  m.def("wgrad_single_sk(Tensor a, Tensor b, Tensor? out, int beta_one, int config_id, int grid_ctas, int use_atomic, int coop_reduce) -> Tensor");
  m.def("wgrad_dual_sk(Tensor a1, Tensor b1, Tensor a2, Tensor b2, Tensor? out, int beta_one, int config_id, int grid_ctas, int use_atomic, int coop_reduce) -> Tensor");
  m.def("wgrad_single(Tensor a, Tensor b, Tensor? out, int beta_one) -> Tensor");
  m.def("wgrad_dual(Tensor a1, Tensor b1, Tensor a2, Tensor b2, Tensor? out, int beta_one) -> Tensor");
}

TORCH_LIBRARY_IMPL(c_sm120_gemm_wgrad, CUDA, m) {
  m.impl("wgrad_single_sk", wgrad_single_sk_launch);
  m.impl("wgrad_dual_sk", wgrad_dual_sk_launch);
  m.impl("wgrad_single", wgrad_single_auto);
  m.impl("wgrad_dual", wgrad_dual_auto);
}

TORCH_LIBRARY_IMPL(c_sm120_gemm_wgrad, CatchAll, m) {
  m.impl("query_occupancy", query_occupancy);
}
