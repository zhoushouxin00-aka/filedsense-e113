// SM120 SM-Level Scheduling Engine: Multi-Stream Co-Scheduling + CUDA Green Contexts
// Uses CUDA 13.1 Driver API:
//   - cuDevSmResourceSplitByCount / cuDevResourceGenerateDesc / cuGreenCtxCreate / cuGreenCtxStreamCreate
//   - cuStreamCreateWithPriority for high-priority main/dgrad + aux wgrad streams
//   - Pre-allocated CU_EVENT_DISABLE_TIMING event pool (256 slots) for zero-host-sync GPU dependencies
//
// Hardened:
//   - CUDAGuard(dev) + lock-free atomic fast-path on record_and_wait (safe on multi-GPU / multi-thread)
//   - Persistent CUDA Green Context SM Partitioning Cache keyed by requested & actual SM counts;
//     NEVER destroyed mid-process so PyTorch ExternalStream / CUDACachingAllocator record_stream()
//     references can never SIGABRT on reconfiguration or teardown!
//   - Zero handle leak on partial creation failure

#include <ATen/ATen.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace {

#define CU_CHECK(expr)                                                              \
  do {                                                                              \
    CUresult _res = (expr);                                                         \
    if (_res != CUDA_SUCCESS) {                                                     \
      const char* _err_str = nullptr;                                               \
      cuGetErrorString(_res, &_err_str);                                            \
      TORCH_CHECK(false, "CUDA Driver API error in ", #expr, ": ",                  \
                  (_err_str ? _err_str : "unknown"), " (code ", int(_res), ")");    \
    }                                                                               \
  } while (0)

constexpr int kEventPoolSize = 256;
constexpr int kMaxFastDevices = 16;

struct GreenCtxPair {
  int primary_sms = 0;
  int secondary_sms = 0;
  CUgreenCtx gctx_primary = nullptr;
  CUgreenCtx gctx_secondary = nullptr;
  CUstream gctx_primary_stream = nullptr;
  CUstream gctx_secondary_stream = nullptr;
};

struct DeviceSchedState {
  int dev_id = -1;
  CUdevice cu_dev = 0;
  int total_sms = 0;

  // Mode 1: Lightweight Multi-Stream (high-prio main/dgrad + normal/low-prio aux wgrad)
  bool prio_init = false;
  CUstream hi_stream = nullptr;
  CUstream lo_stream = nullptr;

  // Mode 2: Persistent CUDA Green Context SM Partitioning Cache (NEVER destroyed mid-process)
  std::map<int, GreenCtxPair> gctx_by_req;
  std::map<int, GreenCtxPair> gctx_by_actual;

  // Fast event pool (CU_EVENT_DISABLE_TIMING)
  CUevent events[kEventPoolSize]{};
  bool events_init = false;
};

std::mutex g_sched_mutex;
std::map<int, DeviceSchedState> g_sched_states;
std::atomic<DeviceSchedState*> g_fast_states[kMaxFastDevices]{};

DeviceSchedState& get_state_locked(int dev) {
  auto it = g_sched_states.find(dev);
  if (it != g_sched_states.end()) return it->second;

  cudaFree(0);  // ensure primary context exists
  auto res = g_sched_states.emplace(dev, DeviceSchedState{});
  DeviceSchedState& st = res.first->second;
  st.dev_id = dev;
  CU_CHECK(cuDeviceGet(&st.cu_dev, dev));
  CU_CHECK(cuDeviceGetAttribute(&st.total_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, st.cu_dev));
  for (int i = 0; i < kEventPoolSize; ++i) {
    CU_CHECK(cuEventCreate(&st.events[i], CU_EVENT_DISABLE_TIMING));
  }
  st.events_init = true;
  if (dev >= 0 && dev < kMaxFastDevices) {
    g_fast_states[dev].store(&st, std::memory_order_release);
  }
  return st;
}

std::tuple<int64_t, int64_t, int64_t> create_priority_streams(int64_t dev_i) {
  int dev = static_cast<int>(dev_i);
  const c10::cuda::CUDAGuard guard(dev);
  std::lock_guard<std::mutex> lock(g_sched_mutex);
  auto& st = get_state_locked(dev);
  if (!st.prio_init) {
    int least_prio = 0, greatest_prio = 0;
    CU_CHECK(cuCtxGetStreamPriorityRange(&least_prio, &greatest_prio));
    CU_CHECK(cuStreamCreateWithPriority(&st.hi_stream, CU_STREAM_NON_BLOCKING, greatest_prio));
    CU_CHECK(cuStreamCreateWithPriority(&st.lo_stream, CU_STREAM_NON_BLOCKING, least_prio));
    st.prio_init = true;
  }
  return {
      static_cast<int64_t>(st.total_sms),
      reinterpret_cast<int64_t>(st.hi_stream),
      reinterpret_cast<int64_t>(st.lo_stream),
  };
}

std::tuple<int64_t, int64_t, int64_t, int64_t> init_green_ctx(int64_t dev_i, int64_t primary_sms_req) {
  int dev = static_cast<int>(dev_i);
  const c10::cuda::CUDAGuard guard(dev);
  std::lock_guard<std::mutex> lock(g_sched_mutex);
  auto& st = get_state_locked(dev);

  int req = static_cast<int>(primary_sms_req);
  TORCH_CHECK(req > 0 && req < st.total_sms,
              "Invalid SM split for primary_sms_req=", primary_sms_req,
              " on device ", dev, " (total_sms=", st.total_sms, ")");

  auto it_req = st.gctx_by_req.find(req);
  if (it_req != st.gctx_by_req.end()) {
    const auto& pair = it_req->second;
    return {
        static_cast<int64_t>(pair.primary_sms),
        static_cast<int64_t>(pair.secondary_sms),
        reinterpret_cast<int64_t>(pair.gctx_primary_stream),
        reinterpret_cast<int64_t>(pair.gctx_secondary_stream),
    };
  }

  CUdevResource sm_res{};
  CU_CHECK(cuDeviceGetDevResource(st.cu_dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM));

  CUdevResource primary_grp{};
  CUdevResource secondary_rem{};
  unsigned int nb_groups = 1;
  unsigned int min_cnt = static_cast<unsigned int>(req);
  CU_CHECK(cuDevSmResourceSplitByCount(&primary_grp, &nb_groups, &sm_res, &secondary_rem, 0, min_cnt));

  int actual_p = static_cast<int>(primary_grp.sm.smCount);
  int actual_s = static_cast<int>(secondary_rem.sm.smCount);
  TORCH_CHECK(nb_groups == 1 && actual_p > 0 && actual_s > 0,
              "Invalid SM split for primary_sms_req=", primary_sms_req,
              " -> primary=", actual_p, " secondary=", actual_s);

  auto it_act = st.gctx_by_actual.find(actual_p);
  if (it_act != st.gctx_by_actual.end()) {
    st.gctx_by_req[req] = it_act->second;
    const auto& pair = it_act->second;
    return {
        static_cast<int64_t>(pair.primary_sms),
        static_cast<int64_t>(pair.secondary_sms),
        reinterpret_cast<int64_t>(pair.gctx_primary_stream),
        reinterpret_cast<int64_t>(pair.gctx_secondary_stream),
    };
  }

  CUdevResourceDesc desc_p{}, desc_s{};
  CU_CHECK(cuDevResourceGenerateDesc(&desc_p, &primary_grp, 1));
  CU_CHECK(cuDevResourceGenerateDesc(&desc_s, &secondary_rem, 1));

  GreenCtxPair pair{};
  pair.primary_sms = actual_p;
  pair.secondary_sms = actual_s;

  auto cleanup_partial = [&]() {
    if (pair.gctx_secondary_stream) cuStreamDestroy(pair.gctx_secondary_stream);
    if (pair.gctx_primary_stream) cuStreamDestroy(pair.gctx_primary_stream);
    if (pair.gctx_secondary) cuGreenCtxDestroy(pair.gctx_secondary);
    if (pair.gctx_primary) cuGreenCtxDestroy(pair.gctx_primary);
  };

  CUresult r = cuGreenCtxCreate(&pair.gctx_primary, desc_p, st.cu_dev, CU_GREEN_CTX_DEFAULT_STREAM);
  if (r != CUDA_SUCCESS) { cleanup_partial(); CU_CHECK(r); }
  r = cuGreenCtxCreate(&pair.gctx_secondary, desc_s, st.cu_dev, CU_GREEN_CTX_DEFAULT_STREAM);
  if (r != CUDA_SUCCESS) { cleanup_partial(); CU_CHECK(r); }
  r = cuGreenCtxStreamCreate(&pair.gctx_primary_stream, pair.gctx_primary, CU_STREAM_NON_BLOCKING, 0);
  if (r != CUDA_SUCCESS) { cleanup_partial(); CU_CHECK(r); }
  r = cuGreenCtxStreamCreate(&pair.gctx_secondary_stream, pair.gctx_secondary, CU_STREAM_NON_BLOCKING, 0);
  if (r != CUDA_SUCCESS) { cleanup_partial(); CU_CHECK(r); }

  st.gctx_by_actual[actual_p] = pair;
  st.gctx_by_req[req] = pair;

  return {
      static_cast<int64_t>(pair.primary_sms),
      static_cast<int64_t>(pair.secondary_sms),
      reinterpret_cast<int64_t>(pair.gctx_primary_stream),
      reinterpret_cast<int64_t>(pair.gctx_secondary_stream),
  };
}

void destroy_green_ctx_op(int64_t dev_i) {
  // Intentional safe no-op:
  // Never destroy live CUstream / CUgreenCtx handles mid-process because PyTorch
  // CUDACachingAllocator may still hold record_stream() references to them.
  (void)dev_i;
}

int64_t get_green_ctx_cache_size(int64_t dev_i) {
  int dev = static_cast<int>(dev_i);
  std::lock_guard<std::mutex> lock(g_sched_mutex);
  auto it = g_sched_states.find(dev);
  if (it == g_sched_states.end()) return 0;
  return static_cast<int64_t>(it->second.gctx_by_actual.size());
}

void record_and_wait(int64_t dev_i, int64_t src_stream_ptr, int64_t dst_stream_ptr, int64_t slot) {
  int dev = static_cast<int>(dev_i);
  TORCH_CHECK(slot >= 0 && slot < kEventPoolSize, "event slot out of range");
  const c10::cuda::CUDAGuard guard(dev);
  DeviceSchedState* st = nullptr;
  if (dev >= 0 && dev < kMaxFastDevices) {
    st = g_fast_states[dev].load(std::memory_order_acquire);
  }
  if (st == nullptr) {
    std::lock_guard<std::mutex> lock(g_sched_mutex);
    auto it = g_sched_states.find(dev);
    TORCH_CHECK(it != g_sched_states.end() && it->second.events_init, "device scheduler not initialized");
    st = &it->second;
  }
  CUevent ev = st->events[slot];
  CUstream src = reinterpret_cast<CUstream>(src_stream_ptr);
  CUstream dst = reinterpret_cast<CUstream>(dst_stream_ptr);
  CU_CHECK(cuEventRecord(ev, src));
  CU_CHECK(cuStreamWaitEvent(dst, ev, 0));
}

}  // namespace

TORCH_LIBRARY(c_sm120_sm_sched, m) {
  m.def("create_priority_streams(int dev) -> (int, int, int)");
  m.def("init_green_ctx(int dev, int primary_sms) -> (int, int, int, int)");
  m.def("destroy_green_ctx(int dev) -> ()");
  m.def("get_green_ctx_cache_size(int dev) -> int");
  m.def("record_and_wait(int dev, int src_stream_ptr, int dst_stream_ptr, int slot) -> ()");
}

TORCH_LIBRARY_IMPL(c_sm120_sm_sched, CatchAll, m) {
  m.impl("create_priority_streams", TORCH_FN(create_priority_streams));
  m.impl("init_green_ctx", TORCH_FN(init_green_ctx));
  m.impl("destroy_green_ctx", TORCH_FN(destroy_green_ctx_op));
  m.impl("get_green_ctx_cache_size", TORCH_FN(get_green_ctx_cache_size));
  m.impl("record_and_wait", TORCH_FN(record_and_wait));
}
