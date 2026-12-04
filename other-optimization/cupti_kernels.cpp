#include <cupti.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <time.h>
#include <vector>

namespace {
constexpr size_t kBufferBytes = 4 * 1024 * 1024;
using Kernel = std::array<uint64_t, 3>;
std::mutex records_mutex;
std::vector<Kernel> records;
std::atomic<int> callback_error{0};
std::atomic<uint64_t> dropped{0};
std::atomic<uint64_t> invalid{0};

uint64_t CUPTIAPI monotonic_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
  return static_cast<uint64_t>(t.tv_sec) * 1000000000 + t.tv_nsec;
}

void CUPTIAPI request(uint8_t** buffer, size_t* size, size_t* max_records) {
  void* memory = nullptr;
  const int error = posix_memalign(&memory, 8, kBufferBytes);
  if (error) callback_error = -error;
  *buffer = static_cast<uint8_t*>(memory);
  *size = memory ? kBufferBytes : 0;
  *max_records = 0;
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer,
                       size_t, size_t valid_size) {
  std::unique_ptr<uint8_t, decltype(&free)> cleanup(buffer, &free);
  size_t lost = 0;
  const auto drop_result = cuptiActivityGetNumDroppedRecords(context, stream, &lost);
  if (drop_result != CUPTI_SUCCESS) callback_error = drop_result;
  dropped += lost;
  if (!valid_size) return;

  try {
    std::lock_guard<std::mutex> lock(records_mutex);
    CUpti_Activity* record = nullptr;
    for (;;) {
      const auto result = cuptiActivityGetNextRecord(buffer, valid_size, &record);
      if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
      if (result != CUPTI_SUCCESS) {
        callback_error = result;
        break;
      }
      if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
      const auto* kernel = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
      if (!kernel->start || kernel->start > kernel->end || !kernel->name) {
        ++invalid;
        continue;
      }
      // The third word distinguishes communication kernels from device compute.
      const uint64_t nccl = std::strstr(kernel->name, "nccl") != nullptr;
      records.push_back({kernel->start, kernel->end, nccl});
    }
  } catch (...) {
    callback_error = -ENOMEM;
  }
}
} // namespace

extern "C" int e113_kernel_trace_start() {
  try {
    records.reserve(2500000);
  } catch (...) {
    return -ENOMEM;
  }
  auto result = cuptiActivityRegisterTimestampCallback(monotonic_ns);
  if (result == CUPTI_SUCCESS) result = cuptiActivityRegisterCallbacks(request, complete);
  if (result == CUPTI_SUCCESS) result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  return result;
}

extern "C" int e113_kernel_trace_stop(const char* path, uint64_t* counters) {
  auto result = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  if (result != CUPTI_SUCCESS) return result;
  result = cuptiActivityFlushAll(0);
  if (result != CUPTI_SUCCESS) return result;
  if (callback_error) return callback_error;

  std::lock_guard<std::mutex> lock(records_mutex);
  counters[0] = records.size();
  counters[1] = dropped;
  counters[2] = invalid;
  std::FILE* output = std::fopen(path, "wb");
  if (!output) return -errno;
  const auto written = std::fwrite(records.data(), sizeof(Kernel), records.size(), output);
  const int closed = std::fclose(output);
  return written == records.size() && !closed ? 0 : -EIO;
}
