#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

constexpr int kThreads = 256;
constexpr int kVec4PerThread = 4;
constexpr int kItemsPerThread = kVec4PerThread * 4;     // 16 floats (4 float4s) per thread
constexpr int kChunkSize = kThreads * kItemsPerThread;  // 4096 floats per CTA (4x higher GDDR7 MLP!)
constexpr size_t kMaxParams = 2048;

struct alignas(16) ParamEntry {
  float* param;
  float* exp_avg;
  float* exp_avg_sq;
  float* ema;
  int32_t numel;
  int32_t group_id;
  int32_t block_start;
  int32_t has_grad;
};

struct alignas(16) GroupHyper {
  float beta1;
  float one_minus_beta1;
  float beta2;
  float one_minus_beta2;
  float step_size;
  float inv_bc2_sqrt;
  float eps;
  float wd_factor;  // 1.0f - lr * weight_decay
};

struct GroupHyperArray {
  GroupHyper data[8];
};

int64_t* get_pinned_grad_ptrs() {
  static std::mutex mu;
  static int64_t* pinned = nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (pinned == nullptr) {
    C10_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&pinned),
                                 kMaxParams * sizeof(int64_t),
                                 cudaHostAllocDefault));
  }
  return pinned;
}

__device__ __forceinline__ void adamw_step_lane_rn(
    const GroupHyper& h,
    float gi, float pi, float mi_old, float vi_old,
    float& mi_new, float& vi_new, float& pi_new) {
  const float pi_decayed = __fmul_rn(pi, h.wd_factor);
  mi_new = __fadd_rn(__fmul_rn(h.beta1, mi_old), __fmul_rn(h.one_minus_beta1, gi));
  vi_new = __fadd_rn(__fmul_rn(h.beta2, vi_old), __fmul_rn(h.one_minus_beta2, __fmul_rn(gi, gi)));
  const float denom = __fadd_rn(__fmul_rn(__fsqrt_rn(vi_new), h.inv_bc2_sqrt), h.eps);
  pi_new = __fsub_rn(pi_decayed, __fmul_rn(h.step_size, __fdiv_rn(mi_new, denom)));
}

__device__ __forceinline__ float4 adamw_ema_lerp4_rn(
    float4 ev, float4 p_out, float one_minus_ema_decay) {
  return make_float4(
      __fadd_rn(ev.x, __fmul_rn(one_minus_ema_decay, __fsub_rn(p_out.x, ev.x))),
      __fadd_rn(ev.y, __fmul_rn(one_minus_ema_decay, __fsub_rn(p_out.y, ev.y))),
      __fadd_rn(ev.z, __fmul_rn(one_minus_ema_decay, __fsub_rn(p_out.z, ev.z))),
      __fadd_rn(ev.w, __fmul_rn(one_minus_ema_decay, __fsub_rn(p_out.w, ev.w))));
}

__global__ __launch_bounds__(kThreads, 4) void fused_adamw_ema_kernel(
    const ParamEntry* __restrict__ entries,
    const int32_t* __restrict__ block_to_entry,
    const int64_t* __restrict__ grad_ptrs,
    GroupHyperArray groups,
    float ema_decay,
    float one_minus_ema_decay,
    bool has_ema) {
  const int cta = blockIdx.x;
  const int entry_idx = block_to_entry[cta];
  const ParamEntry entry = entries[entry_idx];
  const int local_block = cta - entry.block_start;
  const int base = local_block * kChunkSize + threadIdx.x;

  float* __restrict__ p = entry.param;
  const float* __restrict__ g = reinterpret_cast<const float*>(grad_ptrs[entry_idx]);
  float* __restrict__ m = entry.exp_avg;
  float* __restrict__ v = entry.exp_avg_sq;
  float* __restrict__ e = entry.ema;
  const int n = entry.numel;
  const bool use_ema = has_ema && (e != nullptr);

  if (entry.has_grad && g != nullptr) {
    const GroupHyper h = groups.data[entry.group_id];
    const bool vec4_ok = ((n & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(p) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(g) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(m) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(v) & 15) == 0) &&
        (!use_ema || ((reinterpret_cast<uintptr_t>(e) & 15) == 0));
    if (vec4_ok) {
      const int n4 = n >> 2;
      const int vbase = local_block * (kThreads * kVec4PerThread) + threadIdx.x;
      float4* __restrict__ p4 = reinterpret_cast<float4*>(p);
      const float4* __restrict__ g4 = reinterpret_cast<const float4*>(g);
      float4* __restrict__ m4 = reinterpret_cast<float4*>(m);
      float4* __restrict__ v4 = reinterpret_cast<float4*>(v);
      float4* __restrict__ e4 = use_ema ? reinterpret_cast<float4*>(e) : nullptr;

      #pragma unroll
      for (int pair = 0; pair < (kVec4PerThread / 2); ++pair) {
        const int vidx0 = vbase + (pair * 2) * kThreads;
        const int vidx1 = vidx0 + kThreads;
        if (vidx1 < n4) {
          const float4 gv0 = g4[vidx0];
          const float4 pv0 = p4[vidx0];
          const float4 mv0 = m4[vidx0];
          const float4 vv0 = v4[vidx0];
          const float4 gv1 = g4[vidx1];
          const float4 pv1 = p4[vidx1];
          const float4 mv1 = m4[vidx1];
          const float4 vv1 = v4[vidx1];
          float4 ev0, ev1;
          if (use_ema) {
            ev0 = e4[vidx0];
            ev1 = e4[vidx1];
          }
          float4 m_out0, v_out0, p_out0;
          float4 m_out1, v_out1, p_out1;
          adamw_step_lane_rn(h, gv0.x, pv0.x, mv0.x, vv0.x, m_out0.x, v_out0.x, p_out0.x);
          adamw_step_lane_rn(h, gv0.y, pv0.y, mv0.y, vv0.y, m_out0.y, v_out0.y, p_out0.y);
          adamw_step_lane_rn(h, gv0.z, pv0.z, mv0.z, vv0.z, m_out0.z, v_out0.z, p_out0.z);
          adamw_step_lane_rn(h, gv0.w, pv0.w, mv0.w, vv0.w, m_out0.w, v_out0.w, p_out0.w);
          adamw_step_lane_rn(h, gv1.x, pv1.x, mv1.x, vv1.x, m_out1.x, v_out1.x, p_out1.x);
          adamw_step_lane_rn(h, gv1.y, pv1.y, mv1.y, vv1.y, m_out1.y, v_out1.y, p_out1.y);
          adamw_step_lane_rn(h, gv1.z, pv1.z, mv1.z, vv1.z, m_out1.z, v_out1.z, p_out1.z);
          adamw_step_lane_rn(h, gv1.w, pv1.w, mv1.w, vv1.w, m_out1.w, v_out1.w, p_out1.w);
          m4[vidx0] = m_out0;
          v4[vidx0] = v_out0;
          p4[vidx0] = p_out0;
          m4[vidx1] = m_out1;
          v4[vidx1] = v_out1;
          p4[vidx1] = p_out1;
          if (use_ema) {
            e4[vidx0] = adamw_ema_lerp4_rn(ev0, p_out0, one_minus_ema_decay);
            e4[vidx1] = adamw_ema_lerp4_rn(ev1, p_out1, one_minus_ema_decay);
          }
        } else if (vidx0 < n4) {
          const float4 gv = g4[vidx0];
          const float4 pv = p4[vidx0];
          const float4 mv = m4[vidx0];
          const float4 vv = v4[vidx0];
          float4 ev;
          if (use_ema) ev = e4[vidx0];
          float4 m_out, v_out, p_out;
          adamw_step_lane_rn(h, gv.x, pv.x, mv.x, vv.x, m_out.x, v_out.x, p_out.x);
          adamw_step_lane_rn(h, gv.y, pv.y, mv.y, vv.y, m_out.y, v_out.y, p_out.y);
          adamw_step_lane_rn(h, gv.z, pv.z, mv.z, vv.z, m_out.z, v_out.z, p_out.z);
          adamw_step_lane_rn(h, gv.w, pv.w, mv.w, vv.w, m_out.w, v_out.w, p_out.w);
          m4[vidx0] = m_out;
          v4[vidx0] = v_out;
          p4[vidx0] = p_out;
          if (use_ema) {
            e4[vidx0] = adamw_ema_lerp4_rn(ev, p_out, one_minus_ema_decay);
          }
        }
      }
    } else {
      #pragma unroll
      for (int k = 0; k < kItemsPerThread; ++k) {
        const int idx = base + k * kThreads;
        if (idx < n) {
          const float gi = g[idx];
          const float pi_decayed = __fmul_rn(p[idx], h.wd_factor);
          const float mi = __fadd_rn(__fmul_rn(h.beta1, m[idx]), __fmul_rn(h.one_minus_beta1, gi));
          const float vi = __fadd_rn(__fmul_rn(h.beta2, v[idx]), __fmul_rn(h.one_minus_beta2, __fmul_rn(gi, gi)));
          m[idx] = mi;
          v[idx] = vi;
          const float denom = __fadd_rn(__fmul_rn(__fsqrt_rn(vi), h.inv_bc2_sqrt), h.eps);
          const float pi_new = __fsub_rn(pi_decayed, __fmul_rn(h.step_size, __fdiv_rn(mi, denom)));
          p[idx] = pi_new;
          if (use_ema) {
            const float ei = e[idx];
            e[idx] = __fadd_rn(ei, __fmul_rn(one_minus_ema_decay, __fsub_rn(pi_new, ei)));
          }
        }
      }
    }
  } else if (use_ema) {
    // Frozen parameter: AdamW is a no-op, AveragedModel still lerps ema towards param.
    const bool vec4_ok = ((n & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(p) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(e) & 15) == 0);
    if (vec4_ok) {
      const int n4 = n >> 2;
      const int vbase = local_block * (kThreads * kVec4PerThread) + threadIdx.x;
      const float4* __restrict__ p4 = reinterpret_cast<const float4*>(p);
      float4* __restrict__ e4 = reinterpret_cast<float4*>(e);
      #pragma unroll
      for (int u = 0; u < kVec4PerThread; ++u) {
        const int vidx = vbase + u * kThreads;
        if (vidx < n4) {
          const float4 pv = p4[vidx];
          const float4 ev = e4[vidx];
          e4[vidx] = adamw_ema_lerp4_rn(ev, pv, one_minus_ema_decay);
        }
      }
    } else {
      #pragma unroll
      for (int k = 0; k < kItemsPerThread; ++k) {
        const int idx = base + k * kThreads;
        if (idx < n) {
          const float pi = p[idx];
          const float ei = e[idx];
          e[idx] = __fadd_rn(ei, __fmul_rn(one_minus_ema_decay, __fsub_rn(pi, ei)));
        }
      }
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, int64_t> build_plan(
    const std::vector<at::Tensor>& params,
    const std::vector<at::Tensor>& exp_avgs,
    const std::vector<at::Tensor>& exp_avg_sqs,
    const std::vector<at::Tensor>& emas,
    const std::vector<int64_t>& has_grads,
    const std::vector<int64_t>& group_ids,
    at::Device device) {
  const size_t count = params.size();
  TORCH_CHECK(count > 0 && count <= kMaxParams && exp_avgs.size() == count &&
              exp_avg_sqs.size() == count && emas.size() == count &&
              has_grads.size() == count && group_ids.size() == count,
              "mismatched parameter list lengths in fused_adamw_ema::build_plan");
  std::vector<ParamEntry> host_entries(count);
  std::vector<int32_t> host_block_map;
  int32_t cursor = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto& p = params[i];
    TORCH_CHECK(p.is_cuda() && p.device() == device && p.is_contiguous() && p.scalar_type() == at::kFloat,
                "parameter must be contiguous CUDA float32");
    const int32_t n = static_cast<int32_t>(p.numel());
    const int32_t blocks = (n + kChunkSize - 1) / kChunkSize;
    ParamEntry entry{};
    entry.param = p.data_ptr<float>();
    if (has_grads[i] != 0) {
      TORCH_CHECK(exp_avgs[i].is_cuda() && exp_avgs[i].is_contiguous() && exp_avgs[i].numel() == n &&
                  exp_avg_sqs[i].is_cuda() && exp_avg_sqs[i].is_contiguous() && exp_avg_sqs[i].numel() == n,
                  "optimizer states must match param");
      entry.exp_avg = exp_avgs[i].data_ptr<float>();
      entry.exp_avg_sq = exp_avg_sqs[i].data_ptr<float>();
      entry.has_grad = 1;
    } else {
      entry.exp_avg = nullptr;
      entry.exp_avg_sq = nullptr;
      entry.has_grad = 0;
    }
    if (emas[i].defined() && emas[i].numel() > 0) {
      TORCH_CHECK(emas[i].is_cuda() && emas[i].device() == device && emas[i].is_contiguous() &&
                  emas[i].scalar_type() == at::kFloat && emas[i].numel() == n,
                  "ema param must match param");
      entry.ema = emas[i].data_ptr<float>();
    } else {
      entry.ema = nullptr;
    }
    entry.numel = n;
    entry.group_id = static_cast<int32_t>(group_ids[i]);
    entry.block_start = cursor;
    host_entries[i] = entry;
    for (int32_t b = 0; b < blocks; ++b) {
      host_block_map.push_back(static_cast<int32_t>(i));
    }
    cursor += blocks;
  }

  const c10::cuda::CUDAGuard guard(device);
  auto entries_cpu = at::from_blob(
      host_entries.data(),
      {static_cast<int64_t>(count * sizeof(ParamEntry))},
      at::TensorOptions().dtype(at::kByte));
  auto map_cpu = at::from_blob(
      host_block_map.data(),
      {static_cast<int64_t>(host_block_map.size())},
      at::TensorOptions().dtype(at::kInt));
  auto grad_ptrs_dev = at::empty(
      {static_cast<int64_t>(count)},
      at::TensorOptions().dtype(at::kLong).device(device));
  return {entries_cpu.to(device, /*non_blocking=*/false, /*copy=*/true),
          map_cpu.to(device, /*non_blocking=*/false, /*copy=*/true),
          grad_ptrs_dev,
          static_cast<int64_t>(cursor)};
}

void step(
    const at::Tensor& entries_bytes,
    const at::Tensor& block_to_entry,
    at::Tensor& grad_ptrs_dev,
    int64_t total_blocks,
    const std::vector<int64_t>& grad_ptrs_host,
    const std::vector<double>& lrs,
    const std::vector<double>& beta1s,
    const std::vector<double>& beta2s,
    const std::vector<double>& epss,
    const std::vector<double>& weight_decays,
    const std::vector<double>& steps,
    double ema_decay,
    bool has_ema) {
  if (total_blocks <= 0) {
    return;
  }
  const size_t count = grad_ptrs_host.size();
  TORCH_CHECK(count > 0 && count <= kMaxParams && grad_ptrs_dev.numel() == static_cast<int64_t>(count),
              "invalid grad_ptrs length");
  const size_t num_groups = lrs.size();
  TORCH_CHECK(num_groups > 0 && num_groups <= 8 &&
              beta1s.size() == num_groups && beta2s.size() == num_groups &&
              epss.size() == num_groups && weight_decays.size() == num_groups &&
              steps.size() == num_groups,
              "invalid optimizer group hyper-parameters");
  const c10::cuda::CUDAGuard guard(entries_bytes.device());
  const auto stream = at::cuda::getCurrentCUDAStream(entries_bytes.get_device());

  int64_t* pinned = get_pinned_grad_ptrs();
  std::memcpy(pinned, grad_ptrs_host.data(), count * sizeof(int64_t));
  C10_CUDA_CHECK(cudaMemcpyAsync(
      grad_ptrs_dev.data_ptr<int64_t>(),
      pinned,
      count * sizeof(int64_t),
      cudaMemcpyHostToDevice,
      stream));

  GroupHyperArray host_groups{};
  for (size_t g = 0; g < num_groups; ++g) {
    const double lr = lrs[g];
    const double b1 = beta1s[g];
    const double b2 = beta2s[g];
    const double s = steps[g];
    const double bc1 = 1.0 - std::pow(b1, s);
    const double bc2 = 1.0 - std::pow(b2, s);
    GroupHyper h{};
    h.beta1 = static_cast<float>(b1);
    h.one_minus_beta1 = static_cast<float>(1.0 - b1);
    h.beta2 = static_cast<float>(b2);
    h.one_minus_beta2 = static_cast<float>(1.0 - b2);
    h.step_size = static_cast<float>(lr / bc1);
    h.inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(bc2));
    h.eps = static_cast<float>(epss[g]);
    h.wd_factor = static_cast<float>(1.0 - lr * weight_decays[g]);
    host_groups.data[g] = h;
  }
  const float ema_d = static_cast<float>(ema_decay);
  const float one_minus_ema_d = static_cast<float>(1.0 - ema_decay);
  fused_adamw_ema_kernel<<<static_cast<unsigned>(total_blocks), kThreads, 0, stream>>>(
      reinterpret_cast<const ParamEntry*>(entries_bytes.const_data_ptr<uint8_t>()),
      block_to_entry.const_data_ptr<int32_t>(),
      grad_ptrs_dev.const_data_ptr<int64_t>(),
      host_groups,
      ema_d,
      one_minus_ema_d,
      has_ema);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY(e113_fused_adamw_ema, m) {
  m.def("build_plan(Tensor[] params, Tensor[] exp_avgs, Tensor[] exp_avg_sqs, "
        "Tensor[] emas, int[] has_grads, int[] group_ids, Device device) -> (Tensor, Tensor, Tensor, int)");
  m.def("step(Tensor entries_bytes, Tensor block_to_entry, Tensor(a!) grad_ptrs_dev, int total_blocks, "
        "int[] grad_ptrs_host, float[] lrs, float[] beta1s, float[] beta2s, float[] epss, float[] weight_decays, "
        "float[] steps, float ema_decay, bool has_ema) -> ()");
}

TORCH_LIBRARY_IMPL(e113_fused_adamw_ema, CompositeExplicitAutograd, m) {
  m.impl("build_plan", TORCH_FN(build_plan));
}

TORCH_LIBRARY_IMPL(e113_fused_adamw_ema, CUDA, m) {
  m.impl("step", TORCH_FN(step));
}
