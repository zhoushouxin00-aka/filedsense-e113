#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h>

namespace {

constexpr int kHeads = 8;
constexpr int kHeadDim = 32;
constexpr int kFeatures = kHeads * kHeadDim;  // 256
constexpr int kQkvFeatures = 3 * kFeatures;    // 768
constexpr int kVec = 4;
constexpr int kVecPerRow = kFeatures / kVec;   // 64

using Core64 = PyTorchMemEffAttention::AttentionBackwardKernel<
    cutlass::arch::Sm80, float, true, false, false, 64, 64, 32>;
using Core32 = PyTorchMemEffAttention::AttentionBackwardKernel<
    cutlass::arch::Sm80, float, true, false, false, 32, 32, 32>;

template <typename AK>
__global__ void __launch_bounds__(AK::kNumThreads, AK::kMinBlocksPerSm)
    e113_varlen_biased_cutlassB_kernel(typename AK::Params p) {
  const int64_t orig_batch_id = blockIdx.z;
  const int32_t orig_head_id = blockIdx.y;
  const float* saved_bias = p.bias_ptr;
  const int64_t saved_bias_strideB = p.bias_strideB;
  const int64_t saved_bias_strideH = p.bias_strideH;
  p.bias_ptr = nullptr;
  if (!p.advance_to_block()) {
    return;
  }
  if (saved_bias != nullptr) {
    p.bias_ptr = warp_uniform(
        saved_bias + orig_batch_id * saved_bias_strideB + orig_head_id * saved_bias_strideH);
  }
  AK::attention_kernel(p);
}

__global__ void extract_live_rows_kernel(
    const float4* __restrict__ packed_out,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ live_offsets,
    int batch,
    int width,
    float4* __restrict__ live_out) {
  const int row = blockIdx.x;
  if (row >= batch) {
    return;
  }
  const int count = counts[row];
  const int token = blockIdx.y * 4 + threadIdx.y;
  if (token >= count || token >= width) {
    return;
  }
  const int src_row = starts[row] + token;
  const int dst_row = live_offsets[row] + token;
  const int vec = threadIdx.x;  // 0..63
  live_out[static_cast<int64_t>(dst_row) * kVecPerRow + vec] =
      packed_out[static_cast<int64_t>(src_row) * kVecPerRow + vec];
}

constexpr int kTokensPerDeltaCta = 4;

__global__ __launch_bounds__(256) void pack_do_and_delta_kernel(
    const float4* __restrict__ grad_out4,
    const float4* __restrict__ packed_out4,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ live_offsets,
    int batch,
    int width,
    int capacity,
    bool is_compact_live,
    float4* __restrict__ packed_do4,
    float* __restrict__ delta) {
  const int row = blockIdx.x;
  if (row >= batch) {
    return;
  }
  const int count = counts[row];
  const int used = count + (count < width ? 1 : 0);
  const int token = blockIdx.y * kTokensPerDeltaCta + threadIdx.z;  // threadIdx.z in 0..3
  if (token >= used) {
    return;
  }
  const int start = starts[row];
  const int live_base = is_compact_live ? live_offsets[row] : (row * width);
  const int head = threadIdx.y;  // 0..7
  const int vec = threadIdx.x;   // 0..7 (8 * float4 = 32 head_dim)
  const int feat_vec = head * 8 + vec;
  const int dst_row = start + token;

  if (token < count) {
    const int src_row = live_base + token;
    const float4 dy = grad_out4[static_cast<int64_t>(src_row) * kVecPerRow + feat_vec];
    const float4 y = packed_out4[static_cast<int64_t>(dst_row) * kVecPerRow + feat_vec];
    packed_do4[static_cast<int64_t>(dst_row) * kVecPerRow + feat_vec] = dy;
    float prod = __fadd_rn(__fadd_rn(__fmul_rn(dy.x, y.x), __fmul_rn(dy.y, y.y)),
                           __fadd_rn(__fmul_rn(dy.z, y.z), __fmul_rn(dy.w, y.w)));
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      prod = __fadd_rn(prod, __shfl_down_sync(0xffffffff, prod, offset));
    }
    if (vec == 0) {
      delta[static_cast<int64_t>(head) * capacity + dst_row] = prod;
    }
  } else {
    packed_do4[static_cast<int64_t>(dst_row) * kVecPerRow + feat_vec] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (vec == 0) {
      delta[static_cast<int64_t>(head) * capacity + dst_row] = 0.0f;
    }
  }
}

__global__ void zero_tail_dqkv_kernel(
    const int32_t* __restrict__ starts,
    int batch,
    int capacity,
    float4* __restrict__ dqkv4) {
  const int used_total = starts[batch];
  const int tail_rows = capacity - used_total;
  if (tail_rows <= 0) {
    return;
  }
  constexpr int kVecPerQkvRow = kQkvFeatures / kVec;  // 192
  const int total_vecs = tail_rows * kVecPerQkvRow;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = idx; i < total_vecs; i += gridDim.x * blockDim.x) {
    dqkv4[static_cast<int64_t>(used_total) * kVecPerQkvRow + i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

template <typename Core>
void launch_cutlass_backward(
    const at::Tensor& qkv,
    const at::Tensor& bias_table,
    const at::Tensor& packed_out,
    const at::Tensor& lse,
    const at::Tensor& packed_do,
    const at::Tensor& delta,
    const at::Tensor& starts,
    int64_t width,
    at::Tensor& dqkv,
    cudaStream_t stream) {
  typename Core::Params p{};
  const int64_t capacity = qkv.size(0);
  const int64_t batch = starts.size(0) - 1;
  const float* qkv_ptr = qkv.const_data_ptr<float>();
  float* dqkv_ptr = dqkv.data_ptr<float>();

  p.query_ptr = qkv_ptr;
  p.key_ptr = qkv_ptr + kFeatures;
  p.value_ptr = qkv_ptr + 2 * kFeatures;
  p.bias_ptr = bias_table.const_data_ptr<float>();
  p.logsumexp_ptr = lse.const_data_ptr<float>();
  p.output_ptr = packed_out.const_data_ptr<float>();
  p.grad_output_ptr = packed_do.const_data_ptr<float>();
  p.delta_ptr = const_cast<float*>(delta.const_data_ptr<float>());
  p.cu_seqlens_q_ptr = starts.const_data_ptr<int32_t>();
  p.cu_seqlens_k_ptr = starts.const_data_ptr<int32_t>();

  p.grad_query_ptr = dqkv_ptr;
  p.grad_key_ptr = dqkv_ptr + kFeatures;
  p.grad_value_ptr = dqkv_ptr + 2 * kFeatures;
  p.grad_bias_ptr = nullptr;

  p.window_size = 0;
  p.scale = static_cast<float>(1.0 / std::sqrt(32.0));
  p.head_dim = kHeadDim;
  p.head_dim_value = kHeadDim;
  p.num_queries = static_cast<int32_t>(width);
  p.num_keys = static_cast<int32_t>(width);
  p.num_heads = kHeads;
  p.custom_mask_type = Core::NoCustomMask;

  p.q_strideM = kQkvFeatures;
  p.k_strideM = kQkvFeatures;
  p.v_strideM = kQkvFeatures;
  p.bias_strideM = 0;
  p.gO_strideM = kFeatures;
  p.gB_strideM = 0;
  p.gQKV_strideM_multiplier = 3;

  p.o_strideH = kHeadDim;
  p.q_strideH = kHeadDim;
  p.k_strideH = kHeadDim;
  p.v_strideH = kHeadDim;
  p.bias_strideH = 0;
  p.o_strideB = 0;
  p.q_strideB = 0;
  p.k_strideB = 0;
  p.v_strideB = 0;
  p.bias_strideB = bias_table.stride(0);
  p.lse_strideB = lse.stride(0);
  p.lse_strideH = lse.stride(1);
  p.delta_strideB = 0;
  p.delta_strideH = capacity;
  p.num_batches = static_cast<int32_t>(batch);
  p.num_splits_key = 1;

  p.gO_strideB = 0;
  p.gQ_strideB = 0;
  p.gK_strideB = 0;
  p.gV_strideB = 0;
  p.gB_strideB = 0;
  p.gO_strideH = kHeadDim;
  p.gQ_strideH = kHeadDim;
  p.gK_strideH = kHeadDim;
  p.gV_strideH = kHeadDim;
  p.gB_strideH = 0;

  at::Tensor workspace_tensor;
  const int64_t ws_bytes = p.workspace_size();
  if (ws_bytes > 0) {
    workspace_tensor = p.should_zero_workspace()
        ? at::zeros({ws_bytes}, qkv.options().dtype(at::kByte))
        : at::empty({ws_bytes}, qkv.options().dtype(at::kByte));
    p.workspace = reinterpret_cast<float*>(workspace_tensor.data_ptr());
  }

  constexpr size_t smem_bytes = sizeof(typename Core::SharedStorage);
  if constexpr (smem_bytes >= 48 * 1024) {
    static bool configured = false;
    if (!configured) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          e113_varlen_biased_cutlassB_kernel<Core>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_bytes)));
      configured = true;
    }
  }
  e113_varlen_biased_cutlassB_kernel<Core><<<p.getBlocksGrid(), p.getThreadsGrid(), smem_bytes, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor extract_live_rows(
    const at::Tensor& packed_out,
    const at::Tensor& counts,
    const at::Tensor& starts,
    const at::Tensor& live_offsets,
    int64_t live_rows,
    int64_t width) {
  TORCH_CHECK(packed_out.is_cuda() && packed_out.is_contiguous() && packed_out.scalar_type() == at::kFloat,
              "packed_out must be contiguous CUDA float32");
  const int64_t capacity = packed_out.numel() / kFeatures;
  TORCH_CHECK(packed_out.numel() == capacity * kFeatures, "packed_out must have 256 features per token");
  const int64_t batch = counts.size(0);
  TORCH_CHECK(starts.size(0) == batch + 1 && live_offsets.size(0) == batch, "invalid starts/live_offsets shape");
  const c10::cuda::CUDAGuard guard(packed_out.device());
  auto live_out = at::empty({live_rows, kFeatures}, packed_out.options());
  if (batch == 0 || live_rows == 0) {
    return live_out;
  }
  const dim3 block(kVecPerRow, 4);
  const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>((width + 3) / 4));
  const auto stream = at::cuda::getCurrentCUDAStream(packed_out.get_device());
  extract_live_rows_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const float4*>(packed_out.const_data_ptr<float>()),
      counts.const_data_ptr<int32_t>(),
      starts.const_data_ptr<int32_t>(),
      live_offsets.const_data_ptr<int32_t>(),
      static_cast<int>(batch),
      static_cast<int>(width),
      reinterpret_cast<float4*>(live_out.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return live_out;
}

at::Tensor varlen_biased_backward(
    const at::Tensor& qkv,
    const at::Tensor& bias_table,
    const at::Tensor& packed_out,
    const at::Tensor& lse,
    const at::Tensor& grad_out,
    const at::Tensor& counts,
    const at::Tensor& starts,
    const at::Tensor& live_offsets,
    int64_t width,
    bool is_compact_live,
    bool allow_tile32) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == at::kFloat,
              "qkv must be contiguous CUDA float32");
  TORCH_CHECK(qkv.dim() == 4 && qkv.size(1) == 3 && qkv.size(2) == kHeads && qkv.size(3) == kHeadDim,
              "expected qkv [capacity, 3, 8, 32]");
  const int64_t capacity = qkv.size(0);
  const int64_t batch = counts.size(0);
  TORCH_CHECK(batch > 0 && batch <= 65535 && width > 0, "invalid batch or width");
  TORCH_CHECK(starts.size(0) == batch + 1 && counts.is_contiguous() && starts.is_contiguous(),
              "invalid counts/starts");
  TORCH_CHECK(bias_table.is_cuda() && bias_table.scalar_type() == at::kFloat &&
              bias_table.size(0) == batch && bias_table.stride(0) % 4 == 0 && bias_table.stride(1) == 1,
              "invalid bias_table");
  TORCH_CHECK(packed_out.is_contiguous() && packed_out.numel() == capacity * kFeatures,
              "invalid packed_out");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.dim() == 3 &&
              lse.size(0) == batch && lse.size(1) == kHeads && lse.stride(2) == 1,
              "invalid lse");

  const c10::cuda::CUDAGuard guard(qkv.device());
  auto grad_contig = grad_out.contiguous();
  auto packed_do = at::empty({capacity, kHeads, kHeadDim}, qkv.options());
  auto delta = at::empty({kHeads, capacity}, qkv.options());
  auto dqkv = at::empty_like(qkv);
  const auto stream = at::cuda::getCurrentCUDAStream(qkv.get_device());

  const dim3 delta_block(8, kHeads, kTokensPerDeltaCta);  // 8 * 8 * 4 = 256 threads
  const dim3 delta_grid(
      static_cast<unsigned>(batch),
      static_cast<unsigned>((width + 1 + kTokensPerDeltaCta - 1) / kTokensPerDeltaCta));
  pack_do_and_delta_kernel<<<delta_grid, delta_block, 0, stream>>>(
      reinterpret_cast<const float4*>(grad_contig.const_data_ptr<float>()),
      reinterpret_cast<const float4*>(packed_out.const_data_ptr<float>()),
      counts.const_data_ptr<int32_t>(),
      starts.const_data_ptr<int32_t>(),
      is_compact_live ? live_offsets.const_data_ptr<int32_t>() : nullptr,
      static_cast<int>(batch),
      static_cast<int>(width),
      static_cast<int>(capacity),
      is_compact_live,
      reinterpret_cast<float4*>(packed_do.data_ptr<float>()),
      delta.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const int tail_blocks = static_cast<int>(std::min<int64_t>((batch * 192 + 255) / 256, 256));
  if (tail_blocks > 0) {
    zero_tail_dqkv_kernel<<<tail_blocks, 256, 0, stream>>>(
        starts.const_data_ptr<int32_t>(),
        static_cast<int>(batch),
        static_cast<int>(capacity),
        reinterpret_cast<float4*>(dqkv.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (allow_tile32) {
    launch_cutlass_backward<Core32>(
        qkv, bias_table, packed_out, lse, packed_do, delta, starts, width, dqkv, stream);
  } else {
    launch_cutlass_backward<Core64>(
        qkv, bias_table, packed_out, lse, packed_do, delta, starts, width, dqkv, stream);
  }
  return dqkv;
}

}  // namespace

TORCH_LIBRARY(e113_ghost_cutlass_b1, m) {
  m.def("extract_live_rows(Tensor packed_out, Tensor counts, Tensor starts, Tensor live_offsets, "
        "int live_rows, int width) -> Tensor");
  m.def("varlen_biased_backward(Tensor qkv, Tensor bias_table, Tensor packed_out, Tensor lse, "
        "Tensor grad_out, Tensor counts, Tensor starts, Tensor live_offsets, int width, "
        "bool is_compact_live, bool allow_tile32) -> Tensor");
}

TORCH_LIBRARY_IMPL(e113_ghost_cutlass_b1, CUDA, m) {
  m.impl("extract_live_rows", TORCH_FN(extract_live_rows));
  m.impl("varlen_biased_backward", TORCH_FN(varlen_biased_backward));
}
