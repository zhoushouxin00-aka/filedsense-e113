#include <cuda_runtime.h>

namespace {
constexpr int kWidth = 256;
constexpr int kTileRows = 32;
constexpr int kVec = 4;
constexpr int kLanesPerRow = kWidth / kVec;

__device__ __forceinline__ float warp_sum(float value) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value = __fadd_rn(value, __shfl_down_sync(0xffffffff, value, offset));
  }
  return value;
}

template <int RowsAtOnce, bool ContractDx>
__global__ void ffn_rms_residual_rows(
    const float* upstream, const float* input, const float* weight,
    const float* rstd, const float* residual, int rows,
    float* result, float* gamma_partial) {
  __shared__ __align__(16) float products[kTileRows][kWidth];
  __shared__ float warp_stats[RowsAtOnce][2];
  __shared__ float inverse[kTileRows];
  const int tile = blockIdx.x * kTileRows;
  const int used = min(kTileRows, rows - tile);
  const int warp_lane = threadIdx.x & 31;
  const int row_lane = threadIdx.x / kLanesPerRow;
  const int row_warp = (threadIdx.x / 32) & 1;
  const int col = (threadIdx.x % kLanesPerRow) * kVec;
  const float4 gamma4 = *reinterpret_cast<const float4*>(weight + col);

  #pragma unroll
  for (int step = 0; step < kTileRows; step += RowsAtOnce) {
    const int local_row = step + row_lane;
    const bool active = local_row < used;
    const int row = tile + local_row;
    const int base = row * kWidth + col;
    const float inv = active ? rstd[row] : 0.0f;
    const float4 x4 = active ? *reinterpret_cast<const float4*>(input + base) : float4{};
    const float4 dy4 = active ? *reinterpret_cast<const float4*>(upstream + base) : float4{};
    const float x[kVec] = {x4.x, x4.y, x4.z, x4.w};
    const float dy[kVec] = {dy4.x, dy4.y, dy4.z, dy4.w};
    const float gamma[kVec] = {gamma4.x, gamma4.y, gamma4.z, gamma4.w};
    float product[kVec];
    float local = 0.0f;
    #pragma unroll
    for (int k = 0; k < kVec; ++k) {
      product[k] = __fmul_rn(dy[k], x[k]);
      const float weighted = __fmul_rn(dy[k], gamma[k]);
      local = __fmaf_rn(__fmul_rn(weighted, x[k]), inv, local);
    }
    *reinterpret_cast<float4*>(products[local_row] + col) =
        make_float4(product[0], product[1], product[2], product[3]);
    if (col == 0) {
      inverse[local_row] = inv;
    }
    const float total = warp_sum(local);
    if (warp_lane == 0) {
      warp_stats[row_lane][row_warp] = total;
    }
    __syncthreads();

    if (active) {
      // The 128-thread native block has two populated warps at width 256.
      const float dot = __fadd_rn(__fadd_rn(warp_stats[row_lane][0], 0.0f),
                                __fadd_rn(warp_stats[row_lane][1], 0.0f));
      const float rescale = __fmul_rn(1.0f / kWidth, inv);
      const float4 base4 = *reinterpret_cast<const float4*>(residual + base);
      const float direct[kVec] = {base4.x, base4.y, base4.z, base4.w};
      float dx[kVec];
      #pragma unroll
      for (int k = 0; k < kVec; ++k) {
        const float first = __fmul_rn(__fmul_rn(kWidth, gamma[k]), dy[k]);
        const float normed = __fmul_rn(x[k], inv);
        float difference;
        if constexpr (ContractDx) {
          difference = __fmaf_rn(-normed, dot, first);
        } else {
          difference = __fsub_rn(first, __fmul_rn(normed, dot));
        }
        dx[k] = __fadd_rn(direct[k], __fmul_rn(difference, rescale));
      }
      *reinterpret_cast<float4*>(result + base) = make_float4(dx[0], dx[1], dx[2], dx[3]);
    }
    __syncthreads();
  }

  if (threadIdx.x < kWidth) {
    const int col = threadIdx.x;
    float affine = 0.0f;
    // The pinned native large-M kernel accumulates 32 adjacent rows serially.
    #pragma unroll
    for (int row = 0; row < kTileRows; ++row) {
      affine = __fmaf_rn(products[row][col], inverse[row], affine);
    }
    gamma_partial[blockIdx.x * kWidth + col] = affine;
  }
}

template <int RowsAtOnce>
void launch_tiles(
    const float* upstream, const float* input, const float* weight,
    const float* rstd, const float* residual, int rows, bool contract_dx,
    float* result, float* gamma_partial, cudaStream_t stream) {
  const int tiles = (rows + kTileRows - 1) / kTileRows;
  const int threads = RowsAtOnce * kLanesPerRow;
  if (contract_dx) {
    ffn_rms_residual_rows<RowsAtOnce, true><<<tiles, threads, 0, stream>>>(
        upstream, input, weight, rstd, residual, rows, result, gamma_partial);
  } else {
    ffn_rms_residual_rows<RowsAtOnce, false><<<tiles, threads, 0, stream>>>(
        upstream, input, weight, rstd, residual, rows, result, gamma_partial);
  }
}
}  // namespace

cudaError_t launch_ffn_rms_residual(
    const float* upstream, const float* input, const float* weight,
    const float* rstd, const float* residual, int rows, int rows_at_once, bool contract_dx,
    float* result, float* gamma_partial, cudaStream_t stream) {
  if (rows_at_once == 8) {
    launch_tiles<8>(upstream, input, weight, rstd, residual, rows, contract_dx, result, gamma_partial, stream);
  } else {
    launch_tiles<4>(upstream, input, weight, rstd, residual, rows, contract_dx, result, gamma_partial, stream);
  }
  return cudaGetLastError();
}
