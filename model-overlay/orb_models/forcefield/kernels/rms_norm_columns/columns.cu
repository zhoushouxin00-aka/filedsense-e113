#include <cuda_runtime.h>

namespace {
constexpr int kNativeRowLanes = 32;
constexpr int kRowsPerLane = 8;
constexpr int kRowsPerTile = kNativeRowLanes * kRowsPerLane;

template <int Columns, bool CheckBounds>
__device__ __forceinline__ float accumulate_tile(
    const float* grad, const float* input, const float* inv,
    int rows, int width, int row, int column, float sum) {
  const int local_column = threadIdx.x;
  const int inv_row = row + local_column;
  const float inv_first = (!CheckBounds || inv_row < rows) ? inv[inv_row] : 0.0f;
  float inv_second = 0.0f;
  if constexpr (Columns == 4) {
    const int next_inv_row = inv_row + Columns;
    inv_second = (!CheckBounds || next_inv_row < rows) ? inv[next_inv_row] : 0.0f;
  }

  float products[kRowsPerLane];
  #pragma unroll
  for (int i = 0; i < kRowsPerLane; ++i) {
    if (!CheckBounds || row + i < rows) {
      const int address = (row + i) * width + column;
      products[i] = __fmul_rn(grad[address], input[address]);
    } else {
      products[i] = 0.0f;
    }
  }

  // Keep the native serial accumulation for each logical row lane.
  #pragma unroll
  for (int i = 0; i < kRowsPerLane; ++i) {
    const float inv_value = __shfl_sync(
        0xffffffff, i < Columns ? inv_first : inv_second, i % Columns, Columns);
    sum = __fmaf_rn(products[i], inv_value, sum);
  }
  return sum;
}

template <int Columns, bool AlignedRows>
__global__ __launch_bounds__(Columns * kNativeRowLanes) void rms_dgamma_columns(
    const float* grad, const float* input, const float* inv,
    int rows, int width, float* output) {
  const int column = blockIdx.x * Columns + threadIdx.x;
  const int row_lane = threadIdx.y;
  float sum = 0.0f;
  int tile = 0;
  for (; tile + kRowsPerTile <= rows; tile += kRowsPerTile) {
    sum = accumulate_tile<Columns, false>(
        grad, input, inv, rows, width, tile + row_lane * kRowsPerLane, column, sum);
  }
  if constexpr (!AlignedRows) {
    if (tile < rows) {
      sum = accumulate_tile<Columns, true>(
          grad, input, inv, rows, width, tile + row_lane * kRowsPerLane, column, sum);
    }
  }

  __shared__ float partial[kNativeRowLanes][Columns + 1];
  partial[row_lane][threadIdx.x] = sum;
  __syncthreads();

  // Transpose the partials and use exactly the native XOR reduction tree.
  const int thread = row_lane * Columns + threadIdx.x;
  const int reduce_column = thread / kNativeRowLanes;
  const int reduce_lane = thread % kNativeRowLanes;
  float result = partial[reduce_lane][reduce_column];
  #pragma unroll
  for (int delta = kNativeRowLanes / 2; delta > 0; delta /= 2) {
    result = __fadd_rn(result, __shfl_xor_sync(0xffffffff, result, delta));
  }
  if (reduce_lane == 0) {
    output[blockIdx.x * Columns + reduce_column] = result;
  }
}

template <int Columns>
void launch_columns(
    const float* grad, const float* input, const float* inv, int rows, int width,
    float* output, cudaStream_t stream) {
  const dim3 block(Columns, kNativeRowLanes);
  const dim3 grid(width / Columns);
  if (rows % kRowsPerTile == 0) {
    rms_dgamma_columns<Columns, true><<<grid, block, 0, stream>>>(
        grad, input, inv, rows, width, output);
  } else {
    rms_dgamma_columns<Columns, false><<<grid, block, 0, stream>>>(
        grad, input, inv, rows, width, output);
  }
}
}  // namespace

cudaError_t launch_rms_dgamma_columns(
    const float* grad, const float* input, const float* inv, int rows, int width,
    int columns, float* output, cudaStream_t stream) {
  if (columns == 8) {
    launch_columns<8>(grad, input, inv, rows, width, output, stream);
  } else {
    launch_columns<4>(grad, input, inv, rows, width, output, stream);
  }
  return cudaGetLastError();
}
