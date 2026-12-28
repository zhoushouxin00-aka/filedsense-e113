#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

#include "kernels_sm120_cubin.h"

namespace {

#define CU_CHECK(expr)                                                           \
  do {                                                                           \
    CUresult _res = (expr);                                                      \
    if (_res != CUDA_SUCCESS) {                                                  \
      const char* _err = nullptr;                                                \
      cuGetErrorString(_res, &_err);                                             \
      TORCH_CHECK(false, "CUDA Driver error in c_sm120_csr_scatter: ",           \
                  _err ? _err : "unknown", " (", static_cast<int>(_res), ")");   \
    }                                                                            \
  } while (0)

#define CUDA_RT_CHECK(expr)                                                      \
  do {                                                                           \
    cudaError_t _err = (expr);                                                   \
    if (_err != cudaSuccess) {                                                   \
      TORCH_CHECK(false, "CUDA Runtime error in c_sm120_csr_scatter: ",          \
                  cudaGetErrorString(_err), " (", static_cast<int>(_err), ")");  \
    }                                                                            \
  } while (0)

struct DeviceKernels {
  CUmodule mod = nullptr;
  CUfunction prefix_sum_counts_i64 = nullptr;
  CUfunction seg_rep_f32 = nullptr;
  CUfunction seg_rep_f64 = nullptr;
  CUfunction seg_sum_f32 = nullptr;
  CUfunction seg_sum_f64 = nullptr;
  CUfunction shifts_fwd_f32 = nullptr;
  CUfunction shifts_fwd_f64 = nullptr;
  CUfunction shifts_bwd_f32 = nullptr;
  CUfunction shifts_bwd_f64 = nullptr;
  CUfunction edge_vec_add_f32 = nullptr;
  CUfunction edge_vec_add_f64 = nullptr;
  CUfunction edge_vec_no_f32 = nullptr;
  CUfunction edge_vec_no_f64 = nullptr;
  CUfunction edge_scatter_f32 = nullptr;
  CUfunction edge_scatter_f64 = nullptr;
};

struct CtxKey {
  int dev;
  uintptr_t ctx;
  bool operator==(const CtxKey& o) const noexcept { return dev == o.dev && ctx == o.ctx; }
};

struct CtxKeyHash {
  size_t operator()(const CtxKey& k) const noexcept {
    return std::hash<int>()(k.dev) ^ (std::hash<uintptr_t>()(k.ctx) << 1);
  }
};

std::mutex g_mu;
std::unordered_map<CtxKey, DeviceKernels, CtxKeyHash> g_ctx_kernels;

const DeviceKernels& get_kernels(int dev) {
  CUcontext cur = nullptr;
  CUresult r = cuCtxGetCurrent(&cur);
  if (r != CUDA_SUCCESS || cur == nullptr) {
    CUDA_RT_CHECK(cudaSetDevice(dev));
    CUDA_RT_CHECK(cudaFree(0));
    CU_CHECK(cuCtxGetCurrent(&cur));
  }
  TORCH_CHECK(cur != nullptr, "c_sm120_csr_scatter: failed to bind active CUDA context");
  CtxKey key{dev, reinterpret_cast<uintptr_t>(cur)};
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_ctx_kernels.find(key);
  if (it != g_ctx_kernels.end()) return it->second;
  DeviceKernels dk;
  CU_CHECK(cuModuleLoadData(&dk.mod, kKernelsSm120Cubin));
  CU_CHECK(cuModuleGetFunction(&dk.prefix_sum_counts_i64, dk.mod, "prefix_sum_counts_i64"));
  CU_CHECK(cuModuleGetFunction(&dk.seg_rep_f32, dk.mod, "segmented_repeat_mat3x3_fwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.seg_rep_f64, dk.mod, "segmented_repeat_mat3x3_fwd_f64"));
  CU_CHECK(cuModuleGetFunction(&dk.seg_sum_f32, dk.mod, "segmented_sum_mat3x3_bwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.seg_sum_f64, dk.mod, "segmented_sum_mat3x3_bwd_f64"));
  CU_CHECK(cuModuleGetFunction(&dk.shifts_fwd_f32, dk.mod, "fused_unit_shifts_cell_fwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.shifts_fwd_f64, dk.mod, "fused_unit_shifts_cell_fwd_f64"));
  CU_CHECK(cuModuleGetFunction(&dk.shifts_bwd_f32, dk.mod, "fused_unit_shifts_cell_bwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.shifts_bwd_f64, dk.mod, "fused_unit_shifts_cell_bwd_f64"));
  CU_CHECK(cuModuleGetFunction(&dk.edge_vec_add_f32, dk.mod, "edge_pos_diff_add_shifts_fwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.edge_vec_add_f64, dk.mod, "edge_pos_diff_add_shifts_fwd_f64"));
  CU_CHECK(cuModuleGetFunction(&dk.edge_vec_no_f32, dk.mod, "edge_pos_diff_noshifts_fwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.edge_vec_no_f64, dk.mod, "edge_pos_diff_noshifts_fwd_f64"));
  CU_CHECK(cuModuleGetFunction(&dk.edge_scatter_f32, dk.mod, "edge_pos_diff_scatter_bwd_f32"));
  CU_CHECK(cuModuleGetFunction(&dk.edge_scatter_f64, dk.mod, "edge_pos_diff_scatter_bwd_f64"));
  auto [ins, _] = g_ctx_kernels.emplace(key, dk);
  return ins->second;
}

inline at::Tensor to_i64_contig(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kLong || t.scalar_type() == at::kInt,
              "c_sm120_csr_scatter: ", name, " must be int64 or int32, got ", t.scalar_type());
  auto x = (t.scalar_type() == at::kLong) ? t : t.to(at::kLong);
  return x.is_contiguous() ? x : x.contiguous();
}

inline unsigned int checked_grid_u32(int64_t g, const char* name) {
  TORCH_CHECK(g >= 0 && g <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "c_sm120_csr_scatter: ", name, " out of valid int32 grid range: ", g);
  return static_cast<unsigned int>(g);
}

inline void validate_csr_offsets_gpu(
    const at::Tensor& off, int64_t G, int64_t total, bool exact_cover, const char* op_name) {
  auto o_cpu = off.to(at::kCPU, /*non_blocking=*/false);
  const int64_t* p = o_cpu.data_ptr<int64_t>();
  TORCH_CHECK(p[0] >= 0 && (!exact_cover || p[0] == 0),
              op_name, ": offsets[0] invalid (", p[0], ")");
  for (int64_t i = 0; i < G; ++i) {
    TORCH_CHECK(p[i] <= p[i + 1], op_name, ": offsets must be monotonic non-decreasing at idx ", i);
  }
  if (exact_cover) {
    TORCH_CHECK(p[G] == total, op_name, ": offsets[G]=", p[G], " != expected total ", total);
  } else {
    TORCH_CHECK(p[G] <= total, op_name, ": offsets[G]=", p[G], " exceeds total ", total);
  }
}

inline void validate_edge_indices_gpu(
    const at::Tensor& rc, const at::Tensor& sc, int64_t N, const char* op_name) {
  if (rc.size(0) == 0) return;
  TORCH_CHECK(N > 0, op_name, ": non-empty edges require N > 0");
  auto r_bad = (rc < -N).logical_or(rc >= N).any().item<bool>();
  auto s_bad = (sc < -N).logical_or(sc >= N).any().item<bool>();
  TORCH_CHECK(!r_bad && !s_bad, op_name, ": receivers/senders index out of bounds for N=", N);
}

at::Tensor counts_to_offsets_op(const at::Tensor& counts, bool check_bounds) {
  TORCH_CHECK(counts.is_cuda() && counts.dim() == 1, "counts_to_offsets: counts must be 1D CUDA tensor");
  const int dev = counts.get_device();
  c10::cuda::CUDAGuard guard(dev);
  auto c = to_i64_contig(counts, "counts");
  const int64_t G = c.size(0);
  if (check_bounds && G > 0) {
    TORCH_CHECK(!(c < 0).any().item<bool>(), "counts_to_offsets: negative graph counts are invalid");
  }
  auto offsets = at::empty({G + 1}, c.options());
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const void* cp = c.data_ptr();
  void* op = offsets.data_ptr();
  int64_t g64 = G;
  void* args[] = {&cp, &op, &g64};
  CU_CHECK(cuLaunchKernel(dk.prefix_sum_counts_i64, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return offsets;
}

at::Tensor segmented_repeat_mat3x3_fwd_op(
    const at::Tensor& X, const at::Tensor& offsets, int64_t M, bool check_bounds) {
  TORCH_CHECK(X.is_cuda() && offsets.is_cuda(), "segmented_repeat_mat3x3_fwd: X and offsets must be CUDA tensors");
  const int dev = X.get_device();
  TORCH_CHECK(offsets.get_device() == dev, "segmented_repeat_mat3x3_fwd: X and offsets must be on same CUDA device");
  TORCH_CHECK(X.dim() == 3 && X.size(1) == 3 && X.size(2) == 3, "segmented_repeat_mat3x3_fwd: X must be [G, 3, 3]");
  TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) == X.size(0) + 1, "segmented_repeat_mat3x3_fwd: offsets must be [G+1]");
  TORCH_CHECK(M >= 0, "segmented_repeat_mat3x3_fwd: M must be >= 0");
  TORCH_CHECK(X.scalar_type() == at::kFloat || X.scalar_type() == at::kDouble,
              "segmented_repeat_mat3x3_fwd: X must be float32 or float64");
  const int64_t G = X.size(0);
  TORCH_CHECK(M == 0 || G > 0, "segmented_repeat_mat3x3_fwd: M > 0 requires G > 0");
  c10::cuda::CUDAGuard guard(dev);
  auto xc = X.is_contiguous() ? X : X.contiguous();
  auto oc = to_i64_contig(offsets, "offsets");
  if (check_bounds) {
    validate_csr_offsets_gpu(oc, G, M, /*exact_cover=*/true, "segmented_repeat_mat3x3_fwd");
  }
  auto Y = at::zeros({M, 3, 3}, xc.options());
  if (G == 0 || M == 0) return Y;
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const void* xp = xc.data_ptr();
  const void* op = oc.data_ptr();
  void* yp = Y.data_ptr();
  unsigned int gx = checked_grid_u32(G, "G");
  int g_i = static_cast<int>(G);
  int64_t m64 = M;
  void* args[] = {&xp, &op, &yp, &g_i, &m64};
  CUfunction fn = (xc.scalar_type() == at::kFloat) ? dk.seg_rep_f32 : dk.seg_rep_f64;
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return Y;
}

at::Tensor segmented_sum_mat3x3_bwd_op(
    const at::Tensor& dY, const at::Tensor& offsets, int64_t G, bool check_bounds) {
  TORCH_CHECK(dY.is_cuda() && offsets.is_cuda(), "segmented_sum_mat3x3_bwd: dY and offsets must be CUDA tensors");
  const int dev = dY.get_device();
  TORCH_CHECK(offsets.get_device() == dev, "segmented_sum_mat3x3_bwd: dY and offsets must be on same CUDA device");
  TORCH_CHECK(dY.dim() == 3 && dY.size(1) == 3 && dY.size(2) == 3, "segmented_sum_mat3x3_bwd: dY must be [M, 3, 3]");
  TORCH_CHECK(G >= 0 && offsets.dim() == 1 && offsets.size(0) == G + 1, "segmented_sum_mat3x3_bwd: invalid G/offsets");
  TORCH_CHECK(dY.scalar_type() == at::kFloat || dY.scalar_type() == at::kDouble,
              "segmented_sum_mat3x3_bwd: dY must be float32 or float64");
  const int64_t M = dY.size(0);
  c10::cuda::CUDAGuard guard(dev);
  auto dyc = dY.is_contiguous() ? dY : dY.contiguous();
  auto oc = to_i64_contig(offsets, "offsets");
  if (check_bounds) {
    validate_csr_offsets_gpu(oc, G, M, /*exact_cover=*/true, "segmented_sum_mat3x3_bwd");
  }
  auto dX = at::zeros({G, 3, 3}, dyc.options());
  if (G == 0) return dX;
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const void* dyp = dyc.data_ptr();
  const void* op = oc.data_ptr();
  void* dxp = dX.data_ptr();
  unsigned int gx = checked_grid_u32(G, "G");
  int g_i = static_cast<int>(G);
  int64_t m64 = M;
  void* args[] = {&dyp, &op, &dxp, &g_i, &m64};
  CUfunction fn = (dyc.scalar_type() == at::kFloat) ? dk.seg_sum_f32 : dk.seg_sum_f64;
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return dX;
}

at::Tensor fused_unit_shifts_cell_fwd_op(
    const at::Tensor& unit_shifts, const at::Tensor& cell, const at::Tensor& offsets, bool check_bounds) {
  TORCH_CHECK(unit_shifts.is_cuda() && cell.is_cuda() && offsets.is_cuda(),
              "fused_unit_shifts_cell_fwd: all operands must be CUDA tensors");
  const int dev = unit_shifts.get_device();
  TORCH_CHECK(cell.get_device() == dev && offsets.get_device() == dev,
              "fused_unit_shifts_cell_fwd: all operands must be on same CUDA device");
  TORCH_CHECK(unit_shifts.dim() == 2 && unit_shifts.size(1) == 3, "fused_unit_shifts_cell_fwd: unit_shifts must be [E, 3]");
  TORCH_CHECK(cell.dim() == 3 && cell.size(1) == 3 && cell.size(2) == 3, "fused_unit_shifts_cell_fwd: cell must be [G, 3, 3]");
  TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) == cell.size(0) + 1, "fused_unit_shifts_cell_fwd: offsets must be [G+1]");
  TORCH_CHECK(unit_shifts.scalar_type() == cell.scalar_type()
              && (cell.scalar_type() == at::kFloat || cell.scalar_type() == at::kDouble),
              "fused_unit_shifts_cell_fwd: matching float32/float64 required");
  const int64_t E = unit_shifts.size(0);
  const int64_t G = cell.size(0);
  TORCH_CHECK(E == 0 || G > 0, "fused_unit_shifts_cell_fwd: E > 0 requires G > 0");
  c10::cuda::CUDAGuard guard(dev);
  auto uc = unit_shifts.is_contiguous() ? unit_shifts : unit_shifts.contiguous();
  auto cc = cell.is_contiguous() ? cell : cell.contiguous();
  auto oc = to_i64_contig(offsets, "offsets");
  if (check_bounds) {
    validate_csr_offsets_gpu(oc, G, E, /*exact_cover=*/true, "fused_unit_shifts_cell_fwd");
  }
  auto out = at::zeros({E, 3}, cc.options());
  if (E == 0 || G == 0) return out;
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  int cpg = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(16, (E / std::max<int64_t>(1, G) + 255) / 256)));
  const void* up = uc.data_ptr();
  const void* cp = cc.data_ptr();
  const void* op = oc.data_ptr();
  void* outp = out.data_ptr();
  unsigned int gx = checked_grid_u32(G, "G");
  int g_i = static_cast<int>(G);
  int64_t e64 = E;
  void* args[] = {&up, &cp, &op, &outp, &g_i, &cpg, &e64};
  CUfunction fn = (cc.scalar_type() == at::kFloat) ? dk.shifts_fwd_f32 : dk.shifts_fwd_f64;
  CU_CHECK(cuLaunchKernel(fn, gx, static_cast<unsigned>(cpg), 1, 256, 1, 1, 0, stream, args, nullptr));
  return out;
}

at::Tensor fused_unit_shifts_cell_bwd_op(
    const at::Tensor& unit_shifts, const at::Tensor& d_shifts, const at::Tensor& offsets, int64_t G, bool check_bounds) {
  TORCH_CHECK(unit_shifts.is_cuda() && d_shifts.is_cuda() && offsets.is_cuda(),
              "fused_unit_shifts_cell_bwd: all operands must be CUDA tensors");
  const int dev = unit_shifts.get_device();
  TORCH_CHECK(d_shifts.get_device() == dev && offsets.get_device() == dev,
              "fused_unit_shifts_cell_bwd: all operands must be on same CUDA device");
  TORCH_CHECK(unit_shifts.dim() == 2 && unit_shifts.size(1) == 3, "fused_unit_shifts_cell_bwd: unit_shifts must be [E, 3]");
  TORCH_CHECK(d_shifts.sizes() == unit_shifts.sizes(), "fused_unit_shifts_cell_bwd: d_shifts shape mismatch");
  TORCH_CHECK(G >= 0 && offsets.dim() == 1 && offsets.size(0) == G + 1, "fused_unit_shifts_cell_bwd: invalid G/offsets");
  TORCH_CHECK(unit_shifts.scalar_type() == d_shifts.scalar_type()
              && (unit_shifts.scalar_type() == at::kFloat || unit_shifts.scalar_type() == at::kDouble),
              "fused_unit_shifts_cell_bwd: matching float32/float64 required");
  const int64_t E = unit_shifts.size(0);
  c10::cuda::CUDAGuard guard(dev);
  auto uc = unit_shifts.is_contiguous() ? unit_shifts : unit_shifts.contiguous();
  auto dc = d_shifts.is_contiguous() ? d_shifts : d_shifts.contiguous();
  auto oc = to_i64_contig(offsets, "offsets");
  if (check_bounds) {
    validate_csr_offsets_gpu(oc, G, E, /*exact_cover=*/true, "fused_unit_shifts_cell_bwd");
  }
  auto d_cell = at::zeros({G, 3, 3}, uc.options());
  if (G == 0) return d_cell;
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const void* up = uc.data_ptr();
  const void* dp = dc.data_ptr();
  const void* op = oc.data_ptr();
  void* dcp = d_cell.data_ptr();
  unsigned int gx = checked_grid_u32(G, "G");
  int g_i = static_cast<int>(G);
  int64_t e64 = E;
  void* args[] = {&up, &dp, &op, &dcp, &g_i, &e64};
  CUfunction fn = (uc.scalar_type() == at::kFloat) ? dk.shifts_bwd_f32 : dk.shifts_bwd_f64;
  CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return d_cell;
}

at::Tensor edge_pos_diff_fwd_op(
    const at::Tensor& pos,
    const at::Tensor& recv,
    const at::Tensor& send,
    const c10::optional<at::Tensor>& shifts_opt,
    bool check_bounds) {
  TORCH_CHECK(pos.is_cuda() && recv.is_cuda() && send.is_cuda(),
              "edge_pos_diff_fwd: pos, recv, send must be CUDA tensors");
  const int dev = pos.get_device();
  TORCH_CHECK(recv.get_device() == dev && send.get_device() == dev,
              "edge_pos_diff_fwd: pos, recv, send must be on same CUDA device");
  TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3, "edge_pos_diff_fwd: pos must be [N, 3]");
  TORCH_CHECK(recv.dim() == 1 && send.dim() == 1 && recv.size(0) == send.size(0),
              "edge_pos_diff_fwd: recv/send must be 1D with matching length");
  TORCH_CHECK(pos.scalar_type() == at::kFloat || pos.scalar_type() == at::kDouble,
              "edge_pos_diff_fwd: pos must be float32 or float64");
  const int64_t N = pos.size(0);
  const int64_t E = recv.size(0);
  TORCH_CHECK(E == 0 || N > 0, "edge_pos_diff_fwd: E > 0 requires N > 0");

  const bool has_shifts = shifts_opt.has_value() && shifts_opt->defined();
  if (has_shifts) {
    TORCH_CHECK(shifts_opt->is_cuda() && shifts_opt->get_device() == dev,
                "edge_pos_diff_fwd: shifts must be on same CUDA device as pos");
    TORCH_CHECK(shifts_opt->dim() == 2 && shifts_opt->size(0) == E && shifts_opt->size(1) == 3
                && shifts_opt->scalar_type() == pos.scalar_type(),
                "edge_pos_diff_fwd: shifts must be [E, 3] matching pos dtype");
  }

  c10::cuda::CUDAGuard guard(dev);
  auto pc = pos.is_contiguous() ? pos : pos.contiguous();
  auto rc = to_i64_contig(recv, "recv");
  auto sc = to_i64_contig(send, "send");
  if (check_bounds) {
    validate_edge_indices_gpu(rc, sc, N, "edge_pos_diff_fwd");
  }
  auto out = at::empty({E, 3}, pc.options());
  if (E == 0) return out;
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const unsigned int grid = checked_grid_u32((E + 255) / 256, "grid");
  const void* pp = pc.data_ptr();
  const void* rp = rc.data_ptr();
  const void* sp = sc.data_ptr();
  void* op = out.data_ptr();
  int64_t e64 = E;
  int64_t n64 = N;
  if (has_shifts) {
    auto shc = shifts_opt->is_contiguous() ? *shifts_opt : shifts_opt->contiguous();
    const void* shp = shc.data_ptr();
    void* args[] = {&pp, &rp, &sp, &shp, &op, &e64, &n64};
    CUfunction fn = (pc.scalar_type() == at::kFloat) ? dk.edge_vec_add_f32 : dk.edge_vec_add_f64;
    CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  } else {
    void* args[] = {&pp, &rp, &sp, &op, &e64, &n64};
    CUfunction fn = (pc.scalar_type() == at::kFloat) ? dk.edge_vec_no_f32 : dk.edge_vec_no_f64;
    CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  }
  return out;
}

at::Tensor edge_pos_diff_scatter_bwd_op(
    const at::Tensor& d_vec,
    const at::Tensor& recv,
    const at::Tensor& send,
    int64_t N,
    bool check_bounds) {
  TORCH_CHECK(d_vec.is_cuda() && recv.is_cuda() && send.is_cuda(),
              "edge_pos_diff_scatter_bwd: d_vec, recv, send must be CUDA tensors");
  const int dev = d_vec.get_device();
  TORCH_CHECK(recv.get_device() == dev && send.get_device() == dev,
              "edge_pos_diff_scatter_bwd: all operands must be on same CUDA device");
  TORCH_CHECK(d_vec.dim() == 2 && d_vec.size(1) == 3, "edge_pos_diff_scatter_bwd: d_vec must be [E, 3]");
  TORCH_CHECK(recv.dim() == 1 && send.dim() == 1 && recv.size(0) == send.size(0),
              "edge_pos_diff_scatter_bwd: recv/send must be 1D with matching length");
  TORCH_CHECK(d_vec.size(0) == recv.size(0), "edge_pos_diff_scatter_bwd: d_vec/recv length mismatch");
  TORCH_CHECK(N >= 0, "edge_pos_diff_scatter_bwd: N must be >= 0");
  TORCH_CHECK(d_vec.scalar_type() == at::kFloat || d_vec.scalar_type() == at::kDouble,
              "edge_pos_diff_scatter_bwd: d_vec must be float32 or float64");
  const int64_t E = recv.size(0);
  TORCH_CHECK(E == 0 || N > 0, "edge_pos_diff_scatter_bwd: E > 0 requires N > 0");

  c10::cuda::CUDAGuard guard(dev);
  auto dvc = d_vec.is_contiguous() ? d_vec : d_vec.contiguous();
  auto rc = to_i64_contig(recv, "recv");
  auto sc = to_i64_contig(send, "send");
  if (check_bounds) {
    validate_edge_indices_gpu(rc, sc, N, "edge_pos_diff_scatter_bwd");
  }
  auto d_pos = at::zeros({N, 3}, dvc.options());
  if (E == 0 || N == 0) return d_pos;
  at::globalContext().alertNotDeterministic("c_sm120_csr_scatter::edge_pos_diff_scatter_bwd");
  const auto& dk = get_kernels(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const unsigned int grid = checked_grid_u32((E + 255) / 256, "grid");
  const void* dvp = dvc.data_ptr();
  const void* rp = rc.data_ptr();
  const void* sp = sc.data_ptr();
  void* dpp = d_pos.data_ptr();
  int64_t e64 = E;
  int64_t n64 = N;
  void* args[] = {&dvp, &rp, &sp, &dpp, &e64, &n64};
  CUfunction fn = (dvc.scalar_type() == at::kFloat) ? dk.edge_scatter_f32 : dk.edge_scatter_f64;
  CU_CHECK(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  return d_pos;
}

TORCH_LIBRARY(c_sm120_csr_scatter, m) {
  m.def("counts_to_offsets(Tensor counts, bool check_bounds=True) -> Tensor");
  m.def("segmented_repeat_mat3x3_fwd(Tensor X, Tensor offsets, int M, bool check_bounds=True) -> Tensor");
  m.def("segmented_sum_mat3x3_bwd(Tensor dY, Tensor offsets, int G, bool check_bounds=True) -> Tensor");
  m.def("fused_unit_shifts_cell_fwd(Tensor unit_shifts, Tensor cell, Tensor offsets, bool check_bounds=True) -> Tensor");
  m.def("fused_unit_shifts_cell_bwd(Tensor unit_shifts, Tensor d_shifts, Tensor offsets, int G, bool check_bounds=True) -> Tensor");
  m.def("edge_pos_diff_fwd(Tensor pos, Tensor recv, Tensor send, Tensor? shifts, bool check_bounds=True) -> Tensor");
  m.def("edge_pos_diff_scatter_bwd(Tensor d_vec, Tensor recv, Tensor send, int N, bool check_bounds=True) -> Tensor");
}

TORCH_LIBRARY_IMPL(c_sm120_csr_scatter, CUDA, m) {
  m.impl("counts_to_offsets", counts_to_offsets_op);
  m.impl("segmented_repeat_mat3x3_fwd", segmented_repeat_mat3x3_fwd_op);
  m.impl("segmented_sum_mat3x3_bwd", segmented_sum_mat3x3_bwd_op);
  m.impl("fused_unit_shifts_cell_fwd", fused_unit_shifts_cell_fwd_op);
  m.impl("fused_unit_shifts_cell_bwd", fused_unit_shifts_cell_bwd_op);
  m.impl("edge_pos_diff_fwd", edge_pos_diff_fwd_op);
  m.impl("edge_pos_diff_scatter_bwd", edge_pos_diff_scatter_bwd_op);
}

}  // namespace
