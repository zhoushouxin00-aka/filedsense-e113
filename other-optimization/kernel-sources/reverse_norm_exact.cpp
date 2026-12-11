#include <ATen/ATen.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#ifdef E113_REVERSE_NORM_FUSE_ROWS
#include <atomic>
#include <cstdint>
#endif
#ifdef E113_REVERSE_NORM_TERMINAL_AFFINE
#ifndef E113_REVERSE_NORM_FUSE_ROWS
#error "Terminal affine mode requires the incumbent fused row curvature"
#endif
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#include <limits>

std::tuple<at::Tensor, at::Tensor, at::Tensor> finish_reverse_layer_norm_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&);

#ifdef E113_REVERSE_NORM_FUSE_ROWS
std::tuple<at::Tensor, at::Tensor, at::Tensor> reduce_reverse_layer_norm_rows_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&);
#endif

namespace {
constexpr int64_t kWidth = 512;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

bool dense_fp32(const at::Tensor& x) {
  return x.defined() && x.layout() == at::kStrided && x.scalar_type() == at::kFloat &&
      x.is_contiguous() && !x.is_neg() && !x.is_conj() && !x._is_zerotensor();
}

#ifdef E113_REVERSE_NORM_FUSE_ROWS
std::atomic<int64_t> row_fusion_calls{0};

int64_t row_fusion_count() {
  return row_fusion_calls.load(std::memory_order_relaxed);
}

bool float4_aligned(const at::Tensor& x) {
  return reinterpret_cast<std::uintptr_t>(x.const_data_ptr<float>()) % 16 == 0;
}
#endif

#ifdef E113_REVERSE_NORM_TERMINAL_AFFINE
std::atomic<int64_t> terminal_affine_calls{0};
std::atomic<int64_t> terminal_native_calls{0};

int64_t terminal_affine_count() {
  return terminal_affine_calls.load(std::memory_order_relaxed);
}

int64_t terminal_native_count() {
  return terminal_native_calls.load(std::memory_order_relaxed);
}

bool supports_terminal_affine(const at::Tensor& grad, const variable_list& values,
                              const std::array<bool, 3>& wanted) {
#ifdef E113_REVERSE_NORM_TERMINAL_AFFINE_SMALL_TAIL
  constexpr int64_t min_rows = 1;
#else
  constexpr int64_t min_rows = 256;
#endif
  const auto& input = values[0];
  if (!wanted[1] || !wanted[2] || !input.is_cuda() || input.dim() != 2 || input.size(1) != kWidth ||
      input.size(0) < min_rows || input.size(0) > 65536 || !dense_fp32(grad) || grad.device() != input.device() ||
      grad.sizes() != input.sizes() || values[3].numel() != input.size(0) || values[4].numel() != input.size(0) ||
      at::autocast::is_autocast_enabled(at::kCUDA)) {
    return false;
  }
  for (const auto& value : values) {
    if (!dense_fp32(value) || value.device() != input.device()) {
      return false;
    }
  }
  const auto* properties = at::cuda::getDeviceProperties(input.get_device());
  return properties->major == 12 && properties->minor == 0;
}

std::tuple<at::Tensor, at::Tensor> terminal_affine(const at::Tensor& grad, const variable_list& values) {
  using at::Tensor;
  using AffineOperation = std::tuple<Tensor, Tensor>(
      const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t, int64_t);
#ifdef E113_REVERSE_NORM_TERMINAL_AFFINE_SMALL_TAIL
  if (values[0].size(0) < 256) {
    static const auto tail_operation = c10::Dispatcher::singleton()
        .findSchemaOrThrow("e113_norm_affine_small_tail::reverse", "").typed<AffineOperation>();
    return tail_operation.call(grad, values[0], values[3], values[4], 8, 1);
  }
#endif
  static const auto operation = c10::Dispatcher::singleton()
      .findSchemaOrThrow("e113_norm_affine_small::reverse", "")
      .typed<AffineOperation>();
  return operation.call(grad, values[0], values[3], values[4], 8, 1);
}
#endif

variable_list native_double_backward(const variable_list& values, const variable_list& upstream) {
  const bool create_graph = at::GradMode::is_enabled();
  const at::AutoGradMode enable_grad(true);
  const auto grad = values[0].requires_grad() ? values[0] : values[0].detach().requires_grad_(true);
  const auto input = values[1].requires_grad() ? values[1] : values[1].detach().requires_grad_(true);
  const auto weight = values[2].requires_grad() ? values[2] : values[2].detach().requires_grad_(true);
  const auto [grad_input, grad_weight, grad_bias] = at::native_layer_norm_backward(
      grad, input, {kWidth}, values[4], values[5], weight, values[3],
      {upstream[0].defined(), upstream[1].defined(), upstream[2].defined()});
  variable_list outputs, derivatives;
  const variable_list all_outputs{grad_input, grad_weight, grad_bias};
  for (size_t i = 0; i < all_outputs.size(); ++i) {
    if (all_outputs[i].defined()) {
      outputs.push_back(all_outputs[i]);
      derivatives.push_back(upstream[i]);
    }
  }
  if (outputs.empty()) return {{}, {}, {}};
  return torch::autograd::grad(outputs, {grad, input, weight}, derivatives,
                               std::nullopt, create_graph, true);
}

class ReverseNormBackward : public torch::autograd::Function<ReverseNormBackward> {
 public:
  static variable_list forward(
      AutogradContext* ctx, const at::Tensor& grad, const at::Tensor& input,
      const at::Tensor& weight, const at::Tensor& bias, const at::Tensor& mean,
      const at::Tensor& rstd, bool need_input, bool need_weight, bool need_bias) {
    ctx->set_materialize_grads(false);
    ctx->save_for_backward({grad, input, weight, bias, mean, rstd});
    const auto [x, w, b] = at::native_layer_norm_backward(
        grad, input, {kWidth}, mean, rstd, weight, bias, {need_input, need_weight, need_bias});
    variable_list outputs{x, w, b};
    variable_list unused;
    for (auto& out : outputs) {
      if (!out.defined()) {
        out = at::empty({0}, grad.options());
        unused.push_back(out);
      }
    }
    ctx->mark_non_differentiable(unused);
    return outputs;
  }

  static variable_list backward(AutogradContext* ctx, variable_list upstream) {
    const auto values = ctx->get_saved_variables();
    const auto& grad = values[0];
    const auto& input = values[1];
    const auto& weight = values[2];
    const auto& incoming = upstream[0];
    at::Tensor grad_result, input_result, weight_result;
    const bool supported = !at::GradMode::is_enabled() && input.is_cuda() &&
        !upstream[1].defined() && !upstream[2].defined() && dense_fp32(incoming) &&
        dense_fp32(grad) && dense_fp32(input) && dense_fp32(weight) &&
        dense_fp32(values[4]) && dense_fp32(values[5]) &&
        incoming.sizes() == input.sizes() && grad.sizes() == input.sizes() &&
        input.numel() > 0 && input.numel() <= std::numeric_limits<int32_t>::max();
    if (supported) {
      const auto flat = input.view({-1, kWidth});
      const auto flat_grad = grad.view_as(flat);
      const auto direction = incoming.view_as(flat);
      const auto rstd = values[5].view({-1, 1});
#ifdef E113_REVERSE_NORM_FUSE_ROWS
      if (flat.size(0) >= 32 && float4_aligned(flat) && float4_aligned(flat_grad) &&
          float4_aligned(direction) && float4_aligned(weight)) {
        const auto squared = rstd.pow(2);
        const auto cubed = rstd.pow(3);
        std::tie(input_result, grad_result, weight_result) = reduce_reverse_layer_norm_rows_cuda(
            flat, flat_grad, weight, direction, values[4], rstd, squared, cubed);
        row_fusion_calls.fetch_add(1, std::memory_order_relaxed);
        return {grad_result.view_as(grad), input_result.view_as(input), weight_result, {}, {}, {}, {}, {}, {}};
      }
#endif
      const auto centered = flat - values[4].view({-1, 1});
      const auto inverse_square = rstd.pow(2);
      const auto inverse_cube = rstd.pow(3);
      const auto weighted_grad = flat_grad * weight.view({1, kWidth});
      const auto centered_weighted_sum = (weighted_grad * centered).sum(1, true);
      const auto weighted_sum = weighted_grad.sum(1, true);
      const auto incoming_sum = direction.sum(1, true);
      const auto centered_incoming_sum = (direction * centered).sum(1, true);
      const auto correction = ((incoming_sum * weighted_sum) / kWidth)
          - (direction * weighted_grad).sum(1, true)
          + ((inverse_square * centered_weighted_sum) * centered_incoming_sum) * (3.0 / kWidth);
      std::tie(input_result, grad_result, weight_result) = finish_reverse_layer_norm_cuda(
          centered, flat_grad, weight, weighted_grad, direction, rstd, inverse_square, inverse_cube,
          weighted_sum, centered_weighted_sum, incoming_sum, centered_incoming_sum, correction);
      input_result = input_result.view_as(input);
      grad_result = grad_result.view_as(grad);
      weight_result = weight_result.view_as(weight);
    } else {
      auto result = native_double_backward(values, upstream);
      grad_result = result[0];
      input_result = result[1];
      weight_result = result[2];
    }
    return {grad_result, input_result, weight_result, {}, {}, {}, {}, {}, {}};
  }
};

class ReverseNorm : public torch::autograd::Function<ReverseNorm> {
 public:
  static at::Tensor forward(
      AutogradContext* ctx, const at::Tensor& input, const at::Tensor& weight,
      const at::Tensor& bias, double epsilon) {
    const auto [output, mean, rstd] = at::native_layer_norm(input, {kWidth}, weight, bias, epsilon);
    ctx->save_for_backward({input, weight, bias, mean, rstd});
    return output;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grads) {
    const auto values = ctx->get_saved_variables();
    const std::array<bool, 3> wanted{
        ctx->needs_input_grad(0), ctx->needs_input_grad(1), ctx->needs_input_grad(2)};
    if (at::GradMode::is_enabled()) {
      auto result = ReverseNormBackward::apply(
          grads[0], values[0], values[1], values[2], values[3], values[4],
          wanted[0], wanted[1], wanted[2]);
      for (size_t i = 0; i < wanted.size(); ++i) {
        if (!wanted[i]) result[i] = at::Tensor();
      }
      result.emplace_back();
      return result;
    }
#ifdef E113_REVERSE_NORM_TERMINAL_AFFINE
    if (supports_terminal_affine(grads[0], values, wanted)) {
      at::Tensor x;
      if (wanted[0]) {
        x = std::get<0>(at::native_layer_norm_backward(
            grads[0], values[0], {kWidth}, values[3], values[4], values[1], values[2], {true, false, false}));
      }
      auto [w, b] = terminal_affine(grads[0], values);
      terminal_affine_calls.fetch_add(1, std::memory_order_relaxed);
      return {x, w, b, {}};
    }
    terminal_native_calls.fetch_add(1, std::memory_order_relaxed);
#endif
    const auto [x, w, b] = at::native_layer_norm_backward(
        grads[0], values[0], {kWidth}, values[3], values[4], values[1], values[2], wanted);
    return {x, w, b, {}};
  }
};

at::Tensor train_reverse_norm(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias, double epsilon) {
  return ReverseNorm::apply(input, weight, bias, epsilon);
}
} // namespace

#if defined(E113_REVERSE_NORM_TERMINAL_AFFINE_SMALL_TAIL)
TORCH_LIBRARY(e113_reverse_norm_terminal_affine_tail, m) {
  m.def("layer_norm(Tensor input, Tensor weight, Tensor bias, float epsilon) -> Tensor");
  m.def("activation_count() -> int", TORCH_FN(row_fusion_count));
  m.def("terminal_affine_count() -> int", TORCH_FN(terminal_affine_count));
  m.def("terminal_native_count() -> int", TORCH_FN(terminal_native_count));
}

TORCH_LIBRARY_IMPL(e113_reverse_norm_terminal_affine_tail, CompositeImplicitAutograd, m) {
  m.impl("layer_norm", TORCH_FN(train_reverse_norm));
}
#elif defined(E113_REVERSE_NORM_TERMINAL_AFFINE)
TORCH_LIBRARY(e113_reverse_norm_terminal_affine, m) {
  m.def("layer_norm(Tensor input, Tensor weight, Tensor bias, float epsilon) -> Tensor");
  m.def("activation_count() -> int", TORCH_FN(row_fusion_count));
  m.def("terminal_affine_count() -> int", TORCH_FN(terminal_affine_count));
  m.def("terminal_native_count() -> int", TORCH_FN(terminal_native_count));
}

TORCH_LIBRARY_IMPL(e113_reverse_norm_terminal_affine, CompositeImplicitAutograd, m) {
  m.impl("layer_norm", TORCH_FN(train_reverse_norm));
}
#elif defined(E113_REVERSE_NORM_FUSE_ROWS)
TORCH_LIBRARY(e113_reverse_norm_rows, m) {
  m.def("layer_norm(Tensor input, Tensor weight, Tensor bias, float epsilon) -> Tensor");
  m.def("activation_count() -> int", TORCH_FN(row_fusion_count));
}

TORCH_LIBRARY_IMPL(e113_reverse_norm_rows, CompositeImplicitAutograd, m) {
  m.impl("layer_norm", TORCH_FN(train_reverse_norm));
}
#else
TORCH_LIBRARY(e113_reverse_norm, m) {
  m.def("layer_norm(Tensor input, Tensor weight, Tensor bias, float epsilon) -> Tensor");
}

TORCH_LIBRARY_IMPL(e113_reverse_norm, CompositeImplicitAutograd, m) {
  m.impl("layer_norm", TORCH_FN(train_reverse_norm));
}
#endif
