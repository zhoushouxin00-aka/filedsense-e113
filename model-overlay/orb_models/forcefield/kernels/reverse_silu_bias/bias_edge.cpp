#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/generated/Functions.h>
#include <torch/library.h>

#include <atomic>

#include "layout.h"

namespace {
using namespace e113_reverse_silu_bias_layout;
using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::Edge;
using torch::autograd::Node;
using torch::autograd::variable_list;
using torch::autograd::generated::AddmmBackward0;

struct Activity {
  std::atomic<int64_t> b1_launched{0};
  std::atomic<int64_t> b1_native_upstream{0};
  std::atomic<int64_t> b1_native_higher{0};
  std::atomic<int64_t> bias_owned{0};
  std::atomic<int64_t> bias_native{0};
  std::atomic<int64_t> f_native_addmm{0};
};

Activity activity;

void count(std::atomic<int64_t>& value) {
  value.fetch_add(1, std::memory_order_relaxed);
}

std::vector<int64_t> counts() {
  return {activity.b1_launched.load(std::memory_order_relaxed),
          activity.b1_native_upstream.load(std::memory_order_relaxed),
          activity.b1_native_higher.load(std::memory_order_relaxed),
          activity.bias_owned.load(std::memory_order_relaxed),
          activity.bias_native.load(std::memory_order_relaxed),
          activity.f_native_addmm.load(std::memory_order_relaxed)};
}

bool has_bias_payload(const Tensor& dy) {
  return dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.dim() == 2 &&
      dy.size(1) == kWidth && dy.is_contiguous() && dy.storage_offset() == kOffset &&
      dy.storage().nbytes() == static_cast<size_t>((dy.numel() + kOffset) * sizeof(float));
}

class BiasReduction : public Node {
 public:
  BiasReduction(Edge next, const Tensor& result, int64_t columns, bool fused_pair)
      : columns_(columns), fused_pair_(fused_pair) {
    add_next_edge(std::move(next));
    add_input_metadata(result);
  }

  variable_list apply(variable_list&& inputs) override {
    if (!inputs[0].defined()) {
      return {Tensor()};
    }
    const auto& dy = inputs[0];
    TORCH_CHECK(dy.dim() == 2 && dy.size(1) == columns_,
                "Expected unreduced native addmm bias input");
    // Only our exclusive SiLU producer emits this storage prefix.
    if (fused_pair_ && !at::GradMode::is_enabled() && has_bias_payload(dy)) {
#ifdef E113_REVERSE_SILU_BIAS_OWNED
      using Finish = Tensor(const Tensor&);
      static const auto finish = c10::Dispatcher::singleton()
          .findSchemaOrThrow("e113_reverse_silu_bias_owned::finish", "").typed<Finish>();
      auto owned = finish.call(dy);
#else
      // AccumulateGrad may retain its input as the parameter's gradient.
      // Copy only the bias so it cannot pin the full dy allocation.
      auto owned = dy.as_strided({columns_}, {1}, 0).clone();
#endif
      count(activity.bias_owned);
      return {std::move(owned)};
    }
    if (fused_pair_) {
      count(activity.bias_native);
    }
    return {dy.sum_to_size({columns_})};
  }

 private:
  int64_t columns_;
  bool fused_pair_;
};

std::shared_ptr<AddmmBackward0> editable_addmm(
    const Tensor& input, const Tensor& bias, const Tensor& result) {
  if (input.dim() != 2 || bias.dim() != 1 || !bias.requires_grad()) {
    return nullptr;
  }
  auto node = std::dynamic_pointer_cast<AddmmBackward0>(result.grad_fn());
  if (!node || node->next_edges().size() != 3 || !node->next_edge(0).is_valid()) {
    return nullptr;
  }
  return node;
}

Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
  auto result = at::linear(input, weight, bias);
  if (const auto node = editable_addmm(input, bias, result)) {
    auto reduction = std::make_shared<BiasReduction>(node->next_edge(0), result, bias.numel(), false);
    node->set_next_edge(0, Edge(std::move(reduction), 0));
  }
  return result;
}

class SiLUProducer : public torch::autograd::Function<SiLUProducer> {
 public:
  static Tensor forward(AutogradContext* ctx, const Tensor& preactivation, bool use_cuda_kernel) {
    ctx->save_for_backward({preactivation});
    ctx->saved_data["use_cuda_kernel"] = use_cuda_kernel;
    return at::silu(preactivation);
  }

  static variable_list backward(AutogradContext* ctx, variable_list gradients) {
    const auto saved = ctx->get_saved_variables();
    const auto& preactivation = saved[0];
    const auto& grad = gradients[0];
    const bool use_cuda_kernel = ctx->saved_data["use_cuda_kernel"].toBool();

    if (at::GradMode::is_enabled()) {
      if (use_cuda_kernel) {
        count(activity.b1_native_higher);
      }
      // Match the pinned infinitely differentiable SiLU decomposition.
      const auto sigmoid = preactivation.sigmoid();
      return {grad * sigmoid * (1.0 + preactivation * (1.0 - sigmoid)), Tensor()};
    }
    if (preactivation.is_cuda() && use_cuda_kernel) {
#ifdef E113_REVERSE_SILU_BIAS_OWNED
      using Stage = Tensor(const Tensor&, const Tensor&);
      static const auto op = c10::Dispatcher::singleton()
          .findSchemaOrThrow("e113_reverse_silu_bias_owned::stage", "")
          .typed<Stage>();
      auto dy = op.call(grad, preactivation);
#else
      using Backward = std::tuple<Tensor, Tensor>(const Tensor&, const Tensor&);
      static const auto op = c10::Dispatcher::singleton()
          .findSchemaOrThrow("e113_reverse_silu_bias::backward", "")
          .typed<Backward>();
      auto result = op.call(grad, preactivation);
      auto& dy = std::get<0>(result);
#endif
      count(has_bias_payload(dy) ? activity.b1_launched : activity.b1_native_upstream);
      return {std::move(dy), Tensor()};
    }
    return {at::silu_backward(grad, preactivation), Tensor()};
  }
};

Tensor linear_silu(
    const Tensor& input, const Tensor& weight, const Tensor& bias, bool use_cuda_kernel) {
  auto preactivation = at::linear(input, weight, bias);
  const auto node = editable_addmm(input, bias, preactivation);
  if (!node) {
    if (use_cuda_kernel) {
      count(activity.f_native_addmm);
    }
    return at::silu(preactivation);
  }
  auto reduction = std::make_shared<BiasReduction>(
      node->next_edge(0), preactivation, bias.numel(), use_cuda_kernel);
  node->set_next_edge(0, Edge(std::move(reduction), 0));
  return SiLUProducer::apply(preactivation, use_cuda_kernel);
}
}  // namespace

namespace {
void schemas(torch::Library& library) {
  library.def("linear(Tensor input, Tensor weight, Tensor bias) -> Tensor");
  library.def("linear_silu(Tensor input, Tensor weight, Tensor bias, bool use_cuda_kernel=False) -> Tensor");
  library.def("counts() -> int[]", TORCH_FN(counts));
}

void implementation(torch::Library& library) {
  library.impl("linear", TORCH_FN(linear));
  library.impl("linear_silu", TORCH_FN(linear_silu));
}
} // namespace

#ifdef E113_REVERSE_SILU_BIAS_OWNED
TORCH_LIBRARY(e113_reverse_silu_bias_owned, library) { schemas(library); }
TORCH_LIBRARY_IMPL(e113_reverse_silu_bias_owned, CompositeImplicitAutograd, library) { implementation(library); }
#else
TORCH_LIBRARY(e113_reverse_silu_bias, library) { schemas(library); }
TORCH_LIBRARY_IMPL(e113_reverse_silu_bias, CompositeImplicitAutograd, library) { implementation(library); }
#endif
