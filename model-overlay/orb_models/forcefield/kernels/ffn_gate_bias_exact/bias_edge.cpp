#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/generated/Functions.h>
#include <torch/library.h>

#include <array>
#include <atomic>
#include <vector>

#include "layout.h"

#ifdef E113_ENABLE_NC_GATE_DX
#include "../linear/edge_gate_dx_nc/bridge.h"
#endif

namespace {
using namespace e113_ffn_gate_bias_exact;
using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::Edge;
using torch::autograd::Node;
using torch::autograd::variable_list;
using torch::autograd::generated::AddmmBackward0;

enum Activity : size_t {
  PairedForward, FusedBackward, NativeBackward, OwnedBias, NativeBias, ActivityCount,
};
std::array<std::atomic<int64_t>, ActivityCount> activity{};

void record(Activity index) {
  activity[index].fetch_add(1, std::memory_order_relaxed);
}

std::vector<int64_t> counts() {
  std::vector<int64_t> result;
  for (const auto& count : activity) {
    result.push_back(count.load(std::memory_order_relaxed));
  }
  return result;
}

Tensor reference_gate(const Tensor& projected) {
  const auto parts = projected.chunk(2, -1);
  return parts[0] * parts[1].sigmoid();
}

Tensor reference_backward(const Tensor& projected, const Tensor& upstream) {
  const auto parts = projected.chunk(2, -1);
  const auto sigma = parts[1].sigmoid();
  return at::cat({upstream * sigma, at::sigmoid_backward(upstream * parts[0], sigma)}, -1);
}

class BiasReduction : public Node {
 public:
  BiasReduction(Edge next, const Tensor& result, bool paired)
      : paired_(paired) {
    add_next_edge(std::move(next));
    add_input_metadata(result);
  }

  variable_list apply(variable_list&& inputs) override {
    const auto& dp = inputs[0];
    if (!dp.defined()) {
      return {Tensor()};
    }
    TORCH_CHECK(dp.dim() == 2 && dp.size(1) == kWidth, "Expected the unreduced first Linear bias input");
    if (paired_ && !at::GradMode::is_enabled() && dp.is_cuda() &&
        dp.scalar_type() == at::kFloat && dp.is_contiguous() && dp.storage_offset() == kPackedOffset &&
        dp.storage().nbytes() == static_cast<size_t>((dp.numel() + kPackedOffset) * sizeof(float))) {
      using Finish = Tensor(const Tensor&);
      static const auto finish = c10::Dispatcher::singleton()
          .findSchemaOrThrow("e113_ffn_gate_bias_exact::finish", "").typed<Finish>();
      record(OwnedBias);
      return {finish.call(dp)};
    }
    if (paired_) {
      record(NativeBias);
    }
    return {dp.sum_to_size({kWidth})};
  }

 private:
  bool paired_;
};

class GateProducer : public torch::autograd::Function<GateProducer> {
 public:
  static Tensor forward(AutogradContext* ctx, const Tensor& projected, bool use_cuda, int64_t split) {
    ctx->save_for_backward({projected});
    ctx->saved_data["use_cuda"] = use_cuda;
    ctx->saved_data["split"] = split;
    if (!projected.is_cuda()) {
      return reference_gate(projected);
    }
    auto& dispatcher = c10::Dispatcher::singleton();
    using Predicate = bool(const Tensor&);
    using Gate = Tensor(const Tensor&);
    static const auto eligible =
        dispatcher.findSchemaOrThrow("e113_ffn_gate_bias_exact::eligible_projected", "").typed<Predicate>();
    if (use_cuda && eligible.call(projected)) {
      static const auto op = dispatcher.findSchemaOrThrow("e113_ffn_gate_bias_exact::forward", "").typed<Gate>();
      return op.call(projected);
    }
    static const auto legacy =
        dispatcher.findSchemaOrThrow("e113_ffn_gate_bias_exact::incumbent_forward", "").typed<Gate>();
    return legacy.call(projected);
  }

  static variable_list backward(AutogradContext* ctx, variable_list gradients) {
    const auto saved = ctx->get_saved_variables();
    const auto& projected = saved[0];
    const auto& upstream = gradients[0];
    if (!projected.is_cuda()) {
      return {reference_backward(projected, upstream), Tensor(), Tensor()};
    }
    auto& dispatcher = c10::Dispatcher::singleton();
    using Predicate = bool(const Tensor&, const Tensor&);
    static const auto eligible =
        dispatcher.findSchemaOrThrow("e113_ffn_gate_bias_exact::eligible", "").typed<Predicate>();
    if (!at::GradMode::is_enabled() && ctx->saved_data["use_cuda"].toBool() &&
        eligible.call(projected, upstream)) {
      using Stage = Tensor(const Tensor&, const Tensor&, int64_t);
      static const auto stage =
          dispatcher.findSchemaOrThrow("e113_ffn_gate_bias_exact::stage", "").typed<Stage>();
      record(FusedBackward);
      return {stage.call(projected, upstream, ctx->saved_data["split"].toInt()), Tensor(), Tensor()};
    }
    // The Python probe binds this to the current Triton gate's actual VJP and
    // higher-order graph. The ordinary fused path performs no Python callback.
    using Legacy = Tensor(const Tensor&, const Tensor&);
    static const auto incumbent =
        dispatcher.findSchemaOrThrow("e113_ffn_gate_bias_exact::incumbent_backward", "").typed<Legacy>();
    if (ctx->saved_data["use_cuda"].toBool()) {
      record(NativeBackward);
    }
    return {incumbent.call(projected, upstream), Tensor(), Tensor()};
  }
};

Tensor linear_gate(const Tensor& input, const Tensor& weight, const Tensor& bias, bool use_cuda, int64_t split) {
  auto projected = at::linear(input, weight, bias);
  TORCH_CHECK(projected.dim() == 2 && projected.size(1) == kWidth, "Expected an exclusive NC edge gate producer");
  const auto addmm = std::dynamic_pointer_cast<AddmmBackward0>(projected.grad_fn());
  bool paired = false;
  if (addmm && bias.requires_grad() && addmm->next_edges().size() == 3 && addmm->next_edge(0).is_valid()) {
    auto reduction = std::make_shared<BiasReduction>(addmm->next_edge(0), projected, use_cuda);
    addmm->set_next_edge(0, Edge(std::move(reduction), 0));
    paired = use_cuda;
    if (paired) {
      record(PairedForward);
    }
  }
  return GateProducer::apply(projected, paired, split);
}

#ifdef E113_ENABLE_NC_GATE_DX
Tensor linear_gate_out(const Tensor& input, const Tensor& w1, const Tensor& b1,
                       const Tensor& w2, const Tensor& b2, int64_t variant) {
  TORCH_CHECK(0 <= variant && variant <= 2, "Unknown NC edge gate dX mode");
  auto hidden = linear_gate(input, w1, b1, true, 1);
  return e113_edge_gate_dx_nc::linear<torch::autograd::CppNode<GateProducer>>(
      hidden, w2, b2, static_cast<e113_edge_gate_dx_nc::Mode>(variant));
}
#endif
}  // namespace

TORCH_LIBRARY(e113_ffn_gate_bias_exact, library) {
  library.def("linear_gate(Tensor input, Tensor weight, Tensor bias, bool use_cuda=False, int split=1) -> Tensor");
  library.def("incumbent_forward(Tensor projected) -> Tensor");
  library.def("incumbent_backward(Tensor projected, Tensor upstream) -> Tensor");
  library.def("counts() -> int[]", TORCH_FN(counts));
#ifdef E113_ENABLE_NC_GATE_DX
  library.def("linear_gate_out(Tensor input, Tensor w1, Tensor b1, Tensor w2, Tensor b2, int variant) -> Tensor");
  library.def("configure_gate_dx(str path, int device, int[] rows) -> ()", &e113_edge_gate_dx_nc::configure);
  library.def("gate_dx_counts() -> int[]", &e113_edge_gate_dx_nc::route_counts);
#endif
}

TORCH_LIBRARY_IMPL(e113_ffn_gate_bias_exact, CompositeImplicitAutograd, library) {
  library.impl("linear_gate", TORCH_FN(linear_gate));
#ifdef E113_ENABLE_NC_GATE_DX
  library.impl("linear_gate_out", TORCH_FN(linear_gate_out));
#endif
}
