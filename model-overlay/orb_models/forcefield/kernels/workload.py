"""Record actual model shapes and selected tensors on separate training replays."""

from collections import Counter
from contextvars import ContextVar
from functools import partial, wraps
import json
import os
from pathlib import Path

import torch


class Workload:
    def __init__(self, directory, rank, qkv_targets=(), attention_targets=()):
        self.directory = directory
        self.rank = rank
        self.step = ContextVar("e113_kernel_workload_step", default=0)
        self.shapes = Counter()
        self.samples = []
        self.sampled = set()
        self.qkv_targets = frozenset(qkv_targets)
        self.attention_targets = frozenset(attention_targets)

    def _capture(self, name, tensors, scalars):
        # Two full, independently balanced microbatches per phase. Sample only
        # one layer for each operator/feature width in each per-rank replay.
        step = self.step.get()
        qkv = name == "c_qkv_replay"
        targeted_attention = name == "c_manual_attention" and bool(self.attention_targets)
        x = tensors[0]
        if qkv:
            rows = x.numel() // x.size(-1)
            if (self.rank, step, rows) not in self.qkv_targets:
                return None
        elif targeted_attention:
            if (self.rank, step, x.size(0), x.size(-2)) not in self.attention_targets:
                return None
        elif (self.rank, step) not in {(0, 8), (5, 26)} or name == "attention_deltas":
            return None
        layout = f"d{x.size(-1)}"
        if name == "rms_norm":
            layout += f"-nd{x.ndim}"
        if name == "linear":
            layout += f"-out{tensors[1].size(0)}"
        if name == "attention_pack":
            layout += f"-w{scalars[0]}"
        if name in {"c_manual_attention", "nc_sdpa"}:
            layout += f"-w{x.size(-2)}"
        if targeted_attention:
            layout += f"-b{x.size(0)}"
        if qkv:
            layout += f"-rows{rows}-w{x.size(-2)}"
            key = (step, name, rows)
        else:
            key = (step, name, layout)
        if key in self.sampled:
            return None
        self.sampled.add(key)
        record = dict(operator=name, rank=self.rank, step=step, scalars=scalars,
                      input_strides=[tensor.stride() for tensor in tensors],
                      inputs=[tensor.detach().to("cpu", copy=True) for tensor in tensors],
                      gradients={}, layout=layout)
        self.samples.append(record)
        return record

    def _record_gradient(self, record, name, tensor, *, capture_second=False):
        if not tensor.requires_grad:
            return

        def record_gradient(value):
            values = record["gradients"].setdefault(name, [])
            if len(values) < 2:
                creates_graph = torch.is_grad_enabled()
                values.append(dict(stride=value.stride(), creates_graph=creates_graph,
                                   value=value.detach().to("cpu", copy=True)))
                if capture_second and creates_graph and value.requires_grad:
                    def record_direction(direction):
                        directions = record.setdefault("second_directions", {}).setdefault(name, [])
                        if len(directions) < 2:
                            directions.append(dict(stride=direction.stride(),
                                                   value=direction.detach().to("cpu", copy=True)))

                    value.register_hook(record_direction)

        tensor.register_hook(record_gradient)

    def run(self, name, operation, tensors, scalars=()):
        result = operation(*tensors, *scalars)
        self.observe(name, tensors, scalars, result)
        return result

    def observe(self, name, tensors, scalars, result, *, gradient_inputs=None,
                gradient_output="output", capture_second=False):
        step = self.step.get()
        sample = None
        if step >= 8:
            shapes = tuple((tuple(t.shape), t.stride(), str(t.dtype)) for t in tensors)
            self.shapes[step, name, shapes, scalars] += 1
            sample = self._capture(name, tensors, scalars)
        if sample is not None:
            if gradient_inputs is None:
                gradient_inputs = (0, 1) if name == "attention_pack" else (0,)
            for index in gradient_inputs:
                self._record_gradient(sample, f"input_{index}", tensors[index], capture_second=capture_second)
            self._record_gradient(sample, gradient_output, result)
        return sample

    def flush_samples(self):
        for record in self.samples:
            filename = f"kernel-sample-{record['operator']}-r{self.rank}-s{record['step']}-{record['layout']}.pt"
            torch.save(record, self.directory / filename)
        self.samples.clear()

    def flush_manifest(self):
        filename = self.directory / f"kernel-shapes-rank-{self.rank}.jsonl"
        with filename.open("w") as stream:
            for (step, name, inputs, scalars), count in sorted(self.shapes.items(), key=lambda entry: repr(entry[0])):
                row = dict(step=step, operator=name, inputs=inputs, scalars=scalars, calls=count)
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def _install_layer_collection(trainer, workload):
    rms_widths = {(256,), (1024,)}
    linear_shapes = {(4096, 1024), (1024, 2048), (1024, 256), (256, 512), (512, 512), (768, 256)}
    lists = {"rms_norm": 0, "linear": 0}

    def rms_hook(layer, inputs, output):
        workload.observe("rms_norm", (*inputs, layer.weight), (layer.eps,), output)

    def linear_hook(layer, inputs, output):
        parameters = (layer.weight,) if layer.bias is None else (layer.weight, layer.bias)
        workload.observe("linear", (*inputs, *parameters), (), output)

    for name, layer in trainer.model.named_modules():
        if ".macros." not in name:
            continue
        if type(layer) is torch.nn.RMSNorm and layer.normalized_shape in rms_widths and layer.weight is not None:
            layer.register_forward_hook(rms_hook)
            lists["rms_norm"] += 1
        elif type(layer) is torch.nn.Linear and tuple(layer.weight.shape) in linear_shapes:
            layer.register_forward_hook(linear_hook)
            lists["linear"] += 1
    if not all(lists.values()):
        raise ValueError(f"Expected both RMSNorm and linear layers in the E113 processor: {lists}")


def _install_qkv_collection(trainer, workload):
    from orb_models.forcefield._pet_transformer import AttentionBlock

    invocations = Counter()

    def observe(module, inputs, output, *, layer_name):
        step = workload.step.get()
        key = step, layer_name
        invocations[key] += 1
        record = workload.observe("c_qkv_replay", (inputs[0], module.weight, module.bias), (layer_name,), output)
        if record is not None:
            record["layer"] = layer_name
            record["invocation_within_step"] = invocations[key]

    for name, module in trainer.model.named_modules():
        if (".macros." in name and type(module) is AttentionBlock
                and module.input_linear.weight.shape == (768, 256)):
            module.input_linear.register_forward_hook(partial(observe, layer_name=name))


def install_collection(trainer_module, *, capture_layers=False, capture_qkv=False, attention_targets=()):
    import atexit

    directory = Path(os.environ["FIELDSENSE_PROFILE_PATH"])
    rank = int(os.environ["RANK"])
    owner = os.getpid()
    qkv_targets = ()
    if capture_qkv:
        plan = json.loads(Path(os.environ["FIELDSENSE_E113_COLLECT_QKV_PLAN"]).read_text())
        qkv_targets = [(entry["rank"], entry["step"], entry["rows"]) for entry in plan["targets"]]
    workload = Workload(directory, rank, qkv_targets, attention_targets)
    original = trainer_module.Trainer._train_step
    original_init = trainer_module.Trainer.__init__

    @atexit.register
    def write_shapes():
        if os.getpid() == owner:
            workload.flush_manifest()

    @wraps(original)
    def train_step(self, *args, **kwargs):
        token = workload.step.set(self.state.global_step + 1)
        try:
            result = original(self, *args, **kwargs)
            workload.flush_samples()
            return result
        finally:
            workload.step.reset(token)

    trainer_module.Trainer._train_step = train_step
    if capture_layers or capture_qkv:
        @wraps(original_init)
        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if capture_layers:
                _install_layer_collection(self, workload)
            if capture_qkv:
                _install_qkv_collection(self, workload)

        trainer_module.Trainer.__init__ = init
    return workload
