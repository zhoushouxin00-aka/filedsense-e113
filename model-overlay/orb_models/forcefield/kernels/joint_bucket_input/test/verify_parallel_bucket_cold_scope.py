"""Verify the pinned native Trainer, scheduler startup and replay trial on CPU."""

from contextlib import ExitStack, redirect_stdout
from contextvars import ContextVar
import importlib.util
from inspect import signature
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[6]
NATIVE = Path(os.environ.get("FIELDSENSE_TRAINING_SOURCE", Path(__file__).resolve().parents[6] / "source"))
sys.path[:0] = [str(ROOT / "other-optimization"), str(NATIVE / "src"), str(NATIVE / "orb-models")]

from orb_models import forcefield

forcefield.__path__.insert(0, str(ROOT / "model-overlay/orb_models/forcefield"))

from orb_models.forcefield.base import AtomGraphs, ModelOutput
from orb_models.forcefield.kernels import shape_routes
from orb_models.forcefield.local_recipe_processor import LocalAttention
from orbv3_repro.training import trainer as native
from cold_bucket_scope import ColdScope, MODES, PRESETS, TRIAL, TRIALS, configure
import parallel_attention_buckets as scheduler


def batch(dtype=torch.float32):
    args = dict.fromkeys(signature(AtomGraphs).parameters)
    args.update(n_node=torch.tensor([2]), n_edge=torch.tensor([0]),
                node_features={"positions": torch.ones((2, 3), dtype=dtype)})
    return AtomGraphs(**args)


class TinyModel(torch.nn.Module):
    def __init__(self, active):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.tensor(2.0))
        self.active = active
        self.seen = []
        self.fail_output = False
        self.raise_during_forward = False

    def forward(self, graph):
        self.seen.append((self.active.get(), graph))
        if self.raise_during_forward:
            raise RuntimeError("model failure")
        loss = (self.parameter * graph.node_features["positions"]).sum().square()
        if self.fail_output:
            loss = loss.to(torch.bfloat16)
        return ModelOutput(loss, {"loss": loss})


class CPUTrainer(native.Trainer):
    def __init__(self, active, accumulation):
        self.model = TinyModel(active)
        self.optimizer = torch.optim.AdamW(self.model.parameters())
        self.ema_model = None
        self.scheduler = None
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.distributed = SimpleNamespace(
            enabled=False, device=torch.device("cpu"), rank=0, world_size=1, is_primary=False,
            reduce_metrics=lambda sums, counts, **kwargs: {key: value / counts[key] for key, value in sums.items()},
        )
        self.config = {"model": {}}
        self.runtime = SimpleNamespace(
            gradient_accumulation_steps=accumulation, amp_dtype="none", logical_force_group_size=0,
            profile_performance=False, pet_physical_merge_factor=1, verify_distributed_invariants=False,
            gradient_clip_norm=1.0,
        )
        self.provenance = {}
        self.state = native.TrainerState()
        self._strict_fp32_first_step_checked = False


class ColdScopeTests(unittest.TestCase):
    def setUp(self):
        self.active = ContextVar("test_cold_scope", default=False)
        self.records = []
        self.enterContext(patch.object(native, "verify_fp32_tensors_across_ranks", native.verify_fp32_tensors_across_ranks))
        # Keep the actual pinned Trainer and tensor gate. The eight-GPU startup
        # contract is the only stand-in in this CPU fixture.
        self.enterContext(patch("cold_bucket_scope.precision_ready"))

    def make_scope(self, phase):
        return ColdScope(native, self.active, phase, lambda *row, **kw: self.records.append((row, kw)))

    def compare_native_bits(self, phase, accumulation, previous_step):
        original = native.Trainer._train_step
        a, b = CPUTrainer(self.active, accumulation), CPUTrainer(self.active, accumulation)
        a.state.global_step = b.state.global_step = previous_step
        prepared = [batch() for _ in range(accumulation)]
        control = original(a, prepared[:])
        candidate = self.make_scope(phase).run(b, original, (prepared[:],), {})
        self.assertEqual(control, candidate)
        self.assertTrue(torch.equal(a.model.parameter.detach().view(torch.int32),
                                    b.model.parameter.detach().view(torch.int32)))
        self.assertTrue(torch.equal(a.model.parameter.grad.view(torch.int32), b.model.parameter.grad.view(torch.int32)))
        self.assertEqual([enabled for enabled, _ in a.model.seen], [False] * accumulation)
        self.assertEqual([enabled for enabled, _ in b.model.seen], [True] * accumulation)
        self.assertEqual([kw["context"] for _, kw in self.records], [(i, accumulation) for i in range(accumulation)])
        self.assertEqual(a.provenance["precision"]["first_step_tensor_gates"],
                         b.provenance["precision"]["first_step_tensor_gates"])
        self.assertNotIn("forward", vars(b.model))
        self.assertFalse(self.active.get())

    def test_fresh_nc_uses_only_one_verified_actual_microbatch(self):
        self.compare_native_bits("nc", 1, 0)

    def test_restored_cursor_style_c_independently_consumes_both_microbatches(self):
        self.compare_native_bits("c", 2, 73)

    def test_native_bad_batch_never_enables_forward(self):
        trainer = CPUTrainer(self.active, 1)
        with self.assertRaisesRegex(RuntimeError, "has dtype torch.bfloat16"):
            self.make_scope("nc").run(trainer, native.Trainer._train_step, ([batch(torch.bfloat16)],), {})
        self.assertFalse(trainer.model.seen)
        self.assertFalse(trainer._strict_fp32_first_step_checked)
        self.assertFalse(self.active.get())

    def test_lookalike_replaced_by_a_pre_hook_cannot_claim_the_ticket(self):
        trainer = CPUTrainer(self.active, 1)
        trainer.model.register_forward_pre_hook(lambda _module, _args: (batch(),))
        with self.assertRaisesRegex(RuntimeError, "same prepared microbatch"):
            self.make_scope("nc").run(trainer, native.Trainer._train_step, ([batch()],), {})
        self.assertFalse(trainer.model.seen)
        self.assertNotIn("forward", vars(trainer.model))
        self.assertFalse(self.active.get())

    def test_native_output_gate_and_model_exceptions_keep_flag_false(self):
        trainer = CPUTrainer(self.active, 1)
        cold = self.make_scope("nc")
        trainer.model.fail_output = True
        with self.assertRaisesRegex(RuntimeError, "output and loss"):
            cold.run(trainer, native.Trainer._train_step, ([batch()],), {})
        self.assertFalse(trainer._strict_fp32_first_step_checked)
        self.assertFalse(self.active.get())
        trainer.model.fail_output = False
        trainer.model.raise_during_forward = True
        with self.assertRaisesRegex(RuntimeError, "^model failure$"):
            cold.run(trainer, native.Trainer._train_step, ([batch()],), {})
        self.assertFalse(trainer._strict_fp32_first_step_checked)
        self.assertFalse(self.active.get())
        self.assertNotIn("forward", vars(trainer.model))

    def test_non_native_lookalike_gate_and_forward_cannot_claim_ticket(self):
        trainer = CPUTrainer(self.active, 1)
        cold = self.make_scope("nc")
        original = trainer._prepare_batch

        def prepare(raw):
            native.verify_fp32_tensors_across_ranks(raw, label="first training microbatch 0 batch",
                                                   distributed=trainer.distributed)
            trainer.model(raw)
            return original(raw)

        trainer._prepare_batch = prepare
        cold.run(trainer, native.Trainer._train_step, ([batch()],), {})
        self.assertEqual([enabled for enabled, _ in trainer.model.seen], [False, True])

    def test_native_optimizer_state_gate_is_still_authoritative(self):
        trainer = CPUTrainer(self.active, 1)

        def contaminate(optimizer, *args):
            optimizer.state[trainer.model.parameter]["science_test"] = torch.ones((), dtype=torch.bfloat16)

        trainer.optimizer.register_step_post_hook(contaminate)
        with self.assertRaisesRegex(RuntimeError, "first optimizer and EMA state"):
            self.make_scope("nc").run(trainer, native.Trainer._train_step, ([batch()],), {})
        self.assertFalse(trainer._strict_fp32_first_step_checked)
        self.assertFalse(self.active.get())


class SchedulerColdEntryTests(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        self.stack.enter_context(patch.object(native, "verify_fp32_tensors_across_ranks",
                                             native.verify_fp32_tensors_across_ranks))
        self.original_step = native.Trainer._train_step
        self.stack.enter_context(patch.object(native.Trainer, "_train_step", self.original_step))
        self.stack.enter_context(patch.object(LocalAttention, "forward", LocalAttention.forward))
        self.stack.enter_context(patch.object(scheduler.atexit, "register", side_effect=lambda fn: fn))
        self.stack.enter_context(patch.object(scheduler, "_scheduled_forward", side_effect=lambda fn, **kw: fn))
        self.stack.enter_context(patch.object(scheduler, "_configure_edge_readout", return_value=(None, None)))
        self.stack.enter_context(patch.object(scheduler, "_configure_c_input_adjoint", return_value=(None, None)))
        self.stack.enter_context(patch("orb_models.forcefield.kernels.joint_bucket_input.hook.configure_joint_bucket_inputs",
                                       return_value=(None, {})))
        self.stack.enter_context(patch("cold_bucket_scope.precision_ready"))
        self.records, self.scopes = [], []
        self.stack.enter_context(patch.object(shape_routes, "record", side_effect=lambda *args, **kw: self.records.append((args, kw))))

        def capture(*args, **kwargs):
            scope = configure(*args, **kwargs)
            self.scopes.append(scope)
            return scope

        self.stack.enter_context(patch("cold_bucket_scope.configure", side_effect=capture))

    def install(self, phase, **extra):
        flags = dict.fromkeys(TRIALS[phase], "1")
        config = {TRIAL: phase, "E113_OTHER_EXPERIMENT": PRESETS[phase], "FIELDSENSE_E113_KERNEL_MODE": MODES[phase],
                  "E113_FIXED_BALANCE": "t16-t17-full-epoch", **flags, **extra}
        self.stack.enter_context(patch.dict(os.environ, config, clear=True))
        if phase == "nc":
            scheduler.install(native, architecture="direct", pack_inputs=object(), edge_readout=True,
                              joint_input_pack=True, final_center=True)
        else:
            scheduler.install(native, architecture="conservative", c_input_adjoint=True)

    def run_step(self, phase, waves, previous):
        self.install(phase)
        scope, = self.scopes
        model_config = {"architecture": "direct" if phase == "nc" else "conservative", "pet_local_sequence": "SFR-DFR",
                        "pet_attention_layout": "bucket32", "pet_attention_kernel": "sdpa" if phase == "nc" else "math"}
        a, b = (CPUTrainer(scope.active, waves) for _ in range(2))
        a.state.global_step = b.state.global_step = previous
        b.config["model"] = model_config
        batches = [batch() for _ in range(waves)]
        self.assertEqual(self.original_step(a, batches), b._train_step(batches))
        self.assertEqual(a.provenance["precision"]["first_step_tensor_gates"],
                         b.provenance["precision"]["first_step_tensor_gates"])
        self.assertTrue(torch.equal(a.model.parameter.detach().view(torch.int32), b.model.parameter.detach().view(torch.int32)))
        self.assertTrue(torch.equal(a.model.parameter.grad.view(torch.int32), b.model.parameter.grad.view(torch.int32)))
        self.assertEqual([eligible for eligible, _ in b.model.seen], [True] * waves)
        self.assertEqual([kw["context"] for _, kw in self.records], [(i, waves) for i in range(waves)])
        self.assertTrue(b._strict_fp32_first_step_checked)
        self.assertFalse(scope.active.get())
        self.assertNotIn("forward", vars(b.model))
        b._train_step(batches)
        self.assertEqual(len(self.records), waves)

    def test_normal_nc_scheduler_uses_pinned_cold_microbatch(self):
        self.run_step("nc", 1, 0)

    def test_normal_c_scheduler_uses_both_verified_microbatches_after_restore(self):
        self.run_step("c", 2, 73)

    def test_guard_rejects_unknown_candidate_flag(self):
        with self.assertRaisesRegex(ValueError, "sealed NC and C R8 candidate graphs"):
            self.install("nc", E113_NC_TRY_JOINT_CENTER_VIEW="1")
        self.assertFalse(self.scopes)
        self.assertIs(native.Trainer._train_step, self.original_step)


class ReplayColdTrialTests(unittest.TestCase):
    def test_both_phases_are_separately_forwarded_and_recorded_for_resume(self):
        source = ROOT / "full-omat24/replay.py"
        self.enterContext(patch.object(sys, "path", [str(source.parent), *sys.path]))
        spec = importlib.util.spec_from_file_location("cold_entry_replay", source)
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        tmp = Path(self.enterContext(TemporaryDirectory()))
        manifest = {"fingerprint": "test-inventory"}
        handoff = SimpleNamespace(write_json=lambda path, value: path.write_text(json.dumps(value)))

        def schedule(path, config, handoff, *, reuse=False):
            return {"optimizer_steps": 1, "tail_wave_sizes": [], "structures_per_rank": 128, "accumulation": 1}

        def select_shards(manifest, scope, split):
            return [{"sample_count": replay.TRAIN_COUNT if split == "train" else replay.VALIDATION_COUNT}]

        output = tmp / "output"
        output.mkdir()
        base = [str(source), "--output", str(output), "--layout", str(tmp / "layout"), "--resume"]
        args = base + ["--kernel-trial", "nc-bucket-cold-dispatch", "--kernel-trial", "c-bucket-cold-dispatch",
                       "--kernel-trial", "c-rms-input-vjp"]
        for phase in ("nc", "c"):
            directory = tmp / "layout" / phase
            directory.mkdir(parents=True)
            (directory / "receipt.json").write_text('{"ranks_sha256":"test"}')
        with (
            patch.object(sys, "argv", args), redirect_stdout(io.StringIO()),
            patch("orbv3_repro.data.omat24_manifest.select_shards", side_effect=select_shards),
            patch.object(replay, "load_handoff", return_value=handoff),
            patch.object(replay, "stage_frozen_source", return_value=NATIVE),
            patch.object(replay, "build_manifest", return_value=manifest),
            patch.object(replay, "validate_config", side_effect=schedule),
            patch.object(replay, "read_layout"), patch.object(replay, "check_training_host"),
            patch.object(replay, "environment", return_value={"E113_OTHER_EXPERIMENT": "test", "E113_FIXED_BALANCE": "test"}),
            patch.object(replay, "run_phase") as run,
            patch.object(replay, "final_nc_parent", return_value={"checkpoint": "parent.pt", "sha256": "test"}),
        ):
            replay.main()
            with patch.object(sys, "argv", base), self.assertRaisesRegex(ValueError, "different replay metadata"):
                replay.main()
        expected = {"nc": {TRIAL: "nc"}, "c": {TRIAL: "c", "E113_TRY_C_RMS_INPUT_VJP": "1"}}
        self.assertEqual(json.loads((output / "replay.json").read_text())["kernel_trials"], expected)
        self.assertEqual({call.args[0]: call.kwargs["trial_env"] for call in run.call_args_list}, expected)


if __name__ == "__main__":
    unittest.main()
