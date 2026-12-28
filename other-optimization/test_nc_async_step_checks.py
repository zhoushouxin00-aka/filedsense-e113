"""Unit tests for nc_async_step_checks AST guard rewriting and invariant enforcement."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
NATIVE = Path(os.environ.get("FIELDSENSE_TRAINING_SOURCE", Path(__file__).resolve().parents[1] / "source"))
sys.path[:0] = [
    str(ROOT / "other-optimization"),
    str(ROOT / "matrix20261202" / "harness"),
    str(NATIVE / "src"),
    str(NATIVE / "orb-models"),
]


class NcAsyncStepChecksCompileTests(unittest.TestCase):
    def test_bytecode_chain_preserves_co_firstlineno_and_installs_cleanly(self):
        import os

        os.environ["E113_SHARED_GRADIENT_NORM"] = "1"
        from orbv3_repro.training import trainer as trainer_module
        from orbv3_repro.training import valid_labels
        import batched_diagnostics
        import batched_metric_readback
        import bounded_clip_certificate
        import metric_sync
        import nc_async_step_checks
        import shared_gradient_norm
        import single_metric_collective
        import typed_gradient_norm

        batched_diagnostics.install(trainer_module)
        shared_gradient_norm.install(trainer_module, frozen_buffer_guard=batched_diagnostics.frozen_buffer_guard)
        batched_metric_readback.install(trainer_module)
        typed_gradient_norm.install()
        metric_sync.install(trainer_module)
        bounded_clip_certificate.install(trainer_module, conservative=False, host_counts=True, with_metric_sync=True)
        single_metric_collective.install(trainer_module, architecture="direct")
        counters = nc_async_step_checks.install(trainer_module)

        raw = inspect.unwrap(trainer_module.Trainer._train_step)
        self.assertEqual(raw.__code__.co_firstlineno, 792)
        self.assertEqual(raw.__code__.co_name, "_train_step")
        self.assertIn("_e113_nc_check_or_defer_loss", raw.__code__.co_names)
        self.assertTrue(getattr(valid_labels.counts_for_window.__wrapped__, "_e113_local_count_proof", False))
        self.assertEqual(counters["fast_steps"], 0)


if __name__ == "__main__":
    unittest.main()
