# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_DIR = Path(__file__).resolve().parents[4] / "benchmarks/hisparse"
with patch.dict("sys.modules", benchmark_glm52=SimpleNamespace(**runpy.run_path(str(_DIR / "benchmark_glm52.py")))):
    _SCRIPT = runpy.run_path(str(_DIR / "benchmark_send_mode.py"))
difference = _SCRIPT["difference"]
run_window = _SCRIPT["run_window"]


class TestSendMode(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(mode="layerwise", warmup_steps=2, batch=2, output_len=7, diagnose=False)
        warmup = [1, 2, 3, 4, 5, 20]
        self.record = [6, 7, 8, 9, 10, 7]
        self.before = {"7": dict(worker=(4, 20, 1), device=(4, 17, 3), histories={2: warmup})}
        self.after = {"7": dict(worker=(5, 27, 1), device=(6, 22, 6), histories={2: warmup + self.record})}

    def window(self, change_step=None):
        model = Mock()
        engine = model.llm_engine
        # The second request starts one step later, then each produces seven tokens.
        outputs = [
            [
                SimpleNamespace(request_id=f"send-{i}", outputs=[SimpleNamespace(token_ids=[i] * n)], finished=n == 7)
                for i, n in enumerate((step, step - 1))
                if 1 <= n <= 7
            ]
            for step in range(1, 9)
        ]
        if change_step is not None:
            change_step(outputs[4])
        engine.step.side_effect = outputs
        engine.has_unfinished_requests.side_effect = lambda: engine.step.call_count < len(outputs)
        self.boundaries = []

        def snapshot(*args, **kwargs):
            self.boundaries.append(engine.step.call_count)
            return [self.before if len(self.boundaries) == 1 else self.after]

        model.collective_rpc.side_effect = snapshot
        return run_window(model, ["a", "b"], None, self.args, steps=2)

    def test_only_full_steps_after_warmup_contribute_to_tpot(self):
        with patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=[0, 2_000_000, 3_000_000, 7_000_000]):
            report = self.window()
        self.assertEqual(self.boundaries, [4, 6])
        self.assertEqual(report["first_output_steps"], [0, 1])
        self.assertEqual(report["first_step"], 4)
        self.assertEqual(report["summary"]["tokens"], 4)
        self.assertEqual(report["summary"]["tpot_ms"], 3.0)
        self.assertEqual(report["token_ids"], [[0] * 7, [1] * 7])
        self.assertEqual(report["layers"]["7"], dict(calls=1, h2d=7, failures=0))

    def test_diagnostics_subtract_warmup_and_allow_a_busy_step(self):
        self.args.diagnose = True
        with patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=AssertionError("timed diagnostics")):
            report = self.window()
        self.assertNotIn("summary", report)
        self.assertEqual(
            report["layers"]["7"],
            dict(calls=1, h2d=7, failures=0, staged=5, mte=3, misses=8, trace=[self.record]),
        )

    def test_reject_interrupted_or_stalled_window(self):
        for error, action in (
            ("Interrupted", lambda outputs: outputs.pop()),
            ("exactly one token", lambda outputs: outputs[1].outputs[0].token_ids.pop()),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.window(action)

    def test_reject_inconsistent_counters_or_trace(self):
        for error, change in (
            ("worker delta", dict(worker=(5, 27, 2))),
            ("observed", dict(device=(6, 25, 6))),
            ("trace incomplete", dict(histories={})),
            ("clock changed", dict(histories={1: [6, 7, 9, 8, 10, 7]})),
            ("size mismatch", dict(histories={1: [6, 7, 8, 9, 10, 6]})),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                difference(self.before, {"7": {**self.after["7"], **change}}, 2, diagnose=True)
