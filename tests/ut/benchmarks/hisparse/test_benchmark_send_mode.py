# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

_DIR = Path(__file__).resolve().parents[4] / "benchmarks/hisparse"
with patch.dict("sys.modules", benchmark_glm52=SimpleNamespace(**runpy.run_path(str(_DIR / "benchmark_glm52.py")))):
    _SCRIPT = runpy.run_path(str(_DIR / "benchmark_send_mode.py"))
    with patch.dict("sys.modules", benchmark_send_mode=SimpleNamespace(**_SCRIPT)):
        _SHARED = runpy.run_path(str(_DIR / "benchmark_shared_context.py"))
difference = _SCRIPT["difference"]
load_inputs = _SCRIPT["load_inputs"]
run_window = _SCRIPT["run_window"]
budget = _SHARED["budget"]
capacity = _SHARED["capacity"]
GIB = _SHARED["GIB"]


class TestSharedContext(unittest.TestCase):
    def test_each_pool_must_have_spare_blocks(self):
        for batch in (4, 8, 16):
            info = capacity(batch)
            self.assertEqual(info["host_blocks"], 1000 + 6 * batch)
            self.assertEqual(info["device_blocks"], 1000 + 222 * batch)
        # Give one pool exactly its B16 requirement while leaving the other untouched.
        for name, size in (("KV_GIB", 4552 * 4 * 128 * 1152), ("HOST_GIB", 1096 * 18 * 128 * 1152)):
            with self.subTest(pool=name), patch.dict(capacity.__globals__, {name: size / GIB}):
                capacity(8)
                with self.assertRaisesRegex(RuntimeError, "fixed allocation"):
                    capacity(16)

    def test_budget_checks_current_and_peak_headroom(self):
        torch = Mock()
        torch.npu.memory_allocated.return_value = 79 * GIB
        torch.npu.max_memory_allocated.return_value = 80 * GIB
        torch.npu.memory_reserved.return_value = 80 * GIB
        with patch("builtins.print"):
            torch.npu.mem_get_info.return_value = (4 * GIB, 92 * GIB)
            torch.npu.max_memory_reserved.return_value = 82 * GIB
            self.assertEqual(budget(torch, "after_load", 4)["peak_reserved"], 82 * GIB)
            torch.npu.synchronize.assert_called_once_with()
            for free, peak in ((4 * GIB - 1, 80 * GIB), (4 * GIB, 82 * GIB + 1)):
                torch.npu.mem_get_info.return_value = (free, 92 * GIB)
                torch.npu.max_memory_reserved.return_value = peak
                with self.subTest(free=free, peak=peak), self.assertRaisesRegex(RuntimeError, "after_load"):
                    budget(torch, "after_load", 4)


class TestLoadInputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(model=root, dataset=root / "inputs.jsonl", lines=[3, 1], batch=2, input_len=3)
        self.first, self.last = "  <user>第一条\n", "<assistant>\nsecond "
        rows = [{"prompt": text} for text in (self.first, ["unused"], self.last)]
        self.raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        self.args.dataset.write_bytes(self.raw)
        (root / "tokenizer.json").write_bytes(b"{}")
        self.ids = {self.first: [1, 10, 11, 12], self.last: [1, 20, 21, 22, 23]}
        self.factory = Mock()
        self.tokenizer = self.factory.from_file.return_value
        self.tokenizer.encode.side_effect = lambda text, **kw: SimpleNamespace(ids=self.ids[text])
        modules = patch.dict("sys.modules", tokenizers=SimpleNamespace(Tokenizer=self.factory))
        modules.start()
        self.addCleanup(modules.stop)

    def test_slice_encoded_prompts_in_request_order(self):
        inputs, info = load_inputs(self.args)
        self.factory.from_file.assert_called_once_with(str(self.args.model / "tokenizer.json"))
        self.tokenizer.no_padding.assert_called_once_with()
        self.tokenizer.no_truncation.assert_called_once_with()
        self.tokenizer.encode.assert_has_calls(
            [call(self.first, add_special_tokens=True), call(self.last, add_special_tokens=True)], any_order=True
        )
        self.assertEqual(inputs, [[1, 20, 21], [1, 10, 11]])
        self.assertEqual(
            info,
            dict(
                file="inputs.jsonl",
                source_sha256=hashlib.sha256(self.raw).hexdigest(),
                lines=[3, 1],
                prompt_sha256s=[hashlib.sha256(text.encode()).hexdigest() for text in (self.last, self.first)],
                lengths=[5, 4],
                tokenizer_sha256=hashlib.sha256(b"{}").hexdigest(),
                add_special_tokens=True,
            ),
        )

    def test_reject_one_short_prompt_or_matching_prefixes(self):
        self.ids[self.last] = [1, 20]
        with self.assertRaisesRegex(ValueError, "Line 3 has 2 tokens, need 3"):
            load_inputs(self.args)
        self.ids[self.last] = [1, 10, 11, 99]
        with self.assertRaisesRegex(ValueError, "Duplicate token prefixes"):
            load_inputs(self.args)

    def test_reject_invalid_line_selection(self):
        for lines in (None, [1], [1, 1], [0, 3], [-1, 3]):
            self.args.lines = lines
            with self.subTest(lines=lines), self.assertRaisesRegex(ValueError, "distinct, positive JSONL line"):
                load_inputs(self.args)
        self.args.lines = [1, 4]
        with self.assertRaisesRegex(ValueError, "lines are missing"):
            load_inputs(self.args)
        self.args.lines = [2, 3]
        with self.assertRaisesRegex(ValueError, "string prompt at line 2"):
            load_inputs(self.args)

    def test_random_inputs_preserve_seeded_workload(self):
        self.args.dataset = None
        self.args.seed = 42
        with self.assertRaisesRegex(ValueError, "--lines requires --dataset"):
            load_inputs(self.args)
        self.args.lines = None
        self.assertEqual(load_inputs(self.args), ([[20553, 1049, 8986], [7341, 23634, 21737]], None))
        self.factory.from_file.assert_not_called()


class TestSendMode(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(mode="layerwise", warmup_steps=2, batch=2, output_len=7, diagnose=False)
        warmup = [1, 2, 3, 4, 5, 20]
        self.record = [6, 7, 8, 9, 10, 7]
        self.before = {"7": dict(worker=(4, 20, 1), device=(4, 17, 3), histories={2: warmup})}
        self.after = {"7": dict(worker=(5, 27, 1), device=(6, 22, 6), histories={2: warmup + self.record})}

    def window(self, change_step=None, cached=None, profiling=False):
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
        if cached is not None:
            outputs[0][0].num_cached_tokens, outputs[1][1].num_cached_tokens = cached
        engine.step.side_effect = outputs
        engine.has_unfinished_requests.side_effect = lambda: engine.step.call_count < len(outputs)
        self.boundaries = []

        def snapshot(*args, **kwargs):
            self.boundaries.append(engine.step.call_count)
            return [self.before if len(self.boundaries) == 1 else self.after]

        model.collective_rpc.side_effect = snapshot
        return run_window(model, ["a", "b"], None, self.args, steps=2, profiling=profiling)

    def test_mte_snapshot_requires_ordered_plan_and_no_prefetch(self):
        worker = _SCRIPT["SendWorker"]()
        # Layers 2-5 also share indices but use an indexer without the ordered path.
        layers = [Mock() for _ in range(18)]
        for i, layer in enumerate(layers):
            layer.is_group_leader = i in (0, 1, 2, 6, 10, 14)
            layer.cache_ops.prefetch = None
            layer.cache_ops.workspace.ordered = Mock() if i >= 6 else None
            layer.index_group.followers = layers[i + 1 : i + 4] if i >= 2 and layer.is_group_leader else []
        leader, follower = layers[10:12]
        targets = (None, {layer: f"model.layers.{i}.attn" for i, layer in enumerate(layers)})
        with patch.object(_SCRIPT["CopyAuditWorker"], "_audit_targets", return_value=targets):
            self.assertEqual(worker.send_snapshot("mte", False), {})
            with self.assertRaisesRegex(RuntimeError, "diagnostics"):
                worker.send_snapshot("mte", True)
            follower.cache_ops.prefetch = Mock()
            with self.assertRaisesRegex(RuntimeError, "CPU prefetch"):
                worker.send_snapshot("mte", False)
            follower.cache_ops.prefetch = None
            leader.index_group.followers.reverse()
            with self.assertRaisesRegex(RuntimeError, "ordered IndexShare"):
                worker.send_snapshot("mte", False)
            leader.index_group.followers.reverse()
            leader.cache_ops.workspace.ordered = None
            with self.assertRaisesRegex(RuntimeError, "ordered IndexShare"):
                worker.send_snapshot("mte", False)

    def test_mte_window_and_separate_profiler(self):
        self.args.mode = "mte"
        self.before, self.after = {}, {}
        timed = self.window()
        self.assertEqual(timed["layers"], {})
        self.assertEqual(len(timed["samples"]), 2)
        capture = Mock(return_value=_SCRIPT["nullcontext"]())
        with (
            patch.dict(run_window.__globals__, _profile_window=capture),
            patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=AssertionError("timed profiling")),
        ):
            profile = self.window(profiling=True)
        capture.assert_called_once()
        self.assertNotIn("samples", profile)
        self.assertNotIn("summary", profile)
        self.assertEqual(profile["token_ids"], timed["token_ids"])

    def test_required_prefix_checked_on_each_first_token_before_timing(self):
        self.args.required_prefix = 127872
        self.assertEqual(self.window(cached=(127872, 127872))["cached_tokens"], [127872, 127872])
        with self.assertRaisesRegex(ValueError, "send-1 expected 127872 cached tokens, saw 127744"):
            self.window(cached=(127872, 127744))
        self.assertEqual(self.boundaries, [])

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
