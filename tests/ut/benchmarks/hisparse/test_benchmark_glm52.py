# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import runpy
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[4] / "benchmarks/hisparse/benchmark_glm52.py"))
compare = _SCRIPT["compare"]
decode = _SCRIPT["decode"]
summarize = _SCRIPT["summarize"]


class TestGlm52Benchmark(unittest.TestCase):
    def test_copy_diagnostic_excludes_stale_descriptors(self):
        pairs = _SCRIPT["_miss_pairs"]
        packed = [[6, 8], [10, -1]]
        source = [[233, 49], [106, 213]]
        destination = [[0, 4], [3, 0]]
        self.assertEqual(pairs([2, 1], packed, source, destination), ([233, 49, 106], [0, 4, 3]))
        with self.assertRaisesRegex(ValueError, "Invalid ordered miss count"):
            pairs([2, 2], packed, source, destination)
        destination[1][0] = 4
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pairs([2, 1], packed, source, destination)

    def test_diagnostic_requires_misses_in_every_group_and_never_times_rpc(self):
        engine = Mock()
        engine.has_unfinished_requests.side_effect = [True] * 3 + [False]
        engine.step.side_effect = [
            [SimpleNamespace(request_id="bench-0", outputs=[SimpleNamespace(token_ids=[1] * n)], finished=n == 3)]
            for n in (1, 2, 3)
        ]
        checked = {f"layer-{i}": 1152 for i in range(6, 10)}
        check = {"layer-6": {"checked_bytes": checked}}
        with patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=AssertionError("unexpected timing")):
            result = decode(engine, ["a"], SimpleNamespace(max_tokens=3), warmup_steps=5, verify=lambda: check)
        self.assertEqual(result["checked_bytes"], checked)
        self.assertNotIn("steps", result)
        check["layer-10"] = {"checked_bytes": {"layer-10": 0}}
        with self.assertRaisesRegex(RuntimeError, "No real Host misses.*layer-10"):
            _SCRIPT["_check_coverage"]([check])

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_compare_strided_hot_pages_by_raw_byte(self):
        import torch

        check = _SCRIPT["_check_layer_copy"]
        host = torch.arange(24, dtype=torch.int16).view(6, 4)
        hot = torch.zeros(3, 2, 2, 4, dtype=torch.int16)[:, 1]
        hot[2, 0] = host[1]
        hot[0, 1] = host[3]
        runtime = SimpleNamespace(host_cache=host, hot=SimpleNamespace(cache=hot))
        self.assertEqual(check("layer-7", runtime, [1, 3], [4, 1]), 16)
        hot.view(torch.uint8)[2, 0, 7] ^= 1
        with self.assertRaisesRegex(ValueError, "layer-7 byte mismatch.*Host row 1, Hot row 4, byte 7"):
            check("layer-7", runtime, [1, 3], [4, 1])

    def test_only_full_batch_decode_and_accepted_tokens_are_timed(self):
        def output(i, count):
            return SimpleNamespace(
                request_id=f"bench-{i}",
                outputs=[SimpleNamespace(token_ids=[i] * count)],
                finished=count == 6,
            )

        engine = Mock()
        engine.step.side_effect = [
            [],
            [output(0, 1), output(1, 1)],
            [output(0, 2), output(1, 2)],
            [output(1, 3), output(0, 4)],
            [output(0, 5), output(1, 5)],
            [output(0, 6), output(1, 6)],
        ]
        engine.has_unfinished_requests.side_effect = [True] * 6 + [False]
        times = [t for ms in [20, 10, 8, 2, 4, 10] for t in (0, ms * 1_000_000)]
        with patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=times):
            run = decode(engine, ["a", "b"], SimpleNamespace(max_tokens=6), warmup_steps=1)
        self.assertEqual(run["token_ids"], [[0] * 6, [1] * 6])
        self.assertEqual(run["first_output_steps"], [1, 1])
        self.assertEqual(run["steps"], [{"ms": 2, "tokens": 3}, {"ms": 4, "tokens": 3}])
        summary = summarize(run["steps"], batch=2)
        self.assertEqual(summary["step_p50_ms"], 3)
        self.assertEqual(summary["tpot_ms"], 2)
        self.assertEqual(summary["tokens_per_second"], 1000)

    def test_comparison_requires_same_workload_and_every_token(self):
        baseline = {
            "ordered": False,
            "workload": {"repeats": 1, "batch": 1, "output_len": 3, "prompt_sha256": "prompt-1"},
            "summary": {"tpot_ms": 2},
            "runs": [{"token_ids": [[1, 2, 3]]}],
        }
        ordered = deepcopy(baseline)
        ordered.update(ordered=True, summary={"tpot_ms": 1})
        self.assertEqual(compare(baseline, ordered)["tpot_ratio"], 0.5)
        ordered["runs"][0]["first_output_steps"] = [3]
        with self.assertRaisesRegex(ValueError, "Different first-output schedules"):
            compare(baseline, ordered)
        del ordered["runs"][0]["first_output_steps"]
        for tokens, reason in (([1, 9, 3], "token 1"), ([1, 2], "Incomplete")):
            with self.subTest(tokens=tokens):
                ordered["runs"][0]["token_ids"] = [tokens]
                with self.assertRaisesRegex(ValueError, reason):
                    compare(baseline, ordered)
        ordered["runs"] = baseline["runs"]
        ordered["workload"]["prompt_sha256"] = "prompt-2"
        with self.assertRaisesRegex(ValueError, "identical workloads"):
            compare(baseline, ordered)
