# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json
import runpy
import sys
import unittest
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

_SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[4] / "benchmarks/hisparse/benchmark_glm52.py"))
compare = _SCRIPT["compare"]
decode = _SCRIPT["decode"]
summarize = _SCRIPT["summarize"]


class TestGlm52Benchmark(unittest.TestCase):
    def test_shared_mtp_guards_kv_capacity_and_peak_reservations(self):
        bench = Path(__file__).resolve().parents[4] / "benchmarks/hisparse"
        with patch.object(sys, "path", [str(bench), *sys.path]), patch("builtins.print"):
            shared = runpy.run_path(str(bench / "benchmark_shared_mtp.py"))
            capacity = shared["capacity"]
            self.assertEqual(capacity(16, 7)["device_blocks"], 13720)
            self.assertEqual(capacity(16, 0, kv_gib=3)["device_blocks"], 4520)
            with self.assertRaisesRegex(RuntimeError, "exceeds"):
                capacity(16, 0, kv_gib=2)
            with self.assertRaisesRegex(RuntimeError, "exceeds"):
                capacity(16, 7, kv_gib=4.75)
            torch = Mock()
            gib = 1 << 30
            torch.npu.mem_get_info.return_value = (15 * gib, 92 * gib)
            torch.npu.memory_reserved.return_value = 67 * gib
            torch.npu.max_memory_reserved.return_value = 73 * gib
            torch.npu.memory_allocated.return_value = 66 * gib
            torch.npu.max_memory_allocated.return_value = 70 * gib
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                shared["memory_check"](torch, "before_B16", 14)
            torch.npu.max_memory_reserved.return_value = 71 * gib
            shared["memory_check"](torch, "before_B16", 14, trim=True)
            torch.npu.empty_cache.assert_called_once()

    def test_shared_prefetch_counts_device_consumption_separately_from_uploads(self):
        bench = Path(__file__).resolve().parents[4] / "benchmarks/hisparse"
        with patch.object(sys, "path", [str(bench), *sys.path]):
            shared = runpy.run_path(str(bench / "benchmark_shared_mtp.py"))
        llm = Mock()
        llm.get_metrics.return_value = []
        llm.collective_rpc.return_value = ({"layer": (2, 12, 0)},)
        snapshot = shared["snapshot"]
        self.assertEqual(snapshot(llm, True), {"layer/completed": 2, "layer/h2d_rows": 12, "layer/failed": 0})
        with self.assertRaises(ValueError):
            snapshot(llm, True, measure=True)
        llm.collective_rpc.return_value = ({"layer": (2, 12, 0, 2, 8, 4)},)
        measured = snapshot(llm, True, measure=True)
        self.assertEqual((measured["layer/h2d_rows"], measured["layer/staged"], measured["layer/mte"]), (12, 8, 4))

    def test_mtp_cli_matches_ordered_hot_capacity_and_verification_graph(self):
        main = _SCRIPT["main"]
        argv = ["bench", "run", "model", "out.json", "--ordered", "--verify-copy", "--batch", "2", "--mtp"]
        run = Mock()
        with patch.dict(main.__globals__, run=run):
            for mtp, capacity in enumerate((4096, 4096, 8192, 8192, 16384, 16384, 16384, 16384)):
                with self.subTest(mtp=mtp), patch("sys.argv", [*argv, str(mtp)]):
                    main()
                    args = run.call_args.args[0]
                    options = _SCRIPT["engine_options"](args)
                    self.assertNotIn("audit_accepted_drafts", vars(args))
                    self.assertNotIn("synthetic_acceptance_rates", options.get("speculative_config", {}))
                    self.assertEqual(options["attention_config"]["hisparse_config"]["device_buffer_size"], capacity)
                    self.assertEqual(options["compilation_config"]["cudagraph_capture_sizes"], [2 * (mtp + 1)])
                    self.assertEqual(options.get("speculative_config", {}).get("num_speculative_tokens", 0), mtp)
            with (
                patch("sys.argv", [*argv, "8"]),
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit),
            ):
                main()

    def test_draft_graph_changes_only_speculator_execution(self):
        main = _SCRIPT["main"]
        argv = ["bench", "run", "model", "out.json", "--ordered", "--cpu-prefetch", "--batch", "16", "--mtp", "7"]
        run = Mock()
        with patch.dict(main.__globals__, run=run), patch("sys.argv", argv):
            main()
            eager = _SCRIPT["engine_options"](run.call_args.args[0])
            argv.append("--draft-graph")
            main()
            graph = _SCRIPT["engine_options"](run.call_args.args[0])
        self.assertTrue(eager["speculative_config"]["enforce_eager"])
        self.assertFalse(graph["speculative_config"]["enforce_eager"])
        eager["speculative_config"]["enforce_eager"] = False
        self.assertEqual(graph, eager)

    def test_draft_graph_requires_mtp_and_target_graphs(self):
        main = _SCRIPT["main"]
        argv = ["bench", "run", "model", "out.json", "--draft-graph"]
        for extra in ([], ["--mtp", "7", "--eager"]):
            with (
                self.subTest(extra=extra),
                patch.dict(main.__globals__, run=Mock()),
                patch("sys.argv", argv + extra),
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit),
            ):
                main()

    def test_synthetic_acceptance_requires_a_partial_prefix_and_copy_audit(self):
        main = _SCRIPT["main"]
        argv = ["b", "run", "model", "out.json", "--ordered", "--audit-accepted-drafts"]
        for prefix, mtp, extra in (
            (3, 4, []),
            (1, 0, ["--verify-copy"]),
            (0, 4, ["--verify-copy"]),
            (4, 4, ["--verify-copy"]),
            (5, 4, ["--verify-copy"]),
        ):
            with (
                self.subTest(prefix=prefix, mtp=mtp, extra=extra),
                patch("sys.argv", [*argv, str(prefix), "--mtp", str(mtp), *extra]),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn("--audit-accepted-drafts requires", stderr.getvalue())

    def _run_synthetic_audit(self, **extra_counters):
        main = _SCRIPT["main"]
        vllm = Mock()
        vllm.SamplingParams.side_effect = lambda **kwargs: SimpleNamespace(**kwargs)
        model = vllm.LLM.return_value
        checked = {str(layer): 1152 for layer in range(4)}
        groups = {"0": {"checked_bytes": checked, "current_hits_by_lane": [1] * 5}}
        model.collective_rpc.return_value = [{"groups": groups, "target_d2h_bytes": checked}]
        engine = model.llm_engine
        engine.has_unfinished_requests.side_effect = [True] * 4 + [False]
        engine.step.side_effect = [
            [SimpleNamespace(request_id="bench-0", outputs=[SimpleNamespace(token_ids=[1] * n)], finished=n == 11)]
            for n in (1, 5, 9, 11)
        ]
        values = {"num_drafts": 3, "num_draft_tokens": 12, "num_accepted_tokens": 9, **extra_counters}
        model.get_metrics.return_value = [
            SimpleNamespace(name=f"vllm:spec_decode_{name}", value=n) for name, n in values.items()
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            argv = ["b", "run", "model", str(path), "--ordered", "--verify-copy", "--mtp", "4"]
            argv += ["--audit-accepted-drafts", "3", "--output-len", "11", "--input-len", "1"]
            with (
                patch("sys.argv", argv),
                patch.dict("sys.modules", {"vllm": vllm, "vllm.sampling_params": Mock()}),
                patch.dict("os.environ"),
                patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=AssertionError("timed audit")),
                patch("builtins.print"),
            ):
                main()
            report = json.loads(path.read_text())
        return vllm.LLM.call_args.kwargs["speculative_config"], report

    def test_synthetic_audit_rejects_malformed_verification_counter(self):
        with self.assertRaisesRegex(ValueError, "num_verified_tokens"):
            self._run_synthetic_audit(num_verified_tokens=None)

    def test_synthetic_audit_records_actual_steps_counters_and_terminal_truncation(self):
        spec, report = self._run_synthetic_audit(num_verified_tokens=12)
        for config in (spec, report["workload"]):
            self.assertEqual(config["rejection_sample_method"], "synthetic")
            self.assertEqual(config["synthetic_acceptance_rates"], [1, 1, 1, 0])
        self.assertEqual(report["workload"]["audit_accepted_drafts"], 3)
        self.assertEqual(report["runs"][0]["decode_emitted_tokens"], [4, 4, 2])
        self.assertNotIn("tpot_ms", report["summary"])
        validate = _SCRIPT["_check_audit_acceptance"]
        args = SimpleNamespace(mtp=4, audit_accepted_drafts=3, batch=1)
        for key, wrong in (
            ("num_drafts", 2),
            ("num_draft_tokens", 11),
            ("num_verified_tokens", None),
            ("num_verified_tokens", 9),
            ("num_verified_tokens", 13),
            ("num_accepted_tokens", 0),
            ("num_accepted_tokens", 6),
            ("num_accepted_tokens", 10),
        ):
            with self.subTest(key=key, wrong=wrong), self.assertRaises(ValueError):
                validate(args, report["runs"], {**report["counters"], f"vllm:spec_decode_{key}": wrong})
        with self.assertRaisesRegex(ValueError, "decode emissions"):
            validate(args, [{"decode_emitted_tokens": [1, 4, 2]}], report["counters"])

    def test_synthetic_audit_checks_partial_acceptance_with_core_034_counters(self):
        validate = _SCRIPT["_check_audit_acceptance"]
        args = SimpleNamespace(mtp=4, audit_accepted_drafts=3, batch=1)
        _, report = self._run_synthetic_audit()
        counters, runs = report["counters"], report["runs"]
        self.assertNotIn("vllm:spec_decode_num_verified_tokens", counters)
        for key, wrong in (
            ("num_draft_tokens", 9),  # No rejected drafts.
            ("num_draft_tokens", 13),  # More than three four-token drafts.
            ("num_accepted_tokens", 6),  # The observed output requires at least seven.
            ("num_accepted_tokens", 10),  # More than three accepted per draft.
        ):
            with self.subTest(key=key, wrong=wrong), self.assertRaises(ValueError):
                validate(args, runs, {**counters, f"vllm:spec_decode_{key}": wrong})
        with self.assertRaisesRegex(ValueError, "decode emissions"):
            validate(args, [{"decode_emitted_tokens": [3, 4, 2]}], counters)

    def test_profile_captures_four_full_steps_after_warmup_and_stops_on_error(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                engine = Mock()
                engine.has_unfinished_requests.side_effect = [True] * 9 + [False]

                def step(engine=engine, fail=fail):
                    n = engine.step.call_count
                    if fail and n == 5:
                        raise RuntimeError("engine failed")
                    out = SimpleNamespace(token_ids=[1] * n)
                    return [SimpleNamespace(request_id="bench-0", outputs=[out], finished=n == 9)]

                engine.step.side_effect = step
                model = Mock()
                events = []

                def record(name, events=events, engine=engine):
                    events.append((name, engine.step.call_count))

                model.start_profile.side_effect = record
                model.stop_profile.side_effect = partial(record, "stop")
                profile = partial(_SCRIPT["_profile_window"], model, "decode")
                with (
                    patch.dict("sys.modules", {"torch": Mock()}),
                    patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=AssertionError("timed trace")),
                ):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "engine failed"):
                            decode(engine, ["a"], SimpleNamespace(max_tokens=9), 2, profile=profile)
                    else:
                        report = decode(engine, ["a"], SimpleNamespace(max_tokens=9), 2, profile=profile)
                        self.assertEqual(report["profiled_steps"], [3, 4, 5, 6])
                        self.assertEqual(report["token_ids"], [[1] * 9])
                        self.assertNotIn("steps", report)
                self.assertEqual(events, [("decode", 3), ("stop", 5 if fail else 7)])

    def test_profile_mode_requires_an_in_process_worker_and_marks_the_workload(self):
        main = _SCRIPT["main"]
        for flags in ([], ["--in-process", "--tp", "4"], ["--in-process", "--verify-copy", "--ordered"]):
            with (
                patch("sys.argv", ["b", "run", "model", "out.json", "--profile-dir", "trace", *flags]),
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit),
            ):
                main()
        with TemporaryDirectory() as tmp:
            vllm = Mock()
            vllm.LLM.return_value.get_metrics.return_value = []
            output, trace = Path(tmp) / "out.json", Path(tmp) / "trace"
            flags = ["b", "run", "model", str(output), "--in-process", "--profile-dir", str(trace)]
            with (
                patch("sys.argv", flags),
                patch.dict("sys.modules", {"vllm": vllm, "vllm.sampling_params": Mock()}),
                patch.dict("os.environ"),
                patch.dict(main.__globals__, decode=Mock(return_value={"profiled_steps": [5, 6, 7, 8]})),
                patch("builtins.print"),
            ):
                main()
            report = json.loads(output.read_text())
            self.assertTrue(report["workload"]["profiled"])
            self.assertEqual(vllm.LLM.call_args.kwargs["profiler_config"]["torch_profiler_dir"], str(trace.resolve()))
            self.assertNotIn("tpot_ms", report["summary"])
            with self.assertRaisesRegex(ValueError, "Profiled runs"):
                compare(report, report)

    def test_task_trace_distinguishes_summed_device_busy_and_exposed_time(self):
        script = Path(_SCRIPT["__file__"]).with_name("summarize_prefetch_trace.py")
        calc = runpy.run_path(str(script))["summarize"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "task_time.csv"
            path.write_text(
                "Device_id,kernel_name,kernel_type,task_start(us),task_stop(us)\n"
                "0,_sparse_copy_kernel,KERNEL_AIVEC,0,8\n"
                "0,_sparse_copy_kernel,AI_VECTOR_CORE,4,12\n"
                "0,GroupedMatmul,MIX_AIV,5,9\n"
                "0,_select_prefetch_packet,KERNEL_AIVEC,10,12\n"
                "0,N/A,EVENT WAIT,2,15\n"
                "0,SparseKvPlan,AI_CORE,14,16\n"
                "0,N/A,MODEL_WAIT_COMPLETE,0,16\n"
                "0,_prepare_pos_seq_lens_kernel,KERNEL_AIVEC,16,18\n"
            )
            categories = calc(path)["categories"]
            sparse = categories["sparse_copy"]
            self.assertEqual((sparse["task_us"], sparse["busy_us"], sparse["exposed_us"]), (16, 12, 6))
            self.assertEqual(categories["mailbox"]["exposed_us"], 0)
            self.assertEqual(categories["stream_wait"]["exposed_us"], 2)
            self.assertEqual(categories["plan"]["exposed_us"], 2)
            self.assertEqual(categories["other_kernel"]["task_us"], 6)

    def test_qkv_refill_requires_cpu_packets_and_exclusive_ownership(self):
        main = _SCRIPT["main"]
        argv = ["bench", "run", "model", "out.json", "--ordered", "--qkv-refill"]
        for mode in ("split", "projection"):
            for flags, error in (
                ([], "--qkv-refill requires --cpu-prefetch"),
                (
                    ["--cpu-prefetch", "--packed-sfa", "--fused-refill"],
                    "--qkv-refill is incompatible with --fused-refill",
                ),
            ):
                with (
                    self.subTest(mode=mode, flags=flags),
                    patch("sys.argv", [*argv, mode, *flags]),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                    self.assertRaises(SystemExit),
                ):
                    main()
                self.assertIn(error, stderr.getvalue())

    def test_cpu_prefetch_cli_and_workload_compatibility(self):
        main = _SCRIPT["main"]
        with (
            patch("sys.argv", ["bench", "run", "model", "out.json", "--cpu-prefetch"]),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("--cpu-prefetch requires --ordered", stderr.getvalue())
        with (
            patch("sys.argv", ["bench", "run", "model", "out.json", "--ordered", "--packed-sfa"]),
            patch("sys.stderr", stderr),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("--packed-sfa requires --cpu-prefetch", stderr.getvalue())

        vllm = Mock()
        vllm.LLM.return_value.get_metrics.return_value = []
        trial = {"steps": [{"tokens": 1, "ms": 1}], "token_ids": [[1] * 64]}
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"vllm": vllm, "vllm.sampling_params": Mock()}),
            patch.dict("os.environ"),
            patch.dict(main.__globals__, decode=Mock(return_value=trial)),
            patch("builtins.print") as output,
        ):
            paths = [str(Path(tmp) / f"{name}.json") for name in ("ordered", "cpu")]
            for path, flags in zip(paths, ([], ["--cpu-prefetch"])):
                with patch("sys.argv", ["bench", "run", "model", path, "--ordered", *flags]):
                    main()
                config = vllm.LLM.call_args.kwargs["additional_config"]
                self.assertTrue(config["hisparse_ordered_plan"])
                self.assertIs(config.get("hisparse_cpu_prefetch", False), bool(flags))
            before, after = [json.loads(Path(path).read_bytes()) for path in paths]
            self.assertIs(before["cpu_prefetch"], False)
            self.assertIs(after["cpu_prefetch"], True)
            self.assertNotIn("cpu_prefetch", after["workload"])
            self.assertEqual(before["workload"], after["workload"])
            self.assertFalse(after["packed_sfa"])
            self.assertEqual(after["qkv_refill"], "off")
            self.assertNotIn("hisparse_qkv_refill", config)
            for mode in ("off", "split", "projection"):
                path = Path(tmp) / f"qkv_{mode}.json"
                flags = ["--ordered", "--cpu-prefetch", "--qkv-refill", mode]
                with patch("sys.argv", ["bench", "run", "model", str(path), *flags]):
                    main()
                config = vllm.LLM.call_args.kwargs["additional_config"]
                self.assertEqual(config.get("hisparse_qkv_refill", "off"), mode)
                qkv = json.loads(path.read_bytes())
                self.assertEqual(qkv["qkv_refill"], mode)
                self.assertEqual(qkv["workload"], after["workload"])
                self.assertEqual(compare(after, qkv, ordered_baseline=True)["matched_tokens"], 64)
            direct = str(Path(tmp) / "direct.json")
            with patch("sys.argv", ["bench", "run", "model", direct, "--ordered", "--cpu-prefetch", "--packed-sfa"]):
                main()
            self.assertTrue(vllm.LLM.call_args.kwargs["additional_config"]["hisparse_packed_sfa"])
            candidate = json.loads(Path(direct).read_bytes())
            self.assertTrue(candidate["packed_sfa"])
            self.assertFalse(candidate["fused_refill"])
            fused = str(Path(tmp) / "fused.json")
            modes = ["--ordered", "--cpu-prefetch", "--packed-sfa", "--fused-refill"]
            with patch("sys.argv", ["bench", "run", "model", fused, *modes]):
                main()
            self.assertTrue(vllm.LLM.call_args.kwargs["additional_config"]["hisparse_fused_refill"])
            fusion = json.loads(Path(fused).read_bytes())
            self.assertTrue(fusion["fused_refill"])
            self.assertEqual(fusion["workload"], before["workload"])
            with (
                patch("sys.argv", ["bench", "run", "model", fused, *modes, "--verify-copy"]),
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn("incompatible with --verify-copy", stderr.getvalue())
            self.assertEqual(candidate["workload"], before["workload"])
            flags = ["--ordered-baseline", "--require-cpu-prefetch"]
            with patch("sys.argv", ["bench", "compare", *paths, *flags]):
                main()
            self.assertEqual(json.loads(output.call_args.args[0])["matched_tokens"], 64)
            with (
                patch("sys.argv", ["bench", "compare", *reversed(paths), *flags]),
                self.assertRaisesRegex(ValueError, "CPU prefetch"),
            ):
                main()

    def test_copy_diagnostic_excludes_stale_descriptors(self):
        pairs = _SCRIPT["_miss_pairs"]
        packed = [[6, 8], [10, -1]]
        source = [[233, 49], [106, 213]]
        destination = [[0, 4], [3, 0]]
        self.assertEqual(pairs([2, 1], packed, source, destination), ([233, 49, 106], [0, 4, 3]))
        # Under MTP the first row receives the compacted union's descriptors.
        self.assertEqual(pairs([2, 0], [[-1, -1], [10, 11]], source, destination, [0, 2]), ([233, 49], [0, 4]))
        with self.assertRaisesRegex(ValueError, "Invalid ordered miss count"):
            pairs([2, 2], packed, source, destination)
        destination[1][0] = 4
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pairs([2, 1], packed, source, destination)

    def test_cpu_prefetch_audit_counts_only_full_decode_steps(self):
        audit = _SCRIPT["CopyAuditWorker"]()
        layers = [Mock(is_group_leader=i == 0, resident_source_index=0) for i in range(4)]
        names = {layer: f"layer-{i}" for i, layer in enumerate(layers, start=6)}
        layers[0].cache_ops.workspace.ordered.width = 2
        layers[0].index_group.followers = layers[1:]
        prefetch = Mock()
        for layer in layers:
            layer.cache_ops.prefetch = prefetch
        worker = SimpleNamespace(_row_mirrors=[SimpleNamespace(destination_start=23, source_starts=(256,), num_rows=2)])
        engine = Mock()
        engine.has_unfinished_requests.side_effect = [True] * 5 + [False]
        engine.step.side_effect = [
            [SimpleNamespace(request_id="bench-0", outputs=[SimpleNamespace(token_ids=[1] * n)], finished=n == 5)]
            for n in (1, 2, 3, 4, 5)
        ]
        # Warmup has a historical CPU failure. New completions may lag a step,
        # and each consumer can independently choose staging or MTE.
        workers = [[(4, 10, 1)] * 3, [(4, 10, 1)] * 3, [(4, 10, 1), (5, 17, 1), (5, 17, 1)], [(6, 22, 1)] * 3]
        consumers = [
            [(8, 9, 7)] * 3,
            [(9, 9, 7)] * 3,
            [(10, 9, 10), (10, 10, 9), (10, 12, 7)],
            [(11, 10, 11), (11, 12, 9), (11, 13, 8)],
        ]
        prefetch.stats.side_effect = lambda: workers[engine.step.call_count - 1]
        prefetch.consumption.side_effect = lambda: consumers[engine.step.call_count - 1]
        group = Mock(
            side_effect=[
                {
                    "checked_bytes": {name: sum(counts) * 1152 for name in names.values()},
                    "misses": counts,
                    "current_hits_by_lane": [2, 1],
                }
                for counts in ([0, 0], [2, 1], [1, 1])
            ]
        )
        with (
            patch.object(audit, "_audit_targets", return_value=(worker, names)),
            patch.dict(decode.__globals__, _check_layer_copy=Mock(return_value=2304), _verify_group=group),
        ):
            result = decode(
                engine,
                ["a"],
                SimpleNamespace(max_tokens=5),
                warmup_steps=0,
                verify=lambda: audit.verify_hisparse_copy(1, 2, True),
                begin_verify=audit.begin_hisparse_prefetch_audit,
            )
        self.assertEqual(prefetch.stats.call_count, 4)
        self.assertEqual(prefetch.consumption.call_count, 4)
        for i, used in enumerate((1, 3, 4), start=7):
            self.assertEqual(
                result["cpu_prefetch"][f"layer-{i}"],
                dict(
                    worker_completions=2,
                    cpu_h2d_rows=12,
                    cpu_payload_failures=0,
                    steps_seen=3,
                    consumed_staging_rows=used,
                    fallback_rows=5 - used,
                    consumption_coverage_fraction=used / 5,
                ),
            )
        self.assertIsNone(result["checks"][0]["layer-6"]["cpu_prefetch"]["layer-7"]["consumption_coverage_fraction"])
        layers[-1].cache_ops.prefetch = None
        with self.assertRaisesRegex(RuntimeError, "shared CPU prefetcher"):
            _SCRIPT["_prefetch_stats"](names)

    def test_cpu_prefetch_rejects_regressions_failed_transfers_or_incomplete_device_consumption(self):
        previous = {"a": {layer: (1, 7, 0, 4, 18, 2) for layer in "bcd"}}
        groups = {"a": {"checked_bytes": dict.fromkeys("abcd", 1152), "misses": [1, 2]}}
        for bad in (
            (1, 7, 0, 4, 20, 3),
            (1, 7, 0, 6, 20, 3),
            (1, 7, 0, 5, 20, 2),
            (1, 7, 0, 5, 22, 1),
            (2, 10, 1, 5, 20, 3),
            (0, 10, 0, 5, 20, 3),
        ):
            current = {"a": {layer: (2, 10, 0, 5, 20, 3) for layer in "bcd"}}
            current["a"]["d"] = bad
            with self.subTest(values=bad), self.assertRaisesRegex(ValueError, "^d "):
                _SCRIPT["_check_prefetch"](previous, current, groups)
        with self.assertRaisesRegex(RuntimeError, "CPU prefetch groups"):
            _SCRIPT["_check_prefetch"](previous, {}, groups)

    def test_cpu_prefetch_coverage_requires_h2d_and_staging_usage_by_each_follower(self):
        check = _SCRIPT["_diagnostic_result"]
        group = {"checked_bytes": dict.fromkeys("abcd", 1152), "current_hits_by_lane": [1]}
        samples = [{"groups": {"a": group}, "target_d2h_bytes": group["checked_bytes"]}]
        legacy = {layer: dict(callbacks=1, rows=2, fallbacks=0) for layer in "bcd"}
        group["cpu_prefetch"] = legacy
        self.assertEqual(check({}, samples)["cpu_prefetch"], legacy)
        for cpu_rows, used in ((3, 0), (0, 3)):
            counters = {
                layer: dict(steps_seen=1, cpu_h2d_rows=3, consumed_staging_rows=3, fallback_rows=0) for layer in "bcd"
            }
            counters["d"].update(cpu_h2d_rows=cpu_rows, consumed_staging_rows=used, fallback_rows=3 - used)
            group["cpu_prefetch"] = counters
            with self.subTest(cpu_rows=cpu_rows, used=used), self.assertRaisesRegex(RuntimeError, "^d requires"):
                check({}, samples)

    def test_current_kv_crosses_page_boundary_and_survives_tie_ordering(self):
        check = _SCRIPT["_check_current_rows"]
        args = {
            "starts": [0, 2, 3],
            "lengths": [129, 45],
            "slots": [255, 384, 556],
            "logical": [[3 | (1 << 30), 127, -1], [7, 127, 128 | (1 << 30)], [44, -1, -1]],
            "packed": [[-1], [7], [-1]],
            "misses": [[7], [], []],
            "route": [[130, 255, -1], [-2, 255, 384], [556, -1, -1]],
            "physical": [[130, 255, -1], [132, 255, 384], [556, -1, -1]],
            "sfa": [[639, 514, -1], [516, 639, 1536], [2092, -1, -1]],
            "block": 128,
            "stride": 512,
            "width": 2,
        }
        self.assertEqual(check(**args), [3, 1])
        for field, row, col, value, reason in (
            ("logical", 0, 1, 128, "Noncausal"),
            ("route", 1, 2, 255, "Wrong current KV slot"),
            ("physical", 2, 0, 255, "Wrong current KV slot"),
            ("packed", 1, 0, 128, "cold plan"),
            ("misses", 0, 0, 127, "cold plan"),
            ("sfa", 1, 2, 384, "Incorrect SFA"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                changed = deepcopy(args)
                changed[field][row][col] = value
                check(**changed)

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_diagnostic_captures_share_stable_snapshots(self):
        import torch

        observe = _SCRIPT["CopyAuditWorker"].observe_hisparse_plan
        plan = SimpleNamespace(identities=torch.zeros(2), packed=torch.empty(4, 3))
        for i, starts in enumerate(([0, 1], [0, 2, 3])):
            rows = starts[-1]
            inputs = (
                torch.tensor(starts),
                torch.arange(len(starts) - 1) + 128,
                torch.arange(rows) + 256,
                torch.arange(rows) + 512,
                torch.arange(rows * 3).view(rows, 3),
            )
            observe(plan, *inputs)
            if i == 0:
                addresses = [buf.data_ptr() for buf in plan.audit]
            self.assertEqual([buf.data_ptr() for buf in plan.audit], addresses)
            for saved, source in zip(plan.audit, inputs):
                self.assertTrue(torch.equal(saved[: len(source)], source))
                source.fill_(-1)
                self.assertTrue((saved[: len(source)] >= 0).all())

    def test_diagnostic_requires_misses_in_every_group_and_never_times_rpc(self):
        engine = Mock()
        engine.has_unfinished_requests.side_effect = [True] * 3 + [False]
        engine.step.side_effect = [
            [SimpleNamespace(request_id="bench-0", outputs=[SimpleNamespace(token_ids=[1] * n)], finished=n == 3)]
            for n in (1, 2, 3)
        ]
        checked = {f"layer-{i}": 1152 for i in range(6, 10)}
        check = {"layer-6": {"checked_bytes": checked, "current_hits_by_lane": [2, 1]}}
        step = {"groups": check, "target_d2h_bytes": checked}
        with patch.object(_SCRIPT["time"], "perf_counter_ns", side_effect=AssertionError("unexpected timing")):
            result = decode(engine, ["a"], SimpleNamespace(max_tokens=3), warmup_steps=5, verify=lambda: step)
        self.assertEqual(result["checked_bytes"], checked)
        self.assertEqual(result["target_d2h_bytes"], checked)
        self.assertEqual(result["current_hits_by_lane"], [2, 1])
        self.assertNotIn("steps", result)
        check["layer-6"]["current_hits_by_lane"][1] = 0
        with self.assertRaisesRegex(RuntimeError, "never selected"):
            _SCRIPT["_diagnostic_result"]({}, [step])
        check["layer-10"] = {"checked_bytes": {"layer-10": 0}}
        with self.assertRaisesRegex(RuntimeError, "No real Host misses.*layer-10"):
            _SCRIPT["_check_coverage"]([check])

    def test_rpc_checks_worker_and_target_width_and_skips_draft_mirror(self):
        verify = _SCRIPT["CopyAuditWorker"]().verify_hisparse_copy
        leader = Mock(resident_source_index=1, is_group_leader=True)
        leader.cache_ops.workspace.ordered.width = 4
        worker = SimpleNamespace(
            cache_handles=[Mock(runtime=leader, draft_layer=False), Mock(draft_layer=True)],
            cache_layer_names=["layer-6", "draft"],
            _row_mirrors=[SimpleNamespace(destination_start=101, source_starts=(303, 404), num_rows=2)],
        )
        transfer = Mock()
        transfer.get_kv_transfer_group.return_value = None
        copies = Mock(return_value=2304)
        group = Mock(return_value={"current_hits_by_lane": [1, 1, 0, 0]})
        with (
            patch.dict("sys.modules", {"torch": Mock(), "vllm.distributed.kv_transfer": transfer}),
            patch.dict(verify.__globals__, _check_layer_copy=copies, _verify_group=group),
        ):
            with self.assertRaisesRegex(RuntimeError, "standalone Ascend HiSparseConnector"):
                verify(1, 4)
            transfer.get_kv_transfer_group.return_value = SimpleNamespace(connector_worker=worker)
            result = verify(1, 4)
            copies.assert_called_once_with("layer-6", leader, [101, 102], [404, 405])
            group.assert_called_once_with(leader, {leader: "layer-6"}, 1, {101: 404, 102: 405})
            self.assertEqual(result["target_d2h_bytes"], {"layer-6": 2304})
            with self.assertRaisesRegex(ValueError, "expected 2 target KV lanes"):
                verify(1, 2)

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

    def test_shared_prefix_must_be_reused_by_every_request(self):
        def output(index, length, cached):
            return SimpleNamespace(
                request_id=f"bench-{index}",
                outputs=[SimpleNamespace(token_ids=[index] * length)],
                finished=length == 3,
                num_cached_tokens=cached,
            )

        engine = Mock()
        engine.has_unfinished_requests.side_effect = [True] * 3 + [False]
        engine.step.side_effect = [[output(1, n, 128), output(0, n, 128)] for n in range(1, 4)]
        sampling = SimpleNamespace(max_tokens=3)
        result = decode(engine, ["a", "a"], sampling, warmup_steps=0, required_prefix=128)
        self.assertEqual(result["cached_tokens"], [128, 128])
        engine.has_unfinished_requests.side_effect = [True]
        engine.step.side_effect = [[output(0, 1, 128), output(1, 1, 0)]]
        with self.assertRaisesRegex(RuntimeError, "bench-1: expected 128"):
            decode(engine, ["a", "a"], sampling, warmup_steps=0, required_prefix=128)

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
        previous = dict(baseline, ordered=True)
        self.assertEqual(compare(previous, ordered, ordered_baseline=True)["tpot_ratio"], 0.5)
        flags = dict(ordered_baseline=True, require_cpu_prefetch=True)
        prefetched = dict(ordered, cpu_prefetch=True)
        self.assertEqual(compare(previous, prefetched, **flags)["tpot_ratio"], 0.5)
        for ref, test in ((previous, ordered), (prefetched, prefetched), (previous, dict(ordered, cpu_prefetch=False))):
            with self.assertRaisesRegex(ValueError, "CPU prefetch"):
                compare(ref, test, **flags)
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            compare(previous, dict(prefetched, runs=[{"token_ids": [[3, 2, 1]]}]), **flags)
        with self.assertRaisesRegex(ValueError, "Expected baseline"):
            compare(previous, ordered)
        with self.assertRaisesRegex(ValueError, "Expected baseline"):
            compare(baseline, ordered, ordered_baseline=True)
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
