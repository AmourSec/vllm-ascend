# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare two separate A5 processes using the same reduced GLM-5.2 checkpoint.

    export VLLM_USE_V2_MODEL_RUNNER=1
    python3 benchmarks/hisparse/benchmark_glm52.py run "$MODEL" baseline.json
    python3 benchmarks/hisparse/benchmark_glm52.py run "$MODEL" ordered.json --ordered
    python3 benchmarks/hisparse/benchmark_glm52.py compare baseline.json ordered.json

Use the same options on both runs, e.g. --tp 4 --mtp 3 --batch 4 --input-len 40000.
The default captures FULL_DECODE_ONLY. Add --eager to disable graph capture.
For multi-request comparisons use --in-process to submit the entire batch
before the first scheduler step. The default process can start prefill
while the caller is still enqueueing requests.
For a separate untimed byte check on TP1, use --ordered --verify-copy --batch 4
--input-len 8192 --output-len 8 --kv-cache-gib 1. Increase context or decrease
the KV budget if all pages remain resident.
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path


def engine_options(args):
    hisparse = {"eager_host_mirror": True, "device_buffer_size": 4096 if args.mtp < 2 else 8192}
    additional = {"enable_cpu_binding": False}
    if args.ordered:
        additional["hisparse_ordered_plan"] = True
    options = dict(
        model=str(args.model.resolve()),
        seed=args.seed,
        tensor_parallel_size=args.tp,
        distributed_executor_backend="uni" if args.tp == 1 else "mp",
        quantization="ascend",
        block_size=128,
        kv_cache_dtype=args.kv_cache_dtype,
        attention_config={"indexer_kv_dtype": "fp8", "hisparse_config": hisparse},
        kv_transfer_config={
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": args.host_pool_gib, "transfer_backend": "memfabric"},
        },
        max_model_len=args.input_len + args.output_len + args.mtp + 1,
        max_num_seqs=args.batch,
        max_num_batched_tokens=args.max_num_batched_tokens,
        kv_cache_memory_bytes=int(args.kv_cache_gib * (1 << 30)),
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        async_scheduling=False,
        skip_tokenizer_init=True,
        disable_log_stats=False,
        enforce_eager=args.eager,
        additional_config=additional,
    )
    if args.verify_copy:
        # Import by module name in the worker, including when launched as a script.
        module = __spec__.name if __spec__ is not None else Path(__file__).stem
        options["worker_extension_cls"] = f"{module}.CopyAuditWorker"
    if args.mtp:
        options["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": args.mtp,
            "quantization": "ascend",
            "enforce_eager": True,
        }
    if not args.eager:
        options["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [args.batch * (args.mtp + 1)],
        }
    return options


def _check_layer_copy(name, runtime, sources, destinations):
    """Read only the touched strided Hot pages, then compare raw bytes on CPU."""
    import torch

    host = runtime.host_cache.view(torch.uint8)
    hot = runtime.hot.cache.view(torch.uint8)
    block = hot.shape[1]
    host_invalid = min(sources) < 0 or max(sources) >= host.shape[0]
    if host_invalid or min(destinations) < 0 or max(destinations) >= hot.shape[0] * block:
        raise ValueError(f"Out-of-range sparse copy descriptor in {name}")
    src = torch.tensor(sources, dtype=torch.long, device="cpu")
    dst = torch.tensor(destinations, dtype=torch.long, device="cpu")
    pages, inverse = torch.unique(dst // block, return_inverse=True)
    selected = hot.index_select(0, pages.to(hot.device)).cpu()
    actual = selected[inverse, dst % block]
    expected = host.index_select(0, src)
    if not torch.equal(expected, actual):
        row, offset = (expected != actual).nonzero()[0].tolist()
        raise ValueError(f"{name} byte mismatch: Host row {sources[row]}, Hot row {destinations[row]}, byte {offset}")
    return expected.numel()


def _miss_pairs(counts, packed, source, destination):
    sources, destinations = [], []
    for row, count in enumerate(counts):
        if not 0 <= count <= sum(token >= 0 for token in packed[row]):
            raise ValueError(f"Invalid ordered miss count for row {row}: {count}")
        sources.extend(source[row][:count])
        destinations.extend(destination[row][:count])
    if len(set(destinations)) != len(destinations):
        raise ValueError("Duplicate live Hot destination")
    return sources, destinations


class CopyAuditWorker:
    """Worker extension for diagnostics between synchronous engine steps."""

    def verify_hisparse_copy(self, batch):
        import torch

        torch.npu.synchronize()
        context = dict(self.model_runner.vllm_config.compilation_config.static_forward_context)
        context.update(dict(self.model_runner.get_model().named_modules()))
        runtimes = {
            layer.hisparse_cache.runtime: name
            for name, layer in context.items()
            if getattr(layer, "hisparse_cache", None) is not None
        }
        report = {}
        for runtime, name in runtimes.items():
            if not runtime.is_group_leader:
                continue
            plan = runtime.cache_ops.workspace.ordered
            if plan is None:
                continue
            group = runtime.index_group
            shared = group.shared_topk
            counts = shared.swap_counts[:batch].cpu().tolist()
            if plan.width != 1 or min(plan.scratch[:batch].cpu().tolist()) < 0:
                raise ValueError(f"{name} does not have a valid single-query plan")
            if counts != plan.counts[:batch].cpu().tolist():
                raise ValueError(f"{name} miss counts differ between SparseKvPlan and HiSparse")
            packed = plan.packed[:batch].cpu().tolist()
            src, dst = _miss_pairs(
                counts,
                packed,
                shared.swap_host_physical_rows[:batch].cpu().tolist(),
                shared.swap_device_physical_rows[:batch].cpu().tolist(),
            )
            checked = {}
            for layer in (runtime, *group.followers):
                layer_name = runtimes[layer]
                checked[layer_name] = _check_layer_copy(layer_name, layer, src, dst) if src else 0
            report[name] = {
                "misses": counts,
                "hits": sum(token >= 0 for row in packed for token in row) - len(src),
                "checked_bytes": checked,
            }
        if not report:
            groups = {
                name: (rt.is_group_leader, getattr(rt.index_group, "_ascend_ordered", False))
                for rt, name in runtimes.items()
            }
            raise RuntimeError(f"No ordered workspace in {len(context)} modules. HiSparse groups {groups}")
        return report


def _check_coverage(samples):
    if not samples or not samples[0]:
        raise RuntimeError("No active ordered FP8 index groups")
    if not any(len(group["checked_bytes"]) == 4 for group in samples[0].values()):
        raise RuntimeError("Missing the four-layer FP8 IndexShare group")
    checked = {}
    for step in samples:
        for group in step.values():
            for layer, size in group["checked_bytes"].items():
                checked[layer] = checked.get(layer, 0) + size
    missing = [layer for layer, size in checked.items() if not size]
    if missing:
        raise RuntimeError(f"No real Host misses for {missing}. Increase context or reduce --kv-cache-gib.")
    return checked


def decode(engine, prompts, sampling, warmup_steps, verify=None):
    """Measure synchronous engine calls only while all requests are decoding."""
    ids = [f"bench-{i}" for i in range(len(prompts))]
    for rid, prompt in zip(ids, prompts):
        engine.add_request(rid, prompt, sampling)
    tokens = {rid: [] for rid in ids}
    finished = set()
    first_output_steps = [None] * len(ids)
    step_index = 0
    samples = []
    while engine.has_unfinished_requests():
        full_batch = not finished and all(tokens.values())
        start = time.perf_counter_ns() if verify is None else 0
        outputs = engine.step()
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6 if verify is None else 0
        emitted = 0
        for output in outputs:
            rid = output.request_id
            current = list(output.outputs[0].token_ids)
            if current and not tokens[rid]:
                first_output_steps[ids.index(rid)] = step_index
            emitted += len(current) - len(tokens[rid])
            tokens[rid] = current
            if output.finished:
                finished.add(rid)
        step_index += 1
        if full_batch and not finished:
            if {output.request_id for output in outputs} != set(ids) or emitted < len(ids):
                raise RuntimeError("Interrupted full-batch decode. Check for preemption or insufficient KV capacity.")
            if verify is not None:
                samples.append(verify())
            elif warmup_steps:
                warmup_steps -= 1
            else:
                samples.append({"ms": elapsed_ms, "tokens": emitted})
    if len(finished) != len(ids) or any(len(row) != sampling.max_tokens for row in tokens.values()):
        raise RuntimeError("Generation ended without the requested number of output tokens")
    if verify is not None:
        return {"token_ids": list(tokens.values()), "checks": samples, "checked_bytes": _check_coverage(samples)}
    if not samples:
        raise RuntimeError("No steady full-batch decode steps. Increase --output-len or reduce --warmup-steps.")
    return {"token_ids": [tokens[rid] for rid in ids], "steps": samples, "first_output_steps": first_output_steps}


def summarize(samples, batch):
    times = sorted(sample["ms"] for sample in samples)
    tokens = sum(sample["tokens"] for sample in samples)
    return {
        "steps": len(times),
        "tokens": tokens,
        "step_p50_ms": statistics.median(times),
        "step_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        # A verification step can emit more than one token per request.
        "tpot_ms": sum(times) * batch / tokens,
        "tokens_per_second": 1000 * tokens / sum(times),
    }


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    # Select the runner before importing vLLM, including in spawned workers.
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if args.in_process:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    rng = random.Random(args.seed)
    if args.prompts:
        rows = json.loads(args.prompts.read_bytes())
        prompt_ids = [row[: args.input_len] for row in rows[: args.batch]]
        if len(prompt_ids) != args.batch or any(len(row) != args.input_len for row in prompt_ids):
            raise ValueError("The prompt file must provide --batch rows of at least --input-len token IDs")
    else:
        prompt_ids = [rng.choices(range(256, 32000), k=args.input_len) for _ in range(args.batch)]
    prompts = [TokensPrompt(prompt_token_ids=row) for row in prompt_ids]
    excluded = ("command", "ordered", "output", "model", "prompts", "verify_copy")
    workload = {k: v for k, v in vars(args).items() if k not in excluded}
    workload["model"] = str(args.model.resolve())
    workload["prompt_sha256"] = hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest()
    params = dict(temperature=0, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    model = LLM(**engine_options(args))
    try:
        # Prime all prefixes to avoid skew from sequential chunked prefill at long context.
        model.generate(prompts, SamplingParams(max_tokens=1, **params), use_tqdm=False)
        sampling = SamplingParams(max_tokens=args.output_len, **params)

        def verify():
            (report,) = model.collective_rpc("verify_hisparse_copy", args=(args.batch,))
            return report

        runs = [
            decode(model.llm_engine, prompts, sampling, args.warmup_steps, verify if args.verify_copy else None)
            for _ in range(args.repeats)
        ]
        counters = {
            m.name: m.value
            for m in model.get_metrics()
            if m.name.startswith(("vllm:hisparse_", "vllm:spec_decode_"))
            and isinstance(getattr(m, "value", None), (int, float))
        }
    finally:
        model.llm_engine.engine_core.shutdown()
    if args.verify_copy:
        summary = {"checked_bytes_per_run": [item["checked_bytes"] for item in runs]}
    else:
        summary = summarize([sample for item in runs for sample in item["steps"]], args.batch)
    report = dict(ordered=args.ordered, workload=workload, summary=summary, counters=counters, runs=runs)
    with args.output.open("x") as dest:
        json.dump(report, dest, indent=2)
    print(json.dumps({"output": str(args.output), "summary": summary, "counters": counters}))


def compare(baseline, ordered):
    if any("tpot_ms" not in report["summary"] for report in (baseline, ordered)):
        raise ValueError("Untimed copy checks cannot be used for performance comparisons")
    if baseline["ordered"] or not ordered["ordered"] or baseline["workload"] != ordered["workload"]:
        raise ValueError("Expected baseline and ordered reports from identical workloads")
    workload = baseline["workload"]
    for report in (baseline, ordered):
        if len(report["runs"]) != workload["repeats"]:
            raise ValueError("Incomplete run count")
    for trial, (ref, test) in enumerate(zip(baseline["runs"], ordered["runs"])):
        if ref.get("first_output_steps") != test.get("first_output_steps"):
            raise ValueError(f"Different first-output schedules in run {trial}. Retry both cases with --in-process.")
        for rows in (ref["token_ids"], test["token_ids"]):
            if len(rows) != workload["batch"] or any(len(row) != workload["output_len"] for row in rows):
                raise ValueError("Incomplete output tokens")
        for request, (expected, actual) in enumerate(zip(ref["token_ids"], test["token_ids"])):
            for offset, (a, b) in enumerate(zip(expected, actual)):
                if a != b:
                    raise ValueError(f"Mismatch in run {trial}, request {request}, token {offset}: {a} vs {b}")
    return {
        "matched_tokens": workload["repeats"] * workload["batch"] * workload["output_len"],
        "baseline": baseline["summary"],
        "ordered": ordered["summary"],
        "tpot_ratio": ordered["summary"]["tpot_ms"] / baseline["summary"]["tpot_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run")
    bench.add_argument("model", type=Path)
    bench.add_argument("output", type=Path)
    bench.add_argument("--ordered", action="store_true")
    bench.add_argument("--verify-copy", action="store_true", help="Untimed per-layer Host/Hot byte check on TP1")
    bench.add_argument("--eager", action="store_true")
    bench.add_argument("--in-process", action="store_true", help="Start scheduling only after all requests arrive")
    bench.add_argument("--tp", type=int, choices=(1, 4), default=1)
    bench.add_argument("--mtp", type=int, choices=range(4), default=0)
    bench.add_argument("--batch", type=int, default=1)
    bench.add_argument("--input-len", type=int, default=16384)
    bench.add_argument("--output-len", type=int, default=64)
    bench.add_argument("--warmup-steps", type=int, default=4)
    bench.add_argument("--repeats", type=int, default=1)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--prompts", type=Path, help="Optional JSON array of token ID arrays")
    bench.add_argument("--kv-cache-dtype", choices=("bfloat16", "fp8"), default="bfloat16")
    bench.add_argument("--max-num-batched-tokens", type=int, default=2048)
    bench.add_argument("--host-pool-gib", type=int, default=4)
    bench.add_argument("--kv-cache-gib", type=float, default=10)
    check = commands.add_parser("compare")
    check.add_argument("baseline", type=Path)
    check.add_argument("ordered", type=Path)
    check.add_argument("--max-tpot-ratio", type=float, help="Fail if ordered TPOT / baseline TPOT exceeds this value")
    args = parser.parse_args()
    if args.command == "run":
        if args.verify_copy and (not args.ordered or args.tp != 1 or args.mtp or not 1 <= args.batch <= 4):
            bench.error("--verify-copy requires --ordered, TP1, MTP0 and batch 1–4")
        warmup = 0 if args.verify_copy else args.warmup_steps
        if args.kv_cache_gib <= 0 or not math.isfinite(args.kv_cache_gib):
            bench.error("--kv-cache-gib must be a finite positive number")
        if min(args.batch, args.input_len, args.repeats) < 1 or not 0 <= warmup < args.output_len - 2:
            bench.error("Provide positive batch, input length and repeats, with enough output tokens after warmup")
        run(args)
    else:
        result = compare(json.loads(args.baseline.read_bytes()), json.loads(args.ordered.read_bytes()))
        print(json.dumps(result, indent=2))
        if args.max_tpot_ratio is not None and result["tpot_ratio"] > args.max_tpot_ratio:
            raise SystemExit("Ordered decode exceeded the TPOT limit")


if __name__ == "__main__":
    main()
