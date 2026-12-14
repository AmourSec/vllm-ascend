# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare two separate A5 processes using the same reduced GLM-5.2 checkpoint.

    export VLLM_USE_V2_MODEL_RUNNER=1
    python3 benchmarks/hisparse/benchmark_glm52.py run "$MODEL" baseline.json
    python3 benchmarks/hisparse/benchmark_glm52.py run "$MODEL" ord.json --ordered
    python3 benchmarks/hisparse/benchmark_glm52.py compare baseline.json ord.json
    python3 benchmarks/hisparse/benchmark_glm52.py run "$MODEL" on.json --ordered --cpu-prefetch
    python3 benchmarks/hisparse/benchmark_glm52.py compare ord.json on.json --ordered-baseline --require-cpu-prefetch

Use the same options on both runs, e.g. --tp 4 --mtp 3 --batch 4 --input-len 40000.
The default captures FULL_DECODE_ONLY. Add --eager to disable graph capture.
For MTP, add --draft-graph to capture the draft model as well.
For multi-request comparisons use --in-process to submit the entire batch
before the first scheduler step. The default process can start prefill
while the caller is still enqueueing requests.
For a separate untimed byte check on TP1, use --ordered --verify-copy --batch 4
--input-len 8192 --output-len 8 --kv-cache-gib 1. Increase context or decrease
the KV budget if all pages remain resident. Add --cpu-prefetch to measure the
fraction of each follower's miss rows consumed from staging. For a timing
comparison use --ordered --cpu-prefetch --packed-sfa with and without
--fused-refill. Copy instrumentation disables fused attention.
To compare QKV refill paths, keep --ordered --cpu-prefetch and use
--qkv-refill off, split or projection in separate runs without --fused-refill.
Add --audit-accepted-drafts N to the byte check to exercise acceptance of N
drafts followed by a rejection using the synthetic rejection sampler.
For a TP1 decode trace, add --in-process --profile-dir TRACE. Each repetition
captures four full-batch steps after warmup. Summarize device overlap with
python3 benchmarks/hisparse/summarize_prefetch_trace.py TRACE.
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

_PROFILE_STEPS = 4


def engine_options(args):
    # SparseKvPlan's Hot capacity depends on verification width (target plus draft lanes).
    width = args.mtp + 1
    hot_rows = 4096 if width <= 2 else 8192 if width <= 4 else 16384
    hisparse = {"eager_host_mirror": True, "device_buffer_size": hot_rows}
    additional = {"enable_cpu_binding": False}
    if args.ordered:
        additional["hisparse_ordered_plan"] = True
    if args.cpu_prefetch:
        additional["hisparse_cpu_prefetch"] = True
    if getattr(args, "packed_sfa", False):
        additional["hisparse_packed_sfa"] = True
    if getattr(args, "fused_refill", False):
        additional["hisparse_fused_refill"] = True
    if getattr(args, "qkv_refill", "off") != "off":
        additional["hisparse_qkv_refill"] = args.qkv_refill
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
    if args.profile_dir:
        options["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(args.profile_dir.resolve()),
            "torch_profiler_with_stack": False,
        }
    if args.mtp:
        options["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": args.mtp,
            "quantization": "ascend",
            "enforce_eager": not getattr(args, "draft_graph", False),
        }
        if hasattr(args, "audit_accepted_drafts"):
            accepted = args.audit_accepted_drafts
            options["speculative_config"].update(
                rejection_sample_method="synthetic",
                synthetic_acceptance_rates=[1.0] * accepted + [0.0] * (args.mtp - accepted),
            )
    if not args.eager:
        options["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [args.batch * width],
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


def _miss_pairs(counts, packed, source, destination, starts=None):
    # The plan packs the union's descriptors into the first rows of a request.
    # A verification row can therefore carry more misses than its own cold TopK.
    starts = starts if starts is not None else list(range(len(counts) + 1))
    sources, destinations = [], []
    for start, end in zip(starts, starts[1:]):
        refs = sum(token >= 0 for row in packed[start:end] for token in row)
        if sum(counts[start:end]) > refs:
            raise ValueError(f"Invalid ordered miss count for rows {start}:{end}")
        for row in range(start, end):
            count = counts[row]
            if not 0 <= count <= min(len(source[row]), len(destination[row])):
                raise ValueError(f"Invalid ordered miss count for row {row}: {count}")
            sources.extend(source[row][:count])
            destinations.extend(destination[row][:count])
    if len(set(destinations)) != len(destinations):
        raise ValueError("Duplicate live Hot destination")
    return sources, destinations


def _check_current_rows(starts, lengths, slots, logical, packed, misses, route, physical, sfa, block, stride, width):
    """Check each live target lane against its write slot and the final tie-ordered SFA input."""
    hits = [0] * width
    if len(set(slots)) != len(slots) or min(slots) < block:
        raise ValueError("Invalid or aliased current Resident slots")
    for req, (start, end) in enumerate(zip(starts, starts[1:])):
        base = lengths[req] - (end - start)
        for row in range(start, end):
            if any(token >= base for token in packed[row] + misses[row]):
                raise ValueError(f"Current KV entered the cold plan for request {req}, row {row}")
            higher, tied = [], []
            for col, encoded in enumerate(logical[row]):
                if encoded < 0:
                    continue
                token = encoded & 0x3FFFFFFF
                device_row = physical[row][col]
                if token >= base:
                    lane = token - base
                    if lane > row - start:
                        raise ValueError(f"Noncausal current KV for request {req}, row {row}, lane {lane}")
                    slot = slots[start + lane]
                    if route[row][col] != slot or device_row != slot:
                        raise ValueError(f"Wrong current KV slot for request {req}, row {row}, lane {lane}")
                    hits[lane] += 1
                if device_row >= 0:
                    ordered = tied if encoded & 0x40000000 else higher
                    ordered.append(device_row // block * stride + device_row % block)
            ordered = higher + tied
            if sfa[row] != ordered + [-1] * (len(logical[row]) - len(ordered)):
                raise ValueError(f"Incorrect SFA physical indices for request {req}, row {row}")
    return hits


def _verify_group(runtime, names, batch, dma):
    plan = runtime.cache_ops.workspace.ordered
    group = runtime.index_group
    shared = group.shared_topk
    name = names[runtime]
    starts, lengths, slots, mirror, logical = plan.audit
    starts = starts[: batch + 1].cpu().tolist()
    if starts[0] != 0 or any(not 1 <= end - start <= plan.width for start, end in zip(starts, starts[1:])):
        raise ValueError(f"{name} invalid target query offsets: {starts}")
    rows = starts[-1]
    slots = slots[:rows].cpu().tolist()
    mirror = mirror[:rows].cpu().tolist()
    if [dma.get(host) for host in mirror] != slots:
        raise ValueError(f"{name} current write slots differ from the D2H descriptors")
    # A request may use fewer than its maximum number of speculative rows.
    live = [i * plan.width + lane for i in range(batch) for lane in range(starts[i + 1] - starts[i])]

    def aligned(tensor):
        values = tensor[: batch * plan.width].cpu().tolist()
        return [values[i] for i in live]

    # SparseKvPlan publishes a single status for the union at its first row.
    status = plan.scratch[: batch * plan.width].cpu().tolist()
    if any(status[i * plan.width] < 0 for i in range(batch)):
        raise ValueError(f"{name} rejected the ordered plan")
    counts = shared.swap_counts[:rows].cpu().tolist()
    if counts != aligned(plan.counts):
        raise ValueError(f"{name} miss counts differ between SparseKvPlan and HiSparse")
    packed = aligned(plan.packed)
    src, dst = _miss_pairs(
        counts,
        packed,
        shared.swap_host_physical_rows[:rows].cpu().tolist(),
        shared.swap_device_physical_rows[:rows].cpu().tolist(),
        starts,
    )
    if set(mirror).intersection(src) or set(slots).intersection(dst):
        raise ValueError(f"{name} sparse copy overlaps current writes")
    block = runtime.hot.block_size
    stride = runtime.cache_ops.attention_block_stride or runtime.hot.attention_block_stride
    current_hits = _check_current_rows(
        starts,
        lengths[:batch].cpu().tolist(),
        slots,
        logical[:rows].cpu().tolist(),
        packed,
        [row[:n] for row, n in zip(aligned(plan.tokens), counts)],
        aligned(plan.route),
        shared.device_topk_rows[:rows].cpu().tolist(),
        shared.physical_topk_indices[:rows].cpu().tolist(),
        block,
        stride,
        plan.width,
    )
    checked = {}
    for layer in (runtime, *group.followers):
        if layer.resident_source_index != runtime.resident_source_index:
            raise ValueError(f"{names[layer]} does not share the leader's Resident mapping")
        checked[names[layer]] = _check_layer_copy(names[layer], layer, src, dst) if src else 0
    return {
        "misses": counts,
        "hits": sum(token >= 0 for row in packed for token in row) - len(src),
        "current_hits_by_lane": current_hits,
        "checked_bytes": checked,
    }


def _prefetch_stats(names):
    snapshots = {}
    for runtime, name in names.items():
        if not runtime.is_group_leader or runtime.cache_ops.workspace.ordered is None:
            continue
        followers = runtime.index_group.followers
        if len(followers) != 3:
            continue
        prefetch = runtime.cache_ops.prefetch
        if prefetch is None or any(layer.cache_ops.prefetch is not prefetch for layer in followers):
            raise RuntimeError(f"{name} expected a shared CPU prefetcher for all three followers")
        workers, consumers = prefetch.stats(), prefetch.consumption()
        for counters in (workers, consumers):
            if len(counters) != len(followers) or any(len(values) != 3 or min(values) < 0 for values in counters):
                raise RuntimeError(f"{name} invalid CPU worker or device consumption counters")
        snapshots[name] = {
            names[layer]: (*worker, *consumer) for layer, worker, consumer in zip(followers, workers, consumers)
        }
    if not snapshots:
        raise RuntimeError("No ordered CPU prefetch groups were active")
    return snapshots


def _check_prefetch(previous, current, groups):
    expected = {name for name, group in groups.items() if len(group["checked_bytes"]) == 4}
    if set(previous) != expected or set(current) != expected:
        raise RuntimeError("CPU prefetch groups differ from the verified IndexShare groups")
    for name, counters in current.items():
        group = groups[name]
        followers = set(group["checked_bytes"]) - {name}
        if set(previous[name]) != followers or set(counters) != followers:
            raise RuntimeError(f"{name} CPU prefetch counters do not cover all followers")
        misses = sum(group["misses"])
        group["cpu_prefetch"] = {}
        for layer, values in counters.items():
            delta = tuple(after - before for after, before in zip(values, previous[name][layer]))
            completed, cpu_rows, failures, steps, used, fallback = delta
            if min(delta) < 0 or failures:
                raise ValueError(f"{layer} CPU prefetch counters regressed or payload transfer failed: {delta}")
            if steps != 1 or used + fallback != misses:
                raise ValueError(
                    f"{layer} expected one device consumption step and {misses} miss rows, "
                    f"got {steps} steps, {used} staging rows and {fallback} fallback rows"
                )
            group["cpu_prefetch"][layer] = dict(
                worker_completions=completed,
                cpu_h2d_rows=cpu_rows,
                cpu_payload_failures=failures,
                steps_seen=steps,
                consumed_staging_rows=used,
                fallback_rows=fallback,
                consumption_coverage_fraction=used / misses if misses else None,
            )


class CopyAuditWorker:
    """Worker extension for diagnostics between synchronous engine steps."""

    @staticmethod
    def observe_hisparse_plan(plan, starts, lengths, slots, mirror, logical):
        # Snapshot before the next indexer or draft overwrites these buffers.
        # All graph sizes replay into the same long-lived allocation.
        if not hasattr(plan, "audit"):
            requests = plan.identities.numel()
            rows = plan.packed.shape[0]
            plan.audit = (
                starts.new_empty((requests + 1,)),
                lengths.new_empty((requests,)),
                slots.new_empty((rows,)),
                mirror.new_empty((rows,)),
                logical.new_empty(plan.packed.shape),
            )
        real = logical.shape[0]
        inputs = (starts, lengths, slots[:real], mirror[:real], logical)
        for output, data in zip(plan.audit, inputs):
            n = min(data.shape[0], output.shape[0])
            output[:n].copy_(data[:n])

    @staticmethod
    def _audit_targets():
        import torch
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        torch.npu.synchronize()
        worker = getattr(get_kv_transfer_group(), "connector_worker", None)
        if worker is None or not hasattr(worker, "cache_layer_names"):
            raise RuntimeError("Copy verification requires the standalone Ascend HiSparseConnector worker")
        # The target's verification rows are durable by finish_forward. Draft
        # network writes have a separate mirror during the next start_step.
        names = {
            handle.runtime: name
            for handle, name in zip(worker.cache_handles, worker.cache_layer_names)
            if not handle.draft_layer
        }
        return worker, names

    def begin_hisparse_prefetch_audit(self):
        # Warmup, capture and partial batches can all contribute to the counters.
        _, names = self._audit_targets()
        self._hisparse_prefetch_stats = _prefetch_stats(names)

    def verify_hisparse_copy(self, batch, width, cpu_prefetch=False):
        worker, names = self._audit_targets()
        d2h, groups = {}, {}
        for runtime, name in names.items():
            dma = {
                span.destination_start + i: span.source_starts[runtime.resident_source_index] + i
                for span in worker._row_mirrors
                for i in range(span.num_rows)
            }
            if not dma:
                raise ValueError(f"{name} has no live target mirror descriptors")
            d2h[name] = _check_layer_copy(name, runtime, list(dma), list(dma.values()))
            if runtime.is_group_leader and runtime.cache_ops.workspace.ordered is not None:
                if runtime.cache_ops.workspace.ordered.width != width:
                    raise ValueError(f"{name} expected {width} target KV lanes")
                groups[name] = _verify_group(runtime, names, batch, dma)
        if cpu_prefetch:
            current = _prefetch_stats(names)
            _check_prefetch(self._hisparse_prefetch_stats, current, groups)
            self._hisparse_prefetch_stats = current
        return {"groups": groups, "target_d2h_bytes": d2h}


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


def _diagnostic_result(tokens, samples):
    checks = [step["groups"] for step in samples]
    checked = _check_coverage(checks)
    lanes = [group["current_hits_by_lane"] for step in checks for group in step.values()]
    current = [sum(counts) for counts in zip(*lanes)]
    if not all(current):
        raise RuntimeError(f"Some target KV lanes were never selected: {current}. Increase --output-len.")
    result = {
        "token_ids": list(tokens.values()),
        "checks": checks,
        "checked_bytes": checked,
        "current_hits_by_lane": current,
        "target_d2h_bytes": {
            name: sum(step["target_d2h_bytes"][name] for step in samples) for name in samples[0]["target_d2h_bytes"]
        },
    }
    totals = {}
    for step in checks:
        for group in step.values():
            for layer, values in group.get("cpu_prefetch", {}).items():
                counts = totals.setdefault(layer, {})
                for key, value in values.items():
                    if key != "consumption_coverage_fraction":
                        counts[key] = counts.get(key, 0) + value
    if totals:
        for layer, counts in totals.items():
            if "steps_seen" not in counts:
                # Archived blocking reports contain CPU callback counters only.
                if not counts["rows"]:
                    raise RuntimeError(f"{layer} had no successful CPU H2D transfers")
                continue
            if not counts["cpu_h2d_rows"] or not counts["consumed_staging_rows"]:
                raise RuntimeError(
                    f"{layer} requires a real CPU H2D transfer and device consumption of staging rows: {totals}"
                )
            misses = counts["consumed_staging_rows"] + counts["fallback_rows"]
            counts["consumption_coverage_fraction"] = counts["consumed_staging_rows"] / misses
        result["cpu_prefetch"] = totals
    return result


@contextmanager
def _profile_window(model, name):
    import torch

    torch.npu.synchronize()
    model.start_profile(name)
    try:
        yield
    finally:
        try:
            torch.npu.synchronize()
        finally:
            model.stop_profile()


def decode(
    engine,
    prompts,
    sampling,
    warmup_steps,
    verify=None,
    begin_verify=None,
    profile=None,
    audit_emissions=False,
    required_prefix=None,
):
    """Measure synchronous engine calls only while all requests are decoding."""
    with ExitStack() as stack:
        return _decode(
            engine,
            prompts,
            sampling,
            warmup_steps,
            verify,
            begin_verify,
            profile,
            stack,
            audit_emissions,
            required_prefix,
        )


def _decode(
    engine, prompts, sampling, warmup_steps, verify, begin_verify, profile, stack, audit_emissions, required_prefix
):
    ids = [f"bench-{i}" for i in range(len(prompts))]
    for rid, prompt in zip(ids, prompts):
        engine.add_request(rid, prompt, sampling)
    tokens = {rid: [] for rid in ids}
    finished = set()
    first_output_steps = [None] * len(ids)
    cached = {}
    step_index = 0
    samples = []
    decode_emitted_tokens = []
    timed = verify is None and profile is None
    while engine.has_unfinished_requests():
        if required_prefix is not None and len(cached) < len(ids) and step_index >= 2 * len(ids) + 2:
            raise RuntimeError("Shared prefix admission stalled")
        full_batch = not finished and all(tokens.values())
        if full_batch and begin_verify is not None:
            begin_verify()
            begin_verify = None
        if profile is not None and full_batch and not warmup_steps and not samples:
            stack.enter_context(profile())
        start = time.perf_counter_ns() if timed else 0
        outputs = engine.step()
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6 if timed else 0
        emitted = 0
        for output in outputs:
            rid = output.request_id
            current = list(output.outputs[0].token_ids)
            if current and not tokens[rid]:
                first_output_steps[ids.index(rid)] = step_index
                if required_prefix is not None:
                    if output.num_cached_tokens != required_prefix:
                        raise RuntimeError(
                            f"{rid}: expected {required_prefix} cached tokens, got {output.num_cached_tokens}"
                        )
                    cached[rid] = output.num_cached_tokens
            emitted += len(current) - len(tokens[rid])
            tokens[rid] = current
            if output.finished:
                finished.add(rid)
        step_index += 1
        if audit_emissions and full_batch:
            decode_emitted_tokens.append(emitted)
        if full_batch and not finished:
            if {output.request_id for output in outputs} != set(ids) or emitted < len(ids):
                raise RuntimeError("Interrupted full-batch decode. Check for preemption or insufficient KV capacity.")
            if verify is not None:
                samples.append(verify())
            elif warmup_steps:
                warmup_steps -= 1
            elif profile is not None:
                if len(samples) < _PROFILE_STEPS:
                    samples.append(step_index - 1)
                    if len(samples) == _PROFILE_STEPS:
                        stack.close()
            else:
                samples.append({"ms": elapsed_ms, "tokens": emitted})
    if len(finished) != len(ids) or any(len(row) != sampling.max_tokens for row in tokens.values()):
        raise RuntimeError("Generation ended without the requested number of output tokens")
    if verify is not None:
        result = _diagnostic_result(tokens, samples)
        if audit_emissions:
            result["decode_emitted_tokens"] = decode_emitted_tokens
        return result
    if profile is not None:
        if len(samples) != _PROFILE_STEPS:
            raise RuntimeError("Too few full-batch steps for the decode trace. Increase --output-len.")
        return {"token_ids": list(tokens.values()), "profiled_steps": samples, "first_output_steps": first_output_steps}
    if not samples:
        raise RuntimeError("No steady full-batch decode steps. Increase --output-len or reduce --warmup-steps.")
    result = {"token_ids": [tokens[rid] for rid in ids], "steps": samples, "first_output_steps": first_output_steps}
    if required_prefix is not None:
        result["cached_tokens"] = [cached[rid] for rid in ids]
    return result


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


def _check_audit_acceptance(args, runs, counters):
    names = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    metrics = {name: counters.get(f"vllm:spec_decode_{name}") for name in names}
    # Core 0.34 reports scheduled draft tokens and accepted tokens. Check
    # the separate verification count only when the engine publishes it.
    if "vllm:spec_decode_num_verified_tokens" in counters:
        metrics["num_verified_tokens"] = counters["vllm:spec_decode_num_verified_tokens"]
    if any(not isinstance(n, (int, float)) or not math.isfinite(n) or n != int(n) for n in metrics.values()):
        raise ValueError(f"Missing or invalid speculative decoding counters: {metrics}")
    drafts, proposed, accepted = (metrics[name] for name in names)
    prefix = args.audit_accepted_drafts
    if not (
        0 < accepted < proposed <= drafts * args.mtp
        and accepted <= drafts * prefix
        and ("num_verified_tokens" not in metrics or accepted < metrics["num_verified_tokens"] <= proposed)
    ):
        raise ValueError(f"Unexpected speculative decoding counters: {metrics}")
    full_step = args.batch * (prefix + 1)
    observed_accepted = 0
    for run in runs:
        emitted = run["decode_emitted_tokens"]
        # Once the first request finishes, further calls can use a partial batch.
        # The last full-batch call can be truncated by the output token limit.
        if len(emitted) < 2 or any(n != full_step for n in emitted[:-1]) or not 0 < emitted[-1] <= full_step:
            raise ValueError(f"Unexpected full-batch decode emissions for {prefix} accepted drafts: {emitted}")
        observed_accepted += sum(max(0, n - args.batch) for n in emitted)
    if accepted < observed_accepted:
        raise ValueError(f"Reported {accepted} accepted drafts for at least {observed_accepted} emitted drafts")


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
    excluded = (
        "command",
        "ordered",
        "cpu_prefetch",
        "draft_graph",
        "packed_sfa",
        "fused_refill",
        "qkv_refill",
        "output",
        "model",
        "prompts",
        "verify_copy",
        "profile_dir",
    )
    workload = {k: v for k, v in vars(args).items() if k not in excluded}
    options = engine_options(args)
    audit_emissions = hasattr(args, "audit_accepted_drafts")
    if audit_emissions:
        spec = options["speculative_config"]
        workload.update(
            rejection_sample_method=spec["rejection_sample_method"],
            synthetic_acceptance_rates=spec["synthetic_acceptance_rates"],
        )
    workload["model"] = str(args.model.resolve())
    workload["prompt_sha256"] = hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest()
    if args.profile_dir:
        workload["profiled"] = True
        args.profile_dir.mkdir(parents=True, exist_ok=True)
    params = dict(temperature=0, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    model = LLM(**options)
    try:
        # Prime all prefixes to avoid skew from sequential chunked prefill at long context.
        model.generate(prompts, SamplingParams(max_tokens=1, **params), use_tqdm=False)
        sampling = SamplingParams(max_tokens=args.output_len, **params)

        def begin_verify():
            model.collective_rpc("begin_hisparse_prefetch_audit")

        def verify():
            (report,) = model.collective_rpc("verify_hisparse_copy", args=(args.batch, args.mtp + 1, args.cpu_prefetch))
            return report

        runs = [
            decode(
                model.llm_engine,
                prompts,
                sampling,
                args.warmup_steps,
                verify=verify if args.verify_copy else None,
                begin_verify=begin_verify if args.verify_copy and args.cpu_prefetch else None,
                profile=partial(_profile_window, model, f"hisparse_decode_{i}") if args.profile_dir else None,
                audit_emissions=audit_emissions,
            )
            for i in range(args.repeats)
        ]
        metrics = {
            m.name: getattr(m, "value", None)
            for m in model.get_metrics()
            if m.name.startswith(("vllm:hisparse_", "vllm:spec_decode_"))
        }
    finally:
        model.llm_engine.engine_core.shutdown()
    if audit_emissions:
        _check_audit_acceptance(args, runs, metrics)
    counters = {name: value for name, value in metrics.items() if isinstance(value, (int, float))}
    if args.verify_copy:
        fields = ["checked_bytes", "current_hits_by_lane", "target_d2h_bytes"]
        if args.cpu_prefetch:
            fields.append("cpu_prefetch")
        summary = {f"{key}_per_run": [item[key] for item in runs] for key in fields}
    elif args.profile_dir:
        summary = {
            "profile_dir": str(args.profile_dir.resolve()),
            "profiled_steps": [r["profiled_steps"] for r in runs],
        }
    else:
        summary = summarize([sample for item in runs for sample in item["steps"]], args.batch)
    report = dict(
        ordered=args.ordered,
        draft_graph=args.draft_graph,
        cpu_prefetch=args.cpu_prefetch,
        packed_sfa=getattr(args, "packed_sfa", False),
        fused_refill=getattr(args, "fused_refill", False),
        qkv_refill=getattr(args, "qkv_refill", "off"),
        workload=workload,
        summary=summary,
        counters=counters,
        runs=runs,
    )
    with args.output.open("x") as dest:
        json.dump(report, dest, indent=2)
    print(json.dumps({"output": str(args.output), "summary": summary, "counters": counters}))


def compare(baseline, ordered, *, ordered_baseline=False, require_cpu_prefetch=False):
    if any(report["workload"].get("profiled") for report in (baseline, ordered)):
        raise ValueError("Profiled runs cannot be used for performance comparisons")
    if any("tpot_ms" not in report["summary"] for report in (baseline, ordered)):
        raise ValueError("Untimed copy checks cannot be used for performance comparisons")
    if baseline["ordered"] != ordered_baseline or not ordered["ordered"] or baseline["workload"] != ordered["workload"]:
        raise ValueError("Expected baseline and ordered reports from identical workloads")
    # Reports from before CPU prefetch was introduced omit the flag.
    if require_cpu_prefetch and (
        baseline.get("cpu_prefetch", False) is not False or ordered.get("cpu_prefetch") is not True
    ):
        raise ValueError("Expected CPU prefetch disabled in the baseline and enabled in the candidate")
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
    bench.add_argument("--cpu-prefetch", action="store_true", help="Enable CPU prefetch for ordered IndexShare groups")
    bench.add_argument(
        "--packed-sfa", action="store_true", help="Read BF16 KV directly with the PA_BSND_PACKED operator build"
    )
    bench.add_argument("--fused-refill", action="store_true", help="Fuse CPU packet scatter into packed BF16 SFA")
    bench.add_argument(
        "--qkv-refill",
        choices=("off", "split", "projection"),
        default="off",
        help="Fuse CPU packet scatter with the QKV A output split or MXFP8 projection",
    )
    bench.add_argument("--verify-copy", action="store_true", help="Untimed TP1 current KV and bidirectional byte audit")
    bench.add_argument(
        "--audit-accepted-drafts",
        type=int,
        default=argparse.SUPPRESS,
        help="Force a partial draft prefix in a copy audit",
    )
    bench.add_argument("--profile-dir", type=Path, help="Capture four steady decode steps per run on TP1 in-process")
    bench.add_argument("--eager", action="store_true")
    bench.add_argument("--draft-graph", action="store_true", help="Enable ACL graph replay for the MTP drafter")
    bench.add_argument("--in-process", action="store_true", help="Start scheduling only after all requests arrive")
    bench.add_argument("--tp", type=int, choices=(1, 4), default=1)
    bench.add_argument("--mtp", type=int, choices=range(8), default=0, help="Number of speculative draft tokens")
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
    check.add_argument("--ordered-baseline", action="store_true", help="Compare two revisions with --ordered enabled")
    check.add_argument("--require-cpu-prefetch", action="store_true", help="Require CPU prefetch on the candidate only")
    check.add_argument("--max-tpot-ratio", type=float, help="Fail if ordered TPOT / baseline TPOT exceeds this value")
    args = parser.parse_args()
    if args.command == "run":
        if args.draft_graph and (not args.mtp or args.eager):
            bench.error("--draft-graph requires --mtp > 0 and is incompatible with --eager")
        if hasattr(args, "audit_accepted_drafts") and (
            not args.verify_copy or not 0 < args.audit_accepted_drafts < args.mtp
        ):
            bench.error("--audit-accepted-drafts requires --verify-copy and a value strictly between zero and --mtp")
        if args.profile_dir and (args.tp != 1 or not args.in_process or args.verify_copy):
            bench.error("--profile-dir requires TP1 and --in-process and is incompatible with --verify-copy")
        if args.cpu_prefetch and not args.ordered:
            bench.error("--cpu-prefetch requires --ordered")
        if args.packed_sfa and not args.cpu_prefetch:
            bench.error("--packed-sfa requires --cpu-prefetch")
        if args.qkv_refill != "off" and not args.cpu_prefetch:
            bench.error("--qkv-refill requires --cpu-prefetch")
        if args.qkv_refill != "off" and args.fused_refill:
            bench.error("--qkv-refill is incompatible with --fused-refill")
        if args.fused_refill and (not args.packed_sfa or args.verify_copy):
            bench.error("--fused-refill requires --packed-sfa and is incompatible with --verify-copy instrumentation")
        if args.verify_copy and (not args.ordered or args.tp != 1 or not 1 <= args.batch <= 4):
            bench.error("--verify-copy requires --ordered, TP1 and batch 1–4")
        warmup = 0 if args.verify_copy else args.warmup_steps
        if args.kv_cache_gib <= 0 or not math.isfinite(args.kv_cache_gib):
            bench.error("--kv-cache-gib must be a finite positive number")
        if min(args.batch, args.input_len, args.repeats) < 1 or not 0 <= warmup < args.output_len - 2:
            bench.error("Provide positive batch, input length and repeats, with enough output tokens after warmup")
        run(args)
    else:
        result = compare(
            json.loads(args.baseline.read_bytes()),
            json.loads(args.ordered.read_bytes()),
            ordered_baseline=args.ordered_baseline,
            require_cpu_prefetch=args.require_cpu_prefetch,
        )
        print(json.dumps(result, indent=2))
        if args.max_tpot_ratio is not None and result["tpot_ratio"] > args.max_tpot_ratio:
            raise SystemExit("Ordered decode exceeded the TPOT limit")


if __name__ == "__main__":
    main()
