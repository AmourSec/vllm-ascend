# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare mapped, asynchronous HiSparse sends on one card with fixed full-batch windows.

Run this script separately for grouped and layerwise sends. With --diagnose
the worker records CPU timestamps and device source counts. Only runs without
instrumentation produce a TPOT. See README.md for the same-card experiment.
"""

import argparse
import hashlib
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

from benchmark_glm52 import CopyAuditWorker, _profile_window, engine_options, summarize


class SendWorker:
    """Collect only at window boundaries. Drain outstanding work after the device has retired."""

    def send_snapshot(self, mode, diagnose):
        _, names = CopyAuditWorker._audit_targets()
        if mode == "mte":
            if diagnose or any(layer.cache_ops.prefetch is not None for layer in names):
                raise RuntimeError("MTE baseline must not use CPU prefetch or send diagnostics")
            # The GLM-18 shared-prefix benchmark also has an unordered group at 2-5.
            # Validate only the three complete ordered groups, including follower order.
            groups = []
            for layer in names:
                if not layer.is_group_leader or layer.cache_ops.workspace.ordered is None:
                    continue
                members = (layer, *layer.index_group.followers)
                groups.append([int(names[m].split(".layers.")[1].split(".")[0]) for m in members])
            if sorted(groups) != [[6, 7, 8, 9], [10, 11, 12, 13], [14, 15, 16, 17]]:
                raise RuntimeError(f"Unexpected ordered IndexShare groups for the MTE baseline: {groups}")
            return {}
        drained = set()
        layers = {}
        for runtime in names:
            if not runtime.is_group_leader or runtime.cache_ops.prefetch is None:
                continue
            binding = runtime.cache_ops.prefetch
            storage = binding.storage
            if storage.native_control is None or storage.layerwise != (mode == "layerwise"):
                raise RuntimeError("Both trials must use the requested native mapped transport")
            if (binding.totals is not None) != diagnose:
                raise RuntimeError("Inconsistent instrumentation")
            if id(storage) not in drained:
                storage.worker.drain()
                drained.add(id(storage))
            if not binding.jobs:
                raise RuntimeError("No captured follower jobs")
            stats = binding.stats()
            observed = binding.consumption() if diagnose else [None] * 3
            for i, follower in enumerate(runtime.index_group.followers):
                if follower.cache_ops.prefetch is not binding:
                    raise RuntimeError("Unexpected prefetch binding")
                layer = names[follower].split(".layers.")[1].split(".")[0]
                histories = {}
                if diagnose:
                    for rows, jobs in binding.jobs.items():
                        jobs[i].enable_trace()
                        histories[rows] = list(jobs[i].trace())
                layers[layer] = dict(worker=stats[i], device=observed[i], histories=histories)
        if not layers:
            raise RuntimeError("No active IndexShare groups")
        return layers


class MeasuredSendWorker(SendWorker):
    @staticmethod
    def observe_hisparse_plan(*args):
        """Enable the existing in-kernel per-AIV counters without any extra plan copies."""


def difference(before, after, steps, diagnose):
    if before.keys() != after.keys():
        raise ValueError("IndexShare layers changed during decode")
    result = {}
    for name, a in before.items():
        b = after[name]
        calls, moved, failed = (y - x for x, y in zip(a["worker"], b["worker"], strict=True))
        if not 0 < calls <= steps or failed or moved < 0:
            raise ValueError(f"Layer {name} worker delta {calls}, {moved}, {failed}")
        data = result[name] = dict(calls=calls, h2d=moved, failures=failed)
        if not diagnose:
            continue
        seen, staged, mte = (y - x for x, y in zip(a["device"], b["device"], strict=True))
        if seen != steps or not 0 <= staged <= moved <= staged + mte:
            raise ValueError(f"Layer {name} observed {seen} steps, {staged} staging, {mte} MTE for {moved} sent")
        records = []
        for rows, values in b["histories"].items():
            start = len(a["histories"].get(rows, []))
            records.extend(values[j : j + 6] for j in range(start, len(values), 6))
        if len(records) != calls or any(len(row) != 6 or sorted(row[:5]) != row[:5] or row[5] < 0 for row in records):
            raise ValueError(f"Layer {name} trace incomplete or clock changed")
        if sum(row[5] for row in records) != moved:
            raise ValueError(f"Layer {name} transfer size mismatch")
        data.update(staged=staged, mte=mte, misses=staged + mte, trace=sorted(records))
    return result


def run_window(model, prompts, sampling, args, steps, profiling=False):
    """Time only consecutive engine.step calls after all requests and the complete warmup."""
    engine = model.llm_engine
    ids = [f"send-{i}" for i in range(len(prompts))]
    for request, prompt in zip(ids, prompts, strict=True):
        engine.add_request(request, prompt, sampling)
    first = {}
    cached = {}
    required_prefix = getattr(args, "required_prefix", 0)
    tokens = {rid: [] for rid in ids}
    done = set()
    samples = []
    step = 0
    warmup = args.warmup_steps

    def advance(record=False):
        nonlocal step
        start = time.perf_counter_ns() if record else 0
        outputs = engine.step()
        elapsed = time.perf_counter_ns() - start if record else 0
        for output in outputs:
            rid = output.request_id
            current = output.outputs[0].token_ids
            if current and rid not in first:
                if required_prefix:
                    if output.num_cached_tokens != required_prefix:
                        raise ValueError(
                            f"{rid} expected {required_prefix} cached tokens, saw {output.num_cached_tokens}"
                        )
                    cached[rid] = output.num_cached_tokens
                first[rid] = step
            tokens[rid] = list(current)
            if output.finished:
                done.add(rid)
        step += 1
        return outputs, elapsed

    def snapshot():
        (state,) = model.collective_rpc("send_snapshot", args=(args.mode, args.diagnose))
        return state

    while len(first) != len(ids) or warmup:
        if required_prefix and len(first) < len(ids) and step >= 2 * len(ids) + 2:
            raise ValueError("Expected a shared prefix and prompt admission without preemption")
        if done or not engine.has_unfinished_requests():
            raise ValueError("Insufficient output length for warmup")
        if len(first) == len(ids):
            warmup -= 1
        advance()
    timed = not args.diagnose and not profiling
    before = snapshot()
    first_step = step
    with _profile_window(model, "send_mode") if profiling else nullcontext():
        for _ in range(steps):
            previous = [len(tokens[rid]) for rid in ids]
            outputs, ns = advance(record=timed)
            if done or {o.request_id for o in outputs} != set(ids):
                raise ValueError("Interrupted full-batch window")
            if any(len(tokens[rid]) - old != 1 for rid, old in zip(ids, previous, strict=True)):
                raise ValueError("Expected exactly one token per request and step")
            if timed:
                samples.append(dict(ms=ns / 1e6, tokens=len(ids)))
    layers = difference(before, snapshot(), steps, args.diagnose)
    while engine.has_unfinished_requests():
        advance()
    if done != set(ids) or any(len(seq) != args.output_len for seq in tokens.values()):
        raise ValueError("Incomplete generation")
    report = dict(
        first_output_steps=[first[rid] for rid in ids],
        first_step=first_step,
        steps=steps,
        token_ids=[tokens[rid] for rid in ids],
        layers=layers,
    )
    if required_prefix:
        report["cached_tokens"] = [cached[rid] for rid in ids]
    if samples:
        report.update(samples=samples, summary=summarize(samples, args.batch))
    return report


def load_inputs(args):
    """Tokenize reconstructed prompts as-is, without duplicating, padding or wrapping them in a chat template."""
    if args.dataset is None:
        if args.lines is not None:
            raise ValueError("--lines requires --dataset")
        rng = random.Random(args.seed)
        return [rng.choices(range(256, 32000), k=args.input_len) for _ in range(args.batch)], None
    if (
        not args.lines
        or len(args.lines) != args.batch
        or len(set(args.lines)) != args.batch
        or min(args.lines) < 1
        or args.input_len < 1
    ):
        raise ValueError("Provide one distinct, positive JSONL line per request and a positive input length")
    from tokenizers import Tokenizer

    tokenizer_path = args.model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    rows = {}
    digest = hashlib.sha256()
    with args.dataset.open("rb") as src:
        for line, raw in enumerate(src, 1):
            digest.update(raw)
            if line not in args.lines:
                continue
            text = json.loads(raw)["prompt"]
            if not isinstance(text, str):
                raise ValueError(f"Expected a reconstructed string prompt at line {line}")
            ids = tokenizer.encode(text, add_special_tokens=True).ids
            if len(ids) < args.input_len:
                raise ValueError(f"Line {line} has {len(ids)} tokens, need {args.input_len}")
            rows[line] = ids[: args.input_len], len(ids), hashlib.sha256(text.encode()).hexdigest()
    if len(rows) != args.batch:
        raise ValueError("Some requested JSONL lines are missing")
    inputs, lengths, hashes = zip(*(rows[i] for i in args.lines), strict=True)
    if len({tuple(ids) for ids in inputs}) != args.batch:
        raise ValueError("Duplicate token prefixes would change prefix sharing")
    info = dict(
        file=args.dataset.name,
        source_sha256=digest.hexdigest(),
        lines=args.lines,
        prompt_sha256s=list(hashes),
        lengths=list(lengths),
        tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        add_special_tokens=True,
    )
    return list(inputs), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["grouped", "layerwise"], required=True)
    parser.add_argument("--dataset", type=Path, help="JSONL containing reconstructed prompt strings")
    parser.add_argument("--lines", type=int, nargs="+", help="One-based JSONL line numbers in request order")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--input-len", type=int, default=65536)
    parser.add_argument("--output-len", type=int, default=416)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kv-cache-gib", type=float, default=2.75)
    parser.add_argument("--host-pool-gib", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--profile-dir", type=Path)
    parser.set_defaults(
        ordered=True, cpu_prefetch=True, verify_copy=False, eager=False, tp=1, mtp=0, kv_cache_dtype="bfloat16"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.profile_dir and not args.diagnose:
        parser.error("--profile-dir requires --diagnose")
    if (
        min(args.batch, args.repeats, args.warmup_steps, args.steps) < 1
        or args.output_len < args.steps + args.warmup_steps + 2
    ):
        parser.error("A full window needs warmup plus all measured steps and two boundary tokens")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    inputs, dataset = load_inputs(args)
    prompts = [TokensPrompt(prompt_token_ids=seq) for seq in inputs]
    excluded = ("mode", "output", "model", "profile_dir", "dataset", "lines")
    workload = {k: v for k, v in vars(args).items() if k not in excluded}
    if dataset is not None:
        workload["dataset"] = dataset
    workload["model"] = str(args.model.resolve())
    workload["prompt_sha256"] = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    workload["profile"] = bool(args.profile_dir)
    options = engine_options(args)
    options["additional_config"]["hisparse_cpu_prefetch_layerwise"] = args.mode == "layerwise"
    worker = MeasuredSendWorker if args.diagnose else SendWorker
    options["worker_extension_cls"] = f"{Path(__file__).stem}.{worker.__name__}"
    params = dict(temperature=0, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    model = LLM(**options)
    try:
        model.generate(prompts, SamplingParams(max_tokens=1, **params), use_tqdm=False)
        sampling = SamplingParams(max_tokens=args.output_len, **params)
        report = dict(mode=args.mode, workload=workload, device=torch.npu.get_device_name(0), runs=[])
        for repeat in range(args.repeats):
            trial = run_window(model, prompts, sampling, args, args.steps)
            report["runs"].append(trial)
            print(f"Completed repeat {repeat + 1}: {trial.get('summary', 'diagnostic')}", flush=True)
        if not args.diagnose:
            report["summary"] = summarize([s for r in report["runs"] for s in r["samples"]], args.batch)
        with args.output.open("x") as dest:
            json.dump(report, dest)
        if args.profile_dir:
            # A separate trace window cannot perturb the previous measurement.
            report["profile"] = run_window(model, prompts, sampling, args, args.steps, profiling=True)
            with args.output.with_suffix(".profile.json").open("x") as dest:
                json.dump(report, dest)
    finally:
        model.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
