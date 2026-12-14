# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared 125 Ki-token GLM-5.2 trace comparison for the 11-layer Ascend benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from benchmark_glm52 import CopyAuditWorker, decode, engine_options, summarize

GIB = 1 << 30
BATCHES = (4, 8, 16)
PAGE = 128
PROMPT = 125 * 1024
CACHED = PROMPT - PAGE
CHUNK = 256
KV_GIB = 10
# A large shared pool can keep the entire prompt resident at B4 and B8.
PRESSURE_GIB = {4: 2.75, 8: 4.75}
HOST_GIB = 8
TORCH_LIMIT = 78


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trace_input(model, source, line_number):
    from tokenizers import Tokenizer

    tokenizer_path = model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    with source.open("rb") as stream:
        raw = next((row for line, row in enumerate(stream, 1) if line == line_number), None)
    if raw is None:
        raise ValueError("Missing JSONL record")
    text = json.loads(raw)["prompt"]
    ids = tokenizer.encode(text, add_special_tokens=True).ids
    if len(ids) < PROMPT:
        raise ValueError(f"Expected at least {PROMPT} tokens, found {len(ids)}")
    return ids[:PROMPT], dict(
        file=source.name,
        line=line_number,
        prompt_length=len(ids),
        prompt_sha256=digest(text.encode()),
        tokenizer_sha256=digest(tokenizer_path.read_bytes()),
    )


def output_length(mtp):
    # Longer single-token decode sustains misses beyond the initial refill.
    return 96 if mtp else 192


def capacity(batch, mtp, kv_gib=KV_GIB):
    """11 target layers + draft, 4 padded device layers and 6 independently paged groups."""
    shared = CACHED // PAGE
    private = (PROMPT + output_length(mtp) + mtp + PAGE) // PAGE - shared + 1  # Include a spare COW page.
    hot = 16384 if mtp else 4096
    per_group = hot // PAGE + 2 + CHUNK // PAGE  # Hot, active tail, in-flight prefill.
    device = 1 + shared + batch * (private + 6 * per_group)
    host = 1 + shared + batch * private
    device_cap = int(kv_gib * GIB) // (4 * PAGE * 1152)
    host_cap = HOST_GIB * GIB // (12 * PAGE * 1152)
    if device >= device_cap or host >= host_cap:
        raise RuntimeError("Shared prefix exceeds the fixed KV allocation")
    return dict(device_blocks=device, max_device=device_cap, host_blocks=host, max_host=host_cap)


def memory_check(torch, phase, minimum, trim=False):
    torch.npu.synchronize()
    if trim:
        torch.npu.empty_cache()
    free, total = torch.npu.mem_get_info(0)
    reserved = torch.npu.memory_reserved(0)
    peak = torch.npu.max_memory_reserved(0)
    record = dict(
        phase=phase,
        free=free,
        total=total,
        reserved=reserved,
        peak_reserved=peak,
        allocated=torch.npu.memory_allocated(0),
        peak_allocated=torch.npu.max_memory_allocated(0),
    )
    print("Memory", json.dumps(record), flush=True)
    if free < minimum * GIB or free + reserved - peak < 10 * GIB or peak > TORCH_LIMIT * GIB:
        raise RuntimeError(f"Insufficient NPU headroom at {phase}")
    return record


class TransferWorker:
    """Sample actual worker transfers outside the timed decode calls."""

    def transfer_counts(self):
        _, names = CopyAuditWorker._audit_targets()
        counters = {}
        for runtime in names:
            if not runtime.is_group_leader or runtime.cache_ops.prefetch is None:
                continue
            binding = runtime.cache_ops.prefetch
            binding.storage.worker.drain()
            stats = binding.stats()
            if binding.totals is not None:
                stats = [s + c for s, c in zip(stats, binding.consumption(), strict=True)]
            for layer, values in zip(runtime.index_group.followers, stats, strict=True):
                counters[names[layer]] = values
        if not counters:
            raise RuntimeError("Missing CPU prefetch group")
        return counters


class MeasuredTransferWorker(TransferWorker):
    @staticmethod
    def observe_hisparse_plan(*args):
        """Enable the existing per-AIV consumption counters without copying the plan."""


def snapshot(llm, prefetch, measure=False):
    result = {
        m.name: m.value
        for m in llm.get_metrics()
        if m.name.startswith("vllm:spec_decode_") and isinstance(getattr(m, "value", None), (int, float))
    }
    if prefetch:
        (counts,) = llm.collective_rpc("transfer_counts")
        fields = ("completed", "h2d_rows", "failed")
        if measure:
            fields += ("seen", "staged", "mte")
        for layer, values in counts.items():
            for name, value in zip(fields, values, strict=True):
                result[f"{layer}/{name}"] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--line", type=int, default=20)
    parser.add_argument("--mtp", type=int, choices=(0, 4, 5, 6, 7), required=True)
    parser.add_argument("--draft-graph", action="store_true", help="Enable ACL graph replay for the MTP drafter")
    parser.add_argument("--stage", choices=("native", "s1", "s2", "s3"), required=True)
    parser.add_argument(
        "--measure-consumption", action="store_true", help="Count staging and MTE rows in each s3 follower kernel"
    )
    parser.add_argument(
        "--pressure-batch",
        type=int,
        choices=tuple(PRESSURE_GIB),
        help="Run only one small batch with a smaller fixed device pool to exercise H2D",
    )
    cli = parser.parse_args()
    if cli.draft_graph and not cli.mtp:
        parser.error("--draft-graph requires --mtp > 0")
    if cli.measure_consumption and cli.stage != "s3":
        parser.error("--measure-consumption requires --stage s3")
    if not cli.mtp and cli.pressure_batch:
        parser.error("--mtp 0 already uses the 3 GiB pressure configuration for B4/B8/B16")
    config = json.loads((cli.model / "config.json").read_bytes())
    if (config["num_hidden_layers"], config["num_nextn_predict_layers"], config["index_topk"]) != (11, 1, 2048):
        raise ValueError("Capacity estimates require the 11-layer GLM-5.2 MTP checkpoint")
    ids, dataset = trace_input(cli.model, cli.source, cli.line)
    batches = (cli.pressure_batch,) if cli.pressure_batch else BATCHES
    kv_gib = PRESSURE_GIB.get(cli.pressure_batch, KV_GIB) if cli.mtp else 3
    paths = {b: cli.results / f"mtp{cli.mtp}_b{b}_{cli.stage}.json" for b in batches}
    for batch, path in paths.items():
        print("Capacity", batch, capacity(batch, cli.mtp, kv_gib), flush=True)
        if path.exists():
            raise FileExistsError(path)
    cli.results.mkdir(parents=True, exist_ok=True)
    work = dict(
        model=str(cli.model.resolve()),
        tp=1,
        eager=False,
        in_process=True,
        input_len=PROMPT,
        output_len=output_length(cli.mtp),
        seed=42,
        mtp=cli.mtp,
        warmup_steps=4 if cli.mtp else 16,
        repeats=2 if cli.mtp else 3,
        kv_cache_dtype="bfloat16",
        kv_cache_gib=kv_gib,
        host_pool_gib=HOST_GIB,
        max_num_batched_tokens=CHUNK,
        max_num_seqs=max(batches),
    )
    ordered = cli.stage != "native"
    prefetch = cli.stage == "s3"
    args = SimpleNamespace(
        **work,
        batch=max(batches),
        ordered=ordered,
        cpu_prefetch=prefetch,
        draft_graph=cli.draft_graph,
        verify_copy=False,
        profile_dir=None,
    )
    args.model = cli.model
    options = engine_options(args)
    options["compilation_config"]["cudagraph_capture_sizes"] = [b * (cli.mtp + 1) for b in batches]
    if prefetch:
        worker = MeasuredTransferWorker if cli.measure_consumption else TransferWorker
        options["worker_extension_cls"] = f"benchmark_shared_mtp.{worker.__name__}"

    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    memory = [memory_check(torch, "before_load", 90)]
    torch.npu.set_per_process_memory_fraction(TORCH_LIMIT * GIB / memory[0]["total"], 0)
    params = dict(temperature=0, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    llm = LLM(**options)
    try:
        memory.append(memory_check(torch, "after_load", 16))
        probes = []
        for size in (16, 8):
            (probe,) = llm.generate(
                [TokensPrompt(prompt_token_ids=list(ids))], SamplingParams(max_tokens=size, **params), use_tqdm=False
            )
            probes.append(probe.num_cached_tokens)
            print("Cached prefix", size, probes[-1], flush=True)
            if size == 8 and probes[-1] != CACHED:
                raise RuntimeError("Aborting before batch expansion: missing shared prefix")
            memory.append(memory_check(torch, f"probe_{size}", 14, trim=True))
        for batch, path in paths.items():
            memory.append(memory_check(torch, f"before_B{batch}", 14, trim=True))
            prompts = [TokensPrompt(prompt_token_ids=list(ids)) for _ in range(batch)]
            sampling = SamplingParams(max_tokens=work["output_len"], **params)
            before = snapshot(llm, prefetch, cli.measure_consumption)
            runs = []
            for rep in range(work["repeats"]):
                runs.append(decode(llm.llm_engine, prompts, sampling, work["warmup_steps"], required_prefix=CACHED))
                memory.append(memory_check(torch, f"B{batch}_{rep + 1}", 10))
            after = snapshot(llm, prefetch, cli.measure_consumption)
            counters = {k: v - before.get(k, 0) for k, v in after.items()}
            if any(v < 0 for v in counters.values()):
                raise RuntimeError(f"Counter regression: {counters}")
            if any(v for k, v in counters.items() if k.endswith("/failed")):
                print("CPU prefetch reported unsuccessful payloads", counters, flush=True)
            report = dict(
                ordered=ordered,
                draft_graph=cli.draft_graph,
                cpu_prefetch=prefetch,
                measure_consumption=cli.measure_consumption,
                workload=dict(work, batch=batch, prompt_sha256=digest(json.dumps([ids] * batch).encode())),
                device=torch.npu.get_device_name(0),
                capacity=capacity(batch, cli.mtp, kv_gib),
                memory=memory,
                dataset=dataset,
                prefix_probes=probes,
                counters=counters,
                runs=runs,
                summary=summarize([s for run in runs for s in run["steps"]], batch),
            )
            with path.open("x") as stream:
                json.dump(report, stream, indent=2)
            print(path.name, report["summary"], counters, flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
