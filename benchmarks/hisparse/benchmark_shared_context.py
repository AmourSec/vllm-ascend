# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a bounded shared-prefix 125 Ki-token GLM-18 comparison on a single 950DT."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from benchmark_glm52 import engine_options, summarize
from benchmark_send_mode import MeasuredSendWorker, SendWorker, load_inputs, run_window

GIB = 1 << 30
BATCHES = (4, 8, 16)
PROMPT = 128000
CACHED = 127872
KV_GIB = 3.0
HOST_GIB = 8
OUTPUT = 416


def capacity(batch):
    """Bound private tail pages including COW, active pages and two pages of in-flight input."""
    shared = CACHED // 128
    tail = (PROMPT + OUTPUT + 1 + 127) // 128 - shared
    device = 1 + shared + batch * (tail + 1 + 6 * (32 + 2 + 2))
    host = 1 + shared + batch * (tail + 1)
    device_cap = int(KV_GIB * GIB) // (4 * 128 * 1152)
    host_cap = HOST_GIB * GIB // (18 * 128 * 1152)
    if device >= device_cap or host >= host_cap:
        raise RuntimeError("Shared-prefix cache would exceed the fixed allocation")
    return dict(device_blocks=device, max_device=device_cap, host_blocks=host, max_host=host_cap)


def budget(torch, phase, minimum):
    torch.npu.synchronize()
    if phase.startswith(("probe_", "before_B", "before_trace_B")):
        # Release unused variable-size prefill tiles before checking decode headroom.
        print("Before trim", phase, torch.npu.mem_get_info(0)[0], torch.npu.memory_allocated(0), flush=True)
        torch.npu.empty_cache()
    free, total = torch.npu.mem_get_info(0)
    reserved = torch.npu.memory_reserved(0)
    peak = torch.npu.max_memory_reserved(0)
    info = dict(phase=phase, free=free, total=total, reserved=reserved, peak_reserved=peak)
    info.update(allocated=torch.npu.memory_allocated(0), peak_allocated=torch.npu.max_memory_allocated(0))
    print("Memory", json.dumps(info), flush=True)
    if free < minimum * GIB or free + reserved - peak < 2 * GIB:
        raise RuntimeError(f"Insufficient device headroom at {phase}")
    return info


class TraceWindow:
    """Profile the in-process worker, keeping CANN parsing outside the NPU lease."""

    def __init__(self, model, path):
        self.llm_engine = model.llm_engine
        self.collective_rpc = model.collective_rpc
        self.path = path

    def start_profile(self, name):
        from torch_npu import profiler

        self.path.mkdir(exist_ok=False)
        self.prof = profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
            on_trace_ready=profiler.tensorboard_trace_handler(str(self.path.resolve()), name, analyse_flag=False),
        )
        self.prof.start()

    def stop_profile(self):
        self.prof.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--line", type=int, default=20)
    p.add_argument("--mode", choices=["mte", "grouped", "layerwise"], required=True)
    capture = p.add_mutually_exclusive_group()
    capture.add_argument("--diagnose", action="store_true")
    capture.add_argument("--timeline", action="store_true", help="Trace each batch after all pure timing windows")
    cli = p.parse_args()
    if cli.mode == "mte" and cli.diagnose:
        p.error("MTE has no CPU sender diagnostics. Use --timeline for device profiling.")
    config = json.loads((cli.model / "config.json").read_text())
    if config["num_hidden_layers"] != 18 or config["index_topk"] != 2048:
        raise ValueError("Use the validated 18-layer GLM-5.2 checkpoint")
    for b in BATCHES:
        print("Capacity", b, capacity(b), flush=True)
        if (cli.output.parent / f"b{b}" / "results" / cli.output.name).exists():
            raise FileExistsError(cli.output.name)
    args = SimpleNamespace(
        model=cli.model,
        dataset=cli.dataset,
        lines=[cli.line],
        batch=1,
        input_len=PROMPT,
        output_len=OUTPUT,
        steps=256,
        warmup_steps=48,
        repeats=3,
        seed=42,
        kv_cache_gib=KV_GIB,
        host_pool_gib=HOST_GIB,
        max_num_batched_tokens=256,
        ordered=True,
        cpu_prefetch=cli.mode != "mte",
        verify_copy=False,
        eager=False,
        tp=1,
        mtp=0,
        kv_cache_dtype="bfloat16",
        mode=cli.mode,
        diagnose=cli.diagnose,
        profile_dir=None,
        required_prefix=CACHED,
        shared_prompt=True,
        max_num_seqs=max(BATCHES),
    )
    (ids,), dataset = load_inputs(args)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    import torch
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    memory = [budget(torch, "before_load", 90.5)]
    initial = memory[0]
    torch.npu.set_per_process_memory_fraction((initial["free"] - 2.5 * GIB) / initial["total"], 0)
    args.batch = max(BATCHES)
    options = engine_options(args)
    options["compilation_config"]["cudagraph_capture_sizes"] = list(BATCHES)
    options["additional_config"]["hisparse_cpu_prefetch"] = args.cpu_prefetch
    options["additional_config"]["hisparse_cpu_prefetch_layerwise"] = cli.mode == "layerwise"
    worker = MeasuredSendWorker if cli.diagnose else SendWorker
    options["worker_extension_cls"] = f"benchmark_send_mode.{worker.__name__}"
    params = dict(temperature=0, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    model = LLM(**options)
    try:
        memory.append(budget(torch, "after_load", 4))
        # A one-token output can finish before Host writeback makes the prefix reusable.
        for n in (16, 8):
            (probe,) = model.generate(
                [TokensPrompt(prompt_token_ids=list(ids))], SamplingParams(max_tokens=n, **params), use_tqdm=False
            )
            print("Prefix probe", n, probe.num_cached_tokens, flush=True)
            if n == 8 and probe.num_cached_tokens != CACHED:
                raise RuntimeError("Prefix was not fully cached, refusing batched prefill")
            memory.append(budget(torch, f"probe_{n}", 3.5))
        for batch in BATCHES:
            args.batch = batch
            memory.append(budget(torch, f"before_B{batch}", 3.5))
            output = cli.output.parent / f"b{batch}" / "results" / cli.output.name
            output.parent.mkdir(parents=True, exist_ok=True)
            prompts = [TokensPrompt(prompt_token_ids=list(ids)) for _ in range(batch)]
            excluded = {"lines", "model", "dataset", "mode", "profile_dir"}
            workload = {k: v for k, v in vars(args).items() if k not in excluded}
            workload.update(
                model=str(cli.model.resolve()),
                dataset=dataset,
                profile=cli.diagnose,
                prompt_sha256=hashlib.sha256(json.dumps([ids] * batch).encode()).hexdigest(),
            )
            report = dict(mode=cli.mode, workload=workload, device=torch.npu.get_device_name(0), runs=[])
            sampling = SamplingParams(max_tokens=args.output_len, **params)
            for repeat in range(args.repeats):
                trial = run_window(model, prompts, sampling, args, args.steps)
                report["runs"].append(trial)
                print(f"B{batch} repeat {repeat + 1}: {trial.get('summary', 'diagnostic')}", flush=True)
                memory.append(budget(torch, f"B{batch}_{repeat + 1}", 3))
            if not cli.diagnose:
                report["summary"] = summarize([s for r in report["runs"] for s in r["samples"]], batch)
            report["memory"] = list(memory)
            with output.open("x") as f:
                json.dump(report, f)
            if cli.diagnose:
                wrapper = TraceWindow(model, output.parent / ("trace1" if cli.mode == "grouped" else "trace2"))
                report["profile"] = run_window(wrapper, prompts, sampling, args, args.steps, profiling=True)
                with output.with_suffix(".profile.json").open("x") as f:
                    json.dump(report, f)
                memory.append(budget(torch, f"trace_B{batch}", 3))
        if cli.timeline:
            # Keep all profiler initialization and data collection after the last timed batch.
            for batch in BATCHES:
                args.batch = batch
                budget(torch, f"before_trace_B{batch}", 3.5)
                output = cli.output.parent / f"b{batch}" / "results" / cli.output.name
                wrapper = TraceWindow(model, output.parent / f"trace_{output.stem}")
                prompts = [TokensPrompt(prompt_token_ids=list(ids)) for _ in range(batch)]
                window = run_window(wrapper, prompts, sampling, args, args.steps, profiling=True)
                profiled = json.loads(output.read_bytes())
                profiled["profile"] = window
                with output.with_suffix(".profile.json").open("x") as f:
                    json.dump(profiled, f)
                budget(torch, f"trace_B{batch}", 3)
    finally:
        model.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
