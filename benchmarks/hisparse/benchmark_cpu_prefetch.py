# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure four-layer HiSparse index groups on one Ascend 950 with ACL graph replay.

Run `python benchmarks/hisparse/benchmark_cpu_prefetch.py --device 0`.
Each window starts with prepared miss descriptors and runs one or more BF16
projections per layer. All modes refill the leader with MTE. The three followers use
either MTE or the production CPU worker and HBM scatter. In CPU overlap mode
each follower selects its KV source and starts refill alongside its projection.
The compute stream joins the refill before proceeding to the next layer.
Serial modes complete all four refills before the first projection. JSON Lines
reports microseconds per window, CPU transfers, and the rows actually served
by staging and MTE at each layer. The check compares each layer's KV bytes
and projection output. CLI miss counts are per request.
"""

import argparse
import json
import statistics
import time
from contextlib import ExitStack, contextmanager
from importlib import import_module

import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.cpu_prefetch import CpuPrefetch, PrefetchStorage
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.ops.triton.hisparse_sparse_copy import sparse_copy
from vllm_ascend.utils import bootstrap_custom_op_env

_PAGE = 128
_TOPK = 2048
_LAYERS = 4


@contextmanager
def _window(cpu, overlap, mapping, hosts, hot, plan, activations, weights, projections=1):
    source = plan[0]
    prefetch = None
    if cpu:
        storage = PrefetchStorage(source.device, *source.shape, hosts[0].size(1))
        prefetch = CpuPrefetch(storage, measure=True)
        for i in range(1, _LAYERS):
            prefetch.bind(i - 1, mapping, hosts[i], hot[i])
    group_stream = torch.npu.Stream() if overlap else None
    mte_layers = 1 if cpu else _LAYERS
    ready = [torch.npu.Event() for _ in range(mte_layers)] if overlap else []

    def forward():
        compute = torch.npu.current_stream()
        copy = group_stream if overlap else compute
        if overlap:
            copy.wait_stream(compute)
        with torch.npu.stream(copy):
            if prefetch is not None and overlap:
                prefetch.start(*plan)
            for i in range(mte_layers):
                sparse_copy(mapping, hosts[i], hot[i], *plan)
                if overlap:
                    ready[i].record(copy)
        if prefetch is not None and not overlap:
            prefetch.start(*plan)
            for follower in range(_LAYERS - 1):
                prefetch.wait(follower)
        for i in range(_LAYERS):
            if overlap:
                if i < mte_layers:
                    compute.wait_event(ready[i])
                else:
                    prefetch.stage(i - 1)
            # Vary time available for prefetch while keeping the same reference output.
            for _ in range(projections):
                torch.mm(activations[i], weights[i], out=activations[i + 1])
            if prefetch is not None and overlap and i > 0:
                prefetch.wait(i - 1)

    graph = None
    try:
        forward()
        torch.npu.synchronize()
        if prefetch is not None:
            prefetch.storage.worker.drain()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            forward()
        yield graph.replay, prefetch
    finally:
        torch.npu.synchronize()
        if prefetch is not None:
            prefetch.storage.worker.drain()
        if graph is not None:
            graph.reset()


def _measure(replay, iterations):
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    wall_start = time.perf_counter()
    start.record()
    for _ in range(iterations):
        replay()
    stop.record()
    stop.synchronize()
    wall_us = (time.perf_counter() - wall_start) * 1e6 / iterations
    return start.elapsed_time(stop) * 1000 / iterations, wall_us


def _refill_counts(prefetch, before, windows, misses):
    rows = windows * misses
    layers = [dict(layer=i, steps_seen=windows, consumed_staging_rows=0, mte_rows=rows) for i in range(_LAYERS)]
    report = {"measured_refills_per_layer": layers}
    if prefetch is None:
        return report
    jobs_before, choices_before = before
    workers = []
    for i, old_job, job, old_choice, choice in zip(
        range(1, _LAYERS), jobs_before, prefetch.stats(), choices_before, prefetch.consumption(), strict=True
    ):
        calls, moved, failures = (b - a for a, b in zip(old_job, job, strict=True))
        seen, staged, mte = (b - a for a, b in zip(old_choice, choice, strict=True))
        if not 0 <= failures <= calls <= windows or moved != (calls - failures) * misses:
            raise RuntimeError(f"Layer {i} CPU transfer counters disagree: {(calls, moved, failures)}")
        if seen != windows or not 0 <= staged <= moved or mte < 0 or staged + mte != rows:
            raise RuntimeError(f"Layer {i} consumption counters disagree: {(seen, staged, mte)}")
        layers[i].update(steps_seen=seen, consumed_staging_rows=staged, mte_rows=mte)
        workers.append(dict(calls=calls, transferred_rows=moved, fallbacks=failures))
    report["measured_cpu_callbacks_per_follower"] = workers
    return report


def _check_outputs(name, slab, expected, activations, reference):
    actual = slab.cpu()
    for layer, value in enumerate(reference):
        torch.testing.assert_close(
            actual[:, layer], expected[:, layer], rtol=0, atol=0, msg=f"{name} layer {layer} KV refill"
        )
        torch.testing.assert_close(
            activations[layer + 1].cpu(), value, rtol=0, atol=0, msg=f"{name} layer {layer} projection"
        )


def _sweep(args, batch, arena, weights):
    device = weights.device
    capacity = batch * _TOPK
    hosts = [arena[i, :capacity] for i in range(_LAYERS)]
    slab = torch.empty((capacity // _PAGE, _LAYERS, _PAGE, args.row_bytes), device=device, dtype=torch.uint8)
    hot = [slab[:, i] for i in range(_LAYERS)]
    generator = torch.Generator().manual_seed(2026)
    source, destination = [
        torch.randperm(capacity, generator=generator, dtype=torch.int32).view(batch, _TOPK) for _ in range(2)
    ]
    counts = torch.zeros(batch, dtype=torch.int32, device=device)
    plan = (source.to(device), destination.to(device), counts)
    activations = [
        torch.empty((batch, args.hidden_size), dtype=torch.bfloat16, device=device) for _ in range(_LAYERS + 1)
    ]
    activations[0].normal_()
    reference = [activations[0]]
    for weight in weights:
        reference.append(torch.mm(reference[-1], weight))
    reference = [v.cpu() for v in reference[1:]]

    with ExitStack() as stack:
        mapping = arena._hisparse_registration
        modes = {}
        for cpu in (False, True):
            for overlap in (False, True):
                name = ("cpu" if cpu else "mte") + ("_overlap" if overlap else "_serial")
                modes[name] = stack.enter_context(
                    _window(cpu, overlap, mapping, hosts, hot, plan, activations, weights, args.projections)
                )
        for case, misses in enumerate(args.misses):
            counts.fill_(misses)
            # Change source rows between cases so stale packets cannot match
            # the oracle even when two miss counts share live prefixes.
            current_source = source.roll(case, dims=1)
            plan[0].copy_(current_source)
            expected = torch.full(slab.shape, 193, dtype=torch.uint8)
            src_ids, dst_ids = current_source[:, :misses].long(), destination[:, :misses].long()
            for i, host in enumerate(hosts):
                expected[dst_ids // _PAGE, i, dst_ids % _PAGE] = host[src_ids]
            before = {}
            for name, (replay, prefetch) in modes.items():
                slab.fill_(193)
                for output in activations[1:]:
                    output.fill_(float("nan"))
                replay()
                _check_outputs(name, slab, expected, activations, reference)
                for _ in range(args.warmup):
                    replay()
                torch.npu.synchronize()
                if prefetch is not None:
                    prefetch.storage.worker.drain()
                    before[name] = prefetch.stats(), prefetch.consumption()

            samples = {name: [] for name in modes}
            names = list(modes)
            for trial in range(args.rounds):
                for name in names[trial % len(names) :] + names[: trial % len(names)]:
                    replay, prefetch = modes[name]
                    if trial == args.rounds - 1:
                        slab.fill_(193)
                        for output in activations[1:]:
                            output.fill_(float("nan"))
                        torch.npu.synchronize()
                    samples[name].append(_measure(replay, args.iterations))
                    if prefetch is not None:
                        # The compute stream may finish before the CPU's last
                        # packet. Exclude draining from the window latency.
                        prefetch.storage.worker.drain()
                    if trial == args.rounds - 1:
                        _check_outputs(name, slab, expected, activations, reference)
            measurements = {}
            for name, values in samples.items():
                event, wall = zip(*values)
                record = {
                    "event_us_per_window": round(statistics.median(event), 3),
                    "event_samples_us": [round(v, 3) for v in event],
                    "wall_us_per_window": round(statistics.median(wall), 3),
                }
                record.update(
                    _refill_counts(modes[name][1], before.get(name), args.rounds * args.iterations, batch * misses)
                )
                record["verified_kv_bytes_per_layer"] = hot[0].numel()
                measurements[name] = record
            print(
                json.dumps(
                    {
                        "batch": batch,
                        "misses_per_request": misses,
                        "misses_per_layer": batch * misses,
                        "kv_bytes_per_layer": batch * misses * args.row_bytes,
                        "kv_bytes_per_window": _LAYERS * batch * misses * args.row_bytes,
                        "row_bytes": args.row_bytes,
                        "bf16_gemm_mkn_per_layer": [batch, args.hidden_size, args.hidden_size],
                        "projections_per_layer": args.projections,
                        "rounds": args.rounds,
                        "windows_per_round": args.iterations,
                        "device": torch.npu.get_device_name(args.device),
                        "measurements": measurements,
                    }
                ),
                flush=True,
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--misses", type=int, nargs="+", default=[0, 32, 256, 1024])
    parser.add_argument("--row-bytes", type=int, choices=[656, 1024, 1152], default=656)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--projections", type=int, default=1, help="Repeat the same BF16 projection per layer")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(*args.batch, args.hidden_size, args.projections, args.iterations, args.rounds) < 1 or args.warmup < 0:
        parser.error("Use positive batch, hidden size, projections, iterations and rounds, and nonnegative warmup.")
    if min(args.misses) < 0 or max(args.misses) > _TOPK:
        parser.error(f"Misses per request must be in [0, {_TOPK}].")
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    torch.manual_seed(37)
    weights = torch.empty((_LAYERS, args.hidden_size, args.hidden_size), dtype=torch.bfloat16, device="npu")
    weights.normal_(std=args.hidden_size**-0.5)
    for batch in args.batch:
        arena = allocate_mapped_host((_LAYERS, batch * _TOPK, args.row_bytes), torch.uint8, memfabric=True)
        try:
            arena.random_(0, 256, generator=torch.Generator().manual_seed(123))
            _sweep(args, batch, arena, weights)
        finally:
            torch.npu.synchronize()
            arena._hisparse_registration.close()


if __name__ == "__main__":
    main()
