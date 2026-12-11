# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Measure packed HiSparse refill from the same MemFabric arena on one Ascend 950.

Run `python benchmarks/hisparse/benchmark_sparse_copy.py --device 0 --rows 1 8 32`.
Both paths use identical descriptor tensors, source and destination buffers.
Output is JSON Lines, with timings in microseconds per complete refill.
"""

import argparse
import json
import statistics
from contextlib import ExitStack

import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.ops.triton.hisparse_sparse_copy import sparse_copy

_PAGE_SIZE = 128
_TOPK = 2048


def _prepare(fn, warmup, eager, stack):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    if eager:
        return fn
    graph = torch.npu.NPUGraph()
    stack.callback(graph.reset)
    with torch.npu.graph(graph):
        fn()
    return graph.replay


def _measure(fn, repetitions):
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / repetitions


def _sweep(host, args, rows):
    mapping = host._hisparse_registration
    generator = torch.Generator().manual_seed(2026)
    capacity = rows * _TOPK
    slab = torch.empty((capacity // _PAGE_SIZE, 2, _PAGE_SIZE, args.row_bytes), device="npu", dtype=torch.uint8)
    hot = slab[:, 1]
    src = torch.randperm(host.shape[0], generator=generator, dtype=torch.int32)[:capacity].view(rows, _TOPK)
    dst = torch.randperm(capacity, generator=generator, dtype=torch.int32).view(rows, _TOPK)
    counts = torch.zeros(rows, device="npu", dtype=torch.int32)
    inputs = (host, hot, src.npu(), dst.npu(), counts)
    baseline = HiSparseNPUOps(mapping)
    with ExitStack() as stack:
        runners = [
            _prepare(lambda: baseline.hisparse_gather_compact(*inputs), args.warmup, args.eager, stack),
            _prepare(lambda: sparse_copy(mapping, *inputs), args.warmup, args.eager, stack),
        ]
        stack.callback(torch.npu.synchronize)
        for misses in args.misses:
            counts.fill_(misses)
            ref = torch.full(slab.shape, 193, dtype=torch.uint8)
            targets = dst[:, :misses].long()
            ref[targets // _PAGE_SIZE, 1, targets % _PAGE_SIZE] = host[src[:, :misses].long()]
            for run in runners:
                slab.fill_(193)
                run()
                torch.testing.assert_close(slab.cpu(), ref, atol=0, rtol=0)
                for _ in range(args.warmup):
                    run()
            torch.npu.synchronize()
            times: list[list[float]] = [[], []]
            for trial in range(args.rounds):
                for idx in (trial % 2, 1 - trial % 2):
                    times[idx].append(_measure(runners[idx], args.iterations))
            native, ordered = map(statistics.median, times)
            result = {
                "device": torch.npu.get_device_name(args.device),
                "mode": "eager" if args.eager else "graph",
                "rows": rows,
                "misses_per_row": misses,
                "row_bytes": args.row_bytes,
                "iterations": args.iterations,
                "gather_us": times[0],
                "sparse_copy_us": times[1],
                "gather_median_us": native,
                "sparse_copy_median_us": ordered,
                "speedup": native / ordered,
                "sparse_copy_GB_per_s": rows * misses * args.row_bytes / ordered / 1000,
            }
            print(json.dumps(result), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--misses", nargs="+", type=int, default=[0, 1, 64, 256, 2048])
    parser.add_argument("--row-bytes", type=int, choices=[656, 1024, 1152], default=1152)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(*args.rows, args.warmup, args.rounds, args.iterations) < 1:
        parser.error("Rows, warmup, rounds and iterations must be positive.")
    if min(args.misses) < 0 or max(args.misses) > _TOPK:
        parser.error(f"Misses must be in [0, {_TOPK}].")
    torch.npu.set_device(args.device)
    host = allocate_mapped_host((max(args.rows) * _TOPK, args.row_bytes), torch.uint8, memfabric=True)
    try:
        host.random_(0, 256, generator=torch.Generator().manual_seed(0))
        for rows in args.rows:
            _sweep(host, args, rows)
    finally:
        torch.npu.synchronize()
        host._hisparse_registration.close()


if __name__ == "__main__":
    main()
