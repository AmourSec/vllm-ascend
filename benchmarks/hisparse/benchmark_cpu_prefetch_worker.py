# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure HiSparse CPU prefetch on one Ascend NPU with mapped Host memory.

Each JSON line reports one round of mailbox-to-completion latency in microseconds,
including Host polling, for all three followers. The worker can publish one
interleaved packet or separate per-layer packets. Descriptor generation and
validation are untimed. Rows count misses per follower, summed over 16 queries.
"""

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.cpu_prefetch import _FOLLOWERS, _HEADER, _MAX_PACKED_ROWS, CpuPrefetch, PrefetchStorage
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import bootstrap_custom_op_env

_QUERIES, _TOPK, _WIDTH = 16, 2048, 1152
_CONTEXT = 125 * 1024
_WARMUP = 5
_ROWS = [0, 128, 256, 512, 1024, 2047, 2048, 2049, 4096, 8192, 16384]


def _publish(storage, ticket, epoch):
    # Only one ticket is outstanding. With mapped descriptors the upper
    # 32 bits distinguish successive submissions of the same binding.
    message = (epoch << 32) | ticket
    start = time.perf_counter_ns()
    storage.mailbox.fill_(message)
    while True:
        completed, recoveries = storage.worker.stats()
        elapsed = time.perf_counter_ns() - start
        if completed == epoch and not recoveries:
            return elapsed / 1000
        if completed != epoch - 1 or recoveries:
            raise RuntimeError(f"Unexpected worker counters: {epoch=}, {completed=}, {recoveries=}")
        if elapsed > 2_000_000_000:
            raise TimeoutError(f"Ticket {ticket} did not complete at epoch {epoch}")


def _verify(packets, arena, source, counts):
    ids = source[torch.arange(_TOPK) < counts[:, None]].long()
    for i, packet in enumerate(packets):
        if packet[32:40].view(torch.int64).item() != 1:
            raise RuntimeError(f"Missing successful ready word for packet {i}")
        if ids.numel():
            layers = arena if len(packets) == 1 else arena[i : i + 1]
            expected = layers[:, ids].transpose(0, 1)
            actual = packet[_HEADER : _HEADER + expected.numel()].cpu().view(expected.shape)
            if not torch.equal(actual, expected):
                raise RuntimeError(f"Incorrect payload for packet {i}, {ids.numel()} rows per follower")


def _benchmark(args, arena, binding, output):
    storage = binding.storage
    binding._jobs_for(_QUERIES)
    ticket = binding.ticket_ids[_QUERIES]
    # Distinct views can alias one interleaved packet. Preserve follower order.
    packets = list({p.data_ptr(): p for p in storage.staging}.values())
    if len(storage.staging) != _FOLLOWERS or len(packets) not in (1, _FOLLOWERS):
        raise RuntimeError("Expected one shared packet or one packet per follower")
    epoch = total_rows = 0
    for rows in args.rows:
        counts = rows // _QUERIES + (torch.arange(_QUERIES) < rows % _QUERIES).int()
        storage.counts.copy_(counts)
        for trial in range(1, args.rounds + 1):
            # Generate fresh random Host indices ahead of the timed loop.
            sources = torch.randint(_CONTEXT, (args.iterations + _WARMUP, _QUERIES, _TOPK), dtype=torch.int32)
            for packet in packets:
                packet[:_HEADER].zero_()
            torch.npu.synchronize()
            samples = []
            for i, source in enumerate(sources):
                storage.source.copy_(source)
                epoch += 1
                elapsed = _publish(storage, ticket, epoch)
                total_rows += rows
                if i == 0:
                    _verify(packets, arena, source, counts)
                if i >= _WARMUP:
                    samples.append(elapsed)
            storage.worker.drain()
            _verify(packets, arena, sources[-1], counts)
            if binding.stats() != [(epoch, total_rows, 0)] * _FOLLOWERS:
                raise RuntimeError(f"Incomplete transfers at epoch {epoch}: {binding.stats()}")
            result = dict(
                layout="grouped" if len(packets) == 1 else "layerwise",
                rows=rows,
                round=trial,
                n=len(samples),
                publish_us=statistics.median(samples),
                publish_us_p95=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
            )
            print(json.dumps(result), file=output, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=_ROWS)
    parser.add_argument("--iterations", type=int, default=75)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--out", type=Path, help="Create a new JSONL file instead of writing to stdout")
    args = parser.parse_args()
    if min(args.rounds, args.iterations) < 1 or any(not 0 <= n <= _MAX_PACKED_ROWS for n in args.rows):
        parser.error(f"Use positive rounds and iterations, and rows in [0, {_MAX_PACKED_ROWS}]")

    torch.set_num_threads(1)
    device = torch.npu.current_device()
    free, total = torch.npu.mem_get_info(device)
    if free < 16 << 30:
        raise RuntimeError("Expected at least 16 GiB of free NPU memory")
    torch.npu.set_per_process_memory_fraction((8 << 30) / total, device)
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    torch.manual_seed(1337)
    with ExitStack() as stack:
        output = stack.enter_context(args.out.open("x")) if args.out else sys.stdout
        arena = allocate_mapped_host((_FOLLOWERS, _CONTEXT, _WIDTH), torch.uint8, memfabric=True)
        stack.callback(arena._hisparse_registration.close)
        arena.random_(0, 256)
        storage = PrefetchStorage(torch.device("npu", device), _QUERIES, _TOPK, _WIDTH)
        if storage.native_control is None:
            storage.worker.close()
            raise RuntimeError("Worker benchmark requires native mapped Host descriptors")
        stack.callback(storage.native_control.close)
        stack.callback(torch.npu.synchronize)
        binding = CpuPrefetch(storage)
        for layer in range(_FOLLOWERS):
            binding.bind(layer, arena._hisparse_registration, arena[layer], None)
        _benchmark(args, arena, binding, output)


if __name__ == "__main__":
    main()
