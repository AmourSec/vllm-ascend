# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950 BF16 scatter + SFA. Run with the test vendor and checkout on PYTHONPATH.

All inputs are synthetic. Each graph consumes an already-complete NPU payload.
Device times exclude CPU gather, H2D, waiting, input updates and validation.
"""

import argparse
import gc
import json
import math
import statistics
from importlib import import_module

PAGE, K, W, HEADER = 128, 2048, 576, 64
SCALE = 1 / math.sqrt(W)
GIB = 1 << 30


def report(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def check_memory(npu):
    free, total = npu.mem_get_info(npu.current_device())
    if free < 8 * GIB:
        raise RuntimeError(f"Need 8 GiB free before this small synthetic sweep, got {free} bytes")
    return free, total


def measure(npu, graph, iterations):
    for _ in range(5):
        graph.replay()
    start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    end.synchronize()
    us = start.elapsed_time(end) * 1000 / iterations
    if not math.isfinite(us) or us <= 0:
        raise RuntimeError(f"Bad device time {us}")
    return us


def run_case(torch, rows, heads, args):
    """Compare graph timings after checking complete Hot writes and attention bytes for each plan."""
    from vllm_ascend.ops.triton.hisparse_sparse_copy import scatter_required

    npu = torch.npu
    stride = args.stride_rows
    pages = rows * K // PAGE
    # Two guard pages, one on either side of each Hot allocation. Test the
    # layer-1 base offset, gaps between adjacent Hot pages and the last row.
    span = (pages - 1) * (stride // PAGE) + 1
    device = torch.device("npu", npu.current_device())
    i32 = dict(dtype=torch.int32, device=device)
    bf16 = dict(dtype=torch.bfloat16, device=device)
    rng = torch.Generator().manual_seed(81211 + rows + heads)
    banks = [torch.empty((span + 2, PAGE, 1, W), **bf16) for _ in range(2)]
    hot_a, hot_b = [bank[1:-1] for bank in banks]
    hot_strided = hot_a[:: stride // PAGE, :, 0]
    host = torch.empty(rows * K, W, dtype=torch.bfloat16)
    # Nonzero offset, like a follower packet in the shared staging slab.
    staging = torch.empty(HEADER * 2 + rows * K * W * 2, dtype=torch.uint8, device=device)[HEADER:]
    staging[:HEADER].zero_()
    payload = staging[HEADER:].view(torch.bfloat16).view(-1, 1, 1, W)
    q, qr = torch.empty((rows, heads, 512), **bf16), torch.empty((rows, heads, 64), **bf16)
    table = torch.zeros((rows, K // PAGE), **i32)
    ends = torch.arange(1, rows + 1, **i32)
    counts, lengths = torch.empty(rows, **i32), torch.empty(rows, **i32)
    slots = torch.empty((rows, K), **i32)
    source = torch.empty_like(slots)
    indices = torch.empty((rows, 1, K), **i32)
    op = torch.ops._C_ascend
    case = dict(rows=rows, heads=heads, stride_rows=stride)
    report(**case, start=True)

    def reset_plan(misses=None):
        # Deliberately avoid shared destinations, even when attention reads
        # the same physical slot twice. Rotate queries across scatter owners.
        dst = torch.randperm(rows * K, dtype=torch.int32, generator=rng).view(rows, K)
        cnt = torch.full((rows,), misses or 0, dtype=torch.int32)
        lens = torch.full((rows,), K, dtype=torch.int32)
        if misses is None:
            cnt[:] = torch.tensor([0, 1, 129, K, 3, 4, 5, K - 1] * 2)[:rows]
            lens[:] = torch.tensor([1, 127, 129, K, 2047, 128, 255, 31] * 2)[:rows]
        live = torch.arange(K)[None, :] < cnt[:, None]
        physical = (dst // PAGE) * stride + dst % PAGE
        selection = physical.roll(1, dims=0)
        if misses is None:
            selection[:, 4] = selection[:, 3]
            selection.masked_fill_(torch.arange(K)[None, :] >= lens[:, None], -1)
        # Only metadata from host is exposed to scatter_required. Each
        # payload row still represents the source row named by its descriptor.
        src = torch.full_like(dst, -1)
        src[live] = torch.arange(int(cnt.sum()), dtype=torch.int32)
        host.normal_(generator=rng)
        payload.copy_(host.view_as(payload))
        for x in (q, qr):
            x.copy_(torch.randn(x.shape, dtype=x.dtype, generator=rng))
        indices.copy_(selection.unsqueeze(1))
        counts.copy_(cnt)
        lengths.copy_(lens)
        slots.copy_(dst)
        source.copy_(src)
        for bank in banks:
            bank.fill_(-0.25)
        expected = torch.full(banks[0].shape, -0.25, dtype=torch.bfloat16)
        expected[1:-1].view(-1, W)[physical[live].long()] = host[: int(cnt.sum())]
        return expected

    def separate():
        scatter_required(staging, host, hot_strided, source, slots, counts)
        out = op.npu_sparse_flash_attention(
            query=q,
            key=hot_a,
            value=hot_a,
            sparse_indices=indices,
            scale_value=SCALE,
            sparse_block_size=1,
            block_table=table,
            actual_seq_lengths_query=ends,
            actual_seq_lengths_kv=lengths,
            query_rope=qr,
            key_rope=hot_a,
            layout_query="TND",
            layout_kv="PA_BSND_PACKED",
            sparse_mode=3,
            attention_mode=2,
        )
        return out[0] if isinstance(out, tuple) else out

    def fused():
        return op.hisparse_scatter_sfa(q, hot_b, payload, indices, slots, counts, ends, lengths, qr, SCALE, stride)

    def verify(label, expected, a, b):
        npu.synchronize()
        a, b = a.cpu(), b.cpu()
        if a.shape != q.shape or b.shape != q.shape or a.dtype != q.dtype or b.dtype != q.dtype:
            raise AssertionError(f"{case} {label} incorrect SFA shape or dtype")
        if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            raise AssertionError(f"{case} {label} SFA differs, max error {(a.float() - b.float()).abs().max()}")
        if not torch.isfinite(a).all() or not a.count_nonzero():
            raise AssertionError(f"{case} {label} invalid attention values")
        for name, bank in zip(("separate", "fused"), banks):
            actual = bank.cpu()
            if not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)):
                bad = (actual.view(torch.int16) != expected.view(torch.int16)).view(-1, W).any(dim=1)
                raise AssertionError(
                    f"{case} {label} {name} Hot mismatch in {int(bad.sum())} rows, "
                    f"first physical row {int(bad.nonzero()[0]) - PAGE}"
                )

    for misses in (0, None):
        expected = reset_plan(misses)
        verify(f"eager-{misses}", expected, separate(), fused())
    graphs, outputs = [], []
    try:
        for fn in (separate, fused):
            graphs.append(npu.NPUGraph())
            with npu.graph(graphs[-1]):
                outputs.append(fn())
        npu.synchronize()
        for misses in (None, *args.misses):
            expected = reset_plan(misses)
            for graph in graphs:
                graph.replay()
            verify(f"replay-{misses}", expected, *outputs)
            if misses is None:
                report(**case, eager=2, replay="uneven", output_and_hot_byte_equal=True)
                continue
            samples = [[], []]
            for r in range(args.rounds):
                for ix in (0, 1) if r % 2 == 0 else (1, 0):
                    samples[ix].append(measure(npu, graphs[ix], args.iters))
            split_us, fused_us = map(statistics.median, samples)
            report(
                **case,
                misses_per_query=misses,
                misses_total=rows * misses,
                output_and_hot_byte_equal=True,
                separate_us=split_us,
                fused_us=fused_us,
                saved_us=split_us - fused_us,
                speedup=split_us / fused_us,
                separate_samples=samples[0],
                fused_samples=samples[1],
            )
    finally:
        npu.synchronize()
        for graph in graphs:
            graph.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, choices=(4, 8, 16), default=[4, 8, 16])
    parser.add_argument("--heads", nargs="+", type=int, choices=(8, 64, 128), default=[128, 64])
    parser.add_argument("--stride-rows", type=int, choices=(128, 256, 512), default=512)
    parser.add_argument("--misses", nargs="+", type=int, default=[0, 1, 8, 32, 128, 512, 2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if not 0 <= min(args.misses) <= max(args.misses) <= K or args.iters < 1 or args.rounds < 1:
        parser.error("Use 0..2048 misses per query and positive iteration counts.")

    import torch
    import torch_npu  # noqa: F401

    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    torch.set_num_threads(4)
    free, total = check_memory(torch.npu)
    if not is_950():
        raise RuntimeError("Only Ascend 950 supports this layout")
    torch.npu.set_per_process_memory_fraction(4 * GIB / total, torch.npu.current_device())
    import_module("vllm_ascend.vllm_ascend_C")
    report(args=vars(args), free_before=free, total=total, device_time_only=True)
    with torch.inference_mode():
        for heads in args.heads:
            for rows in args.rows:
                check_memory(torch.npu)
                run_case(torch, rows, heads, args)
                gc.collect()
                torch.npu.empty_cache()
    report(passed=True, peak_reserved=torch.npu.max_memory_reserved())


if __name__ == "__main__":
    main()
