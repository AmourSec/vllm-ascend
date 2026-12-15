# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950 BF16 scatter + SFA. Run with the test vendor and checkout on PYTHONPATH.

All inputs are synthetic. Each graph consumes an already-complete NPU payload.
Device times exclude CPU gather, H2D, waiting, input updates and validation.
Timed queries select every row of their own packet prefix exactly once.
Graph checks also cover repeated, cross-query and unselected destinations.
In --check-only mode, suppress Hot writes for an extra all-miss read-source check.
The fused graph reads precomputed routes. The combined graph builds them and
consumes them once. Amortized time estimates one route build for three layers.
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


def make_plan(torch, rows, stride, rng, plan):
    """Generate unique logical Hot writes and independent physical attention reads."""
    dst = torch.randperm(rows * K, dtype=torch.int32, generator=rng).view(rows, K)
    physical = (dst // PAGE) * stride + dst % PAGE
    cnt = torch.full((rows,), plan if isinstance(plan, int) else 71, dtype=torch.int32)
    lens = torch.full((rows,), K, dtype=torch.int32)
    col = torch.arange(K)[None, :]
    # Keep every miss in the originating query, interleaved with hits. A
    # compact packet ordinal is generally different from the SFA column.
    selection = physical.gather(1, torch.rand(rows, K, generator=rng).argsort(dim=1))
    if plan == "uneven":
        pattern = torch.arange(rows) % 8
        cnt[:] = torch.tensor([0, 1, 129, K, 3, 4, 5, K - 1])[pattern]
        lens[:] = torch.tensor([1, 127, 129, K, 2047, 128, 255, 31])[pattern]
        selection.masked_fill_(col >= lens[:, None], -1)
        selection[0].fill_(-1)  # Empty SFA row with length clamped to one.
        if stride > PAGE:
            selection[1, 1] = PAGE  # Resident in a page gap, outside the Hot mapping.
    elif plan == "shared":
        # The first and last compact rows recur in multiple queries, UB
        # tiles and S2 splits. Only the scatter destinations are unique.
        selection[:, 0::16] = physical[-1, 70]
        selection[:, 15::16] = physical[0, 0]
    elif plan == "unselected":
        # All live misses occur beyond the valid prefix. They must still
        # reach Hot for the next decode even though no SFA tile reads them.
        lens.fill_(K - 71)
        selection = physical.roll(-71, dims=1)
    live = col < cnt[:, None]
    return dst, physical, cnt, lens, selection, live


def reference_routes(torch, physical, live, selection, lens, capacity):
    """Compute packet ordinals and the first consuming SFA column on CPU."""
    targets = physical[live]
    lookup = torch.full((capacity,), -1, dtype=torch.int32)
    lookup[targets.long()] = torch.arange(targets.numel(), dtype=torch.int32)
    valid = (selection >= 0) & (selection < capacity) & (torch.arange(K)[None, :] < lens[:, None])
    routes = torch.where(valid, selection, -1)
    ordinal = lookup[routes.clamp_min(0).long()]
    selected = valid & (ordinal >= 0)
    routes[selected] = -2 - ordinal[selected]
    table = torch.full((2, selection.numel()), torch.iinfo(torch.int32).max, dtype=torch.int32)
    table[0].fill_(-1)
    table[0, : targets.numel()] = targets
    positions = torch.arange(selection.numel(), dtype=torch.int32).view_as(selection)
    table[1].scatter_reduce_(0, ordinal[selected].long(), positions[selected], reduce="amin")
    return routes, table.view(selection.size(0), 2 * K)


def verify_routes(torch, label, prepared, expected):
    for name, tensor, ref in zip(("routes", "table"), prepared, expected):
        if tensor.shape != ref.shape or tensor.dtype != torch.int32 or not tensor.is_contiguous():
            raise AssertionError(f"{label} incorrect {name} shape, dtype or layout")
        actual = tensor.cpu()
        if not torch.equal(actual, ref):
            i = int((actual != ref).flatten().nonzero()[0])
            got, want = int(actual.flatten()[i]), int(ref.flatten()[i])
            raise AssertionError(f"{label} {name}[{i}] got {got}, expected {want}")


def run_case(torch, rows, heads, args):
    """Compare graph timings after checking complete Hot writes and attention bytes for each plan."""
    from vllm_ascend.ops.triton.hisparse_refill_routes import prepare_refill_routes
    from vllm_ascend.ops.triton.hisparse_sparse_copy import scatter_required

    npu = torch.npu
    stride = args.stride_rows
    step = stride // PAGE
    pages = rows * K // PAGE
    # Two guard pages, one on either side of each Hot allocation. Test the
    # layer-1 base offset, gaps between adjacent Hot pages and the last row.
    span = (pages - 1) * step + 1
    device = torch.device("npu", npu.current_device())
    i32 = dict(dtype=torch.int32, device=device)
    bf16 = dict(dtype=torch.bfloat16, device=device)
    rng = torch.Generator().manual_seed(81211 + rows + heads)
    names = ("separate", "legacy", "fused", "combined")
    banks = [torch.empty((span + 2, PAGE, 1, W), **bf16) for _ in names]
    hot_a, hot_legacy, hot_b, hot_combined = [bank[1:-1] for bank in banks]
    hot_strided = hot_a[::step, :, 0]
    host = torch.empty(rows * K, W, dtype=torch.bfloat16)
    # Nonzero offset, like a follower packet in the shared staging slab.
    staging = torch.empty(HEADER * 2 + rows * K * W * 2, dtype=torch.uint8, device=device)[HEADER:]
    staging[:HEADER].zero_()
    payload = staging[HEADER:].view(torch.bfloat16).view(-1, 1, 1, W)
    q, qr = torch.empty((rows, heads, 512), **bf16), torch.empty((rows, heads, 64), **bf16)
    block_table = torch.zeros((rows, K // PAGE), **i32)
    ends = torch.arange(1, rows + 1, **i32)
    counts, lengths = torch.empty(rows, **i32), torch.empty(rows, **i32)
    slots = torch.empty((rows, K), **i32)
    source = torch.empty_like(slots)
    indices = torch.empty((rows, 1, K), **i32)
    op = torch.ops._C_ascend
    case = dict(rows=rows, heads=heads, stride_rows=stride)
    report(**case, start=True)

    def reset_plan(plan):
        dst, physical, cnt, lens, selection, live = make_plan(torch, rows, stride, rng, plan)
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
        expected = torch.full(banks[0].shape, -0.25, dtype=torch.bfloat16)
        # Random hits expose a wrong source row even when all counts are zero.
        expected[1:-1:step].normal_(generator=rng)
        for bank in banks:
            bank.copy_(expected)
        expected[1:-1].view(-1, W)[physical[live].long()] = host[: int(cnt.sum())]
        return expected, reference_routes(torch, physical, live, selection, lens, span * PAGE)

    def separate():
        scatter_required(staging, host, hot_strided, source, slots, counts)
        out = op.npu_sparse_flash_attention(
            query=q,
            key=hot_a,
            value=hot_a,
            sparse_indices=indices,
            scale_value=SCALE,
            sparse_block_size=1,
            block_table=block_table,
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

    def legacy():
        return op.hisparse_scatter_sfa(q, hot_legacy, payload, indices, slots, counts, ends, lengths, qr, SCALE, stride)

    def prepare():
        return prepare_refill_routes(indices[:, 0], lengths, slots, counts, hot_b.size(0) * PAGE, stride)

    def fused(hot, prepared):
        routes, table = prepared
        return op.hisparse_scatter_sfa(
            q, hot, payload, routes.unsqueeze(1), table, counts, ends, lengths, qr, SCALE, stride
        )

    def combined():
        prepared = prepare()
        return fused(hot_combined, prepared), prepared

    def verify(label, expected, expected_routes, outputs):
        npu.synchronize()
        joint_output, joint_plan = outputs["combined"]
        verify_routes(torch, f"{case} {label} combined", joint_plan, expected_routes)
        reference = outputs["separate"].cpu()
        if not torch.isfinite(reference).all() or not reference.count_nonzero():
            raise AssertionError(f"{case} {label} invalid attention values")
        for name, bank in zip(names, banks):
            output = (joint_output if name == "combined" else outputs[name]).cpu()
            if output.shape != q.shape or output.dtype != q.dtype:
                raise AssertionError(f"{case} {label} {name} incorrect SFA shape or dtype")
            if not torch.equal(reference.view(torch.uint8), output.view(torch.uint8)):
                error = (reference.float() - output.float()).abs().max()
                raise AssertionError(f"{case} {label} {name} SFA differs, max error {error}")
            actual = bank.cpu()
            if not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)):
                bad = (actual.view(torch.int16) != expected.view(torch.int16)).view(-1, W).any(dim=1)
                raise AssertionError(
                    f"{case} {label} {name} Hot mismatch in {int(bad.sum())} rows, "
                    f"first physical row {int(bad.nonzero()[0]) - PAGE}"
                )

    for misses in (0, "uneven"):
        expected, expected_routes = reset_plan(misses)
        prepared = prepare()
        verify_routes(torch, f"{case} eager-{misses}", prepared, expected_routes)
        outputs = dict(separate=separate(), legacy=legacy(), fused=fused(hot_b, prepared), combined=combined())
        verify(f"eager-{misses}", expected, expected_routes, outputs)
    if args.check_only:
        # Fault injection for this test only. With every row a miss, keep
        # the routes intact but invalidate the physical write destinations.
        # Now even a correct scatter followed by a Hot read could not pass.
        reset_plan(K)
        prepared = prepare()
        reference = separate().cpu()
        prepared[1].view(2, -1)[0].fill_(-1)
        packet_only = fused(hot_b, prepared).cpu()
        counts.zero_()
        stale = legacy().cpu()
        if torch.equal(stale, reference) or not torch.isfinite(reference).all():
            raise AssertionError(f"{case} stale cache is not a discriminating control")
        if not torch.equal(packet_only.view(torch.uint8), reference.view(torch.uint8)):
            raise AssertionError(f"{case} attention depends on reading newly written Hot rows")
        if not torch.equal(hot_b.view(torch.int16), hot_combined.view(torch.int16)):
            raise AssertionError(f"{case} suppressed writeback still changed Hot")
        report(**case, packet_only_byte_equal=True, stale_hot_differs=True, hot_unchanged=True)

    graphs, outputs = {}, {}
    try:
        # The isolated fused graph binds to the route builder graph's fixed
        # output addresses. Replay the builder first after every input update.
        kernels = dict(
            separate=separate,
            legacy=legacy,
            prepare=prepare,
            fused=lambda: fused(hot_b, outputs["prepare"]),
            combined=combined,
        )
        for name, fn in kernels.items():
            graphs[name] = npu.NPUGraph()
            with npu.graph(graphs[name]):
                outputs[name] = fn()
        npu.synchronize()
        for misses in dict.fromkeys(("uneven", "shared", "unselected", *args.misses, 0, K)):
            expected, expected_routes = reset_plan(misses)
            for name, graph in graphs.items():
                graph.replay()
                if name == "prepare":
                    verify_routes(torch, f"{case} replay-{misses}", outputs[name], expected_routes)
            verify(f"replay-{misses}", expected, expected_routes, outputs)
            if args.check_only or misses not in args.misses:
                report(**case, eager=2, replay=misses, output_and_hot_byte_equal=True, routes_equal=True)
                continue
            samples = {name: [] for name in graphs}
            for r in range(args.rounds):
                for name in graphs if r % 2 == 0 else reversed(graphs):
                    samples[name].append(measure(npu, graphs[name], args.iters))
            times = {name: statistics.median(values) for name, values in samples.items()}
            report(
                **case,
                misses_per_query=misses,
                misses_total=rows * misses,
                output_and_hot_byte_equal=True,
                routes_equal=True,
                **{f"{name}_us": value for name, value in times.items()},
                **{f"{name}_samples": values for name, values in samples.items()},
                amortized_us=times["fused"] + times["prepare"] / 3,
                saved_us=times["separate"] - times["fused"],
                speedup=times["separate"] / times["fused"],
            )
    finally:
        npu.synchronize()
        for graph in reversed(graphs.values()):
            graph.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, choices=range(2, 33), default=[4, 8, 16])
    parser.add_argument("--heads", nargs="+", type=int, choices=(8, 64, 128), default=[128, 64])
    parser.add_argument("--stride-rows", type=int, choices=(128, 256, 512), default=512)
    parser.add_argument("--misses", nargs="+", type=int, default=[0, 1, 8, 32, 128, 512, 2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--check-only", action="store_true", help="Check all plans without repeated timing replays")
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
