# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check ordered HiSparse QLI against the native A5 V2 path and a CPU oracle.

Run `python benchmarks/hisparse/benchmark_ordered_qli.py --device 0 --heads 32`
after activating the native CANN and rebuilt vLLM Ascend V2 vendor kernels.
The ordered V2 kernel stores cutoff ties in bit 30. Reconstruct native
column order outside of the timed region and require exact equality.
Check CPU order, scores, padding and every tag independently.
"""

import argparse
import json
import statistics
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # noqa: E402,F401

enable_custom_op()

from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig  # noqa: E402
from vllm_ascend.device.device_op import A5DeviceAdaptor  # noqa: E402
from vllm_ascend.hisparse.ordered_qli import ordered_qli  # noqa: E402

PAGE, DIM, TOPK = 128, 128, 2048


def make_inputs(batch, width, length, heads, device, no_ties):
    """Use exact scores, shuffled pages and HiSparse's K/scale strides."""
    generator = torch.Generator().manual_seed(42)
    pages = (length + PAGE - 1) // PAGE
    rows = batch * width
    # Each query lane reads two channels. Even and odd heads have different
    # weights and Q scales, so the oracle also checks the scale plane layout.
    channels = torch.randint(-6, 9, (batch, pages * PAGE, width, 2), generator=generator, dtype=torch.int8)
    channels[:, length - width : length] = 32
    scales = torch.randint(1, 3, (batch, pages * PAGE), generator=generator).float()
    query = torch.zeros((batch, width, heads, DIM))
    for lane in range(width):
        query[:, lane, ::2, 2 * lane] = 1
        query[:, lane, 1::2, 2 * lane + 1] = 1
    q_scale = torch.randint(1, 3, (rows, heads), generator=generator).float()
    projection = torch.randint(1, 4, (rows, DIM + heads), generator=generator).bfloat16()
    if no_ties:
        # Spread unique, exactly representable BF16 scores above the cutoff.
        # Eight unit heads multiply each K scale by an exact power of two.
        channels.fill_(1)
        q_scale.fill_(1)
        projection.zero_()
        projection[:, DIM : DIM + 8] = 1
        for request in range(batch):
            n = min(pages * PAGE, 4096)
            scales[request].zero_()
            chosen = torch.randperm(pages * PAGE, generator=generator)[:n]
            scales[request, chosen] = ((torch.arange(n, dtype=torch.int32) + 14000) << 16).view(torch.float32)
    factors = (q_scale * projection[:, DIM:]).view(rows, heads // 2, 2).sum(1)
    lengths = [max(width, length - i) for i in range(batch)]
    row_scores = []
    expected = torch.full((rows, 1, TOPK), -1, dtype=torch.int32)
    for row in range(rows):
        request, lane = divmod(row, width)
        visible = lengths[request] - width + lane + 1
        vectors = channels[request, :visible, lane].clamp_min(0).float()
        scores = (vectors * factors[row]).sum(1) * scales[request, :visible]
        # Arch35 uses CAST_ROUND to convert the nonnegative FP32 score
        # to a BF16 sorting key (nearest, midpoint away from zero).
        scores = ((scores.view(torch.int32) + 0x8000) & -65536).view(torch.float32)
        row_scores.append(scores)
        selected = scores.argsort(descending=True, stable=True)[:TOPK]
        expected[row, 0, : selected.numel()] = selected.sort().values

    table = torch.randperm(batch * pages, generator=generator).view(batch, pages)
    # Fill logical pages in their physical order before transferring the entire
    # slab. Transferring its two views separately would lose the page strides.
    slab = torch.zeros((batch * pages, PAGE * (DIM + 4)), dtype=torch.uint8)
    key_bytes = slab[:, : PAGE * DIM].view(-1, PAGE, DIM)
    physical = table.flatten()
    values = channels.reshape(-1, PAGE, width * 2).to(torch.float8_e4m3fn)
    key_bytes[physical, :, : width * 2] = values.view(torch.uint8)
    slab[:, PAGE * DIM :].view(torch.float32)[physical] = scales.reshape(-1, PAGE)
    slab = slab.to(device)
    key = slab[:, : PAGE * DIM].view(torch.float8_e4m3fn).view(-1, PAGE, 1, DIM)
    key_scale = slab[:, PAGE * DIM :].view(torch.float32).view(-1, PAGE, 1, 1)
    indexer = SimpleNamespace(
        n_head=heads, head_dim=DIM, topk_tokens=TOPK, k_cache=SimpleNamespace(kv_cache=(key, key_scale))
    )
    starts = torch.arange(0, rows + 1, width, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        actual_seq_lengths_query=starts[1:],
        actual_seq_lengths_key=seq_lens,
        block_table=table.int().to(device),
    )
    # The native V2 metadata producer is shared across layers. Build it once
    # outside the timed region, exactly as the indexer metadata builder does.
    buffers = QLIMetadataBuffers(QLIMetadataConfig(heads, DIM, 1), batch)
    metadata.qli_inputs = buffers.build("target", starts, seq_lens, A5DeviceAdaptor.get_indexer_metadata_op())
    metadata.ordered_qli_inputs = buffers.build(
        "ordered", starts, seq_lens, torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata
    )
    query = query.view(-1, DIM).to(torch.float8_e4m3fn).to(device)
    weights = projection.to(device)[:, DIM:]
    return (query, weights, indexer, metadata, q_scale.flatten().to(device)), expected, row_scores


CUTOFF_BIT = 1 << 30


def native_qli(query, weights, indexer, metadata, query_scale):
    return A5DeviceAdaptor.indexer_select_post_process(
        query,
        query_scale,
        (weights.shape[0], indexer.n_head, DIM),
        weights,
        indexer.k_cache.kv_cache,
        0,
        1,
        metadata,
        metadata.actual_seq_lengths_query,
        metadata.actual_seq_lengths_key,
        True,
        False,
        True,
        topk=TOPK,
    )


def diagnose(outputs, expected, row_scores):
    """Check every implementation independently before comparing the two."""
    errors = []
    summary = {"set_difference_ids": 0, "score_difference_ranks": 0, "max_score_delta": 0.0}
    for name, output in outputs.items():
        if output.shape != expected.shape or output.dtype != expected.dtype:
            errors.append(f"{name}: expected {expected.shape} int32, got {output.shape} {output.dtype}")
    if errors:
        return {"errors": errors}

    encoded = outputs["ordered"]
    decoded = torch.where(encoded >= 0, encoded & (CUTOFF_BIT - 1), encoded)
    outputs = {**outputs, "ordered": decoded}
    summary.update(incorrect_tag_count=0, restored_id_mismatch=0)
    for row, scores in enumerate(row_scores):
        count = min(TOPK, scores.numel())
        wanted = expected[row, 0, :count].long()
        wanted_scores = scores[wanted].sort(descending=True).values
        strong = (encoded[row, 0] >= 0) & (encoded[row, 0] < CUTOFF_BIT)
        restored = torch.cat((decoded[row, 0][strong], decoded[row, 0][~strong]))
        mismatch = restored != outputs["native_v2"][row, 0]
        summary["restored_id_mismatch"] += int(mismatch.count_nonzero())
        if mismatch.any():
            pos = int(mismatch.nonzero()[0, 0])
            native = int(outputs["native_v2"][row, 0, pos])
            errors.append(f"restore row {row} col {pos} expected native {native}, got {int(restored[pos])}")
        wanted_tags = (scores[wanted] == wanted_scores[-1]) & (count == TOPK)
        incorrect = wanted_tags != (encoded[row, 0, :count] >= CUTOFF_BIT)
        summary["incorrect_tag_count"] += int(incorrect.count_nonzero())
        if incorrect.any():
            pos = int(incorrect.nonzero()[0, 0])
            errors.append(f"ordered row {row} ID {int(wanted[pos])} expected cutoff tag {bool(wanted_tags[pos])}")
        selections = {}
        for name, output in outputs.items():
            ids = output[row, 0, :count].long()
            if (output[row, 0, count:] != -1).any():
                errors.append(f"{name} row {row}: padding after column {count} must be -1")
            invalid = ids[(ids < 0) | (ids >= scores.numel())]
            if invalid.numel():
                errors.append(f"{name} row {row}: IDs {invalid[:5].tolist()} outside [0, {scores.numel()})")
                continue
            if ids.unique().numel() != count:
                errors.append(f"{name} row {row}: duplicate IDs")
            selected_scores = scores[ids].sort(descending=True).values
            selections[name] = (set(ids.tolist()), selected_scores)
            delta = (selected_scores - wanted_scores).abs()
            if delta.any():
                rank = int(delta.nonzero()[0, 0])
                errors.append(
                    f"{name} row {row}: {int(delta.count_nonzero())} wrong scores, max delta {float(delta.max())}, "
                    f"rank {rank} expected {float(wanted_scores[rank])}, got {float(selected_scores[rank])}"
                )
            # Native V2 can break a cutoff tie differently. Ordered V2 must
            # match stable top-k and the exact ascending order of logical IDs.
            if name == "ordered" and not torch.equal(ids, wanted):
                col = int((ids != wanted).nonzero()[0, 0])
                errors.append(
                    f"ordered row {row}: column {col} expected ID {int(wanted[col])}, got {int(ids[col])}, "
                    f"cutoff {float(wanted_scores[-1])}, strictly increasing={bool((ids.diff() > 0).all())}"
                )

        if len(selections) == 2:
            native_ids, native_scores = selections["native_v2"]
            ordered_ids, ordered_scores = selections["ordered"]
            diff = native_ids ^ ordered_ids
            delta = (native_scores - ordered_scores).abs()
            summary["set_difference_ids"] += len(diff)
            summary["score_difference_ranks"] += int(delta.count_nonzero())
            summary["max_score_delta"] = max(summary["max_score_delta"], float(delta.max()))
            if diff and "first_set_difference" not in summary:
                summary["first_set_difference"] = {
                    "row": row,
                    "cutoff": float(wanted_scores[-1]),
                    "native_only": sorted(native_ids - ordered_ids)[:5],
                    "ordered_only": sorted(ordered_ids - native_ids)[:5],
                    "all_differences_at_cutoff": bool((scores[list(diff)] == wanted_scores[-1]).all()),
                }
    return {**summary, "error_count": len(errors), "errors": errors[:10]}


def prepare(fn, inputs, args):
    for _ in range(args.warmup):
        output = fn(*inputs)
    eager = output.cpu()
    if args.eager:
        return eager, lambda: fn(*inputs)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        # The host dispatch of one tiny graph can outlast the actual kernel.
        # Capture the same number of calls on both sides to time device work.
        for _ in range(args.calls_per_graph):
            captured = fn(*inputs)

    def replay():
        graph.replay()
        return captured

    return eager, replay


def measure(args, length, width):
    inputs, expected, row_scores = make_inputs(
        args.batch, width, length, args.heads, f"npu:{args.device}", args.no_ties
    )
    eager, runners = {}, {}
    for name, fn in (("native_v2", native_qli), ("ordered", ordered_qli)):
        eager[name], runners[name] = prepare(fn, inputs, args)
    checks = {"eager": diagnose(eager, expected, row_scores)}
    reference = eager
    if not args.eager:
        reference = {name: run().cpu() for name, run in runners.items()}
        checks["graph"] = diagnose(reference, expected, row_scores)
        checks["graph"]["identical_to_eager"] = {name: torch.equal(reference[name], eager[name]) for name in eager}
    shape = {
        "batch": args.batch,
        "width": width,
        "heads": args.heads,
        "max_seq_len": length,
        "no_ties": args.no_ties,
    }
    if any(report["errors"] for report in checks.values()):
        print(json.dumps({**shape, "checks": checks, "passed": False}), flush=True)
        return False
    times = {"native_v2": [], "ordered": []}
    calls = 1 if args.eager else args.calls_per_graph
    for i in range(args.rounds):
        for name in runners if i % 2 == 0 else reversed(runners):
            start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.iterations):
                output = runners[name]()
            stop.record()
            stop.synchronize()
            times[name].append(start.elapsed_time(stop) * 1000 / (args.iterations * calls))
            actual = output.cpu()
            if not torch.equal(actual, reference[name]):
                report = diagnose({**reference, name: actual}, expected, row_scores)
                checks[f"{name}_round_{i}"] = report
                if report["errors"]:
                    print(json.dumps({**shape, "checks": checks, "passed": False}), flush=True)
                    return False
    native, ordered = map(statistics.median, times.values())
    result = {
        **shape,
        "checks": checks,
        "device": torch.npu.get_device_name(args.device),
        "mode": "eager" if args.eager else "graph",
        "iterations": args.iterations,
        "calls_per_replay": calls,
        "native_v2_us": times["native_v2"],
        "ordered_us": times["ordered"],
        "native_v2_median_us": native,
        "ordered_median_us": ordered,
        "speedup": native / ordered,
        "passed": ordered <= native,
    }
    print(json.dumps(result), flush=True)
    return result["passed"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--heads", type=int, choices=(8, 16, 24, 32, 64), default=32)
    parser.add_argument("--lengths", nargs="+", type=int, default=[511, 2048, 2049, 4097, 16385, 65536, 140000])
    parser.add_argument("--widths", nargs="+", type=int, choices=range(1, 9), default=[1, 4])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--calls-per-graph", type=int, default=1, help="Use 8 to amortize host replay overhead")
    parser.add_argument("--no-ties", action="store_true", help="Use distinct BF16 scores above and at the cutoff")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    counts = (args.batch, args.warmup, args.rounds, args.iterations, args.calls_per_graph)
    if min(counts) < 1 or min(args.lengths) < max(args.widths):
        parser.error("Counts must be positive and lengths must cover all query lanes.")
    torch.npu.set_device(args.device)
    passed = [measure(args, length, width) for length in args.lengths for width in args.widths]
    if not all(passed):
        raise SystemExit("QLI correctness or median latency gate failed. See the per-shape JSON diagnostics.")


if __name__ == "__main__":
    main()
