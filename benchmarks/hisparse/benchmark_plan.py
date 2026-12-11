# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time the two adapters, the complete ordered resolver and the stock resolver.

Reuses the hardware test's overlapping three-request batch. Run that test
first for the independent LRU and physical-address reference. This benchmark
measures the hot state after the first fill, with the C8 attention stride.
"""

import json
import runpy
import statistics
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps, ResolverWorkspace
from vllm_ascend.ops.triton.hisparse_plan import prepare_ordered, publish_ordered


def measure(fn):
    for _ in range(5):
        fn()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fn()
    timings = []
    for _ in range(5):
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(200):
            graph.replay()
        stop.record()
        stop.synchronize()
        timings.append(start.elapsed_time(stop) * 1000 / 200)
    return statistics.median(timings)


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parents[2]
    fixtures = runpy.run_path(
        str(root / "tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_ordered_plan.py")
    )
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    requests = fixtures["_REQUESTS"]
    for width, capacity in [(1, 4096), (4, 8192)]:
        rows = requests * width
        args = fixtures["_buffers"](rows, capacity, device)
        starts = torch.zeros(requests + 1, dtype=torch.int32, device=device)
        args["resident_block_table"].fill_(0)
        args["lru_slots"].copy_(torch.arange(capacity).to(torch.int16).repeat(requests, 1))
        args["stats"].zero_()
        args["max_union_rows"] = width * 2048

        def table(n):
            return torch.arange(1, requests * n + 1).view(requests, n).tolist()

        fixtures["_set_batch"](
            args, starts, list(range(requests)), [width] * requests, table(48), table(capacity // 128), None
        )
        ws = ResolverWorkspace(rows, capacity, width * 2048, device, max_topk=2048, ordered_requests=requests)
        plan = ws.ordered
        native = HiSparseNPUOps(None, ws, attention_block_stride=256)
        times = {
            "ordered_us": measure(partial(plan.resolve, starts, args, 256)),
            "prepare_us": measure(partial(prepare_ordered, plan, starts, args, requests)),
            "publish_us": measure(partial(publish_ordered, plan, starts, args, requests, 256)),
        }
        if (plan.scratch[:rows].cpu() < 0).any() or args["swap_counts"].cpu().any():
            raise RuntimeError("Expected a valid, fully cached batch after warmup")
        physical = args["attention_indices"].cpu()
        times["native_us"] = measure(partial(native._resolve, ws, args))
        torch.testing.assert_close(physical, args["attention_indices"].cpu(), rtol=0, atol=0)
        print(json.dumps({"requests": requests, "width": width, **times}), flush=True)


if __name__ == "__main__":
    main()
