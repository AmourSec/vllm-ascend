# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the packet join, including stale reverse entries on graph replay."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hisparse_refill_routes import prepare_refill_routes

pytestmark = pytest.mark.skipif(not is_950(), reason="BF16 fused SFA requires Ascend 950")


@pytest.mark.parametrize("stride", [128, 256, 512])
def test_refill_routes_replay_on_side_stream(stride):
    rows, k = 3, 2048
    span = 2 * stride + 128
    selection = torch.full((rows, k), -1, dtype=torch.int32)
    selection[0, :5] = torch.tensor([stride + 1, 0, stride + 1, 4, 13])
    selection[1, :3] = torch.tensor([0, 128, 2 * stride + 1])
    selection[2, :2] = torch.tensor([13, span])
    ordered = selection.npu()
    lengths = torch.tensor([5, 2, 2], dtype=torch.int32, device="npu")
    destinations = torch.full_like(ordered, -1)
    counts = torch.zeros(rows, dtype=torch.int32, device="npu")
    side = torch.npu.Stream()

    def run():
        result = prepare_refill_routes(ordered, lengths, destinations, counts, span, stride, stream=side)
        torch.npu.current_stream().wait_stream(side)
        return result

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            routes, table = run()
        for slot in (0, 13, None, 0):
            dst = torch.full_like(selection, -1)
            expected = selection.clone()
            expected[1, 2] = expected[2, 1] = -1
            compact = torch.full_like(selection, -1)
            owners = torch.full_like(selection, torch.iinfo(torch.int32).max)
            sizes = [0, 0, 0]
            if slot is not None:
                # Invalid live descriptors occupy ordinals. The last valid
                # row occurs only outside the query's valid prefix.
                sizes = [2, 0, 3]
                dst[0, :2] = torch.tensor([slot, 129])
                dst[2, :3] = torch.tensor([-1, 257, 384])
                compact[0, :5] = torch.tensor([slot, stride + 1, -1, 2 * stride + 1, -1])
                expected[expected == slot] = -2
                expected[expected == stride + 1] = -3
                owners[0, :2] = torch.tensor([1 if slot == 0 else 4, 0])
            counts.copy_(torch.tensor(sizes, dtype=torch.int32))
            destinations.copy_(dst)
            graph.replay()
            assert torch.equal(routes.cpu(), expected)
            assert torch.equal(table.cpu().view(2, rows, k), torch.stack([compact, owners]))
    finally:
        torch.npu.synchronize()
        graph.reset()
