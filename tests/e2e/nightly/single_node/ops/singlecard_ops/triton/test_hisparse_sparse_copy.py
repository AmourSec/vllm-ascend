# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check ordered-plan refill against byte indexing, including ACL graph replay."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.ops.triton.hisparse_sparse_copy import sparse_copy

pytestmark = pytest.mark.skipif(not is_950(), reason="MemFabric ordered refill requires Ascend 950")


@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 576), (torch.bfloat16, 512), (torch.int8, 656)])
def test_sparse_copy_mixed_misses_and_changed_graph_inputs(dtype, width):
    rows, topk, block = 9, 2048, 128
    capacity = rows * topk
    # Both source and destination start inside an allocation. Interleave an
    # untouched layer between pages and compare the whole slab, byte for byte.
    storage = allocate_mapped_host((capacity + block, width), dtype, memfabric=True)
    mapping = storage._hisparse_registration
    graph = None
    try:
        host = storage[block:]
        generator = torch.Generator().manual_seed(123)
        host.view(torch.uint8).random_(0, 256, generator=generator)
        slab = torch.empty((capacity // block, 2, block, width), device="npu", dtype=dtype)
        hot = slab[:, 1]
        src = torch.empty((rows, topk), dtype=torch.int32, device="npu")
        dst = torch.empty_like(src)
        counts = torch.zeros(rows, dtype=torch.int32, device="npu")

        def forward():
            sparse_copy(mapping, host, hot, src, dst, counts)

        # Empty descriptors warm up the real layout without reading stale IDs.
        forward()
        torch.npu.synchronize()
        cases = ([2048, 0, 1, 56, 57, 63, 64, 65, 3], [2, -1, 0, 0, 0, 1, 0, 2049, 137], [0] * rows)
        for capture in (False, True):
            if capture:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    forward()
            for live in cases:
                source = torch.randperm(capacity, dtype=torch.int32, generator=generator).view(rows, topk)
                destination = torch.randperm(capacity, dtype=torch.int32, generator=generator).view(rows, topk)
                source[0, 0] = -1
                source[0, 1] = capacity
                destination[-1, 0] = -1
                destination[-1, 1] = capacity
                lengths = torch.tensor(live, dtype=torch.int32)
                src.copy_(source)
                dst.copy_(destination)
                counts.copy_(lengths)
                slab.view(torch.uint8).fill_(203)
                if graph is None:
                    forward()
                else:
                    graph.replay()
                torch.npu.synchronize()

                expected = torch.full(slab.view(torch.uint8).shape, 203, dtype=torch.uint8)
                selected = torch.arange(topk) < lengths[:, None]
                valid = selected & (source >= 0) & (destination >= 0) & (destination < capacity)
                indices = destination[valid].long()
                values = source[valid].long()
                payload = host.view(torch.uint8)[values.clamp_max(capacity - 1)]
                payload[values >= capacity] = 0
                expected[indices // block, 1, indices % block] = payload
                torch.testing.assert_close(slab.view(torch.uint8).cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapping.close()
