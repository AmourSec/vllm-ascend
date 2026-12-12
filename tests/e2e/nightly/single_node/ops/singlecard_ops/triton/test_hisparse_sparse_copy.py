# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check ordered-plan refill against byte indexing, including ACL graph replay."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.ops.triton.hisparse_sparse_copy import scatter_prefetched, sparse_copy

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


@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 576), (torch.bfloat16, 512), (torch.int8, 656)])
def test_scatter_prefetched_replays_global_prefixes_and_falls_back_to_host(dtype, width):
    rows, topk, block = 17, 2048, 128
    capacity, staged_rows = 1024, 256
    storage = allocate_mapped_host((capacity + block, width), dtype, memfabric=True)
    mapping = storage._hisparse_registration
    graph = None
    try:
        host = storage[block:]
        row_bytes = width * host.element_size()
        generator = torch.Generator().manual_seed(1234)
        host.view(torch.uint8).random_(0, 256, generator=generator)
        slab = torch.empty((capacity // block, 2, block, width), device="npu", dtype=dtype)
        hot = slab[:, 1]
        src = torch.empty((rows, topk), dtype=torch.int32, device="npu")
        dst = torch.empty_like(src)
        counts = torch.zeros(rows, dtype=torch.int32, device="npu")
        staging = torch.full((64 + staged_rows * row_bytes,), 255, dtype=torch.uint8, device="npu")

        def forward():
            scatter_prefetched(staging, mapping, host, hot, src, dst, counts)

        forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            forward()

        # Nonuniform counts cross two team boundaries in the direct kernel.
        # Move the start of each compact prefix while reusing the same graph.
        a = [3, 0, 1, 2, 8, 9, 63, 0, 7, 1, 0, 0, 1, 0, 3, 5, 65]
        b = [0, 2, 0, 0, 0, 0, 0, 1, 37, 0, 1, 0, 0, 0, 0, 65, 3]
        overflow = [128] + [0] * 7 + [127] + [0] * 7 + [9]
        # A nonzero upper byte alone must invalidate the entire staged payload.
        for status, live in ((0, a), (0, b), (-1, a), (1 << 24, b), (1, overflow), (0, [0] * rows), (0, a)):
            lengths = torch.tensor(live, dtype=torch.int32)
            selected = torch.arange(topk) < lengths[:, None]
            source = torch.full((rows, topk), -1, dtype=torch.int32)
            destination = torch.full_like(source, -1)
            n = sum(live)
            source[selected] = torch.randperm(capacity, dtype=torch.int32, generator=generator)[:n]
            destination[selected] = torch.randperm(capacity, dtype=torch.int32, generator=generator)[:n]
            if live[0]:
                source[0, 0], source[0, 1] = -1, capacity
                destination[0, 2] = -1
            host_ids = source[selected].long()
            hot_ids = destination[selected].long()
            payload = host.view(torch.uint8)[host_ids.clamp(0, capacity - 1)]
            # Make every prefetched byte differ from its Host counterpart so
            # an accidental fallback or stale success flag cannot pass.
            packed = payload.bitwise_xor(0xA5)
            packet = torch.full_like(staging, 0xCC, device="cpu")
            packet[:4].view(torch.int32).fill_(status)
            prefix = packed[:staged_rows].flatten()
            packet[64 : 64 + prefix.numel()] = prefix
            staging.copy_(packet)
            src.copy_(source)
            dst.copy_(destination)
            counts.copy_(lengths)
            slab.view(torch.uint8).fill_(203)
            graph.replay()
            torch.npu.synchronize()

            expected = torch.full(slab.view(torch.uint8).shape, 203, dtype=torch.uint8)
            values = packed if status == 0 else payload
            values[host_ids >= capacity] = 0
            valid = (host_ids >= 0) & (hot_ids >= 0)
            indices = hot_ids[valid]
            expected[indices // block, 1, indices % block] = values[valid]
            torch.testing.assert_close(
                slab.view(torch.uint8).cpu(),
                expected,
                rtol=0,
                atol=0,
                msg=lambda details, status=status, n=n: f"status={status} misses={n}\n{details}",
            )
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapping.close()


@pytest.mark.parametrize("poller", [False, True], ids=["host_func", "poller"])
def test_cpu_prefetch_callback_replays_side_stream_copies_and_recovers_from_overflow(poller):
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

    rows, topk, block, width = 9, 2048, 128, 656
    capacity, limit = 512, 129
    layers = 3 if poller else 1
    arena = allocate_mapped_host((layers, capacity, width), torch.uint8, memfabric=True)
    mapping = arena._hisparse_registration
    graph = worker = None
    try:
        slab = torch.empty((capacity // block, layers + 1, block, width), device="npu", dtype=torch.uint8)
        observed = torch.empty_like(slab)
        src = torch.full((rows, topk), -1, dtype=torch.int32, device="npu")
        dst = torch.empty_like(src)
        counts = torch.zeros(rows, dtype=torch.int32, device="npu")
        host_src = torch.empty(src.shape, dtype=torch.int32, device="cpu", pin_memory=True)
        host_counts = torch.empty(rows, dtype=torch.int32, device="cpu", pin_memory=True)
        packed = torch.zeros(64 + limit * width, dtype=torch.uint8, device="cpu", pin_memory=True)
        packets = [torch.full_like(packed, 0xCF, device="npu") for _ in range(layers)]
        for packet in packets:
            packet[:64].zero_()
        jobs = [
            torch.classes._C_ascend.HiSparseCpuPrefetch(host, host_src, host_counts, packed, packet)
            for host, packet in zip(arena.unbind(), packets, strict=True)
        ]
        if poller:
            mailbox = torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True)
            worker = torch.classes._C_ascend.HiSparsePrefetchWorker(mailbox)
            ticket = worker.add(*jobs)
            assert ticket > 0
            device_ticket = torch.tensor([ticket], dtype=torch.int64, device="npu")
        # Keep stable Host and Hot views with each graph binding.
        bindings = [
            (job, packet, arena[i], slab[:, i + 1]) for i, (job, packet) in enumerate(zip(jobs, packets, strict=True))
        ]
        side, ready = torch.npu.Stream(), torch.npu.Event()

        def forward():
            current = torch.npu.current_stream()
            side.wait_stream(current)
            with torch.npu.stream(side):
                host_counts.copy_(counts, non_blocking=True)
                host_src.copy_(src, non_blocking=True)
                if poller:
                    mailbox.copy_(device_ticket, non_blocking=True)
                for job, packet, host, hot in bindings:
                    if poller:
                        job.wait_ready()
                    else:
                        job.submit()
                    scatter_prefetched(packet, mapping, host, hot, src, dst, counts)
                ready.record(side)
            current.wait_event(ready)
            observed.copy_(slab)

        forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            forward()
        torch.npu.synchronize()
        calls, transferred, fallbacks = jobs[0].stats()
        generator = torch.Generator().manual_seed(37)
        expected_packets = [packet[64:].cpu() for packet in packets]
        for a, b, c in ((0, 0, 0), (0, 0, 1), (1, 126, 2), (1, 126, 3), (0, 0, 0), (2, 0, 1)):
            sizes = torch.tensor([a, 0, 0, 0, b, 0, 0, 0, c], dtype=torch.int32)
            selected = torch.arange(topk) < sizes[:, None]
            n = a + b + c
            source = torch.full((rows, topk), -1, dtype=torch.int32)
            dest = torch.full_like(source, -1)
            source[selected] = torch.randperm(capacity, dtype=torch.int32, generator=generator)[:n]
            dest[selected] = torch.randperm(capacity, dtype=torch.int32, generator=generator)[:n]
            arena.random_(0, 256, generator=generator)
            src.copy_(source)
            dst.copy_(dest)
            counts.copy_(sizes)
            slab.fill_(203)
            graph.replay()
            torch.npu.synchronize()

            failed = n > limit
            calls += 1
            transferred += 0 if failed else n
            fallbacks += int(failed)
            if poller:
                assert mailbox.item() == 0
            else:
                assert packed[:4].view(torch.int32).item() == int(failed)
            indices = dest[selected].long()
            expected = torch.full(slab.shape, 203, dtype=torch.uint8)
            for i, (job, packet, host, _) in enumerate(bindings):
                assert list(job.stats()) == [calls, transferred, fallbacks], f"misses={n}, layer={i}"
                assert packet[:4].view(torch.int32).item() == int(failed)
                if poller:
                    assert packet[32:40].view(torch.int64).item() == 0, f"unconsumed ready flag, layer={i}"
                payload = host[source[selected].long()]
                if not failed:
                    expected_packets[i][: n * width] = payload.flatten()
                torch.testing.assert_close(packet[64:].cpu(), expected_packets[i], rtol=0, atol=0)
                expected[indices // block, i + 1, indices % block] = payload
            torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        # The worker retains its three jobs, including their Host views.
        # Join the worker after the final replay and before unmapping the arena.
        del worker
        mapping.close()


@pytest.mark.parametrize("transport", ["mapped", "snapshot"])
def test_snapshot_worker_staged_and_fallback_refills_with_changed_descriptors(transport, monkeypatch):
    """Separate graph production and consumption to force both sources deterministically."""
    from importlib import import_module

    from vllm_ascend.hisparse.cpu_prefetch import CpuPrefetch, PrefetchStorage
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    rows, topk, block, width = 2, 2048, 128, 656
    arena = allocate_mapped_host((3, 512, width), torch.uint8, memfabric=True)
    mapping = arena._hisparse_registration
    graphs = []
    try:
        gen = torch.Generator().manual_seed(12)
        arena.random_(0, 256, generator=gen)
        slab = torch.empty((4, 4, block, width), dtype=torch.uint8, device="npu")
        src = torch.zeros((rows, topk), dtype=torch.int32, device="npu")
        dst = torch.zeros_like(src)
        counts = torch.zeros(rows, dtype=torch.int32, device="npu")
        if transport == "snapshot":
            from vllm_ascend.hisparse import cpu_prefetch

            def unavailable(_nbytes):
                raise cpu_prefetch.NativeHostMappingUnavailable("Simulated missing native Host mapping")

            monkeypatch.setattr(cpu_prefetch, "NativePrefetchControl", unavailable)
        storage = PrefetchStorage(src.device, rows, topk, width)
        if transport == "mapped" and storage.native_control is None:
            pytest.skip("The running driver does not expose native mapped Host control.")
        assert (storage.native_control is not None) == (transport == "mapped")
        binding = CpuPrefetch(storage, measure=True)
        for i in range(3):
            binding.bind(i, mapping, arena[i], slab[:, i])

        def publish():
            binding.start(src, dst, counts)
            if storage.native_control is None:
                torch.npu.current_stream().wait_stream(storage.stream)

        def consume():
            for i in range(3):
                binding.stage(i)
                binding.wait(i)

        publish()
        torch.npu.synchronize()
        storage.worker.drain()
        consume()
        torch.npu.synchronize()
        for forward in (publish, consume):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
            graphs.append(graph)
        cases = [(1, True, (1, 1, 1)), (31, False, (1, 1, 1)), (9, True, (1, 1, 1))]
        if transport == "mapped":
            cases.extend([(7, True, (1, 0, 2)), (17, True, (2, 1, 1))])
        for n, active, completion in cases:
            source = torch.randperm(512, generator=gen, dtype=torch.int32)[: n + 1]
            dest = torch.randperm(512, generator=gen, dtype=torch.int32)[: n + 1]
            src[0, :n].copy_(source[:n])
            src[1, :1].copy_(source[n:])
            dst[0, :n].copy_(dest[:n])
            dst[1, :1].copy_(dest[n:])
            counts.copy_(torch.tensor([n, 1], dtype=torch.int32))
            slab.fill_(193)
            before = binding.consumption()
            graphs[0].replay()
            torch.npu.synchronize()
            storage.worker.drain()
            # Mutating Host after an acknowledged, complete gather distinguishes
            # staged data from accidental MTE reads. Inactive groups must use Host.
            expected = torch.full(slab.shape, 193, dtype=torch.uint8)
            if not active:
                storage.control[1].zero_()
            for i, flag in enumerate(completion):
                # Force a partial arrival only after the worker has drained.
                ready = storage.staging[i][32:40].view(torch.int64)
                assert ready.item() == 1
                if flag != 1:
                    ready.fill_(flag)
                payload = arena[i, source.long()].clone()
                changed = payload.bitwise_xor(0xA5)
                arena[i, source.long()] = changed
                expected[dest.long() // block, i, dest.long() % block] = payload if active and flag == 1 else changed
            graphs[1].replay()
            torch.npu.synchronize()
            torch.testing.assert_close(slab.cpu(), expected, rtol=0, atol=0)
            for a, b, flag in zip(before, binding.consumption(), completion, strict=True):
                staged = active and flag == 1
                assert tuple(y - x for x, y in zip(a, b)) == (1, n + 1 if staged else 0, 0 if staged else n + 1)
    finally:
        torch.npu.synchronize()
        for graph in graphs:
            graph.reset()
        mapping.close()


def test_shared_packet_scatter_replays_each_layer_and_falls_back_on_partial_ordinals():
    from vllm_ascend.ops.triton.hisparse_sparse_copy import scatter_opportunistic
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    width, block, capacity, limit = 656, 128, 256, 103
    lengths = torch.tensor([64, 1, 0, 27, 0, 1, 2, 3, 0, 9, 2], dtype=torch.int32)
    counts = lengths.to("npu")
    mask = torch.arange(2048) < lengths[:, None]
    total = lengths.sum().item()
    gen = torch.Generator().manual_seed(29)
    src, dst = (torch.randperm(capacity, generator=gen)[:total] for _ in range(2))
    source = torch.full(mask.shape, -1, dtype=torch.int32)
    destination = torch.full_like(source, -1)
    source[mask], destination[mask] = src.int(), dst.int()
    source, destination = source.to("npu"), destination.to("npu")
    init_device_properties_triton()
    totals = torch.zeros((3, get_vectorcore_num(), 3), device="npu", dtype=torch.int64)
    control = torch.zeros(3, dtype=torch.int64, device="npu")
    slab = torch.empty((capacity // block, 4, block, width), device="npu", dtype=torch.uint8)
    arena = allocate_mapped_host((3, capacity, width), torch.uint8, memfabric=True)
    mapping = arena._hisparse_registration
    graph = None
    try:
        arena.random_(0, 256, generator=gen)
        host_rows = arena[:, src].transpose(0, 1).contiguous()
        packed = host_rows.bitwise_xor(0xA5)
        # Include two complete layers and one byte of the last layer in the
        # trailing ordinal. All three layers must use Host for this ordinal.
        payload = packed.flatten()[: (limit * 3 + 2) * width + 1]
        staging = torch.cat((torch.zeros(64, dtype=torch.uint8), payload)).to("npu")
        ready = staging[32:40].view(torch.int64)

        def forward():
            for i in range(3):
                scatter_opportunistic(
                    staging,
                    control,
                    mapping,
                    arena[i],
                    slab[:, i + 1],
                    source,
                    destination,
                    counts,
                    totals=totals[i],
                    packet_layer=i,
                )

        forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            forward()
        for active, completion in ((1, 1), (1, 0), (1, 2), (0, 1), (1, 1)):
            control[1].fill_(active)
            ready.fill_(completion)
            totals.zero_()
            slab.fill_(193)
            graph.replay()
            torch.npu.synchronize()
            used = limit if active and completion == 1 else 0
            expected = torch.full(slab.shape, 193, dtype=torch.uint8)
            selected = host_rows.clone()
            selected[:used] = packed[:used]
            expected[dst // block, 1:, dst % block] = selected
            torch.testing.assert_close(slab.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(totals.cpu().sum(1), torch.tensor([[1, used, total - used]] * 3))
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapping.close()


def test_two_prefetch_bindings_reuse_packets_across_single_and_multirow_replays():
    from importlib import import_module

    from vllm_ascend.hisparse.cpu_prefetch import CpuPrefetch, PrefetchStorage
    from vllm_ascend.ops.triton.hisparse_plan import reserve_prefetch_mapped
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    topk, block, width = 2048, 128, 656
    slab = torch.empty((2, 7, block, width), dtype=torch.uint8, device="npu")
    storage = PrefetchStorage(slab.device, 2, topk, width)
    if storage.native_control is None:
        storage.worker.close()
        pytest.skip("This test requires native mapped Host control.")
    arena = allocate_mapped_host((2, 3, 2 * block, width), torch.uint8, memfabric=True)
    mapping = arena._hisparse_registration
    bindings = [CpuPrefetch(storage, measure=True) for _ in range(2)]
    inputs, graphs = [], []
    source_ids = (torch.tensor([9, 131, 1]), torch.tensor([155, 4, 130]))
    hot_ids = (torch.tensor([128, 5, 3]), torch.tensor([2, 129, 6]))
    try:
        arena.random_(0, 256, generator=torch.Generator().manual_seed(73))
        size = 64 + 2 * topk * width
        assert len({packet.data_ptr() for packet in storage.staging}) == 3
        assert all(packet.shape == (size,) for packet in storage.staging)
        assert storage.packed.shape == (3 * size,) and storage.packed.is_pinned()

        def consume(binding):
            for layer in range(3):
                binding.stage(layer)
                binding.wait(layer)

        for group, sizes in enumerate(([3], [1, 2])):
            binding = bindings[group]
            for layer in range(3):
                binding.bind(layer, mapping, arena[group, layer], slab[:, 1 + 3 * group + layer])
            counts = torch.tensor(sizes, dtype=torch.int32)
            mask = torch.arange(topk) < counts[:, None]
            source = torch.full(mask.shape, -1, dtype=torch.int32)
            dest = torch.full_like(source, -1)
            source[mask], dest[mask] = source_ids[group].int(), hot_ids[group].int()
            descriptors = source.to("npu"), dest.to("npu"), counts.to("npu")
            inputs.append(descriptors)
            binding.prepare_plan(*descriptors)
            consume(binding)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                consume(binding)
            graphs.append(graph)

        def check_consumer(group, staged):
            binding = bindings[group]
            before = binding.consumption()
            slab.fill_(197)
            expected = torch.full(slab.shape, 197, dtype=torch.uint8)
            dest = hot_ids[group]
            for layer in range(3):
                host = arena[group, layer]
                payload = host[source_ids[group]]
                if staged:
                    # Only the acknowledged packet still has the original payload.
                    host[source_ids[group]] = payload.bitwise_xor(0xA5)
                expected[dest // block, 1 + 3 * group + layer, dest % block] = payload
            graphs[group].replay()
            torch.testing.assert_close(slab.cpu(), expected, rtol=0, atol=0)
            for old, new in zip(before, binding.consumption(), strict=True):
                delta = tuple(b - a for a, b in zip(old, new, strict=True))
                assert delta == (1, 3 if staged else 0, 0 if staged else 3)

        # Keep the single-row group's real ticket on device until the other
        # group has attempted reservation. Neither worker timing nor sleeps
        # determine which reservation wins.
        first, second = bindings
        a_src, a_dst, a_counts = inputs[0]
        packets, control, ticket, counts_dva, source_dva = first.prepare_plan(*inputs[0])
        mailbox_dva = storage.mapped_dvas[0]
        held = torch.empty_like(control)
        reserve_prefetch_mapped(a_src, a_counts, packets, control, held.data_ptr(), counts_dva, source_dva, ticket)
        held[1:].copy_(control[1:])
        check_consumer(0, False)
        # Completion of the first two layers cannot retire the ticket.
        ready = [packet[32:40].view(torch.int64) for packet in packets]
        ready[0].fill_(1)
        ready[1].fill_(2)
        second.start(*inputs[1])
        torch.npu.synchronize()
        message = (1 << 32) | ticket
        assert control.cpu().tolist()[:2] == [message, 0]
        assert [word.item() for word in ready] == [1, 2, 0]
        assert storage.mailbox.item() == 0
        assert ticket != second.ticket_ids[2]

        # Release the original leader signal while the second group is busy.
        # Its AIVs will see the first group's ready packets and must use Host.
        ready[0].zero_()
        ready[1].zero_()
        sparse_copy(mapping, arena[0, 0], slab[:, 0], a_src, a_dst, a_counts, signal=(held, mailbox_dva))
        torch.npu.synchronize()
        storage.worker.drain()
        assert [word.item() for word in ready] == [1, 1, 1]
        for layer, packet in enumerate(packets):
            expected_packet = arena[0, layer, source_ids[0]].flatten()
            torch.testing.assert_close(packet[64 : 64 + expected_packet.numel()].cpu(), expected_packet)
        check_consumer(1, False)
        assert first.stats() == [(1, 3, 0)] * 3
        assert second.stats() == [(0, 0, 0)] * 3

        for epoch, group in enumerate((0, 1, 0), start=2):
            binding = bindings[group]
            binding.start(*inputs[group])
            torch.npu.synchronize()
            storage.worker.drain()
            ticket = binding.ticket_ids[inputs[group][2].numel()]
            assert storage.mailbox.item() == ((epoch << 32) | ticket)
            check_consumer(group, True)
        assert first.stats() == [(3, 9, 0)] * 3
        assert second.stats() == [(1, 3, 0)] * 3
    finally:
        torch.npu.synchronize()
        for graph in graphs:
            graph.reset()
        mapping.close()
        storage.native_control.close()


@pytest.mark.parametrize("width", [656, 1152])
@pytest.mark.parametrize("pipelined", [False, True], ids=["grouped", "pipelined"])
def test_mapped_prefetch_reuses_packets_after_empty_and_rejected_transfers(width, pipelined):
    """Read the actual packets, even when fast graph replay would choose the Host fallback."""
    from importlib import import_module

    from vllm_ascend.hisparse.cpu_prefetch import PrefetchStorage
    from vllm_ascend.ops.triton.hisparse_plan import reserve_prefetch_mapped
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    rows, topk, host_rows, capacity = 9, 2048, 4096, 16384
    source = torch.empty((rows, topk), dtype=torch.int32, device="npu")
    counts = torch.empty(rows, dtype=torch.int32, device="npu")
    storage = PrefetchStorage(source.device, rows, topk, width)
    if storage.native_control is None:
        storage.worker.close()
        pytest.skip("Requires native mapped Host descriptors.")
    try:
        rng = torch.Generator().manual_seed(43)
        hosts = list(torch.randint(256, (3, host_rows, width), dtype=torch.uint8, generator=rng))
        hosts[1] = hosts[1][:-1]  # The last source ID is invalid for this layer alone.
        if pipelined:
            packets = storage.staging
            packed = storage.packed.chunk(3)
        else:
            size = 64 + 3 * capacity * width
            packets = [torch.zeros(size, dtype=torch.uint8, device=source.device)] * 3
            packed = [storage.packed[:size]] * 3
        jobs = [
            torch.classes._C_ascend.HiSparseCpuPrefetch(host, storage.source, storage.counts, buf, packet, True)
            for host, buf, packet in zip(hosts, packed, packets, strict=True)
        ]
        ticket = storage.worker.add_pipelined(*jobs) if pipelined else storage.worker.add_grouped(*jobs)
        moved, failures = [0] * 3, [0] * 3
        # Cross the parallel gather threshold and the packet capacity. Inject
        # a bad final ID on both sides of the threshold, then reuse the buffers.
        cases = [(n, None) for n in (1, 2047, 2048, 2049, capacity, capacity + 1, 0)]
        cases.extend([(2047, host_rows - 1), (2049, host_rows - 1), (2049, host_rows), (capacity, None)])
        for step, (size, last_id) in enumerate(cases, start=1):
            ids = torch.randint(host_rows - 1, (rows, topk), dtype=torch.int32, generator=rng)
            lengths = torch.full((rows,), size // rows, dtype=torch.int32)
            lengths[: size % rows] += 1
            if last_id is not None:
                ids[-1, lengths[-1] - 1] = last_id
            source.copy_(ids)
            counts.copy_(lengths)
            reserve_prefetch_mapped(source, counts, packets, storage.control, *storage.mapped_dvas, ticket)
            torch.npu.synchronize()
            storage.worker.drain()
            assert storage.mailbox.item() == (step << 32) | ticket
            live = ids[torch.arange(topk) < lengths[:, None]].long()
            for i, packet in enumerate(packets):
                rejected = size > capacity or (last_id is not None and (not pipelined or last_id >= len(hosts[i])))
                assert packet[32:40].view(torch.int64).item() == (2 if rejected else 1)
                if rejected:
                    failures[i] += 1
                elif size:
                    moved[i] += size
                    payload = packet[64:].view(-1, width)
                    layer = payload if pipelined else payload[i::3]
                    torch.testing.assert_close(layer[:size].cpu(), hosts[i][live], rtol=0, atol=0)
                assert tuple(jobs[i].stats()) == (step, moved[i], failures[i])
    finally:
        torch.npu.synchronize()
        storage.native_control.close()
