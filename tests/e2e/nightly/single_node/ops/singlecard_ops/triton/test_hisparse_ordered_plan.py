# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the real SparseKvPlan and both HiSparse page adapters on one Ascend 950."""

from contextlib import contextmanager

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.ordered_plan import OrderedPlan

pytestmark = pytest.mark.skipif(not is_950(), reason="SparseKvPlan requires Ascend 950")

_PAGE = 128
_K = 2048
_REQUESTS = 3
_COLUMNS = 48
_HMA_STRIDE = 2 * _PAGE
_CUTOFF_TIE = 1 << 30


def _physical(table, token, *, hot=False):
    page, offset = divmod(token, _PAGE)
    return table[page] * _PAGE + offset if table[page] >= (0 if hot else 1) else -1


def _reference(queries, states, source, resident, hot, tags, lru, rows, writes=None):
    """Build each sorted union independently on CPU, assigning misses in LRU order."""
    physical = torch.full((rows, _K), -1, dtype=torch.int32)
    attention = torch.full_like(physical, -1)
    src = torch.full_like(physical, -1)
    dst = torch.full_like(physical, -1)
    counts = torch.zeros(rows, dtype=torch.int32)
    references, misses, first = 0, 0, 0
    for state, lanes in zip(states, queries, strict=True):
        if state < 0:
            first += len(lanes)
            continue
        # The test specifies the first logical write per state independently
        # of the sequence lengths and padded boundaries supplied to the NPU.
        current = writes[state] if writes is not None else None
        cold = {
            t
            for lane, _ in lanes
            for t in lane
            if (current is None or t < current[0])
            and _physical(resident[state], t) < 0
            and _physical(source[state], t) >= 0
        }
        selected = {_physical(source[state], t) for t in cold}
        hits = [slot for slot in lru[state] if tags[state][slot] in selected]
        victims = [slot for slot in lru[state] if tags[state][slot] not in selected]
        owners = {tags[state][slot]: slot for slot in hits}
        # The vendor operator orders the union by logical position even when
        # Host physical pages contain a completely different permutation.
        missing = [t for t in sorted(cold) if _physical(source[state], t) not in owners]
        for index, token in enumerate(missing):
            host = _physical(source[state], token)
            slot = victims[index]
            tags[state][slot] = host
            row, col = divmod(index, _K)
            src[first + row, col] = host
            dst[first + row, col] = _physical(hot[state], slot, hot=True)
            owners[host] = slot
        n = len(missing)
        misses += n
        lru[state] = victims[n:] + victims[:n] + hits
        for lane_idx, (lane, ties) in enumerate(lanes):
            row = first + lane_idx
            counts[row] = max(0, min(_K, n - lane_idx * _K))
            chosen = []
            for token in lane:
                if current is not None and token >= current[0]:
                    writer = token - current[0]
                    chosen.append(current[1][writer] if writer <= lane_idx else -1)
                elif token in cold:
                    references += 1
                    chosen.append(_physical(hot[state], owners[_physical(source[state], token)], hot=True))
                else:
                    chosen.append(_physical(resident[state], token))
            # Only SFA consumes the native score groups. Python's stable sort
            # keeps the input order within both the above-cutoff and tie runs.
            ordered = sorted(zip(ties, chosen, strict=True), key=lambda pair: pair[0])
            valid = [t // _PAGE * _HMA_STRIDE + t % _PAGE for _, t in ordered if t >= 0]
            physical[row, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32)
            attention[row, : len(valid)] = torch.tensor(valid, dtype=torch.int32)
        first += len(lanes)
    return {
        "hot_indices": physical,
        "attention_indices": attention,
        "swap_host_physical_rows": src,
        "swap_device_physical_rows": dst,
        "swap_counts": counts,
        "device_global_indices": torch.tensor(tags, dtype=torch.int32),
        "lru_slots": torch.tensor(lru, dtype=torch.int16),
        "stats": torch.tensor([references - misses, misses], dtype=torch.int64),
    }


def _buffers(rows, capacity, device):
    def full(shape, dtype=torch.int32):
        return torch.full(shape, -1, dtype=dtype, device=device)

    # Preserve row strides of subviews and nonzero offsets of speculative-step
    # descriptor slices. The plan reads cache geometry without reading payloads.
    pages = _REQUESTS * capacity // _PAGE + 8
    slab = torch.empty((pages, 2, _PAGE, 656), dtype=torch.int8, device=device)
    return {
        "global_indices": full((rows, _K + 16))[:, :_K],
        "request_ids": full((rows,)),
        "request_state_indices": full((_REQUESTS,)),
        "source_block_table": full((_REQUESTS, _COLUMNS + 8))[:, :_COLUMNS],
        "resident_block_table": full((_REQUESTS, _COLUMNS + 4))[:, :_COLUMNS],
        "hot_block_table": full((_REQUESTS, capacity // _PAGE + 8))[:, : capacity // _PAGE],
        "host_cache": torch.empty(((_REQUESTS * _COLUMNS + 2) * _PAGE, 656), dtype=torch.int8, device="cpu"),
        "hot_cache": slab[:, 1],
        "source_block_size": _PAGE,
        "resident_block_size": _PAGE,
        "attention_block_stride": _PAGE,
        "valid_counts": None,
        "num_valid_rows": full((1,)),
        "device_global_indices": full((_REQUESTS, capacity)),
        "lru_slots": full((_REQUESTS, capacity), torch.int16),
        "hot_indices": full((rows, _K)),
        "attention_indices": full((rows, _K + 8))[:, :_K],
        "swap_host_physical_rows": full((rows + 1, _K))[1:],
        "swap_device_physical_rows": full((rows + 1, _K))[1:],
        "swap_counts": full((rows + 1,))[1:],
        "stats": full((2,), torch.int64),
    }


def _set_batch(args, starts, states, widths, source, hot, tie_phase):
    logical = torch.full_like(args["global_indices"], -1, device="cpu")
    boundaries, ids, queries = [0], [], []
    for req, state in enumerate(states):
        count = widths[state] if state >= 0 else 1
        lanes = []
        for lane in range(count):
            # The overlapping draft group has a union larger than K. The
            # newest position for each lane is absent from every earlier lane.
            tokens = list(range(lane % 2, 4094, 2)) + [5000 + lane]
            if state == 1:
                tokens = [0, 132, 257, 386, 640, 901, 5000 + lane]
            # Rotate ties on replay without changing the selected tokens. This
            # covers tagged Resident, Hot and unmapped entries, plus an all-tie
            # draft row. Keep the CPU oracle independent of the encoded IDs.
            ties = [
                tie_phase is not None and (lane == 1 or (i + lane + tie_phase) % 2 == 0) for i in range(len(tokens))
            ]
            encoded = [t | _CUTOFF_TIE if tie else t for t, tie in zip(tokens, ties, strict=True)]
            logical[len(ids), : len(tokens)] = torch.tensor(encoded, dtype=torch.int32)
            lanes.append((tokens, ties))
            ids.append(req)
        queries.append(lanes)
        boundaries.append(len(ids))
    # Put a plausible selection in padding. Only num_valid_rows distinguishes
    # it from a real draft when the last request has fewer than width lanes.
    padded_end = min(logical.size(0), boundaries[-2] + max(widths))
    logical[len(ids) : padded_end, 0] = 5500
    boundaries[-1] = padded_end
    starts.copy_(torch.tensor(boundaries, dtype=torch.int32))
    args["num_valid_rows"].fill_(len(ids))
    args["global_indices"].copy_(logical)
    ids.extend([len(states) - 1] * (logical.size(0) - len(ids)))
    args["request_ids"].copy_(torch.tensor(ids, dtype=torch.int32))
    args["request_state_indices"].copy_(torch.tensor(states, dtype=torch.int32))
    for name, table in (("source_block_table", source), ("hot_block_table", hot)):
        args[name].copy_(torch.tensor([table[s] for s in states], dtype=torch.int32))
    return queries


@contextmanager
def _plan_runner(forward, args, capture):
    graph = None
    try:
        if capture:
            # Compile without touching any live request's state.
            args["num_valid_rows"].zero_()
            args["stats"].zero_()
            forward()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
        yield graph.replay if graph is not None else forward
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


def _check_outputs(plan, args, expected, step):
    torch.npu.synchronize()
    rows = args["global_indices"].size(0)
    assert (plan.scratch[:rows].cpu() >= 0).all(), f"step={step} SparseKvPlan rejected an active request"
    for name, value in expected.items():
        torch.testing.assert_close(
            args[name].cpu(),
            value,
            rtol=0,
            atol=0,
            msg=lambda details, step=step, name=name: f"step={step} {name}\n{details}",
        )


@pytest.mark.parametrize("width,capacity", [(1, 4096), (4, 8192), (8, 16384)])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("tagged", [False, True], ids=["plain", "cutoff_ties"])
def test_ordered_plan_reorders_requests_reuses_hits_and_refills_invalidated_rows(width, capacity, capture, tagged):
    device = torch.device("npu", torch.npu.current_device())
    rows = _REQUESTS * width
    plan = OrderedPlan(_REQUESTS, capacity, width * _K, device)
    args = _buffers(rows, capacity, device)
    starts = torch.zeros(_REQUESTS + 1, dtype=torch.int32, device=device)
    rng = torch.Generator().manual_seed(123)

    def shuffled(columns, base):
        pages = torch.randperm(_REQUESTS * columns, generator=rng) + base
        return pages.view(_REQUESTS, columns).tolist()

    source, hot = shuffled(_COLUMNS, 1), shuffled(capacity // _PAGE, 8)
    source[1][5] = 0  # A missing source between valid tokens tests stable compaction.
    resident = [[0] * _COLUMNS for _ in range(_REQUESTS)]
    resident[0][2], resident[1][0], resident[2][31] = 1, 2, 3
    args["resident_block_table"].copy_(torch.tensor(resident, dtype=torch.int32))
    tags = [[-1] * capacity for _ in range(_REQUESTS)]
    lru = [torch.randperm(capacity, generator=rng).tolist() for _ in range(_REQUESTS)]
    hot[0][lru[0][0] // _PAGE] = 0  # Hot page zero is addressable.
    args["lru_slots"].copy_(torch.tensor(lru, dtype=torch.int16))

    def forward():
        plan.resolve(starts, args, _HMA_STRIDE)

    with _plan_runner(forward, args, capture) as run:
        widths = [width, 1, max(1, width - 1)]
        for step, states in enumerate(((2, 0, 1), (1, 2, 0), (0, 1, -1))):
            if step == 2:
                # Simulate one Host rewrite and a remapped source page. Only
                # the former is explicitly invalidated in Core's physical tags.
                slot = tags[0].index(_physical(source[0], 132))
                tags[0][slot] = -1
                args["device_global_indices"][0, slot] = -1
                slot = tags[1].index(_physical(source[1], 386))
                tags[1][slot] = -1
                source[1][3] = _REQUESTS * _COLUMNS + 1
            queries = _set_batch(args, starts, states, widths, source, hot, step if tagged else None)
            expected = _reference(queries, states, source, resident, hot, tags, lru, rows)
            args["stats"].zero_()
            run()
            _check_outputs(plan, args, expected, step)
            if step == 1:
                assert expected["stats"][1] == 0
            if step == 2:
                assert expected["stats"][1] == 2


@pytest.mark.parametrize(
    "width,capacity",
    [(1, 4096), (2, 4096), (3, 8192), (4, 8192), (5, 16384), (6, 16384), (7, 16384), (8, 16384)],
)
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("capture", [False, True])
def test_current_kv_uses_causal_write_slots_across_partial_acceptance(width, capacity, slot_dtype, capture):
    device = torch.device("npu", torch.npu.current_device())
    rows = _REQUESTS * width
    plan = OrderedPlan(_REQUESTS, capacity, width * _K, device)
    args = _buffers(rows, capacity, device)
    starts = torch.zeros(_REQUESTS + 1, dtype=torch.int32, device=device)
    lengths = torch.zeros(_REQUESTS, dtype=torch.int32, device=device)
    slots = torch.full((rows,), -1, dtype=slot_dtype, device=device)
    source = [list(range(1 + s * _COLUMNS, 1 + (s + 1) * _COLUMNS)) for s in range(_REQUESTS)]
    pages = capacity // _PAGE
    hot = [list(range(8 + s * pages, 8 + (s + 1) * pages)) for s in range(_REQUESTS)]
    resident = [[0] * _COLUMNS for _ in range(_REQUESTS)]
    # A stale page covers both a real write and an invalid (-1) slot.
    # Other current pages are absent, while every Host page is addressable.
    resident[2][1] = resident[0][3] = 7
    tags = [[-1] * capacity for _ in range(_REQUESTS)]
    lru = [list(range(capacity)) for _ in range(_REQUESTS)]
    args["lru_slots"].copy_(torch.tensor(lru, dtype=torch.int16))

    def forward():
        plan.resolve(starts, args, _HMA_STRIDE, current_kv=(lengths, slots))

    # Each state describes (first logical token, physical write slots).
    if width == 1:
        # The scalar decode path crosses page boundaries between replays.
        steps = (
            ((2, 0, 1), {2: (255, [511]), 0: (383, [767]), 1: (128, [128])}),
            ((1, 2, 0), {2: (256, [256]), 0: (384, [-1]), 1: (129, [129])}),
        )
    else:
        # State 2 crosses a page at 256, jumping back to a lower physical
        # address. It accepts 254 and 255, then rewrites any rejected lanes
        # on a different page. State 0 retries the missing write.
        crossing = [510, 511] + list(range(256, 256 + width - 2))
        retry = list(range(512, 512 + width - 1))
        steps = (
            ((2, 0, 1), {2: (254, crossing), 0: (383, [767, -1, 769][:width]), 1: (128, [128])}),
            ((1, 2, 0), {2: (256, retry), 0: (384, [768, 769]), 1: (129, [129])}),
        )
    with _plan_runner(forward, args, capture) as run:
        for step, (states, writes) in enumerate(steps):
            if step:
                resident[2][1] = 3  # Accepted page.
                resident[2][2] = 4 if width == 1 else 2  # Stale rejected page.
                resident[0][2] = 5
            history = {0: [383] if step else [], 1: [], 2: [42, 254, 255] if step else [42]}
            logical = torch.full((rows, _K), -1, dtype=torch.int32)
            boundaries, ids, queries, mapping, seq_lens = [0], [], [], [], []
            for req, state in enumerate(states):
                first, written = writes[state]
                length = first + len(written)
                seq_lens.append(length)
                mapping.extend(written)
                # Deliberately select future lanes and the first position
                # beyond this group. None may leak into an earlier query.
                tokens = history[state] + list(range(first, length + 1))
                lanes = []
                for lane in range(len(written)):
                    ties = [(t + lane) % 2 == 0 for t in tokens]
                    encoded = [t | _CUTOFF_TIE if tie else t for t, tie in zip(tokens, ties, strict=True)]
                    logical[len(ids), : len(tokens)] = torch.tensor(encoded, dtype=torch.int32)
                    lanes.append((tokens, ties))
                    ids.append(req)
                queries.append(lanes)
                boundaries.append(len(ids))

            # The last boundary includes padded rows with plausible inputs.
            # Only the device scalar identifies the real end on each replay.
            padding = rows - len(ids)
            boundaries[-1] = boundaries[-2] + width
            logical[len(ids) :, 0] = seq_lens[-1]
            starts.copy_(torch.tensor(boundaries, dtype=torch.int32))
            lengths.copy_(torch.tensor(seq_lens, dtype=torch.int32))
            slots.copy_(torch.tensor(mapping + [900] * padding, dtype=slot_dtype))
            args["num_valid_rows"].fill_(len(ids))
            args["request_ids"].copy_(torch.tensor(ids + [_REQUESTS - 1] * padding, dtype=torch.int32))
            args["global_indices"].copy_(logical)
            args["request_state_indices"].copy_(torch.tensor(states, dtype=torch.int32))
            args["resident_block_table"].copy_(torch.tensor(resident, dtype=torch.int32))
            for name, table in (("source_block_table", source), ("hot_block_table", hot)):
                args[name].copy_(torch.tensor([table[s] for s in states], dtype=torch.int32))
            expected = _reference(queries, states, source, resident, hot, tags, lru, rows, writes)
            args["stats"].zero_()
            run()
            _check_outputs(plan, args, expected, step)
            # Only the historical token 42 may ever occupy an LRU slot.
            assert expected["stats"][1] == (1 if step == 0 else 0)
            shadow = plan.shadow.cpu()
            assert shadow[2, 0] == 42 and (shadow >= 0).sum() == 1


def test_short_selection_reads_replayed_boundaries_and_masks_padding():
    from vllm_ascend.ops.triton.hisparse_plan import short_ordered_indices

    device = torch.device("npu", torch.npu.current_device())
    ends = torch.tensor([2, 2, 5], dtype=torch.int32, device=device)
    lengths = torch.tensor([11, 0, 512], dtype=torch.int32, device=device)
    output = torch.empty((6, 1, _K), dtype=torch.int32, device=device)
    short_ordered_indices(ends, lengths, output)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        short_ordered_indices(ends, lengths, output)
    for limits, keys, visible in (
        ([2, 2, 5], [11, 0, 512], [10, 11, 510, 511, 512, 0]),
        ([0, 4, 6], [0, 77, 1920], [74, 75, 76, 77, 1919, 1920]),
    ):
        ends.copy_(torch.tensor(limits, dtype=torch.int32))
        lengths.copy_(torch.tensor(keys, dtype=torch.int32))
        graph.replay()
        expected = torch.full_like(output, -1, device="cpu")
        for row, count in enumerate(visible):
            expected[row, 0, :count] = torch.arange(count, dtype=torch.int32)
        torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)


def test_fused_prefetch_plan_and_leader_refill_on_graph_replay():
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host
    from vllm_ascend.ops.triton.hisparse_sparse_copy import sparse_copy

    width, capacity = 2, 4096
    rows = _REQUESTS * width
    device = torch.device("npu", torch.npu.current_device())
    args = _buffers(rows, capacity, device)
    plan = OrderedPlan(_REQUESTS, capacity, width * _K, device)
    starts = torch.tensor([0, 1, 3, 4], dtype=torch.int32, device=device)
    args["request_ids"].copy_(torch.tensor([0, 1, 1, 2, -1, -1], dtype=torch.int32))
    source = [[s + 1] + [0] * (_COLUMNS - 1) for s in range(_REQUESTS)]
    resident = [[0] * _COLUMNS for _ in range(_REQUESTS)]
    hot = [[s] + [-1] * (capacity // _PAGE - 1) for s in range(_REQUESTS)]
    for key, table in (("source_block_table", source), ("resident_block_table", resident), ("hot_block_table", hot)):
        args[key].copy_(torch.tensor(table, dtype=torch.int32))
    tags = [[-1] * capacity for _ in range(_REQUESTS)]
    lru = [list(range(capacity)) for _ in range(_REQUESTS)]
    args["lru_slots"].copy_(torch.tensor(lru, dtype=torch.int16))
    slab = torch.empty((_REQUESTS, 2, _PAGE, 656), dtype=torch.int8, device=device)
    args["hot_cache"] = slab[:, 1]
    control = torch.zeros(3, dtype=torch.int64, device=device)
    mailbox = torch.empty(1, dtype=torch.int64, device=device)
    before_copy = torch.empty_like(mailbox)
    packets = [torch.zeros(64, dtype=torch.uint8, device=device) for _ in range(3)]
    ready = [p[32:40].view(torch.int64) for p in packets]
    ticket = 17
    saved_counts = torch.full((rows,), -1, dtype=torch.int32, device=device)
    saved = torch.full((rows, _K), -1, dtype=torch.int32, device=device)
    prefetch = (packets, control, ticket, saved_counts.data_ptr(), saved.data_ptr())
    host = allocate_mapped_host(((_REQUESTS + 1) * _PAGE, 656), torch.int8, memfabric=True)
    mapping = host._hisparse_registration
    try:
        args["host_cache"] = host
        host.view(torch.uint8).random_(0, 256, generator=torch.Generator().manual_seed(19))

        def forward():
            plan.resolve(starts, args, _HMA_STRIDE, current_kv=None, prefetch_plan=prefetch)
            before_copy.copy_(mailbox)
            sparse_copy(
                mapping,
                host,
                args["hot_cache"],
                args["swap_host_physical_rows"],
                args["swap_device_physical_rows"],
                args["swap_counts"],
                signal=(control, mailbox.data_ptr()),
            )

        with _plan_runner(forward, args, capture=True) as replay:
            control.copy_(torch.tensor([0, 0, 91], dtype=torch.int64))
            saved.fill_(-1)
            expected_ids = torch.full((rows, _K), -1, dtype=torch.int32)
            expected_counts = torch.full((rows,), -1, dtype=torch.int32)
            epoch = 0
            # An incomplete last packet keeps the first snapshot in use.
            # Retire it with failure on a zero-miss step, then with success.
            for step, (base, flags) in enumerate(((0, (1, 2, 0)), (20, (1, 2, 0)), (20, (1, 1, 2)), (40, (0, 0, 1)))):
                for word, value in zip(ready, flags, strict=True):
                    word.fill_(value)
                mailbox.fill_(-9)
                slab.fill_(-27)
                args["stats"].zero_()
                args["num_valid_rows"].fill_(4)
                states = [-1 if step == 2 else 0, 1, 2]
                args["request_state_indices"].copy_(torch.tensor(states, dtype=torch.int32))
                logical = torch.full((rows, _K), -1, dtype=torch.int32)
                queries = []
                row = 0
                for lanes in (([2, 4, 5],), ([7, 9], [3, 7, 10]), ([1, 9],)):
                    chosen = []
                    for lane in lanes:
                        tokens = [base + t for t in lane]
                        logical[row, : len(lane)] = torch.tensor(tokens, dtype=torch.int32)
                        chosen.append((tokens, [False] * len(lane)))
                        row += 1
                    queries.append(chosen)
                args["global_indices"].copy_(logical)
                expected = _reference(queries, states, source, resident, hot, tags, lru, rows)
                counts = expected["swap_counts"]
                assert counts.sum().item() == (0 if step == 2 else 9)
                replay()
                _check_outputs(plan, args, expected, step)

                active = step != 1
                mask = torch.arange(_K) < counts[:, None]
                src = expected["swap_host_physical_rows"][mask]
                dst = expected["swap_device_physical_rows"][mask].long()
                if active:
                    epoch += 1
                    expected_counts.copy_(counts)
                    expected_ids[mask] = src
                message = (epoch << 32) | ticket
                assert before_copy.item() == -9
                assert mailbox.item() == (message if active else -9)
                assert control.cpu().tolist() == [message, int(active), 91]
                assert [word.item() for word in ready] == ([0, 0, 0] if active else list(flags))
                torch.testing.assert_close(saved_counts.cpu(), expected_counts)
                torch.testing.assert_close(saved.cpu(), expected_ids)
                expected_slab = torch.full(slab.shape, -27, dtype=torch.int8)
                expected_slab[dst // _PAGE, 1, dst % _PAGE] = host[src.long()]
                torch.testing.assert_close(slab.cpu(), expected_slab, rtol=0, atol=0)
    finally:
        mapping.close()


@pytest.mark.parametrize("transport", ["snapshot", "mapped_small", "mapped_large"])
def test_prefetch_reservation_preserves_busy_snapshots_and_selects_one_route_on_replay(transport):
    from vllm_ascend.ops.triton.hisparse_plan import reserve_prefetch, reserve_prefetch_mapped, select_prefetch_packet

    device = torch.device("npu", torch.npu.current_device())
    rows = 5 if transport == "mapped_large" else 3
    initial = [1] + [0] * (rows - 2) + [3]
    updated = [0, 2] + [0] * (rows - 3) + [1]
    source = torch.arange(rows * 32, dtype=torch.int32, device=device).view(rows, 32)
    counts = torch.tensor(initial + [99], dtype=torch.int32, device=device)[:rows]
    saved = torch.full_like(source, -1)
    saved_counts = torch.full_like(counts, -1)
    packets = [torch.zeros(128, dtype=torch.uint8, device=device) for _ in range(3)]
    ready = [p[32:40].view(torch.int64) for p in packets]
    status = packets[0][:4].view(torch.int32)
    control = torch.zeros(3, dtype=torch.int64, device=device)
    mailbox = torch.zeros(1, dtype=torch.int64, device=device)
    totals = torch.zeros_like(control)
    choice = torch.empty(1, dtype=torch.int32, device=device)
    ticket = 17

    def reserve():
        if transport == "snapshot":
            reserve_prefetch(source, counts, saved, saved_counts, packets, control, ticket)
        else:
            # Exercise the numeric-DVA kernel with independent device storage.
            # The Host mapping probe checks visibility to a CPU observer.
            reserve_prefetch_mapped(
                source, counts, packets, control, mailbox.data_ptr(), saved_counts.data_ptr(), saved.data_ptr(), ticket
            )

    def select():
        select_prefetch_packet(packets[0], control, choice, totals, counts)

    reserve()
    select()
    torch.npu.synchronize()
    reservation, selection = torch.npu.NPUGraph(), torch.npu.NPUGraph()
    try:
        with torch.npu.graph(reservation):
            reserve()
        with torch.npu.graph(selection):
            select()
        torch.npu.synchronize()
        control.copy_(torch.tensor([0, 0, 91], dtype=torch.int64))
        totals.zero_()
        saved.fill_(-1)
        ready[0].fill_(7)
        reservation.replay()
        first = (1 << 32) | ticket
        snapshot_ticket = first if transport == "snapshot" else 91
        assert control.cpu().tolist() == [first, 1, snapshot_ticket]
        if transport != "snapshot":
            assert mailbox.item() == first
            mailbox.fill_(77)  # Detect any store to the mailbox on a busy replay.
        assert [r.item() for r in ready] == [0, 0, 0]
        expected = torch.full(source.shape, -1, dtype=torch.int32)
        expected[0, 0] = 0
        last_base = (rows - 1) * 32
        expected[-1, :3] = torch.arange(last_base, last_base + 3, dtype=torch.int32)
        torch.testing.assert_close(saved.cpu(), expected)
        assert saved_counts.cpu().tolist() == initial

        def check_route(route, accumulated):
            selection.replay()
            assert choice.item() == route
            assert totals.cpu().tolist() == accumulated

        check_route(1, [1, 0, 4])  # Active batch, first packet still in flight.
        ready[0].fill_(2)
        check_route(1, [2, 0, 8])  # Failed publication, even though status is zero.
        status.fill_(1 << 24)  # This field belongs to the blocking API.
        ready[0].fill_(1)
        check_route(0, [3, 4, 8])

        source.add_(100)
        counts.copy_(torch.tensor(updated, dtype=torch.int32))
        reservation.replay()  # Third packet is still busy.
        assert control.cpu().tolist() == [first, 0, snapshot_ticket]
        if transport != "snapshot":
            assert mailbox.item() == 77
        assert ready[0].item() == 1
        torch.testing.assert_close(saved.cpu(), expected)
        assert saved_counts.cpu().tolist() == initial
        check_route(1, [4, 4, 11])  # Current counts, even though the old packet is ready.

        ready[2].fill_(2)  # Completing the last packet with failure also retires the batch.
        reservation.replay()
        second = (2 << 32) | ticket
        assert control.cpu().tolist() == [second, 1, second if transport == "snapshot" else 91]
        if transport != "snapshot":
            assert mailbox.item() == second
        assert [r.item() for r in ready] == [0, 0, 0]
        expected[1, :2] = torch.tensor([132, 133], dtype=torch.int32)
        expected[-1, 0] = last_base + 100
        torch.testing.assert_close(saved.cpu(), expected)
        assert saved_counts.cpu().tolist() == updated
        ready[0].fill_(1)
        check_route(0, [5, 7, 11])
    finally:
        torch.npu.synchronize()
        selection.reset()
        reservation.reset()
